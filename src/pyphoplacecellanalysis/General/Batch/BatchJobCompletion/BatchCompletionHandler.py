import json
import sys
from copy import deepcopy
from datetime import timedelta, datetime
from enum import unique, Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np

import tables as tb
from attr import define, field, Factory

from neuropy.core import Epoch
from pyphocorehelpers.Filesystem.metadata_helpers import FilesystemMetadata
from pyphocorehelpers.exception_helpers import ExceptionPrintingContext, CapturedException
from pyphocorehelpers.programming_helpers import metadata_attributes
from pyphocorehelpers.function_helpers import function_attributes
from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsResults
from pyphoplacecellanalysis.General.Batch.NonInteractiveProcessing import batch_evaluate_required_computations, batch_extended_computations
from pyphoplacecellanalysis.SpecificResults.PhoDiba2023Paper import main_complete_figure_generations
from pyphoplacecellanalysis.General.Pipeline.NeuropyPipeline import PipelineSavingScheme
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.LongShortTrackComputations import LongShortPipelineTests, JonathanFiringRateAnalysisResult, InstantaneousSpikeRateGroupsComputation
from neuropy.utils.dynamic_container import DynamicContainer
from neuropy.utils.matplotlib_helpers import matplotlib_file_only
from neuropy.utils.mixins.AttrsClassHelpers import custom_define, AttrsBasedClassHelperMixin, serialized_attribute_field, serialized_field, non_serialized_field
from neuropy.utils.mixins.HDF5_representable import HDF_SerializationMixin
from neuropy.utils.result_context import IdentifyingContext

from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DirectionalLapsHelpers
from pyphoplacecellanalysis.General.Batch.PipelineFunctionProfiler import PipelineFunctionProfiler

_KDIBA_PIPELINE_COMPLETION_RESULT_FIELD_NAMES = frozenset({'long_epoch_name', 'long_laps', 'long_replays', 'short_epoch_name', 'short_laps', 'short_replays'})
_KDIBA_PIPELINE_COMPLETION_RESULT_TABLE_COLUMN_NAMES = frozenset({'long_epoch_name', 'long_n_laps', 'long_n_replays', 'short_epoch_name', 'short_n_laps', 'short_n_replays'})
_KDIBA_ONLY_EXTENDED_COMPUTATIONS = frozenset({'long_short_decoding_analyses', 'jonathan_firing_rate_analysis', 'long_short_fr_indicies_analyses', 'short_long_pf_overlap_analyses', 'long_short_post_decoding', 'long_short_inst_spike_rate_groups', 'long_short_endcap_analysis', 'rank_order_shuffle_analysis', 'perform_wcorr_shuffle_analysis', 'wcorr_shuffle_analysis', 'perform_epoch_score_shuffle_analysis', 'epoch_score_shuffle_analysis', 'extended_pf_peak_information', 'pf_dt_sequential_surprise',
                                                # directional analyses depend on `find_LongShortGlobal_epoch_names()` (long/short track structure), which is kdiba-only; skip them for non-kdiba (e.g. bapun) sessions to avoid hard errors.
                                                'split_to_directional_laps', 'merged_directional_placefields', 'directional_decoders_decode_continuous', 'directional_decoders_evaluate_epochs', 'directional_decoders_epoch_heuristic_scoring'})

@unique
class SavingOptions(Enum):
    NEVER = "NEVER"
    IF_CHANGED = "IF_CHANGED"
    ALWAYS = "ALWAYS"


@custom_define(slots=False)
class BatchComputationProcessOptions(HDF_SerializationMixin, AttrsBasedClassHelperMixin):
    """ specifies how computations should be ran. Should they be loaded from previously saved data? Computed? Saved? """
    should_load: bool = serialized_attribute_field() # should try to load from existing results from disk at all
        # never
        # always (fail if loading unsuccessful)
        # always (warning but continue if unsuccessful)
    should_compute: bool = serialized_attribute_field() # should try to run computations (which will just verify that loaded computations are good if that option is true)
        # never
        # if needed (required results are missing)
        # always
    should_save: SavingOptions = serialized_attribute_field(default=SavingOptions.NEVER) # should consider save at all
        # never
        # if changed
        # always
    override_file: Optional[Union[str,Path]] = serialized_attribute_field(default=None) # 'output/loadedSessPickle.pkl'
    override_output_file: Optional[Union[str,Path]] = serialized_attribute_field(default=None)

    # override_output_file
    def __attrs_post_init__(self):
        """ called after initializer built by `attrs` library. """
        if self.override_file is not None:
            if self.override_output_file is None:
                # Want the output to default to the input
                self.override_output_file = self.override_file
             


@custom_define(slots=False)
class PipelineCompletionResult(HDF_SerializationMixin, AttrsBasedClassHelperMixin):
    """ Class representing the specific results extracted from the loaded pipeline and returned as return values from the post-execution callback function. """
    delta_since_last_compute: timedelta = non_serialized_field() #serialized_attribute_field(serialization_fn=HDF_Converter._prepare_datetime_timedelta_value_to_for_hdf_fn)
    outputs_local: Dict[str, Optional[Path]] = non_serialized_field() # serialization_fn=(lambda f, k, v: f[f'{key}/{sub_k}'] = str(sub_v) for sub_k, sub_v in value.items()), is_hdf_handled_custom=True
    outputs_global: Dict[str, Optional[Path]] = non_serialized_field()

    across_session_results: Dict[str, Optional[object]] = non_serialized_field()

    def __setstate__(self, state):
        if type(self) is PipelineCompletionResult and _KDIBA_PIPELINE_COMPLETION_RESULT_FIELD_NAMES.intersection(state):
            self.__class__ = KDibaPipelineCompletionResult
        self.__dict__.update(state)
        loaded_keys = list(state.keys())
        modern_keys = [a.name for a in self.__class__.__attrs_attrs__]
        for a in self.__class__.__attrs_attrs__:
            if a.name not in loaded_keys and a.default is not None:
                self.__dict__[a.name] = a.default


    @classmethod
    def migrate_session_batch_output(cls, result: Optional["PipelineCompletionResult"]) -> Optional["PipelineCompletionResult"]:
        """Upgrade in-memory legacy instances after pickle load."""
        if result is None:
            return None
        if isinstance(result, KDibaPipelineCompletionResult):
            return result
        if _KDIBA_PIPELINE_COMPLETION_RESULT_FIELD_NAMES.intersection(result.__dict__):
            return KDibaPipelineCompletionResult.from_legacy_pipeline_completion_result(result)
        return result


     # HDFMixin Conformances ______________________________________________________________________________________________ #

    def to_hdf(self, file_path, key: str, **kwargs):
        """ Saves the object to key in the hdf5 file specified by file_path"""
        super().to_hdf(file_path, key=key, **kwargs)
        # Finish for the custom properties

        #TODO 2023-08-04 12:09: - [ ] Included outputs_local/global

        # with tb.open_file(file_path, mode='a') as f:

        #     outputs_local_key = f"{key}/outputs_local"
        #     an_outputs_local_group = f.create_group(key, 'outputs_local', title='the sessions output file paths.', createparents=True)

        #     value = self.outputs_local
        #     for sub_k, sub_v in value.items():
        #         an_outputs_local_group[f'{outputs_local_key}/{sub_k}'] = str(sub_v)

        #     an_outputs_global_group = f.create_group(key, 'outputs_global', title='the sessions output file paths.', createparents=True)
        #     value = self.outputs_global
        #     outputs_global_key = f"{key}/outputs_global"
        #     for sub_k, sub_v in value.items():
        #         an_outputs_global_group[f'{outputs_global_key}/{sub_k}'] = str(sub_v)



@custom_define(slots=False)
class KDibaPipelineCompletionResult(PipelineCompletionResult):
    """ KDiba-specific pipeline completion results with long/short epoch laps and replays. """
    long_epoch_name: str = serialized_attribute_field()
    long_laps: Epoch = serialized_field()
    long_replays: Epoch = serialized_field()

    short_epoch_name: str = serialized_attribute_field()
    short_laps: Epoch = serialized_field()
    short_replays: Epoch = serialized_field()


    @classmethod
    def from_legacy_pipeline_completion_result(cls, obj: PipelineCompletionResult) -> "KDibaPipelineCompletionResult":
        """Build KDiba subclass from a legacy base instance that still carries KDiba attrs in __dict__."""
        if isinstance(obj, cls):
            return obj
        kdiba_kwargs = {a_field_name: getattr(obj, a_field_name) for a_field_name in _KDIBA_PIPELINE_COMPLETION_RESULT_FIELD_NAMES if hasattr(obj, a_field_name)}
        if not _KDIBA_PIPELINE_COMPLETION_RESULT_FIELD_NAMES.issubset(kdiba_kwargs.keys()):
            raise TypeError(f"Cannot migrate {type(obj).__name__} to {cls.__name__}: missing kdiba fields {sorted(_KDIBA_PIPELINE_COMPLETION_RESULT_FIELD_NAMES - kdiba_kwargs.keys())}")
        return cls(long_epoch_name=kdiba_kwargs['long_epoch_name'], long_laps=kdiba_kwargs['long_laps'], long_replays=kdiba_kwargs['long_replays'], short_epoch_name=kdiba_kwargs['short_epoch_name'], short_laps=kdiba_kwargs['short_laps'], short_replays=kdiba_kwargs['short_replays'], delta_since_last_compute=obj.delta_since_last_compute, outputs_local=obj.outputs_local, outputs_global=obj.outputs_global, across_session_results=obj.across_session_results)





class PipelineCompletionResultTable(tb.IsDescription):
    """PyTables row schema for format-agnostic pipeline completion summary."""
    delta_since_last_compute = tb.Time64Col()  # Use tb.Time64Col for timedelta



class KDibaPipelineCompletionResultTable(PipelineCompletionResultTable):
    """PyTables row schema for KDiba long/short lap/replay counts."""
    long_epoch_name = tb.StringCol(itemsize=100)
    long_n_laps = tb.UInt16Col()
    long_n_replays = tb.UInt16Col()
    short_epoch_name = tb.StringCol(itemsize=100)
    short_n_laps = tb.UInt16Col()
    short_n_replays = tb.UInt16Col()



def fill_pipeline_completion_result_table_common_row_fields(row, a_result: PipelineCompletionResult):
    time_in_nanoseconds = int(a_result.delta_since_last_compute.total_seconds() * 1e9)
    row['delta_since_last_compute'] = np.int64(time_in_nanoseconds)


def fill_kdiba_pipeline_completion_result_table_kdiba_row_fields(row, a_result: KDibaPipelineCompletionResult):
    row['long_epoch_name'] = a_result.long_epoch_name
    row['long_n_laps'] = a_result.long_laps.n_epochs
    row['long_n_replays'] = a_result.long_replays.n_epochs
    row['short_epoch_name'] = a_result.short_epoch_name
    row['short_n_laps'] = a_result.short_laps.n_epochs
    row['short_n_replays'] = a_result.short_replays.n_epochs


def fill_kdiba_pipeline_completion_result_table_row_from_result(row, a_result: PipelineCompletionResult):
    if isinstance(a_result, KDibaPipelineCompletionResult):
        fill_kdiba_pipeline_completion_result_table_kdiba_row_fields(row, a_result)
    else:
        row['long_epoch_name'] = ''
        row['long_n_laps'] = 0
        row['long_n_replays'] = 0
        row['short_epoch_name'] = ''
        row['short_n_laps'] = 0
        row['short_n_replays'] = 0
    fill_pipeline_completion_result_table_common_row_fields(row, a_result)


def resolve_pipeline_completion_result_table_class_from_hdf_colnames(colnames) -> type:
    """Return KDiba subclass if legacy/full schema columns are present."""
    if _KDIBA_PIPELINE_COMPLETION_RESULT_TABLE_COLUMN_NAMES.intersection(colnames):
        return KDibaPipelineCompletionResultTable
    return PipelineCompletionResultTable


@define(slots=False, repr=False)
class BatchSessionCompletionHandler:
    """ handles completion of a single session's batch processing.

    Allows accumulating results across sessions and runs.
    
    
    Holds powerful options that are used during its `on_complete_success_execution_session` function, which is always passed as the callback for `run_specific_batch`
    
    Passed to `batch_extended_computations(...)` for global computation function calculations:
        self.extended_computations_include_includelist
        self.force_recompute_override_computations_includelist
        self.force_recompute_override_computation_kwargs_dict # #TODO 2024-10-30 08:35: - [ ] is `force_recompute_override_computation_kwargs_dict` actually only used when forcing a recompute, or does passing it when it's the same as the already computed values force it to recompute?

        

    Usage:
        from pyphoplacecellanalysis.General.Batch.runBatch import BatchSessionCompletionHandler

    """

    # Completion Result object returned from callback ____________________________________________________________________ #

    # General:
    debug_print: bool = field(default=False)
    fail_on_exception: bool = field(default=False) # whether to raise exceptions that occur during the callback completion handler or not.

    force_reload_all: bool = field(default=False)
    saving_mode: PipelineSavingScheme = field(default=PipelineSavingScheme.SKIP_SAVING)

    # Multiprocessing
    use_multiprocessing: bool = field(default=False)
    num_processes: Optional[int] = field(default=None)

    # Computations
    # enable_full_pipeline_in_ram: bool = field(default=False)
    ## Error with enable_full_pipeline_in_ram=True:
     # 	delta_since_last_compute=datetime.timedelta(seconds=43, microseconds=466370), outputs_local={'pkl': PosixPath('/nfs/turbo/umms-kdiba/Data/KDIBA/gor01/one/2006-6-08_14-26-15/loadedSessPickle.pkl')}, outputs_global={'pkl': PosixPath('/nfs/turbo/umms-kdiba/Data/KDIBA/gor01/one/2006-6-08_14-26-15/output/global_computation_results.pkl'), 'hdf5': None}, across_session_results={'inst_fr_comps': None, 'curr_active_pipeline': <pyphoplacecellanalysis.General.Pipeline.NeuropyPipeline.NeuropyPipeline object at 0x148e83474700>}))'. Reason: 'AttributeError("Can't pickle local object 'DataSessionFormatBaseRegisteredClass.build_default_filter_functions.<locals>.<dictcomp>.<lambda>'")'

    # a list of functions to be called upon completion, will be called sequentially. 
    completion_functions: List[Callable] = field(default=Factory(list))
    override_user_completion_function_kwargs_dict: Dict[Union[Callable, str], Dict] = field(default=Factory(dict))

    # override_session_computation_results_pickle_filename: Optional[str] = field(default=None) # 'output/loadedSessPickle.pkl'
    BATCH_DATE_TO_USE: str = field(default='0000-00-00_Fake') # BATCH_DATE_TO_USE = '2024-03-27_Apogee'
    collected_outputs_path: Path = field(default=None) # collected_outputs_path = Path(r'C:\Users\pho\repos\Spike3DWorkEnv\Spike3D\output\collected_outputs').resolve()

    ## Computation Options:
    session_computations_options: BatchComputationProcessOptions = field(default=BatchComputationProcessOptions(should_load=True, should_compute=True, should_save=SavingOptions.IF_CHANGED))

    global_computations_options: BatchComputationProcessOptions = field(default=BatchComputationProcessOptions(should_load=True, should_compute=True, should_save=SavingOptions.IF_CHANGED))
    extended_computations_include_includelist: list = field(default=['lap_direction_determination', 'pf_computation', 'pfdt_computation', 'firing_rate_trends',
                                                                    # 'pf_dt_sequential_surprise',
                                                                    'extended_stats',
                                        'long_short_decoding_analyses', 'jonathan_firing_rate_analysis', 'long_short_fr_indicies_analyses', 'short_long_pf_overlap_analyses', 'long_short_post_decoding', # 'long_short_rate_remapping',
                                        # 'ratemap_peaks_prominence2d',
                                        #  'long_short_inst_spike_rate_groups',
                                        'long_short_endcap_analysis',
                                        # 'spike_burst_detection',
                                        'split_to_directional_laps',
                                        'merged_directional_placefields',
                                        'rank_order_shuffle_analysis',
                                        'directional_train_test_split',
                                        'directional_decoders_evaluate_epochs',
                                        # 'directional_decoders_epoch_heuristic_scoring',
                                    ]) # do only specified

    force_global_recompute: bool = field(default=False)
    
    force_recompute_override_computations_includelist: list = field(default=Factory(list)) # empty list by default. For example self.force_recompute_override_computations_includelist = ['rank_order_shuffle_analysis'] would force recomputation of that global computation function
    force_recompute_override_computation_kwargs_dict: list = field(default=Factory(dict))

    apply_track_body_aclu_filter: bool = field(default=False)
    track_body_filter_minimum_inclusion_fr_Hz: Optional[float] = field(default=None)
    track_body_filter_included_qclu_values: Optional[List] = field(default=None)

    export_filename_extra_suffix_parts: List[str] = field(default=Factory(list)) # e.g. ['variant_trackBodyPeakOnly'] - parser-safe extra suffix parts appended to export filenames (each part must contain an underscore separating key and value)

    # Post-complete Globus transfer (Scratch → Apogee); opt-in via ProcessBatchOutputs --globus-transfer
    session_run_output_paths: List[Path] = field(default=Factory(list))
    enable_post_complete_globus_transfer: bool = field(default=False)
    globus_include_session_files: bool = field(default=False)
    last_run_outputs_manifest_path: Optional[Path] = field(default=None)
    last_globus_task_ids: List[str] = field(default=Factory(list))
    last_hdf5_output_path: Optional[Path] = field(default=None)

    # @property
    # def override_session_computation_results_pickle_filename(self) -> Optional[str]:
    #     return self.session_computations_options.override_file
    # @override_session_computation_results_pickle_filename.setter
    # def override_session_computation_results_pickle_filename(self, value):
    #     self.session_computations_options.override_file = value


    # @property
    # def override_global_computation_results_pickle_path(self) -> Optional[Path]:
    #     return self.global_computations_options.override_file
    # @override_global_computation_results_pickle_path.setter
    # def override_global_computation_results_pickle_path(self, value):
    #     self.global_computations_options.override_file = value



    # Figures:
    should_perform_figure_generation_to_file: bool = field(default=True) # controls whether figures are generated to file
    should_generate_all_plots: bool = field(default=True) # controls whether all plots are generated (when True) or if only paper figure specific plots are generated. Has no effect if self.should_perform_figure_generation_to_file is False.


    # Cross-session Results:
    across_sessions_instantaneous_fr_dict: dict = Factory(dict) # Dict[IdentifyingContext] = InstantaneousSpikeRateGroupsComputation
    enable_hdf5_output: bool = field(default=False)


    # the firing rate LxC/SxC refinment criteria
    frs_index_inclusion_magnitude: float = field(default=0.35)
    override_existing_frs_index_values:bool = field(default=False)

    @classmethod
    def _post_fix_filtered_contexts(cls, curr_active_pipeline, debug_print=False) -> bool:
        """ 2023-10-24 - tries to update misnamed `curr_active_pipeline.filtered_contexts`

            curr_active_pipeline.filtered_contexts with correct filter_names

            Uses: `curr_active_pipeline.filtered_epoch`
            Updates: `curr_active_pipeline.filtered_contexts`
            
        Still needed for 2023-11-29 to add back in the 'lap_dir' key

        """
        was_updated = False
        was_updated = was_updated or DirectionalLapsHelpers.post_fixup_filtered_contexts(curr_active_pipeline)
        return was_updated

    @classmethod
    def _update_pipeline_missing_preprocessing_parameters(cls, curr_active_pipeline, debug_print=False):
        """ 2023-05-24 - Adds the previously missing `sess.config.preprocessing_parameters` to each session (filtered and base) in the pipeline.

        Usage:
            from pyphoplacecellanalysis.General.Batch.NonInteractiveProcessing import _update_pipeline_missing_preprocessing_parameters
            was_updated = _update_pipeline_missing_preprocessing_parameters(curr_active_pipeline)
            was_updated
        """
        from neuropy.core.session.Formats.BaseDataSessionFormats import DataSessionFormatRegistryHolder
        from neuropy.core.session.Formats.Specific.KDibaOldDataSessionFormat import KDibaOldDataSessionFormatRegisteredClass
        from neuropy.core.session.Formats.SessionSpecifications import SessionConfig

        def _subfn_update_session_missing_preprocessing_parameters(sess):
            """ 2023-05-24 - Adds the previously missing `sess.config.preprocessing_parameters` to a single session. Called only by `_update_pipeline_missing_preprocessing_parameters` """
            preprocessing_parameters = getattr(sess.config, 'preprocessing_parameters', None)
            if preprocessing_parameters is None:
                print(f'\t\tNo existing preprocessing parameters! Assigning them!')
                default_lap_estimation_parameters = DynamicContainer(N=20, should_backup_extant_laps_obj=True, use_direction_dependent_laps=True) # Passed as arguments to `sess.replace_session_laps_with_estimates(...)`
                default_PBE_estimation_parameters = DynamicContainer(sigma=0.030, thresh=(0, 1.5), min_dur=0.030, merge_dur=0.100, max_dur=0.600) # 2023-10-05 Kamran's imposed Parameters, wants to remove the effect of the max_dur which was previously at 0.300
                default_replay_estimation_parameters = DynamicContainer(require_intersecting_epoch=None, min_epoch_included_duration=0.06, max_epoch_included_duration=0.600, maximum_speed_thresh=None, min_inclusion_fr_active_thresh=0.01, min_num_unique_aclu_inclusions=5)

                sess.config.preprocessing_parameters = DynamicContainer(epoch_estimation_parameters=DynamicContainer.init_from_dict({
                        'laps': default_lap_estimation_parameters,
                        'PBEs': default_PBE_estimation_parameters,
                        'replays': default_replay_estimation_parameters
                    }))
                return True
            format_name = getattr(sess.config, 'format_name', None)
            active_data_session_types_registered_classes_dict = DataSessionFormatRegistryHolder.get_registry_data_session_type_class_name_dict()
            if format_name in active_data_session_types_registered_classes_dict:
                active_format_class = active_data_session_types_registered_classes_dict[format_name]
                ensure_fn = getattr(active_format_class, 'ensure_preprocessing_epoch_estimation_parameters', None)
                if ensure_fn is not None and ensure_fn(sess):
                    return True
            if debug_print:
                print(f'\t\tpreprocessing parameters exist.')
            return False
            

        def _subfn_update_session_missing_loaded_track_limits(curr_active_pipeline, always_reload_from_file:bool):
            """ 2024-04-09 - Adds the previously missing `sess.config.loaded_track_limits` to a single session. Called only by `_update_pipeline_missing_preprocessing_parameters` """
            loaded_track_limits = getattr(curr_active_pipeline.sess.config, 'loaded_track_limits', None)
            if (loaded_track_limits is None) or always_reload_from_file:
                print(f'\tNo existing loaded_track_limits parameters! Assigning them!')
                active_data_mode_name: str = curr_active_pipeline.session_data_type
                active_data_session_types_registered_classes_dict = DataSessionFormatRegistryHolder.get_registry_data_session_type_class_name_dict()
                active_data_mode_registered_class = active_data_session_types_registered_classes_dict[active_data_mode_name]
                a_session = deepcopy(curr_active_pipeline.sess)
                sess_config: SessionConfig = SessionConfig(**deepcopy(a_session.config.__getstate__()))
                a_session.config = sess_config
                # a_session = active_data_mode_registered_class._default_kdiba_exported_load_position_info_mat(basepath=curr_active_pipeline.sess.basepath, session_name=curr_active_pipeline.session_name, session=deepcopy(curr_active_pipeline.sess))
                a_session = active_data_mode_registered_class._default_kdiba_exported_load_position_info_mat(basepath=curr_active_pipeline.sess.basepath, session_name=curr_active_pipeline.session_name, session=a_session)
                # a_session
                curr_active_pipeline.stage.sess = a_session ## apply the session
                # curr_active_pipeline.sess.config = a_session.config # apply the config only...
                return True
            else:
                if debug_print:
                    print(f'\tloaded_track_limits parameters exist.')
                # TODO: update them as needed?
                return False
            

        # BEGIN MAIN FUNCTION BODY
        was_updated = False
        was_updated = was_updated | _subfn_update_session_missing_preprocessing_parameters(curr_active_pipeline.sess)
        
        is_kdiba_session: bool = (curr_active_pipeline.active_sess_config.format_name.lower() in ['kdiba'])

        if (is_kdiba_session):
            was_updated = was_updated | _subfn_update_session_missing_loaded_track_limits(curr_active_pipeline, always_reload_from_file=False)

            long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()
            for an_epoch_name in [long_epoch_name, short_epoch_name, global_epoch_name]:
                was_updated = was_updated | _subfn_update_session_missing_preprocessing_parameters(curr_active_pipeline.filtered_sessions[an_epoch_name])

        else:
            ## Non KDIBA format
            print(f'WARN: `_update_pipeline_missing_preprocessing_parameters(...): non-KDIBA format curr_active_pipeline.active_sess_config.format_name "{curr_active_pipeline.active_sess_config.format_name}" is not currently fully implemented/checked for all parameters. Filtered sessions might ahve wrong params.')
            for an_epoch_name, a_sess in curr_active_pipeline.filtered_sessions.items():
                ## override
                print(f'\ttrying to process for {an_epoch_name}..')
                was_updated = was_updated | _subfn_update_session_missing_preprocessing_parameters(a_sess)


        # if was_updated:
        #     print(f'config was updated. Saving pipeline.')
        #     curr_active_pipeline.save_pipeline(saving_mode=PipelineSavingScheme.OVERWRITE_IN_PLACE)

        return was_updated

    @function_attributes(short_name=None, tags=['MAIN'], input_requires=[], output_provides=[], uses=['cls._update_pipeline_missing_preprocessing_parameters', 'cls._post_fix_filtered_contexts', 'ComputationKWargParameters', 'PostHocPipelineFixup'], used_by=['on_load_local', 'on_complete_success_execution_session'], creation_date='2025-02-19 19:09', related_items=[])
    @classmethod
    def post_compute_validate(cls, curr_active_pipeline) -> Tuple[bool, bool]:
        """ 2023-05-16 - Ensures that the laps are used for the placefield computation epochs, the number of bins are the same between the long and short tracks. 
        
        NOTE: returns `(was_updated, needs_global_recompute)`, not `is_valid` or something similar.
            was_updated: True if anything on the pipeline changed and it should be re-saved (includes metadata-only fixes like basepaths / non-PBE epoch tables).
            needs_global_recompute: True only if an input to the computed results changed (preprocessing parameters, filtered contexts, grid_bin_bounds, laps overrides, directional configs), so the global computations must be recomputed.

        Several sessions are failing here. 
        
        """
        from pyphoplacecellanalysis.General.Model.SpecificComputationParameterTypes import ComputationKWargParameters
        from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import PostHocPipelineFixup
        
        is_kdiba_session: bool = (curr_active_pipeline.active_sess_config.format_name.lower() in ['kdiba'])
        
        needs_global_recompute: bool = False
        if (is_kdiba_session):
            if not LongShortPipelineTests(curr_active_pipeline=curr_active_pipeline).validate():
                print(f'ERROR!! Pipeline is invalid according to LongShortPipelineTests!!')
                return False, False
        
            # 2023-05-24 - Adds the previously missing `sess.config.preprocessing_parameters` to each session (filtered and base) in the pipeline.
            was_updated = cls._update_pipeline_missing_preprocessing_parameters(curr_active_pipeline)
            print(f'were pipeline preprocessing parameters missing and updated?: {was_updated}')

            ## BUG 2023-05-25 - Found ERROR for a loaded pipeline where for some reason the filtered_contexts[long_epoch_name]'s actual context was the same as the short maze ('...maze2'). Unsure how this happened.
            was_updated = was_updated or cls._post_fix_filtered_contexts(curr_active_pipeline) #TODO 2024-11-01 19:39: - [ ] This is where things go amiss it seems
            needs_global_recompute = was_updated # preprocessing-parameter / filtered-context fixes change computation inputs

            # long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()
            # long_epoch_context, short_epoch_context, global_epoch_context = [curr_active_pipeline.filtered_contexts[a_name] for a_name in (long_epoch_name, short_epoch_name, global_epoch_name)]
            # assert long_epoch_context.filter_name == long_epoch_name, f"long_epoch_context.filter_name: {long_epoch_context.filter_name} != long_epoch_name: {long_epoch_name}"
            # if long_epoch_context.filter_name != long_epoch_name:
            #     print(f"WARNING: filtered_contexts[long_epoch_name]'s actual context name is incorrect. \n\tlong_epoch_context.filter_name: {long_epoch_context.filter_name} != long_epoch_name: {long_epoch_name}\n\tUpdating it. (THIS IS A HACK)")
            #     # fix it if broken
            #     # long_epoch_context.filter_name = long_epoch_name
            #     # was_updated = True
            #     raise NotImplementedError("2023-11-29 - This shouldn't happen since we previously called `cls._post_fix_filtered_contexts(curr_active_pipeline)`!!")
            

            ## call `PostHocPipelineFixup.FINAL_UPDATE_ALL(...)`'s fixup function:
            did_fixup_any_change, did_fixup_computation_affecting_change = PostHocPipelineFixup.FINAL_UPDATE_ALL(curr_active_pipeline, force_recompute=False, is_dry_run=False)
            was_updated = was_updated or did_fixup_any_change
            needs_global_recompute = needs_global_recompute or did_fixup_computation_affecting_change # metadata-only fixups (basepaths, non-PBE epoch tables) require a re-save but NOT a global recompute
        else:
            ## Bapun-type session
            # 2023-05-24 - Adds the previously missing `sess.config.preprocessing_parameters` to each session (filtered and base) in the pipeline.
            was_updated = cls._update_pipeline_missing_preprocessing_parameters(curr_active_pipeline)
            print(f'were pipeline preprocessing parameters missing and updated?: {was_updated}')

            ## BUG 2023-05-25 - Found ERROR for a loaded pipeline where for some reason the filtered_contexts[long_epoch_name]'s actual context was the same as the short maze ('...maze2'). Unsure how this happened.
            was_updated = was_updated or cls._post_fix_filtered_contexts(curr_active_pipeline) #TODO 2024-11-01 19:39: - [ ] This is where things go amiss it seems
            needs_global_recompute = was_updated



        ## Add `curr_active_pipeline.global_computation_results.computation_config` as needed:
        if curr_active_pipeline.global_computation_results.computation_config is None:
            print('global_computation_results.computation_config is None! Making new one!')
            curr_active_pipeline.global_computation_results.computation_config = ComputationKWargParameters.init_from_pipeline(curr_active_pipeline=curr_active_pipeline)
            print(f'\tdone. Pipeline needs resave!')
            was_updated = was_updated | True

        return was_updated, needs_global_recompute

    
    # Plotting/Figures Helpers ___________________________________________________________________________________________ #
    @function_attributes(short_name=None, tags=['MAIN', 'figures', 'batch'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-07-02 09:29', related_items=[])
    def try_complete_figure_generation_to_file(self, curr_active_pipeline, enable_default_wandb_plots=False):
        if not curr_active_pipeline.is_kdiba_session():
            ## Non-KDiba session
            #TODO 2026-06-20 07:10: - [ ] All non-KDiba sessions assumed to be Bapun
            from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import BapunBatchHelpers

            # print(f'\tskipping main_complete_figure_generations for non-kdiba session (format_name: {curr_active_pipeline.active_sess_config.format_name})')
            print(f'\ttrying main_complete_figure_generations for non-kdiba session (format_name: {curr_active_pipeline.active_sess_config.format_name})...')

            try:
                ## To file only:
                with matplotlib_file_only():
                    # Perform non-interactive Matplotlib operations with 'AGG' backend
                    # main_complete_figure_generations(curr_active_pipeline, enable_default_wandb_plots=enable_default_wandb_plots, save_figures_only=True, save_figure=True, )
                    _rendering_out_dict = BapunBatchHelpers.run_all_rendering(curr_active_pipeline=curr_active_pipeline, save_figures_only=True)

                # IF thst's done, clear all the plots:
                # from matplotlib import pyplot as plt
                # plt.close('all') # this takes care of the matplotlib-backed figures.
                curr_active_pipeline.clear_display_outputs()
                curr_active_pipeline.clear_registered_output_files()
                return True # completed successfully (without raising an error at least).

            except Exception as e:
                exception_info = sys.exc_info()
                e = CapturedException(e, exception_info)
                print(f'\tmain_complete_figure_generations failed with exception: {e}')
                if self.fail_on_exception:
                    raise e.exc

                return False


            # return False

        else:
            ## KDiba-specific session:
            try:
                ## To file only:
                with matplotlib_file_only():
                    # Perform non-interactive Matplotlib operations with 'AGG' backend
                    # wandb_logger = batch_perform_all_plots(curr_active_pipeline, enable_wandb=True, wandb_logger=None)
                    main_complete_figure_generations(curr_active_pipeline, enable_default_wandb_plots=enable_default_wandb_plots, save_figures_only=True, save_figure=True, )

                # IF thst's done, clear all the plots:
                # from matplotlib import pyplot as plt
                # plt.close('all') # this takes care of the matplotlib-backed figures.
                curr_active_pipeline.clear_display_outputs()
                curr_active_pipeline.clear_registered_output_files()
                return True # completed successfully (without raising an error at least).

            except Exception as e:
                exception_info = sys.exc_info()
                e = CapturedException(e, exception_info)
                print(f'main_complete_figure_generations failed with exception: {e}')
                if self.fail_on_exception:
                    raise e.exc

                return False


    def try_output_neruon_identity_table_to_File(self, file_path, curr_active_pipeline):
        try:
            session_context = curr_active_pipeline.get_session_context()
            session_group_key: str = "/" + session_context.get_description(separator="/", include_property_names=False) # 'kdiba/gor01/one/2006-6-08_14-26-15'
            session_uid: str = session_context.get_description(separator="|", include_property_names=False)

            AcrossSessionsResults.build_neuron_identity_table_to_hdf(file_path, key=session_group_key, spikes_df=curr_active_pipeline.sess.spikes_df, session_uid=session_uid)
            return True # completed successfully

        except Exception as e:
            exception_info = sys.exc_info()
            e = CapturedException(e, exception_info)
            print(f'try_output_neruon_identity_table_to_File failed with exception: {e}')
            # raise e
            return False


    def _try_save_global_computations_if_needed(self, curr_active_pipeline, curr_session_context, newly_computed_values):
        if (len(newly_computed_values) > 0):
            print(f'newly_computed_values: {newly_computed_values}. Saving global results...')
            if (self.saving_mode.value == 'skip_saving') and (self.global_computations_options.should_save == SavingOptions.NEVER):
                print(f'WARNING: supposed to skip_saving because of self.saving_mode: {self.saving_mode} but supposedly has new global results! Figure out if these are actually new.')
            elif (self.saving_mode.value == 'skip_saving'):
                print(f'saving_mode is SKIP_SAVING (local pickle skipped); still saving global results because global_computations_options.should_save == {self.global_computations_options.should_save}')
            if self.global_computations_options.should_save != SavingOptions.NEVER:
                try:
                    # curr_active_pipeline.global_computation_results.persist_time = datetime.now()
                    # Try to write out the global computation function results:
                    # curr_active_pipeline.save_global_computation_results()
                    an_override_save_path = (self.global_computations_options.override_output_file or self.global_computations_options.override_file)
                    if an_override_save_path is not None:
                        curr_active_pipeline.save_global_computation_results(override_global_pickle_path=an_override_save_path)
                    else:
                        curr_active_pipeline.save_global_computation_results()
                except Exception as e:
                    print(f'\n\n!!WARNING!!: saving the global results threw the exception: {e}')
                    print(f'\tthe global results are currently unsaved! proceed with caution and save as soon as you can!\n\n\n')
                    if self.fail_on_exception:
                        raise e.exc
            else:
                print(f'\n\n!!WARNING!!: self.global_computations_options.should_save == SavingOptions.NEVER, so the global results are unsaved!')
        else:
            print(f'no changes in global results.')
            if self.global_computations_options.should_save == SavingOptions.ALWAYS:
                print(f'Saving mode == ALWAYS so trying to save despite no changes.')
                try:
                    # curr_active_pipeline.global_computation_results.persist_time = datetime.now()
                    # Try to write out the global computation function results:
                    an_override_save_path = (self.global_computations_options.override_output_file or self.global_computations_options.override_file)
                    if an_override_save_path is not None:
                        curr_active_pipeline.save_global_computation_results(override_global_pickle_path=an_override_save_path)
                    else:
                        curr_active_pipeline.save_global_computation_results()
                except Exception as e:
                    print(f'\n\n!!WARNING!!: saving the global results threw the exception: {e}')
                    if self.fail_on_exception:
                        raise e.exc


    @classmethod
    def _writeback_batch_tbin_override_to_computation_config(cls, curr_active_pipeline, force_recompute_override_computation_kwargs_dict: Optional[Dict]) -> bool:
        """ Write the batch `--tbin` laps/ripple sizes onto stored `computation_config` only after `DirectionalMergedDecoders` already matches those override bins.

        Temporary override recomputes (tbin sweeps, one-off `perform_specific_computation` kwargs) do not use this path and must not overwrite stored bins.
        Skip writeback when `DirectionalMergedDecoders` is missing or still at another bin, including a loaded global pickle whose results were computed elsewhere.
        """
        if not force_recompute_override_computation_kwargs_dict:
            return False

        merged_kwargs = force_recompute_override_computation_kwargs_dict.get('merged_directional_placefields', None)
        if not merged_kwargs:
            return False

        laps_decoding_time_bin_size = merged_kwargs.get('laps_decoding_time_bin_size', None)
        ripple_decoding_time_bin_size = merged_kwargs.get('ripple_decoding_time_bin_size', None)
        if (laps_decoding_time_bin_size is None) and (ripple_decoding_time_bin_size is None):
            return False

        global_computation_results = getattr(curr_active_pipeline, 'global_computation_results', None)
        if global_computation_results is None:
            return False

        computed_data = getattr(global_computation_results, 'computed_data', None)
        if computed_data is None:
            return False

        directional_merged_decoders_result = computed_data.get('DirectionalMergedDecoders', None) if hasattr(computed_data, 'get') else getattr(computed_data, 'DirectionalMergedDecoders', None)
        if directional_merged_decoders_result is None:
            return False

        try:
            computed_laps_decoding_time_bin_size = directional_merged_decoders_result.laps_decoding_time_bin_size
            computed_ripple_decoding_time_bin_size = directional_merged_decoders_result.ripple_decoding_time_bin_size
        except Exception:
            return False

        if (laps_decoding_time_bin_size is not None) and ((computed_laps_decoding_time_bin_size is None) or (float(computed_laps_decoding_time_bin_size) != float(laps_decoding_time_bin_size))):
            return False
        if (ripple_decoding_time_bin_size is not None) and ((computed_ripple_decoding_time_bin_size is None) or (float(computed_ripple_decoding_time_bin_size) != float(ripple_decoding_time_bin_size))):
            return False

        computation_config = getattr(global_computation_results, 'computation_config', None)
        merged_params = getattr(computation_config, 'merged_directional_placefields', None) if computation_config is not None else None
        if merged_params is None:
            return False

        did_change: bool = False
        stored_laps_decoding_time_bin_size = getattr(merged_params, 'laps_decoding_time_bin_size', None)
        stored_ripple_decoding_time_bin_size = getattr(merged_params, 'ripple_decoding_time_bin_size', None)
        if (laps_decoding_time_bin_size is not None) and ((stored_laps_decoding_time_bin_size is None) or (float(stored_laps_decoding_time_bin_size) != float(laps_decoding_time_bin_size))):
            merged_params.laps_decoding_time_bin_size = float(laps_decoding_time_bin_size)
            did_change = True
        if (ripple_decoding_time_bin_size is not None) and ((stored_ripple_decoding_time_bin_size is None) or (float(stored_ripple_decoding_time_bin_size) != float(ripple_decoding_time_bin_size))):
            merged_params.ripple_decoding_time_bin_size = float(ripple_decoding_time_bin_size)
            did_change = True
        if did_change:
            print(f'wrote batch tbin override onto computation_config.merged_directional_placefields after matching DirectionalMergedDecoders: laps_decoding_time_bin_size={merged_params.laps_decoding_time_bin_size}, ripple_decoding_time_bin_size={merged_params.ripple_decoding_time_bin_size}')
        return did_change


    @classmethod
    def _get_pipeline_computed_data_item(cls, curr_active_pipeline, computed_data_key: str):
        """ Return `global_computation_results.computed_data[computed_data_key]` when present. """
        global_computation_results = getattr(curr_active_pipeline, 'global_computation_results', None)
        if global_computation_results is None:
            return None

        computed_data = getattr(global_computation_results, 'computed_data', None)
        if computed_data is None:
            return None

        if hasattr(computed_data, 'get'):
            return computed_data.get(computed_data_key, None)
        return getattr(computed_data, computed_data_key, None)


    @classmethod
    def _values_match_for_writeback(cls, computed_value, override_value) -> bool:
        """ Compare a live result value with a batch override value for post-match writeback. """
        if (computed_value is None) or (override_value is None):
            return False
        if isinstance(override_value, (list, tuple)) or isinstance(computed_value, (list, tuple)):
            try:
                return list(computed_value) == list(override_value)
            except Exception:
                return False
        if isinstance(override_value, bool) or isinstance(computed_value, bool):
            return bool(computed_value) == bool(override_value)
        try:
            return float(computed_value) == float(override_value)
        except (TypeError, ValueError):
            return computed_value == override_value


    @classmethod
    def _write_matching_override_fields_onto_params(cls, stored_params, override_kwargs: Optional[Dict], field_names: List[str], float_field_names: Optional[List[str]] = None, bool_field_names: Optional[List[str]] = None, int_field_names: Optional[List[str]] = None) -> bool:
        """ Copy present override fields onto a stored `computation_config` parameter object. Returns True if any stored value changed. """
        if (stored_params is None) or (not override_kwargs):
            return False

        float_field_names = float_field_names or []
        bool_field_names = bool_field_names or []
        int_field_names = int_field_names or []
        did_change: bool = False
        for field_name in field_names:
            if field_name not in override_kwargs:
                continue
            override_value = override_kwargs.get(field_name, None)
            if override_value is None:
                continue
            if field_name in float_field_names:
                override_value = float(override_value)
            elif field_name in bool_field_names:
                override_value = bool(override_value)
            elif field_name in int_field_names:
                override_value = int(override_value)
            elif isinstance(override_value, list):
                override_value = list(override_value)
            if getattr(stored_params, field_name, None) != override_value:
                setattr(stored_params, field_name, override_value)
                did_change = True
        ## END for field_name in field_names...

        return did_change


    @classmethod
    def _writeback_batch_overrides_to_computation_config(cls, curr_active_pipeline, force_recompute_override_computation_kwargs_dict: Optional[Dict]) -> bool:
        """ Write canonical batch override fields onto stored `computation_config` only after each group's live result already matches.

        Temporary override recomputes (tbin sweeps, one-off `perform_specific_computation` kwargs) do not use this path.
        A later failure still writes any group whose own result already matches. Run-control flags are not written.
        """
        did_change: bool = bool(cls._writeback_batch_tbin_override_to_computation_config(curr_active_pipeline, force_recompute_override_computation_kwargs_dict))
        if not force_recompute_override_computation_kwargs_dict:
            return did_change

        computation_config = getattr(getattr(curr_active_pipeline, 'global_computation_results', None), 'computation_config', None)
        if computation_config is None:
            return did_change

        non_pbe_kwargs = force_recompute_override_computation_kwargs_dict.get('non_PBE_epochs_results', None) or force_recompute_override_computation_kwargs_dict.get('non_pbe_epochs_results', None)
        if non_pbe_kwargs:
            epoch_computations_result = cls._get_pipeline_computed_data_item(curr_active_pipeline, 'EpochComputations')
            non_pbe_result_matches: bool = epoch_computations_result is not None
            if non_pbe_result_matches and (non_pbe_kwargs.get('epochs_decoding_time_bin_size', None) is not None):
                non_pbe_result_matches = cls._values_match_for_writeback(getattr(epoch_computations_result, 'epochs_decoding_time_bin_size', None), non_pbe_kwargs.get('epochs_decoding_time_bin_size'))
            if non_pbe_result_matches and (non_pbe_kwargs.get('training_data_portion', None) is not None):
                non_pbe_result_matches = cls._values_match_for_writeback(getattr(epoch_computations_result, 'training_data_portion', None), non_pbe_kwargs.get('training_data_portion'))
            if non_pbe_result_matches and (non_pbe_kwargs.get('frame_divide_bin_size', None) is not None):
                non_pbe_result_matches = cls._values_match_for_writeback(getattr(epoch_computations_result, 'frame_divide_bin_size', None), non_pbe_kwargs.get('frame_divide_bin_size'))
            if non_pbe_result_matches and (non_pbe_kwargs.get('compute_1D', None) is True) and (getattr(epoch_computations_result, 'results1D', None) is None):
                non_pbe_result_matches = False
            if non_pbe_result_matches:
                if cls._write_matching_override_fields_onto_params(getattr(computation_config, 'non_pbe_epochs_results', None), non_pbe_kwargs, field_names=['epochs_decoding_time_bin_size', 'training_data_portion', 'frame_divide_bin_size', 'compute_1D', 'compute_2D', 'skip_training_test_split'], float_field_names=['epochs_decoding_time_bin_size', 'training_data_portion', 'frame_divide_bin_size'], bool_field_names=['compute_1D', 'compute_2D', 'skip_training_test_split']):
                    did_change = True
                    print(f'wrote batch override onto computation_config.non_pbe_epochs_results after matching EpochComputations')
            ## END if non_pbe_result_matches...
        ## END if non_pbe_kwargs...

        rank_order_kwargs = force_recompute_override_computation_kwargs_dict.get('rank_order_shuffle_analysis', None)
        if rank_order_kwargs:
            rank_order_result = cls._get_pipeline_computed_data_item(curr_active_pipeline, 'RankOrder')
            rank_order_result_matches: bool = rank_order_result is not None
            if rank_order_result_matches and (rank_order_kwargs.get('minimum_inclusion_fr_Hz', None) is not None):
                rank_order_result_matches = cls._values_match_for_writeback(getattr(rank_order_result, 'minimum_inclusion_fr_Hz', None), rank_order_kwargs.get('minimum_inclusion_fr_Hz'))
            if rank_order_result_matches and (rank_order_kwargs.get('included_qclu_values', None) is not None):
                rank_order_result_matches = cls._values_match_for_writeback(getattr(rank_order_result, 'included_qclu_values', None), rank_order_kwargs.get('included_qclu_values'))
            if rank_order_result_matches and (rank_order_kwargs.get('skip_laps', None) is False):
                rank_order_result_matches = (getattr(rank_order_result, 'LR_laps', None) is not None) or (getattr(rank_order_result, 'laps_most_likely_result_tuple', None) is not None)
            if rank_order_result_matches:
                if cls._write_matching_override_fields_onto_params(getattr(computation_config, 'rank_order_shuffle_analysis', None), rank_order_kwargs, field_names=['num_shuffles', 'minimum_inclusion_fr_Hz', 'included_qclu_values', 'skip_laps'], float_field_names=['minimum_inclusion_fr_Hz'], bool_field_names=['skip_laps'], int_field_names=['num_shuffles']):
                    did_change = True
                    print(f'wrote batch override onto computation_config.rank_order_shuffle_analysis after matching RankOrder')
            ## END if rank_order_result_matches...
        ## END if rank_order_kwargs...

        epoch_score_kwargs = force_recompute_override_computation_kwargs_dict.get('epoch_score_shuffle_analysis', None) or force_recompute_override_computation_kwargs_dict.get('wcorr_shuffle_analysis', None)
        if epoch_score_kwargs:
            sequence_based_result = cls._get_pipeline_computed_data_item(curr_active_pipeline, 'SequenceBased')
            wcorr_ripple_shuffle = getattr(sequence_based_result, 'wcorr_ripple_shuffle', None) if sequence_based_result is not None else None
            epoch_score_result_matches: bool = wcorr_ripple_shuffle is not None
            if epoch_score_result_matches and (epoch_score_kwargs.get('num_shuffles', None) is not None):
                epoch_score_result_matches = int(getattr(wcorr_ripple_shuffle, 'n_completed_shuffles', 0) or 0) >= int(epoch_score_kwargs.get('num_shuffles'))
            if epoch_score_result_matches and (epoch_score_kwargs.get('enable_heuristic_shuffle_scoring', None) is not None):
                epoch_score_result_matches = cls._values_match_for_writeback(getattr(wcorr_ripple_shuffle, 'enable_heuristic_shuffle_scoring', None), epoch_score_kwargs.get('enable_heuristic_shuffle_scoring'))
            if epoch_score_result_matches and (epoch_score_kwargs.get('enable_radon_shuffle_scoring', None) is not None):
                epoch_score_result_matches = cls._values_match_for_writeback(getattr(wcorr_ripple_shuffle, 'enable_radon_shuffle_scoring', None), epoch_score_kwargs.get('enable_radon_shuffle_scoring'))
            if epoch_score_result_matches:
                if cls._write_matching_override_fields_onto_params(getattr(computation_config, 'wcorr_shuffle_analysis', None), epoch_score_kwargs, field_names=['num_shuffles', 'enable_heuristic_shuffle_scoring', 'enable_radon_shuffle_scoring'], bool_field_names=['enable_heuristic_shuffle_scoring', 'enable_radon_shuffle_scoring'], int_field_names=['num_shuffles']):
                    did_change = True
                    print(f'wrote batch override onto computation_config.wcorr_shuffle_analysis after matching SequenceBased epoch-score shuffles')
            ## END if epoch_score_result_matches...
        ## END if epoch_score_kwargs...

        evaluate_epochs_kwargs = force_recompute_override_computation_kwargs_dict.get('directional_decoders_evaluate_epochs', None)
        if evaluate_epochs_kwargs:
            evaluate_epochs_result = cls._get_pipeline_computed_data_item(curr_active_pipeline, 'DirectionalDecodersEpochsEvaluations')
            evaluate_epochs_result_matches: bool = evaluate_epochs_result is not None
            if evaluate_epochs_result_matches and (evaluate_epochs_kwargs.get('should_skip_radon_transform', None) is False):
                laps_radon_dict = getattr(evaluate_epochs_result, 'decoder_laps_radon_transform_df_dict', None)
                ripple_radon_dict = getattr(evaluate_epochs_result, 'decoder_ripple_radon_transform_df_dict', None)
                evaluate_epochs_result_matches = (laps_radon_dict is not None) and (ripple_radon_dict is not None) and (len(laps_radon_dict) > 0) and (len(ripple_radon_dict) > 0)
            if evaluate_epochs_result_matches:
                if cls._write_matching_override_fields_onto_params(getattr(computation_config, 'directional_decoders_evaluate_epochs', None), evaluate_epochs_kwargs, field_names=['should_skip_radon_transform'], bool_field_names=['should_skip_radon_transform']):
                    did_change = True
                    print(f'wrote batch override onto computation_config.directional_decoders_evaluate_epochs after matching DirectionalDecodersEpochsEvaluations')
            ## END if evaluate_epochs_result_matches...
        ## END if evaluate_epochs_kwargs...

        train_test_kwargs = force_recompute_override_computation_kwargs_dict.get('directional_train_test_split', None)
        if train_test_kwargs:
            if cls._writeback_train_test_split_overrides_to_computation_config(curr_active_pipeline, train_test_kwargs):
                did_change = True
        ## END if train_test_kwargs...

        return did_change


    @classmethod
    def _writeback_train_test_split_overrides_to_computation_config(cls, curr_active_pipeline, train_test_kwargs: Optional[Dict]) -> bool:
        """ Write stored `directional_train_test_split` fields only after live `TrainTestSplit` matches the override. """
        if not train_test_kwargs:
            return False

        train_test_result = cls._get_pipeline_computed_data_item(curr_active_pipeline, 'TrainTestSplit')
        if train_test_result is None:
            return False

        train_test_result_matches: bool = True
        if train_test_kwargs.get('laps_decoding_time_bin_size', None) is not None:
            train_test_result_matches = cls._values_match_for_writeback(getattr(train_test_result, 'laps_decoding_time_bin_size', None), train_test_kwargs.get('laps_decoding_time_bin_size'))
        if train_test_result_matches and (train_test_kwargs.get('should_filter_inactive_bins_before_split', None) is not None) and (getattr(train_test_result, 'should_filter_inactive_bins_before_split', None) is not None):
            train_test_result_matches = cls._values_match_for_writeback(getattr(train_test_result, 'should_filter_inactive_bins_before_split', None), train_test_kwargs.get('should_filter_inactive_bins_before_split'))
        if train_test_result_matches and (train_test_kwargs.get('min_num_spikes_per_bin_to_be_considered_active', None) is not None) and (getattr(train_test_result, 'min_num_spikes_per_bin_to_be_considered_active', None) is not None):
            train_test_result_matches = cls._values_match_for_writeback(getattr(train_test_result, 'min_num_spikes_per_bin_to_be_considered_active', None), train_test_kwargs.get('min_num_spikes_per_bin_to_be_considered_active'))
        if train_test_result_matches and (train_test_kwargs.get('min_num_unique_active_neurons_per_time_bin', None) is not None) and (getattr(train_test_result, 'min_num_unique_active_neurons_per_time_bin', None) is not None):
            train_test_result_matches = cls._values_match_for_writeback(getattr(train_test_result, 'min_num_unique_active_neurons_per_time_bin', None), train_test_kwargs.get('min_num_unique_active_neurons_per_time_bin'))
        if train_test_result_matches and (train_test_kwargs.get('training_data_portion', None) is not None) and (getattr(train_test_result, 'training_data_portion', None) is not None):
            train_test_result_matches = cls._values_match_for_writeback(getattr(train_test_result, 'training_data_portion', None), train_test_kwargs.get('training_data_portion'))
        if train_test_result_matches and (train_test_kwargs.get('train_test_full_lap', None) is not None) and (getattr(train_test_result, 'train_test_full_lap', None) is not None):
            train_test_result_matches = cls._values_match_for_writeback(getattr(train_test_result, 'train_test_full_lap', None), train_test_kwargs.get('train_test_full_lap'))
        if not train_test_result_matches:
            return False

        computation_config = getattr(getattr(curr_active_pipeline, 'global_computation_results', None), 'computation_config', None)
        did_change: bool = cls._write_matching_override_fields_onto_params(getattr(computation_config, 'directional_train_test_split', None) if computation_config is not None else None, train_test_kwargs, field_names=['laps_decoding_time_bin_size', 'should_filter_inactive_bins_before_split', 'min_num_spikes_per_bin_to_be_considered_active', 'min_num_unique_active_neurons_per_time_bin', 'training_data_portion', 'train_test_full_lap'], float_field_names=['laps_decoding_time_bin_size', 'training_data_portion'], bool_field_names=['should_filter_inactive_bins_before_split', 'train_test_full_lap'], int_field_names=['min_num_spikes_per_bin_to_be_considered_active', 'min_num_unique_active_neurons_per_time_bin'])
        if did_change:
            print(f'wrote batch override onto computation_config.directional_train_test_split after matching TrainTestSplit')
        return did_change


    @classmethod
    def _writeback_pbe_flickering_overrides_to_computation_config(cls, curr_active_pipeline, flickering_kwargs: Optional[Dict]) -> bool:
        """ Write stored `pbe_flickering_analysis` fields only after live `PBEFlickering` matches the requested bin and thresholds. """
        if not flickering_kwargs:
            return False

        flickering_result = cls._get_pipeline_computed_data_item(curr_active_pipeline, 'PBEFlickering')
        if flickering_result is None:
            return False

        flickering_result_matches: bool = True
        if flickering_kwargs.get('decoding_time_bin_size', None) is not None:
            flickering_result_matches = cls._values_match_for_writeback(getattr(flickering_result, 'decoding_time_bin_size', None), flickering_kwargs.get('decoding_time_bin_size'))
        if flickering_result_matches and (flickering_kwargs.get('conf_thresh', None) is not None):
            flickering_result_matches = cls._values_match_for_writeback(getattr(flickering_result, 'conf_thresh', None), flickering_kwargs.get('conf_thresh'))
        if flickering_result_matches and (flickering_kwargs.get('strict_conf_thresh', None) is not None):
            flickering_result_matches = cls._values_match_for_writeback(getattr(flickering_result, 'strict_conf_thresh', None), flickering_kwargs.get('strict_conf_thresh'))
        if not flickering_result_matches:
            return False

        computation_config = getattr(getattr(curr_active_pipeline, 'global_computation_results', None), 'computation_config', None)
        did_change: bool = cls._write_matching_override_fields_onto_params(getattr(computation_config, 'pbe_flickering_analysis', None) if computation_config is not None else None, flickering_kwargs, field_names=['decoding_time_bin_size', 'conf_thresh', 'strict_conf_thresh', 'min_num_unique_active_neurons_per_time_bin', 'min_num_spikes_per_bin', 'min_valid_bins', 'num_within_shuffles', 'num_pool_shuffles', 'num_neuron_id_shuffles', 'include_laps_control'], float_field_names=['decoding_time_bin_size', 'conf_thresh', 'strict_conf_thresh'], bool_field_names=['include_laps_control'], int_field_names=['min_num_unique_active_neurons_per_time_bin', 'min_num_spikes_per_bin', 'min_valid_bins', 'num_within_shuffles', 'num_pool_shuffles', 'num_neuron_id_shuffles'])
        if did_change:
            print(f'wrote batch override onto computation_config.pbe_flickering_analysis after matching PBEFlickering')
        return did_change


    def try_compute_global_computations_if_needed(self, curr_active_pipeline, curr_session_context):
        """ tries to load/compute the global computations if needed depending on the self.global_computations_options specifications.

        Updates the passed `curr_active_pipeline` pipeline object.

        If computations are loaded, they are loaded via `curr_active_pipeline.load_pickled_global_computation_results(...)`
        If computations are needed, they are performed with the `batch_extended_computations(...)` function.


        If `.global_computations_options.should_compute` then computations will be tried and saved out as needed. If an error occurs, those will not be saved.

        """
        from pyphoplacecellanalysis.General.Model.SpecificComputationParameterTypes import ComputationKWargParameters
        
        # self.session_computations_options.override_output_file
        # self.global_computations_options.override_file

        newly_computed_values = []
        if self.global_computations_options.should_load:
            if not self.force_global_recompute: # not just force_reload, needs to recompute whenever the computation fails.
                try:
                    curr_active_pipeline.load_pickled_global_computation_results(override_global_computation_results_pickle_path=self.global_computations_options.override_file)
                except Exception as e:
                    exception_info = sys.exc_info()
                    e = CapturedException(e, exception_info)
                    print(f'cannot load global results: {e}')
                    if self.fail_on_exception:
                        raise e.exc

        # 2023-10-03 - Temporarily override the existing
        ## Add 2024-10-07 - `curr_active_pipeline.global_computation_results.computation_config` as needed:
        needs_build_global_computation_config: bool = True

        if curr_active_pipeline.global_computation_results.computation_config is None:
            # Create a DynamicContainer-backed computation_config
            # print(f'_perform_long_short_instantaneous_spike_rate_groups_analysis is lacking a required computation config parameter! creating a new curr_active_pipeline.global_computation_results.computation_config')
            # curr_active_pipeline.global_computation_results.computation_config = DynamicContainer(instantaneous_time_bin_size_seconds=0.01)
            needs_build_global_computation_config = True
        else:
            print(f'have an existing `global_computation_results.computation_config`: {curr_active_pipeline.global_computation_results.computation_config}')
            if isinstance(curr_active_pipeline.global_computation_results.computation_config, ComputationKWargParameters):
               needs_build_global_computation_config = False ## it is okay
            else:
                 needs_build_global_computation_config = True

            # if curr_active_pipeline.global_computation_results.computation_config.instantaneous_time_bin_size_seconds is None:
            #     print(f'\t curr_active_pipeline.global_computation_results.computation_config.instantaneous_time_bin_size_seconds is None, overriding with 0.01')
            #     curr_active_pipeline.global_computation_results.computation_config.instantaneous_time_bin_size_seconds = 0.01

        if needs_build_global_computation_config:
            print('global_computation_results.computation_config is None! Making new one!')
            curr_active_pipeline.global_computation_results.computation_config = ComputationKWargParameters.init_from_pipeline(curr_active_pipeline=curr_active_pipeline)
            print(f'\tdone. Pipeline needs resave!')

        ## Loaded results that already match the override can repair stale stored bins before later filename generation. A mismatched loaded result is left unchanged so compute/skip checks still see the old stored bins.
        if self._writeback_batch_overrides_to_computation_config(curr_active_pipeline, self.force_recompute_override_computation_kwargs_dict):
            newly_computed_values.append(('computation_config_writeback', 'global'))

        if self.global_computations_options.should_save == SavingOptions.ALWAYS:
            assert self.global_computations_options.should_compute, f"currently  SavingOptions.ALWAYS requires that self.global_computations_options.should_compute == True also but this is not the case!"


        # Computation ________________________________________________________________________________________________________ #
        if self.global_computations_options.should_compute:
            if self.apply_track_body_aclu_filter:
                from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import determine_good_aclus_by_track_body_prop, apply_included_aclus_filter_to_pipeline
                included_aclus = determine_good_aclus_by_track_body_prop(curr_active_pipeline, minimum_inclusion_fr_Hz=self.track_body_filter_minimum_inclusion_fr_Hz, included_qclu_values=self.track_body_filter_included_qclu_values)
                apply_included_aclus_filter_to_pipeline(curr_active_pipeline, included_aclus=included_aclus, debug_print=True)

            # build computation functions to compute list:
            active_extended_computations_include_includelist = deepcopy(self.extended_computations_include_includelist)
            is_kdiba_session: bool = curr_active_pipeline.is_kdiba_session()
            batch_extended_fail_on_exception: bool = True
            if not is_kdiba_session:
                dropped_kdiba_only_computations = [a_name for a_name in active_extended_computations_include_includelist if a_name in _KDIBA_ONLY_EXTENDED_COMPUTATIONS]
                if len(dropped_kdiba_only_computations) > 0:
                    print(f'\tskipping kdiba-only extended computations for non-kdiba session: {dropped_kdiba_only_computations}')
                active_extended_computations_include_includelist = [a_name for a_name in active_extended_computations_include_includelist if a_name not in _KDIBA_ONLY_EXTENDED_COMPUTATIONS]
                batch_extended_fail_on_exception = False
            force_recompute_override_computations_includelist = self.force_recompute_override_computations_includelist or []
            force_recompute_override_computation_kwargs_dict = self.force_recompute_override_computation_kwargs_dict or {} # #TODO 2024-10-30 08:35: - [ ] is `force_recompute_override_computation_kwargs_dict` actually only used when forcing a recompute, or does passing it when it's the same as the already computed values force it to recompute? It seems to force it to recompute
            # ## #TODO 2024-11-06 14:21: - [ ] I think we should use `batch_evaluate_required_computations` instead of `batch_extended_computations` to avoid forcing recomputations.
            # needs_computation_output_dict, valid_computed_results_output_list, remaining_include_function_names = batch_evaluate_required_computations(curr_active_pipeline, include_includelist=active_extended_computations_include_includelist, include_global_functions=True, fail_on_exception=False, progress_print=True,
            #                                         force_recompute=self.force_global_recompute, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, debug_print=False)
            
            try:
                # # 2023-01-* - Call extended computations to build `_display_short_long_firing_rate_index_comparison` figures:
                with ExceptionPrintingContext(suppress=(not self.fail_on_exception)):
                    curr_active_pipeline.reload_default_computation_functions()
                    #TODO 2024-11-06 13:44: - [ ] `force_recompute_override_computations_includelist` is actually comming in with the specified override (when I was just trying to override the parameters)`
                    newly_computed_values += batch_extended_computations(curr_active_pipeline, include_includelist=active_extended_computations_include_includelist, include_global_functions=True, fail_on_exception=batch_extended_fail_on_exception, progress_print=True, # #TODO 2024-11-01 19:33: - [ ] self.force_recompute is True for some reason!?!
                                                                        force_recompute=self.force_global_recompute, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist,
                                                                        computation_kwargs_dict=force_recompute_override_computation_kwargs_dict, debug_print=False)
                    #TODO 2023-07-11 19:20: - [ ] We want to save the global results if they are computed, but we don't want them to be needlessly written to disk even when they aren't changed.
                ## Canonical batch overrides are persisted onto stored config only after each group's live result already matches.
                if self._writeback_batch_overrides_to_computation_config(curr_active_pipeline, self.force_recompute_override_computation_kwargs_dict):
                    newly_computed_values.append(('computation_config_writeback', 'global'))
                return newly_computed_values # return the list of newly computed values

            except Exception as e:
                ## TODO: catch/log saving error and indicate that it isn't saved.
                exception_info = sys.exc_info()
                ## Later failures (e.g. spatial_subsequence_extraction) still write back any group whose own result already matches the override.
                if self._writeback_batch_overrides_to_computation_config(curr_active_pipeline, self.force_recompute_override_computation_kwargs_dict):
                    newly_computed_values.append(('computation_config_writeback', 'global'))
                e = CapturedException(e, exception_info)
                print(f'ERROR perform `batch_extended_computations` or saving GLOBAL COMPUTATION RESULTS for pipeline of curr_session_context: "{curr_session_context}". error: {e}')
                if self.fail_on_exception:
                    raise e.exc

        return newly_computed_values # return


    def try_export_pipeline_hdf5_if_needed(self, curr_active_pipeline, curr_session_context) -> Tuple[Optional[Path], Optional[CapturedException]]:
        """ Export the pipeline's HDF5 as 'pipeline_results.h5' """
        hdf5_output_path: Path = curr_active_pipeline.get_output_path().joinpath('pipeline_results.h5').resolve()
        print(f'pipeline hdf5_output_path: {hdf5_output_path}')
        e = None
        # Only get files newer than date
        skip_overwriting_files_newer_than_specified:bool = False

        newest_file_to_overwrite_date = datetime.now() - timedelta(days=1) # don't overwrite any files more recent than 1 day ago
        can_skip_if_allowed: bool = (hdf5_output_path.exists() and (FilesystemMetadata.get_last_modified_time(hdf5_output_path)<=newest_file_to_overwrite_date))
        if (not skip_overwriting_files_newer_than_specified) or (not can_skip_if_allowed):
            # if skipping is disabled OR skipping is enabled but it's not valid to skip, overwrite.
            # file is folder than the date to overwrite, so overwrite it
            print(f'OVERWRITING (or writing) the file {hdf5_output_path}!')
            try:
                curr_active_pipeline.export_pipeline_to_h5()
                return (hdf5_output_path, None)
            except Exception as e:
                exception_info = sys.exc_info()
                e = CapturedException(e, exception_info)
                print(f"ERROR: encountered exception {e} while trying to build the session HDF output for {curr_session_context}")
                if self.fail_on_exception:
                    raise e.exc
                hdf5_output_path = None # set to None because it failed.
                return (hdf5_output_path, e)

        else:
            print(f'WARNING: file {hdf5_output_path} is newer than the allowed overwrite date, so it will be skipped.')
            print(f'\t\tnewest_file_to_overwrite_date: {newest_file_to_overwrite_date}\t can_skip_if_allowed: {can_skip_if_allowed}\n')
            return (hdf5_output_path, None)


    def try_require_pipeline_has_refined_pfs(self, curr_active_pipeline):
        """ Refine the LxC/SxC designators using the firing rate index metric:
        """
        try:
            jonathan_firing_rate_analysis_result: JonathanFiringRateAnalysisResult = curr_active_pipeline.global_computation_results.computed_data.jonathan_firing_rate_analysis
            ## Get global `long_short_fr_indicies_analysis`:
            long_short_fr_indicies_analysis_results = curr_active_pipeline.global_computation_results.computed_data['long_short_fr_indicies_analysis']
            long_short_fr_indicies_df = long_short_fr_indicies_analysis_results['long_short_fr_indicies_df']
            did_compute = jonathan_firing_rate_analysis_result.refine_exclusivity_by_inst_frs_index(long_short_fr_indicies_df, frs_index_inclusion_magnitude=self.frs_index_inclusion_magnitude, override_existing_frs_index_values=self.override_existing_frs_index_values)
            if did_compute:
                return ['jonathan_firing_rate_analysis']
            else:
                return [] # no computations needed

        except BaseException as e:
            exception_info = sys.exc_info()
            e = CapturedException(e, exception_info)
            print(f"ERROR: encountered exception {e} while trying run `_require_pipeline_has_refined_pfs(...)")
            if self.fail_on_exception:
                raise e.exc
            return []


    # def completion_decorator(self, func):
    #     """ NOT USED. Don't think it works yet. 
    #     func (self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline) to be called """
    #     self.completion_functions.append(func)
        
    #     def wrapper(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict):
    #         print("Something is happening before the function is called.")
    #         across_session_results_extended_dict = func(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict)
    #         print("Something is happening after the function is called.")
    #         return across_session_results_extended_dict
        
    #     return wrapper


    ## Main function that's called with the complete pipeline:
    @function_attributes(short_name=None, tags=['MAIN', 'IMPORTANT', 'callback', 'replay'], input_requires=['filtered_sessions[*].replay'], output_provides=[], uses=['.completion_functions', '.post_compute_validate', '.try_compute_global_computations_if_needed', '.try_complete_figure_generation_to_file', '.try_export_pipeline_hdf5_if_needed'], used_by=['run_specific_batch'], creation_date='2024-07-02 11:44', related_items=[])  
    def on_complete_success_execution_session(self, global_data_root_parent_path: Path, curr_session_context: IdentifyingContext, curr_session_basedir: Path, curr_active_pipeline) -> PipelineCompletionResult:
        """ called when the execute_session completes like:
            `post_run_callback_fn_output = post_run_callback_fn(curr_session_context, curr_session_basedir, curr_active_pipeline)`

            Meant to be assigned like:
            , post_run_callback_fn=_on_complete_success_execution_session

            Captures nothing.

            from Spike3D.scripts.run_BatchAnalysis import _on_complete_success_execution_session


            LOGIC: really we want to recompute global whenever local is recomputed.


        """
        print(f'>>> on_complete_success_execution_session(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...): BEGIN ======')
        # print(f'curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}')
        try:
            PipelineFunctionProfiler.update_run_params(extra_params=dict(BATCH_DATE_TO_USE=self.BATCH_DATE_TO_USE, day_date=self.BATCH_DATE_TO_USE), collected_outputs_path=self.collected_outputs_path)
            PipelineFunctionProfiler.update_run_params(extra_params=PipelineFunctionProfiler.extract_time_bin_params(extra_dicts=[self.force_recompute_override_computation_kwargs_dict, self.override_user_completion_function_kwargs_dict]))
        except Exception as e:
            PipelineFunctionProfiler.warn(f'update_run_params failed: {e}')
        self.session_run_output_paths = []
        self.last_run_outputs_manifest_path = None
        self.last_globus_task_ids = []
        self.last_hdf5_output_path = None
        is_kdiba_session: bool = (curr_active_pipeline.active_sess_config.format_name.lower() in ['kdiba'])
        if is_kdiba_session:
            long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()
            # Get existing laps from session:
            long_laps, short_laps, global_laps = [curr_active_pipeline.filtered_sessions[an_epoch_name].laps.as_epoch_obj() for an_epoch_name in [long_epoch_name, short_epoch_name, global_epoch_name]]
            long_replays, short_replays, global_replays = [Epoch(curr_active_pipeline.filtered_sessions[an_epoch_name].replay.epochs.get_valid_df()) for an_epoch_name in [long_epoch_name, short_epoch_name, global_epoch_name]]
            # short_laps.n_epochs: 40, n_long_laps.n_epochs: 40
            # short_replays.n_epochs: 6, long_replays.n_epochs: 8
            if self.debug_print:
                print(f'\tshort_laps.n_epochs: {short_laps.n_epochs}, n_long_laps.n_epochs: {long_laps.n_epochs}')
                print(f'\tshort_replays.n_epochs: {short_replays.n_epochs}, long_replays.n_epochs: {long_replays.n_epochs}')


        was_updated = False
        needs_global_recompute = False

        # ## Post Compute Validate 2023-05-16:
        try:
            _validate_was_updated, _validate_needs_global_recompute = self.post_compute_validate(curr_active_pipeline)
            was_updated = was_updated | _validate_was_updated
            needs_global_recompute = needs_global_recompute | _validate_needs_global_recompute
        except Exception as e:
            exception_info = sys.exc_info()
            an_err = CapturedException(e, exception_info)
            print(f'\tself.post_compute_validate(...) failed with exception: {an_err}')
            raise

        ## Save the pipeline since that's disabled by default now:
        if self.session_computations_options.should_save == SavingOptions.NEVER:
            print(f'\tskipping local pipeline pickle save because session_computations_options.should_save == SavingOptions.NEVER (was_updated: {was_updated}).')
        else:
            if was_updated:
                # override the saving mode:
                print(f'\tWARNING: basic pipleine was updated by post_compute_validate and needs to be saved to be correct.Overriding self.save_mode to ensure pipeline is saved!')
                self.saving_mode = PipelineSavingScheme.TEMP_THEN_OVERWRITE

            try:
                # self.session_computations_options.override_file
                with PipelineFunctionProfiler.timed(kind='stage', function_name='save_pipeline'):
                    curr_active_pipeline.save_pipeline(saving_mode=self.saving_mode, active_pickle_filename=self.session_computations_options.override_output_file) # AttributeError: 'PfND_TimeDependent' object has no attribute '_included_thresh_neurons_indx'
            except Exception as e:
                ## TODO: catch/log saving error and indicate that it isn't saved.
                exception_info = sys.exc_info()
                e = CapturedException(e, exception_info)
                print(f'ERROR SAVING PIPELINE for curr_session_context: {curr_session_context}. error: {e}')
                if self.fail_on_exception:
                    raise e.exc

        ## GLOBAL FUNCTION:
        if self.force_reload_all and (not self.force_global_recompute):
            print(f'\tWARNING: self.force_global_recompute was False but self.force_reload_all was true. The global properties must be recomputed when the local functions change, so self.force_global_recompute will be set to True and computation will continue.')
            self.force_global_recompute = True

        if needs_global_recompute and (not self.force_global_recompute):
            print(f'\tWARNING: self.force_global_recompute was False but pipeline computation inputs were updated by post_compute_validate. The global properties must be recomputed when the local functions change, so self.force_global_recompute will be set to True and computation will continue.')
            self.force_global_recompute = True
        elif was_updated and (not needs_global_recompute):
            print(f'\tpost_compute_validate made metadata-only changes (was_updated: {was_updated}); local pipeline pickle skip/save follows session_computations_options.should_save ({self.session_computations_options.should_save}); global results are NOT invalidated, so self.force_global_recompute is left unchanged ({self.force_global_recompute}).')

        newly_computed_values = self.try_compute_global_computations_if_needed(curr_active_pipeline, curr_session_context=curr_session_context)
        ## Try to ensure the 2023-09-29 LxC and SxCs are "refined" by the rate remapping firing rate:
        # newly_computed_values = newly_computed_values + self.try_require_pipeline_has_refined_pfs(curr_active_pipeline)
        with PipelineFunctionProfiler.timed(kind='stage', function_name='save_global_computation_results'):
            self._try_save_global_computations_if_needed(curr_active_pipeline, curr_session_context, newly_computed_values) # Save if needed


        # ### Programmatic Figure Outputs:
        if self.should_perform_figure_generation_to_file:
            with PipelineFunctionProfiler.timed(kind='stage', function_name='try_complete_figure_generation_to_file'):
                self.try_complete_figure_generation_to_file(curr_active_pipeline, enable_default_wandb_plots=self.should_generate_all_plots)
        else:
            print(f'\tskipping figure generation because should_perform_figure_generation_to_file == False')


        ### Aggregate Outputs specific computations:

        ## Get some more interesting session properties:
        delta_since_last_compute: timedelta = curr_active_pipeline.get_time_since_last_computation()
        print(f'\t time since last computation: {delta_since_last_compute}')

        # Export the pipeline's HDF5:
        if self.enable_hdf5_output:
            hdf5_output_path, hdf5_output_err = self.try_export_pipeline_hdf5_if_needed(curr_active_pipeline=curr_active_pipeline, curr_session_context=curr_session_context)
        else:
            hdf5_output_path, hdf5_output_err = None, None
        self.last_hdf5_output_path = hdf5_output_path


        # print(f'\t doing specific instantaneous firing rate computation for context: {curr_session_context}...')
        # ## Specify the output file:
        # common_file_path = Path('output/active_across_session_scatter_plot_results.h5')
        # print(f'common_file_path: {common_file_path}')
        # InstantaneousFiringRatesDataframeAccessor.add_results_to_inst_fr_results_table(curr_active_pipeline, common_file_path, file_mode='a')

        _out_inst_fr_comps = None
        _out_recomputed_inst_fr_comps = None
        if is_kdiba_session:
            try:
                print(f'\t doing specific instantaneous firing rate computation for context: {curr_session_context}...')
                _out_recomputed_inst_fr_comps = InstantaneousSpikeRateGroupsComputation(instantaneous_time_bin_size_seconds=0.003) # 3ms, 10ms
                _out_recomputed_inst_fr_comps.compute(curr_active_pipeline=curr_active_pipeline, active_context=curr_active_pipeline.sess.get_context())
                _out_inst_fr_comps = curr_active_pipeline.global_computation_results.computed_data['long_short_inst_spike_rate_groups']

                if not self.use_multiprocessing:
                    # Only modify self in non-multiprocessing mode (only shows 1 always).
                    self.across_sessions_instantaneous_fr_dict[curr_session_context] = _out_inst_fr_comps # instantaneous firing rates for this session, doesn't work in multiprocessing mode.
                    print(f'\t\t Now have {len(self.across_sessions_instantaneous_fr_dict)} entries in self.across_sessions_instantaneous_fr_dict!')

                # LxC_ReplayDeltaMinus, LxC_ReplayDeltaPlus, SxC_ReplayDeltaMinus, SxC_ReplayDeltaPlus = _out_inst_fr_comps.LxC_ReplayDeltaMinus, _out_inst_fr_comps.LxC_ReplayDeltaPlus, _out_inst_fr_comps.SxC_ReplayDeltaMinus, _out_inst_fr_comps.SxC_ReplayDeltaPlus
                # LxC_ThetaDeltaMinus, LxC_ThetaDeltaPlus, SxC_ThetaDeltaMinus, SxC_ThetaDeltaPlus = _out_inst_fr_comps.LxC_ThetaDeltaMinus, _out_inst_fr_comps.LxC_ThetaDeltaPlus, _out_inst_fr_comps.SxC_ThetaDeltaMinus, _out_inst_fr_comps.SxC_ThetaDeltaPlus
                print(f'\t\t done (success).')

            except Exception as e:
                exception_info = sys.exc_info()
                e = CapturedException(e, exception_info)
                print(f"\t\tWARN: on_complete_success_execution_session: encountered exception {e} while trying to compute the instantaneous firing rates and set self.across_sessions_instantaneous_fr_dict[{curr_session_context}]")
                # if self.fail_on_exception:
                #     raise e.exc
                _out_inst_fr_comps = None
                _out_recomputed_inst_fr_comps = None
        else:
            print(f'\tskipping InstantaneousSpikeRateGroupsComputation for non-kdiba session (format_name: {curr_active_pipeline.active_sess_config.format_name})')

        
        # On large ram systems, we can return the whole pipeline? No, because the whole pipeline can't be pickled.
        across_session_results_extended_dict = {}

        ## get override kwargs
        override_user_completion_function_kwargs_dict = deepcopy(self.override_user_completion_function_kwargs_dict) ## previously used a blank override config, making it useless. {}
        
        ## apply any extra export filename suffix parts (e.g. ['variant_trackBodyPeakOnly']) to the pipeline so completion function exports are disambiguated:
        if len(self.export_filename_extra_suffix_parts) > 0:
            from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import apply_export_filename_extra_suffix_parts_to_pipeline
            print(f'\t\t applying export_filename_extra_suffix_parts: {self.export_filename_extra_suffix_parts} to pipeline...')
            apply_export_filename_extra_suffix_parts_to_pipeline(curr_active_pipeline, export_filename_extra_suffix_parts=self.export_filename_extra_suffix_parts)

        print(f'\t\t ---- on_complete_success_execution_session(...): starting self.completion_functions execution...')

        ## run external completion functions:
        for a_fn in self.completion_functions:
            print(f'\t>> calling external computation function: {a_fn.__name__}')
            with ExceptionPrintingContext():
                a_found_override_kwargs = {} ## start empty
                if a_fn.__name__ in override_user_completion_function_kwargs_dict:
                    ## found kwargs
                    a_found_override_kwargs = override_user_completion_function_kwargs_dict.pop(a_fn.__name__, {})
                elif a_fn in override_user_completion_function_kwargs_dict:
                    a_found_override_kwargs = override_user_completion_function_kwargs_dict.pop(a_fn, {})
                else:
                    a_found_override_kwargs = {} # no override

                with PipelineFunctionProfiler.timed(kind='completion', function_name=a_fn.__name__):
                    across_session_results_extended_dict = a_fn(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict, **a_found_override_kwargs)
        ## END for a_fn in self.completion_functions...

        ## Completion-only computes (PBE flickering, KDIBA train/test) write stored config only after the live result matches.
        did_completion_writeback: bool = False
        ran_completion_fn_names = [a_fn.__name__ for a_fn in self.completion_functions]
        if 'compute_and_export_pbe_flickering_completion_function' in ran_completion_fn_names:
            flickering_kwargs = dict((self.override_user_completion_function_kwargs_dict or {}).get('compute_and_export_pbe_flickering_completion_function', {}) or {})
            if flickering_kwargs.get('decoding_time_bin_size', None) is None:
                directional_merged_decoders_result = self._get_pipeline_computed_data_item(curr_active_pipeline, 'DirectionalMergedDecoders')
                if directional_merged_decoders_result is not None:
                    flickering_kwargs['decoding_time_bin_size'] = getattr(directional_merged_decoders_result, 'ripple_decoding_time_bin_size', None)
            if self._writeback_pbe_flickering_overrides_to_computation_config(curr_active_pipeline, flickering_kwargs):
                did_completion_writeback = True
        ## END if 'compute_and_export_pbe_flickering_completion_function' in ran_completion_fn_names...
        if 'compute_and_export_kdiba_train_test_position_error_completion_function' in ran_completion_fn_names:
            train_test_callback_outputs = (across_session_results_extended_dict or {}).get('compute_and_export_kdiba_train_test_position_error_completion_function', None)
            train_test_completion_failed: bool = isinstance(train_test_callback_outputs, dict) and (train_test_callback_outputs.get('error', None) is not None)
            if not train_test_completion_failed:
                train_test_completion_kwargs = dict((self.override_user_completion_function_kwargs_dict or {}).get('compute_and_export_kdiba_train_test_position_error_completion_function', {}) or {})
                if train_test_completion_kwargs.get('active_laps_decoding_time_bin_size', None) is None:
                    directional_merged_decoders_result = self._get_pipeline_computed_data_item(curr_active_pipeline, 'DirectionalMergedDecoders')
                    if directional_merged_decoders_result is not None:
                        train_test_completion_kwargs['active_laps_decoding_time_bin_size'] = getattr(directional_merged_decoders_result, 'laps_decoding_time_bin_size', None)
                train_test_writeback_kwargs = dict(train_test_completion_kwargs.get('train_test_split_computation_kwargs', None) or {})
                if train_test_completion_kwargs.get('active_laps_decoding_time_bin_size', None) is not None:
                    train_test_writeback_kwargs['laps_decoding_time_bin_size'] = train_test_completion_kwargs.get('active_laps_decoding_time_bin_size')
                if train_test_completion_kwargs.get('min_num_spikes_per_bin_to_be_considered_active', None) is not None:
                    train_test_writeback_kwargs['min_num_spikes_per_bin_to_be_considered_active'] = train_test_completion_kwargs.get('min_num_spikes_per_bin_to_be_considered_active')
                if train_test_completion_kwargs.get('min_num_unique_active_neurons_per_time_bin', None) is not None:
                    train_test_writeback_kwargs['min_num_unique_active_neurons_per_time_bin'] = train_test_completion_kwargs.get('min_num_unique_active_neurons_per_time_bin')
                if self._writeback_train_test_split_overrides_to_computation_config(curr_active_pipeline, train_test_writeback_kwargs):
                    did_completion_writeback = True
            ## END if not train_test_completion_failed...
        ## END if 'compute_and_export_kdiba_train_test_position_error_completion_function' in ran_completion_fn_names...
        if did_completion_writeback and (self.global_computations_options.should_save.value != SavingOptions.NEVER.value):
            try:
                an_override_save_path = (self.global_computations_options.override_output_file or self.global_computations_options.override_file)
                if an_override_save_path is not None:
                    curr_active_pipeline.save_global_computation_results(override_global_pickle_path=an_override_save_path)
                else:
                    curr_active_pipeline.save_global_computation_results()
            except Exception as e:
                print(f'\n\n!!WARNING!!: saving the global results after completion writeback threw the exception: {e}')
                if self.fail_on_exception:
                    raise e.exc
        ## END if did_completion_writeback and (self.global_computations_options.should_save.value != SavingOptions.NEVER.value)...

        try:
            PipelineFunctionProfiler.register_written_paths(curr_active_pipeline=curr_active_pipeline, result_handler=self)
        except Exception as e:
            PipelineFunctionProfiler.warn(f'register_written_paths failed: {e}')

        ## Persist this-run output manifest (collected_outputs + optional session pickles/h5):
        try:
            self.last_run_outputs_manifest_path = self.write_session_run_outputs_manifest(curr_active_pipeline=curr_active_pipeline, curr_session_context=curr_session_context, curr_session_basedir=curr_session_basedir, across_session_results_extended_dict=across_session_results_extended_dict, hdf5_output_path=hdf5_output_path)
            if self.last_run_outputs_manifest_path is not None:
                across_session_results_extended_dict['run_outputs_manifest_path'] = str(self.last_run_outputs_manifest_path)
        except Exception as e:
            print(f'WARN: write_session_run_outputs_manifest failed: {e}')
            
        print(f'<<< on_complete_success_execution_session(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...): COMPLETED ======')

        common_completion_result_kwargs = dict(delta_since_last_compute=delta_since_last_compute, outputs_local={'pkl': curr_active_pipeline.pickle_path}, outputs_global={'pkl': curr_active_pipeline.global_computation_results_pickle_path, 'hdf5': hdf5_output_path}, across_session_results={'inst_fr_comps': _out_inst_fr_comps, 'recomputed_inst_fr_comps': _out_recomputed_inst_fr_comps, **across_session_results_extended_dict})
        if is_kdiba_session:
            return KDibaPipelineCompletionResult(long_epoch_name=long_epoch_name, long_laps=long_laps, long_replays=long_replays, short_epoch_name=short_epoch_name, short_laps=short_laps, short_replays=short_replays, **common_completion_result_kwargs)
        return PipelineCompletionResult(**common_completion_result_kwargs)


    def _collect_session_run_output_entries(self, curr_active_pipeline, curr_session_context: IdentifyingContext, across_session_results_extended_dict: Optional[Dict]=None, hdf5_output_path: Optional[Path]=None) -> List[Dict[str, Any]]:
        """Build manifest entries from tracked paths (+ optional session pickle/h5 when globus_include_session_files)."""
        collected_root: Optional[Path] = Path(self.collected_outputs_path).resolve() if self.collected_outputs_path is not None else None
        entries: List[Dict[str, Any]] = []
        seen = set()

        def _add(path_like, kind: str, metadata: Optional[Dict]=None):
            if path_like is None:
                return
            try:
                p = Path(path_like).resolve()
            except Exception:
                return
            key = str(p)
            if key in seen:
                return
            seen.add(key)
            entries.append({'path': key, 'kind': kind, 'metadata': metadata or {}})

        ## END def _add...

        for p in list(getattr(self, 'session_run_output_paths', None) or []):
            kind = 'collected_outputs'
            try:
                if collected_root is not None and collected_root in Path(p).resolve().parents:
                    kind = 'collected_outputs'
                else:
                    kind = 'other'
            except Exception:
                kind = 'other'
            _add(p, kind=kind)
        ## END for p in list(...)...

        try:
            for p, meta in (curr_active_pipeline.registered_output_files or {}).items():
                kind = 'collected_outputs'
                try:
                    if collected_root is not None and collected_root in Path(p).resolve().parents:
                        kind = 'collected_outputs'
                    else:
                        kind = 'registered_output'
                except Exception:
                    kind = 'registered_output'
                _add(p, kind=kind, metadata=dict(meta) if isinstance(meta, dict) else {})
        except Exception as e:
            print(f'WARN: could not read registered_output_files: {e}')

        if bool(self.globus_include_session_files):
            _add(getattr(curr_active_pipeline, 'pickle_path', None), kind='session_data', metadata={'artifact': 'loadedSessPickle'})
            _add(getattr(curr_active_pipeline, 'global_computation_results_pickle_path', None), kind='session_data', metadata={'artifact': 'global_computation_results'})
            _add(hdf5_output_path, kind='session_data', metadata={'artifact': 'pipeline_results_h5'})

        return entries


    def write_session_run_outputs_manifest(self, curr_active_pipeline, curr_session_context: IdentifyingContext, curr_session_basedir: Path, across_session_results_extended_dict: Optional[Dict]=None, hdf5_output_path: Optional[Path]=None) -> Optional[Path]:
        """Write run_outputs_manifest.json for this session run; return path or None."""
        entries = self._collect_session_run_output_entries(curr_active_pipeline=curr_active_pipeline, curr_session_context=curr_session_context, across_session_results_extended_dict=across_session_results_extended_dict, hdf5_output_path=hdf5_output_path)
        if not bool(self.globus_include_session_files):
            # Default A: only collected_outputs (+ registered under that root)
            collected_root: Optional[Path] = Path(self.collected_outputs_path).resolve() if self.collected_outputs_path is not None else None
            if collected_root is not None:
                filtered = []
                for e in entries:
                    try:
                        p = Path(e['path']).resolve()
                        if collected_root == p or collected_root in p.parents:
                            filtered.append(e)
                    except Exception:
                        continue
                ## END for e in entries...
                entries = filtered

        session_desc = curr_session_context.get_description(separator='_', include_property_names=False)
        manifest_name = f'{session_desc}_run_outputs_manifest.json'
        out_path: Optional[Path] = None
        # Prefer gen_scripts run dir when basedir has a sibling script folder pattern; else collected_outputs dated folder
        try:
            script_parent = Path(sys.argv[0]).resolve().parent if sys.argv and sys.argv[0] else None
            if script_parent is not None and script_parent.exists():
                out_path = script_parent.joinpath(manifest_name)
        except Exception:
            out_path = None
        if out_path is None:
            if self.collected_outputs_path is None:
                print('WARN: no collected_outputs_path; skipping run_outputs_manifest write')
                return None
            dated_dir = Path(self.collected_outputs_path).joinpath(str(self.BATCH_DATE_TO_USE))
            dated_dir.mkdir(parents=True, exist_ok=True)
            out_path = dated_dir.joinpath(manifest_name)

        payload = {
            'batch_date_to_use': self.BATCH_DATE_TO_USE,
            'session_context': curr_session_context.get_description(separator='/', include_property_names=False),
            'session_basedir': Path(curr_session_basedir).as_posix() if curr_session_basedir is not None else None,
            'include_session_files': bool(self.globus_include_session_files),
            'globus_task_ids': list(getattr(self, 'last_globus_task_ids', None) or []),
            'files': entries,
        }
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        print(f'Wrote run_outputs_manifest ({len(entries)} file(s)): {out_path}')
        return out_path






