from copy import deepcopy
from datetime import time
import shutil
import traceback
from typing import Dict, List, Tuple, Optional, Callable, Union, Any
from neuropy.core.epoch import Epoch, ensure_Epoch, TimeColumnAliasesProtocol, ensure_dataframe
from typing_extensions import TypeAlias
import nptyping as ND
from nptyping import NDArray
import neuropy.utils.type_aliases as types

from pathlib import Path
import inspect
from jinja2 import Template
from neuropy.utils.result_context import IdentifyingContext
import numpy as np
import pandas as pd

from pyphocorehelpers.programming_helpers import metadata_attributes
from pyphocorehelpers.function_helpers import function_attributes


from attrs import make_class


SimpleBatchComputationDummy = make_class('SimpleBatchComputationDummy', attrs=['BATCH_DATE_TO_USE', 'collected_outputs_path', 'fail_on_exception'])


# ==================================================================================================================== #
# batch_user_completion_helpers                                                                                        #
# ==================================================================================================================== #
""" This file contains custom user-defined functions to be executed at the end of a batch pipeline run (after the rest of the computations are done). Can be used to define post-hoc corrections, perform exports of results to file, etc.



from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import 

a_dummy = SimpleBatchComputationDummy(BATCH_DATE_TO_USE, collected_outputs_path, True)


## Shared ``@function_attributes(..., tags=[...])`` vocabulary for completion functions in this file
# Apply these tags to functions as their properties are established. Intended later use: decide which completion
# functions can safely run in parallel for one pipeline, or as multiple GreatLakes jobs for the same session.
#
# shuffles-indep
#     does not depend on shuffling results and can be ran independently from shuffles
# pure
#     running has no side-effects on the pipeline and produces no outputs that later effect the pipeline state

"""

# %% [markdown]
# ## Build Processing Scripts:

# %%


# get like: generated_header_code = curr_runtime_context_header_template.render(BATCH_DATE_TO_USE=BATCH_DATE_TO_USE, collected_outputs_path_str=str(collected_outputs_path))
curr_runtime_context_header_template: str = Template("""
BATCH_DATE_TO_USE = '{{ BATCH_DATE_TO_USE }}'
collected_outputs_path = Path('{{ collected_outputs_path_str }}').resolve()
""")



""" In general, results of your callback can be added to the output dict like:

    across_session_results_extended_dict['compute_and_export_marginals_dfs_completion_function'] = _out

and can be extracted from batch output by:

    # Extracts the callback results 'determine_computation_datetimes_completion_function':
    extracted_callback_fn_results = {a_sess_ctxt:a_result.across_session_results.get('determine_computation_datetimes_completion_function', {}) for a_sess_ctxt, a_result in global_batch_run.session_batch_outputs.items() if a_result is not None}



    All capture:
        BATCH_DATE_TO_USE, collected_outputs_path
"""

## These are temporary captured references that should never appear in generated code or runtime, they're just here to prevent typechecking errors in the editor
# self.BATCH_DATE_TO_USE: str = '0000-00-00_Fake' # TODO: Change this as needed, templating isn't actually doing anything rn.
# collected_outputs_path = Path('/nfs/turbo/umms-kdiba/Data/Output/collected_outputs').resolve() # Linux
# self.collected_outputs_path: Path = Path('/home/halechr/cloud/turbo/Data/Output/collected_outputs').resolve() # GreatLakes
# collected_outputs_path = Path(r'C:\Users\pho\repos\Spike3DWorkEnv\Spike3D\output\collected_outputs').resolve() # Apogee


@function_attributes(short_name=None, tags=['export', 'filename', 'suffix', 'variant'], input_requires=[], output_provides=[], uses=[], used_by=['generalized_decode_epochs_dict_and_export_results_completion_function', 'save_custom_session_files_completion_function', 'figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function', 'export_decoded_variables_evaluation_completion_function'], creation_date='2026-08-27 17:00', related_items=['get_custom_pipeline_filenames_from_parameters'])
def apply_export_filename_extra_suffix_parts_to_pipeline(curr_active_pipeline, export_filename_extra_suffix_parts: Optional[List[str]]=None) -> None:
    """ Sets a transient attribute on the pipeline so that `get_custom_pipeline_filenames_from_parameters()`/`custom_save_pipeline_as()` append extra parser-safe suffix parts (e.g. ['variant_trackBodyPeakOnly']) to export filenames.
    Each part must contain an underscore separating key and value (e.g. 'variant_trackBodyPeakOnly') to stay compatible with `ExportValueNameCleaner.parse_comparable_custom_replay_name_to_separate_columns`.
    """
    if export_filename_extra_suffix_parts:
        curr_active_pipeline._export_filename_extra_suffix_parts = list(export_filename_extra_suffix_parts)


def register_batch_output_file(curr_active_pipeline, path, metadata: Optional[Dict]=None, result_handler=None) -> Optional[Path]:
    """Register a batch-written output on the pipeline and optional result_handler.session_run_output_paths list.

    Usage:
        from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import register_batch_output_file
        register_batch_output_file(curr_active_pipeline, out_path, metadata=dict(kind='csv'), result_handler=self)
    """
    if path is None:
        return None
    out_path = Path(path)
    try:
        curr_active_pipeline.register_output_file(output_path=out_path, output_metadata=metadata or {})
    except Exception as e:
        print(f'WARN: register_output_file failed for {out_path}: {e}')
    if result_handler is not None:
        try:
            if not hasattr(result_handler, 'session_run_output_paths') or result_handler.session_run_output_paths is None:
                result_handler.session_run_output_paths = []
            result_handler.session_run_output_paths.append(out_path)
        except Exception as e:
            print(f'WARN: could not append to result_handler.session_run_output_paths for {out_path}: {e}')
    return out_path


# ==================================================================================================================== #
# Specific Decoding Parameter Sweeps                                                                                   #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['CSV', 'time_bin_sizes', 'marginals', 'multi_timebin'], input_requires=['DirectionalMergedDecoders'], output_provides=[], uses=['_compute_all_df_score_metrics'], used_by=[], creation_date='2024-04-27 21:24', related_items=[])
def perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                                                             save_hdf=True, save_csvs=True, return_full_decoding_results:bool=False, 
                                                                             custom_all_param_sweep_options=None,
                                                                             desired_shared_decoding_time_bin_sizes:Optional[NDArray]=None,
                                                                             additional_session_context: Optional[IdentifyingContext]=None) -> dict:
    """
    if `return_full_decoding_results` == True, returns the full decoding results for debugging purposes. `output_alt_directional_merged_decoders_result`

    custom_all_param_sweep_options: if provided, these parameters will be used as the parameter sweeps instead of building new ones.

    custom_all_param_sweep_options, param_sweep_option_n_values = parameter_sweeps(desired_laps_decoding_time_bin_size=np.linspace(start=0.030, stop=0.10, num=6),
                                                                            use_single_time_bin_per_epoch=[False],
                                                                            minimum_event_duration=[desired_shared_decoding_time_bin_sizes[-1]])
    additional_session_context if provided, this is combined with the session context.
    ## CSVs are saved out in `_subfn_process_time_bin_swept_results`

    
    'K:/scratch/collected_outputs/2024-09-25_Apogee-2006-4-28_12-38-13-None_time_bin_size_sweep_results.h5'
    'K:/scratch/collected_outputs/2024-09-25-kdiba_vvp01_two_2006-4-28_12-38-13_None-(ripple_time_bin_marginals_df).csv'
    


    Outputs:

        After the sweeps are complete and multiple (one for each time_bin_size swept) indepdnent dfs are had with the four results types this function concatenates each of the four into a single dataframe for all time_bin_size values with a column 'time_bin_size'. 
        It also saves them out to CSVs in a manner similar to what `compute_and_export_marginals_dfs_completion_function` did to be compatible with `2024-01-23 - Across Session Point and YellowBlue Marginal CSV Exports.ipynb`
        Captures: save_csvs
        GLOBAL Captures: collected_outputs_path
        
        Produces: a single output df flattened acrossed all time bin sizes
        
        Outputs:
        [laps_time_bin_marginals_out_path, laps_out_path, ripple_time_bin_marginals_out_path, ripple_out_path]:
            '2024-01-04-kdiba_gor01_one_2006-6-09_1-22-43|(laps_time_bin_marginals_df).csv'
            '2024-01-04-kdiba_gor01_one_2006-6-09_1-22-43|(laps_marginals_df).csv'
            '2024-01-04-kdiba_gor01_one_2006-6-09_1-22-43|(ripple_time_bin_marginals_df).csv'
            '2024-01-04-kdiba_gor01_one_2006-6-09_1-22-43|(ripple_marginals_df).csv'
        
        
    
    """
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    from copy import deepcopy
    import numpy as np
    import pandas as pd
    from typing_extensions import TypeAlias
    from typing import NewType
    from nptyping import NDArray

    import neuropy.utils.type_aliases as types
    from neuropy.utils.indexing_helpers import PandasHelpers
    from neuropy.utils.debug_helpers import parameter_sweeps
    from neuropy.core.laps import Laps
    from neuropy.core.epoch import TimeColumnAliasesProtocol, ensure_dataframe
    from neuropy.utils.mixins.binning_helpers import find_minimum_time_bin_duration
    from pyphocorehelpers.print_helpers import get_now_day_str, get_now_rounded_time_str
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import LapDecodingGroundTruth, DirectionalPseudo2DDecodersResult
    from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DecoderDecodedEpochsResult
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import EpochFilteringMode
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import get_proper_global_spikes_df
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import _compute_lap_and_ripple_epochs_decoding_for_decoder, _perform_compute_custom_epoch_decoding, _compute_all_df_score_metrics
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import get_proper_global_spikes_df, co_filter_epochs_and_spikes
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import filter_and_update_epochs_and_spikes
    
    DecodedEpochsResultsDict = NewType('DecodedEpochsResultsDict', Dict[types.DecoderName, DecodedFilterEpochsResult]) # A Dict containing the decoded filter epochs result for each of the four 1D decoder names

    suppress_exceptions: bool = (not self.fail_on_exception)

    if additional_session_context is None:
        print(f'\t!!!! 2024-07-10 WARNING: additional_session_context is None!')

    # BEGIN _SUBFNS_ _____________________________________________________________________________________________________ #

    # Export CSVs:
    def export_marginals_df_csv(marginals_df: pd.DataFrame, data_identifier_str: str, parent_output_path: Path, active_context: IdentifyingContext):
        """ 
        captures: curr_active_pipeline, self
        
        Outputs: '2024-01-04-kdiba_gor01_one_2006-6-09_1-22-43|(laps_marginals_df).csv'
        
        """
        out_path, out_filename, out_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=get_now_day_str(), data_identifier_str=data_identifier_str, parent_output_path=parent_output_path, out_extension='.csv')
        marginals_df.to_csv(out_path)
        register_batch_output_file(curr_active_pipeline, out_path, metadata=dict(kind='csv', data_identifier_str=data_identifier_str), result_handler=self)
        return out_path 


    def _subfn_custom_export_df_to_csv(export_df: pd.DataFrame, data_identifier_str: str = f'(laps_marginals_df)', parent_output_path: Path=None):
        """ captures `curr_active_pipeline`, `self`
        """
        out_path, out_filename, out_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=get_now_rounded_time_str(rounded_minutes=10), data_identifier_str=data_identifier_str,
                                                                                                                 parent_output_path=parent_output_path, out_extension='.csv')
        export_df.to_csv(out_path)
        register_batch_output_file(curr_active_pipeline, out_path, metadata=dict(kind='csv', data_identifier_str=data_identifier_str), result_handler=self)
        return out_path 
    
    custom_export_df_to_csv_fn = _subfn_custom_export_df_to_csv
    

    def _subfn_process_time_bin_swept_results(output_extracted_result_tuples, active_context: IdentifyingContext):
        """ After the sweeps are complete and multiple (one for each time_bin_size swept) indepdnent dfs are had with the four results types this function concatenates each of the four into a single dataframe for all time_bin_size values with a column 'time_bin_size'. 
        It also saves them out to CSVs in a manner similar to what `compute_and_export_marginals_dfs_completion_function` did to be compatible with `2024-01-23 - Across Session Point and YellowBlue Marginal CSV Exports.ipynb`
        Captures: save_csvs
        GLOBAL Captures: collected_outputs_path
        
        Produces: a single output df flattened acrossed all time bin sizes
        
        Outputs:
        [laps_time_bin_marginals_out_path, laps_out_path, ripple_time_bin_marginals_out_path, ripple_out_path]:
            '2024-01-04-kdiba_gor01_one_2006-6-09_1-22-43|(laps_time_bin_marginals_df).csv'
            '2024-01-04-kdiba_gor01_one_2006-6-09_1-22-43|(laps_marginals_df).csv'
            '2024-01-04-kdiba_gor01_one_2006-6-09_1-22-43|(ripple_time_bin_marginals_df).csv'
            '2024-01-04-kdiba_gor01_one_2006-6-09_1-22-43|(ripple_marginals_df).csv'
        
        """
        several_time_bin_sizes_laps_time_bin_marginals_df_list = []
        several_time_bin_sizes_laps_per_epoch_marginals_df_list = []

        several_time_bin_sizes_ripple_time_bin_marginals_df_list = []
        several_time_bin_sizes_ripple_per_epoch_marginals_df_list = []

        # for a_sweep_tuple, (a_laps_time_bin_marginals_df, a_laps_all_epoch_bins_marginals_df) in output_extracted_result_tuples.items():
        for a_sweep_tuple, (a_laps_time_bin_marginals_df, a_laps_all_epoch_bins_marginals_df, a_ripple_time_bin_marginals_df, a_ripple_all_epoch_bins_marginals_df) in output_extracted_result_tuples.items():
            a_sweep_dict = dict(a_sweep_tuple)
            
            if 'desired_shared_decoding_time_bin_size' in a_sweep_dict:
                # Shared
                desired_laps_decoding_time_bin_size = float(a_sweep_dict['desired_shared_decoding_time_bin_size'])
                desired_ripple_decoding_time_bin_size = float(a_sweep_dict['desired_shared_decoding_time_bin_size'])
            else:
                # Separate:
                desired_laps_decoding_time_bin_size = float(a_sweep_dict.get('desired_laps_decoding_time_bin_size', None))
                if desired_laps_decoding_time_bin_size is not None:
                    desired_laps_decoding_time_bin_size = float(desired_laps_decoding_time_bin_size)
                
                desired_ripple_decoding_time_bin_size = a_sweep_dict.get('desired_ripple_decoding_time_bin_size', None)
                if desired_ripple_decoding_time_bin_size is not None:
                    desired_ripple_decoding_time_bin_size = float(desired_ripple_decoding_time_bin_size)
            

            if desired_laps_decoding_time_bin_size is not None:
                df = a_laps_time_bin_marginals_df
                df['time_bin_size'] = desired_laps_decoding_time_bin_size # desired_laps_decoding_time_bin_size
                # df['session_name'] = session_name
                df = a_laps_all_epoch_bins_marginals_df
                df['time_bin_size'] = desired_laps_decoding_time_bin_size

                several_time_bin_sizes_laps_time_bin_marginals_df_list.append(a_laps_time_bin_marginals_df)
                several_time_bin_sizes_laps_per_epoch_marginals_df_list.append(a_laps_all_epoch_bins_marginals_df)
                

            if desired_ripple_decoding_time_bin_size is not None:
                df = a_ripple_time_bin_marginals_df
                df['time_bin_size'] = desired_ripple_decoding_time_bin_size
                df = a_ripple_all_epoch_bins_marginals_df
                df['time_bin_size'] = desired_ripple_decoding_time_bin_size

                several_time_bin_sizes_ripple_time_bin_marginals_df_list.append(a_ripple_time_bin_marginals_df)
                several_time_bin_sizes_ripple_per_epoch_marginals_df_list.append(a_ripple_all_epoch_bins_marginals_df)
            

        ## Build across_sessions join dataframes:
        several_time_bin_sizes_time_bin_laps_df: Optional[pd.DataFrame] = PandasHelpers.safe_concat(several_time_bin_sizes_laps_time_bin_marginals_df_list, axis='index', ignore_index=True)
        several_time_bin_sizes_laps_df: Optional[pd.DataFrame] = PandasHelpers.safe_concat(several_time_bin_sizes_laps_per_epoch_marginals_df_list, axis='index', ignore_index=True) # per epoch
        several_time_bin_sizes_time_bin_ripple_df: Optional[pd.DataFrame] = PandasHelpers.safe_concat(several_time_bin_sizes_ripple_time_bin_marginals_df_list, axis='index', ignore_index=True)
        several_time_bin_sizes_ripple_df: Optional[pd.DataFrame] = PandasHelpers.safe_concat(several_time_bin_sizes_ripple_per_epoch_marginals_df_list, axis='index', ignore_index=True) # per epoch

        # Export time_bin_swept results to CSVs:
        laps_time_bin_marginals_out_path, laps_out_path, ripple_time_bin_marginals_out_path, ripple_out_path = None, None, None, None
        if save_csvs:
            assert self.collected_outputs_path.exists()
            # assert active_context is not None
            if several_time_bin_sizes_time_bin_laps_df is not None:
                laps_time_bin_marginals_out_path = export_marginals_df_csv(several_time_bin_sizes_time_bin_laps_df, data_identifier_str=f'(laps_time_bin_marginals_df)', parent_output_path=self.collected_outputs_path, active_context=active_context)
            if several_time_bin_sizes_laps_df is not None:
                laps_out_path = export_marginals_df_csv(several_time_bin_sizes_laps_df, data_identifier_str=f'(laps_marginals_df)', parent_output_path=self.collected_outputs_path, active_context=active_context)
            if several_time_bin_sizes_time_bin_ripple_df is not None:
                ripple_time_bin_marginals_out_path = export_marginals_df_csv(several_time_bin_sizes_time_bin_ripple_df, data_identifier_str=f'(ripple_time_bin_marginals_df)', parent_output_path=self.collected_outputs_path, active_context=active_context)
            if several_time_bin_sizes_ripple_df is not None:
                ripple_out_path = export_marginals_df_csv(several_time_bin_sizes_ripple_df, data_identifier_str=f'(ripple_marginals_df)', parent_output_path=self.collected_outputs_path, active_context=active_context)

        return (several_time_bin_sizes_laps_df, laps_out_path, several_time_bin_sizes_time_bin_laps_df, laps_time_bin_marginals_out_path), (several_time_bin_sizes_ripple_df, ripple_out_path, several_time_bin_sizes_time_bin_ripple_df, ripple_time_bin_marginals_out_path)


    def add_session_df_columns(df: pd.DataFrame, session_name: str, curr_session_t_delta: Optional[float], time_col: str) -> pd.DataFrame:
        """ adds session-specific information to the marginal dataframes """
        df['session_name'] = session_name 
        if curr_session_t_delta is not None:
            df['delta_aligned_start_t'] = df[time_col] - curr_session_t_delta
        return df

    ## All templates AND merged decode:
    def _try_all_templates_decode(owning_pipeline_reference, directional_merged_decoders_result: DirectionalPseudo2DDecodersResult, use_single_time_bin_per_epoch: bool,
                            desired_laps_decoding_time_bin_size: Optional[float]=None, desired_ripple_decoding_time_bin_size: Optional[float]=None, desired_shared_decoding_time_bin_size: Optional[float]=None, minimum_event_duration: Optional[float]=None, suppress_exceptions: bool=True) -> Tuple[DirectionalPseudo2DDecodersResult, Tuple[DecodedEpochsResultsDict, DecodedEpochsResultsDict]]: #-> Dict[str, DirectionalPseudo2DDecodersResult]:
        """ decodes laps and ripples for a single bin size but for each of the four track templates. 
        
        Added 2024-05-23 04:23 

        desired_laps_decoding_time_bin_size
        desired_ripple_decoding_time_bin_size
        minimum_event_duration: if provided, excludes all events shorter than minimum_event_duration

        Looks like it updates:
            .all_directional_laps_filter_epochs_decoder_result, .all_directional_ripple_filter_epochs_decoder_result, and whatever .perform_compute_marginals() updates

        
        Compared to `_compute_lap_and_ripple_epochs_decoding_for_decoder`, it looks like this only computes for the `*all*_directional_pf1D_Decoder` while `_compute_lap_and_ripple_epochs_decoding_for_decoder` is called for each separate directional pf1D decoder

        Usage:

            from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function, _try_all_templates_decode

        """

        ripple_decoding_time_bin_size = None
        if desired_shared_decoding_time_bin_size is not None:
            assert desired_laps_decoding_time_bin_size is None
            assert desired_ripple_decoding_time_bin_size is None
            desired_laps_decoding_time_bin_size = desired_shared_decoding_time_bin_size
            desired_ripple_decoding_time_bin_size = desired_shared_decoding_time_bin_size
            
        # Separate the decoder first so they're all independent:
        directional_merged_decoders_result = deepcopy(directional_merged_decoders_result)

        ## Decode Laps: laps are also optional (if `desired_laps_decoding_time_bin_size is None` they are not computed.
        if desired_laps_decoding_time_bin_size is not None:
            laps_epochs_df = deepcopy(directional_merged_decoders_result.all_directional_laps_filter_epochs_decoder_result.filter_epochs)
            if not isinstance(laps_epochs_df, pd.DataFrame):
                laps_epochs_df = laps_epochs_df.to_dataframe()
            # global_any_laps_epochs_obj = deepcopy(owning_pipeline_reference.computation_results[global_epoch_name].computation_config.pf_params.computation_epochs) # global_epoch_name='maze_any' (? same as global_epoch_name?)
            min_possible_laps_time_bin_size: float = find_minimum_time_bin_duration(laps_epochs_df['duration'].to_numpy())
            min_bounded_laps_decoding_time_bin_size: float = min(desired_laps_decoding_time_bin_size, min_possible_laps_time_bin_size) # 10ms # 0.002
            if desired_laps_decoding_time_bin_size < min_bounded_laps_decoding_time_bin_size:
                print(f'WARN: desired_laps_decoding_time_bin_size: {desired_laps_decoding_time_bin_size} < min_bounded_laps_decoding_time_bin_size: {min_bounded_laps_decoding_time_bin_size}... hopefully it works.')
            laps_decoding_time_bin_size: float = desired_laps_decoding_time_bin_size # allow direct use
            if use_single_time_bin_per_epoch:
                laps_decoding_time_bin_size = None

            directional_merged_decoders_result.all_directional_laps_filter_epochs_decoder_result = directional_merged_decoders_result.all_directional_pf1D_Decoder.decode_specific_epochs(spikes_df=deepcopy(get_proper_global_spikes_df(owning_pipeline_reference)), filter_epochs=laps_epochs_df,
                                                                                                                                                            decoding_time_bin_size=laps_decoding_time_bin_size, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=False)

        else:
            laps_decoding_time_bin_size = None

        ## Decode Ripples: ripples are kinda optional (if `desired_ripple_decoding_time_bin_size is None` they are not computed.
        if desired_ripple_decoding_time_bin_size is not None:
            # global_replays = TimeColumnAliasesProtocol.renaming_synonym_columns_if_needed(deepcopy(owning_pipeline_reference.filtered_sessions[global_epoch_name].replay))
            replay_epochs_df = deepcopy(directional_merged_decoders_result.all_directional_ripple_filter_epochs_decoder_result.filter_epochs)
            if not isinstance(replay_epochs_df, pd.DataFrame):
                replay_epochs_df = replay_epochs_df.to_dataframe()
            # min_possible_ripple_time_bin_size: float = find_minimum_time_bin_duration(replay_epochs_df['duration'].to_numpy())
            # min_bounded_ripple_decoding_time_bin_size: float = min(desired_ripple_decoding_time_bin_size, min_possible_ripple_time_bin_size) # 10ms # 0.002
            # if desired_ripple_decoding_time_bin_size < min_bounded_ripple_decoding_time_bin_size:
            #     print(f'WARN: desired_ripple_decoding_time_bin_size: {desired_ripple_decoding_time_bin_size} < min_bounded_ripple_decoding_time_bin_size: {min_bounded_ripple_decoding_time_bin_size}... hopefully it works.')
            ripple_decoding_time_bin_size: float = desired_ripple_decoding_time_bin_size # allow direct use            
            ## Drop those less than the time bin duration
            print(f'DropShorterMode:')
            pre_drop_n_epochs = len(replay_epochs_df)
            if minimum_event_duration is not None:                
                replay_epochs_df = replay_epochs_df[replay_epochs_df['duration'] > minimum_event_duration]
                post_drop_n_epochs = len(replay_epochs_df)
                n_dropped_epochs = post_drop_n_epochs - pre_drop_n_epochs
                print(f'\tminimum_event_duration present (minimum_event_duration={minimum_event_duration}).\n\tdropping {n_dropped_epochs} that are shorter than our minimum_event_duration of {minimum_event_duration}.', end='\t')
            else:
                replay_epochs_df = replay_epochs_df[replay_epochs_df['duration'] > desired_ripple_decoding_time_bin_size]
                post_drop_n_epochs = len(replay_epochs_df)
                n_dropped_epochs = post_drop_n_epochs - pre_drop_n_epochs
                print(f'\tdropping {n_dropped_epochs} that are shorter than our ripple decoding time bin size of {desired_ripple_decoding_time_bin_size}', end='\t') 

            print(f'{post_drop_n_epochs} remain.')

            # returns a `DecodedFilterEpochsResult`
            directional_merged_decoders_result.all_directional_ripple_filter_epochs_decoder_result = directional_merged_decoders_result.all_directional_pf1D_Decoder.decode_specific_epochs(spikes_df=deepcopy(get_proper_global_spikes_df(owning_pipeline_reference)), filter_epochs=replay_epochs_df,
                                                                                                                                                                                            decoding_time_bin_size=ripple_decoding_time_bin_size, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=False)
        else:
            ripple_decoding_time_bin_size = None

        directional_merged_decoders_result.perform_compute_marginals() # this only works for the pseudo2D decoder, not the individual 1D ones

        # directional_merged_decoders_result_dict: Dict[types.DecoderName, DirectionalPseudo2DDecodersResult] = {}

        decoder_laps_filter_epochs_decoder_result_dict: DecodedEpochsResultsDict = {}
        decoder_ripple_filter_epochs_decoder_result_dict: DecodedEpochsResultsDict = {}
        
        for a_name, a_decoder in track_templates.get_decoders_dict().items():
            # external-function way:
            decoder_laps_filter_epochs_decoder_result_dict[a_name], decoder_ripple_filter_epochs_decoder_result_dict[a_name] = _compute_lap_and_ripple_epochs_decoding_for_decoder(a_decoder, curr_active_pipeline, desired_laps_decoding_time_bin_size=laps_decoding_time_bin_size, desired_ripple_decoding_time_bin_size=ripple_decoding_time_bin_size, epochs_filtering_mode=EpochFilteringMode.DropShorter)

        return directional_merged_decoders_result, (decoder_laps_filter_epochs_decoder_result_dict, decoder_ripple_filter_epochs_decoder_result_dict)
        
    def _update_result_laps(a_result: DecodedFilterEpochsResult, laps_df: pd.DataFrame) -> pd.DataFrame:
        """ captures nothing. Can reusing the same laps_df as it makes no modifications to it. 
        
        e.g. a_result=output_alt_directional_merged_decoders_result[a_sweep_tuple]
        """
        result_laps_epochs_df: pd.DataFrame = a_result.laps_epochs_df
        ## 2024-01-17 - Updates the `a_directional_merged_decoders_result.laps_epochs_df` with both the ground-truth values and the decoded predictions
        result_laps_epochs_df['maze_id'] = laps_df['maze_id'].to_numpy()[np.isin(laps_df['lap_id'], result_laps_epochs_df['lap_id'])] # this works despite the different size because of the index matching
        ## add the 'is_LR_dir' groud-truth column in:
        result_laps_epochs_df['is_LR_dir'] = laps_df['is_LR_dir'].to_numpy()[np.isin(laps_df['lap_id'], result_laps_epochs_df['lap_id'])] # this works despite the different size because of the index matching
        
        laps_directional_marginals, laps_directional_all_epoch_bins_marginal, laps_most_likely_direction_from_decoder, laps_is_most_likely_direction_LR_dir = a_result.laps_directional_marginals_tuple
        laps_track_identity_marginals, laps_track_identity_all_epoch_bins_marginal, laps_most_likely_track_identity_from_decoder, laps_is_most_likely_track_identity_Long = a_result.laps_track_identity_marginals_tuple
        ## Add the decoded results to the laps df:
        result_laps_epochs_df['is_most_likely_track_identity_Long'] = laps_is_most_likely_track_identity_Long
        result_laps_epochs_df['is_most_likely_direction_LR'] = laps_is_most_likely_direction_LR_dir

        ## re-apply the laps changes:
        a_result.laps_epochs_df = result_laps_epochs_df # 2024-04-05 - think this is good so the result has the updated columns, but not exactly certain.

        return result_laps_epochs_df


    # BEGIN FUNCTION BODY ________________________________________________________________________________________________ #
    should_output_lap_decoding_performance_info: bool = False

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name # '2006-6-08_14-26-15'
    #TODO 2024-11-19 02:05: - [ ] Depricated in favor of using `curr_active_pipeline.build_complete_session_identifier_filename_string(...)`
    _, _, custom_suffix = curr_active_pipeline.get_custom_pipeline_filenames_from_parameters() # this `custom_suffix` is correct and not duplicated
    # curr_active_pipeline.get
    #TODO 2024-11-19 00:11: - [ ] Get proper names
    if len(custom_suffix) > 0:
        if additional_session_context is not None:
            if isinstance(additional_session_context, dict):
                additional_session_context = IdentifyingContext(**additional_session_context)
            ## easiest to update as dict:	
            additional_session_context = additional_session_context.to_dict()
            ## do not duplicate context:

            existing_custom_suffix: str = (additional_session_context.get('custom_suffix', '') or '')
            print(f'final_custom_suffix: "{existing_custom_suffix}"')	
            final_custom_suffix: str = existing_custom_suffix # 
            found_existing_same_custom_suffix_idx: int = existing_custom_suffix.find(custom_suffix)
            if found_existing_same_custom_suffix_idx > -1:
                # prevent duplication of custom suffix:
                print(f'\tdropping "{custom_suffix}" to prevent duplication...')	
                final_custom_suffix = final_custom_suffix.replace(custom_suffix, '') # drop the custom_suffix so it isn't duplicated

            final_custom_suffix = final_custom_suffix + custom_suffix ## add it back on to the end, so there's only one repetition.
            print(f'final_custom_suffix: "{final_custom_suffix}"')	
            # additional_session_context['custom_suffix'] = (additional_session_context.get('custom_suffix', '') or '') + custom_suffix # this is where the duplication happens
            additional_session_context['custom_suffix'] =  final_custom_suffix
            additional_session_context = IdentifyingContext(**additional_session_context)
            
        else:
            additional_session_context = IdentifyingContext(custom_suffix=custom_suffix)
    
    assert (additional_session_context is not None), f"perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function: additional_session_context is None even after trying to add the computation params as additional_session_context"
    # active_context = curr_active_pipeline.get_session_context()
    if additional_session_context is not None:
        if isinstance(additional_session_context, dict):
            additional_session_context = IdentifyingContext(**additional_session_context)
        active_context = (curr_active_pipeline.get_session_context() | additional_session_context)
        # if len(custom_suffix) == 0:
        session_ctxt_key:str = active_context.get_description(separator='|', subset_includelist=(IdentifyingContext._get_session_context_keys() + list(additional_session_context.keys())))
        # CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}-{additional_session_context.get_description()}"
        # else:
        # 	session_ctxt_key:str = active_context.get_description(separator='|', subset_includelist=(IdentifyingContext._get_session_context_keys() + list(additional_session_context.keys()))) + f'|{custom_suffix}'
        # 	CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}-{additional_session_context.get_description()}-{custom_suffix}"
    else:
        active_context = curr_active_pipeline.get_session_context()
        session_ctxt_key:str = active_context.get_description(separator='|', subset_includelist=IdentifyingContext._get_session_context_keys())
        # if len(custom_suffix) == 0:
        # CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
        # else:
        # 	session_ctxt_key:str = session_ctxt_key + custom_suffix
        # 	CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}-{custom_suffix}"

    active_context = None
    
    print(f'\tactive_context: {active_context}')
    print(f'\tsession_ctxt_key: {session_ctxt_key}')
    # print(f'\tCURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')
    
    ## INPUT PARAMETER: time_bin_size sweep paraemters    
    if custom_all_param_sweep_options is None:
        if desired_shared_decoding_time_bin_sizes is None:
            # desired_shared_decoding_time_bin_sizes = np.linspace(start=0.030, stop=0.10, num=6) ####### <<<------ Default sweep is defined here
            # desired_shared_decoding_time_bin_sizes = np.array([0.025, 0.030, 0.044, 0.050, 0.058, 0.072, 0.086, 0.100, 0.250, 1.5]) ####### <<<------ Default sweep is defined here
            # desired_shared_decoding_time_bin_sizes = np.array([0.025, 0.030, 0.044, 0.050, 0.058, 0.072, 0.086, 0.100]) ####### <<<------ Default sweep is defined here
            # desired_shared_decoding_time_bin_sizes = np.array([0.025, 0.030, 0.044, 0.050, 0.058, 0.072, 0.086, 0.100])
            # desired_shared_decoding_time_bin_sizes = np.array([0.025, 0.030, 0.044, 0.050, 0.058,])
            desired_shared_decoding_time_bin_sizes = np.array([0.025, 0.058,])

        # Shared time bin sizes
        custom_all_param_sweep_options, param_sweep_option_n_values = parameter_sweeps(desired_shared_decoding_time_bin_size=desired_shared_decoding_time_bin_sizes, use_single_time_bin_per_epoch=[False], minimum_event_duration=[desired_shared_decoding_time_bin_sizes[-1]]) # with Ripples

        # ## Laps Only:
        # custom_all_param_sweep_options, param_sweep_option_n_values = parameter_sweeps(desired_laps_decoding_time_bin_size=desired_shared_decoding_time_bin_sizes,
        #                                                                         use_single_time_bin_per_epoch=[False],
        #                                                                         minimum_event_duration=[desired_shared_decoding_time_bin_sizes[-1]])

    else:
        assert desired_shared_decoding_time_bin_sizes is None, f"when providing `custom_all_param_sweep_options`, desired_shared_decoding_time_bin_sizes must be None (not specified)."


    all_param_sweep_options = custom_all_param_sweep_options

    ## Perfrom the computations:
    rank_order_results = curr_active_pipeline.global_computation_results.computed_data.get('RankOrder', None)
    if rank_order_results is not None:
        minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
        included_qclu_values: List[int] = rank_order_results.included_qclu_values
    else:        
        ## get from parameters:
        minimum_inclusion_fr_Hz: float = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
        included_qclu_values: List[int] = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values
        
    # DirectionalMergedDecoders: Get the result after computation:
    directional_laps_results = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps'] # : "DirectionalLapsResult"
    track_templates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values) # non-shared-only -- !! Is minimum_inclusion_fr_Hz=None the issue/difference? : "TrackTemplates"

    ## Copy the default result:
    directional_merged_decoders_result: DirectionalPseudo2DDecodersResult = curr_active_pipeline.global_computation_results.computed_data['DirectionalMergedDecoders']
    alt_directional_merged_decoders_result: DirectionalPseudo2DDecodersResult = deepcopy(directional_merged_decoders_result)
    out_path, out_path_filenname_str, out_path_basename_str = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=self.BATCH_DATE_TO_USE, data_identifier_str="(time_bin_size_sweep_results)", parent_output_path=self.collected_outputs_path.resolve(), out_extension='.h5')
    print(f'\tout_path_str: "{out_path_filenname_str}"')
    print(f'\tout_path: "{out_path}"')
    
    # Ensure it has the 'lap_track' column
    ## Compute the ground-truth information using the position information:
    # adds columns: ['maze_id', 'is_LR_dir']
    t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
    laps_obj: Laps = curr_active_pipeline.sess.laps
    laps_obj.update_lap_dir_from_net_displacement(pos_input=curr_active_pipeline.sess.position)
    laps_obj.update_maze_id_if_needed(t_start=t_start, t_delta=t_delta, t_end=t_end)
    laps_df = laps_obj.to_dataframe()
    assert 'maze_id' in laps_df.columns, f"laps_df is still missing the 'maze_id' column after calling `laps_obj.update_maze_id_if_needed(...)`. laps_df.columns: {list(laps_df.columns)}"

    # # BEGIN BLOCK ________________________________________________________________________________________________________ #

    # BEGIN BLOCK 2 - modernizing from `_perform_compute_custom_epoch_decoding`  ________________________________________________________________________________________________________ #
    
    # Uses: session_ctxt_key, all_param_sweep_options
    output_alt_directional_merged_decoders_result: Dict[Tuple, DirectionalPseudo2DDecodersResult] = {} # empty dict
    output_directional_decoders_epochs_decode_results_dict: Dict[Tuple, DecoderDecodedEpochsResult] = {} # `_decode_and_evaluate_epochs_using_directional_decoders`-style output

    output_laps_decoding_accuracy_results_dict = {} # empty dict
    output_extracted_result_tuples = {}


    for a_sweep_dict in all_param_sweep_options:
        ## Looks like each iteration of the loop serves to update: `output_alt_directional_merged_decoders_result`, `output_extracted_result_tuples`, `output_directional_decoders_epochs_decode_results_dict`, 
        a_sweep_tuple = frozenset(a_sweep_dict.items())
        print(f'\ta_sweep_dict: {a_sweep_dict}')

        output_alt_directional_merged_decoders_result[a_sweep_tuple], (decoder_laps_filter_epochs_decoder_result_dict, decoder_ripple_filter_epochs_decoder_result_dict) = _try_all_templates_decode(curr_active_pipeline, alt_directional_merged_decoders_result, **a_sweep_dict)
        an_alt_dir_Pseudo2D_decoders_result = output_alt_directional_merged_decoders_result[a_sweep_tuple]

        ## Decode epochs for all four decoders:
        laps_time_bin_marginals_df: pd.DataFrame = an_alt_dir_Pseudo2D_decoders_result.laps_time_bin_marginals_df.copy()
        laps_all_epoch_bins_marginals_df: pd.DataFrame = an_alt_dir_Pseudo2D_decoders_result.laps_all_epoch_bins_marginals_df.copy()
        
        ## Ripples:
        ripple_time_bin_marginals_df: pd.DataFrame = an_alt_dir_Pseudo2D_decoders_result.ripple_time_bin_marginals_df.copy() ## calling .copy() is triggering an issue with the @property `ripple_time_bin_marginals_df`
        ripple_all_epoch_bins_marginals_df: pd.DataFrame = an_alt_dir_Pseudo2D_decoders_result.ripple_all_epoch_bins_marginals_df.copy()

        session_name = curr_session_name
        curr_session_t_delta = t_delta
        
        for a_df, a_time_bin_column_name in zip((laps_time_bin_marginals_df, laps_all_epoch_bins_marginals_df, ripple_time_bin_marginals_df, ripple_all_epoch_bins_marginals_df), ('t_bin_center', 'lap_start_t', 't_bin_center', 'ripple_start_t')):
            ## Add the session-specific columns:
            a_df = add_session_df_columns(a_df, session_name, curr_session_t_delta, a_time_bin_column_name)

            
            #TODO 2024-07-05 20:53: - [ ] Note that these new columns aren't added back to the source `an_alt_dir_Pseudo2D_decoders_result`
        ## Build the output tuple:
        output_extracted_result_tuples[a_sweep_tuple] = (laps_time_bin_marginals_df, laps_all_epoch_bins_marginals_df, ripple_time_bin_marginals_df, ripple_all_epoch_bins_marginals_df) # output tuples are extracted here, where changes are needed I think
        
        ## Laps:
        # desired_laps_decoding_time_bin_size_str: str = a_sweep_str_params.get('desired_laps_decoding_time_bin_size', None)
        laps_decoding_time_bin_size: float = an_alt_dir_Pseudo2D_decoders_result.laps_decoding_time_bin_size
        # ripple_decoding_time_bin_size: float = v.ripple_decoding_time_bin_size
        actual_laps_decoding_time_bin_size_str: str = str(laps_decoding_time_bin_size)
        if save_hdf and (actual_laps_decoding_time_bin_size_str is not None):
            laps_time_bin_marginals_df.to_hdf(out_path, key=f'{session_ctxt_key}/{actual_laps_decoding_time_bin_size_str}/laps_time_bin_marginals_df', format='table', data_columns=True)
            laps_all_epoch_bins_marginals_df.to_hdf(out_path, key=f'{session_ctxt_key}/{actual_laps_decoding_time_bin_size_str}/laps_all_epoch_bins_marginals_df', format='table', data_columns=True)

        ## Ripple .h5 export:
        ripple_decoding_time_bin_size: float = an_alt_dir_Pseudo2D_decoders_result.ripple_decoding_time_bin_size
        actual_ripple_decoding_time_bin_size_str: str = str(ripple_decoding_time_bin_size)
        if save_hdf and (actual_ripple_decoding_time_bin_size_str is not None):
            ripple_time_bin_marginals_df.to_hdf(out_path, key=f'{session_ctxt_key}/{actual_ripple_decoding_time_bin_size_str}/ripple_time_bin_marginals_df', format='table', data_columns=True)
            ripple_all_epoch_bins_marginals_df.to_hdf(out_path, key=f'{session_ctxt_key}/{actual_ripple_decoding_time_bin_size_str}/ripple_all_epoch_bins_marginals_df', format='table', data_columns=True)

        
        # get the current lap object and determine the percentage correct:
        if should_output_lap_decoding_performance_info:
            result_laps_epochs_df: pd.DataFrame = _update_result_laps(a_result=an_alt_dir_Pseudo2D_decoders_result, laps_df=laps_df)
            (is_decoded_track_correct, is_decoded_dir_correct, are_both_decoded_properties_correct), (percent_laps_track_identity_estimated_correctly, percent_laps_direction_estimated_correctly, percent_laps_estimated_correctly) = LapDecodingGroundTruth._check_result_laps_epochs_df_performance(result_laps_epochs_df)
            output_laps_decoding_accuracy_results_dict[laps_decoding_time_bin_size] = (percent_laps_track_identity_estimated_correctly, percent_laps_direction_estimated_correctly, percent_laps_estimated_correctly)



        # `_decode_and_evaluate_epochs_using_directional_decoders` post compute ______________________________________________ #

        ## Recompute the epoch scores/metrics such as radon transform and wcorr:
        (decoder_laps_filter_epochs_decoder_result_dict, decoder_ripple_filter_epochs_decoder_result_dict), merged_df_outputs_tuple, raw_dict_outputs_tuple = _compute_all_df_score_metrics(directional_merged_decoders_result=an_alt_dir_Pseudo2D_decoders_result, track_templates=track_templates,
                                                                                                                                                                                            decoder_laps_filter_epochs_decoder_result_dict=decoder_laps_filter_epochs_decoder_result_dict,
                                                                                                                                                                                            decoder_ripple_filter_epochs_decoder_result_dict=decoder_ripple_filter_epochs_decoder_result_dict,
                                                                                                                                                                                            # spikes_df=deepcopy(curr_active_pipeline.sess.spikes_df),
                                                                                                                                                                                            spikes_df=get_proper_global_spikes_df(curr_active_pipeline, minimum_inclusion_fr_Hz=curr_active_pipeline.global_computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values),
                                                                                                                                                                                            should_skip_radon_transform=True, suppress_exceptions=suppress_exceptions)
        
        laps_radon_transform_merged_df, ripple_radon_transform_merged_df, laps_weighted_corr_merged_df, ripple_weighted_corr_merged_df, laps_simple_pf_pearson_merged_df, ripple_simple_pf_pearson_merged_df = merged_df_outputs_tuple ## Here is where `ripple_weighted_corr_merged_df` is being returned (badly)
        decoder_laps_radon_transform_df_dict, decoder_ripple_radon_transform_df_dict, decoder_laps_radon_transform_extras_dict, decoder_ripple_radon_transform_extras_dict, decoder_laps_weighted_corr_df_dict, decoder_ripple_weighted_corr_df_dict = raw_dict_outputs_tuple

        ripple_decoding_time_bin_size = an_alt_dir_Pseudo2D_decoders_result.ripple_decoding_time_bin_size
        laps_decoding_time_bin_size = an_alt_dir_Pseudo2D_decoders_result.laps_decoding_time_bin_size
        pos_bin_size = an_alt_dir_Pseudo2D_decoders_result.all_directional_pf1D_Decoder.pos_bin_size

        ## This is where the result is being built, so this must be where the wrong merged _df is being made!
        curr_sweep_directional_decoders_epochs_decode_result: DecoderDecodedEpochsResult = DecoderDecodedEpochsResult(is_global=True, **{'pos_bin_size': pos_bin_size, 'ripple_decoding_time_bin_size':ripple_decoding_time_bin_size, 'laps_decoding_time_bin_size':laps_decoding_time_bin_size,
                                                                                                'decoder_laps_filter_epochs_decoder_result_dict':decoder_laps_filter_epochs_decoder_result_dict,
            'decoder_ripple_filter_epochs_decoder_result_dict':decoder_ripple_filter_epochs_decoder_result_dict, 'decoder_laps_radon_transform_df_dict':decoder_laps_radon_transform_df_dict, 'decoder_ripple_radon_transform_df_dict':decoder_ripple_radon_transform_df_dict,
            'decoder_laps_radon_transform_extras_dict': decoder_laps_radon_transform_extras_dict, 'decoder_ripple_radon_transform_extras_dict': decoder_ripple_radon_transform_extras_dict,
            'laps_weighted_corr_merged_df': laps_weighted_corr_merged_df, 'ripple_weighted_corr_merged_df': ripple_weighted_corr_merged_df, 'decoder_laps_weighted_corr_df_dict': decoder_laps_weighted_corr_df_dict, 'decoder_ripple_weighted_corr_df_dict': decoder_ripple_weighted_corr_df_dict,
            'laps_simple_pf_pearson_merged_df': laps_simple_pf_pearson_merged_df, 'ripple_simple_pf_pearson_merged_df': ripple_simple_pf_pearson_merged_df,
            })
        output_directional_decoders_epochs_decode_results_dict[a_sweep_tuple] = curr_sweep_directional_decoders_epochs_decode_result
    
    # END FOR a_sweep_dict in all_param_sweep_options



    # END BLOCK __________________________________________________________________________________________________________ #

    if should_output_lap_decoding_performance_info:
        ## Output the performance:
        output_laps_decoding_accuracy_results_df: pd.DataFrame = pd.DataFrame(output_laps_decoding_accuracy_results_dict.values(), index=output_laps_decoding_accuracy_results_dict.keys(), 
                        columns=['percent_laps_track_identity_estimated_correctly',
                                'percent_laps_direction_estimated_correctly',
                                'percent_laps_estimated_correctly'])
        output_laps_decoding_accuracy_results_df.index.name = 'laps_decoding_time_bin_size'
        ## Save out the laps peformance result
        if save_hdf:
            output_laps_decoding_accuracy_results_df.to_hdf(out_path, key=f'{session_ctxt_key}/laps_decoding_accuracy_results', format='table', data_columns=True)
    else:
        output_laps_decoding_accuracy_results_df = None

    
    ## Call the subfunction to process the time_bin_size swept result and produce combined output dataframes:
    combined_multi_timebin_outputs_tuple = _subfn_process_time_bin_swept_results(output_extracted_result_tuples, active_context=active_context)
    # Unpacking:    
    # (several_time_bin_sizes_laps_df, laps_out_path, several_time_bin_sizes_time_bin_laps_df, laps_time_bin_marginals_out_path), (several_time_bin_sizes_ripple_df, ripple_out_path, several_time_bin_sizes_time_bin_ripple_df, ripple_time_bin_marginals_out_path) = combined_multi_timebin_outputs_tuple
    
    # combined_multi_timebin_outputs_tuple
    

    # add to output dict
    # across_session_results_extended_dict['compute_and_export_marginals_dfs_completion_function'] = _out
    across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function'] = [out_path, output_laps_decoding_accuracy_results_df, output_extracted_result_tuples, combined_multi_timebin_outputs_tuple]

    if return_full_decoding_results:
        # output_alt_directional_merged_decoders_result: Dict[Tuple, DirectionalPseudo2DDecodersResult]
        across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function'].append(output_alt_directional_merged_decoders_result) # append the real full results
        across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function'].append(output_directional_decoders_epochs_decode_results_dict) # append the real full results

        ## Save out the laps peformance result
        if save_hdf:
            ## figure out how to save the actual dict out to HDF
            print(f'`return_full_decoding_results` is True and `save_hdf` is True, but I do not yet know how to propperly output the `output_alt_directional_merged_decoders_result`')
            # for a_sweep_dict in all_param_sweep_options:
            #     a_sweep_tuple = frozenset(a_sweep_dict.items())
            #     print(f'a_sweep_dict: {a_sweep_dict}')
            #     # Convert parameters to string because Parquet supports metadata as string
            #     a_sweep_str_params = {key: str(value) for key, value in a_sweep_dict.items() if value is not None}
            #     a_directional_merged_decoders_result: DirectionalPseudo2DDecodersResult = output_alt_directional_merged_decoders_result[a_sweep_tuple]

            #     # 2024-04-03 `DirectionalPseudo2DDecodersResult` is actually missing a `to_hdf` implementation, so no dice.

        #     output_alt_directional_merged_decoders_result.to_hdf(out_path, key=f'{session_ctxt_key}/alt_directional_merged_decoders_result')
        # across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function'] = tuple(across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function'])


    # across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function'] ## add the output files?
    
    ## UNPACKING
    # # with `return_full_decoding_results == False`
    # out_path, output_laps_decoding_accuracy_results_df, output_extracted_result_tuples, combined_multi_timebin_outputs_tuple, output_saved_individual_sweep_files_dict = across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function']

    # # with `return_full_decoding_results == True`
    # out_path, output_laps_decoding_accuracy_results_df, output_extracted_result_tuples, combined_multi_timebin_outputs_tuple, output_full_directional_merged_decoders_result, output_saved_individual_sweep_files_dict = across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function']


    # can unpack like:
    (several_time_bin_sizes_laps_df, laps_out_path, several_time_bin_sizes_time_bin_laps_df, laps_time_bin_marginals_out_path), (several_time_bin_sizes_ripple_df, ripple_out_path, several_time_bin_sizes_time_bin_ripple_df, ripple_time_bin_marginals_out_path) = combined_multi_timebin_outputs_tuple
    _temp_saved_files_dict = {'laps_out_path': laps_out_path, 'laps_time_bin_marginals_out_path': laps_time_bin_marginals_out_path, 'ripple_out_path': ripple_out_path, 'ripple_time_bin_marginals_out_path': ripple_time_bin_marginals_out_path}
    print(f'>>>>>>>>>> exported files: {_temp_saved_files_dict}\n\n')
    
    # 2024-07-12 - Export computed CSVs in here?!?! ______________________________________________________________________ #
    ## INPUTS: active_context (from before), should be correct
    t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()

    for a_sweep_tuple, a_directional_decoders_epochs_decode_result in output_directional_decoders_epochs_decode_results_dict.items():
        # active_context = curr_active_pipeline.get_session_context()
        # a_sweep_tuple
        ## add the additional contexts:
        # a_sweep_active_context = deepcopy(active_context).adding_context_if_missing(custom_replay_name='TESTNEW', time_bin_size=directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size)
        # additional_session_context = None
        # try:
        # 	if custom_suffix is not None:
        # 		additional_session_context = IdentifyingContext(custom_suffix=custom_suffix)
        # 		print(f'Using custom suffix: "{custom_suffix}" - additional_session_context: "{additional_session_context}"')
        # except NameError as err:
        # 	additional_session_context = None
        # 	print(f'NO CUSTOM SUFFIX.')    

        decoder_user_selected_epoch_times_dict, any_good_selected_epoch_times = DecoderDecodedEpochsResult.load_user_selected_epoch_times(curr_active_pipeline, track_templates=track_templates)
        print(f'\tComputation complete. Exporting .CSVs...')

        # 2024-03-04 - Filter out the epochs based on the criteria: -- #TODO 2024-07-12 08:30: - [ ] This is nearly certainly going to ruin it
        global_epoch_name = curr_active_pipeline.find_Global_epoch_name()
        filtered_epochs_df, active_spikes_df = filter_and_update_epochs_and_spikes(curr_active_pipeline, global_epoch_name, track_templates, epoch_id_key_name='ripple_epoch_id', no_interval_fill_value=-1)
        filtered_valid_epoch_times = filtered_epochs_df[['start', 'stop']].to_numpy()

        ## Export CSVs:
        _output_csv_paths = a_directional_decoders_epochs_decode_result.export_csvs(parent_output_path=self.collected_outputs_path.resolve(), active_context=active_context, session_name=curr_session_name, curr_session_t_delta=t_delta,
                                                                                        user_annotation_selections={'ripple': any_good_selected_epoch_times},
                                                                                        valid_epochs_selections={'ripple': filtered_valid_epoch_times},
                                                                                        custom_export_df_to_csv_fn=custom_export_df_to_csv_fn, 
                                                                                    )
        print(f'\t>>>>>>>>>> exported files: {_output_csv_paths}\n\n')
        for k, v in _output_csv_paths.items():
            ## current iteration only
            if k not in _temp_saved_files_dict:
                _temp_saved_files_dict[k] = [] # initialize an empty array for this key
            _temp_saved_files_dict[k].append(v) ## append the path to the output files dict				

    ## update output files:
    across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function'].append(_temp_saved_files_dict)
    
    across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function'] = tuple(across_session_results_extended_dict['perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function'])
    

    print(f'>>\t done with {curr_session_context}')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['CSVs', 'export', 'across-sessions', 'batch', 'single-time-bin-size', 'ripple_all_scores_merged_df', 'DIRECTIONAL-ONLY'], input_requires=['DirectionalLaps', 'RankOrder', 'DirectionalDecodersEpochsEvaluations'], output_provides=[], uses=['filter_and_update_epochs_and_spikes', 'DecoderDecodedEpochsResult', 'DecoderDecodedEpochsResult.export_csvs', 'HeuristicReplayScoring.compute_all_heuristic_scores', 'HeuristicsResult.build_ripple_subsequences_df'], used_by=[], creation_date='2024-04-27 21:20', related_items=[])
def compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                               ripple_decoding_time_bin_size_override: Optional[float]=None, laps_decoding_time_bin_size_override: Optional[float]=None,
                                                needs_recompute_heuristics: bool = False, force_recompute_all_decoding: bool = False,
                                                should_skip_radon_transform: bool = False, n_jobs: int = 6,
                                                save_hdf:bool=True, allow_append_to_session_h5_file:bool=True, max_ignore_bins: float = 2, same_thresh_cm: float = 10.7, max_jump_distance_cm: float = 60.0) -> dict:
    """
    Aims to export the results of the global 'directional_decoders_evaluate_epochs' calculation

    Exports: 'ripple_all_scores_merged_df', and after regular PBE heuristics `(ripple_heuristic_subsequences_df)_tbin-…` via `HeuristicsResult.build_ripple_subsequences_df`.

    Uses result computed by `_decode_and_evaluate_epochs_using_directional_decoders`

    
    Updates: ['DirectionalDecodersEpochsEvaluations'


    Exports:

    "K:/scratch/collected_outputs/2024-11-26_Lab-kdiba_gor01_one_2006-6-09_1-22-43__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(laps_simple_pf_pearson_merged_df)_tbin-0.25.csv"
    "K:/scratch/collected_outputs/2024-11-26_Lab-kdiba_gor01_one_2006-6-09_1-22-43__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(laps_weighted_corr_merged_df)_tbin-0.25.csv"
    
    ## why using the wrong size (0.016)?
    "K:/scratch/collected_outputs/2024-11-26_Lab-kdiba_gor01_one_2006-6-09_1-22-43__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(ripple_all_scores_merged_df)_tbin-0.016.csv"
    "K:/scratch/collected_outputs/2024-11-26_Lab-kdiba_gor01_one_2006-6-09_1-22-43__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(ripple_simple_pf_pearson_merged_df)_tbin-0.016.csv"
    "K:/scratch/collected_outputs/2024-11-26_Lab-kdiba_gor01_one_2006-6-09_1-22-43__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(ripple_weighted_corr_merged_df)_tbin-0.016.csv"
    
    ## why missing the custom_replay suffix?
    "K:/scratch/collected_outputs/2024-11-26_0240AM-kdiba_gor01_one_2006-6-09_1-22-43-(ripple_all_scores_merged_df)_tbin-0.025.csv"
    "K:/scratch/collected_outputs/2024-11-26_0240AM-kdiba_gor01_one_2006-6-09_1-22-43-(laps_simple_pf_pearson_merged_df)_tbin-0.25.csv"
    "K:/scratch/collected_outputs/2024-11-26_0240AM-kdiba_gor01_one_2006-6-09_1-22-43-(laps_weighted_corr_merged_df)_tbin-0.25.csv"
    "K:/scratch/collected_outputs/2024-11-26_0240AM-kdiba_gor01_one_2006-6-09_1-22-43-(ripple_simple_pf_pearson_merged_df)_tbin-0.025.csv"
    "K:/scratch/collected_outputs/2024-11-26_0240AM-kdiba_gor01_one_2006-6-09_1-22-43-(ripple_weighted_corr_merged_df)_tbin-0.025.csv"
    
    if save_hdf:
        "2024-11-26_Lab-kdiba_gor01_one_2006-6-09_1-22-43__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(decoded_posteriors).h5"

    """
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function(global_data_root_parent_path: "{global_data_root_parent_path}", curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)') # ,across_session_results_extended_dict: {across_session_results_extended_dict}
    from pyphocorehelpers.Filesystem.path_helpers import file_uri_from_path
    from pyphocorehelpers.print_helpers import get_now_day_str, get_now_rounded_time_str
    from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DecoderDecodedEpochsResult
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import filter_and_update_epochs_and_spikes
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import _workaround_validate_has_directional_decoded_epochs_heuristic_scoring

    from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicReplayScoring, HeuristicsResult
    from neuropy.utils.result_context import DisplaySpecifyingIdentifyingContext
    from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting
    

    assert self.collected_outputs_path.exists()
    active_context = curr_active_pipeline.get_session_context()
    curr_session_name: str = curr_active_pipeline.session_name # '2006-6-08_14-26-15'
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    print(f'CURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')
    CURR_BATCH_DATE_TO_USE: str = self.BATCH_DATE_TO_USE

    across_session_results_extended_dict['compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function'] = {'ripple_decoding_time_bin_size_override': ripple_decoding_time_bin_size_override,
        'laps_decoding_time_bin_size_override': laps_decoding_time_bin_size_override,
        'needs_recompute_heuristics': needs_recompute_heuristics, 'save_hdf': save_hdf, 'allow_append_to_session_h5_file': allow_append_to_session_h5_file,
        'output_csv_paths': None, 'output_hdf_paths': None, # 'allow_append_to_session_h5_file': allow_append_to_session_h5_file,
        'max_ignore_bins':max_ignore_bins, 'same_thresh_cm':same_thresh_cm, 'max_jump_distance_cm':max_jump_distance_cm,		
    }
    
    # across_session_results_extended_dict['compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function'].update({'output_csv_paths': []})
    # across_session_results_extended_dict['compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function'].update({'output_hdf_paths': []})
    

    def _subfn_custom_export_df_to_csv(export_df: pd.DataFrame, data_identifier_str: str = f'(laps_marginals_df)', parent_output_path: Path=None):
        """ captures CURR_BATCH_DATE_TO_USE, `curr_active_pipeline`, `self`
        """
        output_date_str: str = deepcopy(CURR_BATCH_DATE_TO_USE)
        if (output_date_str is None) or (len(output_date_str) < 1):
            output_date_str = get_now_rounded_time_str(rounded_minutes=10)
        out_path, out_filename, out_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=output_date_str, data_identifier_str=data_identifier_str, parent_output_path=parent_output_path, out_extension='.csv')
        export_df.to_csv(out_path)
        register_batch_output_file(curr_active_pipeline, out_path, metadata=dict(kind='csv', data_identifier_str=data_identifier_str), result_handler=self)
        return out_path 
    

    def _subfn_build_custom_export_to_h5_path(data_identifier_str: str = f'(decoded_posteriors)', a_tbin_size: float=None, parent_output_path: Path=None):
        """ captures CURR_BATCH_DATE_TO_USE, `curr_active_pipeline`
        """
        output_date_str: str = deepcopy(CURR_BATCH_DATE_TO_USE)
        if (output_date_str is None) or (len(output_date_str) < 1):
            output_date_str = get_now_rounded_time_str(rounded_minutes=10)
            
        if (a_tbin_size is not None):
            ## add optional time bin suffix:
            a_tbin_size_str: str = f"{round(a_tbin_size, ndigits=5)}"
            a_data_identifier_str: str = f'{data_identifier_str}_tbin-{a_tbin_size_str}' ## build the identifier '(decoded_posteriors)_tbin-1.5'
            
        out_path, out_filename, out_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=output_date_str, data_identifier_str=a_data_identifier_str, parent_output_path=parent_output_path, out_extension='.h5')
        return out_path 
    

    
    custom_export_df_to_csv_fn = _subfn_custom_export_df_to_csv
    
    ## Doesn't force recompute! Assumes that the DirectionalDecodersEpochsEvaluations result is new
    # curr_active_pipeline.reload_default_computation_functions()
    # batch_extended_computations(curr_active_pipeline, include_includelist=['directional_decoders_evaluate_epochs'], include_global_functions=True, fail_on_exception=True, force_recompute=True)
    
    ## Extract Data:
    directional_laps_results = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps'] # DirectionalLapsResult
    rank_order_results = curr_active_pipeline.global_computation_results.computed_data.get('RankOrder', None)
    if rank_order_results is not None:
        minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
        included_qclu_values: List[int] = rank_order_results.included_qclu_values
    else:        
        ## get from parameters:
        minimum_inclusion_fr_Hz: float = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
        included_qclu_values: List[int] = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values
    track_templates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values) # non-shared-only # TrackTemplates

    if force_recompute_all_decoding:
        ## force recompute all
        print(f'\tforce_recompute_all_decoding is True. dropping previous results.')
        needs_recompute: bool = True # need to recompute if we're lacking result
    else:
        ## try to use previous decoding result (but check it for matching time bin sizes, etc first):
        directional_decoders_epochs_decode_result: DecoderDecodedEpochsResult = curr_active_pipeline.global_computation_results.computed_data.get('DirectionalDecodersEpochsEvaluations', None)
        if (directional_decoders_epochs_decode_result is None):
            needs_recompute: bool = True # need to recompute if we're lacking result
        else:
            needs_recompute: bool = False
            pos_bin_size: float = directional_decoders_epochs_decode_result.pos_bin_size
            prev_computed_ripple_decoding_time_bin_size: float = directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size
            prev_computed_laps_decoding_time_bin_size: float = directional_decoders_epochs_decode_result.laps_decoding_time_bin_size
            if ripple_decoding_time_bin_size_override is not None:
                if ripple_decoding_time_bin_size_override != prev_computed_ripple_decoding_time_bin_size:
                    print(f'ripple_decoding_time_bin_size_override is specfied ({ripple_decoding_time_bin_size_override}) and is not equal to the computed value ({prev_computed_ripple_decoding_time_bin_size}). Will recompmute!')
                    needs_recompute = True
                else: 
                    print(f'ripple_decoding_time_bin_size_override is the same size as computed ({ripple_decoding_time_bin_size_override})')

            if laps_decoding_time_bin_size_override is not None:
                if laps_decoding_time_bin_size_override != prev_computed_laps_decoding_time_bin_size:
                    print(f'laps_decoding_time_bin_size_override is specfied ({laps_decoding_time_bin_size_override}) and is not equal to the computed value ({prev_computed_laps_decoding_time_bin_size}). Will recompmute!')
                    needs_recompute = True
                else:
                    print(f'laps_decoding_time_bin_size_override is the same size as computed ({laps_decoding_time_bin_size_override})')
                

    if needs_recompute:
        ## Drop 'DirectionalDecodersEpochsEvaluations', and recompute
        global_dropped_keys, local_dropped_keys = curr_active_pipeline.perform_drop_computed_result(computed_data_keys_to_drop=['DirectionalDecodersEpochsEvaluations'], debug_print=True) # don't need to drop 'DirectionalMergedDecoders', , just recompute it
        #TODO 2024-11-27 13:24: - [ ] Can't I just use the independent version, `_perform_compute_custom_epoch_decoding(...)` or whatnot?

    if needs_recompute:
        print(f'recompute is needed!')
        curr_active_pipeline.reload_default_computation_functions()
        ## This recreates the Pseudo2D placefields from the 4 directional ones, which is NOT needed and seems a bit excessive.
        curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['merged_directional_placefields'], # 'merged_directional_placefields': `_build_merged_directional_placefields`
                                                        computation_kwargs_list=[{'laps_decoding_time_bin_size': laps_decoding_time_bin_size_override, 'ripple_decoding_time_bin_size': ripple_decoding_time_bin_size_override},],
                                                        enabled_filter_names=None, fail_on_exception=True, debug_print=False) # 'laps_decoding_time_bin_size': None prevents laps recomputation
        
        # 'DirectionalDecodersEpochsEvaluations': `directional_decoders_evaluate_epochs`
        global_dropped_keys, local_dropped_keys = curr_active_pipeline.perform_drop_computed_result(computed_data_keys_to_drop=['DirectionalDecodersEpochsEvaluations'], debug_print=True)
        curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['directional_decoders_evaluate_epochs'], # ,  'directional_decoders_epoch_heuristic_scoring'
                        computation_kwargs_list=[{'should_skip_radon_transform': should_skip_radon_transform, 'n_jobs': n_jobs}], enabled_filter_names=None, fail_on_exception=True, debug_print=False) # 'laps_decoding_time_bin_size': None prevents laps recomputation
        needs_recompute_heuristics = True
        
        ## gets the newly computed value
        directional_decoders_epochs_decode_result = curr_active_pipeline.global_computation_results.computed_data.get('DirectionalDecodersEpochsEvaluations', None) # 'DirectionalDecodersEpochsEvaluations': `directional_decoders_evaluate_epochs`
        assert directional_decoders_epochs_decode_result is not None, f"directional_decoders_epochs_decode_result is None even after recompute!"
        pos_bin_size: float = directional_decoders_epochs_decode_result.pos_bin_size
        newly_computed_ripple_decoding_time_bin_size: float = directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size
        newly_computed_laps_decoding_time_bin_size: float = directional_decoders_epochs_decode_result.laps_decoding_time_bin_size
        print(f'\tnewly_computed_ripple_decoding_time_bin_size: {newly_computed_ripple_decoding_time_bin_size}')
        print(f'\tnewly_computed_laps_decoding_time_bin_size: {newly_computed_laps_decoding_time_bin_size}')
        if ripple_decoding_time_bin_size_override is not None:
            assert ripple_decoding_time_bin_size_override == newly_computed_ripple_decoding_time_bin_size, f'ripple_decoding_time_bin_size_override is specfied ({ripple_decoding_time_bin_size_override}) and is not equal to the computed value ({newly_computed_ripple_decoding_time_bin_size}). ERROR: Should match after computation!'
        if laps_decoding_time_bin_size_override is not None:
            assert laps_decoding_time_bin_size_override == newly_computed_laps_decoding_time_bin_size, f'laps_decoding_time_bin_size_override is specfied ({laps_decoding_time_bin_size_override}) and is not equal to the computed value ({newly_computed_laps_decoding_time_bin_size}). ERROR: Should match after computation!'
    # end if needs_recompute
    
    
    # decoder_laps_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult] = directional_decoders_epochs_decode_result.decoder_laps_filter_epochs_decoder_result_dict
    # decoder_ripple_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult] = directional_decoders_epochs_decode_result.decoder_ripple_filter_epochs_decoder_result_dict

    # Radon Transforms:
    decoder_laps_radon_transform_df_dict = directional_decoders_epochs_decode_result.decoder_laps_radon_transform_df_dict
    decoder_ripple_radon_transform_df_dict = directional_decoders_epochs_decode_result.decoder_ripple_radon_transform_df_dict
    decoder_laps_radon_transform_extras_dict = directional_decoders_epochs_decode_result.decoder_laps_radon_transform_extras_dict
    decoder_ripple_radon_transform_extras_dict = directional_decoders_epochs_decode_result.decoder_ripple_radon_transform_extras_dict

    # Weighted correlations:
    laps_weighted_corr_merged_df: pd.DataFrame = directional_decoders_epochs_decode_result.laps_weighted_corr_merged_df
    ripple_weighted_corr_merged_df: pd.DataFrame = directional_decoders_epochs_decode_result.ripple_weighted_corr_merged_df
    decoder_laps_weighted_corr_df_dict: Dict[str, pd.DataFrame] = directional_decoders_epochs_decode_result.decoder_laps_weighted_corr_df_dict
    decoder_ripple_weighted_corr_df_dict: Dict[str, pd.DataFrame] = directional_decoders_epochs_decode_result.decoder_ripple_weighted_corr_df_dict

    # Pearson's correlations:
    laps_simple_pf_pearson_merged_df: pd.DataFrame = directional_decoders_epochs_decode_result.laps_simple_pf_pearson_merged_df
    ripple_simple_pf_pearson_merged_df: pd.DataFrame = directional_decoders_epochs_decode_result.ripple_simple_pf_pearson_merged_df

    ## FILTERING FOR GOOD ROWS:
    
    ## INPUTS: decoder_ripple_filter_epochs_decoder_result_dict

    # 2024-03-04 - Filter out the epochs based on the criteria:
    global_epoch_name = curr_active_pipeline.find_Global_epoch_name()
    filtered_epochs_df, active_spikes_df = filter_and_update_epochs_and_spikes(curr_active_pipeline, global_epoch_name, track_templates, epoch_id_key_name='ripple_epoch_id', no_interval_fill_value=-1)
    filtered_valid_epoch_times = filtered_epochs_df[['start', 'stop']].to_numpy()

    ## filter the epochs by something and only show those:
    # INPUTS: filtered_epochs_df
    # filtered_ripple_simple_pf_pearson_merged_df = filtered_ripple_simple_pf_pearson_merged_df.epochs.matching_epoch_times_slice(active_epochs_df[['start', 'stop']].to_numpy())

    ## 2024-03-08 - Also constrain the user-selected ones (just to try it):
    decoder_user_selected_epoch_times_dict, any_good_selected_epoch_times = DecoderDecodedEpochsResult.load_user_selected_epoch_times(curr_active_pipeline, track_templates=track_templates)

    ## run 'directional_decoders_epoch_heuristic_scoring',
    directional_decoders_epochs_decode_result.add_all_extra_epoch_columns(curr_active_pipeline, track_templates=track_templates, required_min_percentage_of_active_cells=0.33333333, debug_print=True)

    
    # 🟪 2024-02-29 - `compute_pho_heuristic_replay_scores` - updates `directional_decoders_epochs_decode_result.decoder_ripple_filter_epochs_decoder_result_dict`
    _out_new_scores = None
    _out_new_partition_result_dict = None
    if (needs_recompute_heuristics or (not _workaround_validate_has_directional_decoded_epochs_heuristic_scoring(curr_active_pipeline))):
        print(f'\tmissing heuristic columns. Recomputing:')
        directional_decoders_epochs_decode_result.decoder_ripple_filter_epochs_decoder_result_dict, _out_new_scores, _out_new_partition_result_dict = HeuristicReplayScoring.compute_all_heuristic_scores(track_templates=track_templates,
                                                                                     a_decoded_filter_epochs_decoder_result_dict=directional_decoders_epochs_decode_result.decoder_ripple_filter_epochs_decoder_result_dict, max_ignore_bins=max_ignore_bins, same_thresh_cm=same_thresh_cm, max_jump_distance_cm=max_jump_distance_cm)
        print(f'\tdone recomputing heuristics.')


    print(f'\tComputation complete. Exporting .CSVs...')
    print(f"\t\t ripple_decoding_time_bin_size_override: {ripple_decoding_time_bin_size_override}")
    print(f"\t\t directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size: {directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size}")
    # print(f"\t\t directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size: {directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size}")
    ## Export CSVs:
    t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
    _output_csv_paths = directional_decoders_epochs_decode_result.export_csvs(parent_output_path=self.collected_outputs_path.resolve(), active_context=active_context, session_name=curr_session_name, curr_session_t_delta=t_delta,
                                                                              user_annotation_selections={'ripple': any_good_selected_epoch_times},
                                                                              valid_epochs_selections={'ripple': filtered_valid_epoch_times},
                                                                              custom_export_df_to_csv_fn=custom_export_df_to_csv_fn,
                                                                              should_export_complete_all_scores_df=True, export_df_variable_names=[], # `export_df_variable_names=[]` means export no non-complete dfs
                                                                              )

    ## Flatten + export heuristic subsequence intervals (one row per contiguous subsequence) after regular PBE heuristics:
    a_heuristics_result: Optional[HeuristicsResult] = curr_active_pipeline.global_computation_results.computed_data.get('Heuristics', None)
    ripple_subsequences_df: Optional[pd.DataFrame] = None
    partition_result_dict_for_export = _out_new_partition_result_dict
    did_recompute_heuristics: bool = (_out_new_partition_result_dict is not None)
    if partition_result_dict_for_export is None and (a_heuristics_result is not None):
        partition_result_dict_for_export = a_heuristics_result.partition_result_dict
        if not did_recompute_heuristics:
            ripple_subsequences_df = a_heuristics_result.ripple_subsequences_df
    ## Always rebuild from fresh partition after heuristic recompute; otherwise rebuild only when missing:
    if did_recompute_heuristics or ((ripple_subsequences_df is None) and (partition_result_dict_for_export is not None)):
        if partition_result_dict_for_export is not None:
            ripple_subsequences_df = HeuristicsResult.build_ripple_subsequences_df(partition_result_dict=partition_result_dict_for_export, a_decoded_filter_epochs_decoder_result_dict=directional_decoders_epochs_decode_result.decoder_ripple_filter_epochs_decoder_result_dict)
            if a_heuristics_result is not None:
                a_heuristics_result.ripple_subsequences_df = ripple_subsequences_df
                a_heuristics_result.partition_result_dict = partition_result_dict_for_export
                if _out_new_scores is not None:
                    a_heuristics_result.heuristic_scores_df_dict = _out_new_scores
            else:
                a_heuristics_result = HeuristicsResult(is_global=True, heuristic_scores_df_dict=_out_new_scores, partition_result_dict=partition_result_dict_for_export, ripple_subsequences_df=ripple_subsequences_df)
                curr_active_pipeline.global_computation_results.computed_data['Heuristics'] = a_heuristics_result
    if (ripple_subsequences_df is not None) and (len(ripple_subsequences_df) > 0):
        a_tbin_size_str: str = f"{round(float(directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size), ndigits=5)}"
        a_data_identifier_str: str = f'(ripple_heuristic_subsequences_df)_tbin-{a_tbin_size_str}'
        ripple_heuristic_subsequences_csv_path = custom_export_df_to_csv_fn(ripple_subsequences_df, data_identifier_str=a_data_identifier_str, parent_output_path=self.collected_outputs_path.resolve())
        _output_csv_paths['ripple_heuristic_subsequences_df'] = ripple_heuristic_subsequences_csv_path

    ## Spatial subsequences stored by `spatial_subsequence_extraction` (empty frames are written; a missing attribute is skipped):
    spatial_result = curr_active_pipeline.global_computation_results.computed_data.get('SpatialSubsequences', None)
    if spatial_result is not None:
        spatial_tbin_size_str: str = f"{round(float(directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size), ndigits=5)}"
        for spatial_attr_name, spatial_identifier in (('spatial_subsequences_df', '(spatial_subsequences_df)'), ('spatial_subsequences_v2_df', '(spatial_subsequences_v2_df)')):
            spatial_df = getattr(spatial_result, spatial_attr_name, None)
            if spatial_df is None:
                continue
            spatial_csv_path = custom_export_df_to_csv_fn(spatial_df, data_identifier_str=f'{spatial_identifier}_tbin-{spatial_tbin_size_str}', parent_output_path=self.collected_outputs_path.resolve())
            _output_csv_paths[spatial_attr_name] = spatial_csv_path
            print(f'\texported {spatial_attr_name} ({int(len(spatial_df))} rows) -> {Path(spatial_csv_path).resolve().as_uri()}', flush=True)
        ## END for spatial_attr_name, spatial_identifier in (('spatial_subsequences_df', '(spatial_subsequences_df)'), ('spatial_subsequences_v2_df', '(spatial_subsequences_v2_df)'))...

    _output_csv_paths_info_str: str = '\n'.join([f'{a_name}: "{a_path}"' for a_name, a_path in _output_csv_paths.items()])
    # print(f'\t\t\tCSV Paths: {_output_csv_paths}\n')
    print(f'\t\t\tCSV Paths: {_output_csv_paths_info_str}\n')
    across_session_results_extended_dict['compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function'].update({'output_csv_paths': _output_csv_paths})
    
    
    
    # Export HDF5 ________________________________________________________________________________________________________ #
    if save_hdf:
        ## Exports: "2024-11-26_Lab-kdiba_gor01_one_2006-6-09_1-22-43__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(decoded_posteriors).h5"
        print(f'save_hdf == True, so exporting posteriors to HDF file...')
        # parent_output_path = self.collected_outputs_path.resolve()
        save_path: Path = _subfn_build_custom_export_to_h5_path(data_identifier_str='(decoded_posteriors)', a_tbin_size=directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size, parent_output_path=self.collected_outputs_path.resolve())
        # save_path = Path(f'output/{BATCH_DATE_TO_USE}_newest_all_decoded_epoch_posteriors.h5').resolve()
        complete_session_context, (session_context, additional_session_context) = curr_active_pipeline.get_complete_session_context()
        _, _, custom_suffix = curr_active_pipeline.get_custom_pipeline_filenames_from_parameters()
        custom_params_hdf_key: str = custom_suffix.strip('_') # strip leading/trailing underscores
        # _parent_save_context: IdentifyingContext = curr_active_pipeline.build_display_context_for_session('save_decoded_posteriors_to_HDF5', custom_suffix=custom_suffix)
        _parent_save_context: DisplaySpecifyingIdentifyingContext = deepcopy(session_context).overwriting_context(custom_suffix=custom_params_hdf_key, display_fn_name='save_decoded_posteriors_to_HDF5')
        # _parent_save_context: DisplaySpecifyingIdentifyingContext = complete_session_context.overwriting_context(display_fn_name='save_decoded_posteriors_to_HDF5')
        _parent_save_context.display_dict = {
            'custom_suffix': lambda k, v: f"{v}", # just include the name
            'display_fn_name': lambda k, v: f"{v}", # just include the name
        }
        directional_merged_decoders_result = curr_active_pipeline.global_computation_results.computed_data.get('DirectionalMergedDecoders')
        _shared_xbin = deepcopy(track_templates.get_decoders()[0].xbin)
        _shared_pos_df = deepcopy(curr_active_pipeline.sess.position.to_dataframe())
        out_contexts, _flat_all_HDF5_out_paths = PosteriorExporting.perform_save_all_decoded_posteriors_to_HDF5(decoder_laps_filter_epochs_decoder_result_dict=deepcopy(directional_decoders_epochs_decode_result.decoder_laps_filter_epochs_decoder_result_dict),
                                                                                    decoder_ripple_filter_epochs_decoder_result_dict=deepcopy(directional_decoders_epochs_decode_result.decoder_ripple_filter_epochs_decoder_result_dict),
                                                                                    _save_context=_parent_save_context.get_raw_identifying_context(), save_path=save_path, should_overwrite_extant_file=(not allow_append_to_session_h5_file),
                                                                                    pseudo2D_laps_filter_epochs_decoder_result=getattr(directional_merged_decoders_result, 'all_directional_laps_filter_epochs_decoder_result', None),
                                                                                    pseudo2D_ripple_filter_epochs_decoder_result=getattr(directional_merged_decoders_result, 'all_directional_ripple_filter_epochs_decoder_result', None),
                                                                                    xbin=_shared_xbin, pos_df=_shared_pos_df)

        _flat_all_HDF5_out_paths = list(dict.fromkeys([v.as_posix() for v in _flat_all_HDF5_out_paths]).keys())
        # _output_HDF5_paths_info_str: str = '\n'.join([f'"{file_uri_from_path(a_path)}"' for a_path in _flat_all_HDF5_out_paths])
        _output_HDF5_paths_info_str: str = '\n'.join([f'"{a_path}"' for a_path in _flat_all_HDF5_out_paths])
        # print(f'\t\t\tHDF5 Paths: {_flat_all_HDF5_out_paths}\n')
        print(f'\t\t\tHDF5 Paths: {_output_HDF5_paths_info_str}\n')
        across_session_results_extended_dict['compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function'].update({'output_hdf_paths': _flat_all_HDF5_out_paths})
        

    print(f'\t\tsuccessfully exported directional_decoders_epochs_decode_result to {self.collected_outputs_path}!')


    print(f'>>\t done with {curr_session_context}')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['TrialByTrialActivityResult'], input_requires=[], output_provides=[], uses=['TrialByTrialActivity.directional_compute_trial_by_trial_correlation_matrix', '_perform_run_rigorous_decoder_performance_assessment'], used_by=[], creation_date='2024-10-08 16:07', 
                     requires_global_keys=['DirectionalLaps'], provides_global_keys=['DirectionalMergedDecoders'], related_items=[])
def compute_and_export_session_trial_by_trial_performance_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                                                              active_laps_decoding_time_bin_size: float = 0.25, minimum_one_point_stability: float = 0.6, zero_point_stability: float = 0.1, save_hdf:bool=True, save_across_session_hdf:bool=False,
                                                                               additional_session_context: Optional[IdentifyingContext]=None) -> dict:
    """  Computes the trial-by-trial deoding performance
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import compute_and_export_session_trial_by_trial_performance_completion_function
    
    Results can be extracted from batch output by 
   
    Unpacking:
    
        callback_outputs = _across_session_results_extended_dict['compute_and_export_session_trial_by_trial_performance_completion_function']
        a_trial_by_trial_result: TrialByTrialActivityResult = callback_outputs['a_trial_by_trial_result']
        stability_df: pd.DataFrame = callback_outputs['stability_df']
        subset_neuron_IDs_dict = callback_outputs['subset_neuron_IDs_dict']
        subset_decode_results_dict = callback_outputs['subset_decode_results_dict']
        subset_decode_results_track_id_correct_performance_dict = callback_outputs['subset_decode_results_track_id_correct_performance_dict']
        directional_active_lap_pf_results_dicts: Dict[types.DecoderName, TrialByTrialActivity] = a_trial_by_trial_result.directional_active_lap_pf_results_dicts
        _out_subset_decode_results_track_id_correct_performance_dict = callback_outputs['subset_decode_results_track_id_correct_performance_dict']
        _out_subset_decode_results_dict = callback_outputs['subset_decode_results_dict']
        (complete_decoded_context_correctness_tuple, laps_marginals_df, all_directional_pf1D_Decoder, all_test_epochs_df, test_all_directional_decoder_result, all_directional_laps_filter_epochs_decoder_result, _out_separate_decoder_results)  = _out_subset_decode_results_dict['any_decoder'] ## get the result for all cells
        filtered_laps_time_bin_marginals_df: pd.DataFrame = callback_outputs['subset_decode_results_time_bin_marginals_df_dict']['filtered_laps_time_bin_marginals_df']
        active_results: Dict[types.DecoderName, DecodedFilterEpochsResult] = deepcopy({k:v.decoder_result for k, v in _out_separate_decoder_results[0].items()})

        neuron_group_split_stability_dfs_tuple = callback_outputs['neuron_group_split_stability_dfs_tuple']
        neuron_group_split_stability_aclus_tuple = callback_outputs['neuron_group_split_stability_aclus_tuple']

        appearing_stability_df, disappearing_stability_df, appearing_or_disappearing_stability_df, stable_both_stability_df, stable_neither_stability_df, stable_long_stability_df, stable_short_stability_df = neuron_group_split_stability_dfs_tuple
        appearing_aclus, disappearing_aclus, appearing_or_disappearing_aclus, stable_both_aclus, stable_neither_aclus, stable_long_aclus, stable_short_aclus = neuron_group_split_stability_aclus_tuple
        
    """
    import sys
    from pyphocorehelpers.print_helpers import get_now_day_str, get_now_rounded_time_str
    from pyphocorehelpers.exception_helpers import ExceptionPrintingContext, CapturedException
    from pyphoplacecellanalysis.General.Pipeline.Stages.Loading import saveData

    from neuropy.analyses.time_dependent_placefields import PfND_TimeDependent
    from pyphoplacecellanalysis.Analysis.reliability import TrialByTrialActivity
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrialByTrialActivityResult
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import _perform_run_rigorous_decoder_performance_assessment
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import get_proper_global_spikes_df, co_filter_epochs_and_spikes

    # from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult

    # Dict[IdentifyingContext, InstantaneousSpikeRateGroupsComputation]

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_export_session_trial_by_trial_performance_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    
    global_epoch_name = curr_active_pipeline.find_Global_epoch_name()
    # filtered_epochs_df, active_spikes_df = filter_and_update_epochs_and_spikes(curr_active_pipeline, global_epoch_name, track_templates, epoch_id_key_name='ripple_epoch_id', no_interval_fill_value=-1)
    # filtered_valid_epoch_times = filtered_epochs_df[['start', 'stop']].to_numpy()

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name # '2006-6-08_14-26-15'
    _, _, custom_suffix = curr_active_pipeline.get_custom_pipeline_filenames_from_parameters()
    if len(custom_suffix) > 0:
        if additional_session_context is not None:
            if isinstance(additional_session_context, dict):
                additional_session_context = IdentifyingContext(**additional_session_context)

            ## easiest to update as dict:	
            additional_session_context = additional_session_context.to_dict()
            additional_session_context['custom_suffix'] = (additional_session_context.get('custom_suffix', '') or '') + custom_suffix
            additional_session_context = IdentifyingContext(**additional_session_context)
            
        else:
            additional_session_context = IdentifyingContext(custom_suffix=custom_suffix)
    
        assert (additional_session_context is not None), f"compute_and_export_session_trial_by_trial_performance_completion_function: additional_session_context is None even after trying to add the computation params as additional_session_context"
        # active_context = curr_active_pipeline.get_session_context()
        if isinstance(additional_session_context, dict):
            additional_session_context = IdentifyingContext(**additional_session_context)
        active_context = (curr_active_pipeline.get_session_context() | additional_session_context)
        CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}-{additional_session_context.get_description()}"
    else:
        CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}" ## OLD:
    
    print(f'\tCURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')

    callback_outputs = {
        'active_laps_decoding_time_bin_size': None,
        'subset_decode_results_track_id_correct_performance_dict': None, #'t_end': t_end   
        'subset_decode_results_dict': None,
        'a_trial_by_trial_result': None, 'subset_neuron_IDs_dict': None,
        'neuron_group_split_stability_dfs_tuple': None, 'neuron_group_split_stability_aclus_tuple': None,
        'subset_decode_results_time_bin_marginals_df_dict': None
    }
    err = None

    callback_outputs['active_laps_decoding_time_bin_size'] = active_laps_decoding_time_bin_size

    try:
        rank_order_results = curr_active_pipeline.global_computation_results.computed_data.get('RankOrder', None)
        if rank_order_results is not None:
            minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
            included_qclu_values: List[int] = rank_order_results.included_qclu_values
        else:
            ## get from parameters:
            minimum_inclusion_fr_Hz: float = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
            included_qclu_values: List[int] = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values
        
        directional_laps_results = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps']
        track_templates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values) # non-shared-only -- !! Is minimum_inclusion_fr_Hz=None the issue/difference?
        print(f'\tminimum_inclusion_fr_Hz: {minimum_inclusion_fr_Hz}')
        print(f'\tincluded_qclu_values: {included_qclu_values}')
    
        ## INPUTS: curr_active_pipeline, track_templates, global_epoch_name, (long_LR_epochs_obj, long_RL_epochs_obj, short_LR_epochs_obj, short_RL_epochs_obj)
        # any_decoder_neuron_IDs: NDArray = deepcopy(track_templates.any_decoder_neuron_IDs)
        any_decoder_neuron_IDs = None ## set to None to auto-build them
        # long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()

        # ## Directional Trial-by-Trial Activity:
        if 'pf1D_dt' not in curr_active_pipeline.computation_results[global_epoch_name].computed_data:
            # if `KeyError: 'pf1D_dt'` recompute
            curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['pfdt_computation'], enabled_filter_names=None, fail_on_exception=True, debug_print=False)


        ## Copy previously existing one:
        # active_pf_1D_dt: PfND_TimeDependent = deepcopy(curr_active_pipeline.computation_results[global_epoch_name].computed_data['pf1D_dt'])
        # active_pf_2D_dt: PfND_TimeDependent = deepcopy(curr_active_pipeline.computation_results[global_epoch_name].computed_data['pf2D_dt'])
                
        ## REBUILD NEW pf1D_dt
        computation_result = curr_active_pipeline.computation_results[global_epoch_name]
        active_session, pf_computation_config = computation_result.sess, computation_result.computation_config.pf_params
        active_session_spikes_df, active_pos, computation_config, active_epoch_placefields1D, active_epoch_placefields2D = active_session.spikes_df, active_session.position, pf_computation_config, None, None
        included_epochs = deepcopy(pf_computation_config.computation_epochs)
        should_force_recompute_placefields: bool = True

        if any_decoder_neuron_IDs is None:
            any_decoder_neuron_IDs = deepcopy(active_session_spikes_df.spikes.neuron_ids)
            print(f'any_decoder_neuron_IDs is None, using all aclus in spikes_df:\n\tany_decoder_neuron_IDs: {any_decoder_neuron_IDs}')
        # NOTE: even in TimeDependentPlacefieldSurpriseMode.STATIC_METHOD_ONLY a PfND_TimeDependent object is used to access its properties for the Static Method (although it isn't modified)
        active_pf_1D_dt = PfND_TimeDependent(deepcopy(active_session_spikes_df), deepcopy(active_pos.linear_pos_obj), epochs=deepcopy(included_epochs),
                                             config=deepcopy(pf_computation_config),
                                            )

        active_pf_dt: PfND_TimeDependent = active_pf_1D_dt

        # Limit only to the placefield aclus:
        # active_pf_dt = active_pf_dt.get_by_id(ids=any_decoder_neuron_IDs) ###TODO 2025-07-31 07:01: - [ ] DISABLE LIMITING TO JUST PLACEFIELDS 

        # long_LR_decoder, long_RL_decoder, short_LR_decoder, short_RL_decoder = track_templates.get_decoders()

        # Unpack all directional variables:
        ## {"even": "RL", "odd": "LR"}
        ## Ancient Names:
        long_LR_name, short_LR_name, global_LR_name, long_RL_name, short_RL_name, global_RL_name, long_any_name, short_any_name, global_any_name = ['maze1_odd', 'maze2_odd', 'maze_odd', 'maze1_even', 'maze2_even', 'maze_even', 'maze1_any', 'maze2_any', 'maze_any']
        long_LR_epochs_obj, long_RL_epochs_obj, short_LR_epochs_obj, short_RL_epochs_obj = [curr_active_pipeline.computation_results[an_epoch_name].computation_config.pf_params.computation_epochs for an_epoch_name in (long_LR_name, long_RL_name, short_LR_name, short_RL_name)] # note has global also
        long_LR_name, long_RL_name, short_LR_name, short_RL_name = track_templates.get_decoder_names() ## Modern Names

        directional_lap_epochs_dict = dict(zip((long_LR_name, long_RL_name, short_LR_name, short_RL_name), (long_LR_epochs_obj, long_RL_epochs_obj, short_LR_epochs_obj, short_RL_epochs_obj)))
        directional_active_lap_pf_results_dicts: Dict[types.DecoderName, TrialByTrialActivity] = TrialByTrialActivity.directional_compute_trial_by_trial_correlation_matrix(active_pf_dt=active_pf_dt, directional_lap_epochs_dict=directional_lap_epochs_dict, included_neuron_IDs=any_decoder_neuron_IDs)

        ## OUTPUTS: directional_active_lap_pf_results_dicts
        a_trial_by_trial_result: TrialByTrialActivityResult = TrialByTrialActivityResult(any_decoder_neuron_IDs=any_decoder_neuron_IDs,
                                                                                        active_pf_dt=active_pf_dt,
                                                                                        directional_lap_epochs_dict=directional_lap_epochs_dict,
                                                                                        directional_active_lap_pf_results_dicts=directional_active_lap_pf_results_dicts,
                                                                                        is_global=True)  # type: Tuple[Tuple[Dict[str, Any], Dict[str, Any]], Dict[str, BasePositionDecoder], Any]

        ## UNPACKING:
        directional_lap_epochs_dict: Dict[str, Epoch] = a_trial_by_trial_result.directional_lap_epochs_dict
        # stability_df = a_trial_by_trial_result.get_stability_df()
        # appearing_or_disappearing_aclus, appearing_stability_df, appearing_aclus, disappearing_stability_df, disappearing_aclus, (stable_both_aclus, stable_neither_aclus, stable_long_aclus, stable_short_aclus) = a_trial_by_trial_result.get_cell_stability_info(minimum_one_point_stability=0.6, zero_point_stability=0.1)
        stability_df, _neuron_group_split_stability_dfs_tuple, _neuron_group_split_stability_aclus_tuple = a_trial_by_trial_result.get_cell_stability_info(minimum_one_point_stability=minimum_one_point_stability, zero_point_stability=zero_point_stability)
        # appearing_stability_df, disappearing_stability_df, appearing_or_disappearing_stability_df, stable_both_stability_df, stable_neither_stability_df, stable_long_stability_df, stable_short_stability_df = _neuron_group_split_stability_dfs_tuple
        appearing_aclus, disappearing_aclus, appearing_or_disappearing_aclus, stable_both_aclus, stable_neither_aclus, stable_long_aclus, stable_short_aclus = _neuron_group_split_stability_aclus_tuple
        ## Compute the track_ID deoding performance for the merged_decoder with some cells left out:
        subset_neuron_IDs_dict: Dict[str, NDArray] = dict(any_decoder=any_decoder_neuron_IDs,
            stable_both=stable_both_aclus, stable_neither=stable_neither_aclus,
            stable_long=stable_long_aclus, stable_short=stable_short_aclus,
            appearing_or_disappearing=appearing_or_disappearing_aclus,
            appearing=appearing_aclus, disappearing=disappearing_aclus,
        )
        
        ## OUTPUTS: a_trial_by_trial_result
        callback_outputs.update(dict(a_trial_by_trial_result=a_trial_by_trial_result,
                                     stability_df=deepcopy(stability_df),
                                     subset_neuron_IDs_dict=subset_neuron_IDs_dict,
                    neuron_group_split_stability_dfs_tuple=_neuron_group_split_stability_dfs_tuple, neuron_group_split_stability_aclus_tuple=_neuron_group_split_stability_aclus_tuple,
        ))
        
    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        print(f"WARN: encountered exception {err} while performing .compute_and_export_session_trial_by_trial_performance_completion_function(...) - PHASE I\n\tfor curr_session_context: {curr_session_context}")
        if self.fail_on_exception:
            raise
            # raise e.exc
        # _out_inst_fr_comps = None
        neuron_replay_stats_df = None
        pass
    

    # ==================================================================================================================================================================================================================================================================================== #
    # PHASE II                                                                                                                                                                                                                                                                             #
    # ==================================================================================================================================================================================================================================================================================== #
    callback_outputs['subset_decode_results_track_id_correct_performance_dict'] = None
    callback_outputs['subset_decode_results_dict'] = None
    callback_outputs['subset_decode_results_time_bin_marginals_df_dict'] = None
        
    # try:        
    #     # ==================================================================================================================== #
    #     # Performs for each subset of cells                                                                                    #
    #     # ==================================================================================================================== #
    #     _out_subset_decode_results_dict: Dict[str, Tuple] = {}
    #     _out_subset_decode_results_track_id_correct_performance_dict: Dict[str, float] = {}
    #     for a_subset_name, a_neuron_IDs_subset in subset_neuron_IDs_dict.items():
    #         has_valid_result: bool = False
    #         if len(a_neuron_IDs_subset) > 0:
    #             try:
    #                 _out_subset_decode_results_dict[a_subset_name] = _perform_run_rigorous_decoder_performance_assessment(curr_active_pipeline=curr_active_pipeline, included_neuron_IDs=a_neuron_IDs_subset, active_laps_decoding_time_bin_size=active_laps_decoding_time_bin_size)
    #                 ## extract results:
    #                 complete_decoded_context_correctness_tuple, laps_marginals_df, all_directional_pf1D_Decoder, all_test_epochs_df, test_all_directional_decoder_result, all_directional_laps_filter_epochs_decoder_result, _out_separate_decoder_results = _out_subset_decode_results_dict[a_subset_name]
    #                 (is_decoded_track_correct, is_decoded_dir_correct, are_both_decoded_properties_correct), (percent_laps_track_identity_estimated_correctly, percent_laps_direction_estimated_correctly, percent_laps_estimated_correctly) = complete_decoded_context_correctness_tuple
    #                 _out_subset_decode_results_track_id_correct_performance_dict[a_subset_name] = float(percent_laps_track_identity_estimated_correctly)
    #                 has_valid_result = True
    #             except ValueError as err:
    #                 # empty pfs: ValueError: need at least one array to concatenate
    #                 has_valid_result = False
    #             except Exception as err:
    #                 raise

    #         if (not has_valid_result):
    #             ## no result, initialize the key to empty/bad values:
    #             _out_subset_decode_results_dict[a_subset_name] = None
    #             _out_subset_decode_results_track_id_correct_performance_dict[a_subset_name] = np.nan

    #     _out_subset_decode_results_track_id_correct_performance_dict

    #     # ## OUTPUTS: `_out_subset_decode_results_track_id_correct_performance_dict`
    #     # {'any_decoder': 0.8351648351648352,
    #     #  'stable_both': 0.7692307692307693,
    #     #  'stable_neither': nan,
    #     #  'stable_long': 0.8131868131868132,
    #     #  'stable_short': 0.8241758241758241,
    #     #  'appearing_or_disappearing': 0.6593406593406593,
    #     #  'appearing': 0.7142857142857143,
    #     #  'disappearing': 0.6043956043956044}

    #     callback_outputs['subset_decode_results_track_id_correct_performance_dict'] = _out_subset_decode_results_track_id_correct_performance_dict
    #     callback_outputs['subset_decode_results_dict'] = _out_subset_decode_results_dict
        
    #     for a_subset_name, a_neuron_IDs_subset in subset_neuron_IDs_dict.items():
    #         percent_laps_track_identity_estimated_correctly: float = (round(_out_subset_decode_results_track_id_correct_performance_dict[a_subset_name], ndigits=5) * 100.0)
    #         print(f'aclu subset: "{a_subset_name}"\n\ta_neuron_IDs_subset: {a_neuron_IDs_subset}\n\tpercent_laps_track_identity_estimated_correctly: {percent_laps_track_identity_estimated_correctly} %')
            
    #     # ==================================================================================================================== #
    #     # Process Outputs to get marginals                                                                                     #
    #     # ==================================================================================================================== #
    #     print(f'\t computing time_bin marginal for context: {curr_session_context}...')

    #     #TODO 2024-10-09 09:08: - [ ] Could easily do for each set of cells by looping through `_out_subset_decode_results_dict` dict
    #     callback_outputs['subset_decode_results_time_bin_marginals_df_dict'] = None
        
    #     (complete_decoded_context_correctness_tuple, laps_marginals_df, all_directional_pf1D_Decoder, all_test_epochs_df, test_all_directional_decoder_result, all_directional_laps_filter_epochs_decoder_result, _out_separate_decoder_results)  = _out_subset_decode_results_dict['any_decoder'] ## get the result for all cells
        

    #     ## INPUTS: all_directional_laps_filter_epochs_decoder_result
    #     transfer_column_names_list: List[str] = ['maze_id', 'lap_dir', 'lap_id']
    #     TIME_OVERLAP_PREVENTION_EPSILON: float = 1e-12
    #     (laps_directional_marginals_tuple, laps_track_identity_marginals_tuple, laps_non_marginalized_decoder_marginals_tuple), laps_marginals_df = all_directional_laps_filter_epochs_decoder_result.compute_marginals(epoch_idx_col_name='lap_idx', epoch_start_t_col_name='lap_start_t',
    #                                                                                                                                                         additional_transfer_column_names=['start','stop','label','duration','lap_id','lap_dir','maze_id','is_LR_dir'])
    #     laps_directional_marginals, laps_directional_all_epoch_bins_marginal, laps_most_likely_direction_from_decoder, laps_is_most_likely_direction_LR_dir  = laps_directional_marginals_tuple
    #     laps_track_identity_marginals, laps_track_identity_all_epoch_bins_marginal, laps_most_likely_track_identity_from_decoder, laps_is_most_likely_track_identity_Long = laps_track_identity_marginals_tuple
    #     non_marginalized_decoder_marginals, non_marginalized_decoder_all_epoch_bins_marginal, most_likely_decoder_idxs, non_marginalized_decoder_all_epoch_bins_decoder_probs_df = laps_non_marginalized_decoder_marginals_tuple
    #     laps_time_bin_marginals_df: pd.DataFrame = all_directional_laps_filter_epochs_decoder_result.build_per_time_bin_marginals_df(active_marginals_tuple=(laps_directional_marginals, laps_track_identity_marginals, non_marginalized_decoder_marginals),
    #                                                                                                                                 columns_tuple=(['P_LR', 'P_RL'], ['P_Long', 'P_Short'], ['long_LR', 'long_RL', 'short_LR', 'short_RL']), transfer_column_names_list=transfer_column_names_list)
    #     laps_time_bin_marginals_df['start'] = laps_time_bin_marginals_df['start'] + TIME_OVERLAP_PREVENTION_EPSILON ## ENSURE NON-OVERLAPPING

    #     ## INPUTS: laps_time_bin_marginals_df
    #     # active_min_num_unique_aclu_inclusions_requirement: int = track_templates.min_num_unique_aclu_inclusions_requirement(curr_active_pipeline, required_min_percentage_of_active_cells=0.33333333333333)
    #     active_min_num_unique_aclu_inclusions_requirement = None # must be none for individual `time_bin` periods
    #     filtered_laps_time_bin_marginals_df, active_spikes_df = co_filter_epochs_and_spikes(active_spikes_df=get_proper_global_spikes_df(curr_active_pipeline, minimum_inclusion_fr_Hz=curr_active_pipeline.global_computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values),
    #                                                                     active_epochs_df=laps_time_bin_marginals_df, included_aclus=track_templates.any_decoder_neuron_IDs, min_num_unique_aclu_inclusions=active_min_num_unique_aclu_inclusions_requirement,
    #                                                                     epoch_id_key_name='lap_individual_time_bin_id', no_interval_fill_value=-1, add_unique_aclus_list_column=True, drop_non_epoch_spikes=True)
    #     callback_outputs['subset_decode_results_time_bin_marginals_df_dict'] = {'filtered_laps_time_bin_marginals_df': filtered_laps_time_bin_marginals_df,
    #                                                                             # 'laps_marginals_df': laps_marginals_df,
    #     }

        
    #     # aclu subset: "any_decoder"
    #     # 	a_neuron_IDs_subset: [  3   5   7   9  10  11  14  15  16  17  19  21  24  25  26  31  32  33  34  35  36  37  41  45  48  49  50  51  53  54  55  56  57  58  59  60  61  62  63  64  66  67  68  69  70  71  73  74  75  76  78  81  82  83  84  85  86  87  88  89  90  92  93  96  98 100 102 107 108]
    #     # 	percent_laps_track_identity_estimated_correctly: 86.02199999999999 %
    #     # aclu subset: "stable_both"
    #     # 	a_neuron_IDs_subset: [  5   7   9  10  17  25  26  31  33  36  41  45  48  49  50  54  55  56  59  61  62  64  66  69  71  75  76  78  83  84  86  88  89  90  92  93  96 107 108]
    #     # 	percent_laps_track_identity_estimated_correctly: 82.796 %
    #     # aclu subset: "stable_neither"
    #     # 	a_neuron_IDs_subset: [16 19 37 60 73 87]
    #     # 	percent_laps_track_identity_estimated_correctly: 58.065 %
    #     # aclu subset: "stable_long"
    #     # 	a_neuron_IDs_subset: [  5   7   9  10  17  25  26  31  32  33  35  36  41  45  48  49  50  53  54  55  56  59  61  62  64  66  68  69  71  74  75  76  78  82  83  84  86  88  89  90  92  93  96 107 108]
    #     # 	percent_laps_track_identity_estimated_correctly: 80.645 %
    #     # aclu subset: "stable_short"
    #     # 	a_neuron_IDs_subset: [  3   5   7   9  10  11  14  15  17  24  25  26  31  33  34  36  41  45  48  49  50  51  54  55  56  57  58  59  61  62  64  66  67  69  71  75  76  78  83  84  85  86  88  89  90  92  93  96 100 102 107 108]
    #     # 	percent_laps_track_identity_estimated_correctly: 82.796 %
    #     # aclu subset: "appearing_or_disappearing"
    #     # 	a_neuron_IDs_subset: [ 3 11 14 15 24 34 35 51 58 67 74 82]
    #     # 	percent_laps_track_identity_estimated_correctly: 75.26899999999999 %
    #     # aclu subset: "appearing"
    #     # 	a_neuron_IDs_subset: [ 3 11 14 15 24 34 51 58 67]
    #     # 	percent_laps_track_identity_estimated_correctly: 76.344 %
    #     # aclu subset: "disappearing"
    #     # 	a_neuron_IDs_subset: [35 74 82]
    #     # 	percent_laps_track_identity_estimated_correctly: 61.29 %

    #     # stability_df

    #     # a_trial_by_trial_result

    #     # # Time-dependent
    #     # long_pf1D_dt, short_pf1D_dt, global_pf1D_dt = long_results.pf1D_dt, short_results.pf1D_dt, global_results.pf1D_dt
    #     # # long_pf2D_dt, short_pf2D_dt, global_pf2D_dt = long_results.pf2D_dt, short_results.pf2D_dt, global_results.pf2D_dt
    #     # global_pf1D_dt: PfND_TimeDependent = global_results.pf1D_dt
    #     # # global_pf2D_dt: PfND_TimeDependent = global_results.pf2D_dt
    #     # _flat_z_scored_tuning_map_matrix, _flat_decoder_identity_arr = a_trial_by_trial_result.build_combined_decoded_epoch_z_scored_tuning_map_matrix() # .shape: (n_epochs, n_neurons, n_pos_bins) 
    #     # modified_directional_active_lap_pf_results_dicts: Dict[types.DecoderName, TrialByTrialActivity] = a_trial_by_trial_result.build_separated_nan_filled_decoded_epoch_z_scored_tuning_map_matrix()
    #     # # _flat_z_scored_tuning_map_matrix

    #     ## OUTPUTS: override_active_neuron_IDs


    #     print(f'\t\t done (success).')

    # except (Exception, AssertionError) as e:
    #     exception_info = sys.exc_info()
    #     err = CapturedException(e, exception_info)
    #     print(f"WARN: encountered exception {err} while performing .compute_and_export_session_trial_by_trial_performance_completion_function(...) - PHASE II\n\tfor curr_session_context: {curr_session_context}")
    #     if self.fail_on_exception:
    #         raise
    #         # raise e.exc
    #     # _out_inst_fr_comps = None
    #     neuron_replay_stats_df = None
    #     pass


    across_session_results_extended_dict['compute_and_export_session_trial_by_trial_performance_completion_function'] = callback_outputs
    
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict


# ==================================================================================================================== #
# Rank-Order and WCorr                                                                                                 #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['batch', 'rank-order'], input_requires=['rank_order_results.ripple_merged_complete_epoch_stats_df'], output_provides=[], uses=[], used_by=[], creation_date='2024-04-27 21:21', related_items=[])
def export_rank_order_results_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, should_save_pkl:bool=False, should_save_CSV:bool=True) -> dict:
    """
    provides_files=['']
    
    Unpacking:	
        callback_outputs = _across_session_results_extended_dict['export_rank_order_results_completion_function']
        merged_complete_ripple_epoch_stats_df_output_path = callback_outputs['merged_complete_ripple_epoch_stats_df_output_path']
        minimum_inclusion_fr_Hz = callback_outputs['minimum_inclusion_fr_Hz']
        included_qclu_values = callback_outputs['included_qclu_values']
        print(f'merged_complete_ripple_epoch_stats_df_output_path: {merged_complete_ripple_epoch_stats_df_output_path}')

    """
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.RankOrderComputations import save_rank_order_results
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionIdentityDataframeAccessor

    # print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'export_rank_order_results_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()
    # Add the maze_id to the active_filter_epochs so we can see how properties change as a function of which track the replay event occured on:
    session_name: str = curr_active_pipeline.session_name
    t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
    
    assert self.collected_outputs_path.exists()
    # curr_session_name: str = curr_active_pipeline.session_name # '2006-6-08_14-26-15'
    complete_session_identifier_string: str = curr_active_pipeline.get_complete_session_identifier_string() # 'kdiba-gor01-one-2006-6-09_1-22-43__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]'
    custom_replay_source: str = curr_active_pipeline.get_session_additional_parameters_context().to_dict()['epochs_source']
    
    # CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}" # self.BATCH_DATE_TO_USE: '2024-11-15_Lab'
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{complete_session_identifier_string}" # self.BATCH_DATE_TO_USE: '2024-11-15_Lab'
    print(f'CURR_BATCH_OUTPUT_PREFIX: "{CURR_BATCH_OUTPUT_PREFIX}"') # CURR_BATCH_OUTPUT_PREFIX: "2024-11-15_Lab-kdiba-gor01-one-2006-6-09_1-22-43__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]"

    callback_outputs = {
        'pkl_rank_order_output_path': None,'pkl_directional_laps_output_path': None,'pkl_directional_merged_decoders_output_path': None, 'out_filename_str': None,
        'merged_complete_ripple_epoch_stats_df_output_path': None, 
        'minimum_inclusion_fr_Hz': None,
        'included_qclu_values': None,
    }
    

    if should_save_pkl:
        ## Save out pickled results:
        rank_order_output_path, directional_laps_output_path, directional_merged_decoders_output_path, out_filename_str = save_rank_order_results(curr_active_pipeline, day_date=f"{self.BATCH_DATE_TO_USE}", override_output_parent_path=self.collected_outputs_path) # don't pass `CURR_BATCH_OUTPUT_PREFIX` or it will double up the descriptors
        callback_outputs['pkl_rank_order_output_path'] = rank_order_output_path
        callback_outputs['pkl_directional_laps_output_path'] = directional_laps_output_path
        callback_outputs['pkl_directional_merged_decoders_output_path'] = directional_merged_decoders_output_path
        callback_outputs['out_filename_str'] = out_filename_str
    
    # save_rank_order_results(curr_active_pipeline, day_date=f"{CURR_BATCH_OUTPUT_PREFIX}", override_output_parent_path=self.collected_outputs_path) # "2024-01-02_301pm" "2024-01-02_734pm""

    ## 2023-12-21 - Export to CSV:
    # spikes_df = curr_active_pipeline.sess.spikes_df
    rank_order_results = curr_active_pipeline.global_computation_results.computed_data['RankOrder']
    minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
    included_qclu_values: List[int] = rank_order_results.included_qclu_values
    callback_outputs['minimum_inclusion_fr_Hz'] = minimum_inclusion_fr_Hz
    callback_outputs['included_qclu_values'] = included_qclu_values

    # ripple_result_tuple, laps_result_tuple = rank_order_results.ripple_most_likely_result_tuple, rank_order_results.laps_most_likely_result_tuple
    # directional_laps_results = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps']
    # track_templates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values) # non-shared-only -- !! Is minimum_inclusion_fr_Hz=None the issue/difference?
    # print(f'minimum_inclusion_fr_Hz: {minimum_inclusion_fr_Hz}')
    # print(f'included_qclu_values: {included_qclu_values}')
    if should_save_CSV:
        print(f'\t try saving to CSV...')
        # active_csv_parent_output_path = curr_active_pipeline.get_output_path().resolve()
        active_csv_parent_output_path = self.collected_outputs_path.resolve()
        merged_complete_epoch_stats_df: pd.DataFrame = rank_order_results.ripple_merged_complete_epoch_stats_df ## New method
        ## add the missing context columns, like session, time_bin_size, etc.
        merged_complete_epoch_stats_df = merged_complete_epoch_stats_df.across_session_identity.add_session_df_columns(session_name=session_name, time_bin_size=None, custom_replay_source=custom_replay_source, curr_session_t_delta=t_delta, time_col='start')

        merged_complete_ripple_epoch_stats_df_output_path = active_csv_parent_output_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}-(merged_complete_epoch_stats_df).csv').resolve()
        merged_complete_epoch_stats_df.to_csv(merged_complete_ripple_epoch_stats_df_output_path)
        print(f'\t saving to CSV: "{merged_complete_ripple_epoch_stats_df_output_path}" done.')
        callback_outputs['merged_complete_ripple_epoch_stats_df_output_path'] = str(merged_complete_ripple_epoch_stats_df_output_path.as_posix())
        # across_session_results_extended_dict['merged_complete_epoch_stats_df'] = merged_complete_ripple_epoch_stats_df_output_path

    across_session_results_extended_dict['export_rank_order_results_completion_function'] = callback_outputs
    

    print(f'>>\t done with {curr_session_context}')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    # return True
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['figures'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-04-27 21:21', related_items=[])
def figures_rank_order_results_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict) -> dict:
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.RankOrderComputations import RankOrderGlobalDisplayFunctions
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'figures_rank_order_results_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name # '2006-6-08_14-26-15'
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    print(f'CURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')

    curr_active_pipeline.reload_default_display_functions()
    _display_rank_order_z_stats_results_out = curr_active_pipeline.display('_display_rank_order_z_stats_results', defer_render=True, save_figure=True)
    # across_session_results_extended_dict['merged_complete_epoch_stats_df'] = merged_complete_ripple_epoch_stats_df_output_path
    
    print(f'>>\t done with {curr_session_context}')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    # return True
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['epoch_score', 'shuffle', 'export', 'mat', 'pkl', 'csv', 'heuristic'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-01-01 00:00', related_items=[])
def compute_and_export_session_epoch_score_shuffles_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
        should_skip_previous_saved_shuffles:bool=False, should_purge_existing_shuffled_result: bool = False, with_data_name: Optional[str]=None, num_shuffles: Optional[int]=None,
        enable_heuristic_shuffle_scoring: Optional[bool]=True, enable_radon_shuffle_scoring: Optional[bool]=False, enable_saving_entire_decoded_shuffle_result: bool=False, enable_spatial_v2_shuffle_scoring: Optional[bool]=True,
    ) -> dict:
    """  Computes shuffled decoded-epoch scores (wcorr, heuristics, SpatialSubsequenceExtraction v2 `ss2_*`, optional radon) and export them to several formats: .mat, .pkl, and .csv

    `should_skip_previous_saved_shuffles`: skip loading compatible shuffle pkls from the session output directory.
    `should_purge_existing_shuffled_result`: discard in-memory `SequenceBased.ripple_score_shuffle` and start from `init_from_templates` (also skips disk load).
    `with_data_name`: pickle stem used for both load filtering and save (default `standalone_epoch_score_shuffle_data_only`). Does not include custom_suffix/tbin; those are always appended from the pipeline.
    `enable_saving_entire_decoded_shuffle_result`: when True, each newly computed shuffle keeps its `DecodedFilterEpochsResult` dicts in `output_all_shuffles_decoded_results_list` and they are pickled by `save_data` (much larger). Only shuffles computed after the flag is on are stored; use `should_purge_existing_shuffled_result=True` for a full set.
    
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import compute_and_export_session_epoch_score_shuffles_completion_function
    
    Results can be extracted from batch output by 
    
    # Extracts the callback results 'compute_and_export_session_epoch_score_shuffles_completion_function':
    extracted_callback_fn_results = {a_sess_ctxt:a_result.across_session_results.get('compute_and_export_session_epoch_score_shuffles_completion_function', {}) for a_sess_ctxt, a_result in global_batch_run.session_batch_outputs.items() if a_result is not None}


    """
    import sys
    import numpy as np
    from datetime import timedelta, datetime
    from pyphocorehelpers.print_helpers import get_now_day_str, get_now_rounded_time_str
    from pyphocorehelpers.exception_helpers import ExceptionPrintingContext, CapturedException
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import SequenceBasedComputationsContainer, DecodedEpochScoreShuffle
    from neuropy.utils.mixins.indexing_helpers import get_dict_subset

    def _subfn_custom_export_df_to_csv(export_df: pd.DataFrame, data_identifier_str: str = f'(laps_marginals_df)', parent_output_path: Path=None):
        """ captures `curr_active_pipeline`, `self`
        """
        out_path, out_filename, out_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=get_now_rounded_time_str(rounded_minutes=10), data_identifier_str=data_identifier_str,
                                                                                                                 parent_output_path=parent_output_path, out_extension='.csv')
        export_df.to_csv(out_path)
        register_batch_output_file(curr_active_pipeline, out_path, metadata=dict(kind='csv', data_identifier_str=data_identifier_str), result_handler=self)
        return out_path 
    
    custom_export_df_to_csv_fn = _subfn_custom_export_df_to_csv
    
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_export_session_epoch_score_shuffles_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    
    # desired_total_num_shuffles: int = 4096
    desired_total_num_shuffles: int = 700
    minimum_required_unique_num_shuffles: int = 700
    if num_shuffles is not None:
        desired_total_num_shuffles = int(num_shuffles)
        minimum_required_unique_num_shuffles = int(num_shuffles)

    # newer_than: Optional[datetime] = datetime(2024, 11, 11)
    load_shuffles_newer_than: Optional[datetime] = datetime(2026, 10, 26)

    allow_update_global_result: bool = False
    callback_outputs = {
        'epoch_score_shuffles_data_output_filepath': None, #'t_end': t_end   
        'standalone_MAT_filepath': None,
        'ripple_EpochScoreShuffle_df_export_CSV_path': None,
        'ripple_EpochScoreShuffle_ByShuffle_df_export_CSV_path': None,
    }


    if ('SequenceBased' not in curr_active_pipeline.global_computation_results.computed_data) or (not hasattr(curr_active_pipeline.global_computation_results.computed_data, 'SequenceBased')):
            # initialize
            a_sequence_computation_container: SequenceBasedComputationsContainer = SequenceBasedComputationsContainer(wcorr_ripple_shuffle=None, is_global=True)
    else:
        a_sequence_computation_container: SequenceBasedComputationsContainer = deepcopy(curr_active_pipeline.global_computation_results.computed_data['SequenceBased'])


    # global_computation_results.computed_data['SequenceBased'].included_qclu_values = included_qclu_values
    if should_purge_existing_shuffled_result or (a_sequence_computation_container.ripple_score_shuffle is None):
        if should_purge_existing_shuffled_result and (a_sequence_computation_container.ripple_score_shuffle is not None):
            print(f'purged existing SequenceBased.ripple_score_shuffle (n_completed_shuffles: {a_sequence_computation_container.ripple_score_shuffle.n_completed_shuffles}) since `should_purge_existing_shuffled_result == True`')
        # initialize a new epoch-score shuffle result
        epoch_score_shuffles: DecodedEpochScoreShuffle = DecodedEpochScoreShuffle.init_from_templates(curr_active_pipeline=curr_active_pipeline, enable_saving_entire_decoded_shuffle_result=enable_saving_entire_decoded_shuffle_result)
        a_sequence_computation_container.ripple_score_shuffle = epoch_score_shuffles
    else:
        ## get the existing one:
        epoch_score_shuffles = a_sequence_computation_container.ripple_score_shuffle
        epoch_score_shuffles: DecodedEpochScoreShuffle = DecodedEpochScoreShuffle.modernize_from_instance(epoch_score_shuffles) # modernize the object without flattening nested DecodedFilterEpochsResult values

    epoch_score_shuffles.enable_saving_entire_decoded_shuffle_result = bool(enable_saving_entire_decoded_shuffle_result)

    full_custom_suffix: str = epoch_score_shuffles.build_full_custom_suffix(curr_active_pipeline=curr_active_pipeline)
    print(f'full_custom_suffix: "{full_custom_suffix}"')

    epoch_score_shuffles.compute_shuffles(num_shuffles=2, curr_active_pipeline=curr_active_pipeline, enable_heuristic_shuffle_scoring=enable_heuristic_shuffle_scoring, enable_radon_shuffle_scoring=enable_radon_shuffle_scoring, enable_spatial_v2_shuffle_scoring=enable_spatial_v2_shuffle_scoring) # do one more shuffle
    
    if (not should_skip_previous_saved_shuffles) and (not should_purge_existing_shuffled_result):
        # try load previous compatible shuffles: _____________________________________________________________________________ #
        epoch_score_shuffles.discover_load_and_append_shuffle_data_from_directory(save_directory=curr_active_pipeline.get_output_path().resolve(), newer_than=load_shuffles_newer_than, with_data_name=with_data_name, with_custom_suffix=full_custom_suffix, curr_active_pipeline=curr_active_pipeline)

    n_completed_shuffles: int = epoch_score_shuffles.n_completed_shuffles

    if n_completed_shuffles < desired_total_num_shuffles:   
        print(f'n_prev_completed_shuffles: {n_completed_shuffles}.')
        print(f'needed desired_total_num_shuffles: {desired_total_num_shuffles}.')
        desired_new_num_shuffles: int = max((desired_total_num_shuffles - n_completed_shuffles), 0)
        print(f'need desired_new_num_shuffles: {desired_new_num_shuffles} more shuffles.')
        ## add some more shuffles to it:
        epoch_score_shuffles.compute_shuffles(num_shuffles=desired_new_num_shuffles, curr_active_pipeline=curr_active_pipeline, enable_heuristic_shuffle_scoring=enable_heuristic_shuffle_scoring, enable_radon_shuffle_scoring=enable_radon_shuffle_scoring, enable_spatial_v2_shuffle_scoring=enable_spatial_v2_shuffle_scoring)
        n_completed_shuffles = epoch_score_shuffles.n_completed_shuffles

    if (minimum_required_unique_num_shuffles is not None) and (n_completed_shuffles < minimum_required_unique_num_shuffles):
        ## skipping
        print(f'\tskipping session {curr_active_pipeline.session_name} because n_completed_shuffles: {n_completed_shuffles} < minimum_required_unique_num_shuffles: {minimum_required_unique_num_shuffles}')

        across_session_results_extended_dict['compute_and_export_session_epoch_score_shuffles_completion_function'] = callback_outputs
        ## EXITS HERE:
        return across_session_results_extended_dict


    # (_out_p, _out_p_dict), (_out_shuffle_wcorr_ZScore_LONG, _out_shuffle_wcorr_ZScore_SHORT), (total_n_shuffles_more_extreme_than_real_df, total_n_shuffles_more_extreme_than_real_dict) = wcorr_tool.post_compute(debug_print=False)
    # wcorr_tool.save_data(filepath='temp100.pkl')

    a_sequence_computation_container.ripple_score_shuffle = epoch_score_shuffles

    print(f'loaded and computed shuffles with {n_completed_shuffles} unique shuffles')
    
    if allow_update_global_result:
        print(f'updating global result because allow_update_global_result is True ')
        curr_active_pipeline.global_computation_results.computed_data['SequenceBased'] = a_sequence_computation_container
        # need to mark it as dirty?

    ## standalone saving:
    # datetime.today().strftime('%Y-%m-%d')

    err = None

    try:
        # active_context = curr_active_pipeline.get_session_context()
        active_context, (curr_session_context, additional_session_context) = curr_active_pipeline.get_complete_session_context() ## #TODO 2024-11-08 10:29: - [ ] complete instead of basic session context
        # session_ctxt_key:str = active_context.get_description(separator='|', subset_includelist=IdentifyingContext._get_session_context_keys())
        session_name: str = curr_active_pipeline.session_name
        export_files_dict = epoch_score_shuffles.export_csvs(parent_output_path=self.collected_outputs_path.resolve(), active_context=active_context, session_name=session_name, curr_active_pipeline=curr_active_pipeline, custom_export_df_to_csv_fn=custom_export_df_to_csv_fn) # "2024-11-15_0200PM-kdiba_gor01_one_2006-6-09_1-22-43__withNormalComputedReplays_qclu_[1, 2, 4, 6, 7, 9]_frateThresh_5.0-(ripple_EpochScoreShuffle_df)_tbin-0.025.csv"
        ripple_EpochScoreShuffle_df_export_CSV_path = export_files_dict.get('ripple_EpochScoreShuffle_df')
        ripple_EpochScoreShuffle_ByShuffle_df_export_CSV_path = export_files_dict.get('ripple_EpochScoreShuffle_ByShuffle_df')
        print(f'Successfully exported epoch-score shuffle CSVs with epoch_score_shuffles.n_completed_shuffles: {epoch_score_shuffles.n_completed_shuffles} unique shuffles.')
        print(f'\tripple_EpochScoreShuffle_df_export_CSV_path: "{ripple_EpochScoreShuffle_df_export_CSV_path}"')
        print(f'\tripple_EpochScoreShuffle_ByShuffle_df_export_CSV_path: "{ripple_EpochScoreShuffle_ByShuffle_df_export_CSV_path}"')
        callback_outputs['ripple_EpochScoreShuffle_df_export_CSV_path'] = ripple_EpochScoreShuffle_df_export_CSV_path
        callback_outputs['ripple_EpochScoreShuffle_ByShuffle_df_export_CSV_path'] = ripple_EpochScoreShuffle_ByShuffle_df_export_CSV_path
    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        print(f"ERROR: encountered exception {err} while trying to perform ripple_score_shuffle.export_csvs(parent_output_path='{self.collected_outputs_path.resolve()}', ...) for {curr_session_context}")
        ripple_EpochScoreShuffle_df_export_CSV_path = None # set to None because it failed.
        if self.fail_on_exception:
            raise err.exc
        

    ## Pickle Saving:
    shuffle_pkl_data_name: str = with_data_name if (with_data_name is not None) else 'standalone_epoch_score_shuffle_data_only'
    standalone_filename: str = DecodedEpochScoreShuffle.build_standalone_pickle_filename(full_custom_suffix=full_custom_suffix, n_completed_shuffles=a_sequence_computation_container.ripple_score_shuffle.n_completed_shuffles, data_name=shuffle_pkl_data_name, date_str=get_now_rounded_time_str())
    epoch_score_shuffles_data_standalone_filepath = curr_active_pipeline.get_output_path().joinpath(standalone_filename).resolve()
    print(f'epoch_score_shuffles_data_standalone_filepath: "{epoch_score_shuffles_data_standalone_filepath}"')

    try:
        epoch_score_shuffles.save_data(epoch_score_shuffles_data_standalone_filepath, metadata={'custom_suffix': full_custom_suffix, 'ripple_decoding_time_bin_size': epoch_score_shuffles.get_ripple_decoding_time_bin_size(curr_active_pipeline=curr_active_pipeline), 'data_name': shuffle_pkl_data_name, 'n_shuffles': epoch_score_shuffles.n_completed_shuffles, 'session': curr_active_pipeline.get_session_context().to_dict()})
        was_write_good = True
        callback_outputs['epoch_score_shuffles_data_output_filepath'] = epoch_score_shuffles_data_standalone_filepath

    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        print(f"ERROR: encountered exception {err} while trying to perform epoch_score_shuffles.save_data('{epoch_score_shuffles_data_standalone_filepath}') for {curr_session_context}")
        epoch_score_shuffles_data_standalone_filepath = None # set to None because it failed.
        if self.fail_on_exception:
            raise err.exc

    # (_out_p, _out_p_dict), (_out_shuffle_wcorr_ZScore_LONG, _out_shuffle_wcorr_ZScore_SHORT), (total_n_shuffles_more_extreme_than_real_df, total_n_shuffles_more_extreme_than_real_dict), _out_shuffle_wcorr_arr = epoch_score_shuffles.post_compute()

    ## MATLAB .mat format output (flat `{date}{full_suffix}_standalone_all_shuffles_wcorr_array.mat`, including `-tbin_XXms`)
    standalone_mat_filename: str = DecodedEpochScoreShuffle.build_standalone_mat_filename(full_custom_suffix=full_custom_suffix, date_str=get_now_rounded_time_str())
    standalone_MAT_filepath = curr_active_pipeline.get_output_path().joinpath(standalone_mat_filename).resolve() # Path("W:\Data\KDIBA\gor01\one\2006-6-08_14-26-15\output\2024-05-30_0925AM_standalone_wcorr_ripple_shuffle_data_only_1100.pkl")
    print(f'\tsaving .mat format to "{standalone_MAT_filepath}"...')
    
    try:
        epoch_score_shuffles.save_data_mat(filepath=standalone_MAT_filepath, **{'session': curr_active_pipeline.get_session_context().to_dict()})
        callback_outputs['standalone_MAT_filepath'] = standalone_MAT_filepath
    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        print(f"ERROR: encountered exception {err} while trying to perform savemat('{standalone_MAT_filepath}') for {curr_session_context}")
        standalone_MAT_filepath = None # set to None because it failed.
        if self.fail_on_exception:
            raise err.exc
        
    across_session_results_extended_dict['compute_and_export_session_epoch_score_shuffles_completion_function'] = callback_outputs
    
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict



# ==================================================================================================================== #
# cell_first_spikes_characteristics                                                                                    #
# ==================================================================================================================== #
@function_attributes(short_name=None, tags=['first-spikes', 'neurons', 'HDF5', 'export', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-01 18:30', related_items=[])
def compute_and_export_cell_first_spikes_characteristics_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict) -> dict:
    """ Exports this session's cell first-firing information (HDF5) with custom suffix derived from parameters
    
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import compute_and_export_cell_first_spikes_characteristics_completion_function
    
    
    #TODO 2024-11-01 21:17: - [ ] need to export those globally unique identifiers for each aclu within a session, look at other user fcns for inspiration.
    #TODO 2024-11-01 21:17: - [ ] Need to stanardize the output filename so that it can be parsed by `pyphoplacecellanalysis.SpecificResults.AcrossSessionResults.find_most_recent_files`. I think it might just need parens
        "K:/scratch/collected_outputs/kdiba-gor01-one-2006-6-08_14-26-15__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2]_first_spike_activity_data.h5",
        "K:/scratch/collected_outputs/kdiba-gor01-one-2006-6-12_15-55-31__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]_first_spike_activity_data.h5",
        "K:/scratch/collected_outputs/kdiba-vvp01-one-2006-4-10_12-25-50__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]_first_spike_activity_data.h5",
        "K:/scratch/collected_outputs/kdiba-vvp01-two-2006-4-09_16-40-54__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]_first_spike_activity_data.h5",
        "K:/scratch/collected_outputs/kdiba-pin01-one-11-03_12-3-25__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]_first_spike_activity_data.h5",
        "K:/scratch/collected_outputs/kdiba-vvp01-two-2006-4-10_12-58-3__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]_first_spike_activity_data.h5",
        "K:/scratch/collected_outputs/kdiba-gor01-two-2006-6-12_16-53-46__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]_first_spike_activity_data.h5",

    """
    import sys
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import CellsFirstSpikeTimes
    from pyphocorehelpers.exception_helpers import ExceptionPrintingContext, CapturedException
    from pyphocorehelpers.print_helpers import get_now_day_str
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import CellsFirstSpikeTimes


    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_export_cell_first_spikes_characteristics_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    
    assert self.collected_outputs_path.exists()
    collected_outputs = self.collected_outputs_path.resolve()	
    print(f'collected_outputs: {collected_outputs}')

     # 'kdiba-gor01-one-2006-6-08_14-26-15__withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2]'
    # complete_session_identifier_string: str = curr_active_pipeline.get_complete_session_identifier_string()
    # session_identifier_str: str = active_context.get_description()
    # hdf5_out_path, out_filename, out_basename = get_export_name(data_identifier_str="(first_spike_activity_data)", parent_output_path=collected_outputs, session_identifier_str=complete_session_identifier_string, out_extension='.h5')
    hdf5_out_path, out_filename, out_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=get_now_day_str(), data_identifier_str="(first_spike_activity_data)", parent_output_path=collected_outputs, out_extension='.h5')

    was_write_good: bool = False
    try:
        # all_cells_first_spike_time_df, global_spikes_df, (global_spikes_dict, first_spikes_dict), hdf5_out_path = CellsFirstSpikeTimes.compute_cell_first_firings(curr_active_pipeline, hdf_save_parent_path=collected_outputs)	
        _obj: CellsFirstSpikeTimes = CellsFirstSpikeTimes.init_from_pipeline(curr_active_pipeline=curr_active_pipeline, hdf_save_parent_path=None, should_include_only_spikes_after_initial_laps=False)
        _obj.save_to_hdf5(hdf_save_path=hdf5_out_path)
        was_write_good = True

    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        print(f"ERROR: encountered exception {err} while trying to export the first_firings for {curr_session_context}")
        if self.fail_on_exception:
            raise

    callback_outputs = {
        'hdf5_out_path': hdf5_out_path,
        #  'all_cells_first_spike_time_df': all_cells_first_spike_time_df,
        'was_write_good': was_write_good,
    }
    across_session_results_extended_dict['compute_and_export_cell_first_spikes_characteristics_completion_function'] = callback_outputs
    
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['first-spikes', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-07 21:31', related_items=[])
def figures_plot_cell_first_spikes_characteristics_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, later_appearing_cell_lap_start_id: int=4) -> dict:
    from pyphoplacecellanalysis.General.Mixins.ExportHelpers import FileOutputManager, FigureOutputLocation, ContextToPathMode	
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import CellsFirstSpikeTimes

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name # '2006-6-08_14-26-15'
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    print(f'CURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')
    
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'figures_plot_cell_first_spikes_characteristics_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    custom_figure_output_path = self.collected_outputs_path
    custom_fig_man: FileOutputManager = FileOutputManager(figure_output_location=FigureOutputLocation.CUSTOM, context_to_path_mode=ContextToPathMode.GLOBAL_UNIQUE, override_output_parent_path=custom_figure_output_path)
    # test_context = IdentifyingContext(format_name='kdiba',animal='gor01',exper_name='one',session_name='2006-6-08_14-26-15',display_fn_name='display_long_short_laps')
    # custom_fig_man.get_figure_save_file_path(test_context, make_folder_if_needed=False)
    cells_first_spike_times: CellsFirstSpikeTimes = CellsFirstSpikeTimes.init_from_pipeline(curr_active_pipeline, hdf_save_parent_path=self.collected_outputs_path, should_include_only_spikes_after_initial_laps=False)
    later_lap_appearing_aclus = cells_first_spike_times.all_cells_first_spike_time_df[cells_first_spike_times.all_cells_first_spike_time_df['lap_spike_lap'] > later_appearing_cell_lap_start_id]['aclu'].unique() ## only get
    if later_lap_appearing_aclus is not None and (len(later_lap_appearing_aclus) > 0):
        # later_lap_appearing_aclus = [32, 33,34, 35, 62, 67]
        # later_lap_appearing_aclus = [62]
        filtered_cells_first_spike_times: CellsFirstSpikeTimes = cells_first_spike_times.sliced_by_neuron_id(later_lap_appearing_aclus)
        later_lap_appearing_aclus_df = filtered_cells_first_spike_times.all_cells_first_spike_time_df ## find ones that appear only on later laps
        later_lap_appearing_aclus = np.unique(later_lap_appearing_aclus_df['aclu'].to_numpy()) ## get the aclus that only appear on later laps
        print(f'later_lap_appearing_aclus: {later_lap_appearing_aclus}')
        later_lap_appearing_figures_dict = filtered_cells_first_spike_times.plot_PhoJonathan_plots_with_time_indicator_lines(curr_active_pipeline, included_neuron_ids=later_lap_appearing_aclus, n_max_page_rows=16,
                                                                                                                        write_vector_format=False, write_png=True, override_fig_man=custom_fig_man)

    print(f'>>\t done with {curr_session_context}')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    # return True
    return across_session_results_extended_dict

# ==================================================================================================================== #
# Unsorted                                                                                                             #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['recomputed_inst_firing_rate', 'inst_fr', 'independent', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-01-01 00:00', related_items=[])
def compute_and_export_session_instantaneous_spike_rates_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                                                            #  instantaneous_time_bin_size_seconds_list:List[float]=[0.0005, 0.0009, 0.0015, 0.0025, 0.025], epoch_handling_mode:str='DropShorterMode',
                                                                            instantaneous_time_bin_size_seconds_list:List[float]=[1000.0], minimum_inclusion_fr_Hz: Optional[float]=0.0, epoch_handling_mode:str='UseAllEpochsMode', # single-bin per epoch
                                                                            save_hdf:bool=True, save_pickle:bool=True, save_across_session_hdf:bool=False, save_FAT_csv:bool=False, 
                                                                ) -> dict:
    """  Computes the `InstantaneousSpikeRateGroupsComputation` for the pipleine (completely independent of the internal implementations), and exports it as several output files:

    Output Files:
        if save_pickle:
            PKL Output:     `{date}{full_custom_suffix}_recomputed_inst_fr_comps_{instantaneous_time_bin_size}.pkl`
        
        if save_hdf:
            HDF5 Output:    `{date}{full_custom_suffix}_recomputed_inst_fr_comps_{instantaneous_time_bin_size}.h5`
        
        if save_across_session_hdf:
            Across Session HDF5 Output: f'{get_now_day_str()}_across_session_recomputed_inst_fr_comps.h5'
        

    ## previous `instantaneous_time_bin_size_seconds` values:
    0.0005    
    
    inst_fr_comps: InstantaneousSpikeRateGroupsComputation = callback_outputs['recomputed_inst_fr_time_bin_dict'][1000.0]['inst_fr_comps']
    
    
    subfn_callback_outputs['inst_fr_comps'] 
    
    """
    import sys
    from pyphocorehelpers.print_helpers import get_now_day_str, get_now_rounded_time_str
    from pyphocorehelpers.exception_helpers import ExceptionPrintingContext, CapturedException
    from pyphocorehelpers.assertion_helpers import Assert
    from pyphoplacecellanalysis.General.Pipeline.Stages.Loading import saveData
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.LongShortTrackComputations import SingleBarResult, InstantaneousSpikeRateGroupsComputation
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import DecodedEpochScoreShuffle
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import InstantaneousFiringRatesDataframeAccessor

    # Dict[IdentifyingContext, InstantaneousSpikeRateGroupsComputation]
    callback_outputs = {
        'recomputed_inst_fr_time_bin_dict': None,
    }
    
    active_export_parent_output_path: Path = self.collected_outputs_path.resolve()
    Assert.path_exists(active_export_parent_output_path)
    ## OUTPUTS: active_export_parent_output_path
        
    def _subfn_single_time_bin_size_compute_and_export_session_instantaneous_spike_rates_completion_function(instantaneous_time_bin_size_seconds:float):
        """ Captures: active_export_parent_output_path, curr_session_context, ...
        """
        print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
        print(f'compute_and_export_session_instantaneous_spike_rates_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, instantaneous_time_bin_size_seconds: {instantaneous_time_bin_size_seconds}, ...)')
        
        subfn_callback_outputs = {
            'inst_fr_comps': None, # the actual InstantaneousSpikeRateGroupsComputation
            'recomputed_inst_fr_comps_filepath': None, #'t_end': t_end   
            'recomputed_inst_fr_comps_h5_filepath': None,
            'recomputed_inst_fr_comps_FAT_CSV_filepath': None,
            'common_across_session_h5': None,
            
        }
        err = None

        try:
            print(f'\t doing specific instantaneous firing rate computation for context: {curr_session_context}...')
            _out_recomputed_inst_fr_comps: InstantaneousSpikeRateGroupsComputation = InstantaneousSpikeRateGroupsComputation(instantaneous_time_bin_size_seconds=instantaneous_time_bin_size_seconds) # 3ms, 10ms
            _out_recomputed_inst_fr_comps.compute(curr_active_pipeline=curr_active_pipeline, active_context=curr_active_pipeline.sess.get_context(), epoch_handling_mode=epoch_handling_mode, minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz)

            # LxC_ReplayDeltaMinus, LxC_ReplayDeltaPlus, SxC_ReplayDeltaMinus, SxC_ReplayDeltaPlus = _out_inst_fr_comps.LxC_ReplayDeltaMinus, _out_inst_fr_comps.LxC_ReplayDeltaPlus, _out_inst_fr_comps.SxC_ReplayDeltaMinus, _out_inst_fr_comps.SxC_ReplayDeltaPlus
            # LxC_ThetaDeltaMinus, LxC_ThetaDeltaPlus, SxC_ThetaDeltaMinus, SxC_ThetaDeltaPlus = _out_inst_fr_comps.LxC_ThetaDeltaMinus, _out_inst_fr_comps.LxC_ThetaDeltaPlus, _out_inst_fr_comps.SxC_ThetaDeltaMinus, _out_inst_fr_comps.SxC_ThetaDeltaPlus

            if _out_recomputed_inst_fr_comps is not None:
                subfn_callback_outputs['inst_fr_comps'] = _out_recomputed_inst_fr_comps            

            print(f'\t\t done (success).')

        except Exception as e:
            exception_info = sys.exc_info()
            err = CapturedException(e, exception_info)
            print(f"WARN: compute_and_export_session_instantaneous_spike_rates_completion_function: encountered exception {err} while trying to compute the instantaneous firing rates and set self.across_sessions_instantaneous_fr_dict[{curr_session_context}]")
            # if self.fail_on_exception:
            #     raise e.exc
            # _out_inst_fr_comps = None
            _out_recomputed_inst_fr_comps = None
            pass


        ## 2025-07-17 - FAT_df CSV saving:
        if (_out_recomputed_inst_fr_comps is not None) and save_FAT_csv:
            ## FAT_csv Saving:
            ## Export to CSVs:
            # FAT_df: pd.DataFrame = _out_recomputed_inst_fr_comps.get_comprehensive_dataframe()

            recomputed_inst_fr_comps_FAT_CSV_filepath = None
            try:
                _csv_save_paths_dict = _out_recomputed_inst_fr_comps.export_as_FAT_df_CSV(active_export_parent_output_path=active_export_parent_output_path, owning_pipeline_reference=curr_active_pipeline, decoding_time_bin_size=_out_recomputed_inst_fr_comps.instantaneous_time_bin_size_seconds)
                recomputed_inst_fr_comps_FAT_CSV_filepath = list(_csv_save_paths_dict.values())[0]
                print(f'recomputed_inst_fr_comps_FAT_CSV_filepath: "{recomputed_inst_fr_comps_FAT_CSV_filepath}"\n')
                was_write_good = True
                subfn_callback_outputs['recomputed_inst_fr_comps_FAT_CSV_filepath'] = deepcopy(recomputed_inst_fr_comps_FAT_CSV_filepath)

            except Exception as e:
                exception_info = sys.exc_info()
                err = CapturedException(e, exception_info)
                print(f"ERROR: encountered exception {err} while trying to perform _out_recomputed_inst_fr_comps.export_as_FAT_df_CSV(...) for {curr_session_context}")
                recomputed_inst_fr_comps_FAT_CSV_filepath = None # set to None because it failed.
                if self.fail_on_exception:
                    raise err.exc
        else:
            recomputed_inst_fr_comps_FAT_CSV_filepath = None

        subfn_callback_outputs['recomputed_inst_fr_comps_FAT_CSV_filepath'] = recomputed_inst_fr_comps_FAT_CSV_filepath

        ## Build full computation suffix once for standalone .pkl/.h5 (pipeline custom_suffix + `-tbin_XXms`)
        full_custom_suffix: Optional[str] = None
        if _out_recomputed_inst_fr_comps is not None and (save_pickle or save_hdf):
            full_custom_suffix = DecodedEpochScoreShuffle().build_full_custom_suffix(curr_active_pipeline=curr_active_pipeline)

        ## standalone saving:
        if (_out_recomputed_inst_fr_comps is not None) and save_pickle:
            ## Pickle Saving (flat `{date}{full_suffix}_recomputed_inst_fr_comps_{inst_tbin}.pkl`)
            standalone_filename: str = InstantaneousSpikeRateGroupsComputation.build_recomputed_inst_fr_comps_filename(full_custom_suffix=full_custom_suffix, instantaneous_time_bin_size_seconds=_out_recomputed_inst_fr_comps.instantaneous_time_bin_size_seconds, extension='.pkl', date_str=get_now_day_str())
            recomputed_inst_fr_comps_filepath = curr_active_pipeline.get_output_path().joinpath(standalone_filename).resolve()
            print(f'recomputed_inst_fr_comps_filepath: "{recomputed_inst_fr_comps_filepath}"')

            try:
                saveData(recomputed_inst_fr_comps_filepath, (curr_session_context, _out_recomputed_inst_fr_comps, _out_recomputed_inst_fr_comps.instantaneous_time_bin_size_seconds))
                was_write_good = True
                subfn_callback_outputs['recomputed_inst_fr_comps_filepath'] = recomputed_inst_fr_comps_filepath

            except Exception as e:
                exception_info = sys.exc_info()
                err = CapturedException(e, exception_info)
                print(f"ERROR: encountered exception {err} while trying to perform _out_recomputed_inst_fr_comps.save_data('{recomputed_inst_fr_comps_filepath}') for {curr_session_context}")
                recomputed_inst_fr_comps_filepath = None # set to None because it failed.
                if self.fail_on_exception:
                    raise err.exc
        else:
            recomputed_inst_fr_comps_filepath = None

        subfn_callback_outputs['recomputed_inst_fr_comps_filepath'] = recomputed_inst_fr_comps_filepath


        ## HDF5 output:
        if (_out_recomputed_inst_fr_comps is not None) and save_hdf:
            ## HDF5 Saving (flat `{date}{full_suffix}_recomputed_inst_fr_comps_{inst_tbin}.h5`)
            standalone_h5_filename: str = InstantaneousSpikeRateGroupsComputation.build_recomputed_inst_fr_comps_filename(full_custom_suffix=full_custom_suffix, instantaneous_time_bin_size_seconds=_out_recomputed_inst_fr_comps.instantaneous_time_bin_size_seconds, extension='.h5', date_str=get_now_day_str())
            recomputed_inst_fr_comps_h5_filepath = curr_active_pipeline.get_output_path().joinpath(standalone_h5_filename).resolve()
            print(f'recomputed_inst_fr_comps_h5_filepath: "{recomputed_inst_fr_comps_h5_filepath}"')
            try:
                _out_recomputed_inst_fr_comps.to_hdf(recomputed_inst_fr_comps_h5_filepath, key='recomputed_inst_fr_comps', debug_print=False, enable_hdf_testing_mode=False)
                was_write_good = True
                subfn_callback_outputs['recomputed_inst_fr_comps_h5_filepath'] = recomputed_inst_fr_comps_h5_filepath

            except Exception as e:
                exception_info = sys.exc_info()
                err = CapturedException(e, exception_info)
                print(f"ERROR: encountered exception {err} while trying to perform _out_recomputed_inst_fr_comps.to_hdf('/recomputed_inst_fr_comps', '{recomputed_inst_fr_comps_h5_filepath}') for {curr_session_context}")
                recomputed_inst_fr_comps_h5_filepath = None # set to None because it failed.
                if self.fail_on_exception:
                    raise err.exc
        else:
            recomputed_inst_fr_comps_h5_filepath = None


        ## common_across_session_h5
        if (_out_recomputed_inst_fr_comps is not None) and save_across_session_hdf:
            ## #TODO 2025-06-11 06:39: - [ ] NOT THREAD/PARALLEL SAFE because they access the same output file
            common_across_session_h5_filename: str = f'{get_now_day_str()}_across_session_recomputed_inst_fr_comps.h5'
            common_file_path = self.collected_outputs_path.resolve().joinpath(common_across_session_h5_filename).resolve()
            print(f'common_file_path: "{common_file_path}"')

            try:
                InstantaneousFiringRatesDataframeAccessor.add_results_to_inst_fr_results_table(inst_fr_comps=_out_recomputed_inst_fr_comps, curr_active_pipeline=curr_active_pipeline, common_file_path=common_file_path)
                subfn_callback_outputs['common_across_session_h5'] = common_file_path

            except Exception as e:
                exception_info = sys.exc_info()
                err = CapturedException(e, exception_info)
                print(f"ERROR: encountered exception {err} while trying to perform InstantaneousFiringRatesDataframeAccessor.add_results_to_inst_fr_results_table(..., common_file_path='{common_file_path}') for {curr_session_context}")
                common_file_path = None # set to None because it failed.
                if self.fail_on_exception:
                    raise err.exc
        else:
            common_file_path = None
            
        return subfn_callback_outputs
        # END _subfn_single_time_bin_size_compute_and_export_session_instantaneous_spike_rates_completion_function

    # BEGIN FUNCTION BODY ________________________________________________________________________________________________ #
    callback_outputs['recomputed_inst_fr_time_bin_dict'] = {}
    for an_instantaneous_time_bin_size_seconds in instantaneous_time_bin_size_seconds_list:
        subfn_callback_outputs = _subfn_single_time_bin_size_compute_and_export_session_instantaneous_spike_rates_completion_function(instantaneous_time_bin_size_seconds=an_instantaneous_time_bin_size_seconds)
        callback_outputs['recomputed_inst_fr_time_bin_dict'][an_instantaneous_time_bin_size_seconds] = subfn_callback_outputs


    across_session_results_extended_dict['compute_and_export_session_instantaneous_spike_rates_completion_function'] = callback_outputs

    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict



# ==================================================================================================================== #
# Utility/Helpers                                                                                                      #
# ==================================================================================================================== #

from neuropy.utils.mixins.binning_helpers import safe_limit_num_grid_bin_values
from neuropy.core.session.Formats.SessionSpecifications import SessionConfig
from neuropy.core.session.Formats.BaseDataSessionFormats import DataSessionFormatRegistryHolder
from neuropy.core.session.Formats.Specific.KDibaOldDataSessionFormat import KDibaOldDataSessionFormatRegisteredClass
from neuropy.core.user_annotations import UserAnnotationsManager

# ==================================================================================================================== #
# NOTE: LOCAL CLASS DEFNITION                                                                                          #
# ==================================================================================================================== #
@metadata_attributes(short_name=None, tags=['grid_bin_bounds', 'grid_bin', 'FIXUP', 'post-hoc'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-02-13 12:33', related_items=['kdiba_session_post_fixup_completion_function'])
class PostHocPipelineFixup:
    """ Fixes the grid_bin_bounds, grid_bin, track_limits, and some other properties and recomputes if needed.
            
    #TODO 2025-02-13 12:35: - [ ] Format `FINAL_FIX_GRID_BIN_BOUNDS` as a user_ function, replace `kdiba_session_post_fixup_completion_function` with it.
    Inspired by `kdiba_session_post_fixup_completion_function`, but does additional things, and performs needed recomputes.
            
    Usage:
        from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import PostHocPipelineFixup
        
        (did_any_change, change_dict), correct_grid_bin_bounds = PostHocPipelineFixup.FINAL_FIX_GRID_BIN_BOUNDS(curr_active_pipeline=curr_active_pipeline, is_dry_run=True)
    
    """
    across_session_results_extended_dict_data_name: str = 'PostHocPipelineFixup' # like 'position_info_mat_reload_completion_function'

    # ==================================================================================================================== #
    # `grid_bin_bounds` and `grid_bin`                                                                                     #
    # ==================================================================================================================== #
    @classmethod
    def find_percent_pos_samples_within_grid_bin_bounds(cls, pos_df: pd.DataFrame, grid_bin_bounds):
        """ sanity-checks the grid_bin_bounds against the pos_df to see what percent of positions fall within the bounds
        
        percentage_within_ranges, filtered_df = find_percent_pos_samples_within_grid_bin_bounds(pos_df=pos_df, grid_bin_bounds=correct_grid_bin_bounds)
        
        percentage_within_ranges, filtered_df = find_percent_pos_samples_within_grid_bin_bounds(pos_df=pos_df, grid_bin_bounds=((0.0, 287.7697841726619), (115.10791366906477, 172.66187050359713)))

        percentage_within_ranges, filtered_df = find_percent_pos_samples_within_grid_bin_bounds(pos_df=pos_df, grid_bin_bounds=((37.0773897438341, 250.69004399129707), (107.8177789584226, 113.7570079192343)))

        """
        (xmin, xmax), (ymin, ymax) = grid_bin_bounds
        pos_df = pos_df
        # Filter the DataFrame for rows where 'x' and 'y' are within their respective ranges
        filtered_df = pos_df[(pos_df['x'] >= xmin) & (pos_df['x'] <= xmax) & 
                        (pos_df['y'] >= ymin) & (pos_df['y'] <= ymax)]

        # Calculate the percentage of rows within both ranges
        percentage_within_ranges = (len(filtered_df) / len(pos_df)) * 100
        print(f'percentage_within_ranges: {percentage_within_ranges}')
        return percentage_within_ranges, filtered_df

    @function_attributes(short_name=None, tags=['active', 'fix', 'grid_bin_bounds'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-02-12 03:54', related_items=[])
    @classmethod
    def get_hardcoded_known_good_grid_bin_bounds(cls, curr_active_pipeline):
        """ gets the actually correct grid_bin_bounds, fixing months worth of problems
        
        Usage:
            from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import get_hardcoded_known_good_grid_bin_bounds
            correct_grid_bin_bounds = get_hardcoded_known_good_grid_bin_bounds(curr_active_pipeline)
            correct_grid_bin_bounds

        """
        a_session_context = curr_active_pipeline.get_session_context() # IdentifyingContext.try_init_from_session_key(session_str=a_session_uid, separator='|')
        correct_grid_bin_bounds = UserAnnotationsManager.get_hardcoded_specific_session_override_dict().get(a_session_context, {}).get('grid_bin_bounds', None)
        assert correct_grid_bin_bounds is not None, f"session: {a_session_context} was not found in overrides!"
        return deepcopy(correct_grid_bin_bounds) ## returns the correct grid_bin_bounds for the pipeline


    @function_attributes(short_name=None, tags=['IMPORTANT', 'hardcoded', 'override', 'grid_bin_bounds'], input_requires=[], output_provides=[], uses=['safe_limit_num_grid_bin_values'], used_by=[], creation_date='2025-02-12 08:17', related_items=[])
    @classmethod
    def HARD_OVERRIDE_grid_bin_bounds(cls, curr_active_pipeline, hard_manual_override_grid_bin_bounds = ((0.0, 287.7697841726619), (80.0, 200.0)), desired_grid_bin = (2.0, 2.0), max_allowed_num_bins=(60, 9), is_dry_run: bool=False):
        """ manually overrides the `grid_bin_bounds` and `grid_bin` in all places needed to ensure they are correct. 
            
        did_any_change, change_dict = HARD_OVERRIDE_grid_bin_bounds(curr_active_pipeline, hard_manual_override_grid_bin_bounds = ((0.0, 287.7697841726619), (80.0, 200.0)))
        change_dict
        """            
        active_data_mode_name: str = curr_active_pipeline.session_data_type
        active_data_session_types_registered_classes_dict = DataSessionFormatRegistryHolder.get_registry_data_session_type_class_name_dict()
        active_data_mode_registered_class = active_data_session_types_registered_classes_dict[active_data_mode_name]
        # active_data_mode_type_properties = known_data_session_type_properties_dict[active_data_mode_name]

        if is_dry_run:
            print(f'NOTE: HARD_OVERRIDE_grid_bin_bounds(...): is_dry_run == True, so changes will be determined but not applied!')

        change_dict = {}


        def _sub_sub_fn_did_potentially_arr_or_None_variable_change(_old_val, new_val) -> bool:
            """ compares two variables, accounting for Nones, list-likes, and more """
            # For array/tuple type config values:
            if (_old_val is None) and (new_val is None):
                return False
            elif (_old_val is None) and (new_val is not None):
                return True
            elif (_old_val is not None) and (new_val is None):
                return True
            else:
                ## both are not None
                assert (_old_val is not None) and (new_val is not None)
                if (isinstance(_old_val, (np.ndarray, tuple, list)) or isinstance(new_val, (np.ndarray, tuple, list))):
                    # Convert to numpy arrays if needed
                    _old_val_array = np.array(deepcopy(_old_val))
                    new_val_array = np.array(new_val)
                    return (not np.all(np.isclose(_old_val_array, new_val_array)))
                else:
                    # For non-array types, use direct comparison
                    will_change: bool = (_old_val != new_val) # Python's != operator returns True when comparing None with any non-None value
                    ## warn for direct comparison
                    if will_change:
                        print(f'DEBUGWARN - direct comparison used for variables \n\tnew_val: {new_val} and \n\t_old_val: {_old_val}. and found (will_change == True)')
                    return will_change
        


        def _subfn_update_session_config(a_session, is_dry_run: bool=False):
            """ captures: curr_active_pipeline, hard_manual_override_grid_bin_bounds, change_dict
            """
            did_any_change: bool = False
            
            # sess_config: SessionConfig = SessionConfig(**deepcopy(a_session.config.__getstate__()))
            a_session_context = a_session.get_context() # IdentifyingContext.try_init_from_session_key(session_str=a_session_uid, separator='|')
            a_session_override_dict = UserAnnotationsManager.get_hardcoded_specific_session_override_dict().get(a_session_context, {})
            
            allowed_sess_Config_override_keys = ['pix2cm', 'real_unit_grid_bin_bounds', 'real_cm_grid_bin_bounds', 'grid_bin_bounds', 'grid_bin', 'track_start_t', 'track_end_t']

            # loaded_track_limits ________________________________________________________________________________________________ #
            if not is_dry_run:
                sess_config: SessionConfig = deepcopy(a_session.config)
                # 'first_valid_pos_time'
                a_session.config = sess_config
                _bak_loaded_track_limits = deepcopy(a_session.config.loaded_track_limits)
                ## Apply fn
                a_session = active_data_mode_registered_class._default_kdiba_exported_load_position_info_mat(basepath=curr_active_pipeline.sess.basepath, session_name=curr_active_pipeline.session_name, session=a_session) ## does this reset the overrides?
                ## do we want the UserAnnotations here?
                
                _new_loaded_track_limits = deepcopy(a_session.config.loaded_track_limits)
                # did_change: bool = ((_bak_loaded_track_limits is None) or (_new_loaded_track_limits != _bak_loaded_track_limits))
                # change_dict[f'filtered_sessions["{a_decoder_name}"]'] = {}
                # did_loaded_track_limits_change: bool = ((_bak_loaded_track_limits is None) or np.any([np.array(_bak_loaded_track_limits.get(k, [])) != np.array(v) for k, v in _new_loaded_track_limits.items()]))
                try:
                    did_loaded_track_limits_change: bool = (((_bak_loaded_track_limits is None) and (_new_loaded_track_limits is not None)) or np.any([_sub_sub_fn_did_potentially_arr_or_None_variable_change(np.array(_bak_loaded_track_limits.get(k, [])), np.array(v)) for k, v in _new_loaded_track_limits.items()]))
                                
                except ValueError as e:
                    ## something went wrong with the values! Consider them changed.
                    print(f'\tsomething went wrong with the values, consider them changed!')
                    did_loaded_track_limits_change: bool = True
                    pass
                except Exception as e:
                    raise

                
                change_dict[f'filtered_sessions["{a_decoder_name}"].loaded_track_limits'] = did_loaded_track_limits_change
                if did_loaded_track_limits_change:
                    did_any_change = True
            else:
                print(f'WARN: loaded_track_limits are not correctly checked in is_dry_run==True mode.')

            # all UserAnnotations overrides ______________________________________________________________________________________ #
            for k, new_val in a_session_override_dict.items():
                if k in allowed_sess_Config_override_keys:
                    _old_val = getattr(a_session.config, k, None)
                    will_change: bool = _sub_sub_fn_did_potentially_arr_or_None_variable_change(_old_val, new_val)
                    _curr_key: str = f'filtered_sessions["{a_decoder_name}"].config.{k}'
                    if will_change:
                        print(f'\t {_curr_key} changing! {_old_val} -> {new_val}.')
                    change_dict[_curr_key] = will_change
                    if will_change and (not is_dry_run):
                        setattr(a_session.config, k, deepcopy(new_val))
                    if will_change:
                        did_any_change = True


            # grid_bin_bounds ____________________________________________________________________________________________________ #
            _old_val = getattr(a_session.config, 'grid_bin_bounds', None)
            if _old_val is not None:
                _old_val = deepcopy(_old_val)
            # will_change: bool = (_old_val != hard_manual_override_grid_bin_bounds)
            will_change: bool = _sub_sub_fn_did_potentially_arr_or_None_variable_change(_old_val, hard_manual_override_grid_bin_bounds)
            change_dict[f'filtered_sessions["{a_decoder_name}"].config.grid_bin_bounds'] = (change_dict.get(f'filtered_sessions["{a_decoder_name}"].config.grid_bin_bounds', False) | will_change)
            if not is_dry_run:
                a_session.config.grid_bin_bounds = deepcopy(hard_manual_override_grid_bin_bounds) ## FORCEIPLY UPDATE
            if will_change:
                did_any_change = True
            
            # grid_bin ___________________________________________________________________________________________________________ #
            _old_val = getattr(a_session.config, 'grid_bin', None)
            if _old_val is not None:
                _old_val = deepcopy(_old_val)
            (constrained_grid_bin_sizes, constrained_num_grid_bins) = safe_limit_num_grid_bin_values(hard_manual_override_grid_bin_bounds, desired_grid_bin_sizes=deepcopy(desired_grid_bin), max_allowed_num_bins=max_allowed_num_bins, debug_print=False)
            will_change: bool = _sub_sub_fn_did_potentially_arr_or_None_variable_change(_old_val, constrained_grid_bin_sizes)
            change_dict[f'filtered_sessions["{a_decoder_name}"].config.grid_bin'] = (change_dict.get(f'filtered_sessions["{a_decoder_name}"].config.grid_bin', False) | will_change)
            if not is_dry_run:
                a_session.config.grid_bin = constrained_grid_bin_sizes
            if will_change:
                did_any_change = True
                
            return did_any_change, a_session
        # END def _subfn_update_session_config(....

        # BEGIN FUNCTION BODY ________________________________________________________________________________________________ #
        did_any_change: bool = False

        for a_decoder_name, a_config in curr_active_pipeline.active_configs.items():
            # a_config: InteractivePlaceCellConfig
            _old_val = deepcopy(a_config.computation_config.pf_params.grid_bin_bounds)
            # will_change: bool = (_old_val != hard_manual_override_grid_bin_bounds)
            will_change: bool = _sub_sub_fn_did_potentially_arr_or_None_variable_change(_old_val, hard_manual_override_grid_bin_bounds)
            change_dict[f'active_configs["{a_decoder_name}"]'] = will_change
            grid_bin_bounds = deepcopy(hard_manual_override_grid_bin_bounds) ## FORCEIPLY UPDATE
            if not is_dry_run:
                a_config.computation_config.pf_params.grid_bin_bounds = grid_bin_bounds
            (constrained_grid_bin_sizes, constrained_num_grid_bins) = safe_limit_num_grid_bin_values(grid_bin_bounds, desired_grid_bin_sizes=deepcopy(desired_grid_bin), max_allowed_num_bins=max_allowed_num_bins, debug_print=False)
            if not is_dry_run:
                a_config.computation_config.pf_params.grid_bin = constrained_grid_bin_sizes
            if will_change:
                did_any_change = True
                
        ## THE ONES THAT START WRONG
        for a_decoder_name, a_config in curr_active_pipeline.computation_results.items():
            # a_config: InteractivePlaceCellConfig
            _old_val = deepcopy(a_config.computation_config.pf_params.grid_bin_bounds)
            # will_change: bool = (_old_val != hard_manual_override_grid_bin_bounds)
            will_change: bool = _sub_sub_fn_did_potentially_arr_or_None_variable_change(_old_val, hard_manual_override_grid_bin_bounds)
            change_dict[f'computation_results["{a_decoder_name}"]'] = will_change
            grid_bin_bounds = deepcopy(hard_manual_override_grid_bin_bounds) ## FORCEIPLY UPDATE
            if not is_dry_run:
                a_config.computation_config.pf_params.grid_bin_bounds = grid_bin_bounds
            (constrained_grid_bin_sizes, constrained_num_grid_bins) = safe_limit_num_grid_bin_values(grid_bin_bounds, desired_grid_bin_sizes=deepcopy(desired_grid_bin), max_allowed_num_bins=max_allowed_num_bins, debug_print=False)
            if not is_dry_run:
                a_config.computation_config.pf_params.grid_bin = constrained_grid_bin_sizes
            if will_change:
                did_any_change = True
        
        # sessions ___________________________________________________________________________________________________________ #
        for a_decoder_name, a_filtered_session in curr_active_pipeline.filtered_sessions.items():
            # a_filtered_session = deepcopy(a_filtered_session)
            # ## update the config
            # a_filtered_session.config.grid_bin_bounds = deepcopy(hard_manual_override_grid_bin_bounds) ## FORCEIPLY UPDATE ## needs it
            # (constrained_grid_bin_sizes, constrained_num_grid_bins) = safe_limit_num_grid_bin_values(a_filtered_session.config.grid_bin_bounds, desired_grid_bin_sizes=deepcopy(desired_grid_bin), max_allowed_num_bins=max_allowed_num_bins, debug_print=False)
            # a_filtered_session.config.grid_bin = constrained_grid_bin_sizes

            # loaded_track_limits, other overrides
            new_did_change, a_filtered_session = _subfn_update_session_config(a_session=a_filtered_session, is_dry_run=is_dry_run)
            if new_did_change:
                print(f'\tfiltered_session[{a_decoder_name}] changed!')
            did_any_change = did_any_change | new_did_change



        ### root/unfiltered session:
        new_did_change, curr_active_pipeline.stage.sess = _subfn_update_session_config(a_session=curr_active_pipeline.sess, is_dry_run=is_dry_run)
        if new_did_change:
            print(f'\tcurr_active_pipeline.sess[{a_decoder_name}] changed!')
        did_any_change = did_any_change | new_did_change
        
        # ## just to be safe:
        # curr_active_pipeline.sess.config.grid_bin_bounds = deepcopy(hard_manual_override_grid_bin_bounds) ## FORCEIPLY UPDATE ## needs it
        # (constrained_grid_bin_sizes, constrained_num_grid_bins) = safe_limit_num_grid_bin_values(curr_active_pipeline.sess.config.grid_bin_bounds, desired_grid_bin_sizes=deepcopy(desired_grid_bin), max_allowed_num_bins=max_allowed_num_bins, debug_print=False)
        # curr_active_pipeline.sess.config.grid_bin = constrained_grid_bin_sizes
        
        return did_any_change, change_dict
    

    @classmethod
    def _perform_required_recompute_on_change(cls, curr_active_pipeline):
            """ called to actually perform a recomputation when changes are detected/required and it's not dry_run
            """
            ## if not dry_run, do the recomputations:
            ## All invalidated ones:
            computation_functions_name_includelist=['_perform_baseline_placefield_computation', '_perform_time_dependent_placefield_computation', '_perform_extended_statistics_computation',
                                                '_perform_position_decoding_computation', 
                                                '_perform_firing_rate_trends_computation',
                                                '_perform_pf_find_ratemap_peaks_computation',
                                                '_perform_time_dependent_pf_sequential_surprise_computation',
                                                '_perform_two_step_position_decoding_computation',
                                                # '_perform_recursive_latent_placefield_decoding'
                                            ]  # '_perform_pf_find_ratemap_peaks_peak_prominence2d_computation'

            # ## Only Essentials:
            # computation_functions_name_includelist=['_perform_baseline_placefield_computation',
            #                                         '_perform_time_dependent_placefield_computation',
            #                                         '_perform_extended_statistics_computation',
            #                                     '_perform_position_decoding_computation', 
            #                                     '_perform_firing_rate_trends_computation',
            #                                     # '_perform_pf_find_ratemap_peaks_computation',
            #                                     # '_perform_time_dependent_pf_sequential_surprise_computation'
            #                                     '_perform_two_step_position_decoding_computation',
            #                                     # '_perform_recursive_latent_placefield_decoding'
            #                                 ]  # '_perform_pf_find_ratemap_peaks_peak_prominence2d_computation'

            # computation_functions_name_includelist=['_perform_baseline_placefield_computation']
            # curr_active_pipeline.perform_computations(computation_functions_name_includelist=computation_functions_name_includelist, computation_functions_name_excludelist=None, fail_on_exception=True, debug_print=FalTruese, overwrite_extant_results=True) #, overwrite_extant_results=False  ], fail_on_exception=True, debug_print=False)
            # curr_active_pipeline.perform_computations(computation_functions_name_includelist=computation_functions_name_includelist, computation_functions_name_excludelist=None, enabled_filter_names=[global_epoch_name], fail_on_exception=True, debug_print=True) # , overwrite_extant_results=False #, overwrite_extant_results=False  ], fail_on_exception=True, debug_print=False)

            # long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()

            # curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['pf_computation', 'pfdt_computation'], enabled_filter_names=[global_epoch_name], fail_on_exception=True, debug_print=False)
            # curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['pf_computation'], enabled_filter_names=[global_epoch_name], fail_on_exception=True, debug_print=True)


            # curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=computation_functions_name_includelist, enabled_filter_names=[global_epoch_name], fail_on_exception=True, debug_print=True)
            curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=computation_functions_name_includelist, fail_on_exception=True, debug_print=True)
            print(f'\trecomputation complete!')
                        

    @function_attributes(short_name=None, tags=['MAIN', 'ESSENTIAL', 'UNUSED', 'grid_bin_bounds', 'grid_bin'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-02-12 19:50', related_items=[])
    @classmethod
    def FINAL_FIX_GRID_BIN_BOUNDS(cls, curr_active_pipeline, force_recompute:bool=False, is_dry_run: bool=False, debug_skip_computations_only:bool=False, defer_required_compute: bool=False):
        """ perform all fixes regarding the grid_bin_bounds and grid_bin """
        print(f'\t !!!||||||||||||||||||> RUNNING `PostHocPipelineFixup.FINAL_FIX_GRID_BIN_BOUNDS(...)`:')
        correct_grid_bin_bounds = cls.get_hardcoded_known_good_grid_bin_bounds(curr_active_pipeline)
        did_any_change, change_dict = cls.HARD_OVERRIDE_grid_bin_bounds(curr_active_pipeline, hard_manual_override_grid_bin_bounds=deepcopy(correct_grid_bin_bounds), is_dry_run=is_dry_run)
        only_changing_change_keys = [k for k, v in change_dict.items() if v is True]
        if (did_any_change or force_recompute):
            if force_recompute:
                print(f'only_changing_change_keys: {only_changing_change_keys}\n\t(force_recompute==True), (did_any_change: {did_any_change}) recomputing...')
            else:
                print(f'only_changing_change_keys: {only_changing_change_keys}\n\tat least one grid_bin_bound was changed, recomputing...')

            if debug_skip_computations_only:
                print(f'2025-02-19 17:52 WARNING!!!! debug_skip_computations_only == True should only be for testing, not doing comps.')
            else:
                if (not is_dry_run):
                    ## if not dry_run, do the recomputations:
                    if not defer_required_compute:
                        cls._perform_required_recompute_on_change(curr_active_pipeline=curr_active_pipeline)
                        print(f'\trecomputation complete!')
                    else:
                        print(f'\trecomputation required but defer_required_compute == True, so skipping until later phase.')
                else:
                    print(f'\tWARNING: is_dry_run is true so no recompute will be done.')
                ## END if debug_skip_computations_only....
                
        else:
            ## no changes and not force_recompute
            print(f'No grid bin bounds were changed. Everything should be up-to-date!')

        return (did_any_change, change_dict), correct_grid_bin_bounds


    @function_attributes(short_name=None, tags=['laps'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-07-15 12:45', related_items=[])
    @classmethod
    def FINAL_FIX_LAPS_FROM_OVERRIDES(cls, curr_active_pipeline, force_recompute:bool=False, is_dry_run: bool=False, debug_skip_computations_only:bool=False) -> bool:
        """ perform all fixes regarding any needed replacements for laps indicated in UserAnnotations """
        print(f'\t !!!||||||||||||||||||> RUNNING `PostHocPipelineFixup.FINAL_FIX_LAPS_FROM_OVERRIDES(...)`:')
        from neuropy.core.user_annotations import UserAnnotationsManager
        # from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import override_laps
        from neuropy.core.laps import Laps

        override_laps_df: Optional[pd.DataFrame] = UserAnnotationsManager.get_hardcoded_laps_override_dict().get(curr_active_pipeline.get_session_context(), None)
        if override_laps_df is None:
            return False ## no changes
        else:
            ## non-None, override laps
            print(f'\toverriding laps....')
            override_laps_df['lap_id'] = override_laps_df.index + 1
            override_laps_df['label'] = override_laps_df.index
            ## OUTPUTS: override_laps_df
            t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
            override_laps_obj: Laps = Laps(laps=override_laps_df)
            override_laps_obj.update_lap_dir_from_net_displacement(pos_input=curr_active_pipeline.sess.position)
            override_laps_obj.update_maze_id_if_needed(t_start=t_start, t_delta=t_delta, t_end=t_end)
            override_laps_df = override_laps_obj.to_dataframe()

            return curr_active_pipeline.override_laps(override_laps_df=override_laps_df, debug_print=True)


    # ==================================================================================================================== #
    # Filepaths                                                                                                            #
    # ==================================================================================================================== #
    @function_attributes(short_name=None, tags=['non_pbe', 'epochs', 'sessions'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-02-19 00:00', related_items=[])
    @classmethod
    def FINAL_UPDATE_FILEPATHS(cls, curr_active_pipeline, force_update:bool=True) -> bool:
        """ perform all fixes regarding the pipeline's loaded session's .basepath and any paths in its configs """
        print(f'\t =================> RUNNING `PostHocPipelineFixup.FINAL_UPDATE_FILEPATHS(...)`:')
        did_fixup_any_missing_basepath = curr_active_pipeline.post_load_fixup_sess_basedirs(updated_session_basepath=deepcopy(curr_active_pipeline.sess.basepath), force_update=force_update)
        return did_fixup_any_missing_basepath
        
    # ==================================================================================================================== #
    # Non-PBE Epochs                                                                                                       #
    # ==================================================================================================================== #
    @function_attributes(short_name=None, tags=['non_pbe', 'epochs', 'sessions'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-02-19 00:00', related_items=[])
    @classmethod
    def FINAL_UPDATE_NON_PBE_EPOCHS(cls, curr_active_pipeline) -> bool:
        """ perform all fixes regarding computation of the non-PBE epochs """
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.EpochComputationFunctions import Compute_NonPBE_Epochs
        print(f'\t =================> RUNNING `PostHocPipelineFixup.FINAL_UPDATE_NON_PBE_EPOCHS(...)`:')
        did_any_non_pbe_epochs_change, curr_active_pipeline.stage.sess, curr_active_pipeline.stage.filtered_sessions = Compute_NonPBE_Epochs.update_session_non_pbe_epochs(curr_active_pipeline.sess, filtered_sessions=curr_active_pipeline.filtered_sessions)

        return did_any_non_pbe_epochs_change


    # ==================================================================================================================== #
    # ALL/MAIN                                                                                                             #
    # ==================================================================================================================== #
    @function_attributes(short_name=None, tags=['MAIN', 'epochs', 'sessions'], input_requires=[], output_provides=[], uses=[], used_by=['run_as_batch_user_completion_function'], creation_date='2025-02-19 15:00', related_items=[])
    @classmethod
    def FINAL_UPDATE_ALL(cls, curr_active_pipeline, force_recompute:bool=True, is_dry_run: bool=False) -> Tuple[bool, bool]:
        """ perform all known fixes to the pipeline and return whether any fixes were needed/performed

        Returns:
            (did_any_change, did_any_computation_affecting_change)
                did_any_change: True if anything on the pipeline was modified (incl. metadata-only fixes like basepaths / non-PBE epoch tables) and the pipeline should be re-saved.
                did_any_computation_affecting_change: True only if an input to the local placefield/decoding computations changed (grid_bin_bounds, laps overrides, directional pipeline configs) and the local results were recomputed. Metadata-only fixes do NOT invalidate computed results.
        """
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DirectionalLapsHelpers, DirectionalLapsResult
        print(f'\t !!!||||||||||||||||||> RUNNING `PostHocPipelineFixup.FINAL_UPDATE_ALL(...)`:')
        print(f'starting `PostHocPipelineFixup.FINAL_UPDATE_ALL(...)`...')

        did_any_change: bool = False

        did_fixup_any_missing_basepath = PostHocPipelineFixup.FINAL_UPDATE_FILEPATHS(curr_active_pipeline=curr_active_pipeline)

        did_any_non_pbe_epochs_change = PostHocPipelineFixup.FINAL_UPDATE_NON_PBE_EPOCHS(curr_active_pipeline=curr_active_pipeline)

        did_override_any_laps = PostHocPipelineFixup.FINAL_FIX_LAPS_FROM_OVERRIDES(curr_active_pipeline=curr_active_pipeline)

        (did_any_grid_bin_change, change_dict), correct_grid_bin_bounds = PostHocPipelineFixup.FINAL_FIX_GRID_BIN_BOUNDS(curr_active_pipeline=curr_active_pipeline, force_recompute=force_recompute, is_dry_run=is_dry_run, defer_required_compute=True)

        ## Only changes to computation inputs invalidate the local computed results. Basepath/non-PBE epoch fixes are metadata-only and must not trigger a placefield recompute.
        did_any_computation_affecting_change: bool = (did_any_grid_bin_change or did_override_any_laps)
        did_any_change = (did_any_computation_affecting_change or did_fixup_any_missing_basepath or did_any_non_pbe_epochs_change)
        
        if (did_any_computation_affecting_change or force_recompute):
            if force_recompute:
                print(f'(force_recompute==True), (did_any_computation_affecting_change: {did_any_computation_affecting_change}) recomputing...')
            else:
                print(f'computation inputs changed (did_any_grid_bin_change: {did_any_grid_bin_change}, did_override_any_laps: {did_override_any_laps}), recomputing...')

            if (not is_dry_run):
                ## if not dry_run, do the recomputations:
                cls._perform_required_recompute_on_change(curr_active_pipeline=curr_active_pipeline)
                print(f'\trecomputation complete!')

            else:
                print(f'\tWARNING: is_dry_run is true so no recompute will be done.')
                
        else:
            ## no computation-affecting changes and not force_recompute
            print(f'No grid bin bounds or laps were changed. Computed results are up-to-date! (metadata-only changes: did_fixup_any_missing_basepath: {did_fixup_any_missing_basepath}, did_any_non_pbe_epochs_change: {did_any_non_pbe_epochs_change})')
            
        # Fix the computation epochs to be constrained to the proper long/short intervals:
        # was_directional_pipeline_modified = DirectionalLapsResult.fix_computation_epochs_if_needed(curr_active_pipeline=curr_active_pipeline)
        was_directional_pipeline_modified = DirectionalLapsHelpers.fixup_directional_pipeline_if_needed(curr_active_pipeline)
        print(f'\tDirectionalLapsResult.init_from_pipeline_natural_epochs(...): was_modified: {was_directional_pipeline_modified}')
        
        # curr_active_pipeline, directional_lap_specific_configs = DirectionalLapsHelpers.split_to_directional_laps(curr_active_pipeline=curr_active_pipeline, add_created_configs_to_pipeline=True)

        did_any_computation_affecting_change = (did_any_computation_affecting_change or was_directional_pipeline_modified)
        did_any_change = (did_any_change or was_directional_pipeline_modified)
        print(f'\tPostHocPipelineFixup.FINAL_UPDATE_ALL(...): did_any_change: {did_any_change}, did_any_computation_affecting_change: {did_any_computation_affecting_change}')
        return did_any_change, did_any_computation_affecting_change


    @metadata_attributes(short_name=None, tags=['MAIN'], input_requires=[], output_provides=[], uses=[], used_by=['kdiba_session_post_fixup_completion_function'], creation_date='2025-02-19 07:24', related_items=[])
    @staticmethod
    def run_as_batch_user_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, force_recompute: bool=False, is_dry_run: bool=False) -> dict:
        """ meant to be executed as a _batch_user_completion_function, called by `kdiba_session_post_fixup_completion_function` 
        """
        # from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DirectionalLapsHelpers, DirectionalLapsResult

        print(f'\t !!!||||||||||||||||||> RUNNING `PostHocPipelineFixup.run_as_batch_user_completion_function(...)`:')
        print(f'starting `PostHocPipelineFixup.run_as_batch_user_completion_function(...)`...')

        did_any_change, did_any_computation_affecting_change = PostHocPipelineFixup.FINAL_UPDATE_ALL(curr_active_pipeline, force_recompute=force_recompute, is_dry_run=is_dry_run)
        
        print(f'\tPostHocPipelineFixup.run_as_batch_user_completion_function(...): did_any_change: {did_any_change}, did_any_computation_affecting_change: {did_any_computation_affecting_change}')

        loaded_track_limits = curr_active_pipeline.sess.config.loaded_track_limits
        a_config_dict = curr_active_pipeline.sess.config.to_dict()

        t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
        print(f'\t{curr_session_basedir}:\tloaded_track_limits: {loaded_track_limits}, a_config_dict: {a_config_dict}')  # , t_end: {t_end}
        
        callback_outputs = {
        # 'correct_grid_bin_bounds': correct_grid_bin_bounds, 'loaded_track_limits': loaded_track_limits, 'change_dict': change_dict,
        'config_dict': a_config_dict, #'t_end': t_end 
        # 'did_any_grid_bin_change': did_any_grid_bin_change, 'did_fixup_any_missing_basepath': did_fixup_any_missing_basepath, 'did_any_non_pbe_epochs_change': did_any_non_pbe_epochs_change, 'was_directional_pipeline_modified': was_directional_pipeline_modified,
        'did_any_change': did_any_change,
        'did_any_computation_affecting_change': did_any_computation_affecting_change,
        }
        print(f'\t\tcallback will be assigned to `across_session_results_extended_dict[{PostHocPipelineFixup.across_session_results_extended_dict_data_name}]`:')
        print(f'\t\t\tcallback_outputs: {callback_outputs}')
        across_session_results_extended_dict[PostHocPipelineFixup.across_session_results_extended_dict_data_name] = callback_outputs
        print(f'_____________________________________________________________________________________________________\n')
        if did_any_change:
            print(f'================= CHANGES WERE MADE BY FIXUP! VALUES WILL NEED RECOMPUTE!\n')
        else:
            print(f'================= NO changes needed!\n')            

        print(f'_____________________________________________________________________________________________________\n')        
        print('\tdone.')
        return across_session_results_extended_dict
    

@function_attributes(short_name=None, tags=['IMPORTANT', 'PostHocPipelineFixup', 'non_PBE'], input_requires=[], output_provides=[], uses=['PostHocPipelineFixup'], used_by=[], creation_date='2025-02-19 00:00', related_items=['PostHocPipelineFixup'])
def kdiba_session_post_fixup_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, force_recompute:bool=True, is_dry_run: bool=False) -> dict:
    """ Called to update the pipeline's important position info parameters (such as the grid_bin_bounds, positions, etc) from a loaded .mat file
    
    
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import kdiba_session_post_fixup_completion_function
    
    Results can be extracted from batch output by 
    
    # Extracts the callback results 'determine_session_t_delta_completion_function':
    extracted_callback_fn_results = {a_sess_ctxt:a_result.across_session_results.get('determine_session_t_delta_completion_function', {}) for a_sess_ctxt, a_result in global_batch_run.session_batch_outputs.items() if a_result is not None}

    ['basepath', 'session_spec', 'session_name', 'session_context', 'format_name', 'preprocessing_parameters', 'absolute_start_timestamp', 'position_sampling_rate_Hz', 'microseconds_to_seconds_conversion_factor', 'pix2cm', 'x_midpoint', 'loaded_track_limits', 'is_resolved', 'resolved_required_filespecs_dict', 'resolved_optional_filespecs_dict', 'x_unit_midpoint', 'first_valid_pos_time', 'last_valid_pos_time']

    """
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import PostHocPipelineFixup

    # ==================================================================================================================== #
    # BEGIN FUNCTION BODY                                                                                                  #
    # ==================================================================================================================== #


    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'kdiba_session_post_fixup_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ..., is_dry_run: {is_dry_run})')
    if is_dry_run:
        print(f'WARN: is_dry_run == True')
    
    across_session_results_extended_dict = PostHocPipelineFixup.run_as_batch_user_completion_function(self=self, global_data_root_parent_path=global_data_root_parent_path, curr_session_context=curr_session_context, curr_session_basedir=curr_session_basedir, curr_active_pipeline=curr_active_pipeline, across_session_results_extended_dict=across_session_results_extended_dict,
                                                                                                       force_recompute=force_recompute, is_dry_run=is_dry_run)

    # print(f'>>\t done with {curr_session_context}')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['save_custom', 'versioning', 'backup', 'export', 'hdf5', 'h5'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-10-28 14:25', related_items=[])
def save_custom_session_files_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, export_filename_extra_suffix_parts: Optional[List[str]]=None,
        enable_save_pipeline_pkl: bool=False, enable_save_global_computations_pkl: bool=True, enable_save_h5: bool=True, should_write_posterior_h5: bool=True,
    ) -> dict:
    """ Saves a copy of this pipeline's files (pkl, HDF5) with custom suffix derived from parameters.
    Also optionally exports decoded-posteriors HDF5 into collected_outputs (formerly export_session_h5_file_completion_function).

    enable_save_pipeline_pkl defaults to False so the shared qclu/frate local loadedSessPickle is not rewritten (tbin goes on global pickle / h5 only). Pass True to opt in.

    Session pipeline H5: under self.collected_outputs_path via build_complete_session_identifier_filename_string (data_identifier_str='(pipeline_results)'); not session output/.
    Posteriors H5: PosteriorExporting under self.collected_outputs_path with data_identifier_str='(decoded_posteriors)'.
    Pickles: via custom_save_pipeline_as(..., enable_save_h5=False) under session output/.

    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import save_custom_session_files_completion_function

    Results can be extracted from batch output by

    # Extracts the callback results 'save_custom_session_files_completion_function':
    extracted_callback_fn_results = {a_sess_ctxt:a_result.across_session_results.get('save_custom_session_files_completion_function', {}) for a_sess_ctxt, a_result in global_batch_run.session_batch_outputs.items() if a_result is not None}

    """
    import sys
    from datetime import timedelta, datetime
    from pyphocorehelpers.Filesystem.metadata_helpers import FilesystemMetadata
    from pyphoplacecellanalysis.General.Mixins.ExportHelpers import ContextToPathMode
    from pyphocorehelpers.exception_helpers import ExceptionPrintingContext, CapturedException
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import apply_export_filename_extra_suffix_parts_to_pipeline
    from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult, SingleEpochDecodedResult
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DecoderDecodedEpochsResult
    from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting

    apply_export_filename_extra_suffix_parts_to_pipeline(curr_active_pipeline, export_filename_extra_suffix_parts=export_filename_extra_suffix_parts) ## disambiguates variant export filenames (e.g. appending '-variant_trackBodyPeakOnly')
    custom_save_filepaths_dict, custom_save_filenames, custom_suffix = curr_active_pipeline.get_custom_pipeline_filenames_from_parameters()

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'save_custom_session_files_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, enable_save_pipeline_pkl={enable_save_pipeline_pkl}, enable_save_global_computations_pkl={enable_save_global_computations_pkl}, enable_save_h5={enable_save_h5}, should_write_posterior_h5={should_write_posterior_h5},...)')

    print(f'custom_save_filenames: {custom_save_filenames}')
    print(f'custom_suffix: "{custom_suffix}"')

    err = None
    hdf5_output_path: Path = None
    was_write_good: bool = False
    should_save_any_pkls: bool = (enable_save_pipeline_pkl or enable_save_global_computations_pkl)

    if should_save_any_pkls:
        try:
            ## Pickles only under session output/; H5 is exported separately under collected_outputs below
            custom_save_filepaths_dict, custom_suffix = curr_active_pipeline.custom_save_pipeline_as(enable_save_pipeline_pkl=enable_save_pipeline_pkl, enable_save_global_computations_pkl=enable_save_global_computations_pkl, enable_save_h5=False)
            was_write_good = True  # custom_save_pipeline_as returned without raising; H5 success is checked separately via Path

        except Exception as e:
            exception_info = sys.exc_info()
            err = CapturedException(e, exception_info)
            print(f"ERROR: encountered exception {err} while trying to backup the pipeline for {curr_session_context}")
            if self.fail_on_exception:
                raise err.exc
    else:
        print(f'\tskipping custom_save_pipeline_as (no enable_save_* pkl flags)')
    # END if should_save_any_pkls

    if enable_save_h5:
        try:
            assert self.collected_outputs_path.exists()
            ## BATCH_DATE_TO_USE often already appends custom_suffix (e.g. '2026-11-24_Apogee_withNormal...'); session_identifier also includes it — strip so the filename is not doubled
            _pipeline_h5_output_date_str: str = self.BATCH_DATE_TO_USE
            if (custom_suffix is not None) and (len(custom_suffix) > 0) and isinstance(_pipeline_h5_output_date_str, str) and _pipeline_h5_output_date_str.endswith(custom_suffix):
                _pipeline_h5_output_date_str = _pipeline_h5_output_date_str[:-len(custom_suffix)]
            hdf5_output_path, _, _ = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=_pipeline_h5_output_date_str, data_identifier_str='(pipeline_results)', parent_output_path=self.collected_outputs_path.resolve(), out_extension='.h5')
            _pipeline_h5_path, _HDF5_err = curr_active_pipeline.export_pipeline_to_h5(override_path=hdf5_output_path)
            if (_HDF5_err is None) and isinstance(_pipeline_h5_path, Path):
                hdf5_output_path = _pipeline_h5_path
                custom_save_filepaths_dict['pipeline_h5'] = hdf5_output_path
                was_write_good = True
                print(f'\tpipeline hdf5_output_path: "{hdf5_output_path}"')
            else:
                custom_save_filepaths_dict.pop('pipeline_h5', None)
                hdf5_output_path = None
                if _HDF5_err is not None:
                    print(f"ERROR: encountered exception {_HDF5_err} while trying to export pipeline HDF5 for {curr_session_context}")
                    if self.fail_on_exception:
                        raise _HDF5_err.exc

        except Exception as e:
            exception_info = sys.exc_info()
            err = CapturedException(e, exception_info)
            custom_save_filepaths_dict.pop('pipeline_h5', None)
            hdf5_output_path = None
            print(f"ERROR: encountered exception {err} while trying to export pipeline HDF5 for {curr_session_context}")
            if self.fail_on_exception:
                raise err.exc
    # END if enable_save_h5

    callback_outputs = {
     'desired_suffix': custom_suffix,
    #  'session_files_dict': _existing_session_files_dict, 'successfully_copied_files_dict':_successful_copies_dict,
     'session_files_dict': custom_save_filepaths_dict, 'successfully_copied_files_dict': custom_save_filepaths_dict,
     'was_write_good': was_write_good,
    }
    if enable_save_h5 and isinstance(hdf5_output_path, Path):
        callback_outputs['hdf5_output_path'] = hdf5_output_path

    if should_write_posterior_h5:
        active_export_parent_output_path: Path = self.collected_outputs_path.resolve()
        try:
            ## Get needed results
            rank_order_results = curr_active_pipeline.global_computation_results.computed_data.get('RankOrder', None)
            if rank_order_results is not None:
                minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
                included_qclu_values: List[int] = rank_order_results.included_qclu_values
            else:
                ## get from parameters:
                minimum_inclusion_fr_Hz: float = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
                included_qclu_values: List[int] = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values

            # DirectionalMergedDecoders: Get the result after computation:
            directional_laps_results = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps'] # : "DirectionalLapsResult"
            track_templates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values) # non-shared-only -- !! Is minimum_inclusion_fr_Hz=None the issue/difference? : "TrackTemplates"
            directional_decoders_epochs_decode_result: DecoderDecodedEpochsResult = curr_active_pipeline.global_computation_results.computed_data['DirectionalDecodersEpochsEvaluations']
            directional_decoders_epochs_decode_result.add_all_extra_epoch_columns(curr_active_pipeline, track_templates=track_templates, required_min_percentage_of_active_cells=0.33333333, debug_print=False)

            ## Get save paths
            # posteriors_save_path = Path('output/newest_all_decoded_epoch_posteriors.h5').resolve()
            _parent_save_context: IdentifyingContext = curr_active_pipeline.build_display_context_for_session('save_decoded_posteriors_to_HDF5')
            # output_man = curr_active_pipeline.get_output_manager(context_to_path_mode=ContextToPathMode.GLOBAL_UNIQUE, override_output_parent_path=active_export_parent_output_path)
            # print(f'_parent_save_context: {_parent_save_context}')
            # posteriors_save_path: Path = output_man.get_figure_save_file_path(final_context=_parent_save_context).with_suffix('.h5')
            posteriors_save_path: Path = PosteriorExporting.build_custom_export_to_h5_path(curr_active_pipeline, output_date_str=None, data_identifier_str='(decoded_posteriors)', a_tbin_size=directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size, parent_output_path=active_export_parent_output_path)
            print(f'posteriors_save_path: "{posteriors_save_path}')

            # pos_bin_size: float = directional_decoders_epochs_decode_result.pos_bin_size
            # ripple_decoding_time_bin_size: float = directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size
            # laps_decoding_time_bin_size: float = directional_decoders_epochs_decode_result.laps_decoding_time_bin_size
            decoder_laps_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult] = directional_decoders_epochs_decode_result.decoder_laps_filter_epochs_decoder_result_dict
            decoder_ripple_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult] = directional_decoders_epochs_decode_result.decoder_ripple_filter_epochs_decoder_result_dict
            directional_merged_decoders_result = curr_active_pipeline.global_computation_results.computed_data.get('DirectionalMergedDecoders')
            _shared_xbin = deepcopy(track_templates.get_decoders()[0].xbin)
            _shared_pos_df = deepcopy(curr_active_pipeline.sess.position.to_dataframe())

            out_contexts = PosteriorExporting.perform_save_all_decoded_posteriors_to_HDF5(decoder_laps_filter_epochs_decoder_result_dict, decoder_ripple_filter_epochs_decoder_result_dict, _save_context=_parent_save_context, save_path=posteriors_save_path,
                                                                                        pseudo2D_laps_filter_epochs_decoder_result=getattr(directional_merged_decoders_result, 'all_directional_laps_filter_epochs_decoder_result', None),
                                                                                        pseudo2D_ripple_filter_epochs_decoder_result=getattr(directional_merged_decoders_result, 'all_directional_ripple_filter_epochs_decoder_result', None),
                                                                                        xbin=_shared_xbin, pos_df=_shared_pos_df)
            callback_outputs['posteriors_h5'] = posteriors_save_path
            print(f'\tposteriors_save_path: "{posteriors_save_path}"')

        except Exception as e:
            exception_info = sys.exc_info()
            err = CapturedException(e, exception_info)
            print(f"\tERROR: encountered exception {err} while trying to build the session POSTERIORS HDF output for {curr_session_context}")
            if self.fail_on_exception:
                raise err.exc
    # END if should_write_posterior_h5

    across_session_results_extended_dict['save_custom_session_files_completion_function'] = callback_outputs

    if was_write_good and isinstance(hdf5_output_path, Path) and hdf5_output_path.exists():
        print(f'\tHDF5 file "{hdf5_output_path}" successfully written out! done.')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['backup', 'versioning', 'copy', 'pure'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-09-25 06:22', related_items=[])
def backup_previous_session_files_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, desired_suffix: str = 'Pre2024-07-16') -> dict:
    """ Makes a backup copy of the pipeline's files (pkl, HDF5) with desired suffix
    
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import backup_previous_session_files_completion_function
    
    Results can be extracted from batch output by 
    
    # Extracts the callback results 'determine_session_t_delta_completion_function':
    extracted_callback_fn_results = {a_sess_ctxt:a_result.across_session_results.get('determine_session_t_delta_completion_function', {}) for a_sess_ctxt, a_result in global_batch_run.session_batch_outputs.items() if a_result is not None}


    """
    import sys
    from datetime import timedelta, datetime
    from pyphocorehelpers.Filesystem.metadata_helpers import FilesystemMetadata
    from pyphocorehelpers.exception_helpers import ExceptionPrintingContext, CapturedException
    import shutil

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'backup_previous_session_files_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    ## Recover qclu, fr_Hz filters:
    all_params_dict = curr_active_pipeline.get_all_parameters()
    preprocessing_parameters = all_params_dict['preprocessing']
    rank_order_shuffle_analysis_parameters = all_params_dict['rank_order_shuffle_analysis']
    minimum_inclusion_fr_Hz = deepcopy(rank_order_shuffle_analysis_parameters['minimum_inclusion_fr_Hz'])
    included_qclu_values = deepcopy(rank_order_shuffle_analysis_parameters['included_qclu_values'])

    ## what computes track_templates? I think that is where the qclu and fr_Hz limits are actually applied
    minimum_inclusion_fr_Hz
    included_qclu_values

    was_write_good: bool = False

    _out = {'pipeline_pkl': curr_active_pipeline.pickle_path,
            'global_computation_pkl': curr_active_pipeline.global_computation_results_pickle_path,
            'pipeline_h5': curr_active_pipeline.h5_export_path,
    }
    _existing_session_files_dict = {a_name:a_path for a_name, a_path in _out.items() if a_path.exists()}

    _successful_copies_dict = {}
    # for a_name, a_path in _out.items():
    for a_name, a_path in _existing_session_files_dict.items():
        if a_path.exists():
            # file really exists, do something with it
            desired_path: Path = a_path.with_stem(f"{a_path.stem}_{desired_suffix}").resolve() # # WindowsPath('W:/Data/KDIBA/gor01/one/2006-6-08_14-26-15/output/pipeline_results_Pre2024-07-09.h5')
            ## hopefully it doesn't already exist!
            desired_path.exists()

            ## copy
            try:
                print(f"'{a_path}' backing up -> to desired_path: '{desired_path}'")
                shutil.copy(a_path, desired_path)
                print('done.')
                was_write_good = True
                _successful_copies_dict[a_name] = desired_path

            except BaseException as e:
                exception_info = sys.exc_info()
                err = CapturedException(e, exception_info)
                print(f"ERROR: encountered exception {err} while trying to backup the {a_name} file at {a_path} for {curr_session_context}")
                if self.fail_on_exception:
                    raise err.exc
            
    callback_outputs = {
     'desired_suffix': desired_suffix,
     'session_files_dict': _existing_session_files_dict, 'successfully_copied_files_dict':_successful_copies_dict,
    }
    across_session_results_extended_dict['backup_previous_session_files_completion_function'] = callback_outputs
    
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['export', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-01-01 00:00', related_items=[])
def determine_computation_datetimes_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict) -> dict:
    """ 
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import determine_computation_datetimes_completion_function
    
    Results can be extracted from batch output by 
    
    # Extracts the callback results 'determine_computation_datetimes_completion_function':
    extracted_callback_fn_results = {a_sess_ctxt:a_result.across_session_results.get('determine_computation_datetimes_completion_function', {}) for a_sess_ctxt, a_result in global_batch_run.session_batch_outputs.items() if a_result is not None}


    """
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'determine_computation_datetimes_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    
    global_pickle_path = curr_active_pipeline.global_computation_results_pickle_path.resolve()
    assert global_pickle_path.exists()
    global_pickle_path

    callback_outputs = {
     'global_pickle_path': global_pickle_path   
    }

    across_session_results_extended_dict['determine_computation_datetimes_completion_function'] = callback_outputs
    

    # print(f'>>\t done with {curr_session_context}')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['t_delta', 'export', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-01-01 00:00', related_items=[])
def determine_session_t_delta_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict) -> dict:
    """ 
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import determine_computation_datetimes_completion_function
    
    Results can be extracted from batch output by 
    
    # Extracts the callback results 'determine_session_t_delta_completion_function':
    extracted_callback_fn_results = {a_sess_ctxt:a_result.across_session_results.get('determine_session_t_delta_completion_function', {}) for a_sess_ctxt, a_result in global_batch_run.session_batch_outputs.items() if a_result is not None}


    """
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'determine_session_t_delta_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
    print(f'\t{curr_session_basedir}:\tt_start: {t_start}, t_delta: {t_delta}, t_end: {t_end}')
    
    callback_outputs = {
     't_start': t_start, 't_delta':t_delta, 't_end': t_end   
    }
    across_session_results_extended_dict['determine_session_t_delta_completion_function'] = callback_outputs
    
    # print(f'>>\t done with {curr_session_context}')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['all_neuron_stats_table', 'neuron_replay_stats_df_CSV', 'final-publication', 'JSON', 'CSV', 'peak', 'pf', 'peak_promenance', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=['AcrossSessionsResults.build_neuron_identities_df_for_CSV'], used_by=[], creation_date='2024-01-01 00:00', related_items=[])
def compute_and_export_session_extended_placefield_peak_information_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                                                             save_csv:bool=True, save_json:bool=False) -> dict:
    """  Extracts peak information for the placefields for each neuron. Responsible for outputting the combined neuron information CSV used in the final paper results by merging the three+ informationt tables into one `all_neuron_stats_table`
    
    
    
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import kdiba_session_post_fixup_completion_function
    
    Results can be extracted from batch output by 
    
    # Extracts the callback results 'compute_and_export_session_extended_placefield_peak_information_completion_function':
    callback_outputs = across_session_results_extended_dict['compute_and_export_session_extended_placefield_peak_information_completion_function']
    csv_output_path = callback_outputs['csv_output_path']
    
    
    extracted_callback_fn_results = {a_sess_ctxt:a_result.across_session_results.get('compute_and_export_session_extended_placefield_peak_information_completion_function', {}) for a_sess_ctxt, a_result in global_batch_run.session_batch_outputs.items() if a_result is not None}


    Exports
        *_neuron_replay_stats_df.csv
        *_neuron_replay_stats_df.json
        
    """
    import sys
    from pyphocorehelpers.exception_helpers import ExceptionPrintingContext, CapturedException
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsResults # for .build_neuron_identities_df_for_CSV

    # Dict[IdentifyingContext, InstantaneousSpikeRateGroupsComputation]

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_export_session_extended_placefield_peak_information_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')
    
    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name # '2006-6-08_14-26-15'
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    print(f'CURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')

    callback_outputs = {
        'csv_output_path': None,
        'json_output_path': None, #'t_end': t_end   
        
    }
    err = None

    # active_csv_parent_output_path = curr_active_pipeline.get_output_path().resolve()
    active_export_parent_output_path = self.collected_outputs_path.resolve()

    try:

        # 2025-06-09 18:22 - Added combined output helper:        
        all_neuron_stats_table: pd.DataFrame = AcrossSessionsResults.build_neuron_identities_df_for_CSV(curr_active_pipeline=curr_active_pipeline)
        # # Pre-2025-06-09 Export mode
        # rank_order_results = curr_active_pipeline.global_computation_results.computed_data['RankOrder']
        # minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
        # included_qclu_values: List[int] = rank_order_results.included_qclu_values
        # directional_laps_results = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps']
        # track_templates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values) # non-shared-only -- !! Is minimum_inclusion_fr_Hz=None the issue/difference?
        # print(f'minimum_inclusion_fr_Hz: {minimum_inclusion_fr_Hz}')
        # print(f'included_qclu_values: {included_qclu_values}')
    
        # print(f'\t doing specific instantaneous firing rate computation for context: {curr_session_context}...')
        # jonathan_firing_rate_analysis_result: JonathanFiringRateAnalysisResult = curr_active_pipeline.global_computation_results.computed_data.jonathan_firing_rate_analysis
        # neuron_replay_stats_df: pd.DataFrame = deepcopy(jonathan_firing_rate_analysis_result.neuron_replay_stats_df)
        # neuron_replay_stats_df, all_pf2D_peaks_modified_columns = jonathan_firing_rate_analysis_result.add_peak_promenance_pf_peaks(curr_active_pipeline=curr_active_pipeline, track_templates=track_templates)
        # neuron_replay_stats_df, all_pf1D_peaks_modified_columns = jonathan_firing_rate_analysis_result.add_directional_pf_maximum_peaks(track_templates=track_templates)
        # # both_included_neuron_stats_df = deepcopy(neuron_replay_stats_df[neuron_replay_stats_df['LS_pf_peak_x_diff'].notnull()]).drop(columns=['track_membership', 'neuron_type'])
        
        print(f'\t\t done (success).')

    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        print(f"WARN: on_complete_success_execution_session: encountered exception {err} while trying to compute the extended placefield peak information and set self.across_sessions_instantaneous_fr_dict[{curr_session_context}]")
        # if self.fail_on_exception:
        #     raise e.exc
        # _out_inst_fr_comps = None
        all_neuron_stats_table = None
        pass
    

    if (all_neuron_stats_table is not None) and save_csv:
        print(f'\t try saving to CSV...')
        # Save DataFrame to CSV
        csv_output_path = active_export_parent_output_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_neuron_replay_stats_df.csv').resolve()
        try:
            all_neuron_stats_table.to_csv(csv_output_path)
            print(f'\t saving to CSV: "{csv_output_path}" done.')
            callback_outputs['csv_output_path'] = csv_output_path

        except Exception as e:
            exception_info = sys.exc_info()
            err = CapturedException(e, exception_info)
            print(f"ERROR: encountered exception {err} while trying to save to CSV for {curr_session_context}")
            csv_output_path = None # set to None because it failed.
            if self.fail_on_exception:
                raise err.exc
    else:
        csv_output_path = None


    ## standalone saving:
    if (all_neuron_stats_table is not None) and save_json:
        print(f'\t try saving to JSON...')
        # Save DataFrame to JSON
        json_output_path = active_export_parent_output_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_neuron_replay_stats_df.json').resolve()
        try:
            all_neuron_stats_table.to_json(json_output_path, orient='records', lines=True) ## This actually looks pretty good!
            print(f'\t saving to JSON: "{json_output_path}" done.')
            callback_outputs['json_output_path'] = json_output_path

        except Exception as e:
            exception_info = sys.exc_info()
            err = CapturedException(e, exception_info)
            print(f"ERROR: encountered exception {err} while trying to save to json for {curr_session_context}")
            json_output_path = None # set to None because it failed.
            if self.fail_on_exception:
                raise err.exc
    else:
        json_output_path = None

    across_session_results_extended_dict['compute_and_export_session_extended_placefield_peak_information_completion_function'] = callback_outputs
    
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict



@function_attributes(short_name=None, tags=['posterior', 'marginal', 'CSV', 'non-PBE', 'epochs', 'decoding'], input_requires=[], output_provides=[], uses=['GenericDecoderDictDecodedEpochsDictResult', 'pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.EpochComputationFunctions.EpochComputationFunctions.perform_compute_non_PBE_epochs'], used_by=[], creation_date='2025-03-09 16:35', related_items=['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'])
def generalized_decode_epochs_dict_and_export_results_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, epochs_decoding_time_bin_size:float=0.025, force_recompute:bool=True, debug_print:bool=True, export_pkl: bool=True, compute_2D=False, export_filename_extra_suffix_parts: Optional[List[str]]=None, train_test_laps_decoding_time_bin_size: Optional[float]=None) -> dict:
    """ Aims to generally:
    1. Build a dict of decoders (usually 1D) built on several different subsets of input epochs (long_LR_laps-only, long_laps-only, long_non_PBE-only, ...etc
    2. Use these decoders and the neural data to decode posteriors for a variety of parameters (e.g. cell types, epochs-to-be-decoded, time_bin_sizes, etc)
    3. Compute Pseudo2D (Context x Position) versions of these sets of decoders and decode using thse
    4. Compute a variety of marginals for each result (track_ID marginals, run_dir_marginals, etc)
    5. Export all the results to .CSV for later plotting and across-session analysis
    6. After those CSVs (including ``perfmnc_session``), export TrainTestSplit held-out lap position-error CSVs
       (``train_test_pos_err`` / ``train_test_pos_err_agg``) via ``export_kdiba_train_test_position_error_csvs``.
       Override bin size with ``train_test_laps_decoding_time_bin_size`` (defaults to ``epochs_decoding_time_bin_size``).
    
    Calls ['non_PBE_epochs_results', 'generalized_specific_epochs_decoding'] global computation functions
    
    
    USES: `GenericDecoderDictDecodedEpochsDictResult`, `export_kdiba_train_test_position_error_csvs`
    
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import generalized_decode_epochs_dict_and_export_results_completion_function
    
    Results can be extracted from batch output by 
    
    # Extracts the callback results 'determine_session_t_delta_completion_function':
    extracted_callback_fn_results = {a_sess_ctxt:a_result.across_session_results.get('determine_session_t_delta_completion_function', {}) for a_sess_ctxt, a_result in global_batch_run.session_batch_outputs.items() if a_result is not None}

    ['basepath', 'session_spec', 'session_name', 'session_context', 'format_name', 'preprocessing_parameters', 'absolute_start_timestamp', 'position_sampling_rate_Hz', 'microseconds_to_seconds_conversion_factor', 'pix2cm', 'x_midpoint', 'loaded_track_limits', 'is_resolved', 'resolved_required_filespecs_dict', 'resolved_optional_filespecs_dict', 'x_unit_midpoint', 'first_valid_pos_time', 'last_valid_pos_time']

    
    OUTPUTS:
    
        callback_outputs = _across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function'] # 'PostHocPipelineFixup'
        a_new_fully_generic_result: GenericDecoderDictDecodedEpochsDictResult = callback_outputs['a_new_fully_generic_result']
        csv_save_paths_dict: Dict[str, Path] = callback_outputs['csv_save_paths_dict']
        a_new_fully_generic_result

    """
    from typing import Literal
    from neuropy.core.epoch import EpochsAccessor, Epoch, ensure_dataframe, ensure_Epoch, TimeColumnAliasesProtocol
    from pyphocorehelpers.print_helpers import get_now_rounded_time_str
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.EpochComputationFunctions import EpochComputationFunctions, EpochComputationsComputationsContainer, DecodingResultND, Compute_NonPBE_Epochs, KnownFilterEpochs, GeneralDecoderDictDecodedEpochsDictResult
    from neuropy.utils.result_context import DisplaySpecifyingIdentifyingContext
    from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult, SingleEpochDecodedResult
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrainTestSplitResult, TrainTestLapsSplitting, CustomDecodeEpochsResult, decoder_name, epoch_split_key, get_proper_global_spikes_df, DirectionalPseudo2DDecodersResult, export_kdiba_train_test_position_error_csvs
    from pyphoplacecellanalysis.Analysis.Decoder.context_dependent import GenericDecoderDictDecodedEpochsDictResult #, KnownNamedDecoderTrainedComputeEpochsType, KnownNamedDecodingEpochsType, MaskedTimeBinFillType, DataTimeGrain, GenericResultTupleIndexType
    from pyphocorehelpers.assertion_helpers import Assert
    from pyphoplacecellanalysis.General.Batch.NonInteractiveProcessing import batch_evaluate_required_computations, batch_extended_computations

    # ==================================================================================================================== #
    # BEGIN FUNCTION BODY                                                                                                  #
    # ==================================================================================================================== #

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'generalized_decode_epochs_dict_and_export_results_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, epochs_decoding_time_bin_size: {epochs_decoding_time_bin_size}, force_recompute: {force_recompute}, ...)')

    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import apply_export_filename_extra_suffix_parts_to_pipeline
    apply_export_filename_extra_suffix_parts_to_pipeline(curr_active_pipeline, export_filename_extra_suffix_parts=export_filename_extra_suffix_parts) ## disambiguates variant export filenames (e.g. appending '-variant_trackBodyPeakOnly')

    # ==================================================================================================================== #
    # New 2025-03-11 Generic Result:                                                                                       #
    # ==================================================================================================================== #

    if ('generalized_decode_epochs_dict_and_export_results_completion_function' in across_session_results_extended_dict) and force_recompute:
        ## drop the existing
        print(f'\tWARN: dropping the existing `generalized_decode_epochs_dict_and_export_results_completion_function` result because force_recompute is True')
        del across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']

    # a_new_fully_generic_result: GenericDecoderDictDecodedEpochsDictResult = GenericDecoderDictDecodedEpochsDictResult.batch_user_compute_fn(curr_active_pipeline=curr_active_pipeline, force_recompute=force_recompute, time_bin_size=epochs_decoding_time_bin_size, debug_print=debug_print)
                    
    ## Unpack from pipeline:
    # valid_EpochComputations_result: EpochComputationsComputationsContainer = curr_active_pipeline.global_computation_results.computed_data['EpochComputations']
    fail_on_exception = True
    EpochComputations_result_needs_full_recompute: bool = False

    valid_EpochComputations_result: EpochComputationsComputationsContainer = curr_active_pipeline.global_computation_results.computed_data.get('EpochComputations', None)
    if valid_EpochComputations_result is None:
        print(f'\trecomputation is needed because "EpochComputations" is not in computed_data!')
        ## call computation function 'generalized_specific_epochs_decoding'        
        EpochComputations_result_needs_full_recompute = True
        
    else:
        ## already exists:
        extant_result_decoding_time_bin_size: float = deepcopy(valid_EpochComputations_result.epochs_decoding_time_bin_size) ## just get the standard size. Currently assuming all things are the same size!
        print(f'\textant_result_decoding_time_bin_size: {extant_result_decoding_time_bin_size}')
        EpochComputations_result_needs_full_recompute = (epochs_decoding_time_bin_size != extant_result_decoding_time_bin_size)
        if EpochComputations_result_needs_full_recompute:
            print(f"\t\tERROR: valid_EpochComputations_result.epochs_decoding_time_bin_size: {extant_result_decoding_time_bin_size} != epochs_decoding_time_bin_size: {epochs_decoding_time_bin_size}.\n\tA FULL RECOMPUTE WILL BE NEEDED!")
            ## drop existing result
            dropped_EpochComputations_result: EpochComputationsComputationsContainer = curr_active_pipeline.global_computation_results.computed_data.pop('EpochComputations', None)
            print(f'\t\t dropped_EpochComputations_result removed!.')

        # assert epochs_decoding_time_bin_size == extant_result_decoding_time_bin_size, f"\tERROR: valid_EpochComputations_result.epochs_decoding_time_bin_size: {extant_result_decoding_time_bin_size} != epochs_decoding_time_bin_size: {epochs_decoding_time_bin_size}"

    if EpochComputations_result_needs_full_recompute:
        # a_new_fully_generic_result: GenericDecoderDictDecodedEpochsDictResult = GenericDecoderDictDecodedEpochsDictResult.batch_user_compute_fn(curr_active_pipeline=curr_active_pipeline, force_recompute=force_recompute, time_bin_size=epochs_decoding_time_bin_size, debug_print=debug_print)

        ## Next wave of computations
        extended_computations_include_includelist = ['split_to_directional_laps', 'non_PBE_epochs_results', 'generalized_specific_epochs_decoding',] # do only specified
        computation_kwargs_dict = {'non_PBE_epochs_results': dict(epochs_decoding_time_bin_size=epochs_decoding_time_bin_size, drop_previous_result_and_compute_fresh=False, compute_2D=compute_2D), }

        # force_recompute_override_computations_includelist = deepcopy(extended_computations_include_includelist)
        force_recompute_override_computations_includelist = []
        needs_computation_output_dict, valid_computed_results_output_list, remaining_include_function_names = batch_evaluate_required_computations(curr_active_pipeline, include_includelist=extended_computations_include_includelist, include_global_functions=True, fail_on_exception=False, progress_print=True,
                                                            force_recompute=force_recompute, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, debug_print=False)

        if debug_print:
            print(f'\tPost-load global computations: needs_computation_output_dict: {[k for k,v in needs_computation_output_dict.items() if (v is not None)]}')

        # Post-hoc verification that the computations worked and that the validators reflect that. The list should be empty now.
        newly_computed_values = batch_extended_computations(curr_active_pipeline, include_includelist=extended_computations_include_includelist, include_global_functions=True, fail_on_exception=False, progress_print=True,
                                                            force_recompute=force_recompute, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, 
                                                            computation_kwargs_dict=computation_kwargs_dict,
                                                            debug_print=False)

        needs_computation_output_dict, valid_computed_results_output_list, remaining_include_function_names = batch_evaluate_required_computations(curr_active_pipeline, include_includelist=extended_computations_include_includelist, include_global_functions=True, fail_on_exception=False, progress_print=True,
                                                            force_recompute=force_recompute, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, debug_print=False)
        if debug_print:
            print(f'\tPost-load global computations: needs_computation_output_dict: {[k for k,v in needs_computation_output_dict.items() if (v is not None)]}')
        print(f'\t...recomputation done.')
        valid_EpochComputations_result: EpochComputationsComputationsContainer = curr_active_pipeline.global_computation_results.computed_data.get('EpochComputations', None)
        assert valid_EpochComputations_result is not None, f"valid_EpochComputations_result is still None ever after attempted recomputation!!"



    a_new_fully_generic_result: GenericDecoderDictDecodedEpochsDictResult = valid_EpochComputations_result.a_generic_decoder_dict_decoded_epochs_dict_result

    # valid_EpochComputations_result_pkl_output_path: Path = curr_active_pipeline.get_output_path().joinpath('2025-12-10_valid_EpochComputations_result.pkl')
    # valid_EpochComputations_result.save(pkl_output_path=valid_EpochComputations_result_pkl_output_path)
    # print(f'valid_EpochComputations_result_pkl_output_path: "{valid_EpochComputations_result_pkl_output_path.as_posix()}"')


    if (a_new_fully_generic_result is None):
        print(f'WARN/ERROR: a_new_fully_generic_result is None! Doing last-ditch recomputation...')
        ## Next wave of computations
        extended_computations_include_includelist=['generalized_specific_epochs_decoding',] # do only specified
        force_recompute_override_computations_includelist = []
        needs_computation_output_dict, valid_computed_results_output_list, remaining_include_function_names = batch_evaluate_required_computations(curr_active_pipeline, include_includelist=extended_computations_include_includelist, include_global_functions=True, fail_on_exception=False, progress_print=True,
                                                            force_recompute=False, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, debug_print=False)
        if debug_print:
            print(f'\tPost-load global computations: needs_computation_output_dict: {[k for k,v in needs_computation_output_dict.items() if (v is not None)]}')
        # Post-hoc verification that the computations worked and that the validators reflect that. The list should be empty now.
        newly_computed_values = batch_extended_computations(curr_active_pipeline, include_includelist=extended_computations_include_includelist, include_global_functions=True, fail_on_exception=fail_on_exception, progress_print=True,
                                                            force_recompute=False, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, debug_print=False)
        needs_computation_output_dict, valid_computed_results_output_list, remaining_include_function_names = batch_evaluate_required_computations(curr_active_pipeline, include_includelist=extended_computations_include_includelist, include_global_functions=True, fail_on_exception=False, progress_print=True,
                                                            force_recompute=False, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, debug_print=False)
        if debug_print:
            print(f'\tPost-load global computations: needs_computation_output_dict: {[k for k,v in needs_computation_output_dict.items() if (v is not None)]}')
        print(f'\t...a_generic_decoder_dict_decoded_epochs_dict_result recomputation done.')
        a_new_fully_generic_result: GenericDecoderDictDecodedEpochsDictResult = valid_EpochComputations_result.a_generic_decoder_dict_decoded_epochs_dict_result
        assert a_new_fully_generic_result is not None, f"a_new_fully_generic_result is still None ever after attempted recomputation!!"
        
    ## now both are good!
    assert valid_EpochComputations_result is not None
    assert a_new_fully_generic_result is not None

    epochs_decoding_time_bin_size: float = valid_EpochComputations_result.epochs_decoding_time_bin_size ## just get the standard size. Currently assuming all things are the same size!
    print(f'\tepochs_decoding_time_bin_size: {epochs_decoding_time_bin_size}')
    assert epochs_decoding_time_bin_size == valid_EpochComputations_result.epochs_decoding_time_bin_size, f"\tERROR: valid_EpochComputations_result.epochs_decoding_time_bin_size: {valid_EpochComputations_result.epochs_decoding_time_bin_size} != epochs_decoding_time_bin_size: {epochs_decoding_time_bin_size}"

    # ==================================================================================================================== #
    # Create and add the output                                                                                            #
    # ==================================================================================================================== #
    if 'generalized_decode_epochs_dict_and_export_results_completion_function' not in across_session_results_extended_dict:
        ## create
        print(f"\t creating new across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['a_new_fully_generic_result'] result.")
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function'] = {
            'a_new_fully_generic_result': deepcopy(a_new_fully_generic_result),
            'csv_save_paths_dict': {},
        }
    else:
        ## update the existing result
        print(f'\t updating existing result.')
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['a_new_fully_generic_result'] = deepcopy(a_new_fully_generic_result)

    ## Export to CSVs:
    decoding_time_bin_size: float = epochs_decoding_time_bin_size

    active_export_parent_output_path = self.collected_outputs_path.resolve()
    Assert.path_exists(active_export_parent_output_path)
    csv_save_paths_dict = a_new_fully_generic_result.default_export_all_CSVs(active_export_parent_output_path=active_export_parent_output_path, owning_pipeline_reference=curr_active_pipeline, decoding_time_bin_size=decoding_time_bin_size)
    across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['csv_save_paths_dict'] = deepcopy(csv_save_paths_dict)
    print(f'csv_save_paths_dict: {csv_save_paths_dict}\n')

    # TrainTestSplit held-out lap position error (alongside perfmnc context metrics)
    _tt_tbin: float = float(train_test_laps_decoding_time_bin_size) if (train_test_laps_decoding_time_bin_size is not None) else float(decoding_time_bin_size)
    try:
        train_test_pos_err_csv_paths, _train_test_pos_err_df, _train_test_pos_err_agg_df, _train_test_pos_err_bins_df = export_kdiba_train_test_position_error_csvs(curr_active_pipeline=curr_active_pipeline, parent_output_path=active_export_parent_output_path, active_laps_decoding_time_bin_size=_tt_tbin, output_date_str=getattr(self, 'BATCH_DATE_TO_USE', None), force_recompute_directional_train_test_split_result=False, debug_print=bool(debug_print))
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['train_test_pos_err_csv_paths'] = deepcopy(train_test_pos_err_csv_paths)
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['train_test_pos_err_df'] = _train_test_pos_err_df
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['train_test_pos_err_bins_df'] = _train_test_pos_err_bins_df
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['train_test_pos_err_error'] = None
        csv_save_paths_dict = {**csv_save_paths_dict, **{f'train_test_{k}': v for k, v in train_test_pos_err_csv_paths.items()}}
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['csv_save_paths_dict'] = deepcopy(csv_save_paths_dict)
        print(f'train_test_pos_err_csv_paths: {train_test_pos_err_csv_paths}')
    except Exception as e:
        print(f'WARN: TrainTestSplit position-error export failed for {curr_session_context}: {e}')
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['train_test_pos_err_csv_paths'] = None
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['train_test_pos_err_bins_df'] = None
        across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['train_test_pos_err_error'] = repr(e)
        if getattr(self, 'fail_on_exception', False):
            raise


    if export_pkl:
        from pyphoplacecellanalysis.General.Pipeline.NeuropyPipeline import _get_custom_suffix_for_filename_from_computation_metadata
        from pyphocorehelpers.Filesystem.path_helpers import sanitize_filename_for_Windows
        
        try:
            active_export_parent_output_path = self.collected_outputs_path.resolve()
            Assert.path_exists(active_export_parent_output_path)
            
            # ## build output path:
            # complete_session_context, (session_context, additional_session_context) = curr_active_pipeline.get_complete_session_context()
            # custom_suffix: str = _get_custom_suffix_for_filename_from_computation_metadata(use_concise_formatting=True, **additional_session_context.to_dict()).removeprefix('-')
            # full_custom_suffix: str = '_'.join([session_context.get_description(separator='_'), custom_suffix]) # 'kdiba_gor01_two_2006-6-12_16-53-46__withNormalComputedReplays-qclu_1246789-frateThresh_2.0'
            # original_proposed_filename: str = f'2025-08-21_{full_custom_suffix}_a_new_fully_generic_result.pkl'
            # good_filename: str = sanitize_filename_for_Windows(original_proposed_filename)
            # pkl_save_path = active_export_parent_output_path.joinpath(good_filename).resolve()
            # # a_new_fully_generic_result.to_hdf(test_a_new_fully_generic_result_path, key=complete_session_context.get_description_as_session_global_uid(), enable_hdf_testing_mode=True, OVERRIDE_ALLOW_GLOBAL_NESTED_EXPANSION=True)
            # print(f'\ttrying to export pkl to pkl_save_path: "{pkl_save_path.as_posix()}"...')
            # a_new_fully_generic_result.save(pkl_output_path=pkl_save_path)
            
            pkl_save_path = a_new_fully_generic_result.export_pkl(active_export_parent_output_path=active_export_parent_output_path, owning_pipeline_reference=curr_active_pipeline)
            
            across_session_results_extended_dict['generalized_decode_epochs_dict_and_export_results_completion_function']['pkl_save_path'] = deepcopy(pkl_save_path)
            print(f'pkl_save_path: {pkl_save_path}\n')
            
        except Exception as e:
            raise e



    print('\t\tdone.')

    # print(f'>>\t done with {curr_session_context}')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')

    return across_session_results_extended_dict



@function_attributes(short_name=None, tags=['decoding', 'context', 'position', 'batch', 'export', 'fig5', 'occupancy', 'shuffles-indep', 'pure'], input_requires=['EpochComputations'], output_provides=['export_decoded_variables_evaluation_completion_function'], uses=['determine_decoded_context_uncertainty_as_fn_of_position', 'Figure5.export_session_occupancy_csv'], used_by=[], creation_date='2026-04-08 14:30', related_items=['generalized_decode_epochs_dict_and_export_results_completion_function'])
def export_decoded_variables_evaluation_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, time_bin_size: float = 0.025,
         export_sess_meas_decoded_occupancy: bool = True, export_decoded_ctxt_by_pos_uncertainty: bool = False, show_pos_by_ctxt_joint_figure: bool = False,
         export_filename_extra_suffix_parts: Optional[List[str]]=None) -> dict:
    """Batch hook for ``determine_decoded_context_uncertainty_as_fn_of_position`` plus ``Figure5.export_session_occupancy_csv``.

    Run after ``generalized_decode_epochs_dict_and_export_results_completion_function`` so ``EpochComputations`` is populated.
    Uncertainty and Fig5 exports use separate try/except blocks so one failure does not erase the other.

    Writes under ``self.collected_outputs_path`` (standard ``build_complete_session_identifier_filename_string`` names; ``output_date_str=self.BATCH_DATE_TO_USE``):

    - Uncertainty CSVs (one per pre/post-delta partition):
      ``{date}-{session}__{custom_replay}-(meas_decoded_occupancy_{pre_delta|post_delta})_tbin-{time_bin_size}.csv``
    - Uncertainty heatmap PNG (when export succeeds):
      ``{date}-{session}__{custom_replay}-(pos_by_ctxt_joint)_tbin-{time_bin_size}.png``
    - Figure 5 time-bin occupancy contribution CSV (default; filterable; can rebuild legacy ``(fig5_occupancy)``):
      ``{date}-{session}__{custom_replay}-(fig5_time_bin_occupancy_contrib)_tbin-{time_bin_size}.csv``

    See module docstring for shared tags ``shuffles-indep`` and ``pure``.
    """
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import apply_export_filename_extra_suffix_parts_to_pipeline
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import determine_decoded_context_uncertainty_as_fn_of_position
    from pyphoplacecellanalysis.SpecificResults.PhoDiba2023Paper import Figure5

    _callback_key = 'export_decoded_variables_evaluation_completion_function'
    if across_session_results_extended_dict is None:
        across_session_results_extended_dict = {}
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'export_decoded_variables_evaluation_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, export_decoded_ctxt_by_pos_uncertainty: {export_decoded_ctxt_by_pos_uncertainty}, export_sess_meas_decoded_occupancy: {export_sess_meas_decoded_occupancy}, ...)')
    assert self.collected_outputs_path.exists()
    apply_export_filename_extra_suffix_parts_to_pipeline(curr_active_pipeline, export_filename_extra_suffix_parts=export_filename_extra_suffix_parts) ## disambiguates variant export filenames (e.g. appending '-variant_trackBodyPeakOnly')

    callback_outputs = {'partition_keys': None, 'error': None, 'fig5_time_bin_occupancy_contrib_csv_path': None, 'fig5_time_bin_occupancy_contrib_error': None, 'fig5_occupancy_csv_path': None, 'fig5_occupancy_error': None}

    if export_decoded_ctxt_by_pos_uncertainty:
        try:
            _out = determine_decoded_context_uncertainty_as_fn_of_position(curr_active_pipeline, time_bin_size=time_bin_size, enable_export_path=self.collected_outputs_path.resolve(), show_pos_by_ctxt_joint_figure=show_pos_by_ctxt_joint_figure, output_date_str=self.BATCH_DATE_TO_USE)
            callback_outputs['partition_keys'] = list(_out.keys()) if _out is not None else []
            callback_outputs['error'] = None
        except Exception as e:
            print(f'WARN: export_decoded_variables_evaluation_completion_function (uncertainty) failed for {curr_session_context}: {e}')
            callback_outputs['partition_keys'] = None
            callback_outputs['error'] = repr(e)
            if self.fail_on_exception:
                across_session_results_extended_dict[_callback_key] = callback_outputs
                raise

    else:
        print(f'\tINFO: export_decoded_variables_evaluation_completion_function (pos_by_ctxt_joint) was skipped for {curr_session_context} because `export_decoded_ctxt_by_pos_uncertainty == False`')
        callback_outputs['partition_keys'] = None
        callback_outputs['error'] = None

    assert (not show_pos_by_ctxt_joint_figure), f'\t ERROR: export_decoded_variables_evaluation_completion_function: `show_pos_by_ctxt_joint_figure` must be False when `export_decoded_ctxt_by_pos_uncertainty` is False so the request for figure does not go unnoticed. \n\tNOTE: in batch/headless runs (got {show_pos_by_ctxt_joint_figure}); PNG export still works with show_pos_by_ctxt_joint_figure=False'

    if export_sess_meas_decoded_occupancy:
        try:
            fig5_csv_path = Figure5.export_session_occupancy_csv(curr_active_pipeline=curr_active_pipeline, parent_output_path=self.collected_outputs_path.resolve(), time_bin_size=time_bin_size, output_date_str=self.BATCH_DATE_TO_USE, occupancy_export_kind='time_bin_contrib')
            callback_outputs['fig5_time_bin_occupancy_contrib_csv_path'] = str(fig5_csv_path)
            callback_outputs['fig5_time_bin_occupancy_contrib_error'] = None
            # Legacy aliases (ReviewOfWork / older callers still read fig5_occupancy_* keys)
            callback_outputs['fig5_occupancy_csv_path'] = str(fig5_csv_path)
            callback_outputs['fig5_occupancy_error'] = None
        except Exception as e:
            print(f'\tWARN: export_decoded_variables_evaluation_completion_function (fig5_time_bin_occupancy_contrib) failed for {curr_session_context}: {e}')
            callback_outputs['fig5_time_bin_occupancy_contrib_csv_path'] = None
            callback_outputs['fig5_time_bin_occupancy_contrib_error'] = repr(e)
            callback_outputs['fig5_occupancy_csv_path'] = None
            callback_outputs['fig5_occupancy_error'] = repr(e)
            if self.fail_on_exception:
                across_session_results_extended_dict[_callback_key] = callback_outputs
                raise
    else:
        print(f'\tINFO: export_decoded_variables_evaluation_completion_function (fig5_time_bin_occupancy_contrib) was skipped for {curr_session_context} because `export_sess_meas_decoded_occupancy == False`')
        callback_outputs['fig5_time_bin_occupancy_contrib_csv_path'] = None
        callback_outputs['fig5_time_bin_occupancy_contrib_error'] = None
        callback_outputs['fig5_occupancy_csv_path'] = None
        callback_outputs['fig5_occupancy_error'] = None


    across_session_results_extended_dict[_callback_key] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['flickering', 'PBE', 'context', 'CSV', 'batch', 'export', 'Dragoi2024'], input_requires=['DirectionalMergedDecoders'], output_provides=['compute_and_export_pbe_flickering_completion_function'], uses=['PBEFlickeringAnalyzer', 'batch_extended_computations'], used_by=[], creation_date='2026-11-27 17:20', related_items=['pbe_flickering_analysis'])
def compute_and_export_pbe_flickering_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
        decoding_time_bin_size: float = 0.025, conf_thresh: float = 0.65, strict_conf_thresh: float = 0.75,
        min_num_unique_active_neurons_per_time_bin: int = 2, min_num_spikes_per_bin: int = 1, min_valid_bins: int = 4,
        num_within_shuffles: int = 500, num_pool_shuffles: int = 500, num_neuron_id_shuffles: int = 0,
        include_laps_control: bool = True, force_recompute: bool = False, drop_previous_result_and_compute_fresh: bool = False,
        debug_print: bool = False, export_filename_extra_suffix_parts: Optional[List[str]] = None) -> dict:
    """Compute/export within-PBE context flickering CSVs into collected_outputs.

    Writes:
      `{BATCH_DATE_TO_USE}-{session_id}-(pbe_flickering_df)_tbin-{tbin}.csv`
      `{BATCH_DATE_TO_USE}-{session_id}-(pbe_flickering_bouts_df)_tbin-{tbin}.csv`
    """
    from pyphocorehelpers.assertion_helpers import Assert
    from pyphocorehelpers.print_helpers import get_now_rounded_time_str
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import apply_export_filename_extra_suffix_parts_to_pipeline
    from pyphoplacecellanalysis.General.Batch.NonInteractiveProcessing import batch_extended_computations
    from pyphoplacecellanalysis.Analysis.Decoder.pbe_flickering import PBEFlickeringResult

    _callback_key = 'compute_and_export_pbe_flickering_completion_function'
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_export_pbe_flickering_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, decoding_time_bin_size: {decoding_time_bin_size}, ...)')
    apply_export_filename_extra_suffix_parts_to_pipeline(curr_active_pipeline, export_filename_extra_suffix_parts=export_filename_extra_suffix_parts)

    active_export_parent_output_path = self.collected_outputs_path.resolve()
    Assert.path_exists(active_export_parent_output_path)

    computation_kwargs_dict = {
        'pbe_flickering_analysis': dict(
            decoding_time_bin_size=float(decoding_time_bin_size),
            conf_thresh=float(conf_thresh),
            strict_conf_thresh=float(strict_conf_thresh),
            min_num_unique_active_neurons_per_time_bin=int(min_num_unique_active_neurons_per_time_bin),
            min_num_spikes_per_bin=int(min_num_spikes_per_bin),
            min_valid_bins=int(min_valid_bins),
            num_within_shuffles=int(num_within_shuffles),
            num_pool_shuffles=int(num_pool_shuffles),
            num_neuron_id_shuffles=int(num_neuron_id_shuffles),
            include_laps_control=bool(include_laps_control),
            drop_previous_result_and_compute_fresh=bool(drop_previous_result_and_compute_fresh),
        ),
    }
    extended_computations_include_includelist = ['split_to_directional_laps', 'merged_directional_placefields', 'pbe_flickering_analysis']
    force_recompute_override_computations_includelist = ['pbe_flickering_analysis'] if (force_recompute or drop_previous_result_and_compute_fresh) else []

    newly_computed_values = batch_extended_computations(
        curr_active_pipeline, include_includelist=extended_computations_include_includelist, include_global_functions=True, fail_on_exception=False, progress_print=True,
        force_recompute=bool(force_recompute), force_recompute_override_computations_includelist=force_recompute_override_computations_includelist,
        computation_kwargs_dict=computation_kwargs_dict, debug_print=bool(debug_print),
    )
    if debug_print:
        print(f'\tnewly_computed_values: {newly_computed_values}')

    flickering_result: PBEFlickeringResult = curr_active_pipeline.global_computation_results.computed_data.get('PBEFlickering', None)
    assert flickering_result is not None, 'PBEFlickering global result missing after computation'
    epoch_df = deepcopy(flickering_result.epoch_df) if flickering_result.epoch_df is not None else pd.DataFrame()
    bouts_df = deepcopy(flickering_result.bouts_df) if flickering_result.bouts_df is not None else pd.DataFrame()

    tbin_str = f'{float(decoding_time_bin_size)}'
    output_date_str: str = getattr(self, 'BATCH_DATE_TO_USE', None) or get_now_rounded_time_str(rounded_minutes=10)

    def _subfn_export(export_df: pd.DataFrame, data_identifier_str: str):
        out_path, out_filename, out_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(
            output_date_str=output_date_str, data_identifier_str=data_identifier_str, parent_output_path=active_export_parent_output_path, out_extension='.csv',
        )
        # Ensure _tbin- suffix for across-session parsers
        if f'_tbin-{tbin_str}' not in out_path.name:
            out_path = out_path.with_name(out_path.stem + f'_tbin-{tbin_str}' + out_path.suffix)
        export_df.to_csv(out_path)
        register_batch_output_file(curr_active_pipeline, out_path, metadata=dict(kind='csv', data_identifier_str=data_identifier_str), result_handler=self)
        return out_path

    epoch_csv_path = _subfn_export(epoch_df, data_identifier_str='(pbe_flickering_df)') if len(epoch_df) else None
    bouts_csv_path = _subfn_export(bouts_df, data_identifier_str='(pbe_flickering_bouts_df)') if len(bouts_df) else None
    print(f'\tpbe_flickering_df CSV: {epoch_csv_path}')
    print(f'\tpbe_flickering_bouts_df CSV: {bouts_csv_path}')

    across_session_results_extended_dict[_callback_key] = {
        'pbe_flickering_df_path': epoch_csv_path,
        'pbe_flickering_bouts_df_path': bouts_csv_path,
        'n_epochs': int(len(epoch_df)),
        'n_bouts': int(len(bouts_df)),
        'decoding_time_bin_size': float(decoding_time_bin_size),
    }
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['TrainTestSplit', 'position', 'error', 'CSV', 'KDIBA', 'batch', 'export', 'shuffles-indep', 'pure'], input_requires=[], output_provides=['compute_and_export_kdiba_train_test_position_error_completion_function'], uses=['export_kdiba_train_test_position_error_csvs'], used_by=['figures_export_laps_correct_decoder_side_by_side_completion_function'], creation_date='2026-11-20 18:00', related_items=['generalized_decode_epochs_dict_and_export_results_completion_function', 'export_kdiba_train_test_position_error_csvs', 'figures_export_laps_correct_decoder_side_by_side_completion_function'])
def compute_and_export_kdiba_train_test_position_error_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
        active_laps_decoding_time_bin_size: float = 0.025, force_recompute_directional_train_test_split_result: bool = False,
        should_mask_by_required_spike_counts: bool = True, min_num_spikes_per_bin_to_be_considered_active: int = 1, min_num_unique_active_neurons_per_time_bin: Optional[int] = 1, masked_bin_fill_mode: str = 'nan_filled',
        train_test_split_computation_kwargs: Optional[Dict] = None, debug_print: bool = False, export_filename_extra_suffix_parts: Optional[List[str]] = None) -> dict:
    """Ensure ``TrainTestSplit`` (compute-if-missing / mismatch-driven), decode held-out lap test segments, export position-error CSVs.

    Writes under ``self.collected_outputs_path``:
      ``*(train_test_pos_err)_tbin-{size}.csv`` (per-bin long table)
      ``*(train_test_pos_err_agg)_tbin-{size}.csv``

    Stashes in-memory ``train_test_pos_err_df`` / ``train_test_pos_err_agg_df`` / ``train_test_pos_err_bins_df`` on callback_outputs (epoch DF for figure joins).
    Low-firing masking kwargs (default ``min_num_unique_active_neurons_per_time_bin=1``) are forwarded to ``export_kdiba_train_test_position_error_csvs``.
    ``train_test_split_computation_kwargs``: optional split settings for mismatch-driven recompute of ``TrainTestSplit``.

    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import compute_and_export_kdiba_train_test_position_error_completion_function
    """
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import apply_export_filename_extra_suffix_parts_to_pipeline
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import export_kdiba_train_test_position_error_csvs

    _callback_key = 'compute_and_export_kdiba_train_test_position_error_completion_function'
    if across_session_results_extended_dict is None:
        across_session_results_extended_dict = {}
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_export_kdiba_train_test_position_error_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, active_laps_decoding_time_bin_size: {active_laps_decoding_time_bin_size}, min_num_unique_active_neurons_per_time_bin: {min_num_unique_active_neurons_per_time_bin}, force_recompute={force_recompute_directional_train_test_split_result}, ...)')
    assert self.collected_outputs_path.exists()
    apply_export_filename_extra_suffix_parts_to_pipeline(curr_active_pipeline, export_filename_extra_suffix_parts=export_filename_extra_suffix_parts)

    callback_outputs = {'train_test_pos_err_csv_paths': None, 'train_test_pos_err_df': None, 'train_test_pos_err_agg_df': None, 'train_test_pos_err_bins_df': None, 'active_laps_decoding_time_bin_size': float(active_laps_decoding_time_bin_size), 'min_num_unique_active_neurons_per_time_bin': min_num_unique_active_neurons_per_time_bin, 'train_test_split_computation_kwargs': train_test_split_computation_kwargs, 'error': None}
    try:
        train_test_pos_err_csv_paths, train_test_pos_err_df, train_test_pos_err_agg_df, train_test_pos_err_bins_df = export_kdiba_train_test_position_error_csvs(curr_active_pipeline=curr_active_pipeline, parent_output_path=self.collected_outputs_path.resolve(), active_laps_decoding_time_bin_size=float(active_laps_decoding_time_bin_size), output_date_str=getattr(self, 'BATCH_DATE_TO_USE', None), force_recompute_directional_train_test_split_result=bool(force_recompute_directional_train_test_split_result),
                                                                                   should_mask_by_required_spike_counts=bool(should_mask_by_required_spike_counts), min_num_spikes_per_bin_to_be_considered_active=int(min_num_spikes_per_bin_to_be_considered_active),
                                                                                   min_num_unique_active_neurons_per_time_bin=min_num_unique_active_neurons_per_time_bin, masked_bin_fill_mode=str(masked_bin_fill_mode),
                                                                                   train_test_split_computation_kwargs=train_test_split_computation_kwargs, debug_print=bool(debug_print))
        callback_outputs['train_test_pos_err_csv_paths'] = train_test_pos_err_csv_paths
        callback_outputs['train_test_pos_err_df'] = train_test_pos_err_df
        callback_outputs['train_test_pos_err_agg_df'] = train_test_pos_err_agg_df
        callback_outputs['train_test_pos_err_bins_df'] = train_test_pos_err_bins_df
        callback_outputs['error'] = None
        print(f'train_test_pos_err_csv_paths: {train_test_pos_err_csv_paths}')
    except Exception as e:
        print(f'WARN: compute_and_export_kdiba_train_test_position_error_completion_function failed for {curr_session_context}: {e}')
        callback_outputs['train_test_pos_err_csv_paths'] = None
        callback_outputs['train_test_pos_err_df'] = None
        callback_outputs['train_test_pos_err_agg_df'] = None
        callback_outputs['train_test_pos_err_bins_df'] = None
        callback_outputs['error'] = repr(e)
        across_session_results_extended_dict[_callback_key] = callback_outputs
        if getattr(self, 'fail_on_exception', False):
            raise
        return across_session_results_extended_dict

    across_session_results_extended_dict[_callback_key] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict


# ==================================================================================================================== #
# Bapun Train-Test Decoder Error                                                                                       #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['bapun', 'train-test', 'decoder', 'context-decoding', 'CSV', 'error', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=['BapunPositionDecodingPerformance', 'evaluate_bapun_context_decoder_performance', 'BapunContextDecoderPerformanceResult'], used_by=[], creation_date='2026-06-19 12:00', related_items=['figures_plot_bapun_train_test_decoder_error_distance_completion_function', 'evaluate_bapun_context_decoder_performance', 'BapunContextDecoderPerformanceResult'])
def compute_and_export_bapun_train_test_decoder_error_distance_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
        training_data_portion: float = 9.0/10.0, laps_decoding_time_bin_size: float = 0.250, maze_epoch_names: Optional[List[str]] = None, use_clusterless_decoders: Optional[bool] = None, save_csv: bool = True, evaluate_context_decoder: bool = True, debug_print: bool = False) -> dict:
    """Computes Bapun train/test lap decoder error and two-maze context decoder performance; exports CSVs to collected_outputs.

    Train/test position decoding and context decoder evaluation each run in separate try/except blocks.
    Context decoder failures are logged and stored in ``context_decoder_error`` but never re-raised,
    even when ``self.fail_on_exception`` is True.

    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import compute_and_export_bapun_train_test_decoder_error_distance_completion_function

    callback_outputs = across_session_results_extended_dict['compute_and_export_bapun_train_test_decoder_error_distance_completion_function']
    test_err_agg_df = callback_outputs['test_err_agg_df']
    context_decoder_overall_percent_correct = callback_outputs['context_decoder_overall_percent_correct']
    context_decoder_combined_laps_df = callback_outputs['context_decoder_combined_laps_df']
    """
    import sys
    from typing import Dict, Optional, List
    from pyphocorehelpers.exception_helpers import CapturedException
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import BapunPositionDecodingPerformance, evaluate_bapun_context_decoder_performance, _resolve_maze_epoch_names_for_multi_context_eval

    _MULTI_CONTEXT_DECODER_SUPPORTED_FORMATS = frozenset({'bapun', 'dandi_nwb', 'dandi_nwb_001754', 'dandi_nwb_001695'})
    session_format_name: Optional[str] = getattr(curr_session_context, 'format_name', None)
    if session_format_name not in _MULTI_CONTEXT_DECODER_SUPPORTED_FORMATS:
        print(f'WARN: compute_and_export_bapun_train_test_decoder_error_distance_completion_function skipped for unsupported session format: {curr_session_context}')
        return across_session_results_extended_dict

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_export_bapun_train_test_decoder_error_distance_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    print(f'\tCURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')

    resolved_maze_epoch_names: Optional[List[str]] = maze_epoch_names
    if resolved_maze_epoch_names is None:
        try:
            resolved_maze_epoch_names = _resolve_maze_epoch_names_for_multi_context_eval(curr_active_pipeline=curr_active_pipeline, maze_epoch_names=None, debug_print=debug_print)
        except ValueError as resolve_err:
            resolved_maze_epoch_names = None
            if debug_print:
                print(f'WARN: could not resolve maze_epoch_names: {resolve_err}')

    callback_outputs = {'test_err_agg_df': None, 'test_err_df_csv_path': None, 'test_err_agg_csv_path': None, 'training_data_portion': training_data_portion, 'laps_decoding_time_bin_size': laps_decoding_time_bin_size, 'use_clusterless_decoders': use_clusterless_decoders, 'context_decoder_evaluated': False, 'context_decoder_maze_epoch_names': None, 'context_decoder_overall_percent_correct': None, 'context_decoder_per_maze_percent_correct': None, 'context_decoder_combined_laps_df': None, 'context_decoder_summary_agg_df': None, 'context_decoder_laps_csv_path': None, 'context_decoder_summary_agg_csv_path': None, 'context_decoder_skip_reason': None, 'context_decoder_error': None}
    err = None

    try:
        test_err_agg_df, test_err_df, test_decode_results = BapunPositionDecodingPerformance.compute_bapun_train_test_decoder_error_distance(curr_active_pipeline=curr_active_pipeline, training_data_portion=training_data_portion, laps_decoding_time_bin_size=laps_decoding_time_bin_size, maze_epoch_names=maze_epoch_names, use_clusterless_decoders=use_clusterless_decoders, debug_print=debug_print)

        callback_outputs['test_err_agg_df'] = test_err_agg_df
        callback_outputs['test_decode_results_keys'] = list(test_decode_results.keys())

        if save_csv:
            test_err_df_csv_path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_bapun_train_test_decoder_error.csv').resolve()
            test_err_agg_csv_path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_bapun_train_test_decoder_error_agg.csv').resolve()
            test_err_df.to_csv(test_err_df_csv_path, index=False)
            test_err_agg_df.to_csv(test_err_agg_csv_path, index=False)
            callback_outputs['test_err_df_csv_path'] = test_err_df_csv_path
            callback_outputs['test_err_agg_csv_path'] = test_err_agg_csv_path
            print(f'\tsaved test_err_df CSV: "{test_err_df_csv_path}"')
            print(f'\tsaved test_err_agg_df CSV: "{test_err_agg_csv_path}"')

    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        print(f"ERROR: compute_and_export_bapun_train_test_decoder_error_distance_completion_function train/test decoder error encountered exception {err}")
        if self.fail_on_exception:
            raise err.exc

    if evaluate_context_decoder:
        try:
            if resolved_maze_epoch_names is None or len(resolved_maze_epoch_names) < 2:
                callback_outputs['context_decoder_skip_reason'] = f'need at least 2 maze_epoch_names with pf2D_Decoder, got {resolved_maze_epoch_names}'
                print(f'WARN: context decoder evaluation skipped for {curr_session_context}: {callback_outputs["context_decoder_skip_reason"]}')
            else:
                context_result = evaluate_bapun_context_decoder_performance(curr_active_pipeline=curr_active_pipeline, maze_epoch_names=resolved_maze_epoch_names, laps_decoding_time_bin_size=laps_decoding_time_bin_size, use_clusterless_decoders=use_clusterless_decoders, debug_print=debug_print)
                context_decoder_per_maze_percent_correct: Dict[str, float] = {maze_name: correctness.percent_correct_tuple.percent_laps_track_identity_estimated_correctly for maze_name, correctness in context_result.per_maze_context_correctness.items()}
                context_decoder_summary_rows: List[dict] = []
                for maze_name, correctness in context_result.per_maze_context_correctness.items():
                    n_laps = len(context_result.per_maze_laps_marginals_df[maze_name])
                    pct = correctness.percent_correct_tuple.percent_laps_track_identity_estimated_correctly
                    context_decoder_summary_rows.append({'maze': maze_name, 'n_laps': n_laps, 'percent_context_correct': pct, 'n_correct': int(round(pct * n_laps))})
                n_total_laps = len(context_result.combined_laps_df)
                n_total_correct = int(context_result.combined_laps_df['is_context_correct'].sum())
                context_decoder_summary_rows.append({'maze': 'OVERALL', 'n_laps': n_total_laps, 'percent_context_correct': context_result.overall_percent_correct, 'n_correct': n_total_correct})
                context_decoder_summary_agg_df = pd.DataFrame(context_decoder_summary_rows)

                callback_outputs['context_decoder_evaluated'] = True
                callback_outputs['context_decoder_maze_epoch_names'] = list(resolved_maze_epoch_names)
                callback_outputs['context_decoder_overall_percent_correct'] = context_result.overall_percent_correct
                callback_outputs['context_decoder_per_maze_percent_correct'] = context_decoder_per_maze_percent_correct
                callback_outputs['context_decoder_combined_laps_df'] = context_result.combined_laps_df
                callback_outputs['context_decoder_summary_agg_df'] = context_decoder_summary_agg_df

                print(f'\tOverall context-correct: {context_result.overall_percent_correct:.1%}')
                for maze_name, pct in context_decoder_per_maze_percent_correct.items():
                    print(f'\t  {maze_name}: {pct:.1%}')

                if save_csv:
                    context_decoder_laps_csv_path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_bapun_context_decoder_laps.csv').resolve()
                    context_decoder_summary_agg_csv_path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_bapun_context_decoder_summary_agg.csv').resolve()
                    context_result.combined_laps_df.to_csv(context_decoder_laps_csv_path, index=False)
                    context_decoder_summary_agg_df.to_csv(context_decoder_summary_agg_csv_path, index=False)
                    callback_outputs['context_decoder_laps_csv_path'] = context_decoder_laps_csv_path
                    callback_outputs['context_decoder_summary_agg_csv_path'] = context_decoder_summary_agg_csv_path
                    print(f'\tsaved context_decoder combined_laps_df CSV: "{context_decoder_laps_csv_path}"')
                    print(f'\tsaved context_decoder summary_agg_df CSV: "{context_decoder_summary_agg_csv_path}"')

        except Exception as e:
            exception_info = sys.exc_info()
            context_err = CapturedException(e, exception_info)
            callback_outputs['context_decoder_error'] = context_err
            print(f"WARN: context decoder evaluation failed independently of train/test position decoding for {curr_session_context}: {context_err}")

    across_session_results_extended_dict['compute_and_export_bapun_train_test_decoder_error_distance_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict



@function_attributes(short_name=None, tags=['bapun', 'train-test', 'decoder', 'figure', 'batch', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=['BapunPositionDecodingPerformance', 'build_and_write_to_file'], used_by=[], creation_date='2026-06-19 12:00', related_items=['compute_and_export_bapun_train_test_decoder_error_distance_completion_function'])
def figures_plot_bapun_train_test_decoder_error_distance_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, write_png: bool = True, write_vector_format: bool = False, force_recompute: bool = False,
        training_data_portion: float = 9.0/10.0, laps_decoding_time_bin_size: float = 0.250, maze_epoch_names: Optional[List[str]] = None, use_clusterless_decoders: Optional[bool] = None, y_col_name: str='abs_err_cm_median', debug_print: bool = False) -> dict:
    """Plots and exports Bapun train/test decoder median-abs-error scatter figure. Loads prior CSV export when available."""
    import pandas as pd
    from typing import Optional, List
    from pyphoplacecellanalysis.General.Mixins.ExportHelpers import FileOutputManager, FigureOutputLocation, ContextToPathMode, build_and_write_to_file
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import BapunPositionDecodingPerformance

    _MULTI_CONTEXT_DECODER_SUPPORTED_FORMATS = frozenset({'bapun', 'dandi_nwb', 'dandi_nwb_001754', 'dandi_nwb_001695'})
    session_format_name: Optional[str] = getattr(curr_session_context, 'format_name', None)
    if session_format_name not in _MULTI_CONTEXT_DECODER_SUPPORTED_FORMATS:
        print(f'WARN: figures_plot_bapun_train_test_decoder_error_distance_completion_function skipped for unsupported session format: {curr_session_context}')
        return across_session_results_extended_dict

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'figures_plot_bapun_train_test_decoder_error_distance_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    print(f'\tCURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')

    callback_outputs = {'figure_output_paths': [], 'use_clusterless_decoders': use_clusterless_decoders}
    prior_compute_outputs = across_session_results_extended_dict.get('compute_and_export_bapun_train_test_decoder_error_distance_completion_function', {})
    test_err_df_csv_path = prior_compute_outputs.get('test_err_df_csv_path', None)
    if test_err_df_csv_path is None:
        test_err_df_csv_path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_bapun_train_test_decoder_error.csv').resolve()

    if test_err_df_csv_path.exists() and not force_recompute:
        test_err_df = pd.read_csv(test_err_df_csv_path)
        print(f'\tloaded test_err_df from CSV: "{test_err_df_csv_path}"')
    elif force_recompute or not test_err_df_csv_path.exists():
        print(f'\tCSV not found or force_recompute=True, recomputing test_err_df...')
        _test_err_agg_df, test_err_df, _test_decode_results = BapunPositionDecodingPerformance.compute_bapun_train_test_decoder_error_distance(curr_active_pipeline=curr_active_pipeline, training_data_portion=training_data_portion, laps_decoding_time_bin_size=laps_decoding_time_bin_size, maze_epoch_names=maze_epoch_names, use_clusterless_decoders=use_clusterless_decoders, debug_print=debug_print)
    else:
        print(f'WARN: test_err_df CSV not found at "{test_err_df_csv_path}" and force_recompute=False; skipping figure export.')
        across_session_results_extended_dict['figures_plot_bapun_train_test_decoder_error_distance_completion_function'] = callback_outputs
        print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
        return across_session_results_extended_dict

    _allowed_y_cols = ['abs_err_cm_median', 'abs_err_cm_1D_median', 'abs_err_cm_2D_median']
    assert y_col_name in _allowed_y_cols, f"y_col_name: {y_col_name} is not in {_allowed_y_cols}"
    fig, ax = BapunPositionDecodingPerformance.perform_plot_test_decoder_performance_error_distance(curr_active_pipeline=curr_active_pipeline, test_err_df=test_err_df, y_col_name = y_col_name, title_string = 'Test Lap Decoded vs Measured Pos')
    custom_figure_output_path = self.collected_outputs_path
    custom_fig_man: FileOutputManager = FileOutputManager(figure_output_location=FigureOutputLocation.CUSTOM, context_to_path_mode=ContextToPathMode.GLOBAL_UNIQUE, override_output_parent_path=custom_figure_output_path)
    display_context = curr_active_pipeline.build_display_context_for_session(f'test_decoded_measured_{y_col_name}')
    figure_output_paths = build_and_write_to_file(fig, display_context, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
    callback_outputs['figure_output_paths'].extend(figure_output_paths)
    print(f'\tfigure_output_paths: {figure_output_paths}')

    if ('abs_err_cm_1D_median' in test_err_df.columns) and (y_col_name != 'abs_err_cm_1D_median'):
        fig_lin_pos, ax_lin_pos = BapunPositionDecodingPerformance.perform_plot_test_decoder_performance_error_distance(curr_active_pipeline=curr_active_pipeline, test_err_df=test_err_df, y_col_name='abs_err_cm_1D_median', title_string='Test Lap Decoded vs Measured lin_pos Median Abs Error')
        display_context_lin_pos = curr_active_pipeline.build_display_context_for_session('test_decoded_measured_abs_err_cm_1D_median')
        figure_output_paths_lin_pos = build_and_write_to_file(fig_lin_pos, display_context_lin_pos, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
        callback_outputs['figure_output_paths'].extend(figure_output_paths_lin_pos)
        print(f'\tlin_pos figure_output_paths: {figure_output_paths_lin_pos}')

    if ('abs_err_cm_2D_median' in test_err_df.columns) and (y_col_name != 'abs_err_cm_2D_median'):
        fig_2d, ax_2d = BapunPositionDecodingPerformance.perform_plot_test_decoder_performance_error_distance(curr_active_pipeline=curr_active_pipeline, test_err_df=test_err_df, y_col_name='abs_err_cm_2D_median', title_string='Test Lap Decoded vs Measured 2D Median Abs Error')
        display_context_2d = curr_active_pipeline.build_display_context_for_session('test_decoded_measured_abs_err_cm_2D_median')
        figure_output_paths_2d = build_and_write_to_file(fig_2d, display_context_2d, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
        callback_outputs['figure_output_paths'].extend(figure_output_paths_2d)
        print(f'\t2D figure_output_paths: {figure_output_paths_2d}')

    across_session_results_extended_dict['figures_plot_bapun_train_test_decoder_error_distance_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict



# ==================================================================================================================================================================================================================================================================================== #
# Clusterless and Alternative Decoders                                                                                                                                                                                                                                                 #
# ==================================================================================================================================================================================================================================================================================== #

# %%


# ==================================================================================================================== #
# Bapun Clusterless Decoder Pickle Export                                                                              #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['bapun', 'clusterless', 'decoder', 'pickle', 'batch'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-06-30 12:00', related_items=[])
def compute_and_pickle_clusterless_decoder_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
        pickle_clusterless_decoder: bool = True, debug_print: bool = False) -> dict:
    """Computes and exports Bapun pf2D_ClusterlessDecoder to a pickle file for redundancy."""
    import sys
    import pickle
    from pyphocorehelpers.exception_helpers import CapturedException
    from pyphoplacecellanalysis.Analysis.Decoder.rtc_clusterless_decoder import ClusterlessRTCPositionDecoder

    if getattr(curr_session_context, 'format_name', None) != 'bapun':
        if debug_print:
            print(f'WARN: compute_and_pickle_clusterless_decoder_completion_function skipped for non-bapun session: {curr_session_context}')
        return across_session_results_extended_dict

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_pickle_clusterless_decoder_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name

    callback_outputs = {'exported_clusterless_decoder_paths': []}

    try:
        if curr_active_pipeline.computation_results is not None:
            for filter_name, comp_result in curr_active_pipeline.computation_results.items():
                if comp_result.computed_data is not None and 'pf2D_ClusterlessDecoder' in comp_result.computed_data:
                    decoder: ClusterlessRTCPositionDecoder = comp_result.computed_data.get('pf2D_ClusterlessDecoder', None)
                    if decoder is not None:
                        # Ensure compute_all has been run
                        if getattr(decoder, 'rtc_results', None) is None:
                            decoder.compute_all()

                        if pickle_clusterless_decoder:
                            output_path = curr_active_pipeline.get_output_path().resolve().joinpath(f"{curr_session_name}_{filter_name}_pf2D_ClusterlessDecoder.pkl").resolve()
                            with open(output_path, 'wb') as f:
                                pickle.dump(decoder, f)

                            print(f'\texported clusterless decoder for {filter_name} to: {output_path}')
                            callback_outputs['exported_clusterless_decoder_paths'].append(output_path)
    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        print(f'ERROR: Exception during compute_and_pickle_clusterless_decoder_completion_function: {err}')
        if self.fail_on_exception:
            raise err.exc

    across_session_results_extended_dict['compute_and_pickle_clusterless_decoder_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict



# ==================================================================================================================== #
# Bapun Clusterless Plotting                                                                                           #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['bapun', 'train-test', 'decoder', 'figure', 'batch', 'clusterless', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=['BapunPositionDecodingPerformance', 'build_and_write_to_file'], used_by=[], creation_date='2026-06-30 12:00', related_items=['compute_and_export_bapun_train_test_decoder_error_distance_completion_function'])
def figures_plot_bapun_clusterless_train_test_decoder_error_distance_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, write_png: bool = True, write_vector_format: bool = False, force_recompute: bool = False,
        training_data_portion: float = 9.0/10.0, laps_decoding_time_bin_size: float = 0.250, maze_epoch_names: Optional[List[str]] = None, use_clusterless_decoders: Optional[bool] = True, y_col_name: str='abs_err_cm_median', debug_print: bool = False) -> dict:
    """Plots and exports Bapun clusterless train/test decoder median-abs-error scatter figure."""
    import pandas as pd
    from typing import Optional, List
    from pyphoplacecellanalysis.General.Mixins.ExportHelpers import FileOutputManager, FigureOutputLocation, ContextToPathMode, build_and_write_to_file
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import BapunPositionDecodingPerformance

    use_clusterless_decoders = True # force True

    if getattr(curr_session_context, 'format_name', None) != 'bapun':
        print(f'WARN: figures_plot_bapun_clusterless_train_test_decoder_error_distance_completion_function skipped for non-bapun session: {curr_session_context}')
        return across_session_results_extended_dict

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'figures_plot_bapun_clusterless_train_test_decoder_error_distance_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name

    callback_outputs = {'figure_output_paths': [], 'use_clusterless_decoders': use_clusterless_decoders}

    test_err_df_csv_path = self.collected_outputs_path.joinpath(f'{curr_session_name}_bapun_clusterless_train_test_decoder_error.csv').resolve()

    if test_err_df_csv_path.exists() and not force_recompute:
        test_err_df = pd.read_csv(test_err_df_csv_path)
        print(f'\tloaded test_err_df from CSV: "{test_err_df_csv_path}"')
    else:
        print(f'\tCSV not found or force_recompute=True, recomputing test_err_df...')
        _test_err_agg_df, test_err_df, _test_decode_results = BapunPositionDecodingPerformance.compute_bapun_train_test_decoder_error_distance(curr_active_pipeline=curr_active_pipeline, training_data_portion=training_data_portion, laps_decoding_time_bin_size=laps_decoding_time_bin_size, maze_epoch_names=maze_epoch_names, use_clusterless_decoders=use_clusterless_decoders, debug_print=debug_print)

    _allowed_y_cols = ['abs_err_cm_median', 'abs_err_cm_1D_median', 'abs_err_cm_2D_median']
    assert y_col_name in _allowed_y_cols, f"y_col_name: {y_col_name} is not in {_allowed_y_cols}"
    fig, ax = BapunPositionDecodingPerformance.perform_plot_test_decoder_performance_error_distance(curr_active_pipeline=curr_active_pipeline, test_err_df=test_err_df, y_col_name = y_col_name, title_string = 'Test Lap Decoded vs Measured Pos (Clusterless)')
    custom_figure_output_path = self.collected_outputs_path
    custom_fig_man: FileOutputManager = FileOutputManager(figure_output_location=FigureOutputLocation.CUSTOM, context_to_path_mode=ContextToPathMode.GLOBAL_UNIQUE, override_output_parent_path=custom_figure_output_path)
    display_context = curr_active_pipeline.build_display_context_for_session(f'test_decoded_measured_{y_col_name}_clusterless')
    figure_output_paths = build_and_write_to_file(fig, display_context, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
    callback_outputs['figure_output_paths'].extend(figure_output_paths)
    print(f'\tfigure_output_paths: {figure_output_paths}')

    if ('abs_err_cm_1D_median' in test_err_df.columns) and (y_col_name != 'abs_err_cm_1D_median'):
        fig_lin_pos, ax_lin_pos = BapunPositionDecodingPerformance.perform_plot_test_decoder_performance_error_distance(curr_active_pipeline=curr_active_pipeline, test_err_df=test_err_df, y_col_name='abs_err_cm_1D_median', title_string='Test Lap Decoded vs Measured lin_pos Median Abs Error (Clusterless)')
        display_context_lin_pos = curr_active_pipeline.build_display_context_for_session('test_decoded_measured_abs_err_cm_1D_median_clusterless')
        figure_output_paths_lin_pos = build_and_write_to_file(fig_lin_pos, display_context_lin_pos, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
        callback_outputs['figure_output_paths'].extend(figure_output_paths_lin_pos)
        print(f'\tlin_pos figure_output_paths: {figure_output_paths_lin_pos}')

    if ('abs_err_cm_2D_median' in test_err_df.columns) and (y_col_name != 'abs_err_cm_2D_median'):
        fig_2d, ax_2d = BapunPositionDecodingPerformance.perform_plot_test_decoder_performance_error_distance(curr_active_pipeline=curr_active_pipeline, test_err_df=test_err_df, y_col_name='abs_err_cm_2D_median', title_string='Test Lap Decoded vs Measured 2D Median Abs Error (Clusterless)')
        display_context_2d = curr_active_pipeline.build_display_context_for_session('test_decoded_measured_abs_err_cm_2D_median_clusterless')
        figure_output_paths_2d = build_and_write_to_file(fig_2d, display_context_2d, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
        callback_outputs['figure_output_paths'].extend(figure_output_paths_2d)
        print(f'\t2D figure_output_paths: {figure_output_paths_2d}')

    across_session_results_extended_dict['figures_plot_bapun_clusterless_train_test_decoder_error_distance_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict



# ==================================================================================================================== #
# Bapun Spyglass Clusterless Decoder Pickle Export                                                                     #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['bapun', 'clusterless', 'decoder', 'pickle', 'batch', 'spyglass'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-07-07 15:00', related_items=[])
def compute_and_pickle_spyglass_clusterless_decoder_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
        pickle_spyglass_clusterless_decoder: bool = True, debug_print: bool = False, force_recompute: bool = True) -> dict:
    """Computes and exports Bapun pf2D_SpyglassClusterlessDecoder to a pickle file for redundancy."""
    import sys
    import pickle
    from typing import Optional
    from pyphocorehelpers.exception_helpers import CapturedException
    from pyphoplacecellanalysis.Analysis.Decoder.spyglass_clusterless_decoder import SpyglassClusterlessDecoder
    from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult, SingleEpochDecodedResult
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrainTestSplitResult, TrainTestLapsSplitting, CustomDecodeEpochsResult, decoder_name, epoch_split_key, get_proper_global_spikes_df, DirectionalPseudo2DDecodersResult
    from pyphoplacecellanalysis.Analysis.Decoder.context_dependent import GenericDecoderDictDecodedEpochsDictResult #, KnownNamedDecoderTrainedComputeEpochsType, KnownNamedDecodingEpochsType, MaskedTimeBinFillType, DataTimeGrain, GenericResultTupleIndexType
    from pyphocorehelpers.assertion_helpers import Assert
    from pyphoplacecellanalysis.General.Batch.NonInteractiveProcessing import batch_evaluate_required_computations, batch_extended_computations
    from pyphoplacecellanalysis.Analysis.Decoder.spyglass_clusterless_adapters import SpyglassClusterlessDecodingParameters
    
    _SPYGLASS_CLUSTERLESS_SUPPORTED_FORMATS = frozenset({'bapun', 'dandi_nwb', 'dandi_nwb_001754', 'dandi_nwb_001695'})
    session_format_name: Optional[str] = getattr(curr_session_context, 'format_name', None)
    if session_format_name not in _SPYGLASS_CLUSTERLESS_SUPPORTED_FORMATS:
        if debug_print:
            print(f'WARN: compute_and_pickle_spyglass_clusterless_decoder_completion_function skipped for unsupported session format: {curr_session_context}')
        return across_session_results_extended_dict

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_pickle_spyglass_clusterless_decoder_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name

    callback_outputs = {'exported_spyglass_clusterless_decoder_paths': []}

    try:
        if curr_active_pipeline.computation_results is not None:
            for filter_name, comp_result in curr_active_pipeline.computation_results.items():
                if comp_result.computed_data is not None and 'pf2D_SpyglassClusterlessDecoder' in comp_result.computed_data:
                    decoder: SpyglassClusterlessDecoder = comp_result.computed_data.get('pf2D_SpyglassClusterlessDecoder', None)
                    if decoder is not None:
                        if getattr(decoder, 'nld_results', None) is None:
                            decoder.compute_all()

                        if pickle_spyglass_clusterless_decoder:
                            output_path = curr_active_pipeline.get_output_path().resolve().joinpath(f"{curr_session_name}_{filter_name}_pf2D_SpyglassClusterlessDecoder.pkl").resolve()
                            with open(output_path, 'wb') as f:
                                pickle.dump(decoder, f)

                            print(f'\texported spyglass clusterless decoder for {filter_name} to: {output_path}')
                            callback_outputs['exported_spyglass_clusterless_decoder_paths'].append(output_path)
                else:
                    ## Attempt to recompute the missing pf2D_SpyglassClusterlessDecoder result by calling 'position_decoding_spyglass_clusterless'
                    try:
                        curr_active_pipeline.reload_default_computation_functions()

                        ## Next wave of computations
                        extended_computations_include_includelist = ['position_decoding_spyglass_clusterless',] # do only specified

                        spyglass_computation_params: SpyglassClusterlessDecodingParameters = SpyglassClusterlessDecodingParameters()
                        computation_kwargs_dict = {'position_decoding_spyglass_clusterless': dict(spyglass_params=spyglass_computation_params, should_defer_compute_all_decoded_times=True), }

                        # force_recompute_override_computations_includelist = deepcopy(extended_computations_include_includelist)
                        force_recompute_override_computations_includelist = []
                        needs_computation_output_dict, valid_computed_results_output_list, remaining_include_function_names = batch_evaluate_required_computations(curr_active_pipeline, include_includelist=extended_computations_include_includelist,  included_computation_filter_names = [filter_name], ## only pass this epoch
                                                                                                                                                                    include_global_functions=True, fail_on_exception=False, progress_print=True,
                                                                                                                                                                    force_recompute=force_recompute, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, debug_print=False)

                        if debug_print:
                            print(f'\tPost-load global computations: needs_computation_output_dict: {[k for k,v in needs_computation_output_dict.items() if (v is not None)]}')

                        # Post-hoc verification that the computations worked and that the validators reflect that. The list should be empty now.
                        newly_computed_values = batch_extended_computations(curr_active_pipeline, include_includelist=extended_computations_include_includelist, include_global_functions=True, fail_on_exception=False, progress_print=True,
                                                                            force_recompute=force_recompute, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, 
                                                                            computation_kwargs_dict=computation_kwargs_dict,
                                                                            debug_print=False)

                        needs_computation_output_dict, valid_computed_results_output_list, remaining_include_function_names = batch_evaluate_required_computations(curr_active_pipeline, include_includelist=extended_computations_include_includelist, included_computation_filter_names = [filter_name], ## only pass this epoch
                                                                                                                                                                    include_global_functions=True, fail_on_exception=False, progress_print=True,
                                                                                                                                                                    force_recompute=force_recompute, force_recompute_override_computations_includelist=force_recompute_override_computations_includelist, debug_print=False)
                        if debug_print:
                            print(f'\tPost-load global computations: needs_computation_output_dict: {[k for k,v in needs_computation_output_dict.items() if (v is not None)]}')
                        print(f'\t...recomputation done.')
                        decoder: SpyglassClusterlessDecoder = comp_result.computed_data.get('pf2D_SpyglassClusterlessDecoder', None)
                        assert decoder is not None, f"decoder is still None ever after attempted recomputation!!"        
                        if decoder is not None:
                            if getattr(decoder, 'nld_results', None) is None:
                                decoder.compute_all()

                            if pickle_spyglass_clusterless_decoder:
                                output_path = curr_active_pipeline.get_output_path().resolve().joinpath(f"{curr_session_name}_{filter_name}_pf2D_SpyglassClusterlessDecoder.pkl").resolve()
                                with open(output_path, 'wb') as f:
                                    pickle.dump(decoder, f)

                                print(f'\texported spyglass clusterless decoder for {filter_name} to: {output_path}')
                                callback_outputs['exported_spyglass_clusterless_decoder_paths'].append(output_path)
                        else:
                            print(f"WARN: pf2D_SpyglassClusterlessDecoder recompute unsuccessful for filter: {filter_name} on {curr_session_name}")

                    except Exception as recompute_e:
                        print(f"ERROR: Exception during recomputation of pf2D_SpyglassClusterlessDecoder for filter: {filter_name}: {recompute_e}")
            ## END for filter_name, comp_result in curr_active_pipeline.computation_results.items()....

    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        print(f'ERROR: Exception during compute_and_pickle_spyglass_clusterless_decoder_completion_function: {err}')
        if self.fail_on_exception:
            raise err.exc

    across_session_results_extended_dict['compute_and_pickle_spyglass_clusterless_decoder_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict



# ==================================================================================================================== #
# Bapun Spyglass Clusterless Plotting                                                                                  #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['bapun', 'train-test', 'decoder', 'figure', 'batch', 'clusterless', 'spyglass', 'shuffles-indep', 'pure'], input_requires=[], output_provides=[], uses=['BapunPositionDecodingPerformance', 'build_and_write_to_file'], used_by=[], creation_date='2026-07-07 15:00', related_items=['compute_and_pickle_spyglass_clusterless_decoder_completion_function'])
def figures_plot_bapun_spyglass_clusterless_train_test_decoder_error_distance_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, write_png: bool = True, write_vector_format: bool = False, force_recompute: bool = False,
        training_data_portion: float = 9.0/10.0, laps_decoding_time_bin_size: float = 0.250, maze_epoch_names: Optional[List[str]] = None, use_spyglass_clusterless_decoders: Optional[bool] = True, y_col_name: str='abs_err_cm_median', debug_print: bool = False) -> dict:
    """Plots and exports Bapun Spyglass clusterless train/test decoder median-abs-error scatter figure."""
    import pandas as pd
    from typing import Optional, List
    from pyphoplacecellanalysis.General.Mixins.ExportHelpers import FileOutputManager, FigureOutputLocation, ContextToPathMode, build_and_write_to_file
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import BapunPositionDecodingPerformance

    use_spyglass_clusterless_decoders = True

    _SPYGLASS_CLUSTERLESS_SUPPORTED_FORMATS = frozenset({'bapun', 'dandi_nwb', 'dandi_nwb_001754', 'dandi_nwb_001695'})
    session_format_name: Optional[str] = getattr(curr_session_context, 'format_name', None)
    if session_format_name not in _SPYGLASS_CLUSTERLESS_SUPPORTED_FORMATS:
        print(f'WARN: figures_plot_bapun_spyglass_clusterless_train_test_decoder_error_distance_completion_function skipped for unsupported session format: {curr_session_context}')
        return across_session_results_extended_dict

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'figures_plot_bapun_spyglass_clusterless_train_test_decoder_error_distance_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name

    callback_outputs = {'figure_output_paths': [], 'use_spyglass_clusterless_decoders': use_spyglass_clusterless_decoders}

    test_err_df_csv_path = self.collected_outputs_path.joinpath(f'{curr_session_name}_bapun_spyglass_clusterless_train_test_decoder_error.csv').resolve()

    if test_err_df_csv_path.exists() and not force_recompute:
        test_err_df = pd.read_csv(test_err_df_csv_path)
        print(f'\tloaded test_err_df from CSV: "{test_err_df_csv_path}"')
    else:
        print(f'\tCSV not found or force_recompute=True, recomputing test_err_df...')
        _test_err_agg_df, test_err_df, _test_decode_results = BapunPositionDecodingPerformance.compute_bapun_train_test_decoder_error_distance(curr_active_pipeline=curr_active_pipeline, training_data_portion=training_data_portion, laps_decoding_time_bin_size=laps_decoding_time_bin_size, maze_epoch_names=maze_epoch_names, use_spyglass_clusterless_decoders=use_spyglass_clusterless_decoders, debug_print=debug_print)

    _allowed_y_cols = ['abs_err_cm_median', 'abs_err_cm_1D_median', 'abs_err_cm_2D_median']
    assert y_col_name in _allowed_y_cols, f"y_col_name: {y_col_name} is not in {_allowed_y_cols}"
    fig, ax = BapunPositionDecodingPerformance.perform_plot_test_decoder_performance_error_distance(curr_active_pipeline=curr_active_pipeline, test_err_df=test_err_df, y_col_name = y_col_name, title_string = 'Test Lap Decoded vs Measured Pos (Spyglass Clusterless)')
    custom_figure_output_path = self.collected_outputs_path
    custom_fig_man: FileOutputManager = FileOutputManager(figure_output_location=FigureOutputLocation.CUSTOM, context_to_path_mode=ContextToPathMode.GLOBAL_UNIQUE, override_output_parent_path=custom_figure_output_path)
    display_context = curr_active_pipeline.build_display_context_for_session(f'test_decoded_measured_{y_col_name}_spyglass_clusterless')
    figure_output_paths = build_and_write_to_file(fig, display_context, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
    callback_outputs['figure_output_paths'].extend(figure_output_paths)
    print(f'\tfigure_output_paths: {figure_output_paths}')

    if ('abs_err_cm_1D_median' in test_err_df.columns) and (y_col_name != 'abs_err_cm_1D_median'):
        fig_lin_pos, ax_lin_pos = BapunPositionDecodingPerformance.perform_plot_test_decoder_performance_error_distance(curr_active_pipeline=curr_active_pipeline, test_err_df=test_err_df, y_col_name='abs_err_cm_1D_median', title_string='Test Lap Decoded vs Measured lin_pos Median Abs Error (Spyglass Clusterless)')
        display_context_lin_pos = curr_active_pipeline.build_display_context_for_session('test_decoded_measured_abs_err_cm_1D_median_spyglass_clusterless')
        figure_output_paths_lin_pos = build_and_write_to_file(fig_lin_pos, display_context_lin_pos, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
        callback_outputs['figure_output_paths'].extend(figure_output_paths_lin_pos)
        print(f'\tlin_pos figure_output_paths: {figure_output_paths_lin_pos}')

    if ('abs_err_cm_2D_median' in test_err_df.columns) and (y_col_name != 'abs_err_cm_2D_median'):
        fig_2d, ax_2d = BapunPositionDecodingPerformance.perform_plot_test_decoder_performance_error_distance(curr_active_pipeline=curr_active_pipeline, test_err_df=test_err_df, y_col_name='abs_err_cm_2D_median', title_string='Test Lap Decoded vs Measured 2D Median Abs Error (Spyglass Clusterless)')
        display_context_2d = curr_active_pipeline.build_display_context_for_session('test_decoded_measured_abs_err_cm_2D_median_spyglass_clusterless')
        figure_output_paths_2d = build_and_write_to_file(fig_2d, display_context_2d, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
        callback_outputs['figure_output_paths'].extend(figure_output_paths_2d)
        print(f'\t2D figure_output_paths: {figure_output_paths_2d}')

    across_session_results_extended_dict['figures_plot_bapun_spyglass_clusterless_train_test_decoder_error_distance_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict


# ==================================================================================================================== #
# NWB W-maze Manual Pipeline Recomputations                                                                            #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['dandi_nwb', 'wmaze', 'nwb', 'recompute', 'directional-decoders', 'non-kdiba', 'pbe', 'replay', '2D-decode', 'export'], input_requires=[], output_provides=[], uses=['final_process_bapun_all_comps', 'directional_decoders_decode_continuous', 'ensure_nwb_wmaze_pbe_and_replay_epochs', 'DecodeSpecificEpochsResultWithDecodingInfo', 'PosteriorExporting'], used_by=[], creation_date='2026-06-30 12:00', related_items=['compute_and_export_bapun_train_test_decoder_error_distance_completion_function', 'figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function'])
def recompute_nwb_wmaze_pipeline_computations_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
        active_data_mode_name: Optional[str] = None, posthoc_save: bool = False, final_process_time_bin_size: float = 0.500, overwrite_extant: bool = True, directional_decode_time_bin_size: float = 0.250, should_disable_cache: bool = False, fail_on_exception: bool = True, debug_print: bool = False, pbe_replay_decoding_time_bin_size: float = 0.060, overwrite_pbe_replay_epochs: bool = False, export_pbe_replay_decoding: bool = True, export_pkl: bool = True, export_hdf: bool = True) -> dict:
    """Runs NWB W-maze manual recomputations: final_process, continuous directional decode, PBE/replay 2D decode+export, and failed-computation retry.

    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import recompute_nwb_wmaze_pipeline_computations_completion_function

    callback_outputs = across_session_results_extended_dict['recompute_nwb_wmaze_pipeline_computations_completion_function']
    failed_computations_summary = callback_outputs['failed_computations_summary']
    n_failed_computation_contexts = callback_outputs['n_failed_computation_contexts']
    pbe_pkl_path = callback_outputs['pbe_pkl_path']
    replay_hdf_path = callback_outputs['replay_hdf_path']


    Example Full Run from Notebook:
        from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import recompute_nwb_wmaze_pipeline_computations_completion_function, SimpleBatchComputationDummy

        a_dummy = SimpleBatchComputationDummy(BATCH_DATE_TO_USE, collected_outputs_path, True)

        _across_session_results_extended_dict = {}
        _across_session_results_extended_dict = _across_session_results_extended_dict | recompute_nwb_wmaze_pipeline_computations_completion_function(a_dummy, None,
                                                        curr_session_context=curr_active_pipeline.get_session_context(), curr_session_basedir=curr_active_pipeline.sess.basepath.resolve(), curr_active_pipeline=curr_active_pipeline,
                                                        across_session_results_extended_dict=_across_session_results_extended_dict,
                                                        # time_bin_size = 0.500,
                                                        )

        callback_outputs = _across_session_results_extended_dict['recompute_nwb_wmaze_pipeline_computations_completion_function']
        failed_computations_summary = callback_outputs['failed_computations_summary']
        n_failed_computation_contexts = callback_outputs['n_failed_computation_contexts']



    """
    import sys
    from pathlib import Path
    from typing import Dict, Optional
    from neuropy.core.epoch import ensure_dataframe, ensure_Epoch
    from neuropy.utils.result_context import DisplaySpecifyingIdentifyingContext
    from pyphocorehelpers.exception_helpers import CapturedException
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import final_process_bapun_all_comps, ensure_nwb_wmaze_pbe_and_replay_epochs, build_contextual_pf2D_decoder, _resolve_maze_epoch_names_for_multi_context_eval, DecodeSpecificEpochsResultWithDecodingInfo
    from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting

    session_format_name: Optional[str] = getattr(curr_session_context, 'format_name', None)
    if session_format_name != 'dandi_nwb':
        print(f'WARN: recompute_nwb_wmaze_pipeline_computations_completion_function skipped for unsupported session format: {curr_session_context}')
        return across_session_results_extended_dict

    resolved_active_data_mode_name: str = active_data_mode_name or session_format_name or 'dandi_nwb'

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'recompute_nwb_wmaze_pipeline_computations_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    callback_outputs: dict[str, Any] = {'active_data_mode_name': resolved_active_data_mode_name, 'posthoc_save': posthoc_save, 'final_process_time_bin_size': final_process_time_bin_size, 'directional_decode_time_bin_size': directional_decode_time_bin_size, 'pbe_replay_decoding_time_bin_size': pbe_replay_decoding_time_bin_size, 'overwrite_extant': overwrite_extant, 'overwrite_pbe_replay_epochs': overwrite_pbe_replay_epochs, 'export_pbe_replay_decoding': export_pbe_replay_decoding, 'failed_computations_summary': None, 'n_failed_computation_contexts': None, 'recompute_error': None, 'pbe_replay_epochs_summary': None, 'pbe_pkl_path': None, 'replay_pkl_path': None, 'pbe_hdf_path': None, 'replay_hdf_path': None, 'pbe_replay_decode_error': None, 'resolved_maze_epoch_names': None}

    try:
        curr_active_pipeline = final_process_bapun_all_comps(curr_active_pipeline=curr_active_pipeline, active_data_mode_name=resolved_active_data_mode_name, posthoc_save=posthoc_save, time_bin_size=final_process_time_bin_size, overwrite_extant=overwrite_extant, fail_on_exception=fail_on_exception)
        curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['directional_decoders_decode_continuous'], computation_kwargs_list=[{'time_bin_size': directional_decode_time_bin_size, 'should_disable_cache': should_disable_cache}], enabled_filter_names=None, fail_on_exception=fail_on_exception, debug_print=debug_print)

        try:
            pbe_replay_epochs_summary: dict = ensure_nwb_wmaze_pbe_and_replay_epochs(curr_active_pipeline=curr_active_pipeline, overwrite_extant=overwrite_pbe_replay_epochs)
            callback_outputs['pbe_replay_epochs_summary'] = deepcopy(pbe_replay_epochs_summary)

            if export_pbe_replay_decoding:
                resolved_maze_epoch_names: list = _resolve_maze_epoch_names_for_multi_context_eval(curr_active_pipeline=curr_active_pipeline, maze_epoch_names=None, debug_print=debug_print)
                callback_outputs['resolved_maze_epoch_names'] = list(resolved_maze_epoch_names)
                _pf2D_Decoder_dict, _contextual_pf2D, contextual_pf2D_Decoder = build_contextual_pf2D_decoder(curr_active_pipeline, epochs_to_create_global_from_names=resolved_maze_epoch_names)
                global_spikes_df = deepcopy(curr_active_pipeline.sess.spikes_df)
                pbes = deepcopy(curr_active_pipeline.sess.pbe)
                replays = deepcopy(curr_active_pipeline.sess.replay)

                pbe_full_result: DecodeSpecificEpochsResultWithDecodingInfo = DecodeSpecificEpochsResultWithDecodingInfo.init_by_decoding(decoding_context=IdentifyingContext(epoch_name='pbe'), decoder=contextual_pf2D_Decoder, spikes_df=global_spikes_df, filter_epochs=ensure_Epoch(pbes), decoding_time_bin_size=pbe_replay_decoding_time_bin_size, debug_print=debug_print)
                replay_full_result: DecodeSpecificEpochsResultWithDecodingInfo = DecodeSpecificEpochsResultWithDecodingInfo.init_by_decoding(decoding_context=IdentifyingContext(epoch_name='replay'), decoder=contextual_pf2D_Decoder, spikes_df=global_spikes_df, filter_epochs=ensure_Epoch(replays), decoding_time_bin_size=pbe_replay_decoding_time_bin_size, debug_print=debug_print)

                assert self.collected_outputs_path.exists()
                curr_session_name: str = curr_active_pipeline.session_name
                CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"

                if export_pkl:
                    pbe_pkl_path: Path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_pbe_2d_decoded_result.pkl').resolve()
                    replay_pkl_path: Path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_replay_2d_decoded_result.pkl').resolve()
                    pbe_full_result.save(pkl_output_path=pbe_pkl_path)
                    replay_full_result.save(pkl_output_path=replay_pkl_path)
                    callback_outputs['pbe_pkl_path'] = pbe_pkl_path
                    callback_outputs['replay_pkl_path'] = replay_pkl_path
                    print(f'\tsaved pbe_full_result PKL: "{pbe_pkl_path}"')
                    print(f'\tsaved replay_full_result PKL: "{replay_pkl_path}"')

                if export_hdf:
                    _complete_session_context, (session_context, _additional_session_context) = curr_active_pipeline.get_complete_session_context()
                    _, _, custom_suffix = curr_active_pipeline.get_custom_pipeline_filenames_from_parameters()
                    custom_params_hdf_key: str = custom_suffix.strip('_')
                    _parent_save_context: DisplaySpecifyingIdentifyingContext = deepcopy(session_context).overwriting_context(custom_suffix=custom_params_hdf_key, display_fn_name='save_decoded_posteriors_to_HDF5')
                    _parent_save_context.display_dict = {'custom_suffix': lambda k, v: f"{v}", 'display_fn_name': lambda k, v: f"{v}"}

                    pbe_hdf_path: Path = PosteriorExporting.build_custom_export_to_h5_path(curr_active_pipeline, output_date_str=self.BATCH_DATE_TO_USE, data_identifier_str='(pbe_decoded_posteriors)', a_tbin_size=pbe_replay_decoding_time_bin_size, parent_output_path=self.collected_outputs_path.resolve())
                    _pbe_out_contexts, _pbe_hdf_out_paths = PosteriorExporting.perform_save_all_decoded_posteriors_to_HDF5(decoder_laps_filter_epochs_decoder_result_dict={'contextual_pf2D': pbe_full_result.decoder_result}, decoder_ripple_filter_epochs_decoder_result_dict=None, _save_context=_parent_save_context.get_raw_identifying_context(), save_path=pbe_hdf_path, should_overwrite_extant_file=True)
                    callback_outputs['pbe_hdf_path'] = pbe_hdf_path
                    print(f'\tsaved pbe decoded posteriors HDF: "{pbe_hdf_path}"')

                    replay_hdf_path: Path = PosteriorExporting.build_custom_export_to_h5_path(curr_active_pipeline, output_date_str=self.BATCH_DATE_TO_USE, data_identifier_str='(replay_decoded_posteriors)', a_tbin_size=pbe_replay_decoding_time_bin_size, parent_output_path=self.collected_outputs_path.resolve())
                    _replay_out_contexts, _replay_hdf_out_paths = PosteriorExporting.perform_save_all_decoded_posteriors_to_HDF5(decoder_laps_filter_epochs_decoder_result_dict=None, decoder_ripple_filter_epochs_decoder_result_dict={'contextual_pf2D': replay_full_result.decoder_result}, _save_context=_parent_save_context.get_raw_identifying_context(), save_path=replay_hdf_path, should_overwrite_extant_file=True)
                    callback_outputs['replay_hdf_path'] = replay_hdf_path
                    print(f'\tsaved replay decoded posteriors HDF: "{replay_hdf_path}"')

        except Exception as e:
            exception_info = sys.exc_info()
            pbe_replay_err = CapturedException(e, exception_info)
            callback_outputs['pbe_replay_decode_error'] = pbe_replay_err
            print(f"WARN: recompute_nwb_wmaze_pipeline_computations_completion_function PBE/replay 2D decode/export failed: {pbe_replay_err}")
            if fail_on_exception:
                raise pbe_replay_err.exc

        curr_active_pipeline.rerun_failed_computations(fail_on_exception=fail_on_exception)
        failed_computations = curr_active_pipeline.get_failed_computations()
        failed_computations_summary: Dict[str, Dict[str, str]] = {str(filter_context_name): {str(computation_name): str(captured_exc) for computation_name, captured_exc in computation_exceptions_dict.items()} for filter_context_name, computation_exceptions_dict in failed_computations.items()}
        callback_outputs['failed_computations_summary'] = failed_computations_summary
        callback_outputs['n_failed_computation_contexts'] = len(failed_computations_summary)
        if len(failed_computations_summary) > 0:
            print(f'WARN: recompute_nwb_wmaze_pipeline_computations_completion_function: {len(failed_computations_summary)} filter context(s) still have failed computations: {failed_computations_summary}')

    except Exception as e:
        exception_info = sys.exc_info()
        err = CapturedException(e, exception_info)
        callback_outputs['recompute_error'] = err
        print(f"ERROR: recompute_nwb_wmaze_pipeline_computations_completion_function encountered exception {err}")
        if self.fail_on_exception:
            raise err.exc

    across_session_results_extended_dict['recompute_nwb_wmaze_pipeline_computations_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['dandi_nwb', 'wmaze', 'nwb', 'figure', 'batch', 'pbe', 'replay', 'posterior-images', '2D-decode', 'gif', 'spatial-animation', 'quality-filter'], input_requires=[], output_provides=[], uses=['DecodeSpecificEpochsResultWithDecodingInfo', 'ensure_nwb_wmaze_pbe_and_replay_epochs', 'build_contextual_pf2D_decoder', 'HeatmapExportConfig', 'save_array_as_image', 'AnimatedLoopingPosteriorGraphicsGridViewer', 'AnimationExportMode', 'PositionLikePosteriorScoring'], used_by=[], creation_date='2026-07-08 14:30', related_items=['recompute_nwb_wmaze_pipeline_computations_completion_function', 'figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'])
def figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, 
    export_pbe_posterior_images: bool = True, export_replay_posterior_images: bool = False, export_pbe_spatial_gifs: bool = False, export_replay_spatial_gifs: bool = True, posterior_images_desired_height: int = 1200, spatial_gif_context_reduction: str = 'sum_contexts', spatial_gif_max_epochs: Optional[int] = None,
    spatial_gif_n_columns: int = 10, spatial_gif_viewer_width: int = 1000, spatial_gif_viewer_height: int = 1098, spatial_gif_frame_duration_ms: int = 50, spatial_gif_render_passes: int = 5, spatial_gif_normalize_global: bool = True, spatial_gif_export_single_grid: bool = False, spatial_gif_export_per_epoch: bool = True, drop_below_value: float = 1e-7,
    force_redecode: bool = False, pbe_replay_decoding_time_bin_size: float = 0.060, overwrite_pbe_replay_epochs: bool = False, debug_print: bool = False,
    enable_epoch_quality_filtering: bool = True, force_recompute_epoch_quality: bool = False, replay_min_duration_sec: Optional[float] = None,
    position_like_score_cutoff: float = 0.42, num_min_position_like_t_bins: int = 3, enable_locality_filter: bool = True, max_median_focality: float = 0.15, min_median_peakiness: float = 0.5, min_unimodal_fraction: float = 0.7,
    enable_sequentiality_filter: bool = False, min_mean_seq_mask_overlap: float = 0.15, min_total_path_cm: float = 5.0, max_direction_change_deg: float = 120.0) -> dict:
    """Export W-Maze contextual 2D PBE/replay posterior images and optional spatial animated GIFs.

    PNG exports: per-epoch context x time marginal heatmaps (greyscale_shared_norm + viridis_shared_norm).
    GIF exports: per-epoch spatial (nx, ny) animations via AnimatedLoopingPosteriorGraphicsGridViewer (4D contextual posteriors are reduced over context first).

    Loads decoded results from prior `recompute_nwb_wmaze_pipeline_computations_completion_function` PKLs when available; otherwise decodes on demand.
    When `enable_epoch_quality_filtering` is True, computes PLI/locality/(optional)sequentiality metrics (cached as sidecars) and exports only passing epochs — original decode PKLs are never mutated.

    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function

    callback_outputs = across_session_results_extended_dict['figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function']
    pbe_posterior_images_parent_folder = callback_outputs['pbe_posterior_images_parent_folder']
    pbe_spatial_gifs_export_summary = callback_outputs['pbe_spatial_gifs_export_summary']
    """
    import os
    import pickle
    import sys
    from pathlib import Path
    from typing import Optional
    from neuropy.core.epoch import ensure_dataframe, ensure_Epoch
    from pyphocorehelpers.exception_helpers import CapturedException
    from pyphocorehelpers.plotting.media_output_helpers import save_array_as_image, ImagePostRenderFunctionSets
    from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult
    from pyphoplacecellanalysis.Pho2D.data_exporting import HeatmapExportConfig, HeatmapExportKind
    from pyphoplacecellanalysis.Pho2D.PyQtPlots.posterior2D_animated_grid import AnimatedLoopingPosteriorGraphicsGridViewer, AnimationExportMode
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import ensure_nwb_wmaze_pbe_and_replay_epochs, build_contextual_pf2D_decoder, _resolve_maze_epoch_names_for_multi_context_eval, DecodeSpecificEpochsResultWithDecodingInfo, PositionLikePosteriorScoring
    import pyphoplacecellanalysis.External.pyqtgraph as pg
    from pyqtgraph.Qt import QtWidgets

    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    os.environ.setdefault('QT_OPENGL', 'software')

    if replay_min_duration_sec is None:
        replay_min_duration_sec = 4.0 * float(pbe_replay_decoding_time_bin_size)

    def _subfn_apply_drop_below_mask(arr: np.ndarray, active_drop_below_value: Optional[float]) -> np.ndarray:
        if (active_drop_below_value is None) or (active_drop_below_value <= 0):
            return arr
        masked_arr: np.ndarray = np.array(arr, copy=True, dtype=float)
        masked_arr[np.where(masked_arr < active_drop_below_value)] = np.nan
        return masked_arr


    def _subfn_build_contextual_pf2D_posterior_image_data(p_x_given_n: np.ndarray, active_drop_below_value: Optional[float] = None) -> np.ndarray:
        """Marginalize contextual 2D posteriors to (n_contexts, n_time_bins) for heatmap export."""
        p_x: np.ndarray = np.asarray(p_x_given_n, dtype=float)
        if p_x.ndim == 4:
            img_data: np.ndarray = np.nansum(p_x, axis=(0, 1))
        elif p_x.ndim == 3:
            img_data = np.nansum(p_x, axis=(0, 1), keepdims=True)
        elif p_x.ndim == 2:
            img_data = p_x
        else:
            raise ValueError(f'_subfn_build_contextual_pf2D_posterior_image_data expected 2-4D p_x_given_n, got shape {p_x.shape}')
        denom: np.ndarray = np.nansum(img_data, axis=0, keepdims=True)
        img_data = np.divide(img_data, denom, out=np.zeros_like(img_data), where=denom > 0)
        return _subfn_apply_drop_below_mask(img_data, active_drop_below_value)


    def _subfn_export_wmaze_contextual_pf2D_posterior_images(decoded_epochs_result, parent_output_folder: Path, epochs_name: str = 'pbe', decoder_name: str = 'contextual_pf2D', desired_height: int = 1200, custom_export_formats: Optional[Dict] = None, active_drop_below_value: Optional[float] = None) -> dict:
        """Export per-epoch contextual 2D posterior heatmap images (context x time marginals; mirrors generalized decode export formats)."""
        parent_output_folder.mkdir(parents=True, exist_ok=True)
        posterior_out_folder: Path = parent_output_folder.joinpath(epochs_name, decoder_name).resolve()
        posterior_out_folder.mkdir(parents=True, exist_ok=True)
        if custom_export_formats is None:
            custom_export_formats = {'greyscale_shared_norm': HeatmapExportConfig.init_greyscale(vmin=0.0, vmax=1.0, desired_height=desired_height, post_render_image_functions_builder_fn=ImagePostRenderFunctionSets._build_no_op_image_export_functions_dict), 'viridis_shared_norm': HeatmapExportConfig(colormap='viridis', export_kind=HeatmapExportKind.COLORMAPPED, vmin=0.0, vmax=1.0, desired_height=desired_height, post_render_image_functions_builder_fn=ImagePostRenderFunctionSets._build_no_op_image_export_functions_dict)}

        out_custom_formats_dict: dict = {f'{epochs_name}.{decoder_name}': {}}
        flat_save_out_paths: list = []
        num_filter_epochs: int = decoded_epochs_result.num_filter_epochs
        num_required_zero_padding: int = len(str(num_filter_epochs))

        for export_format_name, export_format_config in custom_export_formats.items():
            export_format_folder: Path = posterior_out_folder.joinpath(export_format_name).resolve()
            export_format_folder.mkdir(parents=True, exist_ok=True)
            export_format_config_list: list = []
            for epoch_idx in np.arange(num_filter_epochs):
                active_epoch_result = decoded_epochs_result.get_result_for_epoch(active_epoch_idx=epoch_idx)
                img_data: np.ndarray = _subfn_build_contextual_pf2D_posterior_image_data(active_epoch_result.p_x_given_n, active_drop_below_value=active_drop_below_value)
                curr_epoch_info_dict = active_epoch_result.epoch_info_tuple._asdict()
                active_epoch_id = curr_epoch_info_dict.get('label', epoch_idx)
                complete_epoch_identifier_str: str = f"p_x_given_n[{int(active_epoch_id):0{num_required_zero_padding}d}]"
                out_path: Path = export_format_folder.joinpath(f'{complete_epoch_identifier_str}.png').resolve()
                export_grayscale: bool = export_format_name.startswith('greyscale')
                colormap: str = getattr(export_format_config, 'colormap', 'viridis')
                vmin = getattr(export_format_config, 'vmin', None)
                vmax = getattr(export_format_config, 'vmax', None)
                posterior_image, posterior_save_path = save_array_as_image(img_data, desired_height=getattr(export_format_config, 'desired_height', desired_height), export_kind=getattr(export_format_config, 'export_kind', None), out_path=out_path, colormap=colormap, skip_img_normalization=True, export_grayscale=export_grayscale, vmin=vmin, vmax=vmax, allow_override_aspect_ratio=True)
                export_format_config.posterior_saved_image = posterior_image
                export_format_config.posterior_saved_path = posterior_save_path
                export_format_config_list.append(deepcopy(export_format_config))
                flat_save_out_paths.append(posterior_save_path)
            out_custom_formats_dict[f'{epochs_name}.{decoder_name}'][export_format_name] = export_format_config_list

        return {'parent_output_folder': parent_output_folder, 'epochs_name': epochs_name, 'decoder_name': decoder_name, 'posterior_out_folder': posterior_out_folder, 'out_custom_formats_dict': out_custom_formats_dict, 'flat_save_out_paths': flat_save_out_paths}


    def _subfn_build_spatial_3D_p_x_given_n(p_x_given_n: np.ndarray, context_reduction: str = 'sum_contexts', active_drop_below_value: Optional[float] = None) -> np.ndarray:
        """Reduce contextual 4D posteriors to spatial 3D (nx, ny, n_time_bins) for animated GIF export."""
        p_x: np.ndarray = np.asarray(p_x_given_n, dtype=float)
        if p_x.ndim == 4:
            if context_reduction == 'sum_contexts':
                return _subfn_apply_drop_below_mask(np.nansum(p_x, axis=2), active_drop_below_value)
            if context_reduction == 'most_likely_context':
                marginal_z: np.ndarray = np.nansum(p_x, axis=(0, 1))
                denom: np.ndarray = np.nansum(marginal_z, axis=0, keepdims=True)
                marginal_z = np.divide(marginal_z, denom, out=np.zeros_like(marginal_z), where=denom > 0)
                most_likely_context_idx: np.ndarray = np.argmax(marginal_z, axis=0)
                n_x_bins, n_y_bins, _n_contexts, n_t_bins = p_x.shape
                p_x_spatial: np.ndarray = np.empty((n_x_bins, n_y_bins, n_t_bins), dtype=float)
                for t_bin_idx, ctxt_idx in enumerate(most_likely_context_idx):
                    p_x_spatial[:, :, t_bin_idx] = p_x[:, :, int(ctxt_idx), t_bin_idx]
                return _subfn_apply_drop_below_mask(p_x_spatial, active_drop_below_value)
            raise ValueError(f'_subfn_build_spatial_3D_p_x_given_n unsupported context_reduction={context_reduction!r}; expected sum_contexts or most_likely_context')
        if p_x.ndim == 3:
            return _subfn_apply_drop_below_mask(p_x, active_drop_below_value)
        raise ValueError(f'_subfn_build_spatial_3D_p_x_given_n expected 3-4D p_x_given_n, got shape {p_x.shape}')


    def _subfn_build_spatial_decoded_epochs_result_for_gif(decoded_epochs_result: DecodedFilterEpochsResult, context_reduction: str = 'sum_contexts', max_epochs: Optional[int] = None, active_drop_below_value: Optional[float] = None) -> DecodedFilterEpochsResult:
        """Build a DecodedFilterEpochsResult with spatial 3D p_x_given_n_list suitable for AnimatedLoopingPosteriorGraphicsGridViewer."""
        n_epochs: int = int(decoded_epochs_result.num_filter_epochs)
        if max_epochs is not None:
            n_epochs = min(int(max_epochs), n_epochs)
        decoded_for_gif: DecodedFilterEpochsResult = deepcopy(decoded_epochs_result)
        decoded_for_gif.p_x_given_n_list = [_subfn_build_spatial_3D_p_x_given_n(decoded_epochs_result.p_x_given_n_list[epoch_idx], context_reduction=context_reduction, active_drop_below_value=active_drop_below_value) for epoch_idx in np.arange(n_epochs)]
        if n_epochs < decoded_epochs_result.num_filter_epochs:
            per_epoch_field_names: list[str] = ['most_likely_positions_list', 'marginal_x_list', 'marginal_y_list', 'marginal_z_list', 'most_likely_position_indicies_list', 'spkcount', 'time_bin_containers', 'time_bin_edges']
            for field_name in per_epoch_field_names:
                field_value = getattr(decoded_for_gif, field_name, None)
                if field_value is not None:
                    setattr(decoded_for_gif, field_name, field_value[:n_epochs])
            decoded_for_gif.nbins = decoded_epochs_result.nbins[:n_epochs]
            decoded_for_gif.filter_epochs = ensure_dataframe(decoded_epochs_result.filter_epochs).iloc[:n_epochs].copy()
            decoded_for_gif.num_filter_epochs = n_epochs
            if decoded_for_gif.epoch_description_list:
                decoded_for_gif.epoch_description_list = decoded_for_gif.epoch_description_list[:n_epochs]
        return decoded_for_gif


    def _subfn_export_wmaze_contextual_pf2D_spatial_gifs(decoded_epochs_result: DecodedFilterEpochsResult, parent_output_folder: Path, epochs_name: str = 'pbe', decoder_name: str = 'contextual_pf2D', context_reduction: str = 'sum_contexts', max_epochs: Optional[int] = None, n_columns: int = 10, viewer_width: int = 1000, viewer_height: int = 1098, frame_duration_ms: int = 50, render_passes: int = 5, normalize_global: bool = True, export_single_grid: bool = True, export_per_epoch: bool = True, active_drop_below_value: Optional[float] = None) -> dict:
        """Export spatial (nx, ny) animated GIFs for contextual 2D decoded epochs."""
        parent_output_folder.mkdir(parents=True, exist_ok=True)
        spatial_gif_out_folder: Path = parent_output_folder.joinpath(epochs_name, decoder_name, 'spatial_gifs').resolve()
        spatial_gif_out_folder.mkdir(parents=True, exist_ok=True)
        decoded_for_gif: DecodedFilterEpochsResult = _subfn_build_spatial_decoded_epochs_result_for_gif(decoded_epochs_result=decoded_epochs_result, context_reduction=context_reduction, max_epochs=max_epochs, active_drop_below_value=active_drop_below_value)
        pg.mkQApp(f'figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function - {epochs_name} spatial gifs')
        viewer: AnimatedLoopingPosteriorGraphicsGridViewer = AnimatedLoopingPosteriorGraphicsGridViewer(decoded_for_gif, n_columns=n_columns)
        viewer.resize(viewer_width, viewer_height)
        viewer.show()
        QtWidgets.QApplication.processEvents()
        export_summary: dict = {'parent_output_folder': parent_output_folder, 'epochs_name': epochs_name, 'decoder_name': decoder_name, 'spatial_gif_out_folder': spatial_gif_out_folder, 'context_reduction': context_reduction, 'n_epochs_exported': decoded_for_gif.num_filter_epochs, 'single_grid_gif_path': None, 'per_epoch_gif_folder': None, 'per_epoch_gif_paths': []}
        if export_single_grid:
            single_grid_gif_path: Path = spatial_gif_out_folder.joinpath(f'{epochs_name}_spatial_single_grid.gif').resolve()
            viewer.export_grid_as_gif(output_path=single_grid_gif_path, frame_duration_ms=frame_duration_ms, render_passes=render_passes, mode=AnimationExportMode.single_image, normalize_global=normalize_global)
            export_summary['single_grid_gif_path'] = single_grid_gif_path
        if export_per_epoch:
            per_epoch_gif_folder: Path = spatial_gif_out_folder.joinpath('per_epoch').resolve()
            per_epoch_gif_folder.mkdir(parents=True, exist_ok=True)
            per_epoch_gif_paths: list = viewer.export_grid_as_gif(output_path=per_epoch_gif_folder, frame_duration_ms=frame_duration_ms, render_passes=render_passes, mode=AnimationExportMode.separate_images, normalize_global=normalize_global)
            export_summary['per_epoch_gif_folder'] = per_epoch_gif_folder
            export_summary['per_epoch_gif_paths'] = list(per_epoch_gif_paths)
        return export_summary


    def _subfn_get_or_compute_epoch_quality(full_result: DecodeSpecificEpochsResultWithDecodingInfo, epochs_name: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any], Path, Path]:
        """Load or compute epoch quality metrics; write sidecar PKL/CSV. Does not mutate full_result or decode PKLs."""
        metrics_pkl_path: Path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_{epochs_name}_epoch_quality_metrics.pkl').resolve()
        metrics_csv_path: Path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_{epochs_name}_epoch_quality_metrics.csv').resolve()
        if (not force_recompute_epoch_quality) and metrics_pkl_path.exists():
            with open(metrics_pkl_path, 'rb') as f:
                cached_payload = pickle.load(f)
            epoch_quality_df = cached_payload['epoch_quality_df']
            time_bin_quality_df = cached_payload.get('time_bin_quality_df', pd.DataFrame())
            filter_config_dict = cached_payload.get('filter_config_dict', {})
            print(f'\tloaded {epochs_name} epoch quality metrics: "{metrics_pkl_path}" ({len(epoch_quality_df)} epochs)')
            return epoch_quality_df, time_bin_quality_df, filter_config_dict, metrics_pkl_path, metrics_csv_path

        assert full_result.decoder is not None, f'{epochs_name} DecodeSpecificEpochsResultWithDecodingInfo.decoder is required for quality metrics (xbin/ybin)'
        epoch_quality_df, time_bin_quality_df, filter_config_dict = PositionLikePosteriorScoring.compute_decoded_epochs_quality_metrics(
            decoded_epochs_result=full_result.decoder_result, xbin=full_result.decoder.xbin, ybin=full_result.decoder.ybin,
            min_duration_sec=replay_min_duration_sec, position_like_score_cutoff=position_like_score_cutoff, num_min_position_like_t_bins=num_min_position_like_t_bins,
            enable_locality_filter=enable_locality_filter, max_median_focality=max_median_focality, min_median_peakiness=min_median_peakiness, min_unimodal_fraction=min_unimodal_fraction,
            enable_sequentiality_filter=enable_sequentiality_filter, min_mean_seq_mask_overlap=min_mean_seq_mask_overlap, min_total_path_cm=min_total_path_cm, max_direction_change_deg=max_direction_change_deg,
            context_reduction='max_contexts', debug_print=debug_print,
        )
        with open(metrics_pkl_path, 'wb') as f:
            pickle.dump({'epoch_quality_df': epoch_quality_df, 'time_bin_quality_df': time_bin_quality_df, 'filter_config_dict': filter_config_dict}, f)
        epoch_quality_df.to_csv(metrics_csv_path, index=False)
        print(f'\tsaved {epochs_name} epoch quality metrics: "{metrics_pkl_path}" ({len(epoch_quality_df)} epochs, {int(epoch_quality_df["passes_all"].sum())} pass)')
        return epoch_quality_df, time_bin_quality_df, filter_config_dict, metrics_pkl_path, metrics_csv_path


    def _subfn_get_export_decoded_epochs_result(full_result: DecodeSpecificEpochsResultWithDecodingInfo, epochs_name: str) -> Tuple[DecodedFilterEpochsResult, Optional[pd.DataFrame], Optional[Dict[str, Any]], Optional[Path], Optional[Path]]:
        """Return filtered deepcopy for export when quality filtering is enabled; otherwise the original decoder_result (unmutated)."""
        if not enable_epoch_quality_filtering:
            return full_result.decoder_result, None, None, None, None
        epoch_quality_df, _time_bin_quality_df, filter_config_dict, metrics_pkl_path, metrics_csv_path = _subfn_get_or_compute_epoch_quality(full_result=full_result, epochs_name=epochs_name)
        filtered_result, _included_original_epoch_idxs, filter_summary = PositionLikePosteriorScoring.filter_decoded_epochs_by_quality_metrics(decoded_epochs_result=full_result.decoder_result, epoch_quality_df=epoch_quality_df, max_epochs=spatial_gif_max_epochs)
        filter_summary = deepcopy(filter_summary)
        filter_summary['filter_config_dict'] = deepcopy(filter_config_dict)
        filter_summary['epochs_name'] = epochs_name
        print(f'\t{epochs_name} quality filter: {filter_summary["n_epochs_before"]} -> {filter_summary["n_epochs_exported"]} exported (passes_all={filter_summary["n_epochs_after"]})')
        return filtered_result, epoch_quality_df, filter_summary, metrics_pkl_path, metrics_csv_path


    # def _subfn_do_recompute_epochs():
    #     ## Test _perform_specific_epochs_decoding
    #     from neuropy.core.epoch import ensure_Epoch, ensure_dataframe, Epoch
    #     from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.EpochComputationFunctions import KnownFilterEpochs
    #     from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.DefaultComputationFunctions import DefaultComputationFunctions
    #     from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import DecodeSpecificEpochsResultWithDecodingInfo

    #     pbe_replay_decoding_time_bin_size: float = 0.06
    #     replay_full_result: DecodeSpecificEpochsResultWithDecodingInfo = DecodeSpecificEpochsResultWithDecodingInfo.init_by_decoding(decoding_context=IdentifyingContext(epoch_name='replay'), decoder=contextual_pf2D_Decoder, spikes_df=global_spikes_df, filter_epochs=ensure_Epoch(curr_active_pipeline.sess.replay), decoding_time_bin_size=pbe_replay_decoding_time_bin_size, debug_print=debug_print)

    #     maze_epoch_name: str = 'maze_GLOBAL'
    #     # filter_epochs = 'pbe'
    #     filter_epochs = 'replay'
    #     # filter_epochs = ensure_Epoch(curr_active_pipeline.filtered_sessions[maze_epoch_name].replay)

    #     if curr_active_pipeline.filtered_sessions[maze_epoch_name].get('replay', None) is None:
    #         curr_active_pipeline.filtered_sessions[maze_epoch_name].replay = ensure_Epoch(deepcopy(curr_active_pipeline.sess.replay))

    #     decoder_ndim: int = 2
    #     # decoding_time_bin_size = 0.02
    #     decoding_time_bin_size = 0.06
    #     # decoding_time_bin_size = 0.5

    #     computation_result = curr_active_pipeline.computation_results[maze_epoch_name]
    #     computation_result = DefaultComputationFunctions._perform_specific_epochs_decoding(computation_result, curr_active_pipeline.active_configs[maze_epoch_name],
    #                                     filter_epochs=filter_epochs, decoding_time_bin_size=decoding_time_bin_size, decoder_ndim=decoder_ndim, force_recompute=True)




    # ==================================================================================================================================================================================================================================================================================== #
    # BEGIN FUNCTION BODY                                                                                                                                                                                                                                                                  #
    # ==================================================================================================================================================================================================================================================================================== #

    session_format_name: Optional[str] = getattr(curr_session_context, 'format_name', None)
    if session_format_name != 'dandi_nwb':
        print(f'WARN: figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function skipped for unsupported session format: {curr_session_context}')
        return across_session_results_extended_dict

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    prior_recompute_outputs: dict = across_session_results_extended_dict.get('recompute_nwb_wmaze_pipeline_computations_completion_function', {})
    pbe_pkl_path: Optional[Path] = prior_recompute_outputs.get('pbe_pkl_path', None)
    replay_pkl_path: Optional[Path] = prior_recompute_outputs.get('replay_pkl_path', None)
    if pbe_pkl_path is None:
        pbe_pkl_path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_pbe_2d_decoded_result.pkl').resolve()
    if replay_pkl_path is None:
        replay_pkl_path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_replay_2d_decoded_result.pkl').resolve()

    callback_outputs: dict[str, Any] = {
        'pbe_pkl_path': pbe_pkl_path, 'replay_pkl_path': replay_pkl_path, 'pbe_posterior_images_parent_folder': None,
        'pbe_posterior_images_export_summary': None, 'replay_posterior_images_export_summary': None, 'pbe_spatial_gifs_export_summary': None, 'replay_spatial_gifs_export_summary': None, 'posterior_images_error': None,
        'pbe_epoch_quality_metrics_pkl_path': None, 'pbe_epoch_quality_metrics_csv_path': None, 'pbe_epoch_filter_summary': None,
        'replay_epoch_quality_metrics_pkl_path': None, 'replay_epoch_quality_metrics_csv_path': None, 'replay_epoch_filter_summary': None,
    }


    try:
        pbe_full_result: Optional[DecodeSpecificEpochsResultWithDecodingInfo] = None
        replay_full_result: Optional[DecodeSpecificEpochsResultWithDecodingInfo] = None
        needs_pbe_decode: bool = export_pbe_posterior_images or export_pbe_spatial_gifs
        needs_replay_decode: bool = export_replay_posterior_images or export_replay_spatial_gifs
        if (not force_redecode) and needs_pbe_decode and pbe_pkl_path.exists():
            with open(pbe_pkl_path, 'rb') as f:
                pbe_full_result = pickle.load(f)
            print(f'\tloaded pbe_full_result PKL: "{pbe_pkl_path}"')
        if (not force_redecode) and needs_replay_decode and replay_pkl_path.exists():
            with open(replay_pkl_path, 'rb') as f:
                replay_full_result = pickle.load(f)
            print(f'\tloaded replay_full_result PKL: "{replay_pkl_path}"')

        if force_redecode or ((needs_pbe_decode and pbe_full_result is None) or (needs_replay_decode and replay_full_result is None)):
            ensure_nwb_wmaze_pbe_and_replay_epochs(curr_active_pipeline=curr_active_pipeline, overwrite_extant=overwrite_pbe_replay_epochs)
            resolved_maze_epoch_names: list = _resolve_maze_epoch_names_for_multi_context_eval(curr_active_pipeline=curr_active_pipeline, maze_epoch_names=None, debug_print=debug_print)
            _pf2D_Decoder_dict, _contextual_pf2D, contextual_pf2D_Decoder = build_contextual_pf2D_decoder(curr_active_pipeline, epochs_to_create_global_from_names=resolved_maze_epoch_names)
            global_spikes_df = deepcopy(curr_active_pipeline.sess.spikes_df)
            if needs_pbe_decode and pbe_full_result is None:
                pbe_full_result = DecodeSpecificEpochsResultWithDecodingInfo.init_by_decoding(decoding_context=IdentifyingContext(epoch_name='pbe'), decoder=contextual_pf2D_Decoder, spikes_df=global_spikes_df, filter_epochs=ensure_Epoch(deepcopy(curr_active_pipeline.sess.pbe)), decoding_time_bin_size=pbe_replay_decoding_time_bin_size, debug_print=debug_print)
            if needs_replay_decode and replay_full_result is None:
                replay_full_result = DecodeSpecificEpochsResultWithDecodingInfo.init_by_decoding(decoding_context=IdentifyingContext(epoch_name='replay'), decoder=contextual_pf2D_Decoder, spikes_df=global_spikes_df, filter_epochs=ensure_Epoch(deepcopy(curr_active_pipeline.sess.replay)), decoding_time_bin_size=pbe_replay_decoding_time_bin_size, debug_print=debug_print)

        pbe_posterior_images_parent_folder: Path = self.collected_outputs_path.joinpath(f'{CURR_BATCH_OUTPUT_PREFIX}_pbe_replay_posterior_images').resolve()
        callback_outputs['pbe_posterior_images_parent_folder'] = pbe_posterior_images_parent_folder

        pbe_export_decoded_result: Optional[DecodedFilterEpochsResult] = None
        replay_export_decoded_result: Optional[DecodedFilterEpochsResult] = None
        ## When quality filtering already applied top-N ranking, do not re-cap with blind first-N in the GIF helper:
        gif_max_epochs_after_filter: Optional[int] = None if enable_epoch_quality_filtering else spatial_gif_max_epochs

        if needs_pbe_decode:
            assert pbe_full_result is not None, f'PBE decode result missing (pbe_pkl_path exists={pbe_pkl_path.exists()}, force_redecode={force_redecode})'
            pbe_export_decoded_result, _pbe_epoch_quality_df, pbe_epoch_filter_summary, pbe_metrics_pkl_path, pbe_metrics_csv_path = _subfn_get_export_decoded_epochs_result(full_result=pbe_full_result, epochs_name='pbe')
            callback_outputs['pbe_epoch_quality_metrics_pkl_path'] = pbe_metrics_pkl_path
            callback_outputs['pbe_epoch_quality_metrics_csv_path'] = pbe_metrics_csv_path
            callback_outputs['pbe_epoch_filter_summary'] = deepcopy(pbe_epoch_filter_summary)

        if needs_replay_decode:
            assert replay_full_result is not None, f'replay decode result missing (replay_pkl_path exists={replay_pkl_path.exists()}, force_redecode={force_redecode})'
            replay_export_decoded_result, _replay_epoch_quality_df, replay_epoch_filter_summary, replay_metrics_pkl_path, replay_metrics_csv_path = _subfn_get_export_decoded_epochs_result(full_result=replay_full_result, epochs_name='replay')
            callback_outputs['replay_epoch_quality_metrics_pkl_path'] = replay_metrics_pkl_path
            callback_outputs['replay_epoch_quality_metrics_csv_path'] = replay_metrics_csv_path
            callback_outputs['replay_epoch_filter_summary'] = deepcopy(replay_epoch_filter_summary)

        if export_pbe_posterior_images:
            assert pbe_export_decoded_result is not None
            pbe_posterior_images_export_summary: dict = _subfn_export_wmaze_contextual_pf2D_posterior_images(decoded_epochs_result=pbe_export_decoded_result, parent_output_folder=pbe_posterior_images_parent_folder, epochs_name='pbe', desired_height=posterior_images_desired_height, active_drop_below_value=drop_below_value)
            callback_outputs['pbe_posterior_images_export_summary'] = deepcopy(pbe_posterior_images_export_summary)
            print(f'\tsaved pbe posterior images: "{pbe_posterior_images_export_summary["posterior_out_folder"]}"')

        if export_replay_posterior_images:
            assert replay_export_decoded_result is not None
            replay_posterior_images_export_summary: dict = _subfn_export_wmaze_contextual_pf2D_posterior_images(decoded_epochs_result=replay_export_decoded_result, parent_output_folder=pbe_posterior_images_parent_folder, epochs_name='replay', desired_height=posterior_images_desired_height, active_drop_below_value=drop_below_value)
            callback_outputs['replay_posterior_images_export_summary'] = deepcopy(replay_posterior_images_export_summary)
            print(f'\tsaved replay posterior images: "{replay_posterior_images_export_summary["posterior_out_folder"]}"')

        if export_pbe_spatial_gifs:
            assert pbe_export_decoded_result is not None
            pbe_spatial_gifs_export_summary: dict = _subfn_export_wmaze_contextual_pf2D_spatial_gifs(decoded_epochs_result=pbe_export_decoded_result, parent_output_folder=pbe_posterior_images_parent_folder, epochs_name='pbe', context_reduction=spatial_gif_context_reduction, max_epochs=gif_max_epochs_after_filter, n_columns=spatial_gif_n_columns, viewer_width=spatial_gif_viewer_width, viewer_height=spatial_gif_viewer_height, frame_duration_ms=spatial_gif_frame_duration_ms, render_passes=spatial_gif_render_passes, normalize_global=spatial_gif_normalize_global, export_single_grid=spatial_gif_export_single_grid, export_per_epoch=spatial_gif_export_per_epoch, active_drop_below_value=drop_below_value)
            callback_outputs['pbe_spatial_gifs_export_summary'] = deepcopy(pbe_spatial_gifs_export_summary)
            print(f'\tsaved pbe spatial GIFs: "{pbe_spatial_gifs_export_summary["spatial_gif_out_folder"]}"')

        if export_replay_spatial_gifs:
            assert replay_export_decoded_result is not None
            replay_spatial_gifs_export_summary: dict = _subfn_export_wmaze_contextual_pf2D_spatial_gifs(decoded_epochs_result=replay_export_decoded_result, parent_output_folder=pbe_posterior_images_parent_folder, epochs_name='replay', context_reduction=spatial_gif_context_reduction, max_epochs=gif_max_epochs_after_filter, n_columns=spatial_gif_n_columns, viewer_width=spatial_gif_viewer_width, viewer_height=spatial_gif_viewer_height, frame_duration_ms=spatial_gif_frame_duration_ms, render_passes=spatial_gif_render_passes, normalize_global=spatial_gif_normalize_global, export_single_grid=spatial_gif_export_single_grid, export_per_epoch=spatial_gif_export_per_epoch, active_drop_below_value=drop_below_value)
            callback_outputs['replay_spatial_gifs_export_summary'] = deepcopy(replay_spatial_gifs_export_summary)
            print(f'\tsaved replay spatial GIFs: "{replay_spatial_gifs_export_summary["spatial_gif_out_folder"]}"')

    except Exception as e:
        exception_info = sys.exc_info()
        posterior_images_err = CapturedException(e, exception_info)
        callback_outputs['posterior_images_error'] = posterior_images_err
        print(f"WARN: figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function failed: {posterior_images_err}")
        if self.fail_on_exception:
            raise posterior_images_err.exc

    across_session_results_extended_dict['figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['dandi_nwb', 'wmaze', 'nwb', 'figure', 'batch', 'maze-context', 'context-decoding', 'CSV', 'png'], input_requires=[], output_provides=[], uses=['_run_all_compute_and_figures_for_all_epochs_all_maze_by_maze_context', 'ensure_nwb_wmaze_pbe_and_replay_epochs', 'build_and_write_to_file'], used_by=[], creation_date='2026-07-14 19:50', related_items=['figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function', 'recompute_nwb_wmaze_pipeline_computations_completion_function'])
def compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
        decoding_time_bin_size: float = 0.060, overwrite_pbe_replay_epochs: bool = False, save_csv: bool = True, save_pkls: bool = False, write_png: bool = True, write_vector_format: bool = False, maze_epoch_names: Optional[List[str]] = None, override_output_parent_path: Optional[Path] = None, debug_print: bool = False) -> dict:
    """Decode lap/replay/PBE with contextual multi-maze pf2D decoder; export context-probability CSVs and stacked-bar figures.

    Wraps ``_run_all_compute_and_figures_for_all_epochs_all_maze_by_maze_context`` for batch. Does not mutate
    ``DirectionalDecodersDecoded`` or the posterior PNG/GIF exporter.

    ``override_output_parent_path``: helper PKL/CSV root (defaults to ``self.collected_outputs_path``). Session identity is
    included in helper filenames when writing under a shared parent. ``save_csv`` / ``save_pkls`` are forwarded to the helper;
    this wrapper only records helper CSV paths and writes figure exports.

    Usage:
        from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function, SimpleBatchComputationDummy

        a_dummy = SimpleBatchComputationDummy(BATCH_DATE_TO_USE, collected_outputs_path, True)

        _across_session_results_extended_dict = {}
        _across_session_results_extended_dict = _across_session_results_extended_dict | compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function (a_dummy, None,
                                                        curr_session_context=curr_active_pipeline.get_session_context(), curr_session_basedir=curr_active_pipeline.sess.basepath.resolve(), curr_active_pipeline=curr_active_pipeline,
                                                        across_session_results_extended_dict=_across_session_results_extended_dict,
                                                        # time_bin_size = 0.500,
                                                        override_output_parent_path=collected_outputs_path,
                                                        )


        ## get outputs:
        callback_outputs = _across_session_results_extended_dict.get('compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function', None)
        if callback_outputs is not None:
            figure_output_paths = callback_outputs['figure_output_paths']
            context_probability_performance_csv_paths = callback_outputs['context_probability_performance_csv_paths']
            context_probability_csv_paths = callback_outputs['context_probability_csv_paths'] # resolved_maze_epoch_names: list  = [] - (0,)

            figure_output_paths
            context_probability_performance_csv_paths
            context_probability_csv_paths



    """
    import sys
    from typing import Optional, List, Dict, Any
    from pyphocorehelpers.exception_helpers import CapturedException
    from pyphoplacecellanalysis.General.Mixins.ExportHelpers import FileOutputManager, FigureOutputLocation, ContextToPathMode, build_and_write_to_file
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import ensure_nwb_wmaze_pbe_and_replay_epochs, _run_all_compute_and_figures_for_all_epochs_all_maze_by_maze_context

    session_format_name: Optional[str] = getattr(curr_session_context, 'format_name', None)
    if session_format_name != 'dandi_nwb':
        print(f'WARN: compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function skipped for unsupported session format: {curr_session_context}')
        return across_session_results_extended_dict

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    assert self.collected_outputs_path.exists()
    active_output_parent_path: Path = Path(override_output_parent_path).resolve() if (override_output_parent_path is not None) else self.collected_outputs_path.resolve()
    active_output_parent_path.mkdir(parents=True, exist_ok=True)
    curr_session_name: str = curr_active_pipeline.session_name
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    print(f'\tCURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')
    print(f'\tactive_output_parent_path: "{active_output_parent_path.as_posix()}"')

    callback_outputs: Dict[str, Any] = {
        'decoding_time_bin_size': decoding_time_bin_size, 'resolved_maze_epoch_names': None, 'pbe_replay_epochs_summary': None,
        'context_probability_csv_paths': {}, 'context_probability_performance_csv_paths': {}, 'figure_output_paths': [],
        'pipeline_output_pkl_path': None, 'maze_context_error': None, 'epoch_names': [], 'active_output_parent_path': active_output_parent_path,
    }

    try:
        pbe_replay_epochs_summary: dict = ensure_nwb_wmaze_pbe_and_replay_epochs(curr_active_pipeline=curr_active_pipeline, overwrite_extant=overwrite_pbe_replay_epochs)
        callback_outputs['pbe_replay_epochs_summary'] = deepcopy(pbe_replay_epochs_summary)

        # Always pass the effective batch output root so helper CSVs/PKLs use session-qualified names under that shared parent.
        output_dict: dict = _run_all_compute_and_figures_for_all_epochs_all_maze_by_maze_context(curr_active_pipeline=curr_active_pipeline, decoding_time_bin_size=decoding_time_bin_size, ensure_pbe_replay_epochs=False, overwrite_pbe_replay_epochs=False, maze_epoch_names=maze_epoch_names, 
                                                                                                    override_output_parent_path=active_output_parent_path, save_pkls=save_pkls, save_csvs=save_csv, debug_print=debug_print,
                                                                                                )

        callback_outputs['resolved_maze_epoch_names'] = list(output_dict.get('resolved_maze_epoch_names') or [])
        callback_outputs['pipeline_output_pkl_path'] = output_dict.get('pkl_output_path')
        callback_outputs['epoch_names'] = list((output_dict.get('decoded_results_dict') or {}).keys())

        transfer_keys_list = ['context_probability_df_dict']
        for k in transfer_keys_list:
            callback_outputs[k] = output_dict.get(k, None)

        if save_csv:
            callback_outputs['context_probability_csv_paths'] = dict(output_dict.get('context_probability_csv_paths') or {})
            callback_outputs['context_probability_performance_csv_paths'] = dict(output_dict.get('context_probability_performance_csv_paths') or {})
            print(f'\thelper maze-context CSV paths: {len(callback_outputs["context_probability_csv_paths"])} epoch(s)')

        if write_png or write_vector_format:
            custom_fig_man: FileOutputManager = FileOutputManager(figure_output_location=FigureOutputLocation.CUSTOM, context_to_path_mode=ContextToPathMode.GLOBAL_UNIQUE, override_output_parent_path=active_output_parent_path)
            figure_export_sources = [
                ('figs_plot_maze_probability_stacked_bar_dict', 'maze_context_decoded_probabilities[{epoch_name}]'),
                ('figs_plot_maze_probability_stacked_bar_by_epoch_dict', 'maze_context_decoded_probabilities_by_epoch[{epoch_name}]'),
            ]
            for figs_dict_key, display_context_template in figure_export_sources:
                figs_dict = output_dict.get(figs_dict_key) or {}
                for epoch_name, fig_tuple in figs_dict.items():
                    fig = fig_tuple[0] if isinstance(fig_tuple, (tuple, list)) else fig_tuple
                    display_context = curr_active_pipeline.build_display_context_for_session(display_context_template.format(epoch_name=epoch_name))
                    figure_output_paths = build_and_write_to_file(fig, display_context, fig_man=custom_fig_man, write_vector_format=write_vector_format, write_png=write_png)
                    callback_outputs['figure_output_paths'].extend(list(figure_output_paths))
                    print(f'\tfigure_output_paths[{figs_dict_key}][{epoch_name}]: {figure_output_paths}')

                ## END for epoch_name, fig_tuple in figs_dict.items()...

            ## END for figs_dict_key, display_context_template in figure_export_sources...

    except Exception as e:
        exception_info = sys.exc_info()
        maze_context_err = CapturedException(e, exception_info)
        callback_outputs['maze_context_error'] = maze_context_err
        print(f"WARN: compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function failed: {maze_context_err}")
        if self.fail_on_exception:
            raise maze_context_err.exc

    across_session_results_extended_dict['compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['figure', 'batch', 'laps', 'posterior', 'four-decoder', 'groundtruth', 'Agg', 'headless'], input_requires=['DirectionalLaps', 'TrainTestSplit'], output_provides=[],
                      uses=['_display_laps_correct_decoder_side_by_side_posteriors', 'compute_and_export_kdiba_train_test_position_error_completion_function'], used_by=[], creation_date='2026-11-12 00:00', related_items=['compute_and_export_kdiba_train_test_position_error_completion_function'])
def figures_export_laps_correct_decoder_side_by_side_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                                                         max_subplots_per_page: int = 8, posterior_masking_value: float = 0.0, dpi: int = 150,
                                                                         should_dim_low_firing_bins: bool = True, min_num_spikes_per_bin_to_be_considered_active: int = 1, min_num_unique_active_neurons_per_time_bin: Optional[int] = 1,
                                                                         delete_temporary_outputs: bool = True, active_laps_decoding_time_bin_size: float = 0.025,
                                                                         should_filter_inactive_bins_before_split: bool = True, train_test_full_lap: Optional[bool] = None,
                                                                         fail_on_exception_for_debugging: bool = False, debug_print: bool = False, **kwargs) -> dict:
    """Batch/SLURM headless Agg export: left GT test-err metrics column + 4-decoder lap posteriors with green ground-truth boxes; pages stacked into one PNG under collected_outputs.

    Runs ``compute_and_export_kdiba_train_test_position_error_completion_function`` first (dependency) and passes ``train_test_pos_err_df`` / ``train_test_pos_err_bins_df`` into the display for the left GT test-error metrics column (whole-lap median + valid per-bin errors).
    Background heatmaps are decoded with ``TrainTestSplit.train_lap_specific_pf1D_Decoder_dict`` at ``active_laps_decoding_time_bin_size`` (same held-out source as I-bars / left-box errors).
    Mismatch-driven ``TrainTestSplit`` recompute when ``active_laps_decoding_time_bin_size`` / ``should_filter_inactive_bins_before_split`` / mask thresholds differ from the stored result.
    `posterior_masking_value` default 0.0 (no under-threshold whitening); non-zero vmin + white under_color washes out low/high-P contrast.
    Low-firing dimming defaults match ``export_train_test_pos_err`` (`min_num_unique_active_neurons_per_time_bin=1`).
    After a successful flat copy of the merged PNG into ``laps_correct_decoder_side_by_side/``, ``delete_temporary_outputs=True`` removes the nested session folder (page PNGs + nested merged PNG).
    """
    ## Local imports required: this fn is `inspect.getsource`-embedded into GL batch scripts (module-level imports are NOT available).
    import os
    import shutil
    from pathlib import Path
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import compute_and_export_kdiba_train_test_position_error_completion_function
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrainTestLapsSplitting
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import matplotlib
    matplotlib.use('Agg', force=False)

    ## Pop TrainTestSplit overrides from kwargs so they do not reach display():
    if 'should_filter_inactive_bins_before_split' in kwargs:
        should_filter_inactive_bins_before_split = bool(kwargs.pop('should_filter_inactive_bins_before_split'))
    if 'train_test_full_lap' in kwargs:
        train_test_full_lap = kwargs.pop('train_test_full_lap')
    _requested_tt: dict = {
        'laps_decoding_time_bin_size': float(active_laps_decoding_time_bin_size),
        'should_filter_inactive_bins_before_split': bool(should_filter_inactive_bins_before_split),
        'min_num_spikes_per_bin_to_be_considered_active': int(min_num_spikes_per_bin_to_be_considered_active),
        'min_num_unique_active_neurons_per_time_bin': min_num_unique_active_neurons_per_time_bin,
    }
    if train_test_full_lap is not None:
        _requested_tt['train_test_full_lap'] = bool(train_test_full_lap)
    _needs_tt_recompute, _tt_comp_kwargs = TrainTestLapsSplitting.resolve_needs_train_test_split_recompute(curr_active_pipeline, requested=_requested_tt)
    if bool(debug_print) or _needs_tt_recompute:
        print(f'figures_export TrainTestSplit resolve: needs_recompute={_needs_tt_recompute}, kwargs={_tt_comp_kwargs}', flush=True)

    print(f'figures_export_laps_correct_decoder_side_by_side_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, delete_temporary_outputs={delete_temporary_outputs}, ...)', flush=True)
    callback_outputs = {'combined_img_out_path': None, 'page_png_paths': None, 'n_pages': None, 'n_laps': None, 'output_dir': None, 'deleted_temporary_outputs': False, 'train_test_pos_err_df': None, 'train_test_pos_err_bins_df': None, 'train_test_split_recomputed': bool(_needs_tt_recompute), 'error': None}
    across_session_results_extended_dict['figures_export_laps_correct_decoder_side_by_side_completion_function'] = callback_outputs

    try:
        assert self.collected_outputs_path.exists(), f"collected_outputs_path: '{self.collected_outputs_path}' does not exist!"
        ## Dependency: held-out test-segment position errors (CSV + in-memory DF for left metrics column):
        across_session_results_extended_dict = compute_and_export_kdiba_train_test_position_error_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict,
                                                                                                                      active_laps_decoding_time_bin_size=float(active_laps_decoding_time_bin_size), force_recompute_directional_train_test_split_result=bool(_needs_tt_recompute),
                                                                                                                      should_mask_by_required_spike_counts=True, min_num_spikes_per_bin_to_be_considered_active=int(min_num_spikes_per_bin_to_be_considered_active),
                                                                                                                      min_num_unique_active_neurons_per_time_bin=min_num_unique_active_neurons_per_time_bin,
                                                                                                                      train_test_split_computation_kwargs=_tt_comp_kwargs, debug_print=bool(debug_print))
        _tt_pos_err_outputs = across_session_results_extended_dict.get('compute_and_export_kdiba_train_test_position_error_completion_function', {})
        train_test_pos_err_df = _tt_pos_err_outputs.get('train_test_pos_err_df', None)
        train_test_pos_err_bins_df = _tt_pos_err_outputs.get('train_test_pos_err_bins_df', None)
        callback_outputs['train_test_pos_err_df'] = train_test_pos_err_df
        callback_outputs['train_test_pos_err_bins_df'] = train_test_pos_err_bins_df

        curr_active_pipeline.reload_default_display_functions()
        display_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='laps_correct_decoder_side_by_side_posteriors')
        ## Include animal/exper_name + session date (e.g. 'gor01_one_2006-6-09_1-22-43'), not session_name alone:
        _sess_ctx = curr_active_pipeline.get_session_context()
        animal_exper_session: str = '_'.join([str(v) for v in _sess_ctx.to_dict(subset_includelist=['animal', 'exper_name', 'session_name']).values() if v is not None])
        combined_image_basename: str = f"{self.BATCH_DATE_TO_USE}-{animal_exper_session}_laps_4decoder_gt_boxed"
        _out = curr_active_pipeline.display('_display_laps_correct_decoder_side_by_side_posteriors', display_context, defer_render=True, save_figure=True,
                                            parent_output_folder=self.collected_outputs_path.resolve(), max_subplots_per_page=max_subplots_per_page, posterior_masking_value=posterior_masking_value,
                                            dpi=dpi, combined_image_basename=combined_image_basename, should_dim_low_firing_bins=should_dim_low_firing_bins,
                                            min_num_spikes_per_bin_to_be_considered_active=min_num_spikes_per_bin_to_be_considered_active, min_num_unique_active_neurons_per_time_bin=min_num_unique_active_neurons_per_time_bin,
                                            active_laps_decoding_time_bin_size=float(active_laps_decoding_time_bin_size),
                                            train_test_pos_err_df=train_test_pos_err_df, train_test_pos_err_bins_df=train_test_pos_err_bins_df, debug_print=debug_print, **kwargs)
        ## Unwrap {display_context: graphics_output_dict}
        graphics_output_dict = list(_out.values())[0] if isinstance(_out, dict) else _out
        nested_combined_img_out_path = graphics_output_dict.get('combined_img_out_path')
        page_png_paths = graphics_output_dict.get('page_png_paths')
        output_dir = graphics_output_dict.get('output_dir')
        combined_img_out_path = nested_combined_img_out_path
        deleted_temporary_outputs: bool = False
        ## Copy merged PNG one level up into laps_correct_decoder_side_by_side/ for flat browsing (pages stay nested unless deleted):
        if nested_combined_img_out_path is not None:
            nested_combined_img_out_path = Path(nested_combined_img_out_path).resolve()
            if nested_combined_img_out_path.exists():
                flat_combined_img_out_path = nested_combined_img_out_path.parent.parent.joinpath(nested_combined_img_out_path.name)
                shutil.copy2(nested_combined_img_out_path, flat_combined_img_out_path)
                combined_img_out_path = flat_combined_img_out_path
                print(f'\tcopied merged PNG -> {Path(flat_combined_img_out_path).resolve().as_uri()}', flush=True)
                ## Delete nested session folder (page PNGs + nested merged PNG) once flat copy is verified:
                if bool(delete_temporary_outputs) and flat_combined_img_out_path.exists():
                    temp_output_dir = Path(output_dir).resolve() if (output_dir is not None) else nested_combined_img_out_path.parent
                    if temp_output_dir.exists() and (temp_output_dir.resolve() != flat_combined_img_out_path.parent.resolve()):
                        shutil.rmtree(temp_output_dir)
                        deleted_temporary_outputs = True
                        page_png_paths = None
                        output_dir = None
                        print(f'\tdeleted temporary outputs under: {Path(temp_output_dir).resolve().as_uri()}', flush=True)
        callback_outputs.update(dict(combined_img_out_path=combined_img_out_path, page_png_paths=page_png_paths, n_pages=graphics_output_dict.get('n_pages'), n_laps=graphics_output_dict.get('n_laps'), output_dir=output_dir, deleted_temporary_outputs=deleted_temporary_outputs))
        _combined_print = callback_outputs["combined_img_out_path"]
        print(f'\tcombined_img_out_path: {Path(_combined_print).resolve().as_uri() if (_combined_print is not None) else None}', flush=True)
    except Exception as e:
        callback_outputs['error'] = str(e)
        print(f'WARN: figures_export_laps_correct_decoder_side_by_side_completion_function failed: {e}', flush=True)
        if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
            raise
    ## END try...

    across_session_results_extended_dict['figures_export_laps_correct_decoder_side_by_side_completion_function'] = callback_outputs
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['figure', 'batch', 'continuous', 'posterior', 'raster', 'four-decoder', 'groundtruth', 'pbe', 'context', 'Agg', 'headless'], input_requires=['DirectionalLaps', 'DirectionalMergedDecoders', 'TrainTestSplit'], output_provides=['figures_export_continuous_4decoder_rasters_and_context_completion_function'],
                      uses=['_subfn_format_publication_decoder_label', '_subfn_build_laps_gt_df', '_subfn_build_pbe_epochs_df', '_subfn_extract_time_bin_edges', '_subfn_prepare_decoder_sorted_spikes', '_subfn_compute_low_firing_mask_rgba', '_subfn_draw_lap_gt_boxes_and_non_gt_dimming', '_subfn_draw_pbe_indicators_on_decoder_pair', '_subfn_draw_pbe_barcode_strip', '_subfn_align_posterior_pos_rows', '_subfn_event_joint_soft_occupancy_seconds', '_subfn_resolve_track_boundary_positions', '_subfn_draw_track_endcap_overlay', '_subfn_cumsum_seconds_with_delta_reset', '_subfn_render_time_chunk_figure'], used_by=[], creation_date='2026-11-27 10:25', related_items=['figures_export_laps_correct_decoder_side_by_side_completion_function', 'figures_export_pbe_4decoder_pseudo2D_concat_completion_function'])
def figures_export_continuous_4decoder_rasters_and_context_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                                                               active_laps_decoding_time_bin_size: float = 0.025, context_decoding_time_bin_size: float = 0.075, posterior_masking_value: float = 0.0,
                                                                               should_dim_low_firing_bins: bool = True, min_num_spikes_per_bin_to_be_considered_active: int = 1, min_num_unique_active_neurons_per_time_bin: Optional[int] = 1,
                                                                               should_filter_inactive_bins_before_split: bool = False, train_test_full_lap: Optional[bool] = None, should_show_pbes: bool = True,
                                                                               inches_per_second: float = 0.15, figsize_height: float = 16.0, dpi: int = 150, max_chunk_width_px: int = 30000,
                                                                               fail_on_exception_for_debugging: bool = False, debug_print: bool = False, **kwargs) -> dict:
    """Batch/SLURM headless Agg export: full-session continuous 4-decoder posteriors + decoder-sorted spike rasters + low-firing dimming + green GT lap boxes + non-occluding PBE indicators + optional running-cumulative 4-context / joint soft occupancy (all decoded positions; resets at Δt) + bottom 75ms continuous track_ID (long vs short) marginal.

    Self-contained for `inspect.getsource` embedding on Great Lakes SLURM jobs (all imports local; all single-use helpers nested as `_subfn_*`).
    Automatically splits ultra-wide full-session timelines into fixed-geometry horizontal chunks when pixel width exceeds `max_chunk_width_px` (capped below Agg's 65,535 px limit) and stitches them seamlessly via PIL `horizontal_image_stack`.
    """
    import io
    import math
    import os
    import traceback
    from copy import deepcopy
    from pathlib import Path
    from typing import Dict, List, Tuple, Optional, Any
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    import numpy as np
    import pandas as pd
    from numpy.typing import NDArray
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg', force=False)
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MultipleLocator
    plt.ioff()

    from neuropy.core.epoch import ensure_dataframe, ensure_Epoch
    from neuropy.utils.matplotlib_helpers import get_heatmap_cmap
    from pyphocorehelpers.plotting.media_output_helpers import horizontal_image_stack
    from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import BasePositionDecoder, DecodedFilterEpochsResult, is_clusterless_position_decoder
    from pyphoplacecellanalysis.General.Model.Configs.LongShortDisplayConfig import PlottingHelpers
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrackTemplates, TrainTestLapsSplitting, DirectionalPseudo2DDecodersResult, add_laps_groundtruth_information_to_dataframe, get_proper_global_spikes_df, decoding_continuous_cache_key
    from pyphoplacecellanalysis.Pho2D.track_shape_drawing import resolve_1D_track_boundary_x_positions, perform_add_1D_track_bounds_lines

    def _subfn_format_publication_decoder_label(raw_name: str) -> str:
        """Map internal decoder names to matplotlib-safe publication labels (mathtext black triangles; SVG-embeddable)."""
        pub_map = {
            'long_LR': r'Long$\blacktriangleleft$',
            'long_RL': r'Long$\blacktriangleright$',
            'short_LR': r'Short$\blacktriangleleft$',
            'short_RL': r'Short$\blacktriangleright$',
            'long': 'Long',
            'short': 'Short',
        }
        key_str: str = str(raw_name)
        if key_str in pub_map:
            return pub_map[key_str]
        out_str: str = key_str.replace('_LR', r'$\blacktriangleleft$').replace('_RL', r'$\blacktriangleright$')
        if out_str.startswith('long'):
            out_str = 'Long' + out_str[4:]
        elif out_str.startswith('short'):
            out_str = 'Short' + out_str[5:]
        return out_str

    def _subfn_build_laps_gt_df(pipeline_obj, global_epoch_name_str: str, decoder_names_list: List[str]) -> pd.DataFrame:
        """Build session laps DataFrame with ground-truth `lap_id` and `truth_decoder_name` columns."""
        laps_epochs_obj = None
        if (global_epoch_name_str in pipeline_obj.computation_results) and (pipeline_obj.computation_results[global_epoch_name_str].computation_config is not None):
            laps_epochs_obj = pipeline_obj.computation_results[global_epoch_name_str].computation_config.pf_params.computation_epochs
        if laps_epochs_obj is None:
            laps_epochs_obj = pipeline_obj.sess.laps
        if laps_epochs_obj is None:
            return pd.DataFrame(columns=['start', 'stop', 'lap_id', 'truth_decoder_name'])
        laps_df = ensure_dataframe(deepcopy(laps_epochs_obj))
        if len(laps_df) == 0:
            return pd.DataFrame(columns=['start', 'stop', 'lap_id', 'truth_decoder_name'])
        if ('stop' not in laps_df.columns) and ('end' in laps_df.columns):
            laps_df['stop'] = laps_df['end']
        if ('lap_id' not in laps_df.columns) and ('lap_idx' not in laps_df.columns):
            if 'label' in laps_df.columns:
                laps_df['lap_id'] = pd.to_numeric(laps_df['label'], errors='coerce').fillna(pd.Series(np.arange(len(laps_df)) + 1, index=laps_df.index)).astype(int)
            else:
                laps_df['lap_id'] = np.arange(len(laps_df), dtype=int) + 1
        try:
            laps_df = add_laps_groundtruth_information_to_dataframe(curr_active_pipeline=pipeline_obj, result_laps_epochs_df=laps_df)
            laps_df['truth_decoder_name'] = np.asarray(decoder_names_list)[laps_df['true_decoder_index'].to_numpy().astype(int)]
        except Exception as gt_err:
            print(f'WARN: _subfn_build_laps_gt_df could not resolve lap ground-truth labels ({gt_err}); skipping GT lap boxes.', flush=True)
            return pd.DataFrame(columns=['start', 'stop', 'lap_id', 'truth_decoder_name'])
        return laps_df

    def _subfn_build_pbe_epochs_df(pipeline_obj, global_epoch_name_str: str, t_bound_start: float, t_bound_end: float, preferred_source: str = 'pbe', merged_decoders_res=None) -> Tuple[pd.DataFrame, str]:
        """Resolve detected session PBE epochs (`sess.pbe`, falling back to `sess.replay`) clipped to `[t_bound_start, t_bound_end]`."""
        empty_df = pd.DataFrame(columns=['start', 'stop', 'mid', 'duration'])
        candidates: List[Tuple[str, Any]] = []
        filt_sess = pipeline_obj.filtered_sessions.get(global_epoch_name_str, None) if hasattr(pipeline_obj, 'filtered_sessions') else None
        base_sess = getattr(pipeline_obj, 'sess', None)
        pref_norm: str = str(preferred_source).strip().lower()
        attr_order: List[str] = ['replay', 'pbe'] if (pref_norm == 'replay') else ['pbe', 'replay']
        for attr_name in attr_order:
            if filt_sess is not None:
                candidates.append((f'filtered_sessions[{global_epoch_name_str}].{attr_name}', getattr(filt_sess, attr_name, None)))
            if base_sess is not None:
                candidates.append((f'sess.{attr_name}', getattr(base_sess, attr_name, None)))
        ## END for attr_name in attr_order...

        if merged_decoders_res is not None:
            rip_res = getattr(merged_decoders_res, 'all_directional_ripple_filter_epochs_decoder_result', None)
            if rip_res is not None:
                candidates.append(('DirectionalMergedDecoders.filter_epochs', getattr(rip_res, 'filter_epochs', None)))

        for src_label, cand_obj in candidates:
            if cand_obj is None:
                continue
            try:
                cand_df = ensure_dataframe(deepcopy(cand_obj))
            except Exception:
                continue
            if (cand_df is None) or (len(cand_df) == 0):
                continue
            if ('stop' not in cand_df.columns) and ('end' in cand_df.columns):
                cand_df = cand_df.copy()
                cand_df['stop'] = cand_df['end']
            if ('start' not in cand_df.columns) or ('stop' not in cand_df.columns):
                continue
            st_arr = pd.to_numeric(cand_df['start'], errors='coerce').to_numpy(dtype=float)
            en_arr = pd.to_numeric(cand_df['stop'], errors='coerce').to_numpy(dtype=float)
            valid_mask = np.isfinite(st_arr) & np.isfinite(en_arr) & (en_arr > st_arr) & (en_arr > float(t_bound_start)) & (st_arr < float(t_bound_end))
            if not np.any(valid_mask):
                continue
            st_valid = np.maximum(st_arr[valid_mask], float(t_bound_start))
            en_valid = np.minimum(en_arr[valid_mask], float(t_bound_end))
            keep_pos = en_valid > st_valid
            st_valid = st_valid[keep_pos]
            en_valid = en_valid[keep_pos]
            if len(st_valid) == 0:
                continue
            order_idx = np.argsort(st_valid, kind='mergesort')
            st_valid = st_valid[order_idx]
            en_valid = en_valid[order_idx]
            out_df = pd.DataFrame({
                'start': st_valid,
                'stop': en_valid,
                'mid': 0.5 * (st_valid + en_valid),
                'duration': en_valid - st_valid,
            })
            return out_df, src_label
        ## END for src_label, cand_obj in candidates...

        return empty_df, 'none'

    def _subfn_extract_time_bin_edges(time_bin_container, time_window_centers: NDArray) -> NDArray:
        """Return `(n_bins + 1,)` time-bin edges from `time_bin_container.edges` or reconstructed from `time_window_centers`."""
        centers_arr = np.asarray(time_window_centers, dtype=float).reshape(-1)
        n_bins: int = int(len(centers_arr))
        if n_bins == 0:
            return np.zeros((0,), dtype=float)
        raw_edges = getattr(time_bin_container, 'edges', None)
        if raw_edges is not None:
            edges_arr = np.asarray(raw_edges, dtype=float).reshape(-1)
            if len(edges_arr) == (n_bins + 1):
                return edges_arr
        dt: float = float(np.nanmedian(np.diff(centers_arr))) if (n_bins > 1) else 0.025
        half_dt: float = 0.5 * dt
        edges_arr = np.empty((n_bins + 1,), dtype=float)
        edges_arr[:-1] = centers_arr - half_dt
        edges_arr[-1] = centers_arr[-1] + half_dt
        return edges_arr

    def _subfn_prepare_decoder_sorted_spikes(decoders_map: Dict[str, BasePositionDecoder], decoder_names_list: List[str], spikes_df_in: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Sort each decoder's `neuron_IDs` ascending by placefield CoM and precompute chronological spike `(t, y_idx, rgba)` arrays."""
        neuron_ids_lists: List[NDArray] = []
        for a_name in decoder_names_list:
            a_dec = decoders_map.get(a_name, None)
            if (a_dec is not None) and (not is_clusterless_position_decoder(a_dec)) and (getattr(a_dec, 'neuron_IDs', None) is not None):
                neuron_ids_lists.append(np.asarray(a_dec.neuron_IDs, dtype=int))
        ## END for a_name in decoder_names_list...

        all_union_ids: NDArray = np.unique(np.concatenate(neuron_ids_lists)) if (len(neuron_ids_lists) > 0) else np.zeros((0,), dtype=int)
        unit_rgba_map: Dict[int, NDArray] = {}
        if len(all_union_ids) > 1:
            try:
                from pyphoplacecellanalysis.General.Pipeline.Stages.DisplayFunctions.SpikeRasters import build_shared_sorted_neuron_color_maps
                _, _raw_color_map = build_shared_sorted_neuron_color_maps([all_union_ids], return_255_array=False)
                for aclu_id, raw_rgba in _raw_color_map.items():
                    rgba_arr = np.clip(np.asarray(raw_rgba, dtype=float).reshape(-1)[:4], 0.0, 1.0)
                    if len(rgba_arr) < 4:
                        rgba_arr = np.array([rgba_arr[0], rgba_arr[1], rgba_arr[2], 0.92], dtype=float)
                    else:
                        rgba_arr = np.array([rgba_arr[0], rgba_arr[1], rgba_arr[2], 0.92], dtype=float)
                    unit_rgba_map[int(aclu_id)] = rgba_arr
                ## END for aclu_id, raw_rgba in _raw_color_map.items()...

            except Exception:
                unit_rgba_map = {}
        if (len(unit_rgba_map) == 0) and (len(all_union_ids) > 0):
            fallback_cmap = plt.get_cmap('turbo')
            denom: float = float(max(1, len(all_union_ids) - 1))
            for idx_u, aclu_id in enumerate(all_union_ids):
                c_rgba = fallback_cmap(float(idx_u) / denom if (len(all_union_ids) > 1) else 0.5)
                unit_rgba_map[int(aclu_id)] = np.array([c_rgba[0], c_rgba[1], c_rgba[2], 0.92], dtype=float)
            ## END for idx_u, aclu_id in enumerate(all_union_ids)...

        spk_time_col: str = spikes_df_in.spikes.time_variable_name if ((spikes_df_in is not None) and (len(spikes_df_in) > 0)) else 't_rel_seconds'
        if (spikes_df_in is not None) and (len(spikes_df_in) > 0) and (spk_time_col in spikes_df_in.columns) and ('aclu' in spikes_df_in.columns):
            all_spk_t = spikes_df_in[spk_time_col].to_numpy(dtype=float, copy=False)
            all_spk_aclu = spikes_df_in['aclu'].to_numpy(dtype=int, copy=False)
            time_sort_idx = np.argsort(all_spk_t, kind='mergesort')
            all_spk_t = all_spk_t[time_sort_idx]
            all_spk_aclu = all_spk_aclu[time_sort_idx]
        else:
            all_spk_t = np.zeros((0,), dtype=float)
            all_spk_aclu = np.zeros((0,), dtype=int)

        prepared_dict: Dict[str, Dict[str, Any]] = {}
        for a_name in decoder_names_list:
            a_dec = decoders_map.get(a_name, None)
            if (a_dec is None) or is_clusterless_position_decoder(a_dec) or (getattr(a_dec, 'neuron_IDs', None) is None):
                prepared_dict[a_name] = dict(sorted_neuron_ids=np.zeros((0,), dtype=int), n_cells=0, spk_t=np.zeros((0,), dtype=float), spk_y=np.zeros((0,), dtype=float), spk_rgba=np.zeros((0, 4), dtype=float))
                continue
            dec_ids = np.asarray(a_dec.neuron_IDs, dtype=int)
            peak_coms = np.asarray(a_dec.pf.ratemap.peak_tuning_curve_center_of_masses, dtype=float)
            sort_idx = np.argsort(peak_coms, kind='mergesort')
            sorted_ids = dec_ids[sort_idx]
            n_cells: int = int(len(sorted_ids))
            if (n_cells == 0) or (len(all_spk_t) == 0):
                prepared_dict[a_name] = dict(sorted_neuron_ids=sorted_ids, n_cells=n_cells, spk_t=np.zeros((0,), dtype=float), spk_y=np.zeros((0,), dtype=float), spk_rgba=np.zeros((0, 4), dtype=float))
                continue
            in_dec_mask = np.isin(all_spk_aclu, sorted_ids)
            dec_t = all_spk_t[in_dec_mask]
            dec_aclu = all_spk_aclu[in_dec_mask]
            aclu_to_y = {int(aclu_id): float(y_i) for y_i, aclu_id in enumerate(sorted_ids)}
            dec_y = np.array([aclu_to_y[int(a)] for a in dec_aclu], dtype=float) if (len(dec_aclu) > 0) else np.zeros((0,), dtype=float)
            default_rgba = np.array([0.85, 0.85, 0.85, 0.90], dtype=float)
            dec_rgba = np.vstack([unit_rgba_map.get(int(a), default_rgba) for a in dec_aclu]) if (len(dec_aclu) > 0) else np.zeros((0, 4), dtype=float)
            prepared_dict[a_name] = dict(sorted_neuron_ids=sorted_ids, n_cells=n_cells, spk_t=dec_t, spk_y=dec_y, spk_rgba=dec_rgba)
        ## END for a_name in decoder_names_list...

        return prepared_dict

    def _subfn_compute_low_firing_mask_rgba(spikes_df_in: pd.DataFrame, time_bin_container, time_bin_edges: NDArray, min_spikes: int, min_unique_neurons: Optional[int], included_neuron_ids: Optional[NDArray] = None) -> NDArray:
        """Compute `(1, n_bins, 4)` uint8 semi-transparent black RGBA mask for inactive time bins using the decoder's `neuron_IDs`."""
        eff_min_unique: int = int(min_unique_neurons) if (min_unique_neurons is not None) else 1
        sliding_iv = time_bin_container.get_sliding_window_intervals()
        if sliding_iv is not None:
            w_st, w_en = sliding_iv
            n_bins: int = int(len(w_st))
            if (spikes_df_in is None) or (len(spikes_df_in) == 0) or ((included_neuron_ids is not None) and (len(included_neuron_ids) == 0)):
                mask_rgba = np.zeros((1, n_bins, 4), dtype=np.uint8)
                if eff_min_unique > 0:
                    mask_rgba[0, :, :] = [0, 0, 0, 200]
            else:
                _counts, _units, (_is_active, _inactive_mask, mask_rgba) = spikes_df_in.spikes.compute_unit_time_binned_spike_counts_and_mask_from_window_intervals(window_start_edges=w_st, window_stop_edges=w_en, included_neuron_ids=included_neuron_ids, min_num_spikes_per_bin_to_be_considered_active=min_spikes, min_num_unique_active_neurons_per_time_bin=eff_min_unique)
        else:
            n_bins = max(0, int(len(time_bin_edges)) - 1)
            if (spikes_df_in is None) or (len(spikes_df_in) == 0) or ((included_neuron_ids is not None) and (len(included_neuron_ids) == 0)):
                mask_rgba = np.zeros((1, n_bins, 4), dtype=np.uint8)
                if eff_min_unique > 0:
                    mask_rgba[0, :, :] = [0, 0, 0, 200]
            else:
                _counts, _units, (_is_active, _inactive_mask, mask_rgba) = spikes_df_in.spikes.compute_unit_time_binned_spike_counts_and_mask(time_bin_edges=time_bin_edges, included_neuron_ids=included_neuron_ids, min_num_spikes_per_bin_to_be_considered_active=min_spikes, min_num_unique_active_neurons_per_time_bin=eff_min_unique)
        return mask_rgba

    def _subfn_draw_lap_gt_boxes_and_non_gt_dimming(ax_post, ax_rast, laps_gt_df: pd.DataFrame, decoder_name_str: str, chunk_t0: float, chunk_t1: float, post_ylim: Tuple[float, float], rast_ylim: Tuple[float, float], non_gt_dim_alpha: float = 0.25) -> None:
        """Draw `limegreen` GT rectangles on `[lap_start, lap_stop]` for matching `truth_decoder_name` laps and subtle dimming on non-GT laps."""
        if (laps_gt_df is None) or (len(laps_gt_df) == 0):
            return
        starts_arr = laps_gt_df['start'].to_numpy(dtype=float)
        stops_arr = laps_gt_df['stop'].to_numpy(dtype=float)
        truth_arr = laps_gt_df['truth_decoder_name'].astype(str).to_numpy()
        lap_ids_arr = laps_gt_df['lap_id'].to_numpy() if ('lap_id' in laps_gt_df.columns) else (np.arange(len(laps_gt_df), dtype=int) + 1)
        overlap_idxs = np.flatnonzero((stops_arr > float(chunk_t0)) & (starts_arr < float(chunk_t1)))
        post_y0, post_y1 = float(post_ylim[0]), float(post_ylim[1])
        post_yspan: float = post_y1 - post_y0
        post_ypad: float = 0.012 * post_yspan
        rast_y0, rast_y1 = float(rast_ylim[0]), float(rast_ylim[1])
        rast_yspan: float = rast_y1 - rast_y0
        rast_ypad: float = 0.012 * rast_yspan
        for idx_l in overlap_idxs:
            lap_st: float = float(starts_arr[idx_l])
            lap_en: float = float(stops_arr[idx_l])
            lap_dur: float = lap_en - lap_st
            if lap_dur <= 0.0:
                continue
            is_gt: bool = (str(truth_arr[idx_l]) == str(decoder_name_str))
            if is_gt:
                ax_post.add_patch(Rectangle((lap_st, post_y0 + post_ypad), lap_dur, max(post_yspan - (2.0 * post_ypad), 1e-6), fill=False, edgecolor='limegreen', linewidth=2.4, zorder=25.0, clip_on=True))
                ax_rast.add_patch(Rectangle((lap_st, rast_y0 + rast_ypad), lap_dur, max(rast_yspan - (2.0 * rast_ypad), 1e-6), fill=False, edgecolor='limegreen', linewidth=1.8, zorder=25.0, clip_on=True))
                lap_mid: float = 0.5 * (lap_st + lap_en)
                if (lap_mid >= float(chunk_t0)) and (lap_mid < float(chunk_t1)):
                    ax_post.text(lap_mid, post_y1 + (0.048 * post_yspan), f'Lap {lap_ids_arr[idx_l]}', ha='center', va='bottom', fontsize=6.5, fontweight='bold', color='#15803d', clip_on=False, zorder=30.0)
            elif non_gt_dim_alpha > 0.0:
                ax_post.add_patch(Rectangle((lap_st, post_y0), lap_dur, post_yspan, facecolor=(0.12, 0.05, 0.18, float(non_gt_dim_alpha)), edgecolor='none', zorder=12.0, clip_on=True))
                ax_rast.add_patch(Rectangle((lap_st, rast_y0), lap_dur, rast_yspan, facecolor=(0.08, 0.05, 0.12, float(0.65 * non_gt_dim_alpha)), edgecolor='none', zorder=12.0, clip_on=True))
        ## END for idx_l in overlap_idxs...

    def _subfn_draw_pbe_indicators_on_decoder_pair(ax_post, ax_rast, pbe_df: pd.DataFrame, chunk_t0: float, chunk_t1: float, post_ylim: Tuple[float, float], rast_ylim: Tuple[float, float]) -> None:
        """Draw non-occluding outward top vernier ticks + micro-carets above `ax_post` and under-spike magenta glow ribbons on `ax_rast`."""
        if (pbe_df is None) or (len(pbe_df) == 0):
            return
        st_all = pbe_df['start'].to_numpy(dtype=float)
        en_all = pbe_df['stop'].to_numpy(dtype=float)
        mid_all = pbe_df['mid'].to_numpy(dtype=float)
        ov_mask = (en_all > float(chunk_t0)) & (st_all < float(chunk_t1))
        if not np.any(ov_mask):
            return
        st_ov = np.clip(st_all[ov_mask], float(chunk_t0), float(chunk_t1))
        en_ov = np.clip(en_all[ov_mask], float(chunk_t0), float(chunk_t1))
        mid_ov = mid_all[ov_mask]

        ## 1) Under-spike vertical glow ribbons on dark `ax_rast` (`zorder < 5.0` so unit spikes render crisply on top):
        rast_y0, rast_y1 = float(rast_ylim[0]), float(rast_ylim[1])
        quads = np.empty((len(st_ov), 4, 2), dtype=float)
        quads[:, 0, 0] = st_ov
        quads[:, 0, 1] = rast_y0
        quads[:, 1, 0] = en_ov
        quads[:, 1, 1] = rast_y0
        quads[:, 2, 0] = en_ov
        quads[:, 2, 1] = rast_y1
        quads[:, 3, 0] = st_ov
        quads[:, 3, 1] = rast_y1
        ax_rast.add_collection(PolyCollection(quads, facecolors=(1.0, 0.18, 0.68, 0.24), edgecolors='none', zorder=3.2))

        in_chunk_mid = (mid_ov >= float(chunk_t0)) & (mid_ov <= float(chunk_t1))
        if np.any(in_chunk_mid):
            mids_in = mid_ov[in_chunk_mid]
            rast_hairlines = np.empty((len(mids_in), 2, 2), dtype=float)
            rast_hairlines[:, 0, 0] = mids_in
            rast_hairlines[:, 1, 0] = mids_in
            rast_hairlines[:, 0, 1] = rast_y0
            rast_hairlines[:, 1, 1] = rast_y1
            ax_rast.add_collection(LineCollection(rast_hairlines, colors=[(1.0, 0.24, 0.72, 0.40)], linewidths=1.0, zorder=3.4))

            ## 2) Outward top vernier ticks + downward micro-carets above `ax_post` (zero occlusion of posterior spatial bins):
            post_y0, post_y1 = float(post_ylim[0]), float(post_ylim[1])
            post_yspan: float = post_y1 - post_y0
            tick_y0: float = post_y1 + (0.005 * post_yspan)
            tick_y1: float = post_y1 + (0.038 * post_yspan)
            caret_y: float = post_y1 + (0.042 * post_yspan)
            post_ticks = np.empty((len(mids_in), 2, 2), dtype=float)
            post_ticks[:, 0, 0] = mids_in
            post_ticks[:, 1, 0] = mids_in
            post_ticks[:, 0, 1] = tick_y0
            post_ticks[:, 1, 1] = tick_y1
            lc_ticks = LineCollection(post_ticks, colors=pbe_accent_color, linewidths=1.0, clip_on=False, zorder=28.0)
            ax_post.add_collection(lc_ticks)
            ax_post.scatter(mids_in, np.full_like(mids_in, caret_y), marker='v', s=5.8, c=pbe_accent_color, edgecolors='none', clip_on=False, zorder=29.0)

    def _subfn_draw_pbe_barcode_strip(ax_pbe, ax_ctx, pbe_df: pd.DataFrame, chunk_t0: float, chunk_t1: float) -> None:
        """Render dedicated dark oscilloscope-style PBE stem-and-pin barcode strip + top vernier ticks on `ax_ctx`."""
        ax_pbe.set_facecolor('#14161f')
        ax_pbe.axhline(0.50, color='#2d3246', linewidth=0.5, linestyle=':', zorder=1.0)
        if (pbe_df is None) or (len(pbe_df) == 0):
            return
        st_all = pbe_df['start'].to_numpy(dtype=float)
        en_all = pbe_df['stop'].to_numpy(dtype=float)
        mid_all = pbe_df['mid'].to_numpy(dtype=float)
        dur_all = pbe_df['duration'].to_numpy(dtype=float)
        ov_mask = (en_all > float(chunk_t0)) & (st_all < float(chunk_t1))
        if not np.any(ov_mask):
            return
        st_ov = np.clip(st_all[ov_mask], float(chunk_t0), float(chunk_t1))
        en_ov = np.clip(en_all[ov_mask], float(chunk_t0), float(chunk_t1))
        mid_ov = mid_all[ov_mask]
        dur_ov = dur_all[ov_mask]
        ## Gentle duration-scaled stem heights (`[0.42, 0.90]` across `40..300ms`) so bursty PBE pinheads stagger cleanly:
        h_ov = 0.42 + (0.48 * np.clip((dur_ov - 0.040) / 0.260, 0.0, 1.0))

        quads = np.empty((len(st_ov), 4, 2), dtype=float)
        quads[:, 0, 0] = st_ov
        quads[:, 0, 1] = 0.0
        quads[:, 1, 0] = en_ov
        quads[:, 1, 1] = 0.0
        quads[:, 2, 0] = en_ov
        quads[:, 2, 1] = h_ov
        quads[:, 3, 0] = st_ov
        quads[:, 3, 1] = h_ov
        ax_pbe.add_collection(PolyCollection(quads, facecolors=(1.0, 0.18, 0.68, 0.45), edgecolors='none', zorder=4.0))

        in_chunk_mid = (mid_ov >= float(chunk_t0)) & (mid_ov <= float(chunk_t1))
        if np.any(in_chunk_mid):
            mids_in = mid_ov[in_chunk_mid]
            h_in = h_ov[in_chunk_mid]
            stems = np.empty((len(mids_in), 2, 2), dtype=float)
            stems[:, 0, 0] = mids_in
            stems[:, 1, 0] = mids_in
            stems[:, 0, 1] = 0.0
            stems[:, 1, 1] = h_in
            ax_pbe.add_collection(LineCollection(stems, colors=pbe_bar_color, linewidths=1.25, zorder=6.0))
            ax_pbe.scatter(mids_in, h_in, s=8.5, c='#ff9ef0', edgecolors=pbe_bar_color, linewidths=0.55, zorder=8.0)

            ## Outward top vernier ticks on `ax_ctx` linking each PBE stem into the 75ms Track ID marginal:
            ctx_ticks = np.empty((len(mids_in), 2, 2), dtype=float)
            ctx_ticks[:, 0, 0] = mids_in
            ctx_ticks[:, 1, 0] = mids_in
            ctx_ticks[:, 0, 1] = 2.01
            ctx_ticks[:, 1, 1] = 2.13
            ax_ctx.add_collection(LineCollection(ctx_ticks, colors=pbe_accent_color, linewidths=1.0, clip_on=False, zorder=25.0))


    def _subfn_align_posterior_pos_rows(post_mat: NDArray, n_pos_target: int) -> NDArray:
        """Crop/pad posterior rows to `n_pos_target` (pad with NaN at the end if short)."""
        arr = np.asarray(post_mat, dtype=float)
        if arr.ndim != 2:
            return np.full((int(n_pos_target), 0), np.nan, dtype=float)
        n_pos, n_t = int(arr.shape[0]), int(arr.shape[1])
        if n_pos == int(n_pos_target):
            return arr
        out = np.full((int(n_pos_target), n_t), np.nan, dtype=float)
        n_copy = int(min(n_pos, int(n_pos_target)))
        if n_copy > 0:
            out[:n_copy, :] = arr[:n_copy, :]
        return out


    def _subfn_event_joint_soft_occupancy_seconds(posts_by_decoder: Dict[str, Optional[NDArray]], decoder_names_list: List[str], time_bin_size: float, n_pos_target: int) -> Optional[NDArray]:
        """Joint soft occupancy seconds stacked as `(4*n_pos, n_t)` (decoder bands bottom→top = decoder_names_list order).

        Normalize stacked 1D posteriors to P(x,d|t) over (decoder, pos), keep decoder-split leaves, scale by dt.
        """
        mats: List[NDArray] = []
        n_t_common: Optional[int] = None
        for dn in decoder_names_list:
            post_mat = posts_by_decoder.get(dn, None)
            if (post_mat is None) or (np.size(post_mat) == 0):
                return None
            aligned = _subfn_align_posterior_pos_rows(post_mat, n_pos_target=int(n_pos_target))
            if aligned.shape[1] <= 0:
                return None
            if n_t_common is None:
                n_t_common = int(aligned.shape[1])
            else:
                n_t_common = int(min(n_t_common, int(aligned.shape[1])))
            mats.append(aligned)
        ## END for dn in decoder_names_list...

        if (n_t_common is None) or (n_t_common <= 0) or (len(mats) != len(decoder_names_list)):
            return None
        stack = np.stack([m[:, :n_t_common] for m in mats], axis=0)  # (n_decoders, n_pos, n_t)
        joint_denom = np.nansum(stack, axis=(0, 1), keepdims=True)
        joint_denom = np.where(joint_denom == 0, np.nan, joint_denom)
        joint = stack / joint_denom
        soft_seconds = np.where(np.isfinite(joint), joint, 0.0) * float(time_bin_size)  # (n_decoders, n_pos, n_t)
        ## Stack decoder bands for imshow (same convention as pseudo2D raw: first decoder at bottom with origin='lower'):
        return np.concatenate([soft_seconds[di, :, :] for di in range(soft_seconds.shape[0])], axis=0)


    def _subfn_resolve_track_boundary_positions(pipeline_obj, platform_side_length: float) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[Tuple[float, float, float, float]]]:
        """(long_notable_x, short_notable_x) 4-tuples in cm via the existing track_shape_drawing `resolve_1D_track_boundary_x_positions`; (None, None) if unavailable."""
        try:
            long_xs, short_xs = resolve_1D_track_boundary_x_positions(sess_config=pipeline_obj.sess.config, platform_side_length=float(platform_side_length))
            if (long_xs is None) and (short_xs is None):
                print('WARN: resolve_1D_track_boundary_x_positions returned (None, None); skipping track endcap overlays.', flush=True)
            return long_xs, short_xs
        except Exception as endcap_err:
            print(f'WARN: track boundary positions resolve failed ({endcap_err}); skipping track endcap overlays.', flush=True)
            return None, None


    def _subfn_draw_track_endcap_overlay(ax, notable_x_by_track: Dict[str, Optional[Tuple[float, float, float, float]]], track_key: str, xbin_edges: NDArray, band_y0: float, band_y1: float) -> None:
        """Track endcap indicator lines for one band of the vertically stacked pseudo-y position axis (bottom→top bands: long, long, short, short).

        Delegates to the existing `perform_add_1D_track_bounds_lines(..., is_vertical=False)` (dashed platform-bound hlines, standard long/short colors);
        notable cm positions are pre-mapped from `xbin_edges` cm-space onto `[band_y0, band_y1]` (identity for the native-cm posterior rows).
        """
        notable_xs = notable_x_by_track.get(track_key, None)
        if notable_xs is None:
            return
        edges = np.asarray(xbin_edges, dtype=float).reshape(-1)
        cm0, cm1 = float(edges[0]), float(edges[-1])
        cm_span: float = float(max(cm1 - cm0, 1e-9))
        band_span: float = float(band_y1) - float(band_y0)
        mapped_xs: Tuple[float, float, float, float] = tuple(float(band_y0) + ((float(v) - cm0) / cm_span) * band_span for v in notable_xs)
        long_lc, short_lc = perform_add_1D_track_bounds_lines(long_notable_x_platform_positions=mapped_xs if (track_key == 'long') else None,
                                                              short_notable_x_platform_positions=mapped_xs if (track_key == 'short') else None,
                                                              ax=ax, is_vertical=False, include_labels=False,
                                                             long_override_kwargs=dict(edgecolor='#0099FFAA'), short_override_kwargs=dict(edgecolor='#F51616AA'), ## lighter colors
                                                            )
        for lc in (long_lc, short_lc):
            if lc is not None:
                lc.set_linewidths(np.asarray(lc.get_linewidths(), dtype=float) * 0.5) # default is 1.0, this sets it to 0.5
                lc.set_zorder(3.5)  # default zorder=-98 would hide the lines behind the opaque imshow heatmaps (zorder=2.0)
                lc.set_alpha(0.8)
        ## END for lc in (long_lc, short_lc)...


    def _subfn_cumsum_seconds_with_delta_reset(soft_mat: Optional[NDArray], t_centers: NDArray, reset_t: Optional[float] = 0.0) -> Tuple[Optional[NDArray], Optional[int], float]:
        """Running nancumsum along time with accumulator zeroed at first bin center >= `reset_t`; returns `(cum_mat, reset_bin_idx, vmax)`."""
        if (soft_mat is None) or (np.size(soft_mat) == 0) or (soft_mat.ndim != 2) or (soft_mat.shape[1] <= 0):
            return None, None, 0.0
        soft_arr = np.asarray(soft_mat, dtype=float)
        centers = np.asarray(t_centers, dtype=float).reshape(-1)
        n_t: int = int(min(soft_arr.shape[1], len(centers))) if (len(centers) > 0) else int(soft_arr.shape[1])
        if n_t <= 0:
            return None, None, 0.0
        soft_arr = soft_arr[:, :n_t]
        centers = centers[:n_t] if (len(centers) >= n_t) else centers
        reset_bin_idx: Optional[int] = None
        if (reset_t is not None) and np.isfinite(float(reset_t)) and (len(centers) == n_t):
            reset_bin_idx = int(np.searchsorted(centers, float(reset_t), side='left'))
            if reset_bin_idx >= n_t:
                reset_bin_idx = None
        if (reset_bin_idx is None) or (reset_bin_idx <= 0):
            cum_mat = np.nancumsum(np.where(np.isfinite(soft_arr), soft_arr, 0.0), axis=1)
        else:
            pre = soft_arr[:, :reset_bin_idx]
            post = soft_arr[:, reset_bin_idx:]
            cum_pre = np.nancumsum(np.where(np.isfinite(pre), pre, 0.0), axis=1)
            cum_post = np.nancumsum(np.where(np.isfinite(post), post, 0.0), axis=1)
            cum_mat = np.concatenate([cum_pre, cum_post], axis=1)
        vmax: float = float(np.nanmax(cum_mat)) if np.size(cum_mat) > 0 else 0.0
        return cum_mat, reset_bin_idx, vmax


    def _subfn_render_time_chunk_figure(chunk_idx: int, total_chunks: int, c_t0: float, c_t1: float) -> Image.Image:
        """Render one contiguous `[c_t0, c_t1]` horizontal slice across all tracks with exact fixed vertical geometry."""
        is_first_chunk: bool = (chunk_idx == 0)
        is_last_chunk: bool = (chunk_idx == (total_chunks - 1))
        data_w_in: float = max((c_t1 - c_t0) * eff_inches_per_sec, 1.5)
        left_pad_in: float = 1.25 if is_first_chunk else 0.0
        right_pad_in: float = 0.35 if is_last_chunk else 0.0
        fig_w_in: float = left_pad_in + data_w_in + right_pad_in
        fig_h_in: float = float(eff_figsize_height)

        fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=int(dpi), facecolor='white')
        ## Base 4x (posterior=2.2, raster=1.5) rows; optional PBE barcode; optional cum ctx + soft occ; bottom 75ms Track ID:
        gs_height_ratios: List[float] = [
            2.2, 1.5, 0.32,
            2.2, 1.5, 0.32,
            2.2, 1.5, 0.32,
            2.2, 1.5, 0.28,
        ]
        slot_pbe: Optional[int] = None
        if eff_show_pbes:
            slot_pbe = len(gs_height_ratios)
            gs_height_ratios.extend([0.60, 0.14])
        slot_cum_ctx: Optional[int] = None
        slot_occ: Optional[int] = None
        if eff_show_cum_tracks:
            slot_cum_ctx = len(gs_height_ratios)
            gs_height_ratios.extend([1.1, 0.14])
            slot_occ = len(gs_height_ratios)
            gs_height_ratios.extend([2.8, 0.14])
        slot_ctx: int = len(gs_height_ratios)
        gs_height_ratios.append(1.1)
        gs_left_frac: float = left_pad_in / fig_w_in
        gs_right_frac: float = (fig_w_in - right_pad_in) / fig_w_in
        gs_top_frac: float = 0.952
        gs_bottom_frac: float = 0.048
        gs = GridSpec(nrows=len(gs_height_ratios), ncols=1, figure=fig, height_ratios=gs_height_ratios, hspace=0.03,
                      left=gs_left_frac, right=gs_right_frac, top=gs_top_frac, bottom=gs_bottom_frac)

        ## Slice measured position once for `[c_t0, c_t1]` (with 1-sample overhang so lines reach exact chunk edges):
        p_i0: int = max(0, int(np.searchsorted(pos_t_all, c_t0, side='left')) - 1)
        p_i1: int = min(len(pos_t_all), int(np.searchsorted(pos_t_all, c_t1, side='right')) + 1)
        chunk_pos_t = pos_t_all[p_i0:p_i1]
        chunk_pos_y = pos_y_all[p_i0:p_i1]

        for dec_i, a_name in enumerate(decoder_names):
            slot_post: int = dec_i * 3
            slot_rast: int = slot_post + 1
            ax_post = fig.add_subplot(gs[slot_post, 0])
            ax_rast = fig.add_subplot(gs[slot_rast, 0])
            ax_post.set_facecolor('black')
            ax_rast.set_facecolor(raster_bg_color)

            dec_info = continuous_4dec_data[a_name]
            t_edges_d: NDArray = dec_info['t_edges']
            post_mat_d: NDArray = dec_info['posterior']
            xbin_d: NDArray = dec_info['xbin']
            low_rgba_d: Optional[NDArray] = dec_info['low_firing_rgba']
            post_ylim = (float(xbin_d[0]), float(xbin_d[-1]))

            n_bins_d: int = int(post_mat_d.shape[1])
            if (n_bins_d > 0) and (len(t_edges_d) == (n_bins_d + 1)):
                b0: int = max(0, int(np.searchsorted(t_edges_d, c_t0, side='right')) - 1)
                b1: int = min(n_bins_d, int(np.searchsorted(t_edges_d, c_t1, side='left')) + 1)
                if b1 > b0:
                    sub_ext = (float(t_edges_d[b0]), float(t_edges_d[b1]), post_ylim[0], post_ylim[1])
                    ax_post.imshow(post_mat_d[:, b0:b1], origin='lower', aspect='auto', interpolation='nearest', cmap=posterior_cmap, vmin=float(posterior_masking_value), vmax=1.0, extent=sub_ext, animated=False, zorder=2.0)
                    if (low_rgba_d is not None) and (low_rgba_d.shape[1] == n_bins_d):
                        ax_post.imshow(low_rgba_d[:, b0:b1, :], origin='lower', aspect='auto', interpolation='nearest', extent=sub_ext, animated=False, zorder=11.0)

            if len(chunk_pos_t) > 0:
                ax_post.plot(chunk_pos_t, chunk_pos_y, color=measured_line_color, alpha=measured_line_alpha, linewidth=measured_line_linewidth, zorder=13.0)

            ## Sorted spike raster for `a_name`:
            rast_info = sorted_rasters_data[a_name]
            n_cells_d: int = int(rast_info['n_cells'])
            rast_ylim = (-0.5, float(max(n_cells_d, 1)) - 0.5)
            spk_t_d: NDArray = rast_info['spk_t']
            if (n_cells_d > 0) and (len(spk_t_d) > 0):
                s0: int = int(np.searchsorted(spk_t_d, c_t0, side='left'))
                s1: int = int(np.searchsorted(spk_t_d, c_t1, side='right'))
                if s1 > s0:
                    sub_t = spk_t_d[s0:s1]
                    sub_y = rast_info['spk_y'][s0:s1]
                    sub_rgba = rast_info['spk_rgba'][s0:s1]
                    segs = np.empty((len(sub_t), 2, 2), dtype=float)
                    segs[:, 0, 0] = sub_t
                    segs[:, 1, 0] = sub_t
                    segs[:, 0, 1] = sub_y - 0.42
                    segs[:, 1, 1] = sub_y + 0.42
                    lc = LineCollection(segs, colors=sub_rgba, linewidths=0.72, zorder=5.0)
                    ax_rast.add_collection(lc)
            if (low_rgba_d is not None) and (n_bins_d > 0) and (len(t_edges_d) == (n_bins_d + 1)):
                b0_r: int = max(0, int(np.searchsorted(t_edges_d, c_t0, side='right')) - 1)
                b1_r: int = min(n_bins_d, int(np.searchsorted(t_edges_d, c_t1, side='left')) + 1)
                if b1_r > b0_r:
                    rast_mask = low_rgba_d[:, b0_r:b1_r, :].copy()
                    rast_mask[:, :, 3] = (rast_mask[:, :, 3].astype(float) * 0.55).astype(np.uint8)
                    ax_rast.imshow(rast_mask, origin='lower', aspect='auto', interpolation='nearest', extent=(float(t_edges_d[b0_r]), float(t_edges_d[b1_r]), rast_ylim[0], rast_ylim[1]), animated=False, zorder=8.0)

            ax_post.set_xlim(c_t0, c_t1)
            ax_post.set_ylim(*post_ylim)
            ax_rast.set_xlim(c_t0, c_t1)
            ax_rast.set_ylim(*rast_ylim)
            ## Track endcap overlays on each 1D posterior band (native cm y-axis):
            if (long_notable_xs is not None) or (short_notable_xs is not None):
                track_key: str = 'short' if str(a_name).startswith('short') else 'long'
                _subfn_draw_track_endcap_overlay(ax_post, notable_x_by_track, track_key, xbin_d, band_y0=post_ylim[0], band_y1=post_ylim[1])

            ## GT green boxes + non-GT lap dimming on both posterior and paired raster:
            _subfn_draw_lap_gt_boxes_and_non_gt_dimming(ax_post=ax_post, ax_rast=ax_rast, laps_gt_df=laps_gt_df, decoder_name_str=a_name, chunk_t0=c_t0, chunk_t1=c_t1, post_ylim=post_ylim, rast_ylim=rast_ylim, non_gt_dim_alpha=non_gt_lap_dim_alpha)
            if eff_show_pbes:
                _subfn_draw_pbe_indicators_on_decoder_pair(ax_post=ax_post, ax_rast=ax_rast, pbe_df=pbe_epochs_df, chunk_t0=c_t0, chunk_t1=c_t1, post_ylim=post_ylim, rast_ylim=rast_ylim)

            ax_post.xaxis.set_major_locator(MultipleLocator(major_tick_step))
            ax_rast.xaxis.set_major_locator(MultipleLocator(major_tick_step))
            ax_post.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            ax_rast.tick_params(axis='x', which='both', bottom=False, labelbottom=False)

            if is_first_chunk:
                pub_dec_label: str = _subfn_format_publication_decoder_label(a_name)
                ax_post.set_ylabel(f'{pub_dec_label}\nPos. (cm)', fontsize=8.5, fontweight='bold')
                ax_post.tick_params(axis='y', labelsize=7)
                ax_rast.set_ylabel(f'{pub_dec_label}\nUnits ({n_cells_d})', fontsize=7.5)
                ax_rast.tick_params(axis='y', labelsize=6.5)
            else:
                ax_post.tick_params(axis='y', left=False, labelleft=False)
                ax_rast.tick_params(axis='y', left=False, labelleft=False)
                ax_post.spines['left'].set_visible(False)
                ax_rast.spines['left'].set_visible(False)
            if not is_last_chunk:
                ax_post.spines['right'].set_visible(False)
                ax_rast.spines['right'].set_visible(False)
        ## END for dec_i, a_name in enumerate(decoder_names)...

        ## Optional running-cumulative 4-context / joint soft occupancy panels (all continuous decoded bins; reset at Δt):
        if eff_show_cum_tracks and (slot_cum_ctx is not None) and (slot_occ is not None) and ((cum_context_seconds is not None) or (cum_soft_occ_seconds is not None)):
            pos_t_edges_ref: NDArray = continuous_4dec_data[decoder_names[0]]['t_edges']
            n_pos_bins_ref: int = int(cum_soft_occ_seconds.shape[1]) if (cum_soft_occ_seconds is not None) else int(cum_context_seconds.shape[1])
            pb0: int = max(0, int(np.searchsorted(pos_t_edges_ref, c_t0, side='right')) - 1)
            pb1: int = min(n_pos_bins_ref, int(np.searchsorted(pos_t_edges_ref, c_t1, side='left')) + 1)
            if (pb1 > pb0) and (len(pos_t_edges_ref) >= (n_pos_bins_ref + 1)):
                if cum_context_seconds is not None:
                    cum_ext = (float(pos_t_edges_ref[pb0]), float(pos_t_edges_ref[pb1]), 0.0, 4.0)
                    ax_cum_ctx = fig.add_subplot(gs[slot_cum_ctx, 0])
                    ax_cum_ctx.set_facecolor('black')
                    ax_cum_ctx.imshow(cum_context_seconds[:, pb0:pb1], origin='lower', aspect='auto', interpolation='nearest', cmap=occupancy_cmap, vmin=0.0, vmax=float(max(context_cum_vmax, 1e-9)), extent=cum_ext, animated=False, zorder=2.0)
                    for yi in (1.0, 2.0, 3.0):
                        ax_cum_ctx.axhline(yi, color='white', linewidth=0.7, alpha=0.65, zorder=8.0)
                    ## END for yi in (1.0, 2.0, 3.0)...

                    ax_cum_ctx.set_xlim(c_t0, c_t1)
                    ax_cum_ctx.set_ylim(0.0, 4.0)
                    ax_cum_ctx.xaxis.set_major_locator(MultipleLocator(major_tick_step))
                    ax_cum_ctx.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
                    if is_first_chunk:
                        ax_cum_ctx.set_ylabel('Cum. context\n(s; 4-way)', fontsize=7.5, fontweight='bold')
                        ax_cum_ctx.set_yticks([0.5, 1.5, 2.5, 3.5])
                        ax_cum_ctx.set_yticklabels([r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$'], fontsize=6.5, fontweight='bold', color='white')
                        ax_cum_ctx.tick_params(axis='y', colors='white', labelsize=6.5)
                    else:
                        ax_cum_ctx.tick_params(axis='y', left=False, labelleft=False)
                        ax_cum_ctx.spines['left'].set_visible(False)
                    if not is_last_chunk:
                        ax_cum_ctx.spines['right'].set_visible(False)

                if cum_soft_occ_seconds is not None:
                    ax_occ = fig.add_subplot(gs[slot_occ, 0])
                    ax_occ.set_facecolor('black')
                    n_occ_pos_local: int = int(max(1, int(occ_n_pos)))
                    n_occ_dec_local: int = int(len(decoder_names))
                    occ_ylim = (0.0, float(n_occ_dec_local * n_occ_pos_local))
                    occ_ext = (float(pos_t_edges_ref[pb0]), float(pos_t_edges_ref[pb1]), 0.0, float(cum_soft_occ_seconds.shape[0]))
                    ax_occ.imshow(cum_soft_occ_seconds[:, pb0:pb1], origin='lower', aspect='auto', interpolation='nearest', cmap=occupancy_cmap, vmin=0.0, vmax=float(max(occupancy_cum_vmax, 1e-9)), extent=occ_ext, animated=False, zorder=2.0)
                    for ci in range(1, n_occ_dec_local):
                        ax_occ.axhline(float(ci * n_occ_pos_local), color='white', linewidth=0.7, alpha=0.65, zorder=8.0)
                    ## END for ci in range(1, n_occ_dec_local)...

                    ax_occ.set_xlim(c_t0, c_t1)
                    ax_occ.set_ylim(*occ_ylim)
                    ## Track endcap overlays per decoder band (bottom→top: long_LR, long_RL, short_LR, short_RL):
                    if (long_notable_xs is not None) or (short_notable_xs is not None):
                        for occ_di, occ_name in enumerate(decoder_names):
                            occ_track_key: str = 'short' if str(occ_name).startswith('short') else 'long'
                            _subfn_draw_track_endcap_overlay(ax_occ, notable_x_by_track, occ_track_key, continuous_4dec_data[decoder_names[0]]['xbin'], band_y0=float(occ_di * n_occ_pos_local), band_y1=float((occ_di + 1) * n_occ_pos_local))
                        ## END for occ_di, occ_name in enumerate(decoder_names)...

                    ax_occ.xaxis.set_major_locator(MultipleLocator(major_tick_step))
                    ax_occ.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
                    if is_first_chunk:
                        ax_occ.set_ylabel('Cum. soft occ.\n(s; 4-dec joint)', fontsize=7.5, fontweight='bold')
                        ax_occ.tick_params(axis='y', left=False, labelleft=False)
                        try:
                            PlottingHelpers.helper_matplotlib_add_pseudo2D_marginal_labels(ax_occ, y_bin_labels=[r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$'], enable_draw_decoder_colored_lines=False, should_use_ax_fraction_positioning=True,
                                                                                          additional_label_kwargs=dict(color='white', fontsize=7.0, fontweight='bold', alpha=1.0))
                        except Exception:
                            for _yi, _lab in zip([0.5 * n_occ_pos_local, 1.5 * n_occ_pos_local, 2.5 * n_occ_pos_local, 3.5 * n_occ_pos_local], [r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$']):
                                ax_occ.annotate(_lab, (0.01, _yi), xycoords=('axes fraction', 'data'), color='white', fontsize=7.0, fontweight='bold', va='center', ha='left', zorder=40.0)
                            ## END for _yi, _lab in zip(...)...

                    else:
                        ax_occ.tick_params(axis='y', left=False, labelleft=False)
                        ax_occ.spines['left'].set_visible(False)
                    if not is_last_chunk:
                        ax_occ.spines['right'].set_visible(False)

        ## Bottom row (`slot_ctx`): 75ms continuous `track_ID` marginal (`Long` vs `Short`, orange cmap), plus optional `PBEs` stem-and-pin barcode strip (`slot_pbe`):
        ax_ctx = fig.add_subplot(gs[slot_ctx, 0])
        ax_ctx.set_facecolor('white')
        n_ctx_bins: int = int(track_id_marginal_2d.shape[1])
        if (n_ctx_bins > 0) and (len(ctx_t_edges) == (n_ctx_bins + 1)):
            cb0: int = max(0, int(np.searchsorted(ctx_t_edges, c_t0, side='right')) - 1)
            cb1: int = min(n_ctx_bins, int(np.searchsorted(ctx_t_edges, c_t1, side='left')) + 1)
            if cb1 > cb0:
                ax_ctx.imshow(track_id_marginal_2d[:, cb0:cb1], origin='lower', aspect='auto', interpolation='nearest', cmap=context_cmap, vmin=0.0, vmax=1.0, extent=(float(ctx_t_edges[cb0]), float(ctx_t_edges[cb1]), 0.0, 2.0), animated=False, zorder=2.0)
        ax_ctx.axhline(1.0, color='black', linewidth=0.9, alpha=0.65, zorder=10.0)
        ax_ctx.set_xlim(c_t0, c_t1)
        ax_ctx.set_ylim(0.0, 2.0)
        ax_ctx.xaxis.set_major_locator(MultipleLocator(major_tick_step))
        ax_ctx.xaxis.set_minor_locator(MultipleLocator(minor_tick_step))
        ax_ctx.tick_params(axis='x', which='major', labelsize=7.5)

        if (slot_pbe is not None) and eff_show_pbes:
            ax_pbe = fig.add_subplot(gs[slot_pbe, 0])
            _subfn_draw_pbe_barcode_strip(ax_pbe=ax_pbe, ax_ctx=ax_ctx, pbe_df=pbe_epochs_df, chunk_t0=c_t0, chunk_t1=c_t1)
            ax_pbe.set_xlim(c_t0, c_t1)
            ax_pbe.set_ylim(0.0, 1.05)
            ax_pbe.xaxis.set_major_locator(MultipleLocator(major_tick_step))
            ax_pbe.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            ax_pbe.set_yticks([])
            if is_first_chunk:
                ax_pbe.set_ylabel(f'PBEs\n(n={n_total_pbes})', fontsize=7.8, fontweight='bold', color='#be185d')
            else:
                ax_pbe.spines['left'].set_visible(False)
            if not is_last_chunk:
                ax_pbe.spines['right'].set_visible(False)

        ## Prominent full-height vertical bar at `delta_t` (`plot_t_delta == 0.0` on `delta_relative_t` axis):
        if (plot_t_delta is not None) and (c_t0 <= float(plot_t_delta) <= c_t1):
            delta_x_fig: float = gs_left_frac + ((float(plot_t_delta) - c_t0) / max(c_t1 - c_t0, 1e-9)) * (gs_right_frac - gs_left_frac)
            delta_bar_line = Line2D(
                [delta_x_fig, delta_x_fig],
                [gs_bottom_frac, gs_top_frac],
                transform=fig.transFigure,
                color='#000000',
                linewidth=4.5,
                solid_capstyle='butt',
                zorder=100.0,
            )
            delta_bar_line.set_path_effects([pe.withStroke(linewidth=7.5, foreground='white')])
            fig.add_artist(delta_bar_line)
            if (c_t0 < float(plot_t_delta) < c_t1) or (total_chunks == 1):
                fig.text(
                    delta_x_fig,
                    gs_top_frac + 0.004,
                    '\u0394t',
                    ha='center',
                    va='bottom',
                    fontsize=8.5,
                    fontweight='bold',
                    color='white',
                    bbox=dict(boxstyle='round,pad=0.20', facecolor='#000000', edgecolor='white', linewidth=0.9),
                    zorder=110.0,
                )

        ## Suppress major x-tick labels right on interior chunk seams so text never clips at pixel 0 / W-1:
        if total_chunks > 1:
            seam_guard_sec: float = 0.35 / eff_inches_per_sec
            raw_xticks = ax_ctx.get_xticks()
            lo_bound: float = c_t0 if is_first_chunk else (c_t0 + seam_guard_sec)
            hi_bound: float = c_t1 if is_last_chunk else (c_t1 - seam_guard_sec)
            safe_xticks = raw_xticks[(raw_xticks >= lo_bound) & (raw_xticks <= hi_bound)]
            ax_ctx.set_xticks(safe_xticks)

        if is_first_chunk:
            ctx_ms_label: int = int(round(eff_ctx_tbin * 1000.0))
            ax_ctx.set_ylabel(f'Track ID\n({ctx_ms_label}ms)', fontsize=8.0, fontweight='bold')
            ax_ctx.set_yticks([0.5, 1.5])
            ax_ctx.set_yticklabels(['Long', 'Short'], fontsize=8.0, fontweight='bold')
            x_axis_label_str: str = 'Time Relative to \u0394t (s)' if has_t_delta else 'Session Time (s)'
            ax_ctx.set_xlabel(x_axis_label_str, fontsize=8.5, fontweight='bold', loc='left')
            pos_ms_label: int = int(round(eff_pos_tbin * 1000.0))
            pbe_title_tok: str = f' + PBEs (n={n_total_pbes})' if eff_show_pbes else ''
            cum_title_tok: str = ' + cum ctx/soft occ' if eff_show_cum_tracks else ''
            fig.text(gs_left_frac, 0.981, f"{animal_exper_session} | Continuous 4-Decoder ({pos_ms_label}ms, {'held-out TrainTestSplit' if used_heldout_train_decoders else 'TrackTemplates'}) + Sorted Rasters{pbe_title_tok}{cum_title_tok} + {ctx_ms_label}ms Track ID Marginal", ha='left', va='bottom', fontsize=10.0, fontweight='bold')
        else:
            ax_ctx.tick_params(axis='y', left=False, labelleft=False)
            ax_ctx.spines['left'].set_visible(False)
        if not is_last_chunk:
            ax_ctx.spines['right'].set_visible(False)

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=int(dpi), facecolor='white')
        plt.close(fig)
        buf.seek(0)
        chunk_img = Image.open(buf).convert('RGBA')
        chunk_img.load()
        buf.close()
        return chunk_img

    ## Pop TrainTestSplit overrides & display styling overrides from kwargs:
    if 'should_filter_inactive_bins_before_split' in kwargs:
        should_filter_inactive_bins_before_split = bool(kwargs.pop('should_filter_inactive_bins_before_split'))
    if 'train_test_full_lap' in kwargs:
        train_test_full_lap = kwargs.pop('train_test_full_lap')
    if 'should_show_pbes' in kwargs:
        should_show_pbes = bool(kwargs.pop('should_show_pbes'))
    eff_show_pbes: bool = bool(should_show_pbes)
    should_show_cumulative_occupancy_tracks: bool = bool(kwargs.pop('should_show_cumulative_occupancy_tracks', True))
    eff_show_cum_tracks: bool = bool(should_show_cumulative_occupancy_tracks)
    enable_track_endcap_overlays: bool = bool(kwargs.pop('enable_track_endcap_overlays', True))
    endcap_platform_side_length: float = float(kwargs.pop('endcap_platform_side_length', 22.0))
    occupancy_cmap_name: str = str(kwargs.pop('occupancy_cmap', 'magma'))
    pbe_epochs_source: str = str(kwargs.pop('pbe_epochs_source', 'pbe'))
    pbe_bar_color: str = str(kwargs.pop('pbe_color', '#ff2dac'))
    pbe_accent_color: str = str(kwargs.pop('pbe_accent_color', '#e11d8f'))
    combined_image_basename: Optional[str] = kwargs.pop('combined_image_basename', None)
    export_filename_extra_suffix_parts: Optional[List[str]] = kwargs.pop('export_filename_extra_suffix_parts', None)
    measured_line_color: str = str(kwargs.pop('measured_line_color', '#ff0000'))
    measured_line_alpha: float = float(kwargs.pop('measured_line_alpha', 0.45))
    measured_line_linewidth: float = float(kwargs.pop('measured_line_linewidth', 0.8))
    non_gt_lap_dim_alpha: float = float(kwargs.pop('non_gt_lap_dim_alpha', 0.25))
    raster_bg_color: str = str(kwargs.pop('raster_bg_color', '#111318'))
    posterior_cmap_name: str = str(kwargs.pop('cmap', 'viridis'))
    context_cmap_name: str = str(kwargs.pop('context_cmap', 'Oranges'))
    ## Taller default canvas when cum tracks are enabled so new panels stay readable:
    eff_figsize_height: float = float(figsize_height)
    if eff_show_cum_tracks and (eff_figsize_height <= 16.0):
        eff_figsize_height = 21.0

    print(f'figures_export_continuous_4decoder_rasters_and_context_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, active_laps_decoding_time_bin_size={active_laps_decoding_time_bin_size}, context_decoding_time_bin_size={context_decoding_time_bin_size}, ...)', flush=True)
    callback_outputs: Dict[str, Any] = {
        'out_path': None, 'output_dir': None, 'n_chunks': None, 'n_laps': None, 'n_pbes': None, 'pbe_source': None, 'image_size_px': None,
        'session_time_bounds': None, 'active_laps_decoding_time_bin_size': float(active_laps_decoding_time_bin_size),
        'context_decoding_time_bin_size': float(context_decoding_time_bin_size), 'used_heldout_train_decoders': False,
        'should_show_cumulative_occupancy_tracks': bool(eff_show_cum_tracks), 'occupancy_cum_vmax': None, 'context_cum_vmax': None, 'error': None,
    }
    across_session_results_extended_dict['figures_export_continuous_4decoder_rasters_and_context_completion_function'] = callback_outputs

    try:
        assert self.collected_outputs_path.exists(), f"collected_outputs_path: '{self.collected_outputs_path}' does not exist!"
        global_computation_results = curr_active_pipeline.global_computation_results

        ## Ensure DirectionalLaps and DirectionalMergedDecoders exist:
        missing_prereqs: List[str] = []
        if 'DirectionalLaps' not in global_computation_results.computed_data:
            missing_prereqs.append('split_to_directional_laps')
        if 'DirectionalMergedDecoders' not in global_computation_results.computed_data:
            missing_prereqs.append('merged_directional_placefields')
        if len(missing_prereqs) > 0:
            print(f'\tcomputing missing global prerequisites: {missing_prereqs}', flush=True)
            curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=missing_prereqs, enabled_filter_names=None, fail_on_exception=True, debug_print=False)

        ## Resolve TrainTestSplit (held-out 90%-train 4 directional decoders):
        _requested_tt: Dict[str, Any] = {
            'laps_decoding_time_bin_size': float(active_laps_decoding_time_bin_size),
            'should_filter_inactive_bins_before_split': bool(should_filter_inactive_bins_before_split),
            'min_num_spikes_per_bin_to_be_considered_active': int(min_num_spikes_per_bin_to_be_considered_active),
            'min_num_unique_active_neurons_per_time_bin': min_num_unique_active_neurons_per_time_bin,
        }
        if train_test_full_lap is not None:
            _requested_tt['train_test_full_lap'] = bool(train_test_full_lap)
        _needs_tt_recompute, _tt_comp_kwargs = TrainTestLapsSplitting.resolve_needs_train_test_split_recompute(curr_active_pipeline, requested=_requested_tt)
        if _needs_tt_recompute or ('TrainTestSplit' not in global_computation_results.computed_data):
            print(f'\trecomputing directional_train_test_split (needs_recompute={_needs_tt_recompute}, kwargs={_tt_comp_kwargs})', flush=True)
            try:
                curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['directional_train_test_split'], computation_kwargs_list=[dict(_tt_comp_kwargs)], enabled_filter_names=None, fail_on_exception=False, debug_print=False)
            except Exception as tt_err:
                print(f'WARN: directional_train_test_split recompute failed: {tt_err}', flush=True)

        rank_order_results = global_computation_results.computed_data.get('RankOrder', None)
        if rank_order_results is not None:
            minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
            included_qclu_values: List[int] = rank_order_results.included_qclu_values
        else:
            minimum_inclusion_fr_Hz = global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
            included_qclu_values = global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values

        directional_laps_results = global_computation_results.computed_data['DirectionalLaps']
        track_templates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values)
        tmpl_decoders_dict: Dict[str, BasePositionDecoder] = track_templates.get_decoders_dict()
        decoder_names: List[str] = list(TrackTemplates.get_decoder_names())

        train_test_split_result = global_computation_results.computed_data.get('TrainTestSplit', None)
        active_decoders_dict: Optional[Dict[str, BasePositionDecoder]] = None
        used_heldout_train_decoders: bool = False
        if (train_test_split_result is not None) and (train_test_split_result.train_lap_specific_pf1D_Decoder_dict is not None) and (len(train_test_split_result.train_lap_specific_pf1D_Decoder_dict) > 0):
            heldout_raw = train_test_split_result.train_lap_specific_pf1D_Decoder_dict
            if curr_active_pipeline.is_kdiba_session():
                cleaned_heldout: Dict[str, BasePositionDecoder] = {}
                for dec_name, a_dec in heldout_raw.items():
                    if (dec_name in tmpl_decoders_dict) and (a_dec is not None) and (getattr(a_dec, 'neuron_IDs', None) is not None) and (getattr(tmpl_decoders_dict[dec_name], 'neuron_IDs', None) is not None):
                        allowed_ids = np.asarray(tmpl_decoders_dict[dec_name].neuron_IDs)
                        curr_ids = np.asarray(a_dec.neuron_IDs)
                        keep_ids = allowed_ids[np.isin(allowed_ids, curr_ids)]
                        if not np.array_equal(curr_ids, keep_ids):
                            a_dec = a_dec.get_by_id(keep_ids)
                    cleaned_heldout[dec_name] = a_dec
                ## END for dec_name, a_dec in heldout_raw.items()...

                active_decoders_dict = cleaned_heldout
            else:
                active_decoders_dict = dict(heldout_raw)
            used_heldout_train_decoders = True
        else:
            print('WARN: held-out TrainTestSplit decoders unavailable; falling back to TrackTemplates.get_decoders_dict() for continuous 4-decoder export', flush=True)
            active_decoders_dict = dict(tmpl_decoders_dict)

        ## Session time bounds, global position, laps GT, and filtered spikes:
        long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()
        global_pos_df: pd.DataFrame = deepcopy(curr_active_pipeline.filtered_sessions[global_epoch_name].position.to_dataframe())
        pos_var_name: str = 'lin_pos' if ('lin_pos' in global_pos_df.columns) else 'x'
        if curr_active_pipeline.is_kdiba_session():
            t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
        else:
            t_start = float(np.nanmin(global_pos_df['t'].to_numpy(dtype=float)))
            t_end = float(np.nanmax(global_pos_df['t'].to_numpy(dtype=float)))
            t_delta = None
        t_start = float(t_start)
        t_end = float(t_end)
        assert t_end > t_start, f'Invalid session bounds: t_start={t_start}, t_end={t_end}'
        single_global_epoch = ensure_Epoch(pd.DataFrame({'start': [t_start], 'stop': [t_end], 'label': [0]}))

        global_spikes_df: pd.DataFrame = deepcopy(get_proper_global_spikes_df(curr_active_pipeline, minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values))
        laps_gt_df: pd.DataFrame = _subfn_build_laps_gt_df(curr_active_pipeline, global_epoch_name_str=global_epoch_name, decoder_names_list=decoder_names)

        ## 1) Continuous full-session decode for each of the 4 directional decoders at `active_laps_decoding_time_bin_size`:
        eff_pos_tbin: float = float(active_laps_decoding_time_bin_size)
        print(f'\tdecoding full session [{t_start:.2f}, {t_end:.2f}]s across 4 decoders at dt={eff_pos_tbin}s (heldout={used_heldout_train_decoders})...', flush=True)
        continuous_4dec_data: Dict[str, Dict[str, Any]] = {}
        for a_name in decoder_names:
            a_decoder = active_decoders_dict[a_name]
            dec_spikes_arg = None if is_clusterless_position_decoder(a_decoder) else deepcopy(global_spikes_df)
            dec_res: DecodedFilterEpochsResult = a_decoder.decode_specific_epochs(spikes_df=dec_spikes_arg, filter_epochs=deepcopy(single_global_epoch), decoding_time_bin_size=eff_pos_tbin, debug_print=False)
            tbin_container = dec_res.time_bin_containers[0]
            t_centers = np.asarray(tbin_container.centers, dtype=float).reshape(-1)
            t_edges = _subfn_extract_time_bin_edges(tbin_container, t_centers)
            marg_x = dec_res.marginal_x_list[0]
            posterior_mat = np.asarray(marg_x.p_x_given_n if hasattr(marg_x, 'p_x_given_n') else marg_x['p_x_given_n'], dtype=float)
            xbin_edges = np.asarray(a_decoder.xbin if (getattr(a_decoder, 'xbin', None) is not None) else tmpl_decoders_dict[a_name].xbin, dtype=float).reshape(-1)
            dec_neuron_ids = np.asarray(a_decoder.neuron_IDs, dtype=int) if ((not is_clusterless_position_decoder(a_decoder)) and (getattr(a_decoder, 'neuron_IDs', None) is not None)) else None
            low_firing_rgba = _subfn_compute_low_firing_mask_rgba(spikes_df_in=global_spikes_df, time_bin_container=tbin_container, time_bin_edges=t_edges, min_spikes=int(min_num_spikes_per_bin_to_be_considered_active), min_unique_neurons=min_num_unique_active_neurons_per_time_bin, included_neuron_ids=dec_neuron_ids) if bool(should_dim_low_firing_bins) else None
            continuous_4dec_data[a_name] = dict(posterior=posterior_mat, t_edges=t_edges, xbin=xbin_edges, low_firing_rgba=low_firing_rgba)
        ## END for a_name in decoder_names...

        ## 2) Decoder-sorted spike raster arrays:
        sorted_rasters_data: Dict[str, Dict[str, Any]] = _subfn_prepare_decoder_sorted_spikes(decoders_map=active_decoders_dict, decoder_names_list=decoder_names, spikes_df_in=global_spikes_df)

        ## 3) Continuous 75ms (`context_decoding_time_bin_size`) decoded `track_ID` marginal (`long` vs `short`) across full session:
        eff_ctx_tbin: float = float(context_decoding_time_bin_size)
        directional_merged_decoders_result = global_computation_results.computed_data['DirectionalMergedDecoders']
        pseudo2D_decoder: BasePositionDecoder = directional_merged_decoders_result.all_directional_pf1D_Decoder
        pseudo2D_cont_result: Optional[DecodedFilterEpochsResult] = None
        existing_cont_decode = global_computation_results.computed_data.get('DirectionalDecodersDecoded', None)
        if (existing_cont_decode is not None) and (getattr(existing_cont_decode, 'continuously_decoded_result_cache_dict', None) is not None):
            ctx_cache_key = decoding_continuous_cache_key(eff_ctx_tbin, None)
            cached_dict = existing_cont_decode.continuously_decoded_result_cache_dict.get(ctx_cache_key, None)
            if isinstance(cached_dict, dict) and ('pseudo2D' in cached_dict):
                pseudo2D_cont_result = cached_dict['pseudo2D']
        if pseudo2D_cont_result is None:
            print(f'\tdecoding full-session pseudo2D context at dt={eff_ctx_tbin}s...', flush=True)
            pseudo2D_cont_result = pseudo2D_decoder.decode_specific_epochs(spikes_df=deepcopy(global_spikes_df), filter_epochs=deepcopy(single_global_epoch), decoding_time_bin_size=eff_ctx_tbin, debug_print=False)
        ctx_tbin_container = pseudo2D_cont_result.time_bin_containers[0]
        ctx_t_centers = np.asarray(ctx_tbin_container.centers, dtype=float).reshape(-1)
        ctx_t_edges = _subfn_extract_time_bin_edges(ctx_tbin_container, ctx_t_centers)
        track_id_marginal_2d: NDArray = np.asarray(DirectionalPseudo2DDecodersResult.build_custom_marginal_over_long_short(pseudo2D_cont_result)[0].p_x_given_n, dtype=float)

        ## 4) Resolve detected session PBE epochs (`sess.pbe` / `sess.replay`):
        if eff_show_pbes:
            pbe_epochs_df, resolved_pbe_source = _subfn_build_pbe_epochs_df(curr_active_pipeline, global_epoch_name_str=global_epoch_name, t_bound_start=t_start, t_bound_end=t_end, preferred_source=pbe_epochs_source, merged_decoders_res=directional_merged_decoders_result)
        else:
            pbe_epochs_df = pd.DataFrame(columns=['start', 'stop', 'mid', 'duration'])
            resolved_pbe_source = 'disabled'
        n_total_pbes: int = int(len(pbe_epochs_df))

        ## Pre-slice measured position arrays sorted by `t` for fast per-chunk plotting:
        pos_t_all = global_pos_df['t'].to_numpy(dtype=float, copy=False)
        pos_y_all = global_pos_df[pos_var_name].to_numpy(dtype=float, copy=False)
        pos_sort_idx = np.argsort(pos_t_all, kind='mergesort')
        pos_t_all = pos_t_all[pos_sort_idx]
        pos_y_all = pos_y_all[pos_sort_idx]

        ## Shift all plotted time coordinates to `delta_relative_t = t - t_delta` when `t_delta` is finite (so `delta_t` sits at `0.0` s):
        has_t_delta: bool = (t_delta is not None) and np.isfinite(float(t_delta))
        t_offset: float = float(t_delta) if has_t_delta else 0.0
        plot_t_start: float = float(t_start) - t_offset
        plot_t_end: float = float(t_end) - t_offset
        plot_t_delta: Optional[float] = 0.0 if has_t_delta else None
        if t_offset != 0.0:
            for a_name in decoder_names:
                continuous_4dec_data[a_name]['t_edges'] = continuous_4dec_data[a_name]['t_edges'] - t_offset
                if len(sorted_rasters_data[a_name]['spk_t']) > 0:
                    sorted_rasters_data[a_name]['spk_t'] = sorted_rasters_data[a_name]['spk_t'] - t_offset
            ## END for a_name in decoder_names...

            if len(laps_gt_df) > 0:
                laps_gt_df = laps_gt_df.copy()
                laps_gt_df['start'] = laps_gt_df['start'].to_numpy(dtype=float) - t_offset
                laps_gt_df['stop'] = laps_gt_df['stop'].to_numpy(dtype=float) - t_offset
            if len(pbe_epochs_df) > 0:
                pbe_epochs_df = pbe_epochs_df.copy()
                pbe_epochs_df['start'] = pbe_epochs_df['start'].to_numpy(dtype=float) - t_offset
                pbe_epochs_df['stop'] = pbe_epochs_df['stop'].to_numpy(dtype=float) - t_offset
                pbe_epochs_df['mid'] = pbe_epochs_df['mid'].to_numpy(dtype=float) - t_offset
            ctx_t_edges = ctx_t_edges - t_offset
            pos_t_all = pos_t_all - t_offset

        ## Optional full-session cumulative occupancy tracks (all continuous decoded bins, not PBE-only) + track endcap overlays:
        cum_context_seconds: Optional[NDArray] = None
        cum_soft_occ_seconds: Optional[NDArray] = None
        occupancy_cum_vmax: float = 0.0
        context_cum_vmax: float = 0.0
        occ_n_pos: int = 1
        long_notable_xs: Optional[Tuple[float, float, float, float]] = None
        short_notable_xs: Optional[Tuple[float, float, float, float]] = None
        notable_x_by_track: Dict[str, Optional[Tuple[float, float, float, float]]] = {'long': None, 'short': None}
        occupancy_cmap = get_heatmap_cmap(cmap=occupancy_cmap_name, bad_color='black', under_color='black', over_color='white')
        if eff_show_cum_tracks:
            posts_by_decoder: Dict[str, Optional[NDArray]] = {dn: continuous_4dec_data[dn]['posterior'] for dn in decoder_names}
            xbin0: NDArray = np.asarray(continuous_4dec_data[decoder_names[0]]['xbin'], dtype=float).reshape(-1)
            occ_n_pos = int(max(1, int(xbin0.size - 1))) if (len(xbin0) > 1) else 1
            soft_occ = _subfn_event_joint_soft_occupancy_seconds(posts_by_decoder=posts_by_decoder, decoder_names_list=decoder_names, time_bin_size=eff_pos_tbin, n_pos_target=occ_n_pos)
            pos_t_edges0: NDArray = np.asarray(continuous_4dec_data[decoder_names[0]]['t_edges'], dtype=float).reshape(-1)
            pos_t_centers0: NDArray = 0.5 * (pos_t_edges0[:-1] + pos_t_edges0[1:]) if (len(pos_t_edges0) > 1) else np.zeros((0,), dtype=float)
            reset_t_for_cum: Optional[float] = float(plot_t_delta) if (plot_t_delta is not None) else None
            cum_soft_occ_seconds, soft_reset_bin_idx, occupancy_cum_vmax = _subfn_cumsum_seconds_with_delta_reset(soft_occ, pos_t_centers0, reset_t=reset_t_for_cum)
            print(f'\tjoint soft cum. occupancy track: n_pos={occ_n_pos}, n_dec={len(decoder_names)}, reset_bin={soft_reset_bin_idx}, vmax_s={occupancy_cum_vmax:.4f}', flush=True)

            ## 4-way context marginal at position decoding dt (not the 75ms Track ID row):
            print(f'\tdecoding full-session pseudo2D 4-way context at dt={eff_pos_tbin}s for cum. occupancy tracks...', flush=True)
            pseudo2D_pos_tbin_result: DecodedFilterEpochsResult = pseudo2D_decoder.decode_specific_epochs(spikes_df=deepcopy(global_spikes_df), filter_epochs=deepcopy(single_global_epoch), decoding_time_bin_size=eff_pos_tbin, debug_print=False)
            context4_containers = DirectionalPseudo2DDecodersResult.build_non_marginalized_raw_posteriors(pseudo2D_pos_tbin_result)
            marg4_arr = np.asarray(context4_containers[0].p_x_given_n if hasattr(context4_containers[0], 'p_x_given_n') else context4_containers[0]['p_x_given_n'], dtype=float)
            if marg4_arr.ndim == 1:
                marg4_arr = marg4_arr.reshape(-1, 1)
            if marg4_arr.shape[0] != 4 and marg4_arr.shape[1] == 4:
                marg4_arr = marg4_arr.T
            if marg4_arr.shape[0] != 4:
                ctx_pad = np.zeros((4, int(marg4_arr.shape[1])), dtype=float)
                n_row_copy = int(min(4, int(marg4_arr.shape[0])))
                ctx_pad[:n_row_copy, :] = marg4_arr[:n_row_copy, :]
                marg4_arr = ctx_pad
            ## Align time length to continuous 1D bins:
            n_t_common: int = int(min(int(marg4_arr.shape[1]), int(len(pos_t_centers0)), int(cum_soft_occ_seconds.shape[1]) if (cum_soft_occ_seconds is not None) else int(marg4_arr.shape[1])))
            if n_t_common > 0:
                marg4_arr = marg4_arr[:, :n_t_common]
                if (cum_soft_occ_seconds is not None) and (int(cum_soft_occ_seconds.shape[1]) > n_t_common):
                    cum_soft_occ_seconds = cum_soft_occ_seconds[:, :n_t_common]
                    occupancy_cum_vmax = float(np.nanmax(cum_soft_occ_seconds)) if np.size(cum_soft_occ_seconds) > 0 else 0.0
                pos_t_centers0 = pos_t_centers0[:n_t_common]
                ctx_denom = np.nansum(marg4_arr, axis=0, keepdims=True)
                ctx_denom = np.where(ctx_denom == 0, np.nan, ctx_denom)
                soft_ctx = np.where(np.isfinite(marg4_arr / ctx_denom), marg4_arr / ctx_denom, 0.0) * float(eff_pos_tbin)
                cum_context_seconds, ctx_reset_bin_idx, context_cum_vmax = _subfn_cumsum_seconds_with_delta_reset(soft_ctx, pos_t_centers0, reset_t=reset_t_for_cum)
                print(f'\tcum. context marginal track: reset_bin={ctx_reset_bin_idx}, vmax_s={context_cum_vmax:.4f}', flush=True)
            else:
                print('WARN: empty common time axis for continuous cum. context track; skipping context panel data.', flush=True)

        if enable_track_endcap_overlays:
            long_notable_xs, short_notable_xs = _subfn_resolve_track_boundary_positions(curr_active_pipeline, platform_side_length=endcap_platform_side_length)
            notable_x_by_track = {'long': long_notable_xs, 'short': short_notable_xs}

        posterior_cmap = get_heatmap_cmap(cmap=posterior_cmap_name, bad_color='black', under_color='black', over_color='white')
        if context_cmap_name == 'Oranges':
            ## Trim only the muddy dark-brown tip (>0.82) of Matplotlib `Oranges` so `P=1.0` renders as vivid saturated orange:
            _vivid_oranges_base = LinearSegmentedColormap.from_list('Oranges_vivid', plt.get_cmap('Oranges')(np.linspace(0.0, 0.82, 256)))
            context_cmap = get_heatmap_cmap(cmap=_vivid_oranges_base, bad_color='black', under_color='white', over_color='#d94801')
        else:
            context_cmap = get_heatmap_cmap(cmap=context_cmap_name, bad_color='black', under_color='white', over_color='white')

        ## Compute horizontal chunking so no single Matplotlib Agg canvas exceeds `max_chunk_width_px` (and always stays < 65,535 px):
        session_duration_sec: float = float(plot_t_end - plot_t_start)
        eff_inches_per_sec: float = max(float(inches_per_second), 0.005)
        total_data_width_px: float = session_duration_sec * eff_inches_per_sec * float(dpi)
        eff_max_chunk_px: int = max(2000, min(int(max_chunk_width_px), 60000))
        n_chunks: int = max(1, int(math.ceil(total_data_width_px / float(eff_max_chunk_px))))
        chunk_edges_sec: NDArray = np.linspace(plot_t_start, plot_t_end, n_chunks + 1, dtype=float)
        if (n_chunks > 1) and (plot_t_delta is not None):
            seam_guard_for_delta: float = max(4.0, 2.5 * (0.35 / eff_inches_per_sec))
            for seam_k in range(1, n_chunks):
                if abs(float(chunk_edges_sec[seam_k]) - float(plot_t_delta)) < seam_guard_for_delta:
                    shifted_edge: float = float(plot_t_delta) + max(6.0, 3.0 * (0.35 / eff_inches_per_sec))
                    lo_clamp: float = float(chunk_edges_sec[seam_k - 1]) + 2.0
                    hi_clamp: float = float(chunk_edges_sec[seam_k + 1]) - 2.0
                    if lo_clamp < hi_clamp:
                        chunk_edges_sec[seam_k] = float(np.clip(shifted_edge, lo_clamp, hi_clamp))
            ## END for seam_k in range(1, n_chunks)...

        ## Global major/minor x-tick steps so ticks align uniformly across chunk seams:
        approx_sec_per_major_tick: float = 1.25 / eff_inches_per_sec
        nice_tick_steps = np.array([1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 30.0, 50.0, 60.0, 100.0, 120.0, 200.0, 300.0], dtype=float)
        major_tick_step: float = float(nice_tick_steps[int(np.argmin(np.abs(nice_tick_steps - approx_sec_per_major_tick)))])
        minor_tick_step: float = max(1.0, major_tick_step / 5.0)

        _sess_ctx = curr_active_pipeline.get_session_context()
        animal_exper_session: str = '_'.join([str(v) for v in _sess_ctx.to_dict(subset_includelist=['animal', 'exper_name', 'session_name']).values() if v is not None])
        if len(animal_exper_session.strip()) == 0:
            animal_exper_session = str(curr_active_pipeline.session_name)
        extra_suffix_str: str = f"_{'_'.join([str(s) for s in export_filename_extra_suffix_parts if s])}" if export_filename_extra_suffix_parts else ''
        pos_ms_tok: int = int(round(eff_pos_tbin * 1000.0))
        if combined_image_basename is None:
            combined_image_basename = f'{self.BATCH_DATE_TO_USE}-{animal_exper_session}{extra_suffix_str}_tbin_{pos_ms_tok}ms_continuous_4decoder_gt_boxed'

        output_dir: Path = self.collected_outputs_path.resolve().joinpath('continuous_4decoder_rasters_and_context')
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path: Path = output_dir.joinpath(f'{combined_image_basename}.png')

        chunk_imgs: List[Image.Image] = []
        for chunk_i in range(n_chunks):
            c_t0 = float(chunk_edges_sec[chunk_i])
            c_t1 = float(chunk_edges_sec[chunk_i + 1])
            if debug_print or (n_chunks > 1):
                print(f'\trendering chunk {chunk_i + 1}/{n_chunks}: [{c_t0:.1f}, {c_t1:.1f}]s...', flush=True)
            chunk_imgs.append(_subfn_render_time_chunk_figure(chunk_idx=chunk_i, total_chunks=n_chunks, c_t0=c_t0, c_t1=c_t1))
        ## END for chunk_i in range(n_chunks)...

        combined_img: Image.Image = chunk_imgs[0] if (len(chunk_imgs) == 1) else horizontal_image_stack(chunk_imgs, padding=0)
        final_rgb_img: Image.Image = combined_img.convert('RGB')
        final_rgb_img.save(out_path, format='PNG', compress_level=4)
        img_w_px, img_h_px = final_rgb_img.size
        plt.close('all')

        callback_outputs.update(dict(
            out_path=out_path,
            output_dir=output_dir,
            n_chunks=int(n_chunks),
            n_laps=int(len(laps_gt_df)),
            n_pbes=int(n_total_pbes),
            pbe_source=str(resolved_pbe_source),
            image_size_px=(int(img_w_px), int(img_h_px)),
            session_time_bounds=(float(t_start), float(t_end)),
            used_heldout_train_decoders=bool(used_heldout_train_decoders),
            should_show_cumulative_occupancy_tracks=bool(eff_show_cum_tracks),
            occupancy_cum_vmax=float(occupancy_cum_vmax),
            context_cum_vmax=float(context_cum_vmax),
        ))
        print(f'\tsaved continuous 4-decoder figure ({img_w_px}x{img_h_px} px, {n_chunks} chunk(s), {len(laps_gt_df)} laps, {n_total_pbes} PBEs [{resolved_pbe_source}]) -> {out_path.resolve().as_uri()}', flush=True)
    except Exception as e:
        callback_outputs['error'] = str(e)
        print(f'WARN: figures_export_continuous_4decoder_rasters_and_context_completion_function failed: {e}', flush=True)
        print(traceback.format_exc(), flush=True)
        if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
            raise
    ## END try...

    across_session_results_extended_dict['figures_export_continuous_4decoder_rasters_and_context_completion_function'] = callback_outputs
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['figure', 'batch', 'pbe', 'posterior', 'raster', 'four-decoder', 'pseudo2D', 'shuffle-significance', 'Agg', 'headless'], input_requires=['DirectionalLaps', 'DirectionalMergedDecoders', 'TrainTestSplit'], output_provides=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'],
                      uses=['_subfn_format_publication_decoder_label', '_subfn_build_pbe_epochs_df', '_subfn_extract_time_bin_edges', '_subfn_prepare_decoder_sorted_spikes', '_subfn_resolve_shuffle_significance', '_subfn_stack_pseudo2d_raw', '_subfn_build_display_bin_axis', '_subfn_map_spikes_to_display_x', '_subfn_bin_subseq_mask_for_event', '_subfn_imshow_mat_with_dual_cmaps', '_subfn_resolve_track_boundary_positions', '_subfn_draw_track_endcap_overlay', '_subfn_draw_heuristic_subsequence_strip', '_subfn_format_subseq_heuristic_label', '_subfn_draw_subsequence_heuristic_labels', '_subfn_draw_pbe_epoch_underlabels', '_subfn_render_event_chunk_figure', 'HeuristicReplayScoring.compute_all_heuristic_scores', 'HeuristicsResult.build_ripple_subsequences_df', 'HeuristicsResult.build_PBE_epochs_from_subsequences_df', 'SpatialSubsequenceExtraction.extract_from_decoded_results', 'SpatialSubsequenceExtraction.save_outcome_concat_png', 'SpatialSubsequenceExtraction.save_full_timeline_dual_cmap_png', 'SpatialSubsequenceExtraction.save_steps_png', 'PosteriorExporting.perform_save_all_decoded_posteriors_to_HDF5'], used_by=[], creation_date='2026-12-04 02:30', related_items=['figures_export_continuous_4decoder_rasters_and_context_completion_function'])
def figures_export_pbe_4decoder_pseudo2D_concat_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                                                      active_ripple_decoding_time_bin_size: float = 0.025, posterior_masking_value: float = 0.0,
                                                                      should_filter_inactive_bins_before_split: bool = False, train_test_full_lap: Optional[bool] = None,
                                                                      min_num_spikes_per_bin_to_be_considered_active: int = 1, min_num_unique_active_neurons_per_time_bin: Optional[int] = 1,
                                                                      px_per_bin: int = 10, event_gap_px: int = 3, figsize_height: float = 21.5, dpi: int = 150, max_chunk_width_px: int = 30000,
                                                                      shuffle_z_threshold: float = 1.96, pbe_epochs_source: str = 'pbe',
                                                                      split_PBEs_on_heuristic_subsequences: bool = True,
                                                                      use_PBE_epochs_from_subsequences: bool = False, required_min_percentage_of_active_cells: Optional[float] = None,
                                                                      min_num_time_bins_for_subsequence_pbe: Optional[int] = 3, subseq_len_ignoring_intrusions: Optional[int] = 5, subseq_track_coverage_score: Optional[float] = 0.15,
                                                                      keep_non_subsequence_PBEs_masked: bool = True, masked_pbe_cmap: str = 'gray',
                                                                      layout_preset: str = 'pseudo2D-focused', layout_overrides: Optional[Dict[str, Any]] = None, should_plot_context_accumulator_tracks: Optional[bool] = None,
                                                                      subseq_heuristic_enable_debug_labels: bool = False,
                                                                      export_spatial_subsequences: bool = True, export_decoded_posteriors_h5: bool = True, return_interactive_render_fn: bool = False, export_context_switch_phenotypes: bool = True,
                                                                      spatial_subseq_steps_epoch_start_t_dict: Optional[Dict[str, Any]] = None, spatial_subseq_steps_epoch_start_ts: Optional[List[float]] = None, spatial_subseq_steps_epoch_idxs: Optional[List[int]] = None,
                                                                      fail_on_exception_for_debugging: bool = False, debug_print: bool = False, **kwargs) -> dict:
    """Batch/SLURM headless Agg export: all session PBEs horizontally concatenated at fixed px/time-bin with 4×1D posteriors+CoM rasters, pseudo2D raw (n_x×4), 4-context marginals, running-cumulative 4-context marginal seconds (P(d|t)·dt; resets at Δt), running-cumulative joint soft occupancy in 4 decoder bands (seconds; P(x,d|t)·dt; resets at Δt), limegreen heuristic-shuffle-significance borders (|mseq_tcov/forwardicity/mseq_len/..._z| >= shuffle_z_threshold), and a full-height Δt bar (same style as continuous_4decoder_gt_boxed) at the pre/post-delta PBE boundary.

    When `split_PBEs_on_heuristic_subsequences=True` (default), heuristic subsequence partitions are computed on this figure's 1D PBE decodes and drawn as thin pink interval strips (with subsequence_idx labels) under each 1D posterior.

    When `use_PBE_epochs_from_subsequences=True`, those subsequences are promoted via `HeuristicsResult.build_PBE_epochs_from_subsequences_df` (looser per-subsequence thresholds: `min_num_time_bins_for_subsequence_pbe`, `subseq_len_ignoring_intrusions`, `subseq_track_coverage_score`; intentionally below whole-event HeuristicThresholdFiltering defaults; pass `None` to skip each) plus optional min unique aclus, and exported as `PBE_epochs_from_subsequences_df.csv` (figure-only; not part of the main heuristics CSV export). With `keep_non_subsequence_PBEs_masked=True` (default), parent PBE columns are kept and non-subsequence time bins within each parent are drawn with `masked_pbe_cmap` (default grey) while passing subsequence bins use the panel primary cmap (viridis/Oranges/magma) at full opacity. With `False`, the concat is replaced by subsequence-only events (pink strips disabled in both cases).

    When `subseq_heuristic_enable_debug_labels=True`, tiny OverlayLabels-style heuristic scores are drawn centered above each per-decoder subsequence interval in the white gutter above each 1D posterior.

    When `export_spatial_subsequences=True` (default), a display-only `SpatialSubsequenceExtraction.extract_from_decoded_results` runs on these held-out parent-PBE decodes and is not written to CSV. The canonical `(spatial_subsequences_df)_tbin-…csv` and `(spatial_subsequences_v2_df)_tbin-…csv` come from `spatial_subsequence_extraction` on the in-sample ripple decodes. The primary cut-out (`_spatial_subsequences.png`) and full-timeline dual-cmap (`_spatial_subsequences_dual_cmap.png`; Blues=member, Reds=remainder) use the display v2 table when available, else v1. Step-by-step explainers (`*_spatial_subsequence_steps_epoch{i}.png`) are skipped unless this session has entries in `spatial_subseq_steps_epoch_start_t_dict` (preferred: `{session_key: start_t | [start_t, ...]}`, e.g. `{'kdiba_gor01_two_2006-6-12_16-53-46': 540.316}`), and/or global `spatial_subseq_steps_epoch_start_ts` / legacy `spatial_subseq_steps_epoch_idxs` is non-empty; starts are matched to parent PBE `start` within 0.01s. The same decodes also run `extract_flow_trajectories_from_decoded_results`, which writes a separate `(posterior_flow_trajectories_df)_tbin-…csv` and `_posterior_flow_trajectories_dual_cmap.png` (Blues=flow run on that decoder, Reds=remainder; also with Δt bar).

    When `export_spatial_subsequences_v2=True` (kwarg, default True; needs `export_spatial_subsequences=True`), the display decodes also go through `SpatialSubsequenceExtraction` `algorithm='v2'` (Spike3D/docs/2026-12-10-spatial-subsequence-v2.md) for the bin-aligned PNGs only (no CSV): primary unsuffixed PNGs, `_spatial_subsequences_V1_dual_cmap.png` / `_spatial_subsequences_V1.png`, `_spatial_subsequences_V1_vs_V2_comparison.png`, and a `_spatial_subsequence_steps_V2_epoch{i}.png` beside each v1 steps figure. `spatial_subsequences_v2_params={...}` turns on v2-only optional gates for that display extract (all OFF by default). `context_switch_spatial_algorithm='v2'` (default) gates the context-switch phenotypes and overlay with the pipeline `SpatialSubsequences` v2 table (falls back to v1 when no v2 table); `drop_redundant_spatial_runs=True` (default) ignores v2 runs flagged `redundant_with`. Pass `'v1'` / `False` to keep the pre-V2 gating.

    When `export_context_switch_phenotypes=True` (default), `ContextSwitchGrammar.compute_session` (pbe_traj_phenotypes) fits per-session hysteresis thresholds on the 4-context marginals, classifies each parent PBE (solo / multiplex_switch / multiplex_crossfade / multi_switch / flicker / edge_dwell / non_replay; track level then direction level), gates with the spatial_pli and flow runs, and writes `(context_switch_phenotypes_df)_tbin-…csv` + `(context_switch_runs_df)_tbin-…csv`. With `export_spatial_subsequences=True` it also writes `_context_switch_overlay.png` (dual-cmap timeline plus track-share / direction-share / phenotype rows) for visual validation.

    When `export_decoded_posteriors_h5=True` (default), the same parent-PBE 1D (+ Pseudo2D) decodes used for those CSVs are written beside them under ``self.collected_outputs_path`` as ``(decoded_posteriors)_tbin-…h5`` (epoch-browser compatible; wall-clock starts match CSV `parent_epoch_start`).

    Track heights (GridSpec height ratios), hidden tracks and under-label font sizes come from `layout_preset`: `'pseudo2D-focused'` (default; half-height 1D posterior+raster groups, 1.3x pseudo2D, half-height context marginals, accumulator tracks hidden) or `'accumulated-occ-focused'` (previous layout with both running-cumulative accumulator tracks shown).
    Any preset key can be overridden via `layout_overrides={...}` or directly as a kwarg (e.g. `dec_post_h=1.5`); an explicit `should_plot_context_accumulator_tracks=True/False` wins over both. The resolved config is returned in `callback_outputs['layout_config']`.

    When `return_interactive_render_fn=True` (interactive pipeline / notebook use), the headless Agg/offscreen/ioff setup is skipped and the function returns right after all per-event plot data and `chunk_event_ranges` are built (no combined PNG and no post-render spatial/flow PNGs). `callback_outputs['render_event_chunk_figure_fn']` is then `_subfn_render_event_chunk_figure` bound with `return_fig=True`: call it as `fig = fn(chunk_idx=0, total_chunks=1, event_i0=0, event_i1=20)` to get a live matplotlib figure.

    Self-contained for `inspect.getsource` embedding on Great Lakes SLURM jobs (all imports local; all single-use helpers nested as `_subfn_*`).
    Display x is bin-index space (not wall-clock): each time bin → fixed `px_per_bin`; events separated by `event_gap_px`.
    """
    import io
    import math
    import os
    import functools
    import traceback
    from copy import deepcopy
    from pathlib import Path
    from typing import Dict, List, Tuple, Optional, Any
    if not return_interactive_render_fn:
        os.environ.setdefault('MPLBACKEND', 'Agg')
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    import numpy as np
    import pandas as pd
    from numpy.typing import NDArray
    from PIL import Image
    import matplotlib
    if not return_interactive_render_fn:
        matplotlib.use('Agg', force=False)
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    if not return_interactive_render_fn:
        plt.ioff()

    from neuropy.core.epoch import ensure_dataframe, ensure_Epoch
    from neuropy.utils.matplotlib_helpers import get_heatmap_cmap
    from pyphocorehelpers.plotting.media_output_helpers import horizontal_image_stack
    from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import BasePositionDecoder, DecodedFilterEpochsResult, is_clusterless_position_decoder
    from pyphoplacecellanalysis.General.Model.Configs.LongShortDisplayConfig import PlottingHelpers
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrackTemplates, TrainTestLapsSplitting, DirectionalPseudo2DDecodersResult, get_proper_global_spikes_df
    from pyphoplacecellanalysis.Pho2D.track_shape_drawing import resolve_1D_track_boundary_x_positions, perform_add_1D_track_bounds_lines

    combined_image_basename: Optional[str] = kwargs.pop('combined_image_basename', None)
    export_filename_extra_suffix_parts: Optional[List[str]] = kwargs.pop('export_filename_extra_suffix_parts', None)
    raster_bg_color: str = str(kwargs.pop('raster_bg_color', '#111318'))
    enable_track_endcap_overlays: bool = bool(kwargs.pop('enable_track_endcap_overlays', True))
    endcap_platform_side_length: float = float(kwargs.pop('endcap_platform_side_length', 22.0))
    posterior_cmap_name: str = str(kwargs.pop('cmap', 'viridis'))
    context_cmap_name: str = str(kwargs.pop('context_cmap', 'Oranges'))
    pbe_epochs_source = str(kwargs.pop('pbe_epochs_source', pbe_epochs_source)) if ('pbe_epochs_source' in kwargs) else str(pbe_epochs_source)
    split_PBEs_on_heuristic_subsequences = bool(kwargs.pop('split_PBEs_on_heuristic_subsequences', split_PBEs_on_heuristic_subsequences)) if ('split_PBEs_on_heuristic_subsequences' in kwargs) else bool(split_PBEs_on_heuristic_subsequences)
    use_PBE_epochs_from_subsequences = bool(kwargs.pop('use_PBE_epochs_from_subsequences', use_PBE_epochs_from_subsequences)) if ('use_PBE_epochs_from_subsequences' in kwargs) else bool(use_PBE_epochs_from_subsequences)
    if 'required_min_percentage_of_active_cells' in kwargs:
        required_min_percentage_of_active_cells = kwargs.pop('required_min_percentage_of_active_cells')
    if required_min_percentage_of_active_cells is not None:
        required_min_percentage_of_active_cells = float(required_min_percentage_of_active_cells)
    if 'min_num_time_bins_for_subsequence_pbe' in kwargs:
        min_num_time_bins_for_subsequence_pbe = kwargs.pop('min_num_time_bins_for_subsequence_pbe')
    if min_num_time_bins_for_subsequence_pbe is not None:
        min_num_time_bins_for_subsequence_pbe = int(min_num_time_bins_for_subsequence_pbe)
    if 'subseq_len_ignoring_intrusions' in kwargs:
        subseq_len_ignoring_intrusions = kwargs.pop('subseq_len_ignoring_intrusions')
    if subseq_len_ignoring_intrusions is not None:
        subseq_len_ignoring_intrusions = int(subseq_len_ignoring_intrusions)
    if 'subseq_track_coverage_score' in kwargs:
        subseq_track_coverage_score = kwargs.pop('subseq_track_coverage_score')
    if subseq_track_coverage_score is not None:
        subseq_track_coverage_score = float(subseq_track_coverage_score)
    keep_non_subsequence_PBEs_masked = bool(kwargs.pop('keep_non_subsequence_PBEs_masked', keep_non_subsequence_PBEs_masked)) if ('keep_non_subsequence_PBEs_masked' in kwargs) else bool(keep_non_subsequence_PBEs_masked)
    masked_pbe_cmap = str(kwargs.pop('masked_pbe_cmap', masked_pbe_cmap)) if ('masked_pbe_cmap' in kwargs) else str(masked_pbe_cmap)
    subseq_heuristic_enable_debug_labels = bool(kwargs.pop('subseq_heuristic_enable_debug_labels', subseq_heuristic_enable_debug_labels)) if ('subseq_heuristic_enable_debug_labels' in kwargs) else bool(subseq_heuristic_enable_debug_labels)
    export_spatial_subsequences = bool(kwargs.pop('export_spatial_subsequences', export_spatial_subsequences)) if ('export_spatial_subsequences' in kwargs) else bool(export_spatial_subsequences)
    ## `SpatialSubsequenceExtraction` algorithm='v2' CSV `(spatial_subsequences_v2_df)_tbin-…` beside v1 (needs export_spatial_subsequences=True); optional `spatial_subsequences_v2_params` dict overrides `DEFAULT_SUBSEQUENCE_PARAMS_V2` v2-only keys:
    export_spatial_subsequences_v2: bool = bool(kwargs.pop('export_spatial_subsequences_v2', True))
    spatial_subsequences_v2_params: Dict[str, Any] = dict(kwargs.pop('spatial_subsequences_v2_params', None) or {})
    ## Which spatial table the context-switch phenotypes (+ overlay) gate with: 'v2' (default) or 'v1' (falls back to v1 when no v2 table); `drop_redundant_spatial_runs` ignores v2 runs flagged `redundant_with`:
    context_switch_spatial_algorithm: str = str(kwargs.pop('context_switch_spatial_algorithm', 'v2'))
    if context_switch_spatial_algorithm not in ('v1', 'v2'):
        print(f"WARN: context_switch_spatial_algorithm must be 'v1' or 'v2', got {context_switch_spatial_algorithm!r}; using 'v2'.", flush=True)
        context_switch_spatial_algorithm = 'v2'
    drop_redundant_spatial_runs: bool = bool(kwargs.pop('drop_redundant_spatial_runs', True))
    export_decoded_posteriors_h5 = bool(kwargs.pop('export_decoded_posteriors_h5', export_decoded_posteriors_h5)) if ('export_decoded_posteriors_h5' in kwargs) else bool(export_decoded_posteriors_h5)
    if 'spatial_subseq_steps_epoch_start_t_dict' in kwargs:
        spatial_subseq_steps_epoch_start_t_dict = kwargs.pop('spatial_subseq_steps_epoch_start_t_dict')
    if spatial_subseq_steps_epoch_start_t_dict is None:
        spatial_subseq_steps_epoch_start_t_dict = {}
    else:
        spatial_subseq_steps_epoch_start_t_dict = dict(spatial_subseq_steps_epoch_start_t_dict)
    if 'spatial_subseq_steps_epoch_start_ts' in kwargs:
        spatial_subseq_steps_epoch_start_ts = kwargs.pop('spatial_subseq_steps_epoch_start_ts')
    ## Backward-compat: accidental dict passed as spatial_subseq_steps_epoch_start_ts → treat as session dict:
    if isinstance(spatial_subseq_steps_epoch_start_ts, dict):
        if len(spatial_subseq_steps_epoch_start_t_dict) < 1:
            spatial_subseq_steps_epoch_start_t_dict = dict(spatial_subseq_steps_epoch_start_ts)
        spatial_subseq_steps_epoch_start_ts = []
    if spatial_subseq_steps_epoch_start_ts is None:
        spatial_subseq_steps_epoch_start_ts = []
    elif isinstance(spatial_subseq_steps_epoch_start_ts, (int, float, np.integer, np.floating)):
        spatial_subseq_steps_epoch_start_ts = [float(spatial_subseq_steps_epoch_start_ts)]
    else:
        spatial_subseq_steps_epoch_start_ts = [float(x) for x in list(spatial_subseq_steps_epoch_start_ts)]
    ## Resolve session-keyed starts for this session (preferred over global start_ts list):
    def _subfn_normalize_start_ts_value(raw_val: Any) -> List[float]:
        if raw_val is None:
            return []
        if isinstance(raw_val, (int, float, np.integer, np.floating)):
            return [float(raw_val)]
        return [float(x) for x in list(raw_val)]

    _sess_ctx_for_steps = curr_active_pipeline.get_session_context()
    _sess_key_underscore: str = str(_sess_ctx_for_steps.get_description(separator='_'))
    _sess_key_dash: str = str(_sess_ctx_for_steps.get_description(separator='-'))
    _sess_name_only: str = str(getattr(curr_active_pipeline, 'session_name', '') or '')
    _sess_candidate_keys: List[str] = [k for k in [_sess_key_underscore, _sess_key_dash, _sess_name_only, str(curr_session_context)] if (k is not None) and (len(str(k)) > 0)]
    _matched_dict_key: Optional[str] = None
    for _cand_key in _sess_candidate_keys:
        if _cand_key in spatial_subseq_steps_epoch_start_t_dict:
            _matched_dict_key = str(_cand_key)
            break
    ## END for _cand_key in _sess_candidate_keys...

    if _matched_dict_key is None:
        ## Soft suffix / containment match (e.g. dict key uses underscore form while context string differs slightly):
        for _dict_key in list(spatial_subseq_steps_epoch_start_t_dict.keys()):
            _dk = str(_dict_key)
            if any((_dk == _ck) or _ck.endswith(_dk) or _dk.endswith(_ck) for _ck in _sess_candidate_keys):
                _matched_dict_key = _dk
                break
        ## END for _dict_key in list(spatial_subseq_steps_epoch_start_t_dict.keys())...

    if _matched_dict_key is not None:
        spatial_subseq_steps_epoch_start_ts = _subfn_normalize_start_ts_value(spatial_subseq_steps_epoch_start_t_dict[_matched_dict_key])
        print(f'\tspatial_subseq_steps_epoch_start_t_dict matched key={_matched_dict_key!r} -> start_ts={spatial_subseq_steps_epoch_start_ts}', flush=True)
    elif len(spatial_subseq_steps_epoch_start_t_dict) > 0:
        print(f'\tspatial_subseq_steps_epoch_start_t_dict has {len(spatial_subseq_steps_epoch_start_t_dict)} entries but none matched this session (candidates={_sess_candidate_keys}); using global start_ts={spatial_subseq_steps_epoch_start_ts}', flush=True)
    if 'spatial_subseq_steps_epoch_idxs' in kwargs:
        spatial_subseq_steps_epoch_idxs = kwargs.pop('spatial_subseq_steps_epoch_idxs')
    # Legacy singular override → one-element list (no auto-pick when omitted)
    if 'spatial_subseq_example_epoch_idx' in kwargs:
        _legacy_steps_epoch_idx = kwargs.pop('spatial_subseq_example_epoch_idx')
        if (spatial_subseq_steps_epoch_idxs is None) and (_legacy_steps_epoch_idx is not None):
            spatial_subseq_steps_epoch_idxs = [int(_legacy_steps_epoch_idx)]
    if spatial_subseq_steps_epoch_idxs is None:
        spatial_subseq_steps_epoch_idxs = []
    elif isinstance(spatial_subseq_steps_epoch_idxs, (int, np.integer)):
        spatial_subseq_steps_epoch_idxs = [int(spatial_subseq_steps_epoch_idxs)]
    else:
        spatial_subseq_steps_epoch_idxs = [int(x) for x in list(spatial_subseq_steps_epoch_idxs)]

    ## Layout presets (GridSpec height ratios; inches per ratio unit are fixed by `figsize_height`, so changing a height changes the figure height):
    layout_presets: Dict[str, Dict[str, Any]] = {
        'pseudo2D-focused': dict(dec_post_h=1.1, dec_rast_h=0.75, subseq_strip_h=0.28, dec_spacer_h=0.32, last_dec_spacer_h=0.28, panel_gap_h=0.14,
                                 pseudo2d_raw_h=2.6 * 1.3, context_marg_h=1.1 * 0.5, cum_ctx_h=1.1, cum_occ_h=2.8, should_plot_context_accumulator_tracks=False,
                                 underlabel_start_t_fontsize=6.5, underlabel_epoch_id_fontsize_delta=1.25),
        'accumulated-occ-focused': dict(dec_post_h=2.2, dec_rast_h=1.5, subseq_strip_h=0.28, dec_spacer_h=0.32, last_dec_spacer_h=0.28, panel_gap_h=0.14,
                                        pseudo2d_raw_h=2.6, context_marg_h=1.1, cum_ctx_h=1.1, cum_occ_h=2.8, should_plot_context_accumulator_tracks=True,
                                        underlabel_start_t_fontsize=5.5, underlabel_epoch_id_fontsize_delta=0.5),
    }
    layout_preset = str(layout_preset)
    if layout_preset not in layout_presets:
        raise ValueError(f'unknown layout_preset={layout_preset!r}; expected one of {list(layout_presets.keys())}')
    layout_cfg: Dict[str, Any] = dict(layout_presets[layout_preset])
    if layout_overrides is not None:
        _unknown_override_keys = [k for k in layout_overrides.keys() if k not in layout_cfg]
        if len(_unknown_override_keys) > 0:
            raise ValueError(f'unknown layout_overrides keys {_unknown_override_keys}; valid keys: {list(layout_cfg.keys())}')
        layout_cfg.update(dict(layout_overrides))
    for _layout_key in list(layout_cfg.keys()):
        if _layout_key in kwargs:
            layout_cfg[_layout_key] = kwargs.pop(_layout_key)
    ## END for _layout_key in list(layout_cfg.keys())...

    if should_plot_context_accumulator_tracks is not None:
        layout_cfg['should_plot_context_accumulator_tracks'] = bool(should_plot_context_accumulator_tracks)
    should_plot_context_accumulator_tracks = bool(layout_cfg['should_plot_context_accumulator_tracks'])

    print(f'figures_export_pbe_4decoder_pseudo2D_concat_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, active_ripple_decoding_time_bin_size={active_ripple_decoding_time_bin_size}, px_per_bin={px_per_bin}, split_PBEs_on_heuristic_subsequences={split_PBEs_on_heuristic_subsequences}, use_PBE_epochs_from_subsequences={use_PBE_epochs_from_subsequences}, keep_non_subsequence_PBEs_masked={keep_non_subsequence_PBEs_masked}, masked_pbe_cmap={masked_pbe_cmap}, subseq_heuristic_enable_debug_labels={subseq_heuristic_enable_debug_labels}, ...)', flush=True)
    callback_outputs: Dict[str, Any] = {
        'out_path': None, 'output_dir': None, 'n_chunks': None, 'n_pbes': None, 'n_significant_pbes': None, 'pbe_source': None,
        'image_size_px': None, 'active_ripple_decoding_time_bin_size': float(active_ripple_decoding_time_bin_size),
        'used_heldout_train_decoders': False, 'shuffle_significance_available': False,
        'split_PBEs_on_heuristic_subsequences': bool(split_PBEs_on_heuristic_subsequences), 'n_heuristic_subsequence_rows': None,
        'use_PBE_epochs_from_subsequences': bool(use_PBE_epochs_from_subsequences), 'PBE_epochs_from_subsequences_csv_path': None,
        'n_pbe_epochs_from_subsequences': None, 'n_display_subsequence_events': None,
        'keep_non_subsequence_PBEs_masked': bool(keep_non_subsequence_PBEs_masked), 'masked_pbe_cmap': str(masked_pbe_cmap), 'n_masked_parent_pbe_events': None,
        'subseq_heuristic_enable_debug_labels': bool(subseq_heuristic_enable_debug_labels), 'n_subseq_heuristic_debug_label_entries': None,
        'export_spatial_subsequences': bool(export_spatial_subsequences), 'spatial_subsequences_csv_path': None, 'n_spatial_subsequence_rows': None,
        'export_spatial_subsequences_v2': bool(export_spatial_subsequences_v2), 'spatial_subsequences_v2_csv_path': None, 'n_spatial_subsequence_v2_rows': None, 'spatial_subsequences_v2_dual_cmap_path': None, 'spatial_subsequences_v1_outcome_path': None, 'spatial_subsequences_v1_dual_cmap_path': None, 'spatial_subsequences_v1_vs_v2_comparison_path': None, 'spatial_subsequences_steps_v2_paths': None,
        'context_switch_spatial_algorithm': str(context_switch_spatial_algorithm), 'drop_redundant_spatial_runs': bool(drop_redundant_spatial_runs),
        'spatial_subsequences_primary_algorithm': None, 'spatial_subsequences_outcome_path': None, 'spatial_subsequences_dual_cmap_path': None, 'spatial_subsequences_steps_path': None, 'spatial_subsequences_steps_paths': None,
        'spatial_subseq_steps_epoch_start_t_dict': dict(spatial_subseq_steps_epoch_start_t_dict), 'spatial_subseq_steps_epoch_start_t_dict_matched_key': _matched_dict_key,
        'spatial_subseq_steps_epoch_start_ts': list(spatial_subseq_steps_epoch_start_ts), 'spatial_subseq_steps_epoch_idxs': list(spatial_subseq_steps_epoch_idxs),
        'posterior_flow_trajectories_csv_path': None, 'n_posterior_flow_trajectory_rows': None, 'posterior_flow_trajectories_dual_cmap_path': None,
        'export_context_switch_phenotypes': bool(export_context_switch_phenotypes), 'context_switch_phenotypes_csv_path': None, 'context_switch_runs_csv_path': None, 'context_switch_thresholds': None, 'context_switch_agreement': None, 'context_switch_overlay_path': None,
        'export_decoded_posteriors_h5': bool(export_decoded_posteriors_h5), 'decoded_posteriors_h5_path': None,
        'render_event_chunk_figure_fn': None, 'chunk_event_ranges': None,
        'layout_preset': layout_preset, 'layout_config': dict(layout_cfg),
        'error': None,
    }
    across_session_results_extended_dict['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'] = callback_outputs

    def _subfn_format_publication_decoder_label(raw_name: str) -> str:
        """Map internal decoder names to matplotlib-safe publication labels (mathtext black triangles; SVG-embeddable)."""
        pub_map = {
            'long_LR': r'Long$\blacktriangleleft$', 'long_RL': r'Long$\blacktriangleright$', 'short_LR': r'Short$\blacktriangleleft$', 'short_RL': r'Short$\blacktriangleright$',
            'long': 'Long', 'short': 'Short',
        }
        key_str: str = str(raw_name)
        if key_str in pub_map:
            return pub_map[key_str]
        out_str: str = key_str.replace('_LR', r'$\blacktriangleleft$').replace('_RL', r'$\blacktriangleright$')
        if out_str.startswith('long'):
            out_str = 'Long' + out_str[4:]
        elif out_str.startswith('short'):
            out_str = 'Short' + out_str[5:]
        return out_str

    def _subfn_build_pbe_epochs_df(pipeline_obj, global_epoch_name_str: str, t_bound_start: float, t_bound_end: float, preferred_source: str = 'pbe', merged_decoders_res=None) -> Tuple[pd.DataFrame, str]:
        """Resolve detected session PBE epochs clipped to `[t_bound_start, t_bound_end]`."""
        empty_df = pd.DataFrame(columns=['start', 'stop', 'mid', 'duration'])
        candidates: List[Tuple[str, Any]] = []
        filt_sess = pipeline_obj.filtered_sessions.get(global_epoch_name_str, None) if hasattr(pipeline_obj, 'filtered_sessions') else None
        base_sess = getattr(pipeline_obj, 'sess', None)
        pref_norm: str = str(preferred_source).strip().lower()
        attr_order: List[str] = ['replay', 'pbe'] if (pref_norm == 'replay') else ['pbe', 'replay']
        for attr_name in attr_order:
            if filt_sess is not None:
                candidates.append((f'filtered_sessions[{global_epoch_name_str}].{attr_name}', getattr(filt_sess, attr_name, None)))
            if base_sess is not None:
                candidates.append((f'sess.{attr_name}', getattr(base_sess, attr_name, None)))
        ## END for attr_name in attr_order...

        if merged_decoders_res is not None:
            rip_res = getattr(merged_decoders_res, 'all_directional_ripple_filter_epochs_decoder_result', None)
            if rip_res is not None:
                candidates.append(('DirectionalMergedDecoders.filter_epochs', getattr(rip_res, 'filter_epochs', None)))

        for src_label, cand_obj in candidates:
            if cand_obj is None:
                continue
            try:
                cand_df = ensure_dataframe(deepcopy(cand_obj))
            except Exception:
                continue
            if (cand_df is None) or (len(cand_df) == 0):
                continue
            if ('stop' not in cand_df.columns) and ('end' in cand_df.columns):
                cand_df = cand_df.copy()
                cand_df['stop'] = cand_df['end']
            if ('start' not in cand_df.columns) or ('stop' not in cand_df.columns):
                continue
            st_arr = pd.to_numeric(cand_df['start'], errors='coerce').to_numpy(dtype=float)
            en_arr = pd.to_numeric(cand_df['stop'], errors='coerce').to_numpy(dtype=float)
            valid_mask = np.isfinite(st_arr) & np.isfinite(en_arr) & (en_arr > st_arr) & (en_arr > float(t_bound_start)) & (st_arr < float(t_bound_end))
            if not np.any(valid_mask):
                continue
            st_valid = np.maximum(st_arr[valid_mask], float(t_bound_start))
            en_valid = np.minimum(en_arr[valid_mask], float(t_bound_end))
            keep_pos = en_valid > st_valid
            st_valid = st_valid[keep_pos]
            en_valid = en_valid[keep_pos]
            if len(st_valid) == 0:
                continue
            order_idx = np.argsort(st_valid, kind='mergesort')
            st_valid = st_valid[order_idx]
            en_valid = en_valid[order_idx]
            out_df = pd.DataFrame({'start': st_valid, 'stop': en_valid, 'mid': 0.5 * (st_valid + en_valid), 'duration': en_valid - st_valid})
            return out_df, src_label
        ## END for src_label, cand_obj in candidates...

        return empty_df, 'none'


    def _subfn_extract_time_bin_edges(time_bin_container, time_window_centers: NDArray) -> NDArray:
        """Return `(n_bins + 1,)` time-bin edges from container edges or reconstructed from centers."""
        centers_arr = np.asarray(time_window_centers, dtype=float).reshape(-1)
        n_bins: int = int(len(centers_arr))
        if n_bins == 0:
            return np.zeros((0,), dtype=float)
        raw_edges = getattr(time_bin_container, 'edges', None)
        if raw_edges is not None:
            edges_arr = np.asarray(raw_edges, dtype=float).reshape(-1)
            if len(edges_arr) == (n_bins + 1):
                return edges_arr
        dt: float = float(np.nanmedian(np.diff(centers_arr))) if (n_bins > 1) else float(active_ripple_decoding_time_bin_size)
        half_dt: float = 0.5 * dt
        edges_arr = np.empty((n_bins + 1,), dtype=float)
        edges_arr[:-1] = centers_arr - half_dt
        edges_arr[-1] = centers_arr[-1] + half_dt
        return edges_arr

    def _subfn_prepare_decoder_sorted_spikes(decoders_map: Dict[str, BasePositionDecoder], decoder_names_list: List[str], spikes_df_in: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Sort each decoder's `neuron_IDs` ascending by placefield CoM and precompute chronological spike `(t, y_idx, rgba)` arrays."""
        neuron_ids_lists: List[NDArray] = []
        for a_name in decoder_names_list:
            a_dec = decoders_map.get(a_name, None)
            if (a_dec is not None) and (not is_clusterless_position_decoder(a_dec)) and (getattr(a_dec, 'neuron_IDs', None) is not None):
                neuron_ids_lists.append(np.asarray(a_dec.neuron_IDs, dtype=int))
        ## END for a_name in decoder_names_list...

        all_union_ids: NDArray = np.unique(np.concatenate(neuron_ids_lists)) if (len(neuron_ids_lists) > 0) else np.zeros((0,), dtype=int)
        unit_rgba_map: Dict[int, NDArray] = {}
        if len(all_union_ids) > 1:
            try:
                from pyphoplacecellanalysis.General.Pipeline.Stages.DisplayFunctions.SpikeRasters import build_shared_sorted_neuron_color_maps
                _, _raw_color_map = build_shared_sorted_neuron_color_maps([all_union_ids], return_255_array=False)
                for aclu_id, raw_rgba in _raw_color_map.items():
                    rgba_arr = np.clip(np.asarray(raw_rgba, dtype=float).reshape(-1)[:4], 0.0, 1.0)
                    if len(rgba_arr) < 4:
                        rgba_arr = np.array([rgba_arr[0], rgba_arr[1], rgba_arr[2], 0.92], dtype=float)
                    else:
                        rgba_arr = np.array([rgba_arr[0], rgba_arr[1], rgba_arr[2], 0.92], dtype=float)
                    unit_rgba_map[int(aclu_id)] = rgba_arr
                ## END for aclu_id, raw_rgba in _raw_color_map.items()...

            except Exception:
                unit_rgba_map = {}
        if (len(unit_rgba_map) == 0) and (len(all_union_ids) > 0):
            fallback_cmap = plt.get_cmap('turbo')
            denom: float = float(max(1, len(all_union_ids) - 1))
            for idx_u, aclu_id in enumerate(all_union_ids):
                c_rgba = fallback_cmap(float(idx_u) / denom if (len(all_union_ids) > 1) else 0.5)
                unit_rgba_map[int(aclu_id)] = np.array([c_rgba[0], c_rgba[1], c_rgba[2], 0.92], dtype=float)
            ## END for idx_u, aclu_id in enumerate(all_union_ids)...

        spk_time_col: str = spikes_df_in.spikes.time_variable_name if ((spikes_df_in is not None) and (len(spikes_df_in) > 0)) else 't_rel_seconds'
        if (spikes_df_in is not None) and (len(spikes_df_in) > 0) and (spk_time_col in spikes_df_in.columns) and ('aclu' in spikes_df_in.columns):
            all_spk_t = spikes_df_in[spk_time_col].to_numpy(dtype=float, copy=False)
            all_spk_aclu = spikes_df_in['aclu'].to_numpy(dtype=int, copy=False)
            time_sort_idx = np.argsort(all_spk_t, kind='mergesort')
            all_spk_t = all_spk_t[time_sort_idx]
            all_spk_aclu = all_spk_aclu[time_sort_idx]
        else:
            all_spk_t = np.zeros((0,), dtype=float)
            all_spk_aclu = np.zeros((0,), dtype=int)

        prepared_dict: Dict[str, Dict[str, Any]] = {}
        for a_name in decoder_names_list:
            a_dec = decoders_map.get(a_name, None)
            if (a_dec is None) or is_clusterless_position_decoder(a_dec) or (getattr(a_dec, 'neuron_IDs', None) is None):
                prepared_dict[a_name] = dict(sorted_neuron_ids=np.zeros((0,), dtype=int), n_cells=0, spk_t=np.zeros((0,), dtype=float), spk_y=np.zeros((0,), dtype=float), spk_rgba=np.zeros((0, 4), dtype=float))
                continue
            dec_ids = np.asarray(a_dec.neuron_IDs, dtype=int)
            peak_coms = np.asarray(a_dec.pf.ratemap.peak_tuning_curve_center_of_masses, dtype=float)
            sort_idx = np.argsort(peak_coms, kind='mergesort')
            sorted_ids = dec_ids[sort_idx]
            n_cells: int = int(len(sorted_ids))
            if (n_cells == 0) or (len(all_spk_t) == 0):
                prepared_dict[a_name] = dict(sorted_neuron_ids=sorted_ids, n_cells=n_cells, spk_t=np.zeros((0,), dtype=float), spk_y=np.zeros((0,), dtype=float), spk_rgba=np.zeros((0, 4), dtype=float))
                continue
            in_dec_mask = np.isin(all_spk_aclu, sorted_ids)
            dec_t = all_spk_t[in_dec_mask]
            dec_aclu = all_spk_aclu[in_dec_mask]
            aclu_to_y = {int(aclu_id): float(y_i) for y_i, aclu_id in enumerate(sorted_ids)}
            dec_y = np.array([aclu_to_y[int(a)] for a in dec_aclu], dtype=float) if (len(dec_aclu) > 0) else np.zeros((0,), dtype=float)
            default_rgba = np.array([0.85, 0.85, 0.85, 0.90], dtype=float)
            dec_rgba = np.vstack([unit_rgba_map.get(int(a), default_rgba) for a in dec_aclu]) if (len(dec_aclu) > 0) else np.zeros((0, 4), dtype=float)
            prepared_dict[a_name] = dict(sorted_neuron_ids=sorted_ids, n_cells=n_cells, spk_t=dec_t, spk_y=dec_y, spk_rgba=dec_rgba)
        ## END for a_name in decoder_names_list...

        return prepared_dict

    def _subfn_resolve_shuffle_significance(pipeline_obj, pbe_starts: NDArray, shuffle_z_thresh: float, decoder_names_list: List[str]) -> Tuple[NDArray, bool]:
        """Join PBE starts to SequenceBased EpochScoreShuffle **heuristic** z-columns; return boolean significance mask.

        Uses shuffled heuristic metrics (not wcorr): mseq_tcov / forwardicity / mseq_len* / mseq_dtrav / travel / coverage, plus the SpatialSubsequenceExtraction v2 main-run metrics (`SHUFFLE_V2_PRIMARY_METRIC_NAMES`: ss2_mseq_len / ss2_mseq_tcov / ss2_mseq_dtrav) when present.
        An event is significant if any available `|heuristic_z| >= shuffle_z_thresh` (same abs-z rule as paper `sig_*_z`).
        """
        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
        n_ev: int = int(len(pbe_starts))
        is_sig = np.zeros((n_ev,), dtype=bool)
        if n_ev == 0:
            return is_sig, False
        ## Heuristic shuffle metrics from EpochScoreShuffle (exclude wcorr / spearman / pearsonr / radon):
        heuristic_metric_names: List[str] = ['mseq_tcov', 'forwardicity', 'mseq_len', 'mseq_len_ignoring_intrusions', 'mseq_len_ignoring_intrusions_and_repeats', 'mseq_dtrav', 'travel', 'coverage'] + list(SpatialSubsequenceExtraction.SHUFFLE_V2_PRIMARY_METRIC_NAMES)
        try:
            seq_results = pipeline_obj.global_computation_results.computed_data.get('SequenceBased', None)
            shuffle_obj = getattr(seq_results, 'ripple_score_shuffle', None) if (seq_results is not None) else None
            if shuffle_obj is None:
                print('WARN: SequenceBased.ripple_score_shuffle unavailable; skipping heuristic-shuffle-significance green borders.', flush=True)
                return is_sig, False
            shuffle_df, _ = shuffle_obj.build_all_shuffles_dataframes(decoder_names=list(decoder_names_list))
            if (shuffle_df is None) or (len(shuffle_df) == 0) or ('start' not in shuffle_df.columns):
                print('WARN: shuffle DF empty / missing start; skipping significance borders.', flush=True)
                return is_sig, False
            z_col_candidates: List[str] = []
            for metric_name in heuristic_metric_names:
                z_col_candidates.extend([f'{metric_name}_z_{dn}' for dn in decoder_names_list])
                z_col_candidates.append(f'best_overall_{metric_name}_z')
            ## END for metric_name in heuristic_metric_names...

            z_cols_present: List[str] = [c for c in z_col_candidates if c in shuffle_df.columns]
            if len(z_cols_present) == 0:
                print(f'WARN: no heuristic *_z columns found in shuffle DF (looked for mseq_tcov/forwardicity/mseq_len/.../ss2_mseq_* v2; cols sample={list(shuffle_df.columns)[:30]}); skipping significance borders.', flush=True)
                return is_sig, False
            ## na_value=np.nan required for pandas nullable/Arrow dtypes that still contain pd.NA after to_numeric:
            shuf_starts = pd.to_numeric(shuffle_df['start'], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
            z_mat = np.column_stack([pd.to_numeric(shuffle_df[c], errors='coerce').to_numpy(dtype=float, na_value=np.nan) for c in z_cols_present])
            abs_z_max = np.nanmax(np.abs(z_mat), axis=1)
            for ei, st in enumerate(pbe_starts):
                if not np.isfinite(st):
                    continue
                match_idx = np.where(np.isfinite(shuf_starts) & (np.abs(shuf_starts - float(st)) <= 0.01))[0]
                if len(match_idx) == 0:
                    continue
                is_sig[ei] = bool(np.any(np.isfinite(abs_z_max[match_idx]) & (abs_z_max[match_idx] >= float(shuffle_z_thresh))))
            ## END for ei, st in enumerate(pbe_starts)...

            print(f'\theuristic-shuffle significance: {int(np.sum(is_sig))}/{n_ev} PBEs with |z|>={float(shuffle_z_thresh)} using cols={z_cols_present[:8]}{"..." if len(z_cols_present) > 8 else ""}', flush=True)
            return is_sig, True
        except Exception as sig_err:
            print(f'WARN: heuristic shuffle significance resolve failed ({sig_err}); skipping green borders.', flush=True)
            return np.zeros((n_ev,), dtype=bool), False

    def _subfn_stack_pseudo2d_raw(p_x_given_n: NDArray) -> NDArray:
        """Stack `(n_x, 4, T)` raw pseudo2D posterior into `(4*n_x, T)` for imshow."""
        arr = np.asarray(p_x_given_n, dtype=float)
        if arr.ndim == 2:
            return arr
        if arr.ndim != 3:
            raise ValueError(f'expected pseudo2D p_x_given_n ndim 2 or 3, got shape={np.shape(arr)}')
        ## Prefer (n_x, n_ctx, T); fall back to (n_x, T, n_ctx):
        if arr.shape[1] == 4:
            n_x, n_ctx, n_t = arr.shape
            return np.concatenate([arr[:, ci, :] for ci in range(n_ctx)], axis=0)
        if arr.shape[2] == 4:
            n_x, n_t, n_ctx = arr.shape
            return np.concatenate([arr[:, :, ci] for ci in range(n_ctx)], axis=0)
        raise ValueError(f'cannot locate context axis of size 4 in shape={np.shape(arr)}')

    def _subfn_build_display_bin_axis(n_bins_per_event: NDArray, gap_display_units: float) -> Tuple[NDArray, NDArray, float]:
        """Cumulative display-x `[x0, x1)` per event in bin-index units; returns (x0s, x1s, total_span)."""
        n_ev: int = int(len(n_bins_per_event))
        x0s = np.zeros((n_ev,), dtype=float)
        x1s = np.zeros((n_ev,), dtype=float)
        cursor: float = 0.0
        for ei in range(n_ev):
            n_b = int(max(0, int(n_bins_per_event[ei])))
            x0s[ei] = cursor
            x1s[ei] = cursor + float(max(n_b, 1))
            cursor = float(x1s[ei]) + float(gap_display_units)
        ## END for ei in range(n_ev)...

        total_span: float = float(x1s[-1]) if (n_ev > 0) else 1.0
        return x0s, x1s, total_span

    def _subfn_map_spikes_to_display_x(spk_t: NDArray, spk_y: NDArray, spk_rgba: NDArray, event_t0: float, event_t1: float, display_x0: float, display_x1: float) -> Tuple[NDArray, NDArray, NDArray]:
        """Map wall-clock spikes inside `[event_t0, event_t1]` into display-x `[display_x0, display_x1]`."""
        if (len(spk_t) == 0) or (not np.isfinite(event_t0)) or (not np.isfinite(event_t1)) or (event_t1 <= event_t0):
            return np.zeros((0,), dtype=float), np.zeros((0,), dtype=float), np.zeros((0, 4), dtype=float)
        s0 = int(np.searchsorted(spk_t, event_t0, side='left'))
        s1 = int(np.searchsorted(spk_t, event_t1, side='right'))
        if s1 <= s0:
            return np.zeros((0,), dtype=float), np.zeros((0,), dtype=float), np.zeros((0, 4), dtype=float)
        sub_t = spk_t[s0:s1]
        frac = (sub_t - float(event_t0)) / max(float(event_t1) - float(event_t0), 1e-9)
        disp_x = float(display_x0) + frac * (float(display_x1) - float(display_x0))
        return disp_x, spk_y[s0:s1], spk_rgba[s0:s1]

    def _subfn_extract_1d_posterior_mat(dec_res: DecodedFilterEpochsResult, epoch_idx: int) -> NDArray:
        """Extract `(n_pos, n_t)` posterior for one epoch from a 1D DecodedFilterEpochsResult."""
        if hasattr(dec_res, 'marginal_x_list') and (dec_res.marginal_x_list is not None) and (epoch_idx < len(dec_res.marginal_x_list)):
            marg_x = dec_res.marginal_x_list[epoch_idx]
            return np.asarray(marg_x.p_x_given_n if hasattr(marg_x, 'p_x_given_n') else marg_x['p_x_given_n'], dtype=float)
        p_list = getattr(dec_res, 'p_x_given_n_list', None)
        if (p_list is not None) and (epoch_idx < len(p_list)):
            arr = np.asarray(p_list[epoch_idx], dtype=float)
            if arr.ndim == 3:
                arr = np.squeeze(arr)
            return arr
        return np.zeros((1, 0), dtype=float)


    def _subfn_bin_subseq_mask_for_event(n_bins: int, ev_t0: float, ev_t1: float, intervals: List[Tuple[float, float]]) -> NDArray:
        """Per-bin bool for one parent event: True where bin overlaps any passing subsequence interval."""
        n: int = int(max(n_bins, 0))
        mask = np.zeros((n,), dtype=bool)
        if n <= 0:
            return mask
        edges = np.linspace(float(ev_t0), float(ev_t1), n + 1)
        for j in range(n):
            b0, b1 = float(edges[j]), float(edges[j + 1])
            for (st, en) in intervals:
                if max(b0, float(st)) < min(b1, float(en)):
                    mask[j] = True
                    break
            ## END for (st, en) in intervals...

        ## END for j in range(n)...

        return mask


    def _subfn_imshow_mat_with_dual_cmaps(ax, mat, extent, cmap_active, cmap_masked, vmin, vmax, bin_is_subseq, zorder: float = 2.0):
        """Normalize `mat` once; composite column RGBA from `cmap_active` (subseq) vs `cmap_masked` (non-subseq), then imshow at full opacity."""
        arr = np.asarray(mat, dtype=float)
        if arr.ndim != 2 or int(arr.shape[1]) <= 0:
            return
        n_t: int = int(arr.shape[1])
        is_subseq = np.asarray(bin_is_subseq, dtype=bool).reshape(-1)
        if len(is_subseq) != n_t:
            if len(is_subseq) == 0:
                is_subseq = np.ones((n_t,), dtype=bool)
            elif len(is_subseq) < n_t:
                is_subseq = np.concatenate([is_subseq, np.full((n_t - len(is_subseq),), bool(is_subseq[-1]), dtype=bool)])
            else:
                is_subseq = is_subseq[:n_t]
        v0, v1 = float(vmin), float(vmax)
        if (not np.isfinite(v1)) or (v1 <= v0):
            v1 = v0 + 1e-9
        normed = np.clip((np.where(np.isfinite(arr), arr, v0) - v0) / (v1 - v0), 0.0, 1.0)
        rgba_active = np.asarray(cmap_active(normed), dtype=float)
        rgba_masked = np.asarray(cmap_masked(normed), dtype=float)
        rgba = np.where(is_subseq.reshape(1, -1, 1), rgba_active, rgba_masked)
        ax.imshow(rgba, origin='lower', aspect='auto', interpolation='nearest', extent=extent, animated=False, zorder=float(zorder))


    def _subfn_align_posterior_pos_rows(post_mat: NDArray, n_pos_target: int) -> NDArray:
        """Crop/pad posterior rows to `n_pos_target` (pad with NaN at the end if short)."""
        arr = np.asarray(post_mat, dtype=float)
        if arr.ndim != 2:
            return np.full((int(n_pos_target), 0), np.nan, dtype=float)
        n_pos, n_t = int(arr.shape[0]), int(arr.shape[1])
        if n_pos == int(n_pos_target):
            return arr
        out = np.full((int(n_pos_target), n_t), np.nan, dtype=float)
        n_copy = int(min(n_pos, int(n_pos_target)))
        if n_copy > 0:
            out[:n_copy, :] = arr[:n_copy, :]
        return out

    def _subfn_event_joint_soft_occupancy_seconds(posts_by_decoder: Dict[str, Optional[NDArray]], decoder_names_list: List[str], time_bin_size: float, n_pos_target: int) -> Optional[NDArray]:
        """Joint soft occupancy seconds stacked as `(4*n_pos, n_t)` (decoder bands bottom→top = decoder_names_list order).

        Normalize stacked 1D posteriors to P(x,d|t) over (decoder, pos), keep decoder-split leaves, scale by dt.
        """
        mats: List[NDArray] = []
        n_t_common: Optional[int] = None
        for dn in decoder_names_list:
            post_mat = posts_by_decoder.get(dn, None)
            if (post_mat is None) or (np.size(post_mat) == 0):
                return None
            aligned = _subfn_align_posterior_pos_rows(post_mat, n_pos_target=int(n_pos_target))
            if aligned.shape[1] <= 0:
                return None
            if n_t_common is None:
                n_t_common = int(aligned.shape[1])
            else:
                n_t_common = int(min(n_t_common, int(aligned.shape[1])))
            mats.append(aligned)
        ## END for dn in decoder_names_list...

        if (n_t_common is None) or (n_t_common <= 0) or (len(mats) != len(decoder_names_list)):
            return None
        stack = np.stack([m[:, :n_t_common] for m in mats], axis=0)  # (n_decoders, n_pos, n_t)
        joint_denom = np.nansum(stack, axis=(0, 1), keepdims=True)
        joint_denom = np.where(joint_denom == 0, np.nan, joint_denom)
        joint = stack / joint_denom
        soft_seconds = np.where(np.isfinite(joint), joint, 0.0) * float(time_bin_size)  # (n_decoders, n_pos, n_t)
        ## Stack decoder bands for imshow (same convention as pseudo2D raw: first decoder at bottom with origin='lower'):
        return np.concatenate([soft_seconds[di, :, :] for di in range(soft_seconds.shape[0])], axis=0)

    def _subfn_resolve_track_boundary_positions(pipeline_obj, platform_side_length: float) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[Tuple[float, float, float, float]]]:
        """(long_notable_x, short_notable_x) 4-tuples in cm via the existing track_shape_drawing `resolve_1D_track_boundary_x_positions`; (None, None) if unavailable."""
        try:
            long_xs, short_xs = resolve_1D_track_boundary_x_positions(sess_config=pipeline_obj.sess.config, platform_side_length=float(platform_side_length))
            if (long_xs is None) and (short_xs is None):
                print('WARN: resolve_1D_track_boundary_x_positions returned (None, None); skipping track endcap overlays.', flush=True)
            return long_xs, short_xs
        except Exception as endcap_err:
            print(f'WARN: track boundary positions resolve failed ({endcap_err}); skipping track endcap overlays.', flush=True)
            return None, None


    def _subfn_draw_track_endcap_overlay(ax, notable_x_by_track: Dict[str, Optional[Tuple[float, float, float, float]]], track_key: str, xbin_edges: NDArray, band_y0: float, band_y1: float) -> None:
        """Track endcap indicator lines for one band of the vertically stacked pseudo-y position axis (bottom→top bands: long, long, short, short).

        Delegates to the existing `perform_add_1D_track_bounds_lines(..., is_vertical=False)` (dashed platform-bound hlines, standard long/short colors);
        notable cm positions are pre-mapped from `xbin_edges` cm-space onto `[band_y0, band_y1]` (identity for the native-cm posterior rows).
        """
        notable_xs = notable_x_by_track.get(track_key, None)
        if notable_xs is None:
            return
        edges = np.asarray(xbin_edges, dtype=float).reshape(-1)
        cm0, cm1 = float(edges[0]), float(edges[-1])
        cm_span: float = float(max(cm1 - cm0, 1e-9))
        band_span: float = float(band_y1) - float(band_y0)
        mapped_xs: Tuple[float, float, float, float] = tuple(float(band_y0) + ((float(v) - cm0) / cm_span) * band_span for v in notable_xs)
        long_lc, short_lc = perform_add_1D_track_bounds_lines(long_notable_x_platform_positions=mapped_xs if (track_key == 'long') else None,
                                                              short_notable_x_platform_positions=mapped_xs if (track_key == 'short') else None,
                                                              ax=ax, is_vertical=False, include_labels=False, 
                                                            #   long_override_kwargs=dict(edgecolor='#0000FFAA'), short_override_kwargs=dict(edgecolor='#FF0000AA'), 
                                                             long_override_kwargs=dict(edgecolor='#0099FFAA'), short_override_kwargs=dict(edgecolor='#F51616AA'), ## lighter colors
                                                            )
        for lc in (long_lc, short_lc):
            if lc is not None:
                # print(f'np.asarray(lc.get_linewidths(), dtype=float): {np.asarray(lc.get_linewidths(), dtype=float)}')
                # lc.set_linewidths(np.asarray(lc.get_linewidths(), dtype=float) * 0.5)
                lc.set_linewidths(np.asarray(lc.get_linewidths(), dtype=float) * 0.5) # default is 1.0, this sets it to 0.5
                lc.set_zorder(3.5)  # default zorder=-98 would hide the lines behind the opaque imshow heatmaps (zorder=2.0)
                lc.set_alpha(0.8)
        ## END for lc in (long_lc, short_lc)...


    def _subfn_draw_heuristic_subsequence_strip(ax_strip, decoder_name_str: str, event_i0: int, event_i1: int, chunk_x0: float, chunk_x1: float, is_first_chunk: bool) -> None:
        """Thin pink interval strip under one 1D posterior: one filled span + subsequence_idx label per detected heuristic subsequence."""
        ax_strip.set_facecolor('black')
        ax_strip.set_xlim(chunk_x0, chunk_x1)
        ax_strip.set_ylim(0.0, 1.0)
        ax_strip.tick_params(axis='both', which='both', bottom=False, labelbottom=False, left=False, labelleft=False)
        for spine_name in ('top', 'right', 'bottom', 'left'):
            ax_strip.spines[spine_name].set_visible(False)
        ## END for spine_name in ('top', 'right', 'bottom', 'left')...

        if is_first_chunk:
            ax_strip.set_ylabel('Subseq', fontsize=6.5, fontweight='bold')
        pink_face = (1.0, 0.412, 0.706, 0.85)  # hotpink
        pink_edge_main = '#ff1493'
        pink_edge_other = '#ff69b4'
        for ei in range(event_i0, event_i1):
            dx0 = float(display_x0s[ei])
            dx1 = float(display_x1s[ei])
            ev_t0 = float(pbe_epochs_df['start'].iloc[ei])
            ev_t1 = float(pbe_epochs_df['stop'].iloc[ei])
            ev_dur: float = max(float(ev_t1) - float(ev_t0), 1e-9)
            disp_span: float = float(dx1) - float(dx0)
            for a_row in heuristic_subseq_lookup.get((str(decoder_name_str), int(ei)), []):
                st_t = float(a_row['start_t'])
                en_t = float(a_row['end_t'])
                if (not np.isfinite(st_t)) or (not np.isfinite(en_t)) or (en_t <= st_t):
                    continue
                ## Clip to event wall-clock then map to display-x (same linear frac as spike mapping):
                st_clip = float(np.clip(st_t, ev_t0, ev_t1))
                en_clip = float(np.clip(en_t, ev_t0, ev_t1))
                if en_clip <= st_clip:
                    continue
                sx0 = float(dx0) + ((st_clip - float(ev_t0)) / ev_dur) * disp_span
                sx1 = float(dx0) + ((en_clip - float(ev_t0)) / ev_dur) * disp_span
                is_main_subseq: bool = bool(a_row.get('is_main', False))
                ax_strip.add_patch(Rectangle((sx0, 0.18), max(sx1 - sx0, 1e-6), 0.64, facecolor=pink_face, edgecolor=(pink_edge_main if is_main_subseq else pink_edge_other), linewidth=(1.4 if is_main_subseq else 0.8), zorder=5.0, clip_on=True))
                mid_x: float = 0.5 * (sx0 + sx1)
                txt = ax_strip.text(mid_x, 0.5, str(int(a_row['subsequence_idx'])), ha='center', va='center', fontsize=5.5, fontweight='bold', color='white', zorder=8.0, clip_on=True)
                txt.set_path_effects([pe.withStroke(linewidth=1.6, foreground='black')])
            ## END for a_row in heuristic_subseq_lookup.get(...)...

        ## END for ei in range(event_i0, event_i1)...


    def _subfn_format_subseq_heuristic_label(row_dict: Dict[str, Any]) -> str:
        """Bare subsequence pair `(len_excluding_intrusions, track_coverage_score)` with no field names (precision=3)."""
        with np.printoptions(precision=3, suppress=True, threshold=5):
            def _fmt_value(v) -> str:
                if v is None:
                    return ''
                try:
                    if pd.isna(v):
                        return ''
                except Exception:
                    pass
                if isinstance(v, (int, np.integer)):
                    return str(np.array([int(v)])).lstrip('[').rstrip(']')
                if isinstance(v, (float, np.floating)):
                    if not np.isfinite(float(v)):
                        return ''
                    return str(np.array([float(v)])).lstrip('[').rstrip(']')
                return f'{v}'

            len_txt: str = _fmt_value(row_dict.get('len_excluding_intrusions', None))
            tcov_txt: str = _fmt_value(row_dict.get('track_coverage_score', None))
            if (len(len_txt) < 1) and (len(tcov_txt) < 1):
                return ''
            if len(len_txt) < 1:
                return tcov_txt
            if len(tcov_txt) < 1:
                return len_txt
            return f'({len_txt}, {tcov_txt})'


    def _subfn_draw_subsequence_heuristic_labels(ax_post, decoder_name_str: str, event_i0: int, event_i1: int) -> None:
        """Tiny debug heuristic scores centered above each subsequence interval in the white gutter above `ax_post`."""
        for ei in range(event_i0, event_i1):
            dx0 = float(display_x0s[ei])
            dx1 = float(display_x1s[ei])
            ev_t0 = float(pbe_epochs_df['start'].iloc[ei])
            ev_t1 = float(pbe_epochs_df['stop'].iloc[ei])
            ev_dur: float = max(float(ev_t1) - float(ev_t0), 1e-9)
            disp_span: float = float(dx1) - float(dx0)
            for a_row in heuristic_subseq_label_lookup.get((str(decoder_name_str), int(ei)), []):
                st_t = float(a_row['start_t'])
                en_t = float(a_row['end_t'])
                if (not np.isfinite(st_t)) or (not np.isfinite(en_t)) or (en_t <= st_t):
                    continue
                st_clip = float(np.clip(st_t, ev_t0, ev_t1))
                en_clip = float(np.clip(en_t, ev_t0, ev_t1))
                if en_clip <= st_clip:
                    continue
                sx0 = float(dx0) + ((st_clip - float(ev_t0)) / ev_dur) * disp_span
                sx1 = float(dx0) + ((en_clip - float(ev_t0)) / ev_dur) * disp_span
                mid_x: float = 0.5 * (sx0 + sx1)
                label_txt: str = _subfn_format_subseq_heuristic_label(a_row)
                if len(label_txt) < 1:
                    continue
                txt = ax_post.annotate(label_txt, xy=(mid_x, 1.02), xycoords=('data', 'axes fraction'), ha='center', va='bottom', fontsize=5.25, fontweight='normal', color='#013220', zorder=40.0, clip_on=False)
                txt.set_path_effects([pe.withStroke(linewidth=0.7, foreground='white', alpha=0.75)])
            ## END for a_row in heuristic_subseq_label_lookup.get(...)...

        ## END for ei in range(event_i0, event_i1)...


    def _subfn_draw_pbe_epoch_underlabels(ax, event_i0: int, event_i1: int, fontsize: float = 6.5, epoch_id_fontsize_delta: float = 1.25, half_gap_bins: float = 1.6, y_axes_frac: float = -0.06) -> None:
        """Two vertical labels under each PBE: ``delta_rel_start_t`` (left) and epoch ID (right); pair centered on column mid.

        ``delta_rel_start_t = start_t - t_delta`` when ``t_delta`` is finite. Gap is floored from font size so rotated time text does not hide the epoch ID.
        """
        has_t_delta_lbl: bool = (t_delta is not None) and np.isfinite(float(t_delta))
        t_offset: float = float(t_delta) if has_t_delta_lbl else 0.0
        fig = ax.figure
        try:
            fig.canvas.draw()
            bbox = ax.get_window_extent()
            x_left, x_right = ax.get_xlim()
            data_per_px = float(abs(x_right - x_left)) / float(max(bbox.width, 1.0))
            font_gap_bins = float(fontsize) * 0.85 * (float(fig.dpi) / 72.0) * data_per_px
        except Exception:
            font_gap_bins = float(half_gap_bins)
        dx_nominal = float(max(float(half_gap_bins), font_gap_bins))
        xform = ax.get_xaxis_transform()
        start_kw = dict(rotation=90, ha='center', va='top', fontsize=float(fontsize), clip_on=False, color='#333333', zorder=50.0)
        id_kw = dict(rotation=90, ha='center', va='top', fontsize=float(fontsize) + float(epoch_id_fontsize_delta), fontweight='bold', clip_on=False, color='#111111', zorder=51.0)
        for ei in range(event_i0, event_i1):
            dx0 = float(display_x0s[ei])
            dx1 = float(display_x1s[ei])
            mid_x = 0.5 * (dx0 + dx1)
            width = max(dx1 - dx0, 1e-6)
            dx = float(max(0.55, min(dx_nominal, 0.42 * width)))
            start_t = float(pbe_epochs_df['start'].iloc[ei])
            if np.isfinite(start_t):
                delta_rel_start_t = float(start_t) - t_offset
                time_txt = f'{delta_rel_start_t:+.1f}' if has_t_delta_lbl else f'{start_t:.1f}'
                ax.text(mid_x - dx, float(y_axes_frac), time_txt, transform=xform, **start_kw)
            ax.text(mid_x + dx, float(y_axes_frac), f'{int(ei)}', transform=xform, **id_kw)
        ## END for ei in range(event_i0, event_i1)...


    def _subfn_render_event_chunk_figure(chunk_idx: int, total_chunks: int, event_i0: int, event_i1: int, return_fig: bool = False):
        """Render contiguous event indices `[event_i0, event_i1)` across all tracks into one Agg PIL image (or the live matplotlib figure when `return_fig=True`)."""
        is_first_chunk: bool = (chunk_idx == 0)
        is_last_chunk: bool = (chunk_idx == (total_chunks - 1))
        chunk_x0: float = float(display_x0s[event_i0]) if (event_i1 > event_i0) else 0.0
        chunk_x1: float = float(display_x1s[event_i1 - 1]) if (event_i1 > event_i0) else 1.0
        data_w_in: float = max((chunk_x1 - chunk_x0) * inches_per_bin, 1.5)
        left_pad_in: float = 1.35 if is_first_chunk else 0.0
        right_pad_in: float = 0.30 if is_last_chunk else 0.0
        fig_w_in: float = left_pad_in + data_w_in + right_pad_in
        ## Height ratios: [post, (subseq_strip), rast, spacer] × 4 decoders, then pseudo2D raw, 4-context marginals, and the optional cum. context / cum. soft occupancy accumulators:
        dec_post_h: float = float(layout_cfg['dec_post_h'])
        dec_rast_h: float = float(layout_cfg['dec_rast_h'])
        panel_gap_h: float = float(layout_cfg['panel_gap_h'])
        gs_height_ratios: List[float] = []
        for dec_i in range(4):
            gs_height_ratios.extend([dec_post_h, float(layout_cfg['subseq_strip_h']), dec_rast_h] if enable_heuristic_subseq_strips else [dec_post_h, dec_rast_h])
            gs_height_ratios.append(float(layout_cfg['dec_spacer_h']) if (dec_i < 3) else float(layout_cfg['last_dec_spacer_h']))
        ## END for dec_i in range(4)...

        rows_per_decoder: int = 4 if enable_heuristic_subseq_strips else 3
        slot_raw: int = len(gs_height_ratios)
        gs_height_ratios.extend([float(layout_cfg['pseudo2d_raw_h']), panel_gap_h])
        slot_marg: int = len(gs_height_ratios)
        gs_height_ratios.append(float(layout_cfg['context_marg_h']))
        slot_cum_ctx: Optional[int] = None
        slot_occ: Optional[int] = None
        if should_plot_context_accumulator_tracks:
            gs_height_ratios.append(panel_gap_h)
            slot_cum_ctx = len(gs_height_ratios)
            gs_height_ratios.extend([float(layout_cfg['cum_ctx_h']), panel_gap_h])
            slot_occ = len(gs_height_ratios)
            gs_height_ratios.append(float(layout_cfg['cum_occ_h']))

        ## Inches per ratio unit fixed from the original no-strip layout (ratio sum 24.06 over the 0.952-0.095 grid fraction of `figsize_height`), so `figsize_height` keeps its scale when panels are resized/omitted:
        inches_per_ratio_unit: float = float(figsize_height) * (0.952 - 0.095) / 24.06
        gs_top_margin_in: float = float(figsize_height) * (1.0 - 0.952)
        gs_bottom_margin_in: float = float(figsize_height) * 0.095
        fig_h_in: float = gs_top_margin_in + gs_bottom_margin_in + (inches_per_ratio_unit * float(np.sum(gs_height_ratios)))
        gs_top_frac: float = 1.0 - (gs_top_margin_in / fig_h_in)
        gs_bottom_frac: float = gs_bottom_margin_in / fig_h_in
        title_y_frac: float = 1.0 - ((float(figsize_height) * (1.0 - 0.981)) / fig_h_in)

        fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=int(dpi), facecolor='white')
        gs_left_frac: float = left_pad_in / fig_w_in
        gs_right_frac: float = (fig_w_in - right_pad_in) / fig_w_in
        gs = GridSpec(nrows=len(gs_height_ratios), ncols=1, figure=fig, height_ratios=gs_height_ratios, hspace=0.03,
                      left=gs_left_frac, right=gs_right_frac, top=gs_top_frac, bottom=gs_bottom_frac)

        ## Top→bottom 1D row order matches pseudo2D `origin='lower'` stack (long_LR at bottom, short_RL at top):
        display_decoder_names_top_to_bottom: List[str] = list(reversed(decoder_names))
        axes_for_borders: List[Any] = []
        for dec_i, a_name in enumerate(display_decoder_names_top_to_bottom):
            slot_post: int = dec_i * rows_per_decoder
            if enable_heuristic_subseq_strips:
                slot_strip: int = slot_post + 1
                slot_rast: int = slot_post + 2
            else:
                slot_strip = -1
                slot_rast = slot_post + 1
            ax_post = fig.add_subplot(gs[slot_post, 0])
            ax_rast = fig.add_subplot(gs[slot_rast, 0])
            ax_post.set_facecolor('black')
            ax_rast.set_facecolor(raster_bg_color)
            axes_for_borders.extend([ax_post, ax_rast])
            ax_strip = None
            if enable_heuristic_subseq_strips:
                ax_strip = fig.add_subplot(gs[slot_strip, 0])
                axes_for_borders.append(ax_strip)

            xbin_d: NDArray = decoder_xbins[a_name]
            post_ylim = (float(xbin_d[0]), float(xbin_d[-1]))
            rast_info = sorted_rasters_data[a_name]
            n_cells_d: int = int(rast_info['n_cells'])
            rast_ylim = (-0.5, float(max(n_cells_d, 1)) - 0.5)

            for ei in range(event_i0, event_i1):
                dx0 = float(display_x0s[ei])
                dx1 = float(display_x1s[ei])
                ev_alpha: float = float(per_event_draw_alpha[ei]) if (ei < len(per_event_draw_alpha)) else 1.0
                bin_is_subseq_ei: Optional[NDArray] = per_event_bin_is_subseq[ei] if (ei < len(per_event_bin_is_subseq)) else None
                post_mat = per_event_1d_posteriors[a_name][ei]
                if (post_mat is not None) and (np.size(post_mat) > 0) and (post_mat.shape[1] > 0):
                    if bin_is_subseq_ei is not None:
                        _subfn_imshow_mat_with_dual_cmaps(ax_post, post_mat, extent=(dx0, dx1, post_ylim[0], post_ylim[1]), cmap_active=posterior_cmap, cmap_masked=masked_heatmap_cmap, vmin=float(posterior_masking_value), vmax=1.0, bin_is_subseq=bin_is_subseq_ei, zorder=2.0)
                    else:
                        ax_post.imshow(post_mat, origin='lower', aspect='auto', interpolation='nearest', cmap=posterior_cmap, vmin=float(posterior_masking_value), vmax=1.0, extent=(dx0, dx1, post_ylim[0], post_ylim[1]), animated=False, zorder=2.0, alpha=ev_alpha)
                ev_t0 = float(pbe_epochs_df['start'].iloc[ei])
                ev_t1 = float(pbe_epochs_df['stop'].iloc[ei])
                disp_spk_x, disp_spk_y, disp_spk_rgba = _subfn_map_spikes_to_display_x(rast_info['spk_t'], rast_info['spk_y'], rast_info['spk_rgba'], ev_t0, ev_t1, dx0, dx1)
                if len(disp_spk_x) > 0:
                    disp_spk_rgba = np.asarray(disp_spk_rgba, dtype=float).copy()
                    if bin_is_subseq_ei is not None:
                        ## Greyscale non-subseq spikes from wall-clock membership in passing subsequence intervals:
                        intervals_ei = per_event_passing_subseq_intervals[ei] if (ei < len(per_event_passing_subseq_intervals)) else []
                        disp_span = max(float(dx1) - float(dx0), 1e-9)
                        spk_t_slice = float(ev_t0) + ((np.asarray(disp_spk_x, dtype=float) - float(dx0)) / disp_span) * (float(ev_t1) - float(ev_t0))
                        spk_is_subseq = np.zeros((len(spk_t_slice),), dtype=bool)
                        for (st_iv, en_iv) in intervals_ei:
                            in_iv = (spk_t_slice >= float(st_iv)) & (spk_t_slice < float(en_iv))
                            spk_is_subseq[in_iv] = True
                        ## END for (st_iv, en_iv) in intervals_ei...

                        non_subseq = ~spk_is_subseq
                        if np.any(non_subseq):
                            y_lum = (0.299 * disp_spk_rgba[non_subseq, 0] + 0.587 * disp_spk_rgba[non_subseq, 1] + 0.114 * disp_spk_rgba[non_subseq, 2])
                            disp_spk_rgba[non_subseq, 0] = y_lum
                            disp_spk_rgba[non_subseq, 1] = y_lum
                            disp_spk_rgba[non_subseq, 2] = y_lum
                    elif ev_alpha < 1.0:
                        disp_spk_rgba[:, 3] = np.clip(disp_spk_rgba[:, 3] * ev_alpha, 0.0, 1.0)
                    segs = np.empty((len(disp_spk_x), 2, 2), dtype=float)
                    segs[:, 0, 0] = disp_spk_x
                    segs[:, 1, 0] = disp_spk_x
                    segs[:, 0, 1] = disp_spk_y - 0.42
                    segs[:, 1, 1] = disp_spk_y + 0.42
                    ax_rast.add_collection(LineCollection(segs, colors=disp_spk_rgba, linewidths=0.72, zorder=5.0))
            ## END for ei in range(event_i0, event_i1)...

            ax_post.set_xlim(chunk_x0, chunk_x1)
            ax_post.set_ylim(*post_ylim)
            ax_rast.set_xlim(chunk_x0, chunk_x1)
            ax_rast.set_ylim(*rast_ylim)
            if bool(subseq_heuristic_enable_debug_labels) and (len(heuristic_subseq_label_lookup) > 0):
                _subfn_draw_subsequence_heuristic_labels(ax_post, decoder_name_str=a_name, event_i0=event_i0, event_i1=event_i1)
            if ax_strip is not None:
                _subfn_draw_heuristic_subsequence_strip(ax_strip, decoder_name_str=a_name, event_i0=event_i0, event_i1=event_i1, chunk_x0=chunk_x0, chunk_x1=chunk_x1, is_first_chunk=is_first_chunk)
            ## Add track endcap overlays, arranged vertically: indicator lines on the stack of separate 1D tracks on the pseudo-y axis (bottom→top: long, long, short, short across the 4 rows):
            if (long_notable_xs is not None) or (short_notable_xs is not None):
                track_key: str = 'short' if str(a_name).startswith('short') else 'long'
                _subfn_draw_track_endcap_overlay(ax_post, notable_x_by_track, track_key, xbin_d, band_y0=post_ylim[0], band_y1=post_ylim[1])
            ax_post.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            ax_rast.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            if is_first_chunk:
                pub_dec_label: str = _subfn_format_publication_decoder_label(a_name)
                ax_post.set_ylabel(f'{pub_dec_label}\nPos. (cm)', fontsize=8.0, fontweight='bold')
                ax_post.tick_params(axis='y', labelsize=6.5)
                ax_rast.set_ylabel(f'{pub_dec_label}\nUnits ({n_cells_d})', fontsize=7.0)
                ax_rast.tick_params(axis='y', labelsize=6.0)
            else:
                ax_post.tick_params(axis='y', left=False, labelleft=False)
                ax_rast.tick_params(axis='y', left=False, labelleft=False)
                ax_post.spines['left'].set_visible(False)
                ax_rast.spines['left'].set_visible(False)
                if ax_strip is not None:
                    ax_strip.spines['left'].set_visible(False)
            if not is_last_chunk:
                ax_post.spines['right'].set_visible(False)
                ax_rast.spines['right'].set_visible(False)
                if ax_strip is not None:
                    ax_strip.spines['right'].set_visible(False)
        ## END for dec_i, a_name in enumerate(display_decoder_names_top_to_bottom)...

        ax_raw = fig.add_subplot(gs[slot_raw, 0])
        ax_raw.set_facecolor('black')
        axes_for_borders.append(ax_raw)
        n_x_ref: int = int(max(1, int(pseudo2d_n_x)))
        raw_ylim = (0.0, float(4 * n_x_ref))
        for ei in range(event_i0, event_i1):
            dx0 = float(display_x0s[ei])
            dx1 = float(display_x1s[ei])
            ev_alpha = float(per_event_draw_alpha[ei]) if (ei < len(per_event_draw_alpha)) else 1.0
            bin_is_subseq_ei = per_event_bin_is_subseq[ei] if (ei < len(per_event_bin_is_subseq)) else None
            raw_mat = per_event_pseudo2d_raw[ei]
            if (raw_mat is not None) and (np.size(raw_mat) > 0) and (raw_mat.shape[1] > 0):
                if bin_is_subseq_ei is not None:
                    _subfn_imshow_mat_with_dual_cmaps(ax_raw, raw_mat, extent=(dx0, dx1, 0.0, float(raw_mat.shape[0])), cmap_active=posterior_cmap, cmap_masked=masked_heatmap_cmap, vmin=float(posterior_masking_value), vmax=1.0, bin_is_subseq=bin_is_subseq_ei, zorder=2.0)
                    line_alpha = 0.55
                else:
                    ax_raw.imshow(raw_mat, origin='lower', aspect='auto', interpolation='nearest', cmap=posterior_cmap, vmin=float(posterior_masking_value), vmax=1.0, extent=(dx0, dx1, 0.0, float(raw_mat.shape[0])), animated=False, zorder=2.0, alpha=ev_alpha)
                    line_alpha = 0.55 * ev_alpha
                for ci in range(1, 4):
                    ax_raw.axhline(float(ci * n_x_ref), color='white', linewidth=0.6, alpha=line_alpha, zorder=8.0)
        ## END for ei in range(event_i0, event_i1)...

        ax_raw.set_xlim(chunk_x0, chunk_x1)
        ax_raw.set_ylim(*raw_ylim)
        ## Track endcap overlays per context band (bottom→top: long_LR, long_RL, short_LR, short_RL — stack of separate 1D tracks on the pseudo-y axis):
        if (long_notable_xs is not None) or (short_notable_xs is not None):
            for ctx_i, ctx_name in enumerate(decoder_names):
                ctx_track_key: str = 'short' if str(ctx_name).startswith('short') else 'long'
                _subfn_draw_track_endcap_overlay(ax_raw, notable_x_by_track, ctx_track_key, pseudo2d_xbin_edges, band_y0=float(ctx_i * n_x_ref), band_y1=float((ctx_i + 1) * n_x_ref))
            ## END for ctx_i, ctx_name in enumerate(decoder_names)...

        ax_raw.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
        if is_first_chunk:
            ax_raw.set_ylabel('pseudo2D raw\n(4 contexts)', fontsize=7.5, fontweight='bold')
            ax_raw.tick_params(axis='y', left=False, labelleft=False)  # hide numeric pos ticks; use inner white context labels instead
            try:
                ## Bottom→top labels match `origin='lower'` stack; white text for contrast on dark viridis heatmap:
                PlottingHelpers.helper_matplotlib_add_pseudo2D_marginal_labels(ax_raw, y_bin_labels=[r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$'], enable_draw_decoder_colored_lines=False, should_use_ax_fraction_positioning=True,
                                                                              additional_label_kwargs=dict(color='white', fontsize=7.5, fontweight='bold', alpha=1.0))
            except Exception:
                for _yi, _lab in zip([0.5 * n_x_ref, 1.5 * n_x_ref, 2.5 * n_x_ref, 3.5 * n_x_ref], [r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$']):
                    ax_raw.annotate(_lab, (0.01, _yi), xycoords=('axes fraction', 'data'), color='white', fontsize=7.5, fontweight='bold', va='center', ha='left', zorder=40.0)
                ## END for _yi, _lab in zip(...)...

        else:
            ax_raw.tick_params(axis='y', left=False, labelleft=False)
            ax_raw.spines['left'].set_visible(False)
        if not is_last_chunk:
            ax_raw.spines['right'].set_visible(False)

        ax_marg = fig.add_subplot(gs[slot_marg, 0])
        ax_marg.set_facecolor('white')
        axes_for_borders.append(ax_marg)
        for ei in range(event_i0, event_i1):
            dx0 = float(display_x0s[ei])
            dx1 = float(display_x1s[ei])
            ev_alpha = float(per_event_draw_alpha[ei]) if (ei < len(per_event_draw_alpha)) else 1.0
            bin_is_subseq_ei = per_event_bin_is_subseq[ei] if (ei < len(per_event_bin_is_subseq)) else None
            marg_mat = per_event_context_marginals[ei]
            if (marg_mat is not None) and (np.size(marg_mat) > 0) and (marg_mat.shape[1] > 0):
                if bin_is_subseq_ei is not None:
                    _subfn_imshow_mat_with_dual_cmaps(ax_marg, marg_mat, extent=(dx0, dx1, 0.0, 4.0), cmap_active=context_cmap, cmap_masked=masked_heatmap_cmap, vmin=0.0, vmax=1.0, bin_is_subseq=bin_is_subseq_ei, zorder=2.0)
                else:
                    ax_marg.imshow(marg_mat, origin='lower', aspect='auto', interpolation='nearest', cmap=context_cmap, vmin=0.0, vmax=1.0, extent=(dx0, dx1, 0.0, 4.0), animated=False, zorder=2.0, alpha=ev_alpha)
        ## END for ei in range(event_i0, event_i1)...

        for yi in (1.0, 2.0, 3.0):
            ax_marg.axhline(yi, color='black', linewidth=0.7, alpha=0.55, zorder=8.0)
        ## END for yi in (1.0, 2.0, 3.0)...

        ax_marg.set_xlim(chunk_x0, chunk_x1)
        ax_marg.set_ylim(0.0, 4.0)
        ax_marg.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
        if is_first_chunk:
            ax_marg.set_ylabel('Context P\n(4-way)', fontsize=7.5, fontweight='bold')
            ax_marg.set_yticks([0.5, 1.5, 2.5, 3.5])
            ax_marg.set_yticklabels([r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$'], fontsize=6.5, fontweight='bold')
            fig.text(gs_left_frac, title_y_frac, f"{animal_exper_session} | PBE 4-Decoder + Rasters + pseudo2D{' + cum ctx/soft occ' if should_plot_context_accumulator_tracks else ''} ({pos_ms_tok}ms, {'held-out' if used_heldout_train_decoders else 'TrackTemplates'}; n={n_total_pbes}, sig={n_significant_pbes})", ha='left', va='bottom', fontsize=9.5, fontweight='bold')
        else:
            ax_marg.tick_params(axis='y', left=False, labelleft=False)
            ax_marg.spines['left'].set_visible(False)
        if not is_last_chunk:
            ax_marg.spines['right'].set_visible(False)

        ax_bottom = ax_marg
        if should_plot_context_accumulator_tracks:
            ## Running-cumulative 4-context marginal seconds (P(d|t)·dt); resets at Δt:
            ax_cum_ctx = fig.add_subplot(gs[slot_cum_ctx, 0])
            ax_cum_ctx.set_facecolor('black')
            axes_for_borders.append(ax_cum_ctx)
            for ei in range(event_i0, event_i1):
                dx0 = float(display_x0s[ei])
                dx1 = float(display_x1s[ei])
                ev_alpha = float(per_event_draw_alpha[ei]) if (ei < len(per_event_draw_alpha)) else 1.0
                bin_is_subseq_ei = per_event_bin_is_subseq[ei] if (ei < len(per_event_bin_is_subseq)) else None
                cum_ctx_mat = per_event_cum_context_seconds[ei]
                if (cum_ctx_mat is not None) and (np.size(cum_ctx_mat) > 0) and (cum_ctx_mat.shape[1] > 0):
                    if bin_is_subseq_ei is not None:
                        _subfn_imshow_mat_with_dual_cmaps(ax_cum_ctx, cum_ctx_mat, extent=(dx0, dx1, 0.0, 4.0), cmap_active=occupancy_cmap, cmap_masked=masked_heatmap_cmap, vmin=0.0, vmax=float(max(context_cum_vmax, 1e-9)), bin_is_subseq=bin_is_subseq_ei, zorder=2.0)
                    else:
                        ax_cum_ctx.imshow(cum_ctx_mat, origin='lower', aspect='auto', interpolation='nearest', cmap=occupancy_cmap, vmin=0.0, vmax=float(max(context_cum_vmax, 1e-9)), extent=(dx0, dx1, 0.0, 4.0), animated=False, zorder=2.0, alpha=ev_alpha)
            ## END for ei in range(event_i0, event_i1)...

            for yi in (1.0, 2.0, 3.0):
                ax_cum_ctx.axhline(yi, color='white', linewidth=0.7, alpha=0.65, zorder=8.0)
            ## END for yi in (1.0, 2.0, 3.0)...

            ax_cum_ctx.set_xlim(chunk_x0, chunk_x1)
            ax_cum_ctx.set_ylim(0.0, 4.0)
            ax_cum_ctx.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            if is_first_chunk:
                ax_cum_ctx.set_ylabel('Cum. context\n(s; 4-way)', fontsize=7.5, fontweight='bold')
                ax_cum_ctx.set_yticks([0.5, 1.5, 2.5, 3.5])
                ax_cum_ctx.set_yticklabels([r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$'], fontsize=6.5, fontweight='bold', color='white')
                ax_cum_ctx.tick_params(axis='y', colors='white', labelsize=6.5)
            else:
                ax_cum_ctx.tick_params(axis='y', left=False, labelleft=False)
                ax_cum_ctx.spines['left'].set_visible(False)
            if not is_last_chunk:
                ax_cum_ctx.spines['right'].set_visible(False)

            ## Running-cumulative joint soft occupancy (seconds), 4 decoder bands; resets at Δt:
            ax_occ = fig.add_subplot(gs[slot_occ, 0])
            ax_occ.set_facecolor('black')
            axes_for_borders.append(ax_occ)
            n_occ_pos: int = int(max(1, int(occ_n_pos)))
            n_occ_dec: int = int(len(decoder_names))
            occ_ylim = (0.0, float(n_occ_dec * n_occ_pos))
            for ei in range(event_i0, event_i1):
                dx0 = float(display_x0s[ei])
                dx1 = float(display_x1s[ei])
                ev_alpha = float(per_event_draw_alpha[ei]) if (ei < len(per_event_draw_alpha)) else 1.0
                bin_is_subseq_ei = per_event_bin_is_subseq[ei] if (ei < len(per_event_bin_is_subseq)) else None
                cum_mat = per_event_cum_soft_occupancy_seconds[ei]
                if (cum_mat is not None) and (np.size(cum_mat) > 0) and (cum_mat.shape[1] > 0):
                    if bin_is_subseq_ei is not None:
                        _subfn_imshow_mat_with_dual_cmaps(ax_occ, cum_mat, extent=(dx0, dx1, 0.0, float(cum_mat.shape[0])), cmap_active=occupancy_cmap, cmap_masked=masked_heatmap_cmap, vmin=0.0, vmax=float(max(occupancy_cum_vmax, 1e-9)), bin_is_subseq=bin_is_subseq_ei, zorder=2.0)
                        line_alpha = 0.65
                    else:
                        ax_occ.imshow(cum_mat, origin='lower', aspect='auto', interpolation='nearest', cmap=occupancy_cmap, vmin=0.0, vmax=float(max(occupancy_cum_vmax, 1e-9)), extent=(dx0, dx1, 0.0, float(cum_mat.shape[0])), animated=False, zorder=2.0, alpha=ev_alpha)
                        line_alpha = 0.65 * ev_alpha
                    for ci in range(1, n_occ_dec):
                        ax_occ.axhline(float(ci * n_occ_pos), color='white', linewidth=0.7, alpha=line_alpha, zorder=8.0)
                    ## END for ci in range(1, n_occ_dec)...

            ## END for ei in range(event_i0, event_i1)...

            ax_occ.set_xlim(chunk_x0, chunk_x1)
            ax_occ.set_ylim(*occ_ylim)
            ## Track endcap overlays per decoder band (bottom→top: long_LR, long_RL, short_LR, short_RL — stack of separate 1D tracks on the pseudo-y axis):
            if (long_notable_xs is not None) or (short_notable_xs is not None):
                for occ_di, occ_name in enumerate(decoder_names):
                    occ_track_key: str = 'short' if str(occ_name).startswith('short') else 'long'
                    _subfn_draw_track_endcap_overlay(ax_occ, notable_x_by_track, occ_track_key, decoder_xbins[decoder_names[0]], band_y0=float(occ_di * n_occ_pos), band_y1=float((occ_di + 1) * n_occ_pos))
                ## END for occ_di, occ_name in enumerate(decoder_names)...

            if is_first_chunk:
                ax_occ.set_ylabel('Cum. soft occ.\n(s; 4-dec joint)', fontsize=7.5, fontweight='bold')
                ax_occ.tick_params(axis='y', left=False, labelleft=False)
                try:
                    PlottingHelpers.helper_matplotlib_add_pseudo2D_marginal_labels(ax_occ, y_bin_labels=[r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$'], enable_draw_decoder_colored_lines=False, should_use_ax_fraction_positioning=True,
                                                                                  additional_label_kwargs=dict(color='white', fontsize=7.0, fontweight='bold', alpha=1.0))
                except Exception:
                    for _yi, _lab in zip([0.5 * n_occ_pos, 1.5 * n_occ_pos, 2.5 * n_occ_pos, 3.5 * n_occ_pos], [r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$']):
                        ax_occ.annotate(_lab, (0.01, _yi), xycoords=('axes fraction', 'data'), color='white', fontsize=7.0, fontweight='bold', va='center', ha='left', zorder=40.0)
                    ## END for _yi, _lab in zip(...)...

            else:
                ax_occ.tick_params(axis='y', left=False, labelleft=False)
                ax_occ.spines['left'].set_visible(False)
            if not is_last_chunk:
                ax_occ.spines['right'].set_visible(False)
            ax_occ.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            ax_bottom = ax_occ

        if is_first_chunk:
            cum_reset_note: str = '; cum. tracks reset at \u0394t' if should_plot_context_accumulator_tracks else ''
            ax_bottom.set_xlabel(f'PBE display bins (fixed px/bin; events concatenated{cum_reset_note})', fontsize=8.0, fontweight='bold', loc='left', labelpad=22)

        ## Vertical start_t + epoch-ID pair under each PBE column (pair centered on column mid):
        _subfn_draw_pbe_epoch_underlabels(ax_bottom, event_i0=event_i0, event_i1=event_i1, fontsize=float(layout_cfg['underlabel_start_t_fontsize']), epoch_id_fontsize_delta=float(layout_cfg['underlabel_epoch_id_fontsize_delta']))

        ## Limegreen full-column borders for heuristic-shuffle-significant events in this chunk:
        for ei in range(event_i0, event_i1):
            if not bool(is_shuffle_significant[ei]):
                continue
            dx0 = float(display_x0s[ei])
            dx1 = float(display_x1s[ei])
            ev_alpha = float(per_event_draw_alpha[ei]) if (ei < len(per_event_draw_alpha)) else 1.0
            border_edgecolor = (0.0, 1.0, 0.0, float(ev_alpha))  # limegreen with per-event alpha
            for ax in axes_for_borders:
                y0, y1 = ax.get_ylim()
                ypad = 0.01 * abs(y1 - y0)
                ax.add_patch(Rectangle((dx0, min(y0, y1) + ypad), max(dx1 - dx0, 1e-6), max(abs(y1 - y0) - (2.0 * ypad), 1e-6), fill=False, edgecolor=border_edgecolor, linewidth=2.0, zorder=30.0, clip_on=True))
            ## END for ax in axes_for_borders...

        ## END for ei in range(event_i0, event_i1)...

        ## Prominent full-height vertical bar at Long↔Short `t_delta` (mapped into concatenated display-x):
        if (plot_delta_display_x is not None) and (chunk_x0 <= float(plot_delta_display_x) <= chunk_x1):
            delta_x_fig: float = gs_left_frac + ((float(plot_delta_display_x) - chunk_x0) / max(chunk_x1 - chunk_x0, 1e-9)) * (gs_right_frac - gs_left_frac)
            delta_bar_line = Line2D(
                [delta_x_fig, delta_x_fig],
                [gs_bottom_frac, gs_top_frac],
                transform=fig.transFigure,
                color='#000000',
                linewidth=4.5,
                solid_capstyle='butt',
                zorder=100.0,
            )
            delta_bar_line.set_path_effects([pe.withStroke(linewidth=7.5, foreground='white')])
            fig.add_artist(delta_bar_line)
            if (chunk_x0 < float(plot_delta_display_x) < chunk_x1) or (total_chunks == 1):
                fig.text(
                    delta_x_fig,
                    gs_top_frac + 0.004,
                    '\u0394t',
                    ha='center',
                    va='bottom',
                    fontsize=8.5,
                    fontweight='bold',
                    color='white',
                    bbox=dict(boxstyle='round,pad=0.20', facecolor='#000000', edgecolor='white', linewidth=0.9),
                    zorder=110.0,
                )

        if return_fig:
            return fig
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=int(dpi), facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert('RGBA')

    try:
        assert self.collected_outputs_path.exists(), f"collected_outputs_path: '{self.collected_outputs_path}' does not exist!"
        global_computation_results = curr_active_pipeline.global_computation_results

        missing_prereqs: List[str] = []
        if 'DirectionalLaps' not in global_computation_results.computed_data:
            missing_prereqs.append('split_to_directional_laps')
        if 'DirectionalMergedDecoders' not in global_computation_results.computed_data:
            missing_prereqs.append('merged_directional_placefields')
        if len(missing_prereqs) > 0:
            print(f'\tcomputing missing global prerequisites: {missing_prereqs}', flush=True)
            curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=missing_prereqs, enabled_filter_names=None, fail_on_exception=True, debug_print=False)

        _requested_tt: Dict[str, Any] = {
            'laps_decoding_time_bin_size': float(active_ripple_decoding_time_bin_size),
            'should_filter_inactive_bins_before_split': bool(should_filter_inactive_bins_before_split),
            'min_num_spikes_per_bin_to_be_considered_active': int(min_num_spikes_per_bin_to_be_considered_active),
            'min_num_unique_active_neurons_per_time_bin': min_num_unique_active_neurons_per_time_bin,
        }
        if train_test_full_lap is not None:
            _requested_tt['train_test_full_lap'] = bool(train_test_full_lap)
        _needs_tt_recompute, _tt_comp_kwargs = TrainTestLapsSplitting.resolve_needs_train_test_split_recompute(curr_active_pipeline, requested=_requested_tt)
        if _needs_tt_recompute or ('TrainTestSplit' not in global_computation_results.computed_data):
            print(f'\trecomputing directional_train_test_split (needs_recompute={_needs_tt_recompute}, kwargs={_tt_comp_kwargs})', flush=True)
            try:
                curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['directional_train_test_split'], computation_kwargs_list=[dict(_tt_comp_kwargs)], enabled_filter_names=None, fail_on_exception=False, debug_print=False)
            except Exception as tt_err:
                print(f'WARN: directional_train_test_split recompute failed: {tt_err}', flush=True)

        rank_order_results = global_computation_results.computed_data.get('RankOrder', None)
        if rank_order_results is not None:
            minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
            included_qclu_values: List[int] = rank_order_results.included_qclu_values
        else:
            minimum_inclusion_fr_Hz = global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
            included_qclu_values = global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values

        directional_laps_results = global_computation_results.computed_data['DirectionalLaps']
        track_templates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values)
        tmpl_decoders_dict: Dict[str, BasePositionDecoder] = track_templates.get_decoders_dict()
        decoder_names: List[str] = list(TrackTemplates.get_decoder_names())

        train_test_split_result = global_computation_results.computed_data.get('TrainTestSplit', None)
        active_decoders_dict: Optional[Dict[str, BasePositionDecoder]] = None
        used_heldout_train_decoders: bool = False
        if (train_test_split_result is not None) and (train_test_split_result.train_lap_specific_pf1D_Decoder_dict is not None) and (len(train_test_split_result.train_lap_specific_pf1D_Decoder_dict) > 0):
            heldout_raw = train_test_split_result.train_lap_specific_pf1D_Decoder_dict
            if curr_active_pipeline.is_kdiba_session():
                cleaned_heldout: Dict[str, BasePositionDecoder] = {}
                for dec_name, a_dec in heldout_raw.items():
                    if (dec_name in tmpl_decoders_dict) and (a_dec is not None) and (getattr(a_dec, 'neuron_IDs', None) is not None) and (getattr(tmpl_decoders_dict[dec_name], 'neuron_IDs', None) is not None):
                        allowed_ids = np.asarray(tmpl_decoders_dict[dec_name].neuron_IDs)
                        curr_ids = np.asarray(a_dec.neuron_IDs)
                        keep_ids = allowed_ids[np.isin(allowed_ids, curr_ids)]
                        if not np.array_equal(curr_ids, keep_ids):
                            a_dec = a_dec.get_by_id(keep_ids)
                    cleaned_heldout[dec_name] = a_dec
                ## END for dec_name, a_dec in heldout_raw.items()...

                active_decoders_dict = cleaned_heldout
            else:
                active_decoders_dict = dict(heldout_raw)
            used_heldout_train_decoders = True
        else:
            print('WARN: held-out TrainTestSplit decoders unavailable; falling back to TrackTemplates.get_decoders_dict() for PBE concat export', flush=True)
            active_decoders_dict = dict(tmpl_decoders_dict)

        long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()
        t_delta: Optional[float] = None
        if curr_active_pipeline.is_kdiba_session():
            t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
        else:
            global_pos_df: pd.DataFrame = deepcopy(curr_active_pipeline.filtered_sessions[global_epoch_name].position.to_dataframe())
            t_start = float(np.nanmin(global_pos_df['t'].to_numpy(dtype=float)))
            t_end = float(np.nanmax(global_pos_df['t'].to_numpy(dtype=float)))
        t_start = float(t_start)
        t_end = float(t_end)

        directional_merged_decoders_result = global_computation_results.computed_data['DirectionalMergedDecoders']
        pbe_epochs_df, resolved_pbe_source = _subfn_build_pbe_epochs_df(curr_active_pipeline, global_epoch_name_str=global_epoch_name, t_bound_start=t_start, t_bound_end=t_end, preferred_source=pbe_epochs_source, merged_decoders_res=directional_merged_decoders_result)
        ## Drop PBEs shorter than one decoding bin:
        if len(pbe_epochs_df) > 0:
            pbe_epochs_df = pbe_epochs_df[pbe_epochs_df['duration'] > float(active_ripple_decoding_time_bin_size)].reset_index(drop=True)
        n_total_pbes: int = int(len(pbe_epochs_df))
        if n_total_pbes == 0:
            raise ValueError(f'No PBE epochs found (source={resolved_pbe_source}) after duration filter for session export.')

        global_spikes_df: pd.DataFrame = deepcopy(get_proper_global_spikes_df(curr_active_pipeline, minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values))
        sorted_rasters_data: Dict[str, Dict[str, Any]] = _subfn_prepare_decoder_sorted_spikes(decoders_map=active_decoders_dict, decoder_names_list=decoder_names, spikes_df_in=global_spikes_df)

        pbe_epochs_for_decode = pbe_epochs_df[['start', 'stop']].copy()
        pbe_epochs_for_decode['label'] = np.arange(len(pbe_epochs_for_decode), dtype=int)
        pbe_filter_epochs = ensure_Epoch(pbe_epochs_for_decode)
        eff_tbin: float = float(active_ripple_decoding_time_bin_size)
        print(f'\tdecoding {n_total_pbes} PBEs across 4 1D decoders + pseudo2D at dt={eff_tbin}s (heldout={used_heldout_train_decoders}, source={resolved_pbe_source})...', flush=True)

        ## Always decode on the resolved PBE epoch set so posterior indices, rasters, and significance joins share the same start/stop order:
        decoder_1d_results: Dict[str, DecodedFilterEpochsResult] = {}
        for a_name in decoder_names:
            a_decoder = active_decoders_dict[a_name]
            dec_spikes_arg = None if is_clusterless_position_decoder(a_decoder) else deepcopy(global_spikes_df)
            decoder_1d_results[a_name] = a_decoder.decode_specific_epochs(spikes_df=dec_spikes_arg, filter_epochs=deepcopy(pbe_filter_epochs), decoding_time_bin_size=eff_tbin, debug_print=False)
        ## END for a_name in decoder_names...

        ## Parent-PBE Pseudo2D decode, done once up front: v2 spatial subsequences use its per-decoder mass share; reused below for figures/H5 while `pbe_filter_epochs` still refers to the parent PBEs:
        pseudo2D_decoder: BasePositionDecoder = directional_merged_decoders_result.all_directional_pf1D_Decoder
        parent_pbe_filter_epochs = pbe_filter_epochs
        parent_pseudo2d_result: DecodedFilterEpochsResult = pseudo2D_decoder.decode_specific_epochs(spikes_df=deepcopy(global_spikes_df), filter_epochs=deepcopy(parent_pbe_filter_epochs), decoding_time_bin_size=eff_tbin, debug_print=False)

        ## Heuristic subsequence intervals (pink strips and/or PBE_epochs_from_subsequences / debug labels); computed on this figure's 1D parent-PBE decodes:
        enable_heuristic_subseq_strips: bool = False
        heuristic_subseq_lookup: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        heuristic_subseq_label_lookup: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        ripple_subsequences_df: Optional[pd.DataFrame] = None
        need_heuristic_subsequences: bool = bool(split_PBEs_on_heuristic_subsequences) or bool(use_PBE_epochs_from_subsequences) or bool(subseq_heuristic_enable_debug_labels)
        if need_heuristic_subsequences:
            try:
                from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicReplayScoring, HeuristicsResult
                decoder_track_length_dict = track_templates.get_track_length_dict()
                a_same_thresh_cm: float = float(decoder_track_length_dict.get('long_LR', 214.0)) * 0.05
                print(f'\tcomputing heuristic subsequences (same_thresh_cm={a_same_thresh_cm}; strips={bool(split_PBEs_on_heuristic_subsequences)}, use_as_pbe_epochs={bool(use_PBE_epochs_from_subsequences)}, debug_labels={bool(subseq_heuristic_enable_debug_labels)})...', flush=True)
                decoder_1d_results, _heur_scores, heur_partition_result_dict = HeuristicReplayScoring.compute_all_heuristic_scores(track_templates=track_templates, a_decoded_filter_epochs_decoder_result_dict=decoder_1d_results, max_ignore_bins=2, same_thresh_cm=a_same_thresh_cm, max_jump_distance_cm=60.0)
                ripple_subsequences_df = HeuristicsResult.build_ripple_subsequences_df(partition_result_dict=heur_partition_result_dict, a_decoded_filter_epochs_decoder_result_dict=decoder_1d_results)
                n_subseq_rows: int = int(len(ripple_subsequences_df)) if (ripple_subsequences_df is not None) else 0
                callback_outputs['n_heuristic_subsequence_rows'] = n_subseq_rows
                ## Pink strips only when displaying full parent PBEs (disabled when events are replaced by subsequences):
                if bool(split_PBEs_on_heuristic_subsequences) and (not bool(use_PBE_epochs_from_subsequences)) and (ripple_subsequences_df is not None) and (n_subseq_rows > 0):
                    pbe_starts_for_match = pbe_epochs_df['start'].to_numpy(dtype=float)
                    for _, sub_row in ripple_subsequences_df.iterrows():
                        dec_key: str = str(sub_row['decoder_name'])
                        parent_st = float(sub_row['parent_epoch_start']) if pd.notna(sub_row.get('parent_epoch_start', np.nan)) else np.nan
                        if not np.isfinite(parent_st):
                            continue
                        match_idxs = np.where(np.isfinite(pbe_starts_for_match) & (np.abs(pbe_starts_for_match - parent_st) <= 0.01))[0]
                        if len(match_idxs) == 0:
                            ## Fall back to epoch_idx when parent start match fails:
                            ei_fallback = int(sub_row['epoch_idx']) if ('epoch_idx' in sub_row.index and pd.notna(sub_row['epoch_idx'])) else -1
                            if (ei_fallback < 0) or (ei_fallback >= n_total_pbes):
                                continue
                            match_idxs = np.asarray([ei_fallback], dtype=int)
                        for ei_m in match_idxs:
                            heuristic_subseq_lookup.setdefault((dec_key, int(ei_m)), []).append({
                                'start_t': float(sub_row['start_t']) if pd.notna(sub_row.get('start_t', np.nan)) else np.nan,
                                'end_t': float(sub_row['end_t']) if pd.notna(sub_row.get('end_t', np.nan)) else np.nan,
                                'subsequence_idx': int(sub_row['subsequence_idx']) if pd.notna(sub_row.get('subsequence_idx', np.nan)) else -1,
                                'is_main': bool(sub_row['is_main']) if ('is_main' in sub_row.index and pd.notna(sub_row.get('is_main', np.nan))) else False,
                            })
                        ## END for ei_m in match_idxs...

                    ## END for _, sub_row in ripple_subsequences_df.iterrows()...

                    enable_heuristic_subseq_strips = True
                    print(f'\theuristic subsequence strips enabled: {n_subseq_rows} rows across {len(heuristic_subseq_lookup)} decoder×event keys', flush=True)
                elif bool(split_PBEs_on_heuristic_subsequences) and (not bool(use_PBE_epochs_from_subsequences)):
                    print('WARN: heuristic subsequences DF empty; skipping pink strip overlays.', flush=True)
            except Exception as heur_err:
                print(f'WARN: heuristic subsequence compute/overlay failed ({heur_err}); continuing without pink strips.', flush=True)
                if debug_print:
                    traceback.print_exc()
                enable_heuristic_subseq_strips = False
                heuristic_subseq_lookup = {}
                heuristic_subseq_label_lookup = {}
                ripple_subsequences_df = None
                callback_outputs['n_heuristic_subsequence_rows'] = None
                if bool(use_PBE_epochs_from_subsequences):
                    raise ValueError(f'use_PBE_epochs_from_subsequences=True but heuristic subsequence compute failed: {heur_err}') from heur_err
        callback_outputs['split_PBEs_on_heuristic_subsequences'] = bool(enable_heuristic_subseq_strips)

        ## Spatial subsequences on the parent-PBE decodes (before any subsequence re-decode replaces decoder_1d_results):
        spatial_subsequences_df: Optional[pd.DataFrame] = None
        spatial_subsequences_v2_df: Optional[pd.DataFrame] = None
        posterior_flow_trajectories_df: Optional[pd.DataFrame] = None
        spatial_decoder_results_ref = None
        spatial_parent_epochs_ref: Optional[pd.DataFrame] = None
        spatial_x_edges: Dict[str, NDArray] = {}
        spatial_track_lengths: Dict[str, float] = {}
        spatial_same_thresh_cm: float = 10.7
        if bool(export_spatial_subsequences):
            try:
                from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
                spatial_track_lengths = dict(track_templates.get_track_length_dict())
                spatial_same_thresh_cm = float(spatial_track_lengths.get('long_LR', 214.0)) * 0.05
                for a_name in decoder_names:
                    a_dec = active_decoders_dict.get(a_name, None)
                    xbin = getattr(a_dec, 'xbin', None) if (a_dec is not None) else None
                    if xbin is None:
                        xbin = tmpl_decoders_dict[a_name].xbin
                    spatial_x_edges[a_name] = np.asarray(xbin, dtype=float).reshape(-1)
                ## END for a_name in decoder_names...

                spatial_decoder_results_ref = decoder_1d_results
                spatial_parent_epochs_ref = pbe_epochs_df[['start', 'stop']].copy()
                print(f'\textracting display-only spatial subsequences (same_thresh_cm={spatial_same_thresh_cm}, n_pbes={int(len(spatial_parent_epochs_ref))}; canonical CSVs come from spatial_subsequence_extraction)...', flush=True)
                spatial_subsequences_df = SpatialSubsequenceExtraction.extract_from_decoded_results(decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), x_edges_by_decoder=spatial_x_edges, parent_epochs_df=spatial_parent_epochs_ref, same_thresh_cm=float(spatial_same_thresh_cm), max_ignore_bins=2, max_jump_distance_cm=60.0, decoder_track_length_by_decoder=spatial_track_lengths)
                n_spatial_rows: int = int(len(spatial_subsequences_df)) if (spatial_subsequences_df is not None) else 0
                print(f'\tdisplay-only spatial_subsequences_df ({n_spatial_rows} rows); not written to CSV', flush=True)
            except Exception as spatial_err:
                print(f'WARN: display-only spatial subsequence extraction failed ({spatial_err}); continuing without spatial figures.', flush=True)
                if debug_print:
                    traceback.print_exc()
                spatial_subsequences_df = None
                callback_outputs['n_spatial_subsequence_rows'] = None

            if bool(export_spatial_subsequences_v2):
                try:
                    if spatial_decoder_results_ref is None:
                        raise RuntimeError('parent-PBE decoder results were not prepared')
                    from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
                    print(f'\textracting display-only spatial subsequences v2 (same_thresh_cm={spatial_same_thresh_cm}, n_pbes={int(len(spatial_parent_epochs_ref))}, v2 overrides={spatial_subsequences_v2_params}; canonical CSV comes from spatial_subsequence_extraction)...', flush=True)
                    spatial_subsequences_v2_df = SpatialSubsequenceExtraction.extract_from_decoded_results(decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), x_edges_by_decoder=spatial_x_edges, parent_epochs_df=spatial_parent_epochs_ref, same_thresh_cm=float(spatial_same_thresh_cm), max_ignore_bins=2, max_jump_distance_cm=60.0, decoder_track_length_by_decoder=spatial_track_lengths,
                        algorithm='v2', pseudo2d_result=parent_pseudo2d_result, pseudo2d_decoder_names=list(decoder_names), v2_params=spatial_subsequences_v2_params)
                    n_spatial_v2_rows: int = int(len(spatial_subsequences_v2_df)) if (spatial_subsequences_v2_df is not None) else 0
                    print(f'\tdisplay-only spatial_subsequences_v2_df ({n_spatial_v2_rows} rows); not written to CSV', flush=True)
                except Exception as spatial_v2_err:
                    print(f'WARN: display-only spatial subsequence v2 extraction failed ({spatial_v2_err}); continuing without v2 figures.', flush=True)
                    if debug_print:
                        traceback.print_exc()
                    callback_outputs['n_spatial_subsequence_v2_rows'] = None

            try:
                if spatial_decoder_results_ref is None:
                    raise RuntimeError('parent-PBE decoder results were not prepared')
                from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
                print(f'\textracting posterior flow trajectories (n_pbes={int(len(spatial_parent_epochs_ref)) if (spatial_parent_epochs_ref is not None) else 0})...', flush=True)
                posterior_flow_trajectories_df = SpatialSubsequenceExtraction.extract_flow_trajectories_from_decoded_results(decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), x_edges_by_decoder=spatial_x_edges, parent_epochs_df=spatial_parent_epochs_ref)
                n_flow_rows: int = int(len(posterior_flow_trajectories_df)) if (posterior_flow_trajectories_df is not None) else 0
                callback_outputs['n_posterior_flow_trajectory_rows'] = n_flow_rows
                flow_tbin_size_str: str = f"{round(float(eff_tbin), ndigits=5)}"
                flow_csv_path, _flow_csv_filename, _flow_csv_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=str(self.BATCH_DATE_TO_USE), data_identifier_str=f'(posterior_flow_trajectories_df)_tbin-{flow_tbin_size_str}', parent_output_path=self.collected_outputs_path.resolve(), out_extension='.csv')
                (posterior_flow_trajectories_df if posterior_flow_trajectories_df is not None else pd.DataFrame()).to_csv(flow_csv_path)
                callback_outputs['posterior_flow_trajectories_csv_path'] = flow_csv_path
                print(f'\texported posterior_flow_trajectories_df ({n_flow_rows} rows) -> {Path(flow_csv_path).resolve().as_uri()}', flush=True)
            except Exception as flow_err:
                print(f'WARN: posterior flow trajectory extraction failed ({flow_err}); continuing without flow CSV/figure.', flush=True)
                if debug_print:
                    traceback.print_exc()
                posterior_flow_trajectories_df = None
                callback_outputs['n_posterior_flow_trajectory_rows'] = None

        ## Promote filtered subsequences → CSV + display masking / replace when enabled:
        PBE_epochs_from_subsequences_df: Optional[pd.DataFrame] = None
        per_event_draw_alpha: NDArray = np.ones((int(n_total_pbes),), dtype=float)
        per_event_passing_subseq_intervals: List[List[Tuple[float, float]]] = [[] for _ in range(int(n_total_pbes))]
        per_event_bin_is_subseq: List[Optional[NDArray]] = []
        effective_keep_masked: bool = bool(use_PBE_epochs_from_subsequences) and bool(keep_non_subsequence_PBEs_masked)
        callback_outputs['keep_non_subsequence_PBEs_masked'] = bool(effective_keep_masked)
        if bool(use_PBE_epochs_from_subsequences):
            if ripple_subsequences_df is None:
                raise ValueError('use_PBE_epochs_from_subsequences=True but ripple_subsequences_df is unavailable.')
            parent_pbe_epochs_df: pd.DataFrame = pbe_epochs_df[['start', 'stop', 'mid', 'duration']].copy().reset_index(drop=True)
            print(f'\tbuilding PBE_epochs_from_subsequences_df from {int(len(ripple_subsequences_df))} heuristic subsequence rows...', flush=True)
            from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicsResult
            PBE_epochs_from_subsequences_df = HeuristicsResult.build_PBE_epochs_from_subsequences_df(ripple_subsequences_df_in=ripple_subsequences_df, spikes_df_in=global_spikes_df, track_templates_obj=track_templates, pipeline_obj=curr_active_pipeline, required_min_percentage_of_active_cells_val=required_min_percentage_of_active_cells, min_num_time_bins=min_num_time_bins_for_subsequence_pbe, subseq_len_ignoring_intrusions=subseq_len_ignoring_intrusions, subseq_track_coverage_score=subseq_track_coverage_score, time_bin_size=float(eff_tbin))
            n_passing_subseq: int = int(len(PBE_epochs_from_subsequences_df)) if (PBE_epochs_from_subsequences_df is not None) else 0
            callback_outputs['n_pbe_epochs_from_subsequences'] = n_passing_subseq
            ## Always attempt CSV export (including empty):
            a_tbin_size_str: str = f"{round(float(eff_tbin), ndigits=5)}"
            a_data_identifier_str: str = f'(PBE_epochs_from_subsequences_df)_tbin-{a_tbin_size_str}'
            csv_out_path, _csv_filename, _csv_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=str(self.BATCH_DATE_TO_USE), data_identifier_str=a_data_identifier_str, parent_output_path=self.collected_outputs_path.resolve(), out_extension='.csv')
            (PBE_epochs_from_subsequences_df if PBE_epochs_from_subsequences_df is not None else pd.DataFrame()).to_csv(csv_out_path)
            callback_outputs['PBE_epochs_from_subsequences_csv_path'] = csv_out_path
            print(f'\texported PBE_epochs_from_subsequences_df ({n_passing_subseq} rows) -> {Path(csv_out_path).resolve().as_uri()}', flush=True)
            if n_passing_subseq < 1:
                raise ValueError('use_PBE_epochs_from_subsequences=True but no subsequences passed inclusion criteria (min bins / heuristic length+coverage / min unique aclus).')

            ## Dedupe unique (start, stop) for figure use; keep first decoder×subsequence row's parent metadata:
            display_subseq_epochs_df: pd.DataFrame = PBE_epochs_from_subsequences_df.drop_duplicates(subset=['start', 'stop'], keep='first').copy().reset_index(drop=True)
            display_subseq_epochs_df['duration'] = display_subseq_epochs_df['stop'] - display_subseq_epochs_df['start']
            display_subseq_epochs_df['mid'] = 0.5 * (display_subseq_epochs_df['start'] + display_subseq_epochs_df['stop'])
            n_display_subseq: int = int(len(display_subseq_epochs_df))
            callback_outputs['n_display_subsequence_events'] = n_display_subseq

            if bool(effective_keep_masked):
                ## Keep parent PBE columns only; map passing subsequences onto parents for dual-cmap in-place masking:
                pbe_epochs_df = parent_pbe_epochs_df.copy().reset_index(drop=True)
                n_total_pbes = int(len(pbe_epochs_df))
                per_event_draw_alpha = np.ones((n_total_pbes,), dtype=float)
                per_event_passing_subseq_intervals = [[] for _ in range(n_total_pbes)]
                pbe_starts_for_match = pbe_epochs_df['start'].to_numpy(dtype=float)
                for _, sub_row in display_subseq_epochs_df.iterrows():
                    parent_st = float(sub_row['parent_epoch_start']) if ('parent_epoch_start' in sub_row.index and pd.notna(sub_row.get('parent_epoch_start', np.nan))) else np.nan
                    st_t = float(sub_row['start']) if pd.notna(sub_row.get('start', np.nan)) else np.nan
                    en_t = float(sub_row['stop']) if pd.notna(sub_row.get('stop', np.nan)) else np.nan
                    if (not np.isfinite(st_t)) or (not np.isfinite(en_t)) or (en_t <= st_t):
                        continue
                    match_idxs = np.asarray([], dtype=int)
                    if np.isfinite(parent_st):
                        match_idxs = np.where(np.isfinite(pbe_starts_for_match) & (np.abs(pbe_starts_for_match - parent_st) <= 0.01))[0]
                    if len(match_idxs) == 0:
                        ei_fallback = int(sub_row['epoch_idx']) if ('epoch_idx' in sub_row.index and pd.notna(sub_row.get('epoch_idx', np.nan))) else -1
                        if (ei_fallback >= 0) and (ei_fallback < n_total_pbes):
                            match_idxs = np.asarray([ei_fallback], dtype=int)
                    for ei_m in match_idxs:
                        per_event_passing_subseq_intervals[int(ei_m)].append((float(st_t), float(en_t)))
                    ## END for ei_m in match_idxs...

                ## END for _, sub_row in display_subseq_epochs_df.iterrows()...

                n_parents_with_subseq: int = int(np.sum([len(v) > 0 for v in per_event_passing_subseq_intervals]))
                callback_outputs['n_masked_parent_pbe_events'] = int(n_total_pbes)
                print(f'\tkeep_non_subsequence_PBEs_masked (in-place): {n_total_pbes} parent PBE columns; {n_display_subseq} passing subsequence intervals covering {n_parents_with_subseq} parents (non-subseq bins cmap={masked_pbe_cmap})', flush=True)
                ## Reuse parent decode — do not re-decode:
            else:
                pbe_epochs_df = display_subseq_epochs_df[['start', 'stop', 'mid', 'duration']].copy().reset_index(drop=True)
                n_total_pbes = int(len(pbe_epochs_df))
                per_event_draw_alpha = np.ones((n_total_pbes,), dtype=float)
                per_event_passing_subseq_intervals = [[] for _ in range(n_total_pbes)]
                callback_outputs['n_masked_parent_pbe_events'] = 0
                print(f'\treplace-only subsequence display: {n_total_pbes} subsequence-derived PBE events (from {n_passing_subseq} passing decoder×subsequence rows)', flush=True)
                pbe_epochs_for_decode = pbe_epochs_df[['start', 'stop']].copy()
                pbe_epochs_for_decode['label'] = np.arange(len(pbe_epochs_for_decode), dtype=int)
                pbe_filter_epochs = ensure_Epoch(pbe_epochs_for_decode)
                print(f'\tre-decoding {n_total_pbes} display PBE events for figure export...', flush=True)
                decoder_1d_results = {}
                for a_name in decoder_names:
                    a_decoder = active_decoders_dict[a_name]
                    dec_spikes_arg = None if is_clusterless_position_decoder(a_decoder) else deepcopy(global_spikes_df)
                    decoder_1d_results[a_name] = a_decoder.decode_specific_epochs(spikes_df=dec_spikes_arg, filter_epochs=deepcopy(pbe_filter_epochs), decoding_time_bin_size=eff_tbin, debug_print=False)
                ## END for a_name in decoder_names...

            ## Subsequence figure mode — disable pink parent-PBE strips (in-place opacity or replace columns handle emphasis):
            enable_heuristic_subseq_strips = False
            heuristic_subseq_lookup = {}
            callback_outputs['split_PBEs_on_heuristic_subsequences'] = False
        callback_outputs['use_PBE_epochs_from_subsequences'] = bool(use_PBE_epochs_from_subsequences)

        ## Debug heuristic labels: only inclusion-passing subsequences (colored cmap bins), not gray non-included:
        label_src_df: Optional[pd.DataFrame] = None
        if bool(subseq_heuristic_enable_debug_labels):
            if bool(use_PBE_epochs_from_subsequences) and (PBE_epochs_from_subsequences_df is not None) and (int(len(PBE_epochs_from_subsequences_df)) > 0):
                label_src_df = PBE_epochs_from_subsequences_df
            elif (ripple_subsequences_df is not None) and (int(len(ripple_subsequences_df)) > 0):
                label_src_df = ripple_subsequences_df
        if bool(subseq_heuristic_enable_debug_labels) and (label_src_df is not None) and (int(len(label_src_df)) > 0):
            heuristic_subseq_label_lookup = {}
            pbe_starts_for_labels = pbe_epochs_df['start'].to_numpy(dtype=float)
            metric_cols: List[str] = ['track_coverage_score', 'len_excluding_intrusions', 'total_distance_traveled', 'forwardicity']
            for _, sub_row in label_src_df.iterrows():
                dec_key = str(sub_row['decoder_name']) if ('decoder_name' in sub_row.index) else ''
                if ('start_t' in sub_row.index) and pd.notna(sub_row.get('start_t', np.nan)):
                    st_t = float(sub_row['start_t'])
                elif ('start' in sub_row.index) and pd.notna(sub_row.get('start', np.nan)):
                    st_t = float(sub_row['start'])
                else:
                    st_t = np.nan
                if ('end_t' in sub_row.index) and pd.notna(sub_row.get('end_t', np.nan)):
                    en_t = float(sub_row['end_t'])
                elif ('stop' in sub_row.index) and pd.notna(sub_row.get('stop', np.nan)):
                    en_t = float(sub_row['stop'])
                else:
                    en_t = np.nan
                parent_st = float(sub_row['parent_epoch_start']) if ('parent_epoch_start' in sub_row.index and pd.notna(sub_row.get('parent_epoch_start', np.nan))) else np.nan
                match_idxs = np.asarray([], dtype=int)
                if np.isfinite(parent_st):
                    match_idxs = np.where(np.isfinite(pbe_starts_for_labels) & (np.abs(pbe_starts_for_labels - parent_st) <= 0.01))[0]
                if (len(match_idxs) == 0) and np.isfinite(st_t):
                    ## Replace-mode / direct interval match against display event starts:
                    match_idxs = np.where(np.isfinite(pbe_starts_for_labels) & (np.abs(pbe_starts_for_labels - st_t) <= 0.01))[0]
                if len(match_idxs) == 0:
                    ei_fallback = int(sub_row['epoch_idx']) if ('epoch_idx' in sub_row.index and pd.notna(sub_row.get('epoch_idx', np.nan))) else -1
                    if (ei_fallback >= 0) and (ei_fallback < int(n_total_pbes)):
                        match_idxs = np.asarray([ei_fallback], dtype=int)
                if len(match_idxs) == 0:
                    continue
                entry: Dict[str, Any] = {
                    'start_t': st_t,
                    'end_t': en_t,
                    'subsequence_idx': int(sub_row['subsequence_idx']) if ('subsequence_idx' in sub_row.index and pd.notna(sub_row.get('subsequence_idx', np.nan))) else -1,
                    'is_main': bool(sub_row['is_main']) if ('is_main' in sub_row.index and pd.notna(sub_row.get('is_main', np.nan))) else False,
                }
                for col_key in metric_cols:
                    if col_key in sub_row.index and pd.notna(sub_row.get(col_key, np.nan)):
                        entry[col_key] = sub_row[col_key]
                ## END for col_key in metric_cols...

                for ei_m in match_idxs:
                    heuristic_subseq_label_lookup.setdefault((dec_key, int(ei_m)), []).append(entry)
                ## END for ei_m in match_idxs...

            ## END for _, sub_row in label_src_df.iterrows()...

            n_label_entries: int = int(np.sum([len(v) for v in heuristic_subseq_label_lookup.values()]))
            callback_outputs['n_subseq_heuristic_debug_label_entries'] = n_label_entries
            print(f'\tsubseq heuristic debug labels (included-only): {n_label_entries} entries across {len(heuristic_subseq_label_lookup)} decoder×event keys', flush=True)
        else:
            heuristic_subseq_label_lookup = {}
            callback_outputs['n_subseq_heuristic_debug_label_entries'] = 0

        if pbe_filter_epochs is parent_pbe_filter_epochs:
            pseudo2d_result: DecodedFilterEpochsResult = parent_pseudo2d_result
        else:
            pseudo2d_result: DecodedFilterEpochsResult = pseudo2D_decoder.decode_specific_epochs(spikes_df=deepcopy(global_spikes_df), filter_epochs=deepcopy(pbe_filter_epochs), decoding_time_bin_size=eff_tbin, debug_print=False)

        ## Parent-PBE `(decoded_posteriors)_tbin-*.h5` beside spatial/flow CSVs (same wall-clock starts for epoch browser):
        if bool(export_decoded_posteriors_h5):
            try:
                from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting
                ripple_dict_for_h5 = deepcopy(spatial_decoder_results_ref) if (spatial_decoder_results_ref is not None) else deepcopy(decoder_1d_results)
                if (spatial_parent_epochs_ref is not None) and (spatial_decoder_results_ref is not None) and (spatial_decoder_results_ref is not decoder_1d_results):
                    ## Replace-mode figure re-decoded subsequence epochs; use the parent Pseudo2D so H5 matches spatial CSV parents:
                    pseudo2d_for_h5 = parent_pseudo2d_result
                else:
                    pseudo2d_for_h5 = pseudo2d_result
                posteriors_h5_path: Path = PosteriorExporting.build_custom_export_to_h5_path(curr_active_pipeline, output_date_str=str(self.BATCH_DATE_TO_USE), data_identifier_str='(decoded_posteriors)', a_tbin_size=float(eff_tbin), parent_output_path=self.collected_outputs_path.resolve())
                _parent_save_context = curr_active_pipeline.build_display_context_for_session('save_decoded_posteriors_to_HDF5')
                _shared_xbin = deepcopy(getattr(active_decoders_dict.get(decoder_names[0], None), 'xbin', None) if (len(decoder_names) > 0) else None)
                if _shared_xbin is None:
                    _shared_xbin = deepcopy(tmpl_decoders_dict[decoder_names[0]].xbin)
                _shared_pos_df = deepcopy(curr_active_pipeline.sess.position.to_dataframe())
                PosteriorExporting.perform_save_all_decoded_posteriors_to_HDF5(decoder_laps_filter_epochs_decoder_result_dict=None, decoder_ripple_filter_epochs_decoder_result_dict=ripple_dict_for_h5, _save_context=_parent_save_context, save_path=posteriors_h5_path,
                                                                              pseudo2D_ripple_filter_epochs_decoder_result=pseudo2d_for_h5, xbin=_shared_xbin, pos_df=_shared_pos_df)
                callback_outputs['decoded_posteriors_h5_path'] = posteriors_h5_path
                print(f'\texported decoded_posteriors H5 (parent-PBE aligned) -> {Path(posteriors_h5_path).resolve().as_uri()}', flush=True)
            except Exception as h5_err:
                print(f'WARN: decoded_posteriors H5 export failed ({h5_err}); continuing without H5.', flush=True)
                if debug_print:
                    traceback.print_exc()
                callback_outputs['decoded_posteriors_h5_path'] = None

        context_marginal_containers = DirectionalPseudo2DDecodersResult.build_non_marginalized_raw_posteriors(pseudo2d_result)

        decoder_xbins: Dict[str, NDArray] = {}
        for a_name in decoder_names:
            a_dec = active_decoders_dict[a_name]
            decoder_xbins[a_name] = np.asarray(a_dec.xbin if (getattr(a_dec, 'xbin', None) is not None) else tmpl_decoders_dict[a_name].xbin, dtype=float).reshape(-1)
        ## END for a_name in decoder_names...

        ## Track endcap overlays: notable long/short platform boundary cm positions via the existing track_shape_drawing implementation; indicator lines drawn per band of the vertically stacked pseudo-y position axes:
        long_notable_xs, short_notable_xs = _subfn_resolve_track_boundary_positions(curr_active_pipeline, platform_side_length=endcap_platform_side_length) if enable_track_endcap_overlays else (None, None)
        notable_x_by_track: Dict[str, Optional[Tuple[float, float, float, float]]] = {'long': long_notable_xs, 'short': short_notable_xs}
        ## pseudo2D raw band bin edges (cm) from the merged all-directional decoder:
        pseudo2d_xbin_edges: NDArray = np.asarray(getattr(pseudo2D_decoder, 'xbin', None) if (getattr(pseudo2D_decoder, 'xbin', None) is not None) else decoder_xbins[decoder_names[0]], dtype=float).reshape(-1)

        per_event_1d_posteriors: Dict[str, List[Optional[NDArray]]] = {dn: [] for dn in decoder_names}
        per_event_n_bins: List[int] = []
        per_event_pseudo2d_raw: List[Optional[NDArray]] = []
        per_event_context_marginals: List[Optional[NDArray]] = []
        pseudo2d_n_x: int = int(decoder_xbins[decoder_names[0]].size - 1) if (len(decoder_xbins[decoder_names[0]]) > 1) else 1

        for ei in range(n_total_pbes):
            n_bins_ei: int = 0
            for a_name in decoder_names:
                post_mat = _subfn_extract_1d_posterior_mat(decoder_1d_results[a_name], ei)
                per_event_1d_posteriors[a_name].append(post_mat)
                if post_mat is not None:
                    n_bins_ei = max(n_bins_ei, int(post_mat.shape[1]) if (post_mat.ndim >= 2) else 0)
            ## END for a_name in decoder_names...

            raw_px = None
            if (pseudo2d_result.p_x_given_n_list is not None) and (ei < len(pseudo2d_result.p_x_given_n_list)):
                try:
                    raw_px = _subfn_stack_pseudo2d_raw(pseudo2d_result.p_x_given_n_list[ei])
                    pseudo2d_n_x = max(1, int(raw_px.shape[0] // 4))
                    n_bins_ei = max(n_bins_ei, int(raw_px.shape[1]))
                except Exception as raw_err:
                    if debug_print:
                        print(f'WARN: pseudo2D raw stack failed for epoch {ei}: {raw_err}', flush=True)
                    raw_px = None
            per_event_pseudo2d_raw.append(raw_px)

            marg_mat = None
            if ei < len(context_marginal_containers):
                cont = context_marginal_containers[ei]
                marg_arr = np.asarray(cont.p_x_given_n if hasattr(cont, 'p_x_given_n') else cont['p_x_given_n'], dtype=float)
                if marg_arr.ndim == 1:
                    marg_arr = marg_arr.reshape(-1, 1)
                if marg_arr.shape[0] != 4 and marg_arr.shape[1] == 4:
                    marg_arr = marg_arr.T
                marg_mat = marg_arr
                n_bins_ei = max(n_bins_ei, int(marg_mat.shape[1]))
            per_event_context_marginals.append(marg_mat)
            per_event_n_bins.append(int(max(n_bins_ei, 1)))
        ## END for ei in range(n_total_pbes)...

        ## Context-switch grammar phenotypes (solo / multiplex / edge-dwell) on the 4-context marginals; gates with the pipeline SpatialSubsequences tables (in-sample ripple decodes):
        context_switch_result: Optional[Dict[str, Any]] = None
        spatial_pipeline_result = curr_active_pipeline.global_computation_results.computed_data.get('SpatialSubsequences', None)
        if (spatial_pipeline_result is None) or (getattr(spatial_pipeline_result, 'spatial_subsequences_df', None) is None) or (getattr(spatial_pipeline_result, 'spatial_subsequences_v2_df', None) is None):
            try:
                print('\tcomputing spatial_subsequence_extraction (SpatialSubsequences missing from the global result)...', flush=True)
                curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['spatial_subsequence_extraction'], enabled_filter_names=None, fail_on_exception=True, debug_print=False)
                spatial_pipeline_result = curr_active_pipeline.global_computation_results.computed_data.get('SpatialSubsequences', None)
            except Exception as spatial_pipe_err:
                print(f'WARN: spatial_subsequence_extraction failed ({spatial_pipe_err}); context-switch will use the held-out display tables.', flush=True)
                if debug_print:
                    traceback.print_exc()
        pipeline_spatial_v1 = getattr(spatial_pipeline_result, 'spatial_subsequences_df', None) if (spatial_pipeline_result is not None) else None
        pipeline_spatial_v2 = getattr(spatial_pipeline_result, 'spatial_subsequences_v2_df', None) if (spatial_pipeline_result is not None) else None
        if isinstance(pipeline_spatial_v1, pd.DataFrame):
            callback_outputs['n_spatial_subsequence_rows'] = int(len(pipeline_spatial_v1))
        if isinstance(pipeline_spatial_v2, pd.DataFrame):
            callback_outputs['n_spatial_subsequence_v2_rows'] = int(len(pipeline_spatial_v2))
        ## Spatial table the context-switch phenotypes and their overlay gate with (`context_switch_spatial_algorithm`):
        ctxsw_spatial_df: Optional[pd.DataFrame] = pipeline_spatial_v1 if isinstance(pipeline_spatial_v1, pd.DataFrame) else spatial_subsequences_df
        ctxsw_spatial_algorithm_used: str = 'v1'
        if str(context_switch_spatial_algorithm) == 'v2':
            if isinstance(pipeline_spatial_v2, pd.DataFrame):
                ctxsw_spatial_df = pipeline_spatial_v2
                ctxsw_spatial_algorithm_used = 'v2'
            elif spatial_subsequences_v2_df is not None:
                ctxsw_spatial_df = spatial_subsequences_v2_df
                ctxsw_spatial_algorithm_used = 'v2'
                print("WARN: context_switch_spatial_algorithm='v2' but SpatialSubsequences.spatial_subsequences_v2_df is missing; gating with the held-out display v2 table.", flush=True)
            else:
                print("WARN: context_switch_spatial_algorithm='v2' but no v2 spatial table was computed; gating context-switch phenotypes with v1.", flush=True)
        callback_outputs['context_switch_spatial_algorithm_used'] = ctxsw_spatial_algorithm_used
        if bool(export_context_switch_phenotypes):
            try:
                from pyphoplacecellanalysis.Analysis.Decoder.pbe_traj_phenotypes import ContextSwitchGrammar
                parents_align: bool = (spatial_parent_epochs_ref is None) or ((len(spatial_parent_epochs_ref) == int(n_total_pbes)) and np.allclose(spatial_parent_epochs_ref['start'].to_numpy(dtype=float), pbe_epochs_df['start'].to_numpy(dtype=float), atol=1e-6))
                if not parents_align:
                    print(f'WARN: context-switch phenotypes skipped: displayed events ({int(n_total_pbes)}) are not the parent PBEs indexed by spatial/flow runs (replace-only subsequence display).', flush=True)
                else:
                    ctxsw_one_d_n_t: List[Optional[int]] = []
                    for ei in range(n_total_pbes):
                        a_post = per_event_1d_posteriors[decoder_names[0]][ei] if (ei < len(per_event_1d_posteriors[decoder_names[0]])) else None
                        ctxsw_one_d_n_t.append(int(a_post.shape[1]) if ((a_post is not None) and (np.ndim(a_post) >= 2)) else None)
                    ## END for ei in range(n_total_pbes)...
                    ## Pipeline tables are indexed by the in-sample ripple epoch, not this figure's displayed PBE row. Remap epoch_idx by parent start so gate_with_traj_runs hits the displayed event:
                    if (ctxsw_spatial_df is pipeline_spatial_v1) or (ctxsw_spatial_df is pipeline_spatial_v2):
                        if (ctxsw_spatial_df is not None) and ('parent_epoch_start' in ctxsw_spatial_df.columns) and (len(ctxsw_spatial_df) > 0):
                            displayed_starts = pbe_epochs_df['start'].to_numpy(dtype=float)
                            src_starts = pd.to_numeric(ctxsw_spatial_df['parent_epoch_start'], errors='coerce').to_numpy(dtype=float)
                            mapped_idx = np.full((len(src_starts),), -1, dtype=int)
                            for row_i, a_start in enumerate(src_starts):
                                if not np.isfinite(a_start):
                                    continue
                                hits = np.where(np.isfinite(displayed_starts) & (np.abs(displayed_starts - float(a_start)) <= 0.01))[0]
                                if len(hits) > 0:
                                    mapped_idx[row_i] = int(hits[0])
                            ## END for row_i, a_start in enumerate(src_starts)...

                            ctxsw_spatial_df = ctxsw_spatial_df.copy()
                            ctxsw_spatial_df['epoch_idx'] = mapped_idx
                            ctxsw_spatial_df = ctxsw_spatial_df.loc[ctxsw_spatial_df['epoch_idx'] >= 0].copy()
                    context_switch_result = ContextSwitchGrammar.compute_session(per_event_context_marginals, pbe_epochs_df[['start', 'stop']], list(decoder_names), spatial_df=ctxsw_spatial_df, flow_df=posterior_flow_trajectories_df, session_name=str(curr_active_pipeline.session_name), one_d_n_t_by_epoch=ctxsw_one_d_n_t,
                        drop_redundant_spatial_runs=bool(drop_redundant_spatial_runs))
                    context_switch_result['phenotypes_df']['spatial_algorithm'] = str(ctxsw_spatial_algorithm_used) ## which spatial table gated the `spatial_pli` columns
                    ctxsw_tbin_str: str = f"{round(float(eff_tbin), ndigits=5)}"
                    ctxsw_pheno_csv_path, _ctxsw_pheno_fname, _ctxsw_pheno_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=str(self.BATCH_DATE_TO_USE), data_identifier_str=f'(context_switch_phenotypes_df)_tbin-{ctxsw_tbin_str}', parent_output_path=self.collected_outputs_path.resolve(), out_extension='.csv')
                    context_switch_result['phenotypes_df'].to_csv(ctxsw_pheno_csv_path)
                    ctxsw_runs_csv_path, _ctxsw_runs_fname, _ctxsw_runs_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=str(self.BATCH_DATE_TO_USE), data_identifier_str=f'(context_switch_runs_df)_tbin-{ctxsw_tbin_str}', parent_output_path=self.collected_outputs_path.resolve(), out_extension='.csv')
                    context_switch_result['runs_df'].to_csv(ctxsw_runs_csv_path)
                    callback_outputs.update(context_switch_phenotypes_csv_path=ctxsw_pheno_csv_path, context_switch_runs_csv_path=ctxsw_runs_csv_path, context_switch_thresholds=deepcopy(context_switch_result['thresholds']), context_switch_agreement=deepcopy(context_switch_result['agreement']))
                    ctxsw_thr = context_switch_result['thresholds']
                    print(f"\tcontext-switch thresholds: track th_hi/lo={ctxsw_thr['track']['th_hi']:.3f}/{ctxsw_thr['track']['th_lo']:.3f} (fallback={ctxsw_thr['track']['fit_fallback']}, n={ctxsw_thr['track']['n_bins']}), dir th_hi/lo={ctxsw_thr['dir']['th_hi']:.3f}/{ctxsw_thr['dir']['th_lo']:.3f} (fallback={ctxsw_thr['dir']['fit_fallback']}, n={ctxsw_thr['dir']['n_bins']})", flush=True)
                    ctxsw_pheno_df = context_switch_result['phenotypes_df']
                    if (len(ctxsw_pheno_df) > 0) and ('track_phenotype' in ctxsw_pheno_df.columns):
                        print(f"\tcontext-switch phenotype counts: {ctxsw_pheno_df['track_phenotype'].value_counts().to_dict()}", flush=True)
                    for a_method, a_agree in context_switch_result['agreement'].items():
                        print(f"\tcontext-switch marginal edge-dwell vs {a_method} 1D overlap: both={a_agree['n_both']}, marginal_only={a_agree['n_marginal_only']}, 1d_only={a_agree['n_1d_only']}, neither={a_agree['n_neither']}, kappa={a_agree['cohen_kappa']:.3f}", flush=True)
                    ## END for a_method, a_agree in context_switch_result['agreement'].items()...
                    print(f'\texported context-switch phenotypes ({len(ctxsw_pheno_df)} PBEs) -> {Path(ctxsw_pheno_csv_path).resolve().as_uri()}', flush=True)
            except Exception as ctxsw_err:
                print(f'WARN: context-switch phenotype computation failed ({ctxsw_err})', flush=True)
                if debug_print:
                    traceback.print_exc()
                context_switch_result = None

        ## In-place masked mode: per-bin subseq mask from wall-clock bin edges vs passing subsequence intervals:
        if bool(effective_keep_masked):
            per_event_bin_is_subseq = []
            for ei in range(n_total_pbes):
                ev_t0_ei = float(pbe_epochs_df['start'].iloc[ei])
                ev_t1_ei = float(pbe_epochs_df['stop'].iloc[ei])
                n_bins_ei = int(per_event_n_bins[ei]) if (ei < len(per_event_n_bins)) else 1
                intervals_ei = per_event_passing_subseq_intervals[ei] if (ei < len(per_event_passing_subseq_intervals)) else []
                per_event_bin_is_subseq.append(_subfn_bin_subseq_mask_for_event(n_bins=n_bins_ei, ev_t0=ev_t0_ei, ev_t1=ev_t1_ei, intervals=intervals_ei))
            ## END for ei in range(n_total_pbes)...

            n_subseq_bins: int = int(np.sum([int(np.sum(np.asarray(m, dtype=bool))) for m in per_event_bin_is_subseq]))
            print(f'\tin-place dual-cmap bin mask: {n_subseq_bins} subseq bins (primary cmap) across {n_total_pbes} parent events (else cmap={masked_pbe_cmap})', flush=True)
        else:
            per_event_bin_is_subseq = []

        ## Resolve Δt event index early so the occupancy accumulator can reset there:
        pbe_starts = pbe_epochs_df['start'].to_numpy(dtype=float)
        has_t_delta: bool = (t_delta is not None) and np.isfinite(float(t_delta))
        first_post_delta_event_idx: Optional[int] = None
        if has_t_delta and (n_total_pbes > 0):
            first_post_delta_event_idx = int(np.searchsorted(pbe_starts, float(t_delta), side='left'))

        ## Joint soft occupancy seconds per event (4 decoder bands), running cumulative with reset at Δt:
        occ_n_pos: int = int(max(1, int(decoder_xbins[decoder_names[0]].size - 1))) if (len(decoder_xbins[decoder_names[0]]) > 1) else 1
        occ_n_stack_rows: int = int(len(decoder_names) * occ_n_pos)
        per_event_soft_occupancy_seconds: List[Optional[NDArray]] = []
        per_event_cum_soft_occupancy_seconds: List[Optional[NDArray]] = []
        running_occ: NDArray = np.zeros((occ_n_stack_rows,), dtype=float)
        occupancy_cum_vmax: float = 0.0
        for ei in range(n_total_pbes):
            ## Reset accumulator at the first post-Δ PBE so pre/post accumulate independently:
            if (first_post_delta_event_idx is not None) and (ei == int(first_post_delta_event_idx)):
                running_occ = np.zeros((occ_n_stack_rows,), dtype=float)
            posts_ei: Dict[str, Optional[NDArray]] = {dn: per_event_1d_posteriors[dn][ei] for dn in decoder_names}
            soft_ei = _subfn_event_joint_soft_occupancy_seconds(posts_by_decoder=posts_ei, decoder_names_list=decoder_names, time_bin_size=eff_tbin, n_pos_target=occ_n_pos)
            n_bins_disp_ei: int = int(per_event_n_bins[ei])
            if (soft_ei is not None) and (np.size(soft_ei) > 0) and (soft_ei.shape[1] > 0) and (n_bins_disp_ei > 0):
                if int(soft_ei.shape[0]) != occ_n_stack_rows:
                    ## Guard against unexpected stack height (pad/crop rows):
                    soft_pad = np.zeros((occ_n_stack_rows, int(soft_ei.shape[1])), dtype=float)
                    n_row_copy = int(min(occ_n_stack_rows, int(soft_ei.shape[0])))
                    soft_pad[:n_row_copy, :] = soft_ei[:n_row_copy, :]
                    soft_ei = soft_pad
                if int(soft_ei.shape[1]) < n_bins_disp_ei:
                    soft_ei = np.concatenate([soft_ei, np.zeros((occ_n_stack_rows, n_bins_disp_ei - int(soft_ei.shape[1])), dtype=float)], axis=1)
                elif int(soft_ei.shape[1]) > n_bins_disp_ei:
                    soft_ei = soft_ei[:, :n_bins_disp_ei]
            per_event_soft_occupancy_seconds.append(soft_ei)
            if (soft_ei is None) or (np.size(soft_ei) == 0) or (soft_ei.shape[1] <= 0):
                ## Carry forward a flat cumulative panel so green borders / gaps still align:
                flat_cum = np.repeat(running_occ.reshape(-1, 1), int(max(n_bins_disp_ei, 1)), axis=1)
                per_event_cum_soft_occupancy_seconds.append(flat_cum)
                occupancy_cum_vmax = float(max(occupancy_cum_vmax, float(np.nanmax(flat_cum)) if np.size(flat_cum) > 0 else 0.0))
                continue
            cum_ei = running_occ.reshape(-1, 1) + np.nancumsum(np.where(np.isfinite(soft_ei), soft_ei, 0.0), axis=1)
            per_event_cum_soft_occupancy_seconds.append(cum_ei)
            running_occ = np.asarray(cum_ei[:, -1], dtype=float)
            occupancy_cum_vmax = float(max(occupancy_cum_vmax, float(np.nanmax(cum_ei)) if np.size(cum_ei) > 0 else 0.0))
        ## END for ei in range(n_total_pbes)...

        print(f'\tjoint soft cum. occupancy track: n_pos={occ_n_pos}, n_dec={len(decoder_names)}, reset_at_delta_ei={first_post_delta_event_idx}, final_total_s={float(np.nansum(running_occ)):.4f}, vmax_s={occupancy_cum_vmax:.4f}', flush=True)

        ## Running-cumulative 4-context marginal seconds (P(d|t)·dt); same Δt reset as soft occupancy:
        per_event_cum_context_seconds: List[Optional[NDArray]] = []
        running_ctx: NDArray = np.zeros((4,), dtype=float)
        context_cum_vmax: float = 0.0
        for ei in range(n_total_pbes):
            if (first_post_delta_event_idx is not None) and (ei == int(first_post_delta_event_idx)):
                running_ctx = np.zeros((4,), dtype=float)
            n_bins_disp_ei = int(per_event_n_bins[ei])
            marg_ei = per_event_context_marginals[ei]
            soft_ctx_ei: Optional[NDArray] = None
            if (marg_ei is not None) and (np.size(marg_ei) > 0):
                marg_arr = np.asarray(marg_ei, dtype=float)
                if marg_arr.ndim == 1:
                    marg_arr = marg_arr.reshape(-1, 1)
                if marg_arr.shape[0] != 4 and marg_arr.shape[1] == 4:
                    marg_arr = marg_arr.T
                if marg_arr.shape[0] != 4:
                    ## Pad/crop to 4 context rows:
                    ctx_pad = np.zeros((4, int(marg_arr.shape[1])), dtype=float)
                    n_row_copy = int(min(4, int(marg_arr.shape[0])))
                    ctx_pad[:n_row_copy, :] = marg_arr[:n_row_copy, :]
                    marg_arr = ctx_pad
                ctx_denom = np.nansum(marg_arr, axis=0, keepdims=True)
                ctx_denom = np.where(ctx_denom == 0, np.nan, ctx_denom)
                soft_ctx_ei = np.where(np.isfinite(marg_arr / ctx_denom), marg_arr / ctx_denom, 0.0) * float(eff_tbin)
                if int(soft_ctx_ei.shape[1]) < n_bins_disp_ei:
                    soft_ctx_ei = np.concatenate([soft_ctx_ei, np.zeros((4, n_bins_disp_ei - int(soft_ctx_ei.shape[1])), dtype=float)], axis=1)
                elif int(soft_ctx_ei.shape[1]) > n_bins_disp_ei:
                    soft_ctx_ei = soft_ctx_ei[:, :n_bins_disp_ei]
            if (soft_ctx_ei is None) or (np.size(soft_ctx_ei) == 0) or (soft_ctx_ei.shape[1] <= 0):
                flat_ctx_cum = np.repeat(running_ctx.reshape(-1, 1), int(max(n_bins_disp_ei, 1)), axis=1)
                per_event_cum_context_seconds.append(flat_ctx_cum)
                context_cum_vmax = float(max(context_cum_vmax, float(np.nanmax(flat_ctx_cum)) if np.size(flat_ctx_cum) > 0 else 0.0))
                continue
            cum_ctx_ei = running_ctx.reshape(-1, 1) + np.nancumsum(np.where(np.isfinite(soft_ctx_ei), soft_ctx_ei, 0.0), axis=1)
            per_event_cum_context_seconds.append(cum_ctx_ei)
            running_ctx = np.asarray(cum_ctx_ei[:, -1], dtype=float)
            context_cum_vmax = float(max(context_cum_vmax, float(np.nanmax(cum_ctx_ei)) if np.size(cum_ctx_ei) > 0 else 0.0))
        ## END for ei in range(n_total_pbes)...

        print(f'\tcum. context marginal track: reset_at_delta_ei={first_post_delta_event_idx}, final_total_s={float(np.nansum(running_ctx)):.4f}, vmax_s={context_cum_vmax:.4f}', flush=True)

        n_bins_arr = np.asarray(per_event_n_bins, dtype=int)
        gap_display_units: float = float(event_gap_px) / float(max(px_per_bin, 1))
        display_x0s, display_x1s, total_display_span = _subfn_build_display_bin_axis(n_bins_arr, gap_display_units=gap_display_units)
        inches_per_bin: float = float(px_per_bin) / float(dpi)

        is_shuffle_significant, shuffle_significance_available = _subfn_resolve_shuffle_significance(curr_active_pipeline, pbe_starts=pbe_starts, shuffle_z_thresh=float(shuffle_z_threshold), decoder_names_list=decoder_names)
        n_significant_pbes: int = int(np.sum(is_shuffle_significant))

        ## Map wall-clock `t_delta` into concatenated display-x (gap between last pre-Δ and first post-Δ PBE):
        plot_delta_display_x: Optional[float] = None
        if has_t_delta and (n_total_pbes > 0) and (first_post_delta_event_idx is not None):
            if first_post_delta_event_idx <= 0:
                plot_delta_display_x = float(display_x0s[0])
            elif first_post_delta_event_idx >= n_total_pbes:
                plot_delta_display_x = float(display_x1s[-1])
            else:
                plot_delta_display_x = 0.5 * (float(display_x1s[first_post_delta_event_idx - 1]) + float(display_x0s[first_post_delta_event_idx]))

        posterior_cmap = get_heatmap_cmap(cmap=posterior_cmap_name, bad_color='black', under_color='black', over_color='white')
        if context_cmap_name == 'Oranges':
            _vivid_oranges_base = LinearSegmentedColormap.from_list('Oranges_vivid', plt.get_cmap('Oranges')(np.linspace(0.0, 0.82, 256)))
            context_cmap = get_heatmap_cmap(cmap=_vivid_oranges_base, bad_color='black', under_color='white', over_color='#d94801')
        else:
            context_cmap = get_heatmap_cmap(cmap=context_cmap_name, bad_color='black', under_color='white', over_color='white')
        occupancy_cmap_name: str = str(kwargs.get('occupancy_cmap', 'magma'))
        occupancy_cmap = get_heatmap_cmap(cmap=occupancy_cmap_name, bad_color='black', under_color='black', over_color='white')
        masked_heatmap_cmap = get_heatmap_cmap(cmap=str(masked_pbe_cmap), bad_color='black', under_color='black', over_color='white')

        ## Chunk by cumulative display width (px):
        total_width_px: float = total_display_span * float(px_per_bin)
        eff_max_chunk_px: int = max(2000, min(int(max_chunk_width_px), 60000))
        chunk_event_ranges: List[Tuple[int, int]] = []
        ei0 = 0
        while ei0 < n_total_pbes:
            ei1 = ei0
            chunk_span = 0.0
            while ei1 < n_total_pbes:
                next_span = float(display_x1s[ei1] - display_x0s[ei0]) * float(px_per_bin)
                if (ei1 > ei0) and (next_span > float(eff_max_chunk_px)):
                    break
                chunk_span = next_span
                ei1 += 1
                if chunk_span >= float(eff_max_chunk_px):
                    break
            ## END while ei1 < n_total_pbes...

            if ei1 <= ei0:
                ei1 = ei0 + 1
            chunk_event_ranges.append((ei0, ei1))
            ei0 = ei1
        ## END while ei0 < n_total_pbes...

        ## Keep Δt off interior chunk seams (same intent as continuous_4decoder_gt_boxed):
        if (first_post_delta_event_idx is not None) and (len(chunk_event_ranges) > 1):
            for seam_k in range(1, len(chunk_event_ranges)):
                seam_event_idx: int = int(chunk_event_ranges[seam_k][0])
                if seam_event_idx != int(first_post_delta_event_idx):
                    continue
                prev_i0, prev_i1 = chunk_event_ranges[seam_k - 1]
                curr_i0, curr_i1 = chunk_event_ranges[seam_k]
                ## Prefer nudging the seam one event later so the pre/post gap sits inside the previous chunk:
                if (curr_i1 > (curr_i0 + 1)) and ((curr_i0 + 1) < n_total_pbes):
                    chunk_event_ranges[seam_k - 1] = (prev_i0, curr_i0 + 1)
                    chunk_event_ranges[seam_k] = (curr_i0 + 1, curr_i1)
                elif (prev_i1 > (prev_i0 + 1)):
                    chunk_event_ranges[seam_k - 1] = (prev_i0, prev_i1 - 1)
                    chunk_event_ranges[seam_k] = (prev_i1 - 1, curr_i1)
            ## END for seam_k in range(1, len(chunk_event_ranges))...

        n_chunks: int = int(len(chunk_event_ranges))
        _sess_ctx = curr_active_pipeline.get_session_context()
        animal_exper_session: str = '_'.join([str(v) for v in _sess_ctx.to_dict(subset_includelist=['animal', 'exper_name', 'session_name']).values() if v is not None])
        if len(animal_exper_session.strip()) == 0:
            animal_exper_session = str(curr_active_pipeline.session_name)
        extra_suffix_str: str = f"_{'_'.join([str(s) for s in export_filename_extra_suffix_parts if s])}" if export_filename_extra_suffix_parts else ''
        pos_ms_tok: int = int(round(eff_tbin * 1000.0))
        if combined_image_basename is None:
            combined_image_basename = f'{self.BATCH_DATE_TO_USE}-{animal_exper_session}{extra_suffix_str}_tbin_{pos_ms_tok}ms_pbe_4decoder_pseudo2D_concat'

        if return_interactive_render_fn:
            callback_outputs.update(dict(render_event_chunk_figure_fn=functools.partial(_subfn_render_event_chunk_figure, return_fig=True), chunk_event_ranges=list(chunk_event_ranges), n_chunks=int(n_chunks), n_pbes=int(n_total_pbes), n_significant_pbes=int(n_significant_pbes),
                                         pbe_source=str(resolved_pbe_source), used_heldout_train_decoders=bool(used_heldout_train_decoders), shuffle_significance_available=bool(shuffle_significance_available)))
            print(f'\tinteractive render fn ready ({n_total_pbes} PBEs, {n_chunks} chunk(s)); skipping PNG export.', flush=True)
            across_session_results_extended_dict['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'] = callback_outputs
            return across_session_results_extended_dict

        output_dir: Path = self.collected_outputs_path.resolve().joinpath('pbe_4decoder_pseudo2D_concat')
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path: Path = output_dir.joinpath(f'{combined_image_basename}.png')

        chunk_imgs: List[Image.Image] = []
        for chunk_i, (c_i0, c_i1) in enumerate(chunk_event_ranges):
            if debug_print or (n_chunks > 1):
                print(f'\trendering chunk {chunk_i + 1}/{n_chunks}: events [{c_i0}, {c_i1})...', flush=True)
            chunk_imgs.append(_subfn_render_event_chunk_figure(chunk_idx=chunk_i, total_chunks=n_chunks, event_i0=c_i0, event_i1=c_i1))
        ## END for chunk_i, (c_i0, c_i1) in enumerate(chunk_event_ranges)...

        combined_img: Image.Image = chunk_imgs[0] if (len(chunk_imgs) == 1) else horizontal_image_stack(chunk_imgs, padding=0)
        final_rgb_img: Image.Image = combined_img.convert('RGB')
        final_rgb_img.save(out_path, format='PNG', compress_level=4)
        img_w_px, img_h_px = final_rgb_img.size
        plt.close('all')

        callback_outputs.update(dict(
            out_path=out_path,
            output_dir=output_dir,
            n_chunks=int(n_chunks),
            n_pbes=int(n_total_pbes),
            n_significant_pbes=int(n_significant_pbes),
            pbe_source=str(resolved_pbe_source),
            image_size_px=(int(img_w_px), int(img_h_px)),
            used_heldout_train_decoders=bool(used_heldout_train_decoders),
            shuffle_significance_available=bool(shuffle_significance_available),
        ))
        print(f'\tsaved PBE 4-decoder concat figure ({img_w_px}x{img_h_px} px, {n_chunks} chunk(s), {n_total_pbes} PBEs, {n_significant_pbes} sig [{resolved_pbe_source}]) -> {out_path.resolve().as_uri()}', flush=True)

        ## Primary outcome + dual-cmap use the v2 table when available (unsuffixed filenames); v1 is written beside them as `_V1_*` when both exist:
        _v2_fig_ok: bool = bool(export_spatial_subsequences_v2) and (spatial_subsequences_v2_df is not None) and (int(len(spatial_subsequences_v2_df)) > 0)
        _v1_fig_ok: bool = (spatial_subsequences_df is not None) and (int(len(spatial_subsequences_df)) > 0)
        primary_spatial_df: Optional[pd.DataFrame] = spatial_subsequences_v2_df if _v2_fig_ok else (spatial_subsequences_df if _v1_fig_ok else None)
        primary_spatial_algorithm: str = 'v2' if _v2_fig_ok else ('v1' if _v1_fig_ok else '')
        callback_outputs['spatial_subsequences_primary_algorithm'] = str(primary_spatial_algorithm) if (len(primary_spatial_algorithm) > 0) else None

        if bool(export_spatial_subsequences) and (primary_spatial_df is not None) and (spatial_decoder_results_ref is not None):
            try:
                from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
                spatial_parent_starts = spatial_parent_epochs_ref['start'].to_numpy(dtype=float) if (spatial_parent_epochs_ref is not None) and ('start' in spatial_parent_epochs_ref.columns) else None
                primary_dual_title: str = f'Spatial subsequences {primary_spatial_algorithm.upper()} (Blues=member, Reds=remainder)' if (primary_spatial_algorithm == 'v2') else 'Spatial subsequences (Blues=member, Reds=remainder)'
                outcome_path = output_dir.joinpath(f'{combined_image_basename}_spatial_subsequences.png')
                saved_outcome = SpatialSubsequenceExtraction.save_outcome_concat_png(spatial_df=primary_spatial_df, decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), out_path=outcome_path, px_per_bin=int(px_per_bin), gap_bins=max(1, int(round(float(event_gap_px) / float(max(px_per_bin, 1))))), max_chunk_width_px=int(max_chunk_width_px), dpi=int(dpi), t_delta=t_delta, parent_epoch_starts=spatial_parent_starts, pseudo2d_by_epoch=per_event_pseudo2d_raw, context_marginals_by_epoch=per_event_context_marginals, figsize_height=float(figsize_height))
                callback_outputs['spatial_subsequences_outcome_path'] = saved_outcome
                if saved_outcome is not None:
                    print(f'\tsaved spatial subsequence cut-out figure (primary={primary_spatial_algorithm}) -> {Path(saved_outcome).resolve().as_uri()}', flush=True)
                dual_cmap_path = output_dir.joinpath(f'{combined_image_basename}_spatial_subsequences_dual_cmap.png')
                saved_dual = SpatialSubsequenceExtraction.save_full_timeline_dual_cmap_png(spatial_df=primary_spatial_df, decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), out_path=dual_cmap_path, px_per_bin=int(px_per_bin), gap_bins=max(1, int(round(float(event_gap_px) / float(max(px_per_bin, 1))))), max_chunk_width_px=int(max_chunk_width_px), dpi=int(dpi), cmap_member='Blues', cmap_remainder='Reds',
                    title=primary_dual_title, t_delta=t_delta, parent_epoch_starts=spatial_parent_starts, pseudo2d_by_epoch=per_event_pseudo2d_raw, context_marginals_by_epoch=per_event_context_marginals, figsize_height=float(figsize_height))
                callback_outputs['spatial_subsequences_dual_cmap_path'] = saved_dual
                if primary_spatial_algorithm == 'v2':
                    callback_outputs['spatial_subsequences_v2_dual_cmap_path'] = saved_dual ## same file; unsuffixed primary is v2
                if saved_dual is not None:
                    print(f'\tsaved spatial subsequence dual-cmap full-timeline figure (primary={primary_spatial_algorithm}) -> {Path(saved_dual).resolve().as_uri()}', flush=True)

                ## Secondary v1 PNGs when primary is v2 (flip-comparable with the unsuffixed primary):
                if (primary_spatial_algorithm == 'v2') and _v1_fig_ok:
                    outcome_v1_path = output_dir.joinpath(f'{combined_image_basename}_spatial_subsequences_V1.png')
                    saved_outcome_v1 = SpatialSubsequenceExtraction.save_outcome_concat_png(spatial_df=spatial_subsequences_df, decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), out_path=outcome_v1_path, px_per_bin=int(px_per_bin), gap_bins=max(1, int(round(float(event_gap_px) / float(max(px_per_bin, 1))))), max_chunk_width_px=int(max_chunk_width_px), dpi=int(dpi), t_delta=t_delta, parent_epoch_starts=spatial_parent_starts, pseudo2d_by_epoch=per_event_pseudo2d_raw, context_marginals_by_epoch=per_event_context_marginals, figsize_height=float(figsize_height))
                    callback_outputs['spatial_subsequences_v1_outcome_path'] = saved_outcome_v1
                    if saved_outcome_v1 is not None:
                        print(f'\tsaved spatial subsequence V1 cut-out figure -> {Path(saved_outcome_v1).resolve().as_uri()}', flush=True)
                    dual_cmap_v1_path = output_dir.joinpath(f'{combined_image_basename}_spatial_subsequences_V1_dual_cmap.png')
                    saved_dual_v1 = SpatialSubsequenceExtraction.save_full_timeline_dual_cmap_png(spatial_df=spatial_subsequences_df, decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), out_path=dual_cmap_v1_path, px_per_bin=int(px_per_bin), gap_bins=max(1, int(round(float(event_gap_px) / float(max(px_per_bin, 1))))), max_chunk_width_px=int(max_chunk_width_px), dpi=int(dpi), cmap_member='Blues', cmap_remainder='Reds',
                        title='Spatial subsequences V1 (Blues=member, Reds=remainder)', t_delta=t_delta, parent_epoch_starts=spatial_parent_starts, pseudo2d_by_epoch=per_event_pseudo2d_raw, context_marginals_by_epoch=per_event_context_marginals, figsize_height=float(figsize_height))
                    callback_outputs['spatial_subsequences_v1_dual_cmap_path'] = saved_dual_v1
                    if saved_dual_v1 is not None:
                        print(f'\tsaved spatial subsequence V1 dual-cmap full-timeline figure -> {Path(saved_dual_v1).resolve().as_uri()}', flush=True)
                    ## v1 vs v2 detection comparison (v2 runs on the posterior rows + per-decoder v1-only / v2-only / both strip):
                    comparison_v1_v2_path = output_dir.joinpath(f'{combined_image_basename}_spatial_subsequences_V1_vs_V2_comparison.png')
                    saved_cmp_v1_v2 = SpatialSubsequenceExtraction.save_v1_v2_comparison_dual_cmap_png(v1_spatial_df=spatial_subsequences_df, v2_spatial_df=spatial_subsequences_v2_df, decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), out_path=comparison_v1_v2_path,
                        px_per_bin=int(px_per_bin), gap_bins=max(1, int(round(float(event_gap_px) / float(max(px_per_bin, 1))))), max_chunk_width_px=int(max_chunk_width_px), dpi=int(dpi), t_delta=t_delta, parent_epoch_starts=spatial_parent_starts, pseudo2d_by_epoch=per_event_pseudo2d_raw, context_marginals_by_epoch=per_event_context_marginals, figsize_height=float(figsize_height))
                    callback_outputs['spatial_subsequences_v1_vs_v2_comparison_path'] = saved_cmp_v1_v2
                    if saved_cmp_v1_v2 is not None:
                        print(f'\tsaved spatial subsequence V1 vs V2 comparison figure -> {Path(saved_cmp_v1_v2).resolve().as_uri()}', flush=True)

                # Steps explainers only when caller passes start_ts and/or idxs; never auto-picked.
                ## Resolve absolute parent wall-clock starts → parent epoch idxs (0.01s tol), then union with any explicit idxs:
                if (len(spatial_subseq_steps_epoch_start_ts) > 0) and (spatial_parent_epochs_ref is not None) and ('start' in spatial_parent_epochs_ref.columns):
                    parent_starts_arr = spatial_parent_epochs_ref['start'].to_numpy(dtype=float)
                    resolved_from_starts: List[int] = []
                    for req_start_t in list(spatial_subseq_steps_epoch_start_ts):
                        if (not np.isfinite(float(req_start_t))) or (len(parent_starts_arr) < 1):
                            print(f'WARN: skip spatial subsequence steps export for start_t={req_start_t!r} (non-finite or empty parent starts)', flush=True)
                            continue
                        abs_dt = np.abs(parent_starts_arr - float(req_start_t))
                        best_i = int(np.nanargmin(abs_dt))
                        best_dt = float(abs_dt[best_i])
                        if (not np.isfinite(best_dt)) or (best_dt > 0.01):
                            print(f'WARN: skip spatial subsequence steps export for start_t={float(req_start_t):.6f} (nearest parent dt={best_dt} exceeds 0.01s)', flush=True)
                            continue
                        resolved_from_starts.append(int(best_i))
                        print(f'\tresolved steps start_t={float(req_start_t):.6f} -> epoch_idx={int(best_i)} (parent_start={float(parent_starts_arr[best_i]):.6f}, dt={best_dt:+.6f}s)', flush=True)
                    ## END for req_start_t in list(spatial_subseq_steps_epoch_start_ts)...

                    for _ri in resolved_from_starts:
                        if int(_ri) not in spatial_subseq_steps_epoch_idxs:
                            spatial_subseq_steps_epoch_idxs.append(int(_ri))
                    ## END for _ri in resolved_from_starts...

                elif len(spatial_subseq_steps_epoch_start_ts) > 0:
                    print(f'WARN: spatial_subseq_steps_epoch_start_ts provided ({len(spatial_subseq_steps_epoch_start_ts)} values) but parent epochs unavailable; cannot resolve to idxs', flush=True)
                callback_outputs['spatial_subseq_steps_epoch_start_ts'] = list(spatial_subseq_steps_epoch_start_ts)
                callback_outputs['spatial_subseq_steps_epoch_idxs'] = list(spatial_subseq_steps_epoch_idxs)

                saved_steps_paths: List[Any] = []
                saved_steps_v2_paths: List[Any] = []
                for example_epoch_idx in list(spatial_subseq_steps_epoch_idxs):
                    if (spatial_parent_epochs_ref is None) or (not (0 <= int(example_epoch_idx) < int(len(spatial_parent_epochs_ref)))):
                        print(f'WARN: skip spatial subsequence steps export for epoch_idx={int(example_epoch_idx)} (out of range or missing parent epochs)', flush=True)
                        continue
                    example_posts: Dict[str, NDArray] = {}
                    for a_name in decoder_names:
                        if (a_name not in spatial_decoder_results_ref) or (a_name not in spatial_x_edges):
                            continue
                        example_posts[a_name] = SpatialSubsequenceExtraction._posterior_matrix(spatial_decoder_results_ref[a_name], int(example_epoch_idx))
                    ## END for a_name in decoder_names...

                    if len(example_posts) < 1:
                        continue
                    example_n_t = int(next(iter(example_posts.values())).shape[1])
                    example_t0 = float(spatial_parent_epochs_ref['start'].iloc[int(example_epoch_idx)])
                    example_t1 = float(spatial_parent_epochs_ref['stop'].iloc[int(example_epoch_idx)])
                    example_edges = SpatialSubsequenceExtraction._time_edges_for_epoch(spatial_decoder_results_ref[next(iter(example_posts.keys()))], int(example_epoch_idx), example_n_t, example_t0, example_t1)
                    steps_path = output_dir.joinpath(f'{combined_image_basename}_spatial_subsequence_steps_epoch{int(example_epoch_idx)}.png')
                    saved_steps = SpatialSubsequenceExtraction.save_steps_png(example_posts, {k: spatial_x_edges[k] for k in example_posts.keys()}, example_edges, parent_epoch_start=example_t0, parent_epoch_stop=example_t1, epoch_idx=int(example_epoch_idx), out_path=steps_path, same_thresh_cm=float(spatial_same_thresh_cm), max_ignore_bins=2, max_jump_distance_cm=60.0, decoder_track_length_by_decoder=spatial_track_lengths, dpi=int(dpi))
                    if saved_steps is not None:
                        saved_steps_paths.append(saved_steps)
                        print(f'\tsaved spatial subsequence step figure (epoch {int(example_epoch_idx)}) -> {Path(saved_steps).resolve().as_uri()}', flush=True)
                    ## Same epoch through v2 (same evidence inputs as the v2 CSV), so the two step figures can be compared side by side:
                    if bool(export_spatial_subsequences_v2):
                        try:
                            v2_ctx_names: List[str] = [str(v) for v in decoder_names]
                            v2_only_step_params: Dict[str, Any] = {k: v for k, v in dict(spatial_subsequences_v2_params).items() if k not in SpatialSubsequenceExtraction.DEFAULT_SUBSEQUENCE_PARAMS}
                            steps_v2_path = output_dir.joinpath(f'{combined_image_basename}_spatial_subsequence_steps_V2_epoch{int(example_epoch_idx)}.png')
                            saved_steps_v2 = SpatialSubsequenceExtraction.save_steps_png(example_posts, {k: spatial_x_edges[k] for k in example_posts.keys()}, example_edges, parent_epoch_start=example_t0, parent_epoch_stop=example_t1, epoch_idx=int(example_epoch_idx), out_path=steps_v2_path, same_thresh_cm=float(spatial_same_thresh_cm), max_ignore_bins=2, max_jump_distance_cm=60.0, decoder_track_length_by_decoder=spatial_track_lengths, dpi=int(dpi),
                                algorithm='v2', spike_count_by_decoder={k: SpatialSubsequenceExtraction._spike_counts_for_epoch(spatial_decoder_results_ref[k], int(example_epoch_idx), example_n_t) for k in example_posts.keys()},
                                mass_share_by_decoder=SpatialSubsequenceExtraction._pseudo2d_mass_share_for_epoch(parent_pseudo2d_result, int(example_epoch_idx), example_n_t, v2_ctx_names), **v2_only_step_params)
                            if saved_steps_v2 is not None:
                                saved_steps_v2_paths.append(saved_steps_v2)
                                print(f'\tsaved spatial subsequence V2 step figure (epoch {int(example_epoch_idx)}) -> {Path(saved_steps_v2).resolve().as_uri()}', flush=True)
                        except Exception as steps_v2_err:
                            print(f'WARN: spatial subsequence V2 step figure failed for epoch {int(example_epoch_idx)} ({steps_v2_err}); continuing.', flush=True)
                ## END for example_epoch_idx in list(spatial_subseq_steps_epoch_idxs)...

                callback_outputs['spatial_subsequences_steps_paths'] = list(saved_steps_paths)
                callback_outputs['spatial_subsequences_steps_path'] = saved_steps_paths[0] if (len(saved_steps_paths) > 0) else None
                callback_outputs['spatial_subsequences_steps_v2_paths'] = list(saved_steps_v2_paths)
            except Exception as spatial_fig_err:
                print(f'WARN: spatial subsequence figure export failed ({spatial_fig_err})', flush=True)
                if debug_print:
                    traceback.print_exc()

        if bool(export_spatial_subsequences) and (spatial_decoder_results_ref is not None) and (posterior_flow_trajectories_df is not None):
            try:
                from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
                flow_dual_path = output_dir.joinpath(f'{combined_image_basename}_posterior_flow_trajectories_dual_cmap.png')
                flow_parent_starts = spatial_parent_epochs_ref['start'].to_numpy(dtype=float) if (spatial_parent_epochs_ref is not None) and ('start' in spatial_parent_epochs_ref.columns) else None
                saved_flow_dual = SpatialSubsequenceExtraction.save_full_timeline_dual_cmap_png(spatial_df=posterior_flow_trajectories_df, decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), out_path=flow_dual_path, px_per_bin=int(px_per_bin), gap_bins=max(1, int(round(float(event_gap_px) / float(max(px_per_bin, 1))))), max_chunk_width_px=int(max_chunk_width_px), dpi=int(dpi), cmap_member='Blues', cmap_remainder='Reds', per_decoder_member_mask=True, title='Posterior flow trajectories (Blues=flow run, Reds=remainder)', t_delta=t_delta, parent_epoch_starts=flow_parent_starts, pseudo2d_by_epoch=per_event_pseudo2d_raw, context_marginals_by_epoch=per_event_context_marginals, figsize_height=float(figsize_height))
                callback_outputs['posterior_flow_trajectories_dual_cmap_path'] = saved_flow_dual
                if saved_flow_dual is not None:
                    print(f'\tsaved posterior flow dual-cmap full-timeline figure -> {Path(saved_flow_dual).resolve().as_uri()}', flush=True)
            except Exception as flow_fig_err:
                print(f'WARN: posterior flow trajectory figure export failed ({flow_fig_err})', flush=True)
                if debug_print:
                    traceback.print_exc()

        if bool(export_context_switch_phenotypes) and bool(export_spatial_subsequences) and (context_switch_result is not None) and (spatial_decoder_results_ref is not None):
            try:
                from pyphoplacecellanalysis.Analysis.Decoder.pbe_traj_phenotypes import ContextSwitchGrammar
                ctxsw_overlay_path = output_dir.joinpath(f'{combined_image_basename}_context_switch_overlay.png')
                ctxsw_parent_starts = spatial_parent_epochs_ref['start'].to_numpy(dtype=float) if (spatial_parent_epochs_ref is not None) and ('start' in spatial_parent_epochs_ref.columns) else None
                saved_ctxsw = ContextSwitchGrammar.save_overlay_png(context_switch_result, per_event_context_marginals, decoder_results=spatial_decoder_results_ref, decoder_names=list(decoder_names), out_path=ctxsw_overlay_path, spatial_df=ctxsw_spatial_df, flow_df=posterior_flow_trajectories_df,
                                                                    px_per_bin=int(px_per_bin), gap_bins=max(1, int(round(float(event_gap_px) / float(max(px_per_bin, 1))))), max_chunk_width_px=int(max_chunk_width_px), dpi=int(dpi), t_delta=t_delta, parent_epoch_starts=ctxsw_parent_starts, pseudo2d_by_epoch=per_event_pseudo2d_raw, figsize_height=float(figsize_height) + 5.5)
                callback_outputs['context_switch_overlay_path'] = saved_ctxsw
                if saved_ctxsw is not None:
                    print(f'\tsaved context-switch grammar overlay figure -> {Path(saved_ctxsw).resolve().as_uri()}', flush=True)
            except Exception as ctxsw_fig_err:
                print(f'WARN: context-switch overlay figure export failed ({ctxsw_fig_err})', flush=True)
                if debug_print:
                    traceback.print_exc()
    except Exception as e:
        callback_outputs['error'] = str(e)
        print(f'WARN: figures_export_pbe_4decoder_pseudo2D_concat_completion_function failed: {e}', flush=True)
        print(traceback.format_exc(), flush=True)
        if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
            raise
    ## END try...

    across_session_results_extended_dict['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'] = callback_outputs
    return across_session_results_extended_dict


@function_attributes(short_name=None, tags=['figure', 'batch', 'position', '2D', 'trajectory', 'time-gradient', 'Agg', 'shuffles-indep', 'pure'], input_requires=[], output_provides=['figures_export_2d_position_over_time_completion_function'], uses=['plot_2d_xy_position_over_time'], used_by=[], creation_date='2026-11-23 20:15', related_items=['figures_export_laps_correct_decoder_side_by_side_completion_function'])
def figures_export_2d_position_over_time_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, dpi: int = 150, max_points: Optional[int] = 50000, figsize=(10, 8), cmap: str = 'viridis', fail_on_exception_for_debugging: bool = False, debug_print: bool = False, **kwargs) -> dict:
    """Batch/SLURM headless Agg export: maze-plane (x, y) trajectory colored by time → collected_outputs PNG."""
    import os
    os.environ.setdefault('MPLBACKEND', 'Agg')
    import matplotlib
    matplotlib.use('Agg', force=False)
    import matplotlib.pyplot as plt
    from pyphoplacecellanalysis.PhoPositionalData.plotting.laps import plot_2d_xy_position_over_time

    print(f'figures_export_2d_position_over_time_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)', flush=True)
    callback_outputs = {'out_path': None, 'n_points_plotted': None, 'n_points_source': None, 'error': None}
    across_session_results_extended_dict['figures_export_2d_position_over_time_completion_function'] = callback_outputs

    try:
        assert self.collected_outputs_path.exists(), f"collected_outputs_path: '{self.collected_outputs_path}' does not exist!"
        try:
            global_epoch_name: str = curr_active_pipeline.find_Global_epoch_name()
            active_session = curr_active_pipeline.filtered_sessions[global_epoch_name]
        except Exception:
            active_session = curr_active_pipeline.sess
        position_obj = active_session.position
        session_name: str = curr_active_pipeline.session_name
        title: str = f'{session_name} | 2D (x, y) position over time'
        fig, ax, artists = plot_2d_xy_position_over_time(position_obj, figsize=figsize, cmap=cmap, max_points=max_points, add_colorbar=True, title=title, **kwargs)
        out_path: Path = self.collected_outputs_path.resolve().joinpath(f'{self.BATCH_DATE_TO_USE}-{session_name}_2d_xy_position_over_time.png')
        fig.savefig(out_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        plt.close('all')
        callback_outputs.update(dict(out_path=out_path, n_points_plotted=artists.get('n_points_plotted'), n_points_source=artists.get('n_points_source')))
        print(f'\tout_path: {out_path}', flush=True)
        if debug_print:
            print(f'\tn_points_source={callback_outputs["n_points_source"]}, n_points_plotted={callback_outputs["n_points_plotted"]}', flush=True)
    except Exception as e:
        callback_outputs['error'] = str(e)
        print(f'WARN: figures_export_2d_position_over_time_completion_function failed: {e}', flush=True)
        print(traceback.format_exc(), flush=True)
        if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
            raise
    ## END try...

    across_session_results_extended_dict['figures_export_2d_position_over_time_completion_function'] = callback_outputs
    return across_session_results_extended_dict


# ==================================================================================================================== #
# NWB W-maze Display/Figures Export                                                                                    #
# ==================================================================================================================== #

@function_attributes(short_name=None, tags=['dandi_nwb', 'nwb', 'wmaze', 'figure', 'batch', 'timeline'], input_requires=['DirectionalDecodersDecoded'], output_provides=[], uses=['programmatic_render_to_file', 'Spike3DRasterWindowWidget', 'AddNewDecodedEpochMarginal_MatplotlibPlotCommand', 'build_proper_epoch_intervals'], used_by=[], creation_date='2026-06-30 12:00', related_items=['recompute_nwb_wmaze_pipeline_computations_completion_function'])
def figures_export_nwb_wmaze_display_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict, write_png: bool = True, write_vector_format: bool = True, laps_decoding_time_bin_size: float = 0.250, included_track_dock_identifiers: Optional[List[str]] = None, debug_print: bool = False, fail_on_exception_for_debugging: bool = False, skip_widget_required_plots: bool=False) -> dict:
    """Exports NWB W-maze placefield figures and spike-raster timeline PDF (with context-decoder marginal track)."""
    import os
    from typing import Optional, List
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    os.environ.setdefault('QT_OPENGL', 'software')
    from pyphoplacecellanalysis.General.Mixins.ExportHelpers import FileOutputManager, FigureOutputLocation, ContextToPathMode, programmatic_render_to_file, FigureToImageHelpers
    from neuropy.core.neuron_identities import PlotStringBrevityModeEnum
    from neuropy.core.session.Formats.Specific.NWBDataSessionFormat import NWBDataSessionFormatRegisteredClass
    from pyphoplacecellanalysis.GUI.Qt.SpikeRasterWindows.Spike3DRasterWindowWidget import Spike3DRasterWindowWidget
    from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import build_proper_epoch_intervals
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import AddNewDecodedEpochMarginal_MatplotlibPlotCommand, decoding_continuous_cache_key
    from pyphoplacecellanalysis.Pho2D.PyQtPlots.Extensions.pyqtgraph_helpers import block_until_render_complete, configure_pyqtgraph_for_unattended_rendering
    import io
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    import pyphoplacecellanalysis.External.pyqtgraph as pg


    def _subfn_render_display_fn_to_image(curr_active_pipeline, display_fn_name: str, a_filtered_context, capture_dpi: float = 200.0, debug_print: bool = False, **display_kwargs):
        rendered_image = None
        with plt.ioff():
            out_display_var = curr_active_pipeline.display(display_fn_name, a_filtered_context, **display_kwargs)
            out_figures = getattr(out_display_var, 'figures', None)
            if out_figures is not None and len(out_figures) > 0:
                active_fig = out_figures[0]
            else:
                active_fig = plt.gcf()

            if active_fig is None:
                if debug_print:
                    print(f'WARN: no figure found for display_fn `{display_fn_name}` in context `{a_filtered_context}`.')
                return None

            buffer = io.BytesIO()
            active_fig.savefig(buffer, format='png', dpi=capture_dpi, bbox_inches='tight')
            buffer.seek(0)
            rendered_image = np.asarray(plt.imread(buffer))
            buffer.close()
            plt.close(active_fig)
            plt.close('all')

        return rendered_image


    def _subfn_build_composite_maze_occupancy_placefields_figure(curr_active_pipeline, subset_includelist, occupancy_display_kwargs: dict, ratemaps_display_kwargs: dict, fig_man, write_png: bool, write_vector_format: bool, debug_print: bool = False):
        candidate_filtered_items = list(curr_active_pipeline.filtered_contexts.items())
        if subset_includelist is not None:
            subset_names = set(subset_includelist)
            selected_filtered_items = [(filter_name, a_filtered_context) for filter_name, a_filtered_context in candidate_filtered_items if filter_name in subset_names]
        else:
            selected_filtered_items = list(candidate_filtered_items)

        selected_filtered_items = [(filter_name, a_filtered_context) for filter_name, a_filtered_context in selected_filtered_items if (filter_name != 'maze_GLOBAL')]
        if len(selected_filtered_items) == 0:
            if len(candidate_filtered_items) == 0:
                print(f'WARN: _subfn_build_composite_maze_occupancy_placefields_figure found no filtered contexts.')
                return []
            selected_filtered_items = list(candidate_filtered_items)
            print(f'WARN: composite figure fallback using all filtered contexts: {[k for k, _ in selected_filtered_items]}')

        occupancy_images = []
        placefield_images = []
        column_labels = []
        for filter_name, a_filtered_context in selected_filtered_items:
            try:
                occupancy_img = _subfn_render_display_fn_to_image(curr_active_pipeline, '_display_2d_placefield_occupancy', a_filtered_context, debug_print=debug_print, **occupancy_display_kwargs)
                placefield_img = _subfn_render_display_fn_to_image(curr_active_pipeline, '_display_2d_placefield_result_plot_ratemaps_2D', a_filtered_context, debug_print=debug_print, **ratemaps_display_kwargs)
            except Exception as e:
                print(f'WARN: composite figure render failed for context `{filter_name}`: {e}')
                continue

            if placefield_img is None:
                print(f'WARN: skipping composite column `{filter_name}` due to missing placefield image.')
                continue
            if occupancy_img is None:
                print(f'WARN: occupancy image missing for `{filter_name}`, using placefield image as placeholder.')
                occupancy_img = placefield_img

            occupancy_images.append(occupancy_img)
            placefield_images.append(placefield_img)
            column_labels.append(str(filter_name))

        n_columns = len(column_labels)
        if n_columns == 0:
            print(f'WARN: no columns rendered for composite occupancy/placefield figure.')
            return []

        composite_fig = plt.figure(figsize=(max(4.0 * float(n_columns), 8.0), 8.0), constrained_layout=True)
        composite_grid = gridspec.GridSpec(2, n_columns, figure=composite_fig, hspace=0.02, wspace=0.02)
        for col_idx in range(n_columns):
            ax_occ = composite_fig.add_subplot(composite_grid[0, col_idx])
            ax_occ.imshow(occupancy_images[col_idx])
            ax_occ.axis('off')
            ax_occ.set_title(column_labels[col_idx], fontsize=10)
            if col_idx == 0:
                ax_occ.set_ylabel('Occupancy', fontsize=10)

            ax_pf = composite_fig.add_subplot(composite_grid[1, col_idx])
            ax_pf.imshow(placefield_images[col_idx])
            ax_pf.axis('off')
            ax_pf.set_anchor('N')  # top-align the placefield image within its grid cell
            if col_idx == 0:
                ax_pf.set_ylabel('2D Placefields', fontsize=10)

        try:
            final_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='composite_occupancy_placefields_2D')
        except Exception:
            final_context = curr_active_pipeline.get_session_context().adding_context('display_fn', display_fn_name='composite_occupancy_placefields_2D')
        composite_out_paths, _ = curr_active_pipeline.output_figure(final_context, composite_fig, write_vector_format=write_vector_format, write_png=write_png, override_fig_man=fig_man, debug_print=debug_print)
        plt.close(composite_fig)
        return composite_out_paths


    # ==================================================================================================================================================================================================================================================================================== #
    # BEGIN FUNCTION BODY                                                                                                                                                                                                                                                                  #
    # ==================================================================================================================================================================================================================================================================================== #
    if getattr(curr_session_context, 'format_name', None) != 'dandi_nwb':
        print(f'WARN: figures_export_nwb_wmaze_display_completion_function skipped for non-dandi_nwb session: {curr_session_context}')
        return across_session_results_extended_dict

    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'figures_export_nwb_wmaze_display_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)')

    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    print(f'\tCURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}')

    custom_figure_output_path = self.collected_outputs_path
    custom_fig_man: FileOutputManager = FileOutputManager(figure_output_location=FigureOutputLocation.CUSTOM, context_to_path_mode=ContextToPathMode.GLOBAL_UNIQUE, override_output_parent_path=custom_figure_output_path)
    _batch_figure_kwargs = dict(override_fig_man=custom_fig_man)

    callback_outputs = {'figure_output_paths': [], 'timeline_pdf_path': None, 'export_all_tracks_result': None, 'subset_includelist': None, 'included_track_dock_identifiers': None}

    hardcoded_params = NWBDataSessionFormatRegisteredClass._get_session_specific_parameters(session_context=curr_active_pipeline.get_session_context())
    subset_includelist = hardcoded_params.decoder_building_session_names
    callback_outputs['subset_includelist'] = list(subset_includelist)
    print(f'\tsubset_includelist: {subset_includelist}')

    display_fn_kwargs = dict(subplots=(None, 9), fig_column_width=None, fig_row_height=1.0, resolution_multiplier=1.0)

    try:
        curr_active_pipeline.reload_default_display_functions()
        curr_active_pipeline.prepare_for_display()
    except Exception as e:
        print(f'WARN: figures_export_nwb_wmaze_display_completion_function display setup failed: {e}')
        if self.fail_on_exception:
            raise

    resolution_multiplier = 4.0
    param_text_box_kwargs = dict(should_disable=True, text_args={'fontsize': 7})

    for curr_display_function_name, extra_kwargs in [
        ('_display_2d_placefield_result_plot_ratemaps_2D', display_fn_kwargs | dict(brev_mode=PlotStringBrevityModeEnum.NONE,  # aclu only, no shank/cluster/qclu
                # fig_column_width=32.0, fig_row_height=4.0,
                resolution_multiplier=resolution_multiplier, 
                # param_text_box_kwargs=dict(text_args={'should_disable': True, 'fontsize': 7}),
                param_text_box_kwargs=deepcopy(param_text_box_kwargs),

            ),
        ),
        # ('_display_2d_placefield_occupancy', dict(param_text_box_kwargs=dict(should_disable=True, text_args={'fontsize': 7}),
        ('_display_2d_placefield_occupancy', dict(param_text_box_kwargs=deepcopy(param_text_box_kwargs))),
        # ('_display_1d_placefields', display_fn_kwargs),
    ]:
        try:
            out_paths = programmatic_render_to_file(curr_active_pipeline=curr_active_pipeline, curr_display_function_name=curr_display_function_name, subset_includelist=subset_includelist, write_vector_format=write_vector_format, write_png=write_png, debug_print=debug_print, **deepcopy(_batch_figure_kwargs), **deepcopy(extra_kwargs))
            callback_outputs['figure_output_paths'].extend(out_paths or [])
            print(f'\t{curr_display_function_name} figure_output_paths: {out_paths}')
            plt.close('all')
        except Exception as e:
            print(f'WARN: programmatic_render_to_file `{curr_display_function_name}` failed: {e}')
            if self.fail_on_exception:
                raise
            plt.close('all')

        finally:
            plt.close('all')

    ## END for curr_display_function_name, extra_kwargs in...

    composite_occupancy_display_kwargs = dict(param_text_box_kwargs=dict(should_disable=True, text_args={'fontsize': 7}))
    composite_ratemap_display_kwargs = display_fn_kwargs | dict(brev_mode=PlotStringBrevityModeEnum.NONE, resolution_multiplier=4.0, param_text_box_kwargs=dict(should_disable=True, text_args={'fontsize': 7}))
    try:
        composite_out_paths = _subfn_build_composite_maze_occupancy_placefields_figure(curr_active_pipeline, subset_includelist, occupancy_display_kwargs=composite_occupancy_display_kwargs, ratemaps_display_kwargs=composite_ratemap_display_kwargs, fig_man=custom_fig_man, write_png=write_png, write_vector_format=write_vector_format, debug_print=debug_print)
        callback_outputs['figure_output_paths'].extend(composite_out_paths or [])
        print(f'\tcomposite_occupancy_placefields_2D figure_output_paths: {composite_out_paths}')
    except Exception as e:
        print(f'WARN: composite occupancy/placefields export failed: {e}')
        if self.fail_on_exception:
            raise
    finally:
        plt.close('all')


    if not skip_widget_required_plots:
        cache_key = decoding_continuous_cache_key(laps_decoding_time_bin_size, None)
        directional_decoders_decode_result = curr_active_pipeline.global_computation_results.computed_data.get('DirectionalDecodersDecoded', None)
        continuously_decoded_cache = getattr(directional_decoders_decode_result, 'continuously_decoded_result_cache_dict', None) if directional_decoders_decode_result is not None else None
        if continuously_decoded_cache is None or cache_key not in continuously_decoded_cache:
            print(f'WARN: DirectionalDecodersDecoded missing cache_key {cache_key}; skipping spike-raster timeline export.')
            across_session_results_extended_dict['figures_export_nwb_wmaze_display_completion_function'] = callback_outputs
            print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
            return across_session_results_extended_dict

        spike_raster_window = None
        try:
            configure_pyqtgraph_for_unattended_rendering('figures_export_nwb_wmaze_display_completion_function')

            global_context = curr_active_pipeline.filtered_contexts['maze_GLOBAL']
            spike_raster_window, (active_2d_plot, *_rest) = Spike3DRasterWindowWidget.find_or_create_if_needed(curr_active_pipeline, force_create_new=True, allow_replace_hardcoded_main_plots_with_tracks=True, active_session_configuration_context=global_context)

            try:
                main_graphics_layout_widget = active_2d_plot.ui.get('main_graphics_layout_widget', None) if hasattr(active_2d_plot, 'ui') else None
                if main_graphics_layout_widget is not None and hasattr(main_graphics_layout_widget, 'useOpenGL'):
                    main_graphics_layout_widget.useOpenGL(False)
            except Exception as opengl_err:
                print(f'WARN: could not disable Spike2DRaster OpenGL for unattended export: {opengl_err}')

            build_proper_epoch_intervals(curr_active_pipeline=curr_active_pipeline, active_2d_plot=active_2d_plot, height=1.5)

            active_2d_plot.params.enable_non_marginalized_raw_result = False
            active_2d_plot.params.enable_marginal_over_direction = False
            active_2d_plot.params.enable_marginal_over_track_ID = True

            cmd = AddNewDecodedEpochMarginal_MatplotlibPlotCommand(spike_raster_window, curr_active_pipeline, active_time_bin_sizes_whitelist=[cache_key])
            cmd.execute()

            try:
                identifier_name = f'marginal_over_track_ID_ContinuousDecode - t_bin_size: {cache_key}'
                a_dock = active_2d_plot.find_display_dock(identifier_name)
                if a_dock is not None:
                    a_dock.setFixedHeight(130)
            except Exception as dock_err:
                print(f'WARN: could not set marginal dock fixed height: {dock_err}')

            block_until_render_complete(qapp_name='figures_export_nwb_wmaze_display_completion_function', max_wait_time_sec=180)

            default_included_track_dock_identifiers = ['intervals', 'rasters[raster_window]', 'new_curves_separate_plot', f'marginal_over_track_ID_ContinuousDecode - t_bin_size: {cache_key}']
            resolved_included_track_dock_identifiers = list(reversed(included_track_dock_identifiers or default_included_track_dock_identifiers))
            callback_outputs['included_track_dock_identifiers'] = resolved_included_track_dock_identifiers

            display_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='export_all_time_tracks')
            timeline_output_pdf_path = custom_fig_man.get_figure_save_file_path(display_context, make_folder_if_needed=False).with_suffix('.pdf')
            saved_output_pdf_path = FigureToImageHelpers.export_wrapped_tracks_to_paged_df(active_2d_plot, output_pdf_path=timeline_output_pdf_path, included_track_dock_identifiers=resolved_included_track_dock_identifiers, debug_max_num_pages=25)
            export_result = {'fig_save_path': saved_output_pdf_path}
            callback_outputs['export_all_tracks_result'] = export_result
            callback_outputs['timeline_pdf_path'] = export_result.get('fig_save_path', None)
            print(f'\ttimeline_pdf_path: {callback_outputs["timeline_pdf_path"]}')

        except Exception as e:
            print(f'WARN: figures_export_nwb_wmaze_display_completion_function spike-raster timeline export failed: {e}')
            if fail_on_exception_for_debugging or self.fail_on_exception:
                raise

        finally:
            if spike_raster_window is not None:
                try:
                    spike_raster_window.close()
                    pg.mkQApp('figures_export_nwb_wmaze_display_completion_function').processEvents()
                except Exception as close_err:
                    print(f'WARN: could not close spike raster window after timeline export: {close_err}')

    else:
        ## skip_widget_required_plots == True
        print(f'WARN: skip_widget_required_plots == True so skipping SpikeRaster2D/window plot')

    across_session_results_extended_dict['figures_export_nwb_wmaze_display_completion_function'] = callback_outputs
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict



@function_attributes(short_name=None, tags=['figure', 'batch', 'fig-export', 'hairly-plot'], input_requires=[], output_provides=[], uses=['_display_generalized_decoded_yellow_blue_marginal_epochs', '_display_decoded_trackID_marginal_hairy_position', '_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay'], used_by=[], creation_date='2025-05-16 15:17', related_items=['generalized_decode_epochs_dict_and_export_results_completion_function'])
def figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                                                                        included_figures_names=['_display_generalized_decoded_yellow_blue_marginal_epochs', '_display_decoded_trackID_marginal_hairy_position', '_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay', '_display_placefield_stable_formation_time_distribution', '_display_measured_vs_decoded_occupancy_distributions', '_display_trial_to_trial_reliability'],
                                                                                        display_function_kwargs_dict: Optional[Dict]=None, ## custom KWARGS to be passed to each function                                                                                        
                                                                                        extreme_threshold: float=0.8, opacity_max:float=0.7, thickness_ramping_multiplier:float=35.0,
                                                                                        fail_on_exception_for_debugging:bool=False, export_filename_extra_suffix_parts: Optional[List[str]]=None,
                                                                                        
                                                                                        **additional_marginal_overlaying_measured_position_kwargs) -> dict:
    """ Multi-purpose batch display function that just plots the figures so we don't have to wait for the entire batch_figures_plotting on 2025-04-16 15:22.
    corresponding to by `generalized_decode_epochs_dict_and_export_results_completion_function` 
    
    This is the global across-session marginal over trackID
    

    #TODO 2026-09-18 13:32: - [ ] NOTE: '_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay' NEEDS RECENTLY RAN 'generalized_decode_epochs_dict_and_export_results_completion_function' THAT WAS RAN WITH THE RIGHT TIME BINS FOR THE FIGURES GENERATED TO BE ACCURATE!

    ## Getting outputs    
        _flattened_paths_dict = {} ## Outputs:

        _out_dict = _across_session_results_extended_dict.get('figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function', {}).get('_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay', {}) # FigureCollector 
        save_paths_dict = _out_dict.get('out_paths', {})
        for epoch_name, a_variant_paths_dict in save_paths_dict.items():
            ## loop over all variants:
            for a_variant_name, a_path in a_variant_paths_dict.items():
                if a_path is not None:
                    _curr_key = f"{epoch_name}.{a_variant_name}"
                    _flattened_paths_dict[_curr_key] = a_path


        _flattened_paths_dict


    """
    from pyphoplacecellanalysis.General.Mixins.ExportHelpers import FileOutputManager, FigureOutputLocation, ContextToPathMode	
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.EpochComputationFunctions import EpochComputationDisplayFunctions
    from benedict import benedict
    from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting
    from pyphocorehelpers.plotting.media_output_helpers import PDFHelpers
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import Assert
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import apply_export_filename_extra_suffix_parts_to_pipeline

    apply_export_filename_extra_suffix_parts_to_pipeline(curr_active_pipeline, export_filename_extra_suffix_parts=export_filename_extra_suffix_parts) ## disambiguates variant export filenames (e.g. appending '-variant_trackBodyPeakOnly'); note figure filenames built from display contexts are unaffected

    if display_function_kwargs_dict is None:
        display_function_kwargs_dict = {}

    # 'trackID_weighted_position_posterior'
    if across_session_results_extended_dict is None:
        across_session_results_extended_dict = {}


    across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'] = {}


    assert self.collected_outputs_path.exists()
    curr_session_name: str = curr_active_pipeline.session_name # '2006-6-08_14-26-15'
    CURR_BATCH_OUTPUT_PREFIX: str = f"{self.BATCH_DATE_TO_USE}-{curr_session_name}"
    print(f'CURR_BATCH_OUTPUT_PREFIX: {CURR_BATCH_OUTPUT_PREFIX}', flush=True)
    
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<', flush=True)
    print(f'figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(curr_session_context: {curr_session_context}, curr_session_basedir: {str(curr_session_basedir)}, ...)', flush=True)
    custom_figure_output_path = self.collected_outputs_path
    assert custom_figure_output_path.exists(), f"custom_figure_output_path: '{custom_figure_output_path}' does not exist!"
    
    custom_fig_man: FileOutputManager = FileOutputManager(figure_output_location=FigureOutputLocation.CUSTOM, context_to_path_mode=ContextToPathMode.GLOBAL_UNIQUE, override_output_parent_path=custom_figure_output_path)
    
    # print(f'custom_figure_output_path: "{custom_figure_output_path}"')
    # test_context = IdentifyingContext(format_name='kdiba',animal='gor01',exper_name='one',session_name='2006-6-08_14-26-15',display_fn_name='display_long_short_laps')
    test_display_output_path = custom_fig_man.get_figure_save_file_path(curr_active_pipeline.get_session_context(), make_folder_if_needed=False)
    print(f'\ttest_display_output_path: "{test_display_output_path}"', flush=True)

    curr_active_pipeline.reload_default_display_functions()

    wants_multicolor: bool = ('_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay' in included_figures_names) or ('trackID_weighted_position_posterior' in included_figures_names)
    wants_directional: bool = ('_display_directional_merged_pf_decoded_stacked_epoch_slices' in included_figures_names) or ('directional_decoded_stacked_epoch_slices' in included_figures_names)


    # ==================================================================================================================================================================================================================================================================================== #
    # '_display_directional_merged_pf_decoded_stacked_epoch_slices'                                                                                                                                                                                                         #
    # ==================================================================================================================================================================================================================================================================================== #
    ## this is the export of the separate 1D decoder posteriors to images
    ## Skip when MultiColor is also requested: both write the same long_*/greyscale_shared_norm (+ mergedV/multi) paths; MultiColor competition-normalized export is the sole source of truth.
    if wants_directional and wants_multicolor:
        print(f'\t skipping "_display_directional_merged_pf_decoded_stacked_epoch_slices" because MultiColor is also requested (avoids overwriting greyscale_shared_norm / mergedV / combined/multi).', flush=True)
    elif wants_directional and (not wants_multicolor):

        try:
            print(f'\t trying "_display_directional_merged_pf_decoded_stacked_epoch_slices"', flush=True)
            a_params_kwargs = {} | display_function_kwargs_dict.get('_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay', {})
            display_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='directional_decoded_stacked_epoch_slices')
            _out = curr_active_pipeline.display('_display_directional_merged_pf_decoded_stacked_epoch_slices', display_context, defer_render=True, save_figure=True,
                                                # override_fig_man=custom_fig_man, 
                                                parent_output_folder=custom_figure_output_path,
                                                **a_params_kwargs,
                                            )
            
            # _out = EpochComputationDisplayFunctions._display_directional_merged_pf_decoded_stacked_epoch_slices(curr_active_pipeline, None, None, None, include_includelist=None, save_figure=True)
            keys_to_convert_to_benedict = ['export_paths', 'out_custom_formats_dict']
            _out = {k:benedict(v) if (k in keys_to_convert_to_benedict) else v for k, v in _out.items()}
            
            across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                '_display_directional_merged_pf_decoded_stacked_epoch_slices': _out,
            })

            ## Directional-only: build combined/multi once from independent 1D greyscale_shared_norm exports:
            post_export_build_combined_kwargs = dict(epoch_name_list=['ripple'], included_epoch_idxs=None, progress_print=True, should_use_raw_rgba_export_image=False, should_add_col_row_labels=False) | deepcopy(additional_marginal_overlaying_measured_position_kwargs.get('post_export_build_combined_images_kwargs', {})) #TODO [ ] Update to pop from `a_params_kwargs` first
            out_custom_formats_dict = _out.get('out_custom_formats_dict', None)
            if out_custom_formats_dict is not None:
                print(f'\t post_export_build_combined_images after directional (layout=greyscale_shared_norm)...', flush=True)
                custom_merge_layout_dict = [['greyscale_shared_norm']]
                _out_final_merged_image_save_paths, _out_final_merged_images = PosteriorExporting.post_export_build_combined_images(out_custom_formats_dict=out_custom_formats_dict, custom_merge_layout_dict=custom_merge_layout_dict, **post_export_build_combined_kwargs)
                _out['final_merged_image_save_paths'] = deepcopy(_out_final_merged_image_save_paths)
                across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function']['_display_directional_merged_pf_decoded_stacked_epoch_slices'] = _out
                print(f'\t post_export_build_combined_images after directional: wrote {len(_out_final_merged_image_save_paths)} combined/multi images', flush=True)
            

        except Exception as e:
            print(f'\tfigures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(...): "_display_directional_merged_pf_decoded_stacked_epoch_slices" failed with error: {e}\n skipping.', flush=True)
            print(traceback.format_exc(), flush=True)
            if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
                raise
        




    # ==================================================================================================================================================================================================================================================================================== #
    # '_display_generalized_decoded_yellow_blue_marginal_epochs'                                                                                                                                                                                                                           #
    # ==================================================================================================================================================================================================================================================================================== #
    if '_display_generalized_decoded_yellow_blue_marginal_epochs' in included_figures_names:
        # _display_generalized_decoded_yellow_blue_marginal_epochs ___________________________________________________________________________________________________________________________________________________________________________________________________________________________ #
        try:
            print(f'\t trying "_display_generalized_decoded_yellow_blue_marginal_epochs"', flush=True)
            _out = curr_active_pipeline.display('_display_generalized_decoded_yellow_blue_marginal_epochs', curr_active_pipeline.get_session_context(), defer_render=True, save_figure=True, is_dark_mode=False, override_fig_man=custom_fig_man)
            across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                '_display_generalized_decoded_yellow_blue_marginal_epochs': _out,
            })

        except Exception as e:
            print(f'\tfigures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(...): "_display_generalized_decoded_yellow_blue_marginal_epochs" failed with error: {e}\n skipping.', flush=True)
            print(traceback.format_exc(), flush=True)
            if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
                raise
    ## END if '_display_generalized_decoded_yellow...


    # ==================================================================================================================================================================================================================================================================================== #
    # '_display_decoded_trackID_marginal_hairy_position'                                                                                                                                                                                                                                   #
    # ==================================================================================================================================================================================================================================================================================== #
    if '_display_decoded_trackID_marginal_hairy_position' in included_figures_names:
        print(f'\t trying "_display_decoded_trackID_marginal_hairy_position"', flush=True)
        interesting_hair_parameter_kwarg_dict = {
            # 'defaults': dict(extreme_threshold=0.8, opacity_max=0.7, thickness_ramping_multiplier=35),
            'overrides': dict(extreme_threshold=extreme_threshold, opacity_max=opacity_max, thickness_ramping_multiplier=thickness_ramping_multiplier),
            # '50_sec_window_scale': dict(extreme_threshold=0.5, thickness_ramping_multiplier=50),
            'full_1700_sec_session_scale': dict(extreme_threshold=0.5, thickness_ramping_multiplier=12), ## really interesting, can see the low-magnitude endcap short-like firing
            # 'experimental': dict(extreme_threshold=0.8, thickness_ramping_multiplier=55),
        }
        
        # disable_all_grid_bin_bounds_lines: bool = additional_marginal_overlaying_measured_position_kwargs.get('disable_all_grid_bin_bounds_lines', False)
        if 'disable_all_grid_bin_bounds_lines' not in additional_marginal_overlaying_measured_position_kwargs:
            additional_marginal_overlaying_measured_position_kwargs['disable_all_grid_bin_bounds_lines'] = False ## show the lines by default for big figures


        ## loop through the configs:
        for a_plot_name, a_params_kwargs in interesting_hair_parameter_kwarg_dict.items():
        
            # _display_decoded_trackID_marginal_hairy_position ___________________________________________________________________________________________________________________________________________________________________________________________________________________________ #
            display_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='trackID_marginal_hairy_position')

            try:
                sub_context = display_context.adding_context('subplot', subplot_name=a_plot_name)
                _out = curr_active_pipeline.display('_display_decoded_trackID_marginal_hairy_position', sub_context, defer_render=True, save_figure=True, override_fig_man=custom_fig_man, 
                                                    # extreme_threshold=extreme_threshold, opacity_max=opacity_max, thickness_ramping_multiplier=thickness_ramping_multiplier, **additional_marginal_overlaying_measured_position_kwargs,
                                                    **(a_params_kwargs | additional_marginal_overlaying_measured_position_kwargs), ## expand passed params 
                                                    )
                # across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                #     '_display_decoded_trackID_marginal_hairy_position': _out,
                # })
                                
            except Exception as e:
                print(f'\tfigures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(...): "_display_decoded_trackID_marginal_hairy_position" failed with error: {e}\n skipping.', flush=True)
                print(traceback.format_exc(), flush=True)
                if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
                    raise
    ## END if '_display_decoded_trackID_marginal_hairy_position...


    # ==================================================================================================================================================================================================================================================================================== #
    # '_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay' -- NOTE: this does all posterior export formats, not just the MultiColorCoverlay (e.g. 'greyscale', 'greyscale_shared_norm', 'viridis_shared_norm', etc.             #
    # ==================================================================================================================================================================================================================================================================================== #

    

    if wants_multicolor:
        print(f'\t trying "_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay"', flush=True)
        try:
            ## INPUTS: a_params_kwargs
            # display_function_kwargs_dict = {'_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay': dict(time_bin_size = 0.02), },
            a_params_kwargs = dict(time_bin_size = 0.02) | display_function_kwargs_dict.get('_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay', {})
            display_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='trackID_weighted_position_posterior')
            _out = curr_active_pipeline.display('_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay', display_context, defer_render=True, save_figure=True,
                                                # override_fig_man=custom_fig_man, 
                                                parent_output_folder=custom_figure_output_path,
                                                **a_params_kwargs,
                                            )
            
            # _out = EpochComputationDisplayFunctions._display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay(curr_active_pipeline, None, None, None, include_includelist=None, save_figure=True)
            keys_to_convert_to_benedict = ['out_paths', 'out_custom_formats_dict']
            _out = {k:benedict(v) if (k in keys_to_convert_to_benedict) else v for k, v in _out.items()}

            across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                '_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay': _out,
            })

            ## try to get kwargs
            # post_export_build_combined_images_kwargs = dict(included_epoch_idxs=[0, 1], should_use_raw_rgba_export_image=True),
            post_export_build_combined_kwargs = dict(epoch_name_list=['ripple'], included_epoch_idxs=None, progress_print=True, should_use_raw_rgba_export_image=False, should_add_col_row_labels=False) | additional_marginal_overlaying_measured_position_kwargs.pop('post_export_build_combined_images_kwargs', {})

            out_custom_formats_dict = _out.get('out_custom_formats_dict', None)
            if out_custom_formats_dict is not None:
                print(f'\t post_export_build_combined_images after MultiColor (layout=greyscale_shared_norm)...', flush=True)
                custom_merge_layout_dict = [
                    # ['greyscale'],
                    ['greyscale_shared_norm'],
                    # ['psuedo2D_ignore/raw_rgba'], ## Implicitly always appends the pseudo2D_ignore/raw_rgba image at the bottom row
                ]
                _out_final_merged_image_save_paths, _out_final_merged_images = PosteriorExporting.post_export_build_combined_images(out_custom_formats_dict=out_custom_formats_dict, custom_merge_layout_dict=custom_merge_layout_dict, **post_export_build_combined_kwargs) ## currently skip laps, just do ripples
                _out['final_merged_image_save_paths'] = deepcopy(_out_final_merged_image_save_paths)
                print(f'\t post_export_build_combined_images after MultiColor: wrote {len(_out_final_merged_image_save_paths)} combined/multi images', flush=True)
                
                # across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                #     '_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay': _out,
                # })

        except Exception as e:
            print(f'\tfigures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(...): "_display_decoded_trackID_weighted_position_posterior_withMultiColorOverlay" failed with error: {e}\n skipping.', flush=True)
            print(traceback.format_exc(), flush=True)
            if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
                raise



    # ==================================================================================================================================================================================================================================================================================== #
    # `_display_placefield_stable_formation_time_distribution`                                                                                                                                                                                                                             #
    # ==================================================================================================================================================================================================================================================================================== #
    if ('_display_placefield_stable_formation_time_distribution' in included_figures_names) or ('pf_stable_formation_time' in included_figures_names):
        print(f'\t trying "_display_placefield_stable_formation_time_distribution"', flush=True)
        try:
            display_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='pf_stable_formation_time')
            _out = curr_active_pipeline.display('_display_placefield_stable_formation_time_distribution', display_context, defer_render=True, save_figure=True,
                                                # override_fig_man=custom_fig_man, 
                                                parent_output_folder=custom_figure_output_path,
                                            )
            
            across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                '_display_placefield_stable_formation_time_distribution': _out,
            })
            

        except Exception as e:
            print(f'\tfigures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(...): "_display_placefield_stable_formation_time_distribution" failed with error: {e}\n skipping.', flush=True)
            print(traceback.format_exc(), flush=True)
            if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
                raise


    # ==================================================================================================================================================================================================================================================================================== #
    # `_display_measured_vs_decoded_occupancy_distributions`                                                                                                                                                                                                                             #
    # ==================================================================================================================================================================================================================================================================================== #
    if ('_display_measured_vs_decoded_occupancy_distributions' in included_figures_names) or ('meas_v_decoded_occupancy' in included_figures_names):
        print(f'\t trying "_display_measured_vs_decoded_occupancy_distributions"', flush=True)
        try:
            display_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='meas_v_decoded_occupancy')
            _out = curr_active_pipeline.display('_display_measured_vs_decoded_occupancy_distributions', display_context, defer_render=True, save_figure=True,
                                                override_fig_man=custom_fig_man,
                                                # parent_output_folder=custom_figure_output_path,
                                                #  size=[6.5, 2], dpi=100,
                                                size=[3.5, 2], dpi=100,
                                                prepare_for_publication=False,
                                                # prepare_for_publication=True,
                                            )
            
            ## INPUT: `_out`
            fig_5_save_paths = _out['save_paths']
            figure5_final_out_path: Path = fig_5_save_paths[0]
            curr_stem = figure5_final_out_path.stem.strip('_laps_Laps') # 'meas_v_decoded_occupancy_0•05_2•0_[1, 2, 4, 6, 7, 8, 9]_laps_Laps'
            curr_stem = f"{curr_stem}_MERGED" # 'meas_v_decoded_occupancy_0•05_2•0_[1, 2, 4, 6, 7, 8, 9]'
            figure5_final_out_path = figure5_final_out_path.with_stem(curr_stem) # 'ProgrammaticDisplayFunctionTesting/2025-08-21/kdiba/gor01/two/2006-6-12_16-53-46/meas_v_decoded_occupancy_0•05_2•0_[1, 2, 4, 6, 7, 8, 9]_MERGED.pdf'
            PDFHelpers.concatenate_pdfs_vertically(fig_5_save_paths, figure5_final_out_path)
            _out['figure5_final_out_path'] = figure5_final_out_path

            across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                '_display_measured_vs_decoded_occupancy_distributions': _out,
            })
            

        except Exception as e:
            print(f'\tfigures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(...): "_display_measured_vs_decoded_occupancy_distributions" failed with error: {e}\n skipping.', flush=True)
            print(traceback.format_exc(), flush=True)
            if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
                raise



    # ==================================================================================================================================================================================================================================================================================== #
    # `_display_trial_to_trial_reliability`                                                                                                                                                                                                                             #
    # ==================================================================================================================================================================================================================================================================================== #
    

    if ('_display_trial_to_trial_reliability' in included_figures_names) or ('trial_to_trial_reliability' in included_figures_names):
        print(f'\t trying "_display_trial_to_trial_reliability"', flush=True)
        try:
            import pyphoplacecellanalysis.External.pyqtgraph as pg
            from pyphocorehelpers.gui.Qt.color_helpers import ColormapHelpers
            from pyphoplacecellanalysis.External.pyqtgraph_extensions.graphicsItems.LabelItem.ClickableLabelItem import SelectableLabelItem
            from pyphoplacecellanalysis.GUI.PyQtPlot.Widgets.ContainerBased.TrialByTrialActivityWindow import TrialByTrialActivityWindow
            from pyphoplacecellanalysis.General.Mixins.ExportHelpers import export_pyqtgraph_plot

            cmap = ColormapHelpers.create_transparent_colormap(cmap_name='Reds', lower_bound_alpha=0.01, should_return_LinearSegmentedColormap=False)
            
            pg.setConfigOption('antialias', False)
            display_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='trial_to_trial_reliability')
            _out = curr_active_pipeline.display('_display_trial_to_trial_reliability', display_context, defer_render=True, save_figure=True,
                                                # override_fig_man=custom_fig_man,
                                                # parent_output_folder=custom_figure_output_path,
                                                cmap=cmap, is_publication_ready_figure=True,
                                            )
            
            ## INPUT: `_out` -- _a_trial_by_trial_window

            saved_figure_path: Path = _out.plots_data.saved_figure_paths

            # trial_to_trial_reliability_save_path = Path('data').joinpath('trial_to_trial_reliability.svg').resolve()
            # export_pyqtgraph_plot(_out['_display_trial_to_trial_reliability'].plots['root_render_widget'], savepath=trial_to_trial_reliability_save_path) # works

            across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                '_display_trial_to_trial_reliability': {'fig_save_path': saved_figure_path},
            })
            

        except Exception as e:
            print(f'\tfigures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(...): "_display_trial_to_trial_reliability" failed with error: {e}\n skipping.', flush=True)
            print(traceback.format_exc(), flush=True)
            if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
                raise
        



    # ==================================================================================================================================================================================================================================================================================== #
    # `_render_export_all_time_tracks`                                                                                                                                                                                                                             #
    # ==================================================================================================================================================================================================================================================================================== #
    
    if ('_render_export_all_time_tracks' in included_figures_names) or ('export_all_time_tracks' in included_figures_names):
        print(f'\t trying "_render_export_all_time_tracks"', flush=True)
        try:
            import pyphoplacecellanalysis.External.pyqtgraph as pg
            from pyphocorehelpers.gui.Qt.color_helpers import ColormapHelpers
            from pyphoplacecellanalysis.General.Mixins.ExportHelpers import FigureToImageHelpers
            from pyphoplacecellanalysis.Pho2D.PyQtPlots.Extensions.pyqtgraph_helpers import block_until_render_complete
            from pyphoplacecellanalysis.GUI.PyQtPlot.Widgets.SpikeRasterWidgets.spike_raster_widgets import _setup_spike_raster_window_for_debugging
            from PyQt5.QtCore import QTimer
            import time
            
            app = pg.mkQApp('render_export_all_time_tracks')
            
            # For PlotWidget
            pg.setConfigOptions(useOpenGL=True)
            pg.setConfigOption('antialias', False)
            # _restore_previous_matplotlib_settings_callback = matplotlib_configuration_update(is_interactive=True, backend='Qt5Agg')
            global_epoch_name = curr_active_pipeline.find_Global_epoch_name()
            global_epoch_context = curr_active_pipeline.filtered_contexts[global_epoch_name]
            
            display_context = curr_active_pipeline.build_display_context_for_session(display_fn_name='export_all_time_tracks')

            #  Create a new `SpikeRaster2D` instance using `_display_spike_raster_pyqtplot_2D` and capture its outputs:
            _out = curr_active_pipeline.display(display_function='_display_spike_rasters_window',
                                                 active_session_configuration_context=global_epoch_context,
                                                #  active_session_configuration_context=IdentifyingContext(format_name='kdiba',animal='vvp01',exper_name='two',session_name='2006-4-10_12-58-3',filter_name='maze_any',lap_dir='any'),
                                                 ) # _display_spike_rasters_window

            active_2d_plot = _out['spike_raster_plt_2d']
            assert active_2d_plot is not None, f"failed to get active_2d_plot after trying to display _display_spike_rasters_window."
                
            spike_raster_window = _out['spike_raster_window']
            assert spike_raster_window is not None, f"failed to get spike_raster_window after trying to display _display_spike_rasters_window."

            def _perform_output_figure_delayed():
                ## #TODO 2025-08-22 10:25: - [ ] Output to correct path (see above):
                print(f'\t_perform_output_figure_delayed() running inside timer!')     
                if custom_fig_man is not None:
                    print(f'custom_fig_man is not None! Custom output path will be used!')
                    test_display_output_path = custom_fig_man.get_figure_save_file_path(display_context, make_folder_if_needed=False)
                    print(f'\ttest_display_output_path: "{test_display_output_path}"')
                else:
                    raise NotImplementedError(f'needs displayman!')

                ## INPUTS: im_posterior_x_stack, track_labels, 
                output_pdf_path: Path = test_display_output_path.with_suffix('.pdf')
                print(f'\t\t_render_export_all_time_tracks: output_pdf_path: "{output_pdf_path}"')
                ## Export the wrapped tracks:
                included_track_dock_identifiers: Optional[List[str]] = additional_marginal_overlaying_measured_position_kwargs.pop('included_track_dock_identifiers', None)
                track_labels: Optional[List[str]] = additional_marginal_overlaying_measured_position_kwargs.pop('track_labels', None)
                saved_output_pdf_path = FigureToImageHelpers.export_wrapped_tracks_to_paged_df(active_2d_plot, output_pdf_path=output_pdf_path, included_track_dock_identifiers=included_track_dock_identifiers, track_labels=track_labels, debug_max_num_pages=25)
                print(f'\t\t_render_export_all_time_tracks: saved_output_pdf_path: "{saved_output_pdf_path}"')
                across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                    '_render_export_all_time_tracks': {'fig_save_path': saved_output_pdf_path},
                })
                print(f'\t_render_export_all_time_tracks: _perform_output_figure_delayed() inside timer -- DONE.')     


            all_global_menus_actionsDict, global_flat_action_dict, _all_outputs_dict = _setup_spike_raster_window_for_debugging(spike_raster_window, wants_docked_raster_window_track=True, enable_interval_overview_track=False, allow_replace_hardcoded_main_plots_with_tracks=True,
                        additional_post_hoc_fcns = dict(output_figure=_perform_output_figure_delayed),
            )

            # Run after a 0.5 second delay

            across_session_results_extended_dict['figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function'].update({
                '_render_export_all_time_tracks': {'fig_save_path': None},
            })
            
            print(f'_render_export_all_time_tracks: WAITING to call `_perform_output_figure_delayed`...')
            # QTimer.singleShot(1800, _perform_output_figure_delayed) # 1.8 sec

            print(f"_render_export_all_time_tracks: I got the QApplication: {app}")

            ## the above `_setup_spike_raster_window_for_debugging` does some rendering asynchronously, so I need to wait until all of that is finished before moving foward and rendering to output...
            # num_process_wait_cycles: int = 20
            # for i in range(num_process_wait_cycles):
            #     print(f'\t\t_render_export_all_time_tracks: process wait loop[{i}/{num_process_wait_cycles}]')
            #     app.processEvents()
            #     time.sleep(0.05)  # 50ms per pass


            print(f'waiting until complete....')
            block_until_render_complete()
            print(f'\tblock_until_render_complete is done. Continuing execution.')


            # print(f'_render_export_all_time_tracks: Calling "_perform_output_figure_delayed" after delay')
            # _perform_output_figure_delayed()
            print(f'\t\t_render_export_all_time_tracks: done.')
            ## INPUT: `_out` -- _a_trial_by_trial_window

            # export_all_time_tracks_save_path = Path('data').joinpath('export_all_time_tracks.svg').resolve()
            # export_pyqtgraph_plot(_out['_render_export_all_time_tracks'].plots['root_render_widget'], savepath=export_all_time_tracks_save_path) # works

        except Exception as e:
            print(f'\tfigures_plot_generalized_decode_epochs_dict_and_export_results_completion_function(...): "_render_export_all_time_tracks" failed with error: {e}\n skipping.', flush=True)
            print(traceback.format_exc(), flush=True)
            if fail_on_exception_for_debugging or getattr(self, 'fail_on_exception', False):
                raise
        



    print(f'>>\t done with {curr_session_context}', flush=True)
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>', flush=True)
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>', flush=True)

    # return True
    return across_session_results_extended_dict







# ==================================================================================================================== #
# END COMPLETION FUNCTIONS                                                                                             #
# ==================================================================================================================== #

_pre_user_completion_functions_header_template_str: str = f"""
# ==================================================================================================================== #
# BEGIN USER COMPLETION FUNCTIONS                                                                                      #
# ==================================================================================================================== #
from copy import deepcopy
import traceback
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable, Union, Any
from pyphocorehelpers.function_helpers import function_attributes
from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import register_batch_output_file


custom_user_completion_functions = []
"""

_post_user_completion_functions_footer_template_str: str = f"""
# ==================================================================================================================== #
# END USER COMPLETION FUNCTIONS                                                                                        #
# ==================================================================================================================== #
"""

def write_test_script(custom_user_completion_function_template_code: str, script_file_override: Optional[Path]=None):
    """Save out the generated `custom_user_completion_function_template_code` string to file for testing"""
    test_python_script_path = script_file_override or Path('output/test_script.py').resolve()
    with open(test_python_script_path, 'w') as script_file:
        script_content = custom_user_completion_function_template_code
        script_file.write(script_content)
    print(f'wrote: {test_python_script_path}')
    return test_python_script_path


@function_attributes(short_name=None, tags=['globus', 'transfer', 'post-complete', 'pure'], input_requires=[], output_provides=[], uses=['phoglobushelpers.lab_transfers.copy_file_list'], used_by=[], creation_date='2026-12-09 11:50', related_items=[])
def globus_transfer_registered_outputs_completion_function(self, global_data_root_parent_path, curr_session_context, curr_session_basedir, curr_active_pipeline, across_session_results_extended_dict: dict,
                                                             enable: Optional[bool]=None, include_session_files: Optional[bool]=None, source: str = 'scratch', dest: str = 'apogee', dry_run: bool = False, interactive: bool = False, **kwargs) -> dict:
    """Async Scratch→Apogee Globus transfer of this-run tracked outputs (opt-in).

    Skips unless ``self.enable_post_complete_globus_transfer`` or kwargs ``enable=True``.
    Default transfers collected_outputs paths only; set ``include_session_files`` / ``self.globus_include_session_files`` for session pickles/h5.
    """
    print(f'<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<')
    print(f'globus_transfer_registered_outputs_completion_function(curr_session_context: {curr_session_context}, ...)')
    _callback_key = 'globus_transfer_registered_outputs_completion_function'
    should_enable = bool(enable) if enable is not None else bool(getattr(self, 'enable_post_complete_globus_transfer', False))
    should_include_session = bool(include_session_files) if include_session_files is not None else bool(getattr(self, 'globus_include_session_files', False))
    if not should_enable:
        print('\tskipping Globus transfer (enable_post_complete_globus_transfer=False).')
        across_session_results_extended_dict[_callback_key] = {'skipped': True, 'reason': 'disabled'}
        return across_session_results_extended_dict

    hdf5_output_path = getattr(self, 'last_hdf5_output_path', None)
    if hdf5_output_path is None:
        try:
            _candidate_h5 = Path(curr_active_pipeline.get_output_path()).joinpath('pipeline_results.h5')
            if _candidate_h5.exists():
                hdf5_output_path = _candidate_h5.resolve()
        except Exception:
            hdf5_output_path = None

    # Temporarily honor kwargs include_session_files for _collect even if the handler flag is still False
    _prev_include = bool(getattr(self, 'globus_include_session_files', False))
    if should_include_session and (not _prev_include):
        self.globus_include_session_files = True
    try:
        entries = self._collect_session_run_output_entries(curr_active_pipeline=curr_active_pipeline, curr_session_context=curr_session_context, across_session_results_extended_dict=across_session_results_extended_dict, hdf5_output_path=hdf5_output_path)
    except Exception as e:
        print(f'\tWARN: _collect_session_run_output_entries failed: {e}; falling back to session_run_output_paths only.')
        entries = [{'path': str(p), 'kind': 'collected_outputs'} for p in (getattr(self, 'session_run_output_paths', None) or [])]
    finally:
        self.globus_include_session_files = _prev_include

    if not should_include_session:
        collected_root = Path(self.collected_outputs_path).resolve() if getattr(self, 'collected_outputs_path', None) is not None else None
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
    else:
        # Ensure session artifacts are present when requested (deduped below)
        for p, art in [
            (getattr(curr_active_pipeline, 'pickle_path', None), 'loadedSessPickle'),
            (getattr(curr_active_pipeline, 'global_computation_results_pickle_path', None), 'global_computation_results'),
            (hdf5_output_path, 'pipeline_results_h5'),
        ]:
            if p is None:
                continue
            try:
                entries.append({'path': str(Path(p).resolve()), 'kind': 'session_data', 'metadata': {'artifact': art}})
            except Exception:
                continue
        ## END for p, art in ...

    paths = []
    seen = set()
    for e in entries:
        key = str(e.get('path'))
        if not key or key in seen:
            continue
        seen.add(key)
        paths.append(key)
    ## END for e in entries...
    if not paths:
        print('\tno tracked output files; nothing to transfer.')
        across_session_results_extended_dict[_callback_key] = {'skipped': True, 'reason': 'empty', 'n_files': 0, 'globus_task_ids': []}
        return across_session_results_extended_dict

    print(f'\ttransferring {len(paths)} file(s) via Globus ({source} -> {dest}, async)...')
    try:
        from phoglobushelpers.lab_transfers import copy_file_list
        path_df = copy_file_list(
            paths=paths,
            source=source,
            dest=dest,
            synchronous_wait=False,
            dry_run=bool(dry_run),
            interactive=bool(interactive),
            transfer_label_prefix=f"batch {getattr(self, 'BATCH_DATE_TO_USE', '')} {curr_session_context.get_description(separator='_', include_property_names=False)}",
        )
        task_ids = list(path_df.attrs.get('globus_task_ids') or [])
        self.last_globus_task_ids = list(task_ids)
        across_session_results_extended_dict[_callback_key] = {
            'skipped': False,
            'n_files': int(len(paths)),
            'globus_task_ids': task_ids,
            'include_session_files': should_include_session,
            'dry_run': bool(dry_run),
        }
        print(f'\tGlobus task id(s): {task_ids}')
    except Exception as e:
        print(f'\tERROR: Globus transfer failed: {e}')
        across_session_results_extended_dict[_callback_key] = {'skipped': False, 'error': str(e), 'n_files': int(len(paths)), 'globus_task_ids': []}
        if bool(getattr(self, 'fail_on_exception', False)):
            raise
    print(f'>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>')
    return across_session_results_extended_dict


def MAIN_get_template_string(BATCH_DATE_TO_USE: str, collected_outputs_path:Path, override_custom_user_completion_functions_dict: Optional[Dict]=None):
    """ Gets the python code template string that will be inserted into the produced python scripts.
    
    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import MAIN_get_template_string
    

    from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import MAIN_get_template_string
    
    custom_user_completion_function_template_code, custom_user_completion_functions_dict = MAIN_get_template_string()

    """
    if override_custom_user_completion_functions_dict is None:
        # If None is provided, use batch-default completion set (not KDIBA-specific). For KDIBA `_session_post_fixup`, pass explicit `override_custom_user_completion_functions_dict` that includes kdiba_session_post_fixup_completion_function.
        custom_user_completion_functions_dict = {
                                    "export_rank_order_results_completion_function": export_rank_order_results_completion_function,
                                    "figures_rank_order_results_completion_function": figures_rank_order_results_completion_function,
                                    # "compute_and_export_marginals_dfs_completion_function": compute_and_export_marginals_dfs_completion_function,
                                    'determine_session_t_delta_completion_function': determine_session_t_delta_completion_function,
                                    'perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function': perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function,
                                    'compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function': compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function,
                                    'compute_and_export_session_epoch_score_shuffles_completion_function': compute_and_export_session_epoch_score_shuffles_completion_function,
                                    'compute_and_export_session_instantaneous_spike_rates_completion_function': compute_and_export_session_instantaneous_spike_rates_completion_function,
                                    'compute_and_export_session_extended_placefield_peak_information_completion_function': compute_and_export_session_extended_placefield_peak_information_completion_function,
                                    'backup_previous_session_files_completion_function': backup_previous_session_files_completion_function,
                                    'compute_and_export_session_trial_by_trial_performance_completion_function': compute_and_export_session_trial_by_trial_performance_completion_function,
                                    'save_custom_session_files_completion_function': save_custom_session_files_completion_function,
                                    'compute_and_export_cell_first_spikes_characteristics_completion_function': compute_and_export_cell_first_spikes_characteristics_completion_function,
                                    'figures_plot_cell_first_spikes_characteristics_completion_function': figures_plot_cell_first_spikes_characteristics_completion_function,
                                    'generalized_decode_epochs_dict_and_export_results_completion_function': generalized_decode_epochs_dict_and_export_results_completion_function,
                                    'export_decoded_variables_evaluation_completion_function': export_decoded_variables_evaluation_completion_function,
                                    'compute_and_export_kdiba_train_test_position_error_completion_function': compute_and_export_kdiba_train_test_position_error_completion_function,
                                    'figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function': figures_plot_generalized_decode_epochs_dict_and_export_results_completion_function,
                                    'figures_export_laps_correct_decoder_side_by_side_completion_function': figures_export_laps_correct_decoder_side_by_side_completion_function,
                                    'figures_export_continuous_4decoder_rasters_and_context_completion_function': figures_export_continuous_4decoder_rasters_and_context_completion_function,
                                    'figures_export_pbe_4decoder_pseudo2D_concat_completion_function': figures_export_pbe_4decoder_pseudo2D_concat_completion_function,
                                    'figures_export_2d_position_over_time_completion_function': figures_export_2d_position_over_time_completion_function,
                                    'globus_transfer_registered_outputs_completion_function': globus_transfer_registered_outputs_completion_function,  # opt-in via enable_post_complete_globus_transfer; keep last among export fns when used
                                    # 'generalized_export_figures_customizazble_completion_function': generalized_export_figures_customizazble_completion_function,
                                    'compute_and_export_bapun_train_test_decoder_error_distance_completion_function': compute_and_export_bapun_train_test_decoder_error_distance_completion_function,
                                    'figures_plot_bapun_train_test_decoder_error_distance_completion_function': figures_plot_bapun_train_test_decoder_error_distance_completion_function,
                                    'recompute_nwb_wmaze_pipeline_computations_completion_function': recompute_nwb_wmaze_pipeline_computations_completion_function,
                                    'figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function': figures_plot_nwb_wmaze_pbe_replay_decode_posteriors_completion_function,
                                    'compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function': compute_and_figures_nwb_wmaze_maze_context_probabilities_completion_function,
                                    'figures_export_nwb_wmaze_display_completion_function': figures_export_nwb_wmaze_display_completion_function,
                                    'compute_and_pickle_clusterless_decoder_completion_function': compute_and_pickle_clusterless_decoder_completion_function,
                                    'figures_plot_bapun_clusterless_train_test_decoder_error_distance_completion_function': figures_plot_bapun_clusterless_train_test_decoder_error_distance_completion_function,
                                    'compute_and_pickle_spyglass_clusterless_decoder_completion_function': compute_and_pickle_spyglass_clusterless_decoder_completion_function,
                                    'figures_plot_bapun_spyglass_clusterless_train_test_decoder_error_distance_completion_function': figures_plot_bapun_spyglass_clusterless_train_test_decoder_error_distance_completion_function,
                                    }
    else:
        # use the user one:
        custom_user_completion_functions_dict = override_custom_user_completion_functions_dict
    
    
    generated_header_code: str = curr_runtime_context_header_template.render(BATCH_DATE_TO_USE=BATCH_DATE_TO_USE, collected_outputs_path_str=str(collected_outputs_path.as_posix()))

    ## Build the template string:
    template_str: str = f"{generated_header_code}\n{_pre_user_completion_functions_header_template_str}"

    for a_name, a_fn in custom_user_completion_functions_dict.items():
        fcn_defn_str: str = inspect.getsource(a_fn)
        template_str = f"{template_str}\n{fcn_defn_str}\ncustom_user_completion_functions.append({a_name})\n# END `{a_name}` USER COMPLETION FUNCTION  _______________________________________________________________________________________ #\n\n"
        
    template_str += _post_user_completion_functions_footer_template_str 

    custom_user_completion_function_template_code = template_str

    # print(custom_user_completion_function_template_code)
    return custom_user_completion_function_template_code, custom_user_completion_functions_dict

