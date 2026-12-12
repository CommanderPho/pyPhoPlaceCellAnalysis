# ==================================================================================================================== #
# 2024-05-27 - WCorr Shuffle Stuff                                                                                     #
# ==================================================================================================================== #
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable, Union, Any
from typing_extensions import TypeAlias
import nptyping as ND
from nptyping import NDArray
from typing import NewType

import attrs
from attrs import asdict, define, field, Factory, astuple

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import time
import scipy.ndimage as ndimage

from attrs import define, field, asdict, evolve
import neuropy.utils.type_aliases as types
from neuropy.utils.misc import build_shuffled_ids, shuffle_ids # used in _SHELL_analyze_leave_one_out_decoding_results
from neuropy.utils.mixins.binning_helpers import find_minimum_time_bin_duration
from neuropy.core.epoch import find_data_indicies_from_epoch_times
from neuropy.utils.result_context import IdentifyingContext

from neuropy.utils.misc import build_shuffled_ids # used in _SHELL_analyze_leave_one_out_decoding_results

from pyphocorehelpers.mixins.member_enumerating import AllFunctionEnumeratingMixin
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.ComputationFunctionRegistryHolder import ComputationFunctionRegistryHolder

from pyphocorehelpers.programming_helpers import metadata_attributes
from pyphocorehelpers.function_helpers import function_attributes

from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DirectionalLapsResult, DirectionalPseudo2DDecodersResult
from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import BasePositionDecoder, DecodedFilterEpochsResult
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DecoderDecodedEpochsResult
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import compute_weighted_correlations
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import filter_and_update_epochs_and_spikes

from pyphoplacecellanalysis.General.Model.ComputationResults import ComputedResult
from neuropy.utils.mixins.AttrsClassHelpers import AttrsBasedClassHelperMixin, serialized_field, serialized_attribute_field, non_serialized_field, custom_define
from neuropy.utils.mixins.HDF5_representable import HDF_DeserializationMixin, post_deserialize, HDF_SerializationMixin, HDFMixin, HDF_Converter
from neuropy.utils.mixins.time_slicing import TimeColumnAliasesProtocol
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import get_proper_global_spikes_df

# ==================================================================================================================== #
# 2024-05-24 - Shuffling to show wcorr exceeds shuffles                                                                #
# ==================================================================================================================== #
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from typing import Dict, List, Tuple, Optional, Callable, Union, Any, NewType
import nptyping as ND
from nptyping import NDArray

import neuropy.utils.type_aliases as types
from neuropy.utils.misc import build_shuffled_ids, shuffle_ids # used in _SHELL_analyze_leave_one_out_decoding_results
from neuropy.utils.mixins.binning_helpers import find_minimum_time_bin_duration

from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrackTemplates


DecodedEpochsResultsDict = NewType('DecodedEpochsResultsDict', Dict[types.DecoderName, DecodedFilterEpochsResult]) # A Dict containing the decoded filter epochs result for each of the four 1D decoder names
ShuffleIdx = NewType('ShuffleIdx', int)

import re
from pyphocorehelpers.Filesystem.path_helpers import BaseMatchParser

DEFAULT_SHUFFLE_PICKLE_DATA_NAME: str = 'standalone_epoch_score_shuffle_data_only'
LEGACY_SHUFFLE_PICKLE_DATA_NAME: str = 'standalone_wcorr_ripple_shuffle_data_only'
DEFAULT_STANDALONE_MAT_DATA_NAME: str = 'standalone_all_shuffles_wcorr_array'
_STANDALONE_SHUFFLE_DATA_NAME_PATTERN = re.compile(r'(standalone_[A-Za-z0-9_,.\[\] \-]*_data_only)$')
_TBIN_TOKEN_PATTERN = re.compile(r'[-_]tbin[_-]([A-Za-z0-9_]+)')


@define(slots=False)
class ExportedEpochScoreShufflesPickleFilenameParser(BaseMatchParser):
    """ Parses basenames produced by `DecodedEpochScoreShuffle.save_data(...)`

    Accepts both historical `*_wcorr_ripple_shuffle_data_*` names and new `*_epoch_score_shuffle_data_*` names.
    Post-splits the greedy `data_name` group into `{custom_suffix}_{stem}` when a `standalone_*_data_only` stem is present.

    test_filenames = ["2024-06-04_0405AM_standalone_wcorr_ripple_shuffle_data_only_1206.pkl",
        "2024-06-03_1035PM_standalone_wcorr_ripple_shuffle_data_only_1202.pkl",
        "2024-05-30_0755PM_standalone_wcorr_ripple_shuffle_data_only_1200.pkl",
        "2024-06-28_0837PM_withNewComputedReplays-qclu_[1, 2]-frateThresh_5.0_standalone_wcorr_ripple_shuffle_data_only_29.pkl",
        "2026-10-29_1130AM_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-tbin_25ms_standalone_epoch_score_shuffle_data_only_700.pkl",
        ]

    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import ExportedWCorrShufflesPickleFilenameParser

    """
    def try_parse(self, filename: str) -> Optional[Dict]:
        # Define the regex pattern for matching the filename
        # pattern = r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})(?:_(?P<hour>[01][0-9])(?P<minute>[0-5][05])(?P<meridian>AM|PM))?_(?P<data_name>[A-Za-z_]+)_(?P<num_shuffles>\d+)" ## extended 2024-07-17 to permit more characters
        pattern = r"^(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})(?:_(?P<hour>[01]\d)(?P<minute>[0-5]\d)(?P<meridian>AM|PM))?_(?P<data_name>[A-Za-z0-9_,.\[\] \-]+)_(?P<num_shuffles>\d+)" ## extended 2024-07-17 to permit more characters and handle minutes that don't end in 0 or 5.
        
        match = re.match(pattern, filename)

        if match is None:
            return None  # pattern did not match
        
        parsed_output_dict = match.groupdict()

        # Construct the 'export_datetime' key based on the matched datetime components
        try:
            if ('hour' in parsed_output_dict) and (parsed_output_dict['hour'] is not None) and (len(parsed_output_dict['hour'])>0):
                export_datetime_str = f"{parsed_output_dict['year']}-{parsed_output_dict['month']}-{parsed_output_dict['day']}_{parsed_output_dict['hour']}{parsed_output_dict['minute']}{parsed_output_dict['meridian']}"
                export_datetime = datetime.strptime(export_datetime_str, "%Y-%m-%d_%I%M%p")
            else:
                export_datetime_str = f"{parsed_output_dict['year']}-{parsed_output_dict['month']}-{parsed_output_dict['day']}"
                export_datetime = datetime.strptime(export_datetime_str, "%Y-%m-%d")

            parsed_output_dict['export_datetime'] = export_datetime
            parsed_output_dict['data_name'] = parsed_output_dict['data_name']
            parsed_output_dict['num_shuffles'] = int(parsed_output_dict['num_shuffles'])

        except ValueError as e:
            print(f'ERR: Could not parse date-time string: "{export_datetime_str}"\n\tfilename: {filename}\n')
            return None  # datetime parsing failed

        # Optionally, remove individual components as they are already part of 'export_datetime'
        for key in ['year', 'month', 'day', 'hour', 'minute', 'meridian']:
            if key in parsed_output_dict:
                del parsed_output_dict[key]
        ## END for key in ['year', 'month', 'day', 'hour', 'minute', 'meridian']...

        # Split greedy `data_name` into (`standalone_*_data_only` stem, `_custom_suffix` or None).
        raw_data_name = parsed_output_dict.get('data_name')
        data_name_stem, custom_suffix = None, None
        if raw_data_name is not None:
            stem_match = _STANDALONE_SHUFFLE_DATA_NAME_PATTERN.search(raw_data_name)
            if stem_match is None:
                data_name_stem, custom_suffix = raw_data_name, None
            else:
                data_name_stem = stem_match.group(1)
                prefix: str = raw_data_name[:stem_match.start()].rstrip('_')
                if prefix:
                    custom_suffix = prefix if prefix.startswith('_') else f'_{prefix}'
        parsed_output_dict['data_name'] = data_name_stem
        parsed_output_dict['custom_suffix'] = custom_suffix

        # Extract ripple decoding time_bin_size from a `-tbin_25ms` token in `custom_suffix`.
        decoding_time_bin_size = None
        if custom_suffix:
            tbin_match = _TBIN_TOKEN_PATTERN.search(custom_suffix)
            if tbin_match is not None:
                from pyphoplacecellanalysis.General.Pipeline.NeuropyPipeline import parse_decoding_time_bin_size_str
                decoding_time_bin_size = parse_decoding_time_bin_size_str(f"tbin_{tbin_match.group(1)}")
        parsed_output_dict['decoding_time_bin_size'] = decoding_time_bin_size

        return parsed_output_dict


ExportedWCorrShufflesPickleFilenameParser = ExportedEpochScoreShufflesPickleFilenameParser


# from datetime import datetime
# from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import ExportedWCorrShufflesPickleFilenameParser

# def test_ExportedWCorrShufflesPickleFilenameParser():
#     # Instantiate the parser
#     parser = ExportedWCorrShufflesPickleFilenameParser()

#     # Define a list of tuples containing test filenames and their expected parsed results
#     test_cases = [
#         # Filename with date, time, and num_shuffles
#         ("2024-06-04_0405AM_standalone_wcorr_ripple_shuffle_data_only_1206.pkl",
#          datetime(2024, 6, 4, 4, 5), "standalone_wcorr_ripple_shuffle_data_only", 1206),
        
#         # Filename with date and num_shuffles but no time
#         ("2024-06-03_1035PM_standalone_wcorr_ripple_shuffle_data_only_1202.pkl",
#          datetime(2024, 6, 3, 22, 35), "standalone_wcorr_ripple_shuffle_data_only", 1202),
        
#         # Filename with date and time but no num_shuffles
#         ("2024-05-30_0755PM_standalone_wcorr_ripple_shuffle_data_only_1200.pkl",
#          datetime(2024, 5, 30, 19, 55), "standalone_wcorr_ripple_shuffle_data_only", 1200),
        
#         # Filename with only the date
#         ("2024-05-30_standalone_wcorr_ripple_shuffle_data_only_1000.pkl",
#          datetime(2024, 5, 30), "standalone_wcorr_ripple_shuffle_data_only", 1000),
#     ]



#     # Iterate over test cases and perform assertions
#     for filename, expected_date, expected_data_name, expected_num_shuffles in test_cases:
#         parsed_result = parser.try_parse(filename)
#         assert parsed_result is not None, f"Failed to parse filename: {filename}"
#         assert parsed_result['export_datetime'] == expected_date, f"Mismatched date for filename: {filename}"
#         assert parsed_result['data_name'] == expected_data_name, f"Mismatched data name for filename: {filename}"
#         assert parsed_result['num_shuffles'] == expected_num_shuffles, f"Mismatched num_shuffles for filename: {filename}"
    
#     print("All test cases passed for 'ExportedWCorrShufflesPickleFilenameParser'.")

# # Run the test function
# test_ExportedWCorrShufflesPickleFilenameParser()
    
    


DEFAULT_SHUFFLE_DECODER_NAMES: List[str] = ['long_LR', 'long_RL', 'short_LR', 'short_RL']
SCORE_EXTREME_MODE: Dict[str, str] = {
    'wcorr': 'abs_greater',
    'spearman': 'abs_greater',
    'pearsonr': 'abs_greater',
    'radon_score': 'greater',
    'radon_velocity': 'abs_greater',
    'coverage': 'greater',
    'mseq_len': 'greater',
    'mseq_len_ignoring_intrusions': 'greater',
    'mseq_len_ignoring_intrusions_and_repeats': 'greater',
    'mseq_len_ratio_ignoring_intrusions_and_repeats': 'greater',
    'mseq_tcov': 'greater',
    'mseq_dtrav': 'greater',
    'forwardicity': 'abs_greater',
    'ratio_major_aligned_bins': 'greater',
    'ratio_decoder_aligned_bins': 'greater',
    'avg_jump_cm': 'less',
    'travel': 'less',
    ## SpatialSubsequenceExtraction.SHUFFLE_V2_METRIC_NAMES (primary three used for significance; rest diagnostic):
    'ss2_mseq_len': 'greater',
    'ss2_mseq_tcov': 'greater',
    'ss2_mseq_dtrav': 'greater',
    'ss2_sum_seq_len': 'greater',
    'ss2_sum_seq_tcov': 'greater',
    'ss2_sum_seq_dtrav': 'greater',
    'ss2_n_runs': 'greater',
    'ss2_member_frac': 'greater',
    'ss2_max_span_cm': 'greater',
    'ss2_max_abs_displacement_cm': 'greater',
    'ss2_max_coverage': 'greater',
    'ss2_max_abs_linear_fit_r': 'abs_greater',
}

## Shuffle-path radon defaults: single-threaded (avoids joblib freezes on GL) and fewer random test lines than pipeline (8192).
SHUFFLE_RADON_NLINES: int = 1024
SHUFFLE_RADON_N_JOBS: int = 1
SHUFFLE_RADON_MARGIN: float = 8.0


@define(slots=False, repr=False, eq=False)
class DecodedEpochScoreShuffle(ComputedResult):
    """Performs cell-identity shuffles and scores decoded ripple epochs (wcorr, spearman, pearsonr, heuristics, optional radon).

    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import DecodedEpochScoreShuffle, WCorrShuffle

    wcorr_tool: DecodedEpochScoreShuffle = DecodedEpochScoreShuffle.init_from_templates(curr_active_pipeline=curr_active_pipeline, track_templates=track_templates,
        directional_decoders_epochs_decode_result=directional_decoders_epochs_decode_result,
        global_epoch_name=global_epoch_name)

    Which epochs does it test? Just replay? where did it get these from?

    """
    _VersionedResultMixin_version: str = "2026.11.11_0" # to be updated in your IMPLEMENTOR to indicate its version

    curr_active_pipeline = non_serialized_field(default=None, repr=False) # required to continue computations
    track_templates = non_serialized_field(default=None, repr=False) # required to continue computations

    filtered_epochs_df: pd.DataFrame = serialized_field(default=Factory(pd.DataFrame), repr=False)
    active_spikes_df: pd.DataFrame = serialized_field(default=Factory(pd.DataFrame), repr=False)

    real_decoder_ripple_weighted_corr_arr: NDArray = serialized_field(default=None, repr=False, metadata={'shape': ('n_epochs', 'n_decoders')})
    real_decoder_ripple_filter_epochs_decoder_result_dict: Optional[DecodedEpochsResultsDict] = serialized_field(default=None, repr=False, metadata={'description': 'real (non-shuffled) ripple decode results for the same filtered epochs used by the shuffles; always retained (not gated by enable_saving_entire_decoded_shuffle_result).'})
    real_score_arrays: Dict[str, NDArray] = serialized_field(default=Factory(dict), repr=False, metadata={'description': 'metric -> (n_epochs, n_decoders) real scores. Always includes wcorr when present.'})

    all_templates_decode_kwargs: Dict = non_serialized_field(default=Factory(dict), repr=False)

    output_extracted_result_wcorrs_list: List = serialized_field(default=Factory(list), repr=False)
    output_extracted_score_arrays_list: List[Dict[str, NDArray]] = serialized_field(default=Factory(list), repr=False, metadata={'description': 'per-shuffle dict of metric -> (n_epochs, 4) arrays'})
    output_all_shuffles_decoded_results_list: List[DecodedEpochsResultsDict] = serialized_field(default=Factory(list), repr=False, metadata={'description': 'optionally (depending on `enable_saving_entire_decoded_shuffle_result`) produced decoding results that can allow reuse across multiple computation types (other than wcorr). Takes MUCH more memeory.'}) ## Opt
    
    enable_saving_entire_decoded_shuffle_result: bool = serialized_attribute_field(default=False, is_computable=False, repr=True)
    enable_heuristic_shuffle_scoring: bool = serialized_attribute_field(default=True, is_computable=False, repr=True)
    enable_spatial_v2_shuffle_scoring: bool = serialized_attribute_field(default=True, is_computable=False, repr=True) # SpatialSubsequenceExtraction algorithm='v2' `ss2_*` metrics, alongside the heuristic ones
    enable_radon_shuffle_scoring: bool = serialized_attribute_field(default=True, is_computable=False, repr=True)
    enable_shuffle_component_timing: bool = serialized_attribute_field(default=True, is_computable=False, repr=True)
    last_shuffle_component_timings: Optional[Dict[str, Any]] = non_serialized_field(default=None, repr=False)

    result_version: str = serialized_attribute_field(default='2026.11.11_0', is_computable=False, repr=False) # this field specfies the version of the result. 

    @property
    def n_epochs(self):
        """The number of epochs property."""
        return len(self.filtered_epochs_df)


    @property
    def n_completed_shuffles(self):
        """The n_completed_shuffles property."""
        if (self.output_extracted_score_arrays_list is not None) and (len(self.output_extracted_score_arrays_list) > 0):
            return len(self.output_extracted_score_arrays_list)
        return len(self.output_extracted_result_wcorrs_list)

    @property
    def all_shuffles_wcorr_array(self) -> NDArray:
        """The wcorrs for each shuffle. .shape: (n_shuffles, n_epochs, 4) """
        stacked = self._stack_shuffle_metric('wcorr')
        if stacked is not None:
            return stacked
        _out_wcorr = []
        total_n_shuffles: int = len(self.output_extracted_result_wcorrs_list)
        assert total_n_shuffles > 0

        ## USES: self.output_extracted_result_wcorrs_list, self.real_decoder_ripple_weighted_corr_arr
        for a_decoder_ripple_weighted_corr_df_dict in self.output_extracted_result_wcorrs_list:
            decoder_ripple_weighted_corr_dict = {k:v['wcorr'].to_numpy() for k, v in a_decoder_ripple_weighted_corr_df_dict.items()}
            a_decoder_ripple_weighted_corr_df = pd.DataFrame(decoder_ripple_weighted_corr_dict) ## (n_epochs, 4)
            a_shuffle_wcorr_arr = a_decoder_ripple_weighted_corr_df.to_numpy()            
            _out_wcorr.append(a_shuffle_wcorr_arr)
        ## END for a_decoder_ripple_weighted_corr_df_dict in self.output_extracted_result_wcorrs_list....

        return np.stack(_out_wcorr) # .shape ## (n_shuffles, n_epochs, 4)


    @classmethod
    def build_real_result(cls, track_templates: TrackTemplates, directional_merged_decoders_result: DirectionalPseudo2DDecodersResult, active_spikes_df: pd.DataFrame, all_templates_decode_kwargs) -> Tuple[Tuple[DirectionalPseudo2DDecodersResult, Tuple[DecodedEpochsResultsDict, DecodedEpochsResultsDict]], NDArray]:
        real_directional_merged_decoders_result: DirectionalPseudo2DDecodersResult = deepcopy(directional_merged_decoders_result)
        # real_output_alt_directional_merged_decoders_result, (real_decoder_laps_filter_epochs_decoder_result_dict, real_decoder_ripple_filter_epochs_decoder_result_dict) = _try_all_templates_decode(spikes_df=deepcopy(curr_active_pipeline.sess.spikes_df), a_directional_merged_decoders_result=real_directional_merged_decoders_result, shuffled_decoders_dict=real_directional_merged_decoders_result.all_directional_decoder_dict, **a_sweep_dict)
        real_output_alt_directional_merged_decoders_result, (real_decoder_laps_filter_epochs_decoder_result_dict, real_decoder_ripple_filter_epochs_decoder_result_dict) = cls._try_all_templates_decode(spikes_df=active_spikes_df, a_directional_merged_decoders_result=real_directional_merged_decoders_result, shuffled_decoders_dict=track_templates.get_decoders_dict(), 
                                                                                                                                                                                                    skip_merged_decoding=True, **all_templates_decode_kwargs)
        real_decoder_ripple_weighted_corr_df_dict = compute_weighted_correlations(decoder_decoded_epochs_result_dict=deepcopy(real_decoder_ripple_filter_epochs_decoder_result_dict))
        real_decoder_ripple_weighted_corr_dict = {k:v['wcorr'].to_numpy() for k, v in real_decoder_ripple_weighted_corr_df_dict.items()}
        real_decoder_ripple_weighted_corr_df: pd.DataFrame = pd.DataFrame(real_decoder_ripple_weighted_corr_dict) ## (n_epochs, 4)
        real_decoder_ripple_weighted_corr_arr: NDArray = real_decoder_ripple_weighted_corr_df.to_numpy()
        print(f'real_decoder_ripple_weighted_corr_arr: {np.shape(real_decoder_ripple_weighted_corr_arr)}')
        # return real_directional_merged_decoders_result, real_decoder_ripple_weighted_corr_arr
        return (real_directional_merged_decoders_result, real_decoder_ripple_filter_epochs_decoder_result_dict), real_decoder_ripple_weighted_corr_arr
    

    @classmethod
    def init_from_templates(cls, curr_active_pipeline, enable_saving_entire_decoded_shuffle_result: bool=False, track_templates=None, directional_decoders_epochs_decode_result=None, global_epoch_name=None, debug_print=False) -> "WCorrShuffle":
        """
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import WCorrShuffle

        wcorr_tool: WCorrShuffle = WCorrShuffle.init_from_templates(curr_active_pipeline=curr_active_pipeline, track_templates=track_templates, directional_decoders_epochs_decode_result=directional_decoders_epochs_decode_result, global_epoch_name=global_epoch_name)

        """
        # ==================================================================================================================== #
        # BEGIN FUNCTION BODY                                                                                                  #
        # ==================================================================================================================== #
        ## INPUTS: track_templates, directional_decoders_epochs_decode_result, 

        # BEGIN BLOCK 2 - modernizing from `_perform_compute_custom_epoch_decoding`  ________________________________________________________________________________________________________ #

        ## Copy the default result:
        directional_merged_decoders_result: DirectionalPseudo2DDecodersResult = curr_active_pipeline.global_computation_results.computed_data['DirectionalMergedDecoders']
        alt_directional_merged_decoders_result: DirectionalPseudo2DDecodersResult = deepcopy(directional_merged_decoders_result)

        long_epoch_name, short_epoch_name, global_epoch_name = curr_active_pipeline.find_LongShortGlobal_epoch_names()
        if directional_decoders_epochs_decode_result is None:
            directional_decoders_epochs_decode_result: DecoderDecodedEpochsResult = curr_active_pipeline.global_computation_results.computed_data['DirectionalDecodersEpochsEvaluations']
        
        if track_templates is None:
            directional_laps_results: DirectionalLapsResult = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps'] # used to get track_templates            
            rank_order_results = curr_active_pipeline.global_computation_results.computed_data.get('RankOrder', None)
            if rank_order_results is not None:
                minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
                included_qclu_values: List[int] = rank_order_results.included_qclu_values
            else:        
                ## get from parameters:
                minimum_inclusion_fr_Hz: float = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
                included_qclu_values: List[int] = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values
            
            track_templates: TrackTemplates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values)

        directional_decoders_epochs_decode_result.add_all_extra_epoch_columns(curr_active_pipeline, track_templates=track_templates, required_min_percentage_of_active_cells=0.33333333, debug_print=False)

        ## INPUTS: curr_active_pipeline, global_epoch_name, track_templates

        # 2024-03-04 - Filter out the epochs based on the criteria:
        filtered_epochs_df, filtered_spikes_df = filter_and_update_epochs_and_spikes(curr_active_pipeline, global_epoch_name, track_templates, epoch_id_key_name='ripple_epoch_id', no_interval_fill_value=-1)

        # print(f'real_decoder_ripple_weighted_corr_arr: {np.shape(real_decoder_ripple_weighted_corr_arr)}')

        ## Adds 'is_most_likely_direction_LR', 'P_LR' to the `filtered_epochs_df` so we can determine which direction is most likely. This uses `directional_decoders_epochs_decode_result`
        ## INPUTS: directional_decoders_epochs_decode_result


        ##Gotta get those ['P_LR', 'P_RL'] columns to determine best directions
        extracted_merged_scores_df: pd.DataFrame = directional_decoders_epochs_decode_result.build_complete_all_scores_merged_df()
        
        extracted_merged_scores_df = extracted_merged_scores_df.loc[:, ~extracted_merged_scores_df.columns.duplicated()] # drops the duplicate columns, keeping only the first instance
        extracted_merged_scores_df['is_most_likely_direction_LR'] = (extracted_merged_scores_df['P_LR'] > 0.5) # ValueError: Cannot set a DataFrame with multiple columns to the single column is_most_likely_direction_LR. Have duplicate columns for 'P_LR' unfortunately.

        ## Find the correct indicies corresponding to the filtered events
        filtered_start_times = deepcopy(filtered_epochs_df['start'].to_numpy())
        filtered_epoch_indicies = find_data_indicies_from_epoch_times(extracted_merged_scores_df, np.squeeze(filtered_start_times), t_column_names=['ripple_start_t',], atol=0.01, not_found_action='skip_index', debug_print=False)
        # Constrain the `extracted_merged_scores_df` to match the `filtered_epochs_df`
        extracted_merged_scores_df['is_included_in_filtered'] = False
        extracted_merged_scores_df['is_included_in_filtered'].iloc[filtered_epoch_indicies] = True
        filtered_extracted_merged_scores_df = extracted_merged_scores_df[extracted_merged_scores_df['is_included_in_filtered']]

        included_cols = ['P_LR', 'is_most_likely_direction_LR']
        assert len(filtered_epochs_df) == len(filtered_extracted_merged_scores_df), f"better match in length before we add properties"
        for a_col in included_cols:
            filtered_epochs_df[a_col] = filtered_extracted_merged_scores_df[a_col].to_numpy()

        _out_best_dir_indicies = []
        # LR
        _LR_indicies = [0, 2]
        _RL_indicies = [1, 3]

        for an_is_most_likely_direction_LR in filtered_epochs_df['is_most_likely_direction_LR']:
            if an_is_most_likely_direction_LR:
                _out_best_dir_indicies.append(_LR_indicies)
            else:
                _out_best_dir_indicies.append(_RL_indicies)

        _out_best_dir_indicies = np.vstack(_out_best_dir_indicies)
        # _out_best_dir_indicies

        filtered_epochs_df['long_best_dir_decoder_IDX'] = _out_best_dir_indicies[:,0]
        filtered_epochs_df['short_best_dir_decoder_IDX'] = _out_best_dir_indicies[:,1]

        ## OUTPUTS: filtered_epochs_df['long_best_dir_decoder_IDX'], filtered_epochs_df['short_best_dir_decoder_IDX']

        ## Filter the epochs by minimum duration:
        replay_epochs_df: pd.DataFrame = deepcopy(filtered_epochs_df)
        desired_ripple_decoding_time_bin_size: float = alt_directional_merged_decoders_result.ripple_decoding_time_bin_size
        minimum_event_duration: float = 2.0 * float(alt_directional_merged_decoders_result.ripple_decoding_time_bin_size)
        ## Drop those less than the time bin duration
        if debug_print:
            print(f'DropShorterMode:')
        pre_drop_n_epochs = len(replay_epochs_df)
        if minimum_event_duration is not None:                
            replay_epochs_df = replay_epochs_df[replay_epochs_df['duration'] >= minimum_event_duration]
            post_drop_n_epochs = len(replay_epochs_df)
            n_dropped_epochs = post_drop_n_epochs - pre_drop_n_epochs
            if debug_print:
                print(f'\tminimum_event_duration present (minimum_event_duration={minimum_event_duration}).\n\tdropping {n_dropped_epochs} that are shorter than our minimum_event_duration of {minimum_event_duration}.', end='\t')
        else:
            replay_epochs_df = replay_epochs_df[replay_epochs_df['duration'] > desired_ripple_decoding_time_bin_size]
            post_drop_n_epochs = len(replay_epochs_df)
            n_dropped_epochs = post_drop_n_epochs - pre_drop_n_epochs
            if debug_print:
                print(f'\tdropping {n_dropped_epochs} that are shorter than our ripple decoding time bin size of {desired_ripple_decoding_time_bin_size}', end='\t') 


        # all_templates_decode_kwargs = dict(desired_shared_decoding_time_bin_size=alt_directional_merged_decoders_result.ripple_decoding_time_bin_size, use_single_time_bin_per_epoch=False, minimum_event_duration=alt_directional_merged_decoders_result.ripple_decoding_time_bin_size)
        all_templates_decode_kwargs = dict(desired_ripple_decoding_time_bin_size=desired_ripple_decoding_time_bin_size,
                            override_replay_epochs_df=replay_epochs_df, ## Use the filtered epochs
                            use_single_time_bin_per_epoch=False, minimum_event_duration=minimum_event_duration)
        

        # ==================================================================================================================== #
        # REAL                                                                                                                 #
        # ==================================================================================================================== #
        active_spikes_df = deepcopy(curr_active_pipeline.sess.spikes_df)
        (real_directional_merged_decoders_result, real_decoder_ripple_filter_epochs_decoder_result_dict), real_decoder_ripple_weighted_corr_arr = cls.build_real_result(track_templates=track_templates, directional_merged_decoders_result=alt_directional_merged_decoders_result, active_spikes_df=active_spikes_df, all_templates_decode_kwargs=all_templates_decode_kwargs)

        # laps_pre_computed_filter_epochs_dict, ripple_pre_computed_filter_epochs_dict = cls._pre_build_all_templates_decoding_epochs(spikes_df=deepcopy(curr_active_pipeline.sess.spikes_df),
        #                                                                                                                             a_directional_merged_decoders_result=alt_directional_merged_decoders_result,
        #                                                                                                                             shuffled_decoders_dict=deepcopy(track_templates.get_decoders_dict()),
        #                                                                                                                             **all_templates_decode_kwargs)

        _obj = cls(curr_active_pipeline=curr_active_pipeline, track_templates=track_templates,
            filtered_epochs_df=replay_epochs_df, active_spikes_df=active_spikes_df,
            # alt_directional_merged_decoders_result=alt_directional_merged_decoders_result, real_directional_merged_decoders_result=real_directional_merged_decoders_result,
            real_decoder_ripple_weighted_corr_arr=real_decoder_ripple_weighted_corr_arr,
            real_decoder_ripple_filter_epochs_decoder_result_dict=real_decoder_ripple_filter_epochs_decoder_result_dict,
            all_templates_decode_kwargs=all_templates_decode_kwargs, enable_saving_entire_decoded_shuffle_result=enable_saving_entire_decoded_shuffle_result) # output_extracted_result_wcorrs_list=[],
        _obj._ensure_real_score_arrays(decoder_names=deepcopy(track_templates.get_decoder_names()))
        return _obj


    @classmethod
    def _coerce_decoded_epochs_result_dict(cls, decoder_result_dict: Optional[DecodedEpochsResultsDict]) -> Optional[DecodedEpochsResultsDict]:
        """Rebuild `DecodedFilterEpochsResult` values flattened to dicts by recursive `asdict` leftovers. Leave `None` and already-typed results alone."""
        if decoder_result_dict is None:
            return None
        allowed_names = {a_field.name for a_field in attrs.fields(DecodedFilterEpochsResult)}
        coerced_dict: DecodedEpochsResultsDict = {}
        for a_name, a_result in decoder_result_dict.items():
            if a_result is None:
                coerced_dict[a_name] = None
                continue
            if not isinstance(a_result, dict):
                coerced_dict[a_name] = a_result
                continue
            if 'num_filter_epochs' not in a_result:
                coerced_dict[a_name] = a_result
                continue
            field_kwargs = {k: v for k, v in a_result.items() if k in allowed_names}
            try:
                coerced_dict[a_name] = DecodedFilterEpochsResult(**field_kwargs)
            except Exception:
                coerced_dict[a_name] = a_result
        ## END for a_name, a_result in decoder_result_dict.items()....

        return coerced_dict


    @classmethod
    def modernize_from_instance(cls, obj: Optional["DecodedEpochScoreShuffle"]) -> Optional["DecodedEpochScoreShuffle"]:
        """Rebind onto the current class without recursively converting nested attrs objects to dicts."""
        from neuropy.utils.mixins.indexing_helpers import get_dict_subset
        if obj is None:
            return None
        field_dict = obj if isinstance(obj, dict) else asdict(obj, recurse=False)
        rebuilt = cls(**get_dict_subset(field_dict, subset_excludelist=['_VersionedResultMixin_version']))
        rebuilt.real_decoder_ripple_filter_epochs_decoder_result_dict = cls._coerce_decoded_epochs_result_dict(rebuilt.real_decoder_ripple_filter_epochs_decoder_result_dict)
        return rebuilt


    @classmethod
    def compute_z_transformed_scores(cls, data: NDArray) -> NDArray:
        mean = np.mean(data)
        std_dev = np.std(data)
        z_scores = [(x - mean) / std_dev for x in data]
        return z_scores

    @classmethod
    def compute_z_score(cls, data: NDArray, real_v: float) -> float:
        mean = np.mean(data)
        std_dev = np.std(data)
        z_scores = (real_v - mean) / std_dev
        return z_scores


    @classmethod
    def _wcorr_df_dict_to_array(cls, decoder_ripple_weighted_corr_df_dict: Dict, decoder_names: Optional[List[str]]=None) -> NDArray:
        """Convert per-decoder wcorr DataFrames to (n_epochs, n_decoders)."""
        if decoder_names is None:
            decoder_names = list(decoder_ripple_weighted_corr_df_dict.keys())
        decoder_ripple_weighted_corr_dict = {k: decoder_ripple_weighted_corr_df_dict[k]['wcorr'].to_numpy() for k in decoder_names}
        a_decoder_ripple_weighted_corr_df = pd.DataFrame(decoder_ripple_weighted_corr_dict)
        return a_decoder_ripple_weighted_corr_df.to_numpy()


    @classmethod
    def _array_to_wcorr_df_dict(cls, wcorr_arr: NDArray, decoder_names: Optional[List[str]]=None) -> Dict[str, pd.DataFrame]:
        """Inverse of `_wcorr_df_dict_to_array` for old consumers that iterate DF dicts."""
        if decoder_names is None:
            decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
        return {a_name: pd.DataFrame({'wcorr': wcorr_arr[:, decoder_idx]}) for decoder_idx, a_name in enumerate(decoder_names)}


    @classmethod
    def post_compute_metric(cls, real_arr: NDArray, shuffle_stack: NDArray, extreme_mode: str = 'greater') -> Tuple[NDArray, NDArray, NDArray]:
        """Generic p / z / n_more_extreme for one metric.

        Args:
            real_arr: (n_epochs, n_decoders)
            shuffle_stack: (n_shuffles, n_epochs, n_decoders)
            extreme_mode: 'abs_greater' | 'greater' | 'less'

        Returns:
            p, z, n_more_extreme each (n_epochs, n_decoders)
        """
        if extreme_mode == 'abs_greater':
            is_more_extreme = np.abs(shuffle_stack) > np.abs(real_arr)
        elif extreme_mode == 'less':
            is_more_extreme = shuffle_stack < real_arr
        else:
            is_more_extreme = shuffle_stack > real_arr
        n_more_extreme = np.sum(is_more_extreme, axis=0)
        valid_shuffle_indicies = np.logical_not(np.isnan(shuffle_stack))
        n_valid_shuffles = np.sum(valid_shuffle_indicies, axis=0)
        p = n_more_extreme.astype('float') / np.maximum(n_valid_shuffles.astype('float'), 1.0)
        n_epochs, n_decoders = np.shape(real_arr)
        z = np.full((n_epochs, n_decoders), np.nan, dtype=float)
        for epoch_idx in np.arange(n_epochs):
            for decoder_idx in np.arange(n_decoders):
                a_single_decoder_epoch_all_shuffles = np.squeeze(shuffle_stack[:, epoch_idx, decoder_idx])
                z[epoch_idx, decoder_idx] = cls.compute_z_score(a_single_decoder_epoch_all_shuffles, real_arr[epoch_idx, decoder_idx])
            ## END for decoder_idx in np.arange(n_decoders)....

        ## END for epoch_idx in np.arange(n_epochs)....

        return p, z, n_more_extreme


    def post_compute_all_metrics(self, decoder_names: Optional[List[types.DecoderName]]=None) -> Dict[str, Tuple[NDArray, NDArray, NDArray]]:
        """p / z / n_more_extreme for every stored metric.

        Returns:
            metric_name -> (p, z, n_more_extreme), each (n_epochs, n_decoders).
        """
        if decoder_names is None:
            if self.track_templates is not None:
                decoder_names = deepcopy(self.track_templates.get_decoder_names())
            else:
                decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
        metric_names: List[str] = []
        if self.real_score_arrays:
            metric_names = list(self.real_score_arrays.keys())
        if (self.output_extracted_score_arrays_list is not None) and (len(self.output_extracted_score_arrays_list) > 0):
            for a_name in self.output_extracted_score_arrays_list[0].keys():
                if a_name not in metric_names:
                    metric_names.append(a_name)
            ## END for a_name in self.output_extracted_score_arrays_list[0].keys()....

        if (len(metric_names) == 0) and (self.real_decoder_ripple_weighted_corr_arr is not None):
            metric_names = ['wcorr']

        out_stats: Dict[str, Tuple[NDArray, NDArray, NDArray]] = {}
        for metric_name in metric_names:
            shuffle_stack = self._stack_shuffle_metric(metric_name)
            if shuffle_stack is None:
                continue
            if (self.real_score_arrays is not None) and (metric_name in self.real_score_arrays) and (self.real_score_arrays[metric_name] is not None):
                real_arr = np.asarray(self.real_score_arrays[metric_name])
            elif metric_name == 'wcorr':
                real_arr = np.asarray(self.real_decoder_ripple_weighted_corr_arr)
            else:
                continue
            extreme_mode: str = SCORE_EXTREME_MODE.get(metric_name, 'greater')
            out_stats[metric_name] = self.post_compute_metric(real_arr, shuffle_stack, extreme_mode=extreme_mode)
        ## END for metric_name in metric_names....

        return out_stats


    @classmethod
    def compute_shuffle_radon_score_arrays(cls, decoder_ripple_filter_epochs_decoder_result_dict: DecodedEpochsResultsDict, track_templates: TrackTemplates, decoder_names: Optional[List[str]]=None, nlines: Optional[int]=None, margin: Optional[float]=None, n_jobs: Optional[int]=None) -> Dict[str, NDArray]:
        """Extract radon `score` (and `velocity`) as (n_epochs, n_decoders) arrays. Neighbors extras are discarded.

        Defaults to single-threaded (`SHUFFLE_RADON_N_JOBS=1`) and fewer test lines (`SHUFFLE_RADON_NLINES=1024`) than pipeline radon.
        """
        if decoder_names is None:
            decoder_names = list(decoder_ripple_filter_epochs_decoder_result_dict.keys())
        if nlines is None:
            nlines = int(SHUFFLE_RADON_NLINES)
        if margin is None:
            margin = float(SHUFFLE_RADON_MARGIN)
        if n_jobs is None:
            n_jobs = int(SHUFFLE_RADON_N_JOBS)
        first_result = decoder_ripple_filter_epochs_decoder_result_dict[decoder_names[0]]
        n_epochs: int = int(first_result.num_filter_epochs)
        n_decoders: int = len(decoder_names)
        radon_score_arr = np.full((n_epochs, n_decoders), np.nan, dtype=float)
        radon_velocity_arr = np.full((n_epochs, n_decoders), np.nan, dtype=float)
        for decoder_idx, a_name in enumerate(decoder_names):
            a_result = decoder_ripple_filter_epochs_decoder_result_dict[a_name]
            if a_result is None:
                continue
            a_decoder = track_templates.get_decoders_dict()[a_name]
            if getattr(a_decoder.pf, 'bin_info', None) is not None:
                pos_bin_size = float(a_decoder.pf.bin_info['xstep'])
            else:
                pos_bin_size = float(np.diff(a_decoder.pf.xbin_centers).mean())
            try:
                epochs_linear_fit_df, _extra_outputs = a_result.compute_radon_transforms(pos_bin_size=pos_bin_size, xbin_centers=a_decoder.xbin_centers, nlines=nlines, margin=margin, n_jobs=n_jobs, enable_return_neighbors_arr=False, debug_print=False)
                radon_score_arr[:, decoder_idx] = np.asarray(epochs_linear_fit_df['score'].to_numpy(), dtype=float)
                radon_velocity_arr[:, decoder_idx] = np.asarray(epochs_linear_fit_df['velocity'].to_numpy(), dtype=float)
            except Exception as e:
                print(f'WARN: compute_shuffle_radon_score_arrays failed for decoder {a_name}: {e}')
        ## END for decoder_idx, a_name in enumerate(decoder_names)....

        return {'radon_score': radon_score_arr, 'radon_velocity': radon_velocity_arr}


    @classmethod
    def _decoder_dict_to_aclu_peak_map_dict(cls, decoders_dict: Dict[str, BasePositionDecoder], peak_mode: str = 'CoM') -> Dict[str, Dict]:
        """Build `{decoder_name: {aclu: pf_peak_x}}` from a decoder dict (real or shuffled)."""
        assert peak_mode in ['peaks', 'CoM']
        out_peak_map_dict: Dict[str, Dict] = {}
        for a_name, a_decoder in decoders_dict.items():
            if a_decoder is None:
                out_peak_map_dict[a_name] = {}
                continue
            if peak_mode == 'peaks':
                peak_values = a_decoder.peak_locations
            else:
                peak_values = a_decoder.peak_tuning_curve_center_of_masses
            out_peak_map_dict[a_name] = deepcopy(dict(zip(a_decoder.neuron_IDs, peak_values)))
        ## END for a_name, a_decoder in decoders_dict.items()....

        return out_peak_map_dict


    @classmethod
    def _rank_order_corr_arrays_from_prepared_spikes_df(cls, prepared_spikes_df: pd.DataFrame, active_epochs_df: pd.DataFrame, decoder_names: Optional[List[str]] = None) -> Dict[str, NDArray]:
        """Diba / RankOrder correlations from prepared spikes → `{'spearman': ..., 'pearsonr': ...}` each `(n_epochs, n_decoders)`.

        1. Sort chronologically and keep **first spike per cell** per epoch (`select_chosen_spikes`, `rank_alignment='first'`).
        2. Dense-rank `t_rel_seconds`, then Spearman/Pearson vs `{decoder}_pf_peak_x` via `RankOrderAnalyses._subfn_calculate_correlations`.

        Export key `pearsonr` maps RankOrder column `{decoder}_pearson` (not Simple-PF raw-time scipy PearsonR).
        Pipeline Simple PF `filter_epochs['pearsonr']` can still differ from these shuffle `pearsonr` / `pearsonr_z` values.
        """
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.RankOrderComputations import RankOrderAnalyses

        if decoder_names is None:
            decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
        if not isinstance(active_epochs_df, pd.DataFrame):
            active_epochs_df = active_epochs_df.to_dataframe()

        n_epochs: int = len(active_epochs_df)
        n_decoders: int = len(decoder_names)
        spearman_arr = np.full((n_epochs, n_decoders), np.nan, dtype=float)
        pearsonr_arr = np.full((n_epochs, n_decoders), np.nan, dtype=float)
        empty_out: Dict[str, NDArray] = {'spearman': spearman_arr, 'pearsonr': pearsonr_arr}
        if (prepared_spikes_df is None) or (len(prepared_spikes_df) == 0):
            return empty_out

        ## Ensure chronological order so groupby.first() is the earliest spike per (epoch, aclu):
        prepared_spikes_df = deepcopy(prepared_spikes_df).sort_values(['Probe_Epoch_id', 't_rel_seconds', 'aclu'])
        _selected_spikes, first_spike_per_cell_df = RankOrderAnalyses.select_chosen_spikes(active_spikes_df=prepared_spikes_df, rank_alignment='first', time_variable_name_override='t_rel_seconds')
        if (first_spike_per_cell_df is None) or (len(first_spike_per_cell_df) == 0):
            return empty_out

        ## RankOrder method name 'pearson' → export key 'pearsonr'; column suffix stays '_pearson'.
        method_to_export_key: Dict[str, str] = {'spearman': 'spearman', 'pearson': 'pearsonr'}
        export_arrays: Dict[str, NDArray] = {'spearman': spearman_arr, 'pearsonr': pearsonr_arr}
        epoch_labels = pd.to_numeric(active_epochs_df['label']).astype(int).to_numpy()
        for corr_method, export_key in method_to_export_key.items():
            corr_df: pd.DataFrame = first_spike_per_cell_df.groupby('Probe_Epoch_id').apply(lambda group: RankOrderAnalyses._subfn_calculate_correlations(group, method=corr_method, decoder_names=decoder_names)).reset_index()
            if 'Probe_Epoch_id' not in corr_df.columns:
                continue
            corr_df = corr_df.set_index('Probe_Epoch_id')
            out_arr = export_arrays[export_key]
            for epoch_row_idx, epoch_label in enumerate(epoch_labels):
                if epoch_label not in corr_df.index:
                    continue
                for decoder_idx, a_decoder_name in enumerate(decoder_names):
                    col_name: str = f'{a_decoder_name}_{corr_method}'
                    if col_name in corr_df.columns:
                        out_arr[epoch_row_idx, decoder_idx] = float(corr_df.loc[epoch_label, col_name])
                ## END for decoder_idx, a_decoder_name in enumerate(decoder_names)...
            ## END for epoch_row_idx, epoch_label in enumerate(epoch_labels)...
        ## END for corr_method, export_key in method_to_export_key.items()...

        return export_arrays


    @classmethod
    def _spearman_arrays_from_prepared_spikes_df(cls, prepared_spikes_df: pd.DataFrame, active_epochs_df: pd.DataFrame, decoder_names: Optional[List[str]] = None) -> Dict[str, NDArray]:
        """Thin wrapper: Diba / RankOrder first-spike Spearman only (`{'spearman': ...}`)."""
        return {'spearman': cls._rank_order_corr_arrays_from_prepared_spikes_df(prepared_spikes_df=prepared_spikes_df, active_epochs_df=active_epochs_df, decoder_names=decoder_names)['spearman']}


    @classmethod
    def _pearsonr_arrays_from_prepared_spikes_df(cls, prepared_spikes_df: pd.DataFrame, active_epochs_df: pd.DataFrame, decoder_names: Optional[List[str]] = None) -> Dict[str, NDArray]:
        """Thin wrapper: Diba / RankOrder first-spike Pearson (export key `pearsonr`)."""
        return {'pearsonr': cls._rank_order_corr_arrays_from_prepared_spikes_df(prepared_spikes_df=prepared_spikes_df, active_epochs_df=active_epochs_df, decoder_names=decoder_names)['pearsonr']}


    @classmethod
    def compute_shuffle_spearman_score_arrays(cls, track_templates: TrackTemplates, spikes_df: pd.DataFrame, active_epochs_df: pd.DataFrame, decoder_aclu_peak_map_dict: Optional[Dict[str, Dict]] = None, decoder_names: Optional[List[str]] = None) -> Dict[str, NDArray]:
        """Diba / RankOrder spike-time vs PF-peak-x correlations per epoch → `{'spearman': ..., 'pearsonr': ...}` each `(n_epochs, n_decoders)`.

        Both metrics use **first spike per cell**, dense-ranked times, then Spearman/Pearson vs peak_x (`_subfn_calculate_correlations`).
        Export key `pearsonr` is RankOrder `{decoder}_pearson`, not Simple-PF raw-time scipy PearsonR.
        """
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.RankOrderComputations import RankOrderAnalyses

        def _subfn_prepare_spikes_for_rank_order_scoring(track_templates: TrackTemplates, spikes_df: pd.DataFrame, active_epochs_df: pd.DataFrame, decoder_aclu_peak_map_dict: Dict[str, Dict]) -> pd.DataFrame:
            """Epoch-labeled spikes with `{decoder}_pf_peak_x` from the provided peak maps (no within-epoch aclu shuffle). First-spike selection happens in `_rank_order_corr_arrays_from_prepared_spikes_df`."""
            if not isinstance(active_epochs_df, pd.DataFrame):
                active_epochs_df = active_epochs_df.to_dataframe()
            active_epochs_df = deepcopy(active_epochs_df)
            epoch_label_column_name: str = 'label'
            assert epoch_label_column_name in active_epochs_df.columns, f'active_epochs_df must contain "{epoch_label_column_name}" for Probe_Epoch_id assignment'
            active_epochs_df[epoch_label_column_name] = pd.to_numeric(active_epochs_df[epoch_label_column_name]).astype(int)

            included_neuron_ids = np.array(track_templates.any_decoder_neuron_IDs)
            spikes_df = deepcopy(spikes_df).spikes.sliced_by_neuron_id(included_neuron_ids)
            spikes_df = spikes_df.spikes.adding_epochs_identity_column(active_epochs_df, epoch_id_key_name='Probe_Epoch_id', epoch_label_column_name=epoch_label_column_name, should_replace_existing_column=True, drop_non_epoch_spikes=True)

            prepared_spikes_df: pd.DataFrame = RankOrderAnalyses._subfn_build_all_pf_peak_x_columns(track_templates, selected_spikes_df=spikes_df, override_decoder_aclu_peak_map_dict=decoder_aclu_peak_map_dict, _MODERN_INTERNAL_SHUFFLE=False)
            return prepared_spikes_df

        if decoder_names is None:
            decoder_names = deepcopy(track_templates.get_decoder_names())
        if decoder_aclu_peak_map_dict is None:
            decoder_aclu_peak_map_dict = track_templates.get_decoder_aclu_peak_map_dict(peak_mode='CoM')
        prepared_spikes_df: pd.DataFrame = _subfn_prepare_spikes_for_rank_order_scoring(track_templates=track_templates, spikes_df=spikes_df, active_epochs_df=active_epochs_df, decoder_aclu_peak_map_dict=decoder_aclu_peak_map_dict)
        return cls._rank_order_corr_arrays_from_prepared_spikes_df(prepared_spikes_df=prepared_spikes_df, active_epochs_df=active_epochs_df, decoder_names=decoder_names)


    def _ensure_real_score_arrays(self, decoder_names: Optional[List[str]]=None):
        """Populate `real_score_arrays` from stored real decode + wcorr, scoring Diba/RankOrder spearman/pearsonr plus heuristics/radon once."""
        if self.real_score_arrays is None:
            self.real_score_arrays = {}
        if (self.real_decoder_ripple_weighted_corr_arr is not None) and ('wcorr' not in self.real_score_arrays):
            self.real_score_arrays['wcorr'] = np.asarray(self.real_decoder_ripple_weighted_corr_arr)
        if decoder_names is None:
            if self.track_templates is not None:
                decoder_names = deepcopy(self.track_templates.get_decoder_names())
            else:
                decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
        ## Diba / RankOrder spearman + pearsonr use spikes + peak maps only (no decoded posteriors).
        _needs_spike_pf_corrs: bool = (('spearman' not in self.real_score_arrays) or ('pearsonr' not in self.real_score_arrays))
        if (self.track_templates is not None) and _needs_spike_pf_corrs and (self.active_spikes_df is not None) and (len(self.active_spikes_df) > 0) and (self.filtered_epochs_df is not None) and (len(self.filtered_epochs_df) > 0) and hasattr(self.track_templates, 'get_decoders_dict'):
            try:
                real_peak_map_dict = self._decoder_dict_to_aclu_peak_map_dict(self.track_templates.get_decoders_dict(), peak_mode='CoM')
                spearman_arrays = self.compute_shuffle_spearman_score_arrays(track_templates=self.track_templates, spikes_df=self.active_spikes_df, active_epochs_df=self.filtered_epochs_df, decoder_aclu_peak_map_dict=real_peak_map_dict, decoder_names=decoder_names)
                self.real_score_arrays.update(spearman_arrays)
            except Exception as e:
                print(f'WARN: _ensure_real_score_arrays failed to compute spearman/pearsonr: {e}')
        self.real_decoder_ripple_filter_epochs_decoder_result_dict = self._coerce_decoded_epochs_result_dict(self.real_decoder_ripple_filter_epochs_decoder_result_dict)
        if self.real_decoder_ripple_filter_epochs_decoder_result_dict is None:
            return
        if self.enable_heuristic_shuffle_scoring and (self.track_templates is not None) and ('travel' not in self.real_score_arrays):
            from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicReplayScoring
            heuristic_arrays = HeuristicReplayScoring.compute_shuffle_heuristic_score_arrays(track_templates=self.track_templates, a_decoded_filter_epochs_decoder_result_dict=self.real_decoder_ripple_filter_epochs_decoder_result_dict, decoder_names=decoder_names)
            self.real_score_arrays.update(heuristic_arrays)
        if getattr(self, 'enable_spatial_v2_shuffle_scoring', True) and (self.track_templates is not None) and ('ss2_mseq_len' not in self.real_score_arrays):
            from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
            try:
                spatial_v2_arrays = SpatialSubsequenceExtraction.compute_shuffle_v2_score_arrays(track_templates=self.track_templates, a_decoded_filter_epochs_decoder_result_dict=self.real_decoder_ripple_filter_epochs_decoder_result_dict, decoder_names=decoder_names)
                self.real_score_arrays.update(spatial_v2_arrays)
            except Exception as e:
                print(f'WARN: _ensure_real_score_arrays failed to compute spatial subsequence v2 scores: {e}')
        if self.enable_radon_shuffle_scoring and (self.track_templates is not None) and ('radon_score' not in self.real_score_arrays):
            radon_arrays = self.compute_shuffle_radon_score_arrays(decoder_ripple_filter_epochs_decoder_result_dict=self.real_decoder_ripple_filter_epochs_decoder_result_dict, track_templates=self.track_templates, decoder_names=decoder_names)
            self.real_score_arrays.update(radon_arrays)


    def _stack_shuffle_metric(self, metric_name: str) -> Optional[NDArray]:
        """Stack one metric across shuffles → (n_shuffles, n_epochs, n_decoders)."""
        if (self.output_extracted_score_arrays_list is None) or (len(self.output_extracted_score_arrays_list) == 0):
            if metric_name == 'wcorr':
                return self.get_all_shuffles_wcorr_array()
            return None
        stacked = []
        for a_shuffle_scores in self.output_extracted_score_arrays_list:
            if metric_name in a_shuffle_scores:
                stacked.append(a_shuffle_scores[metric_name])
        ## END for a_shuffle_scores in self.output_extracted_score_arrays_list....

        if len(stacked) == 0:
            return None
        return np.stack(stacked)


    @staticmethod
    def _as_aclu_vector(ids: NDArray, name: str) -> NDArray:
        """1-D integer aclus. int32 and int64 compare equal after this cast."""
        arr = np.asarray(ids)
        if arr.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
        if arr.dtype.kind not in ("i", "u"):
            raise ValueError(f"{name} must be integer aclus, got dtype {arr.dtype}")
        return arr.astype(np.int64, copy=False)


    @staticmethod
    def _positions_of_aclus(source_ids: NDArray, ordered_aclus: NDArray) -> NDArray:
        """Index of each aclu in `ordered_aclus` inside `source_ids`.

        The returned positions index `source_ids` only. Ratemap positions are not valid indices into a shorter `neuron_IDs` array.
        """
        source_ids = np.asarray(source_ids)
        ordered_aclus = np.asarray(ordered_aclus)
        positions = np.empty(len(ordered_aclus), dtype=int)
        for i, aclu in enumerate(ordered_aclus):
            matches = np.flatnonzero(source_ids == aclu)
            if len(matches) != 1:
                raise ValueError(f"aclu {aclu} occurs {len(matches)} times in source_ids; expected exactly one")
            positions[i] = int(matches[0])
        ## END for i, aclu in enumerate(ordered_aclus)...

        return positions


    @classmethod
    def _shuffle_pf1D_decoder(cls, a_pf1D_Decoder: BasePositionDecoder, shuffle_IDXs: NDArray, shuffle_aclus: NDArray) -> BasePositionDecoder:
        """Reassign cell identity on one decoder by permuting `neuron_IDs` into `shuffle_aclus` order.

        Spike counts are gathered in `neuron_IDs` order and decoded with `F` columns, which stay in the original order. That mismatch is the cell-identity shuffle. Permuting `F` or the ratemap with the same index would put each field back on its own cell, and the posterior would not change.

        `shuffle_IDXs` indexes the merged decoder that built the shuffle and is not applied here. Each decoder rebuilds positions from its own `neuron_IDs`. A ratemap can be longer than `neuron_IDs` (the reported failure was index 41 into length 33); those ratemap positions are not used.

        `F` is `(n_flat_position_bins, n_neurons)` and stays aligned with the pre-shuffle columns. Reliability columns stay with `F`. `Ratemap.get_by_id` is not used: its boolean mask keeps the original neuron order and does not apply this permutation.
        """
        a_shuffled_decoder = deepcopy(a_pf1D_Decoder)
        neuron_IDs = cls._as_aclu_vector(a_shuffled_decoder.neuron_IDs, "neuron_IDs")
        n_neurons: int = len(neuron_IDs)
        if len(np.unique(neuron_IDs)) != n_neurons:
            raise ValueError(f"neuron_IDs contains duplicate aclus: {neuron_IDs}")
        if a_shuffled_decoder.F is None:
            raise ValueError("decoder.F is missing. Cell-identity shuffle keeps the original F columns and cannot run without them.")
        if (np.ndim(a_shuffled_decoder.F) != 2) or (a_shuffled_decoder.F.shape[1] != n_neurons):
            raise ValueError(f"F shape {np.shape(a_shuffled_decoder.F)} is not (n_position_bins, {n_neurons}). F is aligned with neuron_IDs, not with pf.ratemap.neuron_ids.")
        for field_name in ('reliability_active', 'reliability_silent'):
            reliability = getattr(a_shuffled_decoder, field_name, None)
            if (reliability is not None) and (np.shape(reliability)[-1] != n_neurons):
                raise ValueError(f"{field_name} shape {np.shape(reliability)} does not end with n_neurons={n_neurons}. Reliability stays aligned with F and is not permuted.")
        ## END for field_name in ('reliability_active', 'reliability_silent')...

        shuffle_aclus = cls._as_aclu_vector(shuffle_aclus, "shuffle_aclus")
        ordered_aclus = shuffle_aclus[np.isin(shuffle_aclus, neuron_IDs)]
        if len(np.unique(ordered_aclus)) != len(ordered_aclus):
            raise ValueError(f"shuffle_aclus repeats an aclu that is in this decoder: {ordered_aclus}")
        missing_aclus = neuron_IDs[~np.isin(neuron_IDs, ordered_aclus)]
        if len(missing_aclus) > 0:
            # Keep F's width. Cells absent from the shuffle stay in their original order and remain paired with their own field.
            ordered_aclus = np.concatenate([ordered_aclus, missing_aclus])
        neuron_shuffle_IDXs = cls._positions_of_aclus(neuron_IDs, ordered_aclus)
        if (len(neuron_shuffle_IDXs) != n_neurons) or (len(np.unique(neuron_shuffle_IDXs)) != n_neurons):
            raise ValueError(f"shuffle of neuron_IDs is not a permutation of 0..{n_neurons - 1}: {neuron_shuffle_IDXs}")

        a_shuffled_decoder.neuron_IDs = neuron_IDs[neuron_shuffle_IDXs]
        a_shuffled_decoder.neuron_IDXs = np.arange(n_neurons)
        return a_shuffled_decoder
    



    @classmethod
    def _pre_build_all_templates_decoding_epochs(cls, spikes_df: pd.DataFrame, a_directional_merged_decoders_result: DirectionalPseudo2DDecodersResult, shuffled_decoders_dict, use_single_time_bin_per_epoch: bool,
                            override_replay_epochs_df: Optional[pd.DataFrame]=None, desired_laps_decoding_time_bin_size: Optional[float]=None, desired_ripple_decoding_time_bin_size: Optional[float]=None, desired_shared_decoding_time_bin_size: Optional[float]=None, minimum_event_duration: Optional[float]=None, debug_print: bool = False) -> Tuple[Dict[types.DecoderName, Any], Dict[types.DecoderName, Any]]: #-> Tuple[None, Tuple[Dict[str, DecodedFilterEpochsResult], Dict[str, DecodedFilterEpochsResult]]]:
        """ 
        
        #TODO 2024-06-03 11:07: - [ ] NOT WORKING, REVERTED TO LONG-FORM METHOD

        History:
            Split `_try_all_templates_decode` into `_pre_build_all_templates_decoding_epochs` and `_all_templates_perform_pre_built_specific_epochs_decoding`

            Split `perform_decode_specific_epochs` into two subfunctions: `_build_decode_specific_epochs_result_shell` and `_perform_decoding_specific_epochs`
            pre_built_epochs_decoding_result = self.pre_build_epochs_decoding_result(neuron_IDs=self.neuron_IDs, spikes_df=spikes_df, filter_epochs=filter_epochs, decoding_time_bin_size=decoding_time_bin_size, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=debug_print)
            return self.perform_pre_built_specific_epochs_decoding(filter_epochs_decoder_result=pre_built_epochs_decoding_result, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=debug_print)

        """
        ripple_decoding_time_bin_size = None
        if desired_shared_decoding_time_bin_size is not None:
            assert desired_laps_decoding_time_bin_size is None
            assert desired_ripple_decoding_time_bin_size is None
            desired_laps_decoding_time_bin_size = desired_shared_decoding_time_bin_size
            desired_ripple_decoding_time_bin_size = desired_shared_decoding_time_bin_size
            
        ## Decode Laps:
        if desired_laps_decoding_time_bin_size is not None:
            laps_epochs_df = deepcopy(a_directional_merged_decoders_result.all_directional_laps_filter_epochs_decoder_result.filter_epochs)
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

        ## Decode Ripples: ripples are kinda optional (if `desired_ripple_decoding_time_bin_size is None` they are not computed.
        if desired_ripple_decoding_time_bin_size is not None:
            if override_replay_epochs_df is not None:
                replay_epochs_df = deepcopy(override_replay_epochs_df)
            else:
                # global_replays = TimeColumnAliasesProtocol.renaming_synonym_columns_if_needed(deepcopy(owning_pipeline_reference.filtered_sessions[global_epoch_name].replay))
                replay_epochs_df = deepcopy(a_directional_merged_decoders_result.all_directional_ripple_filter_epochs_decoder_result.filter_epochs)
            
            if not isinstance(replay_epochs_df, pd.DataFrame):
                replay_epochs_df = replay_epochs_df.to_dataframe()
            ripple_decoding_time_bin_size: float = desired_ripple_decoding_time_bin_size # allow direct use            
            ## Drop those less than the time bin duration
            if debug_print:
                print(f'DropShorterMode:')
            pre_drop_n_epochs = len(replay_epochs_df)
            if minimum_event_duration is not None:                
                replay_epochs_df = replay_epochs_df[replay_epochs_df['duration'] >= minimum_event_duration]
                post_drop_n_epochs = len(replay_epochs_df)
                n_dropped_epochs = post_drop_n_epochs - pre_drop_n_epochs
                if debug_print:
                    print(f'\tminimum_event_duration present (minimum_event_duration={minimum_event_duration}).\n\tdropping {n_dropped_epochs} that are shorter than our minimum_event_duration of {minimum_event_duration}.', end='\t')
            else:
                replay_epochs_df = replay_epochs_df[replay_epochs_df['duration'] > desired_ripple_decoding_time_bin_size]
                post_drop_n_epochs = len(replay_epochs_df)
                n_dropped_epochs = post_drop_n_epochs - pre_drop_n_epochs
                if debug_print:
                    print(f'\tdropping {n_dropped_epochs} that are shorter than our ripple decoding time bin size of {desired_ripple_decoding_time_bin_size}', end='\t') 

            if debug_print:
                print(f'{post_drop_n_epochs} remain.')

        laps_pre_computed_filter_epochs_dict: Dict[types.DecoderName, Any] = {}
        ripple_pre_computed_filter_epochs_dict: Dict[types.DecoderName, Any] = {}
                
        ## This does the single 1D versions
        for a_name, a_decoder in shuffled_decoders_dict.items():
            a_directional_ripple_pre_built_epochs_decoding_result = a_decoder.pre_build_epochs_decoding_result(spikes_df=deepcopy(spikes_df), filter_epochs=deepcopy(replay_epochs_df), decoding_time_bin_size=ripple_decoding_time_bin_size, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=False)

            laps_pre_computed_filter_epochs_dict[a_name] = None
            ripple_pre_computed_filter_epochs_dict[a_name] = a_directional_ripple_pre_built_epochs_decoding_result


        ## OUTPUTS: (replay_epochs_df, ), 
        return (laps_pre_computed_filter_epochs_dict, ripple_pre_computed_filter_epochs_dict)

    @classmethod
    def _all_templates_perform_pre_built_specific_epochs_decoding(cls, laps_pre_computed_filter_epochs_dict, ripple_pre_computed_filter_epochs_dict, shuffled_decoders_dict, use_single_time_bin_per_epoch: bool, debug_print: bool = False, **kwargs) -> Tuple[DirectionalPseudo2DDecodersResult, Tuple[DecodedEpochsResultsDict, DecodedEpochsResultsDict]]: #-> Tuple[None, Tuple[Dict[str, DecodedFilterEpochsResult], Dict[str, DecodedFilterEpochsResult]]]:
        """ decodes laps and ripples for a single bin size but for each of the four track templates. 
        
        Split `_try_all_templates_decode` into `_pre_build_all_templates_decoding_epochs` and `_all_templates_perform_pre_built_specific_epochs_decoding`

        #TODO 2024-06-03 11:07: - [ ] NOT WORKING, REVERTED TO LONG-FORM METHOD
        
        History:
            Split `perform_decode_specific_epochs` into two subfunctions: `_build_decode_specific_epochs_result_shell` and `_perform_decoding_specific_epochs`
            pre_built_epochs_decoding_result = self.pre_build_epochs_decoding_result(neuron_IDs=self.neuron_IDs, spikes_df=spikes_df, filter_epochs=filter_epochs, decoding_time_bin_size=decoding_time_bin_size, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=debug_print)
            return self.perform_pre_built_specific_epochs_decoding(filter_epochs_decoder_result=pre_built_epochs_decoding_result, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=debug_print)
            

        """

        # laps_pre_computed_filter_epochs_dict, ripple_pre_computed_filter_epochs_dict = cls._pre_build_all_templates_decoding_epochs(spikes_df=spikes_df, )

        decoder_laps_filter_epochs_decoder_result_dict: DecodedEpochsResultsDict = {}
        decoder_ripple_filter_epochs_decoder_result_dict: DecodedEpochsResultsDict = {}
        
        ## This does the single 1D versions
        for a_name, a_decoder in shuffled_decoders_dict.items():
            a_directional_ripple_filter_epochs_decoder_result: DecodedFilterEpochsResult = a_decoder.perform_pre_built_specific_epochs_decoding(filter_epochs_decoder_result=deepcopy(ripple_pre_computed_filter_epochs_dict[a_name]), use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=False)
            decoder_laps_filter_epochs_decoder_result_dict[a_name] = None
            decoder_ripple_filter_epochs_decoder_result_dict[a_name] = a_directional_ripple_filter_epochs_decoder_result

        return (decoder_laps_filter_epochs_decoder_result_dict, decoder_ripple_filter_epochs_decoder_result_dict)
        


    ## All templates AND merged decode:
    @classmethod
    def _try_all_templates_decode(cls, spikes_df: pd.DataFrame, a_directional_merged_decoders_result: DirectionalPseudo2DDecodersResult, shuffled_decoders_dict, use_single_time_bin_per_epoch: bool,
                            override_replay_epochs_df: Optional[pd.DataFrame]=None,
                            desired_laps_decoding_time_bin_size: Optional[float]=None, desired_ripple_decoding_time_bin_size: Optional[float]=None, desired_shared_decoding_time_bin_size: Optional[float]=None, minimum_event_duration: Optional[float]=None,
                            skip_merged_decoding=False, debug_print: bool = False) -> Tuple[DirectionalPseudo2DDecodersResult, Tuple[DecodedEpochsResultsDict, DecodedEpochsResultsDict]]: #-> Tuple[None, Tuple[Dict[str, DecodedFilterEpochsResult], Dict[str, DecodedFilterEpochsResult]]]:
        """ MOSTLY DEPRICATED - used only for `build_real_result(...)`
         
        decodes laps and ripples for a single bin size but for each of the four track templates. 
        
        Added 2024-05-23 04:23 

        desired_laps_decoding_time_bin_size
        desired_ripple_decoding_time_bin_size
        minimum_event_duration: if provided, excludes all events shorter than minimum_event_duration

        Uses:
            .all_directional_pf1D_Decoder - calling `decode_specific_epochs(...)` on it

        Looks like it updates:
            .all_directional_laps_filter_epochs_decoder_result, .all_directional_ripple_filter_epochs_decoder_result, and whatever .perform_compute_marginals() updates

        
        Compared to `_compute_lap_and_ripple_epochs_decoding_for_decoder`, it looks like this only computes for the `*all*_directional_pf1D_Decoder` while `_compute_lap_and_ripple_epochs_decoding_for_decoder` is called for each separate directional pf1D decoder

        Usage:

            from pyphoplacecellanalysis.General.Batch.BatchJobCompletion.UserCompletionHelpers.batch_user_completion_helpers import perform_sweep_decoding_time_bin_sizes_marginals_dfs_completion_function, _try_all_templates_decode

        
        History:
            Split `perform_decode_specific_epochs` into two subfunctions: `_build_decode_specific_epochs_result_shell` and `_perform_decoding_specific_epochs`
            pre_built_epochs_decoding_result = self.pre_build_epochs_decoding_result(neuron_IDs=self.neuron_IDs, spikes_df=spikes_df, filter_epochs=filter_epochs, decoding_time_bin_size=decoding_time_bin_size, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=debug_print)
            return self.perform_pre_built_specific_epochs_decoding(filter_epochs_decoder_result=pre_built_epochs_decoding_result, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=debug_print)
            

        """
        ripple_decoding_time_bin_size = None
        if desired_shared_decoding_time_bin_size is not None:
            assert desired_laps_decoding_time_bin_size is None
            assert desired_ripple_decoding_time_bin_size is None
            desired_laps_decoding_time_bin_size = desired_shared_decoding_time_bin_size
            desired_ripple_decoding_time_bin_size = desired_shared_decoding_time_bin_size
            
        if not skip_merged_decoding:
            # Separate the decoder first so they're all independent:
            a_directional_merged_decoders_result = deepcopy(a_directional_merged_decoders_result)

        ## Decode Laps:
        if desired_laps_decoding_time_bin_size is not None:
            laps_epochs_df = deepcopy(a_directional_merged_decoders_result.all_directional_laps_filter_epochs_decoder_result.filter_epochs)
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

            if not skip_merged_decoding:
                a_directional_merged_decoders_result.all_directional_laps_filter_epochs_decoder_result = a_directional_merged_decoders_result.all_directional_pf1D_Decoder.decode_specific_epochs(spikes_df=deepcopy(spikes_df), filter_epochs=laps_epochs_df,
                                                                                                                                                                decoding_time_bin_size=laps_decoding_time_bin_size, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=False)

        ## Decode Ripples: ripples are kinda optional (if `desired_ripple_decoding_time_bin_size is None` they are not computed.
        if desired_ripple_decoding_time_bin_size is not None:
            if override_replay_epochs_df is not None:
                replay_epochs_df = deepcopy(override_replay_epochs_df)
            else:
                # global_replays = TimeColumnAliasesProtocol.renaming_synonym_columns_if_needed(deepcopy(owning_pipeline_reference.filtered_sessions[global_epoch_name].replay))
                replay_epochs_df = deepcopy(a_directional_merged_decoders_result.all_directional_ripple_filter_epochs_decoder_result.filter_epochs)
            
            if not isinstance(replay_epochs_df, pd.DataFrame):
                replay_epochs_df = replay_epochs_df.to_dataframe()
            ripple_decoding_time_bin_size: float = desired_ripple_decoding_time_bin_size # allow direct use            
            ## Drop those less than the time bin duration
            if debug_print:
                print(f'DropShorterMode:')
            pre_drop_n_epochs = len(replay_epochs_df)
            if minimum_event_duration is not None:                
                replay_epochs_df = replay_epochs_df[replay_epochs_df['duration'] >= minimum_event_duration]
                post_drop_n_epochs = len(replay_epochs_df)
                n_dropped_epochs = post_drop_n_epochs - pre_drop_n_epochs
                if debug_print:
                    print(f'\tminimum_event_duration present (minimum_event_duration={minimum_event_duration}).\n\tdropping {n_dropped_epochs} that are shorter than our minimum_event_duration of {minimum_event_duration}.', end='\t')
            else:
                replay_epochs_df = replay_epochs_df[replay_epochs_df['duration'] > desired_ripple_decoding_time_bin_size]
                post_drop_n_epochs = len(replay_epochs_df)
                n_dropped_epochs = post_drop_n_epochs - pre_drop_n_epochs
                if debug_print:
                    print(f'\tdropping {n_dropped_epochs} that are shorter than our ripple decoding time bin size of {desired_ripple_decoding_time_bin_size}', end='\t') 

            if debug_print:
                print(f'{post_drop_n_epochs} remain.')

            if not skip_merged_decoding:
                # returns a `DecodedFilterEpochsResult`
                a_directional_merged_decoders_result.all_directional_ripple_filter_epochs_decoder_result = a_directional_merged_decoders_result.all_directional_pf1D_Decoder.decode_specific_epochs(spikes_df=deepcopy(spikes_df), filter_epochs=replay_epochs_df,
                                                                                                                                                                                                decoding_time_bin_size=ripple_decoding_time_bin_size, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=False)

        if not skip_merged_decoding:
            a_directional_merged_decoders_result.perform_compute_marginals() # this only works for the pseudo2D decoder, not the individual 1D ones

        # directional_merged_decoders_result_dict: Dict[types.DecoderName, DirectionalPseudo2DDecodersResult] = {}

        decoder_laps_filter_epochs_decoder_result_dict: DecodedEpochsResultsDict = {}
        decoder_ripple_filter_epochs_decoder_result_dict: DecodedEpochsResultsDict = {}
        
        ## This does the single 1D versions
        for a_name, a_decoder in shuffled_decoders_dict.items():
            # external-function way:
            # decoder_laps_filter_epochs_decoder_result_dict[a_name], decoder_ripple_filter_epochs_decoder_result_dict[a_name] = _compute_lap_and_ripple_epochs_decoding_for_decoder(a_decoder, curr_active_pipeline, desired_laps_decoding_time_bin_size=laps_decoding_time_bin_size, desired_ripple_decoding_time_bin_size=ripple_decoding_time_bin_size)
            a_directional_ripple_filter_epochs_decoder_result: DecodedFilterEpochsResult = a_decoder.decode_specific_epochs(deepcopy(spikes_df), filter_epochs=deepcopy(replay_epochs_df), decoding_time_bin_size=ripple_decoding_time_bin_size, use_single_time_bin_per_epoch=use_single_time_bin_per_epoch, debug_print=False)
            decoder_laps_filter_epochs_decoder_result_dict[a_name] = None
            decoder_ripple_filter_epochs_decoder_result_dict[a_name] = a_directional_ripple_filter_epochs_decoder_result

        if skip_merged_decoding:
            a_directional_merged_decoders_result = None

        return a_directional_merged_decoders_result, (decoder_laps_filter_epochs_decoder_result_dict, decoder_ripple_filter_epochs_decoder_result_dict)
        

    @classmethod
    def _build_shuffle_component_timing_summary(cls, totals_s: Dict[str, float], n_shuffles: int, batch_total_s: float) -> Dict[str, Any]:
        """Build stable timing summary dict from accumulated component totals."""
        n_shuffles_safe: int = max(int(n_shuffles), 1)
        mean_per_shuffle_s: Dict[str, float] = {k: float(v) / float(n_shuffles_safe) for k, v in totals_s.items()}
        return {
            'n_shuffles': int(n_shuffles),
            'batch_total_s': float(batch_total_s),
            'totals_s': {k: float(v) for k, v in totals_s.items()},
            'mean_per_shuffle_s': mean_per_shuffle_s,
        }


    @classmethod
    def _print_shuffle_component_timing_summary(cls, timing_summary: Dict[str, Any]) -> None:
        """Print one compact multi-line shuffle component timing breakdown."""
        n_shuffles: int = int(timing_summary.get('n_shuffles', 0))
        batch_total_s: float = float(timing_summary.get('batch_total_s', 0.0))
        totals_s: Dict[str, float] = dict(timing_summary.get('totals_s', {}))
        mean_per_shuffle_s: Dict[str, float] = dict(timing_summary.get('mean_per_shuffle_s', {}))
        print(f'[SHUFFLE TIMING] n_shuffles={n_shuffles} batch_total={batch_total_s:.3f}s')
        component_order: List[str] = ['shuffle_setup', 'decode', 'wcorr', 'spearman_pearsonr', 'heuristics', 'spatial_v2', 'radon', 'shuffle_total']
        for component_name in component_order:
            if component_name not in totals_s:
                continue
            total_s: float = float(totals_s[component_name])
            mean_s: float = float(mean_per_shuffle_s.get(component_name, 0.0))
            pct: float = (100.0 * total_s / batch_total_s) if (batch_total_s > 0.0) else 0.0
            print(f'  {component_name}: {total_s:.3f}s ({pct:.1f}%, {mean_s:.3f}s/shuffle)')
        ## END for component_name in component_order...
        if 'ensure_real_scores_s' in timing_summary:
            print(f'  ensure_real_scores: {float(timing_summary["ensure_real_scores_s"]):.3f}s')


    @classmethod
    def _shuffle_and_decode_scores(cls, curr_active_pipeline, track_templates: TrackTemplates, alt_directional_merged_decoders_result: DirectionalPseudo2DDecodersResult, all_templates_decode_kwargs: Dict, num_shuffles: int = 2, spikes_df: Optional[pd.DataFrame]=None,
            enable_heuristic_shuffle_scoring: bool=True, enable_radon_shuffle_scoring: bool=True, enable_saving_entire_decoded_shuffle_result: bool=False, force_disable_laps_decoding: bool = True,
            enable_shuffle_component_timing: bool=True, enable_spatial_v2_shuffle_scoring: bool=True,
        ):
        """Shuffle cell identities, decode ripples, extract enabled score metrics.

        Only computes for the ripples, not the laps. Merged-decoder shuffle is skipped because `skip_merged_decoding=True`.
        `is_pre_compute_mode` is left off (known to produce identical shuffles).

        Returns:
            wcorr_df_dicts, score_arrays_list, optional_full_decoded_list, timing_summary (or None if timing disabled)
        """
        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicReplayScoring, SpatialSubsequenceExtraction

        decoder_names: List[str] = deepcopy(track_templates.get_decoder_names())
        _updated_output_extracted_result_wcorrs_list = []
        _updated_output_extracted_score_arrays_list: List[Dict[str, NDArray]] = []
        _updated_output_extracted_full_decoded_results_list = []
        timing_component_keys: List[str] = ['shuffle_setup', 'decode', 'wcorr', 'spearman_pearsonr', 'heuristics', 'spatial_v2', 'radon', 'shuffle_total']
        totals_s: Dict[str, float] = {k: 0.0 for k in timing_component_keys}

        shuffled_aclus, shuffle_IDXs = build_shuffled_ids(alt_directional_merged_decoders_result.all_directional_pf1D_Decoder.neuron_IDs, num_shuffles=num_shuffles, seed=None)
        if spikes_df is None:
            spikes_df = deepcopy(curr_active_pipeline.sess.spikes_df)

        has_decode_kwargs_dict_copy: bool = False ## to make sure we don't overwrite the input kwargs
        
        if force_disable_laps_decoding:
            
            if (all_templates_decode_kwargs.get('desired_laps_decoding_time_bin_size', None) is not None):
                if (not has_decode_kwargs_dict_copy):
                    all_templates_decode_kwargs = deepcopy(all_templates_decode_kwargs)
                    has_decode_kwargs_dict_copy = True
                all_templates_decode_kwargs['desired_laps_decoding_time_bin_size'] = None ## set to None

            if (all_templates_decode_kwargs.get('desired_shared_decoding_time_bin_size', None) is not None):
                if (not has_decode_kwargs_dict_copy):
                    all_templates_decode_kwargs = deepcopy(all_templates_decode_kwargs)
                    has_decode_kwargs_dict_copy = True

                desired_ripple_decoding_time_bin_size: float = all_templates_decode_kwargs.get('desired_ripple_decoding_time_bin_size', None)
                if desired_ripple_decoding_time_bin_size is None:
                    ## set
                    all_templates_decode_kwargs['desired_ripple_decoding_time_bin_size'] = all_templates_decode_kwargs['desired_shared_decoding_time_bin_size']
                all_templates_decode_kwargs['desired_shared_decoding_time_bin_size'] = None ## set to None

                # desired_ripple_decoding_time_bin_size: float = all_templates_decode_kwargs.get('desired_ripple_decoding_time_bin_size', None)
                # print(f'{desired_ripple_decoding_time_bin_size = }')


        batch_t0 = time.perf_counter()
        ## FOR EACH SHUFFLE:
        for i, a_shuffle_IDXs, a_shuffle_aclus in zip(np.arange(num_shuffles), shuffle_IDXs, shuffled_aclus):
            print(f'a_shuffle_IDXs: {a_shuffle_IDXs}, a_shuffle_aclus: {a_shuffle_aclus}')
            shuffle_t0 = time.perf_counter()

            ## Filter the global shuffle to each decoder's own neuron_IDs. decoder_neuron_IDs_list is the ratemap ids, which can be longer than neuron_IDs.
            setup_t0 = time.perf_counter()
            shuffled_decoder_specific_neuron_ids_dict = {a_name: a_shuffle_aclus[np.isin(a_shuffle_aclus, np.asarray(a_decoder.neuron_IDs))] for a_name, a_decoder in track_templates.get_decoders_dict().items()}

            ## Shuffle the four 1D decoders. Do not shuffle the merged decoder (unused under skip_merged_decoding=True).
            shuffled_decoders_dict: Dict[str, BasePositionDecoder] = {a_name: cls._shuffle_pf1D_decoder(a_decoder, shuffle_IDXs=a_shuffle_IDXs, shuffle_aclus=shuffled_decoder_specific_neuron_ids_dict[a_name]) for a_name, a_decoder in track_templates.get_decoders_dict().items()}
            totals_s['shuffle_setup'] += (time.perf_counter() - setup_t0)

            decode_t0 = time.perf_counter()
            _, (decoder_laps_filter_epochs_decoder_result_dict, decoder_ripple_filter_epochs_decoder_result_dict) = cls._try_all_templates_decode(spikes_df=spikes_df, a_directional_merged_decoders_result=alt_directional_merged_decoders_result, shuffled_decoders_dict=shuffled_decoders_dict,
                                                                                                                                                                    skip_merged_decoding=True, **all_templates_decode_kwargs)
            totals_s['decode'] += (time.perf_counter() - decode_t0)

            wcorr_t0 = time.perf_counter()
            decoder_ripple_weighted_corr_df_dict = compute_weighted_correlations(decoder_decoded_epochs_result_dict=decoder_ripple_filter_epochs_decoder_result_dict)
            a_shuffle_score_arrays: Dict[str, NDArray] = {'wcorr': cls._wcorr_df_dict_to_array(decoder_ripple_weighted_corr_df_dict, decoder_names=decoder_names)}
            totals_s['wcorr'] += (time.perf_counter() - wcorr_t0)

            replay_epochs_df: Optional[pd.DataFrame] = all_templates_decode_kwargs.get('override_replay_epochs_df', None)
            if (replay_epochs_df is not None) and (len(replay_epochs_df) > 0) and ('label' in replay_epochs_df.columns):
                spearman_t0 = time.perf_counter()
                shuffled_peak_map_dict = cls._decoder_dict_to_aclu_peak_map_dict(shuffled_decoders_dict, peak_mode='CoM')
                spearman_arrays = cls.compute_shuffle_spearman_score_arrays(track_templates=track_templates, spikes_df=spikes_df, active_epochs_df=replay_epochs_df, decoder_aclu_peak_map_dict=shuffled_peak_map_dict, decoder_names=decoder_names)
                a_shuffle_score_arrays.update(spearman_arrays)
                totals_s['spearman_pearsonr'] += (time.perf_counter() - spearman_t0)
            if enable_heuristic_shuffle_scoring:
                heuristics_t0 = time.perf_counter()
                heuristic_arrays = HeuristicReplayScoring.compute_shuffle_heuristic_score_arrays(track_templates=track_templates, a_decoded_filter_epochs_decoder_result_dict=decoder_ripple_filter_epochs_decoder_result_dict, decoder_names=decoder_names) # 2026-10-27 - Extremely slow, ~minutes
                a_shuffle_score_arrays.update(heuristic_arrays)
                totals_s['heuristics'] += (time.perf_counter() - heuristics_t0)
            if enable_spatial_v2_shuffle_scoring:
                spatial_v2_t0 = time.perf_counter()
                try:
                    spatial_v2_arrays = SpatialSubsequenceExtraction.compute_shuffle_v2_score_arrays(track_templates=track_templates, a_decoded_filter_epochs_decoder_result_dict=decoder_ripple_filter_epochs_decoder_result_dict, decoder_names=decoder_names)
                    a_shuffle_score_arrays.update(spatial_v2_arrays)
                except Exception as e:
                    print(f'WARN: shuffle {i}: spatial subsequence v2 scoring failed: {e}')
                totals_s['spatial_v2'] += (time.perf_counter() - spatial_v2_t0)
            if enable_radon_shuffle_scoring:
                radon_t0 = time.perf_counter()
                radon_arrays = cls.compute_shuffle_radon_score_arrays(decoder_ripple_filter_epochs_decoder_result_dict=decoder_ripple_filter_epochs_decoder_result_dict, track_templates=track_templates, decoder_names=decoder_names)
                a_shuffle_score_arrays.update(radon_arrays)
                totals_s['radon'] += (time.perf_counter() - radon_t0)

            _updated_output_extracted_result_wcorrs_list.append(decoder_ripple_weighted_corr_df_dict)
            _updated_output_extracted_score_arrays_list.append(a_shuffle_score_arrays)
            if enable_saving_entire_decoded_shuffle_result:
                _updated_output_extracted_full_decoded_results_list.append(decoder_ripple_filter_epochs_decoder_result_dict)
            totals_s['shuffle_total'] += (time.perf_counter() - shuffle_t0)
        ## END for i, a_shuffle_IDXs, a_shuffle_aclus in zip(np.arange(num_shuffles), shuffle_IDXs, shuffled_aclus)....

        batch_total_s: float = time.perf_counter() - batch_t0
        timing_summary: Optional[Dict[str, Any]] = None
        if enable_shuffle_component_timing:
            timing_summary = cls._build_shuffle_component_timing_summary(totals_s=totals_s, n_shuffles=num_shuffles, batch_total_s=batch_total_s)
            cls._print_shuffle_component_timing_summary(timing_summary)

        return _updated_output_extracted_result_wcorrs_list, _updated_output_extracted_score_arrays_list, _updated_output_extracted_full_decoded_results_list, timing_summary


    @classmethod
    def _shuffle_and_decode_wcorrs(cls, curr_active_pipeline, track_templates: TrackTemplates, alt_directional_merged_decoders_result: DirectionalPseudo2DDecodersResult, all_templates_decode_kwargs: Dict, num_shuffles: int = 2):
        """Compat wrapper around `_shuffle_and_decode_scores` that returns the historical 2-tuple."""
        wcorrs_list, _score_arrays_list, full_decoded_list, _timing_summary = cls._shuffle_and_decode_scores(curr_active_pipeline=curr_active_pipeline, track_templates=track_templates, alt_directional_merged_decoders_result=alt_directional_merged_decoders_result, all_templates_decode_kwargs=all_templates_decode_kwargs, num_shuffles=num_shuffles, enable_heuristic_shuffle_scoring=False, enable_radon_shuffle_scoring=False, enable_saving_entire_decoded_shuffle_result=True, enable_spatial_v2_shuffle_scoring=False)
        return wcorrs_list, full_decoded_list


    def compute_shuffles(self, num_shuffles: int=100, curr_active_pipeline=None, track_templates=None, enable_heuristic_shuffle_scoring: Optional[bool]=None, enable_radon_shuffle_scoring: Optional[bool]=None, enable_shuffle_component_timing: Optional[bool]=None, enable_spatial_v2_shuffle_scoring: Optional[bool]=None) -> List:
        """ Computes new shuffles and adds them to `self.output_extracted_result_wcorrs_list` / `self.output_extracted_score_arrays_list`
        """
        if (self.curr_active_pipeline is None):
            if (curr_active_pipeline is None):
                raise NotImplementedError(f"cannot compute because self.curr_active_pipeline is missing and no curr_active_pipeline were provided as kwargs!")
            else:
                # non-None pipeline passed in, use for self
                self.curr_active_pipeline = curr_active_pipeline

        if isinstance(self.curr_active_pipeline, dict):
            if curr_active_pipeline is not None:
                # pipeline provided, replace
                self.curr_active_pipeline = curr_active_pipeline

        if (self.track_templates is None) or isinstance(self.track_templates, dict):
            if (track_templates is None):
                ## recover them from `curr_active_pipeline`
                if self.curr_active_pipeline is not None:
                    directional_laps_results: DirectionalLapsResult = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps'] # used to get track_templates
                    rank_order_results = curr_active_pipeline.global_computation_results.computed_data.get('RankOrder', None)
                    if rank_order_results is not None:
                        minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
                        included_qclu_values: List[int] = rank_order_results.included_qclu_values
                    else:        
                        ## get from parameters:
                        minimum_inclusion_fr_Hz: float = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
                        included_qclu_values: List[int] = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values
                    
                    track_templates: TrackTemplates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values)
                    self.track_templates = deepcopy(track_templates)
                else:
                    raise NotImplementedError(f"cannot compute because self.track_templates is missing and no track_templates were provided as kwargs!")
            else:
                # non-None pipeline passed in, use for self
                self.track_templates = track_templates

        assert ((self.curr_active_pipeline is not None) and  (self.track_templates is not None))

        if enable_heuristic_shuffle_scoring is not None:
            self.enable_heuristic_shuffle_scoring = enable_heuristic_shuffle_scoring
        if enable_radon_shuffle_scoring is not None:
            self.enable_radon_shuffle_scoring = enable_radon_shuffle_scoring
        if enable_shuffle_component_timing is not None:
            self.enable_shuffle_component_timing = enable_shuffle_component_timing
        if enable_spatial_v2_shuffle_scoring is not None:
            self.enable_spatial_v2_shuffle_scoring = enable_spatial_v2_shuffle_scoring

        ensure_real_scores_t0 = time.perf_counter()
        self._ensure_real_score_arrays(decoder_names=deepcopy(self.track_templates.get_decoder_names()))
        ensure_real_scores_s: float = time.perf_counter() - ensure_real_scores_t0

        spikes_df = self.active_spikes_df if (self.active_spikes_df is not None) and (len(self.active_spikes_df) > 0) else deepcopy(self.curr_active_pipeline.sess.spikes_df)
        _updated_output_extracted_result_wcorrs_list, _updated_output_extracted_score_arrays_list, _updated_output_extracted_full_decoded_results_list, timing_summary = self._shuffle_and_decode_scores(curr_active_pipeline=self.curr_active_pipeline, track_templates=self.track_templates,
                                                                                  alt_directional_merged_decoders_result=deepcopy(self.curr_active_pipeline.global_computation_results.computed_data['DirectionalMergedDecoders']),
                                                                                  all_templates_decode_kwargs=self.all_templates_decode_kwargs,
                                                                                  num_shuffles=num_shuffles, spikes_df=spikes_df,
                                                                                  enable_heuristic_shuffle_scoring=self.enable_heuristic_shuffle_scoring,
                                                                                  enable_radon_shuffle_scoring=self.enable_radon_shuffle_scoring,
                                                                                  enable_saving_entire_decoded_shuffle_result=self.enable_saving_entire_decoded_shuffle_result,
                                                                                  enable_shuffle_component_timing=self.enable_shuffle_component_timing,
                                                                                  enable_spatial_v2_shuffle_scoring=self.enable_spatial_v2_shuffle_scoring)

        if timing_summary is not None:
            timing_summary = dict(timing_summary)
            timing_summary['ensure_real_scores_s'] = float(ensure_real_scores_s)
            self.last_shuffle_component_timings = timing_summary
            if self.enable_shuffle_component_timing:
                print(f'  ensure_real_scores: {ensure_real_scores_s:.3f}s')
        else:
            self.last_shuffle_component_timings = None

        self.output_extracted_result_wcorrs_list.extend(_updated_output_extracted_result_wcorrs_list)
        self.output_extracted_score_arrays_list.extend(_updated_output_extracted_score_arrays_list)
        if self.enable_saving_entire_decoded_shuffle_result:
            self.output_all_shuffles_decoded_results_list.extend(_updated_output_extracted_full_decoded_results_list)


    def get_all_shuffles_wcorr_array(self) -> NDArray:
        """The wcorrs for each shuffle. .shape: (n_shuffles, n_epochs, 4) """
        _out_wcorr = []
        total_n_shuffles: int = len(self.output_extracted_result_wcorrs_list)
        assert total_n_shuffles > 0

        ## USES: self.output_extracted_result_wcorrs_list, self.real_decoder_ripple_weighted_corr_arr
        for a_decoder_ripple_weighted_corr_df_dict in self.output_extracted_result_wcorrs_list:
            decoder_ripple_weighted_corr_dict = {k:v['wcorr'].to_numpy() for k, v in a_decoder_ripple_weighted_corr_df_dict.items()}
            a_decoder_ripple_weighted_corr_df = pd.DataFrame(decoder_ripple_weighted_corr_dict) ## (n_epochs, 4)
            a_shuffle_wcorr_arr = a_decoder_ripple_weighted_corr_df.to_numpy()            
            _out_wcorr.append(a_shuffle_wcorr_arr)
        return np.stack(_out_wcorr) # .shape ## (n_shuffles, n_epochs, 4)
    

    def post_compute(self, decoder_names: Optional[List[types.DecoderName]]=None, curr_active_pipeline=None, debug_print:bool=False):
        """ Called after computing some shuffles.

            (_out_p, _out_p_dict), (_out_shuffle_wcorr_ZScore_LONG, _out_shuffle_wcorr_ZScore_SHORT), (total_n_shuffles_more_extreme_than_real_df, total_n_shuffles_more_extreme_than_real_dict), _out_shuffle_wcorr_arr = wcorr_ripple_shuffle.post_compute(decoder_names=deepcopy(track_templates.get_decoder_names()))

        """
        ## Want ## (n_shuffles, n_epochs, 4)
                
        ## INPUTS: output_extracted_result_wcorrs_list, real_decoder_ripple_weighted_corr_arr
        if decoder_names is None:
            if (self.curr_active_pipeline is None):
                if (curr_active_pipeline is None):
                    raise NotImplementedError(f"cannot compute because self.curr_active_pipeline is missing and no curr_active_pipeline were provided as kwargs!")
                else:
                    # non-None pipeline passed in, use for self
                    self.curr_active_pipeline = curr_active_pipeline

            if (self.track_templates is None):
                ## recover them from `curr_active_pipeline`
                if self.curr_active_pipeline is not None:
                    directional_laps_results: DirectionalLapsResult = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps'] # used to get track_templates
                    rank_order_results = curr_active_pipeline.global_computation_results.computed_data.get('RankOrder', None)
                    if rank_order_results is not None:
                        minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
                        included_qclu_values: List[int] = rank_order_results.included_qclu_values
                    else:        
                        ## get from parameters:
                        minimum_inclusion_fr_Hz: float = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
                        included_qclu_values: List[int] = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values
                    
                    track_templates: TrackTemplates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values)
                    self.track_templates = deepcopy(track_templates)
                else:
                    raise NotImplementedError(f"cannot compute because self.track_templates is missing and no track_templates were provided as kwargs!")

            assert ((self.curr_active_pipeline is not None) and  (self.track_templates is not None))

            ## seems like it only need: track_templates.
            assert self.track_templates is not None
            decoder_names: List[types.DecoderName] = deepcopy(self.track_templates.get_decoder_names())
        else:
            assert len(decoder_names) == 4
        
        n_decoders: int = 4
        
        total_n_shuffles: int = self.n_completed_shuffles
        print(f'total_n_shuffles: {total_n_shuffles}')

        _out_shuffle_wcorr_arr = self._stack_shuffle_metric('wcorr')
        if _out_shuffle_wcorr_arr is None:
            _out_wcorr = []
            for a_decoder_ripple_weighted_corr_df_dict in self.output_extracted_result_wcorrs_list:
                _out_wcorr.append(self._wcorr_df_dict_to_array(a_decoder_ripple_weighted_corr_df_dict, decoder_names=decoder_names))
            ## END for a_decoder_ripple_weighted_corr_df_dict in self.output_extracted_result_wcorrs_list....

            _out_shuffle_wcorr_arr = np.stack(_out_wcorr)

        n_epochs: int = np.shape(_out_shuffle_wcorr_arr)[1]
        if debug_print:
            print(f'n_epochs: {n_epochs}')
        
        try:
            assert n_epochs == len(self.filtered_epochs_df), f"n_epochs: {n_epochs} != len(filtered_epochs_df): {len(self.filtered_epochs_df)}"
        except AssertionError:
            desired_ripple_decoding_time_bin_size: float = self.all_templates_decode_kwargs['desired_ripple_decoding_time_bin_size']
            minimum_event_duration: float = self.all_templates_decode_kwargs['minimum_event_duration']
            self.filtered_epochs_df = self.filtered_epochs_df[self.filtered_epochs_df['duration'] >= minimum_event_duration]
            assert n_epochs == len(self.filtered_epochs_df), f"EVEN AFTER TRYING TO FILTER: n_epochs: {n_epochs} != len(filtered_epochs_df): {len(self.filtered_epochs_df)}"

        _out_p, _out_shuffle_wcorr_Zscore_val, total_n_shuffles_more_extreme_than_real = self.post_compute_metric(self.real_decoder_ripple_weighted_corr_arr, _out_shuffle_wcorr_arr, extreme_mode=SCORE_EXTREME_MODE['wcorr'])
        if debug_print:
            print(f'np.shape(_out_shuffle_wcorr_arr): {np.shape(_out_shuffle_wcorr_arr)}')
            print(f'np.shape(total_n_shuffles_more_extreme_than_real): {np.shape(total_n_shuffles_more_extreme_than_real)}')
            print(f'np.shape(_out_shuffle_wcorr_Zscore_val): {np.shape(_out_shuffle_wcorr_Zscore_val)}')

        _long_short_keys = ['long', 'short']

        total_n_shuffles_more_extreme_than_real_LSdict = {}

        for k in _long_short_keys:
            total_n_shuffles_more_extreme_than_real_LSdict[k] = np.array([total_n_shuffles_more_extreme_than_real[epoch_idx, decoder_idx] for epoch_idx, decoder_idx in enumerate(self.filtered_epochs_df[f'{k}_best_dir_decoder_IDX'].to_numpy())])
        ## END for k in _long_short_keys....

        _out_shuffle_wcorr_ZScore_LONG = np.array([_out_shuffle_wcorr_Zscore_val[epoch_idx, decoder_idx] for epoch_idx, decoder_idx in enumerate(self.filtered_epochs_df['long_best_dir_decoder_IDX'].to_numpy())]) # (n_epochs,)
        _out_shuffle_wcorr_ZScore_SHORT = np.array([_out_shuffle_wcorr_Zscore_val[epoch_idx, decoder_idx] for epoch_idx, decoder_idx in enumerate(self.filtered_epochs_df['short_best_dir_decoder_IDX'].to_numpy())]) # (n_epochs,)

        if debug_print:
            print(f'np.shape(_out_shuffle_wcorr_ZScore_LONG): {np.shape(_out_shuffle_wcorr_ZScore_LONG)}')
            print(f'np.shape(_out_shuffle_wcorr_ZScore_SHORT): {np.shape(_out_shuffle_wcorr_ZScore_SHORT)}')
            print(f'np.shape(_out_p): {np.shape(_out_p)}')

        total_n_shuffles_more_extreme_than_real_df: pd.DataFrame = pd.DataFrame(total_n_shuffles_more_extreme_than_real, columns=decoder_names)
        total_n_shuffles_more_extreme_than_real_dict = dict(zip(decoder_names, total_n_shuffles_more_extreme_than_real.T))

        _out_p_dict = dict(zip(decoder_names, _out_p.T))

        ## INPUTS: filtered_epochs_df

        # epoch_start_t = self.filtered_epochs_df['start'].to_numpy() # ripple start time
        return (_out_p, _out_p_dict), (_out_shuffle_wcorr_ZScore_LONG, _out_shuffle_wcorr_ZScore_SHORT), (total_n_shuffles_more_extreme_than_real_df, total_n_shuffles_more_extreme_than_real_dict), _out_shuffle_wcorr_arr


    def build_all_shuffles_dataframes(self, decoder_names: Optional[List[types.DecoderName]]=None):
        """ Builds two dataframes for plotting the WCorr results: one containing only the real wcorrs for each decoder, and another containing all of the shuffles
        
        wcorr_ripple_shuffle_all_df, all_shuffles_wcorr_df = wcorr_ripple_shuffle.build_all_shuffles_dataframes(decoder_names=deepcopy(self.track_templates.get_decoder_names()))
        
        """
        if decoder_names is None:
            if self.track_templates is not None:
                decoder_names = deepcopy(self.track_templates.get_decoder_names())
            else:
                decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
        (_out_p, _out_p_dict), (_out_shuffle_wcorr_ZScore_LONG, _out_shuffle_wcorr_ZScore_SHORT), (total_n_shuffles_more_extreme_than_real_df, total_n_shuffles_more_extreme_than_real_dict), all_shuffles_wcorr_array = self.post_compute(decoder_names=decoder_names)
        n_shuffles, n_epochs, n_decoders = np.shape(all_shuffles_wcorr_array) # (1202, 136, 4)
        n_total_elements: int = n_epochs * n_shuffles * n_decoders
        print(f'({n_shuffles = }, {n_epochs = }, {n_decoders = }); {n_total_elements = }')

        ## INPUTS: _out_wcorr_ZScore_LR_dict

        # total_n_shuffles_more_extreme_than_real_df.plot.scatter(x=np.arange(wcorr_ripple_shuffle.n_epochs), y
        x = np.arange(self.n_epochs)
        epoch_start_t = self.filtered_epochs_df['start'].to_numpy() # ripple start time

        ## OUTPUTS: _out_shuffle_wcorr_ZScore_LONG, _out_shuffle_wcorr_ZScore_SHORT
        # _col_names = ['long', 'short']
        real_z_wcorr_col_names = ['wcorr_z_long', 'wcorr_z_short']
        _out_wcorr_ZScore_LR_dict = dict(zip(real_z_wcorr_col_names, (_out_shuffle_wcorr_ZScore_LONG, _out_shuffle_wcorr_ZScore_SHORT)))
        wcorr_ZScore_real_LR_df: pd.DataFrame = pd.DataFrame({'start_t': epoch_start_t, **_out_wcorr_ZScore_LR_dict})
        # wcorr_ZScore_real_LR_df

        # _col_names = [*decoder_names]
        real_wcorr_col_names = [f"wcorr_{str(n)}" for n in decoder_names]
        real_decoder_ripple_wcorr_df: pd.DataFrame = pd.DataFrame(np.hstack([np.atleast_2d(epoch_start_t).T, self.real_decoder_ripple_weighted_corr_arr]), columns=['start_t', *real_wcorr_col_names])
        # real_decoder_ripple_wcorr_df


        # Create grid indices for epoch, shuffle, and decoder
        epoch_indices = np.repeat(np.arange(n_epochs), n_shuffles * n_decoders)
        shuffle_indices = np.tile(np.repeat(np.arange(n_shuffles), n_decoders), n_epochs)
        decoder_indices = np.tile(np.arange(n_decoders), n_shuffles * n_epochs)

        # Flatten the 3D NumPy array to a 1D array
        flat_array = all_shuffles_wcorr_array.flatten()

        # Create a DataFrame with all the required data
        all_shuffles_wcorr_df: pd.DataFrame = pd.DataFrame({
            'epoch_idx': epoch_indices,
            'shuffle_idx': shuffle_indices,
            'decoder_idx': decoder_indices,
            'shuffle_wcorr': flat_array
        })

        # all_shuffles_wcorr_df

        extra_real_metric_frames: List[pd.DataFrame] = []
        extra_zp_frames: List[pd.DataFrame] = []
        all_metric_stats: Dict[str, Tuple[NDArray, NDArray, NDArray]] = self.post_compute_all_metrics(decoder_names=decoder_names)
        if self.real_score_arrays:
            for metric_name, real_arr in self.real_score_arrays.items():
                if metric_name == 'wcorr':
                    continue
                if real_arr is None:
                    continue
                extra_col_names = [f"{metric_name}_{str(n)}" for n in decoder_names]
                extra_real_metric_frames.append(pd.DataFrame(np.asarray(real_arr), columns=extra_col_names))
                if metric_name in all_metric_stats:
                    p_arr, z_arr, n_more_extreme_arr = all_metric_stats[metric_name]
                    extra_zp_frames.append(pd.DataFrame(np.asarray(z_arr), columns=[f"{metric_name}_z_{str(n)}" for n in decoder_names]))
                    extra_zp_frames.append(pd.DataFrame(np.asarray(p_arr), columns=[f"{metric_name}_p_{str(n)}" for n in decoder_names]))
                    extra_zp_frames.append(pd.DataFrame(np.asarray(n_more_extreme_arr), columns=[f"{metric_name}_n_extreme_{str(n)}" for n in decoder_names]))
            ## END for metric_name, real_arr in self.real_score_arrays.items()....

        # Concatenate dataframes along columns
        concat_frames = [deepcopy(self.filtered_epochs_df), real_decoder_ripple_wcorr_df, wcorr_ZScore_real_LR_df, *extra_real_metric_frames, *extra_zp_frames]
        wcorr_ripple_shuffle_all_df: pd.DataFrame = pd.concat(concat_frames, axis=1)
        wcorr_ripple_shuffle_all_df = wcorr_ripple_shuffle_all_df.drop(columns=['start_t']) ## drop redundant column
        ## Drop rows missing critical data and then convert datatypes:
        wcorr_ripple_shuffle_all_df = wcorr_ripple_shuffle_all_df.dropna(subset=['start', 'stop'], how='any', inplace=False)
        wcorr_ripple_shuffle_all_df = wcorr_ripple_shuffle_all_df.dropna(subset=['wcorr_long_LR', 'wcorr_long_RL', 'wcorr_short_LR', 'wcorr_short_RL'], how='all', inplace=False)
        wcorr_ripple_shuffle_all_df = wcorr_ripple_shuffle_all_df.convert_dtypes()

        ## OUTPUTS: wcorr_ripple_shuffle_all_df, real_decoder_ripple_wcorr_df, wcorr_ZScore_real_LR_df, all_shuffles_wcorr_df
        # return wcorr_ripple_shuffle_all_df, real_decoder_ripple_wcorr_df, wcorr_ZScore_real_LR_df, all_shuffles_wcorr_df
        return wcorr_ripple_shuffle_all_df, all_shuffles_wcorr_df


    def build_all_shuffles_long_scores_dataframe(self, decoder_names: Optional[List[types.DecoderName]]=None) -> pd.DataFrame:
        """Long-format shuffle scores: metric, epoch_idx, shuffle_idx, decoder_idx, shuffle_value."""
        if decoder_names is None:
            decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
        frames: List[pd.DataFrame] = []
        metric_names: List[str] = []
        if (self.output_extracted_score_arrays_list is not None) and (len(self.output_extracted_score_arrays_list) > 0):
            metric_names = list(self.output_extracted_score_arrays_list[0].keys())
        elif (self.output_extracted_result_wcorrs_list is not None) and (len(self.output_extracted_result_wcorrs_list) > 0):
            metric_names = ['wcorr']
        for metric_name in metric_names:
            shuffle_stack = self._stack_shuffle_metric(metric_name)
            if shuffle_stack is None:
                continue
            n_shuffles, n_epochs, n_decoders = np.shape(shuffle_stack)
            epoch_indices = np.repeat(np.arange(n_epochs), n_shuffles * n_decoders)
            shuffle_indices = np.tile(np.repeat(np.arange(n_shuffles), n_decoders), n_epochs)
            decoder_indices = np.tile(np.arange(n_decoders), n_shuffles * n_epochs)
            frames.append(pd.DataFrame({
                'metric': metric_name,
                'epoch_idx': epoch_indices,
                'shuffle_idx': shuffle_indices,
                'decoder_idx': decoder_indices,
                'shuffle_value': shuffle_stack.flatten(),
            }))
        ## END for metric_name in metric_names....

        if len(frames) == 0:
            return pd.DataFrame(columns=['metric', 'epoch_idx', 'shuffle_idx', 'decoder_idx', 'shuffle_value'])
        return pd.concat(frames, axis=0, ignore_index=True)


    @classmethod
    def normalize_custom_suffix(cls, custom_suffix: Optional[str]) -> Optional[str]:
        """ Normalize a pipeline/filename custom_suffix to start with `_`, or None if empty. """
        if custom_suffix is None:
            return None
        s: str = str(custom_suffix).strip()
        if not s:
            return None
        if not s.startswith('_'):
            s = f'_{s}'
        return s


    def get_ripple_decoding_time_bin_size(self, curr_active_pipeline=None) -> Optional[float]:
        """ Ripple decoding time_bin_size from decode kwargs, stored real decode results, or pipeline params. """
        kwargs_tbin = (self.all_templates_decode_kwargs or {}).get('desired_ripple_decoding_time_bin_size', None)
        if kwargs_tbin is not None:
            return float(kwargs_tbin)

        result_dict = self.real_decoder_ripple_filter_epochs_decoder_result_dict or {}
        for a_result in result_dict.values():
            if a_result is None:
                continue
            tbin = getattr(a_result, 'decoding_time_bin_size', None)
            if (tbin is None) and isinstance(a_result, dict):
                tbin = a_result.get('decoding_time_bin_size', None)
            if tbin is not None:
                return float(tbin)
        ## END for a_result in result_dict.values()...

        pipeline = curr_active_pipeline if (curr_active_pipeline is not None) else self.curr_active_pipeline
        if pipeline is not None:
            from pyphoplacecellanalysis.General.Pipeline.NeuropyPipeline import try_get_decoding_time_bin_sizes_from_parameters
            all_params_dict = None
            if hasattr(pipeline, 'get_all_parameters'):
                try:
                    all_params_dict = pipeline.get_all_parameters()
                except Exception:
                    all_params_dict = None
            computation_config = getattr(getattr(pipeline, 'global_computation_results', None), 'computation_config', None)
            _laps_tbin, ripple_tbin = try_get_decoding_time_bin_sizes_from_parameters(all_params_dict=all_params_dict, computation_config=computation_config)
            if ripple_tbin is not None:
                return float(ripple_tbin)
        return None


    def build_full_custom_suffix(self, curr_active_pipeline=None, ripple_decoding_time_bin_size: Optional[float]=None, custom_suffix: Optional[str]=None) -> str:
        """ Pipeline `custom_suffix` plus `-tbin_XXms`. Raises if time_bin_size cannot be determined (never write unsuffixed shuffle pickles). """
        from pyphoplacecellanalysis.General.Pipeline.NeuropyPipeline import build_decoding_time_bin_size_filename_suffix

        pipeline = curr_active_pipeline if (curr_active_pipeline is not None) else self.curr_active_pipeline
        if custom_suffix is None:
            if pipeline is None:
                raise ValueError('build_full_custom_suffix requires custom_suffix or curr_active_pipeline')
            _filepaths, _filenames, custom_suffix = pipeline.get_custom_pipeline_filenames_from_parameters()
        full_custom_suffix: Optional[str] = self.normalize_custom_suffix(custom_suffix)
        if full_custom_suffix is None:
            raise ValueError('custom_suffix is empty; refusing to write unsuffixed shuffle pickle')

        if ripple_decoding_time_bin_size is None:
            ripple_decoding_time_bin_size = self.get_ripple_decoding_time_bin_size(curr_active_pipeline=pipeline)
        if ripple_decoding_time_bin_size is None:
            raise ValueError('ripple_decoding_time_bin_size could not be determined; refusing to write unsuffixed shuffle pickle')

        if ('-tbin_' in full_custom_suffix) or ('_tbin_' in full_custom_suffix):
            return full_custom_suffix

        tbin_suffix: str = build_decoding_time_bin_size_filename_suffix(ripple_decoding_time_bin_size=float(ripple_decoding_time_bin_size))
        if not tbin_suffix:
            raise ValueError(f'build_decoding_time_bin_size_filename_suffix returned empty for ripple_decoding_time_bin_size={ripple_decoding_time_bin_size}')
        return f"{full_custom_suffix}{tbin_suffix}"


    @classmethod
    def build_standalone_pickle_filename(cls, full_custom_suffix: str, n_completed_shuffles: int, data_name: str = DEFAULT_SHUFFLE_PICKLE_DATA_NAME, date_str: Optional[str] = None) -> str:
        """ `{YYYY-MM-DD_HHMMAM}{full_suffix}_{data_name}_{n_shuffles}.pkl` """
        from pyphocorehelpers.print_helpers import get_now_rounded_time_str

        if date_str is None:
            date_str = get_now_rounded_time_str()
        suffix: Optional[str] = cls.normalize_custom_suffix(full_custom_suffix)
        if suffix is None:
            raise ValueError('full_custom_suffix is empty; refusing to write unsuffixed shuffle pickle')
        return f'{date_str}{suffix}_{data_name}_{int(n_completed_shuffles)}.pkl'


    @classmethod
    def build_standalone_mat_filename(cls, full_custom_suffix: str, data_name: str = DEFAULT_STANDALONE_MAT_DATA_NAME, date_str: Optional[str] = None) -> str:
        """ `{YYYY-MM-DD_HHMMAM}{full_suffix}_{data_name}.mat` """
        from pyphocorehelpers.print_helpers import get_now_rounded_time_str

        if date_str is None:
            date_str = get_now_rounded_time_str()
        suffix: Optional[str] = cls.normalize_custom_suffix(full_custom_suffix)
        if suffix is None:
            raise ValueError('full_custom_suffix is empty; refusing to write unsuffixed shuffle mat')
        return f'{date_str}{suffix}_{data_name}.mat'


    def save_data(self, filepath, metadata: Optional[Dict]=None):
        """ saves the important results to pickle

        Payload (8-tuple; older pickles may omit trailing elements):
            (output_extracted_result_wcorrs_list,
             real_decoder_ripple_weighted_corr_arr,
             output_all_shuffles_decoded_results_list,
             all_shuffles_wcorr_array,
             real_decoder_ripple_filter_epochs_decoder_result_dict,
             output_extracted_score_arrays_list,
             real_score_arrays,
             metadata)

        Older layouts:
            3-tuple: (wcorrs_list, real_wcorr_arr, shuffle_decoded_list)
            4-tuple: above + all_shuffles_wcorr_array
            5-tuple: above + real_decoder_ripple_filter_epochs_decoder_result_dict
            7-tuple: above + score_arrays_list + real_score_arrays

        Examples:
            2024-05-31_1015AM_standalone_wcorr_ripple_shuffle_data_only_2615.pkl
            2024-05-31_0900AM_standalone_wcorr_ripple_shuffle_data_only_2615.pkl
            2026-10-29_1130AM_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-tbin_25ms_standalone_epoch_score_shuffle_data_only_700.pkl

        """
        from pyphoplacecellanalysis.General.Pipeline.Stages.Loading import saveData

        try:
            # all_shuffles_wcorr_array = self.get_all_shuffles_wcorr_array()
            if self.track_templates is not None:
                decoder_names = deepcopy(self.track_templates.get_decoder_names())
            else:
                decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
            (_out_p, _out_p_dict), (_out_shuffle_wcorr_ZScore_LONG, _out_shuffle_wcorr_ZScore_SHORT), (total_n_shuffles_more_extreme_than_real_df, total_n_shuffles_more_extreme_than_real_dict), all_shuffles_wcorr_array = self.post_compute(decoder_names=decoder_names)

        except (BaseException, AssertionError):
            all_shuffles_wcorr_array = []

        payload_metadata: Dict[str, Any] = {}
        if metadata is not None:
            payload_metadata.update(metadata)
        if 'ripple_decoding_time_bin_size' not in payload_metadata:
            payload_metadata['ripple_decoding_time_bin_size'] = self.get_ripple_decoding_time_bin_size()
        if 'n_shuffles' not in payload_metadata:
            payload_metadata['n_shuffles'] = self.n_completed_shuffles
        if 'data_name' not in payload_metadata:
            payload_metadata['data_name'] = DEFAULT_SHUFFLE_PICKLE_DATA_NAME
        if 'custom_suffix' not in payload_metadata:
            payload_metadata['custom_suffix'] = None
        if 'session' not in payload_metadata:
            payload_metadata['session'] = None

        saveData(filepath, (self.output_extracted_result_wcorrs_list, self.real_decoder_ripple_weighted_corr_arr, self.output_all_shuffles_decoded_results_list, all_shuffles_wcorr_array, self.real_decoder_ripple_filter_epochs_decoder_result_dict, self.output_extracted_score_arrays_list, self.real_score_arrays, payload_metadata))
        

    def save_data_mat(self, filepath, **additional_mat_elements):
        """ tries to export the wcorr_ripple_shuffle results to a .mat MATLAB file.
        Usage:

            standalone_mat_filename: str = DecodedEpochScoreShuffle.build_standalone_mat_filename(full_custom_suffix=full_custom_suffix, date_str=get_now_rounded_time_str())
            standalone_mat_filepath = curr_active_pipeline.get_output_path().joinpath(standalone_mat_filename).resolve()
            wcorr_ripple_shuffle.save_data_mat(filepath=standalone_mat_filepath, **{'session': curr_active_pipeline.get_session_context().to_dict()})
        """
        from scipy.io import savemat
        if isinstance(filepath, str):
            filepath = Path(filepath).resolve()

        print(f'saving .mat file to "{filepath}"...')
        all_shuffles_wcorr_array: NDArray = deepcopy(self.all_shuffles_wcorr_array)
        mat_dic = {"all_shuffles_wcorr_array": all_shuffles_wcorr_array, "n_epochs": self.n_epochs, **additional_mat_elements}
        savemat(filepath, mat_dic)
        # return mat_dic
        


    def ensure_all_shuffles_unique(self):
        """ ensures that only unique shuffles are included, dropping repeats
        
        Uses:
            self.all_shuffles_wcorr_array

        Updates:
            self.output_extracted_result_wcorrs_list
            self.output_all_shuffles_decoded_results_list
        """
        ## Get the unique shuffle rows:
        unique_all_shuffles_wcorr_array, unique_indices = np.unique(self.all_shuffles_wcorr_array, axis=0, return_index=True)
        if (self.output_extracted_result_wcorrs_list is not None) and (len(self.output_extracted_result_wcorrs_list) > 0):
            self.output_extracted_result_wcorrs_list = [self.output_extracted_result_wcorrs_list[i] for i in unique_indices]
            assert len(self.output_extracted_result_wcorrs_list) == len(unique_indices), f"len(wcorr_ripple_shuffle.output_extracted_result_wcorrs_list): {len(self.output_extracted_result_wcorrs_list)} != len(unique_indices): {len(unique_indices)}"
        if (self.output_extracted_score_arrays_list is not None) and (len(self.output_extracted_score_arrays_list) > 0):
            self.output_extracted_score_arrays_list = [self.output_extracted_score_arrays_list[i] for i in unique_indices]
        if self.enable_saving_entire_decoded_shuffle_result and (self.output_all_shuffles_decoded_results_list is not None) and (len(self.output_all_shuffles_decoded_results_list) > 0):
            self.output_all_shuffles_decoded_results_list = [self.output_all_shuffles_decoded_results_list[i] for i in unique_indices]

    
    def load_and_append_shuffle_data(self, filepath, expected_custom_suffix: Optional[str]=None):
        """ loads previously pickled shuffles ensuring no duplicate shuffles exist """
        from pyphoplacecellanalysis.General.Pipeline.Stages.Loading import loadData
        if isinstance(filepath, str):
            filepath = Path(filepath).resolve()
        assert filepath.exists(), f"filepath: '{filepath}' does not exist."
        try:
            loaded_output_extracted_result_wcorrs_list, loaded_real_decoder_ripple_weighted_corr_arr, loaded_output_all_shuffles_decoded_results_list, *loaded_results_list = loadData(filepath)
            # 8-tuple rest: [all_shuffles_wcorr_array, real_decode_dict, score_arrays_list, real_score_arrays, metadata]
            if (len(loaded_results_list) >= 5) and isinstance(loaded_results_list[4], dict):
                loaded_metadata = loaded_results_list[4]
                loaded_suffix = self.normalize_custom_suffix(loaded_metadata.get('custom_suffix'))
                expected_suffix = self.normalize_custom_suffix(expected_custom_suffix)
                if (expected_suffix is not None) and (loaded_suffix is not None) and (loaded_suffix != expected_suffix):
                    raise AssertionError(f"shuffle pickle custom_suffix mismatch for '{filepath}': loaded={loaded_suffix!r} expected={expected_suffix!r}")
            assert np.allclose(self.real_decoder_ripple_weighted_corr_arr, loaded_real_decoder_ripple_weighted_corr_arr, equal_nan=True), f"could not append shuffle results from loaded shuffle save at '{filepath}' because loaded_real_decoder_ripple_weighted_corr_arr != self.real_decoder_ripple_weighted_corr_arr\nloaded_real_decoder_ripple_weighted_corr_arr: {loaded_real_decoder_ripple_weighted_corr_arr}\nself.real_decoder_ripple_weighted_corr_arr: {self.real_decoder_ripple_weighted_corr_arr}\n"
            self.output_extracted_result_wcorrs_list.extend(loaded_output_extracted_result_wcorrs_list)
            if self.enable_saving_entire_decoded_shuffle_result:
                self.output_all_shuffles_decoded_results_list.extend(loaded_output_all_shuffles_decoded_results_list)
            # 4-tuple rest: [all_shuffles_wcorr_array]; 5-tuple rest: [all_shuffles_wcorr_array, real_decoder_ripple_filter_epochs_decoder_result_dict]
            # 7-tuple rest: [all_shuffles_wcorr_array, real_decode_dict, score_arrays_list, real_score_arrays]
            # 8-tuple rest: above + metadata dict
            if (len(loaded_results_list) >= 2) and (self.real_decoder_ripple_filter_epochs_decoder_result_dict is None) and (loaded_results_list[1] is not None):
                self.real_decoder_ripple_filter_epochs_decoder_result_dict = loaded_results_list[1]
            if (len(loaded_results_list) >= 3) and (loaded_results_list[2] is not None):
                self.output_extracted_score_arrays_list.extend(loaded_results_list[2])
            elif loaded_output_extracted_result_wcorrs_list:
                decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
                self.output_extracted_score_arrays_list.extend([{'wcorr': self._wcorr_df_dict_to_array(a_df_dict, decoder_names=decoder_names)} for a_df_dict in loaded_output_extracted_result_wcorrs_list])
            if (len(loaded_results_list) >= 4) and (loaded_results_list[3] is not None):
                loaded_real_score_arrays = loaded_results_list[3]
                if not self.real_score_arrays:
                    self.real_score_arrays = loaded_real_score_arrays
                else:
                    for metric_name, metric_arr in loaded_real_score_arrays.items():
                        if metric_name not in self.real_score_arrays:
                            self.real_score_arrays[metric_name] = metric_arr
                    ## END for metric_name, metric_arr in loaded_real_score_arrays.items()....
            ## #TODO 2024-06-04 03:37: - [ ] remove duplicates
            self.ensure_all_shuffles_unique()

        except (BaseException, AssertionError) as e:
            print(f'error: {e}')
            raise e


    @function_attributes(short_name=None, tags=['discover', 'files'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-07-09 04:43', related_items=[])
    def discover_load_and_append_shuffle_data_from_directory(self, save_directory, newer_than: Optional[datetime]=None, with_data_name: Optional[str]=None, with_custom_suffix: Optional[str]=None, curr_active_pipeline=None, debug_print=False):
        """ searches the save_directory for pickled shuffle results and attempts to sequentially load them.

        Strict: only files whose parsed `custom_suffix` exactly matches `with_custom_suffix` (including `-tbin_XXms`) are loaded.
        Legacy unsuffixed pickles are skipped.

        wcorr_ripple_shuffle.discover_load_and_append_shuffle_data_from_directory(save_directory=curr_active_pipeline.get_output_path().resolve())

        Usage:

            yesterday = datetime.now() - timedelta(days=1)
            # wcorr_ripple_shuffle.discover_load_and_append_shuffle_data_from_directory(save_directory=curr_active_pipeline.get_output_path().resolve(), debug_print=True)
            # wcorr_ripple_shuffle.discover_load_and_append_shuffle_data_from_directory(save_directory=curr_active_pipeline.get_output_path().resolve(), with_data_name='standalone_wcorr_ripple_shuffle_data_only', debug_print=True)
            wcorr_ripple_shuffle.discover_load_and_append_shuffle_data_from_directory(save_directory=curr_active_pipeline.get_output_path().resolve(), with_data_name='standalone_wcorr_ripple_shuffle_data_only', newer_than=yesterday, debug_print=True)


        """
        from pyphocorehelpers.Filesystem.path_helpers import discover_data_files
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import ExportedEpochScoreShufflesPickleFilenameParser

        if isinstance(save_directory, str):
            save_directory = Path(save_directory).resolve()
        assert save_directory.exists(), f"filepath: '{save_directory}' does not exist."

        if with_custom_suffix is None:
            with_custom_suffix = self.build_full_custom_suffix(curr_active_pipeline=curr_active_pipeline)
        expected_suffix: Optional[str] = self.normalize_custom_suffix(with_custom_suffix)
        if expected_suffix is None:
            raise ValueError('with_custom_suffix is empty; refusing to load unsuffixed shuffle pickles')

        found_pickle_paths = discover_data_files(basedir=save_directory , glob_pattern='*_wcorr_ripple_shuffle_data_*.pkl', recursive=True)
        found_pickle_paths.extend(discover_data_files(basedir=save_directory , glob_pattern='*_epoch_score_shuffle_data_*.pkl', recursive=True))
        found_pickle_paths = list(dict.fromkeys(found_pickle_paths))

        a_wcorr_filename_parser: ExportedEpochScoreShufflesPickleFilenameParser = ExportedEpochScoreShufflesPickleFilenameParser()

        # test_filenames = ["2024-06-04_0405AM_standalone_wcorr_ripple_shuffle_data_only_1206.pkl",
        #                   "2024-06-03_1035PM_standalone_wcorr_ripple_shuffle_data_only_1202.pkl",
        #                   "2024-05-30_0755PM_standalone_wcorr_ripple_shuffle_data_only_1200.pkl",
        # ]
        valid_filepaths = []
        parsed_metadata_dict = {}

        for a_filepath in found_pickle_paths:
            basename: str = str(a_filepath.stem)
            a_parsed_output_dict = a_wcorr_filename_parser.try_parse(basename)
            if a_parsed_output_dict is not None:
                ## best parser, stop here
                if debug_print:
                    print(f'got parsed output {a_wcorr_filename_parser} - result: {a_parsed_output_dict}, basename: {basename}')
                final_parsed_output_dict = a_parsed_output_dict

                should_add: bool = True

                if newer_than is not None:
                    # only include items newer than required date
                    if final_parsed_output_dict['export_datetime'] < newer_than:
                        should_add = False

                if with_data_name is not None:
                    # compare against the stem only (`standalone_epoch_score_shuffle_data_only` / legacy wcorr name)
                    if (with_data_name != final_parsed_output_dict['data_name']):
                        should_add = False
                        if debug_print:
                            print(f'skipping "{basename}": data_name {final_parsed_output_dict["data_name"]!r} != {with_data_name!r}')

                parsed_suffix = self.normalize_custom_suffix(final_parsed_output_dict.get('custom_suffix'))
                if parsed_suffix is None:
                    should_add = False
                    print(f'skipping "{basename}": missing custom_suffix (legacy unsuffixed pickle)')
                elif parsed_suffix != expected_suffix:
                    should_add = False
                    print(f'skipping "{basename}": custom_suffix {parsed_suffix!r} != expected {expected_suffix!r}')

                if should_add:
                    # a_valid_pkl_filepath = curr_active_pipeline.get_output_path().joinpath(a_filename).resolve()
                    a_valid_pkl_filepath = a_filepath.resolve()
                    assert a_valid_pkl_filepath.exists()
                    valid_filepaths.append(a_valid_pkl_filepath)
                    parsed_metadata_dict[a_valid_pkl_filepath] = final_parsed_output_dict
                    
            else:
                print(f'could not parse basename: {basename}')
        ## END for a_filepath in found_pickle_paths...

        for a_valid_filepath in valid_filepaths:
            self.load_and_append_shuffle_data(filepath=a_valid_filepath, expected_custom_suffix=expected_suffix)
        ## END for a_valid_filepath in valid_filepaths...

        print(f'wcorr_ripple_shuffle.n_completed_shuffles: {self.n_completed_shuffles}')
        return parsed_metadata_dict


    @classmethod
    def init_from_data_only_file(cls, filepath, curr_active_pipeline, track_templates=None, directional_decoders_epochs_decode_result=None, global_epoch_name=None):
        """ loads previously saved results from a pickle file to rebuild
        
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import WCorrShuffle

        wcorr_tool: WCorrShuffle = WCorrShuffle.init_from_data_only_file(filepath=filepath, curr_active_pipeline=curr_active_pipeline, track_templates=track_templates,
                                                directional_decoders_epochs_decode_result=directional_decoders_epochs_decode_result,
                                                global_epoch_name=global_epoch_name, filepath='temp22.pkl')
        
        """
        from pyphoplacecellanalysis.General.Pipeline.Stages.Loading import loadData

        loaded = loadData(filepath)
        assert isinstance(loaded, (tuple, list)) and (len(loaded) >= 3), f"unexpected pickle payload: type={type(loaded)}, len={getattr(loaded, '__len__', None)}"
        output_extracted_result_wcorrs_list = loaded[0]
        real_decoder_ripple_weighted_corr_arr = loaded[1]
        output_all_shuffles_decoded_results_list = loaded[2]
        # loaded[3] may be all_shuffles_wcorr_array (not needed to rebuild the object)
        real_decoder_ripple_filter_epochs_decoder_result_dict = loaded[4] if len(loaded) >= 5 else None
        output_extracted_score_arrays_list = loaded[5] if len(loaded) >= 6 else None
        real_score_arrays = loaded[6] if len(loaded) >= 7 else None
        _obj = cls.init_from_templates(curr_active_pipeline=curr_active_pipeline, track_templates=track_templates,
                                        directional_decoders_epochs_decode_result=directional_decoders_epochs_decode_result,
                                        global_epoch_name=global_epoch_name)
        _obj.output_extracted_result_wcorrs_list = output_extracted_result_wcorrs_list
        _obj.real_decoder_ripple_weighted_corr_arr = real_decoder_ripple_weighted_corr_arr
        _obj.output_all_shuffles_decoded_results_list = output_all_shuffles_decoded_results_list
        if real_decoder_ripple_filter_epochs_decoder_result_dict is not None:
            _obj.real_decoder_ripple_filter_epochs_decoder_result_dict = real_decoder_ripple_filter_epochs_decoder_result_dict
        if output_extracted_score_arrays_list is not None:
            _obj.output_extracted_score_arrays_list = output_extracted_score_arrays_list
        elif output_extracted_result_wcorrs_list:
            decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
            _obj.output_extracted_score_arrays_list = [{'wcorr': cls._wcorr_df_dict_to_array(a_df_dict, decoder_names=decoder_names)} for a_df_dict in output_extracted_result_wcorrs_list]
        if real_score_arrays is not None:
            _obj.real_score_arrays = real_score_arrays
        elif real_decoder_ripple_weighted_corr_arr is not None:
            _obj.real_score_arrays = {'wcorr': np.asarray(real_decoder_ripple_weighted_corr_arr)}
        return _obj


    ## For serialization/pickling:
    def __getstate__(self):
        # Copy the object's state from self.__dict__ which contains all our instance attributes. Always use the dict.copy() method to avoid modifying the original state.
        state = self.__dict__.copy()
        # Remove the unpicklable entries.
        _non_pickled_fields = ['curr_active_pipeline', 'track_templates']
        for a_non_pickleable_field in _non_pickled_fields:
            del state[a_non_pickleable_field]

        return state


    def __setstate__(self, state):
        # Restore instance attributes (i.e., _mapping and _keys_at_init).
        # For `VersionedResultMixin`
        self._VersionedResultMixin__setstate__(state)
        
        _non_pickled_field_restore_defaults = dict(zip(['curr_active_pipeline', 'track_templates'], [None, None]))
        for a_field_name, a_default_restore_value in _non_pickled_field_restore_defaults.items():
            if a_field_name not in state:
                state[a_field_name] = a_default_restore_value
        ## END for a_field_name, a_default_restore_value in _non_pickled_field_restore_defaults.items()....

        if 'real_score_arrays' not in state:
            state['real_score_arrays'] = {}
        if (state.get('real_decoder_ripple_weighted_corr_arr') is not None) and ('wcorr' not in state['real_score_arrays']):
            state['real_score_arrays']['wcorr'] = np.asarray(state['real_decoder_ripple_weighted_corr_arr'])
        if 'output_extracted_score_arrays_list' not in state:
            state['output_extracted_score_arrays_list'] = []
        if (not state['output_extracted_score_arrays_list']) and state.get('output_extracted_result_wcorrs_list'):
            decoder_names = deepcopy(DEFAULT_SHUFFLE_DECODER_NAMES)
            try:
                state['output_extracted_score_arrays_list'] = [{'wcorr': DecodedEpochScoreShuffle._wcorr_df_dict_to_array(a_df_dict, decoder_names=decoder_names)} for a_df_dict in state['output_extracted_result_wcorrs_list']]
            except Exception:
                state['output_extracted_score_arrays_list'] = []
        if 'enable_heuristic_shuffle_scoring' not in state:
            state['enable_heuristic_shuffle_scoring'] = True
        if 'enable_spatial_v2_shuffle_scoring' not in state:
            state['enable_spatial_v2_shuffle_scoring'] = True
        if 'enable_radon_shuffle_scoring' not in state:
            state['enable_radon_shuffle_scoring'] = False
        if 'enable_saving_entire_decoded_shuffle_result' not in state:
            state['enable_saving_entire_decoded_shuffle_result'] = False
        if 'enable_shuffle_component_timing' not in state:
            state['enable_shuffle_component_timing'] = True
        if 'last_shuffle_component_timings' not in state:
            state['last_shuffle_component_timings'] = None
        if 'result_version' not in state:
            state['result_version'] = '2026.10.26_0'

        self.__dict__.update(state)
        # # Call the superclass __init__() (from https://stackoverflow.com/a/48325758)
        # super(DecodedEpochScoreShuffle, self).__init__() # from


    ## Plotting
    def plot_histogram_figure(self, a_decoder_idx: int = 0, selected_epoch_index: int = 0):
        """
        
        
        """
        from pyphoplacecellanalysis.Pho2D.statistics_plotting_helpers import plot_histogram_for_z_scores
        import matplotlib.pyplot as plt

        ## Get all shuffles for a single epoch:
        ## INPUTS: all_shuffles_wcorr_array, a_decoder_idx, selected_epoch_index

        ## start with one decoder:
        # a_decoder_name: types.DecoderName = 'long_LR'
        
        # _single_epoch_all_shuffles_wcorr_arr = _out_shuffle_wcorr_arr[:, selected_epoch_index]
        _single_epoch_all_shuffles_wcorr_arr = self.all_shuffles_wcorr_array[:, selected_epoch_index, a_decoder_idx]
        print(f'np.shape(_single_epoch_all_shuffles_wcorr_arr): {np.shape(_single_epoch_all_shuffles_wcorr_arr)}') # (n_shuffles, )

        _single_epoch_real_wcorr: float = self.real_decoder_ripple_weighted_corr_arr[selected_epoch_index, a_decoder_idx]

        a_single_decoder_epoch_z_scored_values: NDArray = self.compute_z_transformed_scores(_single_epoch_all_shuffles_wcorr_arr)
        a_single_decoder_epoch_z_score: float = self.compute_z_score(_single_epoch_all_shuffles_wcorr_arr, _single_epoch_real_wcorr)
        print(f'a_single_decoder_epoch_z_score: {a_single_decoder_epoch_z_score}')
        fig = plt.figure(num=f"histogram_for_z_scores - decoder[{a_decoder_idx}], epoch[{selected_epoch_index}]")
        # List of z-scored values
        z_scores = a_single_decoder_epoch_z_scored_values
        plot_histogram_for_z_scores(z_scores, title_suffix=f': decoder[{a_decoder_idx}], epoch[{selected_epoch_index}]')
        plt.axvline(a_single_decoder_epoch_z_score, color='red', linestyle='--', linewidth=2, label='Actual Value')
        return fig


    @function_attributes(short_name=None, tags=['export', 'csv'], input_requires=['global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz', 'global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values'], output_provides=['*-(ripple_wcorr_shuffle_all_df)*.csv'], uses=[], used_by=[], creation_date='2024-07-12 05:12', related_items=[])
    def export_csvs(self, parent_output_path: Path, active_context: IdentifyingContext, session_name: str, curr_active_pipeline=None, custom_export_df_to_csv_fn=None, **additional_selections_context):
        """ export as separate .csv files. 


        Usage:
            active_context = curr_active_pipeline.get_session_context()
            session_ctxt_key:str = active_context.get_description(separator='|', subset_includelist=IdentifyingContext._get_session_context_keys())
            session_name: str = curr_active_pipeline.session_name
            export_files_dict = wcorr_ripple_shuffle.export_csvs(parent_output_path=collected_outputs_path.resolve(), active_context=active_context, session_name=session_name, curr_active_pipeline=curr_active_pipeline)
            export_files_dict

        """

        if (self.curr_active_pipeline is None):
            if (curr_active_pipeline is None):
                raise NotImplementedError(f"cannot compute because self.curr_active_pipeline is missing and no curr_active_pipeline were provided as kwargs!")
            else:
                # non-None pipeline passed in, use for self
                self.curr_active_pipeline = curr_active_pipeline
        
        if (self.track_templates is None) or isinstance(self.track_templates, dict):
            ## recover them from `curr_active_pipeline`
            if self.curr_active_pipeline is not None:
                directional_laps_results: DirectionalLapsResult = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps'] # used to get track_templates
                rank_order_results = curr_active_pipeline.global_computation_results.computed_data.get('RankOrder', None)
                if rank_order_results is not None:
                    minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
                    included_qclu_values: List[int] = rank_order_results.included_qclu_values
                else:        
                    ## get from parameters:
                    minimum_inclusion_fr_Hz: float = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
                    included_qclu_values: List[int] = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values
                
                track_templates: TrackTemplates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values)
                self.track_templates = deepcopy(track_templates)
            else:
                raise NotImplementedError(f"cannot compute because self.track_templates is missing and no track_templates were provided as kwargs!")

        assert ((self.curr_active_pipeline is not None) and  (self.track_templates is not None))

        from pyphocorehelpers.print_helpers import get_now_rounded_time_str
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DecoderDecodedEpochsResult

        wcorr_ripple_shuffle_all_df, all_shuffles_wcorr_df = self.build_all_shuffles_dataframes(decoder_names=deepcopy(self.track_templates.get_decoder_names()))

        if 'ripple_start_t' not in wcorr_ripple_shuffle_all_df.columns:
            wcorr_ripple_shuffle_all_df['ripple_start_t'] = wcorr_ripple_shuffle_all_df['start'].copy()
        wcorr_ripple_shuffle_all_df['export_date'] = get_now_rounded_time_str()

        decoder_user_selected_epoch_times_dict, any_good_selected_epoch_times = DecoderDecodedEpochsResult.load_user_selected_epoch_times(self.curr_active_pipeline, track_templates=self.track_templates, **additional_selections_context)
        _, _, global_epoch_name = self.curr_active_pipeline.find_LongShortGlobal_epoch_names()
        earliest_delta_aligned_t_start, t_delta, latest_delta_aligned_t_end = self.curr_active_pipeline.find_LongShortDelta_times()

        ## 2024-06-28 - pulls ripple epochs automationally. Not good.
        filtered_epochs_df, active_spikes_df = filter_and_update_epochs_and_spikes(self.curr_active_pipeline, global_epoch_name, self.track_templates, epoch_id_key_name='ripple_epoch_id', no_interval_fill_value=-1)
        filtered_valid_epoch_times = filtered_epochs_df[['start', 'stop']].to_numpy()

        all_shuffles_scores_df: pd.DataFrame = self.build_all_shuffles_long_scores_dataframe(decoder_names=deepcopy(self.track_templates.get_decoder_names()))
        export_df_dict = {'ripple_EpochScoreShuffle_df': wcorr_ripple_shuffle_all_df}
        if (all_shuffles_scores_df is not None) and (len(all_shuffles_scores_df) > 0):
            export_df_dict['ripple_EpochScoreShuffle_ByShuffle_df'] = all_shuffles_scores_df
        desired_ripple_decoding_time_bin_size: float = self.all_templates_decode_kwargs['desired_ripple_decoding_time_bin_size']
        print(f'{desired_ripple_decoding_time_bin_size = }')

        export_files_dict = DecoderDecodedEpochsResult._perform_export_dfs_dict_to_csvs(export_df_dict, parent_output_path=parent_output_path.resolve(), active_context=active_context, session_name=session_name,
                                                                    tbin_values_dict={'laps': None, 'ripple': desired_ripple_decoding_time_bin_size},
                                                                    curr_session_t_delta=t_delta, 
                                                                    user_annotation_selections={'ripple': any_good_selected_epoch_times},
                                                                    valid_epochs_selections={'ripple': filtered_valid_epoch_times},
                                                                    custom_export_df_to_csv_fn=custom_export_df_to_csv_fn,                                                                    
                                                                    )
        # export_files_dict # {'ripple_wcorr_shuffle_all_df': WindowsPath('K:/scratch/collected_outputs/2024-06-04_0820AM-kdiba_gor01_one_2006-6-09_1-22-43-(ripple_wcorr_shuffle_all_df)_tbin-0.025.csv')}

        return export_files_dict


WCorrShuffle = DecodedEpochScoreShuffle


@define(slots=False, repr=False, eq=False)
class SequenceBasedComputationsContainer(ComputedResult):
    """ Holds the result from a single rank-ordering (odd/even) comparison between odd/even


    Usage:

        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import WCorrShuffle, SequenceBasedComputationsContainer

        wcorr_shuffle_results: SequenceBasedComputationsContainer = curr_active_pipeline.global_computation_results.computed_data.get('SequenceBased', None)
        if wcorr_shuffle_results is not None:    
            wcorr_ripple_shuffle: WCorrShuffle = wcorr_shuffle_results.wcorr_ripple_shuffle
            print(f'wcorr_ripple_shuffle.n_completed_shuffles: {wcorr_ripple_shuffle.n_completed_shuffles}')
        else:
            print(f'SequenceBased is not computed.')
            
    """
    _VersionedResultMixin_version: str = "2024.05.27_0" # to be updated in your IMPLEMENTOR to indicate its version
    
    wcorr_ripple_shuffle: Optional[DecodedEpochScoreShuffle] = serialized_field(default=None, repr=False)

    @property
    def ripple_score_shuffle(self) -> Optional[DecodedEpochScoreShuffle]:
        """Preferred name for `wcorr_ripple_shuffle`."""
        return self.wcorr_ripple_shuffle

    @ripple_score_shuffle.setter
    def ripple_score_shuffle(self, value: Optional[DecodedEpochScoreShuffle]):
        self.wcorr_ripple_shuffle = value
    # RL_ripple: Optional[RankOrderResult] = serialized_field(default=None, repr=False)
    # LR_laps: Optional[RankOrderResult] = serialized_field(default=None, repr=False)
    # RL_laps: Optional[RankOrderResult] = serialized_field(default=None, repr=False)

    # ripple_most_likely_result_tuple: Optional[DirectionalRankOrderResult] = serialized_field(default=None, repr=False)
    # laps_most_likely_result_tuple: Optional[DirectionalRankOrderResult] = serialized_field(default=None, repr=False)

    # ripple_combined_epoch_stats_df: Optional[pd.DataFrame] = serialized_field(default=None, repr=False)
    # ripple_new_output_tuple: Optional[Tuple] = non_serialized_field(default=None, repr=False)
    # # ripple_n_valid_shuffles: Optional[int] = serialized_attribute_field(default=None, repr=False)

    # laps_combined_epoch_stats_df: Optional[pd.DataFrame] = serialized_field(default=None, repr=False)
    # laps_new_output_tuple: Optional[Tuple] = non_serialized_field(default=None, repr=False)

    # minimum_inclusion_fr_Hz: float = serialized_attribute_field(default=2.0, repr=True)
    # included_qclu_values: Optional[List] = serialized_attribute_field(default=None, repr=True)


    # Utility Methods ____________________________________________________________________________________________________ #

    # def to_dict(self) -> Dict:
    #     # return asdict(self, filter=attrs.filters.exclude((self.__attrs_attrs__.is_global))) #  'is_global'
    #     return {k:v for k, v in self.__dict__.items() if k not in ['is_global']}
    
    # def to_hdf(self, file_path, key: str, debug_print=False, enable_hdf_testing_mode:bool=False, **kwargs):
    #     """ Saves the object to key in the hdf5 file specified by file_path
    #     enable_hdf_testing_mode: bool - default False - if True, errors are not thrown for the first field that cannot be serialized, and instead all are attempted to see which ones work.


    #     Usage:
    #         hdf5_output_path: Path = curr_active_pipeline.get_output_path().joinpath('test_data.h5')
    #         _pfnd_obj: PfND = long_one_step_decoder_1D.pf
    #         _pfnd_obj.to_hdf(hdf5_output_path, key='test_pfnd')
    #     """
    #     super().to_hdf(file_path, key=key, debug_print=debug_print, enable_hdf_testing_mode=enable_hdf_testing_mode, **kwargs)
    #     # handle custom properties here

    def __setstate__(self, state):
        # Restore instance attributes

        # For `VersionedResultMixin`
        self._VersionedResultMixin__setstate__(state)

        if ('wcorr_ripple_shuffle' not in state) and ('ripple_score_shuffle' in state):
            state['wcorr_ripple_shuffle'] = state.pop('ripple_score_shuffle')

        self.__dict__.update(state)




def validate_has_sequence_based_results(curr_active_pipeline, computation_filter_name='maze', minimum_inclusion_fr_Hz:Optional[float]=None):
    """ Returns True if the pipeline has a valid RankOrder results set of the latest version

    TODO: make sure minimum can be passed. Actually, can get it from the pipeline.

    """
    # Unpacking:
    seq_results: SequenceBasedComputationsContainer = curr_active_pipeline.global_computation_results.computed_data['SequenceBased']
    if seq_results is None:
        return False
    
    wcorr_ripple_shuffle: DecodedEpochScoreShuffle = seq_results.wcorr_ripple_shuffle
    if wcorr_ripple_shuffle is None:
        return False
    return True



class SequenceBasedComputationsGlobalComputationFunctions(AllFunctionEnumeratingMixin, metaclass=ComputationFunctionRegistryHolder):
    """ functions related to sequence-based decoding computations. """
    _computationGroupName = 'sequence_based'
    _computationGlobalResultGroupName = 'SequenceBased'
    _computationPrecidence = 1005
    _is_global = True

    @function_attributes(short_name='epoch_score_shuffle_analysis', tags=['directional_pf', 'laps', 'wcorr', 'heuristic', 'session', 'pf1D'],
                        input_requires=['DirectionalLaps', 'RankOrder', 'global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz', 'global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values'], output_provides=['SequenceBased'], uses=['SequenceBasedComputationsContainer', 'DecodedEpochScoreShuffle'], used_by=[], creation_date='2024-05-27 14:31', related_items=[],
        requires_global_keys=['DirectionalLaps', 'DirectionalMergedDecoders', 'RankOrder', 'DirectionalDecodersEpochsEvaluations'], provides_global_keys=['SequenceBased'],
        validate_computation_test=validate_has_sequence_based_results, is_global=True)
    def perform_epoch_score_shuffle_analysis(owning_pipeline_reference, global_computation_results, computation_results, active_configs, include_includelist=None, debug_print=False, num_shuffles:int=1024, drop_previous_result_and_compute_fresh:bool=False, enable_heuristic_shuffle_scoring: bool=True, enable_radon_shuffle_scoring: bool=True, enable_spatial_v2_shuffle_scoring: bool=True):
        """Performs cell-identity shuffles and scores decoded ripple epochs (wcorr, spearman, pearsonr, heuristics, SpatialSubsequenceExtraction v2 `ss2_*`, optional radon; shuffle radon uses n_jobs=1 / nlines=1024).

        Requires:
            ['sess']

        Provides:
            global_computation_results.computed_data['SequenceBased']
                ['SequenceBased'].ripple_score_shuffle / .wcorr_ripple_shuffle


        """
        if include_includelist is not None:
            print(f'WARN: perform_epoch_score_shuffle_analysis(...): include_includelist: {include_includelist} is specified but include_includelist is currently ignored! Continuing with defaults.')

        print(f'perform_epoch_score_shuffle_analysis(..., num_shuffles={num_shuffles}, enable_heuristic_shuffle_scoring={enable_heuristic_shuffle_scoring}, enable_radon_shuffle_scoring={enable_radon_shuffle_scoring}, enable_spatial_v2_shuffle_scoring={enable_spatial_v2_shuffle_scoring})')

        # Needs to store the parameters
        # num_shuffles:int=1000
        # minimum_inclusion_fr_Hz:float=12.0
        # included_qclu_values=[1,2]

        if drop_previous_result_and_compute_fresh:
            removed_sequence_based_result = global_computation_results.computed_data.pop('SequenceBased', None)
            if removed_sequence_based_result is not None:
                print(f'removed previous "SequenceBased" result and computing fresh since `drop_previous_result_and_compute_fresh == True`')


        if ('SequenceBased' not in global_computation_results.computed_data) or (not hasattr(global_computation_results.computed_data, 'SequenceBased')):
            # initialize
            global_computation_results.computed_data['SequenceBased'] = SequenceBasedComputationsContainer(wcorr_ripple_shuffle=None, is_global=True)

        # global_computation_results.computed_data['SequenceBased'].included_qclu_values = included_qclu_values
        if (not hasattr(global_computation_results.computed_data['SequenceBased'], 'wcorr_ripple_shuffle') or (global_computation_results.computed_data['SequenceBased'].wcorr_ripple_shuffle is None)):
            # initialize a new wcorr result            
            wcorr_tool: DecodedEpochScoreShuffle = DecodedEpochScoreShuffle.init_from_templates(curr_active_pipeline=owning_pipeline_reference, enable_saving_entire_decoded_shuffle_result=False)
            wcorr_tool.enable_heuristic_shuffle_scoring = enable_heuristic_shuffle_scoring
            wcorr_tool.enable_radon_shuffle_scoring = enable_radon_shuffle_scoring
            wcorr_tool.enable_spatial_v2_shuffle_scoring = enable_spatial_v2_shuffle_scoring
            global_computation_results.computed_data['SequenceBased'].wcorr_ripple_shuffle = wcorr_tool
        else:
            ## get the existing one:
            wcorr_tool = global_computation_results.computed_data['SequenceBased'].wcorr_ripple_shuffle
            wcorr_tool.enable_heuristic_shuffle_scoring = enable_heuristic_shuffle_scoring
            wcorr_tool.enable_radon_shuffle_scoring = enable_radon_shuffle_scoring
            wcorr_tool.enable_spatial_v2_shuffle_scoring = enable_spatial_v2_shuffle_scoring
        

        n_completed_shuffles: int = wcorr_tool.n_completed_shuffles

        if n_completed_shuffles < num_shuffles:   
            print(f'n_prev_completed_shuffles: {n_completed_shuffles}.')
            print(f'needed num_shuffles: {num_shuffles}.')
            desired_new_num_shuffles: int = max((num_shuffles - wcorr_tool.n_completed_shuffles), 0)
            print(f'need desired_new_num_shuffles: {desired_new_num_shuffles} more shuffles.')
            ## add some more shuffles to it:
            wcorr_tool.compute_shuffles(num_shuffles=desired_new_num_shuffles, curr_active_pipeline=owning_pipeline_reference, enable_heuristic_shuffle_scoring=enable_heuristic_shuffle_scoring, enable_radon_shuffle_scoring=enable_radon_shuffle_scoring, enable_spatial_v2_shuffle_scoring=enable_spatial_v2_shuffle_scoring)

        # (_out_p, _out_p_dict), (_out_shuffle_wcorr_ZScore_LONG, _out_shuffle_wcorr_ZScore_SHORT), (total_n_shuffles_more_extreme_than_real_df, total_n_shuffles_more_extreme_than_real_dict) = wcorr_tool.post_compute(debug_print=False)
        # wcorr_tool.save_data(filepath='temp100.pkl')

        global_computation_results.computed_data['SequenceBased'].wcorr_ripple_shuffle = wcorr_tool
        

        """ Usage:
        
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import WCorrShuffle, SequenceBasedComputationsContainer

        wcorr_shuffle_results: SequenceBasedComputationsContainer = curr_active_pipeline.global_computation_results.computed_data.get('SequenceBased', None)
        if wcorr_shuffle_results is not None:    
            wcorr_ripple_shuffle: WCorrShuffle = wcorr_shuffle_results.wcorr_ripple_shuffle
            print(f'wcorr_ripple_shuffle.n_completed_shuffles: {wcorr_ripple_shuffle.n_completed_shuffles}')
        else:
            print(f'SequenceBased is not computed.')
            
        """
        return global_computation_results


    @function_attributes(short_name='wcorr_shuffle_analysis', tags=['directional_pf', 'laps', 'wcorr', 'session', 'pf1D', 'compat'],
                        input_requires=['DirectionalLaps', 'RankOrder', 'global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz', 'global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values'], output_provides=['SequenceBased'], uses=['SequenceBasedComputationsContainer', 'DecodedEpochScoreShuffle'], used_by=[], creation_date='2024-05-27 14:31', related_items=[],
        requires_global_keys=['DirectionalLaps', 'DirectionalMergedDecoders', 'RankOrder', 'DirectionalDecodersEpochsEvaluations'], provides_global_keys=['SequenceBased'],
        validate_computation_test=validate_has_sequence_based_results, is_global=True)
    def perform_wcorr_shuffle_analysis(owning_pipeline_reference, global_computation_results, computation_results, active_configs, include_includelist=None, debug_print=False, num_shuffles:int=1024, drop_previous_result_and_compute_fresh:bool=False, enable_heuristic_shuffle_scoring: bool=True, enable_radon_shuffle_scoring: bool=True, enable_spatial_v2_shuffle_scoring: bool=True):
        """Compat wrapper for `perform_epoch_score_shuffle_analysis`."""
        return SequenceBasedComputationsGlobalComputationFunctions.perform_epoch_score_shuffle_analysis(owning_pipeline_reference, global_computation_results, computation_results, active_configs, include_includelist=include_includelist, debug_print=debug_print, num_shuffles=num_shuffles, drop_previous_result_and_compute_fresh=drop_previous_result_and_compute_fresh, enable_heuristic_shuffle_scoring=enable_heuristic_shuffle_scoring, enable_radon_shuffle_scoring=enable_radon_shuffle_scoring, enable_spatial_v2_shuffle_scoring=enable_spatial_v2_shuffle_scoring)


    @function_attributes(short_name='temporal_sequentiality_measures', tags=['NOT-FINISHED', 'NOT-TESTED'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-12-24 12:34', related_items=[])
    @classmethod
    def compute_temporal_sequentiality_measures(cls, self, alpha_epoch_masks: NDArray[ND.Shape["N_X_BINS, N_Y_BINS, N_T_BINS"], np.bool_], epoch_promenence_tuples: List[Tuple[NDArray, NDArray, NDArray]], 
            xbin_centers: NDArray[ND.Shape["N_X_BINS"], np.floating], ybin_centers: NDArray[ND.Shape["N_Y_BINS"], np.floating],
            computation_measure_name: str = 'temporal_sequentiality', min_val_epsilon: float = 1e-9, enable_debug_outputs:bool=False) -> Dict[str, NDArray]:
        """Compute temporal sequentiality measures from spatial masks and peak locations.
        
        This function computes measures of temporal sequentiality in spatial-temporal data by:
        1. Computing mask overlap (Jaccard index) between subsequent time bins after dilation
        2. Computing change vectors between subsequent peak locations
        3. Computing direction change angles between subsequent change vectors
        
        Args:
            alpha_epoch_masks: 3D boolean array (n_x_bins, n_y_bins, n_t_bins) - prominence masks for each time bin
            epoch_promenence_tuples: List of tuples, each containing (peak_coords, prominences, peak_heights) for each time bin
            xbin_centers: 1D array of x-bin center coordinates (for converting bin space to cm space)
            ybin_centers: 1D array of y-bin center coordinates (for converting bin space to cm space)
            computation_measure_name: Optional string (default: 'temporal_sequentiality') for naming the output keys
            
        Returns:
            Dictionary containing:
                - f"{computation_measure_name}_mask_overlap": Sequentiality mask overlap (Jaccard index) between subsequent time bins
                - f"{computation_measure_name}_peak_change_vector_bin_space": Change vectors in bin space
                - f"{computation_measure_name}_peak_change_vector_cm_space": Change vectors in cm space
                - f"{computation_measure_name}_peak_change_vector_magnitude": Magnitude of change vectors
                - f"{computation_measure_name}_direction_change_angle_rad": Direction change angles in radians
                - f"{computation_measure_name}_direction_change_angle_deg": Direction change angles in degrees
        """
        from scipy.spatial.distance import cdist
        from scipy.optimize import linear_sum_assignment
        from scipy.ndimage import center_of_mass
        from pyphoplacecellanalysis.External.peak_prominence2d import PeakPromenence

        def safe_nanmax(arr):
            try:
                if arr.size == 0:
                    return np.nan
                return np.nanmax(arr)
            except (ValueError, AttributeError):
                return np.nan

        ## INPUTS: gaussian_volume
        self.locality_measures_dict_dict = {}
        self.temporal_sequentiality_dict_dict = {}
        self.debugging_dict_dict = {}
        
        # for an_epoch_idx, (an_epoch_name, a_plotter) in enumerate(sync_plotters.items()):
        for an_epoch_idx, an_epoch_name in enumerate(self.epoch_names):
            ## "epoch" in the loop variables refers to only the session.paradigm epochs, like ['roam', 'sprinkle']
            self.locality_measures_dict_dict[an_epoch_name] = {} ## empty
            self.debugging_dict_dict[an_epoch_name] = {}            
            self.temporal_sequentiality_dict_dict[an_epoch_name] = {}

            a_p_x_given_n = self.p_x_given_n_dict[an_epoch_name]

            ## compute the locality:
            num_timestamps: int = self.gaussian_volume.shape[-1]
            
            
            # self.decoding_meas_pos_locality_measure_dict[an_epoch_name] = np.array([_subfn_calculate_spatial_emd(self.gaussian_volume[:, :, a_timestamp_idx], a_p_x_given_n[:, :, a_timestamp_idx]) for a_timestamp_idx in np.arange(num_timestamps)])

            # ==================================================================================================================================================================================================================================================================================== #
            # do all computation measures                                                                                                                                                                                                                                                          #
            # ==================================================================================================================================================================================================================================================================================== #

            ## do all computation measures
            a_computation_measure_name: str = 'peak_prom'
            print(f'\tcomputing: "{a_computation_measure_name}"...')
            ## above a certain promence ideally:
            # alpha: float = 0.8 # above 85% of the peak height of the centeral peak
            # alpha_list = [0.5, 0.8]
            alpha_list = [0.8]
            epoch_promenence_tuples, epoch_masks_list = PeakPromenence.compute_2d_dt_posterior_peak_promenences(a_p_x_given_n=a_p_x_given_n, alpha=alpha_list) # (103948, 1, 41, 63)
            epoch_masks_dict = dict(zip(alpha_list, epoch_masks_list))            
            a_high_alpha: float = alpha_list[-1]
            an_alpha_epoch_masks: NDArray = epoch_masks_dict[a_high_alpha] ## get the high mask
            # an_alpha_epoch_masks = np.stack(an_alpha_epoch_masks, axis=-1) # (5, 41, 63) - (n_x_bins, n_y_bins, n_t_bins)
            assert np.shape(an_alpha_epoch_masks) == np.shape(a_p_x_given_n)
            
            if enable_debug_outputs:
                self.debugging_dict_dict[an_epoch_name]['peak_prom_promenence_tuples'] = epoch_promenence_tuples
                # self.debugging_dict_dict[an_epoch_name]['peak_prom_masks'] = an_alpha_epoch_masks
                self.debugging_dict_dict[an_epoch_name]['peak_prom_masks_dict'] = epoch_masks_dict
                # self.debugging_dict_dict[an_epoch_name]['peak_prom_masks_dict'] = epoch_masks_dict
                # self.debugging_dict_dict[an_epoch_name]['peak_prom_product'] = epoch_masks
                
            try:
                all_t_bin_peak_heights: NDArray = np.array([safe_nanmax(peak_heights) for (peak_coords, prominences, peak_heights) in epoch_promenence_tuples])
                if enable_debug_outputs:
                    self.debugging_dict_dict[an_epoch_name]['all_t_bin_peak_heights'] = all_t_bin_peak_heights

            except (ValueError, AttributeError) as e:
                print(f'error computing `all_t_bin_peak_heights`: {e}. skipping.')
            except Exception as e:
                raise e


            from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.PredictiveDecodingComputations import SparseGaussianVolume
            if isinstance(self.gaussian_volume, SparseGaussianVolume):
                self.locality_measures_dict_dict[an_epoch_name][a_computation_measure_name] = self.gaussian_volume.multiply_mask_threshold_to_int(an_alpha_epoch_masks, min_val_epsilon)
            else:
                self.locality_measures_dict_dict[an_epoch_name][a_computation_measure_name] = ((self.gaussian_volume * an_alpha_epoch_masks) > min_val_epsilon).astype(int)
            # self.locality_measures_dict_dict[an_epoch_name][f"{a_computation_measure_name}_score"] = [(np.nansum(np.stack(an_epoch_mask, axis=-1), axis=(0, 1))/self.n_total_pos_bins) for an_epoch_idx, an_epoch_mask in enumerate(all_epochs_masks)]
            self.locality_measures_dict_dict[an_epoch_name][f"{a_computation_measure_name}_num_bins"] = np.nansum(an_alpha_epoch_masks, axis=(0, 1))
            # self.locality_measures_dict_dict[an_epoch_name][f"{a_computation_measure_name}_score"] = (np.nansum(an_alpha_epoch_masks, axis=(0, 1))/float(self.n_total_pos_bins))

            ## ⚓ Decoded 2D Posterior Specificity - Metrics using the promenence mask

            ## Focality/Diffusivity: Number of bins in in the 90% promenence mask over the total number of bins --> [0.0, 1.0]
                ## definitionally the 90% promenance mask bins must be together/contiguous spatially, as outliers are considered different peaks.
            self.locality_measures_dict_dict[an_epoch_name][f"{a_computation_measure_name}_Focality"] = (np.nansum(an_alpha_epoch_masks, axis=(0, 1))/float(self.n_total_pos_bins))

            ## Sharpness/Peakiness: Number of bins in the 90% promenence mask over the number of bins exceeding 90% of the promenence peak height -- specifically looks at the area of the mean peak compared to the off-peak non-contiguous areas of similar heights
            # self.locality_measures_dict_dict[an_epoch_name][f"{a_computation_measure_name}_Peakiness"] = np.nansum(an_alpha_epoch_masks, axis=(0, 1)) / np.array([np.nansum((a_p_x_given_n[:, :, i] >= (a_peak_height * alpha_list[-1])), axis=(0, 1)) for i, a_peak_height in enumerate(all_t_bin_peak_heights)])
            self.locality_measures_dict_dict[an_epoch_name][f"{a_computation_measure_name}_Peakiness"] = np.nansum(an_alpha_epoch_masks, axis=(0, 1)) / np.array([np.nansum((a_p_x_given_n[:, :, i] >= (a_peak_height * alpha_list[-1])), axis=(0, 1)) if not np.isnan(a_peak_height) else np.nan for i, a_peak_height in enumerate(all_t_bin_peak_heights)])

            try:
                ## Modality: The count of detected peaks exceeding a certain promenence -- e.g. 1 if unimodal, 2 if bimodal, ..., N if multi-modal. 
                all_t_bin_num_peaks: NDArray = np.array([len(peak_heights) for (peak_coords, prominences, peak_heights) in epoch_promenence_tuples])

                self.locality_measures_dict_dict[an_epoch_name][f"{a_computation_measure_name}_num_peaks"] = all_t_bin_num_peaks

            except (ValueError, AttributeError) as e:
                print(f'error computing `all_t_bin_num_peaks`: {e}. skipping.')
            except Exception as e:
                raise e

            num_t_bins = alpha_epoch_masks.shape[2]
            n_x_bins, n_y_bins = alpha_epoch_masks.shape[0], alpha_epoch_masks.shape[1]
            
            
            
            ## 1. Sequentiality - dilate the 80% prominence mask of the top peak and compute the mask overlap with the subsequent time bin.
            ##    0 indicates disjoint/discontiguous... but it could be a jumpy sequence!!
            sequentiality_mask_overlap = np.full(num_t_bins, np.nan, dtype=np.float64)
            if num_t_bins > 1:
                # Create a 3x3 dilation kernel (8-connected neighborhood)
                dilation_kernel = np.ones((3, 3), dtype=bool)
                
                for t_idx in range(num_t_bins - 1):
                    # Get the 80% prominence mask for current time bin
                    current_mask = alpha_epoch_masks[:, :, t_idx].astype(bool)
                    next_mask = alpha_epoch_masks[:, :, t_idx + 1].astype(bool)
                    
                    # Skip if either mask is empty
                    if not np.any(current_mask) or not np.any(next_mask):
                        sequentiality_mask_overlap[t_idx] = 0.0
                        continue
                    
                    # Dilate the current mask
                    dilated_current_mask = ndimage.binary_dilation(current_mask, structure=dilation_kernel)
                    
                    # Compute overlap: intersection of dilated current mask with next mask
                    overlap_mask = dilated_current_mask & next_mask
                    overlap_count = np.sum(overlap_mask)
                    
                    # Normalize by the union of the two masks (Jaccard index) or by the next mask size
                    # Using Jaccard index: intersection / union
                    union_mask = dilated_current_mask | next_mask
                    union_count = np.sum(union_mask)
                    
                    if union_count > 0:
                        sequentiality_mask_overlap[t_idx] = overlap_count / union_count
                    else:
                        sequentiality_mask_overlap[t_idx] = 0.0
            
            self.temporal_sequentiality_dict_dict[an_epoch_name][f"{computation_measure_name}_mask_overlap"] = sequentiality_mask_overlap
            
            ## 2. Compute the 2D change vector between subsequent peak locations (either bin-space or cm)
            ##    Real trajectories should be roughly aligned and have constrained changes in direction (e.g. momentum)
            peak_change_vectors_bin_space = np.full((num_t_bins, 2), np.nan, dtype=np.float64)
            peak_change_vectors_cm_space = np.full((num_t_bins, 2), np.nan, dtype=np.float64)
            peak_change_vector_magnitudes = np.full(num_t_bins, np.nan, dtype=np.float64)
            
            if num_t_bins > 1:
                # Extract top peak locations for each time bin
                top_peak_locations_bin_space = np.full((num_t_bins, 2), np.nan, dtype=np.float64)
                top_peak_locations_cm_space = np.full((num_t_bins, 2), np.nan, dtype=np.float64)
                
                for t_idx, (peak_coords, prominences, peak_heights) in enumerate(epoch_promenence_tuples):
                    if peak_coords.size > 0 and peak_heights.size > 0:
                        # Get the top peak (highest peak)
                        top_peak_idx = np.argmax(peak_heights)
                        top_peak_bin_coords = peak_coords[top_peak_idx]  # [x, y] in bin space
                        top_peak_locations_bin_space[t_idx] = top_peak_bin_coords
                        
                        # Convert to cm space using bin centers
                        top_peak_locations_cm_space[t_idx, 0] = xbin_centers[int(top_peak_bin_coords[0])]
                        top_peak_locations_cm_space[t_idx, 1] = ybin_centers[int(top_peak_bin_coords[1])]
                
                # Compute change vectors between subsequent time bins
                for t_idx in range(num_t_bins - 1):
                    current_bin = top_peak_locations_bin_space[t_idx]
                    next_bin = top_peak_locations_bin_space[t_idx + 1]
                    current_cm = top_peak_locations_cm_space[t_idx]
                    next_cm = top_peak_locations_cm_space[t_idx + 1]
                    
                    # Skip if either location is NaN
                    if np.any(np.isnan(current_bin)) or np.any(np.isnan(next_bin)):
                        continue
                    
                    # Compute change vector: next - current
                    peak_change_vectors_bin_space[t_idx] = next_bin - current_bin
                    peak_change_vectors_cm_space[t_idx] = next_cm - current_cm
                    
                    # Compute magnitude of change vector
                    peak_change_vector_magnitudes[t_idx] = np.linalg.norm(peak_change_vectors_cm_space[t_idx])
            
            self.temporal_sequentiality_dict_dict[an_epoch_name][f"{computation_measure_name}_peak_change_vector_bin_space"] = peak_change_vectors_bin_space
            self.temporal_sequentiality_dict_dict[an_epoch_name][f"{computation_measure_name}_peak_change_vector_cm_space"] = peak_change_vectors_cm_space
            self.temporal_sequentiality_dict_dict[an_epoch_name][f"{computation_measure_name}_peak_change_vector_magnitude"] = peak_change_vector_magnitudes
            
            ## 3. Direction change / momentum - compute the angle change between subsequent change vectors
            ##    Real trajectories should have constrained changes in direction (e.g. momentum)
            direction_change_angles = np.full(num_t_bins, np.nan, dtype=np.float64)
            direction_change_angles_degrees = np.full(num_t_bins, np.nan, dtype=np.float64)
            
            if num_t_bins > 2:
                for t_idx in range(num_t_bins - 2):
                    vec1 = peak_change_vectors_cm_space[t_idx]
                    vec2 = peak_change_vectors_cm_space[t_idx + 1]
                    
                    # Skip if either vector is NaN or zero
                    if np.any(np.isnan(vec1)) or np.any(np.isnan(vec2)):
                        continue
                    
                    vec1_mag = np.linalg.norm(vec1)
                    vec2_mag = np.linalg.norm(vec2)
                    
                    # Skip if either vector has zero magnitude
                    if vec1_mag < 1e-9 or vec2_mag < 1e-9:
                        continue
                    
                    # Compute angle between vectors using dot product: cos(θ) = (v1 · v2) / (|v1| |v2|)
                    cos_angle = np.clip(np.dot(vec1, vec2) / (vec1_mag * vec2_mag), -1.0, 1.0)
                    angle_rad = np.arccos(cos_angle)
                    angle_deg = np.degrees(angle_rad)
                    
                    direction_change_angles[t_idx] = angle_rad
                    direction_change_angles_degrees[t_idx] = angle_deg
            
            self.temporal_sequentiality_dict_dict[an_epoch_name][f"{computation_measure_name}_direction_change_angle_rad"] = direction_change_angles
            self.temporal_sequentiality_dict_dict[an_epoch_name][f"{computation_measure_name}_direction_change_angle_deg"] = direction_change_angles_degrees
        ## END for an_epoch_idx, an_epoch_name in enumerate(self.epoch_names)...


        return self.temporal_sequentiality_dict_dict


   


# ==================================================================================================================== #
# Display Function Helpers                                                                                             #
# ==================================================================================================================== #

# from pyphoplacecellanalysis.General.Pipeline.Stages.DisplayFunctions.DisplayFunctionRegistryHolder import DisplayFunctionRegistryHolder

# # ==================================================================================================================== #
# # Display Functions                                                                                                    #
# # ==================================================================================================================== #

# class SequenceBasedGlobalDisplayFunctions(AllFunctionEnumeratingMixin, metaclass=DisplayFunctionRegistryHolder):
#     """ RankOrderGlobalDisplayFunctions
#     These display functions compare results across several contexts.
#     Must have a signature of: (owning_pipeline_reference, global_computation_results, computation_results, active_configs, ..., **kwargs) at a minimum
#     """
