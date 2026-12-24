# HeuristicReplayScoring

# ==================================================================================================================== #
# 2024-02-29 - Pho Replay Heuristic Metric                                                                             #
# ==================================================================================================================== #
from copy import deepcopy
from typing import ClassVar, Dict, List, Tuple, Optional, Callable, Union, Any
from typing_extensions import TypeAlias
import nptyping as ND
from nptyping import NDArray
import neuropy.utils.type_aliases as types
import attrs
from attrs import asdict, astuple, define, field, Factory

import numpy as np
import pandas as pd

from pyphocorehelpers.programming_helpers import metadata_attributes
from pyphocorehelpers.function_helpers import function_attributes
from pyphocorehelpers.assertion_helpers import Assert

from neuropy.utils.mixins.indexing_helpers import UnpackableMixin, get_dict_subset
from neuropy.utils.indexing_helpers import PandasHelpers, flatten, ListHelpers, NumpyHelpers
from neuropy.utils.mixins.time_slicing import TimeColumnAliasesProtocol

from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult # used in compute_pho_heuristic_replay_scores
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DecoderDecodedEpochsResult, TrackTemplates
from pyphoplacecellanalysis.Analysis.position_derivatives import _compute_pos_derivs

from scipy.ndimage import convolve # used in `expand_peaks_mask`


# HeuristicScoresTuple = attrs.make_class("HeuristicScoresTuple", {k:field() for k in ("longest_sequence_length", "longest_sequence_length_ratio", "direction_change_bin_ratio", "congruent_dir_bins_ratio", "total_congruent_direction_change", 
#                                                                                      "total_variation", "integral_second_derivative", "stddev_of_diff",
#                                                                                      "position_derivatives_df")}, bases=(UnpackableMixin, object,))
# longest_sequence_length, longest_sequence_length_ratio, direction_change_bin_ratio, congruent_dir_bins_ratio, total_congruent_direction_change, total_variation, integral_second_derivative, stddev_of_diff, position_derivatives_df = a_tuple

@define(slots=False)
class HeuristicScoresTuple(UnpackableMixin, object):
    """ the specific heuristic measures for a single decoded epoch
    """
    longest_sequence_length: int = field(default=1)
    longest_sequence_length_ratio: float = field(default=None)
    direction_change_bin_ratio: float = field(default=None)
    congruent_dir_bins_ratio: float = field(default=None)
    total_congruent_direction_change: float = field(default=None)
    total_variation: float = field(default=None)
    integral_second_derivative: float = field(default=None)
    stddev_of_diff: float = field(default=None)
    position_derivatives_df: pd.DataFrame = field(default=None)
    

def is_valid_sequence_index(sequence, test_index: int) -> bool:
    """ checks if the passed index is a valid index without wrapping.        
    Usage:

    """
    min_sequence_index: int = 0
    max_sequence_index: int = len(sequence)-1
    return ((test_index >= min_sequence_index) and (test_index <= max_sequence_index))


# def merge_subsequences(curr_subsequence, remaining_subsequence_list, max_ignore_bins: int = 2):
#     """ 
    
#     curr_subsequence, remaining_subsequence_list = merge_subsequences(
#     """
#     if len(remaining_subsequence_list) == 0:
#         return curr_subsequence, remaining_subsequence_list
#     else:
#         # iteratively combine
#         # next_attempted_subsequence = remaining_subsequence_list.pop(0)
#         next_attempted_subsequence = deepcopy(remaining_subsequence_list[0])
#         if len(next_attempted_subsequence) > max_ignore_bins:
#             # cannot merge, give up and return
#             return curr_subsequence, remaining_subsequence_list
#         else:
#             # merge and then continue trying trying to merge
#             return merge_subsequences([*curr_subsequence, *next_attempted_subsequence], remaining_subsequence_list[1:])
        



def _compute_diffusion_value(a_p_x_given_n: NDArray) -> float:
    """ The amount of the track that is represented by the decoding. More is better (indicating a longer replay).

    from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import _compute_diffusion_value

    
    """
    ## INPUTS: a_result: DecodedFilterEpochsResult, an_epoch_idx: int = 1, a_decoder_track_length: float
    n_pos_bins, n_time_bins = np.shape(a_p_x_given_n) # np.shape(a_p_x_given_n): (62, 9)
    # Determine baseline (uniform) value for equally distributed bins
    uniform_diffusion_prob = (1.0 / float(n_pos_bins)) # equally diffuse everywhere on the track
    # uniform_diffusion_cumprob_all_bins = float(uniform_diffusion_prob) * float(n_time_bins) # can often be like 0.3 or so. Seems a little high.

    # is_higher_than_diffusion = (cum_pos_bin_probs > uniform_diffusion_cumprob_all_bins)

    # num_bins_higher_than_diffusion_across_time: int = np.nansum(is_higher_than_diffusion, axis=0)
    # ratio_bins_higher_than_diffusion_across_time: float = (float(num_bins_higher_than_diffusion_across_time) / float(n_pos_bins))

    return uniform_diffusion_prob

def _compute_total_variation(arr) -> float:
    """ very simple description of how much each datapoint varies
     from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import _compute_total_variation
      
    """
    return np.nansum(np.abs(np.diff(arr)))


def _compute_integral_second_derivative(arr, dx=1) -> float:
    """ very simple description of how much each datapoint varies
     from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import _compute_integral_second_derivative
      
    """
    return (np.nansum((np.diff(arr, n=2) ** 2.0))/dx) 


def _compute_stddev_of_diff(arr) -> float:
    """ very simple description of how much each datapoint varies
     from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import _compute_stddev_of_diff
      
    """
    return np.nanstd(np.diff(np.asarray(arr, dtype=float), n=1))


from neuropy.utils.mixins.AttrsClassHelpers import AttrsBasedClassHelperMixin, custom_define, serialized_field, serialized_attribute_field, non_serialized_field, keys_only_repr
from neuropy.utils.mixins.HDF5_representable import HDFMixin
from pyphoplacecellanalysis.General.Model.ComputationResults import ComputedResult


# ==================================================================================================================== #
# Shared trajectory-shape rules: used by `SubsequencesPartitioningResult` (non-legacy mode) and `SpatialSubsequenceExtraction` v2  #
# ==================================================================================================================== #

def _fit_line_py(ts: List[float], xs: List[float]) -> Optional[Tuple[float, float]]:
    """Least-squares ``(slope, intercept)`` of ``xs`` on ``ts`` in plain Python (inputs are a handful of points, where numpy call overhead dominates). None if ``ts`` has no spread."""
    n = len(ts)
    if n < 2:
        return None
    mt = sum(ts) / n
    mx = sum(xs) / n
    stt = sum((a - mt) * (a - mt) for a in ts)
    if stt <= 0.0:
        return None
    slope = sum((a - mt) * (b - mx) for a, b in zip(ts, xs)) / stt
    return slope, (mx - slope * mt)


@function_attributes(short_name=None, tags=['intrusion', 'blip', 'trajectory', 'shared'], input_requires=[], output_provides=[], uses=['_fit_line_py'], used_by=['SubsequencesPartitioningResult._partition_merge_and_enforce_fixed', 'SpatialSubsequenceExtraction._v2_runs_for_decoder'], creation_date='2026-12-10 18:00', related_items=['hysteresis_monotone_legs'])
def detect_off_path_intrusions(x_vals: NDArray, t_vals: NDArray, same_thresh_cm: float, max_ignore_bins: int, n_flank_bins: int = 3) -> NDArray:
    """Bool mask over finite positions ``x_vals`` (bin times ``t_vals``) marking short off-path excursions ("blips").

    A run of ``k <= max_ignore_bins`` interior bins is an intrusion when all of these hold:
        1. A line through up to ``n_flank_bins`` non-intrusion bins on each side fits those flanks within ``same_thresh_cm``.
        2. Every run bin lies farther than ``same_thresh_cm`` from that line, and from the straight line between its nearest flank neighbours.
        3. No run bin lies within ``same_thresh_cm`` of the left flank's forward extrapolation or the right flank's backward extrapolation
           (each side checked when it has >= 2 bins). This keeps real turnaround peaks and staircase steps, which continue one side's path.
    Shorter runs are tested first, left to right. Flagged bins are excluded from later flanks, so several intrusions in one trajectory are all found.
    The first and last bin are never intrusions (edges are left to the jump and direction rules).

    detect_off_path_intrusions(np.array([50., 62, 73, 85, 175, 96, 108, 119]), np.arange(8.), same_thresh_cm=10.7, max_ignore_bins=2)  # flags only 175
    """
    x = [float(v) for v in np.asarray(x_vals, dtype=float).reshape(-1)]
    t = [float(v) for v in np.asarray(t_vals, dtype=float).reshape(-1)]
    n = int(len(x))
    is_intr = np.zeros((n,), dtype=bool)
    if (n < 3) or (len(t) != n):
        return is_intr
    thresh = float(same_thresh_cm)
    n_flank = int(max(1, n_flank_bins))
    for run_len in range(1, int(max_ignore_bins) + 1):
        for a in range(1, n - run_len):
            b = int(a + run_len - 1)
            if bool(np.any(is_intr[a:b + 1])):
                continue
            left = [k for k in range(a - 1, -1, -1) if not is_intr[k]][:n_flank]
            right = [k for k in range(b + 1, n) if not is_intr[k]][:n_flank]
            if (len(left) < 1) or (len(right) < 1):
                continue
            run_t = t[a:b + 1]
            run_x = x[a:b + 1]
            ## (2b) cheap pre-check: off the straight line between the nearest flank neighbours
            l0, r0 = left[0], right[0]
            dt_lr = t[r0] - t[l0]
            if dt_lr <= 0.0:
                continue
            if any(abs(xv - (x[l0] + (x[r0] - x[l0]) * (tv - t[l0]) / dt_lr)) <= thresh for tv, xv in zip(run_t, run_x)):
                continue
            ## (1) the flanks share one line
            flank = sorted(left + right)
            fit = _fit_line_py([t[k] for k in flank], [x[k] for k in flank])
            if fit is None:
                continue
            slope, icpt = fit
            if max(abs(x[k] - (slope * t[k] + icpt)) for k in flank) > thresh:
                continue
            ## (2) every run bin is off that line
            if min(abs(xv - (slope * tv + icpt)) for tv, xv in zip(run_t, run_x)) <= thresh:
                continue
            ## (3) not a continuation of either side's own path
            continues_a_side = False
            for side in (left, right):
                if len(side) < 2:
                    continue
                side_sorted = sorted(side)
                side_fit = _fit_line_py([t[k] for k in side_sorted], [x[k] for k in side_sorted])
                if (side_fit is not None) and any(abs(xv - (side_fit[0] * tv + side_fit[1])) <= thresh for tv, xv in zip(run_t, run_x)):
                    continues_a_side = True
                    break
            if continues_a_side:
                continue
            is_intr[a:b + 1] = True
        ## END for a in range(1, n - run_len)...
    ## END for run_len in range(1, int(max_ignore_bins) + 1)...

    return is_intr


@function_attributes(short_name=None, tags=['direction', 'hysteresis', 'zigzag', 'trajectory', 'shared'], input_requires=[], output_provides=[], uses=[], used_by=['SubsequencesPartitioningResult._partition_merge_and_enforce_fixed', 'SpatialSubsequenceExtraction._v2_runs_for_decoder'], creation_date='2026-12-10 18:00', related_items=['detect_off_path_intrusions'])
def hysteresis_monotone_legs(x_vals: NDArray, same_thresh_cm: float) -> List[Tuple[int, int, int, int]]:
    """Split finite positions into monotone legs by hysteresis on the running extremum ("zig-zag" turning points).

    Returns ``(start, run_start, stop, direction)`` per leg (``stop`` exclusive); the legs tile ``range(len(x_vals))`` in order.
        - Direction is undecided until the position range since the leg start exceeds ``same_thresh_cm``. For every leg after the first, that range
          includes the previous turning point, so a clear reversal sets the new direction immediately.
        - ``run_start`` is the opposite extremum (its earliest bin, on ties) when the direction is set (``start:run_start`` never moved more than ``same_thresh_cm``).
        - The turning-point bin belongs to the leg that reached it; the next leg starts on the following bin.
        - A leg ends at its running extremum once the path retreats more than ``same_thresh_cm`` from it; the next leg starts on the following bin.
          Retreats are accumulated, so slow reversals made of steps smaller than ``same_thresh_cm`` still split (unlike a per-step sign test).
        - ``direction`` is 0 (with ``run_start == stop``) only for a final leg that never moved.

    hysteresis_monotone_legs([50., 57, 64, 71, 78, 85, 90, 83, 76, 69, 62], same_thresh_cm=10.7)  # [(0, 0, 7, 1), (7, 7, 11, -1)]
    """
    x = [float(v) for v in np.asarray(x_vals, dtype=float).reshape(-1)]
    n = int(len(x))
    thresh = float(same_thresh_cm)
    legs: List[Tuple[int, int, int, int]] = []
    start = 0
    anchor: Optional[float] = None
    while start < n:
        direction = 0
        if anchor is None:
            lo_v, lo_i, hi_v, hi_i = x[start], start, x[start], start
        else:
            lo_v, lo_i, hi_v, hi_i = anchor, (start - 1), anchor, (start - 1) ## the previous turning point sits just before this leg
        run_start = int(start)
        ext_k = int(start)
        next_start = int(n)
        for k in range(start, n):
            xv = x[k]
            if direction == 0:
                ## strict: ties keep the EARLIEST bin at the extremum, so a run that leaves a plateau starts at the plateau's first bin (its end keeps the plateau's last bin, below)
                if xv > hi_v:
                    hi_v, hi_i = xv, k
                if xv < lo_v:
                    lo_v, lo_i = xv, k
                if (hi_v - lo_v) > thresh:
                    direction = 1 if (hi_i == k) else -1
                    opp_i = lo_i if (direction > 0) else hi_i
                    run_start = int(opp_i) if (opp_i >= start) else int(start)
                    ext_k = int(k)
                continue
            if direction * (xv - x[ext_k]) >= 0.0:
                ext_k = int(k)
            elif direction * (x[ext_k] - xv) > thresh:
                next_start = int(ext_k + 1)
                break
        ## END for k in range(start, n)...

        if direction == 0:
            legs.append((int(start), int(n), int(n), 0))
            break
        stop = int(ext_k + 1) if (next_start < n) else int(n)
        legs.append((int(start), int(run_start), stop, int(direction)))
        anchor = x[ext_k]
        start = int(next_start)
    ## END while start < n...

    return legs


@define(slots=False)
class SubsequencesPartitioningResult(ComputedResult):
    """ Performs partitioning and re-grouping (merging) of a sequence of position values into multiple subsequences, performing heuristically-inspired operations like "bridging" over missing bins and recognizing the main sequence.

    returned by `partition_subsequences_ignoring_repeated_similar_positions` 

    Terminology:
        - "repeats" - repeats refer to sequential position bins that remain relatively constant, within a bounded `same_thresh`


    Usage:
        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SubsequencesPartitioningResult

        diff_index_subsequence_indicies = NumpyHelpers.split(np.arange(n_diff_bins), list_split_indicies)
        no_low_magnitude_diff_index_subsequence_indicies = [v[np.isin(v, low_magnitude_change_indicies, invert=True)] for v in diff_index_subsequence_indicies] # get the list of indicies for each subsequence without the low-magnitude ones
        num_subsequence_bins: List[int] = [len(v) for v in diff_index_subsequence_indicies]
        num_subsequence_bins_no_repeats: List[int] = [len(v) for v in no_low_magnitude_diff_index_subsequence_indicies]

        total_num_subsequence_bins = np.sum(num_subsequence_bins)
        total_num_subsequence_bins_no_repeats = np.sum(num_subsequence_bins_no_repeats)

    """
    _VersionedResultMixin_version: str = "2024.12.16_0" # to be updated in your IMPLEMENTOR to indicate its version

    ## 2026-12-10 partition fixes (see `_partition_merge_and_enforce_fixed`; docs/2026-12-10-spatial-subsequence-extraction-evaluation.md F6/F8-F11).
    ## Set to True (or pass `use_legacy_partition=True` to `init_from_positions_list` / `compute_shuffle_scalar_scores`) to reproduce pre-2026-12-10 raw heuristic outputs.
    use_legacy_partition_by_default: ClassVar[bool] = False

    flat_positions: NDArray = serialized_field(metadata={'desc': "the list of most-likely positions (in [cm]) for each time bin in a decoded posterior"})
    first_order_diff_lst: List = non_serialized_field() # the original list

    pos_bin_edges: NDArray = serialized_field(metadata={'desc': "the total number of unique position bins along the track, unrelated to the number of *positions* in `flat_positions` "})
    
    max_ignore_bins: int = serialized_attribute_field(default=2, metadata={'desc': "the maximum number of sequential time bins that can be merged over to form a larger subsequence."})
    same_thresh: float = serialized_attribute_field(default=4, metadata={'desc': "if the difference (in [cm]) between the positions of two sequential time bins is less than this value, it will be treated as a non-changing direction and effectively treated as a single bin."})
    max_jump_distance_cm: Optional[float] = serialized_attribute_field(default=None, metadata={'desc': 'The maximum allowed distance between adjacent bins'})
    decoder_track_length: Optional[float] = serialized_attribute_field(default=None, metadata={'desc': 'Decoder-specific track length (Long≈214 / Short≈144) for coverage normalization'})
    
    flat_time_window_centers: Optional[NDArray] = serialized_field(default=None)
    flat_time_window_edges: Optional[NDArray] = serialized_field(default=None)
    
    main_subsequence_ranking_columns: List[str] = serialized_field(default=None, metadata={'desc': "the names of the columns used for sorting/ranking the subsequences by length"})

    # computed ___________________________________________________________________________________________________________ #
    
    # list_parts: List = field(default=None, repr=False) # factory=list
    diff_split_indicies: NDArray = non_serialized_field(default=None, repr=False, metadata={'desc': "the indicies into the for the 1st-order diff array (`first_order_diff_lst`) where a split into subsequences should occur. "}) # for the 1st-order diff array
    split_indicies: NDArray = non_serialized_field(default=None, repr=False, metadata={'desc': "the indicies into `flat_positions` where a split into subsequences should occur. "}) # for the original array
    low_magnitude_change_indicies: NDArray = non_serialized_field(default=None, repr=False, metadata={'desc': "indicies where a change in direction occurs but it's below the threshold indicated by `same_thresh`"}) # specified in diff indicies
    bridged_intrusion_bin_indicies: NDArray = non_serialized_field(default=None, repr=False, metadata={'desc': "indicies where an intrusion previously existed that was bridged. "}) # specified in diff indicies
    

    # main subsequence splits ____________________________________________________________________________________________ #
    split_positions_arrays: List[NDArray] = non_serialized_field(default=None, repr=False, metadata={'desc': "the positions in `flat_positions` but partitioned into subsequences determined by changes in direction exceeding `self.same_thresh`"})
    split_position_flatindicies_arrays: List[NDArray] = non_serialized_field(default=None, repr=False, metadata={'desc': "the positions in `flat_positions` but partitioned into subsequences determined by changes in direction exceeding `self.same_thresh`"})

    merged_split_positions_arrays: List[NDArray] = non_serialized_field(default=None, metadata={'desc': "the subsequences from `split_positions_arrays` but merged into larger subsequences by briding-over (ignoring) sequences of intrusive tbins (with the max ignored length specified by `self.max_ignore_bins`"})
    merged_split_position_flatindicies_arrays: List[NDArray] = non_serialized_field(default=None, metadata={'desc': "the subsequences from `split_positions_arrays` but merged into larger subsequences by briding-over (ignoring) sequences of intrusive tbins (with the max ignored length specified by `self.max_ignore_bins`"})


    _debug_steps_split_positions_arrays: Dict[str, List[NDArray]] = non_serialized_field(default=Factory(dict), repr=False, metadata={'desc': "intermediate split positions"})


    ## Info Dataframes:
    position_bins_info_df: pd.DataFrame = non_serialized_field(default=None, repr=False, metadata={'desc': "one entry for each entry in `flat_positions`"})
    position_changes_info_df: pd.DataFrame = non_serialized_field(default=None, repr=False, metadata={'desc': "one change for each entry in `first_order_diff_lst`"})
    subsequences_df: pd.DataFrame = non_serialized_field(default=None, repr=False, metadata={'desc': "properties computed for the final subsequences. Produced by self.post_compute_subsequence_properties()"})
    defer_initial_df_build: bool = non_serialized_field(default=False, repr=False, eq=False, metadata={'desc': "If True, skip the throwaway DataFrame rebuild in __attrs_post_init__ because compute() rebuilds immediately."})
    
    

    def __attrs_post_init__(self):
        if self.main_subsequence_ranking_columns is None:
            # Prefer spatial progress (non-repeat, non-intrusion length) so stationary hovers do not outrank sweeps
            self.main_subsequence_ranking_columns = ['len_excluding_both', 'len_excluding_intrusions', 'len_excluding_repeats', 'len']
            

        if isinstance(self.flat_positions, list):
            self.flat_positions = np.array(self.flat_positions)        

        self._debug_steps_split_positions_arrays['initial'] = deepcopy([self.flat_positions]) ## a list containing only the flat positions

        if (not self.defer_initial_df_build) and ((self.position_bins_info_df is None) or (self.position_changes_info_df is None)):
            ## initialize new
            self.position_bins_info_df, self.position_changes_info_df, self.subsequences_df = self.rebuild_sequence_info_df()

    # ## For serialization/pickling:
    # def __getstate__(self):
    #     # Copy the object's state from self.__dict__ which contains all our instance attributes. Always use the dict.copy() method to avoid modifying the original state.
    #     state = self.__dict__.copy()
    #     # Remove the unpicklable entries.
    #     _non_pickled_fields = ['curr_active_pipeline', 'track_templates']
    #     for a_non_pickleable_field in _non_pickled_fields:
    #         del state[a_non_pickleable_field]

    #     return state


    # def __setstate__(self, state):
    #     # Restore instance attributes (i.e., _mapping and _keys_at_init).
    #     # For `VersionedResultMixin`
    #     self._VersionedResultMixin__setstate__(state)
        
    #     _non_pickled_field_restore_defaults = dict(zip(['curr_active_pipeline', 'track_templates'], [None, None]))
    #     for a_field_name, a_default_restore_value in _non_pickled_field_restore_defaults.items():
    #         if a_field_name not in state:
    #             state[a_field_name] = a_default_restore_value

    #     self.__dict__.update(state)
    #     # # Call the superclass __init__() (from https://stackoverflow.com/a/48325758)
    #     # super(WCorrShuffle, self).__init__() # from
        

    # Computed Properties ________________________________________________________________________________________________ #
    @property
    def n_pos_bins(self) -> int:
        "the total number of unique position bins along the track, unrelated to the number of *positions* in `flat_positions`"
        return len(self.pos_bin_edges)-1


    @property
    def n_diff_bins(self) -> int:
        return len(self.first_order_diff_lst)
    
    @property
    def n_flat_position_bins(self) -> int:
        return len(self.flat_positions)



    @property
    def flat_position_indicies(self) -> NDArray:
        """ the list of corresponding indicies for `self.flat_positions`."""
        if self.flat_positions is None:
            return None
        return np.arange(len(self.flat_positions))


    @property
    def merged_split_indicies(self) -> NDArray:
        """ analogue to `self.split_indicies` for the merged array (`self.merged_split_positions_arrays`)
        ## since we don't store them, reverse derive them from `self.merged_split_positions_arrays`

        Usage:
            self.merged_split_position_flatindicies_arrays = NumpyHelpers.split(self.flat_position_indicies, self.merged_split_indicies) 

        """
        if (self.flat_positions is None) or (self.merged_split_positions_arrays is None):
            return None
        split_lengths = [len(v) for v in self.merged_split_positions_arrays]
        return np.cumsum(split_lengths)


    @property
    def subsequence_index_lists_omitting_repeats(self):
        """The subsequence_index_lists_omitting_repeats property. BROKEN """
        return np.array_split(np.arange(len(self.split_indicies)), self.split_indicies)

    @property
    def total_num_subsequence_bins_no_repeats(self) -> int:
        """ Calculates the total number of subsequence bins without repeats.
        """
        _, all_value_equiv_group_idxs_list = SubsequencesPartitioningResult.find_value_equiv_groups(self.flat_positions, same_thresh_cm=self.same_thresh)
        total_num_equiv_values: int = len(all_value_equiv_group_idxs_list) # the number of equivalence value sets in the longest subsequence
        return int(total_num_equiv_values)


    # Longest Sequence ___________________________________________________________________________________________________ #
    @property
    def longest_sequence_length_no_repeats(self) -> int:
        """ Finds the length of the longest non-repeating subsequence. """
        # longest_length = int(np.nanmax(self.num_merged_subsequence_bins))
        _, value_equiv_group_idxs_list = SubsequencesPartitioningResult.find_value_equiv_groups(self.longest_sequence_subsequence, same_thresh_cm=self.same_thresh)
        # num_items_per_equiv_list: List[int] = [len(v) for v in value_equiv_group_idxs_list] ## number of items in each equiv-list
        num_equiv_values: int = len(value_equiv_group_idxs_list) # the number of equivalence value sets in the longest subsequence
        return num_equiv_values

    @property
    def longest_no_repeats_sequence_length_ratio(self) -> float:
        """  Compensate for repeating bins, not counting them towards the score but also not against. """
        ## Compensate for repeating bins, not counting them towards the score but also not against.
        return self.get_longest_sequence_length(should_use_no_repeat_values=True)
            
    @property
    def longest_sequence_length_ratio(self) -> float:
        """  Compensate for repeating bins, not counting them towards the score but also not against. """
        return self.get_longest_sequence_length(should_use_no_repeat_values=False)
            

    # 2024-12-04 09:21 Replacement Properties ____________________________________________________________________________ #

    @property
    def num_subsequence_bins(self) -> NDArray:
        """Number of time bins in each split sequence."""
        if self.split_positions_arrays is None:
            return None
        return np.array([len(v) for v in self.split_positions_arrays])

    @property
    def num_merged_subsequence_bins(self) -> NDArray:
        """Number of time bins in each merged subsequence."""
        if self.merged_split_positions_arrays is None:
            return None
        return np.array([len(v) for v in self.merged_split_positions_arrays])

    @property
    def total_num_subsequence_bins(self) -> int:
        """Calculates the total number of subsequence bins."""
        if self.split_positions_arrays is None:
            return 0
        total = np.sum(self.num_subsequence_bins)
        return int(total)

    @property
    def total_num_merged_subsequence_bins(self) -> int:
        """Calculates the total number of merged subsequence bins."""
        if self.merged_split_positions_arrays is None:
            return 0
        total = np.sum(self.num_merged_subsequence_bins)
        return int(total)

    @property
    def longest_subsequence_length(self) -> int:
        """Finds the length of the longest merged subsequence."""
        if self.merged_split_positions_arrays is None:
            return 0
        longest_length = int(np.nanmax(self.num_merged_subsequence_bins))
        return longest_length

    @property
    def longest_sequence_subsequence_idx(self) -> int:
        """Finds the start index of the longest merged subsequence."""
        if self.merged_split_positions_arrays is None:
            return 0
        start_idx = int(np.nanargmax(self.num_merged_subsequence_bins))
        return start_idx

    @property
    def longest_sequence_subsequence(self) -> NDArray:
        """Returns the positions of the longest merged subsequence."""
        if self.merged_split_positions_arrays is None:
            return np.array([])
        return self.merged_split_positions_arrays[self.longest_sequence_subsequence_idx]
    

    @property
    def longest_sequence_flatindicies(self) -> NDArray:
        """Returns the flatindicies for the elements in the longest merged subsequence."""
        if self.merged_split_positions_arrays is None:
            return np.array([])
        if self.position_bins_info_df is None:
            self.rebuild_sequence_info_df()
        is_longest_sequence_bin = (self.position_bins_info_df['subsequence_idx'] == self.longest_sequence_subsequence_idx) #['flat_idx'].to_numpy()
        return self.position_bins_info_df[is_longest_sequence_bin]['flat_idx'].to_numpy()


    @property
    def longest_sequence_subsequence_excluding_intrusions(self) -> NDArray:
        """ the longest merged subsequence excluding intrusions."""
        if self.position_bins_info_df is None:
            self.rebuild_sequence_info_df()
        intrusion_flat_indicies = self.position_bins_info_df[self.position_bins_info_df['is_intrusion']]['flat_idx'].to_numpy()
        longest_sequence_non_intrusion_flatindicies = np.setdiff1d(self.longest_sequence_flatindicies, intrusion_flat_indicies)
        return self.flat_positions[longest_sequence_non_intrusion_flatindicies]
    
    @property
    def longest_sequence_subsequence_df(self) -> Optional[pd.DataFrame]:
        """Returns the entry in the subsequence_df that corresponds to the longest merged subsequence. The result is a single-row pd.DataFrame. """
        if self.subsequences_df is None:
            return None
        return self.subsequences_df[self.subsequences_df['is_main']]
    
    @property
    def longest_subsequence_non_intrusion_nbins(self) -> int:
        """Finds the length of the longest merged subsequence excluding intrusions."""
        if self.merged_split_positions_arrays is None:
            return 0
        return len(self.longest_sequence_subsequence_excluding_intrusions)
    

    def get_longest_sequence_length(self, return_ratio:bool=True, should_use_no_repeat_values: bool = False, should_ignore_intrusion_bins: bool=True) -> float:
        """  Compensate for repeating bins, not counting them towards the score but also not against. """
        assert self.subsequences_df is not None
        main_subsequence_df = self.subsequences_df[self.subsequences_df['is_main']]
        # ['n_intrusion_bins', 'len', 'len_excluding_repeats', 'len_excluding_intrusions', 'len_excluding_both']

        if should_ignore_intrusion_bins:
            if should_use_no_repeat_values:
                num_longest_subsequence_good_values = main_subsequence_df['len_excluding_both'].to_numpy()[0]
            else:
                num_longest_subsequence_good_values = main_subsequence_df['len_excluding_intrusions'].to_numpy()[0]

        else:
            if should_use_no_repeat_values:
                num_longest_subsequence_good_values = main_subsequence_df['len_excluding_repeats'].to_numpy()[0]
            else:
                num_longest_subsequence_good_values = main_subsequence_df['len'].to_numpy()[0]

        if not return_ratio:
            return int(num_longest_subsequence_good_values)
        else:
            all_subsequence_values_count_dict = self.subsequences_df[['n_intrusion_bins', 'len', 'len_excluding_repeats', 'len_excluding_intrusions', 'len_excluding_both']].sum(axis='index').to_dict()

            ## Compensate for repeating bins, not counting them towards the score but also not against.
            if should_ignore_intrusion_bins:
                if should_use_no_repeat_values:
                    total_num_all_good_values = all_subsequence_values_count_dict['len_excluding_both']
                else:
                    total_num_all_good_values = all_subsequence_values_count_dict['len_excluding_intrusions']

            else:
                if should_use_no_repeat_values:
                    total_num_all_good_values = all_subsequence_values_count_dict['len_excluding_repeats']
                else:
                    total_num_all_good_values = all_subsequence_values_count_dict['len']

            if total_num_all_good_values > 0:
                assert num_longest_subsequence_good_values <= total_num_all_good_values, f"num_longest_subsequence_good_values: {num_longest_subsequence_good_values}, total_num_all_good_values: {total_num_all_good_values}"
                return (float(num_longest_subsequence_good_values) / float(total_num_all_good_values)) # longest_sequence_length_ratio: the ratio of the bins that form the longest contiguous sequence to the total num bins
            else:
                return 0.0 # zero it out if they are all repeats


    def get_main_subsequence_scalar_scores(self) -> Dict[str, float]:
        """Extract partition scalars from the ranked main subsequence in one pass.

        Matches `get_longest_sequence_length` / `bin_wise_main_subsequence_*` arithmetic, including the `int(...)` casts, `total > 0 else 0.0` ratio guard, and the `<=` assert.
        """
        assert self.subsequences_df is not None
        main_subsequence_df = self.subsequences_df[self.subsequences_df['is_main']]
        mseq_len = main_subsequence_df['len'].to_numpy()[0]
        mseq_len_ignoring_intrusions = main_subsequence_df['len_excluding_intrusions'].to_numpy()[0]
        mseq_len_ignoring_intrusions_and_repeats = main_subsequence_df['len_excluding_both'].to_numpy()[0]
        mseq_tcov = main_subsequence_df['track_coverage_score'].to_numpy()[0]
        mseq_dtrav = main_subsequence_df['total_distance_traveled'].to_numpy()[0]
        all_subsequence_values_count_dict = self.subsequences_df[['n_intrusion_bins', 'len', 'len_excluding_repeats', 'len_excluding_intrusions', 'len_excluding_both']].sum(axis='index').to_dict()
        total_num_all_good_values = all_subsequence_values_count_dict['len_excluding_both']
        if total_num_all_good_values > 0:
            assert mseq_len_ignoring_intrusions_and_repeats <= total_num_all_good_values, f"num_longest_subsequence_good_values: {mseq_len_ignoring_intrusions_and_repeats}, total_num_all_good_values: {total_num_all_good_values}"
            mseq_len_ratio_ignoring_intrusions_and_repeats = (float(mseq_len_ignoring_intrusions_and_repeats) / float(total_num_all_good_values))
        else:
            mseq_len_ratio_ignoring_intrusions_and_repeats = 0.0
        return {
            'mseq_len': int(mseq_len),
            'mseq_len_ignoring_intrusions': int(mseq_len_ignoring_intrusions),
            'mseq_len_ignoring_intrusions_and_repeats': int(mseq_len_ignoring_intrusions_and_repeats),
            'mseq_len_ratio_ignoring_intrusions_and_repeats': mseq_len_ratio_ignoring_intrusions_and_repeats,
            'mseq_tcov': mseq_tcov,
            'mseq_dtrav': mseq_dtrav,
        }


    @function_attributes(short_name=None, tags=['time_bin'], input_requires=[], output_provides=[], uses=['.flat_time_window_edges', '.flat_time_window_centers'], used_by=[], creation_date='2024-12-12 09:39', related_items=[])
    def get_flat_time_bins_info(self):
        """ 
        bin_width, (x_starts, x_centers, x_ends), x_bins = a_partition_result.get_flat_time_bins_info()
        """
        flat_time_window_edges = self.flat_time_window_edges
        flat_time_window_centers = self.flat_time_window_centers
        # Flatten the positions_list to get all positions for setting y-limits
        # all_positions = np.concatenate(positions_list)
        num_flat_positions: int = self.n_flat_position_bins #len(all_positions)
        # print(f'num_flat_positions: {num_flat_positions}')
        # Prepare x-values for time bins
        if flat_time_window_edges is not None:
            ## Prefer edges over centers
            assert (len(flat_time_window_edges)-1) == num_flat_positions, f"(len(flat_time_window_edges)-1): {(len(flat_time_window_edges)-1)} and num_flat_positions: {num_flat_positions}"
            x_bins = deepcopy(flat_time_window_edges[:-1])  ## Left edges of bins
            bin_width: float = np.median(np.diff(x_bins))
            x_starts = x_bins
            x_centers = x_bins + (bin_width / 2.0)
            x_ends = x_bins + bin_width
        elif flat_time_window_centers is not None:
            assert len(flat_time_window_centers) == num_flat_positions, f"flat_time_window_centers must have the same length as positions, but len(flat_time_window_centers): {len(flat_time_window_centers)} and num_flat_positions: {num_flat_positions}"
            x_bins = deepcopy(flat_time_window_centers)
            bin_width: float = np.median(np.diff(x_bins))
            x_starts = x_bins - bin_width / 2
            x_centers = deepcopy(x_bins) # + (bin_width / 2.0)
            x_ends = x_bins + bin_width / 2
        else:
            ## Use indices as the x_bins
            x_bins = np.arange(num_flat_positions + 1)  # Time bin left edges, 0-indexed though
            bin_width: float = 1.0
            x_starts = x_bins[:-1]
            x_centers = deepcopy(x_starts) + (bin_width / 2.0)
            x_ends = x_bins[1:]
                    
        return bin_width, (x_starts, x_centers, x_ends), x_bins
    

    # ==================================================================================================================== #
    # Update/Recompute Functions                                                                                           #
    # ==================================================================================================================== #

    @function_attributes(short_name=None, tags=['sequence'], input_requires=[], output_provides=[], uses=['partition_subsequences_ignoring_repeated_similar_positions', 'partition_subsequences', 'merge_intrusions', 'rebuild_sequence_info_df'], used_by=['bin_wise_continuous_sequence_sort_score_fn'], creation_date='2024-11-27 11:12', related_items=[])
    @classmethod
    def init_from_positions_list(cls, a_most_likely_positions_list: NDArray, pos_bin_edges: NDArray, max_ignore_bins: int = 2, same_thresh: float = 4, max_jump_distance_cm: Optional[float]=None, flat_time_window_centers=None, flat_time_window_edges=None, decoder_track_length: Optional[float]=None, debug_print:bool=False, enable_debug_step_logging: bool=True,
                                 use_legacy_partition: Optional[bool]=None) -> "SubsequencesPartitioningResult":
        """ main initializer. ``use_legacy_partition`` (default ``cls.use_legacy_partition_by_default``) selects the pre-2026-12-10 partition/merge/intrusion rules. """

        if isinstance(a_most_likely_positions_list, list):
            a_most_likely_positions_list = np.array(a_most_likely_positions_list)

        partition_result = cls(flat_positions=deepcopy(a_most_likely_positions_list), pos_bin_edges=deepcopy(pos_bin_edges), max_ignore_bins=max_ignore_bins, same_thresh=same_thresh, max_jump_distance_cm=max_jump_distance_cm, decoder_track_length=decoder_track_length, flat_time_window_centers=flat_time_window_centers, flat_time_window_edges=flat_time_window_edges,
                               first_order_diff_lst=None, diff_split_indicies=None, split_indicies=None, low_magnitude_change_indicies=None, defer_initial_df_build=True,
                            )
        if use_legacy_partition is not None:
            partition_result._use_legacy_partition = bool(use_legacy_partition) ## plain instance attribute (not an attrs field), so older pickles still load

        ## 2024-05-09 Smarter method that can handle relatively constant decoded positions with jitter:
        partition_result.compute(debug_print=debug_print, enable_debug_step_logging=enable_debug_step_logging)

        return partition_result
    


    @function_attributes(short_name=None, tags=['near_equal', 'PhoOriginal', 'EXTRA'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-03 11:15', related_items=[])
    @classmethod
    def find_value_equiv_groups(cls, longest_sequence_subsequence: Union[List, NDArray], same_thresh_cm: float) -> Tuple[List, List]:
        """ returns the positions grouped by whether they are considered the same based on `same_thresh_cm`
        
        Usage:
        
        value_equiv_group_list, value_equiv_group_idxs_list = SubsequencesPartitioningResult.find_value_equiv_groups(longest_sequence_subsequence, same_thresh_cm=same_thresh_cm)
        
        """
        ## INPUTS: longest_sequence_subsequence
        value_equiv_group_list = []
        curr_accum_value_equiv_group = []

        value_equiv_group_idxs_list = []
        curr_accum_value_equiv_group_idxs = []

        initial_v = None
        for i, v in enumerate(longest_sequence_subsequence):
            if not np.isfinite(v):
                ## skip undefined (NaN) bins so they neither start/poison groups nor count as valid non-repeated values
                continue
            if initial_v is None:
                initial_v = v
                curr_accum_value_equiv_group.append(v) ## add to equiv group
                curr_accum_value_equiv_group_idxs.append(i)
            else:
                if np.abs((v - initial_v)) > same_thresh_cm:
                    # end this group
                    value_equiv_group_list.append(curr_accum_value_equiv_group) ## add this group to the groups list
                    value_equiv_group_idxs_list.append(curr_accum_value_equiv_group_idxs)
                    
                    curr_accum_value_equiv_group = [v, ] # reset accum
                    curr_accum_value_equiv_group_idxs = [i, ]
                    initial_v = v
                else:
                    # continue this group; keep initial_v anchored at the plateau start
                    curr_accum_value_equiv_group.append(v) ## add to equiv group
                    curr_accum_value_equiv_group_idxs.append(i)

        ## end for i, v ...
        # end any open groups:
        if (len(curr_accum_value_equiv_group) > 0) or (len(curr_accum_value_equiv_group_idxs) > 0):
            value_equiv_group_list.append(curr_accum_value_equiv_group) ## add this group to the groups list
            value_equiv_group_idxs_list.append(curr_accum_value_equiv_group_idxs)

        ## OUTPUTS: value_equiv_group_list, value_equiv_group_idxs_list
        return value_equiv_group_list, value_equiv_group_idxs_list


    @function_attributes(short_name=None, tags=['partition', 'PhoOriginal'], input_requires=[], output_provides=[], uses=['SubsequencesPartitioningResult', 'rebuild_sequence_info_df'], used_by=['compute'], creation_date='2024-05-09 02:47', related_items=[])
    @classmethod
    def partition_subsequences_ignoring_repeated_similar_positions(cls, a_most_likely_positions_list: Union[List, NDArray], same_thresh: float = 4.0, debug_print=False, **kwargs) -> dict:
        """ function partitions the list according to an iterative rule and the direction changes, ignoring changes less than or equal to `same_thresh`.
        
        NOTE: This helps "ignore" false-positive direction changes for bins with spatially-nearby (stationary) positions that happen to be offset in the wrong direction.
            It does !NOT! "bridge" discontiguous subsequences like `_compute_sequences_spanning_ignored_intrusions` was intended to do, that's a different problem.

            
        Usage:
            from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import partition_subsequences_ignoring_repeated_similar_positions

            # lst1 = [0, 3.80542, -3.80542, -19.0271, 0, -19.0271]
            # list_parts1, list_split_indicies1 = partition_subsequences_ignoring_repeated_similar_positions(lst=lst1) # [[0, 3.80542, -3.80542, 0, -19.0271]]

            # lst2 = [0, 3.80542, 5.0, -3.80542, -19.0271, 0, -19.0271]
            # list_parts2, list_split_indicies2 = partition_subsequences_ignoring_repeated_similar_positions(lst=lst2) # [[0, 3.80542, -3.80542], [-19.0271, 0, -19.0271]]

            
            ## 2024-05-09 Smarter method that can handle relatively constant decoded positions with jitter:
            partition_result1: SubsequencesPartitioningResult = partition_subsequences_ignoring_repeated_similar_positions(lst1, same_thresh=4)

        """
        if isinstance(a_most_likely_positions_list, list):
            a_most_likely_positions_list = np.array(a_most_likely_positions_list)
        a_most_likely_positions_list = np.asarray(a_most_likely_positions_list, dtype=float)

        ## Build diffs vs last finite position so NaN gaps defer splitting without resetting direction,
        ## while true reversals across a NaN still produce a finite direction change. Bit-identical when all finite.
        first_order_diff_lst = np.full(len(a_most_likely_positions_list), np.nan, dtype=float)
        last_finite_pos = None
        for _i, _pos in enumerate(a_most_likely_positions_list):
            if not np.isfinite(_pos):
                continue
            if last_finite_pos is None:
                first_order_diff_lst[_i] = 0.0
            else:
                first_order_diff_lst[_i] = float(_pos) - float(last_finite_pos)
            last_finite_pos = float(_pos)
        ## END for _i, _pos in enumerate(a_most_likely_positions_list)...
        assert len(first_order_diff_lst) == len(a_most_likely_positions_list), f"the prepend above should ensure that the sequence and its first-order diff are the same length."

        n_diff_bins: int = len(first_order_diff_lst)
        n_original_bins: int = n_diff_bins + 1

        list_parts = []
        first_order_diff_list_split_indicies = []
        sub_change_threshold_change_indicies = [] # indicies where a change in direction occurs but it's below the threshold indicated by `same_thresh`

        prev_accum_dir = None # sentinal value
        prev_accum = []

        for i, v in enumerate(first_order_diff_lst):
            if not np.isfinite(v):
                ## NaN gap: defer split (like curr_dir==0) without resetting prev_accum_dir
                prev_accum.append(v)
                continue
            curr_dir = np.sign(v) # either [-1, 0, +1]
            did_accum_dir_change: bool = (prev_accum_dir != curr_dir) and (curr_dir != 0) # curr_dir == 0 means that we DEFER the split
            if debug_print:
                print(f'i: {i}, v: {v}, curr_dir: {curr_dir}, prev_accum_dir: {prev_accum_dir}')

            if did_accum_dir_change: 
                if (np.abs(v) > same_thresh):
                    ## Exceeds the `same_thresh` indicating we want to use the change
                    ## sign changed, split here.
                    should_split: bool = True # (prev_accum_dir is None)
                    if (curr_dir != 0):
                        # only for non-zero directions should we set the prev_accum_dir, otherwise leave it what it was (or blank)
                        if prev_accum_dir is None:
                            should_split = False # don't split for the first direction change (since it's a change from None/0.0
                        if debug_print:
                            print(f'\t accum_dir changing! {prev_accum_dir} -> {curr_dir}')
                        prev_accum_dir = curr_dir
                        
                    # END if (curr_dir != 0):
                    if should_split:
                        if debug_print:
                            print(f'\t splitting.')
                        list_parts.append(prev_accum)
                        first_order_diff_list_split_indicies.append(i)
                        prev_accum = [] # zero the accumulator part
                        # prev_accum_dir = None # reset the accum_dir
                else:
                    # direction changed but it didn't exceed the threshold, a so-called "low-magnitude" change
                    # Keep prev_accum_dir so small reverse jitter stays inside the current subsequence;
                    # only |Δ| > same_thresh reversals split.
                    sub_change_threshold_change_indicies.append(i)
                # END if (np.abs(v) > same_thresh)
                
                ## accumulate the new entry, and potentially the change direction
                prev_accum.append(v)

            else:
                ## either below the threshold or the direction didn't change, continue accumulating
                prev_accum.append(v)
                

                # if curr_dir != 0:
                #     # only for non-zero directions should we set the prev_accum_dir, otherwise leave it what it was (or blank)
                #     prev_accum_dir = curr_dir

        # END for i, v in enu... 
        if len(prev_accum) > 0:
            # finish up with any points remaining
            list_parts.append(prev_accum)


        diff_split_indicies = np.array(first_order_diff_list_split_indicies)
        split_indicies = np.array(deepcopy(first_order_diff_list_split_indicies))# - 1
        # first_order_diff_list_split_indicies = diff_split_indicies + 1 # the +1 is because we pass a diff list/array which has one less index than the original array.
        # first_order_diff_list_split_indicies = deepcopy(diff_split_indicies) - 1 # try -1 
        sub_change_threshold_change_indicies = np.array(sub_change_threshold_change_indicies)
        
        # list_parts = [np.array(l) for l in list_parts]
        
        return dict(flat_positions=deepcopy(a_most_likely_positions_list), first_order_diff_lst=first_order_diff_lst, diff_split_indicies=diff_split_indicies, split_indicies=split_indicies,
                     low_magnitude_change_indicies=sub_change_threshold_change_indicies, same_thresh=same_thresh, **kwargs)
     

    @function_attributes(short_name=None, tags=['merge', '_compute_sequences_spanning_ignored_intrusions', 'PhoOriginal'], input_requires=['self.split_positions_arrays'], output_provides=['self.merged_split_positions_arrays', 'self.merged_split_position_flatindicies_arrays'], uses=['_compute_sequences_spanning_ignored_intrusions'], used_by=['compute'], creation_date='2024-11-27 08:17', related_items=['_compute_sequences_spanning_ignored_intrusions'])
    def merge_over_ignored_intrusions(self, max_ignore_bins: int = 2, max_jump_distance_cm: Optional[float]=None, should_skip_epoch_with_only_short_subsequences: bool = False, debug_print=False, enable_debug_step_logging: bool=True):
        """ an "intrusion" refers to one or more time bins that interrupt a longer sequence that would be monotonic if the intrusions were removed.

        The quintessential example would be a straight ramp that is interrupted by a single point discontinuity intrusion.  

        iNPUTS:
            split_first_order_diff_arrays: a list of split arrays of 1st order differences.
            continuous_sequence_lengths: a list of integer sequence lengths
            longest_sequence_start_idx: int - the sequence start index to start the scan in each direction
            max_ignore_bins: int = 2 - this means to disolve sequences shorter than 2 time bins if the sequences on each side are in the same direction

            
        REQUIRES: self.split_positions_arrays
        UPDATES: self.merged_split_positions_arrays
            
        Usage:

        HISTORY: 2024-11-27 08:18 based off of `_compute_sequences_spanning_ignored_intrusions`
        
        """
        def _subfn_resolve_overlapping_replacement_indicies(original_split_positions_arrays, replace_dict, debug_print=False):
            """ De-duplicates the replacement indicies. Prevents an issue that occurs when the replace keys overlap in indicies in `subsequence_replace_dict` that results in a net increase in number of bins in the merged output.
            captures: None
            

                        
            Example Problem Cases resolved by this function:
            #TODO 2024-11-28 09:38: - [X] Issue occurs when the replace keys overlap in indicies in `subsequence_replace_dict` that results in a net increase in number of bins in the merged output
            
            # Example 1))
            subsequence_replace_dict: {(0, 1, 2): (2, array([166.293, 100.721, 170.15, 170.15, 58.2919])), (1, 2, 3): (3, array([170.15, 170.15, 58.2919, 181.722]))}
            
            # Example 2))
            subsequence_replace_dict: {(2, 3, 4): (4, array([58.2919, 58.2919, 58.2919, 58.2919, 77.5778, 100.721, 58.2919, 58.2919])), (3, 4, 5): (5, array([100.721, 58.2919, 58.2919, 231.865])), (6, 7, 8): (8, array([58.2919, 58.2919, 58.2919, 58.2919, 185.579, 58.2919]))}
        
            AssertionError: final_out_subsequences_n_total_tbins (24) should equal the original n_total_tbins (21) but it does not!
                : final_out_subsequences: [array([189.436, 58.2919, 58.2919, 58.2919]), array([189.436, 185.579]), array([58.2919, 58.2919, 58.2919, 58.2919, 77.5778, 100.721, 58.2919, 58.2919]), array([100.721, 58.2919, 58.2919, 231.865]), array([58.2919, 58.2919, 58.2919, 58.2919, 185.579, 58.2919])]
                original_split_positions_arrays: [array([189.436, 58.2919, 58.2919, 58.2919]), array([189.436, 185.579]), array([58.2919, 58.2919, 58.2919, 58.2919, 77.5778]), array([100.721]), array([58.2919, 58.2919]), array([231.865]), array([58.2919, 58.2919, 58.2919, 58.2919]), array([185.579]), array([58.2919])]
                
            
            Usage
                deduplicated_replace_dict = resolve_overlapping_replacement_indicies(original_split_positions_arrays, subsequence_replace_dict)
                deduplicated_replace_dict
            """
            deduplicated_replace_dict = {}
            processed_indices = set()
            for idx_replace_list, (target_idx, replacement_subsequence) in replace_dict.items():
                non_duplicated_replacement_subsequence = []
                for a_replace_idx in idx_replace_list:
                    if a_replace_idx not in processed_indices:
                        non_duplicated_replacement_subsequence.extend(original_split_positions_arrays[a_replace_idx]) # get the original value of the subsequnce from the list and append it
                        processed_indices.add(a_replace_idx) ## add the idx to the set
                    else:
                        ## already found in set, indicates a duplicate is occuring that will need to be removed from this replacement
                        # replacement_subsequence
                        if debug_print:
                            print(f'WARN: skipping duplicated replacement index {a_replace_idx} from idx_replace_list: {idx_replace_list}')                        
                # END for a_replace_idx ...
                deduplicated_replace_dict[idx_replace_list] = (target_idx, np.array(non_duplicated_replacement_subsequence)) ## uses same `idx_replace_list` because we do want to replace these, but it updates the replacement list to be unique
                
            return deduplicated_replace_dict
        

        def _subfn_perform_merge_iteration(original_split_positions_arrays, max_ignore_bins: int = 2, max_jump_distance_cm: Optional[float]=None, should_skip_epoch_with_only_short_subsequences: bool = False, debug_print=False):
            """ only uses `self` in the call `self._compute_sequences_spanning_ignored_intrusions(...)` which is actually a classmethod, so this whole func could be a classmethod
            
            Captures: self, _subfn_resolve_overlapping_replacement_indicies
            
            original_split_positions_arrays, final_out_subsequences, (subsequence_replace_dict, subsequences_to_add, subsequences_to_remove, final_intrusion_idxs) = _subfn_perform_merge_iteration(original_split_positions_arrays,
                                                                                                                                                                                max_ignore_bins=max_ignore_bins, should_skip_epoch_with_only_short_subsequences=should_skip_epoch_with_only_short_subsequences, debug_print=debug_print)
            """
            # _tmp_merge_split_positions_arrays = deepcopy(original_split_positions_arrays)
            n_tbins_list = np.array([len(v) for v in original_split_positions_arrays])
            n_total_tbins: int = np.sum(n_tbins_list)
            is_subsequence_potential_intrusion = (n_tbins_list <= max_ignore_bins) ## any subsequence shorter than the max ignore distance
            ignored_subsequence_idxs = np.where(is_subsequence_potential_intrusion)[0]

            if debug_print:
                print(f'original_split_positions_arrays: {original_split_positions_arrays}')
            
            subsequences_to_add = [] # not used
            subsequences_to_remove = [] # not used
            subsequence_replace_dict = {}
            
            final_intrusion_idxs = []
            
            # (subsequence_replace_dict, subsequences_to_add, subsequences_to_remove)
            if (should_skip_epoch_with_only_short_subsequences and (np.all(is_subsequence_potential_intrusion))):
                if debug_print:
                    #TODO 2024-11-28 10:23: - [ ] This was previously thought to be the cause of an assertion, but it was later found that merging wasn't working properly in general and this was fixed by `_subfn_resolve_overlapping_replacement_indicies`
                    print(f'WARN: all subsequences are smaller than or equal in length to `max_ignore_bins`: {max_ignore_bins}, n_tbins_list: {n_tbins_list}. Not attempting to merge since we cannot tell which are intrusions.')
                final_out_subsequences = deepcopy(original_split_positions_arrays)

            else:
                # Iterate potential intrusions and bridge congruent longer flanks
                for intrusion_idx in ignored_subsequence_idxs:
                    active_intrusion_pos = deepcopy(original_split_positions_arrays[intrusion_idx])
                    len_intrusion: int = len(active_intrusion_pos)
                    if debug_print:
                        print(f'intrusion_idx: {intrusion_idx}, active_intrusion: {active_intrusion_pos}')
                    (left_congruent_flanking_sequence, left_congruent_flanking_index), (right_congruent_flanking_sequence, right_congruent_flanking_index) = self._compute_sequences_spanning_ignored_intrusions(original_split_positions_arrays,
                                                                                                                                            n_tbins_list, target_subsequence_idx=int(intrusion_idx), max_ignore_bins=max_ignore_bins)
                    if left_congruent_flanking_sequence is None:
                        left_congruent_flanking_sequence = []
                    if right_congruent_flanking_sequence is None:
                        right_congruent_flanking_sequence = []
                    len_left_flank: int = len(left_congruent_flanking_sequence)
                    len_right_flank: int = len(right_congruent_flanking_sequence)

                    ## Require both flanks, and at least one flank longer than the intrusion itself
                    if (len_left_flank == 0) or (len_right_flank == 0):
                        if debug_print:
                            print(f'\tWARN: merge NULL, missing flank. Skipping intrusion_idx={intrusion_idx}')
                        continue
                    if (len_left_flank <= len_intrusion) and (len_right_flank <= len_intrusion):
                        if debug_print:
                            print(f'\tWARN: merge NULL, both flanks <= intrusion length ({len_intrusion}). Skipping')
                        continue

                    left_dir = self._subsequence_travel_direction(left_congruent_flanking_sequence)
                    right_dir = self._subsequence_travel_direction(right_congruent_flanking_sequence)
                    if (left_dir == 0) or (right_dir == 0) or (left_dir != right_dir):
                        if debug_print:
                            print(f'\tWARN: merge NULL, flank directions incongruent (left={left_dir}, right={right_dir}). Skipping')
                        continue

                    is_merge_jump_distance_too_large: bool = False
                    if max_jump_distance_cm is not None:
                        merge_bridge_edges_jump_distance: float = np.abs(right_congruent_flanking_sequence[0] - left_congruent_flanking_sequence[-1])
                        is_merge_jump_distance_too_large = (merge_bridge_edges_jump_distance > max_jump_distance_cm)

                    if is_merge_jump_distance_too_large:
                        if debug_print:
                            print(f'\tWARN: merge NULL, bridge jump too large. Skipping')
                        continue

                    ## Bridge left + intrusion + right
                    new_subsequence = np.array([*left_congruent_flanking_sequence, *active_intrusion_pos, *right_congruent_flanking_sequence])
                    replace_idx_tuple = tuple(np.arange(left_congruent_flanking_index, (right_congruent_flanking_index + 1)).tolist())
                    for an_idx_to_remove in replace_idx_tuple:
                        subsequences_to_remove.append(original_split_positions_arrays[an_idx_to_remove])
                    subsequences_to_add.append(new_subsequence)
                    subsequence_replace_dict[replace_idx_tuple] = (left_congruent_flanking_index, new_subsequence)
                    final_intrusion_idxs.append(active_intrusion_pos)
                    if debug_print:
                        print(f'\tbridged new_subsequence: {new_subsequence}')
                ## END for intrusion_idx in ignored_subsequence_idxs...
                ## detect and prevent overlaps in the replacements, could also fix by finding and replacing iteratively?    
                if debug_print:
                    print(f'subsequence_replace_dict: {subsequence_replace_dict}')
                deduplicated_replace_dict = _subfn_resolve_overlapping_replacement_indicies(original_split_positions_arrays, subsequence_replace_dict, debug_print=debug_print)
                
                if debug_print:
                    print(f'deduplicated_replace_dict: {deduplicated_replace_dict}')
                    
                ## replace with the deduplicated replace dict
                subsequence_replace_dict = deduplicated_replace_dict
                

                final_out_subsequences = []
                replace_idxs = [v[0] for k, v in subsequence_replace_dict.items()]
                replace_idx_value_dict = {v[0]:v[1] for k, v in subsequence_replace_dict.items()} # will there be possible duplicates?
                
                any_remove_idxs = flatten([k for k, v in subsequence_replace_dict.items()])
                
                for a_subsequence_idx, a_subsequence, a_n_tbins, is_potentially_ignored_intrusion in zip(np.arange(len(n_tbins_list)), original_split_positions_arrays, n_tbins_list, is_subsequence_potential_intrusion):
                        is_curr_subsequence_idx_in_replace_list = False
                        if a_subsequence_idx in replace_idxs:
                            # the index to be replaced
                            replacement_subsequence = replace_idx_value_dict[a_subsequence_idx]
                            if debug_print:
                                print(f'final: replacing subsequence[{a_subsequence_idx}] ({a_subsequence}) with {replacement_subsequence}.')
                            final_out_subsequences.append(replacement_subsequence)
                            
                        elif a_subsequence_idx in any_remove_idxs:
                            ## to be excluded only
                            pass
                        else:
                            # included and unmodified
                            final_out_subsequences.append(a_subsequence)
                # END for a_subsequence_idx, a_subsequence, ...
                
            ## check validity of merge result
            final_out_subsequences_n_tbins_list = np.array([len(v) for v in final_out_subsequences])
            final_out_subsequences_n_total_tbins: int = np.sum(final_out_subsequences_n_tbins_list)
            assert final_out_subsequences_n_total_tbins == n_total_tbins, f"final_out_subsequences_n_total_tbins ({final_out_subsequences_n_total_tbins}) should equal the original n_total_tbins ({n_total_tbins}) but it does not!\n\t: final_out_subsequences: {final_out_subsequences}\n\toriginal_split_positions_arrays: {original_split_positions_arrays}"

            return original_split_positions_arrays, final_out_subsequences, (subsequence_replace_dict, subsequences_to_add, subsequences_to_remove, final_intrusion_idxs)
        


        # ==================================================================================================================== #
        # BEGIN FUNCTION BODY                                                                                                  #
        # ==================================================================================================================== #

        ## INPUTS: split_first_order_diff_arrays, continuous_sequence_lengths, max_ignore_bins
        assert self.split_positions_arrays is not None
        original_split_positions_arrays = deepcopy(self.split_positions_arrays)

        if debug_print:
            print(f'original_split_positions_arrays: {original_split_positions_arrays}')
        

        ## Begin by finding only the longest sequence
        n_tbins_list = np.array([len(v) for v in original_split_positions_arrays])
        
        is_subsequence_potential_intrusion = (n_tbins_list <= max_ignore_bins) ## any subsequence shorter than the max ignore distance
        
        # call `_subfn_perform_merge_iteration` ______________________________________________________________________________ #
        original_split_positions_arrays, final_out_subsequences, (subsequence_replace_dict, subsequences_to_add, subsequences_to_remove, final_intrusion_idxs) = _subfn_perform_merge_iteration(original_split_positions_arrays,
                                                                                                                                                                            max_ignore_bins=max_ignore_bins, max_jump_distance_cm=max_jump_distance_cm, should_skip_epoch_with_only_short_subsequences=should_skip_epoch_with_only_short_subsequences, debug_print=debug_print)

        ## OUTPUTS: final_out_subsequences
        final_out_subsequences = [v for v in final_out_subsequences if len(v) > 0] ## only non-empty subsequences

        # Update Self ________________________________________________________________________________________________________ #
        ## update self properties
        self.merged_split_positions_arrays = deepcopy(final_out_subsequences)
        self.merged_split_position_flatindicies_arrays = NumpyHelpers.split(self.flat_position_indicies, self.merged_split_indicies) 
        

        if enable_debug_step_logging:
            self._debug_steps_split_positions_arrays['merged'] = deepcopy(self.merged_split_positions_arrays)
            

        # self.bridged_intrusion_bin_indicies = final_intrusion_idxs
        
        if len(final_intrusion_idxs) > 0:
            if debug_print:
                print(f'final_intrusion_idxs: {final_intrusion_idxs}')
        
        return original_split_positions_arrays, final_out_subsequences, (subsequence_replace_dict, subsequences_to_add, subsequences_to_remove, final_intrusion_idxs)


    @function_attributes(short_name=None, tags=['partition', '_DEP'], input_requires=['self.merged_split_positions_arrays'], output_provides=['self.merged_split_positions_arrays'], uses=[], used_by=['compute'], creation_date='2024-12-11 23:42', related_items=[])
    def enforce_max_jump_distance(self, max_jump_distance_cm: float = 60.0, debug_print=False, enable_debug_step_logging: bool=True):
        """ an "intrusion" refers to one or more time bins that interrupt a longer sequence that would be monotonic if the intrusions were removed.

        The quintessential example would be a straight ramp that is interrupted by a single point discontinuity intrusion.  

        iNPUTS:
            split_first_order_diff_arrays: a list of split arrays of 1st order differences.
            continuous_sequence_lengths: a list of integer sequence lengths
            longest_sequence_start_idx: int - the sequence start index to start the scan in each direction
            max_ignore_bins: int = 2 - this means to disolve sequences shorter than 2 time bins if the sequences on each side are in the same direction

            
        REQUIRES: self.merged_split_positions_arrays, self.split_positions_arrays
        UPDATES: self.merged_split_positions_arrays
            
        Usage:

        HISTORY: 2024-11-27 08:18 based off of `_compute_sequences_spanning_ignored_intrusions`
        
        """
        # ==================================================================================================================== #
        # BEGIN FUNCTION BODY                                                                                                  #
        # ==================================================================================================================== #

        ## INPUTS: split_first_order_diff_arrays, continuous_sequence_lengths, max_ignore_bins
        # assert self.split_positions_arrays is not None
        # original_split_positions_arrays = deepcopy(self.split_positions_arrays)
        # original_active_split_positions_arrays = deepcopy(self.split_positions_arrays)
        assert self.merged_split_positions_arrays is not None
        original_active_split_positions_arrays = deepcopy(self.merged_split_positions_arrays) # used merged version
        assert original_active_split_positions_arrays is not None
        # if debug_print:
            # print(f'original_split_positions_arrays: {original_split_positions_arrays}, original_merged_split_positions_arrays: {original_merged_split_positions_arrays}')
        

        ## Begin by finding only the longest sequence
        # n_tbins_list = np.array([len(v) for v in original_split_positions_arrays])
        first_order_diff_value_exceeeding_jump_distance_indicies = []
        
        # new_merged_split_positions_arrays = deepcopy(original_merged_split_positions_arrays)
        

        split_lengths = [len(v) for v in original_active_split_positions_arrays]
        original_split_indicies = np.cumsum(split_lengths)
        split_subsequence_flatindicies_list = [v for v in NumpyHelpers.split(self.flat_position_indicies, original_split_indicies) if len(v) > 0] # exclude empty subsequences
        assert len(split_subsequence_flatindicies_list) == len(original_active_split_positions_arrays), f"must have same number of position_subsequences and time_subsequences, got {len(split_subsequence_flatindicies_list)} vs {len(original_active_split_positions_arrays)}"
        assert np.all(np.array([len(v) for v in split_subsequence_flatindicies_list]) == split_lengths) #, f"times and positions for each subsequence must match!"
        
        if debug_print:
            print(f'original_split_indicies: {original_split_indicies}')
        updated_split_indicies = deepcopy(original_split_indicies.tolist()) ## NEW
        
        for a_subsequence_idx, (a_subsequence_flatindicies, a_subsequence) in enumerate(zip(split_subsequence_flatindicies_list, original_active_split_positions_arrays)):
            if debug_print:
                print(f'subsequence[{a_subsequence_idx}]:{a_subsequence_flatindicies} || {a_subsequence}')

            ## iterate through subsequences
            a_subsequence_first_order_diff = np.diff(a_subsequence, n=1) ## these diffs are AFTER the bin they should split on. A split on the last bin should always be neglected (right?)
            does_diff_jump_exceed_max = (np.abs(a_subsequence_first_order_diff) > max_jump_distance_cm)
            num_jumps_exceeding_max: int = np.count_nonzero(does_diff_jump_exceed_max)
            _subseq_rel_jump_exceeds_max_diff_edge_idxs = np.where(does_diff_jump_exceed_max)[0] ## subsequence-relative diff edges (between i and i+1)
            ## Split after the jump so the destination bin starts the new fragment (diff_idx + 1)
            _subseq_rel_split_idxs = _subseq_rel_jump_exceeds_max_diff_edge_idxs + 1
            _subseq_rel_split_idxs = _subseq_rel_split_idxs[_subseq_rel_split_idxs < len(a_subsequence_flatindicies)]
            
            abs_flatindicies_jump_exceeds_max = a_subsequence_flatindicies[_subseq_rel_split_idxs]
            if debug_print:
                print(f'abs_flatindicies_jump_exceeds_max: {abs_flatindicies_jump_exceeds_max}')
            
            if num_jumps_exceeding_max > 0:
                if debug_print:
                    print(f'does_jump_exceed_max: {does_diff_jump_exceed_max}')
                # a_split_subsequence = NumpyHelpers.split(a_subsequence, _subseq_rel_jump_exceeds_max_diff_edge_idxs)
                first_order_diff_value_exceeeding_jump_distance_indicies.extend(abs_flatindicies_jump_exceeds_max) ## keep track of splits
                updated_split_indicies.extend(abs_flatindicies_jump_exceeds_max) ## update new split indicies 
                
        ## OUTPUTS: final_out_subsequences, updated_split_indicies
        
        updated_split_indicies = np.unique(updated_split_indicies) ## sorts them ascending AND removes duplicate values
        new_active_split_flatindicies_arrays = NumpyHelpers.split(self.flat_position_indicies, updated_split_indicies)
        new_active_split_positions_arrays = NumpyHelpers.split(self.flat_positions, updated_split_indicies)
        if debug_print:
            print(f'first_order_diff_value_exceeeding_jump_distance_indicies: {first_order_diff_value_exceeeding_jump_distance_indicies}')            

            print(f'updated_split_indicies: {updated_split_indicies}')
            print(f'new_active_split_flatindicies_arrays: {new_active_split_flatindicies_arrays}')
            print(f'new_active_split_positions_arrays: {new_active_split_positions_arrays}')
            
        

        # Update Self ________________________________________________________________________________________________________ #
        ## update self properties
        # self.merged_split_positions_arrays = deepcopy(final_out_subsequences)
        
        # self.bridged_intrusion_bin_indicies = final_intrusion_idxs

        first_order_diff_value_exceeeding_jump_distance_indicies = np.array(first_order_diff_value_exceeeding_jump_distance_indicies)
        if len(first_order_diff_value_exceeeding_jump_distance_indicies) > 0:
            if debug_print:
                print(f'first_order_diff_value_exceeeding_jump_distance_indicies: {first_order_diff_value_exceeeding_jump_distance_indicies}')
                print(f'\toriginal_merged_split_positions_arrays: {original_active_split_positions_arrays}')
                print(f'\tnew_merged_split_positions_arrays: {new_active_split_positions_arrays}')
                
            new_active_split_positions_arrays = [v for v in new_active_split_positions_arrays if len(v) > 0] ## exclude empty subsequences
            self.merged_split_positions_arrays = deepcopy(new_active_split_positions_arrays)
            self.merged_split_position_flatindicies_arrays = NumpyHelpers.split(self.flat_position_indicies, self.merged_split_indicies) 
            

        if enable_debug_step_logging:
            self._debug_steps_split_positions_arrays['post_enforce_max_jump_distance'] = deepcopy(new_active_split_positions_arrays)


        return new_active_split_positions_arrays, first_order_diff_value_exceeeding_jump_distance_indicies
    
       
    @function_attributes(short_name=None, tags=['partition', 'max_jump_distance', 'split', 'subsequences'], input_requires=['self.merged_split_positions_arrays','self.position_bins_info_df'], output_provides=['self.merged_split_positions_arrays'], uses=[], used_by=['compute'], creation_date='2024-12-17 14:03', related_items=[])
    def new_simple_split_main_subsequence_on_max_jump_distance(self, debug_print=False, enable_debug_step_logging: bool=True):
        """
        
        Replaces: `enforce_max_jump_distance`

        The quintessential example would be a straight ramp that is interrupted by a single point discontinuity intrusion.  

        iNPUTS:
            split_first_order_diff_arrays: a list of split arrays of 1st order differences.
            continuous_sequence_lengths: a list of integer sequence lengths
            longest_sequence_start_idx: int - the sequence start index to start the scan in each direction
            max_ignore_bins: int = 2 - this means to disolve sequences shorter than 2 time bins if the sequences on each side are in the same direction

            
        REQUIRES: self.merged_split_positions_arrays, self.split_positions_arrays
        UPDATES: self.merged_split_positions_arrays
            
        Usage:

        HISTORY: 2024-11-27 08:18 based off of `_compute_sequences_spanning_ignored_intrusions`
        
        """        
        # ==================================================================================================================== #
        # BEGIN FUNCTION BODY                                                                                                  #
        # ==================================================================================================================== #

        ## INPUTS: split_first_order_diff_arrays, continuous_sequence_lengths, max_ignore_bins
        # assert self.split_positions_arrays is not None
        # original_split_positions_arrays = deepcopy(self.split_positions_arrays)
        # original_active_split_positions_arrays = deepcopy(self.split_positions_arrays)
        assert self.merged_split_positions_arrays is not None
        exceeding_jump_distance_split_indicies = []
        
        ## Begin by finding only the longest sequence
        # n_tbins_list = np.array([len(v) for v in original_split_positions_arrays])

        ## INPUTS: partition_result
        main_subsequence_only_df = self.subsequences_df[self.subsequences_df['is_main']]
        main_subsequence_idx = main_subsequence_only_df['subsequence_idx'].to_numpy()[0]
        # main_subsequence_only_df['flat_idx_first', 'flat_idx_last', 'flat_idx_first']

        subseq_idx_arr = self.position_bins_info_df['subsequence_idx'].to_numpy()
        is_intrusion_arr = self.position_bins_info_df['is_intrusion'].to_numpy()
        pos_arr = self.position_bins_info_df['pos'].to_numpy()
        flat_idx_arr = self.position_bins_info_df['flat_idx'].to_numpy()
        non_intrusion_mask = np.logical_not(is_intrusion_arr)
        if np.any(non_intrusion_mask):
            main_non_intrusion_mask = (subseq_idx_arr == main_subsequence_idx) & non_intrusion_mask
            if not np.any(main_non_intrusion_mask):
                raise KeyError(main_subsequence_idx) ## same as partition_df_dict[main_subsequence_idx] when main is all-intrusion
            main_non_intrusion_pos = pos_arr[main_non_intrusion_mask]
            main_non_intrusion_flat_idx = flat_idx_arr[main_non_intrusion_mask]
            if (self.max_jump_distance_cm is not None) and (len(main_non_intrusion_pos) > 1):
                _finite_mask = np.isfinite(main_non_intrusion_pos)
                _finite_pos = main_non_intrusion_pos[_finite_mask]
                _finite_flat_idx = main_non_intrusion_flat_idx[_finite_mask]
                if len(_finite_pos) > 1:
                    exceeding_jump_distance_split_indicies = _finite_flat_idx[1:][np.abs(np.diff(_finite_pos)) > self.max_jump_distance_cm]


        # partition_result.split_indicies
        if len(exceeding_jump_distance_split_indicies) > 0:
            new_merged_split_indicies = deepcopy(self.merged_split_indicies).tolist()
            new_merged_split_indicies.extend(exceeding_jump_distance_split_indicies)
            new_merged_split_indicies = np.unique(new_merged_split_indicies) ## sort them and get only the uniques

            new_active_split_positions_arrays = np.split(deepcopy(self.flat_positions), new_merged_split_indicies)
            new_active_split_positions_arrays = [v for v in new_active_split_positions_arrays if len(v) > 0] ## drop zero entries. 2024-12-17 14:15 Why are there zero-length entries?
            

            self.merged_split_positions_arrays = new_active_split_positions_arrays
            self.merged_split_position_flatindicies_arrays = NumpyHelpers.split(deepcopy(self.flat_position_indicies), self.merged_split_indicies) 
        else:
            new_active_split_positions_arrays = deepcopy(self.merged_split_positions_arrays)
            exceeding_jump_distance_split_indicies = [] ## no changes

        if enable_debug_step_logging:
            self._debug_steps_split_positions_arrays['post_new_simple_split_main_subsequence_on_max_jump_distance'] = deepcopy(new_active_split_positions_arrays)


        return new_active_split_positions_arrays, exceeding_jump_distance_split_indicies
    
    


    @classmethod
    def _subsequence_travel_direction(cls, subseq) -> int:
        """Net travel sign of a position subsequence: -1, 0, or +1. Ignores NaNs."""
        arr = np.asarray(subseq, dtype=float)
        finite = arr[np.isfinite(arr)]
        if len(finite) < 2:
            return 0
        return int(np.sign(finite[-1] - finite[0]))


    @function_attributes(short_name=None, tags=['merge', 'intrusion', 'subsequences'], input_requires=[], output_provides=[], uses=[], used_by=['self.merge_over_ignored_intrusions'], creation_date='2024-12-04 04:43', related_items=[])
    @classmethod
    def _compute_sequences_spanning_ignored_intrusions(cls, subsequence_list, continuous_sequence_lengths, target_subsequence_idx: int, max_ignore_bins: int = 2):
        """Return immediate left/right flanks around an intrusion at `target_subsequence_idx`.

        `target_subsequence_idx` must be a short intrusion (`len <= max_ignore_bins`). Flanks are the
        adjacent subsequences at idx±1 (not further neighbors).
        """
        assert len(subsequence_list) == len(continuous_sequence_lengths), f"subsequence_list and continuous_sequence_lengths must be the same length, got {len(subsequence_list)} vs {len(continuous_sequence_lengths)}"

        left_congruent_flanking_index = None
        left_congruent_flanking_sequence = None
        right_congruent_flanking_index = None
        right_congruent_flanking_sequence = None

        if is_valid_sequence_index(subsequence_list, (target_subsequence_idx - 1)):
            left_congruent_flanking_index = (target_subsequence_idx - 1)
            left_congruent_flanking_sequence = list(subsequence_list[left_congruent_flanking_index])

        if is_valid_sequence_index(subsequence_list, (target_subsequence_idx + 1)):
            right_congruent_flanking_index = (target_subsequence_idx + 1)
            right_congruent_flanking_sequence = list(subsequence_list[right_congruent_flanking_index])

        return (left_congruent_flanking_sequence, left_congruent_flanking_index), (right_congruent_flanking_sequence, right_congruent_flanking_index)


    @function_attributes(short_name=None, tags=['UNUSED', 'WORKING'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-13 12:25', related_items=[])
    @classmethod
    def determine_directionality(cls, subseq: NDArray, return_normalized: bool=True) -> float:
        """ determines the directionality of a subsequence between -1 and +1
        
        """
        if isinstance(subseq, list):
            subseq = np.array(subseq)

        first_order_diff_lst = np.diff(subseq, n=1) # , prepend=[subseq[0]]

        n_diff_bins: int = len(first_order_diff_lst)
        n_original_bins: int = n_diff_bins + 1
        
        n_nonzero_diff_bins: int = np.sum(np.nonzero(first_order_diff_lst)) # len(first_order_diff_lst)
    
        sign_diff = np.sign(first_order_diff_lst) # -1, 0, +1 for each change    
        sign_total = np.sum(sign_diff)
        n_nonzero_sign_bins: int = np.sum(np.nonzero(sign_diff)) # len(first_order_diff_lst)
    
        if not return_normalized:
            return sign_total
        else:
            norm_sign_total = sign_total / float(n_nonzero_sign_bins) # float(len(sign_diff))
            return norm_sign_total
        
        # np.sum(first_order_diff_lst) / float(n_diff_bins))

        # diffs = [subseq[i+1] - subseq[i] for i in range(len(subseq)-1)]
        # if all(diff > 0 for diff in diffs):
        #     return 'increasing'
        # elif all(diff < 0 for diff in diffs):
        #     return 'decreasing'
        # else:
        #     return 'none'
        

    def _is_legacy_partition(self) -> bool:
        """True when this instance uses the pre-2026-12-10 rules (per-instance ``_use_legacy_partition``, else ``use_legacy_partition_by_default``)."""
        flag = getattr(self, '_use_legacy_partition', None)
        return bool(type(self).use_legacy_partition_by_default) if (flag is None) else bool(flag)


    def _intrusion_flat_mask(self) -> Optional[NDArray]:
        """Per-bin ``is_intrusion`` mask (length ``n_flat_position_bins``), or None before partitioning.

        Non-legacy: off-path blips plus bins of short pieces that were actually bridged (stored by ``_partition_merge_and_enforce_fixed``).
        Legacy (or objects computed before 2026-12-10): every pre-merge piece of ``<= max_ignore_bins`` bins, bridged or not.
        """
        stored = getattr(self, '_intrusion_flat_mask_arr', None)
        if (not self._is_legacy_partition()) and (stored is not None) and (len(stored) == self.n_flat_position_bins):
            return np.asarray(stored, dtype=bool)
        if self.split_positions_arrays is None:
            return None
        split_lengths = np.array([len(v) for v in self.split_positions_arrays], dtype=np.int64)
        return np.repeat(split_lengths <= int(self.max_ignore_bins), split_lengths)


    def _partition_merge_and_enforce_fixed(self, debug_print=False, enable_debug_step_logging: bool=True):
        """Non-legacy partition/merge/jump enforcement. Fixes F6 and F8-F11 of the 2026-12-10 evaluation; uses only ``same_thresh``, ``max_ignore_bins``, ``max_jump_distance_cm``.

        1. Off-path blips (``detect_off_path_intrusions``, <= ``max_ignore_bins`` bins) are intrusions and do not take part in direction splitting (F8).
        2. Direction splits come from ``hysteresis_monotone_legs`` on the remaining finite positions: a reversal splits once the path retreats more
           than ``same_thresh`` from its running extremum, even in small steps (F6, F7). Split = first bin after the extremum.
        3. Short pieces (<= ``max_ignore_bins`` bins) between two same-direction flanks are bridged, repeated until nothing changes (F9). Only bridged
           pieces and blips are intrusions (F10). The bridge jump is measured between the flanks' nearest non-intrusion bins.
        4. Every merged subsequence is split wherever consecutive non-intrusion positions jump more than ``max_jump_distance_cm`` (F11).
        Sets the same attributes as the legacy path, plus ``_intrusion_flat_mask_arr``.
        """
        if enable_debug_step_logging:
            self._debug_steps_split_positions_arrays['initial'] = deepcopy([self.flat_positions])
        pos = np.asarray(self.flat_positions, dtype=float)
        n_flat = int(len(pos))
        same_thresh = float(self.same_thresh)
        max_ignore = int(self.max_ignore_bins)
        ## first-order diffs vs the last finite position (same convention as the legacy partition):
        first_order_diff_lst = np.full((n_flat,), np.nan, dtype=float)
        finite_idx = np.flatnonzero(np.isfinite(pos))
        if len(finite_idx) > 0:
            first_order_diff_lst[finite_idx[0]] = 0.0
            first_order_diff_lst[finite_idx[1:]] = np.diff(pos[finite_idx])

        ## times for the line fits (bin centers when known; otherwise uniform bins):
        t_all = np.asarray(self.flat_time_window_centers, dtype=float) if ((self.flat_time_window_centers is not None) and (len(self.flat_time_window_centers) == n_flat)) else np.arange(n_flat, dtype=float)
        is_intr = np.zeros((n_flat,), dtype=bool)
        if len(finite_idx) >= 3:
            is_intr[finite_idx[detect_off_path_intrusions(pos[finite_idx], t_all[finite_idx], same_thresh_cm=same_thresh, max_ignore_bins=max_ignore)]] = True

        ## 2. hysteresis direction splits on finite, non-blip bins:
        clean_idx = np.flatnonzero(np.isfinite(pos) & (~is_intr))
        split_indicies: List[int] = []
        low_mag: List[int] = []
        if len(clean_idx) > 0:
            legs = hysteresis_monotone_legs(pos[clean_idx], same_thresh_cm=same_thresh)
            for (leg_start, _run_start, leg_stop, leg_dir) in legs:
                if leg_start > 0:
                    split_indicies.append(int(clean_idx[leg_start - 1]) + 1)
                if leg_dir != 0:
                    leg_steps = np.diff(pos[clean_idx[leg_start:leg_stop]])
                    low_mag.extend([int(clean_idx[leg_start + 1 + k]) for k in np.flatnonzero(np.sign(leg_steps) == -leg_dir)])
            ## END for (leg_start, _run_start, leg_stop, leg_dir) in legs...
        split_indicies_arr = np.array(sorted(set(split_indicies)), dtype=int)
        self.__dict__.update(dict(first_order_diff_lst=first_order_diff_lst, diff_split_indicies=deepcopy(split_indicies_arr), split_indicies=split_indicies_arr, low_magnitude_change_indicies=np.array(sorted(low_mag), dtype=int)))
        self.split_positions_arrays = [x for x in NumpyHelpers.split(pos, split_indicies_arr) if len(x) > 0]
        self.split_position_flatindicies_arrays = NumpyHelpers.split(self.flat_position_indicies, split_indicies_arr)
        if enable_debug_step_logging:
            self._debug_steps_split_positions_arrays['partition_ignoring_repeated'] = deepcopy(self.split_positions_arrays)

        ## 3. iterative bridging of short pieces between same-direction flanks:
        bounds = [0, *split_indicies_arr.tolist(), n_flat]
        pieces: List[List[int]] = [[int(bounds[i]), int(bounds[i + 1])] for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]

        def _subfn_clean_vals(a_piece: List[int]) -> NDArray:
            sl = slice(a_piece[0], a_piece[1])
            vals = pos[sl]
            return vals[np.isfinite(vals) & (~is_intr[sl])]

        bridged_values: List[NDArray] = []
        did_merge = True
        while did_merge:
            did_merge = False
            for j in range(1, len(pieces) - 1):
                a0, a1 = pieces[j]
                len_intr = int(a1 - a0)
                if len_intr > max_ignore:
                    continue
                left, right = pieces[j - 1], pieces[j + 1]
                if ((left[1] - left[0]) <= len_intr) and ((right[1] - right[0]) <= len_intr):
                    continue
                lv, rv = _subfn_clean_vals(left), _subfn_clean_vals(right)
                if (len(lv) < 2) or (len(rv) < 2):
                    continue
                l_dir, r_dir = int(np.sign(lv[-1] - lv[0])), int(np.sign(rv[-1] - rv[0]))
                if (l_dir == 0) or (l_dir != r_dir):
                    continue
                if (self.max_jump_distance_cm is not None) and (abs(float(rv[0]) - float(lv[-1])) > float(self.max_jump_distance_cm)):
                    continue
                bridged_values.append(deepcopy(pos[a0:a1]))
                is_intr[a0:a1] = True
                pieces[j - 1:j + 2] = [[int(left[0]), int(right[1])]]
                did_merge = True
                break
            ## END for j in range(1, len(pieces) - 1)...
        ## END while did_merge...

        ## 4. split every merged subsequence at jumps between consecutive non-intrusion positions:
        final_bounds: List[int] = []
        for (p0, p1) in pieces:
            final_bounds.append(int(p0))
            if self.max_jump_distance_cm is None:
                continue
            p_clean = np.arange(p0, p1)[np.isfinite(pos[p0:p1]) & (~is_intr[p0:p1])]
            if len(p_clean) > 1:
                jump_k = np.flatnonzero(np.abs(np.diff(pos[p_clean])) > float(self.max_jump_distance_cm))
                final_bounds.extend([int(p_clean[k + 1]) for k in jump_k])
        ## END for (p0, p1) in pieces...
        merged_split_at = np.array(sorted(set(b for b in final_bounds if 0 < b < n_flat)), dtype=int)
        self.merged_split_positions_arrays = [x for x in NumpyHelpers.split(pos, merged_split_at) if len(x) > 0]
        self.merged_split_position_flatindicies_arrays = NumpyHelpers.split(self.flat_position_indicies, self.merged_split_indicies)
        self._intrusion_flat_mask_arr = is_intr.copy()
        self.bridged_intrusion_bin_indicies = bridged_values ## same content as the legacy path (positions of bridged pieces)
        if enable_debug_step_logging:
            self._debug_steps_split_positions_arrays['merged'] = deepcopy(self.merged_split_positions_arrays)


    def _partition_merge_and_enforce(self, debug_print=False, enable_debug_step_logging: bool=True):
        """Partition, merge ignored-intrusions, and enforce max jump distance. Does not build info DataFrames."""
        if not self._is_legacy_partition():
            return self._partition_merge_and_enforce_fixed(debug_print=debug_print, enable_debug_step_logging=enable_debug_step_logging)
        if enable_debug_step_logging:
            self._debug_steps_split_positions_arrays['initial'] = deepcopy([self.flat_positions]) ## list with just flat positions in it
        
        partition_result_dict = self.partition_subsequences_ignoring_repeated_similar_positions(a_most_likely_positions_list=self.flat_positions, flat_time_window_centers=self.flat_time_window_centers, flat_time_window_edges=self.flat_time_window_edges, 
                                                                                                same_thresh=self.same_thresh, max_ignore_bins=self.max_ignore_bins, debug_print=debug_print)  # Add 1 because np.diff reduces the index by 1

        self.__dict__.update(partition_result_dict) ## update self from the result - first_order_diff_lst, diff_split_indicies, split_indicies, low_magnitude_change_indicies

        # Pho Method 2024-11-04 - Pre 2pm ____________________________________________________________________________________ #
        # # Set `partition_result.split_positions_arrays` ______________________________________________________________________ #
        # active_split_indicies = deepcopy(partition_result.split_indicies) ## this is what it should be, but all the splits are +1 later than they should be
        # active_split_indicies = deepcopy(partition_result.diff_split_indicies) - 1 ## this is what it should be, but all the splits are +1 later than they should be
        active_split_indicies = self.split_indicies ## this is what it should be, but all the splits are +1 later than they should be
        split_most_likely_positions_arrays = NumpyHelpers.split(self.flat_positions, active_split_indicies)
        ## Drop empty subsequences
        split_most_likely_positions_arrays = [x for x in split_most_likely_positions_arrays if len(x) > 0] ## only non-empty subsequences
        self.split_positions_arrays = split_most_likely_positions_arrays
        self.split_position_flatindicies_arrays = NumpyHelpers.split(self.flat_position_indicies, self.split_indicies) # exclude empty subsequences

        if enable_debug_step_logging:
            self._debug_steps_split_positions_arrays['partition_ignoring_repeated'] = deepcopy(self.split_positions_arrays)


        
        #TODO 2024-12-13 12:26: - [ ] Are `self.split_indicies` or the merged equiv wrong if we remove empty subsequences?
        
        # Set `merged_split_positions_arrays` ________________________________________________________________________________ #
        _tmp_merge_split_positions_arrays, final_out_subsequences, (subsequence_replace_dict, subsequences_to_add, subsequences_to_remove, final_intrusion_values_list) = self.merge_over_ignored_intrusions(max_ignore_bins=self.max_ignore_bins, max_jump_distance_cm=self.max_jump_distance_cm, debug_print=debug_print, enable_debug_step_logging=enable_debug_step_logging)
        # flat_positions_list = deepcopy(partition_result.flat_positions.tolist())
        self.bridged_intrusion_bin_indicies = deepcopy(final_intrusion_values_list) # np.array([flat_positions_list.index(v) for v in final_intrusion_idxs])
        
        # Do not call enforce_max_jump_distance here — it re-splits including bridged intrusion bins and undoes merges.
        # Jump enforcement runs later via new_simple_split_main_subsequence_on_max_jump_distance after DF rebuild.

        ## Drop empty subsequences
        self.merged_split_positions_arrays = [x for x in self.merged_split_positions_arrays if len(x) > 0] ## only non-zero entries


    @function_attributes(short_name=None, tags=['compute', 'MAIN'], input_requires=[], output_provides=[], uses=['_partition_merge_and_enforce', 'rebuild_sequence_info_df', 'new_simple_split_main_subsequence_on_max_jump_distance'], used_by=['init_from_positions_list'], creation_date='2024-12-11 23:43', related_items=[])
    def compute(self, debug_print=False, enable_debug_step_logging: bool=True):
        """ recomputes all, starting from self.flat_positions only
        """
        self._partition_merge_and_enforce(debug_print=debug_print, enable_debug_step_logging=enable_debug_step_logging)

        should_compute_position_changes_info_df: bool = (self.max_jump_distance_cm is None)
        self.position_bins_info_df, self.position_changes_info_df, self.subsequences_df = self.rebuild_sequence_info_df(should_compute_position_changes_info_df=should_compute_position_changes_info_df)

        if self.max_jump_distance_cm is not None:
            ## updates self.merged_*
            new_merged_split_positions_arrays, exceeding_jump_distance_split_indicies = self.new_simple_split_main_subsequence_on_max_jump_distance(debug_print=debug_print, enable_debug_step_logging=enable_debug_step_logging)
            if len(exceeding_jump_distance_split_indicies) > 0:
                self.position_bins_info_df, self.position_changes_info_df, self.subsequences_df = self.rebuild_sequence_info_df() ## update the dataframes and everything again
            elif self.first_order_diff_lst is not None:
                ## first rebuild skipped changes_df because a second rebuild was expected; fill it so callers still get a complete object
                self.position_changes_info_df = self._compute_position_changes_info_df(position_bins_info_df=self.position_bins_info_df, same_thresh=self.same_thresh, max_jump_distance_cm=self.max_jump_distance_cm, additional_split_on_exceeding_jump_distance=False)


        if enable_debug_step_logging:
            self._debug_steps_split_positions_arrays['end_compute'] = deepcopy(self.merged_split_positions_arrays)


    @classmethod
    def compute_shuffle_scalar_scores(cls, positions, pos_bin_edges, max_ignore_bins: int = 2, same_thresh: float = 6.0, max_jump_distance_cm: Optional[float] = 60.0, decoder_track_length: Optional[float] = None, use_legacy_partition: Optional[bool] = None) -> Tuple[Dict[str, float], NDArray]:
        """Shuffle-only partition scalars and main-sequence positions; never builds info DataFrames. Uses the same partition rules as ``init_from_positions_list`` (see ``use_legacy_partition``)."""
        def _subfn_rank_merged_subsequences(merged_split_positions_arrays: List[NDArray], is_intrusion_flat: NDArray) -> Tuple[int, Dict[str, NDArray], NDArray]:
            """Rank merged subsequences with the same descending lexsort keys as `post_compute_subsequence_properties`, without pandas.
            Captures: partition_result, cls
            """
            n_subseq: int = len(merged_split_positions_arrays)
            lens = np.empty(n_subseq, dtype=np.int64)
            len_excluding_repeats = np.empty(n_subseq, dtype=np.int64)
            len_excluding_intrusions = np.empty(n_subseq, dtype=np.int64)
            len_excluding_both = np.empty(n_subseq, dtype=np.int64)
            total_distance_traveled = np.empty(n_subseq, dtype=float)
            track_coverage_score = np.empty(n_subseq, dtype=float)
            subsequence_idx = np.arange(n_subseq, dtype=np.int64)

            merged_lengths = np.array([len(v) for v in merged_split_positions_arrays], dtype=np.int64)
            split_indicies = np.cumsum(merged_lengths)
            split_subsequence_is_non_intrusion_bin_list = [v for v in NumpyHelpers.split(np.logical_not(is_intrusion_flat), split_indicies) if len(v) > 0]

            pos_bin_edges: NDArray = partition_result.pos_bin_edges
            same_thresh_cm: float = partition_result.same_thresh
            a_decoder_track_length = partition_result.decoder_track_length
            for a_subsequence_idx, (a_subsequence, a_subsequence_is_non_intrusion_bin) in enumerate(zip(merged_split_positions_arrays, split_subsequence_is_non_intrusion_bin_list)):
                _, value_equiv_group_idxs_list = cls.find_value_equiv_groups(a_subsequence, same_thresh_cm=same_thresh_cm)
                a_subsequence_non_intrusion_pos = a_subsequence[a_subsequence_is_non_intrusion_bin]
                _, non_intrusion_value_equiv_group_idxs_list = cls.find_value_equiv_groups(a_subsequence_non_intrusion_pos, same_thresh_cm=same_thresh_cm)
                lens[a_subsequence_idx] = len(a_subsequence)
                len_excluding_repeats[a_subsequence_idx] = len(value_equiv_group_idxs_list)
                len_excluding_intrusions[a_subsequence_idx] = len(a_subsequence_non_intrusion_pos)
                len_excluding_both[a_subsequence_idx] = len(non_intrusion_value_equiv_group_idxs_list)
                ## Score bridged subsequences on non-intrusion positions only (exclude bridged outliers)
                total_distance_traveled[a_subsequence_idx] = SequenceScoringComputations.total_distance_traveled(a_subsequence_non_intrusion_pos)
                track_coverage_score[a_subsequence_idx] = SequenceScoringComputations.track_coverage_score(a_subsequence_non_intrusion_pos, pos_bin_edges=pos_bin_edges, a_decoder_track_length=a_decoder_track_length)
            ## END for a_subsequence_idx, (a_subsequence, a_subsequence_is_non_intrusion_bin) in enumerate(zip(merged_split_positions_arrays, split_subsequence_is_non_intrusion_bin_list))....

            col_arrays: Dict[str, NDArray] = {
                'len': lens,
                'len_excluding_repeats': len_excluding_repeats,
                'len_excluding_intrusions': len_excluding_intrusions,
                'len_excluding_both': len_excluding_both,
                'subsequence_idx': subsequence_idx,
                'total_distance_traveled': total_distance_traveled,
                'track_coverage_score': track_coverage_score,
            }
            # subsequence_idx last so total_distance_traveled / track_coverage_score can break ties
            rank_keys = [*partition_result.main_subsequence_ranking_columns, 'total_distance_traveled', 'track_coverage_score', 'subsequence_idx']
            lex_keys = tuple(-np.asarray(col_arrays[col]) for col in reversed(rank_keys))
            order = np.lexsort(lex_keys)
            main_rank = np.empty(n_subseq, dtype=np.int64)
            main_rank[order] = np.arange(n_subseq, dtype=np.int64)
            main_idx: int = int(np.flatnonzero(main_rank == 0)[0])
            return main_idx, col_arrays, merged_lengths


        def _subfn_main_rank_jump_split_scalars() -> Tuple[Dict[str, float], NDArray]:
            """Rank, jump-split the main subsequence, and extract scalars without building info DataFrames.
            Captures: partition_result, _subfn_rank_merged_subsequences
            """
            is_intrusion_flat = partition_result._intrusion_flat_mask() ## same rule as `rebuild_sequence_info_df` (legacy or non-legacy)

            main_idx, col_arrays, merged_lengths = _subfn_rank_merged_subsequences(partition_result.merged_split_positions_arrays, is_intrusion_flat)

            pos_arr = np.asarray(partition_result.flat_positions, dtype=float)
            n_flat: int = len(pos_arr)
            flat_idx_arr = np.arange(n_flat, dtype=np.int64)
            subseq_idx_arr = np.repeat(np.arange(len(partition_result.merged_split_positions_arrays), dtype=np.int64), merged_lengths)

            exceeding_jump_distance_split_indicies = []
            non_intrusion_mask = np.logical_not(is_intrusion_flat)
            if np.any(non_intrusion_mask):
                main_non_intrusion_mask = (subseq_idx_arr == main_idx) & non_intrusion_mask
                if not np.any(main_non_intrusion_mask):
                    raise KeyError(main_idx) ## same as partition_df_dict[main_subsequence_idx] when main is all-intrusion
                main_non_intrusion_pos = pos_arr[main_non_intrusion_mask]
                main_non_intrusion_flat_idx = flat_idx_arr[main_non_intrusion_mask]
                if (partition_result.max_jump_distance_cm is not None) and (len(main_non_intrusion_pos) > 1):
                    _finite_mask = np.isfinite(main_non_intrusion_pos)
                    _finite_pos = main_non_intrusion_pos[_finite_mask]
                    _finite_flat_idx = main_non_intrusion_flat_idx[_finite_mask]
                    if len(_finite_pos) > 1:
                        exceeding_jump_distance_split_indicies = _finite_flat_idx[1:][np.abs(np.diff(_finite_pos)) > partition_result.max_jump_distance_cm]

            if len(exceeding_jump_distance_split_indicies) > 0:
                new_merged_split_indicies = np.unique(np.concatenate([np.asarray(partition_result.merged_split_indicies), np.asarray(exceeding_jump_distance_split_indicies)]))
                new_merged_split_positions_arrays = [v for v in np.split(pos_arr, new_merged_split_indicies) if len(v) > 0]
                partition_result.merged_split_positions_arrays = new_merged_split_positions_arrays
                main_idx, col_arrays, merged_lengths = _subfn_rank_merged_subsequences(new_merged_split_positions_arrays, is_intrusion_flat)
                subseq_idx_arr = np.repeat(np.arange(len(new_merged_split_positions_arrays), dtype=np.int64), merged_lengths)

            mseq_len = col_arrays['len'][main_idx]
            mseq_len_ignoring_intrusions = col_arrays['len_excluding_intrusions'][main_idx]
            mseq_len_ignoring_intrusions_and_repeats = col_arrays['len_excluding_both'][main_idx]
            mseq_tcov = col_arrays['track_coverage_score'][main_idx]
            mseq_dtrav = col_arrays['total_distance_traveled'][main_idx]
            total_num_all_good_values = int(np.sum(col_arrays['len_excluding_both']))
            if total_num_all_good_values > 0:
                assert mseq_len_ignoring_intrusions_and_repeats <= total_num_all_good_values, f"num_longest_subsequence_good_values: {mseq_len_ignoring_intrusions_and_repeats}, total_num_all_good_values: {total_num_all_good_values}"
                mseq_len_ratio_ignoring_intrusions_and_repeats = (float(mseq_len_ignoring_intrusions_and_repeats) / float(total_num_all_good_values))
            else:
                mseq_len_ratio_ignoring_intrusions_and_repeats = 0.0

            main_positions = pos_arr[(subseq_idx_arr == main_idx) & np.logical_not(is_intrusion_flat)]
            return {
                'mseq_len': int(mseq_len),
                'mseq_len_ignoring_intrusions': int(mseq_len_ignoring_intrusions),
                'mseq_len_ignoring_intrusions_and_repeats': int(mseq_len_ignoring_intrusions_and_repeats),
                'mseq_len_ratio_ignoring_intrusions_and_repeats': mseq_len_ratio_ignoring_intrusions_and_repeats,
                'mseq_tcov': mseq_tcov,
                'mseq_dtrav': mseq_dtrav,
            }, main_positions


        positions = np.asarray(positions, dtype=float).copy() ## copy so the caller's MAP array is not aliased
        partition_result = cls(flat_positions=positions, pos_bin_edges=pos_bin_edges, max_ignore_bins=max_ignore_bins, same_thresh=same_thresh, max_jump_distance_cm=max_jump_distance_cm, decoder_track_length=decoder_track_length, defer_initial_df_build=True)
        if use_legacy_partition is not None:
            partition_result._use_legacy_partition = bool(use_legacy_partition)
        partition_result._partition_merge_and_enforce(debug_print=False, enable_debug_step_logging=False)
        return _subfn_main_rank_jump_split_scalars()


    @function_attributes(short_name=None, tags=['post-compute'], input_requires=['self.merged_split_positions_arrays'], output_provides=[], uses=[], used_by=['.rebuild_sequence_info_df'], creation_date='2024-12-13 08:36', related_items=[])
    def post_compute_subsequence_properties(self, enable_temporal_functions:bool=False, debug_print:bool=False):
        """ computes the sequence properties for each subsequence independently, most importantly the main (longest) subsequence """        
        assert self.pos_bin_edges is not None
        
        # Define the scoring functions lists
        _positions_fns = [
            # SequenceScoringComputations.directionality_ratio,
            # SequenceScoringComputations.sweep_score,
            SequenceScoringComputations.total_distance_traveled,
            SequenceScoringComputations.track_coverage_score,
            # SequenceScoringComputations.transition_entropy
        ]

        if enable_temporal_functions and (self.flat_time_window_edges is not None):
            _positions_times_fns = [
                SequenceScoringComputations.sequential_correlation,
                SequenceScoringComputations.monotonicity_score,
                SequenceScoringComputations.laplacian_smoothness,
            ]
        else:
            ## no times
            if debug_print:
                print(f'WARNING: no times in the SubsequencesPartitioningResult -- time-based metrics will be skipped.')
            _positions_times_fns = []

        ## Wrap them:
        # positions_fns_dict = {fn.__name__:(lambda *args, **kwargs: SequenceScoringComputations._META_bin_wise_wrapper_score_fn(fn, *args, needs_times=False, **kwargs)) for fn in _positions_fns}
        # positions_times_fns_dict = {fn.__name__:(lambda *args, **kwargs: SequenceScoringComputations._META_bin_wise_wrapper_score_fn(fn, *args, needs_times=True, **kwargs)) for fn in _positions_times_fns}
        positions_fns_dict = {fn.__name__:fn for fn in _positions_fns}
        positions_times_fns_dict = {fn.__name__:fn for fn in _positions_times_fns}


        xbin_edges: NDArray = self.pos_bin_edges
        num_pos_bins: int = self.n_pos_bins
        same_thresh_cm = self.same_thresh
        max_ignore_bins = self.max_ignore_bins
        max_jump_distance_cm = self.max_jump_distance_cm
                
        # computation_fn_kwargs_dict: passed to each score function to specify additional required parameters
        _shared_score_kwargs = dict(same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, same_thresh_fraction_of_track=None, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=xbin_edges, a_decoder_track_length=self.decoder_track_length)
        computation_fn_kwargs_dict = {
            'track_coverage_score': _shared_score_kwargs,
            'total_distance_traveled': _shared_score_kwargs,
            'sweep_score': dict(num_pos_bins=num_pos_bins, **_shared_score_kwargs),
        }


        # bin_width, (x_starts, x_centers, x_ends), x_bins = self.get_flat_time_bins_info()
        if self.flat_time_window_edges is None:
            ## create fake
            times = np.arange(self.total_num_subsequence_bins) # +1 ## it seems like we actually have left-edges only or centers, not true edges??
        else:
            assert self.flat_time_window_centers is not None
            times = self.flat_time_window_centers

        all_score_computations_fn_dict = (positions_fns_dict | positions_times_fns_dict)

        all_subsequences_scores_dict = {}
        merged_split_positions_arrays = self.merged_split_positions_arrays
    
        is_non_intrusion_bin = np.logical_not(self.position_bins_info_df['is_intrusion'].to_numpy())
        # non_intrusion_pos_bins_df = self.position_bins_info_df[np.logical_not(self.position_bins_info_df['is_intrusion'])]
        # non_intrusion_idxs = non_intrusion_pos_bins_df['flat_idx'].to_numpy()
        # non_intrusion_times = non_intrusion_pos_bins_df['t_bin_center'].to_numpy()
        # non_intrusion_pos = non_intrusion_pos_bins_df['pos'].to_numpy()

        assert len(times) == len(self.flat_positions), f"times and flat_positions must be the same length, got {len(times)} vs {len(self.flat_positions)}"
        
        split_lengths = [len(v) for v in merged_split_positions_arrays]
        split_indicies = np.cumsum(split_lengths)
        split_subsequence_times_list = [v for v in NumpyHelpers.split(times, split_indicies) if len(v) > 0] # exclude empty subsequences
        assert len(split_subsequence_times_list) == len(merged_split_positions_arrays), f"must have same number of position_subsequences and time_subsequences, got {len(split_subsequence_times_list)} vs {len(merged_split_positions_arrays)}"
        assert np.all(np.array([len(v) for v in split_subsequence_times_list]) == split_lengths) #, f"times and positions for each subsequence must match!"
        
        split_subsequence_is_non_intrusion_bin_list = [v for v in NumpyHelpers.split(is_non_intrusion_bin, split_indicies) if len(v) > 0] # exclude empty subsequences
        assert len(split_subsequence_is_non_intrusion_bin_list) == len(merged_split_positions_arrays), f"must have same number of position_subsequences and time_subsequences, got {len(split_subsequence_is_non_intrusion_bin_list)} vs {len(merged_split_positions_arrays)}"
        assert np.all(np.array([len(v) for v in split_subsequence_is_non_intrusion_bin_list]) == split_lengths)
        

        for a_subsequence_idx, (a_subsequence_times, a_subsequence, a_subsequence_is_non_intrusion_bin) in enumerate(zip(split_subsequence_times_list, merged_split_positions_arrays, split_subsequence_is_non_intrusion_bin_list)):
            if debug_print:
                print(f'subsequence[{a_subsequence_idx}]:{a_subsequence_times} || {a_subsequence}')
            ## INPUTS: a_subsequence
            total_num_values: int = len(a_subsequence)

            # Excluding Repeats Only _____________________________________________________________________________________________ #
            _, value_equiv_group_idxs_list = SubsequencesPartitioningResult.find_value_equiv_groups(a_subsequence, same_thresh_cm=self.same_thresh)
            total_num_values_excluding_repeats: int = len(value_equiv_group_idxs_list) ## the total number of non-repeated values
            total_num_repeated_values: int = total_num_values - total_num_values_excluding_repeats
            ## OUTPUT: total_num_values_excluding_repeats, total_num_repeated_values
            

            ## 2024-12-13 - remove inclusons first
            ###################### 44444444444444444444444444444444444444444444444444444444 #######################################
            a_subsequence_non_intrusion_pos = a_subsequence[a_subsequence_is_non_intrusion_bin]
            a_subsequence_non_intrusion_times = a_subsequence[a_subsequence_is_non_intrusion_bin]
            total_num_values_excluding_intrusions: int = len(a_subsequence_non_intrusion_pos) ## OUTPUT: total_num_values_excluding_intrusions
            
            _, non_intrusion_value_equiv_group_idxs_list = SubsequencesPartitioningResult.find_value_equiv_groups(a_subsequence_non_intrusion_pos, same_thresh_cm=self.same_thresh)
            total_num_values_excluding_intrusions_and_repeats: int = len(non_intrusion_value_equiv_group_idxs_list) ## the total number of non-repeated values
            ## OUTPUT: total_num_values_excluding_intrusions, total_num_values_excluding_intrusions_and_repeats

            if debug_print:
                print(f'total_num_values: {total_num_values}')
                print(f'total_num_repeated_values: {total_num_repeated_values}')
                print(f'total_num_values_excluding_repeats: {total_num_values_excluding_repeats}')
                print(f'total_num_values_excluding_intrusions: {total_num_values_excluding_intrusions}')
                print(f'total_num_values_excluding_intrusions_and_repeats: {total_num_values_excluding_intrusions_and_repeats}')


            all_subsequences_scores_dict[a_subsequence_idx] = {'subsequence_idx': a_subsequence_idx, 'len': total_num_values, 'len_excluding_repeats': total_num_values_excluding_repeats, 'len_excluding_intrusions': total_num_values_excluding_intrusions, 'len_excluding_both': total_num_values_excluding_intrusions_and_repeats, 'n_repeated_bins': total_num_repeated_values,
                                                                'positions': a_subsequence.tolist()}
            ## Score coverage/distance on non-intrusion positions; other metrics keep full subsequence + times
            _score_pos_for_fn = {
                'track_coverage_score': a_subsequence_non_intrusion_pos,
                'total_distance_traveled': a_subsequence_non_intrusion_pos,
            }
            all_subsequences_scores_dict[a_subsequence_idx] = all_subsequences_scores_dict[a_subsequence_idx] | {score_computation_name: computation_fn(_score_pos_for_fn.get(score_computation_name, a_subsequence), times=a_subsequence_times, **computation_fn_kwargs_dict.get(score_computation_name, {})) for score_computation_name, computation_fn in all_score_computations_fn_dict.items()}

        ## END for a_subseq....

        ### main_subsequence_ranking_columns: List[str]: The columns used for sorting/ranking the subsequences 
        main_subsequence_ranking_columns: List[str] = self.main_subsequence_ranking_columns
        
        ## once done with all scores for this decoder, have `_a_separate_decoder_new_scores_dict`:
        all_subsequences_scores_df = pd.DataFrame.from_dict(all_subsequences_scores_dict, orient='index')
        n_subseq: int = len(all_subsequences_scores_df)
        ## add the ['main_rank', 'is_main'] columns; subsequence_idx last so spatial tie-breakers apply
        rank_keys = [*main_subsequence_ranking_columns, 'total_distance_traveled', 'track_coverage_score', 'subsequence_idx']
        lex_keys = tuple(-np.asarray(all_subsequences_scores_df[col].to_numpy()) for col in reversed(rank_keys))
        order = np.lexsort(lex_keys)
        main_rank = np.empty(n_subseq, dtype=np.int64)
        main_rank[order] = np.arange(n_subseq, dtype=np.int64)
        all_subsequences_scores_df['main_rank'] = main_rank ## adds the 'subsequence_main_rank' column
        all_subsequences_scores_df['is_main'] = (all_subsequences_scores_df['main_rank'] == 0)
        all_subsequences_scores_df = all_subsequences_scores_df.reset_index(drop=True)

        split_lengths_arr = np.asarray(split_lengths, dtype=np.int64)
        starts = np.cumsum(split_lengths_arr) - split_lengths_arr
        flat_idx_all = self.position_bins_info_df['flat_idx'].to_numpy()
        t_bin_start_all = self.position_bins_info_df['t_bin_start'].to_numpy()
        t_bin_end_all = self.position_bins_info_df['t_bin_end'].to_numpy()
        is_intrusion_all = self.position_bins_info_df['is_intrusion'].to_numpy()
        all_subsequences_scores_df['flat_idx_first'] = flat_idx_all[starts]
        all_subsequences_scores_df['flat_idx_last'] = flat_idx_all[starts + split_lengths_arr - 1]
        all_subsequences_scores_df['start_t'] = t_bin_start_all[starts]
        all_subsequences_scores_df['end_t'] = t_bin_end_all[starts + split_lengths_arr - 1]
        all_subsequences_scores_df['n_intrusion_bins'] = np.add.reduceat(is_intrusion_all.astype(np.int64), starts)


        ## Proper method is to remove the intrusions, and then look for repeats

        ## move all the length-related columns to the end
        all_subsequences_scores_df = PandasHelpers.reordering_columns_relative(all_subsequences_scores_df, column_names=list(filter(lambda column: ((column == 'len') or column.startswith('len_')), all_subsequences_scores_df.columns)), relative_mode='end')

        return all_subsequences_scores_df

    @classmethod
    def _compute_position_changes_info_df(cls, position_bins_info_df: pd.DataFrame, same_thresh: float, max_jump_distance_cm: Optional[float]=None, additional_split_on_exceeding_jump_distance:bool=False):
        """ `position_bins_info_df` is not altered 
        
        """
        pos = position_bins_info_df['pos'].to_numpy()
        flat_idx = position_bins_info_df['flat_idx'].to_numpy()
        pos_diff = np.diff(pos)
        prev_bin_flat_idxs = flat_idx[:-1]
        next_bin_flat_idxs = flat_idx[1:]
        split_line_flat_t = position_bins_info_df['t_bin_end'].to_numpy()[:-1].astype(float) # all but the last end, as this isn't a valid one
        direction = np.where(np.isfinite(pos_diff), np.sign(pos_diff), 0).astype(int)
        exceeds_same_thresh = (np.abs(pos_diff) > same_thresh)
        n_changes: int = len(pos_diff)
        if n_changes == 0:
            did_accum_dir_change = np.array([], dtype=bool)
        else:
            shifted_direction = np.empty(n_changes, dtype=float)
            shifted_direction[0] = np.nan
            if n_changes > 1:
                shifted_direction[1:] = direction[:-1]
            did_accum_dir_change = (direction != shifted_direction) & (direction != 0)
        should_split = np.logical_and(did_accum_dir_change, exceeds_same_thresh)
        columns = {
            'pos_diff': pos_diff,
            'prev_bin_flat_idx': prev_bin_flat_idxs,
            'next_bin_flat_idxs': next_bin_flat_idxs,
            't': split_line_flat_t, # np.diff(position_bins_info_df['t_bin_center']),
            'direction': direction,
            'exceeds_same_thresh': exceeds_same_thresh,
            'did_accum_dir_change': did_accum_dir_change,
            'should_split': should_split,
        }
        # position_changes_info_df['split_reason'] = '' # str column descripting why the split occured
        if (max_jump_distance_cm is not None):
            exceeds_jump_distance = (np.abs(pos_diff) > max_jump_distance_cm)
            columns['exceeds_jump_distance'] = exceeds_jump_distance
            if additional_split_on_exceeding_jump_distance:
                columns['should_split'] = np.logical_or(should_split, exceeds_jump_distance)
        ## Get prev/next positions: ['prev_pos', 'next_pos'] -- identical to the previous left-merge on unique flat_idx
        columns['prev_pos'] = pos[:-1]
        columns['next_pos'] = pos[1:]
        position_changes_info_df = pd.DataFrame(columns)
        if n_changes == 0:
            ## empty left-merge used to move join keys next to the looked-up pos columns
            empty_col_order = ['pos_diff', 't', 'direction', 'exceeds_same_thresh', 'did_accum_dir_change', 'should_split']
            if (max_jump_distance_cm is not None):
                empty_col_order.append('exceeds_jump_distance')
            empty_col_order += ['prev_bin_flat_idx', 'prev_pos', 'next_bin_flat_idxs', 'next_pos']
            position_changes_info_df = position_changes_info_df[empty_col_order]
        return position_changes_info_df


    @function_attributes(short_name=None, tags=['df', 'compute'], input_requires=[], output_provides=[], uses=['post_compute_subsequence_properties'], used_by=['compute'], creation_date='2024-12-12 03:47', related_items=[])
    def rebuild_sequence_info_df(self, additional_split_on_exceeding_jump_distance:bool=False, should_compute_position_changes_info_df: bool=True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Rebuilds the sequence_info_df using the new subsequences.
        Updates: self.position_bins_info_df, self.position_changes_info_df, self.subsequences_df
        
        """
        n_flat: int = self.n_flat_position_bins
        columns = {'pos': self.flat_positions}

        if self.flat_time_window_centers is not None:
            assert len(self.flat_time_window_centers) == len(self.flat_positions)
            columns['t_center'] = self.flat_time_window_centers

        # Assign original subsequence indices
        if self.split_positions_arrays is not None:
            split_lengths = np.array([len(v) for v in self.split_positions_arrays], dtype=np.int64)
            orig_subsequence_idx = np.repeat(np.arange(len(self.split_positions_arrays), dtype=np.int64), split_lengths)
            columns['orig_subsequence_idx'] = orig_subsequence_idx
            columns['is_intrusion'] = self._intrusion_flat_mask() ## legacy: any short pre-merge piece; non-legacy: blips + bridged pieces only

        # Assign merged subsequence indices
        if self.merged_split_positions_arrays is not None:
            merged_lengths = np.array([len(v) for v in self.merged_split_positions_arrays], dtype=np.int64)
            columns['subsequence_idx'] = np.repeat(np.arange(len(self.merged_split_positions_arrays), dtype=np.int64), merged_lengths)

        columns['flat_idx'] = np.arange(n_flat, dtype=np.int64)
        ## add time bins
        bin_width, (t_bin_starts, t_bin_centers, t_bin_ends), x_bins = self.get_flat_time_bins_info()
        assert len(t_bin_starts) == n_flat, f"t_bin_starts must be of length {n_flat} but instead len(t_bin_starts): {len(t_bin_starts)}.\n{t_bin_starts}"
        assert len(t_bin_centers) == n_flat, f"t_bin_centers must be of length {n_flat} but instead len(t_bin_centers): {len(t_bin_centers)}.\n{t_bin_centers}"
        assert len(t_bin_ends) == n_flat, f"t_bin_ends must be of length {n_flat} but instead len(t_bin_ends): {len(t_bin_ends)}.\n{t_bin_ends}"
        columns['t_bin_start'] = np.asarray(t_bin_starts, dtype=float)
        columns['t_bin_center'] = np.asarray(t_bin_centers, dtype=float)
        columns['t_bin_end'] = np.asarray(t_bin_ends, dtype=float)
        self.position_bins_info_df = pd.DataFrame(columns)

        ## build first_order_diff_df
        if should_compute_position_changes_info_df and (self.first_order_diff_lst is not None):
            assert len(self.first_order_diff_lst) == len(self.flat_positions), f"first_order_diff_lst must be of length {len(self.flat_positions)} but instead len(first_order_diff_lst): {len(self.first_order_diff_lst)}.\n{self.first_order_diff_lst}"
            self.position_changes_info_df = self._compute_position_changes_info_df(position_bins_info_df=self.position_bins_info_df, same_thresh=self.same_thresh, max_jump_distance_cm=self.max_jump_distance_cm, additional_split_on_exceeding_jump_distance=additional_split_on_exceeding_jump_distance)

        # Subsequences Dataframe _____________________________________________________________________________________________ #
        if self.merged_split_positions_arrays is not None:
            self.subsequences_df = self.post_compute_subsequence_properties()
        else:
            self.subsequences_df = None

        return self.position_bins_info_df, self.position_changes_info_df, self.subsequences_df

    
    def get_results_dict(self, decoder_track_length: float = 214.0, **kwargs) -> Dict:
        """ returns summarized results for the subsequence partitioning
        
        """
        # partition_result = SubsequencesPartitioningResult.init_from_positions_list(a_most_likely_positions_list=SubsequenceDetectionSamples.most_likely_positions_bad_single_main_seq, **SubsequencesPartitioningResult_common_init_kwargs,)
        # Access the partitioned subsequences
        # subsequences = partition_result.split_positions_arrays
        # merged_subsequences = partition_result.merged_split_positions_arrays
        # print("Number of subsequences before merging:", len(subsequences))
        # print("Number of subsequences after merging:", len(merged_subsequences))
        # subsequences
        # merged_subsequences

        # longest_seq_length_dict = {'neither': partition_result.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=False, should_use_no_repeat_values=False),
        #     'ignoring_intru': partition_result.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=True, should_use_no_repeat_values=False),
        #     '+no_repeat': partition_result.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=True, should_use_no_repeat_values=True),
        # }

        all_subseq_partitioning_score_computations_fn_dict = SubsequencesPartitioningResultScoringComputations.build_all_bin_wise_subseq_partitioning_computation_fn_dict()
        results_dict = {}
        for score_computation_name, computation_fn in all_subseq_partitioning_score_computations_fn_dict.items():
            if score_computation_name in FORWARDICITY_SCORE_COL_NAMES:
                results_dict[score_computation_name] = computation_fn(partition_result=self, a_result=None, an_epoch_idx=-1, a_decoder_track_length=decoder_track_length, pos_bin_edges=self.pos_bin_edges, decoder_name=None)
            else:
                results_dict[score_computation_name] = computation_fn(partition_result=self, a_result=None, an_epoch_idx=-1, a_decoder_track_length=decoder_track_length, pos_bin_edges=self.pos_bin_edges)
        ## END for score_computation_name, computation_fn in all_subseq_partitioning_score_computations_fn_dict.items()....

        return results_dict
    

    # Visualization/Graphical Debugging __________________________________________________________________________________ #
    @function_attributes(short_name=None, tags=['plot', 'matplotlib', 'figure', 'debug'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-27 06:36', related_items=['SubsequencesPartitioningResult'])
    @classmethod
    def _debug_plot_time_bins_multiple(cls, positions_list, num='debug_plot_time_binned_positions', ax=None, enable_position_difference_indicators=True, defer_show: bool = False, flat_time_window_centers=None, flat_time_window_edges=None,
                                        enable_axes_formatting: bool = False,  arrow_alpha: float = 0.4, subsequence_line_color_alpha: float = 0.55, non_main_sequence_alpha_multiplier: float = 0.2, should_show_non_main_sequence_hlines: bool = False,
                                        is_intrusion: Optional[NDArray] = None, direction_changes: Optional[NDArray] = None, position_info_df: Optional[pd.DataFrame]=None, position_changes_info_df: Optional[pd.DataFrame]=None, debug_print=False, y_lims=None, **kwargs):
            """
            Plots positions over fixed-width time bins with vertical lines separating each bin.
            Each sublist in positions_list is plotted in a different color.

            Parameters:
            - positions_list (list of lists/arrays): List of position arrays/lists.
            - is_intrusion (array of bools, optional): Array indicating whether each time bin is an intrusion.
            - direction_changes (array of bools, optional): Array indicating where direction changes occur.
            - num (str or int): Figure number or name.
            - ax (matplotlib.axes.Axes, optional): An existing axes object to plot on.

            Returns:
            - out: MatplotlibRenderPlots object containing the figure, axes, and plot elements.
            """
            from pyphocorehelpers.DataStructure.RenderPlots.MatplotLibRenderPlots import MatplotlibRenderPlots
            import matplotlib.pyplot as plt
            from neuropy.utils.matplotlib_helpers import modify_colormap_alpha
            import matplotlib.transforms as mtransforms
            from neuropy.utils.matplotlib_helpers import add_text_with_stroke

            # main_subsequence_ranking_columns: List[str] = kwargs.pop('main_subsequence_ranking_columns', ['len_excluding_intrusions', 'len_excluding_repeats', 'len', 'len_excluding_both']) # self.main_subsequence_ranking_columns

            # Plot Customization _________________________________________________________________________________________________ #
            split_vlines_kwargs = dict(color='black', linestyle='-', linewidth=1) | kwargs.pop('split_vlines_kwargs', {})
            time_bin_edges_vlines_kwargs = dict(color='grey', linestyle='--', linewidth=0.5) | kwargs.pop('time_bin_edges_vlines_kwargs', {})
            direction_change_lines_kwargs = dict(color='yellow', linestyle=':', linewidth=2, zorder=22) | kwargs.pop('direction_change_lines_kwargs', {})

            intrusion_time_bin_shading_kwargs = dict(facecolor='red', alpha=0.15, zorder=0) | kwargs.pop('intrusion_time_bin_shading_kwargs', {})
            sequence_position_hlines_kwargs = dict(linewidth=4, zorder=-1, alpha=0.95) | kwargs.pop('sequence_position_hlines_kwargs', {})            
            main_sequence_position_dots_kwargs = dict(linewidths=2, marker ="^", edgecolor="#141414F9", s = 200, zorder=1) | kwargs.pop('main_sequence_position_dots_kwargs', {}) # "#141414F9" -- near black
            
            subsequence_relative_bin_idx_labels_kwargs = dict(should_skip=False, should_skip_if_non_main_sequence=should_show_non_main_sequence_hlines,
                                                              subseq_idx_text_alpha = 0.95, subseq_idx_text_outline_color = ('color', 'color', 'color', 0.95), subsequence_idx_offset = 4.0) | kwargs.pop('subsequence_relative_bin_idx_labels_kwargs', {})
            subsequence_cmap = kwargs.pop('subsequence_cmap', None) # None -> tab10; str name or Colormap override
    
            
            # Example override dict ______________________________________________________________________________________________ #
            # dict(
            #     split_vlines_kwargs = dict(color='black', linestyle='-', linewidth=1, should_skip=False),
            #     time_bin_edges_vlines_kwargs = dict(color='grey', linestyle='--', linewidth=0.5, should_skip=False) 
            #     direction_change_lines_kwargs = dict(color='yellow', linestyle=':', linewidth=2, zorder=1, should_skip=False),
            #     intrusion_time_bin_shading_kwargs = dict(facecolor='red', alpha=0.15, zorder=0, should_skip=False),
            #     sequence_position_hlines_kwargs = dict(linewidth=4, zorder=-1, should_skip=False),
            #     main_sequence_position_dots_kwargs = dict(linewidths=2, marker ="^", edgecolor ="red", s = 200, zorder=1),
            #     subsequence_relative_bin_idx_labels_kwargs = dict(should_skip=False, should_skip_if_non_main_sequence=True, subseq_idx_text_alpha = 0.95, subseq_idx_text_outline_color = ('color', 'color', 'color', 0.95), subsequence_idx_offset = 4.0)
            # )
            

            should_skip_split_vlines: bool = split_vlines_kwargs.pop('should_skip', False)
            should_skip_time_bin_edges_vlines: bool = time_bin_edges_vlines_kwargs.pop('should_skip', False)
            should_skip_direction_change_lines: bool = direction_change_lines_kwargs.pop('should_skip', False)
            should_skip_intrusion_time_bin_shading: bool = intrusion_time_bin_shading_kwargs.pop('should_skip', False)
            should_skip_sequence_position_hlines: bool = sequence_position_hlines_kwargs.pop('should_skip', False)
            should_skip_main_sequence_position_dots: bool = main_sequence_position_dots_kwargs.pop('should_skip', False)
        
            should_skip_subsequence_relative_bin_idx_labels: bool = subsequence_relative_bin_idx_labels_kwargs.pop('should_skip', False)
            should_skip_if_non_main_sequence_subsequence_relative_bin_idx_labels: bool = subsequence_relative_bin_idx_labels_kwargs.pop('should_skip_if_non_main_sequence', should_show_non_main_sequence_hlines) # whether to skip for sequences other than the main sequence
        
            def _subfn_draw_change_arrows(out_dict, subsequence_idx, subsequence_positions, x_starts_subseq, bin_width, num_positions):
                """ captures: arrow_alpha, arrow_alpha, arrow_alpha, arrow_alpha
                
                out_dict = _subfn_draw_change_arrows(out_dict, subsequence_idx=subsequence_idx, subsequence_positions=subsequence_positions, x_starts_subseq=x_starts_subseq, bin_width=bin_width, num_positions=num_positions)
                """
                ## Draw "change" arrows between each adjacent bin showing the amount of y-pos change
                arrow_color = (0, 0, 0, arrow_alpha,)
                arrow_text_outline_color = (1.0, 1.0, 1.0, arrow_alpha)

                out_dict['subsequence_arrows_dict'][subsequence_idx] = []
                out_dict['subsequence_arrow_labels_dict'][subsequence_idx] = []

                # Now, for each pair of adjacent positions within the group, draw arrows and labels
                for i in range(num_positions - 1):
                    delta_pos: float = subsequence_positions[i+1] - subsequence_positions[i]
                    x0 = x_starts_subseq[i] + (bin_width / 2.0) ## Middle of the time bin
                    x1 = x_starts_subseq[i+1] + (bin_width / 2.0)
                    # x0 = x_starts_subseq[i+1]  # Start arrow at the rising edge of the next bin
                    # x1 = x_starts_subseq[i+1]
                    y0 = subsequence_positions[i]
                    y1 = subsequence_positions[i+1]

                    # Draw a small open square at the start of the arrow
                    # ax.plot(x0, y0, marker='s', markersize=5, markeredgewidth=1, fillstyle='none', color=arrow_color)

                    # Draw an arrow from (x0, y0) to (x1, y1)
                    arrow = ax.annotate(
                        '',
                        xy=(x1, y1),
                        xytext=(x0, y0),
                        arrowprops=dict(arrowstyle='->', color=arrow_color, shrinkA=0, shrinkB=0, linewidth=1),
                    )
                    out_dict['subsequence_arrows_dict'][subsequence_idx].append(arrow)

                    # Place the label near the midpoint of the arrow
                    xm = (x0 + x1) / 2
                    ym = (y0 + y1) / 2
                    txt = ax.text(
                        xm, ym,
                        f'{delta_pos:+.2f}',  # Format with sign and two decimal places
                        fontsize=6,
                        ha='center',
                        va='bottom',
                        color=arrow_color,
                        bbox=dict(facecolor=arrow_text_outline_color, edgecolor='none', alpha=arrow_alpha, pad=0.5)  # Add background for readability
                    )
                    out_dict['subsequence_arrow_labels_dict'][subsequence_idx].append(txt)
                    
                # end for i in ...
                return out_dict
            

            def _subfn_draw_subsequence_index_labels(out_dict, subsequence_idx, subsequence_positions, x_rel_indices, x_centers_subseq, subsequence_color, subseq_idx_text_alpha = 0.95, subseq_idx_text_outline_color = (1.0, 1.0, 1.0, 0.5), subsequence_idx_offset = 2.0):
                """ draw the little labels above each sequence bin indicating its count
                captures: None
                
                subseq_idx_text_outline_color = (1.0, 1.0, 1.0, 0.5)
                subseq_idx_text_outline_color = ('color', 'color', 'color', 0.5)
                
                out_dict = _subfn_draw_subsequence_index_labels(out_dict, subsequence_idx=subsequence_idx, subsequence_positions=subsequence_positions, x_rel_indices=x_rel_indices, x_centers_subseq=x_centers_subseq, subsequence_color=color, **subsequence_relative_bin_idx_labels_kwargs)
                """
                # subseq_idx_text_color = (subsequence_color[0], subsequence_color[1], subsequence_color[2], subseq_idx_text_alpha,)
                subseq_idx_text_color = (1.0, 1.0, 1.0, subseq_idx_text_alpha,)

                out_dict['subsequence_bin_count_labels_dict'][subsequence_idx] = []

                ## text will contain: `x_rel_indices`
                ## each label will be positioned at x=x_centers_subseq, y=(subsequence_idx_offset+subsequence_positions)
                # subseq_idx_text_outline_color = [v for v in subseq_idx_text_outline_color]
                final_subseq_idx_text_outline_color = []
                for color_comp_idx, v in enumerate(subseq_idx_text_outline_color):
                    if isinstance(v, str):
                        assert v == 'color', f"v must equal 'color' but is instead '{v}'"
                        ## replace with that color component
                        final_subseq_idx_text_outline_color.append(subsequence_color[color_comp_idx])
                    else:
                        final_subseq_idx_text_outline_color.append(v)
                        

                enable_colored_outline_mode: bool = True
                if enable_colored_outline_mode:
                    # text_kwargs = dict(stroke_alpha=0.8, strokewidth=4, stroke_foreground='w', text_foreground=f'{cls.text_color}', font_size=9.5, text_alpha=0.75)
                    text_kwargs = dict(stroke_alpha=0.8, strokewidth=1.5, stroke_foreground=final_subseq_idx_text_outline_color, text_foreground='black', text_alpha=subseq_idx_text_alpha)
                else:
                    text_kwargs = dict(bbox=dict(facecolor=final_subseq_idx_text_outline_color, edgecolor='none', alpha=subseq_idx_text_alpha, pad=0.5))  # Add background for readability
                    
                # Now, for each pair of adjacent positions within the group, draw arrows and labels
                for a_subsequence_rel_idx, an_x_center, a_subsequence_position in zip(x_rel_indices, x_centers_subseq, subsequence_positions):
                    # txt = ax.text(an_x_center, (a_subsequence_position + subsequence_idx_offset), f'{int(a_subsequence_rel_idx)}', fontsize=7.5, ha='center', va='bottom', color=subseq_idx_text_color, **text_kwargs)
                    txt = add_text_with_stroke(ax, text=f'{int(a_subsequence_rel_idx)}', x_pos=an_x_center, y_pos=(a_subsequence_position + subsequence_idx_offset), font_size=7.5, ha='center', va='bottom', **text_kwargs)
                    out_dict['subsequence_bin_count_labels_dict'][subsequence_idx].append(txt)
                # end for a_subsequence_rel_idx, an_x_cente...
                
                return out_dict
            


            # Begin Function Body ________________________________________________________________________________________________ #
            out_dict = {'time_bin_edges_vlines': None, 'split_vlines': None, 'subsequence_positions_hlines_dict': None,
                        'subsequence_arrows_dict': None, 'subsequence_arrow_labels_dict': None, 'main_sequence_tbins_axhlines': None,
                        'intrusion_shading': None, 'direction_change_lines': None, 'main_sequence_position_dots': None,
                        }

            if ax is None:
                fig, ax = plt.subplots(num=num, clear=True)
            else:
                fig = ax.get_figure()

            if not isinstance(positions_list, (list, tuple,)):
                ## Wrap in a list
                positions_list = [positions_list, ]

            # Flatten the positions_list to get all positions for setting y-limits
            all_positions = np.concatenate(positions_list)
            n_all_positions: int = len(all_positions)

            # Prepare x-values for time bins
            if flat_time_window_edges is not None:
                ## Prefer edges over centers
                assert (len(flat_time_window_edges)-1) == n_all_positions, f"(len(flat_time_window_edges)-1): {(len(flat_time_window_edges)-1)} and len(all_positions): {len(all_positions)}"
                x_bins = deepcopy(flat_time_window_edges[:-1])  ## Left edges of bins
                bin_width: float = np.median(np.diff(x_bins))
                x_starts = x_bins
                x_ends = x_bins + bin_width
            elif flat_time_window_centers is not None:
                assert len(flat_time_window_centers) == n_all_positions, f"flat_time_window_centers must have the same length as positions, but len(flat_time_window_centers): {len(flat_time_window_centers)} and len(all_positions): {len(all_positions)}"
                x_bins = deepcopy(flat_time_window_centers)
                bin_width: float = np.median(np.diff(x_bins))
                x_starts = x_bins - bin_width / 2
                x_ends = x_bins + bin_width / 2
            else:
                ## Use indices as the x_bins
                x_bins = np.arange(n_all_positions + 1)  # Time bin edges
                bin_width: float = 1.0
                x_starts = x_bins[:-1]
                x_ends = x_bins[1:]

            # Calculate y-limits with padding
            if y_lims is not None:
                assert len(y_lims) == 2, f"y_lims: {y_lims}"
                ymin, ymax = y_lims
            else:
                ymin = min(all_positions) - 10
                ymax = max(all_positions) + 10

            # Calculate group lengths and group end indices
            group_lengths = (float(bin_width) * np.array([len(positions) for positions in positions_list]))
            group_end_indices = np.cumsum(group_lengths)[:-1]  # Exclude the last index

            ## Find the longest subsequence
            longest_subsequence_idx: int = np.argmax(group_lengths)


            # Plot vertical lines at regular time bins excluding group splits
            regular_x_bins = np.setdiff1d(x_bins, group_end_indices)
            if not should_skip_time_bin_edges_vlines:
                out_dict['time_bin_edges_vlines'] = ax.vlines(regular_x_bins, ymin, ymax, **time_bin_edges_vlines_kwargs)

            if not should_skip_split_vlines:
                # Highlight separator lines where splits occur
                out_dict['split_vlines'] = ax.vlines(group_end_indices, ymin, ymax, **split_vlines_kwargs)


            # Define a colormap (override via subsequence_cmap=...; default tab10 for other callers)
            if subsequence_cmap is None:
                cmap = plt.get_cmap('tab10')
            elif isinstance(subsequence_cmap, str):
                cmap = plt.get_cmap(subsequence_cmap)
            else:
                cmap = subsequence_cmap
            cmap = modify_colormap_alpha(cmap=cmap, alpha=subsequence_line_color_alpha)
            num_colors: int = cmap.N

            # Initialize intrusion shading
            out_dict['intrusion_shading'] = []

            # Shade intrusion time bins
            if not should_skip_intrusion_time_bin_shading:
                if is_intrusion is not None:
                    for i in range(n_all_positions):
                        if is_intrusion[i]:
                            ax.axvspan(x_starts[i], x_ends[i], **intrusion_time_bin_shading_kwargs)
                            out_dict['intrusion_shading'].append((x_starts[i], x_ends[i]))

            
            if not should_skip_direction_change_lines:
                # Draw direction change lines
                out_dict['direction_change_lines'] = []
                
                if direction_changes is not None:
                    for i in range(n_all_positions):
                        if direction_changes[i]:
                            x_line = x_starts[i]
                            line = ax.axvline(x_line, **direction_change_lines_kwargs)
                            out_dict['direction_change_lines'].append(line)
                            
                if position_changes_info_df is not None:
                    exceeding_jump_dist_diff_df = position_changes_info_df[position_changes_info_df['exceeds_jump_distance']] 
                    is_x_axis_integer_bin_indexed: bool = (x_starts[0] < 1)

                    
                    if is_x_axis_integer_bin_indexed:
                        change_times = exceeding_jump_dist_diff_df.index.to_numpy()
                        # change_times = change_times - change_times[0] ## subtract the start time to get to relative indexing
                    else:                        
                        change_times = exceeding_jump_dist_diff_df['t'].to_numpy()
                        
                    prev_pos = exceeding_jump_dist_diff_df['prev_pos'].to_numpy()
                    next_pos = exceeding_jump_dist_diff_df['next_pos'].to_numpy()
                    
                    out_dict['direction_change_lines'] = ax.vlines(change_times, prev_pos, next_pos, **direction_change_lines_kwargs)


            # Plot horizontal lines with customizable color
            out_dict['subsequence_positions_hlines_dict'] = {}
            out_dict['subsequence_arrows_dict'] = {}
            out_dict['subsequence_arrow_labels_dict'] = {}
            out_dict['main_sequence_position_dots'] = {}
            if not should_skip_subsequence_relative_bin_idx_labels:
                out_dict['subsequence_bin_count_labels_dict'] = {}
            
            # Keep track of the current x position
            x_start = x_starts[0]
            position_index = 0  # Global position index across all subsequences

            ## sort the subsequences by length so that the colors are always assigned in a consistent order (longest == color0, 2nd-longests == color1, ....)
            subsequence_lengths = np.array([len(x) for x in positions_list])
            # main_subsequence_length: int = np.max(subsequence_lengths)
            # subsequence_len_sort_indicies = np.argsort(subsequence_lengths, kind='stable')[::-1] ## reverse sorted for length
            # subsequence_len_sort_indicies = np.argsort((-subsequence_lengths), kind='stable') # [:n] # `(-subsequence_lengths)` negate the lengths so the largest value is actually the lowest
            subsequence_len_sort_indicies = kwargs.pop('subsequence_len_sort_indicies', None) # `(-subsequence_lengths)` negate the lengths so the largest value is actually the lowest
            if subsequence_len_sort_indicies is None:
                subsequence_len_sort_indicies = np.argsort((-subsequence_lengths), kind='stable') ## use default, sort by literal sequence length
                main_subsequence_length: int = np.max(subsequence_lengths)
            else:
                main_subsequence_length: int = subsequence_lengths[subsequence_len_sort_indicies[0]]         

            Assert.same_length(subsequence_len_sort_indicies, subsequence_lengths)

            sorted_subsequence_lengths = deepcopy(subsequence_lengths)[subsequence_len_sort_indicies].tolist()
            len_sorted_subsequence_idxs = np.arange(len(subsequence_lengths))[subsequence_len_sort_indicies].tolist()
            #TODO 2024-12-16 12:35: - [ ] Fix subsequence length calculation so that it's synchronized with the method used to rank the subsequences in the `post_compute_subsequence_properties` fcn.
                ## IMPORTANT! This is how the plots and the labels are getting off when called externally.
            

            # subsequence_len_rank_list = [for i, v in enumerate(sorted_subsequence_lengths)]
            
            if debug_print:
                print(f'subsequence_lengths -- main_subsequence_length: {main_subsequence_length}\n\tsubsequence_lengths: {subsequence_lengths}, subsequence_len_sort_indicies: {subsequence_len_sort_indicies}')
                # print(f'\t test_sorted: subsequence_lengths[subsequence_len_sort_indicies]: {subsequence_lengths[subsequence_len_sort_indicies]}') 
                print(f'\t test_sorted: len_sorted_subsequence_idxs[subsequence_len_sort_indicies]: {len_sorted_subsequence_idxs[subsequence_len_sort_indicies]}')    
            for subsequence_idx, subsequence_positions in enumerate(positions_list):
                num_positions: int = len(subsequence_positions)
                curr_subsequence_end_position: float = float(num_positions) * bin_width
                # color = cmap(subsequence_idx % num_colors)
                # curr_subsequence_size_sorted_idx: int = subsequence_len_sort_indicies[subsequence_idx]
                curr_subsequence_size_sorted_idx: int = len_sorted_subsequence_idxs.index(subsequence_idx)
                
                color = cmap(curr_subsequence_size_sorted_idx % num_colors) ## curr color set here
                
                is_main_sequence: bool = (num_positions == main_subsequence_length) and (curr_subsequence_size_sorted_idx == 0) # (curr_subsequence_size_sorted_idx == 0) # longest subsequence
                x_rel_indices = np.arange(num_positions)
                x_indices = x_start + (x_rel_indices * bin_width)
                x_starts_subseq = x_indices
                x_centers_subseq = x_indices + (float(bin_width) / 2.0)
                x_ends_subseq = x_indices + bin_width

                if debug_print:
                    print(f'subsequence_idx: {subsequence_idx}, curr_subsequence_size_sorted_idx: {curr_subsequence_size_sorted_idx}, num_positions: {num_positions}, subsequence_positions: {subsequence_positions}, is_main_sequence: {is_main_sequence}')

                if not is_main_sequence:
                    sequence_position_hlines_kwargs.update(alpha=(0.95 * non_main_sequence_alpha_multiplier))
                else:
                    # is main sequence
                    sequence_position_hlines_kwargs.update(alpha=0.95)                    


                if is_main_sequence and (not should_skip_main_sequence_position_dots):
                    ## plot the dots indidicating that this is the main sequence
                    if debug_print:
                        print(f'main_sequence_position_dots -- color: {color}\n\tsubsequence_idx: {subsequence_idx}, subsequence_positions: {subsequence_positions}')
                    out_dict['main_sequence_position_dots'][subsequence_idx] = ax.scatter(x_centers_subseq, subsequence_positions, color=color, **main_sequence_position_dots_kwargs)

                    
                if (not should_skip_sequence_position_hlines):
                    if (is_main_sequence or should_show_non_main_sequence_hlines):
                        # Plot horizontal lines for position values within each time bin
                        # Adjust colors for intrusion time bins
                        # colors = [color if is_intrusion is None or not is_intrusion[position_index + i] else 'red' for i in range(num_positions)]
                        colors = [color for i in range(num_positions)]
                        out_dict['subsequence_positions_hlines_dict'][subsequence_idx] = ax.hlines(subsequence_positions, xmin=x_starts_subseq, xmax=x_ends_subseq, colors=colors, **sequence_position_hlines_kwargs)


                if not should_skip_subsequence_relative_bin_idx_labels:
                    if (is_main_sequence or should_skip_if_non_main_sequence_subsequence_relative_bin_idx_labels):
                        out_dict = _subfn_draw_subsequence_index_labels(out_dict, subsequence_idx=subsequence_idx, subsequence_positions=subsequence_positions, x_rel_indices=x_rel_indices, x_centers_subseq=x_centers_subseq, subsequence_color=color, **subsequence_relative_bin_idx_labels_kwargs)

            


                # Update x_start for next group
                x_start += curr_subsequence_end_position
                position_index += num_positions
            ## end for subsequence_idx, subsequence_positions in...
            
            if enable_position_difference_indicators:
                ## Draw "change" arrows between each adjacent bin showing the amount of y-pos change
                # x_starts_subseq = (x_starts[0] + (np.arange(len(all_positions)) * bin_width))
                out_dict = _subfn_draw_change_arrows(out_dict, subsequence_idx=0, subsequence_positions=all_positions, x_starts_subseq=x_starts, bin_width=bin_width, num_positions=len(all_positions))
                

            if enable_axes_formatting:
                # Set axis labels and limits
                ax.set_xlabel('Time Bins')
                ax.set_ylabel('Position')
                # ax.set_xlim(0, N)
                # ax.set_xticks(x_bins)
                # ax.set_ylim(ymin, ymax)
                
            if y_lims is not None:
                assert len(y_lims) == 2, f"y_lims: {y_lims}"
                ymin, ymax = y_lims
                ax.set_ylim(ymin, ymax)

            out = MatplotlibRenderPlots(name='test', figures=[fig, ], axes=ax, plots=out_dict, **kwargs)
            if not defer_show:
                plt.show()

            return out  # Return the MatplotlibRenderPlots object


    @classmethod
    @function_attributes(short_name=None, tags=['plot', 'legend', 'debug'], input_requires=[], output_provides=[], uses=[], used_by=['._plot_step_by_step_subsequence_partition_process'], creation_date='2026-04-08 00:00', related_items=[])
    def _draw_partition_plot_legend(cls, ax) -> object:
        """Draw a proxy-artist legend explaining partition-plot decorations onto a label axis.

        Matches styles used by `_debug_plot_time_bins_multiple` (hlines, bin indices, vlines, intrusion shading, main-sequence markers, Δ arrows).
        """
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        ax.axis('off')
        handles = [
            Line2D([0], [0], color='C0', linewidth=4, solid_capstyle='butt', label='Decoded position (per time bin)'),
            Line2D([0], [0], marker='$0$', color='none', markeredgecolor='C0', markerfacecolor='black', markersize=10, label='Subsequence-relative bin index'),
            Line2D([0], [0], color='grey', linestyle='--', linewidth=0.5, label='Time bin edges'),
            Line2D([0], [0], color='black', linestyle='-', linewidth=1, label='Subsequence split boundary'),
            Line2D([0], [0], color='yellow', linestyle=':', linewidth=2, label='Direction change'),
            Patch(facecolor='red', alpha=0.15, edgecolor='none', label='Intrusion time bin'),
            Line2D([0], [0], marker='^', color='C0', markeredgecolor='red', markerfacecolor='C0', markersize=10, linestyle='None', label='Main sequence positions'),
            Line2D([0], [0], color=(0.25, 0.25, 0.25, 0.55), linewidth=1.2, marker='>', markersize=7, label='Position Δ between bins'),
        ]
        legend = ax.legend(handles=handles, loc='upper left', frameon=False, fontsize=8, handlelength=2.5, borderaxespad=0.0, title='Plot legend')
        if legend.get_title() is not None:
            legend.get_title().set_fontsize(9)
        return legend


    @function_attributes(short_name=None, tags=['plot', 'debug'], input_requires=[], output_provides=[], uses=['._debug_plot_time_bins_multiple'], used_by=['._plot_step_by_step_subsequence_partition_process', 'cls.plot_test_subsequences_as_ax_stack'], creation_date='2025-01-22 13:03', related_items=[])
    def plot_time_bins_multiple(self, num='debug_plot_time_binned_positions', ax=None, enable_position_difference_indicators=True, enable_axes_formatting=False, override_positions_list=None, flat_time_window_edges=None,
                                arrow_alpha: float = 0.4, subsequence_line_color_alpha: float = 0.55, **kwargs):
        if override_positions_list is None:
            override_positions_list = self.merged_split_positions_arrays
        if flat_time_window_edges is None:
            flat_time_window_edges = self.flat_time_window_edges

        # Extract 'is_intrusion' array from sequence_info_df
        is_intrusion = None
        direction_changes = None
        if self.position_bins_info_df is not None:
            if 'is_intrusion' in self.position_bins_info_df.columns:
                is_intrusion = self.position_bins_info_df['is_intrusion'].values
            if 'direction_change' in self.position_bins_info_df.columns:
                direction_changes = self.position_bins_info_df['direction_change'].values


        # subsequence_lengths = np.array([len(x) for x in override_positions_list])
        # subsequence_len_sort_indicies = np.argsort((-subsequence_lengths), kind='stable')
        
        # sorted_subsequences_df: pd.DataFrame = deepcopy(self.subsequences_df).sort_values(['main_rank'], ascending=False)
        # if np.all(override_positions_list == self.merged_split_positions_arrays):
        # Use np.array_equal (not `a == b`) so unequal shapes return False instead of raising ValueError.
        _is_same_as_merged = (len(override_positions_list) == len(self.merged_split_positions_arrays)) and all(np.array_equal(a, b) for a, b in zip(override_positions_list, self.merged_split_positions_arrays))
        if _is_same_as_merged:
            sorted_subsequence_idxs = deepcopy(self.subsequences_df).sort_values(['main_rank'], ascending=True).index.to_numpy()
        else:
            sorted_subsequence_idxs = None # use the default sorts

        y_lims = (self.pos_bin_edges[0], self.pos_bin_edges[-1])
        
        return self._debug_plot_time_bins_multiple(
            positions_list=override_positions_list,
            num=num,
            ax=ax,
            enable_position_difference_indicators=enable_position_difference_indicators,
            flat_time_window_centers=kwargs.pop('flat_time_window_centers', self.flat_time_window_centers),
            flat_time_window_edges=flat_time_window_edges,
            enable_axes_formatting=enable_axes_formatting,
            arrow_alpha=arrow_alpha,
            subsequence_line_color_alpha=subsequence_line_color_alpha,
            is_intrusion=is_intrusion,  # Pass the intrusion information
            direction_changes=direction_changes,  # Pass the direction change information
            position_info_df=self.position_bins_info_df, position_changes_info_df=self.position_changes_info_df, subsequences_df=self.subsequences_df,
            subsequence_len_sort_indicies=sorted_subsequence_idxs,
            y_lims=y_lims,
            **kwargs
        )


    @function_attributes(short_name=None, tags=['plot', 'debug'], input_requires=[], output_provides=[], uses=['.plot_time_bins_multiple'], used_by=[], creation_date='2025-01-22 13:03', related_items=[])
    def _plot_step_by_step_subsequence_partition_process(self, extant_fig=None, extant_ax_dict=None, force_integer_x_axis_index: bool = True, use_debug_step_intermediates:bool=True, fig_name: Optional[str]=None, **kwargs):
        """ diagnostic for debugging the step-by-step sequence partitioning heuristics 
        
        out: MatplotlibRenderPlots = partition_result._plot_step_by_step_subsequence_partition_process()
        out

        """
        from pyphocorehelpers.DataStructure.RenderPlots.MatplotLibRenderPlots import MatplotlibRenderPlots
        import matplotlib.pyplot as plt
        
        enable_axes_position_debug_colors: bool = False

        # defer_show=True: each subplot call would otherwise plt.show() and block the Qt mainloop mid-loop (only first panel draws).
        common_plot_time_bins_multiple_kwargs = dict(subsequence_line_color_alpha=0.95, arrow_alpha=0.4, enable_axes_formatting=True, defer_show=True) | kwargs
        linestyle = '-'


        # subplot_spec_list = [
        #                 ["ax_ungrouped_seq", "ax_label_ungrouped_seq"],
        #                 ["ax_grouped_seq", "ax_label_grouped_seq"],
        #                 ["ax_merged_grouped_seq", "ax_label_merged_grouped_seq"],
        #             ]
        

        # subplot_spec_list = [
        #                 ["ax_ungrouped_seq", "ax_label_ungrouped_seq"],
        #                 ["ax_grouped_seq", "ax_label_grouped_seq"],
        #                 ["ax_merged_grouped_seq", "ax_label_merged_grouped_seq"],
        #             ]
        # width_ratios=[6,2]
        width_ratios=[1]
        is_debug_step_intermediates_version: bool = False
        # Prebuilt mosaics (e.g. plot_all_tabbled_figure) use ax_ungrouped_seq/… — only use debug-step keys when we can create axes or they already exist.
        can_use_debug_step_intermediates: bool = bool(use_debug_step_intermediates and (len(self._debug_steps_split_positions_arrays) > 1))
        if can_use_debug_step_intermediates and (extant_ax_dict is not None):
            _debug_step_keys = list(self._debug_steps_split_positions_arrays.keys())
            can_use_debug_step_intermediates = all((k in extant_ax_dict) for k in _debug_step_keys)
        # label_ax_names: List[str] = [v[-1] for v in subplot_spec_list]
        if can_use_debug_step_intermediates:
            ## has debug intermediates:
            subplot_spec_list = [[v] for v in list(self._debug_steps_split_positions_arrays.keys())]
            subplot_spec_list.append(["ax_label_merged_grouped_seq"])
    
            label_ax_names: List[str] = ["ax_label_merged_grouped_seq"]
            is_debug_step_intermediates_version = True
            
        else:
            ## Stack instead:
            subplot_spec_list = [
                            ["ax_ungrouped_seq"],
                            ["ax_grouped_seq"],
                            ["ax_merged_grouped_seq"],
                            ["ax_label_merged_grouped_seq"],
                        ]
            # Tabbed 3x2 mosaics include unused right-column label axes; turn them all off so empty frames do not remain.
            if (extant_ax_dict is not None) and all((k in extant_ax_dict) for k in ("ax_label_ungrouped_seq", "ax_label_grouped_seq", "ax_label_merged_grouped_seq")):
                label_ax_names: List[str] = ["ax_label_ungrouped_seq", "ax_label_grouped_seq", "ax_label_merged_grouped_seq"]
            else:
                label_ax_names: List[str] = ["ax_label_merged_grouped_seq"]

        fig_num = kwargs.pop('num', None)
        merged_plots_out_dict = {}
        if extant_ax_dict is None:
            if extant_fig is None:
                ## needs create new fig
                fig = plt.figure(layout="constrained", num=fig_num, clear=True)
                ax_dict = None
            else:
                ## already exists
                fig = extant_fig
                Assert.len_equals(fig.axes, required_length=3)
                ax_dict = dict(zip(["ax_ungrouped_seq", "ax_grouped_seq", "ax_merged_grouped_seq"], fig.axes))
                # for ax in fig.axes:
                #     ax.remove()

            if ax_dict is None:
                ## create new axes                            
                ax_dict = fig.subplot_mosaic(subplot_spec_list,
                    sharex=True, sharey=True,
                    gridspec_kw=dict(width_ratios=width_ratios, wspace=0, hspace=0.15) # `wspace=0`` is responsible for sticking the pf and the activity axes together with no spacing
                )
        else:
            ## already exists
            Assert.len_equals(extant_ax_dict, 6)
            ax_dict = extant_ax_dict
            fig = extant_ax_dict['ax_ungrouped_seq'].get_figure()
            

        # flat_time_window_edges = np.arange(self.total_num_subsequence_bins+1)
        # bin_width, (t_bin_starts, t_bin_centers, t_bin_ends), x_bins = self.get_flat_time_bins_info()
        # Assert.len_equals(t_bin_starts, required_length=self.n_flat_position_bins)
        # Assert.len_equals(t_bin_centers, required_length=self.n_flat_position_bins)
        # Assert.len_equals(t_bin_ends, required_length=self.n_flat_position_bins)
        

        if (not force_integer_x_axis_index) and (self.flat_time_window_edges is not None):
            flat_time_window_edges = deepcopy(self.flat_time_window_edges)
            Assert.len_equals(flat_time_window_edges, required_length=(self.total_num_subsequence_bins+1))

        else:    
            flat_time_window_edges = np.arange(self.total_num_subsequence_bins+1)
            Assert.len_equals(flat_time_window_edges, required_length=(self.total_num_subsequence_bins+1))
        


        # ==================================================================================================================== #
        # Set up text label axes to the right of the plotting axes:                                                            #
        # ==================================================================================================================== #
        # ax_dict["ax_label_ungrouped_seq"].axis("off")
        # ax_dict["ax_label_grouped_seq"].axis("off")
        # ax_dict["ax_label_merged_grouped_seq"].axis("off")
        for a_label_ax_name in label_ax_names:
            ax_dict[a_label_ax_name].axis('off')

        longest_seq_length_dict = {'all': self.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=False, should_use_no_repeat_values=False),
            'ignoring_intru': self.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=True, should_use_no_repeat_values=False),
            'no_repeat': self.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=False, should_use_no_repeat_values=True),
            'ignoring_both': self.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=True, should_use_no_repeat_values=True),
        }

        longest_seq_length_multiline_label_str: str = '\n'.join([': '.join([k, str(v)]) for k, v in longest_seq_length_dict.items()])


        pre_merged_debug_sequences_kwargs = dict(
            sequence_position_hlines_kwargs=dict(linewidth=2, linestyle=linestyle, zorder=10, alpha=1.0), # high-zorder to place it on-top, linestyle is "densely-dashed"
            # sequence_position_hlines_kwargs=dict(linewidth=3, linestyle=linestyle, zorder=11, alpha=1.0),
            split_vlines_kwargs = dict(should_skip=False),
            time_bin_edges_vlines_kwargs = dict(should_skip=False),
            direction_change_lines_kwargs = dict(should_skip=False),
            intrusion_time_bin_shading_kwargs = dict(should_skip=False),
            main_sequence_position_dots_kwargs = dict(should_skip=False, linewidths=2, marker ="^", edgecolor ="red", s = 100, zorder=1),
        )
    

        if is_debug_step_intermediates_version:
            ## `is_debug_step_intermediates_version`: if True, means it uses the position lists in the dict `self._debug_steps_split_positions_arrays` that were built up during self.compute()
            for k, a_positions_list in self._debug_steps_split_positions_arrays.items():
                ax = ax_dict[k]
                ax.set_title(f'{k}')
                a_debug_sequences_kwargs = deepcopy(pre_merged_debug_sequences_kwargs) | dict()
                an_out: MatplotlibRenderPlots = self.plot_time_bins_multiple(ax=ax, enable_position_difference_indicators=True,
                    flat_time_window_edges=flat_time_window_edges, override_positions_list=a_positions_list, **common_plot_time_bins_multiple_kwargs, **a_debug_sequences_kwargs,
                )        
                merged_plots_out_dict[k] = an_out.plots
        else:
            # ax_dict["ax_label_ungrouped_seq"].text(0.5, 0.5, "Line1\nLine2", ha="center", va="center")
            # ax_dict["ax_label_grouped_seq"].text(0.5, 0.5, "Line1\nLine2", ha="center", va="center")
            # ax_dict["ax_label_merged_grouped_seq"].text(0.5, 0.5, longest_seq_length_multiline_label_str, ha="center", va="center")


            # Set text aligned to the top of the axes and centered horizontally
            # for a_label_ax_name in label_ax_names:
            #     ax_dict[a_label_ax_name].text(0.5, 1.0, "Line1\nLine2", ha="left", va="top", transform=ax_dict[a_label_ax_name].transAxes) ## setup default

            # ax_dict["ax_label_ungrouped_seq"].text(0.5, 1.0, "Line1\nLine2", ha="left", va="top", transform=ax_dict["ax_label_ungrouped_seq"].transAxes)
            # ax_dict["ax_label_grouped_seq"].text(0.5, 1.0, "Line1\nLine2", ha="left", va="top", transform=ax_dict["ax_label_grouped_seq"].transAxes)
            if 'ax_label_ungrouped_seq' in ax_dict:
                merged_plots_out_dict['partition_plot_legend'] = self._draw_partition_plot_legend(ax_dict['ax_label_ungrouped_seq'])
            if 'ax_label_grouped_seq' in ax_dict:
                ax_dict['ax_label_grouped_seq'].axis('off')
            ax_dict["ax_label_merged_grouped_seq"].text(0.5, 1.0, longest_seq_length_multiline_label_str, ha="left", va="top", transform=ax_dict["ax_label_merged_grouped_seq"].transAxes)
            split_most_likely_positions_arrays = deepcopy(self.flat_positions) ## unsplit positions
            pre_partitioned_debug_sequences_kwargs = dict(sequence_position_hlines_kwargs=dict(linewidth=2, linestyle=linestyle, zorder=10, alpha=1.0), # high-zorder to place it on-top, linestyle is "densely-dashed"
                split_vlines_kwargs = dict(should_skip=False),
                time_bin_edges_vlines_kwargs = dict(should_skip=False),
                direction_change_lines_kwargs = dict(should_skip=True),
                intrusion_time_bin_shading_kwargs = dict(should_skip=True),
                main_sequence_position_dots_kwargs = dict(should_skip=True),
            )
            
            # out: MatplotlibRenderPlots = SubsequencesPartitioningResult._debug_plot_time_bins_multiple(positions_list=split_most_likely_positions_arrays, ax=ax_dict["ax_ungrouped_seq"])
            out: MatplotlibRenderPlots = self.plot_time_bins_multiple(num='debug_plot_merged_time_binned_positions', ax=ax_dict["ax_ungrouped_seq"], enable_position_difference_indicators=True,
                flat_time_window_edges=flat_time_window_edges, override_positions_list=split_most_likely_positions_arrays, **common_plot_time_bins_multiple_kwargs, **pre_partitioned_debug_sequences_kwargs,
            )
            merged_plots_out_dict["ax_ungrouped_seq"] = out.plots
            ## Add initially-sequenced result:

            
            split_positions_arrays = deepcopy(self.split_positions_arrays)
            out2: MatplotlibRenderPlots = self.plot_time_bins_multiple(num='debug_plot_merged_time_binned_positions', ax=ax_dict["ax_grouped_seq"], enable_position_difference_indicators=True,
                flat_time_window_edges=flat_time_window_edges, override_positions_list=split_positions_arrays, **common_plot_time_bins_multiple_kwargs, **pre_merged_debug_sequences_kwargs,
                # sequence_position_hlines_kwargs=dict(linewidth=3, linestyle='-', zorder=11, alpha=1.0),
            )
            merged_plots_out_dict["ax_grouped_seq"] = out2.plots
            
            #(offset, (on_off_seq)). For example, (0, (3, 10, 1, 15)) means (3pt line, 10pt space, 1pt line, 15pt space) with no offset, while (5, (10, 3)), means (10pt line, 3pt space), but skip the first 5pt line.
            # linestyle = (0, (5, 1))
            # linestyle = (0, (1, 1)) # dots with 1pt dot, 0.5pt space
            # linestyle = '-'
            # Plot only the positions themselves, as dotted overlaying lines

            ## Add re-sequenced (merged) result:
            a_debug_sequences_kwargs = deepcopy(pre_merged_debug_sequences_kwargs) | dict()
            merged_split_positions_arrays = deepcopy(self.merged_split_positions_arrays)
            an_out: MatplotlibRenderPlots = self.plot_time_bins_multiple(num='debug_plot_merged_time_binned_positions', ax=ax_dict["ax_merged_grouped_seq"], enable_position_difference_indicators=True,
                flat_time_window_edges=flat_time_window_edges, override_positions_list=merged_split_positions_arrays, **common_plot_time_bins_multiple_kwargs, **a_debug_sequences_kwargs,
            )        
            merged_plots_out_dict["ax_merged_grouped_seq"] = an_out.plots
            
            # out.plots = merged_plots_out_dict ## set main plots to the dict of plots

            # out3: MatplotlibRenderPlots = self.plot_time_bins_multiple(num='debug_plot_merged_time_binned_positions', ax=ax_dict["ax_grouped_seq"], enable_position_difference_indicators=True,
            #     flat_time_window_edges=flat_time_window_edges, subsequence_line_color_alpha=0.95, arrow_alpha=0.9, 
            # )
            # ax = out.ax
            if enable_axes_position_debug_colors:
                # Assign colors to each axis to visualize their positions
                ax_dict["ax_ungrouped_seq"].set_facecolor("lightblue")  # Light blue for the ungrouped sequence axis
                ax_dict["ax_label_ungrouped_seq"].set_facecolor("lightgreen")  # Light green for the corresponding label axis
                ax_dict["ax_grouped_seq"].set_facecolor("lightcoral")  # Light coral for the grouped sequence axis
                # ax_dict["ax_label_grouped_seq"].set_facecolor("wheat")  # Wheat for the corresponding label axis
                # ax_dict["ax_merged_grouped_seq"].set_facecolor("lavender")  # Lavender for the merged grouped sequence axis
                # ax_dict["ax_label_merged_grouped_seq"].set_facecolor("peachpuff")  # Peach puff for the corresponding label axis

        if fig_name is not None:
            fig.suptitle(fig_name)
            if fig.canvas.manager is not None:
                fig.canvas.manager.set_window_title(fig_name)

        merged_out = MatplotlibRenderPlots(name='merged', figures=[fig, ], ax_dict=ax_dict, plots=merged_plots_out_dict)

        # out2: MatplotlibRenderPlots = SubsequencesPartitioningResult._debug_plot_time_bins_multiple(positions_list=final_out_subsequences, num='debug_plot_merged_time_binned_positions')
        return merged_out


@define(slots=False, repr=False)
class SpatialSubsequencesResult(ComputedResult):
    """V1 and V2 spatial-subsequence tables and posterior-flow trajectories from the in-sample ripple decodes.

    from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequencesResult
    spatial_result: SpatialSubsequencesResult = curr_active_pipeline.global_computation_results.computed_data.get('SpatialSubsequences', None)
    """
    _VersionedResultMixin_version: str = "2026.12.11_1"

    spatial_subsequences_df: Optional[pd.DataFrame] = serialized_field(default=None, metadata={'desc': "algorithm='v1' joint spatial subsequences on the in-sample ripple decodes"})
    spatial_subsequences_v2_df: Optional[pd.DataFrame] = serialized_field(default=None, metadata={'desc': "algorithm='v2' joint spatial subsequences on the in-sample ripple decodes"})
    posterior_flow_trajectories_df: Optional[pd.DataFrame] = serialized_field(default=None, metadata={'desc': 'posterior-flow trajectories on the in-sample ripple decodes'})
    CSV_FRAME_IDENTIFIERS: ClassVar[List[Tuple[str, str]]] = [('spatial_subsequences_df', '(spatial_subsequences_df)'), ('spatial_subsequences_v2_df', '(spatial_subsequences_v2_df)'), ('posterior_flow_trajectories_df', '(posterior_flow_trajectories_df)')]


    @classmethod
    def _is_complete(cls, spatial_result) -> bool:
        """True when the stored spatial and flow frames are DataFrames (empty frames count)."""
        if not isinstance(spatial_result, cls):
            return False
        if not isinstance(getattr(spatial_result, 'spatial_subsequences_df', None), pd.DataFrame):
            return False
        if not isinstance(getattr(spatial_result, 'spatial_subsequences_v2_df', None), pd.DataFrame):
            return False
        if not isinstance(getattr(spatial_result, 'posterior_flow_trajectories_df', None), pd.DataFrame):
            return False
        return True



    @classmethod
    def ensure_computed(cls, curr_active_pipeline, force_recompute: bool = False) -> "SpatialSubsequencesResult":
        """Return `computed_data['SpatialSubsequences']`, running `spatial_subsequence_extraction` when it is missing or `force_recompute` is set."""
        computed_data = curr_active_pipeline.global_computation_results.computed_data
        spatial_result = computed_data.get('SpatialSubsequences', None)
        if bool(force_recompute) or (not cls._is_complete(spatial_result)):
            if bool(force_recompute):
                computed_data.pop('SpatialSubsequences', None)
            print(f'\tcomputing spatial_subsequence_extraction (force_recompute={bool(force_recompute)})...', flush=True)
            curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['spatial_subsequence_extraction'], enabled_filter_names=None, fail_on_exception=True, debug_print=False)
            spatial_result = computed_data.get('SpatialSubsequences', None)
        if not cls._is_complete(spatial_result):
            raise RuntimeError('spatial_subsequence_extraction did not store SpatialSubsequences')
        return spatial_result



    @classmethod
    def export_csvs(cls, spatial_result, curr_active_pipeline, ripple_decoding_time_bin_size: float, parent_output_path, output_date_str: str, include_v1: bool = True, include_v2: bool = True, include_flow: bool = True, register_fn: Optional[Callable] = None) -> Dict[str, str]:
        """Write `(spatial_subsequences_df)_tbin-…`, `(spatial_subsequences_v2_df)_tbin-…`, and `(posterior_flow_trajectories_df)_tbin-…`. A missing frame is skipped; an empty frame is written."""
        include_by_attr: Dict[str, bool] = {'spatial_subsequences_df': bool(include_v1), 'spatial_subsequences_v2_df': bool(include_v2), 'posterior_flow_trajectories_df': bool(include_flow)}
        tbin_str: str = f"{round(float(ripple_decoding_time_bin_size), ndigits=5)}"
        written: Dict[str, str] = {}
        for attr_name, identifier in cls.CSV_FRAME_IDENTIFIERS:
            if not include_by_attr.get(attr_name, False):
                continue
            spatial_df = getattr(spatial_result, attr_name, None)
            if spatial_df is None:
                continue
            data_identifier_str: str = f'{identifier}_tbin-{tbin_str}'
            out_path, _out_filename, _out_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=str(output_date_str), data_identifier_str=data_identifier_str, parent_output_path=parent_output_path, out_extension='.csv')
            spatial_df.to_csv(out_path)
            if register_fn is not None:
                register_fn(out_path, data_identifier_str)
            written[attr_name] = out_path
            print(f'\texported {attr_name} ({int(len(spatial_df))} rows) -> {out_path}', flush=True)
        ## END for attr_name, identifier in cls.CSV_FRAME_IDENTIFIERS...

        return written



    @classmethod
    def align_epoch_idx_to_starts(cls, spatial_df: Optional[pd.DataFrame], displayed_starts: NDArray, atol: float = 0.01) -> Optional[pd.DataFrame]:
        """Copy whose `epoch_idx` is the displayed-start row within `atol`. Rows with no match are dropped. The stored frame is unchanged."""
        if not isinstance(spatial_df, pd.DataFrame):
            return None
        if ('parent_epoch_start' not in spatial_df.columns) or (len(spatial_df) < 1):
            return spatial_df.copy()
        displayed = np.asarray(displayed_starts, dtype=float).reshape(-1)
        src_starts = pd.to_numeric(spatial_df['parent_epoch_start'], errors='coerce').to_numpy(dtype=float)
        mapped_idx = np.full((len(src_starts),), -1, dtype=int)
        for row_i, a_start in enumerate(src_starts):
            if not np.isfinite(a_start):
                continue
            hits = np.where(np.isfinite(displayed) & (np.abs(displayed - float(a_start)) <= float(atol)))[0]
            if len(hits) > 0:
                mapped_idx[row_i] = int(hits[0])
        ## END for row_i, a_start in enumerate(src_starts)...

        aligned = spatial_df.copy()
        aligned['epoch_idx'] = mapped_idx
        return aligned.loc[aligned['epoch_idx'] >= 0].copy()


@define(slots=False, repr=False)
class HeuristicsResult(ComputedResult):
    """ Represents a rigorous test of decoding performance by splitting the lap epochs into Train/Test periods
    
    Usage:
    
    from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicsResult
    
    heuristics_result: HeuristicsResult = curr_active_pipeline.global_computation_results.computed_data.get('Heuristics', None)
    if heuristics_result is None:
        return False
        
    """
    _VersionedResultMixin_version: str = "2026.03.07_0" # to be updated in your IMPLEMENTOR to indicate its version

    RIPPLE_SUBSEQUENCES_IDENTITY_COLUMNS: ClassVar[List[str]] = ['decoder_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'parent_epoch_label', 'ripple_idx']
    RIPPLE_SUBSEQUENCES_DROP_COLUMNS: ClassVar[List[str]] = ['positions']
    RIPPLE_SUBSEQUENCES_STABLE_EMPTY_COLUMNS: ClassVar[List[str]] = ['decoder_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'parent_epoch_label', 'ripple_idx', 'subsequence_idx', 'start_t', 'end_t', 'is_main', 'main_rank', 'len', 'len_excluding_intrusions', 'len_excluding_both', 'n_intrusion_bins', 'track_coverage_score', 'total_distance_traveled']

    heuristic_scores_df_dict: Dict[types.DecoderName, pd.DataFrame] = serialized_field(default=None)
    partition_result_dict: Dict[types.DecoderName, List[SubsequencesPartitioningResult]] = serialized_field(default=None)
    ripple_subsequences_df: Optional[pd.DataFrame] = serialized_field(default=None, metadata={'desc': "one row per contiguous heuristic subsequence across decoder×PBE epoch; includes start_t/end_t"})


    @classmethod
    @function_attributes(short_name=None, tags=['heuristic', 'subsequence', 'flatten', 'export'], input_requires=[], output_provides=[], uses=['SubsequencesPartitioningResult.subsequences_df'], used_by=['_decoded_epochs_heuristic_scoring', 'compute_and_export_decoders_epochs_decoding_and_evaluation_dfs_completion_function', 'figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-03-07 00:00', related_items=['build_PBE_epochs_from_subsequences_df'])
    def build_ripple_subsequences_df(cls, partition_result_dict: Dict[types.DecoderName, List[SubsequencesPartitioningResult]], a_decoded_filter_epochs_decoder_result_dict: Dict[types.DecoderName, DecodedFilterEpochsResult]) -> pd.DataFrame:
        """Flatten partition_result_dict into one row per contiguous subsequence with start_t/end_t and parent epoch identity.

        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicsResult
        ripple_subsequences_df = HeuristicsResult.build_ripple_subsequences_df(partition_result_dict, decoder_ripple_filter_epochs_decoder_result_dict)

        """
        from neuropy.core.epoch import ensure_dataframe

        row_dfs: List[pd.DataFrame] = []
        if partition_result_dict is None:
            return pd.DataFrame(columns=cls.RIPPLE_SUBSEQUENCES_STABLE_EMPTY_COLUMNS)

        for a_decoder_name, partition_results_list in partition_result_dict.items():
            if partition_results_list is None:
                continue
            a_decoded_result = a_decoded_filter_epochs_decoder_result_dict.get(a_decoder_name, None) if (a_decoded_filter_epochs_decoder_result_dict is not None) else None
            filter_epochs_df: Optional[pd.DataFrame] = None
            if a_decoded_result is not None:
                filter_epochs_df = ensure_dataframe(a_decoded_result.filter_epochs)

            for an_epoch_idx, a_partition_result in enumerate(partition_results_list):
                if (a_partition_result is None) or (a_partition_result.subsequences_df is None) or (len(a_partition_result.subsequences_df) < 1):
                    continue
                a_subseq_df: pd.DataFrame = deepcopy(a_partition_result.subsequences_df)
                drop_cols = [c for c in cls.RIPPLE_SUBSEQUENCES_DROP_COLUMNS if c in a_subseq_df.columns]
                if len(drop_cols) > 0:
                    a_subseq_df = a_subseq_df.drop(columns=drop_cols)
                a_subseq_df['decoder_name'] = a_decoder_name
                a_subseq_df['epoch_idx'] = int(an_epoch_idx)
                parent_epoch_start = np.nan
                parent_epoch_stop = np.nan
                parent_epoch_label = None
                ripple_idx = np.nan
                if (filter_epochs_df is not None) and (an_epoch_idx < len(filter_epochs_df)):
                    epoch_row = filter_epochs_df.iloc[an_epoch_idx]
                    if 'start' in filter_epochs_df.columns:
                        parent_epoch_start = epoch_row['start']
                    if 'stop' in filter_epochs_df.columns:
                        parent_epoch_stop = epoch_row['stop']
                    if 'label' in filter_epochs_df.columns:
                        parent_epoch_label = epoch_row['label']
                    if 'ripple_idx' in filter_epochs_df.columns:
                        ripple_idx = epoch_row['ripple_idx']
                    elif 'ripple_epoch_id' in filter_epochs_df.columns:
                        ripple_idx = epoch_row['ripple_epoch_id']
                a_subseq_df['parent_epoch_start'] = parent_epoch_start
                a_subseq_df['parent_epoch_stop'] = parent_epoch_stop
                a_subseq_df['parent_epoch_label'] = parent_epoch_label
                a_subseq_df['ripple_idx'] = ripple_idx
                row_dfs.append(a_subseq_df)
            ## END for an_epoch_idx, a_partition_result in enumerate(partition_results_list)...
        ## END for a_decoder_name, partition_results_list in partition_result_dict.items()...

        if len(row_dfs) < 1:
            return pd.DataFrame(columns=cls.RIPPLE_SUBSEQUENCES_STABLE_EMPTY_COLUMNS)

        out_df: pd.DataFrame = pd.concat(row_dfs, axis='index', ignore_index=True)
        leading_cols = [c for c in cls.RIPPLE_SUBSEQUENCES_IDENTITY_COLUMNS if c in out_df.columns]
        remaining_cols = [c for c in out_df.columns if c not in leading_cols]
        out_df = out_df.reindex(columns=(leading_cols + remaining_cols))
        return out_df


    @classmethod
    @function_attributes(short_name=None, tags=['heuristic', 'subsequence', 'PBE', 'promote', 'filter'], input_requires=[], output_provides=[], uses=[], used_by=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-03-08 00:00', related_items=['build_ripple_subsequences_df'])
    def build_PBE_epochs_from_subsequences_df(cls, ripple_subsequences_df_in: pd.DataFrame, spikes_df_in: pd.DataFrame, track_templates_obj: TrackTemplates, pipeline_obj, required_min_percentage_of_active_cells_val: Optional[float] = None,
                                             min_num_time_bins: Optional[int] = 2, subseq_len_ignoring_intrusions: Optional[int] = 3, subseq_track_coverage_score: Optional[float] = 0.1, time_bin_size: Optional[float] = None) -> pd.DataFrame:
        """Promote heuristic subsequences to candidate PBE epochs with looser per-subsequence inclusion thresholds (without recomputing heuristics).

        NOTE: subsequence intervals from different decoders can overlap, so aclu counts are computed per-interval via sorted spike searchsorted (not `co_filter_epochs_and_spikes`, which asserts non-overlapping epochs).
        When `required_min_percentage_of_active_cells_val` is None, the min-unique-aclu threshold filter is skipped (n_unique_aclus is still computed/attached when spikes are available).
        `min_num_time_bins` / `subseq_len_ignoring_intrusions` / `subseq_track_coverage_score` default below whole-event HeuristicThresholdFiltering; pass None to skip each constraint.
        `time_bin_size` is only used as a duration fallback when `len` is missing and `min_num_time_bins` is not None.
        Centralized for reuse by the PBE figure export and by notebooks that load `(ripple_heuristic_subsequences_df)_tbin-…` CSVs; not auto-stored or exported by the main heuristics pipeline.

        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicsResult
        PBE_epochs_from_subsequences_df = HeuristicsResult.build_PBE_epochs_from_subsequences_df(ripple_subsequences_df, spikes_df, track_templates, curr_active_pipeline, time_bin_size=0.025)
        """
        empty_cols: List[str] = ['start', 'stop', 'mid', 'duration', 'label', 'parent_epoch_start', 'parent_epoch_stop', 'parent_epoch_label', 'epoch_idx', 'ripple_idx', 'decoder_name', 'subsequence_idx', 'len', 'len_excluding_intrusions', 'track_coverage_score', 'total_distance_traveled', 'is_main', 'n_unique_aclus']
        if (ripple_subsequences_df_in is None) or (len(ripple_subsequences_df_in) < 1):
            return pd.DataFrame(columns=empty_cols)

        out_df: pd.DataFrame = deepcopy(ripple_subsequences_df_in)
        if ('start_t' not in out_df.columns) or ('end_t' not in out_df.columns):
            raise ValueError('ripple_subsequences_df missing required start_t/end_t columns for PBE_epochs_from_subsequences promotion.')
        out_df['start'] = pd.to_numeric(out_df['start_t'], errors='coerce')
        out_df['stop'] = pd.to_numeric(out_df['end_t'], errors='coerce')
        out_df = out_df[np.isfinite(out_df['start'].to_numpy(dtype=float)) & np.isfinite(out_df['stop'].to_numpy(dtype=float)) & (out_df['stop'] > out_df['start'])].copy()
        out_df['duration'] = out_df['stop'] - out_df['start']
        out_df['mid'] = 0.5 * (out_df['start'] + out_df['stop'])

        ## Min number of time bins (reuse precomputed `len`; do not recompute heuristics):
        if min_num_time_bins is not None:
            if 'len' in out_df.columns:
                out_df = out_df[pd.to_numeric(out_df['len'], errors='coerce') >= int(min_num_time_bins)].copy()
            else:
                if time_bin_size is None:
                    raise ValueError('time_bin_size is required when min_num_time_bins is set and ripple_subsequences_df lacks a `len` column.')
                out_df = out_df[out_df['duration'] >= (float(min_num_time_bins) * float(time_bin_size))].copy()

        ## Looser per-subsequence length / track coverage (None => skip that constraint):
        if subseq_len_ignoring_intrusions is not None:
            if 'len_excluding_intrusions' not in out_df.columns:
                raise ValueError('ripple_subsequences_df missing len_excluding_intrusions required for subsequence length inclusion.')
            out_df = out_df[pd.to_numeric(out_df['len_excluding_intrusions'], errors='coerce') >= int(subseq_len_ignoring_intrusions)].copy()
        if subseq_track_coverage_score is not None:
            if 'track_coverage_score' not in out_df.columns:
                raise ValueError('ripple_subsequences_df missing track_coverage_score required for subsequence coverage inclusion.')
            out_df = out_df[pd.to_numeric(out_df['track_coverage_score'], errors='coerce') >= float(subseq_track_coverage_score)].copy()
        if len(out_df) < 1:
            return out_df.reset_index(drop=True)

        ## Per-interval n_unique_aclus (allows overlapping decoder×subsequence windows):
        unique_interval_df: pd.DataFrame = out_df.drop_duplicates(subset=['start', 'stop'], keep='first')[['start', 'stop']].copy().reset_index(drop=True)
        included_aclus = track_templates_obj.any_decoder_neuron_IDs
        active_spikes_df = deepcopy(spikes_df_in)
        if included_aclus is not None:
            active_spikes_df = active_spikes_df.spikes.sliced_by_neuron_id(included_aclus)
        spk_time_col: str = active_spikes_df.spikes.time_variable_name if ((active_spikes_df is not None) and (len(active_spikes_df) > 0) and hasattr(active_spikes_df, 'spikes')) else 't_rel_seconds'
        if (active_spikes_df is None) or (len(active_spikes_df) < 1) or (spk_time_col not in active_spikes_df.columns) or ('aclu' not in active_spikes_df.columns):
            unique_interval_df['n_unique_aclus'] = 0
        else:
            spk_t = pd.to_numeric(active_spikes_df[spk_time_col], errors='coerce').to_numpy(dtype=float)
            spk_aclu = active_spikes_df['aclu'].to_numpy()
            finite_spk_mask = np.isfinite(spk_t)
            spk_t = spk_t[finite_spk_mask]
            spk_aclu = spk_aclu[finite_spk_mask]
            spk_order = np.argsort(spk_t, kind='mergesort')
            spk_t = spk_t[spk_order]
            spk_aclu = spk_aclu[spk_order]
            starts_arr = unique_interval_df['start'].to_numpy(dtype=float)
            stops_arr = unique_interval_df['stop'].to_numpy(dtype=float)
            n_unique_aclus_arr = np.zeros((len(unique_interval_df),), dtype=int)
            for i_interval, (st_i, en_i) in enumerate(zip(starts_arr, stops_arr)):
                i0 = int(np.searchsorted(spk_t, float(st_i), side='left'))
                i1 = int(np.searchsorted(spk_t, float(en_i), side='right'))
                if i1 > i0:
                    n_unique_aclus_arr[i_interval] = int(len(np.unique(spk_aclu[i0:i1])))
            ## END for i_interval, (st_i, en_i) in enumerate(zip(starts_arr, stops_arr))...

            unique_interval_df['n_unique_aclus'] = n_unique_aclus_arr

        ## Optional min-unique-aclu filter (`None` => skip threshold; still attach n_unique_aclus):
        if required_min_percentage_of_active_cells_val is None:
            print('\tmin_num_unique_aclu_inclusions: skipped (required_min_percentage_of_active_cells=None)', flush=True)
            filtered_unique_df: pd.DataFrame = unique_interval_df.copy()
        else:
            active_min_num_unique_aclu_inclusions_requirement: int = track_templates_obj.min_num_unique_aclu_inclusions_requirement(pipeline_obj, required_min_percentage_of_active_cells=float(required_min_percentage_of_active_cells_val))
            print(f'\tmin_num_unique_aclu_inclusions: {active_min_num_unique_aclu_inclusions_requirement}', flush=True)
            filtered_unique_df = unique_interval_df[unique_interval_df['n_unique_aclus'] >= int(active_min_num_unique_aclu_inclusions_requirement)].copy()
        if len(filtered_unique_df) < 1:
            return filtered_unique_df.reset_index(drop=True)

        filtered_df: pd.DataFrame = out_df.merge(filtered_unique_df[['start', 'stop', 'n_unique_aclus']].drop_duplicates(subset=['start', 'stop'], keep='first'), on=['start', 'stop'], how='inner').reset_index(drop=True)
        filtered_df['label'] = np.arange(len(filtered_df), dtype=np.int64)
        return filtered_df




class SpatialSubsequenceExtraction:
    """Split each decoded epoch into unidirectional, position-like joint subsequences across 1D decoders.

    Per decoder: 1D position-like scores drop non-falsifiable bins, long stationary runs are removed, and the
    existing ``SubsequencesPartitioningResult`` splits direction changes, jumps, and short intrusions.
    Across decoders: overlapping or briefly gapped runs stay one joint subsequence when no decoder would
    then contain two directions. Prefix, suffix, and long middle gaps are not members; ``start_t``/``end_t``
    stay on the original clock.

    from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
    spatial_df, debug = SpatialSubsequenceExtraction.extract_spatial_subsequences(posterior_by_decoder, x_edges_by_decoder, time_bin_edges, parent_epoch_start, parent_epoch_stop)
    """
    DECODER_COLOR_DICT: ClassVar[Dict[str, str]] = {'long_LR': '#0077BB', 'long_RL': '#33BBEE', 'short_LR': '#EE7733', 'short_RL': '#CC3311'}  # matches Figure 5 decoder legend colors
    DECODER_DISPLAY_NAME_DICT: ClassVar[Dict[str, str]] = {'long_LR': r'Long$\blacktriangleleft$', 'long_RL': r'Long$\blacktriangleright$', 'short_LR': r'Short$\blacktriangleleft$', 'short_RL': r'Short$\blacktriangleright$'}  # Long◀ / Long▶ / Short◀ / Short▶ via mathtext (many fonts lack U+25C0/U+25B6; matches Figure 5 legend)
    SPATIAL_SUBSEQUENCE_COLUMNS: ClassVar[List[str]] = ['epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'joint_subsequence_idx', 'decoder_name', 'direction', 'start_t', 'end_t', 'start_bin', 'end_bin', 'n_member_bins', 'n_intrusion_bins', 'total_distance_traveled', 'track_coverage_score', 'n_decoders_in_joint']
    ## Shared defaults for `extract_spatial_subsequences` kwargs (also used by the interactive epoch-browser controls so they cannot drift):
    DEFAULT_SUBSEQUENCE_PARAMS: ClassVar[Dict[str, Any]] = dict(w_sharpness=0.4, w_locality=0.6, position_like_score_cutoff=0.55, sigma_tolerated_track_length_percent=0.20, noise_threshold_percent=0.02,
        same_thresh_cm=10.7, max_jump_distance_cm=60.0, max_ignore_bins=2, max_stationary_bins=4, min_moving_bins=3, max_bridge_bins=2)
    ## Per-bin reason codes recorded in `debug['reason_by_decoder']` (first failure wins):
    BIN_REASON_DESCRIPTIONS: ClassVar[Dict[str, str]] = {'pli': 'PLI score below gate (or empty column)', 'stat': 'stationary: stays within same_thresh_cm for more than max_stationary_bins bins', 'short': 'run shorter than min_moving_bins', 'trv': 'run travel <= same_thresh_cm (v1: path length; v2: span)', 'intr': 'bridged hole/intrusion inside kept run', 'kept': 'member of a kept run',
        'spk': 'too few spikes / active cells in bin (v2, optional gate)', 'mass': 'decoder share of the pseudo2D posterior below min_mass_share (v2, optional gate)', 'blip': 'short off-path excursion outside any kept run (v2)', 'dur': 'run shorter than min_duration_s (v2, optional gate)', 'disp': 'run net displacement < min_displacement_cm (v2, optional gate)', 'fit': 'run |linear-fit R| < min_abs_linear_fit_r (v2, optional gate)'}
    ## `algorithm='v2'` output adds these columns after the v1 ones:
    SPATIAL_SUBSEQUENCE_COLUMNS_V2: ClassVar[List[str]] = SPATIAL_SUBSEQUENCE_COLUMNS + ['displacement_cm', 'span_cm', 'duration_s', 'speed_cm_per_s', 'linear_fit_r', 'max_step_cm', 'mean_pli_score', 'mean_mass_share', 'mean_active_cells', 'n_decoders_in_joint_nonredundant', 'redundant_with', 'algorithm']
    ## `algorithm='v2'` defaults. v2 uses the same eleven parameters as v1 (with the same meanings); every v2-only key below is optional and OFF (None) by default:
    ##   max_stationary_duration_s: None -> max_stationary_bins * bin width (so it equals v1's bin count at any bin size)
    ##   min_spikes_per_bin / min_active_cells_per_bin / min_mass_share: optional evidence gates (spike counts / pseudo2D mass are still REPORTED per run)
    ##   max_speed_cm_per_s: optional speed limit added to the max_jump_distance_cm break
    ##   min_displacement_cm / min_duration_s / min_abs_linear_fit_r: optional extra run gates (the values are still REPORTED per run)
    ##   min_joint_overlap_frac: optional; joint members must also overlap by this fraction of the shorter run (default: overlap or gap <= max_bridge_bins, as in v1)
    DEFAULT_SUBSEQUENCE_PARAMS_V2: ClassVar[Dict[str, Any]] = dict(DEFAULT_SUBSEQUENCE_PARAMS,
        max_stationary_duration_s=None,
        min_spikes_per_bin=None, min_active_cells_per_bin=None, min_mass_share=None,
        max_speed_cm_per_s=None,
        min_displacement_cm=None, min_duration_s=None, min_abs_linear_fit_r=None,
        min_joint_overlap_frac=None)
    ## Per-(epoch, decoder) v2 scalars scored on every shuffle by `compute_shuffle_v2_score_arrays` (z-scored as `{name}_z_{decoder}` / `best_overall_{name}_z`).
    ## `SHUFFLE_V2_PRIMARY_METRIC_NAMES` (the main run) are the only v2 metrics used by the shuffle significance test; the sums and the six older `ss2_*` are still computed and z-scored.
    SHUFFLE_V2_PRIMARY_METRIC_NAMES: ClassVar[List[str]] = ['ss2_mseq_len', 'ss2_mseq_tcov', 'ss2_mseq_dtrav']
    SHUFFLE_V2_METRIC_NAMES: ClassVar[List[str]] = list(SHUFFLE_V2_PRIMARY_METRIC_NAMES) + ['ss2_sum_seq_len', 'ss2_sum_seq_tcov', 'ss2_sum_seq_dtrav', 'ss2_n_runs', 'ss2_member_frac', 'ss2_max_span_cm', 'ss2_max_abs_displacement_cm', 'ss2_max_coverage', 'ss2_max_abs_linear_fit_r']


    @classmethod
    def _empty_spatial_df(cls, algorithm: str = 'v1') -> pd.DataFrame:
        return pd.DataFrame(columns=(cls.SPATIAL_SUBSEQUENCE_COLUMNS_V2 if str(algorithm) == 'v2' else cls.SPATIAL_SUBSEQUENCE_COLUMNS))


    @classmethod
    def _posterior_matrix(cls, dec_res, epoch_idx: int) -> NDArray:
        """``(n_pos, n_t)`` posterior for one epoch of a 1D ``DecodedFilterEpochsResult``."""
        if hasattr(dec_res, 'marginal_x_list') and (dec_res.marginal_x_list is not None) and (epoch_idx < len(dec_res.marginal_x_list)):
            marg_x = dec_res.marginal_x_list[epoch_idx]
            arr = np.asarray(marg_x.p_x_given_n if hasattr(marg_x, 'p_x_given_n') else marg_x['p_x_given_n'], dtype=float)
        else:
            p_list = getattr(dec_res, 'p_x_given_n_list', None)
            if (p_list is None) or (epoch_idx >= len(p_list)):
                return np.zeros((1, 0), dtype=float)
            arr = np.asarray(p_list[epoch_idx], dtype=float)
        if arr.ndim == 3:
            arr = np.squeeze(arr)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            return np.zeros((1, 0), dtype=float)
        return arr


    @classmethod
    def _time_edges_for_epoch(cls, dec_res, epoch_idx: int, n_t: int, t0: float, t1: float) -> NDArray:
        """Bin edges of length ``n_t + 1``. Falls back to a uniform span of the parent epoch."""
        edges = None
        raw_edges = getattr(dec_res, 'time_bin_edges', None)
        if (raw_edges is not None) and (epoch_idx < len(raw_edges)) and (raw_edges[epoch_idx] is not None):
            edges = np.asarray(raw_edges[epoch_idx], dtype=float).reshape(-1)
        if (edges is None) or (len(edges) != (int(n_t) + 1)) or (not np.all(np.isfinite(edges))):
            t_start = float(t0) if np.isfinite(t0) else 0.0
            t_stop = float(t1) if (np.isfinite(t1) and (t1 > t_start)) else (t_start + float(max(n_t, 1)))
            edges = np.linspace(t_start, t_stop, int(n_t) + 1)
        return edges


    @classmethod
    def _mask_long_stationary_runs(cls, map_cm: NDArray, same_thresh_cm: float, max_stationary_bins: int) -> Tuple[NDArray, NDArray]:
        """NaN out runs that stay within ``same_thresh_cm`` of their anchor for more than ``max_stationary_bins`` bins."""
        gated = np.asarray(map_cm, dtype=float).copy()
        is_stationary = np.zeros((len(gated),), dtype=bool)
        max_keep = int(max_stationary_bins)
        i = 0
        n = int(len(gated))
        while i < n:
            if not np.isfinite(gated[i]):
                i += 1
                continue
            anchor = float(gated[i])
            j = i + 1
            while (j < n) and np.isfinite(gated[j]) and (abs(float(gated[j]) - anchor) <= float(same_thresh_cm)):
                j += 1
            run_len = int(j - i)
            if run_len > max_keep:
                gated[i:j] = np.nan
                is_stationary[i:j] = True
            i = j
        ## END while i < n...

        return gated, is_stationary


    @classmethod
    def _finite_segments(cls, gated_map: NDArray, max_bridge_bins: int) -> List[Tuple[int, int]]:
        """Inclusive-exclusive ``[start, end)`` spans. Holes of length ``<= max_bridge_bins`` stay inside the span."""
        finite = np.isfinite(np.asarray(gated_map, dtype=float))
        n = int(len(finite))
        bridge = int(max_bridge_bins)
        segments: List[Tuple[int, int]] = []
        i = 0
        while i < n:
            if not bool(finite[i]):
                i += 1
                continue
            start = int(i)
            j = int(i)
            while j < n:
                if bool(finite[j]):
                    j += 1
                    continue
                k = int(j)
                while (k < n) and (not bool(finite[k])):
                    k += 1
                nan_len = int(k - j)
                if (nan_len <= bridge) and (k < n) and bool(finite[k]):
                    j = int(k)
                    continue
                break
            if j > start:
                segments.append((start, int(j)))
            i = int(j) if (j > i) else (i + 1)
        ## END while i < n...

        return segments


    @classmethod
    def _direction_of_positions(cls, positions: NDArray) -> int:
        finite_pos = np.asarray(positions, dtype=float)
        finite_pos = finite_pos[np.isfinite(finite_pos)]
        if len(finite_pos) < 2:
            return 1
        signed = float(np.nansum(np.diff(finite_pos)))
        if signed < 0.0:
            return -1
        return 1


    @classmethod
    def _runs_for_decoder(cls, decoder_name: str, gated_map: NDArray, x_edges: NDArray, time_centers: NDArray, time_edges: NDArray, same_thresh_cm: float, max_ignore_bins: int, max_jump_distance_cm: float, min_moving_bins: int, max_bridge_bins: int, decoder_track_length: Optional[float], reason_out: Optional[NDArray] = None, jump_splits_out: Optional[List[Tuple[int, float]]] = None) -> Tuple[List[Dict[str, Any]], NDArray]:
        """Partition one gated MAP into moving runs. Second return is a per-bin intrusion mask (True on holes and bridged intrusions inside kept runs).

        Optional ``reason_out`` (length ``n_t`` object array, pre-filled with ``'pli'``/``'stat'``) is updated in place with ``'short'``/``'trv'``/``'intr'``/``'kept'`` (see ``BIN_REASON_DESCRIPTIONS``).
        Optional ``jump_splits_out`` is extended with ``(abs_bin, delta_cm)`` for adjacent finite MAP steps exceeding ``max_jump_distance_cm``.
        """
        n_t = int(len(gated_map))
        intrusion = np.zeros((n_t,), dtype=bool)
        runs: List[Dict[str, Any]] = []
        x_edges_arr = np.asarray(x_edges, dtype=float).reshape(-1)

        def _subfn_set_reason(abs_start: int, abs_stop_inclusive: int, code: str, only_finite: bool = True):
            if reason_out is None:
                return
            for abs_i in range(int(abs_start), int(abs_stop_inclusive) + 1):
                if (not only_finite) or np.isfinite(gated_map[abs_i]):
                    reason_out[abs_i] = code
            ## END for abs_i in range(int(abs_start), int(abs_stop_inclusive) + 1)...

        for seg_start, seg_end in cls._finite_segments(gated_map, max_bridge_bins=max_bridge_bins):
            seg_pos = np.asarray(gated_map[seg_start:seg_end], dtype=float).copy()
            ## Finite bins in this segment default to 'short' until a kept/trv run claims them:
            _subfn_set_reason(seg_start, seg_end - 1, 'short')
            if jump_splits_out is not None:
                seg_finite_idx = np.flatnonzero(np.isfinite(seg_pos))
                if len(seg_finite_idx) > 1:
                    seg_finite_diff = np.diff(seg_pos[seg_finite_idx])
                    for k_i in np.flatnonzero(np.abs(seg_finite_diff) > float(max_jump_distance_cm)):
                        jump_splits_out.append((int(seg_start + seg_finite_idx[k_i + 1]), float(seg_finite_diff[k_i])))
                    ## END for k_i in np.flatnonzero(...)...
            if int(np.sum(np.isfinite(seg_pos))) < int(min_moving_bins):
                continue
            try:
                ## v1 is the frozen reference: it keeps the pre-2026-12-10 partition rules so existing `(spatial_subsequences_df)` CSVs stay reproducible (v2 has its own pass).
                partition = SubsequencesPartitioningResult.init_from_positions_list(seg_pos, pos_bin_edges=x_edges_arr, max_ignore_bins=int(max_ignore_bins), same_thresh=float(same_thresh_cm), max_jump_distance_cm=float(max_jump_distance_cm), flat_time_window_centers=np.asarray(time_centers[seg_start:seg_end], dtype=float).copy(), flat_time_window_edges=np.asarray(time_edges[seg_start:seg_end + 1], dtype=float).copy(), decoder_track_length=decoder_track_length, debug_print=False, enable_debug_step_logging=False, use_legacy_partition=True)
            except Exception:
                continue
            sub_df = partition.subsequences_df
            if (sub_df is None) or (len(sub_df) < 1):
                continue
            is_intr_seg = np.zeros((seg_end - seg_start,), dtype=bool)
            if (partition.position_bins_info_df is not None) and ('is_intrusion' in partition.position_bins_info_df.columns):
                is_intr_vals = partition.position_bins_info_df['is_intrusion'].to_numpy(dtype=bool)
                n_copy = int(min(len(is_intr_vals), len(is_intr_seg)))
                if n_copy > 0:
                    is_intr_seg[:n_copy] = is_intr_vals[:n_copy]
            for _, sub_row in sub_df.iterrows():
                if ('len_excluding_both' not in sub_row.index) or (not np.isfinite(sub_row['len_excluding_both'])):
                    continue
                local_first = int(sub_row['flat_idx_first']) if ('flat_idx_first' in sub_row.index and pd.notna(sub_row['flat_idx_first'])) else 0
                local_last = int(sub_row['flat_idx_last']) if ('flat_idx_last' in sub_row.index and pd.notna(sub_row['flat_idx_last'])) else (len(seg_pos) - 1)
                local_first = int(np.clip(local_first, 0, len(seg_pos) - 1))
                local_last = int(np.clip(local_last, local_first, len(seg_pos) - 1))
                if int(sub_row['len_excluding_both']) < int(min_moving_bins):
                    _subfn_set_reason(seg_start + local_first, seg_start + local_last, 'short')
                    continue
                travel = float(sub_row['total_distance_traveled']) if ('total_distance_traveled' in sub_row.index and pd.notna(sub_row['total_distance_traveled'])) else 0.0
                if travel <= float(same_thresh_cm):
                    _subfn_set_reason(seg_start + local_first, seg_start + local_last, 'trv')
                    continue
                local_finite = np.flatnonzero(np.isfinite(seg_pos[local_first:local_last + 1]))
                if len(local_finite) < int(min_moving_bins):
                    _subfn_set_reason(seg_start + local_first, seg_start + local_last, 'short')
                    continue
                trim_first = int(local_first + int(local_finite[0]))
                trim_last = int(local_first + int(local_finite[-1]))
                abs_first = int(seg_start + trim_first)
                abs_last = int(seg_start + trim_last)
                hole = ~np.isfinite(seg_pos[trim_first:trim_last + 1])
                part_intr = is_intr_seg[trim_first:trim_last + 1]
                if len(part_intr) != len(hole):
                    part_intr = np.zeros((len(hole),), dtype=bool)
                intr_mask = hole | part_intr
                intrusion[abs_first:abs_last + 1] = intr_mask
                if reason_out is not None:
                    reason_out[abs_first:abs_last + 1] = np.where(intr_mask, 'intr', 'kept')
                coverage = float(sub_row['track_coverage_score']) if ('track_coverage_score' in sub_row.index and pd.notna(sub_row['track_coverage_score'])) else 0.0
                runs.append({
                    'decoder_name': str(decoder_name),
                    'start_bin': abs_first,
                    'end_bin': abs_last,
                    'direction': int(cls._direction_of_positions(seg_pos[trim_first:trim_last + 1])),
                    'n_member_bins': int(np.sum(~hole)),
                    'n_intrusion_bins': int(np.sum(intr_mask)),
                    'total_distance_traveled': float(travel),
                    'track_coverage_score': float(coverage),
                })
            ## END for _, sub_row in sub_df.iterrows()...

        ## END for seg_start, seg_end in cls._finite_segments(gated_map, max_bridge_bins=max_bridge_bins)...

        return runs, intrusion


    @classmethod
    def _joint_merge_runs(cls, runs: List[Dict[str, Any]], max_bridge_bins: int) -> List[List[Dict[str, Any]]]:
        """Greedy chronological merge. A second run on a decoder already in the open group starts a new group."""
        if len(runs) < 1:
            return []
        ordered = sorted(runs, key=lambda r: (int(r['start_bin']), str(r['decoder_name'])))
        groups: List[List[Dict[str, Any]]] = [[ordered[0]]]
        group_end = int(ordered[0]['end_bin'])
        for run in ordered[1:]:
            open_group = groups[-1]
            same_decoder = any(str(member['decoder_name']) == str(run['decoder_name']) for member in open_group)
            gap = int(run['start_bin']) - int(group_end + 1)
            if same_decoder or (gap > int(max_bridge_bins)):
                groups.append([run])
                group_end = int(run['end_bin'])
            else:
                open_group.append(run)
                group_end = int(max(group_end, int(run['end_bin'])))
        ## END for run in ordered[1:]...

        return groups


    # ==================================================================================================================================================================================================================================================================================== #
    # v2 (`algorithm='v2'`) per-decoder steps — see docs/2026-12-10-spatial-subsequence-extraction-evaluation.md (option A). Does not use `SubsequencesPartitioningResult`.                                                                                                              #
    # ==================================================================================================================================================================================================================================================================================== #

    @classmethod
    def _v2_evidence_gate(cls, n_t: int, spike_counts: Optional[NDArray], mass_share: Optional[NDArray], min_spikes_per_bin: Optional[float] = None, min_active_cells_per_bin: Optional[float] = None, min_mass_share: Optional[float] = None) -> Tuple[NDArray, NDArray, Dict[str, NDArray]]:
        """Per-bin ``(passes_spike_gate, passes_mass_gate, evidence)``. ``evidence`` (total spikes, active cells, mass share) is always filled when the inputs exist.

        ``spike_counts`` is ``(n_neurons, n_t)``; ``mass_share`` is ``(n_t,)``. A gate whose threshold is None is off. A missing or mis-shaped input (clusterless decoders, no pseudo2D) passes its gate, as does a NaN bin.
        """
        total_spikes = np.full((int(n_t),), np.nan, dtype=float)
        active_cells = np.full((int(n_t),), np.nan, dtype=float)
        share = np.full((int(n_t),), np.nan, dtype=float)
        if spike_counts is not None:
            try:
                counts = np.asarray(spike_counts, dtype=float)
            except (TypeError, ValueError):
                counts = None
            if (counts is not None) and (counts.ndim == 2) and (int(counts.shape[1]) == int(n_t)):
                total_spikes = np.nansum(counts, axis=0)
                active_cells = np.sum(counts > 0, axis=0).astype(float)
        if mass_share is not None:
            share_arr = np.asarray(mass_share, dtype=float).reshape(-1)
            if int(len(share_arr)) == int(n_t):
                share = share_arr
        fails_spk = np.zeros((int(n_t),), dtype=bool)
        if min_spikes_per_bin is not None:
            fails_spk |= np.isfinite(total_spikes) & (total_spikes < float(min_spikes_per_bin))
        if min_active_cells_per_bin is not None:
            fails_spk |= np.isfinite(active_cells) & (active_cells < float(min_active_cells_per_bin))
        fails_mass = (np.isfinite(share) & (share < float(min_mass_share))) if (min_mass_share is not None) else np.zeros((int(n_t),), dtype=bool)
        return (~fails_spk), (~fails_mass), {'total_spikes': total_spikes, 'active_cells': active_cells, 'mass_share': share}


    @classmethod
    def _v2_find_intrusions(cls, x_vals: NDArray, t_vals: NDArray, same_thresh_cm: float, max_ignore_bins: int, n_flank_bins: int = 3) -> NDArray:
        """Bool mask over the finite bins of one bridged segment: short off-path excursions ("blips"). See ``detect_off_path_intrusions`` (shared with the raw partition)."""
        return detect_off_path_intrusions(x_vals, t_vals, same_thresh_cm=float(same_thresh_cm), max_ignore_bins=int(max_ignore_bins), n_flank_bins=int(n_flank_bins))


    @classmethod
    def _v2_split_on_jumps(cls, idx: NDArray, x_vals: NDArray, t_vals: NDArray, max_jump_distance_cm: float, max_speed_cm_per_s: Optional[float] = None, jump_splits_out: Optional[List[Tuple[int, float]]] = None) -> List[NDArray]:
        """Split absolute bin indices ``idx`` wherever the step to the next finite bin exceeds ``max_jump_distance_cm``, or (when ``max_speed_cm_per_s`` is set) implies a higher speed (``t_vals`` in seconds, so bridged holes use their real ``dt``)."""
        idx = np.asarray(idx, dtype=int)
        n = int(len(idx))
        if n < 2:
            return [idx] if (n > 0) else []
        dx = np.diff(np.asarray(x_vals, dtype=float))
        is_break = (np.abs(dx) > float(max_jump_distance_cm))
        if max_speed_cm_per_s is not None:
            dt = np.diff(np.asarray(t_vals, dtype=float))
            with np.errstate(divide='ignore', invalid='ignore'):
                speed = np.where(dt > 0.0, np.abs(dx) / np.where(dt > 0.0, dt, 1.0), np.inf)
            is_break |= (speed > float(max_speed_cm_per_s))
        break_k = np.flatnonzero(is_break)
        if jump_splits_out is not None:
            for k in break_k:
                jump_splits_out.append((int(idx[k + 1]), float(dx[k])))
            ## END for k in break_k...
        return [piece for piece in np.split(idx, break_k + 1) if len(piece) > 0]


    @classmethod
    def _v2_split_monotone(cls, x_vals: NDArray, same_thresh_cm: float) -> List[Tuple[NDArray, int]]:
        """Hysteresis direction split (``hysteresis_monotone_legs``). Returns ``(local_indices, direction)`` pieces tiling ``x_vals`` in order.

        Bins before a leg's opposite extremum (never moved more than ``same_thresh_cm``) come out as a direction-0 piece, as does a final remainder that never moved.
        """
        pieces: List[Tuple[NDArray, int]] = []
        for (start, run_start, stop, direction) in hysteresis_monotone_legs(x_vals, same_thresh_cm=float(same_thresh_cm)):
            if run_start > start:
                pieces.append((np.arange(start, min(run_start, stop)), 0))
            if (direction != 0) and (stop > run_start):
                pieces.append((np.arange(run_start, stop), int(direction)))
        ## END for (start, run_start, stop, direction) in hysteresis_monotone_legs(...)...

        return pieces


    @classmethod
    def _v2_stationary_mask(cls, x_vals: NDArray, bin_start_t: NDArray, bin_stop_t: NDArray, same_thresh_cm: float, max_stationary_duration_s: float) -> NDArray:
        """Bool mask of maximal stretches whose position range stays ``<= same_thresh_cm`` for longer than ``max_stationary_duration_s``.

        Duration runs from the first bin's start edge to the last bin's stop edge, so bridged holes inside a stretch count toward it (fixes v1's F4).
        With the default ``max_stationary_duration_s = max_stationary_bins * bin width`` this is v1's ``> max_stationary_bins`` rule at any bin size.
        """
        x_vals = np.asarray(x_vals, dtype=float)
        n = int(len(x_vals))
        mask = np.zeros((n,), dtype=bool)
        thresh = float(same_thresh_cm)
        max_dur = float(max_stationary_duration_s)
        tol = 1e-9 + (1e-6 * abs(max_dur))
        i = 0
        while i < n:
            lo = hi = float(x_vals[i])
            j = int(i)
            while (j + 1) < n:
                lo_next = min(lo, float(x_vals[j + 1]))
                hi_next = max(hi, float(x_vals[j + 1]))
                if (hi_next - lo_next) > thresh:
                    break
                lo, hi, j = lo_next, hi_next, int(j + 1)
            ## END while (j + 1) < n...

            if (float(bin_stop_t[j]) - float(bin_start_t[i])) > (max_dur + tol):
                mask[i:j + 1] = True
                i = int(j + 1)
            else:
                i += 1
        ## END while i < n...

        return mask


    @classmethod
    def _v2_resolve_max_stationary_duration_s(cls, params: Dict[str, Any], time_edges: NDArray) -> float:
        """``params['max_stationary_duration_s']`` when set, else ``max_stationary_bins`` times the median bin width (bin-index edges give a width of 1)."""
        explicit = params.get('max_stationary_duration_s', None)
        if explicit is not None:
            return float(explicit)
        widths = np.diff(np.asarray(time_edges, dtype=float).reshape(-1))
        widths = widths[np.isfinite(widths) & (widths > 0.0)]
        bin_width = float(np.median(widths)) if (len(widths) > 0) else 1.0
        return float(params['max_stationary_bins']) * bin_width


    @classmethod
    def _v2_runs_for_decoder(cls, decoder_name: str, gated_map: NDArray, x_edges: NDArray, time_edges: NDArray, time_centers: NDArray, parent_epoch_stop: float, params: Dict[str, Any], decoder_track_length: Optional[float], evidence: Dict[str, NDArray],
        reason_out: Optional[NDArray] = None, jump_splits_out: Optional[List[Tuple[int, float]]] = None, pli_score: Optional[NDArray] = None) -> Tuple[List[Dict[str, Any]], NDArray, NDArray, NDArray]:
        """v2 per-decoder pass on an evidence-gated MAP (NaN where gated out). Steps, in order:
            1. Bridge NaN holes of ``<= max_bridge_bins`` bins (``_finite_segments``, as v1).
            2. Off-path blips of ``<= max_ignore_bins`` bins (``detect_off_path_intrusions``) are removed from the path -> ``'blip'``.
            3. Break between consecutive remaining bins where ``|dx| > max_jump_distance_cm`` (optionally also above ``max_speed_cm_per_s``).
            4. Remove stationary stretches: range ``<= same_thresh_cm`` for more than ``max_stationary_bins`` bins (holes count) -> ``'stat'``; splits the piece.
            5. Split into monotone legs by hysteresis on the running extremum (``hysteresis_monotone_legs``).
            6. Keep a leg with ``>= min_moving_bins`` bins (``'short'``) whose span exceeds ``same_thresh_cm`` (``'trv'``), then the optional gates (``'dur'``/``'disp'``/``'fit'``).
        Returns ``(runs, intrusion, stationary, blip)`` with bool masks of length ``n_t``: ``intrusion`` is True on holes and blips inside kept runs (as v1),
        ``stationary`` on removed dwell bins, ``blip`` on blips outside any kept run. ``reason_out`` gets the codes above plus ``'intr'``/``'kept'``.
        """
        gated_map = np.asarray(gated_map, dtype=float)
        n_t = int(len(gated_map))
        intrusion = np.zeros((n_t,), dtype=bool)
        stationary = np.zeros((n_t,), dtype=bool)
        blip = np.zeros((n_t,), dtype=bool)
        runs: List[Dict[str, Any]] = []
        thresh = float(params['same_thresh_cm'])
        min_bins = int(params['min_moving_bins'])
        x_edges_arr = np.asarray(x_edges, dtype=float).reshape(-1)
        if (decoder_track_length is not None) and np.isfinite(float(decoder_track_length)) and (float(decoder_track_length) > 0.0):
            track_len = float(decoder_track_length)
        else:
            track_len = float(x_edges_arr[-1] - x_edges_arr[0]) if (len(x_edges_arr) >= 2) else np.nan
        stop_clip = float(parent_epoch_stop) if np.isfinite(parent_epoch_stop) else np.inf
        max_stat_dur = cls._v2_resolve_max_stationary_duration_s(params, time_edges)
        min_duration_s = params.get('min_duration_s', None)
        min_displacement_cm = params.get('min_displacement_cm', None)
        min_abs_linear_fit_r = params.get('min_abs_linear_fit_r', None)
        score_arr = np.asarray(pli_score, dtype=float).reshape(-1) if (pli_score is not None) else np.full((n_t,), np.nan, dtype=float)

        def _subfn_set_reason(abs_bins: NDArray, code: str):
            if (reason_out is not None) and (len(abs_bins) > 0):
                reason_out[np.asarray(abs_bins, dtype=int)] = code

        def _subfn_nanmean(vals: NDArray) -> float:
            vals = np.asarray(vals, dtype=float)
            return float(np.nanmean(vals)) if np.any(np.isfinite(vals)) else np.nan

        def _subfn_evaluate_run(run_idx: NDArray, direction: int):
            x = gated_map[run_idx]
            t = time_centers[run_idx]
            start_bin, end_bin = int(run_idx[0]), int(run_idx[-1])
            start_t = float(time_edges[start_bin])
            end_t = float(min(float(time_edges[end_bin + 1]), stop_clip))
            if end_t <= start_t:
                end_t = float(time_edges[end_bin + 1]) ## parent stop before this bin's start (bad parent bounds): keep the bin edge
            duration = float(end_t - start_t)
            span = float(np.max(x) - np.min(x))
            displacement = float(abs(float(x[-1]) - float(x[0])))
            linear_fit_r = np.nan
            if (len(x) >= 3) and (float(np.std(x)) > 0.0) and (float(np.std(t)) > 0.0):
                linear_fit_r = float(np.corrcoef(t, x)[0, 1])
            if len(run_idx) < min_bins:
                code = 'short'
            elif span <= thresh:
                code = 'trv'
            elif (min_duration_s is not None) and (duration < (float(min_duration_s) - 1e-9)):
                code = 'dur'
            elif (min_displacement_cm is not None) and (displacement < float(min_displacement_cm)):
                code = 'disp'
            elif (min_abs_linear_fit_r is not None) and (not (np.isfinite(linear_fit_r) and (abs(linear_fit_r) >= float(min_abs_linear_fit_r)))):
                code = 'fit'
            else:
                code = 'kept'
            if code != 'kept':
                _subfn_set_reason(run_idx, code)
                return
            span_bins = np.arange(start_bin, end_bin + 1)
            non_member = span_bins[~np.isin(span_bins, run_idx)]
            intrusion[non_member] = True
            blip[non_member] = False
            _subfn_set_reason(non_member, 'intr')
            _subfn_set_reason(run_idx, 'kept')
            if direction == 0:
                direction = 1 if (float(x[-1]) >= float(x[0])) else -1
            runs.append({
                'decoder_name': str(decoder_name),
                'start_bin': start_bin,
                'end_bin': end_bin,
                'start_t': start_t,
                'end_t': end_t,
                'direction': int(direction),
                'n_member_bins': int(len(run_idx)),
                'n_intrusion_bins': int(len(non_member)),
                'total_distance_traveled': float(np.sum(np.abs(np.diff(x)))),
                'track_coverage_score': (span / track_len) if (np.isfinite(track_len) and (track_len > 0.0)) else np.nan,
                'displacement_cm': displacement,
                'span_cm': span,
                'duration_s': duration,
                'speed_cm_per_s': (displacement / duration) if (duration > 0.0) else np.nan,
                'linear_fit_r': linear_fit_r,
                'max_step_cm': float(np.max(np.abs(np.diff(x)))) if (len(x) >= 2) else np.nan,
                'mean_pli_score': _subfn_nanmean(score_arr[run_idx]),
                'mean_mass_share': _subfn_nanmean(evidence['mass_share'][run_idx]),
                'mean_active_cells': _subfn_nanmean(evidence['active_cells'][run_idx]),
                'redundant_with': '',
                '_member_bins': np.asarray(run_idx, dtype=int),
                '_member_x': np.asarray(x, dtype=float),
            })

        for seg_start, seg_end in cls._finite_segments(gated_map, max_bridge_bins=int(params['max_bridge_bins'])):
            seg_idx = int(seg_start) + np.flatnonzero(np.isfinite(gated_map[seg_start:seg_end]))
            if len(seg_idx) < 1:
                continue
            ## Finite bins default to 'short' until a step or gate claims them:
            _subfn_set_reason(seg_idx, 'short')
            is_blip = cls._v2_find_intrusions(gated_map[seg_idx], time_centers[seg_idx], same_thresh_cm=thresh, max_ignore_bins=int(params['max_ignore_bins']))
            blip[seg_idx[is_blip]] = True
            _subfn_set_reason(seg_idx[is_blip], 'blip')
            clean_idx = seg_idx[~is_blip]
            for jump_piece in cls._v2_split_on_jumps(clean_idx, gated_map[clean_idx], time_centers[clean_idx], max_jump_distance_cm=float(params['max_jump_distance_cm']), max_speed_cm_per_s=params.get('max_speed_cm_per_s', None), jump_splits_out=jump_splits_out):
                is_stat = cls._v2_stationary_mask(gated_map[jump_piece], time_edges[jump_piece], time_edges[jump_piece + 1], same_thresh_cm=thresh, max_stationary_duration_s=max_stat_dur)
                stationary[jump_piece[is_stat]] = True
                _subfn_set_reason(jump_piece[is_stat], 'stat')
                keep_local = np.flatnonzero(~is_stat)
                if len(keep_local) < 1:
                    continue
                for sub_local in np.split(keep_local, np.flatnonzero(np.diff(keep_local) > 1) + 1):
                    sub_idx = jump_piece[sub_local]
                    for mono_local, direction in cls._v2_split_monotone(gated_map[sub_idx], same_thresh_cm=thresh):
                        if len(mono_local) > 0:
                            _subfn_evaluate_run(sub_idx[mono_local], int(direction))
                    ## END for mono_local, direction in cls._v2_split_monotone(...)...
                ## END for sub_local in np.split(...)...
            ## END for jump_piece in cls._v2_split_on_jumps(...)...
        ## END for seg_start, seg_end in cls._finite_segments(...)...

        return runs, intrusion, stationary, blip


    @classmethod
    def _v2_joint_group_runs(cls, runs: List[Dict[str, Any]], max_bridge_bins: int, same_thresh_cm: float, min_moving_bins: int, min_joint_overlap_frac: Optional[float] = None) -> List[Tuple[List[Dict[str, Any]], int]]:
        """Group runs of different decoders that are concurrent with EVERY other member (cliques, so no single-linkage chaining; fixes v1's F14-F16).

        Two runs are concurrent when their bin intervals overlap or are separated by ``<= max_bridge_bins`` bins (v1's joining rule), and, when
        ``min_joint_overlap_frac`` is set, also overlap by at least that fraction of the shorter run. A group holds at most one run per decoder,
        so no decoder ever contributes two directions to one joint. Greedy and deterministic: seeds and candidates go by decreasing run length
        (ties: earlier start, then decoder name). Every run lands in exactly one group.

        Redundancy (same content decoded twice, e.g. by LR and RL decoders that share cells): a member is redundant when its MAP is on average within
        ``same_thresh_cm`` of an already-counted member's MAP over ``>= min_moving_bins`` shared member bins. Sets ``run['redundant_with']``.
        Returns ``(members sorted by start_bin, n_nonredundant)`` per group, in chronological order.
        """
        if len(runs) < 1:
            return []
        bridge = int(max_bridge_bins)
        min_shared = int(max(1, min_moving_bins))

        def _subfn_n_bins(r: Dict[str, Any]) -> int:
            return int(r['end_bin']) - int(r['start_bin']) + 1

        def _subfn_concurrent(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
            gap = max(int(a['start_bin']), int(b['start_bin'])) - min(int(a['end_bin']), int(b['end_bin'])) - 1
            if gap > bridge:
                return False
            if min_joint_overlap_frac is not None:
                overlap = min(int(a['end_bin']), int(b['end_bin'])) - max(int(a['start_bin']), int(b['start_bin'])) + 1
                return overlap >= ((float(min_joint_overlap_frac) * min(_subfn_n_bins(a), _subfn_n_bins(b))) - 1e-9)
            return True

        def _subfn_mean_map_distance(a: Dict[str, Any], b: Dict[str, Any]) -> float:
            shared, a_i, b_i = np.intersect1d(a['_member_bins'], b['_member_bins'], return_indices=True)
            if len(shared) < min_shared:
                return np.inf
            return float(np.mean(np.abs(np.asarray(a['_member_x'], dtype=float)[a_i] - np.asarray(b['_member_x'], dtype=float)[b_i])))

        ordered = sorted(range(len(runs)), key=lambda i: (-_subfn_n_bins(runs[i]), int(runs[i]['start_bin']), str(runs[i]['decoder_name'])))
        assigned = np.zeros((len(runs),), dtype=bool)
        groups: List[Tuple[List[Dict[str, Any]], int]] = []
        for seed_i in ordered:
            if assigned[seed_i]:
                continue
            members = [int(seed_i)]
            assigned[seed_i] = True
            for cand_i in ordered:
                if assigned[cand_i]:
                    continue
                cand = runs[cand_i]
                if any(str(runs[m]['decoder_name']) == str(cand['decoder_name']) for m in members):
                    continue
                if all(_subfn_concurrent(runs[m], cand) for m in members):
                    members.append(int(cand_i))
                    assigned[cand_i] = True
            ## END for cand_i in ordered...

            counted: List[int] = []
            for m in members: ## longest first, so the longer run is the one counted
                dists = [(c, _subfn_mean_map_distance(runs[m], runs[c])) for c in counted]
                close = [c for c, d in dists if d <= float(same_thresh_cm)]
                if len(close) > 0:
                    runs[m]['redundant_with'] = str(runs[close[0]]['decoder_name'])
                else:
                    counted.append(int(m))
            ## END for m in members...

            member_runs = sorted([runs[m] for m in members], key=lambda r: (int(r['start_bin']), str(r['decoder_name'])))
            groups.append((member_runs, int(len(counted))))
        ## END for seed_i in ordered...

        groups.sort(key=lambda g: (min(int(r['start_bin']) for r in g[0]), min(float(r['start_t']) for r in g[0])))
        return groups


    @classmethod
    def _extract_spatial_subsequences_v2(cls, posterior_by_decoder: Dict[str, NDArray], x_edges_by_decoder: Dict[str, NDArray], edges: NDArray, centers: NDArray, parent_epoch_start: float, parent_epoch_stop: float, epoch_idx: int,
        position_like_score_cutoff: float, pli_score_stack_fn: Callable, params: Dict[str, Any], decoder_track_length_by_decoder: Optional[Dict[str, float]] = None,
        spike_count_by_decoder: Optional[Dict[str, NDArray]] = None, mass_share_by_decoder: Optional[Dict[str, NDArray]] = None, return_debug: bool = False) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
        """``algorithm='v2'`` body of ``extract_spatial_subsequences`` (``params`` = resolved ``DEFAULT_SUBSEQUENCE_PARAMS_V2``). Output columns are ``SPATIAL_SUBSEQUENCE_COLUMNS_V2``; debug keys match v1 plus ``evidence_by_decoder``."""
        decoder_names = [str(name) for name in posterior_by_decoder.keys()]
        n_t = int(len(edges) - 1)
        score_by_decoder: Dict[str, NDArray] = {}
        raw_map_by_decoder: Dict[str, NDArray] = {}
        gated_by_decoder: Dict[str, NDArray] = {}
        stationary_by_decoder: Dict[str, NDArray] = {}
        intrusion_by_decoder: Dict[str, NDArray] = {}
        sharpness_by_decoder: Dict[str, NDArray] = {}
        locality_by_decoder: Dict[str, NDArray] = {}
        reason_by_decoder: Dict[str, NDArray] = {}
        jump_splits_by_decoder: Dict[str, List[Tuple[int, float]]] = {}
        evidence_by_decoder: Dict[str, Dict[str, NDArray]] = {}
        blip_by_decoder: Dict[str, NDArray] = {}
        runs: List[Dict[str, Any]] = []
        for decoder_name in decoder_names:
            posterior = np.asarray(posterior_by_decoder[decoder_name], dtype=float)
            x_edges = x_edges_by_decoder[decoder_name]
            scored = pli_score_stack_fn(posterior, x_edges, w_sharpness=float(params['w_sharpness']), w_locality=float(params['w_locality']), noise_threshold_percent=float(params['noise_threshold_percent']), sigma_tolerated_track_length_percent=params['sigma_tolerated_track_length_percent'])
            score = np.asarray(scored['score'], dtype=float).reshape(-1)
            raw_map = np.asarray(scored['map_cm'], dtype=float).reshape(-1)
            is_pl = np.isfinite(score) & np.isfinite(raw_map) & (score >= float(position_like_score_cutoff))
            spk = spike_count_by_decoder.get(decoder_name, None) if (spike_count_by_decoder is not None) else None
            mass = mass_share_by_decoder.get(decoder_name, None) if (mass_share_by_decoder is not None) else None
            passes_spk, passes_mass, evidence = cls._v2_evidence_gate(n_t, spk, mass, min_spikes_per_bin=params.get('min_spikes_per_bin', None), min_active_cells_per_bin=params.get('min_active_cells_per_bin', None), min_mass_share=params.get('min_mass_share', None))
            reason = np.full((n_t,), 'pli', dtype=object)
            reason[is_pl & (~passes_spk)] = 'spk'
            reason[is_pl & passes_spk & (~passes_mass)] = 'mass'
            gated = raw_map.copy()
            gated[~(is_pl & passes_spk & passes_mass)] = np.nan
            track_len = None
            if (decoder_track_length_by_decoder is not None) and (decoder_name in decoder_track_length_by_decoder):
                track_len = decoder_track_length_by_decoder[decoder_name]
            jump_splits: List[Tuple[int, float]] = []
            dec_runs, intrusion, stationary, blip = cls._v2_runs_for_decoder(decoder_name, gated, x_edges, edges, centers, parent_epoch_stop=float(parent_epoch_stop), params=params, decoder_track_length=track_len, evidence=evidence, reason_out=reason, jump_splits_out=jump_splits, pli_score=score)
            gated_debug = gated.copy()
            gated_debug[stationary | blip | intrusion] = np.nan
            score_by_decoder[decoder_name] = score
            raw_map_by_decoder[decoder_name] = raw_map
            gated_by_decoder[decoder_name] = gated_debug
            stationary_by_decoder[decoder_name] = stationary
            intrusion_by_decoder[decoder_name] = intrusion
            sharpness_by_decoder[decoder_name] = np.asarray(scored.get('sharpness', np.full((n_t,), np.nan)), dtype=float).reshape(-1)
            locality_by_decoder[decoder_name] = np.asarray(scored.get('locality', np.full((n_t,), np.nan)), dtype=float).reshape(-1)
            reason_by_decoder[decoder_name] = reason
            jump_splits_by_decoder[decoder_name] = jump_splits
            evidence_by_decoder[decoder_name] = evidence
            blip_by_decoder[decoder_name] = blip
            runs.extend(dec_runs)
        ## END for decoder_name in decoder_names...

        min_joint_overlap_frac = params.get('min_joint_overlap_frac', None)
        groups = cls._v2_joint_group_runs(runs, max_bridge_bins=int(params['max_bridge_bins']), same_thresh_cm=float(params['same_thresh_cm']), min_moving_bins=int(params['min_moving_bins']),
            min_joint_overlap_frac=(float(min_joint_overlap_frac) if (min_joint_overlap_frac is not None) else None))
        rows: List[Dict[str, Any]] = []
        for joint_idx, (group, n_nonredundant) in enumerate(groups):
            n_decoders = int(len({str(member['decoder_name']) for member in group}))
            for member in group:
                row = {
                    'epoch_idx': int(epoch_idx),
                    'parent_epoch_start': float(parent_epoch_start),
                    'parent_epoch_stop': float(parent_epoch_stop),
                    'joint_subsequence_idx': int(joint_idx),
                    'n_decoders_in_joint': n_decoders,
                    'n_decoders_in_joint_nonredundant': int(n_nonredundant),
                    'algorithm': 'v2',
                }
                row.update({k: v for k, v in member.items() if (not str(k).startswith('_'))})
                rows.append(row)
            ## END for member in group...

        ## END for joint_idx, (group, n_nonredundant) in enumerate(groups)...

        out_df = pd.DataFrame(rows, columns=cls.SPATIAL_SUBSEQUENCE_COLUMNS_V2) if len(rows) > 0 else cls._empty_spatial_df(algorithm='v2')
        debug = None
        if return_debug:
            debug = {
                'posterior_by_decoder': {k: np.asarray(posterior_by_decoder[k], dtype=float) for k in decoder_names},
                'x_edges_by_decoder': {k: np.asarray(x_edges_by_decoder[k], dtype=float) for k in decoder_names},
                'score_by_decoder': score_by_decoder,
                'raw_map_by_decoder': raw_map_by_decoder,
                'gated_map_by_decoder': gated_by_decoder,
                'stationary_by_decoder': stationary_by_decoder,
                'intrusion_by_decoder': intrusion_by_decoder,
                'sharpness_by_decoder': sharpness_by_decoder,
                'locality_by_decoder': locality_by_decoder,
                'reason_by_decoder': reason_by_decoder,
                'jump_splits_by_decoder': jump_splits_by_decoder,
                'evidence_by_decoder': evidence_by_decoder,
                'time_bin_edges': edges,
                'position_like_score_cutoff': float(position_like_score_cutoff),
                'decoder_names': decoder_names,
                'epoch_idx': int(epoch_idx),
                'algorithm': 'v2',
                'blip_by_decoder': blip_by_decoder,
                'runs': [{k: v for k, v in r.items()} for r in runs],
                'params': dict(params, position_like_score_cutoff=float(position_like_score_cutoff), resolved_max_stationary_duration_s=cls._v2_resolve_max_stationary_duration_s(params, edges)),
            }
        return out_df, debug


    @classmethod
    @function_attributes(short_name=None, tags=['spatial', 'subsequence', '1D', 'position-like', 'joint'], input_requires=[], output_provides=[], uses=['PositionLikePosteriorScoring.calculate_pli_1d_scores_stack', 'SubsequencesPartitioningResult.init_from_positions_list'], used_by=['cls.extract_from_decoded_results'], creation_date='2026-12-08 00:00', related_items=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'])
    def extract_spatial_subsequences(cls, posterior_by_decoder: Dict[str, NDArray], x_edges_by_decoder: Dict[str, NDArray], time_bin_edges: NDArray,
    parent_epoch_start: float, parent_epoch_stop: float, epoch_idx: int = 0,
    position_like_score_cutoff: Optional[float] = None, same_thresh_cm: float = 10.7, max_ignore_bins: int = 2, max_jump_distance_cm: float = 60.0,
    max_stationary_bins: int = 4, min_moving_bins: int = 3, max_bridge_bins: int = 2, decoder_track_length_by_decoder: Optional[Dict[str, float]] = None,
    w_sharpness: float = 0.4, w_locality: float = 0.6, sigma_tolerated_track_length_percent: Optional[float] = None, noise_threshold_percent: float = 0.02,
    pli_score_stack_fn: Optional[Callable] = None, return_debug: bool = False,
    algorithm: str = 'v1', spike_count_by_decoder: Optional[Dict[str, NDArray]] = None, mass_share_by_decoder: Optional[Dict[str, NDArray]] = None, **v2_kwargs) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
        """Extract joint spatial subsequences for one epoch.

        ``posterior_by_decoder`` values are ``(n_pos, n_t)``. ``time_bin_edges`` has length ``n_t + 1``.
        One output row per decoder that contributes to a joint subsequence.
        PLI score per bin is ``w_sharpness * sharpness + w_locality * locality`` (see ``PositionLikePosteriorScoring.calculate_pli_1d_scores_stack``).

        ``algorithm='v2'`` runs ``_extract_spatial_subsequences_v2`` instead (keys of ``DEFAULT_SUBSEQUENCE_PARAMS_V2`` go in ``**v2_kwargs``). Its evidence gate uses
        ``spike_count_by_decoder`` (``(n_neurons, n_t)`` per decoder) and ``mass_share_by_decoder`` (``(n_t,)`` share of the pseudo2D posterior per decoder); each is skipped when None.
        """
        if pli_score_stack_fn is None:
            from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import PositionLikePosteriorScoring
            pli_score_stack_fn = PositionLikePosteriorScoring.calculate_pli_1d_scores_stack
            if position_like_score_cutoff is None:
                position_like_score_cutoff = float(PositionLikePosteriorScoring.position_like_score_cutoff_1d)
        if position_like_score_cutoff is None:
            position_like_score_cutoff = 0.55

        decoder_names = [str(name) for name in posterior_by_decoder.keys()]
        if len(decoder_names) < 1:
            return cls._empty_spatial_df(algorithm=algorithm), ({} if return_debug else None)

        n_t = int(np.asarray(posterior_by_decoder[decoder_names[0]]).shape[-1])
        edges = np.asarray(time_bin_edges, dtype=float).reshape(-1)
        if len(edges) != (n_t + 1):
            t0 = float(parent_epoch_start) if np.isfinite(parent_epoch_start) else 0.0
            t1 = float(parent_epoch_stop) if (np.isfinite(parent_epoch_stop) and (parent_epoch_stop > t0)) else (t0 + float(max(n_t, 1)))
            edges = np.linspace(t0, t1, n_t + 1)
        centers = 0.5 * (edges[:-1] + edges[1:]) if n_t > 0 else np.zeros((0,), dtype=float)

        if str(algorithm) == 'v2':
            v2_params: Dict[str, Any] = dict(cls.DEFAULT_SUBSEQUENCE_PARAMS_V2)
            unknown_keys = [k for k in v2_kwargs.keys() if k not in v2_params]
            if len(unknown_keys) > 0:
                print(f'WARN: extract_spatial_subsequences(algorithm="v2") ignoring unknown kwargs: {unknown_keys}')
            v2_params.update({k: v for k, v in v2_kwargs.items() if k in v2_params})
            v2_params.update(dict(w_sharpness=float(w_sharpness), w_locality=float(w_locality), position_like_score_cutoff=float(position_like_score_cutoff), sigma_tolerated_track_length_percent=sigma_tolerated_track_length_percent, noise_threshold_percent=float(noise_threshold_percent),
                same_thresh_cm=float(same_thresh_cm), max_jump_distance_cm=float(max_jump_distance_cm), max_ignore_bins=int(max_ignore_bins), max_stationary_bins=int(max_stationary_bins), min_moving_bins=int(min_moving_bins), max_bridge_bins=int(max_bridge_bins)))
            return cls._extract_spatial_subsequences_v2(posterior_by_decoder, x_edges_by_decoder, edges, centers, parent_epoch_start=float(parent_epoch_start), parent_epoch_stop=float(parent_epoch_stop), epoch_idx=int(epoch_idx),
                position_like_score_cutoff=float(position_like_score_cutoff), pli_score_stack_fn=pli_score_stack_fn, params=v2_params, decoder_track_length_by_decoder=decoder_track_length_by_decoder,
                spike_count_by_decoder=spike_count_by_decoder, mass_share_by_decoder=mass_share_by_decoder, return_debug=return_debug)
        if (len(v2_kwargs) > 0) or (spike_count_by_decoder is not None) or (mass_share_by_decoder is not None):
            unused_keys = list(v2_kwargs.keys()) + [k for k, v in (('spike_count_by_decoder', spike_count_by_decoder), ('mass_share_by_decoder', mass_share_by_decoder)) if v is not None]
            print(f'WARN: extract_spatial_subsequences(algorithm="{algorithm}") ignores v2-only kwargs: {unused_keys}')

        score_by_decoder: Dict[str, NDArray] = {}
        raw_map_by_decoder: Dict[str, NDArray] = {}
        gated_by_decoder: Dict[str, NDArray] = {}
        stationary_by_decoder: Dict[str, NDArray] = {}
        intrusion_by_decoder: Dict[str, NDArray] = {}
        sharpness_by_decoder: Dict[str, NDArray] = {}
        locality_by_decoder: Dict[str, NDArray] = {}
        reason_by_decoder: Dict[str, NDArray] = {}
        jump_splits_by_decoder: Dict[str, List[Tuple[int, float]]] = {}
        runs: List[Dict[str, Any]] = []
        for decoder_name in decoder_names:
            posterior = np.asarray(posterior_by_decoder[decoder_name], dtype=float)
            x_edges = x_edges_by_decoder[decoder_name]
            scored = pli_score_stack_fn(posterior, x_edges, w_sharpness=float(w_sharpness), w_locality=float(w_locality), noise_threshold_percent=float(noise_threshold_percent), sigma_tolerated_track_length_percent=sigma_tolerated_track_length_percent)
            score = np.asarray(scored['score'], dtype=float).reshape(-1)
            raw_map = np.asarray(scored['map_cm'], dtype=float).reshape(-1)
            is_pl = np.isfinite(score) & np.isfinite(raw_map) & (score >= float(position_like_score_cutoff))
            gated = raw_map.copy()
            gated[~is_pl] = np.nan
            gated, is_stationary = cls._mask_long_stationary_runs(gated, same_thresh_cm=float(same_thresh_cm), max_stationary_bins=int(max_stationary_bins))
            reason = np.full((n_t,), 'pli', dtype=object)
            reason[is_stationary] = 'stat'
            jump_splits: List[Tuple[int, float]] = []
            track_len = None
            if (decoder_track_length_by_decoder is not None) and (decoder_name in decoder_track_length_by_decoder):
                track_len = decoder_track_length_by_decoder[decoder_name]
            dec_runs, intrusion = cls._runs_for_decoder(decoder_name, gated, x_edges, centers, edges, same_thresh_cm=float(same_thresh_cm), max_ignore_bins=int(max_ignore_bins), max_jump_distance_cm=float(max_jump_distance_cm), min_moving_bins=int(min_moving_bins), max_bridge_bins=int(max_bridge_bins), decoder_track_length=track_len, reason_out=reason, jump_splits_out=jump_splits)
            score_by_decoder[decoder_name] = score
            raw_map_by_decoder[decoder_name] = raw_map
            gated_by_decoder[decoder_name] = gated
            stationary_by_decoder[decoder_name] = is_stationary
            intrusion_by_decoder[decoder_name] = intrusion
            sharpness_by_decoder[decoder_name] = np.asarray(scored.get('sharpness', np.full((n_t,), np.nan)), dtype=float).reshape(-1)
            locality_by_decoder[decoder_name] = np.asarray(scored.get('locality', np.full((n_t,), np.nan)), dtype=float).reshape(-1)
            reason_by_decoder[decoder_name] = reason
            jump_splits_by_decoder[decoder_name] = jump_splits
            runs.extend(dec_runs)
        ## END for decoder_name in decoder_names...

        groups = cls._joint_merge_runs(runs, max_bridge_bins=int(max_bridge_bins))
        rows: List[Dict[str, Any]] = []
        for joint_idx, group in enumerate(groups):
            n_decoders = int(len({str(member['decoder_name']) for member in group}))
            for member in group:
                start_bin = int(member['start_bin'])
                end_bin = int(member['end_bin'])
                rows.append({
                    'epoch_idx': int(epoch_idx),
                    'parent_epoch_start': float(parent_epoch_start),
                    'parent_epoch_stop': float(parent_epoch_stop),
                    'joint_subsequence_idx': int(joint_idx),
                    'decoder_name': str(member['decoder_name']),
                    'direction': int(member['direction']),
                    'start_t': float(edges[start_bin]),
                    'end_t': float(edges[end_bin + 1]),
                    'start_bin': start_bin,
                    'end_bin': end_bin,
                    'n_member_bins': int(member['n_member_bins']),
                    'n_intrusion_bins': int(member['n_intrusion_bins']),
                    'total_distance_traveled': float(member['total_distance_traveled']),
                    'track_coverage_score': float(member['track_coverage_score']),
                    'n_decoders_in_joint': n_decoders,
                })
            ## END for member in group...

        ## END for joint_idx, group in enumerate(groups)...

        out_df = pd.DataFrame(rows, columns=cls.SPATIAL_SUBSEQUENCE_COLUMNS) if len(rows) > 0 else cls._empty_spatial_df()
        debug = None
        if return_debug:
            debug = {
                'posterior_by_decoder': {k: np.asarray(posterior_by_decoder[k], dtype=float) for k in decoder_names},
                'x_edges_by_decoder': {k: np.asarray(x_edges_by_decoder[k], dtype=float) for k in decoder_names},
                'score_by_decoder': score_by_decoder,
                'raw_map_by_decoder': raw_map_by_decoder,
                'gated_map_by_decoder': gated_by_decoder,
                'stationary_by_decoder': stationary_by_decoder,
                'intrusion_by_decoder': intrusion_by_decoder,
                'sharpness_by_decoder': sharpness_by_decoder,
                'locality_by_decoder': locality_by_decoder,
                'reason_by_decoder': reason_by_decoder,
                'jump_splits_by_decoder': jump_splits_by_decoder,
                'time_bin_edges': edges,
                'position_like_score_cutoff': float(position_like_score_cutoff),
                'decoder_names': decoder_names,
                'epoch_idx': int(epoch_idx),
                'params': dict(w_sharpness=float(w_sharpness), w_locality=float(w_locality), position_like_score_cutoff=float(position_like_score_cutoff), sigma_tolerated_track_length_percent=sigma_tolerated_track_length_percent, noise_threshold_percent=float(noise_threshold_percent),
                    same_thresh_cm=float(same_thresh_cm), max_jump_distance_cm=float(max_jump_distance_cm), max_ignore_bins=int(max_ignore_bins), max_stationary_bins=int(max_stationary_bins), min_moving_bins=int(min_moving_bins), max_bridge_bins=int(max_bridge_bins)),
            }
        return out_df, debug


    @classmethod
    def choose_example_epoch_idx(cls, spatial_df: pd.DataFrame, override_epoch_idx: Optional[int] = None) -> Optional[int]:
        """First epoch with at least two joint subsequences and one concurrent decoder pair, else the first epoch that has any row.

        Prefers ``n_decoders_in_joint_nonredundant`` (v2) when present so LR/RL duplicate paths are not treated as concurrent.
        """
        if override_epoch_idx is not None:
            return int(override_epoch_idx)
        if (spatial_df is None) or (len(spatial_df) < 1) or ('epoch_idx' not in spatial_df.columns):
            return None
        concurrent_col: str = 'n_decoders_in_joint_nonredundant' if ('n_decoders_in_joint_nonredundant' in spatial_df.columns) else 'n_decoders_in_joint'
        for epoch_idx, epoch_df in spatial_df.groupby('epoch_idx', sort=True):
            n_joint = int(epoch_df['joint_subsequence_idx'].nunique()) if ('joint_subsequence_idx' in epoch_df.columns) else 0
            n_concurrent = 0
            if concurrent_col in epoch_df.columns:
                n_concurrent = int(np.sum(pd.to_numeric(epoch_df[concurrent_col], errors='coerce').to_numpy(dtype=float) > 1.0))
            if (n_joint >= 2) and (n_concurrent > 0):
                return int(epoch_idx)
        ## END for epoch_idx, epoch_df in spatial_df.groupby('epoch_idx', sort=True)...

        return int(spatial_df['epoch_idx'].iloc[0])


    @classmethod
    @function_attributes(short_name=None, tags=['spatial', 'subsequence', 'batch', '1D'], input_requires=[], output_provides=[], uses=['cls.extract_spatial_subsequences'], used_by=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-12-08 00:00', related_items=[])
    def extract_from_decoded_results(cls, decoder_results: Dict[str, Any], decoder_names: List[str], x_edges_by_decoder: Dict[str, NDArray], parent_epochs_df: pd.DataFrame,
    same_thresh_cm: float = 10.7, max_ignore_bins: int = 2, max_jump_distance_cm: float = 60.0,
    max_stationary_bins: int = 4, min_moving_bins: int = 3, max_bridge_bins: int = 2,
    decoder_track_length_by_decoder: Optional[Dict[str, float]] = None, position_like_score_cutoff: Optional[float] = None,
    algorithm: str = 'v1', pseudo2d_result=None, pseudo2d_decoder_names: Optional[List[str]] = None, v2_params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """Run ``extract_spatial_subsequences`` on every parent epoch shared by ``decoder_results``.

        ``algorithm='v2'`` also passes per-epoch spike counts (``decoder_results[name].spkcount``) and, when ``pseudo2d_result`` is decoded on the same parent epochs,
        per-decoder mass share of its ``(n_x, n_ctx, n_t)`` posterior (context order ``pseudo2d_decoder_names``, default long_LR, long_RL, short_LR, short_RL). ``v2_params`` go to ``**v2_kwargs``.
        """
        names = [str(name) for name in decoder_names if name in decoder_results]
        if (len(names) < 1) or (parent_epochs_df is None):
            return cls._empty_spatial_df(algorithm=algorithm)
        is_v2: bool = (str(algorithm) == 'v2')
        ctx_names: List[str] = [str(v) for v in (pseudo2d_decoder_names if (pseudo2d_decoder_names is not None) else ['long_LR', 'long_RL', 'short_LR', 'short_RL'])]
        ## v1-shared keys (same_thresh_cm, ...) are explicit kwargs of this function, so only v2-only keys are forwarded from `v2_params`:
        v2_only_params: Dict[str, Any] = {k: v for k, v in (v2_params or {}).items() if k not in cls.DEFAULT_SUBSEQUENCE_PARAMS}
        n_epochs = int(len(parent_epochs_df))
        pieces: List[pd.DataFrame] = []
        for epoch_idx in range(n_epochs):
            t0 = float(parent_epochs_df['start'].iloc[epoch_idx]) if ('start' in parent_epochs_df.columns) else np.nan
            t1 = float(parent_epochs_df['stop'].iloc[epoch_idx]) if ('stop' in parent_epochs_df.columns) else np.nan
            posterior_by_decoder: Dict[str, NDArray] = {}
            edges = None
            n_t = None
            for decoder_name in names:
                mat = cls._posterior_matrix(decoder_results[decoder_name], epoch_idx)
                if (mat.ndim != 2) or (mat.shape[1] < 1) or (decoder_name not in x_edges_by_decoder):
                    continue
                if n_t is None:
                    n_t = int(mat.shape[1])
                    edges = cls._time_edges_for_epoch(decoder_results[decoder_name], epoch_idx, n_t, t0, t1)
                if int(mat.shape[1]) != int(n_t):
                    continue
                posterior_by_decoder[decoder_name] = mat
            ## END for decoder_name in names...

            if (len(posterior_by_decoder) < 1) or (edges is None):
                continue
            v2_epoch_kwargs: Dict[str, Any] = {}
            if is_v2:
                v2_epoch_kwargs = dict(algorithm='v2', spike_count_by_decoder={k: cls._spike_counts_for_epoch(decoder_results[k], epoch_idx, n_t) for k in posterior_by_decoder.keys()},
                    mass_share_by_decoder=cls._pseudo2d_mass_share_for_epoch(pseudo2d_result, epoch_idx, n_t, ctx_names), **v2_only_params)
            epoch_df, _debug = cls.extract_spatial_subsequences(posterior_by_decoder, {k: x_edges_by_decoder[k] for k in posterior_by_decoder.keys()}, edges, parent_epoch_start=t0, parent_epoch_stop=t1, epoch_idx=int(epoch_idx), position_like_score_cutoff=position_like_score_cutoff, same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, max_jump_distance_cm=max_jump_distance_cm, max_stationary_bins=max_stationary_bins, min_moving_bins=min_moving_bins, max_bridge_bins=max_bridge_bins, decoder_track_length_by_decoder=decoder_track_length_by_decoder, return_debug=False, **v2_epoch_kwargs)
            if len(epoch_df) > 0:
                pieces.append(epoch_df)
        ## END for epoch_idx in range(n_epochs)...

        if len(pieces) < 1:
            return cls._empty_spatial_df(algorithm=algorithm)
        return pd.concat(pieces, axis='index', ignore_index=True)


    @classmethod
    @function_attributes(short_name=None, tags=['spatial', 'subsequence', 'shuffle', 'v2', 'computation'], input_requires=[], output_provides=[], uses=['cls.extract_from_decoded_results'], used_by=['DecodedEpochScoreShuffle._shuffle_and_decode_scores', 'DecodedEpochScoreShuffle._ensure_real_score_arrays'], creation_date='2026-12-11 10:00', related_items=['HeuristicReplayScoring.compute_shuffle_heuristic_score_arrays'])
    def compute_shuffle_v2_score_arrays(cls, track_templates, a_decoded_filter_epochs_decoder_result_dict: Dict[str, Any], decoder_names: Optional[List[str]] = None, v2_params: Optional[Dict[str, Any]] = None) -> Dict[str, NDArray]:
        """``algorithm='v2'`` spatial-subsequence scalars for shuffle nulls, one ``(n_epochs, n_decoders)`` array per ``SHUFFLE_V2_METRIC_NAMES`` entry.

        Runs ``extract_from_decoded_results(algorithm='v2')`` with ``DEFAULT_SUBSEQUENCE_PARAMS`` except ``same_thresh_cm = 0.05 * long_LR`` track length (fallback 214 cm), matching pipeline spatial extraction (no pseudo2D mass share, so the optional mass gate stays off).
        The main run is the longest kept run (ties: larger ``|displacement_cm|``, then larger ``track_coverage_score``, then earliest ``start_t``), giving ``ss2_mseq_len`` / ``ss2_mseq_tcov`` / ``ss2_mseq_dtrav``. ``ss2_mseq_dtrav`` and ``ss2_sum_seq_dtrav`` are ``|displacement_cm|`` (net |last − first|), not path length. ``ss2_sum_seq_len`` / ``ss2_sum_seq_tcov`` sum member bins and coverage over every kept run.
        Epoch x decoder cells with no kept runs are 0 (not NaN) so shuffles without runs still count in the null; NaN only where the epoch has no decoded posterior.
        """
        def _subfn_finite_rank(values: NDArray, larger_is_better: bool) -> NDArray:
            """Lexsort key: the preferred extreme sorts first; non-finite values sort last."""
            out = np.asarray(values, dtype=float)
            ranked = np.array(np.where(larger_is_better, -out, out), dtype=float, copy=True)
            ranked[~np.isfinite(out)] = np.inf
            return ranked

        if decoder_names is None:
            decoder_names = list(a_decoded_filter_epochs_decoder_result_dict.keys())
        decoder_names = [str(v) for v in decoder_names]
        n_decoders: int = len(decoder_names)
        first_result = a_decoded_filter_epochs_decoder_result_dict[decoder_names[0]]
        n_epochs: int = int(first_result.num_filter_epochs)
        metric_arrays: Dict[str, NDArray] = {metric_name: np.full((n_epochs, n_decoders), np.nan, dtype=float) for metric_name in cls.SHUFFLE_V2_METRIC_NAMES}
        if (n_epochs < 1) or (n_decoders < 1):
            return metric_arrays

        parent_epochs_df = first_result.filter_epochs
        if not isinstance(parent_epochs_df, pd.DataFrame):
            parent_epochs_df = parent_epochs_df.to_dataframe()
        parent_epochs_df = parent_epochs_df[['start', 'stop']].reset_index(drop=True)
        decoders_dict = track_templates.get_decoders_dict()
        x_edges_by_decoder: Dict[str, NDArray] = {a_name: np.asarray(decoders_dict[a_name].xbin, dtype=float) for a_name in decoder_names if a_name in decoders_dict}
        decoder_track_length_by_decoder: Dict[str, float] = track_templates.get_track_length_dict()
        params: Dict[str, Any] = dict(cls.DEFAULT_SUBSEQUENCE_PARAMS)
        same_thresh_cm: float = float(0.05 * float(decoder_track_length_by_decoder.get('long_LR', 214.0)))

        ## Number of time bins per epoch (0 -> not decoded, stays NaN):
        n_t_per_epoch = np.zeros((n_epochs,), dtype=int)
        for epoch_idx in range(n_epochs):
            mat = cls._posterior_matrix(first_result, epoch_idx)
            n_t_per_epoch[epoch_idx] = int(mat.shape[1]) if (mat.ndim == 2) else 0
        ## END for epoch_idx in range(n_epochs)...

        is_decoded = (n_t_per_epoch > 0)
        for metric_name in cls.SHUFFLE_V2_METRIC_NAMES:
            metric_arrays[metric_name][is_decoded, :] = 0.0
        ## END for metric_name in cls.SHUFFLE_V2_METRIC_NAMES...

        spatial_df = cls.extract_from_decoded_results(decoder_results=a_decoded_filter_epochs_decoder_result_dict, decoder_names=decoder_names, x_edges_by_decoder=x_edges_by_decoder, parent_epochs_df=parent_epochs_df,
            same_thresh_cm=float(same_thresh_cm), max_ignore_bins=int(params['max_ignore_bins']), max_jump_distance_cm=float(params['max_jump_distance_cm']), max_stationary_bins=int(params['max_stationary_bins']), min_moving_bins=int(params['min_moving_bins']), max_bridge_bins=int(params['max_bridge_bins']),
            decoder_track_length_by_decoder=decoder_track_length_by_decoder, position_like_score_cutoff=float(params['position_like_score_cutoff']), algorithm='v2', pseudo2d_result=None, v2_params=v2_params)
        if (spatial_df is None) or (len(spatial_df) < 1):
            return metric_arrays

        decoder_idx_map: Dict[str, int] = {a_name: i for i, a_name in enumerate(decoder_names)}
        for (epoch_idx, a_name), runs_df in spatial_df.groupby(['epoch_idx', 'decoder_name'], sort=False):
            epoch_idx = int(epoch_idx)
            decoder_idx = decoder_idx_map.get(str(a_name), None)
            if (decoder_idx is None) or (epoch_idx < 0) or (epoch_idx >= n_epochs) or (not is_decoded[epoch_idx]) or (len(runs_df) < 1):
                continue
            n_member_bins = pd.to_numeric(runs_df['n_member_bins'], errors='coerce').to_numpy(dtype=float)
            start_t = pd.to_numeric(runs_df['start_t'], errors='coerce').to_numpy(dtype=float)
            span_cm = pd.to_numeric(runs_df['span_cm'], errors='coerce').to_numpy(dtype=float)
            abs_disp_cm = np.abs(pd.to_numeric(runs_df['displacement_cm'], errors='coerce').to_numpy(dtype=float))
            coverage = pd.to_numeric(runs_df['track_coverage_score'], errors='coerce').to_numpy(dtype=float)
            abs_fit_r = np.abs(pd.to_numeric(runs_df['linear_fit_r'], errors='coerce').to_numpy(dtype=float))
            ## Longest run, then |displacement_cm|, then coverage, then earliest start (row order breaks remaining ties), same idea as V1 `main_subsequence_ranking_columns`:
            main_idx: int = int(np.lexsort((np.arange(len(runs_df), dtype=float), _subfn_finite_rank(start_t, larger_is_better=False), _subfn_finite_rank(coverage, larger_is_better=True), _subfn_finite_rank(abs_disp_cm, larger_is_better=True), _subfn_finite_rank(n_member_bins, larger_is_better=True)))[0])
            metric_arrays['ss2_mseq_len'][epoch_idx, decoder_idx] = float(n_member_bins[main_idx]) if np.isfinite(n_member_bins[main_idx]) else 0.0
            metric_arrays['ss2_mseq_tcov'][epoch_idx, decoder_idx] = float(coverage[main_idx]) if np.isfinite(coverage[main_idx]) else 0.0
            metric_arrays['ss2_mseq_dtrav'][epoch_idx, decoder_idx] = float(abs_disp_cm[main_idx]) if np.isfinite(abs_disp_cm[main_idx]) else 0.0
            metric_arrays['ss2_sum_seq_len'][epoch_idx, decoder_idx] = float(np.nansum(n_member_bins))
            metric_arrays['ss2_sum_seq_tcov'][epoch_idx, decoder_idx] = float(np.nansum(coverage))
            metric_arrays['ss2_sum_seq_dtrav'][epoch_idx, decoder_idx] = float(np.nansum(abs_disp_cm))
            metric_arrays['ss2_n_runs'][epoch_idx, decoder_idx] = float(len(runs_df))
            metric_arrays['ss2_member_frac'][epoch_idx, decoder_idx] = float(np.nansum(n_member_bins)) / float(n_t_per_epoch[epoch_idx])
            metric_arrays['ss2_max_span_cm'][epoch_idx, decoder_idx] = float(np.nanmax(span_cm)) if np.any(np.isfinite(span_cm)) else 0.0
            metric_arrays['ss2_max_abs_displacement_cm'][epoch_idx, decoder_idx] = float(np.nanmax(abs_disp_cm)) if np.any(np.isfinite(abs_disp_cm)) else 0.0
            metric_arrays['ss2_max_coverage'][epoch_idx, decoder_idx] = float(np.nanmax(coverage)) if np.any(np.isfinite(coverage)) else 0.0
            metric_arrays['ss2_max_abs_linear_fit_r'][epoch_idx, decoder_idx] = float(np.nanmax(abs_fit_r)) if np.any(np.isfinite(abs_fit_r)) else 0.0
        ## END for (epoch_idx, a_name), runs_df in spatial_df.groupby(['epoch_idx', 'decoder_name'], sort=False)...

        return metric_arrays


    @classmethod
    def _spike_counts_for_epoch(cls, dec_res, epoch_idx: int, n_t: int) -> Optional[NDArray]:
        """``(n_neurons, n_t)`` float counts from ``dec_res.spkcount[epoch_idx]``, or None (missing, clusterless spike lists, or shape mismatch)."""
        spk_list = getattr(dec_res, 'spkcount', None)
        if (spk_list is None) or (epoch_idx >= len(spk_list)) or (spk_list[epoch_idx] is None):
            return None
        try:
            counts = np.asarray(spk_list[epoch_idx], dtype=float)
        except (TypeError, ValueError):
            return None
        if (counts.ndim != 2) or (int(counts.shape[1]) != int(n_t)):
            return None
        return counts


    @classmethod
    def _pseudo2d_mass_share_for_epoch(cls, pseudo2d_result, epoch_idx: int, n_t: int, ctx_names: List[str]) -> Optional[Dict[str, NDArray]]:
        """Per-decoder ``(n_t,)`` share of the jointly normalized pseudo2D posterior ``(n_x, n_ctx, n_t)``; NaN where the column has no mass. None if unavailable or mis-shaped."""
        if pseudo2d_result is None:
            return None
        p_list = getattr(pseudo2d_result, 'p_x_given_n_list', None)
        if (p_list is None) or (epoch_idx >= len(p_list)) or (p_list[epoch_idx] is None):
            return None
        P = np.asarray(p_list[epoch_idx], dtype=float)
        if P.ndim == 4:
            P = np.squeeze(P, axis=tuple(ax for ax in range(P.ndim) if (P.shape[ax] == 1) and (ax not in (0, P.ndim - 1))))
        if (P.ndim != 3) or (int(P.shape[1]) != int(len(ctx_names))) or (int(P.shape[2]) != int(n_t)):
            return None
        per_ctx = np.nansum(P, axis=0)  # (n_ctx, n_t)
        total = np.nansum(per_ctx, axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            share = np.where(total > 0.0, per_ctx / np.where(total > 0.0, total, 1.0), np.nan)
        return {str(name): share[i, :] for i, name in enumerate(ctx_names)}


    @classmethod
    @function_attributes(short_name=None, tags=['spatial', 'subsequence', 'compare', 'v2'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-12-10 14:40', related_items=['AcrossSessionResults.load_spatial_subsequences_csvs'])
    def compare_algorithm_outputs(cls, v1_df: Optional[pd.DataFrame], v2_df: Optional[pd.DataFrame], group_col: str = 'session_name') -> pd.DataFrame:
        """One row per (``group_col`` value, algorithm) comparing v1 and v2 spatial-subsequence tables (whole table as group ``'all'`` when ``group_col`` is missing).

        PBEs are identified by ``parent_epoch_start``; ``runs_per_pbe`` divides by the union of PBEs seen in either table for that group. ``frac_joints_n{k}`` is the fraction of joints with
        ``n_decoders_in_joint == k`` (``k = 4`` means >= 4); ``frac_joints_nonredundant_n{k}`` uses ``n_decoders_in_joint_nonredundant`` (NaN for v1).

        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionHelpers  # owner of `load_spatial_subsequences_csvs`
        v1_df, _ = AcrossSessionHelpers.load_spatial_subsequences_csvs(collected_outputs_directory, algorithm='v1')
        v2_df, _ = AcrossSessionHelpers.load_spatial_subsequences_csvs(collected_outputs_directory, algorithm='v2')
        compare_df = SpatialSubsequenceExtraction.compare_algorithm_outputs(v1_df, v2_df)
        """
        tables: Dict[str, pd.DataFrame] = {}
        for algorithm_name, a_df in (('v1', v1_df), ('v2', v2_df)):
            a_df = pd.DataFrame() if (a_df is None) else a_df.copy()
            if group_col not in a_df.columns:
                a_df[group_col] = 'all'
            tables[algorithm_name] = a_df
        ## END for algorithm_name, a_df in (('v1', v1_df), ('v2', v2_df))...

        def _subfn_numeric(a_df: pd.DataFrame, col: str) -> pd.Series:
            return pd.to_numeric(a_df[col], errors='coerce') if (col in a_df.columns) else pd.Series(np.nan, index=a_df.index, dtype=float)

        def _subfn_joint_counts(a_df: pd.DataFrame, col: str) -> pd.Series:
            if (len(a_df) < 1) or (col not in a_df.columns):
                return pd.Series([], dtype=float)
            key_cols = [c for c in ('parent_epoch_start', 'epoch_idx', 'joint_subsequence_idx') if c in a_df.columns]
            return pd.to_numeric(a_df.groupby(key_cols, sort=False)[col].first(), errors='coerce') if (len(key_cols) > 0) else pd.Series([], dtype=float)

        group_values = sorted(set().union(*[set(t[group_col].dropna().astype(str).unique()) for t in tables.values()]))
        rows: List[Dict[str, Any]] = []
        for group_value in group_values:
            group_tables = {k: t[t[group_col].astype(str) == group_value] for k, t in tables.items()}
            pbe_union = set().union(*[set(_subfn_numeric(t, 'parent_epoch_start').dropna().round(4).tolist()) for t in group_tables.values()])
            n_pbes_union = int(len(pbe_union))
            for algorithm_name, g_df in group_tables.items():
                n_pbes_with_runs = int(_subfn_numeric(g_df, 'parent_epoch_start').dropna().round(4).nunique())
                joint_n = _subfn_joint_counts(g_df, 'n_decoders_in_joint')
                joint_n_nonred = _subfn_joint_counts(g_df, 'n_decoders_in_joint_nonredundant')
                duration = _subfn_numeric(g_df, 'duration_s') if ('duration_s' in g_df.columns) else (_subfn_numeric(g_df, 'end_t') - _subfn_numeric(g_df, 'start_t'))
                row: Dict[str, Any] = {group_col: group_value, 'algorithm': algorithm_name, 'n_runs': int(len(g_df)), 'n_joints': int(len(joint_n)), 'n_pbes_with_runs': n_pbes_with_runs, 'n_pbes_union': n_pbes_union,
                    'runs_per_pbe': (float(len(g_df)) / float(n_pbes_union)) if (n_pbes_union > 0) else np.nan, 'frac_pbes_with_runs': (float(n_pbes_with_runs) / float(n_pbes_union)) if (n_pbes_union > 0) else np.nan,
                    'median_displacement_cm': float(np.nanmedian(_subfn_numeric(g_df, 'displacement_cm'))) if _subfn_numeric(g_df, 'displacement_cm').notna().any() else np.nan,
                    'median_duration_s': float(np.nanmedian(duration)) if duration.notna().any() else np.nan,
                    'median_travel_cm': float(np.nanmedian(_subfn_numeric(g_df, 'total_distance_traveled'))) if _subfn_numeric(g_df, 'total_distance_traveled').notna().any() else np.nan}
                for k in (1, 2, 3, 4):
                    is_k = (joint_n >= k) if (k == 4) else (joint_n == k)
                    is_k_nonred = (joint_n_nonred >= k) if (k == 4) else (joint_n_nonred == k)
                    row[f'frac_joints_n{k}'] = float(is_k.mean()) if (len(joint_n) > 0) else np.nan
                    row[f'frac_joints_nonredundant_n{k}'] = float(is_k_nonred.mean()) if (len(joint_n_nonred) > 0) else np.nan
                ## END for k in (1, 2, 3, 4)...

                rows.append(row)
            ## END for algorithm_name, g_df in group_tables.items()...

        ## END for group_value in group_values...

        return pd.DataFrame(rows)


    @classmethod
    @function_attributes(short_name=None, tags=['flow', 'trajectory', 'batch', '1D'], input_requires=[], output_provides=[], uses=['detect_posterior_flow_trajectories'], used_by=['_extract_spatial_subsequences_on_ripple_decodes'], creation_date='2026-12-08 21:32', related_items=['detect_posterior_flow_trajectories'])
    def extract_flow_trajectories_from_decoded_results(cls, decoder_results: Dict[str, Any], decoder_names: List[str], x_edges_by_decoder: Dict[str, NDArray], parent_epochs_df: pd.DataFrame,
    coherence_min: float = 0.35, max_abs_delta_v_cm: float = 25.0, min_bins: int = 3, max_lag_cm: float = 80.0) -> pd.DataFrame:
        """Run ``detect_posterior_flow_trajectories`` per decoder and parent epoch. Does not joint-merge across decoders."""
        flow_epoch_columns = ['epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'decoder_name', 'start_bin', 'end_bin', 'start_t', 'end_t', 'direction', 'n_bins', 'travel_cm', 'smoothness', 'detail', 'mean_coherence', 'score']
        names = [str(name) for name in decoder_names if name in decoder_results]
        if (len(names) < 1) or (parent_epochs_df is None):
            return pd.DataFrame(columns=flow_epoch_columns)
        n_epochs = int(len(parent_epochs_df))
        pieces: List[pd.DataFrame] = []
        for epoch_idx in range(n_epochs):
            t0 = float(parent_epochs_df['start'].iloc[epoch_idx]) if ('start' in parent_epochs_df.columns) else np.nan
            t1 = float(parent_epochs_df['stop'].iloc[epoch_idx]) if ('stop' in parent_epochs_df.columns) else np.nan
            for decoder_name in names:
                if decoder_name not in x_edges_by_decoder:
                    continue
                mat = cls._posterior_matrix(decoder_results[decoder_name], epoch_idx)
                if (mat.ndim != 2) or (mat.shape[1] < 1):
                    continue
                edges = cls._time_edges_for_epoch(decoder_results[decoder_name], epoch_idx, int(mat.shape[1]), t0, t1)
                flow_df = detect_posterior_flow_trajectories(mat, x_edges_by_decoder[decoder_name], time_bin_edges=edges, coherence_min=float(coherence_min), max_abs_delta_v_cm=float(max_abs_delta_v_cm), min_bins=int(min_bins), max_lag_cm=float(max_lag_cm))
                if len(flow_df) < 1:
                    continue
                flow_df = flow_df.copy()
                flow_df['decoder_name'] = str(decoder_name)
                flow_df['epoch_idx'] = int(epoch_idx)
                flow_df['parent_epoch_start'] = float(t0)
                flow_df['parent_epoch_stop'] = float(t1)
                pieces.append(flow_df)
            ## END for decoder_name in names...
        ## END for epoch_idx in range(n_epochs)...

        if len(pieces) < 1:
            return pd.DataFrame(columns=flow_epoch_columns)
        out_df = pd.concat(pieces, axis='index', ignore_index=True)
        ordered = [col for col in flow_epoch_columns if col in out_df.columns]
        return out_df[ordered]


    @classmethod
    def _joint_windows(cls, epoch_df: pd.DataFrame) -> List[Tuple[int, int, int]]:
        """``(joint_subsequence_idx, start_bin, end_bin_inclusive)`` union windows, in joint order."""
        if (epoch_df is None) or (len(epoch_df) < 1):
            return []
        windows: List[Tuple[int, int, int]] = []
        for joint_idx, joint_df in epoch_df.groupby('joint_subsequence_idx', sort=True):
            start_bin = int(np.nanmin(pd.to_numeric(joint_df['start_bin'], errors='coerce').to_numpy(dtype=float)))
            end_bin = int(np.nanmax(pd.to_numeric(joint_df['end_bin'], errors='coerce').to_numpy(dtype=float)))
            windows.append((int(joint_idx), start_bin, end_bin))
        ## END for joint_idx, joint_df in epoch_df.groupby('joint_subsequence_idx', sort=True)...

        return windows


    @classmethod
    def _member_bin_mask(cls, epoch_df: pd.DataFrame, n_t: int, decoder_name: Optional[str] = None) -> NDArray:
        """Boolean mask of length ``n_t`` that is True on any ``[start_bin, end_bin]`` (inclusive).

        ``decoder_name=None`` unions every row (joint spatial windows). A decoder name keeps only that decoder's runs.
        """
        n_t_i = int(max(0, n_t))
        mask = np.zeros((n_t_i,), dtype=bool)
        if n_t_i < 1:
            return mask
        df = epoch_df
        if (decoder_name is not None) and (df is not None) and (len(df) > 0) and ('decoder_name' in df.columns):
            df = df[df['decoder_name'].astype(str) == str(decoder_name)]
        if (df is None) or (len(df) < 1):
            return mask
        if 'joint_subsequence_idx' in df.columns:
            windows = cls._joint_windows(df)
        else:
            windows = []
            for _, row in df.iterrows():
                start_bin = row.get('start_bin', np.nan)
                end_bin = row.get('end_bin', np.nan)
                if (not np.isfinite(start_bin)) or (not np.isfinite(end_bin)):
                    continue
                windows.append((0, int(start_bin), int(end_bin)))
            ## END for _, row in df.iterrows()...

        for _joint_idx, start_bin, end_bin in windows:
            start_i = int(max(0, start_bin))
            end_i = int(min(n_t_i - 1, end_bin))
            if end_i >= start_i:
                mask[start_i:end_i + 1] = True
        ## END for _joint_idx, start_bin, end_bin in windows...

        return mask


    @classmethod
    def _imshow_dual_cmap(cls, ax, mat: NDArray, member_mask: NDArray, cmap_member: str = 'Blues', cmap_remainder: str = 'Reds', vmin: float = 0.0, vmax: Optional[float] = None, zorder: float = 2.0,
    extent: Optional[Tuple[float, float, float, float]] = None) -> None:
        """Normalize ``mat`` once; composite column RGBA from member vs remainder colormaps, then ``imshow``.

        Optional ``extent`` matches the main PBE-concat contract (``(x0, x1, y0, y1)``) so band seams/`ylim` line up.
        """
        import matplotlib.pyplot as plt

        arr = np.asarray(mat, dtype=float)
        if (arr.ndim != 2) or (int(arr.shape[1]) <= 0):
            return
        n_t = int(arr.shape[1])
        is_member = np.asarray(member_mask, dtype=bool).reshape(-1)
        if len(is_member) != n_t:
            if len(is_member) < 1:
                is_member = np.zeros((n_t,), dtype=bool)
            elif len(is_member) < n_t:
                is_member = np.concatenate([is_member, np.zeros((n_t - len(is_member),), dtype=bool)])
            else:
                is_member = is_member[:n_t]
        finite_vals = arr[np.isfinite(arr)]
        v0 = float(vmin)
        if vmax is None:
            v1 = float(np.nanmax(finite_vals)) if (len(finite_vals) > 0) else (v0 + 1.0)
        else:
            v1 = float(vmax)
        if (not np.isfinite(v1)) or (v1 <= v0):
            v1 = v0 + 1e-9
        normed = np.clip((np.where(np.isfinite(arr), arr, v0) - v0) / (v1 - v0), 0.0, 1.0)
        cmap_m = plt.get_cmap(str(cmap_member))
        cmap_r = plt.get_cmap(str(cmap_remainder))
        rgba_member = np.asarray(cmap_m(normed), dtype=float)
        rgba_remainder = np.asarray(cmap_r(normed), dtype=float)
        rgba = np.where(is_member.reshape(1, -1, 1), rgba_member, rgba_remainder)
        ## Gap / all-NaN columns → transparent so event separators stay visible:
        all_nan_cols = ~np.any(np.isfinite(arr), axis=0)
        if np.any(all_nan_cols):
            rgba[:, all_nan_cols, :] = 0.0
        imshow_kw = dict(origin='lower', aspect='auto', interpolation='nearest', zorder=float(zorder))
        if extent is not None:
            imshow_kw['extent'] = tuple(float(v) for v in extent)
        ax.imshow(rgba, **imshow_kw)


    @classmethod
    def _concat_matrix_windows(cls, mat: NDArray, windows: List[Tuple[int, int, int]], gap_bins: int = 2) -> NDArray:
        """Slice ``mat`` ``(n_rows, n_t)`` to joint windows and separate blocks with ``gap_bins`` NaN columns."""
        arr = np.asarray(mat, dtype=float)
        if arr.ndim != 2:
            arr = np.zeros((1, 0), dtype=float)
        gap = int(max(0, gap_bins))
        blocks: List[NDArray] = []
        for block_i, (_joint_idx, start_bin, end_bin) in enumerate(windows):
            start_i = int(max(0, start_bin))
            end_i = int(min(arr.shape[1] - 1, end_bin)) if (arr.shape[1] > 0) else -1
            if end_i >= start_i:
                block = arr[:, start_i:end_i + 1]
            else:
                block = np.zeros((max(arr.shape[0], 1), 1), dtype=float)
            if (block_i > 0) and (gap > 0):
                blocks.append(np.full((block.shape[0], gap), np.nan, dtype=float))
            blocks.append(block)
        ## END for block_i, (_joint_idx, start_bin, end_bin) in enumerate(windows)...

        if len(blocks) < 1:
            return np.zeros((max(arr.shape[0], 1), 1), dtype=float)
        return np.concatenate(blocks, axis=1)


    @classmethod
    def _concat_posterior_blocks(cls, posterior_by_decoder: Dict[str, NDArray], decoder_names: List[str], windows: List[Tuple[int, int, int]], gap_bins: int = 2) -> Dict[str, NDArray]:
        """Slice each joint window and separate blocks with ``gap_bins`` NaN columns."""
        out: Dict[str, NDArray] = {}
        for decoder_name in decoder_names:
            mat = np.asarray(posterior_by_decoder.get(decoder_name, np.zeros((1, 0))), dtype=float)
            out[decoder_name] = cls._concat_matrix_windows(mat, windows, gap_bins=gap_bins)
        ## END for decoder_name in decoder_names...

        return out


    @classmethod
    def _stitch_epoch_mats(cls, mats_by_epoch: List[Optional[NDArray]], epoch_idxs: List[int], gap_bins: int = 2, n_rows_fallback: int = 1) -> Optional[NDArray]:
        """Horizontal-concat selected epoch matrices with ``gap_bins`` NaN separators; pad/crop row height to a common value."""
        between = int(max(0, gap_bins))
        parts: List[NDArray] = []
        n_rows = int(max(1, n_rows_fallback))
        for local_i, ei in enumerate(epoch_idxs):
            mat = None
            if (0 <= int(ei) < len(mats_by_epoch)) and (mats_by_epoch[int(ei)] is not None):
                cand = np.asarray(mats_by_epoch[int(ei)], dtype=float)
                if cand.ndim == 2 and cand.shape[1] > 0:
                    mat = cand
                    n_rows = max(n_rows, int(mat.shape[0]))
            if mat is None:
                continue
            if (len(parts) > 0) and (between > 0):
                parts.append(np.full((n_rows, between), np.nan, dtype=float))
            if int(mat.shape[0]) != n_rows:
                pad = np.full((n_rows, int(mat.shape[1])), np.nan, dtype=float)
                n_copy = int(min(n_rows, int(mat.shape[0])))
                pad[:n_copy, :] = mat[:n_copy, :]
                mat = pad
            parts.append(mat)
        ## END for local_i, ei in enumerate(epoch_idxs)...

        if len(parts) < 1:
            return None
        ## Re-pad earlier parts if n_rows grew:
        fixed: List[NDArray] = []
        for part in parts:
            if int(part.shape[0]) == n_rows:
                fixed.append(part)
                continue
            pad = np.full((n_rows, int(part.shape[1])), np.nan, dtype=float)
            n_copy = int(min(n_rows, int(part.shape[0])))
            pad[:n_copy, :] = part[:n_copy, :]
            fixed.append(pad)
        ## END for part in parts...

        return np.concatenate(fixed, axis=1)


    @classmethod
    def _make_vertical_export_figure(cls, n_decoder_rows: int, has_pseudo2d: bool, has_context: bool, data_width_in: float, dpi: int,
    figsize_height: float = 21.5, is_first_chunk: bool = True, is_last_chunk: bool = True, extra_row_ratios: Optional[List[float]] = None):
        """Same vertical stack as ``_subfn_render_event_chunk_figure``: fixed ``figsize_height``, GridSpec height ratios, pseudo2D then context under the 1D rows.

        ``extra_row_ratios`` appends one content row per entry (with a thin spacer) under the context row; those axes come last in the returned array.
        No ``constrained_layout`` (that collapses extra rows on a ~30k-px-wide chunk and leaves a ribbon). Y-label pad is only on the first chunk so horizontal stitches stay seamless.
        """
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec

        ## Ratios copied from the PBE concat (decoder posterior 2.2, pseudo2D raw 2.6, context 1.1, thin spacers). Rasters / cum-ctx / occ are omitted.
        height_ratios: List[float] = []
        content_slots: List[int] = []
        n_dec: int = int(max(1, n_decoder_rows))
        for dec_i in range(n_dec):
            content_slots.append(int(len(height_ratios)))
            height_ratios.append(2.2)
            if dec_i < (n_dec - 1):
                height_ratios.append(0.28)
        ## END for dec_i in range(n_dec)...

        if bool(has_pseudo2d):
            height_ratios.append(0.14)
            content_slots.append(int(len(height_ratios)))
            height_ratios.append(2.6)
        if bool(has_context):
            height_ratios.append(0.14)
            content_slots.append(int(len(height_ratios)))
            height_ratios.append(1.1)
        for extra_ratio in (extra_row_ratios or []):
            height_ratios.append(0.14)
            content_slots.append(int(len(height_ratios)))
            height_ratios.append(float(extra_ratio))
        ## END for extra_ratio in (extra_row_ratios or [])...

        left_pad_in: float = 1.35 if bool(is_first_chunk) else 0.0
        right_pad_in: float = 0.30 if bool(is_last_chunk) else 0.0
        fig_w_in: float = left_pad_in + max(float(data_width_in), 1.5) + right_pad_in
        fig_h_in: float = float(figsize_height)
        fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=int(dpi), facecolor='white')
        gs_left = left_pad_in / fig_w_in
        gs_right = (fig_w_in - right_pad_in) / fig_w_in
        gs = GridSpec(nrows=len(height_ratios), ncols=1, figure=fig, height_ratios=height_ratios, hspace=0.03, left=gs_left, right=gs_right, top=0.952, bottom=0.095)
        axes_list = []
        share_ax = None
        for slot in content_slots:
            ax = fig.add_subplot(gs[int(slot), 0], sharex=share_ax)
            if share_ax is None:
                share_ax = ax
            axes_list.append(ax)
        ## END for slot in content_slots...

        return fig, np.asarray(axes_list, dtype=object)


    @classmethod
    def _style_export_chunk_axis(cls, ax, is_first_chunk: bool, is_last_chunk: bool, ylabel: Optional[str] = None, ylabel_fontsize: float = 7.0, show_yticklabels: bool = True) -> None:
        """Match main PBE-concat chunk seams: ylabels only on first chunk; hide abutting spines on middle chunks."""
        if bool(is_first_chunk):
            if ylabel is not None:
                ax.set_ylabel(str(ylabel), fontsize=float(ylabel_fontsize))
            if not bool(show_yticklabels):
                ax.tick_params(axis='y', left=False, labelleft=False)
        else:
            ax.tick_params(axis='y', left=False, labelleft=False)
            ax.spines['left'].set_visible(False)
            ax.set_ylabel('')
        if not bool(is_last_chunk):
            ax.spines['right'].set_visible(False)
        ax.tick_params(labelsize=6)


    @classmethod
    def _draw_pseudo2d_context_export_rows(cls, ax_raw, ax_marg, raw_chunk: Optional[NDArray], marg_chunk: Optional[NDArray], n_cols: int,
    is_first_chunk: bool, is_last_chunk: bool, member_mask: Optional[NDArray] = None,
    pseudo2d_mode: str = 'viridis', cmap_member: str = 'Blues', cmap_remainder: str = 'Reds', pseudo2d_seam_color: str = 'black', pseudo2d_label_color: str = 'black') -> None:
        """Draw pseudo2D + 4-way context with the main-concat y contract: ``extent``/``ylim`` so band seams sit on edges.

        ``pseudo2d_mode='viridis'`` for cut-out exports; ``'dual'`` uses Blues/Reds via ``member_mask``. Context is always ``gray`` (readable next to Blues/Reds). Black band seams + bold arrow labels on both.
        """
        x1 = float(max(int(n_cols), 1))
        ctx_labels = [r'Long$\blacktriangleleft$', r'Long$\blacktriangleright$', r'Short$\blacktriangleleft$', r'Short$\blacktriangleright$']
        if ax_raw is not None:
            ax_raw.set_facecolor('black')
            if (raw_chunk is not None) and (np.ndim(raw_chunk) == 2) and (int(raw_chunk.shape[1]) > 0):
                n_y = int(raw_chunk.shape[0])
                n_x_ref = max(1, int(n_y // 4)) if (n_y >= 4) else max(1, n_y)
                y_top = float(4 * n_x_ref)
                extent_raw = (0.0, x1, 0.0, float(n_y))
                if str(pseudo2d_mode) == 'dual':
                    mask = np.zeros((int(raw_chunk.shape[1]),), dtype=bool) if (member_mask is None) else np.asarray(member_mask, dtype=bool).reshape(-1)
                    cls._imshow_dual_cmap(ax_raw, raw_chunk, mask, cmap_member=str(cmap_member), cmap_remainder=str(cmap_remainder), vmin=0.0, vmax=None, extent=extent_raw)
                else:
                    ax_raw.imshow(raw_chunk, origin='lower', aspect='auto', interpolation='nearest', cmap='viridis', vmin=0.0, extent=extent_raw)
                for ci in range(1, 4):
                    ax_raw.axhline(float(ci * n_x_ref), color=str(pseudo2d_seam_color), linewidth=0.7, alpha=0.85, zorder=8.0)
                ## END for ci in range(1, 4)...

                ax_raw.set_ylim(0.0, y_top)
                ax_raw.set_xlim(0.0, x1)
                cls._style_export_chunk_axis(ax_raw, is_first_chunk, is_last_chunk, ylabel='pseudo2D raw\n(4 contexts)', show_yticklabels=False)
                if bool(is_first_chunk):
                    try:
                        from pyphoplacecellanalysis.General.Model.Configs.LongShortDisplayConfig import PlottingHelpers
                        PlottingHelpers.helper_matplotlib_add_pseudo2D_marginal_labels(ax_raw, y_bin_labels=ctx_labels, enable_draw_decoder_colored_lines=False, should_use_ax_fraction_positioning=True,
                                                                                      additional_label_kwargs=dict(color=str(pseudo2d_label_color), fontsize=7.5, fontweight='bold', alpha=1.0))
                    except Exception:
                        for _yi, _lab in zip([0.5 * n_x_ref, 1.5 * n_x_ref, 2.5 * n_x_ref, 3.5 * n_x_ref], ctx_labels):
                            ax_raw.annotate(_lab, (0.01, _yi), xycoords=('axes fraction', 'data'), color=str(pseudo2d_label_color), fontsize=7.5, fontweight='bold', va='center', ha='left', zorder=40.0)
                        ## END for _yi, _lab in zip(...)...

                ax_raw.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
        if ax_marg is not None:
            ax_marg.set_facecolor('white')
            if (marg_chunk is not None) and (np.ndim(marg_chunk) == 2) and (int(marg_chunk.shape[1]) > 0):
                extent_ctx = (0.0, x1, 0.0, 4.0)
                ## Gray (not Oranges) so the 4-way row stays distinct from Blues/Reds dual-cmap:
                ax_marg.imshow(marg_chunk, origin='lower', aspect='auto', interpolation='nearest', cmap='gray', vmin=0.0, vmax=1.0, extent=extent_ctx)
                for yi in (1.0, 2.0, 3.0):
                    ax_marg.axhline(yi, color='black', linewidth=0.7, alpha=0.55, zorder=8.0)
                ## END for yi in (1.0, 2.0, 3.0)...

                ax_marg.set_ylim(0.0, 4.0)
                ax_marg.set_xlim(0.0, x1)
                cls._style_export_chunk_axis(ax_marg, is_first_chunk, is_last_chunk, ylabel='Context P\n(4-way)')
                if bool(is_first_chunk):
                    ax_marg.set_yticks([0.5, 1.5, 2.5, 3.5])
                    ax_marg.set_yticklabels(ctx_labels, fontsize=6.5, fontweight='bold')
                ax_marg.tick_params(axis='x', which='both', bottom=False, labelbottom=False)


    @classmethod
    def _save_rgba_chunks(cls, images: List[Any], out_path) -> None:
        from PIL import Image as PILImage
        if len(images) < 1:
            return
        combined = images[0] if (len(images) == 1) else None
        if combined is None:
            from pyphocorehelpers.plotting.media_output_helpers import horizontal_image_stack
            combined = horizontal_image_stack(images, padding=0)
        combined.convert('RGB').save(out_path, format='PNG', compress_level=4)


    @classmethod
    def _fig_to_pil(cls, fig) -> Any:
        import io
        import matplotlib.pyplot as plt
        from PIL import Image as PILImage
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=int(fig.dpi), facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close(fig)
        buf.seek(0)
        return PILImage.open(buf).convert('RGBA')


    @classmethod
    def _draw_full_height_delta_bar(cls, fig, axes_arr, delta_x_data: float, draw_label: bool = True) -> None:
        """Full-height black Δt bar with white halo (same style as ``*_pbe_4decoder_pseudo2D_concat.png``)."""
        from matplotlib.lines import Line2D
        import matplotlib.patheffects as pe

        axes = np.atleast_1d(axes_arr)
        if len(axes) < 1:
            return
        ax0 = axes[0]
        ax_last = axes[-1]
        fig.canvas.draw()
        x_fig = float(fig.transFigure.inverted().transform(ax0.transData.transform((float(delta_x_data), 0.0)))[0])
        y_top = float(ax0.get_position().y1)
        y_bot = float(ax_last.get_position().y0)
        delta_bar_line = Line2D([x_fig, x_fig], [y_bot, y_top], transform=fig.transFigure, color='#000000', linewidth=4.5, solid_capstyle='butt', zorder=100.0)
        delta_bar_line.set_path_effects([pe.withStroke(linewidth=7.5, foreground='white')])
        fig.add_artist(delta_bar_line)
        if bool(draw_label):
            fig.text(x_fig, y_top + 0.004, '\u0394t', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='white', bbox=dict(boxstyle='round,pad=0.20', facecolor='#000000', edgecolor='white', linewidth=0.9), zorder=110.0)


    @classmethod
    def _draw_epoch_underlabels(cls, ax, epoch_col0s, epoch_col1s, epoch_starts, epoch_ids, chunk_col0: int, chunk_col1: int, t_delta: Optional[float] = None, fontsize: float = 5.5, half_gap_bins: float = 1.6, y_axes_frac: float = -0.06) -> None:
        """Two vertical labels under each epoch column: ``delta_rel_start_t`` (left) and epoch ID (right); pair centered on column mid.

        ``delta_rel_start_t = start_t - t_delta`` when ``t_delta`` is finite; otherwise absolute ``start_t``. Gap is floored from font size in display pixels so rotated strings do not overlap.
        """
        n = int(min(len(epoch_col0s), len(epoch_col1s), len(epoch_starts), len(epoch_ids)))
        if n < 1:
            return
        has_t_delta: bool = (t_delta is not None) and np.isfinite(float(t_delta))
        t_offset: float = float(t_delta) if has_t_delta else 0.0
        fig = ax.figure
        try:
            fig.canvas.draw()
            bbox = ax.get_window_extent()
            x_left, x_right = ax.get_xlim()
            data_per_px = float(abs(x_right - x_left)) / float(max(bbox.width, 1.0))
            ## ~0.85×fontsize of horizontal separation between the two rotated strings:
            font_gap_bins = float(fontsize) * 0.85 * (float(fig.dpi) / 72.0) * data_per_px
        except Exception:
            font_gap_bins = float(half_gap_bins)
        dx_nominal = float(max(float(half_gap_bins), font_gap_bins))
        xform = ax.get_xaxis_transform()
        start_kw = dict(rotation=90, ha='center', va='top', fontsize=float(fontsize), clip_on=False, color='#333333', zorder=50.0)
        id_kw = dict(rotation=90, ha='center', va='top', fontsize=float(fontsize) + 0.5, fontweight='bold', clip_on=False, color='#111111', zorder=51.0)
        for i in range(n):
            x0 = float(epoch_col0s[i])
            x1 = float(epoch_col1s[i])
            if (x1 <= float(chunk_col0)) or (x0 >= float(chunk_col1)):
                continue
            mid = 0.5 * (x0 + x1)
            local_mid = mid - float(chunk_col0)
            width = max(x1 - x0, 1e-6)
            ## Keep the pair inside the column when possible; never collapse below ~0.55 bins:
            dx = float(max(0.55, min(dx_nominal, 0.42 * width)))
            start_t = epoch_starts[i]
            if np.isfinite(start_t):
                delta_rel_start_t = float(start_t) - t_offset
                time_txt = f'{delta_rel_start_t:+.1f}' if has_t_delta else f'{float(start_t):.1f}'
                ax.text(local_mid - dx, float(y_axes_frac), time_txt, transform=xform, **start_kw)
            ax.text(local_mid + dx, float(y_axes_frac), f'{int(epoch_ids[i])}', transform=xform, **id_kw)
        ## END for i in range(n)...


    @classmethod
    @function_attributes(short_name=None, tags=['spatial', 'subsequence', 'figure', 'outcome'], input_requires=[], output_provides=[], uses=['cls._concat_posterior_blocks', 'cls._concat_matrix_windows', 'cls._joint_windows', 'cls._draw_full_height_delta_bar', 'cls._draw_epoch_underlabels'], used_by=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-12-08 00:00', related_items=[])
    def save_outcome_concat_png(cls, spatial_df: pd.DataFrame, decoder_results: Dict[str, Any], decoder_names: List[str], out_path, px_per_bin: int = 10, gap_bins: int = 2, max_chunk_width_px: int = 30000, dpi: int = 120,
            t_delta: Optional[float] = None, parent_epoch_starts: Optional[NDArray] = None,
            pseudo2d_by_epoch: Optional[List[Optional[NDArray]]] = None, context_marginals_by_epoch: Optional[List[Optional[NDArray]]] = None, figsize_height: float = 21.5,
        ) -> Optional[str]:
        """Posterior concat that drops bins which are not inside a joint spatial subsequence.

        Optional ``pseudo2d_by_epoch`` / ``context_marginals_by_epoch`` add the same extra rows as ``*_pbe_4decoder_pseudo2D_concat.png`` (no cumulative context). When ``t_delta`` is finite, draws the full-height Δt bar at the pre/post-delta kept-epoch gap.
        """
        import os
        os.environ.setdefault('MPLBACKEND', 'Agg')
        import matplotlib
        matplotlib.use('Agg', force=False)
        import matplotlib.pyplot as plt
        from pathlib import Path

        if (spatial_df is None) or (len(spatial_df) < 1):
            return None
        names = [str(name) for name in decoder_names]
        epoch_blocks: List[Dict[str, NDArray]] = []
        included_epoch_idxs: List[int] = []
        included_epoch_starts: List[float] = []
        pseudo2d_cut_parts: List[Optional[NDArray]] = []
        context_cut_parts: List[Optional[NDArray]] = []
        for epoch_idx, epoch_df in spatial_df.groupby('epoch_idx', sort=True):
            windows = cls._joint_windows(epoch_df)
            if len(windows) < 1:
                continue
            posterior_by_decoder = {name: cls._posterior_matrix(decoder_results[name], int(epoch_idx)) for name in names if name in decoder_results}
            if len(posterior_by_decoder) < 1:
                continue
            epoch_blocks.append(cls._concat_posterior_blocks(posterior_by_decoder, list(posterior_by_decoder.keys()), windows, gap_bins=gap_bins))
            names = list(posterior_by_decoder.keys())
            ei = int(epoch_idx)
            included_epoch_idxs.append(ei)
            start_t = np.nan
            if parent_epoch_starts is not None:
                starts_in = np.asarray(parent_epoch_starts, dtype=float).reshape(-1)
                if (0 <= ei < len(starts_in)) and np.isfinite(starts_in[ei]):
                    start_t = float(starts_in[ei])
            if (not np.isfinite(start_t)) and ('parent_epoch_start' in epoch_df.columns):
                vals = pd.to_numeric(epoch_df['parent_epoch_start'], errors='coerce').to_numpy(dtype=float)
                finite_vals = vals[np.isfinite(vals)]
                if len(finite_vals) > 0:
                    start_t = float(finite_vals[0])
            included_epoch_starts.append(float(start_t))
            if (pseudo2d_by_epoch is not None) and (0 <= ei < len(pseudo2d_by_epoch)) and (pseudo2d_by_epoch[ei] is not None):
                pseudo2d_cut_parts.append(cls._concat_matrix_windows(np.asarray(pseudo2d_by_epoch[ei], dtype=float), windows, gap_bins=gap_bins))
            else:
                pseudo2d_cut_parts.append(None)
            if (context_marginals_by_epoch is not None) and (0 <= ei < len(context_marginals_by_epoch)) and (context_marginals_by_epoch[ei] is not None):
                context_cut_parts.append(cls._concat_matrix_windows(np.asarray(context_marginals_by_epoch[ei], dtype=float), windows, gap_bins=gap_bins))
            else:
                context_cut_parts.append(None)
        ## END for epoch_idx, epoch_df in spatial_df.groupby('epoch_idx', sort=True)...

        if len(epoch_blocks) < 1:
            return None
        stitched: Dict[str, NDArray] = {}
        between = int(max(gap_bins, 1))
        included_epoch_col0: List[int] = []
        included_epoch_col1: List[int] = []
        running_col: int = 0
        for name in names:
            parts: List[NDArray] = []
            for block_i, block in enumerate(epoch_blocks):
                mat = block.get(name, None)
                if (mat is None) or (mat.ndim != 2):
                    continue
                if (block_i > 0) and (len(parts) > 0):
                    parts.append(np.full((mat.shape[0], between), np.nan, dtype=float))
                parts.append(mat)
            ## END for block_i, block in enumerate(epoch_blocks)...

            if len(parts) > 0:
                stitched[name] = np.concatenate(parts, axis=1)
        ## END for name in names...

        ## Column spans for kept epochs (use first decoder's block widths; gaps match ``between``):
        for block_i, block in enumerate(epoch_blocks):
            mat0 = None
            for name in names:
                cand = block.get(name, None)
                if (cand is not None) and (cand.ndim == 2):
                    mat0 = cand
                    break
            ## END for name in names...

            if mat0 is None:
                continue
            if (len(included_epoch_col0) > 0) and (between > 0):
                running_col += int(between)
            epoch_col0 = int(running_col)
            running_col += int(mat0.shape[1])
            included_epoch_col0.append(int(epoch_col0))
            included_epoch_col1.append(int(running_col))
        ## END for block_i, block in enumerate(epoch_blocks)...

        if len(stitched) < 1:
            return None
        n_cols = int(max(mat.shape[1] for mat in stitched.values()))
        ## Stitch optional pseudo2D / context cut-outs with the same between-epoch gaps:
        stitched_pseudo2d: Optional[NDArray] = None
        stitched_context: Optional[NDArray] = None
        if any(p is not None for p in pseudo2d_cut_parts):
            n_p2_rows = 1
            for p2 in pseudo2d_cut_parts:
                if p2 is not None:
                    n_p2_rows = max(n_p2_rows, int(p2.shape[0]))
            ## END for p2 in pseudo2d_cut_parts...

            p2_parts: List[NDArray] = []
            for block_i, p2 in enumerate(pseudo2d_cut_parts):
                if p2 is None:
                    n_w = int(included_epoch_col1[block_i] - included_epoch_col0[block_i]) if (block_i < len(included_epoch_col0)) else 1
                    p2 = np.full((n_p2_rows, max(n_w, 1)), np.nan, dtype=float)
                elif int(p2.shape[0]) != n_p2_rows:
                    pad = np.full((n_p2_rows, int(p2.shape[1])), np.nan, dtype=float)
                    pad[:min(n_p2_rows, int(p2.shape[0])), :] = p2[:min(n_p2_rows, int(p2.shape[0])), :]
                    p2 = pad
                if (block_i > 0) and (between > 0) and (len(p2_parts) > 0):
                    p2_parts.append(np.full((n_p2_rows, between), np.nan, dtype=float))
                p2_parts.append(p2)
            ## END for block_i, p2 in enumerate(pseudo2d_cut_parts)...

            stitched_pseudo2d = np.concatenate(p2_parts, axis=1) if len(p2_parts) > 0 else None
        if any(c is not None for c in context_cut_parts):
            ctx_parts: List[NDArray] = []
            for block_i, ctx in enumerate(context_cut_parts):
                if ctx is None:
                    n_w = int(included_epoch_col1[block_i] - included_epoch_col0[block_i]) if (block_i < len(included_epoch_col0)) else 1
                    ctx = np.full((4, max(n_w, 1)), np.nan, dtype=float)
                if ctx.ndim == 1:
                    ctx = ctx.reshape(-1, 1)
                if ctx.shape[0] != 4 and ctx.shape[1] == 4:
                    ctx = ctx.T
                if int(ctx.shape[0]) != 4:
                    pad = np.full((4, int(ctx.shape[1])), np.nan, dtype=float)
                    pad[:min(4, int(ctx.shape[0])), :] = ctx[:min(4, int(ctx.shape[0])), :]
                    ctx = pad
                if (block_i > 0) and (between > 0) and (len(ctx_parts) > 0):
                    ctx_parts.append(np.full((4, between), np.nan, dtype=float))
                ctx_parts.append(ctx)
            ## END for block_i, ctx in enumerate(context_cut_parts)...

            stitched_context = np.concatenate(ctx_parts, axis=1) if len(ctx_parts) > 0 else None
        ## Map wall-clock ``t_delta`` into cut-out column x (midpoint of pre/post-Δ kept-epoch gap):
        plot_delta_col: Optional[float] = None
        has_t_delta: bool = (t_delta is not None) and np.isfinite(float(t_delta))
        n_included: int = int(min(len(included_epoch_idxs), len(included_epoch_col0), len(included_epoch_starts)))
        if has_t_delta and (n_included > 0):
            starts_arr = np.asarray(included_epoch_starts[:n_included], dtype=float)
            if np.any(np.isfinite(starts_arr)):
                first_post_local: Optional[int] = None
                for li, st in enumerate(starts_arr):
                    if np.isfinite(st) and (float(st) >= float(t_delta)):
                        first_post_local = int(li)
                        break
                ## END for li, st in enumerate(starts_arr)...

                if first_post_local is None:
                    first_post_local = int(n_included)
                if first_post_local <= 0:
                    plot_delta_col = float(included_epoch_col0[0])
                elif first_post_local >= n_included:
                    plot_delta_col = float(included_epoch_col1[-1] - 1) if (included_epoch_col1[-1] > included_epoch_col0[-1]) else float(included_epoch_col0[-1])
                else:
                    plot_delta_col = 0.5 * (float(included_epoch_col1[first_post_local - 1]) + float(included_epoch_col0[first_post_local]))

        chunk_cols = int(max(20, int(max_chunk_width_px) // int(max(px_per_bin, 1))))
        chunk_ranges: List[Tuple[int, int]] = []
        col0 = 0
        while col0 < n_cols:
            col1 = int(min(n_cols, col0 + chunk_cols))
            chunk_ranges.append((col0, col1))
            col0 = col1
        ## END while col0 < n_cols...

        if (plot_delta_col is not None) and (len(chunk_ranges) > 1):
            for seam_k in range(1, len(chunk_ranges)):
                prev_c0, prev_c1 = chunk_ranges[seam_k - 1]
                curr_c0, curr_c1 = chunk_ranges[seam_k]
                if abs(float(curr_c0) - float(plot_delta_col)) > 1.5:
                    continue
                if (curr_c1 > (curr_c0 + 1)):
                    chunk_ranges[seam_k - 1] = (prev_c0, curr_c0 + 1)
                    chunk_ranges[seam_k] = (curr_c0 + 1, curr_c1)
                elif (prev_c1 > (prev_c0 + 1)):
                    chunk_ranges[seam_k - 1] = (prev_c0, prev_c1 - 1)
                    chunk_ranges[seam_k] = (prev_c1 - 1, curr_c1)
            ## END for seam_k in range(1, len(chunk_ranges))...

        n_chunks: int = int(len(chunk_ranges))
        has_pseudo2d: bool = stitched_pseudo2d is not None
        has_context: bool = stitched_context is not None
        images = []
        for chunk_i, (col0, col1) in enumerate(chunk_ranges):
            n_show = int(col1 - col0)
            is_first_chunk: bool = (int(chunk_i) == 0)
            is_last_chunk: bool = (int(chunk_i) == (n_chunks - 1))
            data_w_in: float = (n_show * float(px_per_bin)) / float(max(dpi, 1))
            fig, axes_arr = cls._make_vertical_export_figure(len(names), has_pseudo2d, has_context, data_w_in, int(dpi), figsize_height=float(figsize_height), is_first_chunk=is_first_chunk, is_last_chunk=is_last_chunk)
            ## Top→bottom matches main concat / pseudo2D origin='lower' (long_LR at bottom):
            display_names_top_to_bottom: List[str] = list(reversed(names))
            for ax_i, name in enumerate(display_names_top_to_bottom):
                ax = axes_arr[ax_i]
                ax.set_facecolor('black')
                mat = stitched[name][:, col0:col1]
                n_pos = int(mat.shape[0]) if (mat.ndim == 2) else 1
                ax.imshow(mat, origin='lower', aspect='auto', interpolation='nearest', cmap='viridis', vmin=0.0, extent=(0.0, float(n_show), 0.0, float(n_pos)))
                ax.set_ylim(0.0, float(max(n_pos, 1)))
                ax.set_xlim(0.0, float(n_show))
                cls._style_export_chunk_axis(ax, is_first_chunk, is_last_chunk, ylabel=str(name))
                ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            ## END for ax_i, name in enumerate(display_names_top_to_bottom)...

            row_i = int(len(names))
            ax_raw = axes_arr[row_i] if has_pseudo2d else None
            raw_chunk = stitched_pseudo2d[:, col0:min(col1, stitched_pseudo2d.shape[1])] if has_pseudo2d else None
            if has_pseudo2d:
                row_i += 1
            ax_marg = axes_arr[row_i] if has_context else None
            marg_chunk = stitched_context[:, col0:min(col1, stitched_context.shape[1])] if has_context else None
            cls._draw_pseudo2d_context_export_rows(ax_raw, ax_marg, raw_chunk, marg_chunk, n_show, is_first_chunk, is_last_chunk, member_mask=None, pseudo2d_mode='viridis', pseudo2d_seam_color='white', pseudo2d_label_color='white')
            axes_arr[-1].set_xlabel('kept time bins (non-subsequence bins removed)', labelpad=36)
            if is_first_chunk:
                fig.text(0.01, 0.981, 'Spatial subsequences (non-member bins cut out)', ha='left', va='bottom', fontsize=10, fontweight='bold')
            cls._draw_epoch_underlabels(axes_arr[-1], included_epoch_col0[:n_included], included_epoch_col1[:n_included], included_epoch_starts[:n_included], included_epoch_idxs[:n_included], chunk_col0=int(col0), chunk_col1=int(col1), t_delta=t_delta)
            if (plot_delta_col is not None) and (float(col0) <= float(plot_delta_col) <= float(col1)):
                local_x = float(plot_delta_col) - float(col0)
                draw_label = (float(col0) < float(plot_delta_col) < float(col1)) or (n_chunks == 1)
                cls._draw_full_height_delta_bar(fig, axes_arr, delta_x_data=local_x, draw_label=bool(draw_label))
            images.append(cls._fig_to_pil(fig))
        ## END for chunk_i, (col0, col1) in enumerate(chunk_ranges)...

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cls._save_rgba_chunks(images, out_path)
        return str(out_path)


    @classmethod
    @function_attributes(short_name=None, tags=['spatial', 'subsequence', 'figure', 'dual-cmap', 'full-timeline'], input_requires=[], output_provides=[], uses=['cls._member_bin_mask', 'cls._imshow_dual_cmap', 'cls._posterior_matrix', 'cls._draw_full_height_delta_bar', 'cls._draw_epoch_underlabels', 'cls._stitch_epoch_mats'], used_by=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-12-08 19:55', related_items=[])
    def save_full_timeline_dual_cmap_png(cls, spatial_df: pd.DataFrame, decoder_results: Dict[str, Any], decoder_names: List[str], out_path,
    px_per_bin: int = 10, gap_bins: int = 2, max_chunk_width_px: int = 30000, dpi: int = 120,
    cmap_member: str = 'Blues', cmap_remainder: str = 'Reds', per_decoder_member_mask: bool = False, title: Optional[str] = None,
    t_delta: Optional[float] = None, parent_epoch_starts: Optional[NDArray] = None,
    pseudo2d_by_epoch: Optional[List[Optional[NDArray]]] = None, context_marginals_by_epoch: Optional[List[Optional[NDArray]]] = None, figsize_height: float = 21.5,
    extra_row_ratios: Optional[List[float]] = None, extra_rows_draw_fn: Optional[Callable] = None) -> Optional[str]:
        """Full-timeline concat keeping every parent-PBE time bin. Blues mark member columns; Reds mark the remainder.

        ``per_decoder_member_mask=False`` (default) uses the joint-window union on every row. ``True`` colors each decoder only from its own ``start_bin``/``end_bin`` runs. ``title=None`` keeps the spatial-subsequence title.
        Optional ``pseudo2d_by_epoch`` / ``context_marginals_by_epoch`` add main-concat-style extra rows (no cumulative context); pseudo2D uses the same Blues/Reds dual-cmap mask. When ``t_delta`` is finite, draws the full-height Δt bar.
        ``extra_row_ratios`` adds rows under the context row; per chunk ``extra_rows_draw_fn(extra_axes, ax_marg, col0, col1, included_epoch_idxs, included_epoch_col0, included_epoch_col1, is_first_chunk, is_last_chunk)``
        draws them (chunk-local x = stitched column - ``col0``). Epoch under-labels go on the last row.
        """
        import os
        os.environ.setdefault('MPLBACKEND', 'Agg')
        import matplotlib
        matplotlib.use('Agg', force=False)
        import matplotlib.pyplot as plt
        from pathlib import Path

        names = [str(name) for name in decoder_names if name in decoder_results]
        if len(names) < 1:
            return None
        n_epochs = 0
        for a_name in names:
            dec_res = decoder_results[a_name]
            mats = getattr(dec_res, 'p_x_given_n_list', None)
            if mats is not None:
                n_epochs = max(n_epochs, int(len(mats)))
            n_filt = getattr(dec_res, 'num_filter_epochs', None)
            if n_filt is not None:
                n_epochs = max(n_epochs, int(n_filt))
        ## END for a_name in names...

        if n_epochs < 1:
            return None
        spatial_by_epoch: Dict[int, pd.DataFrame] = {}
        if (spatial_df is not None) and (len(spatial_df) > 0) and ('epoch_idx' in spatial_df.columns):
            for epoch_idx, epoch_df in spatial_df.groupby('epoch_idx', sort=True):
                spatial_by_epoch[int(epoch_idx)] = epoch_df
            ## END for epoch_idx, epoch_df in spatial_df.groupby('epoch_idx', sort=True)...

        ## Resolve per-epoch wall-clock starts for Δt placement (prefer explicit array; else spatial_df):
        epoch_start_t = np.full((int(n_epochs),), np.nan, dtype=float)
        if parent_epoch_starts is not None:
            starts_in = np.asarray(parent_epoch_starts, dtype=float).reshape(-1)
            n_copy = int(min(len(starts_in), int(n_epochs)))
            if n_copy > 0:
                epoch_start_t[:n_copy] = starts_in[:n_copy]
        elif (spatial_df is not None) and (len(spatial_df) > 0) and ('parent_epoch_start' in spatial_df.columns) and ('epoch_idx' in spatial_df.columns):
            for epoch_idx, epoch_df in spatial_df.groupby('epoch_idx', sort=True):
                ei = int(epoch_idx)
                if (ei < 0) or (ei >= int(n_epochs)):
                    continue
                vals = pd.to_numeric(epoch_df['parent_epoch_start'], errors='coerce').to_numpy(dtype=float)
                finite_vals = vals[np.isfinite(vals)]
                if len(finite_vals) > 0:
                    epoch_start_t[ei] = float(finite_vals[0])
            ## END for epoch_idx, epoch_df in spatial_df.groupby('epoch_idx', sort=True)...

        between = int(max(0, gap_bins))
        use_per_decoder_mask = bool(per_decoder_member_mask)
        stitched_parts: Dict[str, List[NDArray]] = {name: [] for name in names}
        stitched_masks: Dict[str, List[NDArray]] = {name: [] for name in names}
        included_epoch_idxs: List[int] = []
        included_epoch_col0: List[int] = []
        included_epoch_col1: List[int] = []
        pseudo2d_parts: List[NDArray] = []
        context_parts: List[NDArray] = []
        union_mask_parts: List[NDArray] = []
        running_col: int = 0
        n_p2_rows: int = 4
        for epoch_idx in range(n_epochs):
            posterior_by_decoder: Dict[str, NDArray] = {}
            n_t = None
            for name in names:
                mat = cls._posterior_matrix(decoder_results[name], int(epoch_idx))
                if (mat.ndim != 2) or (mat.shape[1] < 1):
                    continue
                if n_t is None:
                    n_t = int(mat.shape[1])
                if int(mat.shape[1]) != int(n_t):
                    continue
                posterior_by_decoder[name] = mat
            ## END for name in names...

            if (n_t is None) or (len(posterior_by_decoder) < 1):
                continue
            epoch_df = spatial_by_epoch.get(int(epoch_idx), cls._empty_spatial_df())
            if use_per_decoder_mask:
                masks_by_name = {name: cls._member_bin_mask(epoch_df, int(n_t), decoder_name=name) for name in names}
            else:
                shared_mask = cls._member_bin_mask(epoch_df, int(n_t))
                masks_by_name = {name: shared_mask for name in names}
            if (len(included_epoch_idxs) > 0) and (between > 0):
                running_col += int(between)
            epoch_col0 = int(running_col)
            union_mask = np.zeros((int(n_t),), dtype=bool)
            for name in names:
                mat = posterior_by_decoder.get(name, None)
                if mat is None:
                    mat = np.full((1, int(n_t)), np.nan, dtype=float)
                parts = stitched_parts[name]
                mask_parts = stitched_masks[name]
                if (len(parts) > 0) and (between > 0):
                    parts.append(np.full((mat.shape[0], between), np.nan, dtype=float))
                    mask_parts.append(np.zeros((between,), dtype=bool))
                parts.append(mat)
                m_i = np.asarray(masks_by_name[name], dtype=bool).reshape(-1)
                if len(m_i) < int(n_t):
                    m_i = np.concatenate([m_i, np.zeros((int(n_t) - len(m_i),), dtype=bool)])
                else:
                    m_i = m_i[:int(n_t)]
                mask_parts.append(m_i)
                union_mask |= m_i
            ## END for name in names...

            if (len(pseudo2d_parts) > 0) and (between > 0):
                pseudo2d_parts.append(np.full((n_p2_rows, between), np.nan, dtype=float))
                context_parts.append(np.full((4, between), np.nan, dtype=float))
                union_mask_parts.append(np.zeros((between,), dtype=bool))
            p2 = None
            if (pseudo2d_by_epoch is not None) and (0 <= int(epoch_idx) < len(pseudo2d_by_epoch)) and (pseudo2d_by_epoch[int(epoch_idx)] is not None):
                p2 = np.asarray(pseudo2d_by_epoch[int(epoch_idx)], dtype=float)
                if p2.ndim != 2:
                    p2 = None
            if p2 is None:
                p2 = np.full((n_p2_rows, int(n_t)), np.nan, dtype=float)
            else:
                n_p2_rows = max(n_p2_rows, int(p2.shape[0]))
                if int(p2.shape[1]) < int(n_t):
                    p2 = np.concatenate([p2, np.full((p2.shape[0], int(n_t) - int(p2.shape[1])), np.nan, dtype=float)], axis=1)
                elif int(p2.shape[1]) > int(n_t):
                    p2 = p2[:, :int(n_t)]
                if int(p2.shape[0]) != n_p2_rows:
                    pad = np.full((n_p2_rows, int(n_t)), np.nan, dtype=float)
                    pad[:min(n_p2_rows, int(p2.shape[0])), :] = p2[:min(n_p2_rows, int(p2.shape[0])), :]
                    p2 = pad
            pseudo2d_parts.append(p2)
            ctx = None
            if (context_marginals_by_epoch is not None) and (0 <= int(epoch_idx) < len(context_marginals_by_epoch)) and (context_marginals_by_epoch[int(epoch_idx)] is not None):
                ctx = np.asarray(context_marginals_by_epoch[int(epoch_idx)], dtype=float)
                if ctx.ndim == 1:
                    ctx = ctx.reshape(-1, 1)
                if ctx.ndim == 2 and ctx.shape[0] != 4 and ctx.shape[1] == 4:
                    ctx = ctx.T
            if (ctx is None) or (ctx.ndim != 2):
                ctx = np.full((4, int(n_t)), np.nan, dtype=float)
            else:
                if int(ctx.shape[0]) != 4:
                    pad = np.full((4, int(ctx.shape[1])), np.nan, dtype=float)
                    pad[:min(4, int(ctx.shape[0])), :] = ctx[:min(4, int(ctx.shape[0])), :]
                    ctx = pad
                if int(ctx.shape[1]) < int(n_t):
                    ctx = np.concatenate([ctx, np.full((4, int(n_t) - int(ctx.shape[1])), np.nan, dtype=float)], axis=1)
                elif int(ctx.shape[1]) > int(n_t):
                    ctx = ctx[:, :int(n_t)]
            context_parts.append(ctx)
            union_mask_parts.append(union_mask)
            running_col += int(n_t)
            included_epoch_idxs.append(int(epoch_idx))
            included_epoch_col0.append(int(epoch_col0))
            included_epoch_col1.append(int(running_col))
        ## END for epoch_idx in range(n_epochs)...

        stitched_mats: Dict[str, NDArray] = {}
        combined_masks: Dict[str, NDArray] = {}
        for name in names:
            parts = stitched_parts[name]
            mask_parts = stitched_masks[name]
            if (len(parts) < 1) or (len(mask_parts) < 1):
                continue
            stitched_mats[name] = np.concatenate(parts, axis=1)
            combined_masks[name] = np.concatenate(mask_parts, axis=0)
        ## END for name in names...

        if len(stitched_mats) < 1:
            return None
        names = list(stitched_mats.keys())
        n_cols = int(max(mat.shape[1] for mat in stitched_mats.values()))
        for name in names:
            combined_mask = combined_masks[name]
            if len(combined_mask) == n_cols:
                continue
            if len(combined_mask) < n_cols:
                combined_masks[name] = np.concatenate([combined_mask, np.zeros((n_cols - len(combined_mask),), dtype=bool)])
            else:
                combined_masks[name] = combined_mask[:n_cols]
        ## END for name in names...

        stitched_pseudo2d: Optional[NDArray] = None
        stitched_context: Optional[NDArray] = None
        union_member_mask: Optional[NDArray] = None
        if (pseudo2d_by_epoch is not None) and (len(pseudo2d_parts) > 0):
            ## Re-pad parts to final n_p2_rows:
            fixed_p2: List[NDArray] = []
            for part in pseudo2d_parts:
                if int(part.shape[0]) == n_p2_rows:
                    fixed_p2.append(part)
                    continue
                pad = np.full((n_p2_rows, int(part.shape[1])), np.nan, dtype=float)
                pad[:min(n_p2_rows, int(part.shape[0])), :] = part[:min(n_p2_rows, int(part.shape[0])), :]
                fixed_p2.append(pad)
            ## END for part in pseudo2d_parts...

            stitched_pseudo2d = np.concatenate(fixed_p2, axis=1)
            if int(stitched_pseudo2d.shape[1]) < n_cols:
                stitched_pseudo2d = np.concatenate([stitched_pseudo2d, np.full((n_p2_rows, n_cols - int(stitched_pseudo2d.shape[1])), np.nan, dtype=float)], axis=1)
            elif int(stitched_pseudo2d.shape[1]) > n_cols:
                stitched_pseudo2d = stitched_pseudo2d[:, :n_cols]
        if (context_marginals_by_epoch is not None) and (len(context_parts) > 0):
            stitched_context = np.concatenate(context_parts, axis=1)
            if int(stitched_context.shape[1]) < n_cols:
                stitched_context = np.concatenate([stitched_context, np.full((4, n_cols - int(stitched_context.shape[1])), np.nan, dtype=float)], axis=1)
            elif int(stitched_context.shape[1]) > n_cols:
                stitched_context = stitched_context[:, :n_cols]
        if len(union_mask_parts) > 0:
            union_member_mask = np.concatenate(union_mask_parts, axis=0)
            if len(union_member_mask) < n_cols:
                union_member_mask = np.concatenate([union_member_mask, np.zeros((n_cols - len(union_member_mask),), dtype=bool)])
            elif len(union_member_mask) > n_cols:
                union_member_mask = union_member_mask[:n_cols]

        ## Map wall-clock ``t_delta`` into stitched column x (midpoint of pre/post-Δ gap):
        plot_delta_col: Optional[float] = None
        has_t_delta: bool = (t_delta is not None) and np.isfinite(float(t_delta))
        n_included: int = int(len(included_epoch_idxs))
        if has_t_delta and (n_included > 0):
            included_starts = np.asarray([epoch_start_t[int(ei)] if (0 <= int(ei) < len(epoch_start_t)) else np.nan for ei in included_epoch_idxs], dtype=float)
            if np.any(np.isfinite(included_starts)):
                first_post_local: Optional[int] = None
                for li, st in enumerate(included_starts):
                    if np.isfinite(st) and (float(st) >= float(t_delta)):
                        first_post_local = int(li)
                        break
                ## END for li, st in enumerate(included_starts)...

                if first_post_local is None:
                    ## No included epoch starts at/after Δt → place bar after the last included column:
                    first_post_local = int(n_included)
                if first_post_local <= 0:
                    plot_delta_col = float(included_epoch_col0[0])
                elif first_post_local >= n_included:
                    plot_delta_col = float(included_epoch_col1[-1] - 1) if (included_epoch_col1[-1] > included_epoch_col0[-1]) else float(included_epoch_col0[-1])
                else:
                    plot_delta_col = 0.5 * (float(included_epoch_col1[first_post_local - 1]) + float(included_epoch_col0[first_post_local]))

        fig_title = str(title) if (title is not None) else f'Spatial subsequences dual-cmap ({cmap_member}=member, {cmap_remainder}=remainder)'
        chunk_cols = int(max(20, int(max_chunk_width_px) // int(max(px_per_bin, 1))))
        ## Build chunk ranges; nudge seams off Δt when possible (same intent as main PBE concat):
        chunk_ranges: List[Tuple[int, int]] = []
        col0 = 0
        while col0 < n_cols:
            col1 = int(min(n_cols, col0 + chunk_cols))
            chunk_ranges.append((col0, col1))
            col0 = col1
        ## END while col0 < n_cols...

        if (plot_delta_col is not None) and (len(chunk_ranges) > 1):
            for seam_k in range(1, len(chunk_ranges)):
                prev_c0, prev_c1 = chunk_ranges[seam_k - 1]
                curr_c0, curr_c1 = chunk_ranges[seam_k]
                if abs(float(curr_c0) - float(plot_delta_col)) > 1.5:
                    continue
                ## Prefer extending previous chunk one bin past Δt:
                if (curr_c1 > (curr_c0 + 1)):
                    chunk_ranges[seam_k - 1] = (prev_c0, curr_c0 + 1)
                    chunk_ranges[seam_k] = (curr_c0 + 1, curr_c1)
                elif (prev_c1 > (prev_c0 + 1)):
                    chunk_ranges[seam_k - 1] = (prev_c0, prev_c1 - 1)
                    chunk_ranges[seam_k] = (prev_c1 - 1, curr_c1)
            ## END for seam_k in range(1, len(chunk_ranges))...

        n_chunks: int = int(len(chunk_ranges))
        underlabel_starts = [float(epoch_start_t[int(ei)]) if (0 <= int(ei) < len(epoch_start_t)) else np.nan for ei in included_epoch_idxs]
        has_pseudo2d: bool = stitched_pseudo2d is not None
        has_context: bool = stitched_context is not None
        images = []
        for chunk_i, (col0, col1) in enumerate(chunk_ranges):
            n_show = int(col1 - col0)
            is_first_chunk: bool = (int(chunk_i) == 0)
            is_last_chunk: bool = (int(chunk_i) == (n_chunks - 1))
            data_w_in: float = (n_show * float(px_per_bin)) / float(max(dpi, 1))
            fig, axes_arr = cls._make_vertical_export_figure(len(names), has_pseudo2d, has_context, data_w_in, int(dpi), figsize_height=float(figsize_height), is_first_chunk=is_first_chunk, is_last_chunk=is_last_chunk, extra_row_ratios=extra_row_ratios)
            ## Top→bottom matches main concat / pseudo2D origin='lower' (long_LR at bottom):
            display_names_top_to_bottom: List[str] = list(reversed(names))
            for ax_i, name in enumerate(display_names_top_to_bottom):
                ax = axes_arr[ax_i]
                ax.set_facecolor('white')
                mat = stitched_mats[name][:, col0:col1]
                chunk_mask = combined_masks[name][col0:col1]
                n_pos = int(mat.shape[0]) if (mat.ndim == 2) else 1
                cls._imshow_dual_cmap(ax, mat, chunk_mask, cmap_member=str(cmap_member), cmap_remainder=str(cmap_remainder), vmin=0.0, vmax=None, extent=(0.0, float(n_show), 0.0, float(n_pos)))
                ax.set_ylim(0.0, float(max(n_pos, 1)))
                ax.set_xlim(0.0, float(n_show))
                cls._style_export_chunk_axis(ax, is_first_chunk, is_last_chunk, ylabel=str(name))
                ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            ## END for ax_i, name in enumerate(display_names_top_to_bottom)...

            row_i = int(len(names))
            chunk_union = union_member_mask[col0:col1] if (union_member_mask is not None) else np.zeros((n_show,), dtype=bool)
            ax_raw = axes_arr[row_i] if has_pseudo2d else None
            raw_chunk = stitched_pseudo2d[:, col0:col1] if has_pseudo2d else None
            if has_pseudo2d:
                row_i += 1
            ax_marg = axes_arr[row_i] if has_context else None
            marg_chunk = stitched_context[:, col0:col1] if has_context else None
            cls._draw_pseudo2d_context_export_rows(ax_raw, ax_marg, raw_chunk, marg_chunk, n_show, is_first_chunk, is_last_chunk, member_mask=chunk_union, pseudo2d_mode='dual', cmap_member=str(cmap_member), cmap_remainder=str(cmap_remainder))
            n_base_rows: int = int(len(names)) + int(has_pseudo2d) + int(has_context)
            extra_axes = list(axes_arr[n_base_rows:])
            if (extra_rows_draw_fn is not None) and (len(extra_axes) > 0):
                for extra_ax in extra_axes:
                    extra_ax.set_xlim(0.0, float(n_show))
                ## END for extra_ax in extra_axes...
                extra_rows_draw_fn(extra_axes, ax_marg, int(col0), int(col1), list(included_epoch_idxs), list(included_epoch_col0), list(included_epoch_col1), bool(is_first_chunk), bool(is_last_chunk))
            axes_arr[-1].set_xlabel('time bins (all parent PBE bins kept)', labelpad=36)
            if is_first_chunk:
                fig.text(0.01, 0.981, fig_title, ha='left', va='bottom', fontsize=10, fontweight='bold')
            cls._draw_epoch_underlabels(axes_arr[-1], included_epoch_col0, included_epoch_col1, underlabel_starts, included_epoch_idxs, chunk_col0=int(col0), chunk_col1=int(col1), t_delta=t_delta)
            if (plot_delta_col is not None) and (float(col0) <= float(plot_delta_col) <= float(col1)):
                local_x = float(plot_delta_col) - float(col0)
                draw_label = (float(col0) < float(plot_delta_col) < float(col1)) or (n_chunks == 1)
                cls._draw_full_height_delta_bar(fig, axes_arr, delta_x_data=local_x, draw_label=bool(draw_label))
            images.append(cls._fig_to_pil(fig))
        ## END for chunk_i, (col0, col1) in enumerate(chunk_ranges)...

        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cls._save_rgba_chunks(images, out_path)
        return str(out_path)


    @classmethod
    @function_attributes(short_name=None, tags=['spatial', 'subsequence', 'figure', 'dual-cmap', 'full-timeline', 'compare', 'v2'], input_requires=[], output_provides=[], uses=['cls.save_full_timeline_dual_cmap_png', 'cls._member_bin_mask'], used_by=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-12-10 16:45', related_items=['cls.compare_algorithm_outputs'])
    def save_v1_v2_comparison_dual_cmap_png(cls, v1_spatial_df: Optional[pd.DataFrame], v2_spatial_df: Optional[pd.DataFrame], decoder_results: Dict[str, Any], decoder_names: List[str], out_path, comparison_row_ratio: float = 1.6, title: Optional[str] = None, **dual_cmap_kwargs) -> Optional[str]:
        """Full-timeline dual-cmap of the v2 per-decoder runs (Blues = v2 member, Reds = remainder) plus one comparison row under the context row.

        The comparison row has one band per decoder (long_LR at the bottom, as in the posterior rows). Each bin is orange = v1 only, green = v2 only, purple = both, white = neither,
        from each table's per-decoder ``start_bin``..``end_bin`` windows. Remaining kwargs go to ``save_full_timeline_dual_cmap_png``.
        """
        from matplotlib.colors import to_rgb
        from matplotlib.patches import Patch

        names = [str(name) for name in decoder_names if name in decoder_results]
        if len(names) < 1:
            return None
        category_colors: Dict[int, str] = {1: '#E69F00', 2: '#009E73', 3: '#7B3294'}  # 1 = v1 only, 2 = v2 only, 3 = both
        category_labels: Dict[int, str] = {1: 'v1 only', 2: 'v2 only', 3: 'both'}

        def _subfn_by_epoch(a_df: Optional[pd.DataFrame]) -> Dict[int, pd.DataFrame]:
            if (a_df is None) or (len(a_df) < 1) or ('epoch_idx' not in a_df.columns):
                return {}
            return {int(epoch_idx): epoch_df for epoch_idx, epoch_df in a_df.groupby('epoch_idx', sort=True)}

        v1_by_epoch = _subfn_by_epoch(v1_spatial_df)
        v2_by_epoch = _subfn_by_epoch(v2_spatial_df)
        empty_df = cls._empty_spatial_df()

        def _subfn_draw_comparison_rows(extra_axes, ax_marg, col0, col1, included_epoch_idxs, included_epoch_col0, included_epoch_col1, is_first_chunk, is_last_chunk):
            ax = extra_axes[0]
            n_show = int(max(int(col1) - int(col0), 1))
            rgb = np.ones((len(names), n_show, 3), dtype=float)
            for epoch_idx, e_col0, e_col1 in zip(included_epoch_idxs, included_epoch_col0, included_epoch_col1):
                lo = int(max(int(e_col0), int(col0)))
                hi = int(min(int(e_col1), int(col1)))
                if hi <= lo:
                    continue
                n_t = int(e_col1) - int(e_col0)
                for row_i, name in enumerate(names):
                    m1 = cls._member_bin_mask(v1_by_epoch.get(int(epoch_idx), empty_df), n_t, decoder_name=name)
                    m2 = cls._member_bin_mask(v2_by_epoch.get(int(epoch_idx), empty_df), n_t, decoder_name=name)
                    seg = (m1.astype(int) + (2 * m2.astype(int)))[(lo - int(e_col0)):(hi - int(e_col0))]
                    row_view = rgb[row_i, (lo - int(col0)):(hi - int(col0))]
                    for code, color in category_colors.items():
                        row_view[seg == code] = to_rgb(color)
                    ## END for code, color in category_colors.items()...
                ## END for row_i, name in enumerate(names)...
            ## END for epoch_idx, e_col0, e_col1 in zip(...)...

            ax.imshow(rgb, origin='lower', aspect='auto', interpolation='nearest', extent=(0.0, float(n_show), 0.0, float(len(names))))
            ax.set_xlim(0.0, float(n_show))
            ax.set_ylim(0.0, float(len(names)))
            for k in range(1, len(names)):
                ax.axhline(float(k), color='black', linewidth=0.6)
            ## END for k in range(1, len(names))...

            ax.set_yticks(np.arange(len(names), dtype=float) + 0.5)
            ax.set_yticklabels(names, fontsize=6)
            cls._style_export_chunk_axis(ax, is_first_chunk, is_last_chunk, ylabel='v1 vs v2')
            ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            if bool(is_first_chunk):
                ax.legend(handles=[Patch(facecolor=category_colors[k], edgecolor='black', label=category_labels[k]) for k in (1, 2, 3)], loc='lower left', bbox_to_anchor=(0.0, 1.0), fontsize=6, ncol=3, framealpha=0.9, borderaxespad=0.1)

        fig_title = str(title) if (title is not None) else 'Spatial subsequences v1 vs v2 (posterior rows: Blues = v2 run, Reds = remainder; bottom row: orange = v1 only, green = v2 only, purple = both)'
        return cls.save_full_timeline_dual_cmap_png(spatial_df=v2_spatial_df, decoder_results=decoder_results, decoder_names=list(names), out_path=out_path, per_decoder_member_mask=True, title=fig_title,
            extra_row_ratios=[float(comparison_row_ratio)], extra_rows_draw_fn=_subfn_draw_comparison_rows, **dual_cmap_kwargs)


    @classmethod
    @function_attributes(short_name=None, tags=['spatial', 'subsequence', 'figure', 'explainer'], input_requires=[], output_provides=[], uses=['cls.extract_spatial_subsequences', 'cls._joint_windows', 'cls._concat_posterior_blocks'], used_by=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-12-08 00:00', related_items=[])
    def save_steps_png(cls, posterior_by_decoder: Dict[str, NDArray], x_edges_by_decoder: Dict[str, NDArray], time_bin_edges: NDArray,
    parent_epoch_start: float, parent_epoch_stop: float, epoch_idx: int, out_path,
    same_thresh_cm: float = 10.7, max_ignore_bins: int = 2, max_jump_distance_cm: float = 60.0,
    max_stationary_bins: int = 4, min_moving_bins: int = 3, max_bridge_bins: int = 2,
    decoder_track_length_by_decoder: Optional[Dict[str, float]] = None, position_like_score_cutoff: Optional[float] = None,
    w_sharpness: float = 0.4, w_locality: float = 0.6, sigma_tolerated_track_length_percent: Optional[float] = None, noise_threshold_percent: float = 0.02,
    pli_score_stack_fn: Optional[Callable] = None, dpi: int = 120,
    algorithm: str = 'v1', spike_count_by_decoder: Optional[Dict[str, NDArray]] = None, mass_share_by_decoder: Optional[Dict[str, NDArray]] = None, **v2_kwargs) -> Optional[str]:
        """Step-by-step figure for one epoch: raw posteriors, PLI, MAP, joint cuts, then the cut-out result. ``algorithm`` / v2 inputs are forwarded to ``extract_spatial_subsequences``."""
        import os
        os.environ.setdefault('MPLBACKEND', 'Agg')
        import matplotlib
        matplotlib.use('Agg', force=False)
        import matplotlib.pyplot as plt
        from pathlib import Path
        from matplotlib.gridspec import GridSpec

        spatial_df, debug = cls.extract_spatial_subsequences(posterior_by_decoder, x_edges_by_decoder, time_bin_edges, parent_epoch_start=parent_epoch_start, parent_epoch_stop=parent_epoch_stop, epoch_idx=epoch_idx, position_like_score_cutoff=position_like_score_cutoff, same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, max_jump_distance_cm=max_jump_distance_cm, max_stationary_bins=max_stationary_bins, min_moving_bins=min_moving_bins, max_bridge_bins=max_bridge_bins, decoder_track_length_by_decoder=decoder_track_length_by_decoder,
            w_sharpness=w_sharpness, w_locality=w_locality, sigma_tolerated_track_length_percent=sigma_tolerated_track_length_percent, noise_threshold_percent=noise_threshold_percent, pli_score_stack_fn=pli_score_stack_fn, return_debug=True,
            algorithm=algorithm, spike_count_by_decoder=spike_count_by_decoder, mass_share_by_decoder=mass_share_by_decoder, **v2_kwargs)
        if (debug is None) or (len(debug.get('decoder_names', [])) < 1):
            return None
        is_v2: bool = (str(debug.get('algorithm', 'v1')) == 'v2')
        names: List[str] = list(debug['decoder_names'])
        n_dec = int(len(names))
        n_t = int(len(debug['time_bin_edges']) - 1)
        cutoff = float(debug['position_like_score_cutoff'])
        windows = cls._joint_windows(spatial_df)
        cut_bins = sorted({int(start_bin) for (_j, start_bin, _end) in windows if int(start_bin) > 0})

        ## Flat GridSpec (no nested subgridspec): MAP line rows match the posterior heatmap row height; one shared time label at section 4.
        from matplotlib.ticker import NullFormatter, ScalarFormatter
        raw_h, cut_h = 0.9, 0.9
        map_h = raw_h
        height_ratios = ([raw_h] * n_dec) + [1.05] + ([map_h] * n_dec) + ([cut_h] * n_dec) + [1.7]
        fig_h = max(12.0, 1.25 * float(sum(height_ratios)) + 1.8)
        fig = plt.figure(figsize=(11.5, fig_h), dpi=int(dpi))
        gs = GridSpec(len(height_ratios), 1, figure=fig, height_ratios=height_ratios, hspace=0.18, top=0.95, bottom=0.045, left=0.09, right=0.98)
        row_i = 0
        raw_axes = [fig.add_subplot(gs[row_i + i, 0]) for i in range(n_dec)]
        row_i += n_dec
        ax_pli = fig.add_subplot(gs[row_i, 0])
        row_i += 1
        map_axes = [fig.add_subplot(gs[row_i + i, 0]) for i in range(n_dec)]
        row_i += n_dec
        cut_axes = [fig.add_subplot(gs[row_i + i, 0]) for i in range(n_dec)]
        row_i += n_dec
        ax_out = fig.add_subplot(gs[row_i, 0])
        x_max = float(max(n_t - 1, 1))

        def _hide_x_ticklabels(axes_list):
            for ax in axes_list:
                ax.tick_params(axis='x', which='both', labelbottom=False, length=3)
                ax.xaxis.set_major_formatter(NullFormatter())
            ## END for ax in axes_list...


        for ax, name in zip(raw_axes, names):
            ax.imshow(debug['posterior_by_decoder'][name], origin='lower', aspect='auto', interpolation='nearest', cmap='gray_r', vmin=0.0)
            ax.set_ylabel(cls.DECODER_DISPLAY_NAME_DICT.get(name, name), fontsize=7, color=cls.DECODER_COLOR_DICT.get(name, 'black'))
            ax.tick_params(labelsize=6)
        ## END for ax, name in zip(raw_axes, names)...

        raw_axes[0].set_title(f'1. Raw 1D posteriors  (epoch {int(epoch_idx)})')
        for name in names:
            ax_pli.plot(np.arange(n_t), debug['score_by_decoder'][name], linewidth=1.0, marker='o', markersize=2.5, markeredgewidth=0, label=cls.DECODER_DISPLAY_NAME_DICT.get(name, name), color=cls.DECODER_COLOR_DICT.get(name, None))
        ## END for name in names...

        ax_pli.axhline(cutoff, color='black', linestyle='--', linewidth=0.8, label=f'cutoff {cutoff:.2f}')
        ax_pli.set_xlim(0, x_max)
        ax_pli.set_ylim(-0.02, 1.02)
        ax_pli.set_title(f'2. Position-like score = {float(w_sharpness):.2f}×sharpness + {float(w_locality):.2f}×locality (bins below the cutoff cannot start a trajectory)')
        ax_pli.legend(fontsize=6, ncol=min(5, n_dec + 1), loc='upper right')
        ax_pli.tick_params(labelsize=6)

        map_ylim_vals: List[float] = []
        for name in names:
            for key in ('raw_map_by_decoder', 'gated_map_by_decoder'):
                vals = np.asarray(debug[key][name], dtype=float)
                finite = vals[np.isfinite(vals)]
                if len(finite) > 0:
                    map_ylim_vals.extend(finite.tolist())
            ## END for key in (...)...
        ## END for name in names...

        if len(map_ylim_vals) > 0:
            y0 = float(np.nanmin(map_ylim_vals))
            y1 = float(np.nanmax(map_ylim_vals))
            if not np.isfinite(y0) or not np.isfinite(y1) or (y1 <= y0):
                y0, y1 = 0.0, 1.0
            y_pad = 0.05 * max(y1 - y0, 1.0)
            map_ylim = (y0 - y_pad, y1 + y_pad)
        else:
            map_ylim = (0.0, 1.0)

        for ax, name in zip(map_axes, names):
            t_idx = np.arange(n_t)
            raw_map = debug['raw_map_by_decoder'][name]
            stationary = debug['stationary_by_decoder'][name]
            intrusion = debug['intrusion_by_decoder'][name]
            kept = np.isfinite(debug['gated_map_by_decoder'][name])
            if np.any(stationary):
                ax.scatter(t_idx[stationary], raw_map[stationary], s=12, c='0.6', marker='o', linewidths=0, zorder=2, label='stationary')
            if np.any(intrusion):
                ax.scatter(t_idx[intrusion], np.where(np.isfinite(raw_map[intrusion]), raw_map[intrusion], np.nanmean(raw_map)), s=18, c='crimson', marker='x', linewidths=0.7, zorder=3, label='intrusion')
            blip = np.asarray(debug.get('blip_by_decoder', {}).get(name, np.zeros((n_t,), dtype=bool)), dtype=bool)
            if np.any(blip):
                ax.scatter(t_idx[blip], raw_map[blip], s=16, c='#e377c2', marker='D', linewidths=0, zorder=3, label='blip (outside runs)')
            if np.any(kept):
                ax.plot(t_idx[kept], debug['gated_map_by_decoder'][name][kept], color=cls.DECODER_COLOR_DICT.get(name, 'C0'), linewidth=1.4, marker='o', markersize=3.0, markeredgewidth=0, zorder=4, label='kept MAP')
            ax.set_ylabel(cls.DECODER_DISPLAY_NAME_DICT.get(name, name), fontsize=7, color=cls.DECODER_COLOR_DICT.get(name, 'black'))
            ax.set_ylim(*map_ylim)
            ax.set_xlim(0, x_max)
            ax.tick_params(labelsize=6)
        ## END for ax, name in zip(map_axes, names)...

        if is_v2:
            map_axes[0].set_title('3. MAP after the PLI gate (+ optional evidence gates) with blips removed (gray = stationary, red x = hole/blip inside a kept run, pink = blip outside runs)')
        else:
            map_axes[0].set_title('3. MAP after the position-like gate (gray = long stationary, red x = intrusion)')
        ## Legend outside the first MAP axes so it does not steal row height / compress the trace.
        handles, labels = map_axes[0].get_legend_handles_labels()
        if len(handles) > 0:
            fig.legend(handles, labels, loc='upper right', fontsize=6, ncol=3, bbox_to_anchor=(0.98, 0.72), frameon=True)


        for ax, name in zip(cut_axes, names):
            ax.imshow(debug['posterior_by_decoder'][name], origin='lower', aspect='auto', interpolation='nearest', cmap='gray_r', vmin=0.0)
            for cut_bin in cut_bins:
                ax.axvline(float(cut_bin) - 0.5, color='black', linewidth=1.0)
            ## END for cut_bin in cut_bins...

            ax.set_ylabel(cls.DECODER_DISPLAY_NAME_DICT.get(name, name), fontsize=7, color=cls.DECODER_COLOR_DICT.get(name, 'black'))
            ax.tick_params(labelsize=6)
        ## END for ax, name in zip(cut_axes, names)...

        cut_axes[0].set_title(f'4. Minimal joint cuts ({len(windows)} subsequence(s); black lines)')
        cut_blocks = cls._concat_posterior_blocks(debug['posterior_by_decoder'], names, windows, gap_bins=2)
        if len(windows) < 1:
            ax_out.set_axis_off()
            ax_out.set_title('5. Cut-out result (no spatial subsequence)')
        else:
            n_pos = int(max(cut_blocks[name].shape[0] for name in names))
            stacked_rows = []
            for name in names:
                mat = cut_blocks[name]
                if mat.shape[0] < n_pos:
                    pad = np.full((n_pos - mat.shape[0], mat.shape[1]), np.nan, dtype=float)
                    mat = np.concatenate([mat, pad], axis=0)
                stacked_rows.append(mat)
                stacked_rows.append(np.full((1, mat.shape[1]), np.nan, dtype=float))
            ## END for name in names...

            stacked = np.concatenate(stacked_rows[:-1], axis=0) if len(stacked_rows) > 1 else stacked_rows[0]
            ax_out.imshow(stacked, origin='lower', aspect='auto', interpolation='nearest', cmap='viridis', vmin=0.0)
            ax_out.set_title('5. Cut-out subsequences (prefix, suffix, and long middle gaps removed from the x-axis)')
            ax_out.set_ylabel('decoders stacked', fontsize=7)
            ax_out.set_xlabel('kept time bins', fontsize=8)
            ax_out.tick_params(labelsize=6)
        ## Shared time axis for sections 1–4: identical xlim, numeric labels only under section 4.
        shared_time_axes = raw_axes + [ax_pli] + map_axes + cut_axes
        time_bin_edge_x = np.arange(n_t + 1, dtype=float) - 0.5  # bin-index coords: bin k spans [k - 0.5, k + 0.5]
        for ax in shared_time_axes:
            for edge_x in time_bin_edge_x:
                ax.axvline(edge_x, color='grey', linestyle='--', linewidth=0.5, alpha=0.6, zorder=1)
            ## END for edge_x in time_bin_edge_x...

            ax.set_xlim(0, x_max)
        ## END for ax in shared_time_axes...

        _hide_x_ticklabels(raw_axes + [ax_pli] + map_axes + cut_axes[:-1])
        cut_axes[-1].tick_params(axis='x', which='both', labelbottom=True, labelsize=6, length=4)
        cut_axes[-1].xaxis.set_major_formatter(ScalarFormatter())
        cut_axes[-1].set_xlabel('time bin index', fontsize=8)
        fig.suptitle(f'Spatial subsequence extraction{" (v2)" if is_v2 else ""} — epoch {int(epoch_idx)}', fontsize=12)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, format='png', dpi=int(dpi), facecolor='white', bbox_inches='tight')
        plt.close(fig)
        return str(out_path)


@function_attributes(short_name='posterior_flow_trajectories', tags=['spatial', 'optical-flow', 'trajectory', '1D'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-12-08 21:16', related_items=['SpatialSubsequenceExtraction'])
def detect_posterior_flow_trajectories(posterior, x_edges, time_bin_edges=None, coherence_min: float = 0.35, max_abs_delta_v_cm: float = 25.0, min_bins: int = 3, max_lag_cm: float = 80.0) -> pd.DataFrame:
    """Find and score 1D trajectories by column-to-column optical flow.

    ``posterior`` is ``(n_pos, n_t)`` or ``{decoder_name: (n_pos, n_t)}``. Adjacent columns are matched by normalized cross-correlation; the lag of the peak is the velocity. A run continues while the match is coherent and the velocity changes by at most ``max_abs_delta_v_cm``, so a constant sweep and a smooth sigmoid stay one run and a teleport splits. Score is ``n_bins * (travel_cm / track_length) * smoothness * detail``.

    from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import detect_posterior_flow_trajectories
    flow_df = detect_posterior_flow_trajectories(posterior, x_edges, time_bin_edges)
    """
    flow_columns = ['decoder_name', 'start_bin', 'end_bin', 'start_t', 'end_t', 'direction', 'n_bins', 'travel_cm', 'smoothness', 'detail', 'mean_coherence', 'score']

    def _subfn_empty():
        return pd.DataFrame(columns=flow_columns)

    def _subfn_centers(n_pos: int):
        edges = np.asarray(x_edges, dtype=float).reshape(-1)
        if len(edges) == int(n_pos) + 1:
            centers = 0.5 * (edges[:-1] + edges[1:])
            track_length = float(abs(edges[-1] - edges[0]))
        elif len(edges) == int(n_pos):
            centers = edges.astype(float)
            track_length = float(abs(centers[-1] - centers[0])) if (n_pos > 1) else 1.0
        else:
            centers = np.arange(int(n_pos), dtype=float)
            track_length = float(max(n_pos - 1, 1))
        if (not np.isfinite(track_length)) or (track_length <= 0.0):
            track_length = 1.0
        diffs = np.abs(np.diff(centers)) if (len(centers) > 1) else np.array([1.0])
        dx = float(np.median(diffs[np.isfinite(diffs)])) if np.any(np.isfinite(diffs)) else 1.0
        if (not np.isfinite(dx)) or (dx <= 0.0):
            dx = 1.0
        return centers, track_length, dx

    def _subfn_times(n_t: int, start_bin: int, end_bin: int):
        if time_bin_edges is None:
            return float(start_bin), float(end_bin + 1)
        edges = np.asarray(time_bin_edges, dtype=float).reshape(-1)
        if len(edges) == int(n_t) + 1:
            return float(edges[int(start_bin)]), float(edges[int(end_bin) + 1])
        if len(edges) == int(n_t):
            return float(edges[int(start_bin)]), float(edges[int(end_bin)])
        return float(start_bin), float(end_bin + 1)

    def _subfn_column_flow(col_a, col_b, max_lag_bins: int, dx: float):
        """Return ``(v_cm, coherence)`` for one pair of posterior columns. Positive ``v_cm`` moves toward higher position."""
        a = np.nan_to_num(np.asarray(col_a, dtype=float), nan=0.0)
        b = np.nan_to_num(np.asarray(col_b, dtype=float), nan=0.0)
        n = int(len(a))
        a_sum = float(np.sum(a))
        b_sum = float(np.sum(b))
        if (n < 3) or (a_sum <= 0.0) or (b_sum <= 0.0):
            return np.nan, 0.0
        a = a / a_sum
        b = b / b_sum
        uniform_peak = 1.0 / float(n)
        if (float(np.max(a)) <= (3.0 * uniform_peak)) or (float(np.max(b)) <= (3.0 * uniform_peak)):
            return np.nan, 0.0
        best_corr = -1.0
        best_k = 0
        lag_lim = int(max(0, max_lag_bins))
        for k in range(-lag_lim, lag_lim + 1):
            if k > 0:
                aa = a[:n - k]
                bb = b[k:]
            elif k < 0:
                aa = a[-k:]
                bb = b[:n + k]
            else:
                aa = a
                bb = b
            if len(aa) < 3:
                continue
            na = float(np.linalg.norm(aa))
            nb = float(np.linalg.norm(bb))
            corr = float(np.dot(aa, bb) / (na * nb)) if ((na > 1e-12) and (nb > 1e-12)) else 0.0
            if corr > best_corr:
                best_corr = corr
                best_k = int(k)
        ## END for k in range(-lag_lim, lag_lim + 1)...

        if best_corr < 0.0:
            return np.nan, 0.0
        return float(best_k) * float(dx), float(max(0.0, best_corr))

    def _subfn_one_posterior(mat, decoder_name):
        arr = np.asarray(mat, dtype=float)
        if arr.ndim != 2:
            return _subfn_empty()
        n_pos, n_t = int(arr.shape[0]), int(arr.shape[1])
        if (n_pos < 3) or (n_t < int(min_bins)):
            return _subfn_empty()
        centers, track_length, dx = _subfn_centers(n_pos)
        max_lag_bins = int(max(1, round(float(max_lag_cm) / dx)))
        mu = np.full((n_t,), np.nan, dtype=float)
        for t_idx in range(n_t):
            col = np.nan_to_num(arr[:, t_idx], nan=0.0)
            col_sum = float(np.sum(col))
            if col_sum > 0.0:
                mu[t_idx] = float(np.dot(centers, col) / col_sum)
        ## END for t_idx in range(n_t)...

        v = np.full((n_t - 1,), np.nan, dtype=float)
        coherence = np.zeros((n_t - 1,), dtype=float)
        for t_idx in range(n_t - 1):
            v_cm, coh = _subfn_column_flow(arr[:, t_idx], arr[:, t_idx + 1], max_lag_bins, dx)
            v[t_idx] = v_cm
            coherence[t_idx] = coh
        ## END for t_idx in range(n_t - 1)...

        runs = []
        run_start = None
        for step_i in range(n_t - 1):
            coherent = bool(np.isfinite(v[step_i]) and (coherence[step_i] >= float(coherence_min)))
            continues = False
            if coherent and (run_start is not None) and np.isfinite(v[step_i - 1]):
                continues = bool(abs(float(v[step_i]) - float(v[step_i - 1])) <= float(max_abs_delta_v_cm))
            elif coherent and (run_start is None):
                continues = True
            if continues:
                if run_start is None:
                    run_start = int(step_i)
                continue
            if run_start is not None:
                runs.append((int(run_start), int(step_i)))
                run_start = None
        ## END for step_i in range(n_t - 1)...

        if run_start is not None:
            runs.append((int(run_start), int(n_t - 1)))

        rows = []
        for start_bin, end_bin in runs:
            n_bins = int(end_bin) - int(start_bin) + 1
            if n_bins < int(min_bins):
                continue
            v_run = v[int(start_bin):int(end_bin)]
            coh_run = coherence[int(start_bin):int(end_bin)]
            mu_run = mu[int(start_bin):int(end_bin) + 1]
            finite_mu = mu_run[np.isfinite(mu_run)]
            travel_cm = float(np.sum(np.abs(np.diff(finite_mu)))) if (len(finite_mu) >= 2) else 0.0
            finite_v = v_run[np.isfinite(v_run)]
            if len(finite_v) >= 2:
                smoothness = float(np.exp(-float(np.mean(np.abs(np.diff(finite_v)))) / float(max(max_abs_delta_v_cm, 1e-6))))
                median_v = float(np.median(finite_v))
            elif len(finite_v) == 1:
                smoothness = 1.0
                median_v = float(finite_v[0])
            else:
                smoothness = 0.0
                median_v = 0.0
            if abs(median_v) < 1e-6:
                direction = 0
            else:
                direction = int(np.sign(median_v))
            peakiness = []
            for t_idx in range(int(start_bin), int(end_bin) + 1):
                col = np.nan_to_num(arr[:, t_idx], nan=0.0)
                col_sum = float(np.sum(col))
                peakiness.append((float(np.max(col)) / col_sum) if (col_sum > 0.0) else 0.0)
            ## END for t_idx in range(int(start_bin), int(end_bin) + 1)...

            detail = float(np.mean(peakiness)) if (len(peakiness) > 0) else 0.0
            mean_coherence = float(np.mean(coh_run[np.isfinite(coh_run)])) if np.any(np.isfinite(coh_run)) else 0.0
            score = float(n_bins) * (travel_cm / float(track_length)) * float(smoothness) * float(detail)
            start_t, end_t = _subfn_times(n_t, int(start_bin), int(end_bin))
            rows.append(dict(decoder_name=decoder_name, start_bin=int(start_bin), end_bin=int(end_bin), start_t=start_t, end_t=end_t, direction=int(direction), n_bins=int(n_bins), travel_cm=travel_cm, smoothness=float(smoothness), detail=detail, mean_coherence=mean_coherence, score=score))
        ## END for start_bin, end_bin in runs...

        if len(rows) < 1:
            return _subfn_empty()
        return pd.DataFrame(rows, columns=flow_columns)

    if isinstance(posterior, dict):
        parts = []
        for decoder_name, mat in posterior.items():
            part = _subfn_one_posterior(mat, str(decoder_name))
            if len(part) > 0:
                parts.append(part)
        ## END for decoder_name, mat in posterior.items()...

        if len(parts) < 1:
            return _subfn_empty()
        return pd.concat(parts, axis='index', ignore_index=True)
    return _subfn_one_posterior(posterior, None)


class SequenceScoringComputations:
    """Class encapsulating all scoring computation methods."""

    # @classmethod
    # @function_attributes(short_name='exhaustiveness', tags=['score'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-13 08:16', related_items=[])
    # def exhaustiveness_score(cls, positions: NDArray, num_pos_bins: int, **kwargs) -> float:
    #     """ The ratio of total bins explored within a trajectory out of all possible bins.
 
    #     Computes the sweep score (SS), which measures how well the trajectory sweeps across the available
    #     position bins over time. It is calculated as the number of unique position bins visited during the event,
    #     divided by the total number of position bins.

    #     Args:
    #         positions (NDArray): 1D array of position bin indices.
    #         num_pos_bins (int): Total number of position bins.

    #     Returns:
    #         float: The sweep score, ranging from 0 to 1.
    #     """
    #     unique_positions = np.unique(positions)
    #     return float(len(unique_positions)) / float(num_pos_bins)


    # @classmethod
    # @function_attributes(short_name='jumpiness', tags=['score'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-13 07:07', related_items=[])
    # def jumpiness_score(cls, positions: NDArray, xbin_edges: NDArray=None, **kwargs) -> float:
    #     """
    #     Computes the track_coverage score, which measures the fraction of the track that the trajectory sweeps across

    #     Returns:
    #         float: The sweep score, ranging from 0 to 1.
    #     """
        
    # @classmethod
    # @function_attributes(short_name='jerkiness', tags=['score'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-13 07:07', related_items=[])
    # def jerkiness_score(cls, positions: NDArray, xbin_edges: NDArray=None, **kwargs) -> float:
    #     """
    #     Computes the track_coverage score, which measures the fraction of the track that the trajectory sweeps across

    #     Returns:
    #         float: The sweep score, ranging from 0 to 1.
    #     """

    @classmethod
    @function_attributes(short_name='total_travel_dist', tags=['measure'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-13 07:07', related_items=[])
    def total_distance_traveled(cls, positions: NDArray, **kwargs) -> float:
        """
        Computes the total distance traveled by the animal in the decoded trajectory, NOT a score
        Returns:
            float: The total distance traversed, in the units of the provided positions.
        """
        finite_positions = np.asarray(positions, dtype=float)
        finite_positions = finite_positions[np.isfinite(finite_positions)]
        if (len(finite_positions) < 2):
            return 0.0 # single bin sequences have no coverage
        assert np.all(finite_positions >= 0), f"all positions should be positive, else assumptions are violated"
        return np.sum(np.abs(np.diff(finite_positions, n=1)))




    @classmethod
    @function_attributes(short_name='track_coverage', tags=['score'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-13 07:07', related_items=[])
    def track_coverage_score(cls, positions: NDArray, pos_bin_edges: NDArray=None, a_decoder_track_length: Optional[float]=None, **kwargs) -> float:
        """
        Computes the track_coverage score, which measures the fraction of the track that the trajectory sweeps across

        Denominator prefers decoder track length (Long≈214 / Short≈144) when provided so Short and Long are fair.

        Returns:
            float: The sweep score, ranging from 0 to 1.
        """
        assert pos_bin_edges is not None
        finite_positions = np.asarray(positions, dtype=float)
        finite_positions = finite_positions[np.isfinite(finite_positions)]
        if (len(finite_positions) < 2):
            return 0.0 # single bin sequences have no coverage

        if a_decoder_track_length is None:
            a_decoder_track_length = kwargs.get('decoder_track_length', None)

        if (a_decoder_track_length is not None) and np.isfinite(a_decoder_track_length) and (float(a_decoder_track_length) > 0):
            possible_track_pos_range: float = float(a_decoder_track_length)
        else:
            possible_track_pos_bounds = [np.min(pos_bin_edges), np.max(pos_bin_edges)] # [37.0773897438341, 253.98616538463315]
            possible_track_pos_range = np.abs(possible_track_pos_bounds[1] - possible_track_pos_bounds[0]) ## shared Long edges fallback

        sequence_pos_bounds = [np.min(finite_positions), np.max(finite_positions)]

        sequence_pos_range: float = sequence_pos_bounds[1] - sequence_pos_bounds[0]
        sequence_pos_displacement: float = np.abs(sequence_pos_range)

        return float(sequence_pos_displacement) / float(possible_track_pos_range)



    @classmethod
    def sequential_correlation(cls, positions: NDArray, times: NDArray, **kwargs) -> float:
        """
        Computes the sequential correlation (SC) score, which quantifies the degree of sequential order
        in the trajectory by calculating the correlation between the position bin indices and the time bins.

        Args:
            positions (NDArray): 1D array of position bin indices.
            times (NDArray): 1D array of time bin indices.

        Returns:
            float: The sequential correlation score, ranging from -1 to 1.
        """
        if len(positions) == 0 or len(times) == 0:
            return np.nan
        return np.corrcoef(positions, times)[0, 1]

    @classmethod
    def monotonicity_score(cls, positions: NDArray, times: NDArray, **kwargs) -> float:
        """
        Computes the monotonicity score (MS), which measures how well the trajectory follows a monotonic
        (increasing or decreasing) pattern in position over time. It is calculated as the absolute value
        of the correlation between the position bin indices and the time bins.

        Args:
            positions (NDArray): 1D array of position bin indices.
            times (NDArray): 1D array of time bin indices.

        Returns:
            float: The monotonicity score, ranging from 0 to 1.
        """
        corr = cls.sequential_correlation(positions, times)
        return np.abs(corr) if not np.isnan(corr) else np.nan

    @classmethod
    def laplacian_smoothness(cls, positions: NDArray, times: NDArray, **kwargs) -> float:
        """
        Computes the Laplacian smoothness (LS) score, which quantifies how smooth or continuous the trajectory
        is in terms of position changes over time. It is calculated as the sum of the squared differences
        between adjacent position bin values, weighted by the time bin differences.

        Args:
            positions (NDArray): 1D array of position bin indices.
            times (NDArray): 1D array of time bin indices.

        Returns:
            float: The Laplacian smoothness score.
        """
        if len(positions) < 2 or len(times) < 2:
            return np.nan
        position_diffs = np.diff(positions)
        time_diffs = np.diff(times)
        # To avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            weighted_diffs = np.where(time_diffs != 0, (position_diffs ** 2) / time_diffs, 0)
        return np.sum(weighted_diffs)

    @classmethod
    def _META_bin_wise_wrapper_score_fn(cls, a_fn: Callable, a_result: 'DecodedFilterEpochsResult', an_epoch_idx: int, a_decoder_track_length: float, needs_times: bool = False, **fn_kwargs) -> float:
        """
        Wrapper function to apply a scoring function to the decoded results.

        Args:
            a_fn (Callable): The scoring function to apply.
            a_result (DecodedFilterEpochsResult): The decoded filter epochs result.
            an_epoch_idx (int): The index of the epoch to process.
            a_decoder_track_length (float): The decoder track length.
            needs_times (bool, optional): Whether the scoring function requires time data. Defaults to False.

        Returns:
            float: The computed score, or np.nan if an error occurs.
        """
        final_args = []
        fn_kwargs = dict(fn_kwargs)
        fn_kwargs.setdefault('a_decoder_track_length', a_decoder_track_length) ## 2026-12-10 fix: was dropped, so `track_coverage_score` fell back to the long-grid range for Short decoders
        a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
        positions = deepcopy(a_most_likely_positions_list)  # actual x positions
        final_args.append(positions)

        if needs_times:
            time_window_centers = HeuristicReplayScoring._epoch_time_window_centers(a_result, an_epoch_idx)
            times = deepcopy(time_window_centers)
            final_args.append(times)

        try:
            return a_fn(*final_args, **fn_kwargs)
        except ValueError:
            # Handle specific ValueError cases if necessary
            return np.nan
        except Exception as e:
            raise e

    # Uncomment and implement additional scoring functions as needed
    # @classmethod
    # def directionality_ratio(cls, positions: NDArray) -> float:
    #     net_displacement = np.abs(positions[-1] - positions[0])
    #     total_distance = np.sum(np.abs(np.diff(positions)))
    #     return net_displacement / total_distance if total_distance != 0 else 0

    # @classmethod
    # def transition_entropy(cls, positions: NDArray) -> float:
    #     transitions = np.diff(positions)
    #     transition_counts = np.bincount(transitions)
    #     transition_probs = transition_counts / np.sum(transition_counts)
    #     return entropy(transition_probs, base=2)

    # @classmethod
    # def replay_fidelity(cls, positions: NDArray, original_trajectory: NDArray) -> float:
    #     return np.corrcoef(positions, original_trajectory)[0, 1]


# ==================================================================================================================== #
# Forwardicity (forward-vs-backward) score                                                                             #
# ==================================================================================================================== #
FORWARDICITY_SCORE_COL_NAMES: List[str] = ['forwardicity', 'ratio_major_aligned_bins', 'ratio_decoder_aligned_bins']
DECODER_DIRECTION_MAP: Dict[str, float] = {'long_LR': -1.0, 'long_RL': 1.0, 'short_LR': -1.0, 'short_RL': 1.0}


@function_attributes(short_name=None, tags=['forwardicity', 'forward-v-reverse', 'replay', 'metric', 'score'], input_requires=[], output_provides=[], uses=[], used_by=['SubsequencesPartitioningResultScoringComputations'], creation_date='2026-10-06 09:30', related_items=[])
def forwardicity_score(p_x_given_n: Optional[NDArray] = None, most_likely_positions_arr: Optional[NDArray] = None, xbin_centers: Optional[NDArray] = None, most_likely_decoder_direction: Optional[float] = None, pos_axes: int = 0, time_axes: int = -1, debug_print: bool = False):
    """Signed forward-vs-backward score for one replay posterior.

    Steps are the first differences of the MAP position. Bins that do not move are omitted from both the numerator and the denominator.

    ratio_major_aligned_bins is the fraction of moving steps whose sign matches the majority sign. It is 1.0 for a fully unidirectional event in either direction and 0.5 when the two directions tie. Threshold this (for example at 0.75) to keep directional events.

    forwardicity compares those same moving steps to most_likely_decoder_direction (±1). It is +1 when every moving step matches the decoder, -1 when every moving step opposes it, and 0 for a tie. It is NaN when there is no decoder direction or no moving step.

    Usage:
        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import forwardicity_score

        forwardicity, (ratio_major_aligned_bins, ratio_decoder_aligned_bins) = forwardicity_score(p_x_given_n=p_x_given_n, xbin_centers=xbin_centers, most_likely_decoder_direction=most_likely_decoder_direction)
    """
    if debug_print:
        print(f'forwardicity_score(...):')

    most_likely_position_bin_indicies_arr = None
    most_likely_positions_likelihood_arr = None

    if (p_x_given_n is not None):
        p_x_given_n = np.asarray(p_x_given_n)
        total_n_time_bins: int = int(np.shape(p_x_given_n)[time_axes])

        if debug_print:
            print(f'\tnp.shape(p_x_given_n): {np.shape(p_x_given_n)}, total_n_time_bins: {total_n_time_bins}')

        most_likely_position_bin_indicies_arr = np.argmax(p_x_given_n, axis=pos_axes)
        most_likely_positions_likelihood_arr = np.nanmax(p_x_given_n, axis=pos_axes)

        if most_likely_positions_arr is None:
            if xbin_centers is not None:
                most_likely_positions_arr = np.ravel(np.asarray(xbin_centers)[most_likely_position_bin_indicies_arr]).astype(float)
            else:
                most_likely_positions_arr = np.ravel(most_likely_position_bin_indicies_arr).astype(float)
        else:
            Assert.len_equals(most_likely_positions_arr, required_length=total_n_time_bins)

    elif ((p_x_given_n is None) and (most_likely_positions_arr is not None)):
        total_n_time_bins: int = int(len(most_likely_positions_arr))
        if debug_print:
            print(f'\tnp.shape(most_likely_positions_arr): {np.shape(most_likely_positions_arr)}, total_n_time_bins: {total_n_time_bins}')
        most_likely_positions_arr = np.ravel(most_likely_positions_arr).astype(float)

    else:
        raise ValueError(f'p_x_given_n: {p_x_given_n}, most_likely_positions_arr: {most_likely_positions_arr}')

    if most_likely_positions_arr.size < 2:
        if debug_print:
            print(f'\tWARN: fewer than 2 time bins ({most_likely_positions_arr.size}); forwardicity is undefined')
        return np.nan, (np.nan, None)

    _positions_diff = np.diff(most_likely_positions_arr)
    change_directions = np.sign(_positions_diff)  # {-1, 0, +1}; 0 is a pause, not a direction
    is_directional_step = (change_directions != 0) & np.isfinite(change_directions)
    n_directional_steps: int = int(np.sum(is_directional_step))

    if debug_print:
        if most_likely_position_bin_indicies_arr is not None and np.size(most_likely_position_bin_indicies_arr) > 0:
            print(f'\tmost_likely_position_bin_indicies_arr: {np.ravel(most_likely_position_bin_indicies_arr)}')
        print(f'\tmost_likely_positions_arr: {most_likely_positions_arr}')
        if most_likely_positions_likelihood_arr is not None:
            print(f'\tmost_likely_positions_likelihood_arr: {np.ravel(most_likely_positions_likelihood_arr)}')
        print(f'\t_positions_diff: {_positions_diff}')
        print(f'\tchange_directions: {change_directions}')
        print(f'\tn_directional_steps: {n_directional_steps} of {len(_positions_diff)} steps ({total_n_time_bins} time bins)')

    if n_directional_steps == 0:
        if debug_print:
            print(f'\tWARN: no non-zero position steps; forwardicity is undefined')
        return np.nan, (np.nan, None)

    directional_signs = change_directions[is_directional_step]
    n_positive: int = int(np.sum(directional_signs > 0))
    n_negative: int = int(np.sum(directional_signs < 0))
    ## A tie is 0.5 either way. Majority is a step count, so one large jump cannot outvote many small steps.
    n_major: int = max(n_positive, n_negative)
    if n_positive > n_negative:
        total_displacement_major_direction: float = 1.0
    elif n_negative > n_positive:
        total_displacement_major_direction = -1.0
    else:
        total_displacement_major_direction = 0.0

    ratio_major_aligned_bins: float = float(n_major) / float(n_directional_steps)

    if debug_print:
        print(f'\tn_positive: {n_positive}, n_negative: {n_negative}')
        print(f'\ttotal_displacement_major_direction: {total_displacement_major_direction}')
        print(f'\tratio_major_aligned_bins: {ratio_major_aligned_bins}')

    ratio_decoder_aligned_bins: Optional[float] = None
    forwardicity: float = np.nan
    if most_likely_decoder_direction is not None:
        decoder_direction: float = float(np.sign(most_likely_decoder_direction))
        if decoder_direction == 0.0:
            if debug_print:
                print(f'\tWARN: most_likely_decoder_direction={most_likely_decoder_direction} is not ±1; forwardicity is undefined')
        else:
            n_decoder_aligned: int = int(np.sum(directional_signs == decoder_direction))
            ratio_decoder_aligned_bins = float(n_decoder_aligned) / float(n_directional_steps)
            forwardicity = (ratio_decoder_aligned_bins - 0.5) * 2.0  # 0 -> -1, 0.5 -> 0, 1 -> +1

            if debug_print:
                print(f'\tdecoder_direction: {decoder_direction}')
                print(f'\tn_decoder_aligned: {n_decoder_aligned}')
                print(f'\tratio_decoder_aligned_bins: {ratio_decoder_aligned_bins}')
                print(f'\tforwardicity: {forwardicity}')
    elif debug_print:
        print(f'\tWARN: most_likely_decoder_direction is None; returning monotonicity only')

    return forwardicity, (ratio_major_aligned_bins, ratio_decoder_aligned_bins)



@function_attributes(short_name=None, tags=['forwardicity', 'main-sequence', 'heuristic'], input_requires=[], output_provides=[], uses=[], used_by=['SubsequencesPartitioningResultScoringComputations'], creation_date='2026-10-06 11:32', related_items=['forwardicity_score'])
def main_sequence_positions(partition_result) -> NDArray:
    """Time-ordered positions of the ranked main subsequence, with intrusion bins removed.

    Uses the `is_main` row of `partition_result.subsequences_df` (ranked by `len_excluding_intrusions`), then the matching non-intrusion rows of `position_bins_info_df` sorted by `flat_idx`. Repeats stay in the array. An empty array means there is no usable main sequence.

    Usage:
        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import forwardicity_score, main_sequence_positions

        positions = main_sequence_positions(a_seq_and_heuristics_result)
        forwardicity, (ratio_major_aligned_bins, ratio_decoder_aligned_bins) = forwardicity_score(most_likely_positions_arr=positions, most_likely_decoder_direction=most_likely_decoder_direction, debug_print=False)
    """
    subsequences_df = getattr(partition_result, 'subsequences_df', None)
    position_bins_info_df = getattr(partition_result, 'position_bins_info_df', None)
    if (subsequences_df is None) or (position_bins_info_df is None) or (len(subsequences_df) == 0):
        return np.array([], dtype=float)

    is_main = subsequences_df['is_main'].to_numpy()
    if not np.any(is_main):
        return np.array([], dtype=float)

    main_subsequence_idx = subsequences_df['subsequence_idx'].to_numpy()[is_main][0]
    subseq_idx_arr = position_bins_info_df['subsequence_idx'].to_numpy()
    is_intrusion_arr = position_bins_info_df['is_intrusion'].to_numpy()
    pos_arr = position_bins_info_df['pos'].to_numpy(dtype=float)
    is_main_bin = (subseq_idx_arr == main_subsequence_idx) & np.logical_not(is_intrusion_arr)
    return pos_arr[is_main_bin]



class SubsequencesPartitioningResultScoringComputations:
    @classmethod
    @function_attributes(short_name=None, tags=['bin-wise', 'bin-size', 'New Simplified', 'score', 'replay', 'sequence_length'], input_requires=[], output_provides=[],
                          uses=['SubsequencesPartitioningResult'], used_by=[], creation_date='2024-03-12 01:05', related_items=['SubsequencesPartitioningResult'])
    def _META_build_epoch_SubsequencesPartitioningResult(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray, max_ignore_bins:int=2, same_thresh_cm: Optional[float]=6.0, same_thresh_fraction_of_track: Optional[float] = None, max_jump_distance_cm: float = 60.0, enable_debug_step_logging: bool=True) -> SubsequencesPartitioningResult:
        """ 
        partition_result: SubsequencesPartitioningResult = HeuristicReplayScoring._META_build_epoch_SubsequencesPartitioningResult(a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length, pos_bin_edges=pos_bin_edges, max_ignore_bins=max_ignore_bins, same_thresh_cm=same_thresh_cm, same_thresh_fraction_of_track=same_thresh_fraction_of_track, max_jump_distance_cm=max_jump_distance_cm)
        
        PERFORMANCE: this is slow, taking about 0.5sec per run
        
        """
        ## INPUTS: a_result: DecodedFilterEpochsResult, an_epoch_idx: int = 1, a_decoder_track_length: float
        a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
        a_p_x_given_n = a_result.p_x_given_n_list[an_epoch_idx] # np.shape(a_p_x_given_n): (62, 9)
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        n_pos_bins: int = np.shape(a_p_x_given_n)[0]
        time_window_centers = HeuristicReplayScoring._epoch_time_window_centers(a_result, an_epoch_idx)
        time_bin_edges = a_result.time_bin_edges[an_epoch_idx] # (30, )
        
        if (n_time_bins == 1) and (len(time_window_centers) == 1):
            ## fix time_bin_edges -- it has been noticed when there's only one bin, `time_bin_edges` has a drastically wrong number of elements (e.g. len (30, )) while `time_window_centers` is right.
            if len(time_bin_edges) != 2:
                ## fix em
                time_bin_container = a_result.time_bin_containers[an_epoch_idx]
                time_bin_edges = np.array(list(time_bin_container.center_info.variable_extents))
                assert len(time_bin_edges) == 2, f"tried to fix but FAILED!"
                # print(f'fixed time_bin_edges: {time_bin_edges}')


        if (same_thresh_cm is None):
            assert same_thresh_fraction_of_track is not None
            same_thresh_cm: float = float(same_thresh_fraction_of_track * a_decoder_track_length)
        else:
            assert same_thresh_fraction_of_track is None, f"only same_thresh_fraction_of_track or a_decoder_track_length can be provided, NOT BOTH!" 
            ## use it directly
        
        ## Begin computations:
        return SubsequencesPartitioningResult.init_from_positions_list(a_most_likely_positions_list, pos_bin_edges=pos_bin_edges, max_ignore_bins=max_ignore_bins, same_thresh=same_thresh_cm, max_jump_distance_cm=max_jump_distance_cm,
                                                                                                                    flat_time_window_centers=np.asarray(time_window_centers, dtype=float).copy(), flat_time_window_edges=np.asarray(time_bin_edges, dtype=float).copy(), decoder_track_length=a_decoder_track_length, enable_debug_step_logging=enable_debug_step_logging)
    
    
    @function_attributes(short_name=None, tags=['bin_wise', 'all_fns'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-25 22:15', related_items=[])
    @classmethod
    def build_all_bin_wise_subseq_partitioning_computation_fn_dict(cls) -> Dict[str, Callable]:
        return {
         'mseq_len': cls.bin_wise_main_subsequence_len_fn,
         'mseq_len_ignoring_intrusions': cls.bin_wise_main_subsequence_len_ignoring_intrusions_fn, 
         'mseq_len_ignoring_intrusions_and_repeats': cls.bin_wise_main_subsequence_len_ignoring_intrusions_and_repeats_fn,
         'mseq_len_ratio_ignoring_intrusions_and_repeats': cls.bin_wise_main_subsequence_len_ratio_ignoring_intrusions_and_repeats_fn,
         'mseq_tcov': cls.bin_wise_main_subsequence_track_coverage_score_fn, 
         'mseq_dtrav': cls.bin_wise_main_subsequence_total_distance_traveled_fn,
         'forwardicity': cls.bin_wise_forwardicity_fn,
         'ratio_major_aligned_bins': cls.bin_wise_ratio_major_aligned_bins_fn,
         'ratio_decoder_aligned_bins': cls.bin_wise_ratio_decoder_aligned_bins_fn,
         # ['mseq_len', 'mseq_len_ignoring_intrusions', 'mseq_len_ignoring_intrusions_and_repeats', 'mseq_tcov', 'mseq_dtrav', 'forwardicity', 'ratio_major_aligned_bins', 'ratio_decoder_aligned_bins']
        }
    

    @classmethod
    @function_attributes(short_name='mseq_len', tags=['bin-wise', 'bin-size', 'New Simplified', 'score', 'replay', 'sequence_length'], input_requires=[], output_provides=[],
                          uses=['SubsequencesPartitioningResult'], used_by=[], creation_date='2024-03-12 01:05', related_items=['SubsequencesPartitioningResult'])
    def bin_wise_main_subsequence_len_fn(cls, partition_result: SubsequencesPartitioningResult, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray) -> int:
        ## INPUTS: a_result: DecodedFilterEpochsResult, an_epoch_idx: int = 1, a_decoder_track_length: float
        longest_sequence_length: int = int(partition_result.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=False, should_use_no_repeat_values=False))
        return longest_sequence_length
    
    @classmethod
    @function_attributes(short_name='mseq_len_ignoring_intrusions', tags=['bin-wise', 'bin-size', 'New Simplified', 'score', 'replay', 'sequence_length'], input_requires=[], output_provides=[],
                          uses=['SubsequencesPartitioningResult'], used_by=[], creation_date='2024-03-12 01:05', related_items=['SubsequencesPartitioningResult'])
    def bin_wise_main_subsequence_len_ignoring_intrusions_fn(cls, partition_result: SubsequencesPartitioningResult, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray) -> int:
        longest_sequence_length: int = int(partition_result.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=True, should_use_no_repeat_values=False))
        return longest_sequence_length
    
    @classmethod
    @function_attributes(short_name='mseq_len_ignoring_intrusions_and_repeats', tags=['bin-wise', 'bin-size', 'New Simplified', 'score', 'replay', 'sequence_length'], input_requires=[], output_provides=[],
                          uses=['SubsequencesPartitioningResult'], used_by=[], creation_date='2024-03-12 01:05', related_items=['SubsequencesPartitioningResult'])
    def bin_wise_main_subsequence_len_ignoring_intrusions_and_repeats_fn(cls, partition_result: SubsequencesPartitioningResult, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray) -> int:
        longest_sequence_length: int = int(partition_result.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=True, should_use_no_repeat_values=True))
        return longest_sequence_length
    
    @classmethod
    @function_attributes(short_name='mseq_len_ratio_ignoring_intrusions_and_repeats', tags=['bin-wise', 'RATIO', 'bin-size', 'New Simplified', 'score', 'replay', 'sequence_length'], input_requires=[], output_provides=[],
                          uses=['SubsequencesPartitioningResult'], used_by=[], creation_date='2024-03-12 01:05', related_items=['SubsequencesPartitioningResult'])
    def bin_wise_main_subsequence_len_ratio_ignoring_intrusions_and_repeats_fn(cls, partition_result: SubsequencesPartitioningResult, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray) -> int:
        return partition_result.get_longest_sequence_length(return_ratio=True, should_ignore_intrusion_bins=True, should_use_no_repeat_values=True)
    

    @classmethod
    @function_attributes(short_name='mseq_tcov', tags=['bin-wise', 'bin-size', 'New Simplified', 'score', 'replay', 'sequence_length'], input_requires=[], output_provides=[],
                          uses=['SubsequencesPartitioningResult'], used_by=[], creation_date='2024-03-12 01:05', related_items=['SubsequencesPartitioningResult'])
    def bin_wise_main_subsequence_track_coverage_score_fn(cls, partition_result: SubsequencesPartitioningResult, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray) -> int:
        assert partition_result.subsequences_df is not None
        main_subsequence_df = partition_result.subsequences_df[partition_result.subsequences_df['is_main']]
        return main_subsequence_df['track_coverage_score'].to_numpy()[0]
    

    @classmethod
    @function_attributes(short_name='mseq_dtrav', tags=['bin-wise', 'bin-size', 'New Simplified', 'score', 'replay', 'sequence_length'], input_requires=[], output_provides=[],
                          uses=['SubsequencesPartitioningResult'], used_by=[], creation_date='2024-03-12 01:05', related_items=['SubsequencesPartitioningResult'])
    def bin_wise_main_subsequence_total_distance_traveled_fn(cls, partition_result: SubsequencesPartitioningResult, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray) -> int:
        assert partition_result.subsequences_df is not None
        main_subsequence_df = partition_result.subsequences_df[partition_result.subsequences_df['is_main']]
        return main_subsequence_df['total_distance_traveled'].to_numpy()[0]


    @classmethod
    @function_attributes(short_name=None, tags=['forwardicity', 'private'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-10-09 11:36', related_items=[])
    def _compute_forwardicity_tuple_from_partition_result(cls, partition_result: SubsequencesPartitioningResult, decoder_name: Optional[str] = None) -> Tuple[float, float, Optional[float]]:
        """Returns (forwardicity, ratio_major_aligned_bins, ratio_decoder_aligned_bins) for the main sequence of partition_result."""
        positions = main_sequence_positions(partition_result)
        most_likely_decoder_direction: Optional[float] = DECODER_DIRECTION_MAP.get(decoder_name, None) if (decoder_name is not None) else None
        forwardicity, (ratio_major_aligned_bins, ratio_decoder_aligned_bins) = forwardicity_score(most_likely_positions_arr=positions, most_likely_decoder_direction=most_likely_decoder_direction, debug_print=False)
        if ratio_major_aligned_bins is None:
            ratio_major_aligned_bins = np.nan
        return float(forwardicity) if np.isfinite(forwardicity) else np.nan, float(ratio_major_aligned_bins) if np.isfinite(ratio_major_aligned_bins) else np.nan, (float(ratio_decoder_aligned_bins) if (ratio_decoder_aligned_bins is not None and np.isfinite(ratio_decoder_aligned_bins)) else np.nan)


    @classmethod
    @function_attributes(short_name='forwardicity', tags=['bin-wise', 'forwardicity', 'score', 'replay'], input_requires=[], output_provides=[],
                          uses=['main_sequence_positions', 'forwardicity_score'], used_by=[], creation_date='2026-10-09 11:30', related_items=['SubsequencesPartitioningResult'])
    def bin_wise_forwardicity_fn(cls, partition_result: SubsequencesPartitioningResult, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray, decoder_name: Optional[str] = None) -> float:
        forwardicity, _ratio_major, _ratio_decoder = cls._compute_forwardicity_tuple_from_partition_result(partition_result=partition_result, decoder_name=decoder_name)
        return forwardicity


    @classmethod
    @function_attributes(short_name='ratio_major_aligned_bins', tags=['bin-wise', 'forwardicity', 'score', 'replay'], input_requires=[], output_provides=[],
                          uses=['main_sequence_positions', 'forwardicity_score'], used_by=[], creation_date='2026-10-09 11:30', related_items=['SubsequencesPartitioningResult'])
    def bin_wise_ratio_major_aligned_bins_fn(cls, partition_result: SubsequencesPartitioningResult, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray, decoder_name: Optional[str] = None) -> float:
        _forwardicity, ratio_major_aligned_bins, _ratio_decoder = cls._compute_forwardicity_tuple_from_partition_result(partition_result=partition_result, decoder_name=decoder_name)
        return ratio_major_aligned_bins


    @classmethod
    @function_attributes(short_name='ratio_decoder_aligned_bins', tags=['bin-wise', 'forwardicity', 'score', 'replay'], input_requires=[], output_provides=[],
                          uses=['main_sequence_positions', 'forwardicity_score'], used_by=[], creation_date='2026-10-09 11:30', related_items=['SubsequencesPartitioningResult'])
    def bin_wise_ratio_decoder_aligned_bins_fn(cls, partition_result: SubsequencesPartitioningResult, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float, pos_bin_edges: NDArray, decoder_name: Optional[str] = None) -> float:
        _forwardicity, _ratio_major, ratio_decoder_aligned_bins = cls._compute_forwardicity_tuple_from_partition_result(partition_result=partition_result, decoder_name=decoder_name)
        return ratio_decoder_aligned_bins





@metadata_attributes(short_name=None, tags=['heuristic', 'replay', 'ripple', 'scoring', 'pho'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-03-07 06:00', related_items=[])
class HeuristicReplayScoring:
    """ Measures of replay quality ("scores") that are better aligned with my (human-rated) intuition. Mostly based on the decoded posteriors.
    
    from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicReplayScoring, HeuristicScoresTuple

    'bin_by_bin' - return results that are a list of values -- one corresponding to each time bin
    'bin_wise' - return a single result for all time bins in a sequence

    """


    @classmethod
    def _epoch_time_window_centers(cls, a_result, an_epoch_idx: int) -> NDArray:
        """O(1) per-epoch centers. Prefer `time_bin_containers[i].centers` over `time_window_centers[i]` (which rebuilds all epochs)."""
        time_bin_containers = getattr(a_result, 'time_bin_containers', None)
        if time_bin_containers is not None:
            return time_bin_containers[an_epoch_idx].centers
        return a_result.time_window_centers[an_epoch_idx]


    @classmethod
    @function_attributes(short_name='jump', tags=['bin-by-bin', 'score', 'replay'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-03-07 17:50', related_items=[])
    def bin_by_bin_jump_distance(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> Tuple[NDArray, NDArray]:
        """ provides a metric that punishes long jumps in sequential maximal prob. position bins
        """
        a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
        a_p_x_given_n = a_result.p_x_given_n_list[an_epoch_idx] # np.shape(a_p_x_given_n): (62, 9)
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        time_window_centers = cls._epoch_time_window_centers(a_result, an_epoch_idx)
        n_track_position_bins: int = np.shape(a_p_x_given_n)[0]
        max_indicies = np.argmax(a_p_x_given_n, axis=0)
        a_first_order_diff = np.diff(max_indicies, n=1, prepend=[max_indicies[0]]) # max index change
        assert len(time_window_centers) == len(a_first_order_diff)
        ## RETURNS: total_first_order_change_score
        return time_window_centers, a_first_order_diff
    
    @classmethod
    @function_attributes(short_name='jump', tags=['bin-wise', 'bin-size', 'score', 'replay'], input_requires=[], output_provides=[], uses=['cls.bin_by_bin_jump_distance'], used_by=[], creation_date='2024-03-07 17:50', related_items=[])
    def bin_wise_jump_distance_score(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> float:
        """ provides a metric that punishes long jumps in sequential maximal prob. position bins
        """
        a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
        a_p_x_given_n = a_result.p_x_given_n_list[an_epoch_idx] # np.shape(a_p_x_given_n): (62, 9)
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        n_track_position_bins: int = np.shape(a_p_x_given_n)[0]        
        time_window_centers, a_first_order_diff = cls.bin_by_bin_jump_distance(a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length)
        max_jump_index_distance = np.nanmax(np.abs(a_first_order_diff)) # find the maximum jump size (in number of indicies) during this period
        # normalize by the track length (long v. short) to allow fair comparison of the two (so the long track decoders don't intrinsically have a larger score).
        max_jump_index_distance_ratio = (float(max_jump_index_distance) / float(n_track_position_bins-1))
        max_jump_index_distance_score = max_jump_index_distance_ratio / a_decoder_track_length
        ## RETURNS: total_first_order_change_score
        return max_jump_index_distance_score
    
    @classmethod
    @function_attributes(short_name='jump_cm', tags=['bin-by-bin', 'score', 'replay'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-25 11:39', related_items=[])
    def bin_by_bin_position_jump_distance(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> Tuple[NDArray, NDArray]:
        """ Bin-wise most-likely position difference. Contiguous trajectories have small deltas between adjacent time bins, while non-contiguous ones can jump wildly (up to the length of the track)
        """
        time_window_centers = cls._epoch_time_window_centers(a_result, an_epoch_idx)
        a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
        a_p_x_given_n = a_result.p_x_given_n_list[an_epoch_idx] # np.shape(a_p_x_given_n): (62, 9)
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        
        ## find diffuse/uncertain bins
        time_bin_max_certainty = np.nanmax(a_p_x_given_n, axis=0) # over all time-bins
        
        ## throw out bins below certainty requirements
        # peak_certainty_min_value: float = 0.2 
        # does_bin_meet_certainty_req = (time_bin_max_certainty >= peak_certainty_min_value)
        # n_valid_time_bins: int = np.sum(does_bin_meet_certainty_req)        
        # included_most_likely_positions_list = deepcopy(a_most_likely_positions_list)[does_bin_meet_certainty_req] ## only the bins meeting the certainty requirements
        # included_time_window_centers = deepcopy(time_window_centers)[does_bin_meet_certainty_req]
        
        included_most_likely_positions_list = deepcopy(a_most_likely_positions_list) ## no certainty requirements
        included_time_window_centers = deepcopy(time_window_centers)
        # compute the 1st-order diff of all positions
        bin_by_bin_jump_distance = np.diff(included_most_likely_positions_list, n=1, prepend=[included_most_likely_positions_list[0]])

        ## convert to cm/sec (jump velocity) by dividing by time_bin_size
        # bin_by_bin_jump_distance = bin_by_bin_jump_distance / time_window_centers
        
        return included_time_window_centers, bin_by_bin_jump_distance

    @classmethod
    @function_attributes(short_name='max_jump_cm', tags=['bin-wise', 'bin-size', 'score', 'replay'], input_requires=[], output_provides=[], uses=['cls.bin_by_bin_position_jump_distance'], used_by=[], creation_date='2024-11-25 11:39', related_items=[])
    def bin_wise_max_position_jump_distance(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> float:
        """ Bin-wise most-likely position difference. Contiguous trajectories have small deltas between adjacent time bins, while non-contiguous ones can jump wildly (up to the length of the track)
        """
        # a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
        # a_p_x_given_n = a_result.p_x_given_n_list[an_epoch_idx] # np.shape(a_p_x_given_n): (62, 9)
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        if n_time_bins <= 1:
            ## only a single bin, return 0.0 (perfect, no jumps)
            return 0.0
        else:
            time_window_centers, a_first_order_diff = cls.bin_by_bin_position_jump_distance(a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length)
            n_valid_time_bins = len(time_window_centers)

            if n_valid_time_bins < 2:
                return np.inf ## return infinity, meaning it never resolves position appropriately
            
            # normalize by the number of bins to allow comparions between different Epochs (so epochs with more bins don't intrinsically have a larger score.
            max_position_jump_cm: float = float(np.nanmax(np.abs(a_first_order_diff[1:]))) # must skip the first bin because that "jumps" to its initial position on the track            
            # normalize by the track length (long v. short) to allow fair comparison of the two (so the long track decoders don't intrinsically have a larger score).
            # max_position_jump_cm = max_position_jump_cm / a_decoder_track_length
            
            ## RETURNS: total_first_order_change_score
            return max_position_jump_cm
        

    @classmethod
    @function_attributes(short_name='jump_cm_per_sec', tags=['bin-by-bin', 'score', 'replay'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-25 11:39', related_items=[])
    def bin_by_bin_position_jump_velocity(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> Tuple[NDArray, NDArray]:
        """
        """
        time_window_centers, bin_by_bin_jump_distance = cls.bin_by_bin_position_jump_distance(a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length)
        assert len(time_window_centers) == len(bin_by_bin_jump_distance)
        ## convert to cm/sec (jump velocity) by dividing by bin duration Δt, not absolute time_window_centers
        if len(time_window_centers) >= 2:
            dt = np.diff(time_window_centers, n=1, prepend=time_window_centers[0])
            ## first prepended dt is 0; use median positive Δt as a stand-in so velocity[0] stays defined
            positive_dt = dt[dt > 0]
            fill_dt = float(np.nanmedian(positive_dt)) if len(positive_dt) > 0 else 1.0
            dt = np.where(dt > 0, dt, fill_dt)
            bin_by_bin_jump_velocity = deepcopy(bin_by_bin_jump_distance) / dt
        else:
            bin_by_bin_jump_velocity = deepcopy(bin_by_bin_jump_distance)
        
        return time_window_centers, bin_by_bin_jump_velocity

    @classmethod
    @function_attributes(short_name='max_jump_cm_per_sec', tags=['bin-wise', 'bin-size', 'score', 'replay'], input_requires=[], output_provides=[], uses=['cls.bin_by_bin_position_jump_velocity'], used_by=[], creation_date='2024-11-25 11:39', related_items=[])
    def bin_wise_max_position_jump_velocity(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> float:
        """ 
        """
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        if n_time_bins <= 1:
            ## only a single bin, return 0.0 (perfect, no jumps)
            return 0.0
        else:
            time_window_centers, a_first_order_diff = cls.bin_by_bin_position_jump_velocity(a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length)
            n_valid_time_bins = len(time_window_centers)
            if n_valid_time_bins < 2:
                return np.inf ## return infinity, meaning it never resolves position appropriately
            
            # normalize by the number of bins to allow comparions between different Epochs (so epochs with more bins don't intrinsically have a larger score.
            max_position_jump_cm: float = float(np.nanmax(np.abs(a_first_order_diff[1:]))) # must skip the first bin because that "jumps" to its initial position on the track            
            # normalize by the track length (long v. short) to allow fair comparison of the two (so the long track decoders don't intrinsically have a larger score).
            # max_position_jump_cm = max_position_jump_cm / a_decoder_track_length
            
            ## RETURNS: total_first_order_change_score
            return max_position_jump_cm
        
    @classmethod
    @function_attributes(short_name='large_jump_excluding', tags=['bin-by-bin', 'score', 'replay'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-25 11:39', related_items=[])
    def bin_by_bin_large_jump_filtering_fn(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> Tuple[NDArray, NDArray]:
        """
        """
        from numpy import ma
        
        max_position_jump_distance_cm: float = 50.0
        # max_position_jump_velocity_cm_per_sec: float = 0.3
        an_epoch_n_tbins: int = a_result.nbins[an_epoch_idx]
        time_window_centers, bin_by_bin_jump_distance = HeuristicReplayScoring.bin_by_bin_position_jump_distance(a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length)
        assert len(time_window_centers) == len(bin_by_bin_jump_distance)
        
        # ## average jump distance 
        # avg_bin_by_bin_jump_distance: float = np.nanmean(bin_by_bin_jump_distance) # avg jump distance


        ## Exclude synthetic prepended zero jump at index 0 from large-jump counting
        is_included_idx = (np.abs(bin_by_bin_jump_distance) <= max_position_jump_distance_cm)
        if len(is_included_idx) > 0:
            is_included_idx = is_included_idx.copy()
            is_included_idx[0] = False ## first entry is not a real transition
        does_transition_exceeds_max_jump_distance = np.logical_not(is_included_idx)
        if len(does_transition_exceeds_max_jump_distance) > 0:
            does_transition_exceeds_max_jump_distance = does_transition_exceeds_max_jump_distance.copy()
            does_transition_exceeds_max_jump_distance[0] = False ## do not count prepend as a large jump either
        # is_included_idx = np.logical_not(does_transition_exceeds_max_jump_distance)

        # max_excluded_bin_ratio

        # ## masking
        # arr_masked = ma.masked_array(bin_by_bin_jump_distance, mask=does_transition_exceeds_max_jump_distance, fill_value=np.nan)
        # time_window_centers_arr_masked = ma.masked_array(time_window_centers, mask=np.logical_not(is_included_idx), fill_value=np.nan)

        # return time_window_centers_arr_masked, arr_masked

        ## masking
        arr_masked = ma.masked_array(bin_by_bin_jump_distance, mask=does_transition_exceeds_max_jump_distance, fill_value=np.nan)
        time_window_centers_arr_masked = ma.masked_array(time_window_centers, mask=does_transition_exceeds_max_jump_distance, fill_value=np.nan)
        return time_window_centers_arr_masked, arr_masked

    @classmethod
    @function_attributes(short_name='ratio_jump_valid_bins', tags=['bin-wise', 'bin-size', 'score', 'replay'], input_requires=[], output_provides=[], uses=['cls.bin_by_bin_large_jump_filtering_fn'], used_by=[], creation_date='2024-11-25 11:39', related_items=[])
    def bin_wise_large_jump_ratio(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> float:
        """ 
        """
        an_epoch_n_tbins: int = a_result.nbins[an_epoch_idx]
        if an_epoch_n_tbins <= 1:
            return 1.0
        time_window_centers_arr_masked, arr_masked = cls.bin_by_bin_large_jump_filtering_fn(a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length)
        ## extract the mask; index 0 is the synthetic prepend and is excluded from both counts
        does_transition_exceeds_max_jump_distance = deepcopy(time_window_centers_arr_masked.mask)
        is_included_idx = np.logical_not(does_transition_exceeds_max_jump_distance)
        
        total_n_valid_tbin_transitions: int = int(np.sum(is_included_idx))
        total_n_bad_tbins: int = int(np.sum(does_transition_exceeds_max_jump_distance))
        n_real_transitions: int = an_epoch_n_tbins - 1
        assert n_real_transitions == (total_n_valid_tbin_transitions + total_n_bad_tbins), f"n_real_transitions: {n_real_transitions} should equal = (total_n_valid_tbin_transitions: {total_n_valid_tbin_transitions} + total_n_bad_tbins: {total_n_bad_tbins})"

        ratio_valid_tbins: float = float(total_n_valid_tbin_transitions) / float(n_real_transitions) # a valid between 0.0-1.0
        return ratio_valid_tbins





    @classmethod
    @function_attributes(short_name='travel', tags=['bin-wise', 'bin-size', 'score', 'replay'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-03-07 17:50', related_items=[])
    def bin_wise_position_difference_score(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> float:
        """ Bin-wise most-likely position difference. Contiguous trajectories have small deltas between adjacent time bins, while non-contiguous ones can jump wildly (up to the length of the track)
        ## INPUTS: a_result: DecodedFilterEpochsResult, an_epoch_idx: int = 1, a_decoder_track_length: float
        """
        a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
        a_p_x_given_n = a_result.p_x_given_n_list[an_epoch_idx] # np.shape(a_p_x_given_n): (62, 9)
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        if n_time_bins <= 1:
            ## only a single bin, return 0.0 (perfect, no jumps)
            return 0.0
        else:
            # compute the 1st-order diff of all positions
            a_first_order_diff = np.diff(a_most_likely_positions_list, n=1, prepend=[a_most_likely_positions_list[0]])
            
            # add up the differences over all time bins
            total_first_order_change: float = np.nansum(np.abs(a_first_order_diff[1:])) # use .abs() to sum the total distance traveled in either direction
            ## convert to a score

            # normalize by the number of bins to allow comparions between different Epochs (so epochs with more bins don't intrinsically have a larger score.
            total_first_order_change_score: float = float(total_first_order_change) / float(n_time_bins - 1)
            # normalize by the track length (long v. short) to allow fair comparison of the two (so the long track decoders don't intrinsically have a larger score).
            total_first_order_change_score = total_first_order_change_score / a_decoder_track_length
            ## RETURNS: total_first_order_change_score
            return total_first_order_change_score
        
    @classmethod
    @function_attributes(short_name='coverage', tags=['bin-wise', 'bin-size', 'score', 'replay'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-03-12 01:05', related_items=[])
    def bin_wise_track_coverage_score_fn(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> float:
        """ The amount of the track that is represented by the decoding. More is better (indicating a longer replay).

        """
        ## INPUTS: a_result: DecodedFilterEpochsResult, an_epoch_idx: int = 1, a_decoder_track_length: float
        a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
        a_p_x_given_n = a_result.p_x_given_n_list[an_epoch_idx] # np.shape(a_p_x_given_n): (62, 9)
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        n_pos_bins: int = np.shape(a_p_x_given_n)[0]

        cum_pos_bin_probs = np.nansum(a_p_x_given_n, axis=1) # sum over the time bins, leaving the accumulated probability per pos bin.
        
        # 2024-04-30 - New Idea - give the animal a "cursor" with which it can sweep the track. This prevents the small jumps in decoder position from messing up the bins.

        # Determine baseline (uniform) value for equally distributed bins
        uniform_diffusion_prob = (1.0 / float(n_pos_bins)) # equally diffuse everywhere on the track
        uniform_diffusion_cumprob_all_bins = float(uniform_diffusion_prob) * float(n_time_bins) # can often be like 0.3 or so. Seems a little high.

        is_higher_than_diffusion = (cum_pos_bin_probs > uniform_diffusion_cumprob_all_bins)

        num_bins_higher_than_diffusion_across_time: int = np.nansum(is_higher_than_diffusion, axis=0)
        ## Shared Long grid: scale denominator by decoder track length vs Long reference so Short full-coverage ≈ 1
        long_track_length_ref: float = 214.0
        if (a_decoder_track_length is not None) and np.isfinite(a_decoder_track_length) and (float(a_decoder_track_length) > 0):
            effective_n_pos_bins: float = float(n_pos_bins) * (float(a_decoder_track_length) / long_track_length_ref)
        else:
            effective_n_pos_bins = float(n_pos_bins)
        ratio_bins_higher_than_diffusion_across_time: float = (float(num_bins_higher_than_diffusion_across_time) / max(1.0, effective_n_pos_bins))

        ## RETURNS: ratio_bins_higher_than_diffusion_across_time
        return ratio_bins_higher_than_diffusion_across_time


    @classmethod
    @function_attributes(short_name='avg_jump_cm', tags=['bin-wise', 'bin-size', 'score', 'replay'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-03-07 17:50', related_items=[])
    def bin_wise_avg_jump_distance_score(cls, a_result: DecodedFilterEpochsResult, an_epoch_idx: int, a_decoder_track_length: float) -> float:
        """ Bin-wise most-likely position difference. Contiguous trajectories have small deltas between adjacent time bins, while non-contiguous ones can jump wildly (up to the length of the track)
        ## INPUTS: a_result: DecodedFilterEpochsResult, an_epoch_idx: int = 1, a_decoder_track_length: float
        """
        a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
        a_p_x_given_n = a_result.p_x_given_n_list[an_epoch_idx] # np.shape(a_p_x_given_n): (62, 9)
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        if n_time_bins <= 1:
            ## only a single bin, return 0.0 (perfect, no jumps)
            return 0.0
        else:
            # compute the 1st-order diff of all positions; exclude synthetic prepended zero jump
            a_first_order_diff = np.diff(a_most_likely_positions_list, n=1, prepend=[a_most_likely_positions_list[0]]) # bin_by_bin_jump_distance
            ## average jump distance over N-1 real transitions
            avg_bin_by_bin_jump_distance: float = np.nanmean(np.abs(a_first_order_diff[1:])) # avg jump distance

            #TODO 2024-11-26 19:56: - [ ] return the non-normalized (non-score/absolute) version
            return avg_bin_by_bin_jump_distance
        
            # ## convert to a score
            # # normalize by the number of bins to allow comparions between different Epochs (so epochs with more bins don't intrinsically have a larger score.
            # total_first_order_change_score: float = float(avg_bin_by_bin_jump_distance) / float(n_time_bins - 1)
            # # normalize by the track length (long v. short) to allow fair comparison of the two (so the long track decoders don't intrinsically have a larger score).
            # total_first_order_change_score = total_first_order_change_score / a_decoder_track_length
            # ## RETURNS: total_first_order_change_score
            # return total_first_order_change_score
        


    # ==================================================================================================================== #
    # New Simplified Heuristic Types                                                                                       #
    # ==================================================================================================================== #



    # ==================================================================================================================== #
    # All Computation Fns of Type                                                                                          #
    # ==================================================================================================================== #
    @function_attributes(short_name=None, tags=['bin_by_bin', 'all_fns'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-25 22:15', related_items=[])
    @classmethod
    def build_all_bin_by_bin_computation_fn_dict(cls) -> Dict[str, Callable]:
        return {
        #  'jump': cls.bin_by_bin_jump_distance,
        #  'jump_cm': cls.bin_by_bin_position_jump_distance, 
         'jump_cm_per_sec': cls.bin_by_bin_position_jump_velocity, 
        #  'large_jump_excluding': cls.bin_by_bin_large_jump_filtering_fn,
        #  'jump_cm': cls.bin_by_bin_position_jump_distance, 
        }

    @function_attributes(short_name=None, tags=['bin_wise', 'all_fns'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-25 22:15', related_items=[])
    @classmethod
    def build_all_bin_wise_computation_fn_dict(cls) -> Dict[str, Callable]:
        return {
        #  'jump': cls.bin_wise_jump_distance_score,
         'avg_jump_cm': cls.bin_wise_avg_jump_distance_score,
        #  'max_jump_cm': cls.bin_wise_max_position_jump_distance, 
        #  'max_jump_cm_per_sec': cls.bin_wise_max_position_jump_velocity, 
        #  'ratio_jump_valid_bins': cls.bin_wise_large_jump_ratio,
         'travel': cls.bin_wise_position_difference_score, 
         'coverage': cls.bin_wise_track_coverage_score_fn, 
        #  'continuous_seq_sort': cls.bin_wise_continuous_sequence_sort_score_fn,
        #  'continuous_seq_len_ratio_no_repeats': cls.bin_wise_continuous_sequence_sort_excluding_near_repeats_score_fn, 
        #  'main_contiguous_subsequence_len': cls.bin_wise_contiguous_subsequence_num_bins_fn,
         ## END OLD
        #  'mseq_len': cls.bin_wise_main_subsequence_len_fn,
        #  'mseq_len_ignoring_intrusions': cls.bin_wise_main_subsequence_len_ignoring_intrusions_fn, 
        #  'mseq_len_ignoring_intrusions_and_repeats': cls.bin_wise_main_subsequence_len_ignoring_intrusions_and_repeats_fn,
        #  'mseq_len_ratio_ignoring_intrusions_and_repeats': cls.bin_wise_main_subsequence_len_ratio_ignoring_intrusions_and_repeats_fn,
        #  'mseq_tcov': cls.bin_wise_main_subsequence_track_coverage_score_fn, 
        #  'mseq_dtrav': cls.bin_wise_main_subsequence_total_distance_traveled_fn,
         # ['mseq_len', 'mseq_len_ignoring_intrusions', 'mseq_len_ignoring_intrusions_and_repeats', 'mseq_tcov', 'mseq_dtrav']
        }
    
    @function_attributes(short_name=None, tags=['OLDER'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-24 00:00', related_items=[])
    @classmethod
    def build_all_score_computations_fn_dict(cls, enable_temporal_functions:bool=False) -> Dict[str, Callable]:
        """ builds all combined heuristic scoring functions 
        """

        # BEGIN FUNCTION BODY ________________________________________________________________________________________________ #

        # Define the scoring functions lists
        _positions_fns = [
            # SequenceScoringComputations.directionality_ratio,
            # SequenceScoringComputations.sweep_score,
            SequenceScoringComputations.total_distance_traveled,
            SequenceScoringComputations.track_coverage_score,
            # SequenceScoringComputations.transition_entropy
        ]

        if enable_temporal_functions:
            _positions_times_fns = [
                SequenceScoringComputations.sequential_correlation,
                SequenceScoringComputations.monotonicity_score,
                SequenceScoringComputations.laplacian_smoothness,
            ]
        else:
            _positions_times_fns = []
            
        ## Wrap them:
        ## `_fn=fn` binds each function at definition time (2026-12-10 fix: a plain closure made every key call the last function, so `total_distance_traveled` returned track coverage):
        positions_fns_dict = {fn.__name__:(lambda *args, _fn=fn, **kwargs: SequenceScoringComputations._META_bin_wise_wrapper_score_fn(_fn, *args, needs_times=False, **kwargs)) for fn in _positions_fns}
        positions_times_fns_dict = {fn.__name__:(lambda *args, _fn=fn, **kwargs: SequenceScoringComputations._META_bin_wise_wrapper_score_fn(_fn, *args, needs_times=True, **kwargs)) for fn in _positions_times_fns}
        all_bin_wise_computation_fn_dict = get_dict_subset(a_dict=cls.build_all_bin_wise_computation_fn_dict()) # , subset_excludelist=['continuous_seq_sort']
        # all_bin_wise_computation_fn_dict = get_dict_subset(a_dict=SubsequencesPartitioningResultScoringComputations.build_all_bin_wise_subseq_partitioning_computation_fn_dict())
        all_score_computations_fn_dict = {**all_bin_wise_computation_fn_dict, **positions_fns_dict, **positions_times_fns_dict} # a_result, an_epoch_idx, a_decoder_track_length  - 'travel': cls.bin_wise_position_difference, 'coverage': cls.bin_wise_track_coverage_score_fn, 'jump': cls.bin_wise_jump_distance_score, 'max_jump': cls.bin_wise_max_position_jump_distance, 
        return all_score_computations_fn_dict
    

    @classmethod
    def get_all_score_computation_col_names(cls) -> List[str]:
        return list(cls.build_all_score_computations_fn_dict().keys()) + list(SubsequencesPartitioningResultScoringComputations.build_all_bin_wise_subseq_partitioning_computation_fn_dict().keys())
     

    # ==================================================================================================================== #
    # End Computation Functions                                                                                            #
    # ==================================================================================================================== #
    

    @classmethod
    @function_attributes(short_name=None, tags=['heuristic', 'replay', 'score', 'OLDER'], input_requires=[], output_provides=[],
                         uses=['_compute_pos_derivs', 'partition_subsequences_ignoring_repeated_similar_positions', '_compute_total_variation', '_compute_integral_second_derivative', '_compute_stddev_of_diff', 'HeuristicScoresTuple'],
                         used_by=['compute_all_heuristic_scores'], creation_date='2024-02-29 00:00', related_items=[])
    def compute_pho_heuristic_replay_scores(cls, a_result: DecodedFilterEpochsResult, pos_bin_edges: NDArray, an_epoch_idx: int = 1, debug_print=False, use_bin_units_instead_of_realworld:bool=False, max_ignore_bins:float=2, same_thresh_cm: float=6.0, max_jump_distance_cm: float = 60.0, **kwargs) -> HeuristicScoresTuple:
        """ 2024-02-29 - New smart replay heuristic scoring

        
        use_bin_units_instead_of_realworld: bool = True # if False, uses the real-world units (cm/seconds). If True, uses nbin units (n_posbins/n_timebins)
        
        
        For a single_decoder, single_epoch

        a_result: DecodedFilterEpochsResult = a_decoded_filter_epochs_decoder_result_dict['long_LR']

        Want to maximize: longest_nonchanging_sequence, total_congruent_direction_change
        Want to minimize: num_direction_changes

        Usage:
            from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicReplayScoring
            _out_new_scores = {}
            an_epoch_idx: int = 4 # 7
            for a_name, a_result in a_decoded_filter_epochs_decoder_result_dict.items():
                print(f'\na_name: {a_name}')
                _out_new_scores[a_name] = HeuristicReplayScoring.compute_pho_heuristic_replay_scores(a_result=a_result, an_epoch_idx=an_epoch_idx)

            _out_new_scores

            
            
        #TODO 2024-08-01 07:44: - [ ] `np.sign(...)` does not do what I thought it did. It returns *three* possible values for each element: {-1, 0, +1}, not just two {-1, +1} like I thought
        
        """
        assert pos_bin_edges is not None
        # use_bin_units_instead_of_realworld: bool = True # if False, uses the real-world units (cm/seconds). If True, uses nbin units (n_posbins/n_timebins)
        a_p_x_given_n = a_result.p_x_given_n_list[an_epoch_idx] # np.shape(a_p_x_given_n): (62, 9)
        n_time_bins: int = a_result.nbins[an_epoch_idx]
        n_pos_bins: int = np.shape(a_p_x_given_n)[0]

        if use_bin_units_instead_of_realworld:
            time_window_centers = np.arange(n_time_bins) + 0.5 # time-bin units, plot range would then be from (0.0, (float(n_time_bins) + 0.5))
            a_most_likely_positions_list = a_result.most_likely_position_indicies_list[an_epoch_idx] # pos-bins
            if np.ndim(a_most_likely_positions_list) == 2:
                a_most_likely_positions_list = a_most_likely_positions_list.flatten() # WTF is this, shouldn't we only get the x component or is it 2D for a different reason?
            a_most_likely_positions_list = np.asarray(a_most_likely_positions_list, dtype=float)
            a_most_likely_positions_list[a_most_likely_positions_list < 0] = np.nan ## sentinel -1 → NaN

        else:
            time_window_centers = cls._epoch_time_window_centers(a_result, an_epoch_idx)
            a_most_likely_positions_list = a_result.most_likely_positions_list[an_epoch_idx]
            

        # Usage example:
        # # Set the number of adjacent bins you want to include on either side of the peak
        # n_adjacent_position_bins = 0  # or any other integer value you need
        # # a_p_x_given_n should already be defined as a (62, 9) shape array
        # peak_probabilities_with_adjacent, peak_positions = compute_local_peak_probabilities(a_p_x_given_n, n_adjacent_position_bins)
        # print("Local peak probabilities including adjacent position bins for each time bin:", peak_probabilities_with_adjacent)
        # print("Position indices corresponding to the local peaks for each time bin:", peak_positions)
        # Local peak probabilities including adjacent position bins for each time bin: [0.31841 0.321028 0.374347 0.367907 0.2261 0.172176 0.140867 0.0715084 0.172176]
        # Position indices corresponding to the local peaks for each time bin: [55 54 55 58 58 59 57  0 59]
        # Local peak probabilities including adjacent position bins for each time bin: [0.784589 0.785263 0.851714 0.840573 0.607828 0.478891 0.40594 0.185163 0.478891]
        # Position indices corresponding to the local peaks for each time bin: [55 54 55 58 58 59 57  1 59]
        if debug_print:
            print(f'np.shape(a_p_x_given_n): {np.shape(a_p_x_given_n)}')


        track_coverage = np.nansum(a_p_x_given_n, axis=-1) # sum over all time bins
        if debug_print:
            print(f'track_coverage: {track_coverage}')

        # assert n_time_bins > 1, f"n_time_bins must be greater than 1 for the first_order_diff to make any sense, but it it isn't. n_time_bins: {n_time_bins}"

        if n_time_bins <= 1:
            if debug_print:
                print(f"WARN: n_time_bins must be greater than 1 for the first_order_diff to make any sense, but it it isn't. n_time_bins: {n_time_bins}")
            return HeuristicScoresTuple(1, None, None, None, None, None, None, None, None)
        else:

            # The idea here was to look at the most-likely positions and their changes (derivatives) to see if these were predictive of good vs. bad ripples. For example, bad ripples might have extreme accelerations while good ones fall within a narrow window of physiologically consistent accelerations
            position_derivatives_df: pd.DataFrame = _compute_pos_derivs(time_window_centers=time_window_centers, position=a_most_likely_positions_list, debug_print=debug_print)

            ## TODO: reuse the values computed (properly) in `position_derivatives_df` instead of doing it from scratch again here:
            # a_first_order_diff = np.diff(a_most_likely_positions_list, n=1, prepend=[0.0])
            a_first_order_diff = np.diff(a_most_likely_positions_list, n=1, prepend=[a_most_likely_positions_list[0]]) ## #TODO ⚠️ 2024-08-01 07:27: - [ ] :this diff represents the velocity doesn't it, so prepending the position in the first bin makes zero sense. UPDATE: prepend means its prepended to the input before the diff, meaning the first value should always be zero
            
            total_first_order_change: float = np.nansum(a_first_order_diff[1:]) # the *NET* position change over all epoch bins
            epoch_change_direction: float = np.sign(total_first_order_change) # -1.0 or 1.0, the general direction trend for the entire epoch
            
            # Now split the array at each point where a direction change occurs
            # Calculate the signs of the differences
            a_first_order_diff_sign = np.sign(a_first_order_diff)

            ## 2024-05-09 Smarter method that can handle relatively constant decoded positions with jitter:
            partition_result: SubsequencesPartitioningResult = SubsequencesPartitioningResult.init_from_positions_list(a_most_likely_positions_list=a_most_likely_positions_list, pos_bin_edges=pos_bin_edges, max_ignore_bins=max_ignore_bins, same_thresh=same_thresh_cm, max_jump_distance_cm=max_jump_distance_cm) # (a_first_order_diff, same_thresh=same_thresh)
            num_direction_changes: int = len(partition_result.split_indicies)
            direction_change_bin_ratio: float = float(num_direction_changes) / (float(n_time_bins)-1) ## OUT: direction_change_bin_ratio

            if debug_print:
                print(f'num_direction_changes: {num_direction_changes}')
                print(f'direction_change_bin_ratio: {direction_change_bin_ratio}')

            # Split the array at each index where a sign change occurs
            # split_most_likely_positions_arrays = NumpyHelpers.split(a_most_likely_positions_list, partition_result.split_indicies)
            # split_first_order_diff_arrays = NumpyHelpers.split(a_first_order_diff, partition_result.split_indicies)
            split_first_order_diff_arrays = NumpyHelpers.split(a_first_order_diff, partition_result.diff_split_indicies)

            # Pre-2024-05-09 Sequence Determination ______________________________________________________________________________ #
            # continuous_sequence_lengths = [len(a_split_first_order_diff_array) for a_split_first_order_diff_array in split_first_order_diff_arrays]
            # if debug_print:
            #     print(f'continuous_sequence_lengths: {continuous_sequence_lengths}')
            # longest_sequence_length: int = partition_result.longest_sequence_length_no_repeats
            longest_sequence_length: int = partition_result.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=True, should_use_no_repeat_values=False)
            if debug_print:
                print("Longest sequence of time bins without a direction change:", longest_sequence_length)
            # longest_sequence_start_idx: int = np.nanargmax(continuous_sequence_lengths)
            # longest_sequence = split_first_order_diff_arrays[longest_sequence_start_idx]
            
            # longest_sequence_length_ratio: float = partition_result.longest_sequence_length_ratio # float(longest_sequence_length) /  float(n_time_bins) # longest_sequence_length_ratio: the ratio of the bins that form the longest contiguous sequence to the total num bins
            longest_sequence_length_ratio: float = partition_result.get_longest_sequence_length(return_ratio=True, should_ignore_intrusion_bins=True, should_use_no_repeat_values=False)

            # 2024-05-09 Sequence Determination with ignored repeats (not yet working) ___________________________________________ #
            # split_diff_index_subsequence_index_arrays = NumpyHelpers.split(np.arange(partition_result.n_diff_bins), partition_result.diff_split_indicies) # subtract 1 again to get the diff_split_indicies instead
            # no_low_magnitude_diff_index_subsequence_indicies = [v[np.isin(v, partition_result.low_magnitude_change_indicies, invert=True)] for v in split_diff_index_subsequence_index_arrays] # get the list of indicies for each subsequence without the low-magnitude ones
            # num_subsequence_bins = np.array([len(v) for v in split_diff_index_subsequence_index_arrays])
            # num_subsequence_bins_no_repeats = np.array([len(v) for v in no_low_magnitude_diff_index_subsequence_indicies])

            # total_num_subsequence_bins = np.sum(num_subsequence_bins)
            # total_num_subsequence_bins_no_repeats = np.sum(num_subsequence_bins_no_repeats)
            
            # longest_sequence_length_no_repeats: int = np.nanmax(num_subsequence_bins_no_repeats) # Now find the length of the longest non-changing sequence
            # # longest_sequence_no_repeats_start_idx: int = np.nanargmax(num_subsequence_bins_no_repeats)
            
            # longest_sequence_length = longest_sequence_length_no_repeats

            # ## Compensate for repeating bins, not counting them towards the score but also not against.
            # if total_num_subsequence_bins_no_repeats > 0:
            #     longest_sequence_length_ratio: float = float(longest_sequence_length_no_repeats) /  float(total_num_subsequence_bins_no_repeats) # longest_sequence_length_ratio: the ratio of the bins that form the longest contiguous sequence to the total num bins
            # else:
            #     longest_sequence_length_ratio: float = 0.0 # zero it out if they are all repeats


            contiguous_total_change_quantity = [np.nansum(a_split_first_order_diff_array) for a_split_first_order_diff_array in split_first_order_diff_arrays]
            if debug_print:
                print(f'contiguous_total_change_quantity: {contiguous_total_change_quantity}')
            max_total_change_quantity = np.nanmax(np.abs(contiguous_total_change_quantity))
            if debug_print:
                print(f'max_total_change_quantity: {max_total_change_quantity}')

            ## a bin's direction is said to be "congruent" if it's consistent with the general trend in direction across the entire epoch duration.
            ## 2026-12-10 fix: skip index 0 (the synthetic zero step from `prepend`), so the ratio over the n-1 real steps cannot exceed 1:
            real_diffs = a_first_order_diff[1:]
            is_non_congruent_direction_bin = (a_first_order_diff_sign[1:] != epoch_change_direction)
            is_congruent_direction_bins = np.logical_not(is_non_congruent_direction_bin)

            congruent_bin_diffs = real_diffs[is_congruent_direction_bins]
            incongruent_bin_diffs = real_diffs[is_non_congruent_direction_bin]

            congruent_dir_bins_ratio: float = float(len(congruent_bin_diffs)) / float(n_time_bins - 1) # the ratio of the number of tbins where the velocity is moving in the general direction of the trajectory across the whole event. Not a great metric because minor variations around a constant position can dramatically drop score despite not looking bad.
            if debug_print:
                print(f'num_congruent_direction_bins_score: {congruent_dir_bins_ratio}')
            total_congruent_direction_change: float = np.nansum(np.abs(congruent_bin_diffs)) # the total quantity of change in the congruent direction
            total_incongruent_direction_change: float = np.nansum(np.abs(incongruent_bin_diffs))
            if debug_print:
                print(f'total_congruent_direction_change: {total_congruent_direction_change}, total_incongruent_direction_change: {total_incongruent_direction_change}')

            ## 2024-05-09 - New - "integral_second_derivative", "stddev_of_diff"
            total_variation = _compute_total_variation(a_most_likely_positions_list)
            integral_second_derivative = _compute_integral_second_derivative(a_most_likely_positions_list)
            stddev_of_diff = _compute_stddev_of_diff(a_most_likely_positions_list)

            return HeuristicScoresTuple(longest_sequence_length, longest_sequence_length_ratio, direction_change_bin_ratio, congruent_dir_bins_ratio, total_congruent_direction_change,
                                        total_variation=total_variation, integral_second_derivative=integral_second_derivative, stddev_of_diff=stddev_of_diff,
                                        position_derivatives_df=position_derivatives_df)
        

    @classmethod
    def _safe_scalar_score(cls, value) -> float:
        """NaN-safe float for shuffle score arrays."""
        try:
            scalar = float(value)
        except (TypeError, ValueError):
            return np.nan
        if not np.isfinite(scalar):
            return np.nan
        return scalar


    @classmethod
    @function_attributes(short_name=None, tags=['heuristic', 'shuffle', 'computation'], input_requires=[], output_provides=[],
                         uses=['SubsequencesPartitioningResult.compute_shuffle_scalar_scores', 'forwardicity_score', 'cls.build_all_bin_wise_computation_fn_dict'],
                         used_by=['DecodedEpochScoreShuffle._shuffle_and_decode_scores'], creation_date='2026-10-26 00:00', related_items=[])
    def compute_shuffle_heuristic_score_arrays(cls, track_templates: TrackTemplates, a_decoded_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult], use_bin_units_instead_of_realworld: bool=False, max_ignore_bins: float=2, same_thresh_cm: Optional[float]=None, max_jump_distance_cm: float=60.0, decoder_names: Optional[List[str]]=None, **kwargs) -> Dict[str, NDArray]:
        """Lightweight heuristic scores for shuffle nulls.

        Uses the shuffle-only scalar path (no info DataFrames) per decoder×epoch, then MAP-only scores (`travel`, `coverage`, `avg_jump_cm`).

        Does **not** call `compute_pho_heuristic_replay_scores` (OLDER re-partition path) and does **not** mutate `filter_epochs`.

        `same_thresh_cm` defaults to 5% of Long track length (≈10.7), matching real pipeline heuristic scoring.

        Returns:
            Dict[metric_name, NDArray] with each array shape (n_epochs, n_decoders).
        """
        if decoder_names is None:
            decoder_names = list(a_decoded_filter_epochs_decoder_result_dict.keys())
        n_decoders: int = len(decoder_names)
        first_result = a_decoded_filter_epochs_decoder_result_dict[decoder_names[0]]
        n_epochs: int = int(first_result.num_filter_epochs)
        xbin_edges: NDArray = deepcopy(track_templates.long_LR_decoder.xbin)
        decoder_track_length_dict = track_templates.get_track_length_dict()
        if same_thresh_cm is None:
            ## Align with real pipeline: 5% of Long track length (≈10.7), not the old default 6.0
            same_thresh_cm = float(0.05 * float(decoder_track_length_dict.get('long_LR', 214.0)))

        partition_score_fn_dict = SubsequencesPartitioningResultScoringComputations.build_all_bin_wise_subseq_partitioning_computation_fn_dict()
        partition_metric_names: List[str] = [name for name in partition_score_fn_dict.keys() if name not in FORWARDICITY_SCORE_COL_NAMES]
        map_score_fn_dict = cls.build_all_bin_wise_computation_fn_dict()
        map_score_fn_items = list(map_score_fn_dict.items())
        map_metric_names: List[str] = list(map_score_fn_dict.keys())
        all_metric_names: List[str] = partition_metric_names + list(FORWARDICITY_SCORE_COL_NAMES) + map_metric_names
        metric_arrays: Dict[str, NDArray] = {metric_name: np.full((n_epochs, n_decoders), np.nan, dtype=float) for metric_name in all_metric_names}

        for decoder_idx, a_name in enumerate(decoder_names):
            a_result = a_decoded_filter_epochs_decoder_result_dict[a_name]
            if a_result is None:
                continue
            a_decoder_track_length: float = decoder_track_length_dict.get(a_name, decoder_track_length_dict['long_LR'])
            n_this_epochs: int = int(a_result.num_filter_epochs)
            most_likely_decoder_direction: Optional[float] = DECODER_DIRECTION_MAP.get(a_name)
            for an_epoch_idx in np.arange(n_this_epochs):
                try:
                    scalar_dict, main_positions = SubsequencesPartitioningResult.compute_shuffle_scalar_scores(a_result.most_likely_positions_list[int(an_epoch_idx)], pos_bin_edges=xbin_edges, max_ignore_bins=int(max_ignore_bins), same_thresh=same_thresh_cm, max_jump_distance_cm=max_jump_distance_cm, decoder_track_length=a_decoder_track_length)
                except Exception:
                    continue
                for score_computation_name in partition_metric_names:
                    try:
                        value = scalar_dict.get(score_computation_name, np.nan)
                        metric_arrays[score_computation_name][an_epoch_idx, decoder_idx] = cls._safe_scalar_score(value)
                    except Exception:
                        metric_arrays[score_computation_name][an_epoch_idx, decoder_idx] = np.nan
                ## END for score_computation_name in partition_metric_names....

                try:
                    forwardicity, (ratio_major_aligned_bins, ratio_decoder_aligned_bins) = forwardicity_score(most_likely_positions_arr=main_positions, most_likely_decoder_direction=most_likely_decoder_direction, debug_print=False)
                    if ratio_major_aligned_bins is None:
                        ratio_major_aligned_bins = np.nan
                    metric_arrays['forwardicity'][an_epoch_idx, decoder_idx] = cls._safe_scalar_score(float(forwardicity) if np.isfinite(forwardicity) else np.nan)
                    metric_arrays['ratio_major_aligned_bins'][an_epoch_idx, decoder_idx] = cls._safe_scalar_score(float(ratio_major_aligned_bins) if np.isfinite(ratio_major_aligned_bins) else np.nan)
                    metric_arrays['ratio_decoder_aligned_bins'][an_epoch_idx, decoder_idx] = cls._safe_scalar_score((float(ratio_decoder_aligned_bins) if (ratio_decoder_aligned_bins is not None and np.isfinite(ratio_decoder_aligned_bins)) else np.nan))
                except Exception:
                    pass
                for score_computation_name, computation_fn in map_score_fn_items:
                    try:
                        metric_arrays[score_computation_name][an_epoch_idx, decoder_idx] = cls._safe_scalar_score(computation_fn(a_result=a_result, an_epoch_idx=int(an_epoch_idx), a_decoder_track_length=a_decoder_track_length))
                    except Exception:
                        metric_arrays[score_computation_name][an_epoch_idx, decoder_idx] = np.nan
                ## END for score_computation_name, computation_fn in map_score_fn_items....

            ## END for an_epoch_idx in np.arange(n_this_epochs)....

        ## END for decoder_idx, a_name in enumerate(decoder_names)....

        return metric_arrays


    @classmethod
    @function_attributes(short_name=None, tags=['heuristic', 'MAIN', 'computation'], input_requires=[], output_provides=[], uses=['cls.compute_pho_heuristic_replay_scores', 'cls.build_all_score_computations_fn_dict'], used_by=['_decoded_epochs_heuristic_scoring'], creation_date='2024-03-12 00:59', related_items=[])
    def compute_all_heuristic_scores(cls, track_templates: TrackTemplates, a_decoded_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult], use_bin_units_instead_of_realworld:bool=False, max_ignore_bins:float=2, same_thresh_cm: float=6.0, max_jump_distance_cm: float = 60.0, **kwargs) -> Tuple[Dict[types.DecoderName, DecodedFilterEpochsResult], Dict[types.DecoderName, pd.DataFrame], Dict[types.DecoderName, List[SubsequencesPartitioningResult]]]:
        """ Computes all heuristic scoring metrics (for each epoch) and adds them to the DecodedFilterEpochsResult's .filter_epochs as columns
        
        Directly called by the global computation function `_decoded_epochs_heuristic_scoring`
        
        from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import compute_all_heuristic_scores

        a_decoded_filter_epochs_decoder_result_dict, _out_new_scores, partition_result_dict = HeuristicReplayScoring.compute_all_heuristic_scores(a_decoded_filter_epochs_decoder_result_dict=a_decoded_filter_epochs_decoder_result_dict)

        
        """
        from neuropy.utils.indexing_helpers import PandasHelpers
        
        # pos_bounds = [np.min([track_templates.long_LR_decoder.xbin, track_templates.short_LR_decoder.xbin]), np.max([track_templates.long_LR_decoder.xbin, track_templates.short_LR_decoder.xbin])] # [37.0773897438341, 253.98616538463315]
        num_pos_bins: int = track_templates.long_LR_decoder.n_xbin_centers
        xbin_edges: NDArray = deepcopy(track_templates.long_LR_decoder.xbin)
        decoder_track_length_dict = track_templates.get_track_length_dict()  # {'long_LR': 214.0, 'long_RL': 214.0, 'short_LR': 144.0, 'short_RL': 144.0}
        
        # computation_fn_kwargs_dict: passed to each score function to specify additional required parameters
        computation_fn_kwargs_dict = {
            'main_contiguous_subsequence_len': dict(same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, same_thresh_fraction_of_track=None, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=deepcopy(xbin_edges)),
            'continuous_seq_len_ratio_no_repeats': dict(same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, same_thresh_fraction_of_track=None, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=deepcopy(xbin_edges)),
            'continuous_seq_sort': dict(same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, same_thresh_fraction_of_track=None, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=deepcopy(xbin_edges)),
            'sweep_score':  dict(same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, same_thresh_fraction_of_track=None, max_jump_distance_cm=max_jump_distance_cm, num_pos_bins=num_pos_bins, pos_bin_edges=deepcopy(xbin_edges)),
            'track_coverage_score':  dict(same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, same_thresh_fraction_of_track=None, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=deepcopy(xbin_edges)),
            'total_distance_traveled': dict(same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, same_thresh_fraction_of_track=None, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=deepcopy(xbin_edges)),
        } | {k:deepcopy(dict(same_thresh_cm=same_thresh_cm, max_ignore_bins=max_ignore_bins, same_thresh_fraction_of_track=None, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=deepcopy(xbin_edges))) for k in ['mseq_len', 'mseq_len_ignoring_intrusions',
                                                                                                                                                                                                                            'mseq_len_ignoring_intrusions_and_repeats', 'mseq_len_ratio_ignoring_intrusions_and_repeats', 'mseq_tcov', 'mseq_dtrav']}
        # computation_fn_kwargs_dict: passed to each score function to specify additional required parameters
        if computation_fn_kwargs_dict is None:
            raise NotImplementedError(f'YOU BETTER PASS ONE! 2024-12-05')
        
        all_score_computations_fn_dict = cls.build_all_score_computations_fn_dict()
        all_subseq_partitioning_score_computations_fn_dict = SubsequencesPartitioningResultScoringComputations.build_all_bin_wise_subseq_partitioning_computation_fn_dict()
        
        # BEGIN EXPAND cls._run_all_score_computations _______________________________________________________________________ #

        ## INPUTS: a_decoded_filter_epochs_decoder_result_dict, decoder_track_length_dict
        partition_result_dict: Dict[types.DecoderName, List[SubsequencesPartitioningResult]] = {} # SubsequencesPartitioningResult
        # END for `a_decoded_filter_epochs_decoder_result_dict`
        ## OUTPUTS: all_epochs_scores_dict, all_epochs_scores_df
        # all_epochs_scores_df = pd.DataFrame(all_epochs_scores_dict)
        
        _out_new_scores: Dict[str, pd.DataFrame] = {}
        
        for a_name, a_result in a_decoded_filter_epochs_decoder_result_dict.items():
            ## all four decoders are guaranteed to be independent
            # Performs the score computations specified in `all_score_computations_fn_dict` 
            # Idea is to have a general format for the functions that can be ran, and this function loops through all of them passing them what they need to run (all decoders, all epochs) and then collects their outputs to get simple DataFrames of scores for each epoch.
            
            a_decoder_track_length: float = decoder_track_length_dict[a_name]

            _all_epochs_scores_dict = {} # holds a single flat dataframe with scores from across all decoders
            _separate_decoder_new_scores_df = {} # holds one df for each decoder name in a_decoded_filter_epochs_decoder_result_dict
            _a_separate_decoder_new_scores_dict = {}
            # _a_separate_decoder_partition_result_dict: Dict[types.DecoderName, List[SubsequencesPartitioningResult]] = {} # SubsequencesPartitioningResult

            partition_result_dict[a_name] = [SubsequencesPartitioningResultScoringComputations._META_build_epoch_SubsequencesPartitioningResult(a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length, same_thresh_cm=same_thresh_cm, max_ignore_bins=int(max_ignore_bins), same_thresh_fraction_of_track=None, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=deepcopy(xbin_edges)) for an_epoch_idx in np.arange(a_result.num_filter_epochs)]


            ## compute all `subseq_partitioning` scores for this decoder:
            for score_computation_name, computation_fn in all_subseq_partitioning_score_computations_fn_dict.items():
                score_name: str = score_computation_name # bin_wise_position_difference.short_name or bin_wise_position_difference.__name__
                single_decoder_column_name = f"{score_name}"
                unique_full_decoder_score_column_name: str = f"{score_name}_{a_name}"

                # 'main_contiguous_subsequence_len_short_LR'
                if score_computation_name in FORWARDICITY_SCORE_COL_NAMES:
                    _all_epochs_scores_dict[unique_full_decoder_score_column_name] = [computation_fn(partition_result=a_partition_result, a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length, pos_bin_edges=xbin_edges, decoder_name=a_name) for an_epoch_idx, a_partition_result in enumerate(partition_result_dict[a_name])]
                else:
                    _all_epochs_scores_dict[unique_full_decoder_score_column_name] = [computation_fn(partition_result=a_partition_result, a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length, pos_bin_edges=xbin_edges) for an_epoch_idx, a_partition_result in enumerate(partition_result_dict[a_name])]
                _a_separate_decoder_new_scores_dict[single_decoder_column_name] = deepcopy(_all_epochs_scores_dict[unique_full_decoder_score_column_name]) # a single column, all epochs
            ## END for score_computation_name, computation_fn in all_subseq_partitioning_score_computations_fn_dict.items()....
            

            ## compute all scores for this decoder:
            for score_computation_name, computation_fn in all_score_computations_fn_dict.items():
                score_name: str = score_computation_name # bin_wise_position_difference.short_name or bin_wise_position_difference.__name__
                single_decoder_column_name = f"{score_name}"
                unique_full_decoder_score_column_name: str = f"{score_name}_{a_name}"

                # 'main_contiguous_subsequence_len_short_LR'
                _all_epochs_scores_dict[unique_full_decoder_score_column_name] = [computation_fn(a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length, **computation_fn_kwargs_dict.get(score_computation_name, {})) for an_epoch_idx in np.arange(a_result.num_filter_epochs)]
                _a_separate_decoder_new_scores_dict[single_decoder_column_name] = deepcopy(_all_epochs_scores_dict[unique_full_decoder_score_column_name]) # a single column, all epochs
            # END for all_score_computations_fn_dict
            


            ## once done with all scores for this decoder, have `_a_separate_decoder_new_scores_dict`:
            _separate_decoder_new_scores_df[a_name] =  pd.DataFrame(_a_separate_decoder_new_scores_dict)
            assert np.shape(_separate_decoder_new_scores_df[a_name])[0] == np.shape(a_result.filter_epochs)[0], f"np.shape(separate_decoder_new_scores_df[a_name])[0]: {np.shape(_separate_decoder_new_scores_df[a_name])[0]} != np.shape(a_result.filter_epochs)[0]: {np.shape(a_result.filter_epochs)[0]}"
            a_result.filter_epochs = PandasHelpers.adding_additional_df_columns(original_df=a_result.filter_epochs, additional_cols_df=_separate_decoder_new_scores_df[a_name]) # update the filter_epochs with the new columns
            

            _out_new_scores[a_name] =  pd.DataFrame([asdict(cls.compute_pho_heuristic_replay_scores(a_result=a_result, an_epoch_idx=an_epoch_idx, pos_bin_edges=deepcopy(xbin_edges), use_bin_units_instead_of_realworld=use_bin_units_instead_of_realworld, max_ignore_bins=max_ignore_bins, same_thresh_cm=same_thresh_cm, max_jump_distance_cm=max_jump_distance_cm), filter=lambda a, v: a.name not in ['position_derivatives_df']) for an_epoch_idx in np.arange(a_result.num_filter_epochs)])
            assert np.shape(_out_new_scores[a_name])[0] == np.shape(a_result.filter_epochs)[0], f"np.shape(_out_new_scores[a_name])[0]: {np.shape(_out_new_scores[a_name])[0]} != np.shape(a_result.filter_epochs)[0]: {np.shape(a_result.filter_epochs)[0]}"
            a_result.filter_epochs = PandasHelpers.adding_additional_df_columns(original_df=a_result.filter_epochs, additional_cols_df=_out_new_scores[a_name]) # update the filter_epochs with the new columns
        # END for a_name, a_result in....

        return a_decoded_filter_epochs_decoder_result_dict, _out_new_scores, partition_result_dict


    # ==================================================================================================================== #
    # OLD/UNINTEGRATED                                                                                                     #
    # ==================================================================================================================== #

    # # Single-time bin metrics: `sb_metric_*` ____________________________________________________________________________________________ #
    # # these metrics act on a single decoded time bin
    # def sb_metric_position_spread(self):
    #     """ provides a metric that punishes diffuse decoded posterior positions. For example, a posterior bin with two peaks far apart from one another. """
    #     pass


    # # Across time-bin metrics ____________________________________________________________________________________________ #
    # # These metrics operate on a series of decoded posteriors (multiple time bins)
    # def metric_position_covered_distance(self, a_p_x_given_n: NDArray, time_window_centers):
    #     """ provides a metric that punishes posteriors focused only on a small fraction of the environment, favoring those that sweep the track """
    #     # max_indicies = a_p_x_given_n.idxmax(axis=0)
    #     # a_first_order_diff = np.diff(max_indicies, n=1, prepend=[max_indicies[0]])
    #     pass


    @staticmethod
    def _add_lap_extended_info_columns(filter_epochs: pd.DataFrame, t_start, t_delta, t_end, labels_column_name='lap_id'):
        """ Ensures the laps df passed has the required track and directional information ('maze_id', 'lap_dir'], and from this info builds a new 'truth_decoder_name' column containing the name of the decoder built from the corresponding lap
        
        Usage:    
            from neuropy.core.epoch import ensure_dataframe
            from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import _add_lap_extended_info_columns

            ## INPUTS: all_directional_laps_filter_epochs_decoder_result_value, labels_column_name
            # Creates Columns: 'maze_id', 'truth_decoder_name':
            labels_column_name='label'
            # labels_column_name='lap_id'
            filter_epochs = ensure_dataframe(all_directional_laps_filter_epochs_decoder_result_value.filter_epochs)
            filter_epochs, all_epochs_position_derivatives_df = _add_lap_extended_info_columns(filter_epochs, labels_column_name=labels_column_name)
            filter_epochs

        """
        from neuropy.core.epoch import Epoch, ensure_dataframe
        ## INPUTS: filter_epochs: pd.DataFrame
        filter_epochs = ensure_dataframe(filter_epochs).epochs.adding_maze_id_if_needed(t_start, t_delta, t_end, replace_existing=True, labels_column_name=labels_column_name)
        # Creates Columns: 'truth_decoder_name':
        lap_dir_keys = ['LR', 'RL']
        maze_id_keys = ['long', 'short']
        filter_epochs['truth_decoder_name'] = filter_epochs['maze_id'].map(dict(zip(np.arange(len(maze_id_keys)), maze_id_keys))) + '_' + filter_epochs['lap_dir'].map(dict(zip(np.arange(len(lap_dir_keys)), lap_dir_keys)))
        return filter_epochs



@function_attributes(short_name=None, tags=['UNUSED'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-03-13 15:57', related_items=[])
def compute_local_peak_probabilities(probs, n_adjacent: int):
    n_positions, n_time_bins = probs.shape
    local_peak_probabilities = np.zeros(n_time_bins)
    peak_position_indices = np.zeros(n_time_bins, dtype=int)

    for t in range(n_time_bins):
        time_slice = probs[:, t]
        for pos in range(n_positions):
            # The lower and upper bounds ensuring we don't go beyond the array bounds
            lower_bound = max(pos - n_adjacent, 0)
            upper_bound = min(pos + n_adjacent + 1, n_positions)  # The upper index is exclusive

            # Summing the local probabilities, including the adjacent bins
            local_sum = np.nansum(time_slice[lower_bound:upper_bound])

            # If this local sum is higher than a previous local peak, we record it
            if local_sum > local_peak_probabilities[t]:
                local_peak_probabilities[t] = local_sum
                peak_position_indices[t] = pos  # Save the position index

    return local_peak_probabilities, peak_position_indices


# For a decoded posterior probability matrix t `a_p_x_given_n` where `np.shape(a_p_x_given_n): (62, 9) = (n_pos_bins, n_time_bins)`, how do I get a boolean matrix with zeros everywhere except at the location of the position bin with the peak value for each time bin? How would I expand this peaks_mask_matrix to include the elements adjacent to the peaks?


def get_peaks_mask(a_p_x_given_n):
    """
    Returns a boolean mask matrix with True values at the position bins
    with the peak value for each time bin.
    """
    peaks_mask = np.zeros_like(a_p_x_given_n, dtype=bool)
    for t in range(a_p_x_given_n.shape[1]):  # iterate over time bins
        peaks_mask[np.argmax(a_p_x_given_n[:, t]), t] = True
    return peaks_mask

def expand_peaks_mask(peaks_mask, kernel=np.ones((3, 3))):
    """
    Expands the peaks_mask to include adjacent elements using a convolution kernel.

    Usage:
        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import get_peaks_mask, expand_peaks_mask
        
        a_p_x_given_n = np.random.rand(62, 9)  # dummy data
        peaks_mask = get_peaks_mask(a_p_x_given_n)
        expanded_mask = expand_peaks_mask(peaks_mask) # expand in both position and time
        expanded_mask = expand_peaks_mask(peaks_mask, kernel=np.ones((3, 1))) # expand only in position

        expanded_mask

    """
    expanded_mask = convolve(peaks_mask.astype(int), kernel, mode='constant') >= 1
    return expanded_mask




# ==================================================================================================================== #
# 2023-12-21 - Inversion Count Concept                                                                                 #
# ==================================================================================================================== #

@metadata_attributes(short_name=None, tags=['inversion-count', 'heuristic', 'concept', 'untested', 'UNUSED'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2023-12-21 00:00', related_items=[])
class InversionCount:
    """ 2023-12-21 - "Inversion Count" Quantification of Order (as an alternative to Spearman?

        computes the number of swap operations required to sort the list `arr` 



    # Example usage

        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import InversionCount
        # list1 = [3, 1, 5, 2, 4]
        list1 = [1, 2, 4, 3, 5] # 1
        list1 = [1, 3, 4, 5, 2] # 3
        num_swaps = count_swaps_to_sort(list1)
        print("Number of swaps required:", num_swaps)

        >>> Number of swaps required: 3



    """
    @classmethod
    def merge_sort_and_count(cls, arr):
        """ Inversion Count - computes the number of swap operations required to sort the list `arr` 
        """
        if len(arr) <= 1:
            return arr, 0

        mid = len(arr) // 2
        left, count_left = cls.merge_sort_and_count(arr[:mid])
        right, count_right = cls.merge_sort_and_count(arr[mid:])
        merged, count_split = cls.merge_and_count(left, right)

        return merged, (count_left + count_right + count_split)

    @classmethod
    def merge_and_count(cls, left, right):
        """ Inversion Count """
        merged = []
        count = 0
        i = j = 0

        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                count += len(left) - i
                j += 1

        merged.extend(left[i:])
        merged.extend(right[j:])
        return merged, count

    @classmethod
    def count_swaps_to_sort(cls, arr):
        _, swaps = cls.merge_sort_and_count(arr)
        return swaps



@metadata_attributes(short_name=None, tags=['heuristic', 'threshold', 'filtering'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-17 02:15', related_items=[])
class HeuristicThresholdFiltering:
    """ Handles sorting epoch_dfs according to heuristic column requirements
    
    
    from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicThresholdFiltering
    example_decoder_name = 'long_LR'
    all_epoch_result: DecodedFilterEpochsResult = deepcopy(filtered_decoder_filter_epochs_decoder_result_dict[example_decoder_name])
    included_filter_epoch_result: DecodedFilterEpochsResult = deepcopy(high_heuristic_only_filtered_decoder_filter_epochs_decoder_result_dict[example_decoder_name])
    all_epoch_result, included_filter_epoch_result, (_, included_filter_epoch_times_to_all_epoch_index_arr) = HeuristicThresholdFiltering.get_filtered_result(all_epoch_result=all_epoch_result,
                                                                                                            included_filter_epoch_result=included_filter_epoch_result, start_col_name='start'
    )
    
    
    
    Usage 2:
    
        # INPUTS: directional_decoders_epochs_decode_result: DecoderDecodedEpochsResult
        session_name: str = curr_active_pipeline.session_name
        t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
        directional_decoders_epochs_decode_result.ripple_weighted_corr_merged_df = DecoderDecodedEpochsResult.add_session_df_columns(directional_decoders_epochs_decode_result.ripple_weighted_corr_merged_df, session_name=session_name, time_bin_size=None, t_start=t_start, curr_session_t_delta=t_delta, t_end=t_end, time_col='ripple_start_t')
        directional_decoders_epochs_decode_result.ripple_simple_pf_pearson_merged_df = DecoderDecodedEpochsResult.add_session_df_columns(directional_decoders_epochs_decode_result.ripple_simple_pf_pearson_merged_df, session_name=session_name, time_bin_size=None, t_start=t_start, curr_session_t_delta=t_delta, t_end=t_end, time_col='ripple_start_t')
            
        directional_decoders_epochs_decode_result.ripple_weighted_corr_merged_df = PandasHelpers.dropping_duplicated_df_columns(df=directional_decoders_epochs_decode_result.ripple_weighted_corr_merged_df)
        directional_decoders_epochs_decode_result.ripple_simple_pf_pearson_merged_df = PandasHelpers.dropping_duplicated_df_columns(df=directional_decoders_epochs_decode_result.ripple_simple_pf_pearson_merged_df)
        # duplicated_columns, duplicated_columns_dict = PandasHelpers.find_duplicated_df_columns(df=ripple_weighted_corr_merged_df, print_duplicated_columns=True)
        ripple_weighted_corr_merged_df = PandasHelpers.dropping_duplicated_df_columns(df=directional_decoders_epochs_decode_result.ripple_weighted_corr_merged_df)
        ripple_simple_pf_pearson_merged_df = PandasHelpers.dropping_duplicated_df_columns(df=directional_decoders_epochs_decode_result.ripple_simple_pf_pearson_merged_df)

        ripple_merged_complete_epoch_stats_df: pd.DataFrame = PandasHelpers.dropping_duplicated_df_columns(df=directional_decoders_epochs_decode_result.build_complete_all_scores_merged_df())

        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import HeuristicThresholdFiltering
        ripple_merged_complete_epoch_stats_df, (included_heuristic_ripple_start_times, excluded_heuristic_ripple_start_times) = HeuristicThresholdFiltering.add_columns(df=ripple_merged_complete_epoch_stats_df)
        high_heuristic_only_filtered_decoder_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult] = {a_name:a_result.filtered_by_epoch_times(included_heuristic_ripple_start_times) for a_name, a_result in filtered_decoder_filter_epochs_decoder_result_dict.items()} # working filtered
        low_heuristic_only_filtered_decoder_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult] = {a_name:a_result.filtered_by_epoch_times(excluded_heuristic_ripple_start_times) for a_name, a_result in filtered_decoder_filter_epochs_decoder_result_dict.items()} # working filtered


    
    """
    # filter_thresholds_dict = {'mseq_len_ignoring_intrusions_and_repeats': 4, 'mseq_tcov': 0.35 }
    filter_thresholds_dict = {'mseq_len_ignoring_intrusions': 5, 'mseq_tcov': 0.35 } # 'mseq_len_ratio_ignoring_intrusions_and_repeats', 'mseq_dtrav'
    
    # df_is_included_criteria_dict = {a_col_name:(lambda df: (df[f'overall_best_{a_col_name}'] >= a_thresh)) for a_col_name, a_thresh in filter_thresholds_dict.items()}
    # df_is_included_criteria_dict = lambda df: {a_col_name:(df[f'overall_best_{a_col_name}'] >= a_thresh) for a_col_name, a_thresh in filter_thresholds_dict.items()}
    # df_is_included_criteria_fn = lambda df: NumpyHelpers.logical_and(*[(df[f'overall_best_{a_col_name}'] >= a_thresh) for a_col_name, a_thresh in filter_thresholds_dict.items()]) ## GOOD
    # df_is_included_criteria_fn = lambda df: NumpyHelpers.logical_and(*[(df[f'overall_best_{a_col_name}'] >= a_thresh) for a_col_name, a_thresh in filter_thresholds_dict.items()])
    @classmethod
    def df_is_included_criteria_fn(cls, df: pd.DataFrame):
        """ enforces that the criteria must be met for the same DECODER within the epoch, not split amongst two different decoders. 
        Captures: filter_thresholds_dict
        """
        specific_decoder_name_list = [f'long_LR', f'long_RL', f'short_LR', f'short_RL']
        filter_thresholds_dict = deepcopy(cls.filter_thresholds_dict)
        _across_decoders_arr = []
        for a_decoder_name in specific_decoder_name_list:
            _across_decoders_arr.append(NumpyHelpers.logical_and(*[(df[f'{a_col_name}_{a_decoder_name}'] >= a_thresh) for a_col_name, a_thresh in deepcopy(filter_thresholds_dict).items()])) ## only returns True if all conditions hold for the specific decoder
            
        _across_decoders_arr = np.vstack(_across_decoders_arr)
        # _across_decoders_arr.shape # (4, 412)
        does_any_decoder_pass_heuristic_critiera = np.any(_across_decoders_arr, axis=0)
        return does_any_decoder_pass_heuristic_critiera

    @classmethod
    def df_is_excluded_criteria_fn(cls, df: pd.DataFrame):
        return np.logical_not(cls.df_is_included_criteria_fn(df=df))
    
    @function_attributes(short_name=None, tags=['dataframe'], input_requires=[], output_provides=['is_included_by_heuristic_criteria'], uses=[], used_by=[], creation_date='2024-12-17 02:12', related_items=[])
    @classmethod
    def add_columns(cls, df: pd.DataFrame, start_col_name: str = 'ripple_start_t', override_filter_thresholds_dict=None, allow_overwrite_extant:bool=True) -> Tuple[pd.DataFrame, Tuple]:
        """ 
                    start_col_name: str = 'start'
                    
        Adds/Updates: ['is_included_by_heuristic_criteria']
                    

        Usage:
            ripple_merged_complete_epoch_stats_df, (included_heuristic_ripple_start_times, excluded_heuristic_ripple_start_times) = HeuristicThresholdFiltering.add_columns(df=ripple_merged_complete_epoch_stats_df)
            high_heuristic_only_filtered_decoder_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult] = {a_name:a_result.filtered_by_epoch_times(included_heuristic_ripple_start_times) for a_name, a_result in filtered_decoder_filter_epochs_decoder_result_dict.items()} # working filtered
            low_heuristic_only_filtered_decoder_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult] = {a_name:a_result.filtered_by_epoch_times(excluded_heuristic_ripple_start_times) for a_name, a_result in filtered_decoder_filter_epochs_decoder_result_dict.items()} # working filtered


        """
        from neuropy.utils.mixins.time_slicing import TimeColumnAliasesProtocol

        start_col_name: str = TimeColumnAliasesProtocol.find_first_extant_suitable_columns_name(df, col_connonical_name='start', required_columns_synonym_dict={"start":['begin','start_t','ripple_start_t'], "stop":['end','stop_t']}, should_raise_exception_on_fail=True)

        assert PandasHelpers.require_columns(df, required_columns=[start_col_name], print_missing_columns=True)
        if override_filter_thresholds_dict is not None:
            _tmp_backup_default_filter_thresholds_dict = deepcopy(cls.filter_thresholds_dict)
            cls.filter_thresholds_dict = override_filter_thresholds_dict ## update
        else:
            _tmp_backup_default_filter_thresholds_dict = None
            
        if ('is_included_by_heuristic_criteria' not in df.columns) or allow_overwrite_extant:
            ## create it
            # 

            # column_prefix: str = 'overall_best'
            # filter_thresholds_dict = {'mseq_len_ignoring_intrusions_and_repeats': 4, 'mseq_tcov': 0.35 }
            # df_is_included_criteria_fn = lambda df: NumpyHelpers.logical_and(*[(df[f'overall_best_{a_col_name}'] >= a_thresh) for a_col_name, a_thresh in filter_thresholds_dict.items()])
            # df_is_included_criteria_fn = lambda df: NumpyHelpers.logical_and(*[(df[f'{a_col_name}_long_LR', f'{a_col_name}_long_RL', f'{a_col_name}_short_LR', f'{a_col_name}_short_RL'] >= a_thresh) for a_col_name, a_thresh in filter_thresholds_dict.items()])
            # df_is_included_criteria_fn = lambda df: NumpyHelpers.logical_and(*[(df[f'{a_col_name}_long_LR', f'{a_col_name}_long_RL', f'{a_col_name}_short_LR', f'{a_col_name}_short_RL'] >= a_thresh) for a_col_name, a_thresh in filter_thresholds_dict.items()])
            # df_is_included_criteria_fn = lambda df: NumpyHelpers.logical_and(*[(df[f'{a_col_name}'] >= a_thresh) for a_col_name, a_thresh in filter_thresholds_dict.items()])
            # df_is_excluded_criteria_fn = lambda df: np.logical_not(df_is_included_criteria_fn(df=df))
            # assert PandasHelpers.require_columns(df, required_columns=list(filter_thresholds_dict.keys()), print_missing_columns=True)
            included_heuristic_ripple_start_times = df[cls.df_is_included_criteria_fn(df)][start_col_name].values
            excluded_heuristic_ripple_start_times = df[cls.df_is_excluded_criteria_fn(df)][start_col_name].values
            df['is_included_by_heuristic_criteria'] = False # default to False
            df.loc[df.epochs.find_data_indicies_from_epoch_times(included_heuristic_ripple_start_times), 'is_included_by_heuristic_criteria'] = True ## adds the ['is_included_by_heuristic_criteria'] column
            
        # end if
        
        if _tmp_backup_default_filter_thresholds_dict is not None:
            ## restore the default
            cls.filter_thresholds_dict = _tmp_backup_default_filter_thresholds_dict
            
        return df, (included_heuristic_ripple_start_times, excluded_heuristic_ripple_start_times)
    

    @function_attributes(short_name=None, tags=['dataframe'], input_requires=[], output_provides=['is_included_by_heuristic_criteria'], uses=[], used_by=[], creation_date='2024-12-17 02:12', related_items=[])
    @classmethod
    def get_filtered_result(cls, all_epoch_result: DecodedFilterEpochsResult, included_filter_epoch_result: DecodedFilterEpochsResult, start_col_name: str = 'ripple_start_t', override_filter_thresholds_dict=None) -> pd.DataFrame:
        """ filters the result 
        
        example_decoder_name = 'long_LR'
        all_epoch_result: DecodedFilterEpochsResult = deepcopy(filtered_decoder_filter_epochs_decoder_result_dict[example_decoder_name])
        included_filter_epoch_result: DecodedFilterEpochsResult = deepcopy(high_heuristic_only_filtered_decoder_filter_epochs_decoder_result_dict[example_decoder_name])
        
        
        """
        
        # all_epoch_result: DecodedFilterEpochsResult = deepcopy(filtered_decoder_filter_epochs_decoder_result_dict[example_decoder_name])
        all_filter_epochs_df: pd.DataFrame = deepcopy(all_epoch_result.filter_epochs)

        
        # included_filter_epoch_result: DecodedFilterEpochsResult = deepcopy(low_heuristic_only_filtered_decoder_filter_epochs_decoder_result_dict[example_decoder_name])

        included_filter_epochs_df: pd.DataFrame = deepcopy(included_filter_epoch_result.filter_epochs)
        included_filter_epochs_df, (included_heuristic_ripple_start_times, excluded_heuristic_ripple_start_times) = cls.add_columns(df=included_filter_epochs_df, start_col_name=start_col_name, override_filter_thresholds_dict=override_filter_thresholds_dict)
        included_filter_epoch_result.filter_epochs = included_filter_epochs_df ## re-assign to update result

        # included_filter_epoch_times = included_filter_epochs_df[['start', 'stop']].to_numpy() # Both 'start', 'stop' column matching
        # included_filter_epoch_times = included_filter_epochs_df['start'].to_numpy() # Both 'start', 'stop' column matching
        included_filter_epoch_times = deepcopy(included_heuristic_ripple_start_times)

        included_filter_epoch_times_to_all_epoch_index_map = included_filter_epoch_result.find_epoch_times_to_data_indicies_map(epoch_times=included_filter_epoch_times)
        included_filter_epoch_times_to_all_epoch_index_arr: NDArray = included_filter_epoch_result.find_data_indicies_from_epoch_times(epoch_times=included_filter_epoch_times)
        # len(included_filter_epoch_times_to_all_epoch_index_arr)
        
        # Update the all_epochs dict _________________________________________________________________________________________ #
        # all_filter_epochs_df['is_included_by_heuristic_criteria'] = False # default to False
        # all_filter_epochs_df.loc[all_filter_epochs_df.epochs.find_data_indicies_from_epoch_times(included_heuristic_ripple_start_times), 'is_included_by_heuristic_criteria'] = True
        
        all_filter_epochs_df, (included_heuristic_ripple_start_times, excluded_heuristic_ripple_start_times) = cls.add_columns(df=all_filter_epochs_df, start_col_name=start_col_name, override_filter_thresholds_dict=override_filter_thresholds_dict)
        all_epoch_result.filter_epochs = all_filter_epochs_df ## re-assign to update result
        
        return all_epoch_result, included_filter_epoch_result, (included_filter_epoch_times_to_all_epoch_index_map, included_filter_epoch_times_to_all_epoch_index_arr)
    

    

# ==================================================================================================================== #
# 2024-12-20 - Testing Performance                                                                                     #
# ==================================================================================================================== #

from neuropy.utils.indexing_helpers import NumpyHelpers

desired_selected_indicies_dict = {'chose_incorrect_subsequence_as_main_list[0]': [17, 18, 19, 20, 21, 22, 16],
                         'intrusion[0]': [11, 10, 9, 8, 7, 5, 4, 3],
                         'intrusion[1]': [17, 18, 19, 20],
                         'intrusion[2]': [7, 8, 9, 10],
                         'intrusion[3]': [2, 3, 5, 6, 7, 8],
                         'intrusion[4]': [11, 10, 9, 8, 7, 6, 5, 3, 2],
                         'false_negative_incorrect_split_list[0]': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 21, 23, 22, 24, 25],
                         'false_negative_incorrect_split_list[1]': [4, 5, 6, 7, 8, 9, 10],
                         'false_negative_incorrect_split_list[2]': [0, 1, 2, 4, 5, 6, 9, 10, 11],
                         'wrongly_split_main_sequence_and_grabbed_part_list[0]': [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 6],
                         'wrongly_split_main_sequence_and_grabbed_part_list[1]': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], ## seems split artificially in the middle several times based on step-size.
                         'wrongly_split_main_sequence_and_grabbed_part_list[2]': [5, 4, 6, 9, 10, 11, 12, 13, 14, 16, 17, 19, 20, 3, 2, 1, 0],
                         'wrongly_split_main_sequence_and_grabbed_part_list[3]': [6, 7, 9, 10, 11, 14, 15, 5, 4, 3, 2, 1],
                         'wrongly_split_main_sequence_and_grabbed_part_list[4]': [5, 6, 7, 8, 9, 10],
                         'wrongly_split_main_sequence_and_grabbed_part_list[5]': [6, 7, 8, 9, 10],
                         'wrongly_split_main_sequence_and_grabbed_part_list[6]': [7, 8, 9, 10, 11, 6],
                         'wrongly_split_main_sequence_and_grabbed_part_list[7]': [0, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 20, 22, 23, 24, 25],
                         'jump[0]': [7, 8, 9, 10, 11, 12, 13, 14],
                         'jump[1]': [1, 2, 3, 4, 5],
                         'jump[2]': [2, 3, 4, 5],
                         'jump[3]': [4, 3, 5, 6, 7],
                         'great[0]': [1, 2, 3, 4, 5, 6],
                         'false_positive[0]': [],
                         'true_positives[0]': [1, 2, 3, 4, 5, 6, 7, 8],
                         'true_positives[1]': [0, 1, 2, 3, 4, 5, 6, 7],
                         'true_positives[2]': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                         'true_positives[3]': [0, 1, 2, 3, 4, 5],
                         'true_positives[4]': [0, 1, 2, 3, 4, 5, 6, 7],
                         'true_positives[5]': [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16],
                         'true_positives[6]': [1, 2, 3, 4, 5, 6, 7],
                         'true_positives[7]': [1, 2, 3, 4, 5, 6],
                         'true_positives[8]': [0, 1, 2, 3, 5, 6, 7, 8],
                         'true_positives[9]': [5, 6, 7, 8, 9, 10, 11, 12, 13],
                         'true_positives[10]': [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
                         'true_positives[11]': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                         'true_positives[12]': [0, 1, 2, 3, 4, 5, 6, 7, 8],
                         'true_positives[13]': [0, 1, 2, 3, 4, 5, 6],
                         'true_positives[14]': [0, 1, 2, 3, 4, 5, 6],
                         'true_positives[15]': [0, 1, 2, 3, 4],
                        }


## UNUSED!!!
@define(slots=False)
class ComputedPartitioningData:
    detection_quality: float = field()
    is_good: bool = field(default=None)
    note: str = field(default='')
    arr: NDArray = field(default=None)
    
    def __attrs_post_init__(self):
        if self.is_good is None:
            self.is_good = (self.detection_quality > 9)
            

@define(slots=False)
class GroundTruthData:
    detection_quality: float = field()
    is_good: bool = field(default=None)
    note: str = field(default='')
    arr: NDArray = field(default=None)
    
    def __attrs_post_init__(self):
        if self.is_good is None:
            self.is_good = (self.detection_quality > 9)
        

class SubsequenceDetectionSamples:
    """ a series of positions with GroundTruthData for tesitng heuristic metric performance


        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SubsequenceDetectionSamples, GroundTruthData

        ## INPUTS: track_templates, a_decoded_filter_epochs_decoder_result_dict
        decoder_track_length_dict = track_templates.get_track_length_dict() # {'long_LR': 214.0, 'long_RL': 214.0, 'short_LR': 144.0, 'short_RL': 144.0}
        ## INPUTS: a_heuristics_result
        same_thresh_fraction_of_track: float = 0.05 ## up to 5.0% of the track
        max_jump_distance_cm: float = (same_thresh_fraction_of_track * 214.0)
        pos_bin_edges = np.array([37.0774, 40.8828, 44.6882, 48.4936, 52.2991, 56.1045, 59.9099, 63.7153, 67.5207, 71.3261, 75.1316, 78.937, 82.7424, 86.5478, 90.3532, 94.1586, 97.9641, 101.769, 105.575, 109.38, 113.186, 116.991, 120.797, 124.602, 128.407, 132.213, 136.018, 139.824, 143.629, 147.434, 151.24, 155.045, 158.851, 162.656, 166.462, 170.267, 174.072, 177.878, 181.683, 185.489, 189.294, 193.099, 196.905, 200.71, 204.516, 208.321, 212.127, 215.932, 219.737, 223.543, 227.348, 231.154, 234.959, 238.764, 242.57, 246.375, 250.181, 253.986])

        # SubsequenceDetectionSamples.get_all_examples()
        test_dict = SubsequenceDetectionSamples.get_all_example_dict()
        # same_thresh = 0.0
        # same_thresh = 4.0
        same_thresh = 60.0

        max_ignore_bins = 0
        # max_ignore_bins = 2

        test_dict, partitioned_results, _new_scores_df, _all_examples_scores_dict = SubsequenceDetectionSamples.build_test_results_dict(test_dict=test_dict, same_thresh=same_thresh, max_ignore_bins=max_ignore_bins, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=deepcopy(pos_bin_edges))
        _new_scores_df

        fig, ax_dict = SubsequenceDetectionSamples.plot_test_subsequences_as_ax_stack(partitioned_results=partitioned_results, desired_selected_indicies_dict=desired_selected_indicies_dict)


        

    """
    intrusion_example_positions_list = {
        (252.083,248.278,248.278,252.083,240.667,229.251,38.9801,198.808,175.975,160.753,153.143,149.337,214.029,145.532,183.586,118.894,77.0343):GroundTruthData(detection_quality=5),
        (233.056,225.446,225.446,217.835,217.835,217.835,217.835,217.835,240.667,244.473,248.278,248.278,240.667,236.862,240.667,77.0343,214.029,175.975,164.559,153.143,141.726,183.586,58.0072,54.2018): GroundTruthData(detection_quality=5),
        (217.835,217.835,206.418,195.002,195.002,99.8668,221.64,107.478,96.0614,80.8397,73.2289,80.8397,77.0343): GroundTruthData(detection_quality=5),
        (92.2559,84.6451,84.6451,92.2559,134.116,126.505,126.505,141.726,149.337,38.9801): GroundTruthData(detection_quality=5),
        (92.0762, 152.765, 202.074, 198.281, 88.2832, 156.558, 148.972, 107.248, 99.6623, 95.8692, 92.0762, 88.2832): GroundTruthData(detection_quality=5),
    }

    # most_likely_positions_bad_single_main_seq = (38.9801,225.446,225.446,145.532,137.921,38.9801,225.446,217.835,175.975,107.478,134.116,145.532,38.9801,38.9801,172.17,149.337,248.278,225.446,153.143,145.532,111.283,69.4234)

    jump_bad_list = {
     (227.75, 250.404, 182.442, 223.974, 231.526, 84.2736, 38.9652, 235.301, 223.974, 220.199, 227.75, 227.75, 182.442, 182.442, 152.236, 239.077, 239.077, 235.301, 231.526, 250.404): GroundTruthData(detection_quality=5),
     (182.442, 193.769, 189.993, 174.89, 148.46, 54.068): GroundTruthData(detection_quality=5),
     (186.217, 186.217, 186.217, 163.563, 91.8249, 69.1708, 186.217, 186.217, 193.769, 201.32, 193.769, 201.32): GroundTruthData(detection_quality=5),
     (242.853, 242.853, 205.096, 72.9465, 76.7222, 110.703, 144.685, 186.217): GroundTruthData(detection_quality=5),
    }
    
    good_long_sequences_list = {
        (84.2736, 80.4979, 133.358, 174.89, 174.89, 186.217, 201.32): GroundTruthData(detection_quality=5),
    }
    

    questionable_list = {
     (187.3913658457913, 141.72636044772838, 126.50469198170738, 84.64510370014968, 46.59093253509721,): GroundTruthData(detection_quality=5),   
     (236.86178836035953, 122.69927486520214, 248.27803970987526, 244.47262259337003, 252.08345682638054, 244.47262259337003, 252.08345682638054, 252.08345682638054, 160.75344603025462, 187.3913658457913, 96.06135504966542, 115.08844063219165,): GroundTruthData(detection_quality=5),
    }
    
    false_positive_list = {
        (134.116, 38.9801, 210.224, 183.586, 38.9801, 38.9801, 38.9801, 38.9801, 38.9801, 38.9801, 38.9801, 38.9801, 206.418, 206.418, 195.002, 206.418, 38.9801, 38.9801, 206.418, 38.9801, 38.9801, 38.9801, 38.9801, 38.9801, 206.418, 198.808, 206.418): GroundTruthData(detection_quality=5),
    }
    
    chose_incorrect_subsequence_as_main_list = {
        (236.862, 236.862, 236.862, 236.862, 236.862, 236.862, 236.862, 236.862, 240.667, 244.473, 236.862, 236.862, 236.862, 236.862, 236.862, 54.2018, 187.391, 183.586, 160.753, 134.116, 96.0614, 80.8397, 77.0343, 236.862): GroundTruthData(detection_quality=5),   
    }
    
    wrongly_split_main_sequence_and_grabbed_part_list = {
        (252.083, 252.083, 252.083, 252.083, 252.083, 252.083, 252.083, 252.083, 248.278, 244.473, 244.473, 236.862, 229.251, 221.64, 221.64, 46.5909, 191.197, 164.559, 160.753, 134.116, 96.0614, 80.8397, 46.5909, 38.9801):GroundTruthData(detection_quality=3),
        (248.278, 244.473, 236.862, 233.056, 229.251, 225.446, 229.251, 195.002, 126.505, 77.0343, 38.9801, 50.3963, 54.2018, 58.0072, 46.5909, 54.2018, 46.5909): GroundTruthData(detection_quality=3), ## Jump too big in the middle?
        (248.278, 248.278, 244.473, 244.473, 244.473, 225.446, 202.613, 225.446, 122.699, 149.337, 149.337, 153.143, 137.921, 130.31, 118.894, 217.835, 122.699, 96.0614, 217.835, 58.0072, 38.9801): GroundTruthData(detection_quality=3),
        (210.224, 214.029, 210.224, 210.224, 210.224, 210.224, 210.224, 175.975, 195.002, 118.894, 96.0614, 92.2559, 187.391, 38.9801, 84.6451, 84.6451, 202.613): GroundTruthData(detection_quality=3),
        (77.0343, 77.0343, 77.0343, 130.31, 130.31, 103.672, 115.088, 115.088, 118.894, 137.921, 221.64, 160.753): GroundTruthData(detection_quality=3),
        (58.0072, 58.0072, 54.2018, 58.0072, 202.613, 206.418, 38.9801, 84.6451, 111.283, 126.505, 198.808, 164.559): GroundTruthData(detection_quality=3),
        (248.278, 229.251, 233.056, 229.251, 244.473, 202.613, 244.473, 111.283, 88.4505, 38.9801, 50.3963, 38.9801): GroundTruthData(detection_quality=3),
        (206.418, 191.197, 187.391, 164.559, 175.975, 172.17, 149.337, 149.337, 153.143, 137.921, 115.088, 118.894, 103.672, 99.8668, 96.0614, 38.9801, 96.0614, 96.0614, 179.781, 92.2559, 92.2559, 92.2559, 92.2559, 84.6451, 88.4505, 88.4505, 38.9801, 221.64, 84.6451): GroundTruthData(detection_quality=3),
    }
    
    false_negative_incorrect_split_list = {
        (206.418, 191.197, 187.391, 164.559, 175.975, 172.17, 149.337, 149.337, 153.143, 137.921, 115.088, 118.894, 103.672, 99.8668, 96.0614, 38.9801, 96.0614, 96.0614, 179.781, 92.2559, 92.2559, 92.2559, 92.2559, 84.6451, 88.4505, 88.4505, 38.9801, 221.64, 84.6451): GroundTruthData(detection_quality=3),
        (80.6972, 38.9739, 38.9739, 38.9739, 38.9739, 80.6972, 88.2832, 95.8692, 126.213, 126.213, 198.281): GroundTruthData(detection_quality=3),
        (84.4902, 122.42, 122.42, 38.9739, 148.972, 156.558, 164.144, 38.9739, 38.9739, 175.523, 202.074, 202.074, 194.488, 38.9739, 38.9739, 186.902, 76.9041): GroundTruthData(detection_quality=3),
    }
    
    true_positives = { ## GOOD, correct detections
        (232.418, 236.211, 232.418, 202.074, 179.316, 156.558, 130.006, 114.834, 73.1111): GroundTruthData(detection_quality=10),
        (232.418, 209.66, 167.937, 171.73, 141.386, 122.42, 73.1111, 61.732): GroundTruthData(detection_quality=10),
        (221.039, 205.867, 183.109, 186.902, 167.937, 141.386, 126.213, 107.248, 69.3181): GroundTruthData(detection_quality=10),
        (88.2832, 99.6623, 122.42, 156.558, 186.902, 205.867): GroundTruthData(detection_quality=10),
        (232.418, 217.246, 198.281, 183.109, 167.937, 152.765, 122.42, 99.6623): GroundTruthData(detection_quality=10),
        (224.832, 243.797, 251.383, 232.418, 209.66, 205.867, 152.765, 133.799, 130.006, 103.455, 95.8692, 99.6623, 76.9041, 95.8692, 88.2832, 84.4902, 61.732): GroundTruthData(detection_quality=10),
        (92.0762, 88.2832, 118.627, 126.213, 130.006, 164.144, 205.867, 213.453): GroundTruthData(detection_quality=10),
        (202.074, 202.074, 198.281, 183.109, 145.179, 122.42, 88.2832, 88.2832): GroundTruthData(detection_quality=10),
        (38.9739, 54.146, 69.3181, 84.4902, 80.6972, 137.593, 141.386, 175.523, 198.281, 183.109): GroundTruthData(detection_quality=10),
        (38.9739, 38.9739, 38.9739, 38.9739, 38.9739, 38.9739, 42.7669, 46.5599, 61.732, 65.5251, 92.0762, 137.593, 160.351, 240.004): GroundTruthData(detection_quality=10),
        (122.42, 186.902, 122.42, 190.695, 38.9739, 38.9739, 205.867, 205.867, 202.074, 198.281, 190.695, 167.937, 164.144, 137.593, 118.627, 99.6623, 88.2832): GroundTruthData(detection_quality=10),
        (251.383, 247.59, 240.004, 240.004, 205.867, 179.316, 145.179, 111.041, 80.6972): GroundTruthData(detection_quality=10),
        (84.4902, 88.2832, 95.8692, 95.8692, 99.6623, 114.834, 141.386, 167.937, 198.281): GroundTruthData(detection_quality=10),
        (202.074, 194.488, 183.109, 167.937, 148.972, 126.213, 111.041): GroundTruthData(detection_quality=10),
        (80.6972, 92.0762, 92.0762, 111.041, 137.593, 179.316, 202.074): GroundTruthData(detection_quality=10),
        (95.8692, 107.248, 141.386, 164.144, 198.281): GroundTruthData(detection_quality=10),   
    }


    @classmethod
    def build_partition_sequence(cls, positions_list, **kwargs):
        """ kwargs are like: max_ignore_bins: int = 2, same_thresh: float = 4, max_jump_distance_cm: Optional[float]=None
        """
        if not isinstance(positions_list, NDArray):
            positions_list = np.array(positions_list)
        return SubsequencesPartitioningResult.init_from_positions_list(a_most_likely_positions_list=positions_list, **kwargs)


    @classmethod
    def get_all_example_dict(cls) -> Dict[str, Dict[Tuple, GroundTruthData]]:
        return {k:NumpyHelpers.convert_to_array_recursive(v) for k, v in {
            'intrusion': cls.intrusion_example_positions_list,
            'jump': cls.jump_bad_list,
            'great': cls.good_long_sequences_list,
            'false_positive': cls.false_positive_list,
            'chose_incorrect_subsequence_as_main_list': cls.chose_incorrect_subsequence_as_main_list,
            'wrongly_split_main_sequence_and_grabbed_part_list': cls.wrongly_split_main_sequence_and_grabbed_part_list,
            'false_negative_incorrect_split_list': cls.false_negative_incorrect_split_list,
            'true_positives': cls.true_positives,            
        }.items()} # type: ignore

    @classmethod
    def get_all_examples(cls) -> Dict[str, NDArray]:
        all_example_dict = {}
        all_example_dict.update({f"intrusion[{i}]":np.array(arr) for i, (arr, ground_truth) in enumerate(SubsequenceDetectionSamples.intrusion_example_positions_list.items())})
        all_example_dict.update({f"jump[{i}]":np.array(arr) for i, (arr, ground_truth) in enumerate(SubsequenceDetectionSamples.jump_bad_list.items())})
        all_example_dict.update({f"great[{i}]":np.array(arr) for i, (arr, ground_truth) in enumerate(SubsequenceDetectionSamples.good_long_sequences_list.items())})
        all_example_dict.update({f"false_positive[{i}]":np.array(arr) for i, (arr, ground_truth) in enumerate(SubsequenceDetectionSamples.false_positive_list.items())})
        all_example_dict.update({f"chose_incorrect_subsequence_as_main_list[{i}]":np.array(arr) for i, (arr, ground_truth) in enumerate(SubsequenceDetectionSamples.chose_incorrect_subsequence_as_main_list.items())})
        all_example_dict.update({f"wrongly_split_main_sequence_and_grabbed_part_list[{i}]":np.array(arr) for i, (arr, ground_truth) in enumerate(SubsequenceDetectionSamples.wrongly_split_main_sequence_and_grabbed_part_list.items())})
        all_example_dict.update({f"false_negative_incorrect_split_list[{i}]":np.array(arr) for i, (arr, ground_truth) in enumerate(SubsequenceDetectionSamples.false_negative_incorrect_split_list.items())})
        all_example_dict.update({f"true_positives[{i}]":np.array(arr) for i, (arr, ground_truth) in enumerate(SubsequenceDetectionSamples.true_positives.items())})
        return all_example_dict

    @classmethod
    def build_test_results_dict(cls, pos_bin_edges: NDArray, max_ignore_bins: int = 2, same_thresh: float = 4, max_jump_distance_cm: float=60.0, decoder_track_length: float = 214.0, debug_print=False, test_dict=None, desired_selected_indicies_dict=None, **kwargs):
        """ runs all tests
        
        test_dict = SubsequenceDetectionSamples.get_all_example_dict()
        decoder_track_length: float = 214.0
        ## INPUTS: track_templates, a_decoded_filter_epochs_decoder_result_dict
        decoder_track_length_dict = track_templates.get_track_length_dict() # {'long_LR': 214.0, 'long_RL': 214.0, 'short_LR': 144.0, 'short_RL': 144.0}
        same_thresh_fraction_of_track: float = 0.05 ## up to 5.0% of the track
        same_thresh_cm: float = {k:(v * same_thresh_fraction_of_track) for k, v in decoder_track_length_dict.items()}
        a_same_thresh_cm: float = same_thresh_cm['long_LR']
        print(f'a_same_thresh_cm: {a_same_thresh_cm}')
        # pos_bin_edges=deepcopy(track_templates.long_LR_decoder.xbin)
        pos_bin_edges = np.array([37.0774, 40.8828, 44.6882, 48.4936, 52.2991, 56.1045, 59.9099, 63.7153, 67.5207, 71.3261, 75.1316, 78.937, 82.7424, 86.5478, 90.3532, 94.1586, 97.9641, 101.769, 105.575, 109.38, 113.186, 116.991, 120.797, 124.602, 128.407, 132.213, 136.018, 139.824, 143.629, 147.434, 151.24, 155.045, 158.851, 162.656, 166.462, 170.267, 174.072, 177.878, 181.683, 185.489, 189.294, 193.099, 196.905, 200.71, 204.516, 208.321, 212.127, 215.932, 219.737, 223.543, 227.348, 231.154, 234.959, 238.764, 242.57, 246.375, 250.181, 253.986])

        SubsequencesPartitioningResult_common_init_kwargs = dict(same_thresh=a_same_thresh_cm, max_ignore_bins=2, max_jump_distance_cm=60.0, pos_bin_edges=deepcopy(pos_bin_edges), debug_print=False)

        partitioned_results, _new_scores_df, _all_examples_scores_dict = SubsequenceDetectionSamples.build_test_results_dict(test_dict=test_dict, **SubsequencesPartitioningResult_common_init_kwargs)
        _new_scores_df


        """
        if test_dict is None:
            test_dict = cls.get_all_example_dict()
        
        SubsequencesPartitioningResult_common_init_kwargs = dict(same_thresh=same_thresh, max_ignore_bins=max_ignore_bins, max_jump_distance_cm=max_jump_distance_cm, pos_bin_edges=deepcopy(pos_bin_edges), debug_print=debug_print)

        partitioned_results_dict: Dict[str, SubsequencesPartitioningResult] = {}
        _all_examples_scores_dict = {}
        
        for a_group_name, group_items in test_dict.items():
            for i, (a_pos_tuple, a_ground_truth) in enumerate(group_items.items()):
                # print(f'a_group_name: {a_group_name}')
                a_partitioner: SubsequencesPartitioningResult = SubsequenceDetectionSamples.build_partition_sequence(a_pos_tuple, **SubsequencesPartitioningResult_common_init_kwargs)
                a_ground_truth.arr = deepcopy(a_partitioner.flat_positions)
                partitioned_results_dict[f"{a_group_name}[{i}]"] = a_partitioner
                _all_examples_scores_dict[f"{a_group_name}[{i}]"] = a_partitioner.get_results_dict(decoder_track_length=decoder_track_length)
                
        ## END for a_group_name, group_items....

        ## OUTPUTS: partitioned_results

        _comparison_with_desired_dict = {}
        if desired_selected_indicies_dict is not None:
            ## have desired indicies corresponding to each
            for a_name, a_partition_result in partitioned_results_dict.items():
                if a_name in desired_selected_indicies_dict:
                    desired_flat_indicies = np.zeros_like(a_partition_result.flat_position_indicies).astype(float)
                    # flat_indicies = deepcopy(a_partition_result.flat_position_indicies)
                    desired_indicies = desired_selected_indicies_dict[a_name]
                    desired_flat_indicies[desired_indicies] = 1.0
                    ## computed:
                    computed_flat_indicies = np.zeros_like(a_partition_result.flat_position_indicies).astype(float)
                    computed_main_sequence_indicies = deepcopy(a_partition_result.longest_sequence_flatindicies)
                    computed_flat_indicies[computed_main_sequence_indicies] = 1.0
                    ## OUTPUTS: desired_flat_indicies, computed_flat_indicies
                    ## compute the percent overlap:
                    desired_match_score: float = np.dot(computed_flat_indicies, desired_flat_indicies) / float(a_partition_result.n_flat_position_bins)
                    print(f'desired_match_score: {desired_match_score}')
                    _comparison_with_desired_dict[a_name] = desired_match_score
                    _all_examples_scores_dict[a_name].update(desired_match_score=desired_match_score)
                else:
                    _all_examples_scores_dict[a_name].update(desired_match_score=np.nan)

        # ## INPUTS: partitioned_results, decoder_track_length
        # all_subseq_partitioning_score_computations_fn_dict = SubsequencesPartitioningResultScoringComputations.build_all_bin_wise_subseq_partitioning_computation_fn_dict()

        # # for an_epoch_idx, (a_example_name, a_partition_result) in enumerate(partitioned_results.items()):
            
        # #     {score_computation_name:computation_fn(partition_result=a_partition_result, a_result=None, an_epoch_idx=an_epoch_idx, a_decoder_track_length=decoder_track_length, pos_bin_edges=a_partition_result.pos_bin_edges) for score_computation_name, computation_fn in all_subseq_partitioning_score_computations_fn_dict.items()}
        # _all_examples_scores_dict = {a_example_name: {score_computation_name:computation_fn(partition_result=a_partition_result, a_result=None, an_epoch_idx=an_epoch_idx, a_decoder_track_length=decoder_track_length, pos_bin_edges=a_partition_result.pos_bin_edges) for score_computation_name, computation_fn in all_subseq_partitioning_score_computations_fn_dict.items()} for an_epoch_idx, (a_example_name, a_partition_result) in enumerate(partitioned_results.items())}

        # # _all_epochs_scores_dict[unique_full_decoder_score_column_name] = [computation_fn(partition_result=a_partition_result, a_result=a_result, an_epoch_idx=an_epoch_idx, a_decoder_track_length=a_decoder_track_length, pos_bin_edges=xbin_edges) for an_epoch_idx, a_partition_result in enumerate(partition_result_dict[a_name])]
        # ## OUTPUTS: _all_examples_scores_dict
        integer_column_names = ['mseq_len', 'mseq_len_ignoring_intrusions','mseq_len_ignoring_intrusions_and_repeats','mseq_len_ratio_ignoring_intrusions_and_repeats']
        # once done with all scores for this decoder, have `_a_separate_decoder_new_scores_dict`:
        _new_scores_df =  pd.DataFrame(_all_examples_scores_dict).T
        _new_scores_df[integer_column_names] = _new_scores_df[integer_column_names].astype(int)

                    

        return test_dict, partitioned_results_dict, _new_scores_df, _all_examples_scores_dict, _comparison_with_desired_dict
    

    @function_attributes(short_name=None, tags=['plotting', 'tabbed', 'matplotlib'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-20 17:30', related_items=[])
    @classmethod
    def plot_all_tabbled_figure(cls, decoder_track_length_dict: Dict, pos_bin_edges: NDArray, debug_print=False, **kwargs):
        """ plots all test series as a tabbed figure
        """
        from mpl_multitab import MplMultiTab, MplMultiTab2D, MplTabbedFigure
        from neuropy.utils.matplotlib_helpers import TabbedMatplotlibFigures
        # from pyphoplacecellanalysis.Pho2D.matplotlib.CustomMatplotlibTabbedWidget import CustomMplMultiTab

        all_examples_plot_data_positions_arr_dict = SubsequenceDetectionSamples.get_all_examples()
        # num_tabs: int = len(SubsequenceDetectionSamples.intrusion_example_positions_list)
        # plot_subplot_mosaic_dict = {f"intrusion_example[{i}]":dict(sharex=True, sharey=True, mosaic=[["ax_ungrouped_seq"],["ax_grouped_seq"],["ax_merged_grouped_seq"],], gridspec_kw=dict(wspace=0, hspace=0.15)) for i, idx in enumerate(np.arange(num_tabs))}

        num_tabs: int = len(all_examples_plot_data_positions_arr_dict)
        # plot_subplot_mosaic_dict = {a_name:dict(sharex=True, sharey=True, mosaic=[["ax_ungrouped_seq"],["ax_grouped_seq"],["ax_merged_grouped_seq"],], gridspec_kw=dict(wspace=0, hspace=0.15)) for i, (a_name, arr) in enumerate(all_examples_plot_data_positions_arr_dict.items())}

        plot_subplot_mosaic_dict = {a_name:dict(sharex=True, sharey=True, mosaic=[["ax_ungrouped_seq", "ax_label_ungrouped_seq"], ["ax_grouped_seq", "ax_label_grouped_seq"], ["ax_merged_grouped_seq", "ax_label_merged_grouped_seq"],], gridspec_kw=dict(width_ratios=[6,2.5], wspace=0.1, hspace=0.15)) for i, (a_name, arr) in enumerate(all_examples_plot_data_positions_arr_dict.items())}

        # ui = MplMultiTab()
        # ui, figures_dict, axs_dict = TabbedMatplotlibFigures.build_tabbed_multi_figure(plot_subplot_mosaic_dict, obj_class=MplMultiTab)
        ui, figures_dict, axs_dict = TabbedMatplotlibFigures.build_tabbed_multi_figure(plot_subplot_mosaic_dict, obj_class=None)

        same_thresh_fraction_of_track: float = 0.05 ## up to 5.0% of the track
        same_thresh_cm: float = {k:(v * same_thresh_fraction_of_track) for k, v in decoder_track_length_dict.items()}
        a_same_thresh_cm: float = same_thresh_cm['long_LR']
        if debug_print:
            print(f'a_same_thresh_cm: {a_same_thresh_cm}')

        SubsequencesPartitioningResult_common_init_kwargs = dict(same_thresh=a_same_thresh_cm, max_ignore_bins=2, max_jump_distance_cm=60.0, pos_bin_edges=deepcopy(pos_bin_edges), debug_print=False)

        ## rebuild
        all_examples_plot_data_dict = {a_name:SubsequencesPartitioningResult.init_from_positions_list(a_most_likely_positions_list=a_most_likely_positions_list, **SubsequencesPartitioningResult_common_init_kwargs) for a_name, a_most_likely_positions_list in all_examples_plot_data_positions_arr_dict.items()}
        # all_examples_plot_data_dict = {a_name:SubsequencesPartitioningResult.init_from_positions_list(a_most_likely_positions_list=a_most_likely_positions_list, same_thresh=a_same_thresh_cm, max_ignore_bins=2, max_jump_distance_cm=15.0, n_pos_bins=57, debug_print=False) for a_name, a_most_likely_positions_list in all_examples_plot_data_positions_arr_dict.items()}

        all_examples_plot_data_name_keys = list(all_examples_plot_data_dict.keys())

        # ui.show()

        # def _test():
        # for i, a_most_likely_positions_list in enumerate(SubsequenceDetectionSamples.intrusion_example_positions_list):
        # for i, (a_name, a_most_likely_positions_list) in enumerate(all_examples_plot_data_positions_arr_dict.items()):
        for i, (a_name, a_partition_result) in enumerate(all_examples_plot_data_dict.items()):
            # a_most_likely_positions_list = np.array(a_most_likely_positions_list)
            # a_partition_result = SubsequencesPartitioningResult.init_from_positions_list(a_most_likely_positions_list=a_most_likely_positions_list, **SubsequencesPartitioningResult_common_init_kwargs)
            # Access the partitioned subsequences
            subsequences = a_partition_result.split_positions_arrays
            merged_subsequences = a_partition_result.merged_split_positions_arrays
            if debug_print:
                print("Number of subsequences before merging:", len(subsequences))
                print("Number of subsequences after merging:", len(merged_subsequences))
                print(a_partition_result.get_longest_sequence_length(return_ratio=False, should_ignore_intrusion_bins=True, should_use_no_repeat_values=False))
            a_fig = figures_dict[a_name] # list(figures_dict.values())[i]
            an_ax_dict = axs_dict[a_name] # list(axs_dict.values())[i]    
            # Tab mosaic uses ax_ungrouped_seq/ax_grouped_seq/ax_merged_grouped_seq — not debug-step keys like 'initial'
            _out = a_partition_result._plot_step_by_step_subsequence_partition_process(extant_ax_dict=an_ax_dict, **kwargs)


        ui.show()

        # ui.show()
        return (ui, figures_dict, axs_dict), all_examples_plot_data_positions_arr_dict
        

    @classmethod
    def plot_test_subsequences_as_ax_stack(cls, partitioned_results, desired_selected_indicies_dict):
        """ plots a vertical stack of axes containing the various subsequence paritioning examples 
        
        fig, ax_dict = SubsequenceDetectionSamples.plot_test_subsequences_as_ax_stack(partitioned_results, desired_selected_indicies_dict)
        
        """
        excluded_names: List[str] = ['true_positives[0]', 'true_positives[1]', 'true_positives[2]', 'true_positives[3]', 'true_positives[4]', 'true_positives[5]', 'true_positives[6]', 'true_positives[7]', 'true_positives[8]', 'true_positives[9]', 'true_positives[10]', 'true_positives[11]', 'true_positives[12]', 'true_positives[13]', 'true_positives[14]', 'true_positives[15]']
        partitioned_results = get_dict_subset(partitioned_results, subset_excludelist=excluded_names) # don't show the good ones
        # partitioned_results

        import matplotlib.pyplot as plt
        
        _subplot_list = [[k] for k, v in partitioned_results.items()]
        n_subplots = len(_subplot_list)
        height_ratios = ([1] * n_subplots)


        ## Plot single strip figure
        fig = plt.figure(layout="constrained")
        ax_dict = fig.subplot_mosaic(
            _subplot_list,
            # set the height ratios between the rows
            height_ratios=height_ratios,
            gridspec_kw=dict(wspace=0, hspace=0.15) # `wspace=0`` is responsible for sticking the pf and the activity axes together with no spacing
        )

        ## plot on the subaxes
        for a_name, ax in ax_dict.items():
            subsequence_partitioning_result: SubsequencesPartitioningResult = partitioned_results[a_name]
            _out = subsequence_partitioning_result.plot_time_bins_multiple(ax=ax, defer_show=True)
            # ax.set_ylabel(f'{k}')
            ax.set_title(f'{a_name}')
            desired_partition_indicies = desired_selected_indicies_dict[a_name]
            bin_index = np.unique(deepcopy(desired_partition_indicies))
            # ax = _out.axes
            starts_x = (bin_index - 0.0)
            ends_x = (bin_index + 1.0)
            # Draw multiple vertical spans
            for start, end in zip(starts_x, ends_x):
                ax.axvspan(start, end, ymin=-0.2, ymax=0.1, color='green', alpha=0.3)

        return fig, ax_dict

