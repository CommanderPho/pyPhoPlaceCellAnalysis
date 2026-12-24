from __future__ import annotations # prevents having to specify types for typehinting as strings
from typing import TYPE_CHECKING, Union

from neuropy.utils.mixins.indexing_helpers import pop_dict_subset

if TYPE_CHECKING:
    ## typehinting only imports here
    from pyphoplacecellanalysis.General.Batch.runBatch import ConcreteSessionFolder

"""
Concerned with aggregating data (raw and computed results) across multiple sessions.
    Previously (Pre 2023-07-31) everything was designed in terms of a single session: the entire `NeuropyPipeline` object represents a single recording session - although it might slice this session several different ways and process it with several different sets of computation parameters

    All NeuropyPipelines (each session) is designed to be processed completely independently from each other with no codependencies. This enables trivial parallel processing of each session and complete encapsulation of the loogic for that session.

    As a result of this design decision, anything that aims to compute statistics aggregated across multiple sessions or combine/compare values between sessions must be implemented here.
"""


""" DESIGN DECISION/CONSTRAINT: This file should not focus on the process of directing the individual session pipeline computations (it's not a parallel processing manager) but instead on processing the data with a specified set of completed session pipelines.

"""
import sys
import re
from copy import deepcopy

from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Sequence
import nptyping as ND
from nptyping import NDArray
import numpy as np
import pandas as pd
from attrs import define, field, Factory
import shutil # copy_files_in_filelist_to_dest
from pyphocorehelpers.exception_helpers import CapturedException
import tables as tb
from tables import (
    Group,    StringCol,  EnumCol
)
import seaborn as sns
import matplotlib as mpl
# from pyphocorehelpers.indexing_helpers import partition, safe_pandas_get_group
from datetime import datetime

## Pho's Custom Libraries:
from pyphocorehelpers.Filesystem.path_helpers import  convert_filelist_to_new_parent
from pyphocorehelpers.programming_helpers import metadata_attributes
from pyphocorehelpers.function_helpers import function_attributes
from pyphocorehelpers.assertion_helpers import Assert
from pyphocorehelpers.print_helpers import print_loud_warning

# NeuroPy (Diba Lab Python Repo) Loading
## For computation parameters:
from neuropy.utils.matplotlib_helpers import matplotlib_configuration_update
from neuropy.core.neuron_identities import  neuronTypesEnum, NeuronIdentityTable
from neuropy.utils.mixins.HDF5_representable import HDF_Converter
from neuropy.utils.indexing_helpers import PandasHelpers
from neuropy.utils.debug_helpers import parameter_sweeps 
from neuropy.utils.mixins.dict_representable import override_dict, overriding_dict_with

from pyphocorehelpers.Filesystem.metadata_helpers import  get_file_metadata
from pyphocorehelpers.assertion_helpers import Assert

from pyphoplacecellanalysis.General.Pipeline.Stages.Loading import saveData, loadData

# from pyphoplacecellanalysis.General.Batch.WandbHelpers import set_wandb_environment_variables, wandb_output_figures
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.LongShortTrackComputations import SingleBarResult, InstantaneousSpikeRateGroupsComputation # for `BatchSessionCompletionHandler`, `AcrossSessionsAggregator`
from pyphoplacecellanalysis.General.Mixins.ExportHelpers import build_and_write_to_file
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DecoderDecodedEpochsResult

from pyphocorehelpers.DataStructure.RenderPlots.MatplotLibRenderPlots import MatplotlibRenderPlots

from neuropy.core.user_annotations import UserAnnotationsManager, SessionCellExclusivityRecord
from neuropy.utils.result_context import IdentifyingContext
from pyphoplacecellanalysis.SpecificResults.PhoDiba2023Paper import pho_stats_perform_diagonal_line_binomial_test, pho_stats_bar_graph_t_tests, PhoPublicationFigureHelper

from pyphoplacecellanalysis.General.Mixins.ExportHelpers import FigureOutputLocation, ContextToPathMode, FileOutputManager # used in post_compute_all_sessions_processing
from pyphoplacecellanalysis.SpecificResults.PhoDiba2023Paper import PaperFigureTwo # used in post_compute_all_sessions_processing


"""
from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsResults, AcrossSessionsVisualizations

"""

trackMembershipTypesList: List[str] = ['long_only', 'short_only', 'both', 'neither']
trackMembershipTypesEnum = tb.Enum(trackMembershipTypesList)
trackExclusiveToMembershipTypeDict: Dict = dict(zip(['LxC', 'SxC', 'shared', 'neither'], trackMembershipTypesList))
trackExclusiveToMembershipTypeReverseDict: Dict = dict(zip(trackMembershipTypesList, ['LxC', 'SxC', 'shared', 'neither'])) # inverse of `trackExclusiveToMembershipTypeDict`



class FiringRatesDeltaTable(tb.IsDescription):
    delta_minus = tb.Float64Col()
    delta_plus = tb.Float64Col()


# ==================================================================================================================== #
# ScatterPlotResultsTable                                                                                              #
# ==================================================================================================================== #
class ScatterPlotResultsTable(tb.IsDescription):
    """ """
    neuron_identity = NeuronIdentityTable()

    lap_firing_rates_delta = FiringRatesDeltaTable()
    replay_firing_rates_delta = FiringRatesDeltaTable()

    active_set_membership = EnumCol(trackMembershipTypesEnum, 'neither', base='uint8')


# @pd.api.extensions.register_dataframe_accessor("inst_fr_results")
class InstantaneousFiringRatesDataframeAccessor():
    """ A Pandas pd.DataFrame representation of results from the batch processing of sessions
    # 2023-07-07
    Built from `BatchRun`

    Used for FigureTwo: the cross-session scatter plot of firing rates during laps v replays for the LxCs vs. SxCs.

    
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import InstantaneousFiringRatesDataframeAccessor

    
    """

    # _required_column_names = ['session_name', 'basedirs', 'status', 'errors']
    _required_column_names = ['context', 'basedirs', 'status', 'errors']



    @classmethod
    def scatter_plot_results_table_to_hdf(cls, file_path, result_df: pd.DataFrame, file_mode='a'):
        """ writes the table to a .h5 file at the specified file path


        common_file_path = Path('output/test_across_session_scatter_plot.h5')
        print(f'common_file_path: {common_file_path}')
        AcrossSessionsResults.scatter_plot_results_table_to_hdf(file_path=common_file_path, result_df=result_df, file_mode='w')

        """
        with tb.open_file(file_path, mode=file_mode) as file:
            # Check if the table exists
            # if file.root.has_node('ScatterPlotResults'):
            if 'ScatterPlotResults' in file.root:
                table = file.root.ScatterPlotResults
                # The table exists; you can now append to it
            else:
                # The table doesn't exist; you can create it
                table = file.create_table('/', 'ScatterPlotResults', ScatterPlotResultsTable)


            # Serialization
            row = table.row
            for i in np.arange(len(result_df)):
                row_data = result_df.iloc[i]

                session_uid: str = f"|".join([row_data['format_name'], row_data['animal'], row_data['exper_name'], row_data['session_name']])

                # NeuronIdentityTable
                row['neuron_identity/neuron_uid'] = f"{session_uid}|{row_data['aclu']}"
                row['neuron_identity/session_uid'] = session_uid
                row['neuron_identity/neuron_id'] = row_data['aclu']
                row['neuron_identity/neuron_type'] = neuronTypesEnum[row_data['neuron_type'].hdfcodingClassName]
                row['neuron_identity/shank_index'] = row_data['shank']
                row['neuron_identity/cluster_index'] = row_data['cluster']
                row['neuron_identity/qclu'] = row_data['qclu']

                # # LapFiringRatesDeltaTable
                row['lap_firing_rates_delta/delta_minus'] = row_data['lap_delta_minus']
                row['lap_firing_rates_delta/delta_plus'] = row_data['lap_delta_plus']

                # # ReplayFiringRatesDeltaTable
                row['replay_firing_rates_delta/delta_minus'] = row_data['replay_delta_minus']
                row['replay_firing_rates_delta/delta_plus'] = row_data['replay_delta_plus']

                # active_set_membership
                row['active_set_membership'] = trackMembershipTypesEnum[trackExclusiveToMembershipTypeDict[row_data['active_set_membership']]]

                row.append()

            table.flush()

    @classmethod
    def read_scatter_plot_results_table(cls, file_path) -> pd.DataFrame:
        """ the reciprocal operation to `scatter_plot_results_table_to_hdf(..)`. Reads the table from file to produce a dataframe.

        common_file_path = Path('output/test_across_session_scatter_plot.h5')
        print(f'common_file_path: {common_file_path}')
        loaded_result_df = AcrossSessionsResults.read_scatter_plot_results_table(file_path=common_file_path)


        """
        with tb.open_file(file_path, mode='r') as file:
            table = file.root.ScatterPlotResults

            data = []
            for row in table.iterrows():
                neuron_uid = row['neuron_identity/neuron_uid'].decode()
                session_uid = row['neuron_identity/session_uid'].decode()
                session_uid_parts = session_uid.split("|")
                # global_uid_parts = neuron_uid.split("|")
                # print(f'neuron_uid: {neuron_uid}, global_uid_parts: {global_uid_parts}')

                # neuron_uid, session_uid, neuron_id, neuron_type, shank_index, cluster_index, qclu = neuron_identity

                row_data = {
                    'neuron_uid': neuron_uid,
                    'format_name': session_uid_parts[0],
                    'animal': session_uid_parts[1],
                    'exper_name': session_uid_parts[2],
                    'session_name': session_uid_parts[3],
                    'aclu': row['neuron_identity/neuron_id'],
                    'shank': row['neuron_identity/shank_index'],
                    'cluster': row['neuron_identity/cluster_index'],
                    'qclu': row['neuron_identity/qclu'],
                    # 'neuron_type': neuronTypesEnum(row['neuron_identity/neuron_type']).hdfcodingClassName, # Assuming reverse mapping is available
                    # 'active_set_membership': trackMembershipTypesEnum(row['active_set_membership']).name, # Assuming reverse mapping is available
                    'neuron_type': neuronTypesEnum(row['neuron_identity/neuron_type']),
                    'active_set_membership': trackExclusiveToMembershipTypeReverseDict[trackMembershipTypesEnum(row['active_set_membership'])], # Assuming reverse mapping is available
                    'lap_delta_minus': row['lap_firing_rates_delta/delta_minus'],
                    'lap_delta_plus': row['lap_firing_rates_delta/delta_plus'],
                    'replay_delta_minus': row['replay_firing_rates_delta/delta_minus'],
                    'replay_delta_plus': row['replay_firing_rates_delta/delta_plus'],
                }
                data.append(row_data)

            loaded_result_df = pd.DataFrame(data)

        return loaded_result_df


    @classmethod
    def add_results_to_inst_fr_results_table(cls, inst_fr_comps: InstantaneousSpikeRateGroupsComputation, curr_active_pipeline, common_file_path, file_mode='w') -> bool:
        """ computes the InstantaneousSpikeRateGroupsComputation needed for FigureTwo and serializes it out to an HDF file.
        Our final output table will be indexed by unique cells but the `InstantaneousSpikeRateGroupsComputation` data structure is currently organized by graph results.

        Usage:
            ## Specify the output file:
            common_file_path = Path('output/test_across_session_scatter_plot_new.h5')
            print(f'common_file_path: {common_file_path}')
            InstantaneousFiringRatesDataframeAccessor.add_results_to_inst_fr_results_table(curr_active_pipeline, common_file_path)

        """
        curr_session_context = curr_active_pipeline.get_session_context()

        try:
            print(f'\t doing specific instantaneous firing rate computation for context: {curr_session_context}...')
            if inst_fr_comps is None:
                ## recompute:
                inst_fr_comps = InstantaneousSpikeRateGroupsComputation(instantaneous_time_bin_size_seconds=0.01) # 10ms
                inst_fr_comps.compute(curr_active_pipeline=curr_active_pipeline, active_context=curr_session_context)

            ## Build the Output Dataframe:
            cell_firing_rate_summary_df: pd.DataFrame = inst_fr_comps.get_summary_dataframe() # Returns the dataframe with columns ['aclu', 'lap_delta_minus', 'lap_delta_plus', 'replay_delta_minus', 'replay_delta_plus', 'active_set_membership']

            # Get the aclu information for each aclu in the dataframe. Adds the ['aclu', 'shank', 'cluster', 'qclu', 'neuron_type'] columns
            # unique_aclu_information_df: pd.DataFrame = curr_active_pipeline.sess.spikes_df.spikes.extract_unique_neuron_identities()
            unique_aclu_information_df: pd.DataFrame = curr_active_pipeline.get_session_unique_aclu_information()

            # Horizontally join (merge) the dataframes
            result_df: pd.DataFrame = pd.merge(unique_aclu_information_df, cell_firing_rate_summary_df, left_on='aclu', right_on='aclu', how='inner')

            # Add this session context columns for each entry: creates the columns ['format_name', 'animal', 'exper_name', 'session_name']
            result_df[curr_session_context._get_session_context_keys()] = curr_session_context.as_tuple()

            # Reordering the columns to place the new columns on the left
            result_df = result_df[['format_name', 'animal', 'exper_name', 'session_name', 'aclu', 'shank', 'cluster', 'qclu', 'neuron_type', 'active_set_membership', 'lap_delta_minus', 'lap_delta_plus', 'replay_delta_minus', 'replay_delta_plus']]

            cls.scatter_plot_results_table_to_hdf(file_path=common_file_path, result_df=result_df, file_mode=file_mode)

            print(f'\t\t done (success).')
            return True

        except Exception as e:
            exception_info = sys.exc_info()
            e = CapturedException(e, exception_info)
            print(f"ERROR: encountered exception {e} while trying to compute the instantaneous firing rates and set self.across_sessions_instantaneous_fr_dict[{curr_session_context}]")
            inst_fr_comps = None
            return False


    @classmethod
    def build_shell_object_for_plot(cls, loaded_result_df: pd.DataFrame, column_name_to_colorize:str = 'session_name', active_set_cell_groups_column_name: str = 'active_set_membership', Laps_col_variable_names: Optional[List[str]] = None, PBE_col_variable_names: Optional[List[str]] = None, include_non_XdC_cells_as_inset: bool = False) -> Tuple[InstantaneousSpikeRateGroupsComputation, pd.DataFrame]:
        """ loads the previously saved out inst_fr_scatter_plot_results_table and prepares it for plotting.

        The values come from the `data_columns = ['lap_delta_minus', 'lap_delta_plus', 'replay_delta_minus', 'replay_delta_plus']` of the `loaded_result_df`
        (or alternate column pairs via `Laps_col_variable_names` / `PBE_col_variable_names`).
        returns a `InstantaneousSpikeRateGroupsComputation` _shell_obj which can be plotted

        Creates a modified 'visualization_df' from 'loaded_result_df' by adding columns: ['color', 'marker', 'scatter_props']

        When `include_non_XdC_cells_as_inset=True`, also attaches AnyC (non-XdC) fields:
            `_shell_obj.AnyC_aclus`, `_shell_obj.Fig2_Laps_AnyC_FR`, `_shell_obj.Fig2_Replay_AnyC_FR`

        Usage:
            ## Read the previously saved-out result:
            loaded_result_df: pd.DataFrame = InstantaneousFiringRatesDataframeAccessor.read_scatter_plot_results_table(file_path=common_file_path)
            _shell_obj, visualization_df = InstantaneousFiringRatesDataframeAccessor.build_shell_object_for_plot(loaded_result_df=loaded_result_df)
            # Perform the actual plotting:
            AcrossSessionsVisualizations.across_sessions_bar_graphs(_shell_obj, num_sessions=1, save_figure=False, enable_tiny_point_labels=False, enable_hover_labels=False)


        Usage 2:

            ## NOTE: LxC/SxC groups are determined ONLY by the `across_session_inst_fr_computation_df['active_set_membership']` column, specifically cells that have values of 'LxC' and 'SxC'
            # active_set_cell_groups_column_name: str = 'active_set_membership'
            # active_set_cell_groups_column_name: str = 'active_set_membership_from_stability'
            # active_set_cell_groups_column_name: str = 'active_set_membership_from_participation' # 2025-08-06
            active_set_cell_groups_column_name: str = 'active_set_membership_from_user_annotations' # 2025-08-08
            # active_set_cell_groups_column_name: str = 'active_set_membership_from_all' # 2025-08-06


            # Laps_col_variable_names: List[str] = ['lap_delta_minus', 'lap_delta_plus']
            # laps_y_axis_label = 'Lap-averaged Firing Rates (Hz)'
            Laps_col_variable_names: List[str] = ['ThetaDeltaMinus_ratio_participating_epochs', 'ThetaDeltaPlus_ratio_participating_epochs']
            laps_y_axis_label = 'Fraction of Participating Lap Epochs'

            # PBE_col_variable_names: List[str] = ['replay_delta_minus', 'replay_delta_plus']
            # pbe_y_axis_label = 'PBE-averaged Firing Rates (Hz)'
            PBE_col_variable_names: List[str] = ['ReplayDeltaMinus_ratio_participating_epochs', 'ReplayDeltaPlus_ratio_participating_epochs']
            pbe_y_axis_label = 'Fraction of Participating PBE Epochs'


            # fig2_export_folder = Path(r"E:/Dropbox (Personal)/Active/Kamran Diba Lab/Pho-Kamran-Meetings/2025-06-06 - EXPORTS FOR PUBLICATION/Figure 2 - XxC Bar").resolve()
            # Assert.path_exists(fig2_export_folder)

            active_across_session_inst_fr_computation_df = deepcopy(across_session_inst_fr_computation_df)
            # active_across_session_inst_fr_computation_df = deepcopy(stable_across_session_inst_fr_computation_df)
            assert active_set_cell_groups_column_name in across_session_inst_fr_computation_df

            ## Publication
            fig2_kwargs = dict(save_figure=True, enable_tiny_point_labels=False, enable_hover_labels=False, write_vector_format=True, prepare_for_publication=True, include_non_XdC_cells_as_inset=True,
                               laps_y_axis_label=laps_y_axis_label, pbe_y_axis_label=pbe_y_axis_label) ## Publication

            ## Debugging
            # fig2_kwargs = dict(save_figure=False, enable_tiny_point_labels=False, enable_hover_labels=True, write_vector_format=False, prepare_for_publication=False, include_non_XdC_cells_as_inset=True,
            #                    laps_y_axis_label=laps_y_axis_label, pbe_y_axis_label=pbe_y_axis_label) ## Debugging

            num_sessions: int = active_across_session_inst_fr_computation_df['session_uid'].nunique(dropna=True)
            across_session_inst_fr_computation_shell_obj, visualization_df = InstantaneousFiringRatesDataframeAccessor.build_shell_object_for_plot(loaded_result_df=active_across_session_inst_fr_computation_df,
                                                                                                                                                    active_set_cell_groups_column_name=active_set_cell_groups_column_name,
                                                                                                                                                    Laps_col_variable_names=Laps_col_variable_names, PBE_col_variable_names=PBE_col_variable_names,
                                                                                                                                                    include_non_XdC_cells_as_inset=fig2_kwargs.get('include_non_XdC_cells_as_inset', False))
            # Perform the actual plotting:
            fig2_ctxt, fig2, _fig_2_output_dict = AcrossSessionsVisualizations.across_sessions_bar_graphs(across_session_inst_fr_computation_shell_obj, num_sessions=num_sessions, **fig2_kwargs) # fig2_export_folder
            fig2

        """
        ## Scatter props:
        def build_unique_colors_mapping_for_column(df, column_name:str):
            # Get unique values and map them to colors
            unique_values = df[column_name].unique()
            colors = sns.color_palette('husl', n_colors=len(unique_values)) # Using seaborn to get a set of distinct colors
            # Create a mapping from unique values to colors
            color_mapping = {value: color for value, color in zip(unique_values, colors)}
            return color_mapping

        def build_unique_markers_mapping_for_column(df, column_name:str):
            # Get unique values and map them to colors
            unique_values = df[column_name].unique()

            pho_custom_allowed_filled_markers_list = ['o','^','8','s','p','d','P','X'] # all of these filled markers were chosen because they look like they represent similar quantities (they are the approx. same size and area.

            # marker_list = [(5, i) for i in np.arange(len(unique_values))] # [(5, 0), (5, 1), (5, 2)]
            marker_list = [pho_custom_allowed_filled_markers_list[i] for i in np.arange(len(unique_values))] # Each marker is of the form: (numsides, 1, angle)
            # Create a mapping from unique values to colors
            marker_mapping = {value: a_marker for value, a_marker in zip(unique_values, marker_list)}
            return marker_mapping


        # Begin Function Body ________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________ #
        # scatter_props_column_names = ['color', 'marker']
        # column_name_to_colorize:str = 'qclu'

        visualization_df: pd.DataFrame = deepcopy(loaded_result_df)

        color_mapping = build_unique_colors_mapping_for_column(visualization_df, column_name_to_colorize)
        # Apply the mapping to the 'property' column to create a new 'color' column
        visualization_df['color'] = visualization_df[column_name_to_colorize].map(color_mapping)

        column_name_to_markerize:str = 'animal'
        marker_mapping =  build_unique_markers_mapping_for_column(visualization_df, column_name_to_markerize)
        visualization_df['marker'] = visualization_df[column_name_to_markerize].map(marker_mapping)

        # build the final 'scatter_props' column
        # loaded_result_df['scatter_props'] = [{'edgecolor': a_color, 'marker': a_marker} for a_color, a_marker in zip(loaded_result_df['color'], loaded_result_df['marker'])]
        visualization_df['scatter_props'] = [{'marker': a_marker} for a_color, a_marker in zip(visualization_df['color'], visualization_df['marker'])]

        # For `loaded_result_df`, to recover the plottable FigureTwo points:
        table_columns = ['neuron_uid', 'aclu', 'lap_delta_minus', 'lap_delta_plus', 'replay_delta_minus', 'replay_delta_plus', active_set_cell_groups_column_name]
        # 1. Group by 'active_set_membership' (to get LxC and SxC groups which are processed separately)

        # loaded_result_df.groupby('active_set_membership')
        # 2. FigureTwo_a uses the lap_* columns and FigureTwo_b uses the replay_* columns

        # 3. Compute the mean and error bars for each of the four columns
        data_columns = ['lap_delta_minus', 'lap_delta_plus', 'replay_delta_minus', 'replay_delta_plus']

        grouped_df = visualization_df.groupby([active_set_cell_groups_column_name])
        LxC_df, SxC_df = [grouped_df.get_group(aValue) for aValue in ['LxC','SxC']] # Note that in general LxC and SxC might have differing numbers of cells.

        #TODO 2023-08-11 02:09: - [ ] These LxC/SxC_aclus need to be globally unique probably.
        # LxC_aclus = LxC_df.aclu.values
        # SxC_aclus = SxC_df.aclu.values
        LxC_aclus = LxC_df.neuron_uid.values
        SxC_aclus = SxC_df.neuron_uid.values
        # The arguments should be determined by the neuron information or the session, etc. Let's color based on session here.

        # LxC_scatter_props = [{'edgecolor': a_color, 'marker': a_marker} for a_color, a_marker in zip(LxC_df['color'], LxC_df['marker'])]
        # SxC_scatter_props = [{'edgecolor': a_color, 'marker': a_marker} for a_color, a_marker in zip(SxC_df['color'], SxC_df['marker'])]

        ## Hardcoded-override here:
        LxC_scatter_props = [{'alpha': 0.5, 'edgecolors':'black', 'linewidths':1, 'marker':a_marker} for a_color, a_marker in zip(LxC_df['color'], LxC_df['marker'])]
        SxC_scatter_props = [{'alpha': 0.5, 'edgecolors':'black', 'linewidths':1, 'marker':a_marker} for a_color, a_marker in zip(SxC_df['color'], SxC_df['marker'])] # a_marker, 's':80

        # , markeredgecolor="orange", markeredgewidth=5

        # LxC_scatter_props = LxC_df['scatter_props'].values
        # SxC_scatter_props = SxC_df['scatter_props'].values

        # ## Empty scatter_props
        # LxC_scatter_props = [{} for a_color, a_marker in zip(LxC_df['color'], LxC_df['marker'])]
        # SxC_scatter_props = [{} for a_color, a_marker in zip(SxC_df['color'], SxC_df['marker'])]

        ## Convert back to `InstantaneousSpikeRateGroupsComputation`'s language:
        if Laps_col_variable_names is None:
            Laps_col_variable_names = ['lap_delta_minus', 'lap_delta_plus']

        assert len(Laps_col_variable_names) == 2, f'len(Laps_col_variable_names) must be 2, but is {len(Laps_col_variable_names)}'
        Laps_delta_minus_col_name: str = Laps_col_variable_names[0]
        Laps_delta_plus_col_name: str = Laps_col_variable_names[1]

        Fig2_Laps_FR: list[SingleBarResult] = [SingleBarResult(v.mean(), v.std(), v, LxC_aclus, SxC_aclus, LxC_scatter_props, SxC_scatter_props) for v in (LxC_df[Laps_delta_minus_col_name].values, LxC_df[Laps_delta_plus_col_name].values, SxC_df[Laps_delta_minus_col_name].values, SxC_df[Laps_delta_plus_col_name].values)]

        if PBE_col_variable_names is None:
            PBE_col_variable_names = ['replay_delta_minus', 'replay_delta_plus']

        assert len(PBE_col_variable_names) == 2, f'len(PBE_col_variable_names) must be 2, but is {len(PBE_col_variable_names)}'
        PBE_delta_minus_col_name: str = PBE_col_variable_names[0]
        PBE_delta_plus_col_name: str = PBE_col_variable_names[1]

        Fig2_Replay_FR: list[SingleBarResult] = [SingleBarResult(v.mean(), v.std(), v, LxC_aclus, SxC_aclus, LxC_scatter_props, SxC_scatter_props) for v in (LxC_df[PBE_delta_minus_col_name].values, LxC_df[PBE_delta_plus_col_name].values, SxC_df[PBE_delta_minus_col_name].values, SxC_df[PBE_delta_plus_col_name].values)]

        # Fig2_Replay_FR: list[SingleBarResult] = [SingleBarResult(v.mean(), v.std(), v, LxC_aclus, SxC_aclus, LxC_scatter_props, SxC_scatter_props) for v in (LxC_df['replay_delta_minus'].values, LxC_df['replay_delta_plus'].values, SxC_df['replay_delta_minus'].values, SxC_df['replay_delta_plus'].values)]

        _shell_obj = InstantaneousSpikeRateGroupsComputation()
        _shell_obj.Fig2_Laps_FR = Fig2_Laps_FR
        _shell_obj.Fig2_Replay_FR = Fig2_Replay_FR
        _shell_obj.LxC_aclus = LxC_aclus
        _shell_obj.SxC_aclus = SxC_aclus
        # _shell_obj.LxC_scatter_props = LxC_scatter_props
        # _shell_obj.SxC_scatter_props = SxC_scatter_props

        if include_non_XdC_cells_as_inset:
            ## Attach AnyC (non-XdC) 2-bar results for the faint background scatter when membership column has 'AnyC'
            try:
                AnyC_df = grouped_df.get_group('AnyC')
            except KeyError:
                AnyC_df = visualization_df.iloc[0:0].copy() # empty frame with same columns

            AnyC_aclus = AnyC_df.neuron_uid.values if (len(AnyC_df) > 0 and 'neuron_uid' in AnyC_df.columns) else np.array([], dtype=object)
            AnyC_scatter_props = [{'alpha': 0.35, 'edgecolors': 'gray', 'linewidths': 0.5, 'marker': a_marker} for a_color, a_marker in zip(AnyC_df['color'], AnyC_df['marker'])] if len(AnyC_df) > 0 else []

            if len(AnyC_df) > 0:
                Fig2_Laps_AnyC_FR: list[SingleBarResult] = [SingleBarResult(v.mean(), v.std(), v, AnyC_aclus, AnyC_aclus, AnyC_scatter_props, AnyC_scatter_props) for v in (AnyC_df[Laps_delta_minus_col_name].values, AnyC_df[Laps_delta_plus_col_name].values)]
                Fig2_Replay_AnyC_FR: list[SingleBarResult] = [SingleBarResult(v.mean(), v.std(), v, AnyC_aclus, AnyC_aclus, AnyC_scatter_props, AnyC_scatter_props) for v in (AnyC_df[PBE_delta_minus_col_name].values, AnyC_df[PBE_delta_plus_col_name].values)]
            else:
                empty_vals = np.array([], dtype=float)
                Fig2_Laps_AnyC_FR = [SingleBarResult(None, None, empty_vals, AnyC_aclus, AnyC_aclus, None, None) for _ in range(2)]
                Fig2_Replay_AnyC_FR = [SingleBarResult(None, None, empty_vals, AnyC_aclus, AnyC_aclus, None, None) for _ in range(2)]

            _shell_obj.AnyC_aclus = AnyC_aclus
            _shell_obj.Fig2_Laps_AnyC_FR = Fig2_Laps_AnyC_FR
            _shell_obj.Fig2_Replay_AnyC_FR = Fig2_Replay_AnyC_FR

        return _shell_obj, visualization_df


    @classmethod
    def load_and_prepare_for_plot(cls, common_file_path) -> Tuple[InstantaneousSpikeRateGroupsComputation, pd.DataFrame]:
        """ loads the previously saved out inst_fr_scatter_plot_results_table and prepares it for plotting.

        returns a `InstantaneousSpikeRateGroupsComputation` _shell_obj which can be plotted

        Usage:
            _shell_obj, loaded_result_df = InstantaneousFiringRatesDataframeAccessor.load_and_prepare_for_plot(common_file_path)
            # Perform the actual plotting:
            AcrossSessionsVisualizations.across_sessions_bar_graphs(_shell_obj, num_sessions=1, save_figure=False, enable_tiny_point_labels=False, enable_hover_labels=False)

        """

        ## Read the previously saved-out result:
        loaded_result_df: pd.DataFrame = cls.read_scatter_plot_results_table(file_path=common_file_path)
        _shell_obj, visualization_df = cls.build_shell_object_for_plot(loaded_result_df=loaded_result_df)
        return _shell_obj, visualization_df






class AcrossSessionsResults:
    """

    Holds a reference to a centralized HDF5 file and a way of registering entries into it.

    Entries consist of:
        - AcrossSessionAggregating-level Results (such as those used in PhoDiba2023Paper
        - Links or References

    Batch Processing goes like:
    1. Discover Sessions
    2. Load the Session Data to gain access to the pipeline

    an_active_pipeline: NeuropyPipeline = all_sessions.get_pipeline(context: a_session_context)


    """



    #TODO 2023-08-10 21:34: - [ ] Ready to accumulate results!


    class ProcessedSessionResultsTable(tb.IsDescription):
        """ represents a single session's processing results in the scope of multiple sessions for use in a PyTables table or HDF5 output file """
        neuron_uid = StringCol(68)   # 16-character String, globally unique neuron identifier (across all sessions) composed of a session_uid and the neuron's (session-specific) aclu
        session_uid = StringCol(64)
        neuron_identities = NeuronIdentityTable()

        class LongShortNeuronComputedPropertiesTable(tb.IsDescription):
            """ Represents computed properties for a single neuron """
            long_pf_peak_x = tb.Float64Col()
            has_long_pf = tb.BoolCol()
            short_pf_peak_x = tb.Float64Col()
            has_short_pf = tb.BoolCol()
            has_na = tb.BoolCol()
            track_membership = EnumCol(trackMembershipTypesEnum, 'neither', base='uint8')
            long_non_replay_mean = tb.Float64Col()
            short_non_replay_mean = tb.Float64Col()
            non_replay_diff = tb.Float64Col()
            long_replay_mean = tb.Float64Col()
            short_replay_mean = tb.Float64Col()
            replay_diff = tb.Float64Col()
            long_mean = tb.Float64Col()
            short_mean = tb.Float64Col()
            mean_diff = tb.Float64Col()
            neuron_IDX = tb.Int64Col()
            num_replays = tb.Int32Col()
            long_num_replays = tb.Int32Col()
            short_num_replays = tb.Int32Col()
            neuron_type = tb.StringCol(itemsize=50)  # Adjust 'itemsize' based on your maximum string length




        # class GlobalComputationsTable(tb.IsDescription):
        #     """ represents a single session's processing results in the scope of multiple sessions for use in a PyTables table or HDF5 output file """
        #     session_uid = StringCol(32) # globally unique session identifier (across all sessions)
        #     format_name = StringCol(16)
        #     animal = StringCol(16)
        #     exper_name  = StringCol(32)
        #     session_name  = StringCol(32)


    # ==================================================================================================================== #
    # NeuronIdentityTable                                                                                                  #
    # ==================================================================================================================== #

    ## This seems definitionally a single-session result! It can be concatenated across sessions to make a multi-session one though!
    @classmethod
    def build_neuron_identity_table_to_hdf(cls, file_path, key: str, spikes_df: pd.DataFrame, session_uid:str="test_session_uid"):
        """ extracts a NeuronIdentityTable from the complete session spikes_df """
        unique_rows_df = spikes_df.spikes.extract_unique_neuron_identities()
        # Extract the selected columns as NumPy arrays
        aclu_array = unique_rows_df['aclu'].values
        shank_array = unique_rows_df['shank'].values
        cluster_array = unique_rows_df['cluster'].values
        qclu_array = unique_rows_df['qclu'].values
        neuron_type_array = unique_rows_df['neuron_type'].values
        neuron_types_enum_array = np.array([neuronTypesEnum[a_type.hdfcodingClassName] for a_type in neuron_type_array]) # convert NeuronTypes to neuronTypesEnum
        n_neurons = len(aclu_array)

        # Open the file with h5py to add attributes to the group. The pandas.HDFStore object doesn't provide a direct way to manipulate groups as objects, as it is primarily intended to work with datasets (i.e., pandas DataFrames)
        # with h5py.File(file_path, 'r+') as f:
        with tb.open_file(file_path, mode='a') as f:

            # f.create_dataset(f'{key}/neuron_ids', data=self.neuron_ids)
            # f.create_dataset(f'{key}/shank_ids', data=self.shank_ids)
            group = f.create_group(key, 'neuron_identities', title='each row uniquely identifies a neuron and its various loaded, labeled, and computed properties', createparents=True)

            table = f.create_table(group, 'table', NeuronIdentityTable, "Neuron identities")

            # Serialization
            row = table.row
            for i in np.arange(n_neurons):
                ## Build the row here from aclu_array, etc
                row['neuron_uid'] = f"{session_uid}|{aclu_array[i]}"
                row['session_uid'] = session_uid  # Provide an appropriate session identifier here
                row['neuron_id'] = aclu_array[i]
                row['neuron_type'] = neuron_types_enum_array[i]
                row['shank_index'] = shank_array[i]
                row['cluster_index'] = cluster_array[i] # self.peak_channels[i]
                row['qclu'] = qclu_array[i]  # Replace with appropriate value if available
                row.append()

            table.flush()

            # Metadata:
            # NOTE: group objects must use `_v_attrs` instead of `attrs` to set their attributes
            group._v_attrs['n_neurons'] = n_neurons
            group._v_attrs['session_uid'] = session_uid
            # group.attrs['dat_sampling_rate'] = self.sampling_rate
            # group.attrs['t_start'] = self.t_start
            # group.attrs['t_start'] = self.t_start
            # group.attrs['t_stop'] = self.t_stop



    @classmethod
    def build_session_pipeline_to_hdf(cls, file_path, key: str, curr_active_pipeline, debug_print=False):
        """ Saves out the entire session pipeline (corresponding for all processing on a single session) out to an HDF5 readable format.

        """
        if debug_print:
            print(f'file_path: {file_path}')
        return curr_active_pipeline.to_hdf(file_path=file_path, key=key)



    @function_attributes(short_name=None, tags=['HDF5', 'csv'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-06-09 16:35', related_items=[])
    @classmethod
    def post_compute_all_sessions_processing(cls, global_data_root_parent_path:Path, output_path_suffix: str, plotting_enabled:bool, output_override_path=None, inst_fr_output_filename: str=None):
        """ 2023-11-15 - called after batch computing all of the sessions and building the required output files. Loads them, processes them, and then plots them!

        
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionTables, AcrossSessionsResults, AcrossSessionsVisualizations
        from neuropy.utils.mixins.HDF5_representable import HDF_Converter
        from pyphoplacecellanalysis.General.Batch.runBatch import BatchResultDataframeAccessor

        # output_path_suffix: str = '2024-09-26'
        # output_path_suffix: str = '2024-10-22'
        output_path_suffix: str = '2025-04-17' 
        # output_path_suffix: str = '2025-06-03'
        # output_path_suffix: str = '2024-10-04'
        # inst_fr_output_filename: str = f'across_session_result_long_short_recomputed_inst_firing_rate_{output_path_suffix}.pkl'
        # inst_fr_output_filename: str = f'across_session_result_long_short_recomputed_inst_firing_rate_{output_path_suffix}_0.0009.pkl' # single time bin size
        # inst_fr_output_filename: str = f'across_session_result_long_short_recomputed_inst_firing_rate_{output_path_suffix}_0.0015.pkl' # single time bin size
        # inst_fr_output_filename: str = f'across_session_result_long_short_recomputed_inst_firing_rate_{output_path_suffix}_0.0025.pkl' # single time bin size
        # inst_fr_output_filename: str = f'across_session_result_long_short_recomputed_inst_firing_rate_{output_path_suffix}_0.025.pkl' # single time bin size
        inst_fr_output_filename: str = f'across_session_result_long_short_recomputed_inst_firing_rate_{output_path_suffix}_1000.0.pkl' # single time bin size

        ## INPUTS: included_session_contexts, included_h5_paths
        neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table = AcrossSessionTables.build_all_known_tables(included_session_contexts, included_h5_paths, should_restore_native_column_types=True)

        ## different than load_all_combined_tables, which seems to work with `long_short_fr_indicies_analysis_table`
        # graphics_output_dict |= AcrossSessionsVisualizations.across_sessions_firing_rate_index_figure(long_short_fr_indicies_analysis_results=long_short_fr_indicies_analysis_table, num_sessions=num_sessions, save_figure=True)

        ## Load all across-session tables from the pickles:
        output_path_suffix: str = f'{output_path_suffix}'
        neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table = AcrossSessionTables.load_all_combined_tables(override_output_parent_path=collected_outputs_directory, output_path_suffix=output_path_suffix) # output_path_suffix=f'2023-10-04-GL-Recomp'
        # num_sessions = len(neuron_replay_stats_table.session_uid.unique().to_numpy())
        # print(f'num_sessions: {num_sessions}')
        num_sessions: int = len(long_short_fr_indicies_analysis_table['session_uid'].unique())
        print(f'num_sessions: {num_sessions}')

        inst_fr_output_load_filepath: Path = collected_outputs_directory.joinpath(inst_fr_output_filename).resolve() # single time bin size # non-instantaneous version
        assert inst_fr_output_load_filepath.exists()
        # inst_fr_output_filename: str = inst_fr_output_load_filepath.name
        # across_session_inst_fr_computation, across_sessions_instantaneous_fr_dict, across_sessions_instantaneous_frs_list = AcrossSessionsResults.load_across_sessions_data(global_data_root_parent_path=global_data_root_parent_path, inst_fr_output_filename=inst_fr_output_filename)
        across_session_inst_fr_computation, across_sessions_instantaneous_fr_dict, across_sessions_instantaneous_frs_list = AcrossSessionsResults.load_across_sessions_data(global_data_root_parent_path=inst_fr_output_load_filepath.parent, inst_fr_output_filename=inst_fr_output_filename)

        graphics_output_dict = AcrossSessionsResults.post_compute_all_sessions_processing(global_data_root_parent_path=collected_outputs_directory, output_path_suffix=output_path_suffix, plotting_enabled=False, output_override_path=Path('../../output'), inst_fr_output_filename=inst_fr_output_filename)

        num_sessions = len(across_sessions_instantaneous_fr_dict)
        print(f'num_sessions: {num_sessions}')

        # Convert byte strings to regular strings
        neuron_replay_stats_table = neuron_replay_stats_table.applymap(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
        neuron_replay_stats_table

        
        """
        # 2023-10-04 - Load Saved across-sessions-data and testing Batch-computed inst_firing_rates:
        ## Load the saved across-session results:
        if inst_fr_output_filename is None:
            inst_fr_output_filename: str = f'across_session_result_long_short_recomputed_inst_firing_rate_{output_path_suffix}.pkl'
        across_session_inst_fr_computation, across_sessions_instantaneous_fr_dict, across_sessions_instantaneous_frs_list = AcrossSessionsResults.load_across_sessions_data(global_data_root_parent_path=global_data_root_parent_path, inst_fr_output_filename=inst_fr_output_filename) ## LOADING?!?!?
        # across_sessions_instantaneous_fr_dict = loadData(global_batch_result_inst_fr_file_path)
        num_sessions = len(across_sessions_instantaneous_fr_dict)
        print(f'num_sessions: {num_sessions}')

        ## Load all across-session tables from the pickles:
        output_path_suffix: str = f'{output_path_suffix}'
        neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table = AcrossSessionTables.load_all_combined_tables(override_output_parent_path=global_data_root_parent_path, output_path_suffix=output_path_suffix) # output_path_suffix=f'2023-10-04-GL-Recomp'
        num_sessions = len(neuron_replay_stats_table.session_uid.unique().to_numpy())
        print(f'num_sessions: {num_sessions}')

        # Does its own additions to `long_short_fr_indicies_analysis_table` table based on the user labeled LxC/SxCs
        annotation_man = UserAnnotationsManager()
        # Hardcoded included_session_contexts:
        included_session_contexts = annotation_man.get_hardcoded_good_sessions()

        if output_override_path is None:
            output_override_path = Path('output').resolve()
            output_override_path.mkdir(parents=True, exist_ok=True)
            

        LxC_uids = []
        SxC_uids = []

        for a_ctxt in included_session_contexts:
            session_uid = a_ctxt.get_description(separator="|", include_property_names=False)
            session_cell_exclusivity: SessionCellExclusivityRecord = annotation_man.annotations[a_ctxt].get('session_cell_exclusivity', None)
            LxC_uids.extend([f"{session_uid}|{aclu}" for aclu in session_cell_exclusivity.LxC])
            SxC_uids.extend([f"{session_uid}|{aclu}" for aclu in session_cell_exclusivity.SxC])

        # [a_ctxt.get_description(separator="|", include_property_names=False) for a_ctxt in included_session_contexts]

        long_short_fr_indicies_analysis_table['XxC_status'] = 'Shared'
        long_short_fr_indicies_analysis_table.loc[np.isin(long_short_fr_indicies_analysis_table.neuron_uid, LxC_uids), 'XxC_status'] = 'LxC'
        long_short_fr_indicies_analysis_table.loc[np.isin(long_short_fr_indicies_analysis_table.neuron_uid, SxC_uids), 'XxC_status'] = 'SxC'

        ## 2023-10-11 - Get the long peak location
        long_short_fr_indicies_analysis_table['long_pf_peak_x'] = neuron_replay_stats_table['long_pf_peak_x']
        # long_short_fr_indicies_analysis_table

        # long_short_fr_indicies_analysis_table_filename = 'output/2023-10-07_long_short_fr_indicies_analysis_table.csv'
        long_short_fr_indicies_analysis_table_filename: Path = output_override_path.joinpath(f'{output_path_suffix}_long_short_fr_indicies_analysis_table.csv')
        long_short_fr_indicies_analysis_table.to_csv(long_short_fr_indicies_analysis_table_filename)
        print(f'saved: {long_short_fr_indicies_analysis_table_filename}')



        # 2023-10-10 - Statistics for `across_sessions_bar_graphs`, analysing `across_session_inst_fr_computation`
        binom_test_chance_result = pho_stats_perform_diagonal_line_binomial_test(long_short_fr_indicies_analysis_table)
        print(f'binom_test_chance_result: {binom_test_chance_result}')

        LxC_Laps_T_result, SxC_Laps_T_result, LxC_Replay_T_result, SxC_Replay_T_result = pho_stats_bar_graph_t_tests(across_session_inst_fr_computation)


        ## Plotting:
        graphics_output_dict = {}
        if plotting_enabled:
            # matplotlib_configuration_update(is_interactive=True, backend='Qt5Agg')

            long_short_fr_indicies_analysis_table.plot.scatter(x='long_pf_peak_x', y='x_frs_index', title='Pf Peak position vs. LapsFRI', ylabel='Lap FRI')
            long_short_fr_indicies_analysis_table.plot.scatter(x='long_pf_peak_x', y='y_frs_index', title='Pf Peak position vs. ReplayFRI', ylabel='Replay FRI')

            ## 2023-10-04 - Run `AcrossSessionsVisualizations` corresponding to the PhoDibaPaper2023 figures for all sessions
            ## Hacks the `PaperFigureTwo` and `InstantaneousSpikeRateGroupsComputation`
            global_multi_session_context, _out_aggregate_fig_2 = AcrossSessionsVisualizations.across_sessions_bar_graphs(across_session_inst_fr_computation, num_sessions, enable_tiny_point_labels=False, enable_hover_labels=False)

            graphics_output_dict |= AcrossSessionsVisualizations.across_sessions_firing_rate_index_figure(long_short_fr_indicies_analysis_results=long_short_fr_indicies_analysis_table, num_sessions=num_sessions, save_figure=True)

            graphics_output_dict |= AcrossSessionsVisualizations.across_sessions_long_and_short_firing_rate_replays_v_laps_figure(neuron_replay_stats_table=neuron_replay_stats_table, num_sessions=num_sessions, save_figure=True)


            # ## Aggregate across all of the sessions to build a new combined `InstantaneousSpikeRateGroupsComputation`, which can be used to plot the "PaperFigureTwo", bar plots for many sessions.
            # global_multi_session_context = IdentifyingContext(format_name='kdiba', num_sessions=num_sessions) # some global context across all of the sessions, not sure what to put here.


        return graphics_output_dict


    # ==================================================================================================================== #
    # Old (Pre 2023-07-30 Rewrite)                                                                                         #
    # ==================================================================================================================== #

    # Across Sessions Helpers
    @classmethod
    def save_across_sessions_data(cls, across_sessions_instantaneous_fr_dict, global_data_root_parent_path:Path, inst_fr_output_filename:str='across_session_result_long_short_inst_firing_rate.pkl'):
        """ Save the instantaneous firing rate results dict: (# Dict[IdentifyingContext] = InstantaneousSpikeRateGroupsComputation)

        Saves the `self.across_sessions_instantaneous_fr_dict`
        """
        global_batch_result_inst_fr_file_path = Path(global_data_root_parent_path).joinpath(inst_fr_output_filename).resolve() # Use Default
        print(f'global_batch_result_inst_fr_file_path: {global_batch_result_inst_fr_file_path}')
        # Save the all sessions instantaneous firing rate dict to the path:
        saveData(global_batch_result_inst_fr_file_path, across_sessions_instantaneous_fr_dict)

    @classmethod
    def load_across_sessions_data(cls, global_data_root_parent_path:Path, inst_fr_output_filename:str='across_session_result_long_short_inst_firing_rate.pkl') -> Tuple[InstantaneousSpikeRateGroupsComputation, Dict[IdentifyingContext, InstantaneousSpikeRateGroupsComputation], List[InstantaneousSpikeRateGroupsComputation]]:
        """ Load the instantaneous firing rate results dict: (# Dict[IdentifyingContext] = InstantaneousSpikeRateGroupsComputation)

            To correctly aggregate results across sessions, it only makes sense to combine entries at the `.cell_agg_inst_fr_list` variable and lower (as the number of cells can be added across sessions, treated as unique for each session).

        Usage:

            ## Load the saved across-session results:
            inst_fr_output_filename = 'long_short_inst_firing_rate_result_handlers_2023-07-12.pkl'
            across_session_inst_fr_computation, across_sessions_instantaneous_fr_dict, across_sessions_instantaneous_frs_list = AcrossSessionsResults.load_across_sessions_data(global_data_root_parent_path=global_data_root_parent_path, inst_fr_output_filename=inst_fr_output_filename)
            # across_sessions_instantaneous_fr_dict = loadData(global_batch_result_inst_fr_file_path)
            num_sessions = len(across_sessions_instantaneous_fr_dict)
            print(f'num_sessions: {num_sessions}')

            ## Aggregate across all of the sessions to build a new combined `InstantaneousSpikeRateGroupsComputation`, which can be used to plot the "PaperFigureTwo", bar plots for many sessions.
            global_multi_session_context = IdentifyingContext(format_name='kdiba', num_sessions=num_sessions) # some global context across all of the sessions, not sure what to put here.

            # To correctly aggregate results across sessions, it only makes sense to combine entries at the `.cell_agg_inst_fr_list` variable and lower (as the number of cells can be added across sessions, treated as unique for each session).

            ## Display the aggregate across sessions:
            _out_fig_2 = PaperFigureTwo(instantaneous_time_bin_size_seconds=0.01) # WARNING: we didn't save this info
            # _out_fig_2.compute(curr_active_pipeline=curr_active_pipeline)
            # Cannot call `.compute(curr_active_pipeline=curr_active_pipeline)` like we normally would because everything is manually set.
            _out_fig_2.computation_result = across_session_inst_fr_computation
            _out_fig_2.active_identifying_session_ctx = across_session_inst_fr_computation.active_identifying_session_ctx
            # Set callback, the only self-specific property
            _out_fig_2._pipeline_file_callback_fn = curr_active_pipeline.output_figure # lambda args, kwargs: self.write_to_file(args, kwargs, curr_active_pipeline)
            _out_fig_2.display(active_context=global_multi_session_context, title_modifier_fn=lambda original_title: f"{original_title} ({num_sessions} sessions)")

            
            ## 2024-09-04 - It looks like the values of `across_sessions_instantaneous_fr_dict` changed from `InstantaneousSpikeRateGroupsComputation` to Tuple[Context, InstantaneousSpikeRateGroupsComputation, inst_fr_t_bin_size]
            
        """
        from pyphoplacecellanalysis.General.Batch.runBatch import BatchResultDataframeAccessor
        
        global_batch_result_inst_fr_file_path = Path(global_data_root_parent_path).joinpath(inst_fr_output_filename).resolve() # Use Default
        print(f'global_batch_result_inst_fr_file_path: {global_batch_result_inst_fr_file_path}')
        Assert.path_exists(global_batch_result_inst_fr_file_path)
        across_sessions_instantaneous_fr_dict = loadData(global_batch_result_inst_fr_file_path) ## LOAD THE DATA - across_sessions_instantaneous_fr_dict - looks like a dictionary with keys of float time_bin_size values and dictionaries as values -- the dictionaries are empty though
        num_sessions = len(across_sessions_instantaneous_fr_dict)
        print(f'num_sessions: {num_sessions}')
        # across_sessions_instantaneous_frs_list: List[InstantaneousSpikeRateGroupsComputation] = list(across_sessions_instantaneous_fr_dict.values())
        assert np.all([len(v) == 3 for v in across_sessions_instantaneous_fr_dict.values()]), f"expected values to be tuples Tuple[Context, InstantaneousSpikeRateGroupsComputation, inst_fr_t_bin_size] but were: {list(across_sessions_instantaneous_fr_dict.values())}" # they're actually all 

        across_sessions_instantaneous_frs_ctxts_list: List[IdentifyingContext] = [v[0] for v in across_sessions_instantaneous_fr_dict.values()]
        across_sessions_instantaneous_frs_list: List[InstantaneousSpikeRateGroupsComputation] = [v[1] for v in across_sessions_instantaneous_fr_dict.values()]        
        across_sessions_instantaneous_frs_t_bin_size_list: List[float] = [v[2] for v in across_sessions_instantaneous_fr_dict.values()]
        ## Aggregate across all of the sessions to build a new combined `InstantaneousSpikeRateGroupsComputation`, which can be used to plot the "PaperFigureTwo", bar plots for many sessions.
        global_multi_session_context = IdentifyingContext(format_name='kdiba', num_sessions=num_sessions) # some global context across all of the sessions, not sure what to put here.
        # _out.cell_agg_inst_fr_list = cell_agg_firing_rates_list # .shape (n_cells,)
        across_session_inst_fr_computation = InstantaneousSpikeRateGroupsComputation()
        across_session_inst_fr_computation.active_identifying_session_ctx = global_multi_session_context

        all_contexts_list: List[IdentifyingContext] = list(across_sessions_instantaneous_fr_dict.keys())
        assert len(all_contexts_list) > 0, f"len(all_contexts_list) should be > 0 -- must have at least one element"
        first_context = all_contexts_list[0]
        context_column_names = list(first_context.keys()) # ['format_name', 'animal', 'exper_name', 'session_name']
        expanded_context_df = pd.DataFrame.from_records([a_ctx.as_tuple() for a_ctx in all_contexts_list], columns=context_column_names)
        context_minimal_names = expanded_context_df.batch_results._build_minimal_session_identifiers_list()
        # print(f"context_minimal_names: {context_minimal_names}")
        assert len(context_minimal_names) == len(all_contexts_list)

        context_minimal_names_map = dict(zip(all_contexts_list, context_minimal_names))

        def _build_session_dep_aclu_identifier(session_context: IdentifyingContext, session_relative_aclus: np.ndarray):
            """ kdiba_pin01_one_fet11-01_12-58-54_{aclu}
                with `context_minimal_names_map` - get tiny names like: a0s1, a0s2
            Captures: `context_minimal_names_map`
            """
            # return [f"{session_context}_{aclu}" for aclu in session_relative_aclus] # need very short version
            return [f"{context_minimal_names_map[session_context]}_{aclu}" for aclu in session_relative_aclus] # need very short version

        unique_animals = IdentifyingContext.find_unique_values(all_contexts_list)['animal'] # {'gor01', 'pin01', 'vvp01'}
        # Get number of animals to plot
        marker_list = [(5, i) for i in np.arange(len(unique_animals))] # [(5, 0), (5, 1), (5, 2)]
        scatter_props = [{'marker': mkr} for mkr in marker_list]  # Example, you should provide your own scatter properties
        scatter_props_dict = dict(zip(unique_animals, scatter_props))
        # {'pin01': {'marker': (5, 0)}, 'gor01': {'marker': (5, 1)}, 'vvp01': {'marker': (5, 2)}}
        # Pass a function that will return a set of kwargs for a given context
        def _return_scatter_props_fn(ctxt: IdentifyingContext):
            """ captures `scatter_props_dict` """
            animal_id = str(ctxt.animal)
            return scatter_props_dict[animal_id]

        LxC_aclus = np.concatenate([_build_session_dep_aclu_identifier(k, v.LxC_aclus) for k, v in zip(across_sessions_instantaneous_frs_ctxts_list, across_sessions_instantaneous_frs_list)])
        SxC_aclus = np.concatenate([_build_session_dep_aclu_identifier(k, v.SxC_aclus) for k, v in zip(across_sessions_instantaneous_frs_ctxts_list, across_sessions_instantaneous_frs_list)])

        across_session_inst_fr_computation.LxC_aclus = LxC_aclus
        across_session_inst_fr_computation.SxC_aclus = SxC_aclus

        ## Scatter props:
        LxC_scatter_props = [_return_scatter_props_fn(k) for k, v in zip(across_sessions_instantaneous_frs_ctxts_list, across_sessions_instantaneous_frs_list)]
        SxC_scatter_props = [_return_scatter_props_fn(k) for k, v in zip(across_sessions_instantaneous_frs_ctxts_list, across_sessions_instantaneous_frs_list)]

        # across_session_inst_fr_computation.LxC_scatter_props = LxC_scatter_props
        # across_session_inst_fr_computation.SxC_scatter_props = SxC_scatter_props

        # Broken as of 2023-10-03:
        across_session_inst_fr_computation.LxC_scatter_props = None
        across_session_inst_fr_computation.SxC_scatter_props = None

        # i = 0
        # across_sessions_instantaneous_frs_list[i].LxC_aclus
        # LxC_aclus = across_sessions_instantaneous_frs_list[0].LxC_ThetaDeltaPlus.LxC_aclus
        # SxC_aclus = across_sessions_instantaneous_frs_list[0].LxC_ThetaDeltaPlus.SxC_aclus

        # Note that in general LxC and SxC might have differing numbers of cells.
        across_session_inst_fr_computation.Fig2_Laps_FR = [SingleBarResult(v.mean(), v.std(), v, LxC_aclus, SxC_aclus, LxC_scatter_props, SxC_scatter_props) for v in (np.concatenate([across_sessions_instantaneous_frs_list[i].LxC_ThetaDeltaMinus.cell_agg_inst_fr_list for i in np.arange(num_sessions) if across_sessions_instantaneous_frs_list[i].LxC_ThetaDeltaMinus is not None]),
                                                        np.concatenate([across_sessions_instantaneous_frs_list[i].LxC_ThetaDeltaPlus.cell_agg_inst_fr_list for i in np.arange(num_sessions) if across_sessions_instantaneous_frs_list[i].LxC_ThetaDeltaPlus is not None]),
                                                        np.concatenate([across_sessions_instantaneous_frs_list[i].SxC_ThetaDeltaMinus.cell_agg_inst_fr_list for i in np.arange(num_sessions) if across_sessions_instantaneous_frs_list[i].SxC_ThetaDeltaMinus is not None]),
                                                        np.concatenate([across_sessions_instantaneous_frs_list[i].SxC_ThetaDeltaPlus.cell_agg_inst_fr_list for i in np.arange(num_sessions) if across_sessions_instantaneous_frs_list[i].SxC_ThetaDeltaPlus is not None]))]


        across_session_inst_fr_computation.Fig2_Replay_FR = [SingleBarResult(v.mean(), v.std(), v, LxC_aclus, SxC_aclus, LxC_scatter_props, SxC_scatter_props) for v in (np.concatenate([across_sessions_instantaneous_frs_list[i].LxC_ReplayDeltaMinus.cell_agg_inst_fr_list for i in np.arange(num_sessions) if across_sessions_instantaneous_frs_list[i].LxC_ReplayDeltaMinus is not None]),
                                                        np.concatenate([across_sessions_instantaneous_frs_list[i].LxC_ReplayDeltaPlus.cell_agg_inst_fr_list for i in np.arange(num_sessions) if across_sessions_instantaneous_frs_list[i].LxC_ReplayDeltaPlus is not None]),
                                                        np.concatenate([across_sessions_instantaneous_frs_list[i].SxC_ReplayDeltaMinus.cell_agg_inst_fr_list for i in np.arange(num_sessions) if across_sessions_instantaneous_frs_list[i].SxC_ReplayDeltaMinus is not None]),
                                                        np.concatenate([across_sessions_instantaneous_frs_list[i].SxC_ReplayDeltaPlus.cell_agg_inst_fr_list for i in np.arange(num_sessions) if across_sessions_instantaneous_frs_list[i].SxC_ReplayDeltaPlus is not None]))]

        return across_session_inst_fr_computation, across_sessions_instantaneous_fr_dict, across_sessions_instantaneous_frs_list


    # ==================================================================================================================================================================================================================================================================================== #
    # 2025-05-09 - Combined CSV output                                                                                                                                                                                                                                                     #
    # ==================================================================================================================================================================================================================================================================================== #

    @function_attributes(short_name=None, tags=['across-sessions', 'publication', 'CSV', '_neuron_replay_stats_df'], input_requires=[], output_provides=[],
                         requires_global_keys=['long_short_fr_indicies_analysis', 'long_short_post_decoding', 'DirectionalLaps'], uses=[], used_by=[], creation_date='2025-06-09 17:31', related_items=['AcrossSessionTables.build_neuron_replay_stats_table'])
    @classmethod
    def build_neuron_identities_df_for_CSV(cls, curr_active_pipeline) -> pd.DataFrame:
        """ Gathers and then exports all available neuron information (both identity and computed in computations) for each neuron

        Responsible for `*_neuron_replay_stats_df.csv` one for each session

        AcrossSessionTables.build_and_save_all_combined_tables, .build_neuron_identities_table, .build_neuron_replay_stats_table, .build_long_short_fr_indicies_analysis_table
            
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsResults
        
        all_neuron_stats_table: pd.DataFrame = AcrossSessionsResults.build_neuron_identities_df_for_CSV(curr_active_pipeline=curr_active_pipeline)
        
        
        """
        from neuropy.core.neuron_identities import NeuronExtendedIdentityTuple, neuronTypesEnum, NeuronIdentityTable, NeuronIdentityDataframeAccessor
        from neuropy.utils.mixins.HDF5_representable import HDF_Converter
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsResults # for build_neuron_identity_table_to_hdf
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import get_proper_global_spikes_df
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.LongShortTrackComputations import JonathanFiringRateAnalysisResult        
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.LongShortTrackComputations import InstantaneousSpikeRateGroupsComputation
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.LongShortTrackComputations import ExpectedVsObservedResult
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrackTemplates
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrialByTrialActivityResult
        from pyphoplacecellanalysis.Analysis.reliability import TrialByTrialActivity


        session_context = curr_active_pipeline.get_session_context() 

        # Handle long|short firing rate index:
        long_short_fr_indicies_analysis_results = curr_active_pipeline.global_computation_results.computed_data['long_short_fr_indicies_analysis']
        x_frs_index, y_frs_index = long_short_fr_indicies_analysis_results['x_frs_index'], long_short_fr_indicies_analysis_results['y_frs_index'] # use the all_results_dict as the computed data value
        active_context = long_short_fr_indicies_analysis_results['active_context']
        # Need to map keys of dict to an absolute dict value:
        sess_specific_aclus = list(x_frs_index.keys())
        session_ctxt_key:str = active_context.get_description(separator='|', subset_includelist=IdentifyingContext._get_session_context_keys())

        long_short_fr_indicies_analysis_results_h5_df = pd.DataFrame([(f"{session_ctxt_key}|{aclu}", session_ctxt_key, aclu, x_frs_index[aclu], y_frs_index[aclu]) for aclu in sess_specific_aclus], columns=['neuron_uid', 'session_uid', 'aclu','x_frs_index', 'y_frs_index'])
        # long_short_fr_indicies_analysis_results_h5_df.to_hdf(file_path, key=f'{a_global_computations_group_key}/long_short_fr_indicies_analysis', format='table', data_columns=True)
        ## OUTPUTS: long_short_fr_indicies_analysis_results_h5_df
        

        # long_short_post_decoding result: __________________________________________________________________________________ #
        curr_long_short_post_decoding = curr_active_pipeline.global_computation_results.computed_data['long_short_post_decoding']
        # expected_v_observed_result = curr_long_short_post_decoding.expected_v_observed_result
        curr_long_short_rr = curr_long_short_post_decoding.rate_remapping
        rate_remapping_df = curr_long_short_rr.rr_df
        # Flat_epoch_time_bins_mean, Flat_decoder_time_bin_centers, num_neurons, num_timebins_in_epoch, num_total_flat_timebins, is_short_track_epoch, is_long_track_epoch, short_short_diff, long_long_diff = expected_v_observed_result.Flat_epoch_time_bins_mean, expected_v_observed_result.Flat_decoder_time_bin_centers, expected_v_observed_result.num_neurons, expected_v_observed_result.num_timebins_in_epoch, expected_v_observed_result.num_total_flat_timebins, expected_v_observed_result.is_short_track_epoch, expected_v_observed_result.is_long_track_epoch, expected_v_observed_result.short_short_diff, expected_v_observed_result.long_long_diff
        ## OUTPUTS: rate_remapping_df
        

        # Rate Remapping _____________________________________________________________________________________________________ #
        rate_remapping_df: pd.DataFrame = rate_remapping_df[['laps', 'replays', 'skew', 'max_axis_distance_from_center', 'distance_from_center', 'has_considerable_remapping']]
        # rate_remapping_df.to_hdf(file_path, key=f'{a_global_computations_group_key}/rate_remapping', format='table', data_columns=True)
        rate_remapping_df = rate_remapping_df.reset_index(drop=False).neuron_identity.make_neuron_indexed_df_global(session_context, add_expanded_session_context_keys=True, add_extended_aclu_identity_columns=True)


        # jonathan_firing_rate_analysis_result _______________________________________________________________________________ #
        jonathan_firing_rate_analysis_result: JonathanFiringRateAnalysisResult = curr_active_pipeline.global_computation_results.computed_data.jonathan_firing_rate_analysis

        ## try to add extra columns if available:
        directional_laps_results = curr_active_pipeline.global_computation_results.computed_data['DirectionalLaps']
        assert directional_laps_results is not None, f"Must have directional_laps_results!"
        rank_order_results = curr_active_pipeline.global_computation_results.computed_data.get('RankOrder', None) # : "RankOrderComputationsContainer"
        if rank_order_results is not None:
            minimum_inclusion_fr_Hz: float = rank_order_results.minimum_inclusion_fr_Hz
            included_qclu_values: List[int] = rank_order_results.included_qclu_values
        else:        
            ## get from parameters:
            minimum_inclusion_fr_Hz: float = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.minimum_inclusion_fr_Hz
            included_qclu_values: List[int] = curr_active_pipeline.global_computation_results.computation_config.rank_order_shuffle_analysis.included_qclu_values
                    

        track_templates = directional_laps_results.get_templates(minimum_inclusion_fr_Hz=minimum_inclusion_fr_Hz, included_qclu_values=included_qclu_values) # non-shared-only -- !! Is minimum_inclusion_fr_Hz=None the issue/difference?
        
        try:
            _neuron_replay_stats_df, _all_pf2D_peaks_modified_columns = jonathan_firing_rate_analysis_result.add_peak_promenance_pf_peaks(curr_active_pipeline=curr_active_pipeline, track_templates=track_templates)
        except (KeyError, ValueError, AttributeError) as e:
            print(f'\tfailed to `add_peak_promenance_pf_peaks`, with error e: {e}. skipping.')            
        except Exception:
            raise

        try:
            _neuron_replay_stats_df, _all_pf1D_peaks_modified_columns = jonathan_firing_rate_analysis_result.add_directional_pf_maximum_peaks(track_templates=track_templates)
        except (KeyError, ValueError, AttributeError) as e:
            print(f'\tfailed to `add_directional_pf_maximum_peaks`, with error e: {e}. skipping.')            
        except Exception:
            raise


        _neuron_replay_stats_df = deepcopy(jonathan_firing_rate_analysis_result.neuron_replay_stats_df) ## this is okay because both of the above modify the `jonathan_firing_rate_analysis_result.neuron_replay_stats_df`
        _neuron_replay_stats_df = HDF_Converter.prepare_neuron_indexed_dataframe_for_hdf(_neuron_replay_stats_df, active_context=deepcopy(session_context), aclu_column_name=None)        
        
        # jonathan_firing_rate_analysis_result.to_hdf(file_path=file_path, key=f'{a_global_computations_group_key}/jonathan_fr_analysis', active_context=session_context)
        # jonathan_firing_rate_analysis_result

        ## OUTPUTS: _neuron_replay_stats_df

        ## InstantaneousSpikeRateGroupsComputation ____________________________________________________________________________ #
        # try:
        #     inst_spike_rate_groups_result: InstantaneousSpikeRateGroupsComputation = curr_active_pipeline.global_computation_results.computed_data.long_short_inst_spike_rate_groups # = InstantaneousSpikeRateGroupsComputation(instantaneous_time_bin_size_seconds=0.01) # 10ms
        #     # inst_spike_rate_groups_result.compute(curr_active_pipeline=self, active_context=self.sess.get_context())
        #     # inst_spike_rate_groups_result.to_hdf(file_path, f'{a_global_computations_group_key}/inst_fr_comps') # held up by SpikeRateTrends.inst_fr_df_list  # to HDF, don't need to split it
        #     # NotImplementedError: a_field_attr: Attribute(name='LxC_aclus', default=None, validator=None, repr=True, eq=True, eq_key=None, order=True, order_key=None, hash=None, init=False, metadata=mappingproxy({'tags': ['dataset'], 'serialization': {'hdf': True}, 'custom_serialization_fn': None, 'hdf_metadata': {'track_eXclusive_cells': 'LxC'}}), type=<class 'numpy.ndarray'>, converter=None, kw_only=False, inherited=False, on_setattr=None, alias='LxC_aclus') could not be serialized and _ALLOW_GLOBAL_NESTED_EXPANSION is not allowed.
            
        # except (KeyError, AttributeError) as e:
        #     print(f'long_short_inst_spike_rate_groups is missing and will be skipped. Error: {e}')
        # except NotImplementedError as e:
        #     print(f'long_short_inst_spike_rate_groups failed to save to HDF5 due to NotImplementedError issues and will be skipped. Error {e}')
        # except TypeError as e:
        #     # TypeError: Object dtype dtype('O') has no native HDF5 equivalent
        #     print(f'long_short_inst_spike_rate_groups failed to save to HDF5 due to type issues and will be skipped. This is usually caused by Python None values. Error {e}')
        # except Exception:
        #     raise

        # if not isinstance(expected_v_observed_result, ExpectedVsObservedResult):
        #     expected_v_observed_result = ExpectedVsObservedResult(**expected_v_observed_result.to_dict())

        # # expected_v_observed_result.to_hdf(file_path=file_path, key=f'{a_global_computations_group_key}/expected_v_observed_result', active_context=session_context) # 'output/test_ExpectedVsObservedResult.h5', '/expected_v_observed_result')

        force_recompute_TrialByTrialActivity: bool = False
        # force_recompute_TrialByTrialActivity: bool = True
        needs_recompute_TrialByTrialActivity: bool = True
        directional_trial_by_trial_activity_result: TrialByTrialActivityResult = curr_active_pipeline.global_computation_results.computed_data.get('TrialByTrialActivity', None)

        try:
            if directional_trial_by_trial_activity_result is None:
                needs_recompute_TrialByTrialActivity = True
            else:
                if directional_trial_by_trial_activity_result.is_result_version_earlier_than('2025.07.31_0'):
                    needs_recompute_TrialByTrialActivity = True
                else:
                    needs_recompute_TrialByTrialActivity = False

        except (KeyError, ValueError, AttributeError) as e:
            print(f'\tfailed to get `directional_trial_by_trial_activity_result`, with error e: {e}. trying recompute.')
            needs_recompute_TrialByTrialActivity = True    
        except Exception as e:
            raise


        stability_df = None
        try:
            ## Recompute as needed
            if needs_recompute_TrialByTrialActivity or force_recompute_TrialByTrialActivity:
                # if `KeyError: 'TrialByTrialActivity'` recompute
                print(f'TrialByTrialActivity is not computed, computing it...')
                curr_active_pipeline.perform_specific_computation(computation_functions_name_includelist=['_build_trial_by_trial_activity_metrics'], enabled_filter_names=None, fail_on_exception=True, debug_print=False)
                directional_trial_by_trial_activity_result = curr_active_pipeline.global_computation_results.computed_data.get('TrialByTrialActivity', None) ## try again to get the result
                assert directional_trial_by_trial_activity_result is not None, f"directional_trial_by_trial_activity_result is None even after forcing recomputation!!"
                print(f'\t done.')


            stability_df = deepcopy(directional_trial_by_trial_activity_result.stability_df)
            ## Merge Stability info into neurons CSV

            ## INPUTS: stability_df

            ## Prepare stability_df:
            # stability_df = stability_df.rename(columns={'stability_stability_class':'stability_class'}, inplace=False)
            stability_df = deepcopy(stability_df).add_prefix('stability_').rename(columns={'stability_stability_class':'stability_class', 'stability_aclu':'aclu'}, inplace=False) ## add the 'stability_' prefix to all columns, then fixed the doublely named one and the aclu column
            stability_df = stability_df.neuron_identity.make_neuron_indexed_df_global(session_context, add_expanded_session_context_keys=True, add_extended_aclu_identity_columns=True)


            # initial_num_rows: int = len(_neuron_replay_stats_df)
            # join_cell_id_column_name: str = 'neuron_uid'
            # # join_cell_id_column_name: str = 'aclu'

            # ## merge in `stability_df`'s unique columns on 'aclu'. Note that 'stability_df' has way more cells than 'all_neuron_stats_table' which I believe are confined to just the place cells
            # _neuron_replay_stats_df = pd.merge(_neuron_replay_stats_df, stability_df[[join_cell_id_column_name] + [col for col in stability_df.columns if col not in _neuron_replay_stats_df.columns and col != join_cell_id_column_name]], on=join_cell_id_column_name)
            # ## check
            # # assert len(all_neuron_stats_table) == initial_num_rows, f"initial_num_rows: {initial_num_rows}, len(all_neuron_stats_table): {len(all_neuron_stats_table)}"
            # if len(_neuron_replay_stats_df) != initial_num_rows:
            #     print(f"WARNING: initial_num_rows: {initial_num_rows}, len(all_neuron_stats_table): {len(_neuron_replay_stats_df)}")

            ## OUTPUTS: _neuron_replay_stats_df

        except (KeyError, ValueError, AttributeError) as e:
            print(f'\tfailed to `directional_trial_by_trial_activity_result`, with error e: {e}. skipping.')            
            stability_df = None
        except Exception:
            raise


        ##TODO: remainder of global_computations
        # self.global_computation_results.to_hdf(file_path, key=f'{a_global_computations_group_key}')

        # AcrossSessionsResults.build_neuron_identity_table_to_hdf(file_path, key=session_group_key, spikes_df=self.sess.spikes_df, session_uid=session_uid)

        decoders_total_num_spikes_df, (_LxC_cells_df, _SxC_cells_df) = TrackTemplates.perform_determine_quant_cell_eXclusivities(track_templates=track_templates)
        decoders_total_num_spikes_df = decoders_total_num_spikes_df.neuron_identity.make_neuron_indexed_df_global(curr_active_pipeline.get_session_context(), add_expanded_session_context_keys=False, add_extended_aclu_identity_columns=True)
        
        ## OUTPUTS: decoders_total_num_spikes_df

        # ==================================================================================================================================================================================================================================================================================== #
        # Begin building fresh df                                                                                                                                                                                                                                                              #
        # ==================================================================================================================================================================================================================================================================================== #
        spikes_df: pd.DataFrame = get_proper_global_spikes_df(owning_pipeline_reference=curr_active_pipeline)
        unique_neuron_identities_df: pd.DataFrame = spikes_df.spikes.extract_unique_neuron_identities()
        neuron_types_enum_array = np.array([neuronTypesEnum[a_type.hdfcodingClassName] for a_type in unique_neuron_identities_df['neuron_type']]) # convert NeuronTypes to neuronTypesEnum
        unique_neuron_identities_df['neuron_type']  = neuron_types_enum_array
        unique_neuron_identities_df = unique_neuron_identities_df.neuron_identity.make_neuron_indexed_df_global(curr_active_pipeline.get_session_context(), add_expanded_session_context_keys=True, add_extended_aclu_identity_columns=True)
        # unique_neuron_identities_df

        initial_num_rows: int = len(unique_neuron_identities_df)
        
        ## OUTPUT: unique_neuron_identities_df
        ## INPUTS: long_short_fr_indicies_analysis_results_h5_df, rate_remapping_df, _neuron_replay_stats_df
        

        ## Combine all unique columns from the three loaded dataframes: [neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table], into a merged df `all_neuron_stats_table`
        all_neuron_stats_table: pd.DataFrame = deepcopy(unique_neuron_identities_df)
        ## All dataframes have the same number of rows and are uniquely indexed by their 'neuron_uid' column. Add the additional columns from `long_short_fr_indicies_analysis_table` to `all_neuron_stats_table`

        ## OUTPUTS: _neuron_replay_stats_df
        ## merge in `_neuron_replay_stats_df`'s columns
        _neuron_replay_stats_df = pd.merge(all_neuron_stats_table, _neuron_replay_stats_df[['neuron_uid'] + [col for col in _neuron_replay_stats_df.columns if col not in all_neuron_stats_table.columns and col != 'neuron_uid']], on='neuron_uid')
        ## merge in `long_short_fr_indicies_analysis_results_h5_df`'s columns
        _neuron_replay_stats_df = pd.merge(_neuron_replay_stats_df, long_short_fr_indicies_analysis_results_h5_df[['neuron_uid'] + [col for col in long_short_fr_indicies_analysis_results_h5_df.columns if col not in _neuron_replay_stats_df.columns and col != 'neuron_uid']], on='neuron_uid')
        ## merge in `rate_remapping_df`'s columns
        _neuron_replay_stats_df = pd.merge(_neuron_replay_stats_df, rate_remapping_df[['neuron_uid'] + [col for col in rate_remapping_df.columns if col not in _neuron_replay_stats_df.columns and col != 'neuron_uid']], on='neuron_uid')
        ## merge in `decoders_total_num_spikes_df`'s columns
        _neuron_replay_stats_df = pd.merge(_neuron_replay_stats_df, decoders_total_num_spikes_df[['neuron_uid'] + [col for col in decoders_total_num_spikes_df.columns if col not in _neuron_replay_stats_df.columns and col != 'neuron_uid']], on='neuron_uid')

        join_cell_id_column_name: str = 'neuron_uid'
        # join_cell_id_column_name: str = 'aclu'
        ## merge in `stability_df`'s unique columns on 'aclu'. Note that 'stability_df' has way more cells than 'all_neuron_stats_table' which I believe are confined to just the place cells
        _neuron_replay_stats_df = pd.merge(_neuron_replay_stats_df, stability_df[[join_cell_id_column_name] + [col for col in stability_df.columns if col not in _neuron_replay_stats_df.columns and col != join_cell_id_column_name]], on=join_cell_id_column_name)


        ## check
        # assert len(all_neuron_stats_table) == initial_num_rows, f"initial_num_rows: {initial_num_rows}, len(all_neuron_stats_table): {len(all_neuron_stats_table)}"

        if len(_neuron_replay_stats_df) != initial_num_rows:
            print(f"WARNING: initial_num_rows: {initial_num_rows}, len(all_neuron_stats_table): {len(_neuron_replay_stats_df)}")

        return _neuron_replay_stats_df


    @function_attributes(short_name=None, tags=['across-sessions'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-06-09 17:31', related_items=[])
    @classmethod
    def build_neuron_identities_CSV(cls, file_path, curr_active_pipeline) -> pd.DataFrame:
        """ 
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsResults
        
        all_neuron_stats_table, file_path = AcrossSessionsResults.build_neuron_identities_CSV(curr_active_pipeline=curr_active_pipeline)
        
        
        """
        all_neuron_stats_table: pd.DataFrame = AcrossSessionsResults.build_neuron_identities_df_for_CSV(curr_active_pipeline=curr_active_pipeline)
        file_path = Path(file_path)
        file_path = file_path.with_suffix('.csv')
        all_neuron_stats_table.to_csv(file_path)
        return (all_neuron_stats_table, file_path)
    


    @classmethod
    def load_all_neuron_identities_CSV(cls, override_output_parent_path:Optional[Path]=None, output_path_suffix:Optional[str]=None):
        """Save converted back to .h5 file, .csv file, and several others

        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsResults

            all_neuron_stats_table, all_loaded_csv_dfs = AcrossSessionsResults.load_all_neuron_identities_CSV(override_output_parent_path=global_data_root_parent_path, output_path_suffix=f'_{BATCH_DATE_TO_USE}')


        """
        # Build the output paths:
        out_parent_path: Path = override_output_parent_path or Path('output/across_session_results')
        out_parent_path = out_parent_path.resolve()

        if output_path_suffix is not None:
            out_parent_path = out_parent_path.joinpath(output_path_suffix).resolve()

        # out_parent_path.mkdir(parents=True, exist_ok=True)
        assert out_parent_path.exists(), f"out_parent_path: '{out_parent_path}' must exist to load the tables!"

        # '2025-06-10_Lab_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_5.0-2006-6-07_16-40-19_neuron_replay_stats_df.csv'
        csv_file_match_glob = '*_neuron_replay_stats_df.csv'
        
        found_files = list(out_parent_path.glob(csv_file_match_glob))
        all_loaded_csv_dfs = []
        for a_found_csv in found_files:
            print(f'loading "{a_found_csv}"...')
            a_found_df: pd.DataFrame = pd.read_csv(a_found_csv)
            # try to rename the columns if needed
            # a_found_df.rename(columns=cls.aliases_columns_dict, inplace=True)
            all_loaded_csv_dfs.append(a_found_df)

        all_neuron_stats_table: pd.DataFrame = pd.concat(all_loaded_csv_dfs, axis='index')

        ## Load the exported sessions experience_ranks CSV and use it to add the ['session_experience_rank', 'session_experience_orientation_rank'] columns to the tables:
        try:
            sessions_df, (experience_rank_map_dict, experience_orientation_rank_map_dict), _callback_add_df_columns = load_and_apply_session_experience_rank_csv("./data/sessions_experiment_datetime_df.csv", session_uid_str_sep='|')
            all_loaded_csv_dfs = [_callback_add_df_columns(v, session_id_column_name='session_uid') for v in all_loaded_csv_dfs]
            all_neuron_stats_table: pd.DataFrame = pd.concat(all_loaded_csv_dfs, axis='index')

        except Exception as e:
            print(f'failed to load and apply the sessions rank CSV to tables. Error: {e}')
            raise
        
        return all_neuron_stats_table, all_loaded_csv_dfs
    



class ConciseSessionIdentifiers:
    """ Building and Parsing a minimal list of session identifiers
    
    
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import ConciseSessionIdentifiers
    
    
    Factored out of `BatchResultDataframeAccessor._build_minimal_session_identifiers_list(...)` on 2024-09-18
        
    """
    @function_attributes(short_name=None, tags=['concise', 'format', 'identifier'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-09-18 11:34', related_items=['parse_concise_abbreviated_neuron_identifying_strings'])
    @classmethod
    def _build_minimal_session_identifiers_list(cls, df: pd.DataFrame):
        """Build a list of short unique identifiers for the good sessions:
        Adds Column: ['context_minimal_name']
        
        ['a0s0', 'a0s1', 'a0s2', 'a0s3', 'a0s4', 'a0s5', 'a0s6', ... 'a2s10', 'a2s11', 'a2s12', 'a2s13', 'a2s14', 'a2s15', 'a2s16', 'a2s17', 'a2s18', 'a2s19']
        
        TODO: Critical: this 
        #TODO 2023-07-20 21:23: - [ ] This needs to only be ran on a dataframe containing all of the sessions! If it's filtered at all, the session numbers will vary depending on how it's filtered!
        
        Usage:
        
            all_contexts_list: List[IdentifyingContext] = list(across_sessions_instantaneous_fr_dict.keys())
            assert len(all_contexts_list) > 0 # must have at least one element
            first_context = all_contexts_list[0]
            context_column_names = list(first_context.keys()) # ['format_name', 'animal', 'exper_name', 'session_name']
            expanded_context_df = pd.DataFrame.from_records([a_ctx.as_tuple() for a_ctx in all_contexts_list], columns=context_column_names)
            context_minimal_names = expanded_context_df.batch_results._build_minimal_session_identifiers_list()
            # print(f"context_minimal_names: {context_minimal_names}")
            assert len(context_minimal_names) == len(all_contexts_list)

            context_minimal_names_map = dict(zip(all_contexts_list, context_minimal_names))

            def _build_session_dep_aclu_identifier(session_context: IdentifyingContext, session_relative_aclus: np.ndarray):
                # return [f"{session_context}_{aclu}" for aclu in session_relative_aclus] # need very short version
                return [f"{context_minimal_names_map[session_context]}_{aclu}" for aclu in session_relative_aclus] # need very short version

            unique_animals = IdentifyingContext.find_unique_values(all_contexts_list)['animal'] # {'gor01', 'pin01', 'vvp01'}
            # Get number of animals to plot
            marker_list = [(5, i) for i in np.arange(len(unique_animals))] # [(5, 0), (5, 1), (5, 2)]
            scatter_props = [{'marker': mkr} for mkr in marker_list]  # Example, you should provide your own scatter properties
            scatter_props_dict = dict(zip(unique_animals, scatter_props))
            # {'pin01': {'marker': (5, 0)}, 'gor01': {'marker': (5, 1)}, 'vvp01': {'marker': (5, 2)}}
            # Pass a function that will return a set of kwargs for a given context
            def _return_scatter_props_fn(ctxt: IdentifyingContext):
                animal_id = str(ctxt.animal)
                return scatter_props_dict[animal_id]

            LxC_aclus = np.concatenate([_build_session_dep_aclu_identifier(k, v.LxC_aclus) for k, v in zip(across_sessions_instantaneous_frs_ctxts_list, across_sessions_instantaneous_frs_list)])
            SxC_aclus = np.concatenate([_build_session_dep_aclu_identifier(k, v.SxC_aclus) for k, v in zip(across_sessions_instantaneous_frs_ctxts_list, across_sessions_instantaneous_frs_list)])

        
        """
        # Extract unique values for each column
        unique_format_names = df['format_name'].unique()
        unique_animals = df['animal'].unique()
        unique_exper_names = df['exper_name'].unique()
        unique_session_names = df['session_name'].unique()

        # Create mapping to shorthand notation for each column
        format_name_mapping = {name: f'f{i}' for i, name in enumerate(unique_format_names)}
        animal_mapping = {name: f'a{i}' for i, name in enumerate(unique_animals)}
        exper_name_mapping = {name: f'e{i}' for i, name in enumerate(unique_exper_names)}
        session_name_mapping = {name: f's{i}' for i, name in enumerate(unique_session_names)}

        # Create a mapping for 'session_name' within each 'animal'
        # animal_session_mapping = {animal: {session: f'{animal[0]}{i}s{j}' for j, session in enumerate(df[df['animal'] == animal]['session_name'].unique())} for i, animal in enumerate(df['animal'].unique())} # 'g0s0'
        animal_session_mapping = {animal: {session: f'{animal_mapping[animal]}s{j}' for j, session in enumerate(df[df['animal'] == animal]['session_name'].unique())} for i, animal in enumerate(df['animal'].unique())} # 'g0s0'

        # Replace original values with shorthand notation
        for animal, session_mapping in animal_session_mapping.items():
            # df.loc[df['animal'] == animal, 'session_name'] = df.loc[df['animal'] == animal, 'session_name'].replace(session_mapping)
            df.loc[df['animal'] == animal, 'context_minimal_name'] = df.loc[df['animal'] == animal, 'session_name'].replace(session_mapping)

        return df['context_minimal_name']

    @function_attributes(short_name=None, tags=['concise', 'abbreviated', 'parse'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-09-18 11:31', related_items=['_build_minimal_session_identifiers_list'])
    @classmethod
    def parse_concise_abbreviated_neuron_identifying_strings(cls, data: List[str]) -> pd.DataFrame:
        """ parses ['a0s0_109', 'a0s1_3', 'a0s1_29', 'a0s1_103', 'a0s3_90', 'a0s4_91', 'a0s4_95', 'a1s1_23', 'a1s2_25', 'a1s3_14', 'a1s3_30', 'a1s3_32', 'a2s0_8', 'a2s0_27', 'a2s1_27'] into ( animal_idx, session_idx, and aclu)
        """
        parsed_data: List[Tuple[int, int, int]] = []
        for entry in data:
            match = re.match(r'a(\d+)s(\d+)_(\d+)', entry)
            if match:
                animal_idx, session_idx, aclu = map(int, match.groups())
                parsed_data.append((animal_idx, session_idx, aclu))
            else:
                raise ValueError(f"String format not recognized: {entry}")
        
        parsed_aclus_df = pd.DataFrame(parsed_data, columns=['animal_idx', 'session_idx', 'aclu'])
        parsed_aclus_df['is_session_novel'] = (parsed_aclus_df['session_idx'] < 2)
        return parsed_aclus_df



# ==================================================================================================================== #
# HDF5 Across File Aggregations                                                                                        #
# ==================================================================================================================== #

@define(slots=False)
class H5FileReference:
    short_name: str
    path: Path


@define(slots=False)
class ExternallyReferencedItem:
    foreign_key: str # the key in the external file that is referenced
    local_key: str # the key that will be created in the new reference table


@define(slots=False)
class H5FileAggregator:
    """ a class for loading and either building external links to or consolidating multiple .h5 files

    Usage:
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import H5FileAggregator
        session_group_keys: List[str] = [("/" + a_ctxt.get_description(separator="/", include_property_names=False)) for a_ctxt in session_identifiers] # 'kdiba/gor01/one/2006-6-08_14-26-15'
        neuron_identities_table_keys = [f"{session_group_key}/neuron_identities/table" for session_group_key in session_group_keys]
        a_loader = H5FileAggregator.init_from_file_lists(file_list=included_h5_paths, table_key_list=neuron_identities_table_keys)
        _out_table = a_loader.load_and_consolidate()
        _out_table


    """
    file_reference_list: List[H5FileReference] = field(default=Factory(list))
    table_key_list: List[str] = field(default=Factory(list))


    @property
    def file_short_name(self) -> list[Path]:
        return [a_ref.short_name for a_ref in self.file_reference_list]

    @property
    def file_list(self) -> list[Path]:
        return [a_ref.path for a_ref in self.file_reference_list]


    @classmethod
    def init_from_file_lists(cls, file_list, table_key_list=None, short_name_list=None):
        """


        table_key_list: only used for external linking mode, which was initially concieved of being a property of the class which was called H5ExternalLinker or something at the time.

        """
        if short_name_list is None:
            try:
                short_name_list = [a_file.filename for a_file in file_list]
            except AttributeError:
                # for Path inputs:
                short_name_list = [a_file.name for a_file in file_list]

        assert len(short_name_list) == len(file_list), f"short_name_list: {short_name_list} is not equal length to file_list: {file_list}"
        if table_key_list is not None:
            assert len(table_key_list) == len(file_list)
        return cls(file_reference_list=[H5FileReference(short_name=a_short_name, path=a_file) for a_short_name, a_file in zip(short_name_list, file_list)], table_key_list=table_key_list)


    def load_and_consolidate(self, table_key_list=None, fail_on_exception:bool=True) -> pd.DataFrame:
        """
        Loads .h5 files and consolidates into a master table

        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import H5FileReference, H5ExternalLinkBuilder

            session_short_names: List[str] = [a_ctxt.get_description(separator='_') for a_ctxt in included_session_contexts] # 'kdiba.gor01.one.2006-6-08_14-26-15'
            session_group_keys: List[str] = [("/" + a_ctxt.get_description(separator="/", include_property_names=False)) for a_ctxt in included_session_contexts] # 'kdiba/gor01/one/2006-6-08_14-26-15'
            neuron_identities_table_keys = [f"{session_group_key}/neuron_identities/table" for session_group_key in session_group_keys]
            a_loader = H5ExternalLinkBuilder.init_from_file_lists(file_list=included_h5_paths, table_key_list=neuron_identities_table_keys, short_name_list=session_short_names)
            _out_table = a_loader.load_and_consolidate()
            _out_table

        """
        table_key_list = table_key_list or self.table_key_list
        data_frames = []
        for file, table_key in zip(self.file_list, table_key_list):
            try:
                with tb.open_file(file, mode='r') as h5_file:
                        a_table = h5_file.get_node(table_key)
                        # print(f'a_table: {a_table}')
                        # for a_record in a_table

                        # data_frames.append(a_table)
        #                 for table in h5_file.get_node(table_key):
        #                 # for table in h5_file.root:
                        # df = pd.DataFrame.from_records(a_table[:]) # .read()
                        df = pd.DataFrame.from_records(a_table.read())
                        data_frames.append(df)
            # except NoSuchNodeError:
            except BaseException as e:
                if fail_on_exception:
                    raise
                else:
                    print(f'failed for file path: {str(file)}, table_key: {table_key}. wth exception {e}. Skipping.')


        print(f'concatenating dataframes from {len(data_frames)} of {len(self.file_list)} files')
        # master_table = pd.concat(data_frames, ignore_index=True)
        master_table = PandasHelpers.safe_concat(data_frames, ignore_index=True)
        return master_table


    def build_linking_results(self, destination_file_path, referential_group_key: str = 'referential_group', table_key_list=None, destination_file_mode='w', fail_on_exception:bool=True):
        """ Creates (or overwrites) a new .h5 file at `destination_file_path` containing external links to existing files in self.file_list

        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import H5FileReference, H5ExternalLinkBuilder

            session_short_names: List[str] = [a_ctxt.get_description(separator='_') for a_ctxt in included_session_contexts] # 'kdiba.gor01.one.2006-6-08_14-26-15'
            session_group_keys: List[str] = [("/" + a_ctxt.get_description(separator="/", include_property_names=False)) for a_ctxt in included_session_contexts] # 'kdiba/gor01/one/2006-6-08_14-26-15'
            neuron_identities_table_keys = [f"{session_group_key}/neuron_identities/table" for session_group_key in session_group_keys]
            a_loader = H5ExternalLinkBuilder.init_from_file_lists(file_list=included_h5_paths, table_key_list=neuron_identities_table_keys, short_name_list=session_short_names)
            # _out_table = a_loader.load_and_consolidate()
            # _out_table

            destination_file_path, external_file_links = a_loader.build_linking_results('output/test_linking_file.h5', fail_on_exception=False)
            external_file_links

        """
        table_key_list = table_key_list or self.table_key_list

        # , session_identifiers, external_h5_links
        external_file_links: Dict = {}
        with tb.open_file(destination_file_path, mode=destination_file_mode) as f: # this mode='w' is correct because it should overwrite the previous file and not append to it.
            a_referential_group: Group = f.create_group('/', referential_group_key, title='external links to all of the files in the H5ExternalLinkBuilder', createparents=True)
            for file_short_name, file, table_key in zip(self.file_short_name, self.file_list, table_key_list):
                try:
                    with tb.open_file(file, mode='r') as h5_file:
                        a_table = h5_file.get_node(table_key)
                        # print(f'a_table: {a_table}')
                        an_external_link = f.create_external_link(where=a_referential_group, name=file_short_name, target=a_table, createparents=False)
                        # an_external_link = f.create_external_link(where=f'file:/path/to/node', name, target=f'file:{file}{table_key}', createparents=False)
                        # external_file_links.append(an_external_link)
                        external_file_links[file_short_name] = an_external_link
                # except NoSuchNodeError:
                except Exception as e:
                    if fail_on_exception:
                        raise
                    else:
                        print(f'failed for file: {file_short_name}, path: {str(file)}, table_key: {table_key}. wth exception {e}. Skipping.')
                        external_file_links[file_short_name] = None


        print(f'added {len(external_file_links)} links to file.')
        return destination_file_path, external_file_links




def check_output_h5_files(included_file_paths, minimum_good_file_size_GB:float=0.01, include_too_small_files:bool=False):
        """
        Usage:

        df = check_output_h5_files(included_file_paths=included_h5_paths)
        df
        """
        metadata = []

        for a_file in included_file_paths:
            # if not a_file.exists():
            if not isinstance(a_file, Path):
                a_file = Path(a_file).resolve()
            fetched_metadata = get_file_metadata(a_file)
            if fetched_metadata is None:
                print(f'file {a_file} does not exist. Skipping.')
            else:
                if fetched_metadata['file_size'] < minimum_good_file_size_GB:
                    print(f'WARN: file_size < {minimum_good_file_size_GB} for {a_file}!')
                    if include_too_small_files:
                        print(f'\t Continuing hesitantly.')
                        metadata.append(fetched_metadata)
                else:
                    # file size is reasonable:
                    metadata.append(fetched_metadata)


        # pd.options.display.float_format = '{:.2f}'.format
        df = pd.DataFrame(metadata)
        # df.style.format("{:.1f}") # suppresses scientific notation display only for this dataframe. Alternatively: pd.options.display.float_format = '{:.2f}'.format
        # df['file_size'] = df['file_size'].round(decimals=2)

        # with pd.option_context('display.float_format', lambda x: f'{x:,.3f}'):
            # print(df)
        return df


def save_filelist_to_text_file(output_paths, filelist_path: Path):
    _out_string = '\n'.join([str(a_file) for a_file in output_paths])
    print(f'{_out_string}')
    print(f'saving out to "{filelist_path}"...')
    with open(filelist_path, 'w') as f:
        f.write(_out_string)
    return _out_string, filelist_path


def build_output_filelists(filelist_save_parent_path: Path, included_session_basedirs: List[Path], BATCH_DATE_TO_USE:str, source_computer_name:str='GreatLakes', dest_computer_name:str='LabWorkstation', custom_suffix: str=''):
    """
    Usage:
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import build_output_filelists

        output_filelist_transfer_dict = build_output_filelists(filelist_save_parent_path=global_data_root_parent_path, included_session_basedirs=included_session_basedirs, BATCH_DATE_TO_USE=BATCH_DATE_TO_USE, dest_computer_name='LabWorkstation', custom_suffix='_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0')

    """
    _dest_computers_dict = {'Apogee':Path(r'/~/W/Data/'), 'LabWorkstation':Path(r'/media/MAX/cloud/turbo/Data'), 'GreatLakes':Path(r'/nfs/turbo/umms-kdiba/Data')}
    # output_filelist_paths = []
    output_filelist_transfer_dict = {}

    included_h5_paths = [a_dir.joinpath('output','pipeline_results.h5').resolve() for a_dir in included_session_basedirs]
    included_pkl_output_paths = [a_dir.joinpath(f'loadedSessPickle{custom_suffix}.pkl').resolve() for a_dir in included_session_basedirs]
    included_global_computation_pkl_paths = [a_dir.joinpath('output','global_computation_results.pkl').resolve() for a_dir in included_session_basedirs]
    # included_global_computation_h5_paths = [a_dir.joinpath('output','global_computations.h5').resolve() for a_dir in included_session_basedirs]

    filelist_dict = dict(zip(['pkls', 'global_pkls', 'HDF5'], (included_pkl_output_paths, included_global_computation_pkl_paths, included_h5_paths)))

    # Save output filelist:
    # h5_filelist_path = filelist_save_parent_path.joinpath(f'fileList_Greatlakes_HDF5_{BATCH_DATE_TO_USE}.txt').resolve()
    # _out_string, src_filelist_HDF5_savepath = save_filelist_to_text_file(included_h5_paths, h5_filelist_path)
    # output_filelist_paths.append(src_filelist_HDF5_savepath)

    # pkls_filelist_path = filelist_save_parent_path.joinpath(f'fileList_Greatlakes_pkls_{BATCH_DATE_TO_USE}.txt').resolve()
    # _out_string, src_filelist_pkls_savepath = save_filelist_to_text_file(included_pkl_output_paths, pkls_filelist_path)
    # output_filelist_paths.append(src_filelist_pkls_savepath)

    # global_pkls_filelist_path = filelist_save_parent_path.joinpath(f'fileList_Greatlakes_global_pkls_{BATCH_DATE_TO_USE}.txt').resolve()
    # _out_string, src_filelist_global_pkls_savepath = save_filelist_to_text_file(included_global_computation_pkl_paths, global_pkls_filelist_path)
    # output_filelist_paths.append(src_filelist_global_pkls_savepath)

    # source_parent_path = Path(r'/media/MAX/cloud/turbo/Data')
    # source_parent_path = Path(r'/nfs/turbo/umms-kdiba/Data')
    source_parent_path: Path = _dest_computers_dict[source_computer_name]
    # dest_parent_path = Path(r'/~/W/Data/')
    dest_parent_path: Path = _dest_computers_dict[dest_computer_name]
    # # Build the destination filelist from the source_filelist and the two paths:
    for a_filelist_name, a_source_filelist in filelist_dict.items():
        # Non-converted:
        source_filelist_path = filelist_save_parent_path.joinpath(f'fileList_{source_computer_name}_{a_filelist_name}_{BATCH_DATE_TO_USE}.txt').resolve()
        _out_string, a_src_filelist_savepath = save_filelist_to_text_file(a_source_filelist, source_filelist_path)
        # output_filelist_paths.append(a_src_filelist_savepath)

        ## Converted
        filelist_dest_paths = convert_filelist_to_new_parent(a_source_filelist, original_parent_path=source_parent_path, dest_parent_path=dest_parent_path)
        dest_Computer_h5_filelist_path = filelist_save_parent_path.joinpath(f'dest_fileList_{dest_computer_name}_{a_filelist_name}_{BATCH_DATE_TO_USE}.txt').resolve()
        _out_string, dest_filelist_savepath = save_filelist_to_text_file(filelist_dest_paths, dest_Computer_h5_filelist_path)
        # output_filelist_paths.append(dest_filelist_savepath)

        output_filelist_transfer_dict[a_src_filelist_savepath] = dest_filelist_savepath

    return output_filelist_transfer_dict


def copy_files_in_filelist_to_dest(filelist_text_file='fileList_GreatLakes_HDF5_2023-09-29-GL.txt', target_directory='/path/to/target/directory'):
    """
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import copy_files_in_filelist_to_dest

    copy_files_in_filelist_to_dest(filelist_text_file="/nfs/turbo/umms-kdiba/Data/fileList_GreatLakes_HDF5_2023-09-29-GL.txt", target_directory=Path('output/extracted_hdf5_files/').resolve())


    """
    # Read the file paths from the text file
    with open(filelist_text_file, 'r') as f:
        file_paths = f.readlines()

    # Remove newline characters from each line
    file_paths = [x.strip() for x in file_paths]

    # Target directory where files will be copied

    # Copy each file to the target directory
    for file_path in file_paths:
        print(f'copying {file_path} to {target_directory}...')
        shutil.copy(file_path, target_directory)
    print(f'done.')


@function_attributes(short_name=None, tags=['copy', 'batch', 'across_session'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-09-04 09:05', related_items=[])
def copy_session_folder_files_to_target_dir(good_session_concrete_folders, target_dir: Path, RESULT_DATE_TO_USE: str, custom_file_types_dict: Dict, debug_print=True, dry_run: bool=False):
    """ Copes files from the individual session data folders to a shared location (such as a collected_outputs folder)
    
    Usage:
        ## INPUTS: good_session_concrete_folders, target_dir, BATCH_DATE_TO_USE, custom_file_types_dict
        from pyphoplacecellanalysis.General.Batch.runBatch import get_file_path_if_file_exists
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import copy_session_folder_files_to_target_dir

        custom_file_types_dict = {'recomputed_inst_fr_comps': (lambda a_session_folder: get_file_path_if_file_exists(a_session_folder.output_folder.joinpath(f'{RESULT_DATE_TO_USE}_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-tbin_25ms_recomputed_inst_fr_comps_0.0005.h5').resolve())),
                                #   'PHONEW.evt': (lambda a_session_folder: get_file_path_if_file_exists(a_session_folder.output_folder.joinpath(f'{a_session_folder.context.session_name}.PHONEW.evt').resolve())),
                                }

        # target_dir: Path = Path(global_data_root_parent_path)
        target_dir: Path = collected_outputs_directory
        moved_files_dict_files, (filelist_path, filedict_out_path) = copy_session_folder_files_to_target_dir(good_session_concrete_folders, target_dir=target_dir, RESULT_DATE_TO_USE=BATCH_DATE_TO_USE, custom_file_types_dict=custom_file_types_dict, dry_run=False)
    
    """
    from pyphoplacecellanalysis.General.Batch.runBatch import ConcreteSessionFolder, BackupMethods
    # from pyphoplacecellanalysis.General.Batch.runBatch import get_file_path_if_file_exists
    from pyphocorehelpers.Filesystem.path_helpers import save_filelist_to_text_file
    from pyphocorehelpers.Filesystem.path_helpers import copy_movedict, save_copydict_to_text_file

    def _subfn_across_session_file_output_basename_fn(session_context: Optional[IdentifyingContext], session_descr: Optional[str], basename: str, *args, separator_char: str = "_"):
        """ Captures `BATCH_DATE_TO_USE` """
        # a_session_folder.context
        if session_context is not None:
            session_descr = session_context.session_name # '2006-6-07_16-40-19'
        _filename_list = [RESULT_DATE_TO_USE, session_descr, basename]
        if len(args) > 0:
            _filename_list.extend([str(a_part) for a_part in args if a_part is not None])
        return separator_char.join(_filename_list)


    copy_file_type_dict = ConcreteSessionFolder.build_backup_copydict(good_session_concrete_folders, target_dir=target_dir, backup_mode=BackupMethods.CommonTargetDirectory, 
                                                            rename_backup_basename_fn=_subfn_across_session_file_output_basename_fn, custom_file_types_dict=custom_file_types_dict, only_include_file_types=None) # , rename_backup_suffix=BATCH_DATE_TO_USE
    # copy_file_type_dict

    ## OUTPUT: copy_file_type_dict

    ## output: moved_files_dict_files
    ## Save copied file copydict csv:
    custom_file_type_name: str = list(custom_file_types_dict.keys())[0]

    ## INPUTS: target_dir, BATCH_DATE_TO_USE
    moved_files_copydict_output_filename=f'{RESULT_DATE_TO_USE}_all_sessions_copydict_{custom_file_type_name}.csv'
    moved_files_copydict_file_path = Path(target_dir).joinpath(moved_files_copydict_output_filename).resolve() # Use Default
    print(f'moved_files_copydict_file_path: {moved_files_copydict_file_path}')

    ## Can read with:
    """

    read_moved_files_dict_files = read_copydict_from_text_file(moved_files_copydict_file_path, debug_print=False)
    read_moved_files_dict_files
    # read_moved_files_dict_files
    restore_moved_files_dict_files = invert_filedict(read_moved_files_dict_files)
    restore_moved_files_dict_files
    """
    ## Save copied file list:
    ## INPUTS: target_dir, BATCH_DATE_TO_USE
    custom_filelist_output_filename=f'{RESULT_DATE_TO_USE}_all_sessions_{custom_file_type_name}_filelist.txt'
    custom_filelist_output_file_path = Path(target_dir).joinpath(custom_filelist_output_filename).resolve() # Use Default
    print(f'custom_filelist_output_file_path: {custom_filelist_output_file_path}')

    if not dry_run:
        print(f'PERFORMING THE MOVE....')
        # perform the move:
        moved_files_dict_files = copy_movedict(copy_file_type_dict)

        _out_string, filedict_out_path = save_copydict_to_text_file(moved_files_dict_files, filelist_path=moved_files_copydict_file_path, debug_print=debug_print)
        _out_string, filelist_path = save_filelist_to_text_file(list(moved_files_dict_files.values()), filelist_path=custom_filelist_output_file_path, debug_print=debug_print) # r"W:\Data\all_sessions_h5_filelist_2024-03-28_Apogee.txt"
    

    else:
        print(f'not performing the move because dry_run==True')
        moved_files_dict_files = None
        filedict_out_path = moved_files_copydict_file_path
        filelist_path = custom_filelist_output_file_path


    ## OUTPUTS: moved_files_dict_files
    return moved_files_dict_files, (filelist_path, filedict_out_path)


@function_attributes(short_name=None, tags=['batch', 'collect', 'figures'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-07-02 15:05', related_items=[])
def copy_batch_output_figures_to_common_figures_dir(generate_figures_script_paths: List[Path], common_destination: Path = Path(r"K:/scratch/collected_figures").resolve(),
                                                     previous_gen_scripts_path: Path = Path('C:\\Users\\pho\\repos\\Spike3DWorkEnv\\Spike3D\\output\\gen_scripts'),
                                                     curr_gen_scripts_path: Optional[Path] = Path(r'K:/scratch/gen_scripts'),
                                                     batch_export_folder_date:str='2025-07-02', append_session_name_as_suffix: bool = True, append_session_name_as_prefix: bool = False, is_dryrun: bool=False) -> List[Path]:
    """ copies each session's gen_output figures to a common figures folder

    Should be used after running the figures phase of batch output to collect the figures from greatlakes.

    By default the batch-exported figures are just stored in the gen_script's in individual session folders like:
         'gen_scripts/{session_folder}/EXTERNAL/Screenshots/ProgrammaticDisplayFunctionTesting/{batch_export_day_date}/{session_context_path_parts}'
             e.g. 'gen_scripts/run_kdiba_gor01_one_2006-6-08_14-26-15/EXTERNAL/Screenshots/ProgrammaticDisplayFunctionTesting/2025-07-02/kdiba/gor01/one/2006-6-08_14-26-15'

    Usage:

        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import copy_batch_output_figures_to_common_figures_dir

        ## Move figures
        generate_figures_script_paths = [Path(v) for v in ['C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/gen_scripts/run_kdiba_gor01_one_2006-6-07_11-26-53/figures_kdiba_gor01_one_2006-6-07_11-26-53.py',
            'C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/gen_scripts/run_kdiba_gor01_one_2006-6-08_14-26-15/figures_kdiba_gor01_one_2006-6-08_14-26-15.py',
            ...
            'C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/gen_scripts/run_kdiba_pin01_one_fet11-01_12-58-54/figures_kdiba_pin01_one_fet11-01_12-58-54.py'],
        ]

        _copied_outputs = copy_batch_output_figures_to_common_figures_dir(generate_figures_script_paths=generate_figures_script_paths)
        _copied_outputs
    """

    def find_deepest_directory_iterative(path: Path) -> Path:
        """
        Iteratively find the deepest directory (first directory with no subdirectories).
        # Usage:
            deepest_dir = find_deepest_directory_iterative(gen_scripts_fig_path)
            deepest_dir
        ## Output:
        [
            WindowsPath('K:/scratch/gen_scripts/run_kdiba_gor01_one_2006-6-08_14-26-15/EXTERNAL/Screenshots/ProgrammaticDisplayFunctionTesting/2025-07-02/kdiba/gor01/one/2006-6-08_14-26-15'),
            WindowsPath('K:/scratch/gen_scripts/run_kdiba_gor01_one_2006-6-09_1-22-43/EXTERNAL/Screenshots/ProgrammaticDisplayFunctionTesting/2025-07-02/kdiba/gor01/one/2006-6-09_1-22-43'),
            ...
            WindowsPath('K:/scratch/gen_scripts/run_kdiba_pin01_one_fet11-01_12-58-54/EXTERNAL/Screenshots/ProgrammaticDisplayFunctionTesting/2025-07-02/kdiba/pin01/one/fet11-01_12-58-54'),
        ]

        """
        current_path = Path(path)

        while True:
            # Get all subdirectories
            subdirs = [p for p in current_path.iterdir() if p.is_dir()]

            # If no subdirectories, we've found the deepest directory
            if not subdirs:
                return current_path

            # Move to the first subdirectory (or you could choose based on other criteria)
            current_path = subdirs[0]  # or sorted(subdirs)[0] for alphabetical order

    # ==================================================================================================================================================================================================================================================================================== #
    # BEGIN FUNCTION BODY                                                                                                                                                                                                                                                                  #
    # ==================================================================================================================================================================================================================================================================================== #
    if curr_gen_scripts_path is None:
        curr_gen_scripts_path = previous_gen_scripts_path ## assumed to be the same
        gen_scripts_sess_paths = [curr_gen_scripts_path.joinpath(Path(k).parent.relative_to(previous_gen_scripts_path)).resolve() for k in generate_figures_script_paths]
    else:
        Assert.path_exists(curr_gen_scripts_path)


        gen_scripts_sess_paths = [curr_gen_scripts_path.joinpath(Path(k).parent.relative_to(previous_gen_scripts_path)).resolve() for k in generate_figures_script_paths]
    gen_scripts_sess_paths = [v for v in gen_scripts_sess_paths if v.exists()]
    gen_scripts_sess_path_dict = {v.name.removeprefix('run_'):v for v in gen_scripts_sess_paths}
    gen_scripts_sess_paths
    gen_scripts_sess_path_dict

    ### gen_scripts_sess_path_dict
    # {'kdiba_gor01_one_2006-6-07_11-26-53': WindowsPath('K:/scratch/gen_scripts/run_kdiba_gor01_one_2006-6-07_11-26-53'),
    #  'kdiba_gor01_one_2006-6-08_14-26-15': WindowsPath('K:/scratch/gen_scripts/run_kdiba_gor01_one_2006-6-08_14-26-15'),
    #   ...
    #  'kdiba_pin01_one_fet11-01_12-58-54': WindowsPath('K:/scratch/gen_scripts/run_kdiba_pin01_one_fet11-01_12-58-54')}

    ## OUTPUTS: gen_scripts_sess_paths, gen_scripts_sess_path_dict

    # generate_figures_script_paths
    gen_scripts_fig_search_paths = [k.joinpath(f'EXTERNAL/Screenshots/ProgrammaticDisplayFunctionTesting/{batch_export_folder_date}').resolve() for k in gen_scripts_sess_paths]
    gen_scripts_fig_paths = [v for v in gen_scripts_fig_search_paths if v.exists()]
    if len(gen_scripts_fig_paths) == 0:
        raise ValueError(f'none of the figure search paths were found to exist!\n\tgen_scripts_fig_paths: {gen_scripts_fig_search_paths}\n\n was the specfied batch_export_folder_date: {batch_export_folder_date} corresponding to a date that figures were batch produced?')
    gen_scripts_fig_path_dict = dict(zip(gen_scripts_sess_path_dict.keys(), gen_scripts_fig_paths))
    ## OUTPUTS: gen_scripts_fig_path_dict, gen_scripts_fig_paths

    # INPUTS: gen_scripts_fig_paths
    gen_scripts_fig_flat_child_paths = [find_deepest_directory_iterative(gen_scripts_fig_path) for gen_scripts_fig_path in gen_scripts_fig_paths]
    gen_scripts_fig_flat_child_path_dict = dict(zip(gen_scripts_sess_path_dict.keys(), gen_scripts_fig_flat_child_paths))

    common_destination.mkdir(exist_ok=True)

    _active_format_fn = lambda a_sess_name, f_str: f_str ## no-op
    if append_session_name_as_prefix:
        _append_as_prefix_fn = lambda a_sess_name, f_str: f'{a_sess_name}_{f_str}'
        # _active_format_fn = _active_format_fn
        _active_format_fn = _append_as_prefix_fn

    if append_session_name_as_suffix:
        _append_as_suffix_fn = lambda a_sess_name, f_str: f'{f_str}_{a_sess_name}'
        # _active_format_fn = _active_format_fn
        _active_format_fn = _append_as_suffix_fn


    ## perform the copy
    if not is_dryrun:
        # _copied_outputs = [shutil.copy2(f, common_destination.joinpath(f.with_stem(f"{k}_{f.stem}").name)) for k, path in gen_scripts_fig_flat_child_path_dict.items() for f in path.iterdir() if f.is_file()] ## append the session name (k) to each file as a prefix
        _copied_outputs = [shutil.copy2(f, common_destination.joinpath(f.with_stem(_active_format_fn(k, f.stem)).name)) for k, path in gen_scripts_fig_flat_child_path_dict.items() for f in path.iterdir() if f.is_file()] ## append the session name (k) to each file as a prefix

    else:
        print(f'is_dryrun == True, so files will not actually be copied.')
        _copied_outputs = [f"'{f.as_posix()}' -> '{common_destination.joinpath(f.with_stem(_active_format_fn(k, f.stem)).name).as_posix()}'" for k, path in gen_scripts_fig_flat_child_path_dict.items() for f in path.iterdir() if f.is_file()] ## append the session name (k) to each file as a prefix
        print('\n'.join(_copied_outputs))
    # for k, path in gen_scripts_fig_flat_child_path_dict.items():
    #     print(f'k: {k}, path: {path}')
    #     for f in path.iterdir():
    #         if f.is_file():
    #             new_dest_f = common_destination.joinpath(f.with_stem(f"{k}_{f.stem}").name)
    #             print(f'new_dest_f: {new_dest_f}')
    #             shutil.copy2(f, new_dest_f) 

    return _copied_outputs




@function_attributes(short_name=None, tags=['inst_fr', 'across_session'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-09-12 09:48', related_items=[])
def copy_session_inst_fr_data_to_across_session_pkl(RESULT_DATE_TO_USE, collected_outputs_path, instantaneous_time_bin_size_seconds_list: List[float], global_data_root_parent_path: Optional[Path] = None, debug_print=False, dry_run: bool = False, full_custom_suffix: Optional[str] = None, nested_result_date_staging: bool = True):
    """ Called on the batch processing computer (GreatLakes for example) in `ProcessBatchOutputs_*.ipynb` to collect batch-processing results from individual session folders and save `/collected_outputs/across_session_result_long_short_recomputed_inst_firing_rate_{BATCH_DATE_TO_USE}.pkl`
    
    File Outputs: `/collected_outputs/across_session_result_long_short_recomputed_inst_firing_rate_{BATCH_DATE_TO_USE}.pkl`

    Prefers suffixed session files when `full_custom_suffix` is provided:
        `{RESULT_DATE_TO_USE}{full_custom_suffix}_recomputed_inst_fr_comps_{time_bin_size}.pkl`
    Falls back to legacy unsuffixed names when the suffixed path is missing.

    nested_result_date_staging (bool): controls per-session copy staging under ``collected_outputs_path``.
        True (default / legacy notebook): ``{collected_outputs_path}/{RESULT_DATE_TO_USE}/recomputed_inst_fr_comps/``
            — use when ``collected_outputs_path`` is the collected_outputs root.
        False: ``{collected_outputs_path}/recomputed_inst_fr_comps/``
            — use when ``collected_outputs_path`` is already a batch-dated folder (e.g. ``.../2026-11-02_GL``).
    Merged across-session pickles are always written directly under ``collected_outputs_path``.
    
    """
    from pyphoplacecellanalysis.General.Batch.runBatch import get_file_path_if_file_exists
    from neuropy.core.user_annotations import UserAnnotationsManager
    from pyphoplacecellanalysis.General.Batch.runBatch import ConcreteSessionFolder
    from pyphoplacecellanalysis.General.Pipeline.Stages.Loading import loadData
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.LongShortTrackComputations import InstantaneousSpikeRateGroupsComputation

    def _resolve_recomputed_inst_fr_comps_pkl(a_session_folder, date_str: str, time_bin_size: float, custom_suffix: Optional[str] = None):
        """ Try suffixed filename first (when provided), then legacy unsuffixed name. """
        output_folder = a_session_folder.output_folder
        if custom_suffix is not None and len(str(custom_suffix).strip()) > 0:
            suffixed_name: str = InstantaneousSpikeRateGroupsComputation.build_recomputed_inst_fr_comps_filename(full_custom_suffix=custom_suffix, instantaneous_time_bin_size_seconds=time_bin_size, extension='.pkl', date_str=date_str)
            found = get_file_path_if_file_exists(output_folder.joinpath(suffixed_name).resolve())
            if found is not None:
                return found
        legacy_name: str = f'{date_str}_recomputed_inst_fr_comps_{time_bin_size}.pkl'
        return get_file_path_if_file_exists(output_folder.joinpath(legacy_name).resolve())

    def _subfn_combine_across_session_inst_firing_rate_pkl(good_session_concrete_folders, collected_outputs_path, BATCH_DATE_TO_USE, custom_file_types_dict=None, dry_run: bool = False):
        """ 
        Creates `across_session_result_long_short_recomputed_inst_firing_rate_{BATCH_DATE_TO_USE}_{time_bin_size_str}.pkl`
        """
        if custom_file_types_dict is None:
            custom_file_types_dict = {f'recomputed_inst_fr_comps_{time_bin_size}': (lambda a_session_folder, _tbin=time_bin_size: _resolve_recomputed_inst_fr_comps_pkl(a_session_folder, BATCH_DATE_TO_USE, _tbin, full_custom_suffix)) for time_bin_size in instantaneous_time_bin_size_seconds_list}
            
        ## build the `across_sessions_recomputed_instantaneous_fr_dict` by loading the individual results from the session folders
        across_sessions_recomputed_instantaneous_fr_dict_dict = {}

        for k, a_get_file_fn in custom_file_types_dict.items():
            ## for a single time_bin_size
            *variable_name_parts, time_bin_size_str = k.split('_')
            time_bin_size = float(time_bin_size_str)
            print(f'\ttime_bin_size: {time_bin_size}')
            across_sessions_recomputed_instantaneous_fr_dict = {}
            for a_session_folder in good_session_concrete_folders:    
                curr_pkl = a_get_file_fn(a_session_folder) ## Build the full path
                # curr_pkl = custom_file_types_dict['recomputed_inst_fr_comps'](a_session_folder)
                if curr_pkl is not None and (curr_pkl.exists()):
                    assert curr_pkl.exists()
                    print(a_session_folder)
                    print(curr_pkl)
                    if dry_run:
                        across_sessions_recomputed_instantaneous_fr_dict[a_session_folder.context] = None
                        continue
                    try:
                        across_sessions_recomputed_instantaneous_fr_dict[a_session_folder.context] = loadData(curr_pkl) # InstantaneousSpikeRateGroupsComputation
                    except BaseException as err:
                        print(f'encountered err: {err} when trying to unpickle. Skipping.')
            ## END for a_session_folder in good_session_concrete_folders...
            # OUTPUT:  across_sessions_recomputed_instantaneous_fr_dict
            num_sessions = len(across_sessions_recomputed_instantaneous_fr_dict)
            print(f'num_sessions: {num_sessions}')
            ## Outputs: across_sessions_instantaneous_fr_dict, across_sessions_recomputed_instantaneous_fr_dict
            # When done, `result_handler.across_sessions_instantaneous_fr_dict` is now equivalent to what it would have been before. It can be saved using the normal `.save_across_sessions_data(...)`

            ## Save the instantaneous firing rate results dict: (# Dict[IdentifyingContext] = InstantaneousSpikeRateGroupsComputation)
            across_session_result_long_short_recomputed_inst_firing_rate_filename: str = f'across_session_result_long_short_recomputed_inst_firing_rate_{BATCH_DATE_TO_USE}_{time_bin_size_str}.pkl'
            if dry_run:
                print(f'DRY-RUN: would save across_sessions inst-FR pickle to {collected_outputs_path.resolve().joinpath(across_session_result_long_short_recomputed_inst_firing_rate_filename)} ({num_sessions} session(s))')
            else:
                AcrossSessionsResults.save_across_sessions_data(across_sessions_instantaneous_fr_dict=across_sessions_recomputed_instantaneous_fr_dict, global_data_root_parent_path=collected_outputs_path.resolve(),
                                                                inst_fr_output_filename=across_session_result_long_short_recomputed_inst_firing_rate_filename)

            ## Add to the dict dict
            across_sessions_recomputed_instantaneous_fr_dict_dict[time_bin_size] = across_sessions_recomputed_instantaneous_fr_dict


        return across_sessions_recomputed_instantaneous_fr_dict_dict

    # BEGIN FUNCTION BODY ________________________________________________________________________________________________ #
    ## INPUTS: RESULT_DATE_TO_USE, collected_outputs_path
    # instantaneous_time_bin_size_seconds_list:List[float]=[0.0005, 0.0009, 0.0015, 0.0025, 0.025]
    custom_file_types_dict = {f'recomputed_inst_fr_comps_{time_bin_size}': (lambda a_session_folder, _tbin=time_bin_size: _resolve_recomputed_inst_fr_comps_pkl(a_session_folder, RESULT_DATE_TO_USE, _tbin, full_custom_suffix)) for time_bin_size in instantaneous_time_bin_size_seconds_list}
    print(f'custom_file_types_dict: {custom_file_types_dict}')
    
    if global_data_root_parent_path is not None:
        global_data_root_parent_path = Path(global_data_root_parent_path) # .resolve()
        if not global_data_root_parent_path.exists():
            raise FileNotFoundError(f'user-provided `global_data_root_parent_path` does not exist: {global_data_root_parent_path}')
    else:
        known_global_data_root_parent_paths = [Path(r'/nfs/turbo/umms-kdiba/Data'), Path(r'W:\Data'), Path(r'/home/halechr/cloud/turbo/Data'), Path(r'/media/halechr/MAX/Data'), Path(r'/Volumes/MoverNew/data')] # , Path(r'/home/halechr/FastData'), Path(r'/home/halechr/turbo/Data'), Path(r'W:\Data'), Path(r'/home/halechr/cloud/turbo/Data')
        global_data_root_parent_path = find_first_extant_path(known_global_data_root_parent_paths)
        assert global_data_root_parent_path.exists(), f"auto-discovered global_data_root_parent_path: {global_data_root_parent_path} does not exist! Is the right computer's config commented out above?"
    # Hardcoded included_session_contexts:
    included_session_contexts = UserAnnotationsManager.get_hardcoded_good_sessions()
    good_session_concrete_folders = ConcreteSessionFolder.build_concrete_session_folders(global_data_root_parent_path, included_session_contexts)

    # Output Paths:
    target_dir: Path = collected_outputs_path
    custom_file_type_name: str = 'recomputed_inst_fr_comps'
    if nested_result_date_staging:
        staging_output_path_suffix: str = f'{RESULT_DATE_TO_USE}/{custom_file_type_name}'
    else:
        staging_output_path_suffix = custom_file_type_name
    if dry_run:
        out_parent_path = target_dir.joinpath(staging_output_path_suffix).resolve()
        print(f'DRY-RUN: out_parent_path (not created): {out_parent_path}')
    else:
        out_parent_path = AcrossSessionTables.make_all_combined_output_directory(override_output_parent_path=target_dir, output_path_suffix=staging_output_path_suffix)

    moved_files_dict_files, (filelist_path, filedict_out_path) = copy_session_folder_files_to_target_dir(good_session_concrete_folders, target_dir=out_parent_path, RESULT_DATE_TO_USE=RESULT_DATE_TO_USE, custom_file_types_dict=custom_file_types_dict, dry_run=dry_run, debug_print=debug_print)

    across_sessions_recomputed_instantaneous_fr_dict = _subfn_combine_across_session_inst_firing_rate_pkl(good_session_concrete_folders=good_session_concrete_folders, collected_outputs_path=collected_outputs_path, BATCH_DATE_TO_USE=RESULT_DATE_TO_USE, custom_file_types_dict=custom_file_types_dict, dry_run=dry_run)

    return across_sessions_recomputed_instantaneous_fr_dict, moved_files_dict_files, (filelist_path, filedict_out_path)



class AcrossSessionTables:

    aliases_columns_dict = {'global_uid':'neuron_uid', 'neuron_id':'aclu'}
    float_columns = ['long_pf_peak_x', 'short_pf_peak_x', 'long_LR_pf2D_peak_x', 'long_LR_pf2D_peak_y',
                            'long_RL_pf2D_peak_x', 'long_RL_pf2D_peak_y', 'short_LR_pf2D_peak_x', 'short_LR_pf2D_peak_y',
                            'short_RL_pf2D_peak_x', 'short_RL_pf2D_peak_y', 'long_LR_pf1D_peak', 'long_RL_pf1D_peak',
                            'short_LR_pf1D_peak', 'short_RL_pf1D_peak', 'peak_diff_RL_pf1D_peak', 'peak_diff_LR_pf1D_peak']


    @function_attributes(short_name=None, tags=[''], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2023-08-25 14:28', related_items=[])
    def build_custom_table(included_session_contexts, included_h5_paths, df_table_keys, drop_columns_list:Optional[List]=None, should_restore_native_column_types:bool=True):
        """
        like:

        df_table_keys: like [f"{session_group_key}/global_computations/jonathan_fr_analysis/neuron_replay_stats_df/table" for session_group_key in session_group_keys]
        drop_columns_list: list of columns to drop after loading is complete. e.g. ['neuron_IDX', 'has_short_pf', 'has_na', 'has_long_pf', 'index']


        """
        session_short_names: List[str] = [a_ctxt.get_description(separator='_') for a_ctxt in included_session_contexts] # 'kdiba.gor01.one.2006-6-08_14-26-15'
        # session_group_keys: List[str] = [("/" + a_ctxt.get_description(separator="/", include_property_names=False)) for a_ctxt in included_session_contexts] # 'kdiba/gor01/one/2006-6-08_14-26-15'
        ## currently only handles one type of session run 

        a_loader = H5FileAggregator.init_from_file_lists(file_list=included_h5_paths, short_name_list=session_short_names)
        _out_table = a_loader.load_and_consolidate(table_key_list=df_table_keys, fail_on_exception=False)
        if _out_table is not None:
            if should_restore_native_column_types:
                _out_table = HDF_Converter.general_post_load_restore_table_as_needed(_out_table)

            if drop_columns_list is not None:
                # Drop columns: 'neuron_IDX', 'has_short_pf' and 3 other columns
                _out_table = _out_table.drop(columns=drop_columns_list)

            # try to rename the columns if needed
            _out_table.rename(columns=AcrossSessionTables.aliases_columns_dict, inplace=True)
                        
        return _out_table

    @function_attributes(short_name=None, tags=[''], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2023-08-25 14:28', related_items=[])
    def build_neuron_replay_stats_table(included_session_contexts, included_h5_paths, **kwargs) -> pd.DataFrame:
        """
        Usage:
            neuron_replay_stats_table = AcrossSessionTables.build_neuron_replay_stats_table(included_session_contexts, included_h5_paths)
            neuron_replay_stats_table
        """
        session_group_keys: List[str] = [("/" + a_ctxt.get_description(separator="/", include_property_names=False)) for a_ctxt in included_session_contexts] # 'kdiba/gor01/one/2006-6-08_14-26-15'
        neuron_replay_stats_df_table_keys = [f"{session_group_key}/global_computations/jonathan_fr_analysis/neuron_replay_stats_df/table" for session_group_key in session_group_keys]
        drop_columns_list = ['neuron_IDX', 'has_short_pf', 'has_na', 'has_long_pf', 'index']
        neuron_replay_stats_table: pd.DataFrame = AcrossSessionTables.build_custom_table(included_session_contexts, included_h5_paths, df_table_keys=neuron_replay_stats_df_table_keys, drop_columns_list=drop_columns_list, **kwargs)
        # Manually convert specific columns to float64
        for col in AcrossSessionTables.float_columns:
            if col in neuron_replay_stats_table.columns:
                neuron_replay_stats_table[col] = pd.to_numeric(neuron_replay_stats_table[col], errors='coerce')
                
                
        # Specify columns to convert to float
        columns_to_convert = AcrossSessionTables.float_columns # ['long_replay_mean', 'long_non_replay_mean']
        neuron_replay_stats_table[columns_to_convert] = neuron_replay_stats_table[columns_to_convert].astype(float) # Convert specified columns to float

        return neuron_replay_stats_table


    @function_attributes(short_name=None, tags=[''], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2023-08-25 14:28', related_items=[])
    def build_long_short_fr_indicies_analysis_table(included_session_contexts, included_h5_paths, **kwargs):
        """
        One row for each long/short neuron?

        Usage:
            long_short_fr_indicies_analysis_table = AcrossSessionTables.build_long_short_fr_indicies_analysis_table(included_session_contexts, included_h5_paths)
            long_short_fr_indicies_analysis_table

        """
        session_group_keys: List[str] = [("/" + a_ctxt.get_description(separator="/", include_property_names=False)) for a_ctxt in included_session_contexts] # 'kdiba/gor01/one/2006-6-08_14-26-15'
        long_short_fr_indicies_analysis_table_keys = [f"{session_group_key}/global_computations/long_short_fr_indicies_analysis/table" for session_group_key in session_group_keys]
        drop_columns_list = None # []
        long_short_fr_indicies_analysis_table = AcrossSessionTables.build_custom_table(included_session_contexts, included_h5_paths, df_table_keys=long_short_fr_indicies_analysis_table_keys, drop_columns_list=drop_columns_list, **kwargs)
        # long_short_fr_indicies_analysis_table = HDF_Converter.general_post_load_restore_table_as_needed(long_short_fr_indicies_analysis_table)
        return long_short_fr_indicies_analysis_table

    @function_attributes(short_name=None, tags=[''], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2023-08-25 14:28', related_items=[])
    def build_neuron_identities_table(included_session_contexts, included_h5_paths, should_restore_native_column_types:bool=True):
        """ Extracts the neuron identities table from across the .h5 files.
        One row for each neuron.

        Usage:
            neuron_identities_table = AcrossSessionTables.build_neuron_identities_table(included_session_contexts, included_h5_paths)
            neuron_identities_table
        """
        session_group_keys: List[str] = [("/" + a_ctxt.get_description(separator="/", include_property_names=False)) for a_ctxt in included_session_contexts] # 'kdiba/gor01/one/2006-6-08_14-26-15'
        neuron_identities_table_keys = [f"{session_group_key}/neuron_identities/table" for session_group_key in session_group_keys]
        drop_columns_list = None
        neuron_identities_table = AcrossSessionTables.build_custom_table(included_session_contexts, included_h5_paths, df_table_keys=neuron_identities_table_keys, drop_columns_list=drop_columns_list, should_restore_native_column_types=should_restore_native_column_types)
        if should_restore_native_column_types:
            neuron_identities_table['session_uid'] = neuron_identities_table['session_uid'].astype(object)

        # aliases_columns_dict = {'global_uid':'neuron_uid', 'neuron_id':'aclu'}
        neuron_identities_table.rename(columns=AcrossSessionTables.aliases_columns_dict, inplace=True)
        # neuron_identities_table = HDF_Converter.general_post_load_restore_table_as_needed(neuron_identities_table)
        neuron_identities_table = neuron_identities_table[['neuron_uid', 'session_uid', 'session_datetime',
                                    'format_name', 'animal', 'exper_name', 'session_name',
                                    'aclu', 'neuron_type', 'cluster_index', 'qclu', 'shank_index']]
        return neuron_identities_table

    @classmethod
    def write_table_to_files(cls, df: pd.DataFrame, global_data_root_parent_path:Path, output_basename:str='neuron_identities_table', include_csv:bool=False, include_pkl:bool=True):
        """

        out_path_dict = AcrossSessionTables.write_table_to_files(v, global_data_root_parent_path=global_data_root_parent_path, output_basename='a_table')
        """
        out_parent_path = global_data_root_parent_path.resolve() # = Path(global_data_root_parent_path).joinpath(inst_fr_output_filename).resolve() # Use Default
        out_parent_path.mkdir(parents=True, exist_ok=True)
        # print(f'global_batch_result_inst_fr_file_path: {out_parent_path}')
        # print(f'a_name: {a_name}')
        out_path_dict = {}
        if not isinstance(output_basename, Path):
            output_basename = Path(output_basename)
        if include_csv:
            csv_out_path = out_parent_path.joinpath(output_basename.with_suffix(suffix='.csv'))
            print(f'writing {csv_out_path}')
            df.to_csv(csv_out_path)
            out_path_dict['.csv'] = csv_out_path

        if include_pkl:
            pkl_out_path = out_parent_path.joinpath(output_basename.with_suffix(suffix='.pkl'))
            print(f'writing {pkl_out_path}')
            saveData(pkl_out_path, db=df, safe_save=False)
            out_path_dict['.pkl'] = pkl_out_path

        return out_path_dict


    @classmethod
    def load_table_from_file(cls, global_data_root_parent_path:Path, output_filename:str='neuron_identities_table', skip_on_error=False) -> pd.DataFrame:
        """ Reciprocal of  write_table_to_files

        v = AcrossSessionTables.load_table_from_file(global_data_root_parent_path=global_data_root_parent_path, output_filename='a_table.pkl')

        Usage:

            joined_neruon_fri_df = AcrossSessionTables.load_table_from_file(global_data_root_parent_path=global_data_root_parent_path, output_filename=f'{BATCH_DATE_TO_USE}_{output_file_prefix}_joined_neruon_fri_df')
            joined_neruon_fri_df

        """
        out_parent_path = global_data_root_parent_path.resolve() # = Path(global_data_root_parent_path).joinpath(inst_fr_output_filename).resolve() # Use Default
        assert out_parent_path.exists(), f"out_parent_path: '{out_parent_path}' must exist to load the tables!"
        # print(f'a_name: {a_name}')
        if not isinstance(output_filename, Path):
            output_filename = Path(output_filename)#.with_suffix(suffix='.pkl')
        pkl_out_path = out_parent_path.joinpath(output_filename)
        assert pkl_out_path.exists(), f"pkl_out_path: '{pkl_out_path}' does not exist!"
        print(f'reading {pkl_out_path}')
        v = loadData(pkl_out_path)
        # try to rename the columns if needed
        v.rename(columns=cls.aliases_columns_dict, inplace=True)
        return v


    @classmethod
    def make_all_combined_output_directory(cls, override_output_parent_path:Optional[Path]=None, output_path_suffix:Optional[str]=None) -> Path:
        # Build the output paths:
        out_parent_path: Path = override_output_parent_path or Path('output/across_session_results')
        out_parent_path = out_parent_path.resolve()

        if output_path_suffix is not None:
            out_parent_path = out_parent_path.joinpath(output_path_suffix).resolve()

        out_parent_path.mkdir(parents=True, exist_ok=True)
        return out_parent_path



    @classmethod
    def build_and_save_all_combined_tables(cls, included_session_contexts, included_h5_paths, should_restore_native_column_types:bool=True, override_output_parent_path:Optional[Path]=None, output_path_suffix:Optional[str]=None, include_csv:bool=True, include_pkl:bool=True):
        """Save converted back to .h5 file, .csv file, and several others

        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionTables

            AcrossSessionTables.build_and_save_all_combined_tables(included_session_contexts, included_h5_paths)
            included_h5_paths = [a_dir.joinpath('output','pipeline_results.h5').resolve() for a_dir in included_session_batch_progress_df['basedirs']]


            (neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table), output_path_dicts = AcrossSessionTables.build_and_save_all_combined_tables(included_session_contexts, included_h5_paths, override_output_parent_path=override_output_parent_path, output_path_suffix=f'_{BATCH_DATE_TO_USE}')


        """

        # Get the combined tables:
        neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table = AcrossSessionTables.build_all_known_tables(included_session_contexts, included_h5_paths, should_restore_native_column_types=should_restore_native_column_types)

        ## Potentially:
        # neuron_replay_stats_table = HDF_Converter.prepare_neuron_indexed_dataframe_for_hdf(neuron_replay_stats_table, active_context=curr_active_pipeline.get_session_context(), aclu_column_name=None)

        # Build the output paths:
        out_parent_path = cls.make_all_combined_output_directory(override_output_parent_path=override_output_parent_path, output_path_suffix=output_path_suffix)

        across_session_outputs = {'neuron_identities_table': neuron_identities_table,
        'long_short_fr_indicies_analysis_table': long_short_fr_indicies_analysis_table,
        'neuron_replay_stats_table': neuron_replay_stats_table}

        output_path_dicts = {}

        for table_name, v in across_session_outputs.items():
            table_name = Path(table_name)
            a_name = table_name.name
            print(f'table: "{a_name}"')
            output_path_dicts[a_name] = cls.write_table_to_files(v, global_data_root_parent_path=out_parent_path, output_basename=table_name, include_csv=include_csv, include_pkl=include_pkl)
            # v.to_hdf(k, key=f'/{a_name}', format='table', data_columns=True)    # TypeError: objects of type ``StringArray`` are not supported in this context, sorry; supported objects are: NumPy array, record or scalar; homogeneous list or tuple, integer, float, complex or bytes

        return (neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table), output_path_dicts


    @classmethod
    def load_all_combined_tables(cls, override_output_parent_path:Optional[Path]=None, output_path_suffix:Optional[str]=None):
        """ 

        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionTables

            neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table = AcrossSessionTables.load_all_combined_tables(override_output_parent_path=global_data_root_parent_path, output_path_suffix=f'_{BATCH_DATE_TO_USE}')


        """
        # Build the output paths:
        out_parent_path: Path = override_output_parent_path or Path('output/across_session_results')
        out_parent_path = out_parent_path.resolve()

        if output_path_suffix is not None:
            out_parent_path = out_parent_path.joinpath(output_path_suffix).resolve()

        # out_parent_path.mkdir(parents=True, exist_ok=True)
        assert out_parent_path.exists(), f"out_parent_path: '{out_parent_path}' must exist to load the tables!"

        across_session_outputs = {'neuron_identities_table': None,
        'long_short_fr_indicies_analysis_table': None,
        'neuron_replay_stats_table': None}

        _loaded_tables = []

        for k, v in across_session_outputs.items():
            k = Path(k)
            a_name = k.name
            print(f'a_name: {a_name}')
            # csv_out_path = out_parent_path.joinpath(k.with_suffix(suffix='.csv'))
            # print(f'loading {csv_out_path}.')
            # v.to_csv(csv_out_path)
            pkl_out_path = out_parent_path.joinpath(k.with_suffix(suffix='.pkl'))
            print(f'loading {pkl_out_path}.')
            v = loadData(pkl_out_path)
            # try to rename the columns if needed
            v.rename(columns=cls.aliases_columns_dict, inplace=True)
            _loaded_tables.append(v)

        ## Load the exported sessions experience_ranks CSV and use it to add the ['session_experience_rank', 'session_experience_orientation_rank'] columns to the tables:
        try:
            sessions_df, (experience_rank_map_dict, experience_orientation_rank_map_dict), _callback_add_df_columns = load_and_apply_session_experience_rank_csv("./data/sessions_experiment_datetime_df.csv", session_uid_str_sep='|')
            _loaded_tables = [_callback_add_df_columns(v, session_id_column_name='session_uid') for v in _loaded_tables]

        except BaseException as e:
            print(f'failed to load and apply the sessions rank CSV to tables. Error: {e}')
            raise e
        
        return _loaded_tables





    @function_attributes(short_name=None, tags=['HDF5'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-06-09 16:37', related_items=[])
    @classmethod
    def build_all_known_tables(cls, included_session_contexts, included_h5_paths, should_restore_native_column_types:bool=True):
        """ Extracts the neuron identities table from across the **.h5** files.
        One row for each neuron.

        Usage:

            neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table = AcrossSessionTables.build_all_known_tables(included_session_contexts, included_h5_paths, should_restore_native_column_types=Falsee)

        """
        neuron_identities_table = AcrossSessionTables.build_neuron_identities_table(included_session_contexts, included_h5_paths, should_restore_native_column_types=should_restore_native_column_types)
        long_short_fr_indicies_analysis_table = AcrossSessionTables.build_long_short_fr_indicies_analysis_table(included_session_contexts, included_h5_paths, should_restore_native_column_types=should_restore_native_column_types)
        neuron_replay_stats_table = AcrossSessionTables.build_neuron_replay_stats_table(included_session_contexts, included_h5_paths, should_restore_native_column_types=should_restore_native_column_types)

        ## Load the exported sessions experience_ranks CSV and use it to add the ['session_experience_rank', 'session_experience_orientation_rank'] columns to the tables:
        try:
            sessions_df, (experience_rank_map_dict, experience_orientation_rank_map_dict), _callback_add_df_columns = load_and_apply_session_experience_rank_csv("./data/sessions_experiment_datetime_df.csv", session_uid_str_sep='|')
            neuron_identities_table = _callback_add_df_columns(neuron_identities_table, session_id_column_name='session_uid')
            neuron_replay_stats_table = _callback_add_df_columns(neuron_replay_stats_table, session_id_column_name='session_uid')
            long_short_fr_indicies_analysis_table = _callback_add_df_columns(long_short_fr_indicies_analysis_table, session_id_column_name='session_uid')

        except Exception as e:
            print(f'failed to load and apply the sessions rank CSV to tables. Error: {e}')
            raise e
        
        return neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table









# ==================================================================================================================== #
# 2024-01-27 - Across Session CSV Import and Processing                                                                #
# ==================================================================================================================== #
""" 
from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import find_csv_files, find_HDF5_files, find_most_recent_files, read_and_process_csv_file

from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import find_csv_files, find_HDF5_files, find_most_recent_files, read_and_process_csv_file

"""
from typing import Dict, List, Tuple, Optional
import neuropy.utils.type_aliases as types
from attrs import define
from pyphocorehelpers.Filesystem.path_helpers import try_parse_chain, try_iterative_parse_chain # used in `parse_filename`


def build_session_t_delta(t_delta_csv_path: Path):
    """
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import build_session_t_delta
    t_delta_csv_path = collected_outputs_directory.joinpath('../2024-01-18_GL_t_split_df.csv').resolve() # GL
    # t_delta_csv_path = collected_outputs_directory.joinpath('2024-06-11_GL_t_split_df.csv').resolve()

    t_delta_df, t_delta_dict = build_session_t_delta(t_delta_csv_path=t_delta_csv_path)

    """
    assert t_delta_csv_path.exists(), f"t_split_df CSV at '{t_delta_csv_path}' does not exist!"
    ## The CSV containing the session delta time:
    t_delta_df = pd.read_csv(t_delta_csv_path, index_col=0, low_memory=False) # Assuming that your CSV file has an index column
    # adds `delta_aligned_t_start`, `delta_aligned_t_end` columns
    t_delta_df['delta_aligned_t_start'] = t_delta_df['t_start'] - t_delta_df['t_delta']
    t_delta_df['delta_aligned_t_end'] = t_delta_df['t_end'] - t_delta_df['t_delta']
    
    # computes `earliest_delta_aligned_t_start`, latest_delta_aligned_t_end
    earliest_delta_aligned_t_start: float = np.nanmin(t_delta_df['delta_aligned_t_start'])
    latest_delta_aligned_t_end: float = np.nanmax(t_delta_df['delta_aligned_t_end'])
    print(f'earliest_delta_aligned_t_start: {earliest_delta_aligned_t_start}, latest_delta_aligned_t_end: {latest_delta_aligned_t_end}')
    t_delta_dict = t_delta_df.to_dict(orient='index')
    return t_delta_df, t_delta_dict, (earliest_delta_aligned_t_start, latest_delta_aligned_t_end)

@function_attributes(short_name=None, tags=['experience_rank', 'session_order', 'csv'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-09-10 02:49', related_items=['find_build_and_save_sessions_experiment_datetime_df_csv'])
def load_and_apply_session_experience_rank_csv(csv_path="./data/sessions_experiment_datetime_df.csv", session_uid_str_sep: str = '|', novel_experience_rank_requirement: int= 2):
    """Load the exported sessions experience_ranks CSV and use it to add the ['session_experience_rank', 'session_experience_orientation_rank', 'is_novel_exposure'] columns to the tables:
    
    Usage:
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import load_and_apply_session_experience_rank_csv

        all_session_experiment_experience_csv_path = Path("./data/sessions_experiment_datetime_df.csv").resolve()
        Assert.path_exists(all_session_experiment_experience_csv_path)
        sessions_df, (experience_rank_map_dict, experience_orientation_rank_map_dict), _callback_add_df_columns = load_and_apply_session_experience_rank_csv(all_session_experiment_experience_csv_path, session_uid_str_sep='_')
        all_sessions_all_scores_ripple_df = _callback_add_df_columns(all_sessions_all_scores_ripple_df, session_id_column_name='session_name')

    """
    if isinstance(csv_path, str):
        csv_path = Path(csv_path).resolve()
        
    assert csv_path.exists(), f"csv_path: '{csv_path}' does not exist!"
    sessions_df: pd.DataFrame = pd.read_csv(csv_path, low_memory=False) # KDibaOldDataSessionFormatRegisteredClass.find_all_existing_sessions(global_data_root_parent_path=global_data_root_parent_path).sort_values(['session_datetime'])
            
    session_uid_strs = sessions_df['session_uid'].values
            
    if session_uid_str_sep != '|':
        ## replace the default separator character '|' with the user provided one
        session_uid_strs = [k.replace('|', session_uid_str_sep) for k in session_uid_strs]
        
    experience_rank_map_dict = dict(zip(session_uid_strs, sessions_df['experience_rank'].values))
    experience_orientation_rank_map_dict = dict(zip(session_uid_strs, sessions_df['experience_orientation_rank'].values))

    def _callback_add_df_columns(df, session_id_column_name: str = 'session_uid'):
        """ captures `experience_rank_map_dict`, `experience_orientation_rank_map_dict` """
        assert df is not None
        assert session_id_column_name in df.columns, f"session_id_column_name: '{session_id_column_name}' not in df.columns: {list(df.columns)}"
        df['session_experience_rank'] = df[session_id_column_name].map(experience_rank_map_dict)
        df['session_experience_orientation_rank'] = df[session_id_column_name].map(experience_orientation_rank_map_dict)
        df['is_novel_exposure'] = (df['session_experience_rank'] < novel_experience_rank_requirement)
        return df

    return sessions_df, (experience_rank_map_dict, experience_orientation_rank_map_dict), _callback_add_df_columns


@function_attributes(short_name=None, tags=['csv', 'filesystem', 'discovery'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-07-09 18:19', related_items=[])
def find_csv_files(directory: str, recurrsive: bool=False):
    """ 
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import find_csv_files, find_HDF5_files, find_pkl_files
    
    """
    directory_path = Path(directory) # Convert string path to a Path object
    if recurrsive:
        return list(directory_path.glob('**/*.csv')) # Return a list of all .csv files in the directory and its subdirectories
    else:
        return list(directory_path.glob('*.csv')) # Return a list of all .csv files in the directory and its subdirectories


@function_attributes(short_name=None, tags=['h5', 'filesystem', 'discovery'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-07-09 18:19', related_items=[])
def find_HDF5_files(directory: str, recurrsive: bool=False):
    directory_path = Path(directory) # Convert string path to a Path object
    if recurrsive:
        return list(directory_path.glob('**/*.h5')) # Return a list of all .csv files in the directory and its subdirectories
    else:
        return list(directory_path.glob('*.h5')) # Return a list of all .h5 files in the directory and its subdirectories

@function_attributes(short_name=None, tags=['pickle', 'pkl', 'filesystem', 'discovery'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-04 15:39', related_items=[])
def find_pkl_files(directory: str, recurrsive: bool=False):
    """ 
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import find_pkl_files
    
    """
    directory_path = Path(directory) # Convert string path to a Path object
    if recurrsive:
        return list(directory_path.glob('**/*.pkl')) # Return a list of all .csv files in the directory and its subdirectories
    else:
        return list(directory_path.glob('*.pkl')) # Return a list of all .csv files in the directory and its subdirectories




@function_attributes(short_name=None, tags=['parse'], input_requires=[], output_provides=[], uses=['try_parse_chain'], used_by=['find_most_recent_files'], creation_date='2024-03-28 10:16', related_items=[])
def parse_filename(path: Union[Path, str], should_print_unparsable_filenames: bool=True, debug_print:bool=False) -> Tuple[datetime, str, Optional[str], str, str]:
    """
    A revised version built on 2024-03-28 that uses `try_parse_chain` instead of nested for loops.

    # from the found_session_export_paths, get the most recently exported laps_csv, ripple_csv (by comparing `export_datetime`) for each session (`session_str`)
    a_export_filename: str = "2024-01-12_0420PM-kdiba_pin01_one_fet11-01_12-58-54-(laps_marginals_df).csv"
    export_datetime = "2024-01-12_0420PM"
    session_str = "kdiba_pin01_one_fet11-01_12-58-54"
    export_file_type = "(laps_marginals_df)" # .csv

    # return laps_csv, ripple_csv
    laps_csv = Path("C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs/2024-01-12_0828PM-kdiba_pin01_one_fet11-01_12-58-54-(laps_marginals_df).csv").resolve()
    ripple_csv = Path("C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs/2024-01-12_0828PM-kdiba_pin01_one_fet11-01_12-58-54-(ripple_marginals_df).csv").resolve()

    filename = '2024-09-11_0150PM-kdiba_gor01_two_2006-6-12_16-53-46-(ripple_all_scores_merged_df)_tbin-0.058'
    

    # TESTING 2024-11-27 17:59 ___________________________________________________________________________________________ #
    ```
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import parse_filename

        test_filename_strs: Dict[str, str] = dict(date_day_only_name = "2024-11-27-kdiba_gor01_one_2006-6-12_15-55-31__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(ripple_all_scores_merged_df)_tbin-0.025",
                                                date_day_only_with_suffix_name = "2024-11-27_GL-kdiba_gor01_one_2006-6-12_15-55-31__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(ripple_all_scores_merged_df)_tbin-0.025",
        date_day_time_missing_custom_replay_name = "2024-11-27_1220PM-kdiba_gor01_one_2006-6-12_15-55-31-(laps_simple_pf_pearson_merged_df)_tbin-0.25",
        date_day_time_variant_suffix_name = "2024-11-27_1220PM_GL-kdiba_gor01_one_2006-6-12_15-55-31__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(ripple_all_scores_merged_df)_tbin-0.025",
        date_day_time_variant_suffix_missing_tbin_name = "2024-11-27_1220PM_GL-kdiba_gor01_one_2006-6-12_15-55-31__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(ripple_all_scores_merged_df)",
        track_body_variant_name = "2026-08-27_0500PM-kdiba_gor01_one_2006-6-12_15-55-31__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-variant_trackBodyPeakOnly-(ripple_all_scores_merged_df)_tbin-0.075",
        track_body_variant_perfmnc_session_name = "2026-08-28_0830PM-kdiba_gor01_one_2006-6-08_14-26-15__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-variant_trackBodyPeakOnly-(perfmnc_session)_tbin-0.075",
        tbin_ms_csv_name = "2026-10-21_1200PM-kdiba_gor01_one_2006-6-12_15-55-31__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-(ripple_all_scores_merged_df)_tbin_25ms",
        tbin_ms_dash_csv_name = "2026-10-21_1200PM-kdiba_gor01_one_2006-6-12_15-55-31__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-(ripple_all_scores_merged_df)-tbin_25ms",
        tbin_ms_global_pkl_style_name = "2026-10-21_1200PM-kdiba_gor01_one_2006-6-12_15-55-31__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-(global_computation_results)-tbin_25ms",
        )

        expected_parse_results_dict = dict(
            date_day_only_name = (datetime(2024, 11, 27, 0, 0), 'kdiba_gor01_one_2006-6-12_15-55-31', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0', 'ripple_all_scores_merged_df', '0.025'),
            date_day_only_with_suffix_name = (datetime(2024, 11, 27, 0, 0), 'kdiba_gor01_one_2006-6-12_15-55-31', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0', 'ripple_all_scores_merged_df', '0.025'),
            date_day_time_missing_custom_replay_name = (datetime(2024, 11, 27, 12, 20), 'kdiba_gor01_one_2006-6-12_15-55-31', None, 'laps_simple_pf_pearson_merged_df', '0.25'),
            date_day_time_variant_suffix_name = (datetime(2024, 11, 27, 12, 20), 'kdiba_gor01_one_2006-6-12_15-55-31', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0', 'ripple_all_scores_merged_df', '0.025'),
            date_day_time_variant_suffix_missing_tbin_name = (datetime(2024, 11, 27, 12, 20), 'kdiba_gor01_one_2006-6-12_15-55-31', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0', 'ripple_all_scores_merged_df', None),
            track_body_variant_name = (datetime(2026, 8, 27, 17, 0), 'kdiba_gor01_one_2006-6-12_15-55-31', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-variant_trackBodyPeakOnly', 'ripple_all_scores_merged_df', '0.075'),
            track_body_variant_perfmnc_session_name = (datetime(2026, 8, 28, 20, 30), 'kdiba_gor01_one_2006-6-08_14-26-15', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-variant_trackBodyPeakOnly', 'perfmnc_session', '0.075'),
            tbin_ms_csv_name = (datetime(2026, 10, 21, 12, 0), 'kdiba_gor01_one_2006-6-12_15-55-31', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0', 'ripple_all_scores_merged_df', '25ms'),
            tbin_ms_dash_csv_name = (datetime(2026, 10, 21, 12, 0), 'kdiba_gor01_one_2006-6-12_15-55-31', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0', 'ripple_all_scores_merged_df', '25ms'),
            tbin_ms_global_pkl_style_name = (datetime(2026, 10, 21, 12, 0), 'kdiba_gor01_one_2006-6-12_15-55-31', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0', 'global_computation_results', '25ms')
        )

        ## perform the actual parsing:
        parse_result_dict = {k:parse_filename(v, debug_print=True) for k, v in test_filename_strs.items()}
        display(parse_result_dict)

        assert np.alltrue([(expected_parse_results_dict[k] == v) for k, v in parse_result_dict.items()]), f"not all parsed results match their expected results!"

        print('expected_parse_results_dict = dict(')
        print(',\n'.join([f"\t{k} = {str(v)}" for k, v in parse_result_dict.items()]))
        print(')\n')

    ```
    """
    if isinstance(path, str):
        filename: str = path  
    else:
        filename: str = path.stem  # Get filename without extension
    final_parsed_output_dict = try_parse_chain(basename=filename, should_print_unparsable_filenames=should_print_unparsable_filenames, debug_print=debug_print) ## previous implementation
    # final_parsed_output_dict = try_iterative_parse_chain(basename=filename)
    export_file_type = (final_parsed_output_dict or {}).get('export_file_type', None)
    session_str = (final_parsed_output_dict or {}).get('session_str', None)
    if ((export_file_type is not None) and (export_file_type in ['_withNormalComputedReplays'])) or ((session_str is not None) and (session_str in ['kdiba'])):
        ## do the new 2024-11-15 19:01 parse instead    
        print(f'Using `try_iterative_parse_chain(...)` for file "{filename}" (more modern parse method)...')
        # final_parsed_output_dict = try_parse_chain(basename=filename) ## previous implementation
        final_parsed_output_dict = try_iterative_parse_chain(basename=filename, should_print_unparsable_filenames=should_print_unparsable_filenames, debug_print=debug_print)
    # if final_parsed_output_dict is None:
    #     ## this version failed, fall-back to the older implementation
    #     final_parsed_output_dict = try_parse_chain(basename=filename) ## previous implementation
    
    if final_parsed_output_dict is None:
        if should_print_unparsable_filenames:
            print(f'ERR: Could not parse filename: "{filename}"') # 2024-01-18_GL_t_split_df
        return None, None, None, None, None # used to return ValueError when it couldn't parse, but we'd rather skip unparsable files


    export_datetime, session_str, export_file_type = final_parsed_output_dict.get('export_datetime', None), final_parsed_output_dict.get('session_str', None), final_parsed_output_dict.get('export_file_type', None)
    decoding_time_bin_size_str = final_parsed_output_dict.get('decoding_time_bin_size_str', None)
    custom_replay_name = final_parsed_output_dict.get('custom_replay_name', None)

    if export_file_type is not None:
        if export_file_type[0] == '(' and export_file_type[-1] == ')':
            # Trim the brackets from the file type if they're present:
            export_file_type = export_file_type[1:-1]

    return export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str


## Bapun collected_outputs underscore naming (do NOT force through KDIBA `-(file_type)` parse_filename):
## `{BATCH_DATE_TO_USE}-{session_stem}_bapun_train_test_decoder_error.csv` etc.
BAPUN_COLLECTED_OUTPUT_FILE_TYPES: Tuple[str, ...] = (
    'bapun_train_test_decoder_error_agg',
    'bapun_train_test_decoder_error',
    'bapun_context_decoder_summary_agg',
    'bapun_context_decoder_laps',
)


@function_attributes(short_name=None, tags=['bapun', 'parse', 'collected_outputs'], input_requires=[], output_provides=[], uses=[], used_by=['find_bapun_collected_output_csv_files', 'load_bapun_across_sessions_exported_files'], creation_date='2026-11-27 17:00', related_items=['parse_filename'])
def parse_bapun_collected_output_filename(path: Union[Path, str], should_print_unparsable_filenames: bool = False) -> Tuple[Optional[datetime], Optional[str], Optional[str]]:
    """Parse Bapun underscore CSV exports that KDIBA ``parse_filename`` rejects.

    Expected stem: ``{BATCH_DATE_TO_USE}-{session_stem}_{file_type}`` where ``file_type`` is one of
    ``BAPUN_COLLECTED_OUTPUT_FILE_TYPES`` (e.g. ``2026-11-27_Bapun_GL-RatNDay4OpenField_bapun_train_test_decoder_error``).

    Returns:
        (export_datetime, session_stem, file_type) or (None, None, None) if unparsable.
    """
    if isinstance(path, str):
        filename_stem: str = Path(path).stem
    else:
        filename_stem = Path(path).stem

    matched_file_type: Optional[str] = None
    remainder: Optional[str] = None
    for file_type in sorted(BAPUN_COLLECTED_OUTPUT_FILE_TYPES, key=len, reverse=True):
        suffix: str = f'_{file_type}'
        if filename_stem.endswith(suffix):
            matched_file_type = file_type
            remainder = filename_stem[:-len(suffix)]
            break
    ## END for file_type in sorted(BAPUN_COLLECTED_OUTPUT_FILE_TYPES, key=len, reverse=True)...

    if (matched_file_type is None) or (remainder is None) or (len(remainder) == 0):
        if should_print_unparsable_filenames:
            print(f'ERR: parse_bapun_collected_output_filename could not match file_type for "{filename_stem}"')
        return None, None, None

    # `{YYYY-MM-DD[_tag...]}-{session_stem}` — batch tag may include `_Bapun_GL`
    date_session_match = re.match(r'^(?P<date_tag>\d{4}-\d{2}-\d{2}(?:_[A-Za-z0-9]+)*)-(?P<session_stem>.+)$', remainder)
    if date_session_match is None:
        if should_print_unparsable_filenames:
            print(f'ERR: parse_bapun_collected_output_filename could not split date/session for "{remainder}"')
        return None, None, None

    date_tag: str = date_session_match.group('date_tag')
    session_stem: str = date_session_match.group('session_stem')
    export_datetime: Optional[datetime] = None
    # Prefer datetime with optional AM/PM time token: YYYY-MM-DD_0420PM[_Bapun_GL]
    time_match = re.match(r'^(\d{4}-\d{2}-\d{2}_\d{3,4}(?:AM|PM))', date_tag)
    if time_match is not None:
        try:
            export_datetime = datetime.strptime(time_match.group(1), '%Y-%m-%d_%I%M%p')
        except ValueError:
            export_datetime = None
    if export_datetime is None:
        try:
            export_datetime = datetime.strptime(date_tag[:10], '%Y-%m-%d')
        except ValueError:
            if should_print_unparsable_filenames:
                print(f'ERR: parse_bapun_collected_output_filename could not parse datetime from "{date_tag}"')
            return None, None, None

    return export_datetime, session_stem, matched_file_type


def _infer_bapun_experiment_type_from_session_stem(session_stem: str) -> str:
    stem_lower: str = str(session_stem).lower()
    if 'twonovel' in stem_lower:
        return 'TwoNovel'
    if 'openfield' in stem_lower:
        return 'OpenField'
    return 'Unknown'


def _infer_bapun_animal_and_session_name(session_stem: str) -> Tuple[Optional[str], Optional[str]]:
    """Best-effort split of XML/pipeline session stem into (animal, session_name)."""
    animal_match = re.match(r'^(Rat[A-Za-z0-9]+)[-_]?(.*)$', str(session_stem))
    if animal_match is None:
        return None, str(session_stem)
    animal: str = animal_match.group(1)
    rest: str = animal_match.group(2).strip('-_')
    if len(rest) == 0:
        return animal, None
    return animal, rest


@function_attributes(short_name=None, tags=['bapun', 'collected_outputs', 'csv'], input_requires=[], output_provides=[], uses=['parse_bapun_collected_output_filename'], used_by=['load_bapun_across_sessions_exported_files'], creation_date='2026-11-27 17:00', related_items=[])
def find_bapun_collected_output_csv_files(collected_outputs_directory: Path, cuttoff_date: Optional[datetime] = None, debug_print: bool = False) -> pd.DataFrame:
    """Glob Bapun underscore CSVs under ``collected_outputs_directory`` and keep most-recent per ``(session_stem, file_type)``.

    Returns a DataFrame with columns:
    ``export_datetime, session_stem, file_type, path, animal, session_name, experiment_type``.
    """
    collected_outputs_directory = Path(collected_outputs_directory).resolve()
    assert collected_outputs_directory.exists(), f"collected_outputs_directory: {collected_outputs_directory} does not exist!"

    glob_patterns: List[str] = [
        '*_bapun_train_test_decoder_error*.csv',
        '*_bapun_context_decoder_*.csv',
    ]
    candidate_paths: List[Path] = []
    for pattern in glob_patterns:
        candidate_paths.extend(list(collected_outputs_directory.glob(pattern)))
    ## END for pattern in glob_patterns...
    # de-dupe while preserving order
    seen_paths = set()
    unique_paths: List[Path] = []
    for a_path in candidate_paths:
        resolved = a_path.resolve()
        if resolved not in seen_paths:
            seen_paths.add(resolved)
            unique_paths.append(resolved)
    ## END for a_path in candidate_paths...

    rows: List[Dict[str, Any]] = []
    for a_path in unique_paths:
        export_datetime, session_stem, file_type = parse_bapun_collected_output_filename(a_path, should_print_unparsable_filenames=debug_print)
        if (export_datetime is None) or (session_stem is None) or (file_type is None):
            continue
        if (cuttoff_date is not None) and (export_datetime < cuttoff_date):
            continue
        animal, session_name = _infer_bapun_animal_and_session_name(session_stem)
        rows.append(dict(
            export_datetime=export_datetime,
            session_stem=session_stem,
            file_type=file_type,
            path=a_path,
            animal=animal,
            session_name=session_name,
            experiment_type=_infer_bapun_experiment_type_from_session_stem(session_stem if session_name is None else session_name),
        ))
    ## END for a_path in unique_paths...

    parsed_df: pd.DataFrame = pd.DataFrame(rows)
    if len(parsed_df) == 0:
        return pd.DataFrame(columns=['export_datetime', 'session_stem', 'file_type', 'path', 'animal', 'session_name', 'experiment_type'])

    parsed_df = parsed_df.sort_values(['export_datetime', 'session_stem', 'file_type'], ascending=[False, True, True]).reset_index(drop=True)
    most_recent_df: pd.DataFrame = parsed_df.drop_duplicates(subset=['session_stem', 'file_type'], keep='first').reset_index(drop=True)
    if debug_print:
        print(f'find_bapun_collected_output_csv_files: {len(unique_paths)} candidates -> {len(parsed_df)} parsed -> {len(most_recent_df)} most-recent')
    return most_recent_df


@function_attributes(short_name=None, tags=['MAIN', 'bapun', 'across_sessions', 'collected_outputs'], input_requires=[], output_provides=[], uses=['find_bapun_collected_output_csv_files'], used_by=[], creation_date='2026-11-27 17:00', related_items=['load_across_sessions_exported_files'])
def load_bapun_across_sessions_exported_files(collected_outputs_directory: Optional[Path] = None, cuttoff_date: Optional[datetime] = None, debug_print: bool = False) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """Load Bapun batch CSVs from ``collected_outputs`` using underscore filename conventions (no KDIBA rename).

    Returns:
        (dfs_dict, most_recent_parsed_files_df) where ``dfs_dict`` keys are:
        ``bapun_train_test_decoder_error_df``, ``bapun_train_test_decoder_error_agg_df``,
        ``bapun_context_decoder_laps_df``, ``bapun_context_decoder_summary_agg_df``.

    Usage:
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import load_bapun_across_sessions_exported_files
        dfs_dict, most_recent_parsed_files_df = load_bapun_across_sessions_exported_files(collected_outputs_directory=collected_outputs_directory, cuttoff_date=cuttoff_date, debug_print=True)
    """
    from pyphocorehelpers.Filesystem.path_helpers import find_first_extant_path

    if collected_outputs_directory is None:
        known_collected_outputs_paths = [Path(v).resolve() for v in [
            '/Users/pho/data/collected_outputs',
            '/Volumes/SwapSSD/Data/collected_outputs',
            r"K:/scratch/collected_outputs",
            '/Users/pho/Dropbox (University of Michigan)/MED-DibaLabDropbox/Data/Pho/Outputs/output/collected_outputs',
            r'C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs',
            '/home/halechr/cloud/turbo/Data/Output/collected_outputs',
            '/home/halechr/cloud/turbo/Pho/Output/collected_outputs',
            '/home/halechr/FastData/collected_outputs/',
        ]]
        collected_outputs_directory = find_first_extant_path(known_collected_outputs_paths)

    collected_outputs_directory = Path(collected_outputs_directory).resolve()
    assert collected_outputs_directory.exists(), f"collected_outputs_directory: {collected_outputs_directory} does not exist!"
    if debug_print:
        print(f'load_bapun_across_sessions_exported_files: collected_outputs_directory={collected_outputs_directory}')

    most_recent_parsed_files_df: pd.DataFrame = find_bapun_collected_output_csv_files(collected_outputs_directory=collected_outputs_directory, cuttoff_date=cuttoff_date, debug_print=debug_print)

    file_type_to_df_key: Dict[str, str] = {
        'bapun_train_test_decoder_error': 'bapun_train_test_decoder_error_df',
        'bapun_train_test_decoder_error_agg': 'bapun_train_test_decoder_error_agg_df',
        'bapun_context_decoder_laps': 'bapun_context_decoder_laps_df',
        'bapun_context_decoder_summary_agg': 'bapun_context_decoder_summary_agg_df',
    }
    loaded_parts: Dict[str, List[pd.DataFrame]] = {v: [] for v in file_type_to_df_key.values()}

    annotation_cols: List[str] = ['session_stem', 'animal', 'session_name', 'experiment_type', 'export_datetime', 'file_type', 'path']
    for _, row in most_recent_parsed_files_df.iterrows():
        file_type: str = row['file_type']
        df_key: str = file_type_to_df_key[file_type]
        csv_path: Path = Path(row['path'])
        try:
            a_df: pd.DataFrame = pd.read_csv(csv_path)
        except Exception as e:
            print(f'WARN: failed to read Bapun CSV "{csv_path}": {e}')
            continue
        for col_name in annotation_cols:
            a_df[col_name] = row[col_name]
        ## END for col_name in annotation_cols...
        loaded_parts[df_key].append(a_df)
    ## END for _, row in most_recent_parsed_files_df.iterrows()...

    dfs_dict: Dict[str, pd.DataFrame] = {}
    for df_key, parts in loaded_parts.items():
        if len(parts) == 0:
            dfs_dict[df_key] = pd.DataFrame()
        else:
            dfs_dict[df_key] = pd.concat(parts, ignore_index=True)
    ## END for df_key, parts in loaded_parts.items()...

    if debug_print:
        for df_key, a_df in dfs_dict.items():
            print(f'  {df_key}: {len(a_df)} rows')
        ## END for df_key, a_df in dfs_dict.items()...

    return dfs_dict, most_recent_parsed_files_df


top_level_parts_separators = ['-', '__']

# def get_only_most_recent_output_files(a_file_df: pd.DataFrame) -> pd.DataFrame:
#     """ returns a dataframe containing only the most recent '.err' and '.log' file for each session. 
    
#     from phoglobushelpers.compatibility_objects.Files import File, FilesystemDataType, FileList, get_only_most_recent_log_files
    
    
#     """
    

#     df = deepcopy(a_file_df)

#     required_cols = ['last_modified', 'parent_path', 'name'] # Replace with actual column names you require
#     has_required_columns = PandasHelpers.require_columns(df, required_cols, print_missing_columns=True)
#     assert has_required_columns

#     df['last_modified'] = pd.to_datetime(df['last_modified'])

#     # Separate .csv and .h5 files
#     csv_files = df[df['name'].str.endswith('.csv')]
#     h5_files = df[df['name'].str.endswith('.h5')]

#     # Get the most recent .err and .log file for each parent_path
#     most_recent_csv = csv_files.loc[csv_files.groupby('parent_path')['last_modified'].idxmax()]
#     most_recent_h5 = h5_files.loc[h5_files.groupby('parent_path')['last_modified'].idxmax()]

#     # Concatenate the results
#     most_recent_files = pd.concat([most_recent_csv, most_recent_h5]).sort_values(by=['parent_path', 'last_modified'], ascending=[True, False])
#     return most_recent_files


def get_only_most_recent_session_files(parsed_paths_df: pd.DataFrame, group_column_names=['session', 'custom_replay_name', 'file_type', 'decoding_time_bin_size_str'], sort_datetime_col_name:str='export_datetime') -> pd.DataFrame:
    """ returns a dataframe containing only the most recent '.err' and '.log' file for each session. 
    
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import get_only_most_recent_csv_sessions
    
    ['session', 'custom_replay_name', 'file_type', 'path', 'decoding_time_bin_size_str', 'export_datetime']

    I now have a different dataframe where I want to get the most recent (according to the 'export_datetime' column) for each of the groups, grouped by the following columns:
    ['session', 'custom_replay_name', 'file_type', 'decoding_time_bin_size_str']


    """
    df = deepcopy(parsed_paths_df)

    # required_cols = ['session', 'custom_replay_name', 'file_type', 'decoding_time_bin_size_str', 'export_datetime'] # Replace with actual column names you require
    required_cols = deepcopy(group_column_names) + [sort_datetime_col_name, ]
    has_required_columns = PandasHelpers.require_columns(df, required_cols, print_missing_columns=True)
    assert has_required_columns

    df[sort_datetime_col_name] = pd.to_datetime(df[sort_datetime_col_name])
    # Replace NaN values with empty strings
    df.fillna('', inplace=True)

    # Get the most recent entry for each group
    most_recent_entries_df: pd.DataFrame = df.loc[df.groupby(group_column_names)[sort_datetime_col_name].idxmax()]
    return most_recent_entries_df



# most_recent_only_csv_file_df = get_only_most_recent_log_files(log_file_df=all_file_df)


@function_attributes(short_name=None, tags=['recent', 'parse'], input_requires=[], output_provides=[], uses=['parse_filename'], used_by=[], creation_date='2024-04-15 09:18', related_items=['convert_to_dataframe'])
def find_most_recent_files(found_session_export_paths: List[Path], cuttoff_date:Optional[datetime]=None, debug_print: bool = False, should_print_unparsable_filenames: bool=True, should_fallback_to_filesystem_modification_datetime: bool=False) -> Tuple[Dict[str, Dict[str, Tuple[Path, str, datetime]]], pd.DataFrame, pd.DataFrame]:
    """
    Returns a dictionary representing the most recent files for each session type among a list of provided file paths.

    Parameters:
    found_session_export_paths (List[Path]): A list of Paths representing files to be checked.
    cuttoff_date (datetime): a date which all files must be newer than to be considered for inclusion. If not provided, the most recent files will be included regardless of their date.
    debug_print (bool): A flag to trigger debugging print statements within the function. Default is False.
    should_fallback_to_filesystem_modification_datetime (bool): If True, use file modification time when export date can't be parsed from filename. Default is False.

    Returns:
    Dict[str, Dict[str, Tuple[Path, datetime]]]: A nested dictionary where the main keys represent
    different session types. The inner dictionary's keys represent file types and values are the most recent
    Path and datetime for this combination of session and file type.

    # now sessions is a dictionary where the key is the session_str and the value is another dictionary.
    # This inner dictionary's key is the file type and the value is the most recent path for this combination of session and file type
    # Thus, laps_csv and ripple_csv can be obtained from the dictionary for each session
    
    
    Usage:
    
    
    """
    # Process each path to extract information or use file modification time as fallback
    parsed_paths: List[Tuple] = []


    parse_filename_kwargs = dict(should_print_unparsable_filenames=should_print_unparsable_filenames, debug_print=debug_print)

    # Original behavior: filter out files where parse_filename returns None for the first element
    if not should_fallback_to_filesystem_modification_datetime:
        for p in found_session_export_paths:
            parsed_info = parse_filename(p, **parse_filename_kwargs)
            if parsed_info[0] is not None:
                parsed_paths.append((*parsed_info, p))
        ## END for p in found_session_export_paths...
    else:
        # Extended behavior with fallback to file modification time
        for p in found_session_export_paths:
            parsed_info = parse_filename(p, **parse_filename_kwargs)
            if parsed_info[0] is not None:
                # Use parsed datetime from filename
                parsed_paths.append((*parsed_info, p))
            else:
                # Fallback to file modification time
                try:
                    # Get file modification time
                    mtime = datetime.fromtimestamp(p.stat().st_mtime)
                    # Try to parse other info, use fallback values if needed
                    session_str = parsed_info[1] if parsed_info[1] is not None else "unknown_session"
                    custom_replay_name = parsed_info[2] if parsed_info[2] is not None else ""
                    file_type = parsed_info[3] if parsed_info[3] is not None else p.suffix.lstrip('.')
                    tbin_size = parsed_info[4] if parsed_info[4] is not None else ""
                    parsed_paths.append((mtime, session_str, custom_replay_name, file_type, tbin_size, p))
                    if debug_print:
                        print(f"Using file modification time for {p.name}: {mtime}")
                except Exception as e:
                    if debug_print:
                        print(f"WARN (SKIP): Skipping file {p.name} due to error: {e}")
                    continue
        ## END for p in found_session_export_paths...

    # Function that helps sort tuples by handling None values.
    def sort_key(tup):
        # Assign a boolean for each element, True if it's None, to ensure None values are sorted last.
        return (
            tup[0],                       # Sort by datetime first
            tup[1] or '',                  # Then by the session string, ensuring None becomes empty string
            tup[2] or '',                  # Then by the next string, ensuring None becomes empty string
            tup[3] or '',                  # Then by the next string, ensuring None becomes empty string
            # tup[4] or '',                  #float('-inf') if tup[4] is None else tup[3],  # Then use -inf to ensure None ends up last
            tup[-1]                         # Finally by path which should handle None by itself
        )

    # Now we sort the data using our custom sort key
    parsed_paths = sorted(parsed_paths, key=sort_key, reverse=True)

    if debug_print:
        print(f'parsed_paths: {parsed_paths}')

    tuple_column_names = ['export_datetime', 'session', 'custom_replay_name', 'file_type', 'decoding_time_bin_size_str', 'path']
    all_parsed_paths_df: pd.DataFrame = pd.DataFrame(parsed_paths, columns=tuple_column_names)

    # compare_custom_replay_name_col_name: str = 'custom_replay_name'
    compare_custom_replay_name_col_name: str = '_comparable_custom_replay_name'

    ## replace undscores with hyphens so comparisons are insensitive to whether '_' or '-' are used:
    all_parsed_paths_df['_comparable_custom_replay_name'] = all_parsed_paths_df['custom_replay_name'].str.replace('_','-') # replace both with hyphens so they match

    # Sort by columns: 'session' (ascending), 'custom_replay_name' (ascending) and 3 other columns
    all_parsed_paths_df = all_parsed_paths_df.sort_values(['session', 'file_type', compare_custom_replay_name_col_name, 'decoding_time_bin_size_str', 'export_datetime']).reset_index(drop=True)

    # Cutoff first, then most-recent among remaining (so pre-cutoff files never win or compete)
    cutoff_eligible_parsed_paths_df = all_parsed_paths_df
    if cuttoff_date is not None:
        cutoff_eligible_parsed_paths_df = all_parsed_paths_df[all_parsed_paths_df['export_datetime'] >= cuttoff_date]

    # get_only_most_recent_session_files _________________________________________________________________________________ #
    ## This is where we drop all but the most recent among cutoff-eligible rows:
    filtered_parsed_paths_df = get_only_most_recent_session_files(parsed_paths_df=deepcopy(cutoff_eligible_parsed_paths_df), group_column_names=['session', compare_custom_replay_name_col_name, 'file_type', 'decoding_time_bin_size_str']) ## `filtered_parsed_paths_df` still has it

    ## Build sessions dict from the same cutoff + most-recent set used for loading
    sessions = {}
    for row in filtered_parsed_paths_df.itertuples(index=False):
        session_str = row.session
        file_type = row.file_type
        export_datetime = row.export_datetime
        if session_str not in sessions:
            sessions[session_str] = {}
        if (file_type not in sessions[session_str]) or (sessions[session_str][file_type][-1] < export_datetime):
            sessions[session_str][file_type] = (row.path, row.decoding_time_bin_size_str, export_datetime)
    ## END for row in filtered_parsed_paths_df.itertuples(index=False)...

    return sessions, filtered_parsed_paths_df, all_parsed_paths_df


# @function_attributes(short_name=None, tags=['DEPRICATED'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-04-15 09:18', related_items=['find_most_recent_files'])
# def convert_to_dataframe(csv_sessions: Dict[str, Dict[str, Tuple[Path, str, datetime]]], parse_columns: List[str], debug_print:bool=False) -> pd.DataFrame:
#     """ Converts the outp[ut of `find_most_recent_files` into a dataframe.

#     from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import convert_to_dataframe

#     CSV_parse_fields = ['session', 'custom_replay_name', 'file_type', 'path', 'decoding_time_bin_size_str', 'export_datetime']
#     parsed_files_df: pd.DataFrame = convert_to_dataframe(csv_sessions, parse_columns=CSV_parse_fields)
#     parsed_files_df

#     CSV_parse_fields = ['session', 'custom_replay_name', 'file_type', 'path', 'decoding_time_bin_size_str', 'export_datetime']
#     H5_parse_fields = ['session', 'file_type', 'path', 'decoding_time_bin_size_str', 'export_datetime']
    
#     """
#     _output_tuples = []

#     for session_str, a_filetype_dict in csv_sessions.items():
#         if debug_print:
#             print(f'session_str: {session_str}')
#         for file_type, parse_tuple in a_filetype_dict.items():
#             if debug_print:
#                 print(f'\tfile_type: {file_type}')
#                 print(f'\t\tparse_tuple: {parse_tuple}')
#             # path, decoding_time_bin_size_str, export_datetime = parse_tuple
#             if len(parse_tuple) == len(parse_columns):
#                 _output_tuples.append((session_str, file_type, *parse_tuple))
#             else:
#                 ## don't add to the list for now
#                 print(f'\tWARNING: parse tuple skipped due to inadequazte length! required length (len(parse_columns)): {len(parse_columns)})\t actual_length: {len(parse_tuple)}')


#     return pd.DataFrame(_output_tuples, columns=parse_columns)


@function_attributes(short_name=None, tags=['csv'], input_requires=[], output_provides=[], uses=[], used_by=['_process_and_load_exported_file'], creation_date='2024-07-09 18:19', related_items=[])
def read_and_process_csv_file(file: str, session_name: str, curr_session_t_delta: Optional[float], time_col: str) -> pd.DataFrame:
    """ reads the CSV file and adds the 'session_name' column if it is missing.

    """
    df = pd.read_csv(file, na_values=['', 'nan', 'np.nan', '<NA>'], low_memory=False)
    df['session_name'] = session_name
    if curr_session_t_delta is not None:
        df['delta_aligned_start_t'] = df[time_col] - curr_session_t_delta
    return df


@function_attributes(short_name=None, tags=['csv', 'export', 'output'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-07-09 18:20', related_items=[])
def export_across_session_CSVs(final_output_path: Path, TODAY_DAY_DATE:str, all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df,
                                all_sessions_simple_pearson_laps_df=None, all_sessions_simple_pearson_ripple_df=None,
                                all_sessions_MultiMeasure_laps_df=None, all_sessions_MultiMeasure_ripple_df=None,                               
                                all_sessions_all_scores_ripple_df=None, all_sessions_all_scores_laps_df=None):
    """ Exports the multi-session single CSVs after loading the CSVs for the individual sessions. Useful for plotting with RawGraphs/Orange, etc.

    Usage:
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import export_across_session_CSVs

        # TODAY_DAY_DATE: str = f"2024-03-18_Apogee"
        final_output_path = Path("../output/").resolve()

        final_csv_export_paths = export_across_session_CSVs(final_output_path=final_output_path, TODAY_DAY_DATE=TODAY_DAY_DATE,
                                                            all_sessions_laps_df=all_sessions_laps_df,  all_sessions_ripple_df=all_sessions_ripple_df,  all_sessions_laps_time_bin_df=all_sessions_laps_time_bin_df,  all_sessions_ripple_time_bin_df=all_sessions_ripple_time_bin_df,
                                                            all_sessions_simple_pearson_laps_df=all_sessions_simple_pearson_laps_df,  all_sessions_simple_pearson_ripple_df=all_sessions_simple_pearson_ripple_df,
                                                            all_sessions_all_scores_ripple_df=all_sessions_all_scores_ripple_df,  all_sessions_all_scores_laps_df=None,
                                                            )
        final_csv_export_paths


    """
    # INPUTS: TODAY_DAY_DATE, final_output_path

    # final_sessions
    # {'kdiba_gor01_one_2006-6-08_14-26-15': {'ripple_marginals_df': WindowsPath('C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs/2024-01-17_0540PM-kdiba_gor01_one_2006-6-08_14-26-15-(ripple_marginals_df).csv'),
    #   'laps_marginals_df': WindowsPath('C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs/2024-01-17_0540PM-kdiba_gor01_one_2006-6-08_14-26-15-(laps_marginals_df).csv')},
    #  'kdiba_gor01_one_2006-6-09_1-22-43': {'ripple_marginals_df': WindowsPath('C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs/2024-01-12_0838PM-kdiba_gor01_one_2006-6-09_1-22-43-(ripple_marginals_df).csv'),
    #   'laps_marginals_df': WindowsPath('C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs/2024-01-12_0838PM-kdiba_gor01_one_2006-6-09_1-22-43-(laps_marginals_df).csv')},
    #  'kdiba_pin01_one_fet11-01_12-58-54': {'ripple_marginals_df': WindowsPath('C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs/2024-01-12_0828PM-kdiba_pin01_one_fet11-01_12-58-54-(ripple_marginals_df).csv'),
    #   'laps_marginals_df': WindowsPath('C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs/2024-01-12_0828PM-kdiba_pin01_one_fet11-01_12-58-54-(laps_marginals_df).csv')}}

    # Save out the five dataframes to CSVs:
    across_session_output_df_prefix: str = f'AcrossSession'
    final_dfs_dict = {f"{across_session_output_df_prefix}_Laps_per-Epoch": all_sessions_laps_df, f"{across_session_output_df_prefix}_Ripple_per-Epoch": all_sessions_ripple_df,
                        f"{across_session_output_df_prefix}_Laps_per-TimeBin": all_sessions_laps_time_bin_df, f"{across_session_output_df_prefix}_Ripple_per-TimeBin": all_sessions_ripple_time_bin_df,
                        f"{across_session_output_df_prefix}_SimplePearson_Laps_per-Epoch": all_sessions_simple_pearson_laps_df, f"{across_session_output_df_prefix}_SimplePearson_Ripple_per-Epoch": all_sessions_simple_pearson_ripple_df,
                        f"{across_session_output_df_prefix}_MultiMeasure_Laps_per-Epoch": all_sessions_MultiMeasure_laps_df, f"{across_session_output_df_prefix}_MultiMeasure_Ripple_per-Epoch": all_sessions_MultiMeasure_ripple_df,
                        f"{across_session_output_df_prefix}_AllScores_Ripple_per-Epoch": all_sessions_all_scores_ripple_df, #,
                        }
    
    # final_dfs_dict.update({
    #     f"{across_session_output_df_prefix}_MultiMeasure_Laps_per-Epoch": all_sessions_MultiMeasure_laps_df, f"{across_session_output_df_prefix}_MultiMeasure_Ripple_per-Epoch": all_sessions_MultiMeasure_ripple_df,
    # })

    if all_sessions_all_scores_laps_df is not None:
        final_dfs_dict.update({f"{across_session_output_df_prefix}_AllScores_Laps_per-Epoch": all_sessions_all_scores_laps_df})

    final_dfs_dict = {k:v for k, v in final_dfs_dict.items() if v is not None} ## filter None entries

    final_csv_export_paths = {}
    for a_name, a_final_df in final_dfs_dict.items():
        # save out one final DF to csv.
        out_csv_filename: str = f"{TODAY_DAY_DATE}_{a_name}.csv"

        if a_final_df is not None:
            a_final_csv_export_path = final_output_path.joinpath(out_csv_filename).resolve()
            a_final_df.to_csv(a_final_csv_export_path) # save to CSV.
            final_csv_export_paths[a_name] = a_final_csv_export_path
        else:
            print(f'WARN: dataframe a_name: {a_name} is None, so it will not be exported to {out_csv_filename}')

    return final_csv_export_paths



@define(slots=False)
class AcrossSessionCSVOutputFormat:
    data_description = ["AcrossSession"]
    epoch_description = ["Laps", "Ripple"]
    granularity_description = ["per-Epoch", "per-TimeBin"]

    parts_names = ["export_date", "date_name", "epochs", "granularity"]

    def parse_filename(self, a_filename: str):
        if a_filename.endswith('.csv'):
            a_filename = a_filename.removesuffix('.csv') # drop the .csv suffix
        # split on the underscore into the parts
        parts = a_filename.split('_')
        if len(parts) == 4:
            export_date, date_name, epochs, granularity  = parts
        else:
            raise NotImplementedError(f"a_csv_filename: '{a_filename}' expected four parts but got {len(parts)} parts.\n\tparts: {parts}")
        return export_date, date_name, epochs, granularity


    @classmethod
    def debug_print_discovered_csv_infos(cls, sessions_df, all_sessions_laps_time_bin_df, all_sessions_all_scores_ripple_df, all_sessions_laps_df, all_sessions_simple_pearson_laps_df, all_sessions_ripple_df, all_sessions_ripple_time_bin_df, **kwargs):
        """ # 🔜🔜 MAJOR: trying to get to the bottom of the basic marginal exports not loading
        """
        from IPython.display import display
        
        # Wrap each of these output statements that were copied from a notebook with the appropriate print or display function and a short description/label of each
        
        # Check for NaNs in 'time_bin_size'
        print("Number of NaNs in 'time_bin_size' of 'all_sessions_laps_time_bin_df':", 
            np.sum(all_sessions_laps_time_bin_df['time_bin_size'].isna()))
        
        # Check for entries where 'time_bin_size' equals np.nan (this will always be zero because np.nan != np.nan)
        print("Number of entries where 'time_bin_size' == np.nan in 'all_sessions_laps_time_bin_df':", 
            np.sum(all_sessions_laps_time_bin_df['time_bin_size'] == np.nan))
        
        # Number of unique 'time_bin_size' values
        print("Number of unique 'time_bin_size' in 'all_sessions_laps_time_bin_df':", 
            all_sessions_laps_time_bin_df['time_bin_size'].nunique())
        
        # Number of unique 'session_name' values
        print("Number of unique 'session_name' in 'all_sessions_laps_time_bin_df':", 
            all_sessions_laps_time_bin_df['session_name'].nunique())
        
        # Print the columns of 'sessions_df'
        print("Columns in 'sessions_df':", list(sessions_df.columns))
        
        # # Display selected columns from 'sessions_df'
        # print("Selected columns from 'sessions_df':")
        # print(sessions_df[['format_name', 'animal', 'exper_name', 'session_name']])
        
        # Ensure no duplicates in specified columns
        print("Checking for duplicates in ['format_name', 'animal', 'exper_name', 'session_name']:")
        if sessions_df[['format_name', 'animal', 'exper_name', 'session_name']].duplicated().any():
            raise ValueError("Duplicate entries found in the specified columns.")
        
        # Ensure no duplicates in 'session_uid'
        print("Checking for duplicates in 'session_uid' column:")
        if sessions_df[['session_uid']].duplicated().any():
            raise ValueError("Duplicate entries found in the 'session_uid' column.")
        
        # Create a deep copy of 'sessions_df'
        df: pd.DataFrame = deepcopy(sessions_df)
        
        # Get unique values
        unique_animals = df['animal'].unique().tolist()
        unique_exper_names = df['exper_name'].unique().tolist()
        unique_session_names = df['session_name'].unique().tolist()
        
        # Build sessions trees
        sessions_tree = {}
        sessions_number_tree = {}
        
        for animal in unique_animals:
            animal_sessions = df[df['animal'] == animal]['session_name'].unique().tolist()
            sessions_tree[animal] = animal_sessions
            sessions_number_tree[animal] = len(animal_sessions)
        
        # Display sessions number tree
        print("Sessions number tree:")
        display(sessions_number_tree)
        
        # Perform aggregation grouped on 'animal' and 'exper_name'
        sessions_count_df = sessions_df.groupby(['animal', 'exper_name']).agg(
            session_name_count=('session_name', 'count')
        ).reset_index()
        
        # Display session counts
        # print("Session counts grouped by 'animal' and 'exper_name':")
        display("Session counts grouped by 'animal' and 'exper_name':", sessions_count_df, '\n\n')
        
        # Use 'all_sessions_laps_time_bin_df' for further analysis
        a_df: pd.DataFrame = all_sessions_laps_time_bin_df
        
        # Perform aggregations grouped on 'session_name'
        n_time_bin_sizes_per_session = a_df.groupby(['session_name']).agg(
            time_bin_size_nunique=('time_bin_size', 'nunique'),
            time_bin_size_max=('time_bin_size', 'max'),
            time_bin_size_min=('time_bin_size', 'min')
        )
        print("Number of unique 'time_bin_size' per 'session_name':")
        display(n_time_bin_sizes_per_session)
        
        # Display unique 'time_bin_size' values in different DataFrames
        print("Unique 'time_bin_size' in 'all_sessions_all_scores_ripple_df':", 
            all_sessions_all_scores_ripple_df['time_bin_size'].unique())
        print("Unique 'time_bin_size' in 'all_sessions_laps_time_bin_df':", 
            all_sessions_laps_time_bin_df['time_bin_size'].unique())
        print("Unique 'time_bin_size' in 'all_sessions_laps_df':", 
            all_sessions_laps_df['time_bin_size'].unique())
        # print("Unique 'time_bin_size' in 'all_sessions_wcorr_laps_df':", 
        # 	all_sessions_wcorr_laps_df['time_bin_size'].unique())
        print("Unique 'time_bin_size' in 'all_sessions_simple_pearson_laps_df':", 
            all_sessions_simple_pearson_laps_df['time_bin_size'].unique())
        print("Unique 'time_bin_size' in 'all_sessions_ripple_df':", 
            all_sessions_ripple_df['time_bin_size'].unique())
        print("Unique 'time_bin_size' in 'all_sessions_ripple_time_bin_df':", 
            all_sessions_ripple_time_bin_df['time_bin_size'].unique())
        

        for name, df in kwargs.items():
            print(f"Unique 'time_bin_size' in '{name}':", 
            df['time_bin_size'].unique())
        
        # Aggregated counts of 'time_bin_size' per 'session_name'
        print("\nAggregated 'time_bin_size' counts per 'session_name' in 'all_sessions_laps_time_bin_df':")
        time_bin_agg_df = all_sessions_laps_time_bin_df.groupby(['session_name']).agg(
            time_bin_size_count=('time_bin_size', 'count'),
            time_bin_size_nunique=('time_bin_size', 'nunique')
        ).reset_index()
        display(time_bin_agg_df)
        
        # # Analyze a specific session
        # test_session_name: str = 'kdiba_gor01_two_2006-6-07_16-40-19'
        # _prev_loaded_df: pd.DataFrame = deepcopy(
        #     all_sessions_laps_df[all_sessions_laps_df['session_name'] == test_session_name]
        # )
        # print(f"Data for session '{test_session_name}' in 'all_sessions_laps_df':")
        # display(_prev_loaded_df)





def _split_user_annotated_ripple_df(all_sessions_user_annotated_ripple_df):
    """ prints info about exported data sessions, such as the breakdown of user-annotated epochs, etc.

    Usage:

        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import _split_user_annotated_ripple_df

        all_sessions_all_scores_ripple_df, (valid_ripple_df, invalid_ripple_df), (user_approved_ripple_df, user_rejected_ripple_df) = _split_user_annotated_ripple_df(all_sessions_all_scores_ripple_df)



    """
    from pyphocorehelpers.indexing_helpers import partition_df


    all_unique_session_names = all_sessions_user_annotated_ripple_df['session_name'].unique()

    all_sessions_user_annotated_ripple_df: pd.DataFrame = all_sessions_user_annotated_ripple_df.dropna(axis='index', subset=['is_user_annotated_epoch', 'is_valid_epoch'], inplace=False) ## Drop those missing the columns: ['is_user_annotated_epoch', 'is_valid_epoch']
    user_annotated_epoch_unique_session_names = all_sessions_user_annotated_ripple_df['session_name'].unique()
    print(f'user_annotated_epoch_unique_session_names: {user_annotated_epoch_unique_session_names}')

    unannotated_session_names = set(all_unique_session_names) - set(user_annotated_epoch_unique_session_names)
    print(f'unannotated_session_names: {unannotated_session_names}')

    ## Add 'pre_post_delta_category' helper column:
    all_sessions_user_annotated_ripple_df['pre_post_delta_category'] = 'post-delta'
    all_sessions_user_annotated_ripple_df.loc[(all_sessions_user_annotated_ripple_df['delta_aligned_start_t'] <= 0.0), 'pre_post_delta_category'] = 'pre-delta'

    _validity_partitioned_dfs = dict(zip(*partition_df(all_sessions_user_annotated_ripple_df, partitionColumn='is_valid_epoch')))
    valid_ripple_df: pd.DataFrame = _validity_partitioned_dfs[True].drop(columns=['is_valid_epoch']).reset_index(drop=True)
    invalid_ripple_df: pd.DataFrame = _validity_partitioned_dfs[False].drop(columns=['is_valid_epoch']).reset_index(drop=True)

    n_input_df_rows = np.shape(all_sessions_user_annotated_ripple_df)[0]
    n_valid_df_rows = np.shape(valid_ripple_df)[0]
    n_invalid_df_rows = np.shape(invalid_ripple_df)[0]
    n_unlabeled_df_rows = n_input_df_rows - (n_valid_df_rows + n_invalid_df_rows)

    print(f'n_input_df_rows: {n_input_df_rows}')
    print(f'\t n_valid_df_rows: {n_valid_df_rows}')
    print(f'\t n_invalid_df_rows: {n_invalid_df_rows}')
    if n_unlabeled_df_rows > 0:
        print(f'\t n_unlabeled_df_rows: {n_unlabeled_df_rows}')

    _partitioned_dfs = dict(zip(*partition_df(valid_ripple_df, partitionColumn='is_user_annotated_epoch'))) # use `valid_ripple_df` instead of the original dataframe to only get those which are valid.
    user_approved_ripple_df: pd.DataFrame = _partitioned_dfs[True].drop(columns=['is_user_annotated_epoch']).reset_index(drop=True)
    user_rejected_ripple_df: pd.DataFrame = _partitioned_dfs[False].drop(columns=['is_user_annotated_epoch']).reset_index(drop=True)

    ## Print info about user selections:
    # input_df = valid_ripple_df
    n_input_df_rows = np.shape(valid_ripple_df)[0]
    n_user_approved_df_rows = np.shape(user_approved_ripple_df)[0]
    n_user_rejected_df_rows = np.shape(user_rejected_ripple_df)[0]
    n_unlabeled_df_rows = n_input_df_rows - (n_user_approved_df_rows + n_user_rejected_df_rows)

    print(f'n_input_df_rows: {n_input_df_rows}')
    print(f'\t n_user_approved_df_rows: {n_user_approved_df_rows}')
    print(f'\t n_user_rejected_df_rows: {n_user_rejected_df_rows}')
    if n_unlabeled_df_rows > 0:
        print(f'\t n_unlabeled_df_rows: {n_unlabeled_df_rows}')

    return all_sessions_user_annotated_ripple_df, (valid_ripple_df, invalid_ripple_df), (user_approved_ripple_df, user_rejected_ripple_df)



# ==================================================================================================================== #
# 2024-04-15 - Factor out of Across Session Point and YellowBlue Marginal CSV Exports                                  #
# ==================================================================================================================== #

from neuropy.utils.indexing_helpers import PandasHelpers
from pyphocorehelpers.Filesystem.path_helpers import find_first_extant_path

@function_attributes(short_name=None, tags=['csv'], input_requires=[], output_provides=[], uses=['read_and_process_csv_file'], used_by=[], creation_date='2024-07-10 16:52', related_items=[])
def _process_and_load_exported_file(session_dict, df_file_name_key: str, loaded_dict: Dict, session_name: str, curr_session_t_delta: float, time_key: str, debug_print:bool=False) -> None:
    """ updates loaded_dict """
    try:
        file_path = session_dict[df_file_name_key]
        loaded_dict[session_name] = read_and_process_csv_file(file_path, session_name, curr_session_t_delta, time_key)
    except BaseException as e:
        if debug_print:
            print(f'session "{session_name}", df_file_name_key: "{df_file_name_key}" - did not fully work. (error "{e}". Skipping.')


def _common_cleanup_operations(a_df):
    """ post loading and concatenation across sessions dataframe cleanup """
    if a_df is None:
        return None
    ## Drop the weird 'Unnamed: 0' column:
    # Rename column 'Unnamed: 0' to 'abs_time_bin_index'
    a_df = a_df.rename(columns={'Unnamed: 0': 'abs_time_bin_index'})
    if 'abs_time_bin_index' in a_df.columns:
        # Drop column: 'abs_time_bin_index'
        a_df = a_df.drop(columns=['abs_time_bin_index'])

    # Add additional 'epoch_idx' column for compatibility:
    if 'epoch_idx' not in a_df:
        if 'lap_idx' in a_df:
            a_df['epoch_idx'] = a_df['lap_idx']
        if 'ripple_idx' in a_df:
            a_df['epoch_idx'] = a_df['ripple_idx']
    return a_df


@function_attributes(short_name=None, tags=['HDF5', 'h5', 'load'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-09-04 06:38', related_items=[])
def load_across_sessions_exported_h5_files(cuttoff_date: Optional[datetime] = None, collected_outputs_directory: Optional[Path]=None, known_bad_session_strs=None, debug_print: bool = False):
    """

    #TODO 2025-04-18 06:22: - [ ] Where do the returned `h5_contexts_paths_dict` come frome?
    
    
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import load_across_sessions_exported_h5_files

    

    """
    from neuropy.core.user_annotations import UserAnnotationsManager
    from pyphocorehelpers.indexing_helpers import safe_get_if_not_None
    H5_parse_fields = ['session', 'file_type', 'path', 'decoding_time_bin_size_str', 'export_datetime']
    # H5_parse_fields = ['session', 'decoding_time_bin_size_str', 'export_datetime']
    # H5_parse_fields = ['session', 'file_type', 'path', 'decoding_time_bin_size_str', 'export_datetime']
    

    if collected_outputs_directory is None:
        known_collected_outputs_paths = [Path(v).resolve() for v in [r"K:/scratch/collected_outputs", '/Users/pho/Dropbox (University of Michigan)/MED-DibaLabDropbox/Data/Pho/Outputs/output/collected_outputs', r'C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs',
                                                                    '/home/halechr/FastData/collected_outputs/', '/home/halechr/cloud/turbo/Data/Output/collected_outputs']]
        collected_outputs_directory = find_first_extant_path(known_collected_outputs_paths)

    assert collected_outputs_directory.exists(), f"collected_outputs_directory: {collected_outputs_directory} does not exist! Is the right computer's config commented out above?"
    # fullwidth_path_widget(scripts_output_path, file_name_label='Scripts Output Path:')
    print(f'collected_outputs_directory: {collected_outputs_directory}')

    ## Find the files:
    h5_files = find_HDF5_files(collected_outputs_directory)
    h5_sessions, h5_filtered_parsed_paths_df, all_parsed_paths_df = find_most_recent_files(found_session_export_paths=h5_files, cuttoff_date=cuttoff_date)
        
    ## INPUTS: h5_sessions, session_dict, cuttoff_date, known_bad_session_strs
    if known_bad_session_strs is None:
        known_bad_session_strs = []

    # parsed_h5_files_df: pd.DataFrame = convert_to_dataframe(h5_sessions, parse_columns=H5_parse_fields)

    if cuttoff_date is not None:
        # 'session', 'file_type', 'path', 'decoding_time_bin_size_str', 'export_datetime'
        h5_filtered_parsed_paths_df = h5_filtered_parsed_paths_df[h5_filtered_parsed_paths_df['export_datetime'] >= cuttoff_date]


    h5_filtered_parsed_paths_df = h5_filtered_parsed_paths_df[np.isin(h5_filtered_parsed_paths_df['session'], known_bad_session_strs, invert=True)] # drop all sessions that are in the known_bad_session_strs

    # parsed_h5_files_df: pd.DataFrame = convert_to_dataframe(final_h5_sessions)

    ## INPUTS: h5_sessions
    h5_session_names = list(h5_sessions.keys())
    good_sessions = UserAnnotationsManager.get_hardcoded_good_sessions()
    

    def _subfn_session_ctxt_to_dict_key(a_ctxt: IdentifyingContext):
        # return a_ctxt.session_name #TODO 2025-04-18 06:34: - [ ] OLD, uses session name '2006-6-08_14-26-15'
        return a_ctxt.get_description(subset_includelist=['format_name', 'animal', 'exper_name', 'session_name'], separator='_') #TODO 2025-04-18 06:34: - [ ] NEW: entire session context string like 'kdiba_gor01_one_2006-6-08_14-26-15'
    
    # [a_good_session_ctxt.get_description(subset_includelist=['format_name', 'animal', 'exper_name', 'session_name'], separator='_') for a_good_session_ctxt in good_sessions]

    # h5_session_contexts = [a_good_session_ctxt for a_good_session_ctxt in good_sessions if (a_good_session_ctxt.session_name in h5_session_names)]
    h5_session_contexts = [a_good_session_ctxt for a_good_session_ctxt in good_sessions if (_subfn_session_ctxt_to_dict_key(a_good_session_ctxt) in h5_session_names)] #TODO 2025-04-18 06:28: - [ ] Had to change to match on just session name to matching on entire string, might need to go farther and add qclu and frHZ filter

    # included_h5_paths = [a_session_dict.get('pipeline_results', None)[0] for a_sess_name, a_session_dict in h5_sessions.items()] # these are mis-ordered
    # included_h5_paths = [safe_get_if_not_None(h5_sessions[a_good_session_ctxt.session_name].get('pipeline_results', None), 0, None) for a_good_session_ctxt in h5_session_contexts]
    included_h5_paths = [safe_get_if_not_None(h5_sessions[_subfn_session_ctxt_to_dict_key(a_good_session_ctxt)].get('pipeline_results', None), 0, None) for a_good_session_ctxt in h5_session_contexts]
    assert len(included_h5_paths) == len(h5_session_contexts)

    h5_contexts_paths_dict = dict(zip(h5_session_contexts, included_h5_paths))
    return h5_filtered_parsed_paths_df, h5_contexts_paths_dict

    ## OUTPUTS: parsed_h5_files_df, h5_contexts_paths_dict
    # h5_session_contexts = list(h5_contexts_paths_dict.keys())
    # included_h5_paths = list(h5_contexts_paths_dict.values())

    ## OUTPUTS: (csv_files, csv_sessions), (h5_files, h5_sessions)


@function_attributes(short_name=None, tags=['file', 'most-recent', 'non-most-recent', 'cleanup', 'old-files'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-11-10 11:29', related_items=['OldFileArchiver'])
def is_file_most_recent(all_parsed_df: pd.DataFrame, most_recent_parsed_df: pd.DataFrame, debug_print: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """ given the all_df list and the most_recent_df list, returns the non-most-recent df 

    Usage:
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import is_file_most_recent

        all_parsed_h5_files_df, non_most_recent_h5_files_df = is_file_most_recent(all_parsed_h5_files_df, most_recent_parsed_df=most_recent_parsed_h5_files_df)
        all_parsed_csv_files_df, non_most_recent_csv_files_df = is_file_most_recent(all_parsed_csv_files_df, most_recent_parsed_df=most_recent_parsed_csv_files_df)

        ## OUTPUTS: non_most_recent_h5_files_df, non_most_recent_csv_files_df
        excluded_or_outdated_files_df: pd.DataFrame = pd.concat([non_most_recent_csv_files_df, non_most_recent_h5_files_df])
        excluded_or_outdated_files_list.extend(non_most_recent_h5_files_df['path'].tolist())
        excluded_or_outdated_files_list.extend(non_most_recent_csv_files_df['path'].tolist())
        excluded_or_outdated_files_list

        # all_parsed_h5_files_df, most_recent_parsed_h5_files_df
        # non_most_recent_h5_files_df
        # 
        len(excluded_or_outdated_files_list)

        ## OUTPUTS: excluded_or_outdated_files_df, excluded_or_outdated_files_list
        excluded_or_outdated_files_df


        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import OldFileArchiver

        # Preview (no moves)
        archive_folder = OldFileArchiver.archive_old_files(
            collected_outputs_directory=collected_outputs_directory,
            excluded_or_outdated_files_list=excluded_or_outdated_files_list,
            is_dry_run=True,
            # is_dry_run=False,
            # archive_start=datetime(2025, 1, 1),
            archive_end=datetime(2026, 11, 1),
        )


    """
    # most_recent_df['path'].tolist()
    is_most_recent_file = all_parsed_df['path'].isin(most_recent_parsed_df['path'])
    all_parsed_df['is_most_recent'] = is_most_recent_file
    if debug_print:
        print(f'len(all_parsed_df): {len(all_parsed_df)}, len(most_recent_parsed_df): {len(most_recent_parsed_df)}, np.sum(~is_most_recent_file): {np.sum(~is_most_recent_file)}')
    return all_parsed_df, all_parsed_df[~is_most_recent_file]



@function_attributes(short_name=None, tags=['MAIN', 'across_sessions'], input_requires=[], output_provides=[], uses=['find_csv_files', 'find_HDF5_files', 'find_most_recent_files', '_new_process_csv_files', '_common_cleanup_operations'], used_by=[], creation_date='2024-04-15 08:47', related_items=[])
def load_across_sessions_exported_files(cuttoff_date: Optional[datetime] = None, collected_outputs_directory: Optional[Path]=None, debug_print: bool = False, include_h5: bool = False, enabled_fat_time_bin_sizes: Optional[Sequence[float]] = None):
    """ Discovers all exported CSV files in collected_outputs, parses their filenames to determine the most recent one for each session, and builds joined dataframes from these values.
    
    #TODO 2024-10-23 05:12: - [ ] updated to use the modern `_new_process_csv_files`-based approach

    include_h5 (bool): If True, also discover/parse H5 export metadata (contents are still not loaded here). Default False to avoid scanning large H5 directories when only CSVs are needed.
    enabled_fat_time_bin_sizes (Optional[Sequence[float]]): If set, only FAT CSVs whose filename tbin matches one of these sizes are read/concatenated. None loads every cutoff-eligible FAT tbin. Non-FAT exports are not filtered.
    
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import load_across_sessions_exported_files
    final_sessions, sessions_t_delta_tuple, df_results, (most_recent_parsed_csv_files_df, all_parsed_csv_files_df, csv_files, csv_sessions), (most_recent_parsed_h5_files_df, all_parsed_h5_files_df, h5_files, h5_sessions), excluded_or_outdated_files_list = load_across_sessions_exported_files(collected_outputs_directory=collected_outputs_directory, cuttoff_date=cuttoff_date, debug_print=True)
    # final_sessions, sessions_t_delta_tuple, df_results, (parsed_csv_files_df, csv_files, csv_sessions), (parsed_h5_files_df, h5_files, h5_sessions), excluded_or_outdated_files_list = load_across_sessions_exported_files(cuttoff_date=cuttoff_date, debug_print=True)
    all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_MultiMeasure_laps_df, all_sessions_MultiMeasure_ripple_df, all_sessions_all_scores_ripple_df = df_results
    t_delta_df, t_delta_dict, (earliest_delta_aligned_t_start, latest_delta_aligned_t_end) = sessions_t_delta_tuple ## UNPACK

    """
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DecoderDecodedEpochsResult
    from neuropy.core.user_annotations import UserAnnotationsManager

    known_bad_sessions: List[IdentifyingContext] = UserAnnotationsManager.get_hardcoded_bad_sessions()
    # bad_session_df: pd.DataFrame = pd.DataFrame.from_records([v.to_dict() for v in known_bad_sessions], columns=['format_name', 'animal', 'exper_name', 'session_name'])
    # bad_session_df

    known_bad_session_strs = [str(v.get_description()) for v in known_bad_sessions]

    ## Load across session t_delta CSV, which contains the t_delta for each session:
    if collected_outputs_directory is None:
        known_collected_outputs_paths = [Path(v).resolve() for v in ['/Users/pho/data/collected_outputs',
                                                                    '/Volumes/SwapSSD/Data/collected_outputs', r"K:/scratch/collected_outputs", '/Users/pho/Dropbox (University of Michigan)/MED-DibaLabDropbox/Data/Pho/Outputs/output/collected_outputs', r'C:/Users/pho/repos/Spike3DWorkEnv/Spike3D/output/collected_outputs',
                                                                    '/home/halechr/cloud/turbo/Data/Output/collected_outputs',
                                                                    '/home/halechr/cloud/turbo/Pho/Output/collected_outputs',
                                                                    '/home/halechr/FastData/collected_outputs/',
                                                                    ]]
        collected_outputs_directory = find_first_extant_path(known_collected_outputs_paths)

    assert collected_outputs_directory.exists(), f"collected_outputs_directory: {collected_outputs_directory} does not exist! Is the right computer's config commented out above?"
    # fullwidth_path_widget(scripts_output_path, file_name_label='Scripts Output Path:')
    print(f'collected_outputs_directory: {collected_outputs_directory}')
    
    ## sessions' t_delta:
    # t_delta_csv_path = collected_outputs_directory.joinpath('../2024-01-18_GL_t_split_df.csv').resolve() # GL
    # t_delta_csv_path = collected_outputs_directory.joinpath('../2024-09-25_GL_t_split_df.csv').resolve()
    known_t_delta_csv_paths = [Path(v).resolve() for v in [collected_outputs_directory.joinpath('../2024-09-25_GL_t_split_df.csv'),
                                                            collected_outputs_directory.joinpath('2024-09-25_GL_t_split_df.csv').resolve(),
                                                            collected_outputs_directory.joinpath('../2024-01-18_GL_t_split_df.csv').resolve()
                                                            ]]
    t_delta_csv_path = find_first_extant_path(known_t_delta_csv_paths)

    # t_delta_csv_path = collected_outputs_directory.joinpath('../2024-09-25_GL_t_split_df.csv').resolve()

    Assert.path_exists(t_delta_csv_path)
    sessions_t_delta_tuple = build_session_t_delta(t_delta_csv_path=t_delta_csv_path)
    t_delta_df, t_delta_dict, (earliest_delta_aligned_t_start, latest_delta_aligned_t_end) = sessions_t_delta_tuple ## UNPACK
    # 
    

    ## Find the files:
    csv_files = find_csv_files(collected_outputs_directory)
    csv_sessions, most_recent_parsed_csv_files_df, all_parsed_csv_files_df  = find_most_recent_files(found_session_export_paths=csv_files, cuttoff_date=cuttoff_date) # #TODO 2024-09-27 02:01: - [ ] Note `csv_sessions` is unused, replaced by `parsed_csv_files_df`

    if include_h5:
        h5_files = find_HDF5_files(collected_outputs_directory)
        h5_sessions, most_recent_parsed_h5_files_df, all_parsed_h5_files_df = find_most_recent_files(found_session_export_paths=h5_files, cuttoff_date=cuttoff_date)
    else:
        ## Keep return-tuple shape stable without scanning/parsing H5 paths
        h5_files = []
        h5_sessions = {}
        _empty_parsed_h5_cols = ['export_datetime', 'session', 'custom_replay_name', 'file_type', 'decoding_time_bin_size_str', 'path', '_comparable_custom_replay_name']
        most_recent_parsed_h5_files_df = pd.DataFrame(columns=_empty_parsed_h5_cols)
        all_parsed_h5_files_df = pd.DataFrame(columns=_empty_parsed_h5_cols)

    ## OUTPUTS: (csv_files, csv_sessions), (h5_files, h5_sessions)

    # # #TODO 2024-03-02 12:12: - [ ] Could add weighted correlation if there is a dataframe for that and it's computed:
    # _df_raw_variable_names = ['simple_pf_pearson_merged_df', 'weighted_corr_merged_df']
    # _df_variables_names = ['laps_weighted_corr_merged_df', 'ripple_weighted_corr_merged_df', 'laps_simple_pf_pearson_merged_df', 'ripple_simple_pf_pearson_merged_df']

    # # # tbin_values_dict = {'laps': self.laps_decoding_time_bin_size, 'ripple': self.ripple_decoding_time_bin_size}
    # time_col_name_dict = {'laps': 'lap_start_t', 'ripple': 'ripple_start_t'} ## default should be 't_bin_center'

    # fold older files:
    # {'laps_marginals_df': 'lap_start_t', 'ripple_marginals_df': 'ripple_start_t', 'laps_time_bin_marginals_df':'t_bin_center', 'ripple_time_bin_marginals_df':'t_bin_center'}

    # csv_sessions
    # Extract each of the separate files from the sessions:

    # final_sessions: Dict[types.session_str, Dict[str, Path]] = {}
    if cuttoff_date is not None:
        final_sessions: Dict[types.session_str, Dict[str, Path]] = {session_str:{file_type:a_path for file_type, (a_path, an_decoding_time_bin_size_str, an_export_datetime) in session_dict.items() if (an_export_datetime >= cuttoff_date)}
                                                                                                for session_str, session_dict in csv_sessions.items() }
    else:
        # no cutoff recency date:
        final_sessions: Dict[types.session_str, Dict[str, Path]] = {session_str:{file_type:a_path for file_type, (a_path, an_decoding_time_bin_size_str, an_export_datetime) in session_dict.items()}
                                                                                                for session_str, session_dict in csv_sessions.items()}


    # 2024-10-23 - modern `_new_process_csv_files` method ________________________________________________________________ #
    all_session_experiment_experience_csv_path = find_first_extant_path(path_list=[Path("./EXTERNAL/sessions_experiment_datetime_df.csv").resolve(),
                                        Path("../sessions_experiment_datetime_df.csv").resolve(),
                                        # Path('EXTERNAL/PhoDibaPaper2024Book/data/wandb').resolve(),
                                        # Path('/Users/pho/repo/Pho Secondary Workspace/Spike3DEnv/Spike3DWorkEnv/Spike3D/EXTERNAL/PhoDibaPaper2024Book/data').resolve(),
        ])
        
    Assert.path_exists(all_session_experiment_experience_csv_path)
    ## NEW `parsed_csv_files_df1-based approach 2024-07-11 - 
    ## INPUTS: parsed_csv_files_df
    dict_results, df_results, excluded_or_outdated_files_list = _new_process_csv_files(parsed_csv_files_df=most_recent_parsed_csv_files_df, t_delta_dict=t_delta_dict, cuttoff_date=cuttoff_date, known_bad_session_strs=known_bad_session_strs, all_session_experiment_experience_csv_path=all_session_experiment_experience_csv_path, debug_print=False, enabled_fat_time_bin_sizes=enabled_fat_time_bin_sizes) # , known_bad_session_strs=known_bad_session_strs
    ## Drop per-session dict copies immediately — only concatenated dfs are needed here
    del dict_results
    (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df, all_sessions_merged_complete_epoch_stats_df, *final_sessions_loaded_extra_dfs_list) = df_results

    # Old (pre 2024-10-22) method ________________________________________________________________________________________ #
    ## Build across_sessions join dataframes:
    # Add 'epoch_idx' column for compatibility:
    if all_sessions_laps_df is not None:
        all_sessions_laps_df['epoch_idx'] = all_sessions_laps_df['lap_idx']
    if all_sessions_ripple_df is not None:
        all_sessions_ripple_df['epoch_idx'] = all_sessions_ripple_df['ripple_idx']


    # dfs_list = (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df)
    for a_df in df_results:
        if a_df is not None:
            if 'time_bin_size' not in a_df:
                print('Uh-oh! time_bin_size is missing! This must be old exports!')
                print(f'\tTry to determine the time_bin_size from the filenames: {csv_sessions}')
                raise DeprecationWarning('Uh-oh! time_bin_size is missing! This must be old exports!')
                raise NotImplementedError('NO LOONGER DOING THIS')
                ## manual correction UwU
                # time_bin_size: float = 0.025
                # print(f'WARNING! MANUAL OVERRIDE TIME BIN SIZE SET: time_bin_size = {time_bin_size}. Assigning to dataframes....')
                # a_df['time_bin_size'] = time_bin_size
            else:
                # Filter rows based on column: 'time_bin_size'
                a_df = a_df[a_df['time_bin_size'].notna()]
    
    df_results = [_common_cleanup_operations(a_df) for a_df in df_results]
    ## Unpack again:
    (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df, all_sessions_merged_complete_epoch_stats_df, *final_sessions_loaded_extra_dfs_list) = df_results

    all_sessions_MultiMeasure_laps_df: pd.DataFrame = DecoderDecodedEpochsResult.merge_decoded_epochs_result_dfs(all_sessions_simple_pearson_laps_df, all_sessions_wcorr_laps_df, should_drop_directional_columns=False, start_t_idx_name='delta_aligned_start_t')
    all_sessions_MultiMeasure_ripple_df: pd.DataFrame = DecoderDecodedEpochsResult.merge_decoded_epochs_result_dfs(all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_ripple_df, should_drop_directional_columns=False, start_t_idx_name='ripple_start_t')

    # all_sessions_laps_time_bin_df # 601845 rows × 9 column
    ## Re-pack
    # df_results = (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df)
    df_results = (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_MultiMeasure_laps_df, all_sessions_MultiMeasure_ripple_df, all_sessions_all_scores_ripple_df, all_sessions_merged_complete_epoch_stats_df, *final_sessions_loaded_extra_dfs_list)
    # t_delta_df, t_delta_dict, (earliest_delta_aligned_t_start, latest_delta_aligned_t_end) = sessions_t_delta_tuple ## UNPACK
    ## OUTPUTS: final_sessions: Dict[types.session_str, Dict[str, Path]], all_sessions_all_scores_ripple_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df
    # return final_sessions, (all_sessions_all_scores_ripple_df, all_sessions_MultiMeasure_laps_df, all_sessions_MultiMeasure_ripple_df), (csv_files, csv_sessions), (h5_files, h5_sessions)
    return final_sessions, sessions_t_delta_tuple, df_results, (most_recent_parsed_csv_files_df, all_parsed_csv_files_df, csv_files, csv_sessions), (most_recent_parsed_h5_files_df, all_parsed_h5_files_df, h5_files, h5_sessions), excluded_or_outdated_files_list



def try_convert_to_float(a_str: str, default_val: float = np.nan) -> float:
    """ allows trying to parse to a float, and fallsback to a default value if it fails.

    Accepts both seconds (`'0.025'`) and millisecond tokens (`'25ms'`, `'tbin_25ms'`).
    """
    try:
        return float(a_str)
    except Exception:
        pass
    try:
        from pyphoplacecellanalysis.General.Pipeline.NeuropyPipeline import parse_decoding_time_bin_size_str
        parsed = parse_decoding_time_bin_size_str(a_str)
        if parsed is not None:
            return parsed
    except Exception:
        pass
    return default_val
    
## INPUTS: an_active_df, all_sessions_all_scores_df, a_time_column_names = 'ripple_start_t'
@function_attributes(short_name=None, tags=['IMPORTANT', 'missing-columns'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-05-23 18:10', related_items=[])
def recover_user_annotation_and_is_valid_columns(an_active_df, all_sessions_all_scores_df, a_time_column_names:str='ripple_start_t'):
    """ Gets the proper 'is_user_annotated_epoch' and 'is_valid_epoch' columns for the epochs passed in 'an_active_df' evaluated with different time_bin_sizes
    Usage:
        from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import recover_user_annotation_and_is_valid_columns
        
        ## epoch-based ones:
        all_sessions_ripple_df = recover_user_annotation_and_is_valid_columns(all_sessions_ripple_df, all_sessions_all_scores_df=all_sessions_all_scores_df, a_time_column_names='ripple_start_t')
        all_sessions_ripple_df

        # ## can't do the time_bin ones yet because it doesn't have 'ripple_start_t' to match on:
        # an_active_df = all_sessions_ripple_time_bin_df
        # a_time_column_names = 'delta_aligned_start_t'
        # all_sessions_all_scores_df = all_sessions_all_scores_ripple_df
    """
    from neuropy.utils.misc import numpyify_array
    from neuropy.core.user_annotations import UserAnnotationsManager
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import TrackTemplates

    # ## METHOD 0:
    # annotations_man = UserAnnotationsManager()
    # user_annotations = annotations_man.get_user_annotations()

    # # [k.get_description(separator='|', subset_includelist=IdentifyingContext._get_session_context_keys()) for k, v in user_annotations.items()]

    # ## recover/build the annotation contexts to find the annotations:
    # recovered_session_contexts = [IdentifyingContext(**dict(zip(IdentifyingContext._get_session_context_keys(), k.split('_', maxsplit=3)))) for k in an_active_df.session_name.unique()]

    # epochs_name = 'ripple'

    # _out_any_good_selected_epoch_times = []

    # for a_ctxt in recovered_session_contexts:    
    #     loaded_selections_context_dict = {a_name:a_ctxt.adding_context_if_missing(display_fn_name='DecodedEpochSlices', epochs=epochs_name, decoder=a_name, user_annotation='selections') for a_name in ('long_LR','long_RL','short_LR','short_RL')}
    #     decoder_user_selected_epoch_times_dict = {a_name:numpyify_array(user_annotations.get(a_selections_ctx, [])) for a_name, a_selections_ctx in loaded_selections_context_dict.items()}
    #     _out_any_good_selected_epoch_times.extend(decoder_user_selected_epoch_times_dict.values())

    # # Find epochs that are present in any of the decoders:
    # concatenated_selected_epoch_times = np.concatenate([v for v in _out_any_good_selected_epoch_times if (np.size(v) > 0)], axis=0)
    # any_good_selected_epoch_times: NDArray = np.unique(concatenated_selected_epoch_times, axis=0) # drops duplicate rows (present in multiple decoders), and sorts them ascending
    # print(f'METHOD 0: any_good_selected_epoch_times: {np.shape(any_good_selected_epoch_times)}')

    # `is_user_annotated` ________________________________________________________________________________________________ #
    # did_update_user_annotation_col = DecoderDecodedEpochsResult.try_add_is_user_annotated_epoch_column(an_active_df, any_good_selected_epoch_times=any_good_selected_epoch_times, t_column_names=[a_time_column_names,])
    failed_to_find_columns = True
    
    if all_sessions_all_scores_df is not None:
        ## Option 2 - the `all_sessions_all_scores_ripple_df` df column-based approach. get only the valid rows from the `all_sessions_all_scores_ripple_df` df
        
        try:
            any_good_selected_epoch_times: NDArray = all_sessions_all_scores_df[all_sessions_all_scores_df['is_user_annotated_epoch']][['start', 'stop']].to_numpy()
            any_good_selected_epoch_times = np.unique(any_good_selected_epoch_times, axis=0) # drops duplicate rows (present in multiple decoders), and sorts them ascending
            # print(f'METHOD 1: any_good_selected_epoch_times: {np.shape(any_good_selected_epoch_times)}') # interesting: difference of 1: (436, 2) v. (435, 2) 

            did_update_user_annotation_col = DecoderDecodedEpochsResult.try_add_is_user_annotated_epoch_column(an_active_df, any_good_selected_epoch_times=any_good_selected_epoch_times, t_column_names=[a_time_column_names,])

            # `is_valid_epoch` ___________________________________________________________________________________________________ #
            # get only the valid rows from the `all_sessions_all_scores_ripple_df` df
            any_good_is_valid_epoch_times: NDArray = all_sessions_all_scores_df[all_sessions_all_scores_df['is_valid_epoch']][['start', 'stop']].to_numpy()
            any_good_is_valid_epoch_times = np.unique(any_good_is_valid_epoch_times, axis=0) # drops duplicate rows (present in multiple decoders), and sorts them ascending
            did_update_is_valid = DecoderDecodedEpochsResult.try_add_is_valid_epoch_column(an_active_df, any_good_selected_epoch_times=any_good_is_valid_epoch_times, t_column_names=[a_time_column_names,])
            
        except BaseException as err:
            print(f"failed to find proper 'is_user_annotated_epoch' and 'is_valid_epoch' columns for the epochs passed with error: {err}. Skipping.")
            failed_to_find_columns = True
            # raise err

    else:
        failed_to_find_columns = True

    if failed_to_find_columns:
        print(f'WARNING: no `all_sessions_all_scores_df` to get "is_valid_epoch" and "is_user_annotated_epoch" from!\n\tSetting "is_valid_epoch" all to True and "is_user_annotated_Epoch" all to False.')
        an_active_df['is_valid_epoch'] = True # all True
        an_active_df['is_user_annotated_epoch'] = False # all False

    ## OUTPUTS: an_active_df
    return an_active_df


@function_attributes(short_name=None, tags=[''], input_requires=[], output_provides=[], uses=[], used_by=['_new_process_csv_files'], creation_date='2024-11-05 05:13', related_items=[])
def _concat_all_dicts_to_dfs(final_sessions_loaded_laps_dict, final_sessions_loaded_ripple_dict, final_sessions_loaded_laps_time_bin_dict, final_sessions_loaded_ripple_time_bin_dict, final_sessions_loaded_simple_pearson_laps_dict, final_sessions_loaded_simple_pearson_ripple_dict,
                              final_sessions_loaded_laps_wcorr_dict, final_sessions_loaded_ripple_wcorr_dict, final_sessions_loaded_laps_all_scores_dict, final_sessions_loaded_ripple_all_scores_dict, final_sessions_loaded_merged_complete_epoch_stats_df_dict):
    """ 
    
    all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df = _concat_all_dicts_to_dfs(final_sessions_loaded_laps_dict, final_sessions_loaded_ripple_dict, final_sessions_loaded_laps_time_bin_dict, final_sessions_loaded_ripple_time_bin_dict, final_sessions_loaded_simple_pearson_laps_dict, final_sessions_loaded_simple_pearson_ripple_dict, final_sessions_loaded_laps_wcorr_dict, final_sessions_loaded_ripple_wcorr_dict, final_sessions_loaded_laps_all_scores_dict, final_sessions_loaded_ripple_all_scores_dict)
    all_sessions_ripple_df

    """
    ## Build across_sessions join dataframes:
    all_sessions_laps_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_laps_dict.values()), axis='index', ignore_index=True)
    all_sessions_ripple_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_ripple_dict.values()), axis='index', ignore_index=True)
    # Add 'epoch_idx' column for compatibility:
    if all_sessions_laps_df is not None:
        all_sessions_laps_df['epoch_idx'] = all_sessions_laps_df['lap_idx']
    if all_sessions_ripple_df is not None:
        all_sessions_ripple_df['epoch_idx'] = all_sessions_ripple_df['ripple_idx']

    # *_time_bin marginals:
    all_sessions_laps_time_bin_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_laps_time_bin_dict.values()), axis='index', ignore_index=True)
    all_sessions_ripple_time_bin_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_ripple_time_bin_dict.values()), axis='index', ignore_index=True)

    # NEW ________________________________________________________________________________________________________________ #
    all_sessions_simple_pearson_laps_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_simple_pearson_laps_dict.values()), axis='index', ignore_index=True)
    all_sessions_simple_pearson_ripple_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_simple_pearson_ripple_dict.values()), axis='index', ignore_index=True)

    if len(final_sessions_loaded_laps_wcorr_dict) > 0:
        all_sessions_wcorr_laps_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_laps_wcorr_dict.values()), axis='index', ignore_index=True)
    else:
        all_sessions_wcorr_laps_df = None # empty df would be better

    all_sessions_wcorr_ripple_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_ripple_wcorr_dict.values()), axis='index', ignore_index=True)

    # `*_all_scores_*`: __________________________________________________________________________________________________ #
    # test_df_list = list(final_sessions_loaded_ripple_all_scores_dict.values())
    # [np.shape(df) for df in test_df_list]
    # {k:np.shape(df) for k, df in final_sessions_loaded_ripple_all_scores_dict.items()}
    # all_sessions_all_score_laps_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_laps_all_scores_dict.values()), axis='index', ignore_index=True)
    all_sessions_all_scores_ripple_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_ripple_all_scores_dict.values()), axis='index', ignore_index=True)

    all_sessions_merged_complete_epoch_stats_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_merged_complete_epoch_stats_df_dict.values()), axis='index', ignore_index=True)

    # dfs_list = (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df)
    dfs_dict = dict(zip(('all_sessions_laps_df', 'all_sessions_ripple_df', 'all_sessions_laps_time_bin_df', 'all_sessions_ripple_time_bin_df'), (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df)))

    # for a_df in dfs_list:
    for a_df_name, a_df in dfs_dict.items():
        if a_df is not None:
            if 'time_bin_size' not in a_df:
                print(f'Uh-oh! time_bin_size is missing for "{a_df_name}"! This must be old exports!')
                # print(f'\tTry to determine the time_bin_size from the filenames: {csv_sessions}')
                ## manual correction UwU
                time_bin_size: float = 0.025
                print(f'\tWARNING! MANUAL OVERRIDE TIME BIN SIZE SET: time_bin_size = {time_bin_size}. Assigning to dataframes....')
                a_df['time_bin_size'] = time_bin_size
            else:
                # Filter rows based on column: 'time_bin_size'
                a_df = a_df[a_df['time_bin_size'].notna()]

    all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df = [_common_cleanup_operations(a_df) for a_df in (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df)]
    all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df = [_common_cleanup_operations(a_df) for a_df in (all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df)]

    # all_sessions_all_score_laps_df, all_sessions_all_scores_ripple_df = [_common_cleanup_operations(a_df) for a_df in (all_sessions_all_score_laps_df, all_sessions_all_scores_ripple_df)]
    # all_sessions_all_score_laps_df = _common_cleanup_operations(all_sessions_all_score_laps_df)
    all_sessions_all_scores_ripple_df = _common_cleanup_operations(all_sessions_all_scores_ripple_df)
    all_sessions_merged_complete_epoch_stats_df = _common_cleanup_operations(all_sessions_merged_complete_epoch_stats_df)

    all_sessions_simple_pearson_laps_df: pd.DataFrame = DecoderDecodedEpochsResult.merge_decoded_epochs_result_dfs(all_sessions_simple_pearson_laps_df, all_sessions_wcorr_laps_df, should_drop_directional_columns=False, start_t_idx_name='delta_aligned_start_t')
    all_sessions_simple_pearson_ripple_df: pd.DataFrame = DecoderDecodedEpochsResult.merge_decoded_epochs_result_dfs(all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_ripple_df, should_drop_directional_columns=False, start_t_idx_name='ripple_start_t')
    # all_sessions_laps_time_bin_df # 601845 rows × 9 column

    ## epoch-based ones:
    if all_sessions_ripple_df is not None:
        all_sessions_ripple_df = recover_user_annotation_and_is_valid_columns(all_sessions_ripple_df, all_sessions_all_scores_df=all_sessions_all_scores_ripple_df, a_time_column_names='ripple_start_t')

    return (
        all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df, all_sessions_merged_complete_epoch_stats_df
    )


def _concat_custom_dict_to_df(final_sessions_loaded_df_dict):
    """ 
    
    all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df = _concat_custom_dict_to_df(final_sessions_loaded_laps_dict, final_sessions_loaded_ripple_dict, final_sessions_loaded_laps_time_bin_dict, final_sessions_loaded_ripple_time_bin_dict, final_sessions_loaded_simple_pearson_laps_dict, final_sessions_loaded_simple_pearson_ripple_dict, final_sessions_loaded_laps_wcorr_dict, final_sessions_loaded_ripple_wcorr_dict, final_sessions_loaded_laps_all_scores_dict, final_sessions_loaded_ripple_all_scores_dict)
    all_sessions_ripple_df

    """
    all_sessions_df: pd.DataFrame = PandasHelpers.safe_concat(list(final_sessions_loaded_df_dict.values()), axis='index', ignore_index=True)

    # all_sessions_all_score_laps_df, all_sessions_all_scores_ripple_df = [_common_cleanup_operations(a_df) for a_df in (all_sessions_all_score_laps_df, all_sessions_all_scores_ripple_df)]
    # all_sessions_all_score_laps_df = _common_cleanup_operations(all_sessions_all_score_laps_df)
    all_sessions_df = _common_cleanup_operations(all_sessions_df)

    return (
        all_sessions_df
    )


def _subfn_new_df_process_and_load_exported_file(file_path, loaded_dict: Dict, session_name: str, curr_session_t_delta: float, time_key: Optional[str] = None, debug_print:bool=False, allow_CONCAT_to_existing: bool=False, **additional_columns) -> bool:
    try:
        # loaded_dict[session_name] = read_and_process_csv_file(file_path, session_name, curr_session_t_delta, time_key)
        df = pd.read_csv(file_path, na_values=['', 'nan', 'np.nan', '<NA>'], low_memory=False) # `low_memory=False` tells pandas to use more memory to correctly infer data types.
        df['session_name'] = session_name
        if (curr_session_t_delta is not None) and (time_key is not None) and (time_key in df.columns):
            df['delta_aligned_start_t'] = df[time_key] - curr_session_t_delta

        # loaded_dict_key = session_name # old way, session only
        loaded_dict_key = [session_name]
        for k, v in additional_columns.items():
            df[k] = v
            loaded_dict_key.append(str(v))

        loaded_dict_key = tuple(loaded_dict_key)

        ## update dict:
        if not allow_CONCAT_to_existing:
            loaded_dict[loaded_dict_key] = df ## it's being overwritten here
        else:
            ## concat to the existing one if it exists, otherwise set it
            if loaded_dict_key not in loaded_dict:
                loaded_dict[loaded_dict_key] = df ## set it
            else:
                ## get the extant one:
                exant_df = loaded_dict[loaded_dict_key]
                ## FAT concat is across time bins only: keep one already-loaded run per time_bin_size
                if ('time_bin_size' in df.columns) and ('time_bin_size' in exant_df.columns):
                    incoming_tbin_vals = pd.to_numeric(df['time_bin_size'], errors='coerce')
                    extant_tbin_vals = pd.to_numeric(exant_df['time_bin_size'], errors='coerce').to_numpy(dtype=float)
                    is_new_tbin_row = np.ones((len(df),), dtype=bool)
                    for incoming_tbin in incoming_tbin_vals.dropna().unique():
                        if np.any(np.isclose(extant_tbin_vals, float(incoming_tbin), rtol=0.0, atol=1e-9, equal_nan=False)):
                            is_new_tbin_row = np.logical_and(is_new_tbin_row, ~np.isclose(incoming_tbin_vals.to_numpy(dtype=float), float(incoming_tbin), rtol=0.0, atol=1e-9, equal_nan=False))
                    ## END for incoming_tbin in incoming_tbin_vals.dropna().unique()...

                    df = df.loc[is_new_tbin_row].copy()
                    if len(df) < 1:
                        return True
                loaded_dict[loaded_dict_key] = pd.concat((exant_df, df), axis='index', ignore_index=True)

        return True

    except Exception as e:
        if debug_print:
            print(f'session "{session_name}", file_path: "{file_path}" - did not fully work. (error "{e}". Skipping.')
        return False



@function_attributes(short_name=None, tags=['csv'], input_requires=[], output_provides=[], uses=['_new_df_process_and_load_exported_file', 'recover_user_annotation_and_is_valid_columns', '_concat_all_dicts_to_dfs', 'load_and_apply_session_experience_rank_csv'], used_by=[], creation_date='2024-07-11 17:11', related_items=[])
def _new_process_csv_files(parsed_csv_files_df: pd.DataFrame, t_delta_dict: Dict, cuttoff_date=None, known_bad_session_strs=[], all_session_experiment_experience_csv_path:Path=None, debug_print=False, enabled_fat_time_bin_sizes: Optional[Sequence[float]] = None):
    """  NEW `parsed_csv_files_df1-based approach 2024-07-11 
    # We now have the correct and parsed filepaths for each of the exported .csvs, now we need to actually load them and concatenate them toggether across sessions.
    # Extract each of the separate files from the sessions:

    
    DOCUMENTATION ON NaNs
    `*(ripple_marginals_df)_tbin-0.025.csv` - has the time_bin_size in the filename, but no 'time_bin_size' column 
    Conclusion, only look at the non-basic exported .CSVs, NOT `basic_marginals_file_types = ['laps_marginals_df', 'ripple_marginals_df', 'laps_time_bin_marginals_df', 'ripple_time_bin_marginals_df',]`
        - the basic ones don't have a `time_bin_size` column, and only seem to be exported for tbin=0.025 based on the filename. Strangely these basics values don't even seem to be computed for other time bins.
        - 
        
        - # strangely ripple_simple_pf_pearson_merged_df and ripple_all_scores_merged_df for the same session at the same time_bin_size can have different numbers of rows... I for sure don't get this. I'm guessing it has to do with NaNs or something?
        
        
    Usage:  
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import _new_process_csv_files
        ## NEW `parsed_csv_files_df1-based approach 2024-07-11 - 
        ## INPUTS: parsed_csv_files_df
        dict_results, df_results = _new_process_csv_files(parsed_csv_files_df=parsed_csv_files_df, t_delta_dict=t_delta_dict, cuttoff_date=cuttoff_date, known_bad_session_strs=known_bad_session_strs, debug_print=False) # , known_bad_session_strs=known_bad_session_strs
        (final_sessions_loaded_laps_dict, final_sessions_loaded_ripple_dict, final_sessions_loaded_laps_time_bin_dict, final_sessions_loaded_ripple_time_bin_dict, final_sessions_loaded_simple_pearson_laps_dict, final_sessions_loaded_simple_pearson_ripple_dict, final_sessions_loaded_laps_wcorr_dict, final_sessions_loaded_ripple_wcorr_dict, final_sessions_loaded_laps_all_scores_dict, final_sessions_loaded_ripple_all_scores_dict) = dict_results
        (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df) = df_results

    """
    # final_sessions: Dict[types.session_str, Dict[str, Path]] = {}
    final_sessions_loaded_laps_dict = {}
    final_sessions_loaded_ripple_dict = {}
    final_sessions_loaded_laps_time_bin_dict = {}
    final_sessions_loaded_ripple_time_bin_dict = {}

    final_sessions_loaded_simple_pearson_laps_dict = {}
    final_sessions_loaded_simple_pearson_ripple_dict = {}

    # stupid reudndant but compatible method
    final_sessions_loaded_laps_wcorr_dict = {}
    final_sessions_loaded_ripple_wcorr_dict = {}

    final_sessions_loaded_laps_all_scores_dict = {}
    final_sessions_loaded_ripple_all_scores_dict = {}
    final_sessions_loaded_merged_complete_epoch_stats_df_dict = {}
    

    final_sessions_loaded_extra_df_dict: Dict[str, Dict] = {'ripple_EpochScoreShuffle_df': {},
                                                            'ripple_WCorrShuffle_df': {},
                                                            'perfmnc_session': {},
                                                            'fig5_occupancy': {},
                                                            'fig5_time_bin_occupancy_contrib': {},
                                                            'train_test_pos_err': {},
                                                            'train_test_pos_err_agg': {},
                                                            'pbe_flickering_df': {},
                                                            'pbe_flickering_bouts_df': {},
                                           }
    final_sessions_loaded_extra_dfs: Dict[str, pd.DataFrame] = {'ripple_EpochScoreShuffle_df': None,
                                                                'ripple_WCorrShuffle_df': None,
                                                                'perfmnc_session': None,
                                                                'fig5_occupancy': None,
                                                                'fig5_time_bin_occupancy_contrib': None,
                                                                'train_test_pos_err': None,
                                                                'train_test_pos_err_agg': None,
                                                                'pbe_flickering_df': None,
                                                                'pbe_flickering_bouts_df': None,
                                      }
    
    basic_marginals_file_types = ['laps_marginals_df', 'ripple_marginals_df', 'laps_time_bin_marginals_df', 'ripple_time_bin_marginals_df',]
    extended_file_types_list = ['laps_simple_pf_pearson_merged_df', 'ripple_simple_pf_pearson_merged_df', 'laps_weighted_corr_merged_df', 'ripple_weighted_corr_merged_df', 'laps_all_scores_merged_df', 'ripple_all_scores_merged_df', 'merged_complete_epoch_stats_df']

    #TODO 2026-08-28 15:00: - [ ] Commented out because the file was missing, not sure what it does but `_callback_add_df_columns` seems to be used at least.
    # sessions_df, (experience_rank_map_dict, experience_orientation_rank_map_dict), _callback_add_df_columns = load_and_apply_session_experience_rank_csv("./data/sessions_experiment_datetime_df.csv")
    
    # Sort by columns: 'session' (ascending), 'custom_replay_name' (ascending) and 3 other columns
    parsed_csv_files_df = parsed_csv_files_df.sort_values(['session', 'file_type', 'custom_replay_name', 'decoding_time_bin_size_str', 'export_datetime'], ascending=[True, True, True, True, False]).reset_index(drop=True) # ensures all are sorted ascending except for export_datetime, which are sorted decending so the first value is the most recent.

    ## Prefer FAT over classic laps_time_bin_marginals_df for the same (session, custom_replay_name) key
    fat_session_replay_keys = set((str(a_row.session), a_row.custom_replay_name) for a_row in parsed_csv_files_df.itertuples(index=False) if a_row.file_type == 'FAT')

    excluded_or_outdated_files_list = []
    _enabled_fat_tbins = None if (enabled_fat_time_bin_sizes is None) else np.asarray(list(enabled_fat_time_bin_sizes), dtype=float)
    for index, row in parsed_csv_files_df.iterrows():
        session_str = str(row['session'])
        if session_str in known_bad_session_strs:
            if debug_print:
                print(f'Skipping "{session_str}" because it is in known_bad_session_strs.')
            excluded_or_outdated_files_list.append(row['path']) ## mark file for exclusion/removal
            continue
        
        custom_replay_name = row['custom_replay_name']
        file_type = row['file_type']
        decoding_time_bin_size_str = row['decoding_time_bin_size_str'] #TODO 2024-09-25 09:49: - [ ] Looks like `row['decoding_time_bin_size_str']` must be not set for the basic dataframes
    
        ## Setup:
        common_additional_columns_dict = {'custom_replay_name': custom_replay_name} # skip ['time_bin_size'] override for `common_additional_columns_dict`, so we can use it for 'laps_marginals_df', 'laps_time_bin_marginals_df', ... which already have good time_bin_size columns
        additional_columns_dict = deepcopy(common_additional_columns_dict)
        additional_columns_dict['time_bin_size'] = try_convert_to_float(decoding_time_bin_size_str, default_val=np.nan) #TODO 2024-10-24 18:53: - [ ] NaN time_bin_sizes can get introduced here, if the string can't be parsed into a float.

        export_datetime = row['export_datetime']
        if cuttoff_date is not None:
            if export_datetime < cuttoff_date:
                if debug_print:
                    print(f'Skipping "{session_str}" because export_datetime = "{export_datetime}" is less than cuttoff_date = "{cuttoff_date}".')
                excluded_or_outdated_files_list.append(row['path']) ## mark file for exclusion/removal
                continue

        if (file_type == 'FAT') and (_enabled_fat_tbins is not None):
            ## Skip unread FAT CSVs whose filename tbin is not in enabled_fat_time_bin_sizes (compare as float so '0.025' matches 0.025)
            _fat_tbin = try_convert_to_float(decoding_time_bin_size_str, default_val=np.nan)
            _is_enabled_fat_tbin = (not np.isnan(_fat_tbin)) and bool(np.any(np.isclose(_enabled_fat_tbins, float(_fat_tbin), rtol=0.0, atol=1e-9, equal_nan=False)))
            if not _is_enabled_fat_tbin:
                if debug_print:
                    print(f"Skipping FAT '{row['path']}' because decoding_time_bin_size_str='{decoding_time_bin_size_str}' is not in enabled_fat_time_bin_sizes={list(enabled_fat_time_bin_sizes)}.")
                excluded_or_outdated_files_list.append(row['path']) ## mark file for exclusion/removal
                continue
            
        path = Path(row['path']).resolve()
        assert path.exists()

        ## load the CSV
        session_name = str(session_str)  # Extract session name from the filename
        if debug_print:
            print(f'processing session_name: {session_name}')
        curr_session_t_delta = t_delta_dict.get(session_name, {}).get('t_delta', None)
        if curr_session_t_delta is None:
            if debug_print:
                print(f'WARN: curr_session_t_delta is None for session_str = "{session_str}"') # fails for 'kdiba_gor01_one_2006-6-09_1-22-43_None'

        
        
        # basic_marginals_file_types_dicts_list = [final_sessions_loaded_laps_dict, final_sessions_loaded_ripple_dict, final_sessions_loaded_laps_time_bin_dict, final_sessions_loaded_ripple_time_bin_dict]
        #TODO 2024-09-27 09:43: - [ ] the 4 basic marginals return two tuples ('session_id_str', 'custom_replay_name') while all the others return 3-tuples ('session_id_str', 'custom_replay_name', time_bin_size)
        ## Basic marginals: final_sessions_loaded_laps_dict, final_sessions_loaded_ripple_dict, final_sessions_loaded_laps_time_bin_dict, final_sessions_loaded_ripple_time_bin_dict
        _is_file_valid = True # shouldn't mark unknown files as invalid
        # extended_file_types_dicts_list = [final_sessions_loaded_simple_pearson_laps_dict, final_sessions_loaded_simple_pearson_ripple_dict, final_sessions_loaded_laps_wcorr_dict, final_sessions_loaded_ripple_wcorr_dict, final_sessions_loaded_laps_all_scores_dict, final_sessions_loaded_ripple_all_scores_dict, final_sessions_loaded_merged_complete_epoch_stats_df_dict]

        if file_type in basic_marginals_file_types:
            # # Invalid files will have the form:
            # ## 2024-10-24 19:42 - actually ANY tbin value is bad for these basic files.
            # known_bad_file_patterns = ["(ripple_marginals_df)_tbin-0.025.csv",
            #     "(ripple_time_bin_marginals_df)_tbin-0.025.csv",
            #     "(laps_time_bin_marginals_df)_tbin-0.25.csv",
            #     "(laps_marginals_df)_tbin-0.25.csv",
            # ]            
            file_name: str = Path(row['path']).stem
            if file_name.find('_tbin-') != -1:
                # found an invalid export from the old  `compute_and_export_marginals_dfs_completion_function`
                _is_file_valid = False
            
        if _is_file_valid:
            # Process each file type with its corresponding details
            if file_type == 'laps_marginals_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_laps_dict, session_name, curr_session_t_delta, time_key='lap_start_t', **common_additional_columns_dict)
            elif file_type == 'ripple_marginals_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_ripple_dict, session_name, curr_session_t_delta, time_key='ripple_start_t', **common_additional_columns_dict)
            elif file_type == 'laps_time_bin_marginals_df':
                if (session_name, custom_replay_name) in fat_session_replay_keys:
                    ## FAT covers this sink for the same key — skip classic time-bin marginals to avoid double-loading
                    if debug_print:
                        print(f'Skipping classic laps_time_bin_marginals_df for "{session_name}" / "{custom_replay_name}" because FAT is present.')
                    continue
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_laps_time_bin_dict, session_name, curr_session_t_delta, time_key='t_bin_center', **common_additional_columns_dict)
            elif file_type == 'ripple_time_bin_marginals_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_ripple_time_bin_dict, session_name, curr_session_t_delta, time_key='t_bin_center', **common_additional_columns_dict)
            elif file_type == 'laps_simple_pf_pearson_merged_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_simple_pearson_laps_dict, session_name, curr_session_t_delta, time_key='lap_start_t', **additional_columns_dict)
            elif file_type == 'ripple_simple_pf_pearson_merged_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_simple_pearson_ripple_dict, session_name, curr_session_t_delta, time_key='ripple_start_t', **additional_columns_dict)
            elif file_type == 'laps_weighted_corr_merged_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_laps_wcorr_dict, session_name, curr_session_t_delta, time_key='lap_start_t', **additional_columns_dict)
            elif file_type == 'ripple_weighted_corr_merged_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_ripple_wcorr_dict, session_name, curr_session_t_delta, time_key='ripple_start_t', **additional_columns_dict)
            elif file_type == 'laps_all_scores_merged_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_laps_all_scores_dict, session_name, curr_session_t_delta, time_key='lap_start_t', **additional_columns_dict)
            elif file_type == 'ripple_all_scores_merged_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_ripple_all_scores_dict, session_name, curr_session_t_delta, time_key='ripple_start_t', **additional_columns_dict)
            elif file_type == 'merged_complete_epoch_stats_df':
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_merged_complete_epoch_stats_df_dict, session_name, curr_session_t_delta, time_key='start', **additional_columns_dict)				
            elif file_type in extended_file_types_list:
                ## main extended check, tests against all the known filetypes in `extended_file_types_list` so we don't have to add a new `elif` case for each new filetype`
                _curr_dict = final_sessions_loaded_extra_df_dict[file_type]
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, _curr_dict, session_name, curr_session_t_delta, time_key='start', **additional_columns_dict)
                ## update when done:
                final_sessions_loaded_extra_df_dict[file_type] = _curr_dict      
            elif file_type in ('ripple_EpochScoreShuffle_df', 'ripple_WCorrShuffle_df'):
                _curr_dict = final_sessions_loaded_extra_df_dict[file_type]
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, _curr_dict, session_name, curr_session_t_delta, time_key='start', **additional_columns_dict)
                ## update when done:
                final_sessions_loaded_extra_df_dict[file_type] = _curr_dict
            elif file_type == 'ripple_EpochScoreShuffle_ByShuffle_df':
                pass ## per-shuffle nulls are not loaded in the paper pipeline
            elif file_type == 'perfmnc_session':
                _curr_dict = final_sessions_loaded_extra_df_dict[file_type]
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, _curr_dict, session_name, curr_session_t_delta, time_key=None, **additional_columns_dict)
                ## update when done:
                final_sessions_loaded_extra_df_dict[file_type] = _curr_dict
            elif file_type in ('train_test_pos_err', 'train_test_pos_err_agg'):
                ## held-out TrainTestSplit lap position error (KDIBA); detailed DF has epoch-center `t`, agg has no time column
                _curr_dict = final_sessions_loaded_extra_df_dict[file_type]
                _tt_time_key = 't' if (file_type == 'train_test_pos_err') else None
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, _curr_dict, session_name, curr_session_t_delta, time_key=_tt_time_key, **additional_columns_dict)
                final_sessions_loaded_extra_df_dict[file_type] = _curr_dict
            elif file_type in ('pbe_flickering_df', 'pbe_flickering_bouts_df'):
                ## within-PBE context flickering epoch/bout metrics; time_key='start' for delta_aligned_start_t / pre_post_delta_category
                _curr_dict = final_sessions_loaded_extra_df_dict[file_type]
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, _curr_dict, session_name, curr_session_t_delta, time_key='start', **additional_columns_dict)
                final_sessions_loaded_extra_df_dict[file_type] = _curr_dict
            elif file_type == 'FAT':
                # 2025-03-01 - a bulk export .CSV format where all results are stacked vertically and fields duplicated as needed (no attentioned paid to disk
                # Prefer FAT alone for this sink (classic laps_time_bin_marginals_df skipped above when FAT exists for the key)
                # Concat cutoff-eligible FAT files across decoding time bins; pre-cutoff rows are already skipped above
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, final_sessions_loaded_laps_time_bin_dict, session_name, curr_session_t_delta, time_key='t_bin_center', allow_CONCAT_to_existing=True, **common_additional_columns_dict)
            elif file_type == 'fig5_occupancy':
                ## long-form measured/decoded occupancy vectors (no epoch time column); concat across sessions into final_sessions_loaded_extra_dfs['fig5_occupancy']
                _curr_dict = final_sessions_loaded_extra_df_dict[file_type]
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, _curr_dict, session_name, curr_session_t_delta, time_key=None, **additional_columns_dict)
                final_sessions_loaded_extra_df_dict[file_type] = _curr_dict
            elif file_type == 'fig5_time_bin_occupancy_contrib':
                ## per-time-bin occupancy contributions (filterable; rebuilds fig5_occupancy via Figure5.time_bin_contrib_df_to_occupancy_long_df)
                _curr_dict = final_sessions_loaded_extra_df_dict[file_type]
                _is_file_valid = _subfn_new_df_process_and_load_exported_file(path, _curr_dict, session_name, curr_session_t_delta, time_key='t_bin_center', **additional_columns_dict)
                final_sessions_loaded_extra_df_dict[file_type] = _curr_dict
            else:
                print(f'WARN: File type "{file_type}" for filename "{path.name}" not implemented.')
                # _is_file_valid = False # shouldn't mark unknown files as invalid
                # File type neuron_replay_stats_df not implemented.
                # File type laps_marginals_df not implemented.
                # continue


        if (not _is_file_valid):
            excluded_or_outdated_files_list.append(row['path']) ## mark file for exclusion/removal
        else:
            if file_type in basic_marginals_file_types:
                if debug_print:
                    print(f'file_type: {file_type} -- "{path.name}" is valid and has been loaded.')
            # np.any([v[0] for k, v in final_sessions_loaded_laps_dict.items()])
            
    ## END for index, row in parsed_csv_files_df.iterrows()...
    if debug_print:
        print(f'done with main processing loop')
    ## Prefer ripple_EpochScoreShuffle_df; fill missing session keys from legacy ripple_WCorrShuffle_df
    epoch_score_shuffle_dict = final_sessions_loaded_extra_df_dict.get('ripple_EpochScoreShuffle_df', {})
    legacy_wcorr_shuffle_dict = final_sessions_loaded_extra_df_dict.get('ripple_WCorrShuffle_df', {})
    for a_loaded_dict_key, a_df in legacy_wcorr_shuffle_dict.items():
        if a_loaded_dict_key not in epoch_score_shuffle_dict:
            epoch_score_shuffle_dict[a_loaded_dict_key] = a_df
    ## END for a_loaded_dict_key, a_df in legacy_wcorr_shuffle_dict.items()....

    final_sessions_loaded_extra_df_dict['ripple_EpochScoreShuffle_df'] = epoch_score_shuffle_dict
    ## OUTPUTS: final_sessions_loaded_laps_dict, final_sessions_loaded_ripple_dict, final_sessions_loaded_laps_time_bin_dict, final_sessions_loaded_ripple_time_bin_dict, final_sessions_loaded_simple_pearson_laps_dict, final_sessions_loaded_simple_pearson_ripple_dict, final_sessions_loaded_laps_wcorr_dict, final_sessions_loaded_ripple_wcorr_dict, final_sessions_loaded_laps_all_scores_dict, final_sessions_loaded_ripple_all_scores_dict,
    # #TODO 2024-09-27 09:48: - [ ] ERROR: the basic dataframes are now missing their 'time_bin_size' columns somehow!!
    ## Build across_sessions join dataframes:
    all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df, all_sessions_merged_complete_epoch_stats_df = _concat_all_dicts_to_dfs(final_sessions_loaded_laps_dict, final_sessions_loaded_ripple_dict, final_sessions_loaded_laps_time_bin_dict, final_sessions_loaded_ripple_time_bin_dict,
                                                                                                                                                                                                                                                                                                                                                                   final_sessions_loaded_simple_pearson_laps_dict, final_sessions_loaded_simple_pearson_ripple_dict, final_sessions_loaded_laps_wcorr_dict, final_sessions_loaded_ripple_wcorr_dict, final_sessions_loaded_laps_all_scores_dict, final_sessions_loaded_ripple_all_scores_dict,
                                                                                                                                                                                                                                                                                                                                                                   final_sessions_loaded_merged_complete_epoch_stats_df_dict)
    

    # ==================================================================================================================== #
    # Update Metadata in each dataframe (`*df.attrs.*`)                                                                    #
    # ==================================================================================================================== #

    ## Set the metadata for the default-built dataframes as well:
    basic_marginals_file_types_dfs_list = [all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df]
    for file_type, v in zip(basic_marginals_file_types, basic_marginals_file_types_dfs_list):
        if v is not None:
            ## udpate the metadata:
            v.attrs.update(**dict(file_type=deepcopy(file_type)))
            

    extended_file_types_dfs_list = [all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, None, all_sessions_all_scores_ripple_df, all_sessions_merged_complete_epoch_stats_df]
    for file_type, v in zip(extended_file_types_list, extended_file_types_dfs_list):
        if v is not None:
            ## udpate the metadata:
            v.attrs.update(**dict(file_type=deepcopy(file_type)))


    final_sessions_loaded_extra_dfs = {}
    for file_type, v in final_sessions_loaded_extra_df_dict.items():
        # final_sessions_loaded_extra_dfs[k] = _concat_all_dicts_to_dfs(v)
        final_sessions_loaded_extra_dfs[file_type] = _concat_custom_dict_to_df(v)
        ## udpate the metadata:
        if final_sessions_loaded_extra_dfs[file_type] is not None:
            final_sessions_loaded_extra_dfs[file_type].attrs.update(**dict(file_type=deepcopy(file_type)))
        # final_sessions_loaded_extra_dfs[file_type].metadata = final_sessions_loaded_extra_dfs[file_type].get('metadata', {})
        # final_sessions_loaded_extra_dfs[file_type].metadata.update(**{'file_type': file_type, })
        

    final_sessions_loaded_extra_dfs_list = list(final_sessions_loaded_extra_dfs.values())

    ## Drop per-session dict copies after concat so peak RAM falls sooner (return empty shells to keep tuple shape)
    final_sessions_loaded_laps_dict.clear()
    final_sessions_loaded_ripple_dict.clear()
    final_sessions_loaded_laps_time_bin_dict.clear()
    final_sessions_loaded_ripple_time_bin_dict.clear()
    final_sessions_loaded_simple_pearson_laps_dict.clear()
    final_sessions_loaded_simple_pearson_ripple_dict.clear()
    final_sessions_loaded_laps_wcorr_dict.clear()
    final_sessions_loaded_ripple_wcorr_dict.clear()
    final_sessions_loaded_laps_all_scores_dict.clear()
    final_sessions_loaded_ripple_all_scores_dict.clear()
    final_sessions_loaded_merged_complete_epoch_stats_df_dict.clear()
    for _extra_dict in final_sessions_loaded_extra_df_dict.values():
        if isinstance(_extra_dict, dict):
            _extra_dict.clear()
    ## END for _extra_dict in final_sessions_loaded_extra_df_dict.values()...
    final_sessions_loaded_extra_df_dicts_list = list(final_sessions_loaded_extra_df_dict.values())
    
        
    ## #TODO 2024-09-25 09:42: - [X] FIXED: Unfortunately both `all_sessions_laps_*df` dataframes have all missing values for their ['time_bin_size'] column.
    ## - [X] FIXED: ALL of the 4 basic dataframes and their input dicts (for both laps and ripples) lack a valid time_bin_size, while all of the derived additional computation dfs have them.
     
    ## OUTPUTS: all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df
    try:
        if all_session_experiment_experience_csv_path is None:
            all_session_experiment_experience_csv_path = Path("./data/sessions_experiment_datetime_df.csv").resolve()
            Assert.path_exists(all_session_experiment_experience_csv_path)
        df_results = (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df, all_sessions_merged_complete_epoch_stats_df, *final_sessions_loaded_extra_dfs_list)
        sessions_df, (experience_rank_map_dict, experience_orientation_rank_map_dict), _callback_add_df_columns = load_and_apply_session_experience_rank_csv(all_session_experiment_experience_csv_path, session_uid_str_sep='_')
        # all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df = [_callback_add_df_columns(a_df, session_id_column_name='session_name') for a_df in (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df)]
        # df_results = [_callback_add_df_columns(a_df, session_id_column_name='session_name') for a_df in df_results if (a_df is not None)]
        df_results = [_callback_add_df_columns(a_df, session_id_column_name='session_name') if (a_df is not None) else None for a_df in df_results ]
        all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df, all_sessions_merged_complete_epoch_stats_df, *final_sessions_loaded_extra_dfs_list = df_results # unpack again
    except Exception as e:
        print(f'WARNING: failed to add the session_experience_rank CSV results to the dataframes. Failed with error: {e}. Skipping and continuing.') 
        # raise e
        
    return (
        (final_sessions_loaded_laps_dict, final_sessions_loaded_ripple_dict, final_sessions_loaded_laps_time_bin_dict, final_sessions_loaded_ripple_time_bin_dict, final_sessions_loaded_simple_pearson_laps_dict, final_sessions_loaded_simple_pearson_ripple_dict, final_sessions_loaded_laps_wcorr_dict, final_sessions_loaded_ripple_wcorr_dict, final_sessions_loaded_laps_all_scores_dict, final_sessions_loaded_ripple_all_scores_dict, final_sessions_loaded_merged_complete_epoch_stats_df_dict, *final_sessions_loaded_extra_df_dicts_list),
        (all_sessions_laps_df, all_sessions_ripple_df, all_sessions_laps_time_bin_df, all_sessions_ripple_time_bin_df, all_sessions_simple_pearson_laps_df, all_sessions_simple_pearson_ripple_df, all_sessions_wcorr_laps_df, all_sessions_wcorr_ripple_df, all_sessions_all_scores_ripple_df, all_sessions_merged_complete_epoch_stats_df, *final_sessions_loaded_extra_dfs_list),
        excluded_or_outdated_files_list,
    )



@metadata_attributes(short_name=None, tags=['archive', 'filesystem', 'greatlakes', 'useful', 'delete'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-01-01 00:00', related_items=[])
class OldFileArchiver:
    """ Cleans up and deletes old files and temporary pickles to recover disk space.
    
    """
    @function_attributes(short_name=None, tags=['archive', 'cleanup', 'filesystem'], input_requires=[], output_provides=[], uses=['parse_filename'], used_by=[], creation_date='2024-09-02 11:30', related_items=[])
    @classmethod
    def archive_old_files(cls, collected_outputs_directory: Path, excluded_or_outdated_files_list: List[Path], is_dry_run: bool=False, archive_start: Optional[datetime]=None, archive_end: Optional[datetime]=None):
        """ moves old files that didn't meet the inclusion criteria into an archive directory.

        Optional ``archive_start`` / ``archive_end`` filter by filename ``export_datetime`` (inclusive start, exclusive end).
        When either bound is set, unparsable filenames are skipped.

        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import OldFileArchiver
        archive_folder = OldFileArchiver.archive_old_files(collected_outputs_directory=collected_outputs_directory, excluded_or_outdated_files_list=excluded_or_outdated_files_list, is_dry_run=True, archive_start=datetime(2025, 1, 1), archive_end=datetime(2026, 6, 1))
        """
        ## INPUTS: collected_outputs_directory, excluded_or_outdated_files_list

        assert collected_outputs_directory.exists(), f"collected_outputs_directory: {collected_outputs_directory} does not exist! Is the right computer's config commented out above?"
        if (archive_start is not None) and (archive_end is not None):
            assert archive_start < archive_end, f"archive_start ({archive_start}) must be < archive_end ({archive_end})"
        # fullwidth_path_widget(scripts_output_path, file_name_label='Scripts Output Path:')
        print(f'collected_outputs_directory: "{collected_outputs_directory}"')
        print(f'\tarchive_start: {archive_start}  archive_end: {archive_end}')

        # Create a 'figures' subfolder if it doesn't exist
        archive_folder: Path = collected_outputs_directory.joinpath('OLD').resolve()
        archive_folder.mkdir(parents=False, exist_ok=True)
        assert archive_folder.exists()
        print(f'\tarchive_folder: "{archive_folder}"')


        def _subfn_export_datetime_in_range(a_path: Path) -> bool:
            """True if path should be archived under the optional start/end bounds."""
            if (archive_start is None) and (archive_end is None):
                return True
            export_datetime, *_ = parse_filename(a_path, should_print_unparsable_filenames=False, debug_print=False)
            if export_datetime is None:
                print(f'\tskipping unparsable path (date filter active): "{a_path}"')
                return False
            if (archive_start is not None) and (export_datetime < archive_start):
                return False
            if (archive_end is not None) and (export_datetime >= archive_end):
                return False
            return True


        n_input: int = len(excluded_or_outdated_files_list)
        filtered_files_list: List[Path] = [Path(p) for p in excluded_or_outdated_files_list if _subfn_export_datetime_in_range(Path(p))]
        n_skipped: int = n_input - len(filtered_files_list)
        print(f'\tarchive filter: keeping {len(filtered_files_list)} / {n_input} path(s) (skipped {n_skipped})')

        for a_file_path in filtered_files_list:
            ## move the file to the archive folder
            # a_file_path.stem
            print(f'moving "{a_file_path}" to "{archive_folder}"...')
            if (not is_dry_run):
                if not a_file_path.exists():
                    print(f'\tskipping missing file: "{a_file_path}"')
                    continue
                try:
                    shutil.move(a_file_path, archive_folder)
                except (FileNotFoundError, OSError) as e:
                    print(f'\tfailed to move "{a_file_path}" -> "{archive_folder}": {e}')
                    continue
        ## END for a_file_path in filtered_files_list...

        return archive_folder


    @function_attributes(short_name=None, tags=['archive', 'cleanup', 'collected_outputs', 'filesystem'], input_requires=[], output_provides=[], uses=['find_csv_files', 'find_HDF5_files', 'find_pkl_files', 'find_most_recent_files', 'archive_old_files'], used_by=[], creation_date='2026-11-10 00:00', related_items=[])
    @classmethod
    def cleanup_outdated_collected_outputs(cls, collected_outputs_directory: Path, *, include_csv: bool = True, include_h5: bool = True, include_pkl: bool = True, keep_n_most_recent: int = 1, is_dry_run: bool = True, debug_print: bool = False) -> Tuple[List[Path], Path]:
        """Keep the newest export(s) per logical group under ``collected_outputs``; archive older duplicates into ``OLD/``.

        Groups by ``(session, custom_replay_name, file_type, decoding_time_bin_size_str)`` via ``find_most_recent_files``.
        Unparsable filenames (copydict CSVs, filelists, etc.) are left alone. Scans the directory root only (non-recursive).

        Usage:
            outdated_paths, archive_folder = OldFileArchiver.cleanup_outdated_collected_outputs(collected_outputs_directory=collected_outputs_path, is_dry_run=True)
        """
        collected_outputs_directory = Path(collected_outputs_directory).resolve()
        assert collected_outputs_directory.exists(), f"collected_outputs_directory: {collected_outputs_directory} does not exist!"
        assert keep_n_most_recent >= 1, f"keep_n_most_recent must be >= 1, got {keep_n_most_recent}"
        archive_folder_name: str = 'OLD'


        def _subfn_collect_export_paths(directory: Path) -> List[Path]:
            found_paths: List[Path] = []
            if include_csv:
                found_paths.extend(find_csv_files(directory, recurrsive=False))
            if include_h5:
                found_paths.extend(find_HDF5_files(directory, recurrsive=False))
            if include_pkl:
                found_paths.extend(find_pkl_files(directory, recurrsive=False))
            ## END if include_*...
            found_paths = [p.resolve() for p in found_paths if (archive_folder_name not in p.parts) and p.is_file()]
            return list(dict.fromkeys(found_paths))


        found_paths: List[Path] = _subfn_collect_export_paths(collected_outputs_directory)
        print(f'cleanup_outdated_collected_outputs: scanning {len(found_paths)} file(s) under {collected_outputs_directory}')

        if len(found_paths) == 0:
            archive_folder = collected_outputs_directory.joinpath(archive_folder_name)
            print('No export files found; nothing to clean.')
            return [], archive_folder

        _, _most_recent_df, all_parsed_df = find_most_recent_files(found_session_export_paths=found_paths, cuttoff_date=None, debug_print=debug_print, should_print_unparsable_filenames=False, should_fallback_to_filesystem_modification_datetime=False)

        if (all_parsed_df is None) or (len(all_parsed_df) == 0):
            archive_folder = collected_outputs_directory.joinpath(archive_folder_name)
            print('No parsable collected_outputs export files found; nothing to clean.')
            return [], archive_folder

        group_cols = ['session', '_comparable_custom_replay_name', 'file_type', 'decoding_time_bin_size_str']
        sorted_df = all_parsed_df.copy()
        sorted_df[group_cols] = sorted_df[group_cols].fillna('')
        sorted_df = sorted_df.sort_values(group_cols + ['export_datetime'], ascending=[True, True, True, True, False]).reset_index(drop=True)
        sorted_df['_keep_rank'] = sorted_df.groupby(group_cols, dropna=False).cumcount()  # 0 = newest

        keep_mask = sorted_df['_keep_rank'] < keep_n_most_recent
        outdated_df = sorted_df.loc[~keep_mask]
        outdated_paths: List[Path] = [Path(p).resolve() for p in outdated_df['path'].tolist()]
        outdated_paths = [p for p in outdated_paths if p.exists()]
        print(f'keeping {int(keep_mask.sum())} / archiving {len(outdated_paths)} outdated version(s) (keep_n={keep_n_most_recent})')

        archive_folder = cls.archive_old_files(collected_outputs_directory=collected_outputs_directory, excluded_or_outdated_files_list=outdated_paths, is_dry_run=is_dry_run)
        return outdated_paths, archive_folder


    @function_attributes(short_name=None, tags=['filesystem', 'clean', 'delete', 'temporary'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-06 04:27', related_items=[])
    @classmethod
    def remove_backup_files_from_session_data_folders(cls, good_session_concrete_folders: List["ConcreteSessionFolder"],
                                                   always_delete_patterns=None, conditional_delete_patterns=None, conditional_delete_files_cutoff_date: Optional[datetime.datetime]=None, is_dryrun: bool = True, debug_print:bool=False,
                                                   session_rel_search_dir: Optional[str] = None):
        """ cleans up the temporary pickle files that are created during the session data loading process to recover space.
        
        cutoff_date: files older than this date will be removed regardless of whether they are temporary or not!!
            conditional_delete_files_cutoff_date = datetime(2023, 9, 1)  # Example cutoff date

        session_rel_search_dir: when None (default), scan each session's root and ``output/`` separately (legacy).
            When set (e.g. ``'output/'``, ``''``, ``'/'``), scan only the resolved folder under each session
            (same relative-path rules as ``AcrossSessionHelpers._copy_exported_files_from_session_folder_to_collected_outputs``).
        
        Usage:
            from pyphoplacecellanalysis.General.Batch.runBatch import ConcreteSessionFolder, BackupMethods
            from neuropy.core.user_annotations import UserAnnotationsManager

            
            included_session_contexts: List[IdentifyingContext] = UserAnnotationsManager.get_all_known_sessions()
            known_global_data_root_parent_paths = [Path('/Users/pho/data'), Path(r'/nfs/turbo/umms-kdiba/Data'), Path(r'/media/halechr/MAX/Data'), Path(r'W:/Data'), Path(r'/home/halechr/FastData'), Path(r'/Volumes/MoverNew/data')] # Path(r'/home/halechr/cloud/turbo/Data'), , Path(r'/nfs/turbo/umms-kdiba/Data'), Path(r'/home/halechr/turbo/Data'), 
            global_data_root_parent_path = find_first_extant_path(known_global_data_root_parent_paths)
            assert global_data_root_parent_path.exists(), f"global_data_root_parent_path: {global_data_root_parent_path} does not exist! Is the right computer's config commented out above?"
            print(f'global_data_root_parent_path: {global_data_root_parent_path}')
            good_session_concrete_folders = ConcreteSessionFolder.build_concrete_session_folders(global_data_root_parent_path, included_session_contexts)
            deleted_file_list = OldFileArchiver.remove_backup_files_from_session_data_folders(good_session_concrete_folders=good_session_concrete_folders, is_dryrun=True)
            deleted_file_list

            ## Custom conditional globs under session output/ only (mtime before cutoff):
            deleted_file_list = OldFileArchiver.remove_backup_files_from_session_data_folders(
                good_session_concrete_folders=good_session_concrete_folders,
                conditional_delete_patterns={'h5': '**/*.h5', 'csv': '**/*.csv', 'pkl': '**/*.pkl'},
                conditional_delete_files_cutoff_date=datetime(2026, 10, 29),
                session_rel_search_dir='output/',
                is_dryrun=True,
            )

        """	
        # a_folder = good_session_concrete_folders[0]
        # a_folder.session_pickle
        # backup-20240911134307-loadedSessPickle.pkl.bak'
        deleted_file_list = []

        # Convert cutoff_date to timestamp for comparison, if provided
        if conditional_delete_files_cutoff_date is not None:
            if conditional_delete_files_cutoff_date.tzinfo is None:
                # Assume local timezone if none provided
                cutoff_timestamp = conditional_delete_files_cutoff_date.timestamp()
            else:
                # Convert to UTC timestamp
                cutoff_timestamp = conditional_delete_files_cutoff_date.astimezone(datetime.timezone.utc).timestamp()
        else:
            cutoff_timestamp = None

        # Define patterns once (outside the per-session loop)
        if always_delete_patterns is None:
            always_delete_patterns = {
                '.pkltmp': '*.pkltmp',
                '.pkl.bak': '*.pkl.bak',
            }

        if conditional_delete_patterns is None:
            conditional_delete_patterns = {
                # '.pkl': '*.pkl',
                'pipeline.pkl': '*loadedSessPickle*.pkl',
                'global.pkl': '*global_computation_results*.pkl',
            }

        def _resolve_session_search_folder(session_path: Path, rel_search_dir: str) -> Path:
            """ '' / '.' / '/' → session root; otherwise join relative path under session.path """
            _rel = (rel_search_dir or '').strip().strip('/\\')
            if _rel in ('', '.'):
                return session_path
            return session_path.joinpath(_rel)


        def _search_folders_for_session(a_folder: "ConcreteSessionFolder") -> List[Path]:
            if session_rel_search_dir is None:
                return [a_folder.path, a_folder.output_folder]
            return [_resolve_session_search_folder(a_folder.path, session_rel_search_dir)]


        # Function to collect files based on patterns and cutoff_date
        def collect_files(folder: Path, patterns: dict, condition: str = 'always') -> List[Path]:
            """ captures debug_print, cutoff_timestamp from the outer function """
            files = []
            for desc, pattern in patterns.items():
                matched_files = list(folder.glob(pattern))
                if debug_print:
                    print(f'\tLooking for {desc} files with pattern "{pattern}": Found {len(matched_files)} files.')
                for file_path in matched_files:
                    if not file_path.is_file():
                        continue
                    if condition == 'conditional' and cutoff_timestamp is not None:
                        try:
                            file_mtime = file_path.stat().st_mtime
                        except OSError as e:
                            print(f'\t\tError accessing file "{file_path}": {e}')
                            continue
                        if file_mtime >= cutoff_timestamp:
                            if debug_print:
                                print(f'\t\tSkipping "{file_path.as_posix()}" (modified on {datetime.fromtimestamp(file_mtime)}) - newer than cutoff.')
                            continue
                    elif condition == 'conditional' and cutoff_timestamp is None:
                        # If conditional pattern but no cutoff_date provided, skip deletion
                        if debug_print:
                            print(f'\t\tNo cutoff_date provided. Skipping "{file_path.as_posix()}".')
                        continue
                    files.append(file_path)
                ## END for file_path in matched_files...
            ## END for desc, pattern in patterns.items()...
            return files


        for a_folder in good_session_concrete_folders:
            always_files: List[Path] = []
            conditional_files: List[Path] = []
            for search_folder in _search_folders_for_session(a_folder):
                if not search_folder.is_dir():
                    if debug_print:
                        print(f'\tSkipping missing search folder: {search_folder.as_posix()}')
                    continue
                always_files.extend(collect_files(search_folder, always_delete_patterns, condition='always'))
                conditional_files.extend(collect_files(search_folder, conditional_delete_patterns, condition='conditional'))
            ## END for search_folder in _search_folders_for_session(a_folder)...

            if debug_print:
                print(f'\t{a_folder.path.as_posix()}: {len(always_files)} always + {len(conditional_files)} conditional file(s) marked for deletion.')

            # Combine and dedupe (recursive ** globs / dual legacy search can hit the same path twice)
            all_files_to_delete = list(dict.fromkeys(always_files + conditional_files))

            for a_path in all_files_to_delete:
                print(f'\tDeleting "{a_path.as_posix()}"...')
                if not is_dryrun:
                    try:
                        a_path.unlink()
                        print(f'\t\tDeleted "{a_path.as_posix()}".')
                    except OSError as e:
                        print(f'\t\tFailed to delete "{a_path.as_posix()}": {e}')
                        continue
                deleted_file_list.append(a_path)
            ## END for a_path in all_files_to_delete...

            print(f'\tDone processing folder "{a_folder.path.as_posix()}".')
        ## END for a_folder in good_session_concrete_folders...

        print(f'Total files {"would be " if is_dryrun else ""}deleted: {len(deleted_file_list)}')
        return deleted_file_list


    @function_attributes(short_name=None, tags=['filesystem', 'clean', 'delete', 'archive', 'collected_outputs'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-12-23 00:00', related_items=['OldFileArchiver.remove_backup_files_from_session_data_folders'])
    @classmethod
    def remove_or_archive_old_files_from_output_folders(cls, output_folder_paths: Dict[str, Path], output_custom_file_globs_dict: Dict[str, Dict[str, str]], conditional_delete_files_cutoff_date: Optional[datetime.datetime]=None, output_rel_search_dir: Optional[Union[str, Dict[str, str]]]=None, is_dryrun: bool=True, archive: bool=False, debug_print: bool=False) -> List[Path]:
        """ Glob/mtime cleanup for shared Output folders (``collected_outputs``, ``gen_scripts``, ``collected_figures``).

        Matches session-folder cleanup: ``Path.glob(pattern)``, filesystem mtime vs cutoff, dry-run by default.
        ``archive=True`` moves matches into each folder's ``OLD/`` instead of unlinking. Paths under ``OLD/`` are skipped.

        Usage:
            selected_paths = OldFileArchiver.remove_or_archive_old_files_from_output_folders(
                output_folder_paths={'collected_outputs': collected_outputs_path, 'gen_scripts': scripts_output_path},
                output_custom_file_globs_dict={'collected_outputs': {'h5': '**/*.h5', 'pkl': '**/*.pkl'}, 'gen_scripts': {'py': '**/*.py'}},
                conditional_delete_files_cutoff_date=datetime(2026, 12, 23),
                is_dryrun=True,
            )
        """
        selected_file_list: List[Path] = []
        archive_folder_name: str = 'OLD'

        if conditional_delete_files_cutoff_date is not None:
            if conditional_delete_files_cutoff_date.tzinfo is None:
                cutoff_timestamp = conditional_delete_files_cutoff_date.timestamp()
            else:
                cutoff_timestamp = conditional_delete_files_cutoff_date.astimezone(datetime.timezone.utc).timestamp()
        else:
            cutoff_timestamp = None


        def _subfn_resolve_search_folder(folder_path: Path, rel_search_dir: Optional[str]) -> Path:
            """ None / '' / '.' / '/' → folder root; otherwise join relative path under folder_path """
            if rel_search_dir is None:
                return folder_path
            _rel = (rel_search_dir or '').strip().strip('/\\')
            if _rel in ('', '.'):
                return folder_path
            return folder_path.joinpath(_rel)


        def _subfn_rel_search_dir_for_folder(folder_name: str) -> Optional[str]:
            if output_rel_search_dir is None:
                return None
            if isinstance(output_rel_search_dir, dict):
                return output_rel_search_dir.get(folder_name)
            return output_rel_search_dir


        def _subfn_is_under_old(a_path: Path) -> bool:
            return archive_folder_name in a_path.parts


        def _subfn_collect_matching_files(search_folder: Path, patterns: Dict[str, str]) -> List[Path]:
            files: List[Path] = []
            for desc, pattern in patterns.items():
                matched_files = list(search_folder.glob(pattern))
                if debug_print:
                    print(f'\tLooking for {desc} files with pattern "{pattern}": Found {len(matched_files)} files.')
                for file_path in matched_files:
                    if (not file_path.is_file()) or _subfn_is_under_old(file_path):
                        continue
                    if cutoff_timestamp is None:
                        if debug_print:
                            print(f'\t\tNo cutoff_date provided. Skipping "{file_path.as_posix()}".')
                        continue
                    try:
                        file_mtime = file_path.stat().st_mtime
                    except OSError as e:
                        print(f'\t\tError accessing file "{file_path}": {e}')
                        continue
                    if file_mtime >= cutoff_timestamp:
                        if debug_print:
                            print(f'\t\tSkipping "{file_path.as_posix()}" (modified on {datetime.fromtimestamp(file_mtime)}) - newer than cutoff.')
                        continue
                    files.append(file_path)
                ## END for file_path in matched_files...
            ## END for desc, pattern in patterns.items()...
            return files


        def _subfn_archive_or_delete_file(a_path: Path, archive_folder: Path) -> bool:
            action_name: str = 'archive' if archive else 'delete'
            print(f'\t{"Would " if is_dryrun else ""}{action_name} "{a_path.as_posix()}"...')
            if is_dryrun:
                return True
            try:
                if archive:
                    dest_path: Path = archive_folder.joinpath(a_path.name)
                    shutil.move(str(a_path), str(dest_path))
                    print(f'\t\tArchived "{a_path.as_posix()}" -> "{dest_path.as_posix()}".')
                else:
                    a_path.unlink()
                    print(f'\t\tDeleted "{a_path.as_posix()}".')
                return True
            except OSError as e:
                print(f'\t\tFailed to {action_name} "{a_path.as_posix()}": {e}')
                return False


        for folder_name, folder_path in output_folder_paths.items():
            folder_path = Path(folder_path)
            patterns: Optional[Dict[str, str]] = output_custom_file_globs_dict.get(folder_name)
            if not patterns:
                raise ValueError(f'output_custom_file_globs_dict is missing globs for selected folder {folder_name!r}')
            search_folder: Path = _subfn_resolve_search_folder(folder_path, _subfn_rel_search_dir_for_folder(folder_name))
            print(f'cleaning output folder {folder_name!r}: {search_folder.as_posix()} (archive={archive}, dryrun={is_dryrun})')
            if not search_folder.is_dir():
                print(f'\tSkipping missing search folder: {search_folder.as_posix()}')
                continue

            matched_files: List[Path] = list(dict.fromkeys(_subfn_collect_matching_files(search_folder, patterns)))
            archive_folder: Path = folder_path.joinpath(archive_folder_name)
            if archive and (not is_dryrun) and (len(matched_files) > 0):
                archive_folder.mkdir(parents=False, exist_ok=True)

            for a_path in matched_files:
                if _subfn_archive_or_delete_file(a_path, archive_folder):
                    selected_file_list.append(a_path)
            ## END for a_path in matched_files...

            print(f'\tDone processing output folder "{folder_name}": {len(matched_files)} file(s).')
        ## END for folder_name, folder_path in output_folder_paths.items()...

        action_word: str = 'archived' if archive else 'deleted'
        print(f'Total Output-folder files {"would be " if is_dryrun else ""}{action_word}: {len(selected_file_list)}')
        return selected_file_list




# ==================================================================================================================== #
# Visualizations                                                                                                       #
# ==================================================================================================================== #

@metadata_attributes(short_name=None, tags=['across-session', 'visualizations', 'figure', 'output'], input_requires=[], output_provides=[], uses=['PaperFigureTwo'], used_by=[], creation_date='2023-07-21 00:00', related_items=[])
class AcrossSessionsVisualizations:
    """ 

    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsVisualizations
    publication_figures_output_parent_folder = Path('E:/Dropbox (Personal)/Active/Kamran Diba Lab/Pho-Kamran-Meetings/2025-06-06 - EXPORTS FOR PUBLICATION') # 'Figure 1 - Overview'
        
    """
    # 2023-07-21 - Across Sessions Aggregate Figure: __________________________________________________________________________________ #

    # _registered_output_files = {}
    _override_output_parent_path: Optional[Path] = None
    _fig_out_man: Optional[FileOutputManager] = None

    @classmethod
    def output_figure(cls, final_context: IdentifyingContext, fig, write_vector_format:bool=False, write_png:bool=False, write_svg:bool=True, debug_print=True, **kwargs):
        """ outputs the figure using the provided context, replacing the pipeline's curr_active_pipeline.output_figure(...) callback which isn't usually accessible for across session figures. """

        def register_output_file(output_path, output_metadata=None):
            """ registers a new output file for the pipeline """
            print(f'register_output_file(output_path: {output_path}, ...)')
            # registered_output_files[output_path] = output_metadata or {}

        if cls._override_output_parent_path is not None:
            Assert.path_exists(cls._override_output_parent_path)
            fig_out_man = FileOutputManager(figure_output_location=FigureOutputLocation.CUSTOM, context_to_path_mode=ContextToPathMode.GLOBAL_UNIQUE, override_output_parent_path=deepcopy(cls._override_output_parent_path))
        else:
            # no override path, use default
            fig_out_man = FileOutputManager(figure_output_location=FigureOutputLocation.DAILY_PROGRAMMATIC_OUTPUT_FOLDER, context_to_path_mode=ContextToPathMode.HIERARCHY_UNIQUE)
    
        cls._fig_out_man = fig_out_man
        
        active_out_figure_paths = build_and_write_to_file(fig, final_context, fig_out_man, write_vector_format=write_vector_format, write_png=write_png, write_svg=write_svg, register_output_file_fn=register_output_file, **kwargs)
        return active_out_figure_paths, final_context


    @classmethod
    def across_sessions_bar_graphs(cls, across_session_inst_fr_computation: InstantaneousSpikeRateGroupsComputation, num_sessions:int, save_figure=True, instantaneous_time_bin_size_seconds=0.003, include_non_XdC_cells_as_inset: bool = False, **kwargs):
        """ 2023-07-21 - Across Sessions Aggregate Figure - I know this is hacked-up to use `PaperFigureTwo`'s existing plotting machinery (which was made to plot a single session) to plot something it isn't supposed to.
        Aggregate across all of the sessions to build a new combined `InstantaneousSpikeRateGroupsComputation`, which can be used to plot the "PaperFigureTwo", bar plots for many sessions.
        
        
        Values come from:
            `self.computation_result.Fig2_Laps_FR`
            `self.computation_result.Fig2_Replay_FR`

        When `include_non_XdC_cells_as_inset=True`, also expects AnyC (non-XdC) data via
        `Fig2_Laps_AnyC_FR` / `Fig2_Replay_AnyC_FR` on the shell object, or live `AnyC_*` trends
        on `InstantaneousSpikeRateGroupsComputation`, plotted as a faint scatter series behind the main XdC bars.
            
        """

        # num_sessions = len(across_sessions_instantaneous_fr_dict)
        print(f'num_sessions: {num_sessions}')

        # Allow callers that only pass **fig2_kwargs to override the explicit default
        include_non_XdC_cells_as_inset = kwargs.pop('include_non_XdC_cells_as_inset', include_non_XdC_cells_as_inset)

        global_multi_session_context = IdentifyingContext(format_name='kdiba', num_sessions=num_sessions) # some global context across all of the sessions, not sure what to put here.

        # To correctly aggregate results across sessions, it only makes sense to combine entries at the `.cell_agg_inst_fr_list` variable and lower (as the number of cells can be added across sessions, treated as unique for each session).

        ## Display the aggregate across sessions:
        _out_aggregate_fig_2: PaperFigureTwo = PaperFigureTwo(instantaneous_time_bin_size_seconds=instantaneous_time_bin_size_seconds) # WARNING: we didn't save this info
        _out_aggregate_fig_2.computation_result = across_session_inst_fr_computation
        _out_aggregate_fig_2.active_identifying_session_ctx = across_session_inst_fr_computation.active_identifying_session_ctx
        # Set callback, the only self-specific property
        # _out_fig_2._pipeline_file_callback_fn = curr_active_pipeline.output_figure # lambda args, kwargs: self.write_to_file(args, kwargs, curr_active_pipeline)

        # registered_output_files = {}

        # Set callback, the only self-specific property
        _out_aggregate_fig_2._pipeline_file_callback_fn = cls.output_figure

        # Showing
        _fig_2_theta_out = None
        _fig_2_replay_out = None        
        _output_dict = {}
        matplotlib_configuration_update(is_interactive=True, backend='Qt5Agg')
        # Perform interactive Matplotlib operations with 'Qt5Agg' backend
        _fig_2_theta_out, _fig_2_replay_out = _out_aggregate_fig_2.display(active_context=global_multi_session_context, title_modifier_fn=lambda original_title: f"{original_title} ({num_sessions} sessions)", save_figure=save_figure, include_non_XdC_cells_as_inset=include_non_XdC_cells_as_inset, **kwargs)
        bar_graph_stats_str = None
        bar_graph_t_results = None
        if _fig_2_theta_out is not None:
            bar_graph_stats_str = _fig_2_theta_out.get('bar_graph_stats_str', None)
            bar_graph_t_results = _fig_2_theta_out.get('bar_graph_t_results', None)
        _output_dict.update({
            'theta': _fig_2_theta_out,
            'replay': _fig_2_replay_out,
            'bar_graph_stats_str': bar_graph_stats_str,
            'bar_graph_t_results': bar_graph_t_results,
        })
        if save_figure:
            # _out_aggregate_fig_2.perform_save(_fig_2_theta_out)
            print(f'save_figure()!')

        return global_multi_session_context, _out_aggregate_fig_2, _output_dict



    @classmethod
    def across_sessions_firing_rate_over_time_scatter_figure(cls, across_session_inst_fr_computation: Dict[IdentifyingContext, InstantaneousSpikeRateGroupsComputation], num_sessions:int, save_figure=True, instantaneous_time_bin_size_seconds=0.003, **kwargs):
        """ 2023-07-21 - Across Sessions Aggregate Figure - I know this is hacked-up to use `PaperFigureTwo`'s existing plotting machinery (which was made to plot a single session) to plot something it isn't supposed to.
        Aggregate across all of the sessions to build a new combined `InstantaneousSpikeRateGroupsComputation`, which can be used to plot the "PaperFigureTwo", bar plots for many sessions."""

        # num_sessions = len(across_sessions_instantaneous_fr_dict)
        print(f'num_sessions: {num_sessions}')

        global_multi_session_context = IdentifyingContext(format_name='kdiba', num_sessions=num_sessions) # some global context across all of the sessions, not sure what to put here.

        # To correctly aggregate results across sessions, it only makes sense to combine entries at the `.cell_agg_inst_fr_list` variable and lower (as the number of cells can be added across sessions, treated as unique for each session).

        ## Display the aggregate across sessions:
        _out_aggregate_fig_2 = PaperFigureTwo(instantaneous_time_bin_size_seconds=instantaneous_time_bin_size_seconds) # WARNING: we didn't save this info
        _out_aggregate_fig_2.computation_result = across_session_inst_fr_computation
        _out_aggregate_fig_2.active_identifying_session_ctx = across_session_inst_fr_computation.active_identifying_session_ctx
        # Set callback, the only self-specific property
        # _out_fig_2._pipeline_file_callback_fn = curr_active_pipeline.output_figure # lambda args, kwargs: self.write_to_file(args, kwargs, curr_active_pipeline)

        # registered_output_files = {}

        # Set callback, the only self-specific property
        _out_aggregate_fig_2._pipeline_file_callback_fn = cls.output_figure

        # Showing
        _fig_2_theta_out = None
        _fig_2_replay_out = None        
        _output_dict = {}
        matplotlib_configuration_update(is_interactive=True, backend='Qt5Agg')
        # Perform interactive Matplotlib operations with 'Qt5Agg' backend
        _fig_2_theta_out, _fig_2_replay_out = _out_aggregate_fig_2.display(active_context=global_multi_session_context, title_modifier_fn=lambda original_title: f"{original_title} ({num_sessions} sessions)", save_figure=save_figure, **kwargs)
        _output_dict.update( {'theta': _fig_2_theta_out, 'replay': _fig_2_replay_out})
        if save_figure:
            # _out_aggregate_fig_2.perform_save(_fig_2_theta_out)
            print(f'save_figure()!')

        return global_multi_session_context, _out_aggregate_fig_2, _output_dict
    


    @classmethod
    @function_attributes(short_name=None, tags=['across-session', 'figure', 'matplotlib', 'publication', 'figure-3'], input_requires=[], output_provides=[], uses=['_plot_long_short_firing_rate_indicies', '_plot_diagonal_firing_rate_index_histogram'], used_by=[], creation_date='2023-08-24 00:00', related_items=[])
    def across_sessions_firing_rate_index_figure(cls, long_short_fr_indicies_analysis_results: pd.DataFrame, num_sessions:int, save_figure=True, include_axes_lines:bool=True, **kwargs):
        """ 2023-08-24 - Across Sessions Aggregate Figure - Supposed to be the equivalent for Figure 3.

        Uses: 'active_set_membership_from_user_annotations' to color points
        `export_diagonal_histogram_svg=True` (default) writes the top-right y=x residual histogram as a separate SVG when `save_figure=True` and omits it from the main figure so it is not drawn twice. Override size with `diagonal_histogram_figsize`.
        

        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionTables
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsVisualizations

            neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table = AcrossSessionTables.build_all_known_tables(included_session_contexts, included_h5_paths, should_restore_native_column_types=True)
            matplotlib_configuration_update(is_interactive=True, backend='Qt5Agg')
            graphics_output_dict = AcrossSessionsVisualizations.across_sessions_firing_rate_index_figure(long_short_fr_indicies_analysis_results=long_short_fr_indicies_analysis_table, num_sessions=num_sessions)


        """
        # _out2 = curr_active_pipeline.display('_display_long_and_short_firing_rate_replays_v_laps', curr_active_pipeline.get_session_context(), defer_render=defer_render, save_figure=save_figure)
        from neuropy.utils.result_context import DisplaySpecifyingIdentifyingContext
        from pyphoplacecellanalysis.General.Pipeline.Stages.DisplayFunctions.MultiContextComparingDisplayFunctions.LongShortTrackComparingDisplayFunctions import _plot_long_short_firing_rate_indicies, _plot_diagonal_firing_rate_index_histogram

        save_figure_kwargs = dict(write_vector_format=kwargs.pop('write_vector_format', False), write_svg=kwargs.pop('write_svg', True), write_png=kwargs.pop('write_png', True)) | pop_dict_subset(kwargs, ['bbox_inches', 'pad_inches'])
        export_diagonal_histogram_svg: bool = bool(kwargs.pop('export_diagonal_histogram_svg', True))
        diagonal_histogram_figsize = kwargs.pop('diagonal_histogram_figsize', None)
        if export_diagonal_histogram_svg:
            kwargs['enable_diagonal_histogram'] = False # draw it only on the separate SVG, not on the main figure

        # Plot long|short firing rate index:
        x_frs_index, y_frs_index = long_short_fr_indicies_analysis_results['x_frs_index'], long_short_fr_indicies_analysis_results['y_frs_index'] # use the all_results_dict as the computed data value
        x_frs_index = x_frs_index.set_axis(long_short_fr_indicies_analysis_results['neuron_uid']) # use neuron unique ID as index
        y_frs_index = y_frs_index.set_axis(long_short_fr_indicies_analysis_results['neuron_uid']) # use neuron unique ID as index


        # get number of points above vs. below the diagnonal
        is_above_diagonal = (y_frs_index > x_frs_index)
        num_above_diagonal = np.sum(is_above_diagonal)
        is_below_count = np.sum(y_frs_index < x_frs_index)
        total_num_points: int = np.shape(y_frs_index)[0]
        percent_below_diagonal = float(is_below_count) / float(total_num_points)
        percent_above_diagonal = float(num_above_diagonal) / float(total_num_points)
        
        print(f'num_above_diagonal/total_num_points: {num_above_diagonal}/{total_num_points}')
        print(f'percent_below_diagonal: {percent_below_diagonal * 100}%')
        print(f'percent_above_diagonal: {percent_above_diagonal * 100}%')
        

        # active_context = long_short_fr_indicies_analysis_results['active_context']
        global_multi_session_context = IdentifyingContext(format_name='kdiba', num_sessions=num_sessions) # some global context across all of the sessions, not sure what to put here.
        active_context = global_multi_session_context
        final_context = active_context.adding_context('display_fn', display_fn_name='across_sessions_firing_rate_index')
        final_context = DisplaySpecifyingIdentifyingContext.init_from_context(final_context, display_dict={})

        scatter_plot_kwargs = dict(zorder=5)
        scatter_plot_kwargs['point_colors'] = '#33333333'
        scatter_plot_kwargs['edgecolors'] =  ["#33333300"] * total_num_points
        
        ## 2025-07-25 - More advanced point coloring based on place cell and exclusivity/dominance status:
        long_short_fr_indicies_analysis_results['point_colors'] = "#33333333"
        long_short_fr_indicies_analysis_results['edgecolors'] = "#33333300"
        
        if 'has_pf_color' in long_short_fr_indicies_analysis_results:
            long_short_fr_indicies_analysis_results.loc['edgecolors', long_short_fr_indicies_analysis_results['has_pf_color']] = "#7E7E7E" #.to_list() # edgecolors=(r, g, b, 1)


        # ## Place field status - affects ['point_colors']
        # if ('has_long_pf' in long_short_fr_indicies_analysis_results) and ('has_short_pf' in long_short_fr_indicies_analysis_results):
        #     long_short_fr_indicies_analysis_results['has_both_pf'] = np.logical_and(long_short_fr_indicies_analysis_results['has_long_pf'], long_short_fr_indicies_analysis_results['has_short_pf'])
        #     long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['has_long_pf'], 'point_colors'] = "#FF0000A6"
        #     long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['has_short_pf'], 'point_colors'] = '#0000FFA6'
        #     long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['has_both_pf'], 'point_colors'] = "#FF00DDA6" ## override with purple for cells that have both

        # if 'active_set_membership' in long_short_fr_indicies_analysis_results:
        #     ## active_set_membership variable:
        #     # long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['active_set_membership'], 'point_colors'] = "#FF00DDA6" ## override with purple for cells that have both
        #     long_short_fr_indicies_analysis_results.loc[(long_short_fr_indicies_analysis_results['active_set_membership'] == 'LxC'), 'edgecolors'] = '#FF0000'
        #     long_short_fr_indicies_analysis_results.loc[(long_short_fr_indicies_analysis_results['active_set_membership'] == 'SxC'), 'edgecolors'] = '#0000FF'

        ## eXclusivity/dominant cell status - affects ['edgecolors']
        # if 'is_refined_LxC' in long_short_fr_indicies_analysis_results:
        #     long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['is_refined_LxC'], 'edgecolors'] = '#FF0000' #.to_list() # edgecolors=(r, g, b, 1)
        # if 'is_n_spikes_LxC' in long_short_fr_indicies_analysis_results:
        #     long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['is_n_spikes_LxC'], 'edgecolors'] = "#E20000" #.to_list() # edgecolors=(r, g, b, 1)
        # if 'is_fr_Hz_LxC' in long_short_fr_indicies_analysis_results:
        #     long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['is_fr_Hz_LxC'], 'edgecolors'] = "#9C0000" #.to_list() # edgecolors=(r, g, b, 1)
        # if 'stability_class' in long_short_fr_indicies_analysis_results:
        #     long_short_fr_indicies_analysis_results.loc[(long_short_fr_indicies_analysis_results['stability_class'] == 'disappearing'), 'edgecolors'] = "#0000B3" #.to_list() # edgecolors=(r, g, b, 1)   
        if 'active_set_membership_from_user_annotations' in long_short_fr_indicies_analysis_results:
            long_short_fr_indicies_analysis_results.loc[(long_short_fr_indicies_analysis_results['active_set_membership_from_user_annotations'] == 'LxC'), 'edgecolors'] = "#0000B3" #.to_list() # edgecolors=(r, g, b, 1)
       

        # if 'is_refined_SxC' in long_short_fr_indicies_analysis_results:
        #     long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['is_refined_SxC'], 'edgecolors'] = '#0000FF' #.to_list() # edgecolors=(r, g, b, 1)
        # if 'is_n_spikes_SxC' in long_short_fr_indicies_analysis_results:
        #     long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['is_n_spikes_SxC'], 'edgecolors'] = '#0000E2' #.to_list() # edgecolors=(r, g, b, 1)
        # if 'is_fr_Hz_SxC' in long_short_fr_indicies_analysis_results:
        #     long_short_fr_indicies_analysis_results.loc[long_short_fr_indicies_analysis_results['is_fr_Hz_SxC'], 'edgecolors'] = "#0000B3" #.to_list() # edgecolors=(r, g, b, 1)
        # if 'stability_class' in long_short_fr_indicies_analysis_results:
        #     long_short_fr_indicies_analysis_results.loc[(long_short_fr_indicies_analysis_results['stability_class'] == 'appearing'), 'edgecolors'] = "#9C0000" #.to_list() # edgecolors=(r, g, b, 1)                 
        if 'active_set_membership_from_user_annotations' in long_short_fr_indicies_analysis_results:
            long_short_fr_indicies_analysis_results.loc[(long_short_fr_indicies_analysis_results['active_set_membership_from_user_annotations'] == 'SxC'), 'edgecolors'] = "#9C0000" #.to_list() # edgecolors=(r, g, b, 1)


        scatter_plot_kwargs['point_colors'] = long_short_fr_indicies_analysis_results['point_colors'].to_numpy()
        scatter_plot_kwargs['edgecolors'] = long_short_fr_indicies_analysis_results['edgecolors'].to_numpy()


        _plot_long_short_firing_rate_indicies_kwargs = override_dict(dict(debug_print=True, is_centered=False, enable_hover_labels=False, enable_tiny_point_labels=False, facecolor='w', include_axes_lines=include_axes_lines), kwargs) | kwargs
        prepare_for_publication: bool = bool(_plot_long_short_firing_rate_indicies_kwargs.get('prepare_for_publication', False))
        _pub_rc = PhoPublicationFigureHelper.rc_context_kwargs(prepare_for_publication=True) if prepare_for_publication else {}

        with mpl.rc_context(_pub_rc):
            fig, ax, scatter_plot = _plot_long_short_firing_rate_indicies(x_frs_index, y_frs_index, final_context, **_plot_long_short_firing_rate_indicies_kwargs, **scatter_plot_kwargs) #, **kwargs  markeredgewidth=1.5,

            diag_fig = None
            diag_ax = None
            if export_diagonal_histogram_svg and save_figure:
                if diagonal_histogram_figsize is None:
                    _main_figsize = kwargs.get('figsize', fig.get_size_inches())
                    diagonal_histogram_figsize = (float(_main_figsize[0]) / 8.0, float(_main_figsize[1]) / 8.0)
                diag_fig, diag_ax = _plot_diagonal_firing_rate_index_histogram(x_frs_index, y_frs_index, final_context, figsize=diagonal_histogram_figsize)
            
            def _perform_write_to_file_callback():
                active_out_figure_path, *args_L = cls.output_figure(final_context, fig, **save_figure_kwargs)
                saved_paths = list(active_out_figure_path or [])
                if export_diagonal_histogram_svg and (diag_fig is not None):
                    diag_context = final_context.overwriting_context(display_fn_name='across_sessions_firing_rate_index_diagonal_histogram')
                    diag_save_kwargs = dict(write_svg=True, write_png=False, write_vector_format=False, bbox_inches=save_figure_kwargs.get('bbox_inches', 'tight'), pad_inches=save_figure_kwargs.get('pad_inches', 0))
                    diag_paths, *_ = cls.output_figure(diag_context, diag_fig, **diag_save_kwargs)
                    saved_paths.extend(list(diag_paths or []))
                return (saved_paths,)

            if save_figure:
                active_out_figure_paths = _perform_write_to_file_callback()
            else:
                active_out_figure_paths = []
        ## END with mpl.rc_context(_pub_rc)...

        out_figures = (fig,) + ((diag_fig,) if diag_fig is not None else ())
        out_axes = tuple(fig.axes) + ((diag_ax,) if diag_ax is not None else ())
        graphics_output_dict = MatplotlibRenderPlots(name='across_sessions_firing_rate_index_figure', figures=out_figures, axes=out_axes, plot_data={'scatter_plot': scatter_plot, 'diagonal_histogram_fig': diag_fig, 'diagonal_histogram_ax': diag_ax}, context=final_context, saved_figures=active_out_figure_paths)
        # graphics_output_dict['plot_data'] = {'sort_indicies': (long_sort_ind, short_sort_ind), 'colors':(long_neurons_colors_array, short_neurons_colors_array)}
        return graphics_output_dict


    @classmethod
    @function_attributes(short_name=None, tags=['across-session', 'figure', 'matplotlib', 'figure-3'], input_requires=[], output_provides=[], uses=['_plot_single_track_firing_rate_compare'], used_by=[], creation_date='2023-08-24 00:00', related_items=[])
    def across_sessions_long_and_short_firing_rate_replays_v_laps_figure(cls, neuron_replay_stats_table: pd.DataFrame, num_sessions:int, save_figure=True, prepare_for_publication: bool = False, long_col_names:List[str]=['long_non_replay_mean', 'long_replay_mean'],
                                                                         short_col_names:List[str]=['short_non_replay_mean', 'short_replay_mean'], **kwargs):
        """ 2023-08-24 - Across Sessions Aggregate Figure - Supposed to be the equivalent for Figure 3.

        Uses: 'active_set_membership_from_user_annotations' to color LxC/SxC (LdC/SdC) point edges like across_sessions_firing_rate_index_figure

        Based off of `pyphoplacecellanalysis.General.Pipeline.Stages.DisplayFunctions.MultiContextComparingDisplayFunctions.LongShortTrackComparingDisplayFunctions._plot_session_long_short_track_firing_rate_figures`


        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionTables
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsVisualizations

            neuron_identities_table, long_short_fr_indicies_analysis_table, neuron_replay_stats_table = AcrossSessionTables.build_all_known_tables(included_session_contexts, included_h5_paths, should_restore_native_column_types=True)
            matplotlib_configuration_update(is_interactive=True, backend='Qt5Agg')
            graphics_output_dict = AcrossSessionsVisualizations.across_sessions_long_and_short_firing_rate_replays_v_laps_figure(neuron_replay_stats_table=neuron_replay_stats_table, num_sessions=num_sessions)


        """

        from neuropy.utils.matplotlib_helpers import fit_both_axes
        from pyphoplacecellanalysis.General.Pipeline.Stages.DisplayFunctions.MultiContextComparingDisplayFunctions.LongShortTrackComparingDisplayFunctions import _plot_single_track_firing_rate_compare

        save_figure_kwargs = dict(write_vector_format=kwargs.pop('write_vector_format', False), write_svg=kwargs.pop('write_svg', True), write_png=kwargs.pop('write_png', False), bbox_inches=kwargs.pop('bbox_inches', 'tight'), pad_inches=kwargs.pop('pad_inches', 0))
        pop_dict_subset(kwargs, ['export_diagonal_histogram_svg', 'diagonal_histogram_figsize']) # scatter-only figure; ignore Fig3 index-histogram export kwargs
        
        global_multi_session_context = IdentifyingContext(format_name='kdiba', num_sessions=num_sessions) # some global context across all of the sessions, not sure what to put here.
        active_context = global_multi_session_context
        final_context = active_context.adding_context('display_fn', display_fn_name='plot_single_track_firing_rate_compare')

        # (fig_L, ax_L, active_display_context_L), (fig_S, ax_S, active_display_context_S), _perform_write_to_file_callback = _plot_session_long_short_track_firing_rate_figures(owning_pipeline_reference, jonathan_firing_rate_analysis_result, defer_render=defer_render)

        common_scatter_kwargs = dict(point_colors='#33333333', defer_render=True) | kwargs
        
        _pub_rc = PhoPublicationFigureHelper.rc_context_kwargs(prepare_for_publication=True) if prepare_for_publication else {}
        with mpl.rc_context(_pub_rc):
            ## Long Track Replay|Laps FR Figure
            neuron_replay_stats_df = neuron_replay_stats_table.dropna(subset=long_col_names, inplace=False).copy()
            # same defaults/colors as across_sessions_firing_rate_index_figure (LdC/SdC = LxC/SxC edge emphasis)
            neuron_replay_stats_df['point_colors'] = '#33333333'
            neuron_replay_stats_df['edgecolors'] = '#33333300'
            if 'active_set_membership_from_user_annotations' in neuron_replay_stats_df:
                neuron_replay_stats_df.loc[neuron_replay_stats_df['active_set_membership_from_user_annotations'] == 'LxC', 'edgecolors'] = '#0000B3'
                neuron_replay_stats_df.loc[neuron_replay_stats_df['active_set_membership_from_user_annotations'] == 'SxC', 'edgecolors'] = '#9C0000'
            track_scatter_kwargs = common_scatter_kwargs | dict(point_colors=neuron_replay_stats_df['point_colors'].to_numpy(), edgecolors=neuron_replay_stats_df['edgecolors'].to_numpy(), zorder=5)
            x_frs = {k:v for k,v in neuron_replay_stats_df[long_col_names[0]].items()} 
            y_frs = {k:v for k,v in neuron_replay_stats_df[long_col_names[1]].items()}
            fig_L, ax_L, active_display_context_L = _plot_single_track_firing_rate_compare(x_frs, y_frs, active_context=final_context.adding_context_if_missing(filter_name='long'), prepare_for_publication=prepare_for_publication, **track_scatter_kwargs)

            ## Short Track Replay|Laps FR Figure
            neuron_replay_stats_df = neuron_replay_stats_table.dropna(subset=short_col_names, inplace=False).copy()
            # same defaults/colors as across_sessions_firing_rate_index_figure (LdC/SdC = LxC/SxC edge emphasis)
            neuron_replay_stats_df['point_colors'] = '#33333333'
            neuron_replay_stats_df['edgecolors'] = '#33333300'
            if 'active_set_membership_from_user_annotations' in neuron_replay_stats_df:
                neuron_replay_stats_df.loc[neuron_replay_stats_df['active_set_membership_from_user_annotations'] == 'LxC', 'edgecolors'] = '#0000B3'
                neuron_replay_stats_df.loc[neuron_replay_stats_df['active_set_membership_from_user_annotations'] == 'SxC', 'edgecolors'] = '#9C0000'
            track_scatter_kwargs = common_scatter_kwargs | dict(point_colors=neuron_replay_stats_df['point_colors'].to_numpy(), edgecolors=neuron_replay_stats_df['edgecolors'].to_numpy(), zorder=5)
            x_frs = {k:v for k,v in neuron_replay_stats_df[short_col_names[0]].items()} 
            y_frs = {k:v for k,v in neuron_replay_stats_df[short_col_names[1]].items()}
            fig_S, ax_S, active_display_context_S = _plot_single_track_firing_rate_compare(x_frs, y_frs, active_context=final_context.adding_context_if_missing(filter_name='short'), prepare_for_publication=prepare_for_publication, **track_scatter_kwargs)

            ## Fit both the axes:
            fit_both_axes(ax_L, ax_S)

            def _perform_write_to_file_callback():
                ## Captures: save_figure_kwargs
                active_out_figure_paths_L, *args_L = cls.output_figure(active_display_context_L, fig_L, **save_figure_kwargs)
                active_out_figure_paths_S, *args_S = cls.output_figure(active_display_context_S, fig_S, **save_figure_kwargs)
                return (active_out_figure_paths_L + active_out_figure_paths_S)

            if save_figure:
                active_out_figure_paths = _perform_write_to_file_callback()
            else:
                active_out_figure_paths = []
        ## END with mpl.rc_context(_pub_rc)...

        graphics_output_dict = MatplotlibRenderPlots(name='across_sessions_long_and_short_firing_rate_replays_v_laps', figures=(fig_L, fig_S), axes=(ax_L, ax_S), context=(active_display_context_L, active_display_context_S), plot_data={'context': (active_display_context_L, active_display_context_S)}, saved_figures=active_out_figure_paths)

        return graphics_output_dict
    

    @function_attributes(short_name=None, tags=['sanity-check', 'dropped-t-bins'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-08-28 17:11', related_items=[])
    @classmethod
    def _sanity_check_dropped_t_bins_per_session(cls, acitve_dropped_df, acitve_ignore_df, should_plot: bool=True, export_suffix: str='Epochs'):
        """ checks that the dropped time bins (due to low firing, too few cells, etc) are approximately the same across sessions)
        
        Usage:

            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionsVisualizations

            ## INPUTS: acitve_dropped_df, acitve_ignore_df
            acitve_counts_df, (acitve_ignore_counts_df, acitve_dropped_counts_df) = AcrossSessionsVisualizations._sanity_check_dropped_t_bins_per_session(acitve_dropped_df=acitve_dropped_df, acitve_ignore_df=acitve_ignore_df)
            acitve_counts_df

        """
        import matplotlib.pyplot as plt

        def _subfn_plot_portion_over_time(df: pd.DataFrame, count_col_name: str = 'drop_ratio'):
            """ captures `export_suffix` 
            """
            # Plot
            # count_col_name: str = 'n_dropped'
            df: pd.DataFrame = deepcopy(df).reset_index()
            
            curr_title: str = f'Portion of Dropped (bad) Timebins Per Session: {count_col_name} for {export_suffix}'
            fig, ax = plt.subplots(figsize=(10,6), num=curr_title, clear=True)
            for cat in df['pre_post_delta_category'].unique():
                subset = df[df['pre_post_delta_category'] == cat]
                ax.bar(subset['session_name'], subset[count_col_name], label=cat, alpha=0.5)

            # ax.set_xticklabels(df['session_name'], rotation=90)
            ax.set_ylabel(count_col_name)
            ax.legend()
            plt.title(curr_title)
            plt.tight_layout()
            plt.show()
            return fig, ax


        # ==================================================================================================================================================================================================================================================================================== #
        # BEGIN FUNCTION BODY                                                                                                                                                                                                                                                                  #
        # ==================================================================================================================================================================================================================================================================================== #
        ## INPUTS: acitve_dropped_df, acitve_ignore_df
        n_total_dropped = len(acitve_dropped_df)
        n_total_ignored = len(acitve_ignore_df)
        # n_total_either = n_total_dropped + n_total_dropped

        # Performed 1 aggregation grouped on columns: 'session_name', 'time_bin_size', 'pre_post_delta_category'
        acitve_ignore_counts_df = acitve_ignore_df.groupby(['session_name', 'time_bin_size', 'pre_post_delta_category']).agg(t_bin_center_count=('t_bin_center', 'count')) # .reset_index()

        # Performed 1 aggregation grouped on columns: 'session_name', 'time_bin_size', 'pre_post_delta_category'
        acitve_dropped_counts_df = acitve_dropped_df.groupby(['session_name', 'time_bin_size', 'pre_post_delta_category']).agg(t_bin_center_count=('t_bin_center', 'count')) #.reset_index()

        ## OUTPUTS: acitve_ignore_counts_df, acitve_dropped_counts_df
        acitve_counts_df = (acitve_ignore_counts_df - acitve_dropped_counts_df)
        acitve_counts_df['total_bins'] = deepcopy(acitve_ignore_counts_df['t_bin_center_count'])
        acitve_counts_df['drop_ratio'] = acitve_counts_df['t_bin_center_count'].astype(float) / acitve_counts_df['total_bins'].astype(float)
        acitve_counts_df = acitve_counts_df.rename(columns={'t_bin_center_count':'n_dropped'}, inplace=False).reset_index(['pre_post_delta_category'])
        acitve_counts_df
        
        if should_plot:
            for a_count_col_name in ['n_dropped', 'drop_ratio']:
                _out = _subfn_plot_portion_over_time(df=acitve_counts_df, count_col_name=a_count_col_name)
                
        return acitve_counts_df, (acitve_ignore_counts_df, acitve_dropped_counts_df)


class ExportValueNameCleaner:
    """ 
    Usage:
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import ExportValueNameCleaner
        new_name_list = ExportValueNameCleaner.clean_all(name_list=all_sessions_MultiMeasure_ripple_df['custom_replay_name'].unique().tolist())
        new_name_list

    """
    @staticmethod
    def reorder_ensuring_qclu_before_frateThresh(name: str) -> str:
        pattern = r'^(.*?)-?(frateThresh_[^-\s]+|qclu_\[[^\]]+\])-?(frateThresh_[^-\s]+|qclu_\[[^\]]+\])(.*)$'
        match = re.match(pattern, name)
        if match:
            prefix = match.group(1)
            comp1 = match.group(2)
            comp2 = match.group(3)
            suffix = match.group(4)
            # Determine which component is 'qclu_' and which is 'frateThresh_'
            if comp1.startswith('qclu_'):
                qclu_comp = comp1
                frate_comp = comp2
            else:
                qclu_comp = comp2
                frate_comp = comp1
            new_name = f"{prefix}-{qclu_comp}-{frate_comp}{suffix}"
        else:
            # Does not match expected pattern, return as is
            new_name = name
        return new_name


    @staticmethod
    def remove_redundant_suffix(name: str) -> str:
        """ 
        malformed: 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_1.0normal_computed-frateThresh_1.0-qclu_[1, 2, 4, 6, 7, 9]' - > 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_1.0normal_computed-frateThresh_1.0'

        """
        data_str: str = 'withNormalComputedReplays'
        # Split the string at '_withNormalComputedReplays'
        # parts = name.split('_withNormalComputedReplays')
        parts = name.split(data_str)
        # print(f'parts: {parts}')
        valid_parts = parts[:2]
        valid_str: str = data_str.join(valid_parts).rstrip('-_')
        # print(f'valid_str: {valid_str}')

        # # Collect all components from each part
        # components = []
        # for part in valid_parts:
        #     # Remove leading/trailing hyphens and split into components
        #     comps = part.strip('-').split('-')
        #     components.extend(comps)
        # # Remove duplicates while preserving order
        # seen = set()
        # unique_components = []
        # for comp in components:
        #     if comp not in seen:
        #         seen.add(comp)
        #         unique_components.append(comp)
        # # Reconstruct the string from unique components
        # new_name = '-'.join(unique_components)
        return valid_str
    

    @classmethod
    def clean_all(cls, name_list: List[str], return_only_unique:bool=False, debug_print=False):
        """ 
        name_list=all_sessions_MultiMeasure_ripple_df['custom_replay_name'].unique().tolist()
        """
        if debug_print:
            print(name_list)

        new_name_list = [cls.remove_redundant_suffix(replay_name) for replay_name in name_list]
        if debug_print:
            print(new_name_list)

        new_name_list = [cls.reorder_ensuring_qclu_before_frateThresh(replay_name) for replay_name in new_name_list]

        new_name_list = [v for v in new_name_list if (v.find('normal_computed') == -1)] # drop entries with 'normal_computed', which is a malformed string
        # ['', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0', 'withNormalComputedReplays-qclu_[1, 2]-frateThresh_5.0', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_1.0', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_1.0']

        if return_only_unique:
            new_name_list = list(dict.fromkeys(new_name_list))

        if debug_print:
            print(new_name_list) # ['', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0', 'withNormalComputedReplays-qclu_[1, 2]-frateThresh_5.0', 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_1.0']
        return new_name_list
    
    @function_attributes(short_name=None, tags=['parse'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-08-28 07:53', related_items=[])
    @classmethod
    def parse_comparable_custom_replay_name_to_separate_columns(cls, comparable_custom_replay_name: str = 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0',):
        """ Parses a '_comparable_custom_replay_name' column with strings like 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0' to separate columns
        
        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import ExportValueNameCleaner
            
            split_dict = cls.parse_comparable_custom_replay_name_to_separate_columns(comparable_custom_replay_name= 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0')
            split_dict

            
            {'replayMethod': 'withNormalComputedReplays',
            'qclu': '[1, 2, 4, 6, 7, 8, 9]',
            'frateThresh': '2.0'}
        
        Variant example (track-body peaks-only runs append a parser-safe '-variant_trackBodyPeakOnly' segment):
            split_dict = cls.parse_comparable_custom_replay_name_to_separate_columns(comparable_custom_replay_name= 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-variant_trackBodyPeakOnly')

            {'replayMethod': 'withNormalComputedReplays',
            'qclu': '[1, 2, 4, 6, 7, 8, 9]',
            'frateThresh': '2.0',
            'variant': 'trackBodyPeakOnly'}
        
        """
        replay_name, *split_parts = comparable_custom_replay_name.split('-')
        split_dict = {'replayMethod': replay_name}
        for a_part in split_parts:
            if '_' in a_part:
                a_key, a_value = a_part.split('_', maxsplit=1)
                split_dict[a_key] = a_value
            else:
                ## unknown extra segment without a key_value underscore separator (e.g. a bare suffix) -- store it under its own name so parsing doesn't fail:
                split_dict[a_part] = ''
        ## END for a_part in split_parts...

        return split_dict


    @function_attributes(short_name=None, tags=['parse', 'split'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-08-28 07:54', related_items=[])
    @classmethod
    def split_custom_replay_name_col_to_replayMethod_qclu_frateThresh_cols(cls, df: pd.DataFrame, custom_replay_col: str = 'custom_replay_name') -> pd.DataFrame:
        """ Split 'session_name' to the individual columns:
            adds columns ['replayMethod', 'animal', 'exper_name', 'session_name'] based on 'session_name'
            
            Usage: 
                from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import ExportValueNameCleaner

                perfmnc_session_df = ExportValueNameCleaner.split_custom_replay_name_col_to_replayMethod_qclu_frateThresh_cols(perfmnc_session_df)
                perfmnc_session_df

        """
        _added_columns = []
        if custom_replay_col in df:
            # df = df.join(
            #     df[custom_replay_col].map(cls.parse_comparable_custom_replay_name_to_separate_columns).apply(pd.Series)
            # ).drop(columns=[custom_replay_col]).convert_dtypes()
            new_cols = df['custom_replay_name'].map(cls.parse_comparable_custom_replay_name_to_separate_columns).apply(pd.Series)
            new_cols = new_cols[[c for c in new_cols.columns if c not in df.columns]]
            df = df.join(new_cols).drop(columns=['custom_replay_name']).convert_dtypes()

        return df
    



@metadata_attributes(short_name=None, tags=['perfmnc', 'perfmnc_session', 'specific'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-08-28 08:06', related_items=[])
class PerfmncMeasures:
    """ 2025-08-28 - Session-scale lap time bin context-decoding performance (percent of lap time bins that decode to the correct context)
     
    Usage:

        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import PerfmncMeasures
        
        perfmnc_per_session_df, perfmnc_per_indv_epochs_df = PerfmncMeasures.find_and_load_most_recent_parsed_csv_files_df(most_recent_parsed_csv_files_df=most_recent_parsed_csv_files_df)
        perfmnc_session_df

    """
    @function_attributes(short_name=None, tags=['perfmnc', 'perfmnc_session'], input_requires=[], output_provides=[], uses=['cls.post_load_fixup_df', 'ExportValueNameCleaner.split_custom_replay_name_col_to_replayMethod_qclu_frateThresh_cols'], used_by=[], creation_date='2025-08-27 00:32', related_items=[])
    @classmethod
    def find_and_load_most_recent_parsed_csv_files_df(cls, most_recent_parsed_csv_files_df: pd.DataFrame, debug_print=False, cuttoff_date: Optional[datetime]=None, should_delete_broken_CSVs: bool=False) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """ Finds the exported .csv files produced by `pyphoplacecellanalysis.Analysis.Decoder.context_dependent.GenericDecoderDictDecodedEpochsDictResult.export_csvs(...)` when `should_export_session_correct_decoded_time_bin_performance_df == True`
        
        Usage:
        
        perfmnc_session_df: pd.DataFrame = find_and_load_most_recent_parsed_csv_files_df(most_recent_parsed_csv_files_df=most_recent_parsed_csv_files_df)
        perfmnc_session_df
        
        """
        invalid_CSV_paths = []
        ## INPUTS: most_recent_parsed_csv_files_df
        most_recent_parsed_perfmnc_session_csv_files_df: pd.DataFrame = deepcopy(most_recent_parsed_csv_files_df).pho.constrain_df_cols(file_type='perfmnc_session')
        if cuttoff_date is not None:
            most_recent_parsed_perfmnc_session_csv_files_df = most_recent_parsed_perfmnc_session_csv_files_df[most_recent_parsed_perfmnc_session_csv_files_df['export_datetime'] >= cuttoff_date] # , known_named_decoding_epochs_type='pbe'))
        # Filter rows based on column: 'decoding_time_bin_size_str'
        # most_recent_parsed_perfmnc_session_csv_files_df = most_recent_parsed_perfmnc_session_csv_files_df[most_recent_parsed_perfmnc_session_csv_files_df['decoding_time_bin_size_str'] == "0.05"] ## NOTE: HARDCODED STRING
        # most_recent_parsed_perfmnc_session_csv_files_df = most_recent_parsed_perfmnc_session_csv_files_df[most_recent_parsed_perfmnc_session_csv_files_df['known_named_decoding_epochs_type'] == "laps"] # why doesn't this work? `.pho.constrain_df_cols(known_named_decoding_epochs_type='laps')`
        # Sort by column: 'export_datetime' (descending)
        most_recent_parsed_perfmnc_session_csv_files_df = most_recent_parsed_perfmnc_session_csv_files_df.sort_values(['export_datetime'], ascending=[False])
        if debug_print:
            print(f'================== Most Recent perfmnc_session .csv files:')
            print(most_recent_parsed_perfmnc_session_csv_files_df)

        ## Add in the `_comparable_custom_replay_name`

        loaded_dfs = []
        for a_row in most_recent_parsed_perfmnc_session_csv_files_df.itertuples():
            ## iterate through each row
            if a_row.path.exists() and a_row.path.is_file():
                ## load the CSV
                loaded_df: pd.DataFrame = pd.read_csv(a_row.path)
                if len(loaded_df) > 0:
                    loaded_df['custom_replay_name'] = a_row.custom_replay_name
                    loaded_dfs.append(loaded_df)
                else:
                    # invalid .csv, it should just be deleted
                    print(f'WARN: CSV a_row.path: "{a_row.path}" has ZERO ROWS. It is INVALID and will thus be DELETED.')
                    invalid_CSV_paths.append(a_row.path)
                    
                if debug_print:
                    print(a_row.path)
        ## END for a_row in most_recent_parsed_perfmnc_session_csv_files_df.itertuples()...


        perfmnc_session_df: pd.DataFrame = pd.concat(loaded_dfs)
        (perfmnc_per_session_df, perfmnc_per_indv_epochs_df) = cls.post_load_fixup_df(perfmnc_session_df=perfmnc_session_df)

        if should_delete_broken_CSVs:
            ## do the dlete
            print(f'WARN: DELETING {len(invalid_CSV_paths)} invalid CSV paths (empty files).\ninvalid_CSV_paths: {invalid_CSV_paths}...')
            for a_path in invalid_CSV_paths:
                try:
                    if isinstance(a_path, str):
                        a_path = Path(a_path)
                    a_path.unlink(missing_ok=False)
                    
                except Exception as e:
                    print(f'ERR: encountered exception e: {e} while trying to delete "{a_path}"')
                    raise
            ## END for a_path in invalid_CSV_paths...

        else:
            print(f'should_delete_broken_CSVs is False, so not deleting, but invalid_CSV_paths: {invalid_CSV_paths}.')

        return (perfmnc_per_session_df, perfmnc_per_indv_epochs_df)	



    @function_attributes(short_name=None, tags=['fixup'], input_requires=[], output_provides=[], uses=[], used_by=['cls.find_and_load_most_recent_parsed_csv_files_df'], creation_date='2025-10-23 08:28', related_items=[])
    @classmethod
    def post_load_fixup_df(cls, perfmnc_session_df: pd.DataFrame):
        """ 
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import PerfmncMeasures
        
        (perfmnc_per_session_df, perfmnc_per_indv_epochs_df) = PerfmncMeasures.post_load_fixup_df(perfmnc_session_df=perfmnc_session_df)
        
        """
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import ExportValueNameCleaner
        from neuropy.core.user_annotations import UserAnnotationsManager
        
        session_shortname_to_full_name_dict: Dict[str, str] = {a_ctxt.session_name:a_ctxt.get_description(subset_includelist=a_ctxt._get_session_context_keys(), separator='_') for a_ctxt in UserAnnotationsManager.get_all_known_sessions()} 
        
        drop_column_name = list(perfmnc_session_df.columns)[0]
        perfmnc_session_df = perfmnc_session_df.drop(columns=drop_column_name).reset_index(drop=True) ## drop first column like 'Unnamed: 0'
        perfmnc_session_df = perfmnc_session_df.pho.constrain_df_cols(known_named_decoding_epochs_type='laps') ## HARDCODED
        perfmnc_session_df = perfmnc_session_df.sort_values([col for col in ['custom_replay_name', 'time_bin_size', 'session_name', 'parent_epoch_id'] if col in perfmnc_session_df]).reset_index(drop=True)

        ## Split custom_replay_name column to separate columns:
        perfmnc_session_df = ExportValueNameCleaner.split_custom_replay_name_col_to_replayMethod_qclu_frateThresh_cols(perfmnc_session_df)
        perfmnc_session_df['animal'] = perfmnc_session_df['session_name'].map(lambda x: session_shortname_to_full_name_dict[x].split('_')[1])

        ## split on record type:        
        _out_dfs_dict = perfmnc_session_df.pho.partition_df_dict('record_type')
        perfmnc_per_indv_epochs_df = _out_dfs_dict['epoch'].drop(columns=['worse_percent_correct', 'percent_correct_pre', 'n_correct_pre', 'n_total_pre', 'percent_correct_post', 'n_correct_post', 'n_total_post']) # 'pefmnc_measured_post_prob_median', 'pefmnc_measured_post_prob', 'pefmnc_measured_post_prob_median', ''
        perfmnc_per_session_df = _out_dfs_dict['all_epochs'].drop(columns=['percent_correct', 'n_correct', 'n_total', 'pre_post_delta_category', 'parent_epoch_id'])
        perfmnc_per_session_df['percent_correct_diff'] = perfmnc_per_session_df['percent_correct_post'] - perfmnc_per_session_df['percent_correct_pre'] # (-1: always short, 0.0: neutral, +1 always long)

        ## Add extra columns:        
        # perfmnc_per_indv_epochs_df['animal'] = perfmnc_per_indv_epochs_df['session_name'].map(lambda x: session_shortname_to_full_name_dict[x].split('_')[1])
        # perfmnc_per_indv_epochs_df
        return (perfmnc_per_session_df, perfmnc_per_indv_epochs_df)



    @function_attributes(short_name=None, tags=['plotly', 'figure'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-08-28 17:26', related_items=[])
    @classmethod
    def plot_per_indiv(cls, perfmnc_per_indv_epochs_df: pd.DataFrame, time_bin_size:float=1.0, qclu='[1, 2, 4, 6, 7, 8, 9]', correct_score_col_name: str = 'percent_correct'):
        """ 
        
        """
        import plotly.io as pio
        import plotly.express as px
        
        extra_plot_cmd_kwargs = dict(
                                    # opacity=0.9,
                                    # barmode='group',
                                    # range_y = [0,1],
                                    # facet_col='animal',
                                    # color='time_bin_size',
        )

        active_df = deepcopy(perfmnc_per_indv_epochs_df)
        if qclu is not None:
            active_df = active_df.pho.constrain_df_cols(qclu=qclu)
        if time_bin_size is not None:
            active_df = active_df.pho.constrain_df_cols(time_bin_size=time_bin_size)
            if isinstance(time_bin_size, (tuple, set, list, NDArray)):
                ## assume it has length, as in it's a list
                n_time_bin_sizes: int = len(time_bin_size)
                if n_time_bin_sizes > 1:
                    extra_plot_cmd_kwargs['facet_col'] = 'time_bin_size' ## facet on the time bin size
                    # extra_plot_cmd_kwargs['color'] = 'time_bin_size'
                    pass
        
        # fig = px.bar(active_df, x='parent_epoch_id', y='percent_correct', facet_row='session_name', **extra_plot_cmd_kwargs) # , facet_col='qclu'
        fig = px.scatter(active_df, x='parent_epoch_id', y=correct_score_col_name, facet_row='session_name', **extra_plot_cmd_kwargs)
        # fig = px.box(active_df, x='parent_epoch_id', y='percent_correct', facet_row='session_name', **extra_plot_cmd_kwargs)
        # fig = fig.update_yaxes(matches='y', range=[0,1])
        # fig = fig.update_layout(facet_row_spacing=0.02)
        fig = fig.update_layout(
            height=1600,
            xaxis=dict(showgrid=True, showline=True, mirror=True, linewidth=1, linecolor='black'),
            yaxis=dict(range=[0,1], dtick=0.2, showgrid=True, gridcolor="grey", showline=True, mirror=True, linewidth=1, linecolor='black'),
            title='Decoder TrackID-Context decoding correctness',
        )
        # fig.update_yaxes(matches='y')
        fig = fig.update_yaxes(range=[0,1], matches='y', dtick=0.2, showgrid=True, gridcolor="grey", showline=True, mirror=True, linewidth=1, linecolor='black')
        fig = fig.for_each_yaxis(lambda yaxis: yaxis.update(range=[0,1]))

        # Add horizontal line at y=0.5
        fig.add_hline(y=0.5, line_dash="dash", line_color="red", opacity=0.7)


        session_names = np.unique(active_df['session_name'].to_numpy())
        if 'animal' in perfmnc_per_indv_epochs_df.columns:
            session_animal_names = np.unique(active_df.apply(lambda x: '<br>'.join(x[['animal', 'session_name']].astype(str)), axis=1).to_numpy()) # .map(lambda x: x.str.join('\n'))
            assert len(session_animal_names) == len(session_names)
        else:
            session_animal_names = None

        num_sessions: int = len(session_names)
        for i in np.arange(num_sessions):
            # Update y-axis labels for each facet row
            
            if session_animal_names is not None:
                title_text: str = session_animal_names[i]
            else:
                title_text: str = session_names[i]
                
            # if 'animal' in perfmnc_per_indv_epochs_df.columns:
            #     title_text = f"{title_text}"
            
            fig = fig.update_yaxes(range=[0,1], title_text=title_text, row=(i+1), col=1, title_font=dict(size=10))
            # fig = fig.add_annotation(xref="paper", yref="y"+str(i+1), 
            #                 x=-0.05, y=0.5,  # position on left of the row
            #                 text=session_names[i],
            #                     # showarrow=False, textangle=-90, font=dict(size=16),
            #                 )
            # Change the bar mode
            # fig = fig.update_layout(barmode='group')
        ## END for i in np.arange(num_sessions)...


        return fig
    

    @function_attributes(short_name=None, tags=['plotly', 'figure'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-08-28 17:26', related_items=[])
    @classmethod
    def plot_per_session(cls, perfmnc_per_session_df: pd.DataFrame, time_bin_size:float=None, qclu='[1, 2, 4, 6, 7, 8, 9]', x_col_name=None, correct_score_col_name: str = 'worse_percent_correct', worst_only: Optional[bool] = None):
        """ 
        
        , correct_score_col_name: str = 'worse_percent_correct'
        , correct_score_col_name: str = 'percent_correct'
        , correct_score_col_name: str = 'pefmnc_measured_post_prob_median'/'pefmnc_measured_post_prob'
        
        Deprecated:
            worst_only — prefer correct_score_col_name / x_col_name. If both are provided, worst_only is ignored.
        
        """
        import warnings
        import plotly.io as pio
        import plotly.express as px

        extra_plot_cmd_kwargs = dict(
                                    opacity=0.5,
                                    # barmode='group',
        )

        active_df = deepcopy(perfmnc_per_session_df) #.pho.partition_df_dict('time_bin_size')[time_bin_size]
        if qclu is not None:
            active_df = active_df.pho.constrain_df_cols(qclu=qclu)
        if time_bin_size is not None:
            active_df = active_df.pho.constrain_df_cols(time_bin_size=time_bin_size)
            if isinstance(time_bin_size, (tuple, set, list, NDArray)):
                ## assume it has length, as in it's a list
                n_time_bin_sizes: int = len(time_bin_size)
                if n_time_bin_sizes > 1:
                    extra_plot_cmd_kwargs['facet_col'] = 'time_bin_size' ## facet on the time bin size
                    # extra_plot_cmd_kwargs['color'] = 'time_bin_size'
                    pass

        if not x_col_name:
            x_col_name = None

        if worst_only is not None:
            # Apply deprecated worst_only only when score/x were left at release defaults; otherwise prefer explicit kwargs.
            using_default_score_and_x: bool = (x_col_name is None) and (correct_score_col_name == 'worse_percent_correct')
            if using_default_score_and_x:
                warnings.warn('PerfmncMeasures.plot_per_session: worst_only is deprecated; use correct_score_col_name / x_col_name instead.', DeprecationWarning, stacklevel=2)
                if worst_only:
                    correct_score_col_name = 'worse_percent_correct'
                else:
                    correct_score_col_name = 'percent_correct'
            else:
                warnings.warn('PerfmncMeasures.plot_per_session: worst_only is deprecated and ignored because correct_score_col_name / x_col_name were provided.', DeprecationWarning, stacklevel=2)

        if (correct_score_col_name in ('percent_correct', 'pefmnc_measured_post_prob_median', 'pefmnc_measured_post_prob' )):
            if x_col_name is None:
                x_col_name = 'parent_epoch_id'            

            fig = px.bar(active_df, x=x_col_name, y=correct_score_col_name, facet_row='session_name', **extra_plot_cmd_kwargs)
        else:
            if x_col_name is None:
                x_col_name = 'time_bin_size'
            fig = px.scatter(active_df, x=x_col_name, y=correct_score_col_name, color='session_name', **extra_plot_cmd_kwargs) # , facet_col='qclu'

        fig = fig.update_layout(
            height=1400,
            xaxis=dict(showgrid=True, showline=True, mirror=True, linewidth=1, linecolor='black'),
            yaxis=dict(range=[0,1], dtick=0.1, showgrid=True, gridcolor="grey", showline=True, mirror=True, linewidth=1, linecolor='black'),
            title='Decoder TrackID-Context decoding correctness - Worst Per Session',
        )
        # fig.update_yaxes(matches='y')
        # fig = fig.update_yaxes(range=[0,1], matches='y', dtick=0.1, showgrid=True, gridcolor="black", showline=True, mirror=True, linewidth=1, linecolor='black')

        # session_names = np.unique(active_df['session_name'].to_numpy())
        # num_sessions: int = len(session_names)
        # for i in np.arange(num_sessions):
        #     # Update y-axis labels for each facet row
        #     fig = fig.update_yaxes(title_text=session_names[i], row=(i+1), col=1, title_font=dict(size=14))
        #     fig = fig.add_annotation(xref="paper", yref="y"+str(i+1), 
        #                     x=-0.05, y=0.5,  # position on left of the row
        #                     text=session_names[i],
        #                         # showarrow=False, textangle=-90, font=dict(size=16),
        #                     )

        return fig


class AcrossSessionHelpers:
    """ contains helper methods for loading and using AcrossSession outputs
    
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionHelpers
    
    
    """


    @function_attributes(short_name=None, tags=['bapun', 'across_sessions', 'collected_outputs'], input_requires=[], output_provides=[], uses=['load_bapun_across_sessions_exported_files'], used_by=[], creation_date='2026-11-27 17:00', related_items=['load_bapun_across_sessions_exported_files'])
    @classmethod
    def load_bapun_across_sessions_exported_files(cls, collected_outputs_directory: Optional[Path] = None, cuttoff_date: Optional[datetime] = None, debug_print: bool = False) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
        """Thin wrapper around module-level ``load_bapun_across_sessions_exported_files`` for notebook discoverability."""
        return load_bapun_across_sessions_exported_files(collected_outputs_directory=collected_outputs_directory, cuttoff_date=cuttoff_date, debug_print=debug_print)


    @function_attributes(short_name=None, tags=['shuffle', 'columns'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-10-28 12:48', related_items=['_subfn_perform_add_merged_complete_epoch_stats_df'])
    @classmethod
    def prepare_epoch_score_shuffle_transfer_columns(cls, shuffle_df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Adds `best_overall_*_z` columns and returns shuffle-score transfer column names (z/p/n_extreme), not raw `{metric}_{decoder}` scores."""
        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction
        from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.SequenceBasedComputations import DEFAULT_SHUFFLE_DECODER_NAMES, SCORE_EXTREME_MODE

        shuffle_df = deepcopy(shuffle_df)
        decoder_names: List[str] = list(DEFAULT_SHUFFLE_DECODER_NAMES)
        ## Union SCORE_EXTREME_MODE with V2 shuffle metric names so ss2_* transfer even if SCORE_EXTREME_MODE lags:
        metric_names: List[str] = list(dict.fromkeys(list(SCORE_EXTREME_MODE.keys()) + list(SpatialSubsequenceExtraction.SHUFFLE_V2_METRIC_NAMES)))
        transfer_col_names: List[str] = []

        for col in ('wcorr_z_long', 'wcorr_z_short'):
            if col in shuffle_df.columns:
                transfer_col_names.append(col)
        ## END for col in ('wcorr_z_long', 'wcorr_z_short')....

        if ('wcorr_z_long' in shuffle_df.columns) and ('wcorr_z_short' in shuffle_df.columns):
            if 'best_overall_wcorr_z' not in shuffle_df.columns:
                shuffle_df['best_overall_wcorr_z'] = np.nanmax(np.abs(shuffle_df[['wcorr_z_long', 'wcorr_z_short']]), axis=1)
            transfer_col_names.append('best_overall_wcorr_z')

        for metric_name in metric_names:
            z_cols = [f'{metric_name}_z_{decoder_name}' for decoder_name in decoder_names if (f'{metric_name}_z_{decoder_name}' in shuffle_df.columns)]
            for kind in ('z', 'p', 'n_extreme'):
                for decoder_name in decoder_names:
                    col = f'{metric_name}_{kind}_{decoder_name}'
                    if col in shuffle_df.columns:
                        transfer_col_names.append(col)
                ## END for decoder_name in decoder_names....
            ## END for kind in ('z', 'p', 'n_extreme')....
            if (len(z_cols) > 0) and (metric_name != 'wcorr'):
                best_col: str = f'best_overall_{metric_name}_z'
                if best_col not in shuffle_df.columns:
                    shuffle_df[best_col] = np.nanmax(np.abs(shuffle_df[z_cols]), axis=1)
                transfer_col_names.append(best_col)
        ## END for metric_name in metric_names....

        seen_col_names = set()
        unique_transfer_col_names: List[str] = []
        for col in transfer_col_names:
            if col not in seen_col_names:
                seen_col_names.add(col)
                unique_transfer_col_names.append(col)
        ## END for col in transfer_col_names....

        return shuffle_df, unique_transfer_col_names


    @function_attributes(short_name=None, tags=['shuffle', 'FAT', 'merge'], input_requires=[], output_provides=[], uses=['prepare_epoch_score_shuffle_transfer_columns', 'ExportValueNameCleaner'], used_by=[], creation_date='2026-10-28 13:00', related_items=['prepare_epoch_score_shuffle_transfer_columns'])
    @classmethod
    def merge_epoch_score_shuffle_onto_fat_df(cls, fat_df: pd.DataFrame, shuffle_df: Optional[pd.DataFrame], debug_print: bool=True) -> pd.DataFrame:
        """Left-merge wide epoch-score shuffle z/p/n_extreme columns onto FAT PBE rows by session, replay, time_bin_size, and epoch start.

        Does not overwrite columns already on FAT. Laps / unmatched rows stay NaN. `per_time_bin` PBE rows match via `parent_epoch_start_t`.
        """
        if (fat_df is None) or (len(fat_df) == 0) or (shuffle_df is None) or (len(shuffle_df) == 0):
            return fat_df

        n_rows_before: int = len(fat_df)
        shuffle_df, transfer_col_names = cls.prepare_epoch_score_shuffle_transfer_columns(shuffle_df)
        transfer_col_names = [c for c in transfer_col_names if c not in fat_df.columns]
        if len(transfer_col_names) == 0:
            if debug_print:
                print('WARN: merge_epoch_score_shuffle_onto_fat_df: no new shuffle transfer columns to add; skipping.')
            return fat_df

        left_join_col: Optional[str] = None
        for a_candidate_col in ('parent_epoch_start_t', 'epoch_start_t', 'ripple_start_t', 'start'):
            if a_candidate_col in fat_df.columns:
                left_join_col = a_candidate_col
                break
        ## END for a_candidate_col in ('parent_epoch_start_t', 'epoch_start_t', 'ripple_start_t', 'start')....

        if left_join_col is None:
            if debug_print:
                print('WARN: merge_epoch_score_shuffle_onto_fat_df: FAT_df missing epoch-start join column; skipping.')
            return fat_df

        ## Slim join frame only: do not deepcopy the full FAT table. Transfer columns are written onto fat_df in place.
        left_col_names: List[str] = [c for c in ('session_name', 'custom_replay_name', 'time_bin_size', 'known_named_decoding_epochs_type') if c in fat_df.columns]
        if left_join_col not in left_col_names:
            left_col_names.append(left_join_col)
        left_df: pd.DataFrame = fat_df.loc[:, left_col_names].copy()
        right_df: pd.DataFrame = deepcopy(shuffle_df)
        for a_df in (left_df, right_df):
            if 'session_name' in a_df.columns:
                a_df['session_name'] = a_df['session_name'].astype(str).str.replace('_', '-')
            if 'custom_replay_name' in a_df.columns:
                a_df['custom_replay_name'] = a_df['custom_replay_name'].astype(str)
                a_df['custom_replay_name'] = ExportValueNameCleaner.clean_all(name_list=a_df['custom_replay_name'].to_list(), return_only_unique=False)
                a_df['custom_replay_name'] = a_df['custom_replay_name'].str.replace('_', '-')
            if 'time_bin_size' in a_df.columns:
                a_df['time_bin_size'] = pd.to_numeric(a_df['time_bin_size'], errors='coerce')
        ## END for a_df in (left_df, right_df)....

        if 'start' not in right_df.columns:
            if debug_print:
                print('WARN: merge_epoch_score_shuffle_onto_fat_df: shuffle_df missing "start"; skipping.')
            return fat_df

        left_df['_shuffle_join_start'] = pd.to_numeric(left_df[left_join_col], errors='coerce')
        right_df['_shuffle_join_start'] = pd.to_numeric(right_df['start'], errors='coerce')
        join_keys: List[str] = ['_shuffle_join_start']
        for a_key in ('session_name', 'custom_replay_name', 'time_bin_size'):
            if (a_key in left_df.columns) and (a_key in right_df.columns):
                join_keys.append(a_key)
        ## END for a_key in ('session_name', 'custom_replay_name', 'time_bin_size')....

        if 'known_named_decoding_epochs_type' in left_df.columns:
            is_pbe_row = left_df['known_named_decoding_epochs_type'].isin(['pbe', 'ripple'])
        else:
            if debug_print:
                print('WARN: merge_epoch_score_shuffle_onto_fat_df: FAT_df missing known_named_decoding_epochs_type; merging all rows.')
            is_pbe_row = pd.Series(True, index=left_df.index)

        n_pbe_rows: int = int(is_pbe_row.sum())
        if n_pbe_rows == 0:
            if debug_print:
                print('WARN: merge_epoch_score_shuffle_onto_fat_df: no PBE/ripple rows on FAT_df; skipping.')
            return fat_df

        right_subset: pd.DataFrame = right_df[join_keys + transfer_col_names].drop_duplicates(subset=join_keys, keep='first')
        left_pbe: pd.DataFrame = left_df.loc[is_pbe_row, join_keys].copy()
        left_pbe = left_pbe.reset_index(names='_orig_index')
        merged_pbe: pd.DataFrame = left_pbe.merge(right_subset, how='left', on=join_keys)
        if len(merged_pbe) != len(left_pbe):
            raise ValueError(f'merge_epoch_score_shuffle_onto_fat_df: left-merge changed PBE row count ({len(left_pbe)} -> {len(merged_pbe)}); refusing to apply')

        for a_col in transfer_col_names:
            fat_df[a_col] = np.nan
            fat_df.loc[merged_pbe['_orig_index'].to_numpy(), a_col] = merged_pbe[a_col].to_numpy()
        ## END for a_col in transfer_col_names....

        if len(fat_df) != n_rows_before:
            raise ValueError(f'merge_epoch_score_shuffle_onto_fat_df: FAT row count changed ({n_rows_before} -> {len(fat_df)}); refusing to apply')
        n_matched: int = int(fat_df.loc[left_df.index[is_pbe_row], transfer_col_names[0]].notna().sum())
        if debug_print:
            print(f'merge_epoch_score_shuffle_onto_fat_df: matched {n_matched}/{n_pbe_rows} PBE/ripple rows using left start col "{left_join_col}" and join keys {join_keys}; added {len(transfer_col_names)} columns.')
        return fat_df


    @function_attributes(short_name=None, tags=['flickering', 'FAT', 'merge', 'PBE'], input_requires=[], output_provides=[], uses=['ExportValueNameCleaner'], used_by=[], creation_date='2026-11-27 17:40', related_items=['merge_epoch_score_shuffle_onto_fat_df'])
    @classmethod
    def merge_pbe_flickering_onto_fat_df(cls, fat_df: pd.DataFrame, pbe_flickering_df: Optional[pd.DataFrame], preferred_source_tbin: float = 0.025, start_tol_sec: float = 0.05, debug_print: bool = True) -> pd.DataFrame:
        """Left-merge PBE flickering epoch metrics onto FAT rows by session/replay/start, with cross-tbin asof fallback.

        Exact match on `(session_name, custom_replay_name, time_bin_size, start)` when the FAT row's tbin exists in
        `pbe_flickering_df`. Otherwise nearest-start asof merge from `preferred_source_tbin` (default 0.025) so 25 ms
        flickering labels annotate 75 ms Figure-4 PBE rows without changing FAT row counts.
        """
        if (fat_df is None) or (len(fat_df) == 0) or (pbe_flickering_df is None) or (len(pbe_flickering_df) == 0):
            return fat_df

        n_rows_before: int = len(fat_df)
        right_df: pd.DataFrame = deepcopy(pbe_flickering_df)
        if 'epoch_type' in right_df.columns:
            right_df = right_df[right_df['epoch_type'].astype(str).str.lower().isin(['pbe', 'ripple'])].copy()
        if len(right_df) == 0:
            if debug_print:
                print('WARN: merge_pbe_flickering_onto_fat_df: no pbe/ripple rows in pbe_flickering_df; skipping.')
            return fat_df

        reserved_join_cols = {'session_name', 'custom_replay_name', 'time_bin_size', 'start', 'stop', 'epoch_type', 'label', 'epoch_idx',
                              'delta_aligned_start_t', 'pre_post_delta_category', 'session', 'animal', 'exper_name', 'day_date'}
        transfer_col_names: List[str] = [c for c in right_df.columns if (c not in reserved_join_cols) and (c not in fat_df.columns) and (not str(c).startswith('Unnamed'))]
        if len(transfer_col_names) == 0:
            if debug_print:
                print('WARN: merge_pbe_flickering_onto_fat_df: no new flickering transfer columns to add; skipping.')
            return fat_df

        left_join_col: Optional[str] = None
        for a_candidate_col in ('parent_epoch_start_t', 'epoch_start_t', 'ripple_start_t', 'start'):
            if a_candidate_col in fat_df.columns:
                left_join_col = a_candidate_col
                break
        ## END for a_candidate_col in ('parent_epoch_start_t', 'epoch_start_t', 'ripple_start_t', 'start')....
        if left_join_col is None:
            if debug_print:
                print('WARN: merge_pbe_flickering_onto_fat_df: FAT_df missing epoch-start join column; skipping.')
            return fat_df
        if 'start' not in right_df.columns:
            if debug_print:
                print('WARN: merge_pbe_flickering_onto_fat_df: pbe_flickering_df missing "start"; skipping.')
            return fat_df

        ## Slim join frame only: do not deepcopy the full FAT table. Transfer columns are written onto fat_df in place.
        left_col_names: List[str] = [c for c in ('session_name', 'custom_replay_name', 'time_bin_size', 'known_named_decoding_epochs_type') if c in fat_df.columns]
        if left_join_col not in left_col_names:
            left_col_names.append(left_join_col)
        left_df: pd.DataFrame = fat_df.loc[:, left_col_names].copy()
        for a_df in (left_df, right_df):
            if 'session_name' in a_df.columns:
                a_df['session_name'] = a_df['session_name'].astype(str).str.replace('_', '-')
            if 'custom_replay_name' in a_df.columns:
                a_df['custom_replay_name'] = a_df['custom_replay_name'].astype(str)
                a_df['custom_replay_name'] = ExportValueNameCleaner.clean_all(name_list=a_df['custom_replay_name'].to_list(), return_only_unique=False)
                a_df['custom_replay_name'] = a_df['custom_replay_name'].str.replace('_', '-')
            if 'time_bin_size' in a_df.columns:
                a_df['time_bin_size'] = pd.to_numeric(a_df['time_bin_size'], errors='coerce')
        ## END for a_df in (left_df, right_df)....

        left_df['_flicker_join_start'] = pd.to_numeric(left_df[left_join_col], errors='coerce')
        right_df['_flicker_join_start'] = pd.to_numeric(right_df['start'], errors='coerce')

        if 'known_named_decoding_epochs_type' in left_df.columns:
            is_pbe_row = left_df['known_named_decoding_epochs_type'].isin(['pbe', 'ripple'])
        else:
            if debug_print:
                print('WARN: merge_pbe_flickering_onto_fat_df: FAT_df missing known_named_decoding_epochs_type; merging all rows.')
            is_pbe_row = pd.Series(True, index=left_df.index)

        n_pbe_rows: int = int(is_pbe_row.sum())
        if n_pbe_rows == 0:
            if debug_print:
                print('WARN: merge_pbe_flickering_onto_fat_df: no PBE/ripple rows on FAT_df; skipping.')
            return fat_df

        for a_col in transfer_col_names:
            fat_df[a_col] = np.nan
        ## END for a_col in transfer_col_names....

        left_pbe: pd.DataFrame = left_df.loc[is_pbe_row].copy()
        left_pbe = left_pbe.reset_index(names='_orig_index')
        merged_values = pd.DataFrame(index=left_pbe.index, columns=transfer_col_names, data=np.nan)
        matched_exact = pd.Series(False, index=left_pbe.index)

        exact_join_keys: List[str] = ['_flicker_join_start']
        for a_key in ('session_name', 'custom_replay_name', 'time_bin_size'):
            if (a_key in left_pbe.columns) and (a_key in right_df.columns):
                exact_join_keys.append(a_key)
        ## END for a_key in ('session_name', 'custom_replay_name', 'time_bin_size')....

        right_exact = right_df[exact_join_keys + transfer_col_names].drop_duplicates(subset=exact_join_keys, keep='first')
        exact_merged = left_pbe[exact_join_keys + ['_orig_index']].merge(right_exact, how='left', on=exact_join_keys)
        if len(exact_merged) != len(left_pbe):
            raise ValueError(f'merge_pbe_flickering_onto_fat_df: exact left-merge changed PBE row count ({len(left_pbe)} -> {len(exact_merged)}); refusing to apply')
        exact_hit = exact_merged[transfer_col_names[0]].notna()
        matched_exact.loc[exact_hit.to_numpy()] = True
        merged_values.loc[exact_hit.to_numpy(), transfer_col_names] = exact_merged.loc[exact_hit.to_numpy(), transfer_col_names].to_numpy()

        # Cross-tbin asof fallback from preferred_source_tbin for unmatched rows
        unmatched = ~matched_exact
        n_unmatched: int = int(unmatched.sum())
        n_asof_matched: int = 0
        if n_unmatched > 0:
            preferred_tbin = float(preferred_source_tbin)
            if 'time_bin_size' in right_df.columns:
                right_asof_src = right_df[np.isclose(right_df['time_bin_size'].to_numpy(dtype=float), preferred_tbin, atol=1e-9, equal_nan=False)].copy()
            else:
                right_asof_src = right_df.copy()
            if len(right_asof_src) > 0:
                asof_group_keys = [k for k in ('session_name', 'custom_replay_name') if (k in left_pbe.columns) and (k in right_asof_src.columns)]
                left_unmatched = left_pbe.loc[unmatched].copy()
                ## merge_asof forbids nulls on `on` / `by` keys; leave those rows unmatched:
                left_valid = left_unmatched['_flicker_join_start'].notna()
                for a_by_key in asof_group_keys:
                    left_valid = left_valid & left_unmatched[a_by_key].notna()
                ## END for a_by_key in asof_group_keys...
                n_skip_left: int = int((~left_valid).sum())
                left_unmatched = left_unmatched.loc[left_valid].copy()
                right_valid = right_asof_src['_flicker_join_start'].notna()
                for a_by_key in asof_group_keys:
                    right_valid = right_valid & right_asof_src[a_by_key].notna()
                ## END for a_by_key in asof_group_keys...
                right_asof_src = right_asof_src.loc[right_valid].copy()
                if debug_print and (n_skip_left > 0):
                    print(f'WARN: merge_pbe_flickering_onto_fat_df: skipping {n_skip_left} unmatched left rows with null on/by keys for asof fallback.')
                if (len(left_unmatched) > 0) and (len(right_asof_src) > 0):
                    ## Per-group merge_asof (avoids global sort+by monotonic failures):
                    asof_parts: List[pd.DataFrame] = []
                    if len(asof_group_keys) > 0:
                        left_groups = left_unmatched.groupby(asof_group_keys, sort=False, dropna=False)
                        right_grouped = {k: g for k, g in right_asof_src.groupby(asof_group_keys, sort=False, dropna=False)}
                        for group_key, left_grp in left_groups:
                            right_grp = right_grouped.get(group_key)
                            if (right_grp is None) or (len(right_grp) < 1):
                                continue
                            left_grp = left_grp.sort_values('_flicker_join_start', kind='mergesort')
                            right_grp = right_grp.sort_values('_flicker_join_start', kind='mergesort')
                            asof_parts.append(pd.merge_asof(
                                left_grp[['_orig_index', '_flicker_join_start']],
                                right_grp[['_flicker_join_start'] + transfer_col_names],
                                on='_flicker_join_start',
                                direction='nearest', tolerance=float(start_tol_sec),
                            ))
                        ## END for group_key, left_grp in left_groups...
                    else:
                        left_unmatched = left_unmatched.sort_values('_flicker_join_start', kind='mergesort')
                        right_asof_src = right_asof_src.sort_values('_flicker_join_start', kind='mergesort')
                        asof_parts.append(pd.merge_asof(
                            left_unmatched[['_orig_index', '_flicker_join_start']],
                            right_asof_src[['_flicker_join_start'] + transfer_col_names],
                            on='_flicker_join_start',
                            direction='nearest', tolerance=float(start_tol_sec),
                        ))
                    if len(asof_parts) > 0:
                        asof_merged = pd.concat(asof_parts, axis='index', ignore_index=True)
                        asof_hit = asof_merged[transfer_col_names[0]].notna()
                        n_asof_matched = int(asof_hit.sum())
                        if n_asof_matched > 0:
                            hit_orig = asof_merged.loc[asof_hit, '_orig_index'].to_numpy()
                            # map orig index -> left_pbe row position
                            orig_to_pos = {int(o): i for i, o in enumerate(left_pbe['_orig_index'].to_numpy())}
                            hit_positions = [orig_to_pos[int(o)] for o in hit_orig]
                            merged_values.iloc[hit_positions, :] = asof_merged.loc[asof_hit, transfer_col_names].to_numpy()
                        ## END if n_asof_matched > 0...
                    ## END if len(asof_parts) > 0...
                ## END if (len(left_unmatched) > 0) and (len(right_asof_src) > 0)...
            ## END if len(right_asof_src) > 0...
        ## END if n_unmatched > 0...

        for a_col in transfer_col_names:
            fat_df.loc[left_pbe['_orig_index'].to_numpy(), a_col] = merged_values[a_col].to_numpy()
        ## END for a_col in transfer_col_names....

        # Convenience boolean flags for DataFrameFilter
        if 'conf_dynamic_class' in fat_df.columns and 'is_flickering_pbe' not in fat_df.columns:
            fat_df['is_flickering_pbe'] = fat_df['conf_dynamic_class'].astype(str).str.lower().eq('flicker')
        if 'has_paused_resumed_trajectory' in fat_df.columns and 'is_paused_resumed_pbe' not in fat_df.columns:
            fat_df['is_paused_resumed_pbe'] = fat_df['has_paused_resumed_trajectory'].fillna(False).astype(bool)

        if len(fat_df) != n_rows_before:
            raise ValueError(f'merge_pbe_flickering_onto_fat_df: FAT row count changed ({n_rows_before} -> {len(fat_df)}); refusing to apply')
        n_matched: int = int(fat_df.loc[left_df.index[is_pbe_row], transfer_col_names[0]].notna().sum())
        if debug_print:
            print(f'merge_pbe_flickering_onto_fat_df: matched {n_matched}/{n_pbe_rows} PBE/ripple rows (exact={int(matched_exact.sum())}, asof={n_asof_matched}) using left start col "{left_join_col}"; added {len(transfer_col_names)} columns.')
        return fat_df


    @function_attributes(short_name=None, tags=['traj', 'phenotype', 'FAT', 'merge', 'PBE', 'spatial', 'flow'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-12-09 07:55', related_items=['merge_pbe_flickering_onto_fat_df', 'classify_both_methods'])
    @classmethod
    def merge_pbe_traj_phenotypes_onto_fat_df(cls, fat_df: pd.DataFrame, phenotypes_by_method: Optional[Dict[str, pd.DataFrame]], start_tol_sec: float = 0.05, debug_print: bool = True) -> pd.DataFrame:
        """Left-merge dual-method traj phenotype labels onto FAT PBE/ripple rows without changing row count.

        ``phenotypes_by_method`` maps method name (``spatial_pli``, ``flow``) -> per-epoch phenotype dataframe from
        ``classify_both_methods``. Transfer columns are prefixed with ``{method}_`` (e.g. ``flow_phenotype``).
        Adds ``traj_phenotype_agree`` when both methods are present.
        """
        if (fat_df is None) or (len(fat_df) == 0) or (phenotypes_by_method is None) or (len(phenotypes_by_method) == 0):
            return fat_df

        fat_df = deepcopy(fat_df)
        n_rows_before: int = len(fat_df)

        left_join_col: Optional[str] = None
        for a_candidate_col in ('parent_epoch_start_t', 'parent_epoch_start', 'epoch_start_t', 'ripple_start_t', 'start'):
            if a_candidate_col in fat_df.columns:
                left_join_col = a_candidate_col
                break
        ## END for a_candidate_col in (...)....
        if left_join_col is None:
            if debug_print:
                print('WARN: merge_pbe_traj_phenotypes_onto_fat_df: FAT_df missing epoch-start join column; skipping.')
            return fat_df

        if 'known_named_decoding_epochs_type' in fat_df.columns:
            is_pbe_row = fat_df['known_named_decoding_epochs_type'].isin(['pbe', 'ripple'])
        else:
            if debug_print:
                print('WARN: merge_pbe_traj_phenotypes_onto_fat_df: FAT_df missing known_named_decoding_epochs_type; merging all rows.')
            is_pbe_row = pd.Series(True, index=fat_df.index)

        n_pbe_rows: int = int(is_pbe_row.sum())
        if n_pbe_rows == 0:
            if debug_print:
                print('WARN: merge_pbe_traj_phenotypes_onto_fat_df: no PBE/ripple rows on FAT_df; skipping.')
            return fat_df

        reserved_cols = {'session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'method', 'start', 'stop', 'label'}
        phenotype_core_cols = ['phenotype', 'is_concurrent', 'is_time_multiplex', 'is_solo_context', 'is_non_replay',
                               'n_qualifying_runs', 'n_active_decoders', 'n_active_track_contexts', 'max_concurrent_decoders',
                               'coverage_frac', 'dominant_track_context', 'best_quality']

        left_pbe = fat_df.loc[is_pbe_row].copy()
        left_pbe = left_pbe.reset_index(names='_orig_index')
        if 'session_name' in left_pbe.columns:
            left_pbe['session_name'] = left_pbe['session_name'].astype(str).str.replace('_', '-', regex=False)
        left_pbe['_traj_join_start'] = pd.to_numeric(left_pbe[left_join_col], errors='coerce')

        merged_method_phenotype_cols: List[str] = []
        for method_name, phenotypes_df in phenotypes_by_method.items():
            if (phenotypes_df is None) or (len(phenotypes_df) == 0):
                continue
            method_key = str(method_name).strip()
            right_df = deepcopy(phenotypes_df)
            if 'session_name' in right_df.columns:
                right_df['session_name'] = right_df['session_name'].astype(str).str.replace('_', '-', regex=False)
            if 'parent_epoch_start' not in right_df.columns:
                if debug_print:
                    print(f'WARN: merge_pbe_traj_phenotypes_onto_fat_df: phenotypes for {method_key} missing parent_epoch_start; skipping.')
                continue
            right_df['_traj_join_start'] = pd.to_numeric(right_df['parent_epoch_start'], errors='coerce')

            transfer_src_cols = [c for c in phenotype_core_cols if c in right_df.columns]
            if len(transfer_src_cols) == 0:
                transfer_src_cols = [c for c in right_df.columns if (c not in reserved_cols) and (not str(c).startswith('_')) and (c not in fat_df.columns)]
            if len(transfer_src_cols) == 0:
                continue

            prefixed = {c: f'{method_key}_{c}' for c in transfer_src_cols}
            right_xfer = right_df[['_traj_join_start'] + ([c for c in ('session_name',) if c in right_df.columns]) + transfer_src_cols].copy()
            right_xfer = right_xfer.rename(columns=prefixed)
            transfer_col_names = list(prefixed.values())
            for a_col in transfer_col_names:
                if a_col not in fat_df.columns:
                    fat_df[a_col] = np.nan
            ## END for a_col in transfer_col_names....

            exact_keys = ['_traj_join_start']
            if ('session_name' in left_pbe.columns) and ('session_name' in right_xfer.columns):
                exact_keys.append('session_name')

            right_exact = right_xfer[exact_keys + transfer_col_names].drop_duplicates(subset=exact_keys, keep='first')
            exact_merged = left_pbe[exact_keys + ['_orig_index']].merge(right_exact, how='left', on=exact_keys)
            if len(exact_merged) != len(left_pbe):
                raise ValueError(f'merge_pbe_traj_phenotypes_onto_fat_df: exact left-merge changed PBE row count for {method_key} ({len(left_pbe)} -> {len(exact_merged)}); refusing to apply')

            exact_hit = exact_merged[transfer_col_names[0]].notna()
            if int(exact_hit.sum()) > 0:
                fat_df.loc[exact_merged.loc[exact_hit, '_orig_index'].to_numpy(), transfer_col_names] = exact_merged.loc[exact_hit, transfer_col_names].to_numpy()

            unmatched_mask = ~exact_hit
            n_asof = 0
            if int(unmatched_mask.sum()) > 0:
                left_unmatched = left_pbe.loc[unmatched_mask.to_numpy()].copy()
                left_valid = left_unmatched['_traj_join_start'].notna()
                if 'session_name' in exact_keys:
                    left_valid = left_valid & left_unmatched['session_name'].notna()
                left_unmatched = left_unmatched.loc[left_valid].copy()
                right_asof = right_xfer.copy()
                right_valid = right_asof['_traj_join_start'].notna()
                if 'session_name' in exact_keys:
                    right_valid = right_valid & right_asof['session_name'].notna()
                right_asof = right_asof.loc[right_valid].copy()
                asof_parts: List[pd.DataFrame] = []
                if ('session_name' in exact_keys) and (len(left_unmatched) > 0) and (len(right_asof) > 0):
                    right_grouped = {k: g for k, g in right_asof.groupby('session_name', sort=False, dropna=False)}
                    for sess_name, left_grp in left_unmatched.groupby('session_name', sort=False, dropna=False):
                        right_grp = right_grouped.get(sess_name)
                        if (right_grp is None) or (len(right_grp) < 1):
                            continue
                        left_grp = left_grp.sort_values('_traj_join_start', kind='mergesort')
                        right_grp = right_grp.sort_values('_traj_join_start', kind='mergesort')
                        asof_parts.append(pd.merge_asof(
                            left_grp[['_orig_index', '_traj_join_start']],
                            right_grp[['_traj_join_start'] + transfer_col_names],
                            on='_traj_join_start',
                            direction='nearest', tolerance=float(start_tol_sec),
                        ))
                    ## END for sess_name, left_grp in left_unmatched.groupby(...)...
                elif (len(left_unmatched) > 0) and (len(right_asof) > 0):
                    left_unmatched = left_unmatched.sort_values('_traj_join_start', kind='mergesort')
                    right_asof = right_asof.sort_values('_traj_join_start', kind='mergesort')
                    asof_parts.append(pd.merge_asof(
                        left_unmatched[['_orig_index', '_traj_join_start']],
                        right_asof[['_traj_join_start'] + transfer_col_names],
                        on='_traj_join_start',
                        direction='nearest', tolerance=float(start_tol_sec),
                    ))
                if len(asof_parts) > 0:
                    asof_merged = pd.concat(asof_parts, axis='index', ignore_index=True)
                    asof_hit = asof_merged[transfer_col_names[0]].notna()
                    n_asof = int(asof_hit.sum())
                    if n_asof > 0:
                        fat_df.loc[asof_merged.loc[asof_hit, '_orig_index'].to_numpy(), transfer_col_names] = asof_merged.loc[asof_hit, transfer_col_names].to_numpy()
            ## END if int(unmatched_mask.sum()) > 0...

            if f'{method_key}_phenotype' in transfer_col_names:
                merged_method_phenotype_cols.append(f'{method_key}_phenotype')
            n_matched_method = int(fat_df.loc[left_pbe['_orig_index'].to_numpy(), transfer_col_names[0]].notna().sum())
            if debug_print:
                print(f'merge_pbe_traj_phenotypes_onto_fat_df[{method_key}]: matched {n_matched_method}/{n_pbe_rows} (exact={int(exact_hit.sum())}, asof={n_asof}); added {len(transfer_col_names)} columns.')
        ## END for method_name, phenotypes_df in phenotypes_by_method.items()...

        if ('spatial_pli_phenotype' in fat_df.columns) and ('flow_phenotype' in fat_df.columns):
            spat = fat_df['spatial_pli_phenotype'].astype(str)
            flow = fat_df['flow_phenotype'].astype(str)
            both = fat_df['spatial_pli_phenotype'].notna() & fat_df['flow_phenotype'].notna()
            fat_df['traj_phenotype_agree'] = np.where(both, spat.eq(flow), np.nan)

        if len(fat_df) != n_rows_before:
            raise ValueError(f'merge_pbe_traj_phenotypes_onto_fat_df: FAT row count changed ({n_rows_before} -> {len(fat_df)}); refusing to apply')
        return fat_df


    @function_attributes(short_name=None, tags=['parse', 'PBE_epochs_from_subsequences', 'collected_outputs'], input_requires=[], output_provides=[], uses=['parse_filename'], used_by=['load_PBE_epochs_from_subsequences_csvs'], creation_date='2026-12-08 07:45', related_items=[])
    @classmethod
    def parse_PBE_epochs_from_subsequences_filename(cls, path: Union[Path, str], should_print_unparsable_filenames: bool = False) -> Tuple[Optional[datetime], Optional[str], Optional[str], Optional[str], Optional[str]]:
        """Parse `*(PBE_epochs_from_subsequences_df)*` basenames; fall back when Apogee embeds custom_replay in the date prefix.

        Returns:
            (export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str)
        """
        path_obj: Path = Path(path) if (not isinstance(path, Path)) else path
        stem: str = path_obj.stem if (path_obj.suffix.lower() == '.csv') else path_obj.name
        export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str = parse_filename(stem, should_print_unparsable_filenames=False, debug_print=False)
        if (session_str is not None) and (export_file_type is not None):
            return export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str

        ## Apogee fallback: date[_machine]_...-kdiba_...__custom_replay-(PBE_epochs_from_subsequences_df)_tbin-X
        session_match = re.search(r'(kdiba_[a-zA-Z0-9]+_[a-zA-Z0-9]+_[0-9\-]+_[0-9\-]+)', stem)
        tbin_match = re.search(r'_tbin-([0-9.]+)', stem)
        file_type_match = re.search(r'\((PBE_epochs_from_subsequences_df)\)', stem)
        date_match = re.match(r'^(\d{4}-\d{2}-\d{2})', stem)
        if (session_match is None) or (file_type_match is None):
            if should_print_unparsable_filenames:
                print(f'ERR: Could not parse PBE_epochs_from_subsequences filename: "{stem}"')
            return None, None, None, None, None

        session_str = str(session_match.group(1))
        export_file_type = str(file_type_match.group(1))
        decoding_time_bin_size_str = str(tbin_match.group(1)) if (tbin_match is not None) else None
        export_datetime = datetime.strptime(str(date_match.group(1)), '%Y-%m-%d') if (date_match is not None) else None
        custom_replay_name = None
        replay_match = re.search(rf'{re.escape(session_str)}__(.+?)-\(PBE_epochs_from_subsequences_df\)', stem)
        if replay_match is not None:
            custom_replay_name = str(replay_match.group(1))
        return export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str


    @function_attributes(short_name=None, tags=['load', 'PBE_epochs_from_subsequences', 'collected_outputs'], input_requires=[], output_provides=[], uses=['parse_PBE_epochs_from_subsequences_filename'], used_by=['merge_subsequence_interval_mask_onto_ripple_time_bin_df'], creation_date='2026-12-08 07:45', related_items=[])
    @classmethod
    def load_PBE_epochs_from_subsequences_csvs(cls, collected_outputs_directory: Path, preferred_tbin: float = 0.025, cuttoff_date: Optional[datetime] = None, debug_print: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Discover/load most-recent `PBE_epochs_from_subsequences_df` CSVs; prefer `preferred_tbin` per session.

        Returns:
            (all_sessions_PBE_epochs_from_subsequences_df, selected_files_df)
        """
        collected_outputs_directory = Path(collected_outputs_directory).resolve()
        Assert.path_exists(collected_outputs_directory)
        csv_paths: List[Path] = sorted(collected_outputs_directory.glob('*(PBE_epochs_from_subsequences_df)*.csv'))
        empty_intervals = pd.DataFrame(columns=['session_name', 'start', 'stop', 'custom_replay_name', 'decoding_time_bin_size', 'export_datetime', 'path'])
        empty_files = pd.DataFrame(columns=['export_datetime', 'session', 'custom_replay_name', 'file_type', 'decoding_time_bin_size_str', 'path'])
        if len(csv_paths) < 1:
            if debug_print:
                print_loud_warning(f'load_PBE_epochs_from_subsequences_csvs: no matching CSVs under {collected_outputs_directory}')
            return empty_intervals, empty_files

        parsed_rows: List[Dict[str, Any]] = []
        for a_path in csv_paths:
            export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str = cls.parse_PBE_epochs_from_subsequences_filename(a_path, should_print_unparsable_filenames=debug_print)
            if (session_str is None) or (export_file_type is None):
                continue
            if (cuttoff_date is not None) and (export_datetime is not None) and (export_datetime < cuttoff_date):
                continue
            parsed_rows.append(dict(export_datetime=export_datetime, session=session_str, custom_replay_name=custom_replay_name, file_type=export_file_type, decoding_time_bin_size_str=decoding_time_bin_size_str, path=a_path))
        ## END for a_path in csv_paths...

        if len(parsed_rows) < 1:
            if debug_print:
                print_loud_warning(f'load_PBE_epochs_from_subsequences_csvs: no parsable subsequence CSVs after filters. n_csv={len(csv_paths)}, cuttoff_date={cuttoff_date}')
            return empty_intervals, empty_files

        all_files_df: pd.DataFrame = pd.DataFrame(parsed_rows)
        all_files_df['decoding_time_bin_size'] = pd.to_numeric(all_files_df['decoding_time_bin_size_str'], errors='coerce')
        all_files_df = all_files_df.sort_values(['session', 'decoding_time_bin_size', 'export_datetime'], ascending=[True, True, False], kind='mergesort').reset_index(drop=True)

        preferred_tbin_f: float = float(preferred_tbin)
        selected_rows: List[Dict[str, Any]] = []
        for session_name, session_group in all_files_df.groupby('session', sort=False):
            preferred_group = session_group[np.isclose(session_group['decoding_time_bin_size'].to_numpy(dtype=float), preferred_tbin_f, atol=1e-9, equal_nan=False)]
            if len(preferred_group) > 0:
                selected_rows.append(preferred_group.iloc[0].to_dict())
            else:
                selected_rows.append(session_group.iloc[0].to_dict())
        ## END for session_name, session_group in all_files_df.groupby('session', sort=False)...

        selected_files_df: pd.DataFrame = pd.DataFrame(selected_rows).reset_index(drop=True)
        loaded_parts: List[pd.DataFrame] = []
        for _, file_row in selected_files_df.iterrows():
            a_path = Path(file_row['path'])
            a_df: pd.DataFrame = pd.read_csv(a_path, index_col=0)
            if ('start' not in a_df.columns) or ('stop' not in a_df.columns):
                if ('start_t' in a_df.columns) and ('end_t' in a_df.columns):
                    a_df['start'] = pd.to_numeric(a_df['start_t'], errors='coerce')
                    a_df['stop'] = pd.to_numeric(a_df['end_t'], errors='coerce')
                else:
                    if debug_print:
                        print(f'WARN: load_PBE_epochs_from_subsequences_csvs: missing start/stop in {a_path.name}; skipping.')
                    continue
            a_df['start'] = pd.to_numeric(a_df['start'], errors='coerce')
            a_df['stop'] = pd.to_numeric(a_df['stop'], errors='coerce')
            a_df = a_df[np.isfinite(a_df['start'].to_numpy(dtype=float)) & np.isfinite(a_df['stop'].to_numpy(dtype=float)) & (a_df['stop'] > a_df['start'])].copy()
            a_df['session_name'] = str(file_row['session'])
            a_df['custom_replay_name'] = file_row.get('custom_replay_name', None)
            a_df['decoding_time_bin_size'] = file_row.get('decoding_time_bin_size', np.nan)
            a_df['export_datetime'] = file_row.get('export_datetime', None)
            a_df['path'] = str(a_path)
            loaded_parts.append(a_df)
        ## END for _, file_row in selected_files_df.iterrows()...

        if len(loaded_parts) < 1:
            return empty_intervals, selected_files_df

        all_sessions_df: pd.DataFrame = pd.concat(loaded_parts, axis='index', ignore_index=True)
        all_sessions_df = all_sessions_df.drop_duplicates(subset=['session_name', 'start', 'stop'], keep='first').reset_index(drop=True)
        if debug_print:
            print(f'load_PBE_epochs_from_subsequences_csvs: selected {len(selected_files_df)} session CSV(s); {len(all_sessions_df)} unique intervals (preferred_tbin={preferred_tbin_f}).')
        return all_sessions_df, selected_files_df


    @function_attributes(short_name=None, tags=['parse', 'spatial_subsequences', 'collected_outputs'], input_requires=[], output_provides=[], uses=['parse_filename'], used_by=['load_spatial_subsequences_csvs'], creation_date='2026-12-08 19:15', related_items=[])
    @classmethod
    def parse_spatial_subsequences_filename(cls, path: Union[Path, str], should_print_unparsable_filenames: bool = False) -> Tuple[Optional[datetime], Optional[str], Optional[str], Optional[str], Optional[str]]:
        """Parse `*(spatial_subsequences_df)*` basenames; fall back when Apogee embeds custom_replay in the date prefix.

        Returns:
            (export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str)
        """
        path_obj: Path = Path(path) if (not isinstance(path, Path)) else path
        stem: str = path_obj.stem if (path_obj.suffix.lower() == '.csv') else path_obj.name
        export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str = parse_filename(stem, should_print_unparsable_filenames=False, debug_print=False)
        if (session_str is not None) and (export_file_type is not None):
            return export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str

        ## Apogee fallback: date[_machine]_...-kdiba_...__custom_replay-(spatial_subsequences_df)_tbin-X
        session_match = re.search(r'(kdiba_[a-zA-Z0-9]+_[a-zA-Z0-9]+_[0-9\-]+_[0-9\-]+)', stem)
        tbin_match = re.search(r'_tbin-([0-9.]+)', stem)
        file_type_match = re.search(r'\((spatial_subsequences_df|spatial_subsequences_v2_df)\)', stem)
        date_match = re.match(r'^(\d{4}-\d{2}-\d{2})', stem)
        if (session_match is None) or (file_type_match is None):
            if should_print_unparsable_filenames:
                print(f'ERR: Could not parse spatial_subsequences filename: "{stem}"')
            return None, None, None, None, None

        session_str = str(session_match.group(1))
        export_file_type = str(file_type_match.group(1))
        decoding_time_bin_size_str = str(tbin_match.group(1)) if (tbin_match is not None) else None
        export_datetime = datetime.strptime(str(date_match.group(1)), '%Y-%m-%d') if (date_match is not None) else None
        custom_replay_name = None
        replay_match = re.search(rf'{re.escape(session_str)}__(.+?)-\((?:spatial_subsequences_df|spatial_subsequences_v2_df)\)', stem)
        if replay_match is not None:
            custom_replay_name = str(replay_match.group(1))
        return export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str


    @function_attributes(short_name=None, tags=['load', 'spatial_subsequences', 'collected_outputs'], input_requires=[], output_provides=[], uses=['parse_spatial_subsequences_filename'], used_by=[], creation_date='2026-12-08 19:15', related_items=[])
    @classmethod
    def load_spatial_subsequences_csvs(cls, collected_outputs_directory: Path, preferred_tbin: float = 0.025, cuttoff_date: Optional[datetime] = None, debug_print: bool = True, algorithm: str = 'v2') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Discover/load most-recent spatial-subsequence CSVs; prefer `preferred_tbin` per session.

        Default ``algorithm='v2'`` loads ``(spatial_subsequences_v2_df)`` exports (``SpatialSubsequenceExtraction`` v2 columns). Pass ``algorithm='v1'`` for the older ``(spatial_subsequences_df)`` CSVs.

        Returns:
            (all_sessions_spatial_subsequences_df, selected_files_df)
        """
        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction

        collected_outputs_directory = Path(collected_outputs_directory).resolve()
        Assert.path_exists(collected_outputs_directory)
        is_v2: bool = (str(algorithm) == 'v2')
        data_identifier: str = '(spatial_subsequences_v2_df)' if is_v2 else '(spatial_subsequences_df)'
        csv_paths: List[Path] = sorted(collected_outputs_directory.glob(f'*{data_identifier}*.csv'))
        spatial_cols: List[str] = list(SpatialSubsequenceExtraction.SPATIAL_SUBSEQUENCE_COLUMNS_V2 if is_v2 else SpatialSubsequenceExtraction.SPATIAL_SUBSEQUENCE_COLUMNS)
        empty_intervals = pd.DataFrame(columns=spatial_cols + ['session_name', 'custom_replay_name', 'decoding_time_bin_size', 'export_datetime', 'path'])
        empty_files = pd.DataFrame(columns=['export_datetime', 'session', 'custom_replay_name', 'file_type', 'decoding_time_bin_size_str', 'path'])
        if len(csv_paths) < 1:
            if debug_print:
                print_loud_warning(f'load_spatial_subsequences_csvs: no matching CSVs under {collected_outputs_directory}')
            return empty_intervals, empty_files

        parsed_rows: List[Dict[str, Any]] = []
        for a_path in csv_paths:
            export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str = cls.parse_spatial_subsequences_filename(a_path, should_print_unparsable_filenames=debug_print)
            if (session_str is None) or (export_file_type is None):
                continue
            if (cuttoff_date is not None) and (export_datetime is not None) and (export_datetime < cuttoff_date):
                continue
            parsed_rows.append(dict(export_datetime=export_datetime, session=session_str, custom_replay_name=custom_replay_name, file_type=export_file_type, decoding_time_bin_size_str=decoding_time_bin_size_str, path=a_path))
        ## END for a_path in csv_paths...

        if len(parsed_rows) < 1:
            if debug_print:
                print_loud_warning(f'load_spatial_subsequences_csvs: no parsable spatial subsequence CSVs after filters. n_csv={len(csv_paths)}, cuttoff_date={cuttoff_date}, algorithm={algorithm}')
            return empty_intervals, empty_files

        all_files_df: pd.DataFrame = pd.DataFrame(parsed_rows)
        all_files_df['decoding_time_bin_size'] = pd.to_numeric(all_files_df['decoding_time_bin_size_str'], errors='coerce')
        all_files_df = all_files_df.sort_values(['session', 'decoding_time_bin_size', 'export_datetime'], ascending=[True, True, False], kind='mergesort').reset_index(drop=True)

        preferred_tbin_f: float = float(preferred_tbin)
        selected_rows: List[Dict[str, Any]] = []
        for session_name, session_group in all_files_df.groupby('session', sort=False):
            preferred_group = session_group[np.isclose(session_group['decoding_time_bin_size'].to_numpy(dtype=float), preferred_tbin_f, atol=1e-9, equal_nan=False)]
            if len(preferred_group) > 0:
                selected_rows.append(preferred_group.iloc[0].to_dict())
            else:
                selected_rows.append(session_group.iloc[0].to_dict())
        ## END for session_name, session_group in all_files_df.groupby('session', sort=False)...

        selected_files_df: pd.DataFrame = pd.DataFrame(selected_rows).reset_index(drop=True)
        loaded_parts: List[pd.DataFrame] = []
        for _, file_row in selected_files_df.iterrows():
            a_path = Path(file_row['path'])
            a_df: pd.DataFrame = pd.read_csv(a_path, index_col=0)
            if len(a_df) < 1:
                a_df = pd.DataFrame(columns=spatial_cols)
            for col_name in ('start_t', 'end_t', 'parent_epoch_start', 'parent_epoch_stop', 'start_bin', 'end_bin', 'n_member_bins', 'n_intrusion_bins', 'total_distance_traveled', 'track_coverage_score', 'n_decoders_in_joint', 'direction', 'epoch_idx', 'joint_subsequence_idx',
                             'displacement_cm', 'span_cm', 'duration_s', 'speed_cm_per_s', 'linear_fit_r', 'max_step_cm', 'mean_pli_score', 'mean_mass_share', 'mean_active_cells', 'n_decoders_in_joint_nonredundant'):
                if col_name in a_df.columns:
                    a_df[col_name] = pd.to_numeric(a_df[col_name], errors='coerce')
            ## END for col_name in (...)...
            if 'redundant_with' in a_df.columns:
                a_df['redundant_with'] = a_df['redundant_with'].astype(object).where(a_df['redundant_with'].notna(), '').astype(str) ## '' is written to CSV and read back as NaN
            if is_v2 and ('algorithm' not in a_df.columns):
                a_df['algorithm'] = 'v2'

            if ('start_t' in a_df.columns) and ('end_t' in a_df.columns) and (len(a_df) > 0):
                a_df = a_df[np.isfinite(a_df['start_t'].to_numpy(dtype=float)) & np.isfinite(a_df['end_t'].to_numpy(dtype=float)) & (a_df['end_t'] > a_df['start_t'])].copy()
            a_df['session_name'] = str(file_row['session'])
            a_df['custom_replay_name'] = file_row.get('custom_replay_name', None)
            a_df['decoding_time_bin_size'] = file_row.get('decoding_time_bin_size', np.nan)
            a_df['export_datetime'] = file_row.get('export_datetime', None)
            a_df['path'] = str(a_path)
            loaded_parts.append(a_df)
        ## END for _, file_row in selected_files_df.iterrows()...

        if len(loaded_parts) < 1:
            return empty_intervals, selected_files_df

        all_sessions_df: pd.DataFrame = pd.concat(loaded_parts, axis='index', ignore_index=True)
        dedupe_subset = [c for c in ['session_name', 'epoch_idx', 'joint_subsequence_idx', 'decoder_name', 'start_t', 'end_t'] if c in all_sessions_df.columns]
        if len(dedupe_subset) > 0:
            all_sessions_df = all_sessions_df.drop_duplicates(subset=dedupe_subset, keep='first').reset_index(drop=True)
        if debug_print:
            print(f'load_spatial_subsequences_csvs: selected {len(selected_files_df)} session CSV(s); {len(all_sessions_df)} unique rows (preferred_tbin={preferred_tbin_f}).')
        return all_sessions_df, selected_files_df


    @function_attributes(short_name=None, tags=['parse', 'posterior_flow_trajectories', 'collected_outputs'], input_requires=[], output_provides=[], uses=['parse_filename'], used_by=['load_posterior_flow_trajectories_csvs'], creation_date='2026-12-08 22:02', related_items=[])
    @classmethod
    def parse_posterior_flow_trajectories_filename(cls, path: Union[Path, str], should_print_unparsable_filenames: bool = False) -> Tuple[Optional[datetime], Optional[str], Optional[str], Optional[str], Optional[str]]:
        """Parse `*(posterior_flow_trajectories_df)*` basenames; fall back when Apogee embeds custom_replay in the date prefix.

        Returns:
            (export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str)
        """
        path_obj: Path = Path(path) if (not isinstance(path, Path)) else path
        stem: str = path_obj.stem if (path_obj.suffix.lower() == '.csv') else path_obj.name
        export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str = parse_filename(stem, should_print_unparsable_filenames=False, debug_print=False)
        if (session_str is not None) and (export_file_type is not None):
            return export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str

        ## Apogee fallback: date[_machine]_...-kdiba_...__custom_replay-(posterior_flow_trajectories_df)_tbin-X
        session_match = re.search(r'(kdiba_[a-zA-Z0-9]+_[a-zA-Z0-9]+_[0-9\-]+_[0-9\-]+)', stem)
        tbin_match = re.search(r'_tbin-([0-9.]+)', stem)
        file_type_match = re.search(r'\((posterior_flow_trajectories_df)\)', stem)
        date_match = re.match(r'^(\d{4}-\d{2}-\d{2})', stem)
        if (session_match is None) or (file_type_match is None):
            if should_print_unparsable_filenames:
                print(f'ERR: Could not parse posterior_flow_trajectories filename: "{stem}"')
            return None, None, None, None, None

        session_str = str(session_match.group(1))
        export_file_type = str(file_type_match.group(1))
        decoding_time_bin_size_str = str(tbin_match.group(1)) if (tbin_match is not None) else None
        export_datetime = datetime.strptime(str(date_match.group(1)), '%Y-%m-%d') if (date_match is not None) else None
        custom_replay_name = None
        replay_match = re.search(rf'{re.escape(session_str)}__(.+?)-\(posterior_flow_trajectories_df\)', stem)
        if replay_match is not None:
            custom_replay_name = str(replay_match.group(1))
        return export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str


    @function_attributes(short_name=None, tags=['load', 'posterior_flow_trajectories', 'collected_outputs'], input_requires=[], output_provides=[], uses=['parse_posterior_flow_trajectories_filename'], used_by=[], creation_date='2026-12-08 22:02', related_items=[])
    @classmethod
    def load_posterior_flow_trajectories_csvs(cls, collected_outputs_directory: Path, preferred_tbin: float = 0.025, cuttoff_date: Optional[datetime] = None, debug_print: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Discover/load most-recent `posterior_flow_trajectories_df` CSVs; prefer `preferred_tbin` per session.

        Returns:
            (all_sessions_posterior_flow_trajectories_df, selected_files_df)
        """
        flow_cols: List[str] = ['epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'decoder_name', 'start_bin', 'end_bin', 'start_t', 'end_t', 'direction', 'n_bins', 'travel_cm', 'smoothness', 'detail', 'mean_coherence', 'score']
        collected_outputs_directory = Path(collected_outputs_directory).resolve()
        Assert.path_exists(collected_outputs_directory)
        csv_paths: List[Path] = sorted(collected_outputs_directory.glob('*(posterior_flow_trajectories_df)*.csv'))
        empty_intervals = pd.DataFrame(columns=flow_cols + ['session_name', 'custom_replay_name', 'decoding_time_bin_size', 'export_datetime', 'path'])
        empty_files = pd.DataFrame(columns=['export_datetime', 'session', 'custom_replay_name', 'file_type', 'decoding_time_bin_size_str', 'path'])
        if len(csv_paths) < 1:
            if debug_print:
                print(f'load_posterior_flow_trajectories_csvs: no matching CSVs under {collected_outputs_directory}')
            return empty_intervals, empty_files

        parsed_rows: List[Dict[str, Any]] = []
        for a_path in csv_paths:
            export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str = cls.parse_posterior_flow_trajectories_filename(a_path, should_print_unparsable_filenames=debug_print)
            if (session_str is None) or (export_file_type is None):
                continue
            if (cuttoff_date is not None) and (export_datetime is not None) and (export_datetime < cuttoff_date):
                continue
            parsed_rows.append(dict(export_datetime=export_datetime, session=session_str, custom_replay_name=custom_replay_name, file_type=export_file_type, decoding_time_bin_size_str=decoding_time_bin_size_str, path=a_path))
        ## END for a_path in csv_paths...

        if len(parsed_rows) < 1:
            if debug_print:
                print('load_posterior_flow_trajectories_csvs: no parsable posterior flow trajectory CSVs after filters.')
            return empty_intervals, empty_files

        all_files_df: pd.DataFrame = pd.DataFrame(parsed_rows)
        all_files_df['decoding_time_bin_size'] = pd.to_numeric(all_files_df['decoding_time_bin_size_str'], errors='coerce')
        all_files_df = all_files_df.sort_values(['session', 'decoding_time_bin_size', 'export_datetime'], ascending=[True, True, False], kind='mergesort').reset_index(drop=True)

        preferred_tbin_f: float = float(preferred_tbin)
        selected_rows: List[Dict[str, Any]] = []
        for session_name, session_group in all_files_df.groupby('session', sort=False):
            preferred_group = session_group[np.isclose(session_group['decoding_time_bin_size'].to_numpy(dtype=float), preferred_tbin_f, atol=1e-9, equal_nan=False)]
            if len(preferred_group) > 0:
                selected_rows.append(preferred_group.iloc[0].to_dict())
            else:
                selected_rows.append(session_group.iloc[0].to_dict())
        ## END for session_name, session_group in all_files_df.groupby('session', sort=False)...

        selected_files_df: pd.DataFrame = pd.DataFrame(selected_rows).reset_index(drop=True)
        loaded_parts: List[pd.DataFrame] = []
        for _, file_row in selected_files_df.iterrows():
            a_path = Path(file_row['path'])
            a_df: pd.DataFrame = pd.read_csv(a_path, index_col=0)
            if len(a_df) < 1:
                a_df = pd.DataFrame(columns=flow_cols)
            for col_name in ('epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'start_bin', 'end_bin', 'start_t', 'end_t', 'direction', 'n_bins', 'travel_cm', 'smoothness', 'detail', 'mean_coherence', 'score'):
                if col_name in a_df.columns:
                    a_df[col_name] = pd.to_numeric(a_df[col_name], errors='coerce')
            ## END for col_name in (...)...

            if ('start_t' in a_df.columns) and ('end_t' in a_df.columns) and (len(a_df) > 0):
                a_df = a_df[np.isfinite(a_df['start_t'].to_numpy(dtype=float)) & np.isfinite(a_df['end_t'].to_numpy(dtype=float)) & (a_df['end_t'] > a_df['start_t'])].copy()
            a_df['session_name'] = str(file_row['session'])
            a_df['custom_replay_name'] = file_row.get('custom_replay_name', None)
            a_df['decoding_time_bin_size'] = file_row.get('decoding_time_bin_size', np.nan)
            a_df['export_datetime'] = file_row.get('export_datetime', None)
            a_df['path'] = str(a_path)
            loaded_parts.append(a_df)
        ## END for _, file_row in selected_files_df.iterrows()...

        if len(loaded_parts) < 1:
            return empty_intervals, selected_files_df

        all_sessions_df: pd.DataFrame = pd.concat(loaded_parts, axis='index', ignore_index=True)
        dedupe_subset = [c for c in ['session_name', 'epoch_idx', 'decoder_name', 'start_t', 'end_t'] if c in all_sessions_df.columns]
        if len(dedupe_subset) > 0:
            all_sessions_df = all_sessions_df.drop_duplicates(subset=dedupe_subset, keep='first').reset_index(drop=True)
        if debug_print:
            print(f'load_posterior_flow_trajectories_csvs: selected {len(selected_files_df)} session CSV(s); {len(all_sessions_df)} unique rows (preferred_tbin={preferred_tbin_f}).')
        return all_sessions_df, selected_files_df


    @function_attributes(short_name=None, tags=['merge', 'interval', 'predicate', 'time_bin'], input_requires=[], output_provides=[], uses=[], used_by=['merge_subsequence_interval_mask_onto_ripple_time_bin_df', 'merge_spatial_subsequence_interval_mask_onto_ripple_time_bin_df'], creation_date='2026-12-09 15:20', related_items=[])
    @classmethod
    def apply_interval_overlap_mask_onto_ripple_time_bin_df(cls, all_sessions_ripple_time_bin_df: pd.DataFrame, intervals_df: Optional[pd.DataFrame], mask_column_name: str, preferred_tbin: float = 0.025, start_col: str = 'start', stop_col: str = 'stop', debug_print: bool = True) -> pd.DataFrame:
        """Attach boolean overlap mask for bins falling in any interval row (`start_col`/`stop_col`).

        Overlap rule matches batch in-place masking: `max(b0, st) < min(b1, en)`.
        Bin edges use `start`/`stop` when present; else `t_bin_center ± time_bin_size/2`.
        Accepts alias columns `start_t`/`end_t` when `start`/`stop` are absent on `intervals_df`.
        """
        out_df: pd.DataFrame = deepcopy(all_sessions_ripple_time_bin_df)
        n_rows_before: int = len(out_df)
        out_df[mask_column_name] = False
        if (intervals_df is None) or (len(intervals_df) < 1) or (len(out_df) < 1) or ('session_name' not in out_df.columns):
            if debug_print:
                print_loud_warning(f'apply_interval_overlap_mask_onto_ripple_time_bin_df: no intervals or empty time-bin df; {mask_column_name}=False.')
            return out_df

        iv_df: pd.DataFrame = deepcopy(intervals_df)
        if (start_col not in iv_df.columns) or (stop_col not in iv_df.columns):
            if ('start_t' in iv_df.columns) and ('end_t' in iv_df.columns):
                iv_df[start_col] = pd.to_numeric(iv_df['start_t'], errors='coerce')
                iv_df[stop_col] = pd.to_numeric(iv_df['end_t'], errors='coerce')
            elif ('start' in iv_df.columns) and ('stop' in iv_df.columns):
                iv_df[start_col] = pd.to_numeric(iv_df['start'], errors='coerce')
                iv_df[stop_col] = pd.to_numeric(iv_df['stop'], errors='coerce')
            else:
                raise ValueError(f'apply_interval_overlap_mask_onto_ripple_time_bin_df: intervals_df needs {start_col}/{stop_col} or start_t/end_t (have={list(iv_df.columns)})')
        if 'session_name' not in iv_df.columns:
            raise ValueError('apply_interval_overlap_mask_onto_ripple_time_bin_df: intervals_df missing session_name')

        has_start_stop: bool = ('start' in out_df.columns) and ('stop' in out_df.columns)
        has_center: bool = 't_bin_center' in out_df.columns
        if (not has_start_stop) and (not has_center):
            raise ValueError('apply_interval_overlap_mask_onto_ripple_time_bin_df: need start/stop or t_bin_center on ripple time-bin df.')

        mask_arr = np.zeros((len(out_df),), dtype=bool)
        out_session = out_df['session_name'].astype(str).to_numpy()
        for session_name, session_intervals in iv_df.groupby('session_name', sort=False):
            session_key: str = str(session_name)
            row_idxs = np.flatnonzero(out_session == session_key)
            if len(row_idxs) < 1:
                ## try underscore/dash normalized match once:
                session_key_alt: str = session_key.replace('_', '-')
                row_idxs = np.flatnonzero(np.asarray([str(s).replace('_', '-') for s in out_session]) == session_key_alt)
            if len(row_idxs) < 1:
                continue

            starts_arr = pd.to_numeric(session_intervals[start_col], errors='coerce').to_numpy(dtype=float)
            stops_arr = pd.to_numeric(session_intervals[stop_col], errors='coerce').to_numpy(dtype=float)
            finite_iv = np.isfinite(starts_arr) & np.isfinite(stops_arr) & (stops_arr > starts_arr)
            starts_arr = starts_arr[finite_iv]
            stops_arr = stops_arr[finite_iv]
            if len(starts_arr) < 1:
                continue
            order = np.argsort(starts_arr, kind='mergesort')
            starts_arr = starts_arr[order]
            stops_arr = stops_arr[order]

            if has_start_stop:
                b0_arr = pd.to_numeric(out_df.iloc[row_idxs]['start'], errors='coerce').to_numpy(dtype=float)
                b1_arr = pd.to_numeric(out_df.iloc[row_idxs]['stop'], errors='coerce').to_numpy(dtype=float)
            else:
                centers = pd.to_numeric(out_df.iloc[row_idxs]['t_bin_center'], errors='coerce').to_numpy(dtype=float)
                if 'time_bin_size' in out_df.columns:
                    half_dt = 0.5 * pd.to_numeric(out_df.iloc[row_idxs]['time_bin_size'], errors='coerce').to_numpy(dtype=float)
                else:
                    half_dt = np.full((len(row_idxs),), 0.5 * float(preferred_tbin), dtype=float)
                half_dt = np.where(np.isfinite(half_dt), half_dt, 0.5 * float(preferred_tbin))
                b0_arr = centers - half_dt
                b1_arr = centers + half_dt

            for local_i, (b0, b1) in enumerate(zip(b0_arr, b1_arr)):
                if (not np.isfinite(b0)) or (not np.isfinite(b1)) or (b1 <= b0):
                    continue
                i1 = int(np.searchsorted(starts_arr, float(b1), side='left'))
                if (i1 > 0) and np.any(stops_arr[:i1] > float(b0)):
                    mask_arr[int(row_idxs[local_i])] = True
            ## END for local_i, (b0, b1) in enumerate(zip(b0_arr, b1_arr))...
        ## END for session_name, session_intervals in iv_df.groupby('session_name', sort=False)...

        out_df[mask_column_name] = mask_arr
        if len(out_df) != n_rows_before:
            raise ValueError(f'apply_interval_overlap_mask_onto_ripple_time_bin_df: row count changed ({n_rows_before} -> {len(out_df)}); refusing to apply')
        if debug_print:
            n_iv = int(len(iv_df.drop_duplicates(subset=['session_name', start_col, stop_col]))) if ({start_col, stop_col}.issubset(iv_df.columns)) else int(len(iv_df))
            print(f'apply_interval_overlap_mask_onto_ripple_time_bin_df: {int(mask_arr.sum())}/{len(out_df)} bins True for "{mask_column_name}" from ~{n_iv} interval(s).')
        return out_df


    @function_attributes(short_name=None, tags=['merge', 'PBE_epochs_from_subsequences', 'predicate', 'time_bin'], input_requires=[], output_provides=[], uses=['load_PBE_epochs_from_subsequences_csvs', 'apply_interval_overlap_mask_onto_ripple_time_bin_df'], used_by=[], creation_date='2026-12-08 07:45', related_items=[])
    @classmethod
    def merge_subsequence_interval_mask_onto_ripple_time_bin_df(cls, collected_outputs_directory: Path, all_sessions_ripple_time_bin_df: pd.DataFrame, preferred_tbin: float = 0.025, cuttoff_date: Optional[datetime] = None, mask_column_name: str = 'is_in_passing_heuristic_subsequence', debug_print: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Attach boolean overlap mask for bins falling in any loaded `PBE_epochs_from_subsequences_df` interval."""
        intervals_df, selected_files_df = cls.load_PBE_epochs_from_subsequences_csvs(collected_outputs_directory=collected_outputs_directory, preferred_tbin=preferred_tbin, cuttoff_date=cuttoff_date, debug_print=debug_print)
        out_df = cls.apply_interval_overlap_mask_onto_ripple_time_bin_df(all_sessions_ripple_time_bin_df=all_sessions_ripple_time_bin_df, intervals_df=intervals_df, mask_column_name=mask_column_name, preferred_tbin=preferred_tbin, debug_print=False)
        if debug_print:
            n_true = int(out_df[mask_column_name].astype(bool).sum()) if (mask_column_name in out_df.columns) else 0
            merge_msg: str = f'merge_subsequence_interval_mask_onto_ripple_time_bin_df: {n_true}/{len(out_df)} bins True for "{mask_column_name}" from {int(selected_files_df.shape[0])} session CSV(s).'
            if (int(selected_files_df.shape[0]) < 1) or (n_true < 1):
                print_loud_warning(merge_msg)
            else:
                print(merge_msg)
        return out_df, intervals_df


    @function_attributes(short_name=None, tags=['merge', 'spatial_subsequences', 'predicate', 'time_bin', 'fig5'], input_requires=[], output_provides=[], uses=['apply_interval_overlap_mask_onto_ripple_time_bin_df'], used_by=[], creation_date='2026-12-09 15:20', related_items=['load_spatial_subsequences_csvs'])
    @classmethod
    def merge_spatial_subsequence_interval_mask_onto_ripple_time_bin_df(cls, all_sessions_ripple_time_bin_df: pd.DataFrame, all_sessions_spatial_subsequences_df: Optional[pd.DataFrame], mask_column_name: str = 'is_in_spatial_trajectory_subsequence', preferred_tbin: float = 0.025, debug_print: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Attach overlap mask for ripple time bins inside any spatial-subsequence window (`start_t`/`end_t`).

        Dedupes intervals on ``(session_name, start_t, end_t)`` so multi-decoder joint members do not inflate masking work.
        """
        intervals_df: pd.DataFrame = pd.DataFrame() if (all_sessions_spatial_subsequences_df is None) else deepcopy(all_sessions_spatial_subsequences_df)
        if len(intervals_df) > 0:
            if ('start_t' in intervals_df.columns) and ('end_t' in intervals_df.columns):
                intervals_df['start'] = pd.to_numeric(intervals_df['start_t'], errors='coerce')
                intervals_df['stop'] = pd.to_numeric(intervals_df['end_t'], errors='coerce')
            if {'session_name', 'start', 'stop'}.issubset(intervals_df.columns):
                intervals_df = intervals_df.dropna(subset=['session_name', 'start', 'stop']).drop_duplicates(subset=['session_name', 'start', 'stop'], keep='first').reset_index(drop=True)
        out_df = cls.apply_interval_overlap_mask_onto_ripple_time_bin_df(all_sessions_ripple_time_bin_df=all_sessions_ripple_time_bin_df, intervals_df=intervals_df, mask_column_name=mask_column_name, preferred_tbin=preferred_tbin, start_col='start', stop_col='stop', debug_print=debug_print)
        return out_df, intervals_df


    @function_attributes(short_name=None, tags=['merge', 'correlation'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-18 11:33', related_items=[])
    @classmethod
    def _subfn_perform_add_merged_complete_epoch_stats_df(cls, a_paired_main_ripple_df: pd.DataFrame, an_all_sessions_merged_complete_epoch_stats_df: pd.DataFrame,
                                                          comparison_must_match_column_names=None, comparison_must_match_non_temporal_column_names=None, desired_transfer_col_names=None,
                                                          ):
        """ adds the columns in `desired_transfer_col_names` to the dataframe `a_paired_main_ripple_df`

        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionHelpers
        an_all_sessions_merged_complete_epoch_stats_df = AcrossSessionHelpers._subfn_perform_add_merged_complete_epoch_stats_df(a_paired_main_ripple_df=deepcopy(all_sessions_all_scores_ripple_df), an_all_sessions_merged_complete_epoch_stats_df=deepcopy(all_sessions_merged_complete_epoch_stats_df))
        an_all_sessions_merged_complete_epoch_stats_df

        """
        # from pyphocorehelpers.DataStructure.data_structure_builders import cartesian_product
        from neuropy.utils.indexing_helpers import NumpyHelpers
        
        if comparison_must_match_column_names is None:
            comparison_must_match_column_names = ['custom_replay_name', 'session_name', 'start', 'stop']
            
        if comparison_must_match_non_temporal_column_names is None:
            comparison_must_match_non_temporal_column_names = ['custom_replay_name', 'session_name']
            
        if desired_transfer_col_names is None:
            desired_transfer_col_names = ['Long_BestDir_quantile', 'Short_BestDir_quantile', 'best_overall_quantile']
            

        # an_all_sessions_merged_complete_epoch_stats_df['best_overall_quantile']
        len(an_all_sessions_merged_complete_epoch_stats_df)
        
        if (len(desired_transfer_col_names)==3) and (desired_transfer_col_names[-1] not in an_all_sessions_merged_complete_epoch_stats_df.columns):
            # e.g. ['Long_BestDir_quantile', 'Short_BestDir_quantile', 'best_overall_quantile']
            derived_column_name: str = desired_transfer_col_names[-1] # derived_column_name -- e.g. 'best_overall_quantile'
            an_all_sessions_merged_complete_epoch_stats_df[derived_column_name] = np.nanmax(an_all_sessions_merged_complete_epoch_stats_df[desired_transfer_col_names[:-1]], axis=1)
            
        # if 'best_overall_quantile' not in an_all_sessions_merged_complete_epoch_stats_df.columns:
        #     an_all_sessions_merged_complete_epoch_stats_df['best_overall_quantile'] = np.nanmax(an_all_sessions_merged_complete_epoch_stats_df[['Long_BestDir_quantile', 'Short_BestDir_quantile']], axis=1)

        # assert (a_paired_main_ripple_df['ripple_start_t'] == a_paired_main_ripple_df['start']).all()
        # a_paired_main_ripple_df[['start', 'stop']]

        # # Shared columns for comparison
        # comparison_must_match_column_names = ['custom_replay_name', 'session_name', 'start', 'stop']
        # comparison_must_match_non_temporal_column_names = ['custom_replay_name', 'session_name']
        # desired_transfer_col_names = ['Long_BestDir_quantile', 'Short_BestDir_quantile', 'best_overall_quantile']
        
        target_df = deepcopy(a_paired_main_ripple_df) # 'df1'
        source_df = deepcopy(an_all_sessions_merged_complete_epoch_stats_df) # 'df2'

        # _preferred_form_session_names = deepcopy(df1['session_name'].unique()) ## the one with underscores like "kdiba_gor01_one_2006-6-08_14-26-15"
        target_df['session_name'] = target_df['session_name'].str.replace('_','-') # replace both with hyphens so they match
        source_df['session_name'] = source_df['session_name'].str.replace('_','-') # replace both with hyphens so they match

        ## Clean up!
        target_df['custom_replay_name'] = ExportValueNameCleaner.clean_all(name_list=target_df['custom_replay_name'].to_list(), return_only_unique=False)
        source_df['custom_replay_name'] = ExportValueNameCleaner.clean_all(name_list=source_df['custom_replay_name'].to_list(), return_only_unique=False)

        target_df['custom_replay_name'] = target_df['custom_replay_name'].str.replace('_','-') # replace both with hyphens so they match
        source_df['custom_replay_name'] = source_df['custom_replay_name'].str.replace('_','-') # replace both with hyphens so they match
        
        # df1['custom_replay_name'] = df1['custom_replay_name'].str.replace('withNormalComputedReplays-qclu-[1, 2, 4, 6, 7, 9]-frateThresh-1.0-withNormalComputedReplays-frateThresh-1.0-qclu-[1, 2, 4, 6, 7, 9]',
        #                                                                   'withNormalComputedReplays-qclu-[1, 2, 4, 6, 7, 9]-frateThresh-1.0') ## drop invalid duplicated versions
        

        # _compare_form_session_names = deepcopy(df1['session_name'].unique())
        # _compare_to_preferred_session_name_map = dict(zip(_compare_form_session_names, _preferred_form_session_names)) # used to replace desired session names when done

        df1_unique_values_dict = {k:deepcopy(target_df[k].unique().tolist()) for k in comparison_must_match_non_temporal_column_names}
        df2_unique_values_dict = {k:deepcopy(source_df[k].unique().tolist()) for k in comparison_must_match_non_temporal_column_names}

        combined_shared_unique_values_dict = {}
        for k in comparison_must_match_non_temporal_column_names:
            combined_shared_unique_values_dict[k] = tuple(set(df1_unique_values_dict[k]).intersection(df2_unique_values_dict[k]))
            

        # new_name_list = ExportValueNameCleaner.clean_all(name_list=all_sessions_MultiMeasure_ripple_df['custom_replay_name'].unique().tolist())
        # new_name_list
        # combined_shared_unique_value_tuples, param_sweep_option_n_values = parameter_sweeps(smooth=[(None, None), (0.5, 0.5), (1.0, 1.0), (2.0, 2.0), (5.0, 5.0)], grid_bin=[(1,1),(5,5),(10,10)])
        combined_shared_unique_value_dicts, param_sweep_option_n_values = parameter_sweeps(**combined_shared_unique_values_dict)

        for a_values_dict in combined_shared_unique_value_dicts:
            # a_values_dict
            df1_matches_all_conditions = NumpyHelpers.logical_generic(np.logical_and, *[target_df[k] == v for k, v in a_values_dict.items()])
            df2_matches_all_conditions = NumpyHelpers.logical_generic(np.logical_and, *[source_df[k] == v for k, v in a_values_dict.items()])
            active_df1 = target_df[df1_matches_all_conditions][comparison_must_match_column_names]
            active_df2 = source_df[df2_matches_all_conditions][comparison_must_match_column_names + desired_transfer_col_names]
            # (active_df1.shape, active_df2.shape)
            ## drop duplicates    
            # active_df1 = active_df1.drop_duplicates(ignore_index=True) # df1 should have duplicates for each time_bin_size
            active_df2 = active_df2.drop_duplicates(ignore_index=True) # df2 should have no duplicates. 
            active_df2 = active_df2.drop_duplicates(ignore_index=True, subset=['start', 'stop'])
            # (active_df1.shape, active_df2.shape)
            ## for each start, stop in `active_df2`, find matching values in active_df1
            for a_row in active_df2.itertuples(index=True):
                is_df1_row_matching = NumpyHelpers.logical_generic(np.logical_and, *[(active_df1['start'] == a_row.start), (active_df1['stop'] == a_row.stop)])
                _df1_row_matching_indicies = active_df1[is_df1_row_matching].index ## get the indicies
                ## perform the update inline:
                for an_update_col_name in desired_transfer_col_names:
                    target_df.loc[_df1_row_matching_indicies, an_update_col_name] = getattr(a_row, an_update_col_name) # a_row.Long_BestDir_quantile
                    a_paired_main_ripple_df.loc[_df1_row_matching_indicies, an_update_col_name] = getattr(a_row, an_update_col_name) # a_row.Long_BestDir_quantile

                # # matching_df1_update_tuples.append([_df1_row_matching_indicies, a_row.Long_BestDir_quantile, a_row.Short_BestDir_quantile])
                
            # unique_start_stop = active_df2[['start', 'stop']].unique()
            # unique_start_stop
            
        # a_paired_main_ripple_df = df1
        return a_paired_main_ripple_df
    

    @function_attributes(short_name=None, tags=['merge', 'time_bin', 'correlation'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-18 11:33', related_items=[])
    @classmethod
    def _subfn_perform_add_stats_to_time_bins_df(cls, a_paired_epoch_stats_df: pd.DataFrame, an_epoch_time_bin_df: pd.DataFrame,
                                                          comparison_must_match_column_names=None, comparison_must_match_non_temporal_column_names=None, desired_transfer_col_names=None,
                                                          ):
        """ adds the columns `desired_transfer_col_names` from `a_paired_epoch_stats_df` to the dataframe `an_epoch_time_bin_df`

        
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionHelpers

        an_epoch_time_bin_df = AcrossSessionHelpers._subfn_perform_add_stats_to_time_bins_df(a_paired_epoch_stats_df=deepcopy(all_sessions_MultiMeasure_ripple_df),
             an_epoch_time_bin_df=deepcopy(all_sessions_ripple_time_bin_df))
        an_epoch_time_bin_df
        
        # all_sessions_ripple_time_bin_df = an_epoch_time_bin_df ## assign

        """
        # from pyphocorehelpers.DataStructure.data_structure_builders import cartesian_product
        from neuropy.utils.indexing_helpers import NumpyHelpers
        
        if comparison_must_match_column_names is None:
            # epoch_idx_col_name: str = 'epoch_idx'
            # epoch_idx_col_name: str = 'label' # for 'all_sessions_all_scores_ripple_df', doesn't quite work
            epoch_idx_col_name: str = 'ripple_idx' # for 'all_sessions_MultiMeasure_ripple_df',
            comparison_must_match_column_names = ['session_name', 'custom_replay_name', 'time_bin_size', epoch_idx_col_name]
            
        if comparison_must_match_non_temporal_column_names is None:
            comparison_must_match_non_temporal_column_names = comparison_must_match_column_names
            
        if desired_transfer_col_names is None:
            desired_transfer_col_names = ['Long_BestDir_quantile', 'Short_BestDir_quantile', 'best_overall_quantile', 'wcorr_z_long', 'wcorr_z_short', 'best_overall_wcorr_z']
            
        ## add the corresponding column to `an_epoch_time_bin_df` if it is missing
        epoch_idx_match_col_name: str = comparison_must_match_column_names[-1]
        if (epoch_idx_match_col_name not in an_epoch_time_bin_df) and ('parent_epoch_label' in an_epoch_time_bin_df):
            ## make the needed epoch index column in time_bin
            an_epoch_time_bin_df[epoch_idx_match_col_name] = an_epoch_time_bin_df['parent_epoch_label']
        
        if (len(desired_transfer_col_names)==3) and (desired_transfer_col_names[-1] not in an_epoch_time_bin_df.columns):
            # e.g. ['Long_BestDir_quantile', 'Short_BestDir_quantile', 'best_overall_quantile']
            derived_column_name: str = desired_transfer_col_names[-1] # derived_column_name -- e.g. 'best_overall_quantile'
            an_epoch_time_bin_df[derived_column_name] = np.nanmax(an_epoch_time_bin_df[desired_transfer_col_names[:-1]], axis=1)

        source_df = deepcopy(a_paired_epoch_stats_df) ## "df1"
        target_df = deepcopy(an_epoch_time_bin_df)

        # _preferred_form_session_names = deepcopy(df1['session_name'].unique()) ## the one with underscores like "kdiba_gor01_one_2006-6-08_14-26-15"
        target_df['session_name'] = target_df['session_name'].str.replace('_','-') # replace both with hyphens so they match
        source_df['session_name'] = source_df['session_name'].str.replace('_','-') # replace both with hyphens so they match

        ## Clean up!
        target_df['custom_replay_name'] = ExportValueNameCleaner.clean_all(name_list=target_df['custom_replay_name'].to_list(), return_only_unique=False)
        source_df['custom_replay_name'] = ExportValueNameCleaner.clean_all(name_list=source_df['custom_replay_name'].to_list(), return_only_unique=False)

        target_df['custom_replay_name'] = target_df['custom_replay_name'].str.replace('_','-') # replace both with hyphens so they match
        source_df['custom_replay_name'] = source_df['custom_replay_name'].str.replace('_','-') # replace both with hyphens so they match
        
        # df1['custom_replay_name'] = df1['custom_replay_name'].str.replace('withNormalComputedReplays-qclu-[1, 2, 4, 6, 7, 9]-frateThresh-1.0-withNormalComputedReplays-frateThresh-1.0-qclu-[1, 2, 4, 6, 7, 9]',
        #                                                                   'withNormalComputedReplays-qclu-[1, 2, 4, 6, 7, 9]-frateThresh-1.0') ## drop invalid duplicated versions
        

        # _compare_form_session_names = deepcopy(df1['session_name'].unique())
        # _compare_to_preferred_session_name_map = dict(zip(_compare_form_session_names, _preferred_form_session_names)) # used to replace desired session names when done

        df1_unique_values_dict = {k:deepcopy(target_df[k].unique().tolist()) for k in comparison_must_match_non_temporal_column_names}
        df2_unique_values_dict = {k:deepcopy(source_df[k].unique().tolist()) for k in comparison_must_match_non_temporal_column_names}

        combined_shared_unique_values_dict = {}
        for k in comparison_must_match_non_temporal_column_names:
            combined_shared_unique_values_dict[k] = tuple(set(df1_unique_values_dict[k]).intersection(df2_unique_values_dict[k]))
            
        # new_name_list = ExportValueNameCleaner.clean_all(name_list=all_sessions_MultiMeasure_ripple_df['custom_replay_name'].unique().tolist())
        # new_name_list
        combined_shared_unique_value_dicts, param_sweep_option_n_values = parameter_sweeps(**combined_shared_unique_values_dict)

        # start_idx_name: str = 'start'
        start_idx_name: str = 'ripple_idx'
        
        for a_values_dict in combined_shared_unique_value_dicts:
            # a_values_dict
            target_df_matches_all_conditions = NumpyHelpers.logical_generic(np.logical_and, *[target_df[k] == v for k, v in a_values_dict.items()])
            source_df_matches_all_conditions = NumpyHelpers.logical_generic(np.logical_and, *[source_df[k] == v for k, v in a_values_dict.items()])
            active_target_df = target_df[target_df_matches_all_conditions][comparison_must_match_column_names]
            active_source_df = source_df[source_df_matches_all_conditions][comparison_must_match_column_names + desired_transfer_col_names]
            ## drop duplicates    
            # active_df1 = active_df1.drop_duplicates(ignore_index=True) # df1 should have duplicates for each time_bin_size
            active_source_df = active_source_df.drop_duplicates(ignore_index=True) # df2 should have no duplicates. 
            active_source_df = active_source_df.drop_duplicates(ignore_index=True, subset=[start_idx_name, ])
            ## for each start, stop in `active_df2`, find matching values in active_df1
            for a_row in active_source_df.itertuples(index=True):
                is_target_df_row_matching = NumpyHelpers.logical_generic(np.logical_and, *[(active_target_df[start_idx_name] == a_row.ripple_idx), ])
                _target_df_row_matching_indicies = active_target_df[is_target_df_row_matching].index ## get the indicies
                ## perform the update inline:
                for an_update_col_name in desired_transfer_col_names:
                    target_df.loc[_target_df_row_matching_indicies, an_update_col_name] = getattr(a_row, an_update_col_name) # a_row.Long_BestDir_quantile
                    an_epoch_time_bin_df.loc[_target_df_row_matching_indicies, an_update_col_name] = getattr(a_row, an_update_col_name) # a_row.Long_BestDir_quantile

                # # matching_df1_update_tuples.append([_df1_row_matching_indicies, a_row.Long_BestDir_quantile, a_row.Short_BestDir_quantile])
                

    
        return an_epoch_time_bin_df
    

    @function_attributes(short_name=None, tags=['filesystem', 'copy', 'file', 'session_folder'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-11-19 06:02', related_items=[])
    @classmethod
    def _copy_exported_files_from_session_folder_to_collected_outputs(cls, target_dir: Path, BATCH_DATE_TO_USE = '2024-11-19', cuttoff_date = datetime(2024, 11, 16), is_dry_run:bool=True, debug_print:bool=False, custom_file_globs_dict=None, find_most_recent_files_kwargs=None, rename_backup_basename_fn: Optional[Callable]=None, session_rel_search_dir: str = 'output/', global_data_root_parent_path: Optional[Path] = None):
        """ Extracts the output files (.pkl, .h5, etc) from the individual session folders to the target folder

        session_rel_search_dir (str): relative path under each session folder to search. Defaults to 'output/'.
            Use '' or '.' to search the session root (e.g. for loadedSessPickle*.pkl).

        global_data_root_parent_path (Optional[Path]): root under which session folders are resolved (e.g. .../Data).
            If None, the first extant path from the hardcoded list is used.

        
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionHelpers

        
        
        def _across_session_h5_output_basename_fn(session_context: Optional[IdentifyingContext], session_descr: Optional[str], basename: str, *args, separator_char: str = "_"):
            if session_context is not None:
                session_descr = session_context.session_name # '2006-6-07_16-40-19'
            _filename_list = [BATCH_DATE_TO_USE, session_descr, basename]
            if len(args) > 0:
                _filename_list.extend([str(a_part) for a_part in args if a_part is not None])
            return separator_char.join(_filename_list)


            
        copy_dict, moved_files_dict_files = AcrossSessionHelpers._copy_exported_files_from_session_folder_to_collected_outputs(BATCH_DATE_TO_USE='2024-11-19', cuttoff_date=datetime(2024, 11, 16), target_dir=collected_outputs_directory, rename_backup_basename_fn=_across_session_h5_output_basename_fn, is_dry_run=False)
        copy_dict

        ## Specify which files to match:    
        copy_dict, moved_files_dict_files = AcrossSessionHelpers._copy_exported_files_from_session_folder_to_collected_outputs(BATCH_DATE_TO_USE='2024-11-19', cuttoff_date=datetime(2024, 11, 16), target_dir=collected_outputs_directory, custom_file_globs_dict={
           'pkl': '*.pkl',
           'csv': '*ripple_WCorrShuffle_df*.csv',
           'h5': '*.h5',
        }, rename_backup_basename_fn=_across_session_h5_output_basename_fn, is_dry_run=False)
        copy_dict

        ## Pipeline pickles at session root (not under output/):
        copy_dict, moved_files_dict_files = AcrossSessionHelpers._copy_exported_files_from_session_folder_to_collected_outputs(
            BATCH_DATE_TO_USE='2024-11-19', cuttoff_date=datetime(2024, 11, 16), target_dir=collected_outputs_directory,
            custom_file_globs_dict={'pipeline_pkl': '*loadedSessPickle*.pkl'},
            session_rel_search_dir='',  # session root (not output/)
            rename_backup_basename_fn=_across_session_h5_output_basename_fn, is_dry_run=False)
        
        
        
        NOTE: Very similar to 
        
        copy_dict = ConcreteSessionFolder.build_backup_copydict(good_session_concrete_folders, target_dir=target_dir, backup_mode=BackupMethods.CommonTargetDirectory, rename_backup_basename_fn=_across_session_h5_output_basename_fn,
        #  only_include_file_types=['h5'],
            only_include_file_types=[], # exclude the un-parameterized pipeline_results.h5
            custom_file_types_dict=custom_file_types_dict) # , rename_backup_suffix=BATCH_DATE_TO_USE
        copy_dict

        

        """
        # from pyphoplacecellanalysis.General.Batch.runBatch import get_file_path_if_file_exists
        # from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import copy_session_folder_files_to_target_dir
        from pyphocorehelpers.Filesystem.path_helpers import copy_movedict
        from neuropy.core.user_annotations import UserAnnotationsManager
        from pyphoplacecellanalysis.General.Batch.runBatch import ConcreteSessionFolder, BackupMethods
        # from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import find_csv_files, find_HDF5_files, find_pkl_files


        def _default_rename_basename_fn(session_context: Optional[IdentifyingContext], session_descr: Optional[str], basename: str, *args, separator_char: str = "_"):
            _filename_list = []
            if session_context is not None:
                session_descr = session_context.session_name # '2006-6-07_16-40-19'
            if session_descr is not None:
                _filename_list.append(session_descr)
            _filename_list.append(basename)
            if len(args) > 0:
                _filename_list.extend([str(a_part) for a_part in args if a_part is not None])
            return separator_char.join(_filename_list)


        included_session_contexts = UserAnnotationsManager.get_hardcoded_good_sessions()
        
        if global_data_root_parent_path is not None:
            global_data_root_parent_path = Path(global_data_root_parent_path) # .resolve()
            if not global_data_root_parent_path.exists():
                raise FileNotFoundError(f'user-provided `global_data_root_parent_path` does not exist: {global_data_root_parent_path}')
        else:
            known_global_data_root_parent_paths = [Path('/Users/pho/data'), Path(r'/nfs/turbo/umms-kdiba/Data'), Path(r'/media/halechr/MAX/Data'), Path(r'W:/Data'), Path(r'/home/halechr/FastData'), Path(r'/Volumes/MoverNew/data')] # Path(r'/home/halechr/cloud/turbo/Data'), , Path(r'/nfs/turbo/umms-kdiba/Data'), Path(r'/home/halechr/turbo/Data'), 
            global_data_root_parent_path = find_first_extant_path(known_global_data_root_parent_paths)
            assert global_data_root_parent_path.exists(), f"auto-discovered global_data_root_parent_path: {global_data_root_parent_path} does not exist! Is the right computer's config commented out above?"
        good_session_concrete_folders = ConcreteSessionFolder.build_concrete_session_folders(global_data_root_parent_path, included_session_contexts)
        session_basedirs_dict: Dict[IdentifyingContext, Path] = {a_session_folder.context:a_session_folder.path for a_session_folder in good_session_concrete_folders}

        # """ 
        # /nfs/turbo/umms-kdiba/Data/KDIBA/gor01/one/2006-6-12_15-55-31/output/2024-11-18_1130PM-kdiba_gor01_one_2006-6-12_15-55-31__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_1.0-(ripple_WCorrShuffle_df)_tbin-0.025.csv
        # /nfs/turbo/umms-kdiba/Data/KDIBA/gor01/one/2006-6-12_15-55-31/output/2024-11-18_1130PM_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_1.0_standalone_all_shuffles_wcorr_array.mat
        # /nfs/turbo/umms-kdiba/Data/KDIBA/gor01/one/2006-6-12_15-55-31/output/2024-11-18_1130PM_withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_1.0_standalone_wcorr_ripple_shuffle_data_only_1028.pkl
        # """


        all_found_files_df_dict = {}

        # all_found_parsed_csv_files_df_dict = {}
        # all_found_pkl_files_dict = {}
        # all_found_pipeline_pkl_files_dict = {}
        # all_found_global_pkl_files_dict = {}
        # all_found_pipeline_h5_files_dict = {}
        
        if custom_file_globs_dict is None:
            custom_file_globs_dict = {
            #    'pkl': '*.pkl',
               'csv': '*.csv',
            #    'h5': '*.h5',
            }

        if find_most_recent_files_kwargs is None:
            find_most_recent_files_kwargs = dict(should_fallback_to_filesystem_modification_datetime=True, should_print_unparsable_filenames=False, debug_print=debug_print)

        copy_dict = {}

        # scripts_output_path
        for a_good_session_concrete_folder, a_session_basedir in zip(good_session_concrete_folders, session_basedirs_dict):
            session_descr: str = a_good_session_concrete_folder.context.get_description()
            
            if debug_print:
                print(f'a_good_session_concrete_folder: "{a_good_session_concrete_folder}", a_session_basedir: "{a_session_basedir}", session_descr: "{session_descr}"')
                
            should_skip_session: bool = True

            # '' / '.' / None → session root; otherwise join relative path under session.path
            _rel = (session_rel_search_dir or '').strip().strip('/\\')
            if _rel in ('', '.'):
                a_session_search_folder = a_good_session_concrete_folder.path
            else:
                a_session_search_folder = a_good_session_concrete_folder.path.joinpath(_rel)
            
            if a_good_session_concrete_folder.context in included_session_contexts:
                should_skip_session = False
            else:
                should_skip_session = True
                
            # if a_good_session_concrete_folder.context in excluded_session_contexts:
            #     should_skip_session = True
            if should_skip_session:
                if debug_print:
                    print(f'skipping excluded session: {a_good_session_concrete_folder.context}')
            else:
                all_found_custom_glob_files_dict = {}
                all_found_custom_glob_parsed_files_df_dict = {}
                
                for k, a_glob in custom_file_globs_dict.items():
                    
                    if a_session_search_folder.exists():
                        all_found_custom_glob_files_dict[k] = list(a_session_search_folder.glob(a_glob))
                    else:
                        all_found_custom_glob_files_dict[k] = []
                    _, a_most_recent_parsed_files_df, all_parsed_files_df  = find_most_recent_files(found_session_export_paths=all_found_custom_glob_files_dict[k], cuttoff_date=cuttoff_date, **find_most_recent_files_kwargs)
                    a_most_recent_parsed_files_df['filename'] = a_most_recent_parsed_files_df['path'].map(lambda x: x.name)
                    
                    ## Build desired filepaths optionally using the `rename_backup_basename_fn` to rename them
                    # a_most_recent_parsed_files_df['desired_filepath'] = a_most_recent_parsed_files_df['path'].map(lambda x: target_dir.joinpath(x.name))
                    desired_filepaths = []
                    # a_most_recent_parsed_files_df['desired_filepath'] = []
                    for src_file in a_most_recent_parsed_files_df['path']:
                        basename: str = src_file.stem
                        if rename_backup_basename_fn is not None:
                            final_dest_basename:str = rename_backup_basename_fn(a_good_session_concrete_folder.context, session_descr, basename)
                        else:
                            final_dest_basename:str = basename ## raw basename

                        final_dest_name:str = f'{final_dest_basename}{src_file.suffix}'
                        if debug_print:
                            print(f'\tfinal_dest_name: {final_dest_name}')
                        dest_path: Path = target_dir.joinpath(final_dest_name).resolve()
                        # a_most_recent_parsed_files_df['desired_filepath'].append(dest_path)
                        desired_filepaths.append(dest_path)
                    ## END for src_fi..
                    assert len(desired_filepaths) == len(a_most_recent_parsed_files_df), f"len(a_most_recent_parsed_files_df): {len(a_most_recent_parsed_files_df)} != len(desired_filepaths): {len(desired_filepaths)}"
                    a_most_recent_parsed_files_df['desired_filepath'] = desired_filepaths

                    all_found_custom_glob_parsed_files_df_dict[k] = deepcopy(a_most_recent_parsed_files_df)
                    
                    # a_parsed_files_df = a_parsed_files_df[a_parsed_files_df['file_type'] == 'ripple_WCorrShuffle_df'] ## only consider 'ripple_WCorrShuffle_df' files
                    # all_found_parsed_csv_files_df_dict[a_session_basedir] = deepcopy(a_most_recent_parsed_files_df)
                    all_found_files_df_dict[a_session_basedir] = deepcopy(a_most_recent_parsed_files_df)
                    _temp_desired_copy_dict = dict(zip(a_most_recent_parsed_files_df['path'].to_list(), a_most_recent_parsed_files_df['desired_filepath'].to_list()))





                    # custom_file_types_dict = dict(zip(parsed_csv_files_df['filename'].to_list(), parsed_csv_files_df['path'].to_list()))
                    
                    ## this is okay/safe because the keys are absolute paths so each session folder will add unique entries
                    copy_dict.update(_temp_desired_copy_dict) 
                ## END for k, a_glob in cus...
        ## END for a_good_session_concrete_folder, a_session_ba            


        ## OUTPUTS: copy_dict

        if not is_dry_run:
            copied_files_dict_files = copy_movedict(copy_dict)
            print(F'copied: {len(copied_files_dict_files)} files!')
            
        else:
            print(f'is_dry_run == True, so not actually copying...')
            copied_files_dict_files = None
        return copy_dict, copied_files_dict_files


    @function_attributes(short_name=None, tags=['filesystem', 'copy', 'file', 'gen_scripts', 'scripts_folder', 'session_folder'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-06-11 07:18', related_items=['try_move_pickle_files_on_GL'])
    @classmethod
    def _copy_exported_files_from_gen_script_session_folders(cls, target_dir: Path, computation_script_paths: List[Path], global_data_root_parent_path: Path, is_dry_run:bool=True, debug_print:bool=False):
        """ 
        #TODO 2025-06-11 07:31: - [ ] Seems nearly identical (and maybe worse) than `try_move_pickle_files_on_GL`
        

        moved_dict = copy_files_from_gen_script_session_folders(computation_script_paths=computation_script_paths)
        
        """
        from pyphocorehelpers.Filesystem.path_helpers import try_perform_move


        # Hardcoded included_session_contexts:
        included_session_contexts = UserAnnotationsManager.get_hardcoded_good_sessions()
        good_session_concrete_folders = ConcreteSessionFolder.build_concrete_session_folders(global_data_root_parent_path, included_session_contexts)

        script_output_folders = [Path(v).parent for v in computation_script_paths]


        session_basedirs_dict: Dict[IdentifyingContext, Path] = {a_session_folder.context:a_session_folder.path for a_session_folder in good_session_concrete_folders}

        excluded_session_keys = ['kdiba_pin01_one_fet11-01_12-58-54', 'kdiba_gor01_one_2006-6-08_14-26-15', 'kdiba_gor01_two_2006-6-07_16-40-19']
        excluded_session_contexts = [IdentifyingContext(**dict(zip(IdentifyingContext._get_session_context_keys(), v.split('_', maxsplit=3)))) for v in excluded_session_keys]
        # excluded_session_contexts


        try_perform_move_kwargs = dict(is_dryrun=is_dry_run, allow_overwrite_existing=False)


        all_found_pkl_files_dict = {}
        all_found_pipeline_pkl_files_dict = {}
        all_found_global_pkl_files_dict = {}
        all_found_pipeline_h5_files_dict = {}

        copy_dict = {}
        moved_dict = {}

        # scripts_output_path
        for a_good_session_concrete_folder, a_session_basedir, a_script_folder in zip(good_session_concrete_folders, session_basedirs_dict, script_output_folders):
            if debug_print:
                print(f'a_good_session_concrete_folder: {a_good_session_concrete_folder}, a_session_basedir: {a_session_basedir}. a_script_folder: {a_script_folder}')
            if a_good_session_concrete_folder.context in excluded_session_contexts:
                if debug_print:
                    print(f'skipping excluded session: {a_good_session_concrete_folder.context}')
            else:
                all_found_global_pkl_files_dict[a_session_basedir] = list(a_script_folder.glob('global_computation_results*.pkl'))
                
                for a_global_file in all_found_global_pkl_files_dict[a_session_basedir]:
                    ## iterate through the found global files:
                    target_file = a_good_session_concrete_folder.global_computation_result_pickle.with_name(a_global_file.name)
                    copy_dict[a_global_file] = target_file
                    # if not is_dryrun:
                    ## perform the move/copy
                    was_success = try_perform_move(src_file=a_global_file, target_file=target_file, **try_perform_move_kwargs)
                    if was_success:
                        moved_dict[a_file] = target_file
                all_found_pipeline_pkl_files_dict[a_session_basedir] = list(a_script_folder.glob('loadedSessPickle*.pkl'))
                for a_file in all_found_pipeline_pkl_files_dict[a_session_basedir]:
                    ## iterate through the found global files:
                    target_file = a_good_session_concrete_folder.session_pickle.with_name(a_file.name)
                    copy_dict[a_file] = target_file
                    # if not is_dryrun:
                    ## perform the move/copy
                    was_success = try_perform_move(src_file=a_file, target_file=target_file, **try_perform_move_kwargs)
                    if was_success:
                        moved_dict[a_file] = target_file
                all_found_pipeline_h5_files_dict[a_session_basedir] = list(a_script_folder.glob('loadedSessPickle*.h5'))
                for a_file in all_found_pipeline_h5_files_dict[a_session_basedir]:
                    ## iterate through the found global files:
                    target_file = a_good_session_concrete_folder.pipeline_results_h5.with_name(a_file.name)
                    copy_dict[a_file] = target_file
                    # if not is_dryrun:
                    ## perform the move/copy
                    was_success = try_perform_move(src_file=a_file, target_file=target_file, **try_perform_move_kwargs)
                    if was_success:
                        moved_dict[a_file] = target_file
                # all_found_pkl_files_dict[a_session_basedir] = find_pkl_files(a_script_folder)

        ## discover .pkl files in the root of each folder:
        # all_found_pipeline_pkl_files_dict
        # all_found_global_pkl_files_dict
        ## OUTPUTS: copy_dict
        # copy_dict
        return moved_dict


    @function_attributes(short_name=None, tags=['IMPORTANT', 'figure', 'plot'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-08-25 15:10', related_items=[])
    @classmethod
    def plot_session_delta_relative_start_stop_times(cls, t_delta_df: pd.DataFrame, plot_text_labels: bool = True, plot_delta_t_rel: bool=False):
        """ Plots the session start/stop times relative to one another so view how well it can align to the t_delta shift
        
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionHelpers
        
        fig, ax = AcrossSessionHelpers.plot_session_delta_relative_start_stop_times(t_delta_df=t_delta_df)
        
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        
        try:
            t_delta_df = deepcopy(t_delta_df).reset_index(drop=False, names=['sess_name'])
        except Exception as e:
            # raise e
            pass
        # t_delta_df = deepcopy(t_delta_df).reset_index(drop=False, names=['sess_name'])
        t_delta_df['duration'] = t_delta_df['delta_aligned_t_end'] - t_delta_df['delta_aligned_t_start']
        t_delta_df['delta_aligned_t_mid'] = t_delta_df['delta_aligned_t_start'] + (t_delta_df['delta_aligned_t_end'] - t_delta_df['delta_aligned_t_start'])/2.0

        fig, ax = plt.subplots()

        # prev_y: float = 0.0
        ## plot the range
        num_sessions: int = len(t_delta_df)
        cmap = plt.get_cmap('rainbow', num_sessions)
        single_session_y_height: float = 1.0/float(num_sessions)

        for i, a_row in enumerate(t_delta_df.itertuples()):
            ## iterate through each row:
            y_offset: float = (float(i)/float(num_sessions))
            ## just plot these to begin

            if plot_delta_t_rel:
                x0 = a_row.delta_aligned_t_start
                x1 = a_row.delta_aligned_t_end
            else:
                ## plot all realtive to zero
                x0 = a_row.t_start
                x1 = a_row.t_end
                
            width = x1 - x0
            
            # ax.broken_barh([(x0, x1)], (y_offset, single_session_y_height), color=cmap(i)) ## DOES NOT WORK, WAY TOO SMALL
            rectangle = patches.Rectangle((x0, y_offset), width, single_session_y_height, angle=0, edgecolor='black', facecolor=cmap(i), fill=True)
            ax.add_patch(rectangle)

            ## Add text centered in at the midpoint with the session naeme
            if plot_text_labels:
                ax.text(x0, y_offset, f'{a_row.sess_name}')
            # prev_y = y_offset

        ## plot the delta x=0 line
        if plot_delta_t_rel:
            t_delta = 0
        else:
            ## plot all realtive to zero
            t_delta = a_row.t_delta
            
        if plot_delta_t_rel:
            ax.vlines([0.0], 0, 1.0, colors='black', linestyles='dashed', label='Delta')
            
        return fig, ax



# ==================================================================================================================== #
# 2024-11-15 - `across_session_identity` dataframe helper                                                              #
# ==================================================================================================================== #

@pd.api.extensions.register_dataframe_accessor("across_session_identity")
class AcrossSessionIdentityDataframeAccessor:
    """ Describes a dataframe with at least a neuron_id (aclu) column. Provides functionality regarding building globally (across-sessions) unique neuron identifiers.
    

    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionIdentityDataframeAccessor


    """
   
    def __init__(self, pandas_obj):
        self._validate(pandas_obj)
        self._obj = pandas_obj

    @staticmethod
    def _validate(obj):
        """ verify there is a column that identifies the spike's neuron, the type of cell of this neuron ('neuron_type'), and the timestamp at which each spike occured ('t'||'t_rel_seconds') """
        if not isinstance(obj, pd.DataFrame):
            raise ValueError(f"object must be a pandas Dataframe but is of type: {type(obj)}!\nobj: {obj}")


    @classmethod
    def perform_add_session_df_columns(cls, df: pd.DataFrame, session_name: str, time_bin_size: float=None, custom_replay_source: Optional[str]=None,
                               t_start: Optional[float]=None, curr_session_t_delta: Optional[float]=None, t_end: Optional[float]=None, time_col: str=None, end_time_col_name: Optional[str]=None, **kwargs) -> pd.DataFrame:
        """ adds session-specific information to the marginal dataframes 
    
        Added Columns: ['session_name', 'time_bin_size', 'delta_aligned_start_t', 'pre_post_delta_category', 'maze_id']

        Usage:
            # Add the maze_id to the active_filter_epochs so we can see how properties change as a function of which track the replay event occured on:
            session_name: str = curr_active_pipeline.session_name
            t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
            df = df.across_session_identity.add_session_df_columns(session_name=session_name, time_bin_size=None, curr_session_t_delta=t_delta, time_col='ripple_start_t')
            a_ripple_df = a_ripple_df.across_session_identity.add_session_df_columns(session_name=session_name, time_bin_size=None, curr_session_t_delta=t_delta, time_col='ripple_start_t')
    
        """
        from neuropy.core.epoch import EpochsAccessor
        from neuropy.utils.mixins.time_slicing import TimeColumnAliasesProtocol

        should_raise_exception_on_fail: bool = kwargs.pop('should_raise_exception_on_fail', False)
        

        df['session_name'] = session_name
        
        if custom_replay_source is not None:
            df['custom_replay_source'] = custom_replay_source

        if time_bin_size is not None:
            df['time_bin_size'] = np.full((len(df), ), time_bin_size)
        if curr_session_t_delta is not None:
            if time_col is None:
                # time_col = 'start' # 'ripple_start_t' for ripples, etc
                time_col: str = TimeColumnAliasesProtocol.find_first_extant_suitable_columns_name(df, col_connonical_name='start', required_columns_synonym_dict={"start":['begin','start_t','ripple_start_t'], "stop":['end','stop_t']}, should_raise_exception_on_fail=should_raise_exception_on_fail)
                
            if end_time_col_name is None:
                end_time_col_name: str = TimeColumnAliasesProtocol.find_first_extant_suitable_columns_name(df, col_connonical_name='stop', required_columns_synonym_dict={"start":['begin','start_t','ripple_start_t'], "stop":['end','stop_t']}, should_raise_exception_on_fail=should_raise_exception_on_fail)

            if time_col is not None:
                if time_col not in df.columns:
                    if should_raise_exception_on_fail:
                        raise ValueError(f'time_col: "{time_col}" not in df.columns: {list(df.columns)}')
                else:
                    df['delta_aligned_start_t'] = df[time_col] - curr_session_t_delta
                    ## Add 'pre_post_delta_category' helper column:
                    df['pre_post_delta_category'] = 'post-delta'
                    df.loc[(df['delta_aligned_start_t'] <= 0.0), 'pre_post_delta_category'] = 'pre-delta'
                    if (t_start is not None) and (t_end is not None) and (end_time_col_name is not None):
                        try:
                            df = EpochsAccessor.add_maze_id_if_needed(epochs_df=df, t_start=t_start, t_delta=curr_session_t_delta, t_end=t_end, start_time_col_name=time_col, end_time_col_name=end_time_col_name) # Adds Columns: ['maze_id']
                        except (AttributeError, KeyError) as e:
                            print(f'could not add the "maze_id" column to the dataframe (err: {e})\n\tlikely because it lacks valid "t_start" or "t_end" columns. df.columns: {list(df.columns)}. Skipping.')
                            if should_raise_exception_on_fail:
                                raise
                        except Exception as e:
                            raise e

        return df




    def add_session_df_columns(self, session_name: str, time_bin_size: float=None, custom_replay_source: Optional[str]=None,
                               t_start: Optional[float]=None, curr_session_t_delta: Optional[float]=None, t_end: Optional[float]=None, time_col: str=None, end_time_col_name: Optional[str]=None, **kwargs) -> pd.DataFrame:
        """         
        Added Columns: ['session_name', 'time_bin_size', 'delta_aligned_start_t', 'pre_post_delta_category', 'maze_id']

        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionIdentityDataframeAccessor

            # Add the maze_id to the active_filter_epochs so we can see how properties change as a function of which track the replay event occured on:
            session_name: str = curr_active_pipeline.session_name
            t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
            df = df.across_session_identity.add_session_df_columns(session_name=session_name, time_bin_size=None, curr_session_t_delta=t_delta, time_col='ripple_start_t')
            a_ripple_df = a_ripple_df.across_session_identity.add_session_df_columns(session_name=session_name, time_bin_size=None, curr_session_t_delta=t_delta, time_col='ripple_start_t')
    
        """
        df: pd.DataFrame = deepcopy(self._obj)
        return self.perform_add_session_df_columns(df=df, session_name=session_name, time_bin_size=time_bin_size, custom_replay_source=custom_replay_source, t_start=t_start, curr_session_t_delta=curr_session_t_delta, t_end=t_end, time_col=time_col, end_time_col_name=end_time_col_name, **kwargs)



    def add_session_df_columns_from_pipeline(self, curr_active_pipeline, time_bin_size: float=None, custom_replay_source: Optional[str]=None, time_col: str=None, end_time_col_name: Optional[str]=None, **kwargs) -> pd.DataFrame:
        """         
        Added Columns: ['session_name', 'time_bin_size', 'delta_aligned_start_t', 'pre_post_delta_category', 'maze_id']

        Usage:
            from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionIdentityDataframeAccessor

            # Add the maze_id to the active_filter_epochs so we can see how properties change as a function of which track the replay event occured on:
            df = df.across_session_identity.add_session_df_columns_from_pipeline(curr_active_pipeline=curr_active_pipeline, time_bin_size=None, time_col='ripple_start_t')
            a_ripple_df = a_ripple_df.across_session_identity.add_session_df_columns_from_pipeline(curr_active_pipeline=curr_active_pipeline, time_bin_size=None, time_col='ripple_start_t')
    
        """
        session_name: str = curr_active_pipeline.session_name
        if (curr_active_pipeline.active_sess_config.format_name =='kdiba'):
            t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
        else:
            # t_start, t_delta, t_end = curr_active_pipeline.find_LongShortDelta_times()
            # global_epoch_name: str = curr_active_pipeline.find_Global_epoch_name()
            t_start, t_delta, t_end = None, None, None

        return self.add_session_df_columns(session_name=session_name, time_bin_size=time_bin_size, custom_replay_source=custom_replay_source, t_start=t_start, curr_session_t_delta=t_delta, t_end=t_end, time_col=time_col, end_time_col_name=end_time_col_name, **kwargs)



    def split_session_key_col_to_fmt_animal_exper_cols(self, session_key_col: str = 'session_name', separator: str='_') -> pd.DataFrame:
        """ Split 'session_name' to the individual columns:
            adds columns ['format_name', 'animal', 'exper_name', 'session_name'] based on 'session_name'
            
            Usage: 
                from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionIdentityDataframeAccessor
                
                df = df.across_session_identity.split_session_key_col_to_fmt_animal_exper_cols(session_key_col='session_name')
            
            Usage with Session UIDs:
                df = df.across_session_identity.split_session_key_col_to_fmt_animal_exper_cols(session_key_col='session_uid', separator='|')
        """
        df: pd.DataFrame = deepcopy(self._obj)
        _added_columns = []
        if session_key_col in df:
            if 'format_name' not in df.columns:
                df['format_name'] = df[session_key_col].map(lambda x: x.split(separator, maxsplit=3)[0]) ## add animal name
            if 'animal' not in df.columns:
                df['animal'] = df[session_key_col].map(lambda x: x.split(separator, maxsplit=3)[1]) ## add animal name
                ## strip the '01' suffix from each
            if 'exper_name' not in df.columns:
                df['exper_name'] = df[session_key_col].map(lambda x: x.split(separator, maxsplit=3)[2]) # not needed
            if (('session_name' not in df.columns) and ('session_name' != session_key_col)):
                df['session_name'] = df[session_key_col].map(lambda x: x.split(separator, maxsplit=3)[-1]) # not needed
                
        return df



@function_attributes(short_name=None, tags=['df', 'merge', 'concatenate', 'FAT', 'single_fat_df'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-03-13 08:26', related_items=[])
class SingleFatDataframe:
    """ instead of multiple output files for different results and using filenames for transmitting context, all information is added (duplicated for each row) to a single frame with most columns present.
    
    This only makes sense for dataframes with the same number of rows, as there would be too much duplication for epochs AND epoch_time_bins, for example.
    
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import SingleFatDataframe
    
    
    """
    to_filename_conversion_dict = {'compute_diba_quiescent_style_replay_events':'_withNewComputedReplays', 'diba_evt_file':'_withNewKamranExportedReplays', 'initial_loaded': '_withOldestImportedReplays', 'normal_computed': '_withNormalComputedReplays'}
    
    @classmethod
    def build_fat_df(cls, dfs_dict: Dict[IdentifyingContext, pd.DataFrame], additional_common_context: Optional[IdentifyingContext]=None, allow_missing_time_columns: bool=False) -> pd.DataFrame:
        """ builds a single FAT_df from a dict of identities and their corresponding dfs. Adds all of the index keys as columns, and all of their values a duplicated along all rows of the coresponding df.
        Then stacks them into a single, FAT dataframe.

        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import SingleFatDataframe
           
        """
        from neuropy.utils.mixins.time_slicing import TimeColumnAliasesProtocol
        # from pyphoplacecellanalysis.General.Pipeline.Stages.Computation import to_filename_conversion_dict
        
        FAT_df_list: List[pd.DataFrame] = []
    
        df_col_names_dict: Dict[IdentifyingContext, List[str]] = {k:list(v.columns) for k, v in dfs_dict.items()}
        for a_df_context, a_df in dfs_dict.items():
            ## In a single_FAT frame, we add columns with the context value for all entries in the dataframe.
            for a_ctxt_key, a_ctxt_value in a_df_context.to_dict().items():
                a_df[a_ctxt_key] = a_ctxt_value # this is a str, str for working things
                
            if additional_common_context is not None:
                for a_ctxt_key, a_ctxt_value in additional_common_context.to_dict().items():
                    ## need to handle lists
                    # if (ctxt.get('epochs_source', None) is not None) and (len(str(ctxt.get('epochs_source', None))) > 0) and ('epochs_source' not in subset_excludelist):
                    #     custom_suffix_string_parts.append(to_filename_conversion_dict[ctxt.get('epochs_source', None)])
                    # if (ctxt.get('included_qclu_values', None) is not None) and (len(str(ctxt.get('included_qclu_values', None))) > 0) and ('included_qclu_values' not in subset_excludelist):
                    #     custom_suffix_string_parts.append(f"qclu_{ctxt.get('included_qclu_values', None)}")
                    # if (ctxt.get('minimum_inclusion_fr_Hz', None) is not None) and (len(str(ctxt.get('minimum_inclusion_fr_Hz', None))) > 0) and ('minimum_inclusion_fr_Hz' not in subset_excludelist):
                    #     custom_suffix_string_parts.append(f"frateThresh_{ctxt.get('minimum_inclusion_fr_Hz', None):.1f}")

                    # specially_formatted_key_names_dict = {'epochs_source':'', 'included_qclu_values':f"qclu_", 'minimum_inclusion_fr_Hz':f"frateThresh_"}
                    # specially_formatted_values_dict = {'epochs_source':SingleFatDataframe.to_filename_conversion_dict.get(a_ctxt_value, f'{a_ctxt_value}'), 'included_qclu_values':f"{a_ctxt_value}", 'minimum_inclusion_fr_Hz':f"{a_ctxt_value:.1f}"}
                    
                    _default_formatter_fn = lambda v: f'{v}'
                    specially_formatted_values_dict = {'epochs_source': lambda v: SingleFatDataframe.to_filename_conversion_dict.get(v, f'{v}'), 'included_qclu_values': (lambda v: f"{v}"), 'minimum_inclusion_fr_Hz': (lambda v: f"{v:.1f}")}
                    a_ctxt_value_formatter_fn = specially_formatted_values_dict.get(a_ctxt_key, _default_formatter_fn)
                    a_ctxt_value_str: str = a_ctxt_value_formatter_fn(a_ctxt_value)
                    a_df[a_ctxt_key] = a_ctxt_value_str ## need to turn this into a flat string ValueError: Length of values (6) does not match length of index (19102)
                
            # time_col = 'start' # 'ripple_start_t' for ripples, etc
            extant_time_col: str = TimeColumnAliasesProtocol.find_first_extant_suitable_columns_name(a_df, col_connonical_name='t_bin_center', required_columns_synonym_dict={"t_bin_center":['lap_start_t','ripple_start_t','start_t','start', 't']}, should_raise_exception_on_fail=(not allow_missing_time_columns))
            if extant_time_col is not None:
                if extant_time_col != 't_bin_center':
                    a_df['t_bin_center'] = deepcopy(a_df[extant_time_col])
                assert 't_bin_center' in a_df
                # assert np.all(np.logical_not(a_df.isna()))
                a_df['is_t_bin_center_fake'] = (extant_time_col != 't_bin_center') ## #TODO 2025-03-27 18:31: - [ ] If it's not of t_bin data_grain, it's fake, and just used for temporary calculations            
            FAT_df_list.append(a_df)
        # end for a_df_name, a_df
        fat_df: pd.DataFrame = pd.concat(FAT_df_list, ignore_index=True)
        return fat_df
