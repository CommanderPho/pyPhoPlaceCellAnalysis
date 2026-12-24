import numpy as np
import pandas as pd
import itertools

from neuropy.analyses.placefields import PlacefieldComputationParameters, perform_compute_placefields, perform_compute_placefields_3d
from copy import deepcopy
from neuropy.analyses.time_dependent_placefields import PfND_TimeDependent, perform_compute_time_dependent_placefields

from pyphocorehelpers.programming_helpers import metadata_attributes
from pyphocorehelpers.function_helpers import function_attributes
from pyphocorehelpers.mixins.member_enumerating import AllFunctionEnumeratingMixin
from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.ComputationFunctionRegistryHolder import ComputationFunctionRegistryHolder, computation_precidence_specifying_function, global_function
from pyphoplacecellanalysis.General.Model.ComputationResults import ComputationResult


def _session_skips_1d_placefields(sess) -> bool:
    """True only for formats that define `skips_1d_placefields` (currently Bapun) and return True for this session. Always False for KDIBA."""
    from neuropy.core.session.Formats.BaseDataSessionFormats import DataSessionFormatRegistryHolder
    format_cls = DataSessionFormatRegistryHolder.get_registry_data_session_type_class_name_dict().get(getattr(getattr(sess, 'config', None), 'format_name', None))
    skips_1d_fn = getattr(format_cls, 'skips_1d_placefields', None)
    return bool(skips_1d_fn(sess)) if (skips_1d_fn is not None) else False


class PlacefieldComputations(AllFunctionEnumeratingMixin, metaclass=ComputationFunctionRegistryHolder):
    _computationPrecidence = 0 # must be done first.
    _is_global = False

    @function_attributes(short_name='pf_computation', tags=[''],
                         input_requires=["computation_result.sess.spikes_df", "computation_result.sess.position", "computation_result.computation_config.pf_params", "computation_result.computation_config.pf_params.computation_epochs"],
                         output_provides=["computation_result.computed_data['pf1D']", "computation_result.computed_data['pf2D']"],
                         uses=['perform_compute_placefields'], used_by=[], creation_date='2023-08-30 19:50', related_items=[],
                        validate_computation_test=lambda curr_active_pipeline, computation_filter_name='maze': (curr_active_pipeline.computation_results[computation_filter_name].computed_data['pf1D'], curr_active_pipeline.computation_results[computation_filter_name].computed_data['pf2D']))
    def _perform_baseline_placefield_computation(computation_result: ComputationResult, debug_print=False):
        """ Builds the initial 1D and 2D placefields 
        
        Provides 
        
        """
        def _initial_placefield_computation(active_session, pf_computation_config, prev_output_result: ComputationResult):
            from neuropy.core.session.Formats.BaseDataSessionFormats import DataSessionFormatRegistryHolder
            format_cls = DataSessionFormatRegistryHolder.get_registry_data_session_type_class_name_dict().get(getattr(getattr(active_session, 'config', None), 'format_name', None))
            uses_3d_only = False
            if format_cls is not None:
                try:
                    uses_3d_only = bool(format_cls.uses_3d_placefields_only(active_session))
                except Exception:
                    uses_3d_only = False
            if uses_3d_only:
                prev_output_result.computed_data['pf3D'] = perform_compute_placefields_3d(active_session_spikes_df=active_session.spikes_df, active_pos=active_session.position, computation_config=pf_computation_config, active_epoch_placefields3D=None, included_epochs=pf_computation_config.computation_epochs, should_force_recompute_placefields=True)
                prev_output_result.computed_data['pf1D'] = None
                prev_output_result.computed_data['pf2D'] = None
            else:
                prev_output_result.computed_data['pf1D'], prev_output_result.computed_data['pf2D'] = perform_compute_placefields(active_session_spikes_df=active_session.spikes_df, active_pos=active_session.position, computation_config=pf_computation_config, active_epoch_placefields1D=None, active_epoch_placefields2D=None, included_epochs=pf_computation_config.computation_epochs, should_force_recompute_placefields=True, skip_1d=_session_skips_1d_placefields(active_session))
            return prev_output_result
        
        """ 
        Access via:
        ['pf1D']
        ['pf2D']
        
        Example:
            active_pf_1D = curr_active_pipeline.computation_results['maze1'].computed_data['pf1D']
            active_pf_2D = curr_active_pipeline.computation_results['maze1'].computed_data['pf2D']
            
            active_pf_2D
        """
        return _initial_placefield_computation(computation_result.sess, computation_result.computation_config.pf_params, computation_result)
    
    
    @computation_precidence_specifying_function(overriden_computation_precidence=9)
    @function_attributes(short_name='pfdt_computation', tags=[''],
                         input_requires=["computation_result.sess.spikes_df", "computation_result.sess.position", "computation_result.computation_config.pf_params", "computation_result.computation_config.pf_params.computation_epochs"],
                         output_provides=["computation_result.computed_data['pf1D_dt']", "computation_result.computed_data['pf2D_dt']"],
                         uses=[], used_by=[], creation_date='2023-08-30 19:58', related_items=[],
                         validate_computation_test=lambda curr_active_pipeline, computation_filter_name='maze': (curr_active_pipeline.computation_results[computation_filter_name].computed_data['pf1D_dt'], curr_active_pipeline.computation_results[computation_filter_name].computed_data['pf2D_dt']))
    def _perform_time_dependent_placefield_computation(computation_result: ComputationResult, debug_print=False):
        """ Builds the time-dependent 2D placefields 
        
        
        perform_compute_time_dependent_placefields
        
        
        Provides 
        
        """
        def _initial_time_dependent_placefield_computation(active_session, pf_computation_config, prev_output_result: ComputationResult):
            from neuropy.core.session.Formats.BaseDataSessionFormats import DataSessionFormatRegistryHolder
            format_cls = DataSessionFormatRegistryHolder.get_registry_data_session_type_class_name_dict().get(getattr(getattr(active_session, 'config', None), 'format_name', None))
            uses_3d_only = False
            if format_cls is not None:
                try:
                    uses_3d_only = bool(format_cls.uses_3d_placefields_only(active_session))
                except Exception:
                    uses_3d_only = False
            if uses_3d_only:
                prev_output_result.computed_data['pf1D_dt'] = None
                prev_output_result.computed_data['pf2D_dt'] = None
                return prev_output_result
            prev_output_result.computed_data['pf1D_dt'], prev_output_result.computed_data['pf2D_dt'] = perform_compute_time_dependent_placefields(active_session_spikes_df=active_session.spikes_df, active_pos=active_session.position, computation_config=pf_computation_config, active_epoch_placefields1D=None, active_epoch_placefields2D=None, included_epochs=pf_computation_config.computation_epochs, should_force_recompute_placefields=True, skip_1d=_session_skips_1d_placefields(active_session))
            return prev_output_result
        """ 
        Access via:
        ['pf1D_dt']
        ['pf2D_dt']
        
        Example:
            active_pf_1D_dt = curr_active_pipeline.computation_results['maze1'].computed_data['pf1D_dt']
            active_pf_2D_dt = curr_active_pipeline.computation_results['maze1'].computed_data['pf2D_dt']
            
            active_pf_2D
        """
        return _initial_time_dependent_placefield_computation(computation_result.sess, computation_result.computation_config.pf_params, computation_result)
