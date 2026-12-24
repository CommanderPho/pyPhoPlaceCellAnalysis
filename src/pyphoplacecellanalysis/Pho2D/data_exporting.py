 
from __future__ import annotations # prevents having to specify types for typehinting as strings
from typing import TYPE_CHECKING
from copy import deepcopy
from pathlib import Path
import re
from typing import Dict, List, Tuple, Optional, Callable, Union, Any
from typing_extensions import TypeAlias
import nptyping as ND
from nptyping import NDArray
from typing import NewType
import neuropy.utils.type_aliases as types

from attrs import define, field, Factory, asdict

import numpy as np
import pandas as pd
import PIL
from PIL import Image, ImageOps, ImageFilter # for export_array_as_image


from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DirectionalPseudo2DDecodersResult
from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult, SingleEpochDecodedResult
from neuropy.utils.result_context import IdentifyingContext

from pyphocorehelpers.function_helpers import function_attributes
from pyphocorehelpers.programming_helpers import metadata_attributes

from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import BasePositionDecoder, DecodedFilterEpochsResult

from typing import Dict, List, Tuple, Optional, Callable, Union, Any, Literal, NewType
from typing_extensions import TypeAlias
import nptyping as ND
from nptyping import NDArray
import neuropy.utils.type_aliases as types

# Custom Type Definitions ____________________________________________________________________________________________ #
decoder_name: TypeAlias = str # a string that describes a decoder, such as 'LongLR' or 'ShortRL'
epoch_split_key: TypeAlias = str # a string that describes a split epoch, such as 'train' or 'test'
DecoderName = NewType('DecoderName', str)
# Define the type alias
KnownEpochsName = Literal['laps', 'ripple', 'other']

import matplotlib.pyplot as plt
import pyphoplacecellanalysis.External.pyqtgraph as pg
from pyphocorehelpers.print_helpers import get_now_day_str, get_now_rounded_time_str

from PIL import Image, ImageOps, ImageFilter # for export_array_as_image
# from neuropy.utils.result_context import DisplaySpecifyingIdentifyingContext
from pyphocorehelpers.assertion_helpers import Assert
from attrs import define, field, Factory

from enum import Enum, auto


if TYPE_CHECKING:
    ## typehinting only imports here
    from pyphoplacecellanalysis.GUI.PyQtPlot.Widgets.ContainerBased.RankOrderRastersDebugger import RankOrderRastersDebugger

from pyphocorehelpers.plotting.media_output_helpers import ImagePostRenderFunctionSets, ImageStackOrientation  # used in `_subfn_build_combined_output_images`



@metadata_attributes(short_name=None, tags=['enum', 'export_mode'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-05-14 14:14', related_items=[])
class HeatmapExportKind(Enum):
    """Description of the enum class and its purpose.
    
    from pyphoplacecellanalysis.Pho2D.data_exporting import HeatmapExportKind
    
    
    """
    GREYSCALE = auto()
    COLORMAPPED = auto()
    RAW_RGBA = auto()

    def __str__(self):
        return self.name

    @classmethod
    def list_values(cls):
        """Returns a list of all enum values"""
        return list(cls)

    @classmethod
    def list_names(cls):
        """Returns a list of all enum names"""
        return [e.name for e in cls]




@define(slots=False, eq=False)
class HeatmapExportConfig:
    """ specifies a single configuration for exporitng a heatmap, such as a posterior"""
    colormap: Optional[str] = field()
    export_kind: HeatmapExportKind = field(default=HeatmapExportKind.COLORMAPPED)
    export_folder: Optional[Path] = field(default=None)
    export_grayscale: bool = field(default=False)
    desired_height: Optional[int] = field(default=None) 
    desired_width: Optional[int] = field(default=None)
    skip_img_normalization:bool = field(default=False)
    vmin: Optional[float] = field(default=None, metadata={'desc': 'used for colormap normalization. The min colormap value.'})
    vmax: Optional[float] = field(default=None, metadata={'desc': 'used for colormap normalization. The max colormap value.'})
    allow_override_aspect_ratio:bool = field(default=False)
    post_render_image_functions_builder_fn: Optional[Callable] = field(default=ImagePostRenderFunctionSets._build_no_op_image_export_functions_dict, metadata={'desc': 'a function that builds the post-rendering image modification functions list'}) #List[Dict[str, Callable]]

    # lower_bound_alpha: float= field(default=0.1, metadata={'desc':'the lower bound for the alpha value for the color map. 0 means fully transparent, 1 means fully opaque.'})
    # drop_below_threshold: float = field(default=1e-3, metadata={'desc':'the threshold for the alpha value for the color map. 0 means fully transparent, 1 means fully opaque.'})
    raw_RGBA_only_parameters: Dict[str, Any] = field(default=Factory(dict))


    ## OUTPUTS:
    posterior_saved_image: Optional[Image.Image] = field(default=None, init=False)
    posterior_saved_path: Optional[Path] = field(default=None, init=False)
    posterior_epoch_info: Optional[Dict] = field(default=None, init=False)
    


    def __attrs_post_init__(self):        
        self.export_grayscale = (self.export_kind.value == HeatmapExportKind.GREYSCALE.value) or ((self.export_kind.value != HeatmapExportKind.COLORMAPPED.value) and (self.colormap is None))
        
        # (not (self.export_kind.value == HeatmapExportKind.RAW_RGBA.value)) 
        if (self.colormap is None):
            assert (self.export_kind.value != HeatmapExportKind.COLORMAPPED.value), f"colormap should not be specified when export_grayscale=True"


    def get_posterior_image(self) -> Image.Image:
        """Return in-memory PIL image, or load from `posterior_saved_path` when image was not retained (memory-safe export)."""
        if self.posterior_saved_image is not None:
            return self.posterior_saved_image
        assert self.posterior_saved_path is not None, f"HeatmapExportConfig has neither posterior_saved_image nor posterior_saved_path"
        return Image.open(self.posterior_saved_path).convert('RGBA')


    @classmethod
    def init_for_export_kind(cls, export_kind: HeatmapExportKind, **kwargs):
        """ initializes for a specific export kind """
        
        colormap = kwargs.pop('colormap', None)

        if export_kind.value == HeatmapExportKind.GREYSCALE.value:
            # if export_grayscale:
            return cls.init_greyscale(**kwargs)
            
        elif (export_kind.value == HeatmapExportKind.COLORMAPPED.value):
            ## Color export mode!
            assert (colormap is not None)
            return cls(colormap, export_grayscale=False, skip_img_normalization=kwargs.pop('skip_img_normalization', False), export_kind=HeatmapExportKind.COLORMAPPED, **kwargs)


        elif export_kind.value == HeatmapExportKind.RAW_RGBA.value:
            ## Raw ready to use RGBA image is passed in:
            # `raw_RGBA_only_parameters` dict with keys: ['spikes_df', 'xbin', 'lower_bound_alpha', 'drop_below_threshold', 't_bin_size']
            raw_RGBA_only_parameters = kwargs.pop('raw_RGBA_only_parameters', {})
            required_keys = ['spikes_df', 'xbin', 'lower_bound_alpha', 'drop_below_threshold', 't_bin_size']
            assert np.all([k in raw_RGBA_only_parameters.keys() for k in required_keys]), f"missing required keys:\n\tequired_keys: {required_keys}\n\tlist(raw_RGBA_only_parameters.keys()): {list(raw_RGBA_only_parameters.keys())}\n"
            
            return cls(colormap=None, export_grayscale=False, skip_img_normalization=True, export_kind=HeatmapExportKind.RAW_RGBA, raw_RGBA_only_parameters=raw_RGBA_only_parameters, **kwargs)
            
        else:
            raise NotImplementedError(f"export_kind: {export_kind}")    
        
    
    @classmethod
    def init_greyscale(cls, **kwargs):
        desired_colormap = kwargs.pop('colormap', None)
        assert desired_colormap is None
        _obj = cls(colormap=None, export_grayscale=True, skip_img_normalization=kwargs.pop('skip_img_normalization', False), export_kind=HeatmapExportKind.GREYSCALE, **kwargs) # is_greyscale=True, 
        return _obj
    
    

    def to_dict(self) -> Dict:
        filter_fn = lambda attr, value: attr.name not in ["export_folder", "posterior_saved_image", "posterior_saved_path"]
        return asdict(deepcopy(self), recurse=False, filter=filter_fn)


    def to_save_kwargs(self) -> Dict:
        """Export kwargs for save_posterior_as_image without deepcopying raw_RGBA_only_parameters / spikes_df (share the already-isolated template by reference)."""
        filter_fn = lambda attr, value: attr.name not in ["export_folder", "posterior_saved_image", "posterior_saved_path", "posterior_epoch_info"]
        return asdict(self, recurse=False, filter=filter_fn)


@metadata_attributes(short_name=None, tags=['export', 'helper', 'static'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-09-11 07:35', related_items=[])
class PosteriorExporting:
    """ 2024-01-23 - Writes the posteriors out to file 
    
    from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting
    
    
    Usage:
        from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting
        ## Exports: "2024-11-26_Lab-kdiba_gor01_one_2006-6-09_1-22-43__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0-(decoded_posteriors).h5"
		print(f'save_hdf == True, so exporting posteriors to HDF file...')
		# parent_output_path = self.collected_outputs_path.resolve()
		save_path: Path = PosteriorExporting.build_custom_export_to_h5_path(curr_active_pipeline, output_date_str=None, data_identifier_str='(decoded_posteriors)', a_tbin_size=directional_decoders_epochs_decode_result.ripple_decoding_time_bin_size, parent_output_path=self.collected_outputs_path.resolve())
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
		out_contexts, _flat_all_HDF5_out_paths = PosteriorExporting.perform_save_all_decoded_posteriors_to_HDF5(decoder_laps_filter_epochs_decoder_result_dict=deepcopy(directional_decoders_epochs_decode_result.decoder_laps_filter_epochs_decoder_result_dict),
																					decoder_ripple_filter_epochs_decoder_result_dict=deepcopy(directional_decoders_epochs_decode_result.decoder_ripple_filter_epochs_decoder_result_dict),
																					_save_context=_parent_save_context.get_raw_identifying_context(), save_path=save_path, should_overwrite_extant_file=(not allow_append_to_session_h5_file))

		_flat_all_HDF5_out_paths = list(dict.fromkeys([v.as_posix() for v in _flat_all_HDF5_out_paths]).keys())
		# _output_HDF5_paths_info_str: str = '\n'.join([f'"{file_uri_from_path(a_path)}"' for a_path in _flat_all_HDF5_out_paths])
		_output_HDF5_paths_info_str: str = '\n'.join([f'"{a_path}"' for a_path in _flat_all_HDF5_out_paths])
		# print(f'\t\t\tHDF5 Paths: {_flat_all_HDF5_out_paths}\n')
		print(f'\t\t\tHDF5 Paths: {_output_HDF5_paths_info_str}\n')
        
    """
    @classmethod
    def build_custom_export_to_h5_path(cls, curr_active_pipeline, output_date_str: Optional[str]=None, data_identifier_str: str = f'(decoded_posteriors)', a_tbin_size: float=None, parent_output_path: Path=None):
        """ captures CURR_BATCH_DATE_TO_USE, `curr_active_pipeline`
        
        based off of `_subfn_build_custom_export_to_h5_path`
        
        Usage:
        
        PosteriorExporting.build_custom_export_to_h5_path(
        
        """
        if (output_date_str is None) or (len(output_date_str) < 1):
            output_date_str = get_now_rounded_time_str(rounded_minutes=10)
            
        if (a_tbin_size is not None):
            ## add optional time bin suffix:
            a_tbin_size_str: str = f"{round(a_tbin_size, ndigits=5)}"
            a_data_identifier_str: str = f'{data_identifier_str}_tbin-{a_tbin_size_str}' ## build the identifier '(decoded_posteriors)_tbin-1.5'
            
        out_path, out_filename, out_basename = curr_active_pipeline.build_complete_session_identifier_filename_string(output_date_str=output_date_str, data_identifier_str=a_data_identifier_str, parent_output_path=parent_output_path, out_extension='.h5')
        return out_path 
    

    @classmethod
    def save_posterior_to_video(cls, a_decoder_continuously_decoded_result: DecodedFilterEpochsResult, result_name: str='a_decoder_continuously_decoded_result'):
        """ 
        
        Usage:
            from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting
            
            directional_decoders_decode_result: DirectionalDecodersContinuouslyDecodedResult = curr_active_pipeline.global_computation_results.computed_data['DirectionalDecodersDecoded']
            all_directional_pf1D_Decoder_dict: Dict[str, BasePositionDecoder] = directional_decoders_decode_result.pf1D_Decoder_dict
            pseudo2D_decoder: BasePositionDecoder = directional_decoders_decode_result.pseudo2D_decoder
            spikes_df = directional_decoders_decode_result.spikes_df
            continuously_decoded_result_cache_dict = directional_decoders_decode_result.continuously_decoded_result_cache_dict
            previously_decoded_keys: List[float] = list(continuously_decoded_result_cache_dict.keys()) # [0.03333]
            print(F'previously_decoded time_bin_sizes: {previously_decoded_keys}')
            # continuously_decoded_result_cache_dict = directional_decoders_decode_result.continuously_decoded_result_cache_dict
            time_bin_size: float = directional_decoders_decode_result.most_recent_decoding_time_bin_size
            print(f'time_bin_size: {time_bin_size}')

            continuously_decoded_dict = directional_decoders_decode_result.most_recent_continuously_decoded_dict
            pseudo2D_decoder_continuously_decoded_result: DecodedFilterEpochsResult = continuously_decoded_dict.get('pseudo2D', None)
            pseudo2D_decoder_continuously_decoded_result

            a_decoder_continuously_decoded_result: DecodedFilterEpochsResult = continuously_decoded_dict.get('long_LR', None)

            a_decoder_continuously_decoded_result: DecodedFilterEpochsResult = continuously_decoded_dict.get('long_LR', None)
            save_posterior_to_video(a_decoder_continuously_decoded_result=a_decoder_continuously_decoded_result, result_name='continuous_long_LR')

            save_posterior_to_video(a_decoder_continuously_decoded_result=pseudo2D_decoder_continuously_decoded_result, result_name='continuous_pseudo2D')

        """
        from pyphocorehelpers.plotting.media_output_helpers import save_array_as_video
        

        a_p_x_given_n = deepcopy(a_decoder_continuously_decoded_result.p_x_given_n_list[0]) # (57, 4, 83755) (n_x_bins, n_decoders, n_time_bins)
        if np.ndim(a_p_x_given_n) > 2:
            n_x_bins, n_decoders, n_time_bins = np.shape(a_p_x_given_n)
            transpose_axes_tuple = (2, 1, 0,)
        else:
            assert np.ndim(a_p_x_given_n) == 2, f"np.ndim(a_p_x_given_n): {np.ndim(a_p_x_given_n)}"
            n_x_bins, n_time_bins = np.shape(a_p_x_given_n)
            a_p_x_given_n = a_p_x_given_n[:, np.newaxis, :]
            assert np.ndim(a_p_x_given_n) == 3, f"np.ndim(a_p_x_given_n): {np.ndim(a_p_x_given_n)}"
            # transpose_axes_tuple = (1, 0,)
            transpose_axes_tuple = (2, 1, 0,)
        
            a_p_x_given_n = np.tile(a_p_x_given_n, (1, 8, 1,))
            # display(a_p_x_given_n)
        # time_window_centers = deepcopy(a_decoder_continuously_decoded_result.time_window_centers[0])

        ## get tiny portion just to test
        # a_p_x_given_n = a_p_x_given_n[:, :, :2000]
        # a_p_x_given_n

        # a_p_x_given_n = np.reshape(a_p_x_given_n, (n_time_bins, n_decoders, n_x_bins))
        a_p_x_given_n = np.transpose(a_p_x_given_n, transpose_axes_tuple)
        # display(a_p_x_given_n)

        decoding_realtime_FPS: float = 1.0 / float(a_decoder_continuously_decoded_result.decoding_time_bin_size)
        print(f'decoding_realtime_FPS: {decoding_realtime_FPS}')

        ## Check the parent path exists, as it previously failed silently (after doing all the work) if the directory wasn't present
        
        ## save video
        video_out_path = save_array_as_video(array=a_p_x_given_n, video_filename=f'output/videos/{result_name}.avi', isColor=False, fps=decoding_realtime_FPS)
        print(f'video_out_path: {video_out_path}')
        # reveal_in_system_file_manager(video_out_path)
        return video_out_path

    @function_attributes(short_name=None, tags=['figure', 'save', 'IMPORTANT', 'marginal', 'single-export-format'], input_requires=[], output_provides=[], uses=[], used_by=['save_marginals_arrays_as_image'], creation_date='2024-01-23 00:00', related_items=[])
    @classmethod
    def save_posterior(cls, raw_posterior_epochs_marginals, epochs_directional_marginals, epochs_track_identity_marginals, collapsed_per_epoch_epoch_marginal_dir_point, collapsed_per_epoch_marginal_track_identity_point,
        parent_array_as_image_output_folder: Path, epoch_id_identifier_str: str = 'lap', epoch_IDX: int = 9, complete_epoch_identifier_str: Optional[str]=None, export_all_raw_marginals_separately:bool = False, base_image_height: float=100, export_kind: Optional[HeatmapExportKind] = None, include_value_labels: bool = True, allow_override_aspect_ratio:bool=True, debug_print:bool=False) -> Tuple[Tuple[Image.Image, Path], Tuple[Image.Image, Path], Tuple[Image.Image, Path], Tuple[Image.Image, Path], List[Tuple[Image.Image, Path]]]:
        """ 2024-01-23 - Writes the posteriors out to file 
        
        Usage:
            from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting

            collapsed_per_lap_epoch_marginal_track_identity_point = laps_marginals_df[['P_Long', 'P_Short']].to_numpy().astype(float)
            collapsed_per_lap_epoch_marginal_dir_point = laps_marginals_df[['P_LR', 'P_RL']].to_numpy().astype(float)

            for epoch_id in np.arange(laps_filter_epochs_decoder_result.num_filter_epochs):
                raw_tuple, marginal_dir_tuple, marginal_track_identity_tuple, marginal_dir_point_tuple, marginal_track_identity_point_tuple = PosteriorExporting.save_posterior(raw_posterior_laps_marginals, laps_directional_marginals, laps_track_identity_marginals, collapsed_per_lap_epoch_marginal_dir_point, collapsed_per_lap_epoch_marginal_track_identity_point,
                                                                                            parent_array_as_image_output_folder=parent_array_as_image_output_folder, epoch_id_identifier_str='lap', epoch_id=epoch_id)

        """
        from pyphocorehelpers.plotting.media_output_helpers import save_array_as_image, get_array_as_image, vertical_image_stack, horizontal_image_stack
        
        assert parent_array_as_image_output_folder.exists()
        
        _out_save_tuples: List[Tuple[Image.Image, Path]] = []
        
        if complete_epoch_identifier_str is None:
            complete_epoch_identifier_str: str = f"{epoch_id_identifier_str}[{epoch_IDX}]"


        _img_path = parent_array_as_image_output_folder.joinpath(f'{complete_epoch_identifier_str}_raw_marginal.png').resolve()

        img_data = raw_posterior_epochs_marginals[epoch_IDX]
        if not isinstance(img_data, NDArray):
            img_data = img_data['p_x_given_n']
        img_data = img_data.astype(float)  # .shape: (4, n_curr_epoch_time_bins) - (63, 4, 120)
        # img_data = raw_posterior_laps_marginals[epoch_id]['p_x_given_n'].astype(float)  # .shape: (4, n_curr_epoch_time_bins) - (63, 4, 120)
        if debug_print:
            print(f'np.shape(raw_posterior_laps_marginals[{epoch_IDX}]["p_x_given_n"]): {np.shape(img_data)}')

        base_image_height: int = int(round(base_image_height))
        desired_half_height: int = int(round(base_image_height/2))
        # get_array_as_img_kwargs = dict(desired_width=None, skip_img_normalization=False, include_value_labels=include_value_labels)
        get_array_as_img_kwargs = dict(desired_width=None, export_kind=export_kind, skip_img_normalization=True, include_value_labels=include_value_labels) # do not manually normalize the image before output. 
        save_array_as_image_kwargs = dict(export_kind=export_kind, include_value_labels=include_value_labels, allow_override_aspect_ratio=allow_override_aspect_ratio)

        if np.ndim(img_data) > 2:
            n_x_bins, n_decoders, n_curr_epoch_time_bins = np.shape(img_data)
            # img_data_array = [np.atleast_2d(np.squeeze(img_data[:,:, i])).T for i in np.arange(n_curr_epoch_time_bins)]
            raw_posterior_array = [np.atleast_2d(np.squeeze(img_data[:,:, i])) for i in np.arange(n_curr_epoch_time_bins)]
                    
            imgs_array = [get_array_as_image(raw_posterior_array[i].T, desired_height=base_image_height, **get_array_as_img_kwargs) for i in np.arange(n_curr_epoch_time_bins)]            
            if export_all_raw_marginals_separately:
                _sub_img_parent_path = parent_array_as_image_output_folder.joinpath(f'{complete_epoch_identifier_str}_raw_marginal').resolve()
                _sub_img_parent_path.mkdir(parents=False, exist_ok=True)
                for i, (a_single_time_bin_raw_posterior, an_img) in enumerate(zip(raw_posterior_array, imgs_array)):
                    _sub_img_path = _sub_img_parent_path.joinpath(f'{complete_epoch_identifier_str}_raw_marginal_{i}.png').resolve()
                    an_img.save(_sub_img_path) # Save image to file
                    _out_save_tuples.append((an_img, _sub_img_path))
                    
                    if debug_print:
                        print(f'i: {i}, np.shape(a_single_time_bin_raw_posterior): {np.shape(a_single_time_bin_raw_posterior)}') # (n_x_bins, n_decoders)
                    _decoder_prob_arr = np.sum(a_single_time_bin_raw_posterior, axis=0) # get the four-tuple of decoder probabilities ... should this be axis=0? ... no because it's transposed... how confusing
                    # _decoder_prob_arr = _decoder_prob_arr / np.nansum(_decoder_prob_arr) # normalize
                    if debug_print:
                        print(f'\tnp.shape(_decoder_prob_arr): {np.shape(_decoder_prob_arr)}, _decoder_prob_arr: {_decoder_prob_arr}')
                    _decoder_prob_img: Image.Image = get_array_as_image(np.atleast_2d(_decoder_prob_arr).T, desired_height=base_image_height, **get_array_as_img_kwargs)
                    _sub_img_path = _sub_img_parent_path.joinpath(f'{complete_epoch_identifier_str}_marginal_decoder_{i}.png').resolve()
                    _decoder_prob_img.save(_sub_img_path) # Save image to file
                    _out_save_tuples.append((_decoder_prob_img, _sub_img_path))
                    
                    # _long_arr = np.sum(a_single_time_bin_raw_posterior[[0,1], :], axis=0) # two long rows
                    # _short_arr = np.sum(a_single_time_bin_raw_posterior[[2,3], :], axis=0) # the two short rows
                    # _long_arr = np.sum(a_single_time_bin_raw_posterior[:, [0,1]], axis=1) # two long rows
                    # _short_arr = np.sum(a_single_time_bin_raw_posterior[:, [2,3]], axis=1) # the two short rows
                    
                    # if debug_print:
                    #     print(f'\tnp.shape(_long_arr): {np.shape(_long_arr)}')

                    # _long_arr = _long_arr / np.nansum(_long_arr) # normalize
                    # _short_arr = _short_arr / np.nansum(_short_arr) # normalize

                    ## Compute marginal:
                    _long_any: float = np.sum(a_single_time_bin_raw_posterior[:, [2,3]]) # long are the upper-two rows
                    _short_any: float = np.sum(a_single_time_bin_raw_posterior[:, [0,1]]) # short are the lower-two rows
                    
                    # _long_any: float = np.sum(_long_arr)
                    # _short_any: float = np.sum(_short_arr)

                    # skipping _direction_marginal_2tuple
                    # _track_marginal_2tuple = np.atleast_2d(np.array([_long_any, _short_any])).T
                    _track_marginal_2tuple = np.atleast_2d(np.array([_short_any, _long_any]))
                    # _track_marginal_2tuple = _track_marginal_2tuple / np.nansum(_track_marginal_2tuple) # normalize
                    _temp_img: Image.Image = get_array_as_image(_track_marginal_2tuple.T, desired_height=desired_half_height, **get_array_as_img_kwargs) # #TODO 2025-05-14 08:28: - [ ] Potential normalization error here, as when using raw_RGBA mode with a 2-decoder the passed posteriors must be normalized.
                    _sub_img_path = _sub_img_parent_path.joinpath(f'{complete_epoch_identifier_str}_track_marginal_two_tuple_{i}.png').resolve()
                    _temp_img.save(_sub_img_path) # Save image to file
                    _out_save_tuples.append((_temp_img, _sub_img_path))
                          
                    if debug_print:
                        print(f'\t_long_any: {_long_any}, _short_any: {_short_any}')
                # end for
                
                # ## Build a composite image stack from the separate raw marginals
                # grid = [imgs_array]
                # composite_image = create_image_grid(grid, h_spacing=10, v_spacing=10)
                # _sub_img_path = parent_array_as_image_output_folder.joinpath(f'{epoch_id_str}_raw_marginal_COMPOSITE.png').resolve()
                # composite_image.save(_sub_img_path)
                
                
            # output_img = get_array_as_image_stack(imgs=imgs_array,
            #                                     offset=25, single_image_alpha_level=0.5,
            #                                     should_add_border=True, border_size=1, border_color=(255, 255, 255),
            #                                     should_add_shadow=True, shadow_offset=1, shadow_color=(255,255,255,100))
            # output_img.save(_img_path)
            # raw_tuple = (output_img, _img_path,)
            # image_raw, path_raw = raw_tuple
        else:
            ## 2D output
            # n_x_bins, n_decoders, n_curr_epoch_time_bins = np.shape(img_data)
            raw_tuple = save_array_as_image(img_data, desired_height=base_image_height, desired_width=None, skip_img_normalization=True, out_path=_img_path, **save_array_as_image_kwargs)
            _out_save_tuples.append(raw_tuple)
            
            # image_raw, path_raw = raw_tuple
            
        # [2 x n_epoch_t_bins] matrix
        _img_path = parent_array_as_image_output_folder.joinpath(f'{complete_epoch_identifier_str}_marginal_dir.png').resolve()
        img_data = epochs_directional_marginals[epoch_IDX]['p_x_given_n'].astype(float)
        marginal_dir_tuple = save_array_as_image(img_data, desired_height=desired_half_height, desired_width=None, skip_img_normalization=True, out_path=_img_path, **save_array_as_image_kwargs)
        # image_marginal_dir, path_marginal_dir = marginal_dir_tuple

        # [2 x n_epoch_t_bins] matrix
        _img_path = parent_array_as_image_output_folder.joinpath(f'{complete_epoch_identifier_str}_marginal_track_identity.png').resolve()
        img_data = epochs_track_identity_marginals[epoch_IDX]['p_x_given_n'].astype(float)
        marginal_track_identity_tuple = save_array_as_image(img_data, desired_height=desired_half_height, desired_width=None, skip_img_normalization=True, out_path=_img_path, **save_array_as_image_kwargs)
        # image_marginal_track_identity, path_marginal_track_identity = marginal_track_identity_tuple

        # 2-vector
        _img_path = parent_array_as_image_output_folder.joinpath(f'{complete_epoch_identifier_str}_marginal_track_identity_point.png').resolve()
        img_data = np.atleast_2d(collapsed_per_epoch_marginal_track_identity_point[epoch_IDX,:]).T
        marginal_dir_point_tuple = save_array_as_image(img_data, desired_height=desired_half_height, desired_width=None, skip_img_normalization=True, out_path=_img_path, **save_array_as_image_kwargs)

        # 2-vector
        _img_path = parent_array_as_image_output_folder.joinpath(f'{complete_epoch_identifier_str}_marginal_dir_point.png').resolve()
        img_data = np.atleast_2d(collapsed_per_epoch_epoch_marginal_dir_point[epoch_IDX,:]).T
        marginal_track_identity_point_tuple: Tuple[Image.Image, Path] = save_array_as_image(img_data, desired_height=desired_half_height, desired_width=None, skip_img_normalization=True, out_path=_img_path, **save_array_as_image_kwargs)

        
        return marginal_dir_tuple, marginal_track_identity_tuple, marginal_dir_point_tuple, marginal_track_identity_point_tuple, _out_save_tuples
        

    @function_attributes(short_name=None, tags=['export','marginal', 'pseudo2D', 'IMPORTANT', 'single-export-format'], input_requires=[], output_provides=[], uses=['.save_posterior'], used_by=['_test_export_marginals_for_figure'], creation_date='2024-09-10 00:06', related_items=[])
    @classmethod
    def save_marginals_arrays_as_image(cls, directional_merged_decoders_result: DirectionalPseudo2DDecodersResult, parent_array_as_image_output_folder: Path, epoch_id_identifier_str: str = 'ripple',
                                        epoch_IDXs=None, complete_epoch_identifier_strs: Optional[List[str]]=None, 
                                        export_all_raw_marginals_separately: bool=True, export_kind: Optional[HeatmapExportKind] = None, include_value_labels:bool=False, allow_override_aspect_ratio:bool=True, debug_print=False):
        """ Exports all the raw_merged pseudo2D posteriors and their marginals out to image files.
        
        Usage: 
        
            from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import save_marginals_arrays_as_image
            directional_merged_decoders_result.perform_compute_marginals()
            parent_array_as_image_output_folder = Path('output/Exports/array_as_image').resolve()
            parent_array_as_image_output_folder.mkdir(parents=True, exist_ok=True)
            assert parent_array_as_image_output_folder.exists()
            save_marginals_arrays_as_image(directional_merged_decoders_result=directional_merged_decoders_result, parent_array_as_image_output_folder=parent_array_as_image_output_folder, epoch_id_identifier_str='ripple', epoch_ids=[31])

        """
        assert epoch_id_identifier_str in ['ripple', 'laps'], f"epoch_id_identifier_str: '{epoch_id_identifier_str}' should be either 'ripple' or 'laps'"
        active_marginals_df: pd.DataFrame = deepcopy(directional_merged_decoders_result.ripple_all_epoch_bins_marginals_df)
        active_filter_epochs_decoder_result: DecodedFilterEpochsResult = deepcopy(directional_merged_decoders_result.all_directional_ripple_filter_epochs_decoder_result)

        raw_posterior_active_marginals: List = deepcopy(active_filter_epochs_decoder_result.p_x_given_n_list)
        if debug_print:
            print(f'len(raw_posterior_active_marginals): {len(raw_posterior_active_marginals)}')
        collapsed_per_epoch_marginal_track_identity_point = active_marginals_df[['P_Long', 'P_Short']].to_numpy().astype(float)
        collapsed_per_epoch_marginal_dir_point = active_marginals_df[['P_LR', 'P_RL']].to_numpy().astype(float)
        if debug_print:
            print(f'collapsed_per_epoch_marginal_track_identity_point.shape: {np.shape(collapsed_per_epoch_marginal_track_identity_point)}')

        
        ripple_directional_marginals, ripple_directional_all_epoch_bins_marginal, ripple_most_likely_direction_from_decoder, ripple_is_most_likely_direction_LR_dir = directional_merged_decoders_result.ripple_directional_marginals_tuple
        ripple_track_identity_marginals, ripple_track_identity_all_epoch_bins_marginal, ripple_most_likely_track_identity_from_decoder, ripple_is_most_likely_track_identity_Long = directional_merged_decoders_result.ripple_track_identity_marginals_tuple

        # raw_posterior_laps_marginals
        # raw_posterior_active_marginals = directional_merged_decoders_result.build_non_marginalized_raw_posteriors(active_filter_epochs_decoder_result)
        # raw_posterior_active_marginals

        # INPUTS:
        # raw_posterior_laps_marginals = deepcopy(raw_posterior_laps_marginals)
        # active_directional_marginals = deepcopy(laps_directional_marginals)
        # active_track_identity_marginals = deepcopy(laps_track_identity_marginals)
        # raw_posterior_active_marginals = deepcopy(raw_posterior_laps_marginals)
        active_directional_marginals = deepcopy(ripple_directional_marginals)
        active_track_identity_marginals = deepcopy(ripple_track_identity_marginals)

        assert parent_array_as_image_output_folder.exists()

        if epoch_IDXs is None:
            epoch_IDXs = np.arange(active_filter_epochs_decoder_result.num_filter_epochs)

        if complete_epoch_identifier_strs is None:
            complete_epoch_identifier_strs = [f'{epoch_id_identifier_str}_{epoch_IDX:03d}' for epoch_IDX in epoch_IDXs]

        assert len(complete_epoch_identifier_strs) == len(epoch_IDXs), f"complete_epoch_identifier_strs: {complete_epoch_identifier_strs} should be the same length as epoch_IDXs: {epoch_IDXs}"

        out_tuple_dict = {}
        for i, epoch_IDX in enumerate(epoch_IDXs):
            a_complete_epoch_identifier_str: str = complete_epoch_identifier_strs[i]
            
            # Make epoch folder
            _curr_path = parent_array_as_image_output_folder.joinpath(a_complete_epoch_identifier_str).resolve()
            _curr_path.mkdir(exist_ok=True)
                                                     
            out_tuple_dict[epoch_IDX] = cls.save_posterior(raw_posterior_active_marginals, active_directional_marginals,
                                                                                active_track_identity_marginals, collapsed_per_epoch_marginal_dir_point, collapsed_per_epoch_marginal_track_identity_point,
                                                                                        parent_array_as_image_output_folder=_curr_path,
                                                                                        epoch_id_identifier_str=epoch_id_identifier_str, epoch_IDX=epoch_IDX, complete_epoch_identifier_str=a_complete_epoch_identifier_str,
                                                                                        export_all_raw_marginals_separately=export_all_raw_marginals_separately, export_kind=export_kind, include_value_labels=include_value_labels, allow_override_aspect_ratio=allow_override_aspect_ratio,
                                                                                        debug_print=debug_print)
        return out_tuple_dict
        


    # ==================================================================================================================== #
    # Save/Load                                                                                                            #
    # ==================================================================================================================== #
    @classmethod
    @function_attributes(short_name=None, tags=['IMPORTANT', 'save', 'export', 'ESSENTIAL', 'posterior', 'export'], input_requires=[], output_provides=[], uses=['SingleEpochDecodedResult.save_posterior_as_image', 'ImageOperationsAndEffects'], used_by=['cls.perform_export_all_decoded_posteriors_as_images'], creation_date='2024-08-05 10:47', related_items=[])
    def export_decoded_posteriors_as_images(cls, a_decoder_decoded_epochs_result: DecodedFilterEpochsResult, # decoder_ripple_filter_epochs_decoder_result_dict: DecoderResultDict,
                                             posterior_out_folder:Path='output/_temp_individual_posteriors',
                                             custom_export_formats: Optional[Dict[str, HeatmapExportConfig]]=None, colormap='Oranges', #'viridis',
                                             desired_height=None, **kwargs): # decoders_dict: Dict[types.DecoderName, BasePositionDecoder], 
        """Save the decoded posteiors (decoded epochs) into one image file for each format specified in `custom_export_formats`
        
        Usage:
            from pyphoplacecellanalysis.Analysis.Decoder.computer_vision import ComputerVisionComputations
            should_export_separate_color_and_greyscale: bool = True
            # a_decoder_decoded_epochs_result: DecodedFilterEpochsResult = decoder_laps_filter_epochs_decoder_result_dict['long_LR']
            # epochs_name='laps'
            a_decoder_decoded_epochs_result: DecodedFilterEpochsResult = decoder_ripple_filter_epochs_decoder_result_dict['long_LR']
            epochs_name='ripple'

            parent_output_folder = Path(r'output/_temp_individual_posteriors').resolve()
            posterior_out_folder = parent_output_folder.joinpath(DAY_DATE_TO_USE, epochs_name).resolve()

            (posterior_out_folder, posterior_out_folder_greyscale, posterior_out_folder_color), _save_out_paths = PosteriorExporting.export_decoded_posteriors_as_images(a_decoder_decoded_epochs_result=a_decoder_decoded_epochs_result, posterior_out_folder=posterior_out_folder, should_export_separate_color_and_greyscale=should_export_separate_color_and_greyscale)

            if should_export_separate_color_and_greyscale:
                fullwidth_path_widget(posterior_out_folder_greyscale)
                fullwidth_path_widget(posterior_out_folder_color)
            else:
                fullwidth_path_widget(posterior_out_folder)
                
        History:
            Refactored from `ComputerVisionComputations` on 2024-09-30
        """

        from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import SingleEpochDecodedResult
        from pyphoplacecellanalysis.Pho2D.data_exporting import HeatmapExportKind
        from pyphocorehelpers.plotting.media_output_helpers import ImagePostRenderFunctionSets
        from neuropy.core.epoch import ensure_dataframe
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionIdentityDataframeAccessor
        from copy import copy
        
        progress_print: bool = bool(kwargs.pop('progress_print', False))

        if not isinstance(posterior_out_folder, Path):
            posterior_out_folder = Path(posterior_out_folder).resolve()

        posterior_out_folder.mkdir(parents=True, exist_ok=True)

        if custom_export_formats is None:
            custom_export_formats: Dict[str, HeatmapExportConfig] = {
                'greyscale': HeatmapExportConfig.init_greyscale(desired_height=desired_height, **kwargs),
                'color': HeatmapExportConfig(colormap=colormap, export_kind=HeatmapExportKind.COLORMAPPED, desired_height=desired_height, **kwargs),
                'raw_rgba': HeatmapExportConfig.init_for_export_kind(export_kind=HeatmapExportKind.RAW_RGBA, lower_bound_alpha=0.1, drop_below_threshold=1e-2, desired_height=desired_height, **kwargs),
            }
        else:
            custom_export_formats = deepcopy(custom_export_formats) # make sure they're all independent

        assert custom_export_formats is not None
        
        export_formats_post_render_image_functions_builder_fn_dict: Dict[str, List[Dict[str, Callable]]] = {}
        
        for export_format_name, export_format_config in custom_export_formats.items():
            if export_format_config.export_folder is None:
                export_format_config.export_folder = posterior_out_folder.joinpath(export_format_name).resolve()
            ## create the folder if needed
            export_format_config.export_folder.mkdir(parents=True, exist_ok=True)
                    
            post_render_image_functions_builder_fn = getattr(export_format_config, 'post_render_image_functions_builder_fn', ImagePostRenderFunctionSets._build_no_op_image_export_functions_dict)
            assert post_render_image_functions_builder_fn is not None
            post_render_image_functions_dict_list: List[Dict[str, Callable]] = post_render_image_functions_builder_fn(a_decoder_decoded_epochs_result=a_decoder_decoded_epochs_result)
            export_formats_post_render_image_functions_builder_fn_dict[export_format_name] = post_render_image_functions_dict_list
        ## END for export_format_name, export_format_config in custom_export_formats.items()...
            

        num_filter_epochs: int = a_decoder_decoded_epochs_result.num_filter_epochs
        progress_every: int = 1 if (num_filter_epochs <= 50) else max(1, num_filter_epochs // 20)
        
        epoch_id_identifier_str: str = 'p_x_given_n'
        
        _save_out_paths = []
        _save_out_format_results: Dict[str, List] = {}
        for i in np.arange(num_filter_epochs):
            if progress_print and ((i == 0) or (i == (num_filter_epochs - 1)) or (((i + 1) % progress_every) == 0)):
                print(f'\t[PosteriorExport] epoch {i+1}/{num_filter_epochs} folder="{posterior_out_folder.name}"...', flush=True)

            active_captured_single_epoch_result: SingleEpochDecodedResult = a_decoder_decoded_epochs_result.get_result_for_epoch(active_epoch_idx=i)

            # Prepare a multi-line, sideways label _______________________________________________________________________________________________________________________________________________________________________________________________________________________________________________ #                                      
            if desired_height is None:
                ## set to 1x
                desired_height = active_captured_single_epoch_result.n_xbins # 1 pixel for each xbin
                
            for export_format_name, export_format_config in custom_export_formats.items():
                if export_format_config.export_folder is None:
                    export_format_config.export_folder = posterior_out_folder.joinpath(export_format_name).resolve()
                if export_format_name not in _save_out_format_results:
                    ## create the empty result:
                    _save_out_format_results[export_format_name] = []
                    
                ## get the post-render functions
                curr_post_render_image_functions_dict = export_formats_post_render_image_functions_builder_fn_dict[export_format_name][i]
                
                curr_epoch_info_dict = active_captured_single_epoch_result.epoch_info_tuple._asdict()
                active_epoch_id: int = curr_epoch_info_dict.get('label', None)
                if active_epoch_id is not None:
                    active_epoch_id = int(active_epoch_id)
                    complete_epoch_identifier_str = f"{epoch_id_identifier_str}[{active_epoch_id:03d}]" # 2025-06-03 - 'p_x_given_n[067]'
                else:
                    complete_epoch_identifier_str = f"{epoch_id_identifier_str}"

                assert complete_epoch_identifier_str is not None
                # Share already-isolated raw_RGBA_only_parameters / spikes_df by reference (no per-epoch deepcopy)
                _an_active_export_format_config: Dict = (kwargs | export_format_config.to_save_kwargs())
                _posterior_image, posterior_save_path = active_captured_single_epoch_result.save_posterior_as_image(parent_array_as_image_output_folder=export_format_config.export_folder, complete_epoch_identifier_str=complete_epoch_identifier_str, **_an_active_export_format_config, post_render_image_functions=curr_post_render_image_functions_dict)
                
                # Shallow copy format metadata; keep path only (do not retain PIL — frees peak memory for high-PBE sessions)
                _output_export_format_config: HeatmapExportConfig = copy(export_format_config)
                _output_export_format_config.posterior_saved_path = posterior_save_path
                _output_export_format_config.posterior_saved_image = None
                _output_export_format_config.posterior_epoch_info = dict(
                    epoch_info_dict=curr_epoch_info_dict,
                    epoch_id_identifier_str=epoch_id_identifier_str,
                    active_epoch_id=active_epoch_id,
                    complete_epoch_identifier_str=complete_epoch_identifier_str,
                    epoch_data_index=getattr(active_captured_single_epoch_result, 'epoch_data_index', int(i)),
                )
                try:
                    _posterior_image.close()
                except Exception:
                    pass
                del _posterior_image
                _save_out_paths.append(posterior_save_path)
                _save_out_format_results[export_format_name].append(_output_export_format_config)
            ## END for export_format_name, export_format_config in custom_export_formats.items()...
                   
        ## END for i in np.arange(num_filter_epochs)...
        
        return (posterior_out_folder, _save_out_format_results, ), _save_out_paths



    @function_attributes(short_name=None, tags=['private', 'helper'], input_requires=[], output_provides=[], uses=[], used_by=['._subfn_perform_export_single_epochs'], creation_date='2025-05-14 11:00', related_items=[])
    @classmethod
    def _subfn_build_combined_output_images(cls, single_known_epoch_type_dict: Dict[DecoderName, Dict[str, List[HeatmapExportConfig]]], specific_epochs_posterior_out_folder: Path, known_epoch_type_name: str = 'laps', custom_export_format_series_name: str = 'color', joined_export_folder_name: str = 'combined', combined_img_padding=4, combined_img_separator_color=None,
                                            stack_orientations: List[ImageStackOrientation] = [ImageStackOrientation.VERTICAL]):
        """ exports combined images stiched across the seperate decoder's images
        
        """
        from pyphocorehelpers.plotting.media_output_helpers import ImageStackOrientation  # used in `_subfn_build_combined_output_images`
                
        ## INPUTS: out_custom_formats_dict, known_epoch_type_name, custom_export_format_series_name

        # _output_combined_dir = _out['parent_specific_session_output_folder'].joinpath(known_epoch_type_name, joined_export_folder_name, custom_export_format_series_name).resolve()
        _output_combined_dir = specific_epochs_posterior_out_folder.joinpath(joined_export_folder_name, custom_export_format_series_name).resolve()
        _output_combined_dir.mkdir(parents=True, exist_ok=True)

        # Per-decoder list of HeatmapExportConfig (paths only; load PIL per epoch to bound memory)
        decoder_configs_lists: List[List[HeatmapExportConfig]] = []
        for decoder_name, a_single_export_format_export_result_dict in single_known_epoch_type_dict.items():
            an_epochs_export_result_list: List[HeatmapExportConfig] = a_single_export_format_export_result_dict[custom_export_format_series_name]
            decoder_configs_lists.append(an_epochs_export_result_list)
        ## END for decoder_name, a_single_export_format_export_result_dict in single_known_epoch_type_dict.items()...
            
        num_exported_epochs: int = len(decoder_configs_lists[0])
        print(f'num_exported_epochs: {num_exported_epochs}', flush=True)

        assert len(decoder_configs_lists) == 4, f"expected the decoder_configs_lists to be of length 4, with one entry per each decoder_name, but len(decoder_configs_lists): {len(decoder_configs_lists)}"
        _output_combined_image_save_dirs = []
        for i in np.arange(num_exported_epochs):
            ## for a single epoch — load 4 decoder images from path (or retained PIL), stitch, save, then close:
            epoch_imgs = [decoder_configs_lists[d][i].get_posterior_image() for d in range(4)]
            
            for an_orientation in stack_orientations:
                if an_orientation.is_grid:
                    _single_epoch_row = [[epoch_imgs[0], epoch_imgs[1]], [epoch_imgs[2], epoch_imgs[3]]] # 2 x 2
                else:
                    _single_epoch_row = [epoch_imgs[0], epoch_imgs[1], epoch_imgs[2], epoch_imgs[3]] # 4 x 1
                    
                _single_epoch_combined_img = an_orientation.stack_images(_single_epoch_row, padding=combined_img_padding, separator_color=combined_img_separator_color)    
                ## Save the image:
                _img_path = _output_combined_dir.joinpath(f'merged{an_orientation.shortname}_{known_epoch_type_name}[{i}].png').resolve() # 'mergedV_laps[0].png'
                _single_epoch_combined_img.save(_img_path)
                _output_combined_image_save_dirs.append(_img_path)
                try:
                    _single_epoch_combined_img.close()
                except Exception:
                    pass
            ## END for an_orientation in stack_orientations...

            for _im in epoch_imgs:
                try:
                    _im.close()
                except Exception:
                    pass
            ## END for _im in epoch_imgs...
        ## END for i in np.arange(num_exported_epochs)...

        ## OUTPUTS: _output_combined_dir, decoder_configs_lists, _output_combined_image_save_dirs
        return _output_combined_dir, _output_combined_image_save_dirs


    @function_attributes(short_name=None, tags=['private' 'helper'], input_requires=[], output_provides=[], uses=['.export_decoded_posteriors_as_images', '._subfn_build_combined_output_images'], used_by=['.perform_export_all_decoded_posteriors_as_images'], creation_date='2025-05-14 11:03', related_items=[])
    @classmethod
    def _subfn_perform_export_single_epochs_result_set(cls, _active_filter_epochs_decoder_result_dict: Dict[types.DecoderName, DecodedFilterEpochsResult], epochs_name: str, a_parent_output_folder: Path, custom_export_formats: Optional[Dict[str, HeatmapExportConfig]]=None, desired_height=None, combined_img_padding=4, combined_img_separator_color=None, **kwargs) -> IdentifyingContext:
        """ saves a single set of named epochs, like 'laps' or 'ripple' 
        """
        n_decoders: int = len(_active_filter_epochs_decoder_result_dict)
        
        out_paths = {}
        out_custom_export_formats_results_dict = {}

        specific_epochs_posterior_out_folder = a_parent_output_folder.joinpath(epochs_name).resolve() # 'K:/scratch/collected_outputs/figures/_temp_individual_posteriors/2024-09-30/gor01_one_2006-6-09_1-22-43/ripple/'
        specific_epochs_posterior_out_folder.mkdir(parents=True, exist_ok=True)
        ## Exports each 1D decoder separately:
        for a_decoder_name, a_decoder_decoded_epochs_result in _active_filter_epochs_decoder_result_dict.items():
            # _save_context: IdentifyingContext = curr_active_pipeline.build_display_context_for_session('save_decoded_posteriors_to_HDF5', decoder_name=a_decoder_name, epochs_name=epochs_name)
            # _specific_save_context = deepcopy(a_save_context).overwriting_context(decoder_name=a_decoder_name, epochs_name=epochs_name)
            posterior_out_folder = specific_epochs_posterior_out_folder.joinpath(a_decoder_name).resolve() # 'K:/scratch/collected_outputs/figures/_temp_individual_posteriors/2024-09-30/gor01_one_2006-6-09_1-22-43/ripple/long_RL'
            posterior_out_folder.mkdir(parents=True, exist_ok=True)
            # print(f'a_decoder_name: {a_decoder_name}, _specific_save_context: {_specific_save_context}, posterior_out_folder: {posterior_out_folder}')
            (an_out_posterior_out_folder, a_custom_export_format_results), an_out_flat_save_out_paths = cls.export_decoded_posteriors_as_images(a_decoder_decoded_epochs_result=a_decoder_decoded_epochs_result, posterior_out_folder=posterior_out_folder,
                                                                                                                                                    desired_height=desired_height, custom_export_formats=custom_export_formats, **kwargs) #TODO 2025-05-14 08:55: - [X] BUG?!? Is it possible to plot the overlaid color image when iterating through the decoders 1-by-1? Don't I need all 4 at once? RESOLVED: no, this is the single context export which creates images in the 'long_LR', 'long_RL', etc folders that are used after the loop to build the concatenated images
            
            out_paths[a_decoder_name] = an_out_posterior_out_folder
            out_custom_export_formats_results_dict[a_decoder_name] = a_custom_export_format_results


            #TODO 2025-06-03 05:47: - [ ] Marginals
            
            
        ## try to export the combined figures right away
        if n_decoders > 1:
            # custom_export_format_series_name: str = list(out_custom_export_formats_results_dict.keys())[0]
            # custom_export_format_series_name: str = list(out_custom_export_formats_results_dict[list(out_custom_export_formats_results_dict.keys())[0]].keys())[0] # the inner key is the decoder_name (like 'long_LR') but the outer key is the custom_export name like 'color'
            try:
                for custom_export_format_series_name in list(out_custom_export_formats_results_dict[list(out_custom_export_formats_results_dict.keys())[0]].keys()):
                    _output_combined_dir, _output_combined_image_save_dirs = cls._subfn_build_combined_output_images(single_known_epoch_type_dict=out_custom_export_formats_results_dict, specific_epochs_posterior_out_folder=specific_epochs_posterior_out_folder,
                                                                                                                known_epoch_type_name=epochs_name, custom_export_format_series_name=custom_export_format_series_name,
                                                                                                                combined_img_padding=combined_img_padding, combined_img_separator_color=combined_img_separator_color)
                    
            except (AssertionError, ValueError) as e:
                print(f'WARN: failed to merge images to combined images at the end with error: {e}')
            except Exception as e:
                print(f'WARN: failed to merge images to combined images at the end with error: {e}')
                raise

            
        return out_paths, out_custom_export_formats_results_dict



        
    @classmethod
    @function_attributes(short_name=None, tags=['MAIN', 'export', 'images', 'ESSENTIAL'], input_requires=[], output_provides=[], uses=['._subfn_perform_export_single_epochs'], used_by=['_display_directional_merged_pf_decoded_stacked_epoch_slices'], creation_date='2024-08-28 08:36', related_items=[])
    def perform_export_all_decoded_posteriors_as_images(cls, decoder_laps_filter_epochs_decoder_result_dict: Dict[types.DecoderName, DecodedFilterEpochsResult], decoder_ripple_filter_epochs_decoder_result_dict: Dict[types.DecoderName, DecodedFilterEpochsResult],
                                                         _save_context: IdentifyingContext, parent_output_folder: Path, custom_export_formats: Optional[Dict[str, HeatmapExportConfig]]=None, desired_height=None, combined_img_padding=4, combined_img_separator_color=None, **kwargs):
        """ Exports the decoded epoch position posteriors as raw images, also includes functionality to export merged/combined images.
        
        Usage:
        
            
        History:
            Refactored from `ComputerVisionComputations` on 2024-09-30
        """

        # BEGIN FUNCTION BODY ________________________________________________________________________________________________ #
        assert parent_output_folder.exists(), f"parent_output_folder: {parent_output_folder} does not exist"
        
        _common_kwargs = dict(desired_height=desired_height, combined_img_padding=combined_img_padding, combined_img_separator_color=combined_img_separator_color, **kwargs)

        out_paths_dict = {'laps': None, 'ripple': None}
        out_custom_formats_results_dict = {'laps': None, 'ripple': None}
        if decoder_laps_filter_epochs_decoder_result_dict is not None:
            out_paths_dict['laps'], out_custom_formats_results_dict['laps'] = cls._subfn_perform_export_single_epochs_result_set(_active_filter_epochs_decoder_result_dict=decoder_laps_filter_epochs_decoder_result_dict, epochs_name='laps', a_parent_output_folder=parent_output_folder, custom_export_formats=custom_export_formats, **_common_kwargs)
        if decoder_ripple_filter_epochs_decoder_result_dict is not None:
            out_paths_dict['ripple'], out_custom_formats_results_dict['ripple'] = cls._subfn_perform_export_single_epochs_result_set(_active_filter_epochs_decoder_result_dict=decoder_ripple_filter_epochs_decoder_result_dict,epochs_name='ripple', a_parent_output_folder=parent_output_folder, custom_export_formats=custom_export_formats, **_common_kwargs)
        return out_paths_dict, out_custom_formats_results_dict




    # ==================================================================================================================== #
    # Save/Load                                                                                                            #
    # ==================================================================================================================== #
    @classmethod
    @function_attributes(short_name=None, tags=['posterior', 'HDF5', 'output', 'save', 'export'], input_requires=[], output_provides=[], uses=['h5py', 'SingleEpochDecodedResult', 'SingleEpochDecodedResult.to_hdf(...)'], used_by=['perform_save_all_decoded_posteriors_to_HDF5'], creation_date='2024-08-28 02:38', related_items=['load_decoded_posteriors_from_HDF5'])
    def save_decoded_posteriors_to_HDF5(cls, a_decoder_decoded_epochs_result: DecodedFilterEpochsResult, save_path:Path='decoded_epoch_posteriors.h5', allow_append:bool=False, out_context=None, debug_print=False): # decoders_dict: Dict[types.DecoderName, BasePositionDecoder], 
        """Save the DecodedFilterEpochsResult info to a file
        
        _save_context: IdentifyingContext = curr_active_pipeline.build_display_context_for_session('save_transition_matricies')
        _save_path = PosteriorExporting.save_decoded_posteriors_to_HDF5(a_decoder_decoded_epochs_result=a_decoder_decoded_epochs_result, out_context=_save_context, save_path='output/transition_matrix_data.h5')
        _save_path

        History:
            Refactored from `ComputerVisionComputations` on 2024-09-30
        """
        from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import DecodedFilterEpochsResult, SingleEpochDecodedResult
        import h5py

        if not isinstance(save_path, Path):
            save_path = Path(save_path).resolve()
            
        if out_context is None:
            out_context = IdentifyingContext()

        if not allow_append:
            file_mode = 'w' 
        else:
            file_mode = 'r+' # 'x' #
            
        # Save to .h5 file
        with h5py.File(save_path, file_mode) as f: #  
            # r Readonly, file must exist (default)
            # r+ Read/write, file must exist 
            # w Create file, truncate if exists 
            # w- or x Create file, fail if exists a Read/write if exists, create otherwise
            if out_context is not None:
                # add context to the file
                if not isinstance(out_context, dict):
                    flat_context_desc: str = out_context.get_description(separator='|') # 'kdiba|gor01|one|2006-6-08_14-26-15|save_transition_matricies'
                    _out_context_dict = out_context.to_dict() | {'session_context_desc': flat_context_desc}
                else:
                    # it is a raw dict
                    _out_context_dict = deepcopy(out_context)
                    
                for k, v in _out_context_dict.items():
                    ## add the context as file-level metadata
                    f.attrs[k] = v
                    
            ## BEGIN MAIN OUTPUT
            num_filter_epochs: int = a_decoder_decoded_epochs_result.num_filter_epochs
            num_required_zero_padding: int = len(str(num_filter_epochs))
            
            for i in np.arange(num_filter_epochs):
                active_captured_single_epoch_result: SingleEpochDecodedResult = a_decoder_decoded_epochs_result.get_result_for_epoch(active_epoch_idx=i) ## extracts a `SingleEpochDecodedResult`
                epoch_data_idx_str: str = f"{i:0{num_required_zero_padding}d}"
                # _curr_context = out_context.overwriting_context(epoch_idx=i)
                _curr_context = out_context.overwriting_context(epoch_idx=epoch_data_idx_str)
                _curr_key: str = _curr_context.get_description(separator='/')
                
                # #TODO 2024-11-26 09:03: - [ ] Attempt to extract and combine the relevant keys to make a good HDF_key, but gave up
                # _curr_context_dict = _curr_context.to_dict()
                # _curr_context_dict.subset(_curr_context._get_session_context_keys())
                # _all_keys = _curr_context_dict.keys()
                # _non_session_keys = _all_keys - _curr_context._get_session_context_keys()
                # _last_session_key_index = list(_all_keys).index(_curr_context._get_session_context_keys()[-1])
                # _resume_keypath_index = list(_all_keys).index('display_fn_name')
                # _keys_to_merge = list(_all_keys)[(_last_session_key_index+1):_resume_keypath_index] # one after the last_session_key_index - ['epochs_source', 'included_qclu_values', 'minimum_inclusion_fr_Hz']
                # _values_to_merge = [_curr_context_dict[k] for k in _keys_to_merge]
                # _merged_dict = dict(zip(_keys_to_merge, _values_to_merge))
                # epochs_source: str = _merged_dict.pop('epochs_source', None)
                # custom_suffix_str: str = '-'.join([epochs_source, *['_'.join([k, str(v),]) for k, v in _merged_dict.items()]])
                # custom_suffix_str ## wrong: 'normal_computed-included_qclu_values_[1, 2, 4, 6, 7, 9]-minimum_inclusion_fr_Hz_5.0'                
                # _curr_key: str = _curr_context.get_description(separator='/') ## TODO: not finished

                if not _curr_key.startswith('/'):
                    _curr_key = "/" + _curr_key
                # active_captured_single_epoch_result.to_hdf(save_path, key=_curr_key, debug_print=True, enable_hdf_testing_mode=True)
                active_captured_single_epoch_result.to_hdf(f, key=_curr_key, debug_print=debug_print, enable_hdf_testing_mode=False, required_zero_padding=num_required_zero_padding, save_full_object=True)
        
        return save_path
    

    @classmethod
    def write_shared_xbin_and_pos_df_to_posterior_h5(cls, save_path: Path, xbin: Optional[NDArray] = None, pos_df: Optional[pd.DataFrame] = None) -> None:
        """ Append session-shared `/xbin` (HDF5 dataset) and `/pos_df` (pandas table) onto an existing posteriors export file. """
        import h5py
        if not isinstance(save_path, Path):
            save_path = Path(save_path).resolve()
        assert save_path.exists(), f'save_path: "{save_path}" must exist before writing shared xbin/pos_df'
        if xbin is not None:
            with h5py.File(save_path, 'a') as f:
                if 'xbin' in f:
                    del f['xbin']
                f.create_dataset('xbin', data=np.asarray(xbin))
            ## END with h5py.File(save_path, 'a')...
            print(f'\t wrote shared /xbin ({np.shape(np.asarray(xbin))}) to "{save_path}"')
        ## END if xbin is not None...
        if pos_df is not None:
            _pos_df = deepcopy(pos_df)
            leftover_object_cols = [c for c in _pos_df.columns if pd.api.types.is_object_dtype(_pos_df[c])]
            for col in leftover_object_cols:
                _pos_df[col] = _pos_df[col].astype(str)
            ## END for col in leftover_object_cols...
            _pos_df.to_hdf(save_path, key='/pos_df', format='table', data_columns=True)
            print(f'\t wrote shared /pos_df (shape={_pos_df.shape}) to "{save_path}"')
        ## END if pos_df is not None...



    @classmethod
    @function_attributes(short_name=None, tags=['MAIN', 'save', 'export', 'HDF5', 'h5'], input_requires=[], output_provides=[], uses=['save_decoded_posteriors_to_HDF5'], used_by=[], creation_date='2024-08-28 08:36', related_items=['LoadedPosteriorContainer.load_batch_hdf5_exports'])
    def perform_save_all_decoded_posteriors_to_HDF5(cls, decoder_laps_filter_epochs_decoder_result_dict: Dict[types.DecoderName, DecodedFilterEpochsResult], decoder_ripple_filter_epochs_decoder_result_dict: Dict[types.DecoderName, DecodedFilterEpochsResult], _save_context: IdentifyingContext, save_path: Path, should_overwrite_extant_file:bool=True,
                                                     pseudo2D_laps_filter_epochs_decoder_result: Optional[DecodedFilterEpochsResult] = None, pseudo2D_ripple_filter_epochs_decoder_result: Optional[DecodedFilterEpochsResult] = None, pseudo2D_decoder_key: str = 'pseudo2D',
                                                     xbin: Optional[NDArray] = None, pos_df: Optional[pd.DataFrame] = None):
        """
        
        Usage:
        
            save_path = Path('output/newest_all_decoded_epoch_posteriors.h5').resolve()
            _parent_save_context: IdentifyingContext = curr_active_pipeline.build_display_context_for_session('save_decoded_posteriors_to_HDF5')
            out_contexts = PosteriorExporting.perform_save_all_decoded_posteriors_to_HDF5(decoder_laps_filter_epochs_decoder_result_dict, decoder_ripple_filter_epochs_decoder_result_dict, _save_context=_parent_save_context, save_path=save_path)
            out_contexts

        History:
            Refactored from `ComputerVisionComputations` on 2024-09-30
            2026-11-18: optional `pseudo2D_*` kwargs inject true merged Pseudo2D under `pseudo2D_decoder_key` alongside the 1D decoders
            2026-11-24: optional `xbin` / `pos_df` written once at file root as `/xbin` and `/pos_df`
        """
        _flat_all_out_paths = []

        def _subfn_inject_pseudo2D(active_dict: Optional[Dict[types.DecoderName, DecodedFilterEpochsResult]], pseudo2D_result: Optional[DecodedFilterEpochsResult], epochs_name: str) -> Optional[Dict[types.DecoderName, DecodedFilterEpochsResult]]:
            """Insert true Pseudo2D into a decoder-result dict under `pseudo2D_decoder_key` when provided."""
            if active_dict is None:
                if pseudo2D_result is None:
                    return None
                active_dict = {}
            ## END if active_dict is None...
            if pseudo2D_result is None:
                return active_dict
            ## END if pseudo2D_result is None...
            if pseudo2D_decoder_key in active_dict:
                print(f'WARN: perform_save_all_decoded_posteriors_to_HDF5: key "{pseudo2D_decoder_key}" already present in {epochs_name} dict; skipping Pseudo2D inject.')
                return active_dict
            ## END if pseudo2D_decoder_key in active_dict...
            active_dict[pseudo2D_decoder_key] = pseudo2D_result
            print(f'\t injected Pseudo2D under decoder key "{pseudo2D_decoder_key}" for epochs_name="{epochs_name}"')
            return active_dict


        def _subfn_perform_save_single_epochs(_active_filter_epochs_decoder_result_dict, a_save_context: IdentifyingContext, epochs_name: str, save_path: Path) -> Dict[types.DecoderName, IdentifyingContext]:
            """ saves a single set of named epochs, like 'laps' or 'ripple' 
            Captures/Updates: _flat_all_out_paths,
        
            """
            _sub_out_contexts = {}
            for a_decoder_name, a_decoder_decoded_epochs_result in _active_filter_epochs_decoder_result_dict.items():
                # _save_context: IdentifyingContext = curr_active_pipeline.build_display_context_for_session('save_decoded_posteriors_to_HDF5', decoder_name=a_decoder_name, epochs_name=epochs_name)
                _specific_save_context = deepcopy(a_save_context).overwriting_context(decoder_name=a_decoder_name, epochs_name=epochs_name)
                print(f'a_decoder_name: {a_decoder_name}, _specific_save_context: {_specific_save_context}')
                if not save_path.exists():
                    print(f'\t file does not exist, so setting allow_append = False')
                    allow_append = False
                else:
                    print(f'\tsave_path exists, so allow_append = True')
                    allow_append = True
                ## END if not save_path.exists()...
                an_out_path = cls.save_decoded_posteriors_to_HDF5(a_decoder_decoded_epochs_result=a_decoder_decoded_epochs_result, out_context=_specific_save_context, save_path=save_path, allow_append=allow_append)
                _sub_out_contexts[a_decoder_name] = _specific_save_context
                _flat_all_out_paths.append(an_out_path)
            ## END for a_decoder_name, a_decoder_decoded_epochs_result in _active_filter_epochs_decoder_result_dict.items()...

            return _sub_out_contexts


        decoder_laps_filter_epochs_decoder_result_dict = _subfn_inject_pseudo2D(decoder_laps_filter_epochs_decoder_result_dict, pseudo2D_laps_filter_epochs_decoder_result, epochs_name='laps')
        decoder_ripple_filter_epochs_decoder_result_dict = _subfn_inject_pseudo2D(decoder_ripple_filter_epochs_decoder_result_dict, pseudo2D_ripple_filter_epochs_decoder_result, epochs_name='ripple')

        if save_path.exists() and should_overwrite_extant_file:
            print(f'\tsave_path "{save_path}" exists and should_overwrite_extant_file==True, so removing file...')
            save_path.unlink(missing_ok=False)
            print(f'\t successfully removed.')
        ## END if save_path.exists() and should_overwrite_extant_file...

        out_contexts = {'laps': None, 'ripple': None}
        if decoder_laps_filter_epochs_decoder_result_dict is not None:
            out_contexts['laps'] = _subfn_perform_save_single_epochs(decoder_laps_filter_epochs_decoder_result_dict, a_save_context=_save_context, epochs_name='laps', save_path=save_path)
        ## END if decoder_laps_filter_epochs_decoder_result_dict is not None...
        if decoder_ripple_filter_epochs_decoder_result_dict is not None:
            out_contexts['ripple'] = _subfn_perform_save_single_epochs(decoder_ripple_filter_epochs_decoder_result_dict, a_save_context=_save_context, epochs_name='ripple', save_path=save_path)
        ## END if decoder_ripple_filter_epochs_decoder_result_dict is not None...
        if (xbin is not None) or (pos_df is not None):
            cls.write_shared_xbin_and_pos_df_to_posterior_h5(save_path=save_path, xbin=xbin, pos_df=pos_df)
        ## END if (xbin is not None) or (pos_df is not None)...
        return out_contexts, _flat_all_out_paths


    @classmethod
    @function_attributes(short_name=None, tags=['posterior', 'HDF5', 'load'], input_requires=[], output_provides=[], uses=['h5py'], used_by=[], creation_date='2024-08-05 10:47', related_items=['save_decoded_posteriors_to_HDF5'])
    def load_decoded_posteriors_from_HDF5(cls, load_path: Path, debug_print=True) -> Dict[types.DecoderName, Dict[KnownEpochsName, Dict]]:
        """
        Load the transition matrix info from a file
        
        Usage:
            load_path = Path('output/2024-11-26_Lab_newest_all_decoded_epoch_posteriors.h5')

            ## used for reconstituting dataset:
            required_dataset_type_fields = ['p_x_given_n', 'p_x_given_n_grey', 'most_likely_positions', 'most_likely_position_indicies', 'time_bin_edges', 't_bin_centers']
            optional_full_object_fields = ['p_x_given_n_full', 'spkcount'] ## present only when saved with save_full_object=True
            dataset_type_fields = required_dataset_type_fields + optional_full_object_fields
            decoder_names = ['long_LR', 'long_RL', 'short_LR', 'short_RL']

            _out_dict, (session_key_parts, custom_replay_parts) = PosteriorExporting.load_decoded_posteriors_from_HDF5(load_path=load_path, debug_print=True)
            _out_ripple_only_dict = {k:v['ripple'] for k, v in _out_dict.items()} ## cut down to only the laps

            ## build the final ripple data outputs:
            ripple_data_field_dict = {}
            # active_var_key: str = 'p_x_given_n' # dataset_type_fields	

            for active_var_key in dataset_type_fields:
                if (active_var_key in optional_full_object_fields) and (len(next(iter(_out_ripple_only_dict.values())).get(active_var_key, [])) == 0):
                    continue ## skip optional/full-object fields missing from this file
                ripple_data_field_dict[active_var_key] = {
                    a_decoder_name: [v for v in _out_ripple_only_dict[a_decoder_name][active_var_key]] for a_decoder_name in decoder_names
                }


            ripple_img_dict = ripple_data_field_dict['p_x_given_n_grey']
            ripple_img_dict['long_LR'][0]
        
        
        History:
            Refactored from `ComputerVisionComputations` on 2024-09-30
            2026-11-11: accept optional `save_full_object=True` leafs (`p_x_given_n_full`, `spkcount`); warn on old-format files missing `p_x_given_n_full`
        """
        if not isinstance(load_path, Path):
            load_path = Path(load_path).resolve()

        assert load_path.exists(), f"load_path: '{load_path}' does not exist!"

        import warnings
        import h5py
        from pyphocorehelpers.Filesystem.HDF5.hdf5_file_helpers import HDF5_Helper

        # Legacy export fields (always expected) + optional round-trip fields from `SingleEpochDecodedResult.to_hdf(..., save_full_object=True)`
        required_dataset_type_fields = ['p_x_given_n', 'p_x_given_n_grey', 'most_likely_positions', 'most_likely_position_indicies', 'time_bin_edges', 't_bin_centers']
        optional_full_object_fields = ['p_x_given_n_full', 'spkcount'] # optional: only present for save_full_object=True exports
        attribute_type_fields = ['nbins', 'epoch_data_index', 'n_xbins', 'creation_date']

        # Usage
        found_groups = HDF5_Helper.find_groups_by_name(load_path, 'save_decoded_posteriors_to_HDF5')
        if debug_print:
            print(found_groups) # ['kdiba/gor01/one/2006-6-08_14-26-15/save_decoded_posteriors_to_HDF5']
        assert len(found_groups) == 1, f"{found_groups}"
        _save_key: str = found_groups[0]
        if debug_print:
            print(f'_save_key: {_save_key}')

        # leaf_datasets = get_leaf_datasets(load_path)
        # print(leaf_datasets)

        curr_export_result_save_properties = _save_key.split('/') # split into its path parts, like "/kdiba/gor01/one/2006-6-09_1-22-43/normal_computed/[1, 2, 4, 6, 7, 9]/5.0/save_decoded_posteriors_to_HDF5"
        if debug_print:
            print(f'curr_export_result_save_properties: {curr_export_result_save_properties}')
        assert curr_export_result_save_properties[-1] == 'save_decoded_posteriors_to_HDF5', f"last component should equal 'save_decoded_posteriors_to_HDF5' but instead it equals: {curr_export_result_save_properties[-1]}"
        session_key_parts = curr_export_result_save_properties[:4]
        session_key_str: str = '-'.join(session_key_parts)
        print(f'session_key_str: "{session_key_str}"')
        
        custom_replay_parts = curr_export_result_save_properties[4:-1]

        print(f'session_key_parts: {session_key_parts}')
        print(f'custom_replay_parts: {custom_replay_parts}')
        if len(custom_replay_parts) == 3:
            custom_replay_name, fr_Hz, qclus = custom_replay_parts
        elif len(custom_replay_parts) == 1:
            custom_suffix_str = custom_replay_parts[0]
            
        else:
            # raise NotImplementedError(f'could not parse curr_export_result_save_properties: {curr_export_result_save_properties}, ')
            print(f'ERROR: could not parse curr_export_result_save_properties: {curr_export_result_save_properties} for file: "{load_path.as_posix()}". Skipping those properties but loading anyway.')
            pass


        out_dict: Dict = {}
        saw_p_x_given_n_full: bool = False

        with h5py.File(load_path, 'r') as f:            
            main_save_group = f[_save_key]
            # if debug_print:
            #     print(f'main_save_group: {main_save_group}')
            
            for decoder_prefix in main_save_group.keys():
                # if debug_print:
                #     print(f'decoder_prefix: {decoder_prefix}')
                if decoder_prefix not in out_dict:
                    out_dict[decoder_prefix] = {}

                decoder_group = main_save_group[decoder_prefix]
                for known_epochs_name in decoder_group.keys():
                    # if debug_print:
                    #     print(f'\tknown_epochs_name: {known_epochs_name}')
                    if known_epochs_name not in out_dict[decoder_prefix]:
                        out_dict[decoder_prefix][known_epochs_name] = {}
                        
                    decoder_epochtype_group = decoder_group[known_epochs_name]
                    
                    ## allocate required outputs; optional full-object leafs are added only when present in the file
                    out_dict[decoder_prefix][known_epochs_name] = {k:list() for k in required_dataset_type_fields}
                    
                    for dataset_name in decoder_epochtype_group.keys():
                        # if debug_print:
                        #     print(f'\t\tdataset_name: {dataset_name}')
                            
                        ## the lowest-level group before the data itself
                        dataset_final_group = decoder_epochtype_group[dataset_name]
                        # dataset_type_fields
                        
                        for leaf_data_key, leaf_data in dataset_final_group.items():
                            # if debug_print:
                            #     print(f'\t\t\tleaf_data_key: {leaf_data_key}')
                            # array = decoder_epochtype_group[dataset_name][f"p_x_given_n[{dataset_name}]"][()]
                            # array = decoder_epochtype_group[dataset_name][f"p_x_given_n[{dataset_name}]"][()]
                            array = leaf_data[()] # should get the NDArray
                            # if debug_print:
                            #     print(f'\t\t\t\tarray: {type(array)}')
                            
                            if leaf_data_key not in out_dict[decoder_prefix][known_epochs_name]:
                                out_dict[decoder_prefix][known_epochs_name][leaf_data_key] = list() ## optional/unknown leaf datasets (e.g. p_x_given_n_full, spkcount)
                            out_dict[decoder_prefix][known_epochs_name][leaf_data_key].append(array) #
                            if leaf_data_key == 'p_x_given_n_full':
                                saw_p_x_given_n_full = True
                            
                        # array = decoder_epochtype_group[dataset_name] #[()]
                        
                        
                        # array = decoder_epochtype_group[dataset_name][f"p_x_given_n[()]"]
                        # array = decoder_epochtype_group[dataset_name][f"p_x_given_n[{dataset_name}]"][()]
                        # if debug_print:
                        #     print(f'\t\t\tarray: {type(array)}')
                        # markov_order = group[dataset_name].attrs['index']
                        # arrays_list.append((markov_order, array))
                        # arrays_list.append(array)
                
                    # arrays_list.sort(key=lambda x: x[0])  # Sort by markov_order
                    # out_dict[decoder_prefix] = [array for _, array in arrays_list]
                    # if decoder_prefix not in out_dict[epochs_name]:
                        # out_dict[epochs_name][decoder_prefix] = arrays_list
                    # out_dict[epochs_name][decoder_prefix] = arrays_list
                    
        # END open

        if not saw_p_x_given_n_full:
            warnings.warn(
                f"Old-format decoded posteriors HDF5 (missing 'p_x_given_n_full'): '{load_path.as_posix()}'. "
                f"Loaded legacy fields only; `SingleEpochDecodedResult.read_hdf` round-trip may use x-marginal `p_x_given_n` instead of the full posterior. "
                f"Re-export with `save_full_object=True` to include 'p_x_given_n_full'/'spkcount'.",
                UserWarning,
                stacklevel=2,
            )

        return out_dict, (session_key_parts, custom_replay_parts)


    # ==================================================================================================================== #
    # Other/Testing                                                                                                        #
    # ==================================================================================================================== #

    @function_attributes(short_name=None, tags=['export', 'raster', 'pseudo2D', 'image', 'pyqtgraph'], input_requires=[], output_provides=[], uses=['new_plot_raster_plot', 'export_pyqtgraph_plot', 'build_shared_sorted_neuron_color_maps'], used_by=['_perform_export_current_epoch_marginal_and_raster_images'], creation_date='2026-03-07 16:00', related_items=['RankOrderRastersDebugger.save_figure'])
    @classmethod
    def save_pseudo2D_decoder_raster_as_image(cls, pseudo2D_decoder: BasePositionDecoder, spikes_df: pd.DataFrame, epoch_t_start: float, epoch_t_stop: float, export_path: Path,
                                               desired_width: int = 2048, desired_height: Optional[int] = None, filename: str = 'pseudo2D_raster.png', debug_print: bool = False, unit_colors_map: Optional[Dict]=None, **kwargs) -> Path:
        """Save a peak-sorted spike raster for the merged Pseudo2D (`all_directional`) decoder as a PNG.

        Uses the same PyQtGraph raster + `export_pyqtgraph_plot` path as the four 1D decoder rasters
        (`RankOrderRastersDebugger.save_figure`), so title/grid/tick style match `{decoder}_raster.png`.

        Uses `pseudo2D_decoder.neuron_IDs` (union across contexts) and spikes in `[epoch_t_start, epoch_t_stop]`.
        Y-order: for each cell, take the track-x peak in the decoder band with the strongest peak
        (max over the 4 context bands), then sort units by that peak x.
        Prefer passing `unit_colors_map` from the live RankOrder widget so colors match the four 1D panels.

        Returns
        -------
        Path
            Absolute path to the written raster image (`pseudo2D_raster.png` by default).
        """
        import pyphoplacecellanalysis.External.pyqtgraph as pg
        from pyphoplacecellanalysis.General.Mixins.ExportHelpers import export_pyqtgraph_plot
        from pyphoplacecellanalysis.General.Pipeline.Stages.DisplayFunctions.SpikeRasters import build_shared_sorted_neuron_color_maps, new_plot_raster_plot
        from pyphoplacecellanalysis.GUI.PyQtPlot.Widgets.ContainerBased.RankOrderRastersDebugger import RankOrderRastersDebugger

        export_path = Path(export_path).resolve()
        export_path.mkdir(parents=True, exist_ok=True)
        out_path: Path = export_path.joinpath(filename).resolve()

        include_aclu_labels: bool = bool(kwargs.pop('include_aclu_labels', False))
        sorted_ids = RankOrderRastersDebugger.compute_pseudo2D_peak_across_decoder_sorted_neuron_ids(pseudo2D_decoder)
        n_cells: int = int(len(sorted_ids))
        if n_cells == 0:
            raise ValueError('pseudo2D_decoder has no neuron_IDs; cannot export Pseudo2D raster.')

        if unit_colors_map is None:
            unit_colors_map, _unit_colors_ndarray_map = build_shared_sorted_neuron_color_maps([sorted_ids])
        else:
            unit_colors_map = deepcopy(unit_colors_map)
            missing_ids = [int(a) for a in sorted_ids if int(a) not in unit_colors_map]
            if len(missing_ids) > 0:
                from pyphoplacecellanalysis.General.Mixins.DataSeriesColorHelpers import DataSeriesColorHelpers
                n_existing: int = int(len(unit_colors_map))
                n_total: int = int(n_existing + len(missing_ids))
                _neuron_qcolors_list, _ = DataSeriesColorHelpers.build_cell_colors(n_total, colormap_name='PAL-relaxed_bright', colormap_source=None, return_255_array=True)
                for i, aclu_id in enumerate(missing_ids):
                    unit_colors_map[int(aclu_id)] = _neuron_qcolors_list[n_existing + i]
                ## END for i, aclu_id in enumerate(missing_ids)...
            ## END if len(missing_ids) > 0...
        ## END if unit_colors_map is None...
        a_spikes_df = deepcopy(spikes_df).spikes.sliced_by_neuron_id(sorted_ids)
        ## Keep full spike history for raster construction (same as live RankOrder panels), then zoom X to the epoch:
        a_spikes_df, _neuron_id_to_new_IDX_map = a_spikes_df.spikes.rebuild_fragile_linear_neuron_IDXs()

        raster_setup = new_plot_raster_plot(a_spikes_df, sorted_ids, unit_sort_order=np.arange(n_cells), unit_colors_list=deepcopy(unit_colors_map),
                                            scatter_plot_kwargs=None, scatter_app_name='pho_pseudo2D_raster_export', defer_show=True, active_context=None, add_debug_header_label=False)
        _app, _win, plots, _plots_data = raster_setup.app, raster_setup.win, raster_setup.plots, raster_setup.plots_data
        a_root_plot = plots.root_plot
        ## Match RankOrderRastersDebugger 1D panel chrome:
        a_root_plot.setTitle(title='pseudo2D')
        a_root_plot.hideAxis('left')
        a_root_plot.showAxis('bottom')
        a_root_plot.setXRange(float(epoch_t_start), float(epoch_t_stop), padding=0.0)
        a_root_plot.setAutoPan(False)
        a_root_plot.setYRange(-0.5, float(n_cells), padding=0.0)
        try:
            a_root_plot.getAxis('bottom').setTicks(None) # auto time ticks over the epoch window
            a_root_plot.getAxis('left').setTicks([])
            a_root_plot.getAxis('left').setStyle(showValues=False)
        except Exception:
            pass

        if include_aclu_labels:
            new_sorted_raster = getattr(_plots_data, 'new_sorted_raster', None)
            if new_sorted_raster is not None:
                aclu_y_values_dict = {int(aclu): float(new_sorted_raster.neuron_y_pos[aclu]) for aclu in new_sorted_raster.neuron_IDs}
                a_decoder_color_map = {int(k): v for k, v in deepcopy(new_sorted_raster.neuron_colors).items()}
                RankOrderRastersDebugger._build_neuron_y_labels(a_root_plot, a_decoder_color_map, aclu_y_values_dict)
            ## END if new_sorted_raster is not None...
        ## END if include_aclu_labels...

        ## Size the window before export so ImageExporter width-only scaling doesn't leave a tiny plot in a huge frame:
        _export_h: int = int(desired_height) if (desired_height is not None) else max(480, int(round(float(desired_width) * max(n_cells, 1) / 40.0)))
        try:
            _win.resize(int(desired_width), int(_export_h))
            pg.QtWidgets.QApplication.processEvents()
        except Exception:
            pass

        export_kwargs = dict(kwargs)
        export_kwargs.setdefault('width', int(desired_width))
        export_kwargs.setdefault('height', int(_export_h))
        export_pyqtgraph_plot(a_root_plot, savepath=out_path, background=pg.mkColor(0, 0, 0, 0), **export_kwargs)
        try:
            _win.close()
        except Exception:
            pass
        if debug_print:
            print(f'saved Pseudo2D raster to: "{out_path.as_posix()}" (n_cells={n_cells}, t=[{epoch_t_start}, {epoch_t_stop}])')
        return out_path


    @function_attributes(short_name=None, tags=['export', 'images', 'marginals', 'testing'], input_requires=[], output_provides=[], uses=['.save_marginals_arrays_as_image'], used_by=['_perform_export_current_epoch_marginal_and_raster_images'], creation_date='2025-05-13 19:45', related_items=[])
    @classmethod
    def _test_export_marginals_for_figure(cls, directional_merged_decoders_result: DirectionalPseudo2DDecodersResult, filtered_decoder_filter_epochs_decoder_result_dict: Dict[str, DecodedFilterEpochsResult], clicked_epoch: NDArray, context_specific_root_export_path: Path, epoch_specific_folder: Path,
                                           epoch_id_identifier_str='ripple', complete_epoch_identifier_str: Optional[str]=None, debug_print=True, export_kind: Optional[HeatmapExportKind] = None, allow_override_aspect_ratio:bool=True, **kwargs):
        """
            Takes a `clicked_epoch` start_t 
            
            
                epoch_id_identifier_str='ripple'

        """
        from neuropy.core.epoch import ensure_dataframe

        # root_export_path = Path(r"E:\Dropbox (Personal)\Active\Kamran Diba Lab\Pho-Kamran-Meetings\2024-05-01 - Pseudo2D Again\array_as_image").resolve() # Apogee
        # # root_export_path = Path('/media/halechr/MAX/cloud/University of Michigan Dropbox/Pho Hale/Pho Diba Paper 2023/array_as_image').resolve() # Lab
        
        # ## Session-specific folder:
        # context_specific_root_export_path = root_export_path.joinpath(curr_context.get_description(separator='_')).resolve()
        # context_specific_root_export_path.mkdir(exist_ok=True)
        # assert context_specific_root_export_path.exists()

        # # Epoch-specific folder:
        # ripple_specific_folder: Path = context_specific_root_export_path.joinpath(f"ripple_{active_epoch_dict['ripple_idx']}").resolve()
        # ripple_specific_folder.mkdir(exist_ok=True)
        # assert ripple_specific_folder.exists()
        
        
        # # ==================================================================================================================== #
        # # Export Rasters:                                                                                                      #
        # # ==================================================================================================================== #
        
        # # Get the clicked epoch from the _out_ripple_rasters GUI _____________________________________________________________ #
        # active_epoch_tuple = deepcopy(_out_ripple_rasters.active_epoch_tuple)
        # active_epoch_dict = {k:getattr(active_epoch_tuple, k) for k in ['start', 'stop', 'ripple_idx', 'Index']} # , 'session_name', 'time_bin_size', 'delta_aligned_start_t' {'start': 1161.0011335673044, 'stop': 1161.274357107468, 'session_name': '2006-6-09_1-22-43', 'time_bin_size': 0.025, 'delta_aligned_start_t': 131.68452480540145}
        # # clicked_epoch = np.array([169.95631618227344, 170.15983607806265])
        # # clicked_epoch = np.array([91.57839279191103, 91.857145929])
        # clicked_epoch = np.array([active_epoch_dict['start'], active_epoch_dict['stop']])
        # # OUTPUTS: clicked_epoch
        
        # # Save out the actual raster-plots ___________________________________________________________________________________ #
        # _out_rasters_save_paths = _out_ripple_rasters.save_figure(export_path=ripple_specific_folder)
        # _out_rasters_save_paths
        
        ## OUTPUTS: ripple_specific_folder, _out_rasters_save_paths

        
        # ==================================================================================================================== #
        # Export Pseudo2D Step-by-Step Raw Posteriors and their Marginalizations over Track Identity                           #
        # ==================================================================================================================== #

        ## INPUTS: directional_merged_decoders_result, context_specific_root_export_path, 
        
        directional_merged_decoders_result.perform_compute_marginals()
        assert context_specific_root_export_path.exists()
        print(f'parent_array_as_image_output_folder: "{context_specific_root_export_path}"')

        ## INPUTS: clicked_epoch, 
        if epoch_id_identifier_str == 'ripple':
            active_filter_epochs_decoder_result: DecodedFilterEpochsResult = deepcopy(directional_merged_decoders_result.all_directional_ripple_filter_epochs_decoder_result)
        elif epoch_id_identifier_str in ('laps','lap'):
            active_filter_epochs_decoder_result: DecodedFilterEpochsResult = deepcopy(directional_merged_decoders_result.all_directional_laps_filter_epochs_decoder_result)
        else:
            raise NotImplementedError(f'epoch_id_identifier_str: {epoch_id_identifier_str}')
        
        epoch_data_IDXs = active_filter_epochs_decoder_result.filter_epochs.epochs.find_data_indicies_from_epoch_times(np.atleast_1d(clicked_epoch[0])) # [262], [296]
        if debug_print:
            print(f'epoch_ids: {epoch_data_IDXs}')

        if len(epoch_data_IDXs) < 1:
            print(f'WARN: no found epoch_ids from the provided clicked_epoch: {clicked_epoch}!!')
        assert (len(epoch_data_IDXs) > 0), f"no found epoch_ids from the provided clicked_epoch: {clicked_epoch}"
        # Determine the index we'll use ______________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________ #
        # an_active_filter_epochs_decoder_result = list(filtered_decoder_filter_epochs_decoder_result_dict.values())[0] #['long_LR']
        # epoch_data_IDXs = an_active_filter_epochs_decoder_result.filter_epochs.epochs.find_data_indicies_from_epoch_times(np.atleast_1d(clicked_epoch[0])) # [262], [296]
        # {k:an_active_filter_epochs_decoder_result.filter_epochs.epochs.find_data_indicies_from_epoch_times(np.atleast_1d(clicked_epoch[0])) for k, an_active_filter_epochs_decoder_result in filtered_decoder_filter_epochs_decoder_result_dict.items()}
        # active_epoch_id: int = int(epoch_data_IDXs[0])
        active_epoch_data_IDX: int = int(epoch_data_IDXs[0])
        active_epoch_id: int = int(ensure_dataframe(active_filter_epochs_decoder_result.filter_epochs)['label'][active_epoch_data_IDX])

        # active_epoch_id: int = int(epoch_data_IDXs[0]) # assume a single epoch idx
        if debug_print:
            print(f'epoch_idx: {active_epoch_id}')
        if complete_epoch_identifier_str is None:
            complete_epoch_identifier_str: str = f"{epoch_id_identifier_str}[{active_epoch_id:03d}]" # format `{active_epoch_dict['Index']}` as a fixed-width integer with leading zeros as needed to make sure the resulting files can be sorted by filename
        else:
            ## use the user provided ones
            pass

        assert complete_epoch_identifier_str is not None
        if debug_print:
            print(f'complete_epoch_identifier_str: {complete_epoch_identifier_str}')


        # if complete_epoch_identifier_str is not None:
            # complete_epoch_identifier_strs = [complete_epoch_identifier_str]
            
        complete_epoch_identifier_strs = [complete_epoch_identifier_str]
            
        ## Sanity check:
        if debug_print:
            curr_epoch_result: SingleEpochDecodedResult = active_filter_epochs_decoder_result.get_result_for_epoch_at_time(epoch_start_time=clicked_epoch[0])
            print(f"curr_epoch_result.epoch_info_tuple: {curr_epoch_result.epoch_info_tuple}")
            print(f"\tnbins: {curr_epoch_result.nbins}")
            print(f'\tactive_filter_epochs_decoder_result.decoding_time_bin_size: {active_filter_epochs_decoder_result.decoding_time_bin_size}')
            # curr_epoch_result.time_bin_container

        # active_filter_epochs_decoder_result.all_directional_ripple_filter_epochs_decoder_result
        out_image_save_tuple_dict = cls.save_marginals_arrays_as_image(directional_merged_decoders_result=directional_merged_decoders_result, parent_array_as_image_output_folder=context_specific_root_export_path,
                                                          epoch_id_identifier_str=epoch_id_identifier_str, epoch_IDXs=epoch_data_IDXs, complete_epoch_identifier_strs=complete_epoch_identifier_strs,
                                                          debug_print=True, export_kind=export_kind, include_value_labels=False, allow_override_aspect_ratio=allow_override_aspect_ratio,# **kwargs,
                                                        )

        # ==================================================================================================================== #
        # Export Decoded Position Posteriors                                                                                   #
        # ==================================================================================================================== #
        from pyphoplacecellanalysis.Analysis.Decoder.reconstruction import SingleEpochDecodedResult
        ## INPUTS: filtered_decoder_filter_epochs_decoder_result_dict, parent_array_as_image_output_folder, epoch_id_identifier_str='ripple', 

        # assert parent_array_as_image_output_folder.exists()
        assert epoch_specific_folder.exists()



        # # Make epoch folder
        # ripple_specific_folder = parent_array_as_image_output_folder.joinpath(f'{epoch_id_identifier_str}_{epoch_id}').resolve()
        # ripple_specific_folder.mkdir(exist_ok=True)

        out_image_paths = {}
        for k, v in filtered_decoder_filter_epochs_decoder_result_dict.items():
            # v: DecodedFilterEpochsResult
            a_result: SingleEpochDecodedResult = v.get_result_for_epoch_at_time(epoch_start_time=clicked_epoch[0])
            print(f"{k}: filtered_decoder_filter_epochs_decoder_result_dict[{k}].decoding_time_bin_size: {v.decoding_time_bin_size}") # 0.016!! 
            _img_path = epoch_specific_folder.joinpath(f'{complete_epoch_identifier_str}_posterior_{k}.png').resolve()
            a_result.save_posterior_as_image(_img_path, export_kind=HeatmapExportKind.COLORMAPPED, colormap='Oranges', allow_override_aspect_ratio=allow_override_aspect_ratio, flip_vertical_axis=True, **kwargs) # #TODO 2025-05-14 08:30: - [ ] forced orange
            out_image_paths[k] = _img_path

        return out_image_save_tuple_dict, out_image_paths



    @function_attributes(short_name=None, tags=['marginal', 'export', 'figure-S2'], input_requires=[], output_provides=[], uses=['cls._test_export_marginals_for_figure'], used_by=[], creation_date='2024-09-06 00:00', related_items=[])
    @classmethod
    def _perform_export_current_epoch_marginal_and_raster_images(cls, _out_ripple_rasters: "RankOrderRastersDebugger", directional_merged_decoders_result, filtered_decoder_filter_epochs_decoder_result_dict, active_session_context, root_export_path: Path, epoch_id_identifier_str='lap',
                                                                 desired_width = 2048, desired_height = 720, debug_print=False, include_pseudo2D_raster: bool = True, **kwargs,
                                                                 ):
        """ Exports all rasters, marginals, and posteriors as images

        Called on `_out_ripple_rasters: RankOrderRastersDebugger`

        include_pseudo2D_raster: when True (default), also writes `pseudo2D_raster.png` for
        `directional_merged_decoders_result.all_directional_pf1D_Decoder` spikes and appends that
        path after the four 1D raster paths in `_out_rasters_save_paths`. The 4-column merged stack
        still uses only the first four rasters.
        
        Usage:        
            from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting

            root_export_path: Path = Path(r"/media/halechr/MAX/cloud/University of Michigan Dropbox/Pho Hale/Pho Diba Paper 2023/array_as_image").resolve() # Lab

            epoch_specific_folder, (out_image_save_tuple_dict, _out_rasters_save_paths, merged_img_save_path) = PosteriorExporting._perform_export_current_epoch_marginal_and_raster_images(_out_ripple_rasters=_out_ripple_rasters, directional_merged_decoders_result=directional_merged_decoders_result, 
                filtered_decoder_filter_epochs_decoder_result_dict=decoder_ripple_filter_epochs_decoder_result_dict, epoch_id_identifier_str='ripple',
                # filtered_decoder_filter_epochs_decoder_result_dict=decoder_laps_filter_epochs_decoder_result_dict, epoch_id_identifier_str='lap',
                active_session_context=curr_context, 
                root_export_path = root_export_path,
            )


            file_uri_from_path(epoch_specific_folder)
            fullwidth_path_widget(a_path=epoch_specific_folder, file_name_label="epoch_specific_folder:")

        """
        from neuropy.core.epoch import ensure_dataframe
        from pyphocorehelpers.plotting.media_output_helpers import vertical_image_stack, horizontal_image_stack

        # Get the clicked epoch from the _out_ripple_rasters GUI _____________________________________________________________ #
        active_epoch_tuple = deepcopy(_out_ripple_rasters.active_epoch_tuple) # EpochTuple(Index=21, start=1193.98785331822, stop=1194.1515601143474, label=284, duration=0.1637067961273715, end=1194.1515601143474, wcorr=0.7139066712389361, P_decoder=0.2918033246241751, pearsonr=-0.521100995923076, mseq_len=5, mseq_len_ignoring_intrusions=5, mseq_len_ignoring_intrusions_and_repeats=5, mseq_len_ratio_ignoring_intrusions_and_repeats=0.7142857142857143, mseq_tcov=0.576271186440678, mseq_dtrav=165.8334349469577, avg_jump_cm=34.83895692162977, travel=0.1899320081397262, coverage=0.3050847457627119, total_distance_traveled=0.8474576271186441, track_coverage_score=0.8474576271186441, longest_sequence_length=5, longest_sequence_length_ratio=0.7142857142857143, direction_change_bin_ratio=0.0, congruent_dir_bins_ratio=1.0, total_congruent_direction_change=243.8726984514084, total_variation=243.8726984514084, integral_second_derivative=5281.281702837474, stddev_of_diff=19.441955441371213, is_user_annotated_epoch=True, is_valid_epoch=True, session_name='2006-6-07_16-40-19', delta_aligned_start_t=-42.27839204540942, pre_post_delta_category='pre-delta', maze_id=0, unique_active_aclus=array([39,  7, 52, 63, 40,  6, 27, 55, 11, 53, 24, 17,  8, 60]), n_unique_aclus=14)
        if debug_print:
            print(f'active_epoch_tuple: {active_epoch_tuple}')
        # active_epoch_dict = {k:getattr(active_epoch_tuple, k) for k in ['start', 'stop', 'ripple_idx', 'Index']} # , 'session_name', 'time_bin_size', 'delta_aligned_start_t' {'start': 1161.0011335673044, 'stop': 1161.274357107468, 'session_name': '2006-6-09_1-22-43', 'time_bin_size': 0.025, 'delta_aligned_start_t': 131.68452480540145}
        active_epoch_dict = {k:getattr(active_epoch_tuple, k) for k in ['start', 'stop', 'Index', 'label']} # , 'session_name', 'time_bin_size', 'delta_aligned_start_t' {'start': 1161.0011335673044, 'stop': 1161.274357107468, 'session_name': '2006-6-09_1-22-43', 'time_bin_size': 0.025, 'delta_aligned_start_t': 131.68452480540145}
        # EpochTuple(Index=8, lap_idx=8, lap_start_t=499.299262000015, P_Long_LR=0.83978564760147, P_Long_RL=0.06863305250806279, P_Short_LR=0.08466212906826685, P_Short_RL=0.006919170822200387, most_likely_decoder_index=0, start=499.299262000015, stop=504.80590599996503, label='8', duration=5.506643999950029, lap_id=9, lap_dir=1, long_LR_pf_peak_x_pearsonr=-0.775475552508641, long_RL_pf_peak_x_pearsonr=-0.5082034915116096, short_LR_pf_peak_x_pearsonr=-0.7204573376193804, short_RL_pf_peak_x_pearsonr=-0.4648058215927542, best_decoder_index=0, session_name='2006-6-08_14-26-15', time_bin_size=0.25, delta_aligned_start_t=-712.2588180310559)

        # clicked_epoch = np.array([169.95631618227344, 170.15983607806265])
        # clicked_epoch = np.array([91.57839279191103, 91.857145929])
        if debug_print:
            print(f'clicked_epoch: {active_epoch_dict}')
        clicked_epoch = np.array([active_epoch_dict['start'], active_epoch_dict['stop']])
        # OUTPUTS: clicked_epoch
        if debug_print:
            print(f'clicked_epoch: {clicked_epoch}')

        ## Export Marginal Pseudo2D posteriors and rasters for middle-clicked epochs:
        
        # Determine the index we'll use ______________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________ #
        an_active_filter_epochs_decoder_result = list(filtered_decoder_filter_epochs_decoder_result_dict.values())[0] #['long_LR']
        epoch_data_IDXs = an_active_filter_epochs_decoder_result.filter_epochs.epochs.find_data_indicies_from_epoch_times(np.atleast_1d(clicked_epoch[0])) # [262], [296]
        # {k:an_active_filter_epochs_decoder_result.filter_epochs.epochs.find_data_indicies_from_epoch_times(np.atleast_1d(clicked_epoch[0])) for k, an_active_filter_epochs_decoder_result in filtered_decoder_filter_epochs_decoder_result_dict.items()}
        # active_epoch_id: int = int(epoch_data_IDXs[0])
        active_epoch_data_IDX: int = int(epoch_data_IDXs[0])
        active_epoch_id: int = int(ensure_dataframe(an_active_filter_epochs_decoder_result.filter_epochs)['label'][active_epoch_data_IDX])
        

        # active_epoch_id: int = int(active_epoch_dict['Index']) #
        ## OUTPUTS: active_epoch_id

        ## Session-specific folder:
        context_specific_root_export_path = root_export_path.joinpath(active_session_context.get_description(separator='_')).resolve()
        context_specific_root_export_path.mkdir(exist_ok=True)
        assert context_specific_root_export_path.exists()

        # Epoch-specific folder:
        complete_epoch_identifier_str: str = f"{epoch_id_identifier_str}_{active_epoch_id:03d}" # format `{active_epoch_dict['Index']}` as a fixed-width integer with leading zeros as needed to make sure the resulting files can be sorted by filename
        # ripple_specific_folder: Path = context_specific_root_export_path.joinpath(f"ripple_{active_epoch_dict['ripple_idx']}").resolve()
        # ripple_specific_folder: Path = context_specific_root_export_path.joinpath(f"ripple_{active_epoch_dict['Index']}").resolve()
        a_specific_epoch_type_specific_folder: Path = context_specific_root_export_path.joinpath(complete_epoch_identifier_str).resolve() # like 'ripple' or 'laps'
        
        a_specific_epoch_type_specific_folder.mkdir(exist_ok=True)
        assert a_specific_epoch_type_specific_folder.exists()
        # file_uri_from_path(ripple_specific_folder)
        # fullwidth_path_widget(a_path=ripple_specific_folder, file_name_label="lap_specific_folder:")

        # clicked_epoch: {'start': 105.40014315512963, 'stop': 105.56255971186329, 'ripple_idx': 8, 'Index': 8}
        # clicked_epoch: [105.4 105.563]
        # ripple_8

        # ==================================================================================================================== #
        # Export Rasters:                                                                                                      #
        # ==================================================================================================================== #

        # Save out the actual raster-plots ___________________________________________________________________________________ #
        ## save_figure syncs every panel (1D + Pseudo2D dock) to clicked_epoch X-range with matching bottom time ticks.
        _out_rasters_save_paths = _out_ripple_rasters.save_figure(export_path=a_specific_epoch_type_specific_folder,
                                                                width=desired_width,
                                                                #    height=desired_height,
                                                                **kwargs,
                                                                )
        # _out_rasters_save_paths — four 1D decoder rasters (+ pseudo2D if already docked in the widget)

        _already_has_pseudo2D_raster: bool = any((Path(p).name == 'pseudo2D_raster.png') for p in _out_rasters_save_paths)
        if include_pseudo2D_raster and (not _already_has_pseudo2D_raster):
            ## Fallback when the live widget has no Pseudo2D dock: render a matching PNG via Agg/PyQt helper
            pseudo2D_decoder = getattr(directional_merged_decoders_result, 'all_directional_pf1D_Decoder', None)
            if pseudo2D_decoder is not None:
                _unit_colors_map = getattr(getattr(_out_ripple_rasters, 'plots_data', None), 'unsorted_unit_colors_map', None)
                _pseudo2D_raster_path = cls.save_pseudo2D_decoder_raster_as_image(
                    pseudo2D_decoder=pseudo2D_decoder,
                    spikes_df=_out_ripple_rasters.global_spikes_df,
                    epoch_t_start=float(clicked_epoch[0]),
                    epoch_t_stop=float(clicked_epoch[1]),
                    export_path=a_specific_epoch_type_specific_folder,
                    desired_width=desired_width,
                    desired_height=desired_height,
                    debug_print=debug_print,
                    unit_colors_map=_unit_colors_map,
                )
                _out_rasters_save_paths.append(_pseudo2D_raster_path)
            elif debug_print:
                print('WARN: include_pseudo2D_raster=True but directional_merged_decoders_result.all_directional_pf1D_Decoder is None; skipping Pseudo2D raster.')
            ## END if pseudo2D_decoder is not None...
        ## END if include_pseudo2D_raster and (not _already_has_pseudo2D_raster)...

        # OUTPUTS: ripple_specific_folder, _out_rasters_save_paths
        out_image_save_tuple_dict = cls._test_export_marginals_for_figure(directional_merged_decoders_result=directional_merged_decoders_result,
                                                                                        filtered_decoder_filter_epochs_decoder_result_dict=filtered_decoder_filter_epochs_decoder_result_dict, ## laps
                                                                                        clicked_epoch=clicked_epoch,
                                                                                        context_specific_root_export_path=context_specific_root_export_path, epoch_specific_folder=a_specific_epoch_type_specific_folder,
                                                                                        epoch_id_identifier_str=epoch_id_identifier_str, complete_epoch_identifier_str=complete_epoch_identifier_str,
                                                                                        debug_print=False, desired_width=desired_width, desired_height=desired_height)
        # out_image_save_tuple_dict

        ## INPUTS: _out_rasters_save_paths, out_image_save_tuple_dict[-1]
        ## Keep 4-column stack on the four 1D rasters only (Pseudo2D path may be appended at index 4).
        _one_d_raster_paths = list(_out_rasters_save_paths)[:4]

        # Open the images
        _raster_imgs = [Image.open(i) for i in _one_d_raster_paths]
        # Open the images
        _posterior_imgs = [Image.open(i) for i in list(out_image_save_tuple_dict[-1].values())]
            
        # _out_hstack = horizontal_image_stack([vertical_image_stack([a_posterior_img, a_raster_img], padding=5, v_overlap=50) for a_raster_img, a_posterior_img in zip(_raster_imgs, _posterior_imgs)], padding=5)
        _out_all_decoders_posteriors_and_rasters_stack_image = horizontal_image_stack([vertical_image_stack([a_posterior_img, a_raster_img], padding=0) for a_raster_img, a_posterior_img in zip(_raster_imgs, _posterior_imgs)], padding=0) # no overlap
        _out_all_decoders_posteriors_and_rasters_stack_image

        # _out_all_decoders_posteriors_and_rasters_stack_image = horizontal_image_stack([vertical_image_stack([a_posterior_img, a_raster_img], padding=0, v_overlap=a_posterior_img.size[-1]) for a_raster_img, a_posterior_img in zip(_raster_imgs, _posterior_imgs)], padding=5) # posterior is inset to the top of the raster (raster image is taller).

        ## Save merged image:
        merged_img_save_path = _one_d_raster_paths[0].parent.resolve().joinpath(f'all_decoders_posteriors_and_rasters_stack_image.png').resolve()
        _out_all_decoders_posteriors_and_rasters_stack_image.save(merged_img_save_path) # Save image to file
        print(f'saved image to: "{merged_img_save_path.as_posix()}"')
        # _out_save_tuples.append((_out_all_decoders_posteriors_and_rasters_stack_image, _sub_img_path))

        return a_specific_epoch_type_specific_folder, (out_image_save_tuple_dict, _out_rasters_save_paths, merged_img_save_path)


    @function_attributes(short_name=None, tags=['TEMP', 'export', 'image', 'files', 'merge', 'combine', 'posterior'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-05-30 14:51', related_items=[])
    @classmethod
    def post_export_build_combined_images(cls, out_custom_formats_dict, custom_merge_layout_dict: Optional[Dict]=None, epoch_name_list = ['laps', 'ripple'], included_epoch_idxs: Optional[List]=None, progress_print:bool=True, debug_print:bool=False,
                                           should_use_raw_rgba_export_image: bool=False, should_add_col_row_labels:bool = False):
        """merges the 4 1D decoders and the multi-color pseudo2D to produce a single combined output image for each epoch

        Responsible for the `_temp_individual_posteriors/2025-08-13/gor01_one_2006-6-09_1-22-43/ripple/combined/multi` images
        
        Usage:
            from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting

            _out_final_merged_image_save_paths, _out_final_merged_images = PosteriorExporting.post_export_build_combined_images(out_custom_formats_dict=out_custom_formats_dict)
        
        """
        from pyphocorehelpers.plotting.media_output_helpers import vertical_image_stack, horizontal_image_stack, image_grid, ImageOperationsAndEffects
        
        ## INPUTS: out_custom_formats_dict

        # merges the separate 1D and the multiColor merged posteriors into a single image

        # active_decoder_names = ['long_LR', 'long_RL', 'short_LR', 'short_RL', 'psuedo2D_ignore']
        active_1D_decoder_names = ['long_LR', 'long_RL', 'short_LR', 'short_RL']
        active_1D_decoder_name_labels = ['long <', 'long >', 'short <', 'short >']
        active_1D_decoder_name_to_label_dict = dict(zip(active_1D_decoder_names, active_1D_decoder_name_labels))

        pseudo_2D_decoder_name: str = 'psuedo2D_ignore'

        # epoch_name_list = ['laps', 'ripple']

        _out_final_merged_images = []
        _out_final_merged_image_save_paths: List[Path] = []

        # normalization_column_labels: List[str] = ['individual norm', 'context-weighted norm']
        normalization_column_labels: List[str] = ['indiv.', 'global']
        ## The preferred search order to look for images. Stops after finding the first one:
        export_format_name_options = ['greyscale_shared_norm', 'viridis_shared_norm', 'greyscale']
        separator_color=f'#1b0014' ## for greyscale
        # export_format_name_options = ['viridis_shared_norm', 'greyscale_shared_norm', 'greyscale']
        # separator_color=f'#fae2e2'

        def _subfn_try_find_existing_format(out_custom_formats_dict, export_format_name_options: List[str] = ['greyscale_shared_norm', 'viridis_shared_norm', 'greyscale']) -> Tuple[Optional[str], int]:
            """ tries to find the existing export name from a list of options 
            """
            active_found_export_format_name: str = None
            a_decoder_name = 'long_LR' ## temp
            try:
                _a_partial_dict = out_custom_formats_dict[f'{a_decoding_epoch_name}.{a_decoder_name}']
            except (KeyError, TypeError):
                return None, 0

            ## find the appropriate `active_found_export_format_name`
            for an_export_format_name in export_format_name_options:
                if (active_found_export_format_name is None):
                    if (an_export_format_name in _a_partial_dict):
                        active_found_export_format_name = an_export_format_name

            num_epochs: int = 0
            if active_found_export_format_name is not None:
                num_epochs = len(_a_partial_dict[active_found_export_format_name])
            
            return active_found_export_format_name, num_epochs


        def _subfn_resolve_layout_format_name(requested_format_name: str, out_custom_formats_dict, a_decoding_epoch_name: str, export_format_name_options: List[str]) -> Optional[str]:
            """ Use requested layout format if present on long_LR; otherwise fall back through export_format_name_options. """
            active_config_key: str = f'{a_decoding_epoch_name}.long_LR'
            try:
                _a_partial_dict = out_custom_formats_dict[active_config_key]
            except (KeyError, TypeError):
                return None
            if requested_format_name in _a_partial_dict:
                return requested_format_name
            for an_export_format_name in export_format_name_options:
                if an_export_format_name in _a_partial_dict:
                    if progress_print and (an_export_format_name != requested_format_name):
                        print(f'\tpost_export_build_combined_images: falling back from requested format "{requested_format_name}" to "{an_export_format_name}" for {a_decoding_epoch_name}', flush=True)
                    return an_export_format_name
            ## END for an_export_format_name in export_format_name_options...
            return None


        if custom_merge_layout_dict is None:
            custom_merge_layout_dict = [['greyscale'],
                ['greyscale_shared_norm'],
                # ['psuedo2D_ignore/raw_rgba'], ## Implicitly always appends the pseudo2D_ignore/raw_rgba image at the bottom row
            ]
            

        if not should_use_raw_rgba_export_image:
            _label_kwargs = ImagePostRenderFunctionSets._get_export_color_scheme_kwargs(is_prepare_for_publication=True)
        
        for a_decoding_epoch_name in epoch_name_list:
            ## e.g. 'laps' or 'ripple'
            try:
                ## find the appropriate `active_found_export_format_name`
                active_found_export_format_name, num_epochs = _subfn_try_find_existing_format(out_custom_formats_dict=out_custom_formats_dict, export_format_name_options=export_format_name_options)
                if active_found_export_format_name is None:
                    print(f'\tpost_export_build_combined_images: no usable 1D export format for a_decoding_epoch_name="{a_decoding_epoch_name}" (searched {export_format_name_options}); skipping.', flush=True)
                    continue

                ## Iterate through each epoch:
                for epoch_IDX in np.arange(num_epochs):
                    if (included_epoch_idxs is None) or ((included_epoch_idxs is not None) and (epoch_IDX in included_epoch_idxs)):
                        if progress_print:
                            print(f'{a_decoding_epoch_name}[{epoch_IDX}]: processing...', flush=True)
                        try:
                            _tmp_curr_merge_layout_raster_imgs = []
                            for row_idx, a_merge_layout_row in enumerate(custom_merge_layout_dict):
                                ## row_idx is actually the column index...
                                
                                ## Doing a single row
                                _tmp_curr_col_raster_imgs = []
                                if (debug_print and progress_print):
                                    print(f'epoch_IDX: {epoch_IDX}', flush=True)
                            
                                if (debug_print and progress_print):
                                    print(f'\trow_idx: {row_idx}', flush=True)
                                for col_idx, a_merge_layout_col in enumerate(a_merge_layout_row):
                                    ## col_idx is actually the decoder index and is redundant
                                    resolved_format_name: Optional[str] = _subfn_resolve_layout_format_name(requested_format_name=a_merge_layout_col, out_custom_formats_dict=out_custom_formats_dict, a_decoding_epoch_name=a_decoding_epoch_name, export_format_name_options=export_format_name_options)
                                    if resolved_format_name is None:
                                        raise KeyError(f'no layout format available for requested "{a_merge_layout_col}" under {a_decoding_epoch_name} (options={export_format_name_options})')
                                    
                                    # vertical stack
                                    if (debug_print and progress_print):
                                        print(f'\t\tcol_idx: {col_idx}', flush=True)
                                    # _tmp_curr_raster_imgs = []
                                    #TODO 2025-09-03 18:58: - [ ] This is excessively nested and iterates incorreclty
                                    for decoder_IDX, a_decoder_name in enumerate(active_1D_decoder_names):
                                        ## get the single decoder image for this format:
                                        # a_config = out_custom_formats_dict[f'{a_decoding_epoch_name}.{a_decoder_name}'][active_found_export_format_name][epoch_IDX] # a HeatmapExportConfig
                                        if (debug_print and progress_print):
                                            print(f'\t\t\tdecoder[{decoder_IDX}]:', end='\t', flush=True)
                                            
                                        active_config_key: str = f'{a_decoding_epoch_name}.{a_decoder_name}'
                                        active_config_full_specifier: str = f'{active_config_key}["{resolved_format_name}"][epoch_IDX: {epoch_IDX}]'
                                        a_config: HeatmapExportConfig = out_custom_formats_dict[active_config_key][resolved_format_name][epoch_IDX] # a HeatmapExportConfig
                                        # Load from path when PIL was not retained (memory-safe export)
                                        an_active_img = a_config.get_posterior_image()
                                        if (debug_print and progress_print):
                                            print(f'{active_config_full_specifier}', end=':\t', flush=True)
                                            print(f' .size (w, h): original {an_active_img.size}', end='\t', flush=True)   

                                        an_active_img = an_active_img.reduce(factor=(1, 4)) ## scale image down by 1/4 in height but leave the original width
                                        # an_active_img = an_active_img.reduce(factor=(4, 1)) ## scale image down by 1/4 in width but leave the original height
                                        curr_img_size = deepcopy(an_active_img.size)
                                        
                                        if (debug_print and progress_print):
                                            print(f'scaled {an_active_img.size}', flush=True)
                                            
                                        ## Add overlay text
                                        # an_active_img = ImageOperationsAndEffects.add_overlayed_text(an_active_img, a_decoder_name, font_size=48, text_color="#FF00EACA",
                                        #                                                                     #  inverse_scale_factor=(2, 1),
                                        #                                                                     stroke_width=1, stroke_fill="#000000",
                                        #                                                                      )
                                        ## Decoder label to the left, and only on the first col
                                        if should_add_col_row_labels and (col_idx == 0) and (row_idx == 0):
                                            ## note, these aren't really the row/col index because they're kinda hardcoded rn.
                                            a_decoder_name_label: str = active_1D_decoder_name_to_label_dict[a_decoder_name] ## a_decoder_name: just the name like 'long_LR'
                                            an_active_img = ImageOperationsAndEffects.add_boxed_adjacent_label(an_active_img, a_decoder_name_label, image_edge='left', font_size=48, text_color="#000000",
                                                                                                                background_color=(255, 255, 255, 0),
                                                                                                                # fixed_label_region_size = [_out_row_stack.width, 62]
                                                                                                                ) ## why is this size unchanged from before adding the label?
                                            curr_img_size = deepcopy(an_active_img.size)
                                            
                                        if (debug_print and progress_print):
                                            print(f'\t\t\t\tpre-append img_size: {an_active_img.size}', flush=True)
                                        _tmp_curr_col_raster_imgs.append(an_active_img)
                                    ## END for decoder_IDX, a_decoder_name in enumerate(active_1D_decoder_names)...
                                ## END for col_idx, a_merge_layout_col in enumerate(a_merge_layout_row)...
                                ## Build merged row image:
                                # separator_color=f'#ff0000'
                                _out_single_col_stack = vertical_image_stack(_tmp_curr_col_raster_imgs, padding=5, separator_color=separator_color)
                                
                                # _out_row_stack = horizontal_image_stack(_tmp_curr_row_raster_imgs, padding=5, separator_color=separator_color)
                                if (debug_print and progress_print):
                                    print(f'\t_out_single_col_stack .size - {_out_single_col_stack.size}', flush=True)
                                    
                                ## Add top normalization labels:
                                # [row_idx]
                                
                                if should_add_col_row_labels and (row_idx < len(normalization_column_labels)):
                                    normalization_label_text: str = normalization_column_labels[row_idx] # 'global'      
                                    _out_single_col_stack = ImageOperationsAndEffects.add_boxed_adjacent_label(_out_single_col_stack, normalization_label_text, image_edge='top', font_size=48, text_color="#000000",
                                                                                                        background_color=(255, 255, 255, 0),
                                                                                                        fixed_label_region_size = [_out_single_col_stack.width, 62]
                                                                                                        )
                                    if (debug_print and progress_print):
                                        print(f'\t\t post normalization label text added: _out_single_col_stack .size - {_out_single_col_stack.size}', flush=True)
                                        
                                _tmp_curr_merge_layout_raster_imgs.append(_out_single_col_stack)

                            ## END for row_idx, a_merge_layout_row in enumerate(custom_merge_layout_dict)...
                        

                            ## Build merged all rows image:
                            # separator_color=f'#66ff00' 
                            _out_vstack = horizontal_image_stack(_tmp_curr_merge_layout_raster_imgs, padding=25, separator_color=separator_color) # , separator_color=separator_color
                            # _out_vstack = vertical_image_stack(_tmp_curr_merge_layout_raster_imgs, padding=35, separator_color=separator_color)
                            if (debug_print and progress_print):
                                print(f'\t_out_vstack - ALL MERGED ROWS .size - {_out_vstack.size} (w, h)', end='\t')
                                                        
                            _out_vstack = _out_vstack.reduce(factor=(2, 1)) ## scale image down by 1/2 in width but leave the original height
                            if (debug_print and progress_print):
                                print(f'scaled .size - {_out_vstack.size}')

                            _tmp_curr_merge_layout_raster_imgs = [_out_vstack, ] # combined image with both columns concatenated is back
                            # if progress_print:
                            #     print(f'_out_vstack.size: {_out_vstack.size}')
                                
                            ## get the multicolor iamge last:
                            if should_use_raw_rgba_export_image:
                                try:
                                    a_config: HeatmapExportConfig = out_custom_formats_dict[f'{a_decoding_epoch_name}.{pseudo_2D_decoder_name}']['raw_rgba'][epoch_IDX] # a HeatmapExportConfig
                                    _raw_rgba_img = a_config.get_posterior_image()
                                    _tmp_curr_merge_layout_raster_imgs.append(_raw_rgba_img)
                                    if (debug_print and progress_print):
                                        print(f'\t\traw_RGBA size: {_raw_rgba_img.size}', flush=True)
                                except KeyError as e:
                                    # KeyError: "Invalid keys: '['laps', 'long_LR']'"
                                    print(f"\tcould not get multicolor image data for out_custom_formats_dict[f'{a_decoding_epoch_name}.{pseudo_2D_decoder_name}']['raw_rgba'][{epoch_IDX}], key error: {e}\n\tskipping.")    
                                    pass
                                except Exception as e:
                                    raise

                            else:
                                ## GET Text
                                # post_render_image_functions_dict_list: List[Dict[str, Callable]] = _build_image_export_functions_dict(a_decoder_decoded_epochs_result=a_decoder_decoded_epochs_result)
                                epoch_id_text: str = f"{a_decoding_epoch_name}[{epoch_IDX}] r{row_idx}" # normalization_column_labels[row_idx] # 'global'      
                                _label_kwargs = ImagePostRenderFunctionSets._get_export_color_scheme_kwargs(is_prepare_for_publication=True)
                                
                                ## INPUTS: a_config
                                active_epoch_info: Dict = a_config.posterior_epoch_info
                                assert active_epoch_info is not None
                                active_epoch_info_dict = active_epoch_info['epoch_info_dict']
                                assert active_epoch_info_dict is not None
                                # Lightweight metadata only (no retained SingleEpochDecodedResult — avoids OOM on high-PBE sessions)
                                
                                # Prepare a multi-line, sideways label _______________________________________________________________________________________________________________________________________________________________________________________________________________________________________________ #
                                complete_epoch_identifier_str = ''
                                is_post_delta: bool = (active_epoch_info_dict['pre_post_delta_category'] != 'pre-delta')
                                track_prefix: str = 'S' if is_post_delta else 'L'
                                active_epoch_id: int = active_epoch_info_dict.get('label', None)
                                if active_epoch_id is not None:
                                    active_epoch_id = int(active_epoch_id)
                                    # complete_epoch_identifier_str = f"{complete_epoch_identifier_str}lbl[{active_epoch_id:03d}]" # 2025-06-03 - 'p_x_given_n[067]'
                                    complete_epoch_identifier_str = f"{complete_epoch_identifier_str}{track_prefix}{active_epoch_id:03d}"
                                else:
                                    print(f'falling back to plain epoch IDXs because label was not found!', flush=True)
                                    active_epoch_data_IDX: int = active_epoch_info.get('epoch_data_index', epoch_IDX)
                                    if active_epoch_data_IDX is not None:
                                        complete_epoch_identifier_str = f'{complete_epoch_identifier_str}IDX{int(active_epoch_data_IDX):03d}'

                                ## OUTPUTS: complete_epoch_identifier_str

                                ## get pre/post delta label:
                                # earliest_t = active_captured_single_epoch_result.time_bin_edges[0] # as in `_build_mergedColorDecoders_image_export_functions_dict`
                                earliest_t = active_epoch_info_dict['delta_aligned_start_t']
                                # earliest_t_ms = earliest_t * 1e-3
                                earliest_t_str: str = "{:08.4f}".format(earliest_t)

                                # earliest_t_str: str = f"{earliest_t:.4f}"

                                curr_x_axis_label_str: str = f''
                                if not is_post_delta:
                                    #  curr_x_axis_label_str = f'PRE'
                                        side = 'left'
                                        epoch_rect_color = '#4169E1'

                                else:
                                    # curr_x_axis_label_str = f'POST'
                                    side = 'right'
                                    epoch_rect_color = '#DC143C'

                                if len(complete_epoch_identifier_str) > 0:
                                    curr_x_axis_label_str = f"{complete_epoch_identifier_str}: {earliest_t_str}" ## add separator if needed for time
                                else:
                                    curr_x_axis_label_str = f"{earliest_t_str}" # // 2025-06-03 09:10 working




                                ## INPUTS: _label_kwargs
                                # _out_vstack = ImageOperationsAndEffects.add_boxed_adjacent_label(_out_vstack, epoch_id_text, image_edge='bottom', font_size=24, text_color="#000000",
                                #                                         background_color=(255, 255, 255, 0),
                                #                                         fixed_label_region_size = [_out_vstack.width, _label_kwargs['fixed_label_region_height']]
                                #                                         )

                                if (debug_print and progress_print):
                                    print(f'\t\t\tactive_epoch_info_dict: {active_epoch_info_dict}')
                                    print(f'\t\t\tcurr_x_axis_label_str: "{curr_x_axis_label_str}"')

                                # ==================================================================================================================================================================================================================================================================================== #
                                # Call the post-render functions, which do things like: Add bottom time label, adding colored border, etc                                                                                                                                                                                                                                                                #
                                # ==================================================================================================================================================================================================================================================================================== #    
                                # if curr_post_render_image_functions_dict is not None:
                                #     for a_render_fn_name, a_render_fn in curr_post_render_image_functions_dict.items():
                                #         if (debug_print and progress_print):
                                #             print(f'\t\t\tperforming: {a_render_fn_name}')
                                #         _out_vstack = a_render_fn(_out_vstack)

                                # _label_kwargs = ImagePostRenderFunctionSets._get_export_color_scheme_kwargs(is_prepare_for_publication=True)
                                _out_vstack = ImageOperationsAndEffects.add_bottom_label(_out_vstack, label_text=curr_x_axis_label_str, **(_label_kwargs | dict(text_color=epoch_rect_color)))
                                # _out_vstack = ImageOperationsAndEffects.add_bottom_label(_out_vstack, label_text=epoch_id_text, **_label_kwargs)
                                # create_label_function = ImageOperationsAndEffects.create_fn_builder(ImageOperationsAndEffects.add_bottom_label, **_label_kwargs) #  text_color=(255, 255, 255), background_color=(66, 66, 66), font_size=font_size, fixed_label_region_height=fixed_label_region_height
                                # create_half_width_rectangle_function = ImageOperationsAndEffects.create_fn_builder(ImageOperationsAndEffects.add_half_width_rectangle, height_fraction = 0.1)
                                
                                _tmp_curr_merge_layout_raster_imgs = [_out_vstack, ]
                                

                            # a_config.posterior_saved_image ## the actual image object
                            a_posterior_saved_path: Path = a_config.posterior_saved_path ## the saved image file
                            merged_dir = a_posterior_saved_path.parent.parent.parent.joinpath('combined', 'multi')
                            merged_dir.mkdir(exist_ok=True, parents=True)
                            a_merged_posterior_export_path: Path = merged_dir.joinpath(a_posterior_saved_path.name) # '_temp_individual_posteriors/2025-05-30/gor01_one_2006-6-12_15-55-31/ripple/combined/multi/p_x_given_n[2].png'
                            
                            ## Build merged all rows image:
                            # separator_color=f'#006eff' 
                            # if len(_tmp_curr_merge_layout_raster_imgs) > 1:
                            _out_vstack = vertical_image_stack(_tmp_curr_merge_layout_raster_imgs, padding=10, separator_color=separator_color)
                            # else:
                            #     _out_vstack = _tmp_curr_merge_layout_raster_imgs[0] ## just get the only real image
                            if (debug_print and progress_print):
                                print(f'final _out_vstack.size: {_out_vstack.size}')
                            # Paths-only for batch memory safety (do not retain every multi composite PIL)

                            ## save it
                            ## a_merged_posterior_export_path, _out_vstack
                            _out_vstack.save(a_merged_posterior_export_path) # Save image to file
                            _out_final_merged_image_save_paths.append(a_merged_posterior_export_path)
                            if progress_print:
                                print(f'\tsaved combined/multi: "{a_merged_posterior_export_path}"', flush=True)
                            # Do not retain every multi composite in RAM (paths are enough for batch); close opened images
                            try:
                                _out_vstack.close()
                            except Exception:
                                pass
                            for _tmp_im in _tmp_curr_merge_layout_raster_imgs:
                                try:
                                    if (_tmp_im is not None) and hasattr(_tmp_im, 'close'):
                                        _tmp_im.close()
                                except Exception:
                                    pass
                            ## END for _tmp_im in _tmp_curr_merge_layout_raster_imgs...

                        ## END for col_idx, a_merge_layout_col in enumerate(a_merge_layout_row)...
                        
                        except (KeyError, AssertionError, TypeError, IndexError, ValueError) as e:
                            print(f'\tpost_export_build_combined_images: {a_decoding_epoch_name}[{epoch_IDX}] failed with {type(e).__name__}: {e}\n\tskipping epoch.', flush=True)
                            continue

                ## END for epoch_IDX in np.arange(num_epochs)...
            except KeyError as e:
                # KeyError: "Invalid keys: '['laps', 'long_LR']'"
                print(f'\tpost_export_build_combined_images: could not get export data for a_decoding_epoch_name: "{a_decoding_epoch_name}", key error: {e}\n\tskipping.', flush=True)
                continue
            
            except Exception as e:
                print(f'\tpost_export_build_combined_images: unexpected error for a_decoding_epoch_name: "{a_decoding_epoch_name}": {e}\n\tskipping.', flush=True)
                continue
            
        ## END for a_decoding_epoch_name in epoch_name_list

        return _out_final_merged_image_save_paths, _out_final_merged_images






@metadata_attributes(short_name=None, tags=['export', 'posterior'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-16 22:28', related_items=[])
@define(slots=False)
class LoadedPosteriorContainer:
    """ Loads Posteriors exported as .h5 files

    Usage:    
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import H5FileAggregator
        from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorExporting
        from neuropy.utils.result_context import DisplaySpecifyingIdentifyingContext
        from pyphoplacecellanalysis.Pho2D.data_exporting import LoadedPosteriorContainer
        from neuropy.utils.indexing_helpers import flatten, flatten_dict
        from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionIdentityDataframeAccessor
                        
        ## INPUTS: parsed_h5_files_df
        decoded_posteriors_parsed_h5_files_df = parsed_h5_files_df[parsed_h5_files_df['file_type'] == 'decoded_posteriors']

        print(decoded_posteriors_parsed_h5_files_df['custom_replay_name'].unique())
        # matching_custom_replay_name_str: str = "withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2]"
        # matching_custom_replay_name_str: str = "withNormalComputedReplays-frateThresh_5.0-qclu_[1, 2, 4, 6, 7, 9]"
        matching_custom_replay_name_str: str = 'withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0'
        decoded_posteriors_parsed_h5_files_df = decoded_posteriors_parsed_h5_files_df[decoded_posteriors_parsed_h5_files_df['custom_replay_name'] == matching_custom_replay_name_str]
        decoded_posteriors_parsed_h5_files_df
        decoded_posteriors_h5_files = [Path(v.as_posix()).resolve() for v in decoded_posteriors_parsed_h5_files_df['path'].to_list()]
        # decoded_posteriors_h5_files
        ## OUTPUTS: decoded_posteriors_h5_files

        all_sessions_exported_posteriors_dict, all_sessions_exported_posteriors_data_only_dict = LoadedPosteriorContainer.load_batch_hdf5_exports(exported_posterior_data_h5_files=decoded_posteriors_h5_files)
        ## OUTPUTS: all_sessions_exported_posteriors_dict, all_sessions_exported_posteriors_data_only_dict
        
        ## Using the outputs:        
        a_posterior_container: LoadedPosteriorContainer = all_sessions_exported_posteriors_dict['/kdiba/gor01/two/2006-6-12_16-53-46']
        # list(a_posterior_container.ripple_data_field_dict.keys()) # list(a_posterior_container.ripple_data_field_dict.keys()): ['p_x_given_n', 'p_x_given_n_grey', 'most_likely_positions', 'most_likely_position_indicies', 'time_bin_edges', 't_bin_centers']

        most_likely_positions_dict: Dict[types.DecoderName, List[NDArray]] = a_posterior_container.ripple_data_field_dict['most_likely_positions']
        t_bin_centers: List[NDArray] = list(a_posterior_container.ripple_data_field_dict['t_bin_centers'].values())[0] ## they're all the same for each decoder, so just get the first decoder's values

        a_decoder_name: str = 'long_LR'
        t_bin_centers_flat = np.concatenate(t_bin_centers)
        n_time_bins: int = len(t_bin_centers_flat)
        most_likely_positions_flat = np.concatenate(most_likely_positions_dict[a_decoder_name])
        assert np.shape(t_bin_centers_flat) == np.shape(most_likely_positions_flat)
        print(f'n_time_bins: {n_time_bins}') ## 639? Not so many


    """
    file_path: Optional[Path] = field(default=None)
    session_key_parts: List = field(default=Factory(list))
    custom_replay_parts: List = field(default=Factory(list))
    time_bin_size: Optional[float] = field(default=None)

    ripple_data_field_dict: Dict = field(default=Factory(dict))

    _decoder_names = ['long_LR', 'long_RL', 'short_LR', 'short_RL']
    _TBIN_FILENAME_REGEX = re.compile(r'[_-]tbin-([0-9]*\.?[0-9]+)', re.IGNORECASE)


    @property
    def all_parts_tuple(self) -> Tuple:
        """The ripple_img_dict property."""
        return tuple([*self.session_key_parts, *self.custom_replay_parts])

    @property
    def full_complete_context_key(self) -> str:
        """The 'kdiba/gor01/one/2006-6-08_14-26-15/withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 9]-frateThresh_5.0' property."""
        return '/' + ('/'.join(list(self.all_parts_tuple))).lstrip('/') ## ensure starting forward-slash

    @property
    def full_complete_context_key_with_tbin(self) -> str:
        """Session/replay key plus `/tbin-{time_bin_size}` when known."""
        if self.time_bin_size is None:
            return self.full_complete_context_key
        return f'{self.full_complete_context_key}/tbin-{self.time_bin_size}'

    @property
    def ripple_img_dict(self):
        """The ripple_img_dict property."""
        return self.ripple_data_field_dict['p_x_given_n_grey']


    @classmethod
    def parse_time_bin_size_from_path(cls, load_path: Optional[Union[Path, str]]) -> Optional[float]:
        """Parse `_tbin-0.025` from a decoded-posteriors HDF5 filename."""
        if load_path is None:
            return None
        match = cls._TBIN_FILENAME_REGEX.search(Path(load_path).name)
        if match is None:
            return None
        return float(match.group(1))


    @classmethod
    def init_from_load_path(cls, load_path: Path):
        """ loads """
        Assert.path_exists(load_path)

        ## used for reconstituting dataset:
        dataset_type_fields = ['p_x_given_n', 'p_x_given_n_grey', 'most_likely_positions', 'most_likely_position_indicies', 'time_bin_edges', 't_bin_centers']
        decoder_names = ['long_LR', 'long_RL', 'short_LR', 'short_RL']

        _out_dict, (session_key_parts, custom_replay_parts) = PosteriorExporting.load_decoded_posteriors_from_HDF5(load_path=load_path, debug_print=True)
        _out_ripple_only_dict = {k:v['ripple'] for k, v in _out_dict.items()} ## cut down to only the laps

        ## build the final ripple data outputs:
        ripple_data_field_dict = {}
        # active_var_key: str = 'p_x_given_n' # dataset_type_fields	

        for active_var_key in dataset_type_fields:
            ripple_data_field_dict[active_var_key] = {
                a_decoder_name: [v for v in _out_ripple_only_dict[a_decoder_name][active_var_key]] for a_decoder_name in decoder_names
            }

        _obj = cls(file_path=load_path,
                   ripple_data_field_dict=ripple_data_field_dict, session_key_parts=session_key_parts, custom_replay_parts=custom_replay_parts,
                   time_bin_size=cls.parse_time_bin_size_from_path(load_path))
        # ripple_img_dict = ripple_data_field_dict['p_x_given_n_grey']

        return _obj

    @function_attributes(short_name=None, tags=['MAIN', 'load', 'batch'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-12-17 03:06', related_items=['PosteriorExporting.perform_save_all_decoded_posteriors_to_HDF5'])
    @classmethod
    def load_batch_hdf5_exports(cls, exported_posterior_data_h5_files: List[Path]) -> Dict[str, "LoadedPosteriorContainer"]:
        """ 
        
        all_sessions_exported_posteriors_dict, all_sessions_exported_posteriors_data_only_dict = LoadedPosteriorContainer.load_batch_hdf5_exports(exported_posterior_data_h5_files=exported_posterior_data_h5_files)
        
        """
        exported_posterior_data_h5_files = [Path(v).resolve() for v in exported_posterior_data_h5_files] ## should parse who name and stuff... but we don't.
        all_sessions_exported_posteriors_list: List["LoadedPosteriorContainer"] = []
        for hdf_load_path in exported_posterior_data_h5_files:
            try:
                all_sessions_exported_posteriors_list.append(cls.init_from_load_path(load_path=hdf_load_path)) ## need to export those globally unique identifiers for each aclu within a session
            except Exception as e:
                print(f'WARN: failed to load decoded posteriors HDF5 file "{hdf_load_path.as_posix()}": {e}')
        ## END for hdf_load_path in exported_posterior_data_h5_files...
        all_sessions_exported_posteriors_dict = {}
        all_sessions_exported_posteriors_data_only_dict = {}
        for v in all_sessions_exported_posteriors_list:
            key: str = v.full_complete_context_key_with_tbin
            all_sessions_exported_posteriors_dict[key] = v
            all_sessions_exported_posteriors_data_only_dict[key] = deepcopy(v.ripple_data_field_dict)
        ## END for v in all_sessions_exported_posteriors_list....

        return all_sessions_exported_posteriors_dict, all_sessions_exported_posteriors_data_only_dict
    

        # for i, (a_path, a_first_spike_time_tuple) in enumerate(zip(first_spike_activity_data_h5_files, all_sessions_first_spike_activity_tuples)):
        #     all_cells_first_spike_time_df_loaded, global_spikes_df_loaded, global_spikes_dict_loaded, first_spikes_dict_loaded, extra_dfs_dict_loaded = a_first_spike_time_tuple ## unpack


from neuropy.utils.indexing_helpers import find_nearest_time


@metadata_attributes(short_name=None, tags=['export', 'posterior', 'datasource', 'plotting'], input_requires=[], output_provides=[], uses=[], used_by=['DataFrameFilter'], creation_date='2024-12-16 22:28', related_items=[])
@define(slots=False, eq=False, repr=False)
class PosteriorPlottingDatasource:
    """Datasource that looks up HDF5-loaded epoch posteriors for DataFrameFilter hover preview.

    Keys are session/replay paths like `/kdiba/gor01/one/2006-6-09_1-22-43/withNormalComputedReplays-...`.
    Each key maps to a list of tbin entries: `{time_bin_size, epoch_starts, p_x_given_n_grey, ...}`.

    from pyphoplacecellanalysis.Pho2D.data_exporting import PosteriorPlottingDatasource

    all_sessions_exported_posteriors_dict, _ = LoadedPosteriorContainer.load_batch_hdf5_exports(decoded_posteriors_h5_files)
    posterior_datasource = PosteriorPlottingDatasource.from_loaded_containers(all_sessions_exported_posteriors_dict)

    """
    DECODER_NAMES = ['long_LR', 'long_RL', 'short_LR', 'short_RL']
    _TBIN_KEY_REGEX = re.compile(r'/tbin-([0-9]*\.?[0-9]+)$', re.IGNORECASE)

    data_field_dict: Dict = field(default=Factory(dict))
    plot_heatmap_fn: Callable = field(default=None)


    @classmethod
    def from_loaded_containers(cls, loaded, plot_heatmap_fn: Callable = None) -> "PosteriorPlottingDatasource":
        """Wrap LoadedPosteriorContainer dicts/lists (or already-built datasources) into a hover lookup table."""
        if loaded is None:
            return cls(plot_heatmap_fn=plot_heatmap_fn)
        if isinstance(loaded, cls):
            if plot_heatmap_fn is not None and loaded.plot_heatmap_fn is None:
                loaded.plot_heatmap_fn = plot_heatmap_fn
            return loaded
        obj = cls(plot_heatmap_fn=plot_heatmap_fn)
        if isinstance(loaded, LoadedPosteriorContainer):
            obj._ingest_container(loaded)
            return obj
        if isinstance(loaded, dict):
            seen_ids = set()
            for k, v in loaded.items():
                if isinstance(v, LoadedPosteriorContainer):
                    ident = id(v)
                    if ident in seen_ids:
                        continue
                    seen_ids.add(ident)
                    obj._ingest_container(v, fallback_key=str(k))
                elif isinstance(v, dict):
                    obj._ingest_raw_or_field_dict(v, context_key=str(k))
            ## END for k, v in loaded.items()....

            return obj
        if isinstance(loaded, (list, tuple)):
            for v in loaded:
                if isinstance(v, LoadedPosteriorContainer):
                    obj._ingest_container(v)
                elif isinstance(v, dict):
                    obj._ingest_raw_or_field_dict(v)
            ## END for v in loaded....

            return obj
        raise TypeError(f'from_loaded_containers expected LoadedPosteriorContainer, dict, list, or PosteriorPlottingDatasource, got {type(loaded)}')


    @classmethod
    def _session_identity_leaf(cls, session_name: str) -> str:
        """`kdiba_gor01_one_2006-6-09_1-22-43` or `/kdiba/gor01/one/2006-6-09_1-22-43` → `2006-6-09_1-22-43`."""
        s = str(session_name).strip().strip('/')
        if not s:
            return s
        if '/' in s:
            s = s.split('/')[-1]
        parts = s.split('_')
        if (len(parts) >= 2) and parts[-2][:1].isdigit():
            return '_'.join(parts[-2:])
        return s


    @classmethod
    def build_session_path(cls, session_name: str, format_name: Optional[str] = None, animal: Optional[str] = None, exper_name: Optional[str] = None) -> str:
        """Build `/format/animal/exper/session` when those columns exist; otherwise keep session_name as-is."""
        session_name = str(session_name).strip()
        leaf: str = cls._session_identity_leaf(session_name)
        if format_name and animal and exper_name:
            return '/' + '/'.join([str(format_name).strip('/'), str(animal).strip('/'), str(exper_name).strip('/'), leaf.strip('/')])
        if session_name.count('/') >= 3:
            return '/' + session_name.lstrip('/')
        # `kdiba_gor01_one_2006-6-09_1-22-43` -> `/kdiba/gor01/one/2006-6-09_1-22-43`
        parts = session_name.split('_')
        if (len(parts) >= 4) and (not parts[0][:1].isdigit()):
            return '/' + '/'.join(parts[:3] + ['_'.join(parts[3:])])
        return '/' + (leaf or session_name).lstrip('/')


    @classmethod
    def _normalize_context_key(cls, key: str) -> str:
        key = '/' + str(key).replace('\\', '/').lstrip('/')
        while '//' in key:
            key = key.replace('//', '/')
        return key


    @classmethod
    def _split_context_key(cls, context_key: str) -> Tuple[str, Optional[float]]:
        """Split `/session/replay/tbin-0.025` into (`/session/replay`, 0.025)."""
        key = cls._normalize_context_key(context_key)
        match = cls._TBIN_KEY_REGEX.search(key)
        if match is None:
            return key, None
        return key[:match.start()], float(match.group(1))


    @classmethod
    def _epoch_start_from_edges_or_centers(cls, time_bin_edges, t_bin_centers) -> float:
        if time_bin_edges is not None:
            edges = np.asarray(time_bin_edges).ravel()
            if edges.size > 0:
                return float(edges[0])
        if t_bin_centers is not None:
            centers = np.asarray(t_bin_centers).ravel()
            if centers.size > 0:
                return float(centers[0])
        return np.nan


    @classmethod
    def _as_ripple_data_field_dict(cls, maybe_dict: Dict, epochs_name: Optional[str] = None) -> Optional[Dict]:
        """Normalize either a ripple_data_field_dict or a raw HDF5 `_out_dict` (decoder -> epochs_name -> fields)."""
        if (not isinstance(maybe_dict, dict)) or (len(maybe_dict) == 0):
            return None
        if 'p_x_given_n_grey' in maybe_dict or 'p_x_given_n' in maybe_dict:
            return maybe_dict
        decoder_names = [dn for dn in cls.DECODER_NAMES if dn in maybe_dict and isinstance(maybe_dict[dn], dict)]
        if len(decoder_names) == 0:
            decoder_names = [k for k, v in maybe_dict.items() if isinstance(v, dict) and any(ek in v for ek in ('ripple', 'laps'))]
        if len(decoder_names) == 0:
            return None
        sample = maybe_dict[decoder_names[0]]
        if epochs_name is None:
            epochs_name = 'ripple' if 'ripple' in sample else ('laps' if 'laps' in sample else None)
        if epochs_name is None or (not isinstance(sample.get(epochs_name), dict)):
            return None
        field_names = list(sample[epochs_name].keys())
        if ('p_x_given_n_grey' not in field_names) and ('p_x_given_n' not in field_names):
            return None
        out: Dict = {}
        for field in field_names:
            out[field] = {}
            for decoder_name in decoder_names:
                epoch_dict = maybe_dict.get(decoder_name, {}).get(epochs_name, {})
                if field in epoch_dict:
                    out[field][decoder_name] = list(epoch_dict[field])
            ## END for decoder_name in decoder_names....
        ## END for field in field_names....

        return out


    @classmethod
    def _n_epochs_from_variable_dict(cls, variable_dict: Dict) -> int:
        for decoder_name in cls.DECODER_NAMES:
            values = variable_dict.get(decoder_name)
            if values is not None:
                return len(values)
        ## END for decoder_name in cls.DECODER_NAMES....

        if len(variable_dict) > 0:
            return len(next(iter(variable_dict.values())))
        return 0


    def _ingest_raw_or_field_dict(self, maybe_dict: Dict, context_key: Optional[str] = None, time_bin_size: Optional[float] = None, file_path=None):
        """Ingest a field-dict or a raw HDF5 `_out_dict` (decoder → ripple/laps → fields)."""
        if (not isinstance(maybe_dict, dict)) or (len(maybe_dict) == 0):
            return
        if ('p_x_given_n_grey' in maybe_dict) or ('p_x_given_n' in maybe_dict):
            self._ingest_data_field_dict(maybe_dict, context_key=context_key, time_bin_size=time_bin_size, file_path=file_path, epochs_name='ripple')
            return
        ingested_any: bool = False
        for epochs_name in ('ripple', 'laps'):
            converted = self._as_ripple_data_field_dict(maybe_dict, epochs_name=epochs_name)
            if converted is None:
                continue
            self._ingest_data_field_dict(converted, context_key=context_key, time_bin_size=time_bin_size, file_path=file_path, epochs_name=epochs_name)
            ingested_any = True
        ## END for epochs_name in ('ripple', 'laps')....

        if not ingested_any:
            converted = self._as_ripple_data_field_dict(maybe_dict)
            if converted is not None:
                self._ingest_data_field_dict(converted, context_key=context_key, time_bin_size=time_bin_size, file_path=file_path)


    def _ingest_data_field_dict(self, data_field_dict: Dict, context_key: Optional[str] = None, time_bin_size: Optional[float] = None, file_path=None, epochs_name: Optional[str] = None):
        """Ingest a ripple_data_field_dict (`p_x_given_n_grey`, `time_bin_edges`, ...)."""
        if not isinstance(data_field_dict, dict):
            return
        if 'p_x_given_n_grey' not in data_field_dict:
            if 'p_x_given_n' in data_field_dict:
                data_field_dict = dict(data_field_dict)
                data_field_dict['p_x_given_n_grey'] = data_field_dict['p_x_given_n']
            else:
                return
        session_replay_key: str = '/'
        parsed_tbin: Optional[float] = time_bin_size
        if context_key is not None:
            session_replay_key, key_tbin = self._split_context_key(context_key)
            if parsed_tbin is None:
                parsed_tbin = key_tbin
        grey = data_field_dict.get('p_x_given_n_grey', {})
        edges = data_field_dict.get('time_bin_edges', {})
        centers = data_field_dict.get('t_bin_centers', {})
        n_epochs: int = self._n_epochs_from_variable_dict(grey)
        epoch_starts = np.full((n_epochs,), np.nan, dtype=float)
        epoch_stops = np.full((n_epochs,), np.nan, dtype=float)
        ref_decoder = next((d for d in self.DECODER_NAMES if d in edges and len(edges[d]) > 0), None)
        ref_center_decoder = next((d for d in self.DECODER_NAMES if d in centers and len(centers[d]) > 0), None)
        ref_edges = edges.get(ref_decoder) if ref_decoder is not None else None
        ref_centers = centers.get(ref_center_decoder) if ref_center_decoder is not None else None
        for i in range(n_epochs):
            e = ref_edges[i] if (ref_edges is not None and i < len(ref_edges)) else None
            c = ref_centers[i] if (ref_centers is not None and i < len(ref_centers)) else None
            epoch_starts[i] = self._epoch_start_from_edges_or_centers(e, c)
            if e is not None:
                e_arr = np.asarray(e).ravel()
                if e_arr.size > 0:
                    try:
                        epoch_stops[i] = float(e_arr[-1])
                    except Exception:
                        pass
            if (not np.isfinite(epoch_stops[i])) and (c is not None):
                c_arr = np.asarray(c).ravel()
                if c_arr.size > 0:
                    try:
                        epoch_stops[i] = float(c_arr[-1])
                    except Exception:
                        pass
        ## END for i in range(n_epochs)....

        if epochs_name is None:
            key_leaf = str(session_replay_key).strip('/').split('/')[-1]
            if key_leaf in ('ripple', 'laps'):
                epochs_name = key_leaf
            else:
                epochs_name = 'ripple'
        entry = {
            'time_bin_size': parsed_tbin,
            'epochs_name': epochs_name,
            'epoch_starts': epoch_starts,
            'epoch_stops': epoch_stops,
            'p_x_given_n_grey': grey,
            'p_x_given_n': data_field_dict.get('p_x_given_n', {}),
            'time_bin_edges': edges,
            't_bin_centers': centers,
            'file_path': file_path,
        }
        self.data_field_dict.setdefault(session_replay_key, []).append(entry)


    def _ingest_container(self, container: LoadedPosteriorContainer, fallback_key: Optional[str] = None):
        context_key: str = container.full_complete_context_key
        if (not context_key) or (context_key == '/'):
            context_key = fallback_key or '/'
        tbin = container.time_bin_size
        if tbin is None:
            tbin = LoadedPosteriorContainer.parse_time_bin_size_from_path(container.file_path)
        if tbin is None and fallback_key is not None:
            _, tbin = self._split_context_key(fallback_key)
        self._ingest_data_field_dict(container.ripple_data_field_dict, context_key=context_key, time_bin_size=tbin, file_path=container.file_path)


    def _fuzzy_find_entries(self, session_path: str, custom_replay_name: str) -> List[Dict]:
        session_token: str = str(session_path).strip('/')
        replay_token: str = str(custom_replay_name).strip('/') if custom_replay_name else ''
        session_leaf: str = self._session_identity_leaf(session_path)
        exact_replay: List[Dict] = []
        session_only: List[Dict] = []
        for key, entries in self.data_field_dict.items():
            key_norm = str(key).strip('/')
            session_in_key: bool = bool(session_token) and (session_token in key_norm)
            leaf_in_key: bool = bool(session_leaf) and (session_leaf in key_norm)
            if (not session_in_key) and (not leaf_in_key):
                continue
            if replay_token and (key_norm.endswith('/' + replay_token) or key_norm.endswith(replay_token) or (f'/{replay_token}/' in ('/' + key_norm + '/'))):
                exact_replay.extend(entries)
                continue
            session_only.extend(entries)
        ## END for key, entries in self.data_field_dict.items()....

        return exact_replay if exact_replay else session_only


    def _select_tbin_entry(self, entries: List[Dict], time_bin_size: Optional[float]) -> Optional[Dict]:
        """Pick the entry for `time_bin_size`. Never silently substitute a *different known* tbin.

        Ripple epoch starts are shared across tbins, so falling back to another tbin would still
        nearest-match `start_t` and return the wrong-resolution posterior.
        """
        if not entries:
            return None
        known = [e for e in entries if e.get('time_bin_size') is not None]
        unknown = [e for e in entries if e.get('time_bin_size') is None]
        if time_bin_size is None:
            if len(entries) == 1:
                return entries[0]
            # Prefer a single known tbin if unambiguous; otherwise require an explicit request.
            if len(known) == 1 and len(unknown) == 0:
                return known[0]
            if len(unknown) == 1 and len(known) == 0:
                return unknown[0]
            return None
        target = float(time_bin_size)
        for entry in known:
            if np.isclose(float(entry['time_bin_size']), target, atol=1e-6, rtol=1e-4):
                return entry
        ## END for entry in known....

        # Raw notebook loads often omit tbin on the entry; allow unknown only when no conflicting known tbins exist.
        if (len(unknown) > 0) and (len(known) == 0):
            return unknown[0]
        return None


    def get_posterior_data(self, session_name: str, custom_replay_name: str, a_variable_name: str = 'p_x_given_n_grey', a_decoder_name: str = 'long_LR', last_selected_idx: Optional[int] = 0,
                           start_t: Optional[float] = None, time_bin_size: Optional[float] = None, format_name: Optional[str] = None, animal: Optional[str] = None, exper_name: Optional[str] = None,
                           return_all_decoders: bool = False, epochs_name: Optional[str] = None, return_match_info: bool = False, max_allowed_time_deviation: float = 0.01, debug_print: bool = False):
        """Look up greyscale posterior image(s) for an epoch.

        Prefer `start_t` (+ session/replay/tbin) over scatter `last_selected_idx`.
        Missing session/tbin/images returns None. A nearest start with
        ``abs(matched_time_difference) > max_allowed_time_deviation`` asserts.

        If `return_match_info=True`, returns `(images_or_none, match_info_dict)` where match_info includes
        `epoch_idx`, `matched_start`, `matched_time_difference`, `entry_time_bin_size`, and `n_entries_considered`.
        """
        def _ret(images, match_info):
            return (images, match_info) if return_match_info else images


        match_info: Dict[str, Any] = {'epoch_idx': None, 'matched_start': None, 'matched_time_difference': None, 'entry_time_bin_size': None, 'n_entries_considered': 0, 'session_path': None}
        if session_name is None:
            return _ret(None, match_info)
        session_path: str = self.build_session_path(session_name, format_name=format_name, animal=animal, exper_name=exper_name)
        match_info['session_path'] = session_path
        replay_part: str = str(custom_replay_name).strip('/') if custom_replay_name else ''
        full_key: str = self._normalize_context_key(f'{session_path}/{replay_part}' if replay_part else session_path)
        entries = self.data_field_dict.get(full_key)
        if not entries:
            entries = self.data_field_dict.get(self._normalize_context_key(session_path))
        if not entries:
            entries = self._fuzzy_find_entries(session_path, custom_replay_name)
        if not entries:
            if debug_print:
                print(f'get_posterior_data: no entries for session_path={session_path!r} replay={replay_part!r}')
            return _ret(None, match_info)
        if epochs_name:
            named = [e for e in entries if str(e.get('epochs_name') or 'ripple') == str(epochs_name)]
            if not named:
                if debug_print:
                    print(f'get_posterior_data: no entries with epochs_name={epochs_name!r}; available={[e.get("epochs_name") for e in entries]}')
                return _ret(None, match_info)
            entries = named
        match_info['n_entries_considered'] = len(entries)
        entry = self._select_tbin_entry(entries, time_bin_size)
        if entry is None:
            if debug_print:
                print(f'get_posterior_data: no tbin match for time_bin_size={time_bin_size!r}; available={[e.get("time_bin_size") for e in entries]}')
            return _ret(None, match_info)
        match_info['entry_time_bin_size'] = entry.get('time_bin_size')
        epoch_idx: Optional[int] = None
        if start_t is not None:
            # Prefer nearest epoch *start* (same as RankOrderRastersDebugger). The old
            # `_match_epoch_index` containment walk with ~0.5s tolerance returned the first
            # overlapping padded interval and was confirmed wrong.
            epoch_starts = np.asarray(entry.get('epoch_starts', np.array([])), dtype=float)
            if (epoch_starts.size == 0) or (not np.any(np.isfinite(epoch_starts))):
                return _ret(None, match_info)
            # Always take the nearest start (no silent None from find_nearest_time); assert if too far.
            # NDArray path uses searchsorted and assumes ascending order (unlike the DataFrame path, which sorts).
            _arr, epoch_idx, closest_time, matched_time_difference = find_nearest_time(epoch_starts, target_time=float(start_t), max_allowed_deviation=None)
            match_info['matched_start'] = closest_time
            match_info['matched_time_difference'] = matched_time_difference
            match_info['epoch_idx'] = epoch_idx
            if epoch_idx is None:
                if debug_print:
                    print(f'get_posterior_data: find_nearest_time returned no index for start_t={start_t}')
                return _ret(None, match_info)
            assert abs(float(matched_time_difference)) <= float(max_allowed_time_deviation), (
                f'get_posterior_data: matched_time_difference={matched_time_difference} exceeds max_allowed_time_deviation={max_allowed_time_deviation} '
                f'(start_t={start_t}, matched_start={closest_time}, epoch_idx={epoch_idx}, session_path={session_path!r}, time_bin_size={entry.get("time_bin_size")!r})'
            )
        elif last_selected_idx is not None:
            epoch_idx = int(last_selected_idx)
            match_info['epoch_idx'] = epoch_idx
        if epoch_idx is None:
            return _ret(None, match_info)
        variable_dict = entry.get(a_variable_name) or entry.get('p_x_given_n_grey') or entry.get('p_x_given_n') or {}
        if return_all_decoders:
            out = {}
            for decoder_name in self.DECODER_NAMES:
                imgs = variable_dict.get(decoder_name, [])
                if epoch_idx < len(imgs):
                    out[decoder_name] = imgs[epoch_idx]
            ## END for decoder_name in self.DECODER_NAMES....
            return _ret((out if out else None), match_info)


        imgs = variable_dict.get(a_decoder_name, [])
        if epoch_idx >= len(imgs):
            return _ret(None, match_info)
        return _ret(imgs[epoch_idx], match_info)

