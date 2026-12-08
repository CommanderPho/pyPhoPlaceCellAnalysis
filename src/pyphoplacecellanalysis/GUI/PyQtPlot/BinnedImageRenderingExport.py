"""Reload-safe exporters for BasicBinnedImageRenderingWindow placefield grids.

Keep export/LUT-bake logic here — not on the Qt QMainWindow class — so notebook
sessions can `importlib.reload` this module without forcing a kernel restart.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

import pyphoplacecellanalysis.External.pyqtgraph as pg


def iter_binned_window_image_items(binned_window) -> List[Tuple[str, pg.ImageItem]]:
    """Return `(plot_name, ImageItem)` pairs from a binned rendering window."""
    out: List[Tuple[str, pg.ImageItem]] = []
    plot_names = list(getattr(binned_window, 'plot_names', []) or [])
    plots = getattr(binned_window, 'plots', None)
    if plots is None:
        return out
    for a_name in plot_names:
        try:
            local_plots = plots[a_name]
        except Exception:
            local_plots = getattr(plots, a_name, None)
        if local_plots is None:
            continue
        image_item = getattr(local_plots, 'imageItem', None)
        if image_item is not None:
            out.append((a_name, image_item))
        ## END if image_item is not None...
    ## END for a_name in plot_names...
    return out


def bake_imageitem_lut_to_rgba(image_item: pg.ImageItem) -> Optional[Dict[str, Any]]:
    """Bake LUT+levels into RGBA so SVGExporter embeds heatmap pixels.

    pyqtgraph SVGExporter often exports LUT-mapped mono ImageItems as empty
    (titles/borders survive; heatmap content does not). Returns restore dict or None.
    """
    from pyphoplacecellanalysis.External.pyqtgraph import functions as fn

    image = getattr(image_item, 'image', None)
    if image is None:
        return None
    if (image.ndim == 3) and (image.shape[-1] in (3, 4)):
        return None
    lut = getattr(image_item, 'lut', None)
    levels = getattr(image_item, 'levels', None)
    if (lut is None) and (levels is None):
        return None

    rgba, _has_alpha = fn.makeRGBA(np.asarray(image), lut=lut, levels=levels)
    restore_state = dict(image=np.asarray(image).copy(), lut=lut, levels=None if levels is None else (np.asarray(levels).copy() if not np.isscalar(levels) else levels))
    image_item.setImage(rgba, autoLevels=False)
    image_item.setLookupTable(None)
    image_item.setLevels(None)
    return restore_state


def restore_imageitem_from_bake(image_item: pg.ImageItem, restore_state: Optional[Dict[str, Any]]):
    if restore_state is None:
        return
    image_item.setImage(restore_state['image'], autoLevels=False)
    image_item.setLookupTable(restore_state.get('lut', None))
    levels = restore_state.get('levels', None)
    if levels is not None:
        image_item.setLevels(levels)


def export_binned_image_rendering_window(binned_window, shared_output_file_prefix: Union[str, Path] = 'output/pseudo2D_placefields', export_whole_window: bool = True, export_individual_subplots: bool = False, export_format: str = '.svg', also_export_png: bool = False, bake_imageitem_luts: bool = True, **export_kwargs) -> Dict[str, Path]:
    """Export a BasicBinnedImageRenderingWindow grid / subplots as SVG and/or PNG.

    Usage:
        from pyphoplacecellanalysis.GUI.PyQtPlot.BinnedImageRenderingExport import export_binned_image_rendering_window
        paths = export_binned_image_rendering_window(out_fig, shared_output_file_prefix='output/All-Directions', export_individual_subplots=True)
    """
    from pyphoplacecellanalysis.General.Mixins.ExportHelpers import export_pyqtgraph_plot

    if not str(export_format).startswith('.'):
        export_format = f'.{export_format}'
    prefix_path = Path(shared_output_file_prefix)
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    export_dict: Dict[str, Path] = {}

    try:
        binned_window.show()
    except Exception:
        pass
    pg.QtWidgets.QApplication.processEvents()

    baked_restores: List[Tuple[pg.ImageItem, Optional[Dict[str, Any]]]] = []
    if bake_imageitem_luts and (export_format.lower() == '.svg'):
        for _a_name, image_item in iter_binned_window_image_items(binned_window):
            restore_state = bake_imageitem_lut_to_rgba(image_item)
            baked_restores.append((image_item, restore_state))
        ## END for _a_name, image_item in iter_binned_window_image_items(binned_window)...
        pg.QtWidgets.QApplication.processEvents()

    graphics_layout = getattr(binned_window, 'graphics_layout', None)
    plot_names = list(getattr(binned_window, 'plot_names', []) or [])
    plots = getattr(binned_window, 'plots', None)

    try:
        formats_to_write = [export_format]
        if also_export_png and (export_format.lower() != '.png'):
            formats_to_write.append('.png')

        for a_format in formats_to_write:
            format_suffix = '' if a_format.lower() == export_format.lower() else f'_{a_format.lstrip(".")}'
            if export_whole_window and (graphics_layout is not None):
                whole_path = Path(f'{prefix_path}_FULL_GRID{format_suffix}').with_suffix(a_format).resolve()
                export_pyqtgraph_plot(graphics_layout, savepath=whole_path, **export_kwargs)
                export_dict[f'FULL_GRID{format_suffix}'] = whole_path

            if export_individual_subplots and (plots is not None):
                for a_name in plot_names:
                    a_plot = plots[a_name].mainPlotItem
                    subplot_path = Path(f'{prefix_path}_subplot_{a_name}{format_suffix}').with_suffix(a_format).resolve()
                    export_pyqtgraph_plot(a_plot, savepath=subplot_path, **export_kwargs)
                    export_dict[f'{a_name}{format_suffix}'] = subplot_path
                ## END for a_name in plot_names...
        ## END for a_format in formats_to_write...
    finally:
        for image_item, restore_state in baked_restores:
            restore_imageitem_from_bake(image_item, restore_state)
        ## END for image_item, restore_state in baked_restores...
        if len(baked_restores) > 0:
            pg.QtWidgets.QApplication.processEvents()

    return export_dict


def export_directional_merged_pfs_placefield_svgs(owning_pipeline_reference, shared_output_file_prefix: Union[str, Path] = 'output/directional_merged_pfs', plot_all_directions: bool = True, plot_long_directional: bool = False, plot_short_directional: bool = False, export_whole_window: bool = True, export_individual_subplots: bool = False, export_format: str = '.svg', defer_render: bool = False, out_plots_dict: Optional[Dict] = None, **kwargs) -> Dict[str, Dict[str, Path]]:
    """Build (or reuse) directional merged pseudo2D PF grids and export SVG/PNG.

    Prefer importing this function directly (reload-safe). Avoid editing Qt window classes for export tweaks.

    Usage:
        from pyphoplacecellanalysis.GUI.PyQtPlot.BinnedImageRenderingExport import export_directional_merged_pfs_placefield_svgs
        export_paths = export_directional_merged_pfs_placefield_svgs(curr_active_pipeline, shared_output_file_prefix='output/2026-12-08_pseudo2D_pfs', plot_all_directions=True, export_individual_subplots=True)
    """
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DirectionalPlacefieldGlobalDisplayFunctions

    if out_plots_dict is None:
        out_plots_dict = DirectionalPlacefieldGlobalDisplayFunctions._display_directional_merged_pfs(owning_pipeline_reference, owning_pipeline_reference.global_computation_results, None, None, plot_all_directions=plot_all_directions, plot_long_directional=plot_long_directional, plot_short_directional=plot_short_directional, defer_render=defer_render, **kwargs)

    prefix_path = Path(shared_output_file_prefix)
    all_export_paths: Dict[str, Dict[str, Path]] = {}
    for active_context, a_fig in out_plots_dict.items():
        # Duck-type: avoid isinstance(...) which breaks across autoreload class identity changes
        if not hasattr(a_fig, 'graphics_layout') or not hasattr(a_fig, 'plot_names'):
            raise TypeError(f"expected binned image rendering window with graphics_layout/plot_names, got {type(a_fig)}")
        track_config = active_context.get('track_config', 'unknown') if hasattr(active_context, 'get') else str(active_context)
        context_prefix = Path(f'{prefix_path}_{track_config}')
        all_export_paths[str(track_config)] = export_binned_image_rendering_window(a_fig, shared_output_file_prefix=context_prefix, export_whole_window=export_whole_window, export_individual_subplots=export_individual_subplots, export_format=export_format)
    ## END for active_context, a_fig in out_plots_dict.items()...

    return all_export_paths
