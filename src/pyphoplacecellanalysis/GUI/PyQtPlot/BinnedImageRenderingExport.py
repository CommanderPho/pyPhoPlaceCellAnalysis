"""Reload-safe exporters for BasicBinnedImageRenderingWindow placefield grids.

Keep export/LUT-bake logic here — not on the Qt QMainWindow class — so notebook
sessions can `importlib.reload` this module without forcing a kernel restart.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

import pyphoplacecellanalysis.External.pyqtgraph as pg


_ACLU_FROM_LABEL_RE = re.compile(r'(\d+)')
_PF_NAME_INNER_RE = re.compile(r'pf\[(.+)\]', re.IGNORECASE)
_HTML_TAG_RE = re.compile(r'<[^>]+>')


def _strip_html(text: str) -> str:
    return _HTML_TAG_RE.sub('', str(text or '')).strip()


def iter_binned_window_plot_items(binned_window) -> List[Tuple[str, pg.PlotItem]]:
    """Return `(plot_name, PlotItem)` pairs from a binned rendering window."""
    out: List[Tuple[str, pg.PlotItem]] = []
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
        plot_item = getattr(local_plots, 'mainPlotItem', None)
        if plot_item is not None:
            out.append((a_name, plot_item))
        ## END if plot_item is not None...
    ## END for a_name in plot_names...
    return out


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


def _parse_aclu_label_from_plot(plot_name: str, plot_item: pg.PlotItem) -> str:
    """Best-effort aclu string from plot name / title (fallback when brev_mode wasn't NONE).

    Important: BasicBinnedImageRenderingWindow titles are HTML like
    `<span style='font-size : 12px;'>43</span>` — never regex-digit the raw HTML
    (that falsely yields `12` from `12px` for every subplot).
    """
    candidates: List[str] = []
    # Prefer unique plot name: pf[43] / pf[<span...>43</span>]
    name_s = str(plot_name)
    name_inner_match = _PF_NAME_INNER_RE.search(name_s)
    if name_inner_match is not None:
        candidates.append(_strip_html(name_inner_match.group(1)))
    candidates.append(_strip_html(name_s))

    try:
        title_label = getattr(plot_item, 'titleLabel', None)
        if title_label is not None:
            candidates.append(_strip_html(getattr(title_label, 'text', '') or ''))
    except Exception:
        pass

    for candidate in candidates:
        stripped = candidate.strip()
        if not stripped:
            continue
        if stripped.isdigit():
            return stripped
        # e.g. "Cell 43-(shk ...)" after HTML strip — take first integer token
        match = _ACLU_FROM_LABEL_RE.search(stripped)
        if match is not None:
            return match.group(1)
    ## END for candidate in candidates...
    return _strip_html(name_s) or str(plot_name)


def _grid_data_rect_for_subplot(local_plots, plot_item: pg.PlotItem) -> Optional[Any]:
    """Return QRectF in plot data coords matching the heatmap grid (not the letterboxed ViewBox)."""
    from pyphoplacecellanalysis.External.pyqtgraph.Qt import QtCore

    boundary = getattr(local_plots, 'matrixBoundaryRectItem', None)
    if boundary is not None:
        try:
            return QtCore.QRectF(boundary.rect())
        except Exception:
            pass
    image_item = getattr(local_plots, 'imageItem', None)
    if image_item is not None:
        try:
            return QtCore.QRectF(image_item.boundingRect())
        except Exception:
            pass
    return None


def _ensure_grid_background_rect(plot_item: pg.PlotItem, grid_rect, background_color: str):
    """Opaque fill exactly behind the ImageItem/grid bounds; remove any prior export fill rect."""
    from pyphoplacecellanalysis.External.pyqtgraph.Qt import QtGui

    # Never use ViewBox.setBackgroundColor — that paints the full letterboxed ViewBox (margins above/below the thin grid).
    try:
        vb = plot_item.getViewBox()
        if vb is not None:
            vb.setBackgroundColor(None)
    except Exception:
        pass

    prev = getattr(plot_item, '_pf_export_grid_bg_rect', None)
    if prev is not None:
        try:
            plot_item.removeItem(prev)
        except Exception:
            try:
                scene = prev.scene()
                if scene is not None:
                    scene.removeItem(prev)
            except Exception:
                pass
        ## END if prev is not None cleanup...

    fill_item = QtGui.QGraphicsRectItem(grid_rect)
    fill_item.setBrush(pg.mkBrush(background_color))
    fill_item.setPen(pg.mkPen(None))
    fill_item.setZValue(-1e6)
    plot_item.addItem(fill_item)
    plot_item._pf_export_grid_bg_rect = fill_item
    return fill_item


def apply_pf_subplot_export_style(binned_window, *, background_color: Optional[str] = '#000000', title_position: str = 'left', label_color: str = '#FFFFFF', label_font_size: str = '9pt', label_nudge: int = 2) -> None:
    """Style PF subplots for export: solid fill behind the grid only + optional left aclu label.

    `background_color` paints a rect matching the ImageItem/matrix bounds (the heatmap grid), not
    the letterboxed ViewBox and not the axis/title margins (those stay clear for SVG).

    Left-label styling: `label_color` / `label_font_size` go through AxisItem.setLabel CSS kwargs;
    `label_nudge` (px) pulls the label closer to the axis than pyqtgraph's hardcoded nudge=5.
    """
    from pyphoplacecellanalysis.External.pyqtgraph.Qt import QtCore

    use_left_title: bool = (str(title_position).lower() == 'left')
    plots = getattr(binned_window, 'plots', None)
    nudge_px: int = int(label_nudge)

    for a_name, a_plot in iter_binned_window_plot_items(binned_window):
        aclu_label = _parse_aclu_label_from_plot(a_name, a_plot)

        local_plots = None
        if plots is not None:
            try:
                local_plots = plots[a_name]
            except Exception:
                local_plots = getattr(plots, a_name, None)

        if (background_color is not None) and (local_plots is not None):
            grid_rect = _grid_data_rect_for_subplot(local_plots, a_plot)
            if grid_rect is not None:
                _ensure_grid_background_rect(a_plot, grid_rect, background_color)
        else:
            # Still clear any ViewBox fill so margins stay transparent
            try:
                vb = a_plot.getViewBox()
                if vb is not None:
                    vb.setBackgroundColor(None)
            except Exception:
                pass

        if use_left_title:
            try:
                a_plot.setTitle('')
            except Exception:
                pass
            try:
                a_plot.titleLabel.setMaximumHeight(0)
                a_plot.layout.setRowFixedHeight(0, 0)
            except Exception:
                pass

            a_plot.showAxis('left', True)
            a_plot.showAxis('bottom', False)
            a_plot.showAxis('top', False)
            a_plot.showAxis('right', False)
            left_axis = a_plot.getAxis('left')
            # Hide axis spine/ticks (removes the gray separator line); keep only the aclu label text
            try:
                left_axis.setPen(pg.mkPen(None))
            except Exception:
                pass
            try:
                left_axis.setTextPen(pg.mkPen(label_color))
            except Exception:
                pass
            left_axis.setLabel(aclu_label, **{'color': label_color, 'font-size': label_font_size})
            try:
                left_axis.setStyle(showValues=False, tickLength=0)
            except Exception:
                try:
                    left_axis.setStyle(showValues=False)
                except Exception:
                    pass
            try:
                left_axis.setTicks([])
            except Exception:
                pass
            # Tighter gutter than AxisItem.resizeEvent's hardcoded nudge=5
            try:
                br = left_axis.label.boundingRect()
                left_axis.label.setPos(QtCore.QPointF(-nudge_px, int(left_axis.size().height() / 2 + br.width() / 2)))
                left_axis.setWidth(max(1, int(br.height() * 0.85) + nudge_px))
            except Exception:
                pass
            for axis_name in ('top', 'bottom', 'right'):
                try:
                    a_plot.getAxis(axis_name).setPen(pg.mkPen(None))
                except Exception:
                    pass
            ## END for axis_name in ('top', 'bottom', 'right')...
        ## END if use_left_title...
    ## END for a_name, a_plot in iter_binned_window_plot_items(binned_window)...

    pg.QtWidgets.QApplication.processEvents()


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


def export_binned_image_rendering_window(binned_window, shared_output_file_prefix: Union[str, Path] = 'output/pseudo2D_placefields', export_whole_window: bool = True, export_individual_subplots: bool = False, export_format: str = '.svg', also_export_png: bool = False, bake_imageitem_luts: bool = True, background_color: Optional[str] = None, **export_kwargs) -> Dict[str, Path]:
    """Export a BasicBinnedImageRenderingWindow grid / subplots as SVG and/or PNG.

    `background_color` is applied only to each subplot ViewBox (via `apply_pf_subplot_export_style`
    beforehand). The exporter canvas itself stays clear unless the caller passes `background=` in
    `export_kwargs`.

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
    # Do not paint exporter canvas with `background_color` — ViewBox-only fill is applied by
    # apply_pf_subplot_export_style; margins/title stay clear (export_pyqtgraph_plot default).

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


def export_directional_merged_pfs_placefield_svgs(owning_pipeline_reference, shared_output_file_prefix: Union[str, Path] = 'output/directional_merged_pfs', plot_all_directions: bool = True, plot_long_directional: bool = False, plot_short_directional: bool = False, export_whole_window: bool = True, export_individual_subplots: bool = False, export_format: str = '.svg', defer_render: bool = False, out_plots_dict: Optional[Dict] = None, background_color: str = '#000000', title_position: str = 'left', label_color: str = '#FFFFFF', label_font_size: str = '9pt', label_nudge: int = 2, brev_mode=None, **kwargs) -> Dict[str, Dict[str, Path]]:
    """Build (or reuse) directional merged pseudo2D PF grids and export SVG/PNG.

    Prefer importing this function directly (reload-safe). Avoid editing Qt window classes for export tweaks.

    `background_color` fills only each subplot's heatmap grid rect. SVG margins and the
    left aclu label region remain clear/transparent. Label appearance: `label_color`,
    `label_font_size`, `label_nudge` (px closer to the axis; default 2 vs pyqtgraph's 5).

    Usage:
        from pyphoplacecellanalysis.GUI.PyQtPlot.BinnedImageRenderingExport import export_directional_merged_pfs_placefield_svgs
        export_paths = export_directional_merged_pfs_placefield_svgs(
            curr_active_pipeline,
            shared_output_file_prefix='output/2026-12-08_pseudo2D_pfs',
            plot_all_directions=True,
            export_individual_subplots=True,
            background_color='#000000',
            title_position='left',
            label_color='#FFFFFF',
            label_font_size='8pt',
            label_nudge=1,
        )
    """
    from neuropy.core.neuron_identities import PlotStringBrevityModeEnum
    from pyphoplacecellanalysis.General.Pipeline.Stages.ComputationFunctions.MultiContextComputationFunctions.DirectionalPlacefieldGlobalComputationFunctions import DirectionalPlacefieldGlobalDisplayFunctions

    if brev_mode is None:
        brev_mode = PlotStringBrevityModeEnum.NONE

    display_kwargs = dict(kwargs)
    display_kwargs.setdefault('brev_mode', brev_mode)
    display_kwargs.setdefault('title_position', title_position)
    # Export/style-only keys; display pops them if present
    display_kwargs['background_color'] = background_color
    display_kwargs['label_color'] = label_color
    display_kwargs['label_font_size'] = label_font_size
    display_kwargs['label_nudge'] = label_nudge

    if out_plots_dict is None:
        out_plots_dict = DirectionalPlacefieldGlobalDisplayFunctions._display_directional_merged_pfs(owning_pipeline_reference, owning_pipeline_reference.global_computation_results, None, None, plot_all_directions=plot_all_directions, plot_long_directional=plot_long_directional, plot_short_directional=plot_short_directional, defer_render=defer_render, **display_kwargs)

    prefix_path = Path(shared_output_file_prefix)
    all_export_paths: Dict[str, Dict[str, Path]] = {}
    for active_context, a_fig in out_plots_dict.items():
        # Duck-type: avoid isinstance(...) which breaks across autoreload class identity changes
        if not hasattr(a_fig, 'graphics_layout') or not hasattr(a_fig, 'plot_names'):
            raise TypeError(f"expected binned image rendering window with graphics_layout/plot_names, got {type(a_fig)}")
        apply_pf_subplot_export_style(a_fig, background_color=background_color, title_position=title_position, label_color=label_color, label_font_size=label_font_size, label_nudge=label_nudge)
        track_config = active_context.get('track_config', 'unknown') if hasattr(active_context, 'get') else str(active_context)
        context_prefix = Path(f'{prefix_path}_{track_config}')
        all_export_paths[str(track_config)] = export_binned_image_rendering_window(a_fig, shared_output_file_prefix=context_prefix, export_whole_window=export_whole_window, export_individual_subplots=export_individual_subplots, export_format=export_format, background_color=background_color)
    ## END for active_context, a_fig in out_plots_dict.items()...

    return all_export_paths
