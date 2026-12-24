from copy import deepcopy
from pathlib import Path
from typing import Optional, Union, List, Tuple
from attrs import define, field, Factory
import numpy as np
import pandas as pd
import plotly.subplots as sp
import plotly.express as px
import plotly.graph_objs as go
import plotly.io as pio
from typing import Dict, List, Tuple, Optional, Callable, Union, Any
from plotly import graph_objs as go
from typing_extensions import TypeAlias
import nptyping as ND
from nptyping import NDArray
import neuropy.utils.type_aliases as types
from pyphocorehelpers.programming_helpers import metadata_attributes
from pyphocorehelpers.function_helpers import function_attributes
from pyphocorehelpers.Filesystem.path_helpers import file_uri_from_path
from neuropy.utils.result_context import IdentifyingContext

from pyphocorehelpers.Filesystem.path_helpers import sanitize_filename_for_Windows

import ipywidgets as widgets
from IPython.display import display, Javascript
import base64

# from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import add_copy_button
@function_attributes(short_name=None, tags=['plotly', 'interactive', 'clipboard', 'save', 'metadata', 'USEFUL'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-10-25 07:30', related_items=[])
def add_copy_save_action_buttons(fig: go.Figure, output_widget=None):
    """
    Adds buttons to copy the Plotly figure to the clipboard as an image
    and download it with a specified filename inferred from the figure's title.
    
    Args:
        fig (go.Figure): The Plotly figure to be copied to the clipboard.
        
    Usage:
    
        from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import add_copy_save_action_buttons

        # Example usage
        fig = go.Figure(data=[go.Scatter(y=[2, 1, 4, 3])])
        fig = fig.update_layout(title='Custom Figure Title', meta={'preferred_filename': 'custom_figure_metadata_name'})  # Set custom metadata for preferred filename
        add_copy_button(fig)

    """
    # Infer filename from custom metadata if available, otherwise fall back to the figure's title
    preferred_filename = fig.layout.meta.get('preferred_filename') if fig.layout.meta else None
    if preferred_filename:
        filename = f"{preferred_filename}.png"
    else:
        title = fig.layout.title.text if fig.layout.title and fig.layout.title.text else "figure"
        filename = f"{title.replace(' ', '_')}.png"


    button_copy = widgets.Button(description="Copy to Clipboard", icon='copy')
    button_download = widgets.Button(description="Download Image", icon='save')
    filename_label = widgets.Label(value=preferred_filename if preferred_filename else "No custom filename")

    def on_copy_button_click(b):
        # Convert the figure to a PNG image
        # Retrieve width and height if set
        width = fig.layout.width
        height = fig.layout.height
        to_image_kwargs = {}
        print(f"Width: {width}, Height: {height}")
        if width is not None:
            to_image_kwargs['width'] = width
        if height is not None:
            to_image_kwargs['height'] = height

        png_bytes = pio.to_image(fig, format='png', **to_image_kwargs)
        encoded_image = base64.b64encode(png_bytes).decode('utf-8')

        # JavaScript code to copy the image to the clipboard using the canvas element
        js_code = f'''
            const img = new Image();
            img.src = 'data:image/png;base64,{encoded_image}';
            img.onload = function() {{
                const canvas = document.createElement('canvas');
                canvas.width = img.width;
                canvas.height = img.height;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(img, 0, 0);
                canvas.toBlob(function(blob) {{
                    const item = new ClipboardItem({{ 'image/png': blob }});
                    navigator.clipboard.write([item]).then(function() {{
                        console.log('Image copied to clipboard');
                    }}).catch(function(error) {{
                        console.error('Error copying image to clipboard: ', error);
                    }});
                }});
            }};
        '''

        display(Javascript(js_code))

    def on_download_button_click(b):
        # Convert the figure to a PNG image
        png_bytes = pio.to_image(fig, format='png')
        encoded_image = base64.b64encode(png_bytes).decode('utf-8')

        # JavaScript code to trigger download with a specific filename
        js_code = f'''
            const link = document.createElement('a');
            link.href = 'data:image/png;base64,{encoded_image}';
            link.download = '{filename}';
            document.body.appendChild(link);
            link.click();
            document.body.removeChild(link);
        '''

        display(Javascript(js_code))

    button_copy.on_click(on_copy_button_click)
    button_download.on_click(on_download_button_click)
    
    # Create an output widget to hold the figure
    # if output_widget is None:
    #     output_widget = widgets.Output()
    assert output_widget is None
    
    # with output_widget:
    # 	fig.show()
    # display(widgets.HBox([widgets.HBox([button_copy, button_download]), output_widget]))
    
    # Create the container widget but do not directly display it
    buttons_container = widgets.HBox([button_copy, button_download, filename_label])
    
    # container = widgets.VBox([buttons_container, output_widget])
    # Display buttons with filename label to the right of the buttons
    # display(widgets.VBox([widgets.HBox([button_copy, button_download, filename_label]), output_widget]))
    # display(container)
    # return buttons_container, container, output_widget
    return buttons_container


@function_attributes(short_name=None, tags=['plotly', 'export', 'save'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-06-27 17:59', related_items=[])
def plotly_helper_save_figures(figures_folder: Optional[Path]=None, figure_save_extension: Union[str, List[str], Tuple[str]]='.png'):
    """ save figures to the 'figures' subfolder

    from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import plotly_helper_save_figures



    """
    # Create a 'figures' subfolder if it doesn't exist
    if figures_folder is None:
        figures_folder: Path = Path('figures').resolve()
    figures_folder.mkdir(parents=False, exist_ok=True)
    assert figures_folder.exists()
    print(f'\tfigures_folder: {file_uri_from_path(figures_folder)}')

    # Save the figures to the 'figures' subfolder
    assert figure_save_extension is not None
    if isinstance(figure_save_extension, str):
        figure_save_extension = [figure_save_extension] # a list containing only this item

    print(f'\tsaving figures...')
    save_fn_dict = {}
    for a_fig_save_extension in figure_save_extension:
        if a_fig_save_extension.lower() == '.html':
                a_save_fn = lambda a_fig, a_save_name: a_fig.write_html(a_save_name)
        else:
                a_save_fn = lambda a_fig, a_save_name: a_fig.write_image(a_save_name)

        ## Add to save fn dict:
        save_fn_dict[a_fig_save_extension.lower()] = a_save_fn

        # fig_laps_name = Path(figures_folder, f"{laps_title_string_suffix.replace(' ', '-')}_{laps_title_prefix.lower()}_marginal{a_fig_save_extension}").resolve()
        # print(f'\tsaving "{file_uri_from_path(fig_laps_name)}"...')
        # a_save_fn(fig_laps, fig_laps_name)
        # fig_ripple_name = Path(figures_folder, f"{ripple_title_string_suffix.replace(' ', '-')}_{ripple_title_prefix.lower()}_marginal{a_fig_save_extension}").resolve()
        # print(f'\tsaving "{file_uri_from_path(fig_ripple_name)}"...')
        # a_save_fn(fig_ripples, fig_ripple_name)

        # def _perform_save_with_extension(a_fig, a_save_name):
        #     print(f'\tsaving "{file_uri_from_path(a_save_name)}"...')
        #     a_save_fn(a_fig, a_save_name)


    def _perform_save_all_extensions(a_fig, a_save_name):
        """ captures `save_fn_dict` """


        for a_fig_save_extension, a_save_fn in save_fn_dict.items():
            print(f'\tsaving "{file_uri_from_path(a_save_name)}"...')
            a_save_fn(a_fig, a_save_name)

    return _perform_save_all_extensions, save_fn_dict

@define(slots=False, eq=False)
class PlotlyFigureContainer:
    """ holds a reference to a plotly figure

    from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import PlotlyFigureContainer

    """
    fig = field()
    
    @classmethod
    def add_trace_with_legend_handling(cls, fig, trace, row, col, already_added_legend_entries, trace_name_prefix, add_to_figure: bool = True):
        """ Adds a trace to the figure while managing legend entries to avoid duplicates. """
        trace_name = trace.name
        trace.legendgroup = trace_name  # Set the legend group so all related traces can be toggled together
        if trace_name in already_added_legend_entries:
            # For already added trace categories, set showlegend to False
            trace.showlegend = False
        else:
            # For the first trace of each category, keep showlegend as True
            already_added_legend_entries.add(trace_name)
            trace.showlegend = True  # This is usually true by default, can be omitted
            
        # trace.legend = trace_name
        
        trace.name = '_'.join([v for v in [trace_name_prefix, trace.name] if (len(v)>0)]) ## build new trace name
        if add_to_figure:
            fig.add_trace(trace, row=row, col=col) # , name=trace_name
        

    @classmethod
    def add_or_update_trace_with_legend_handling(cls, fig, trace, row, col, already_added_legend_entries, trace_name_prefix):
        """Deprecated stub: use `restyle_pre_post_delta_scatter_from_df` for in-place updates, or `add_trace_with_legend_handling` for rebuilds."""
        cls.add_trace_with_legend_handling(fig=fig, trace=trace, row=row, col=col, already_added_legend_entries=already_added_legend_entries, trace_name_prefix=trace_name_prefix)


    @classmethod
    def _classify_pre_post_delta_trace_kind(cls, trace) -> Optional[str]:
        """Classify a pre/post-delta figure trace as 'scatter', 'pre_hist', or 'post_hist'."""
        name: str = getattr(trace, 'name', None) or ''
        ttype: str = getattr(trace, 'type', None) or ''
        if (ttype == 'scatter') or name.startswith('trace_scatter'):
            return 'scatter'
        if name.startswith('trace_post_delta_hist'):
            return 'post_hist'
        if ttype == 'histogram':
            return 'pre_hist'
        return None


    @classmethod
    def _legend_group_key_for_trace(cls, trace) -> str:
        legendgroup = getattr(trace, 'legendgroup', None)
        if legendgroup is not None and legendgroup != '':
            return str(legendgroup)
        name: str = getattr(trace, 'name', None) or ''
        for prefix in ('trace_scatter_', 'trace_post_delta_hist_'):
            if name.startswith(prefix):
                return name[len(prefix):]
        return name


    @classmethod
    def restyle_pre_post_delta_scatter_from_df(cls, fig, data_results_df: pd.DataFrame, histogram_variable_name: str,
                                               px_scatter_kwargs: Optional[Dict] = None, color_column: Optional[str] = None,
                                               legend_groups_to_hide: Optional[List] = None, main_title: Optional[str] = None,
                                               forced_range_y: Optional[List[float]] = None) -> bool:
        """In-place SVG restyle of an existing pre/post-delta scatter+hist figure.

        Updates existing scatter/histogram traces by legend group without clearing `fig.data`.
        Returns True on success, False if the figure's trace structure cannot represent the new data (caller should full-rebuild).
        """
        import contextlib

        if fig is None or (not hasattr(fig, 'data')) or (len(fig.data) == 0):
            return False

        px_scatter_kwargs = px_scatter_kwargs or {}
        x_col: str = px_scatter_kwargs.get('x', 'delta_aligned_start_t')
        y_col: str = px_scatter_kwargs.get('y', histogram_variable_name)
        size_col: Optional[str] = px_scatter_kwargs.get('size', None)

        if (x_col not in data_results_df.columns) or (y_col not in data_results_df.columns) or (histogram_variable_name not in data_results_df.columns):
            return False

        # Index existing traces by (kind, legend_group)
        traces_by_kind_group: Dict[Tuple[str, str], Any] = {}
        figure_groups = set()
        for trace in fig.data:
            kind = cls._classify_pre_post_delta_trace_kind(trace)
            if kind is None:
                continue
            group_key = cls._legend_group_key_for_trace(trace)
            traces_by_kind_group[(kind, group_key)] = trace
            figure_groups.add(group_key)
        ## END for trace in fig.data...

        if len(traces_by_kind_group) == 0:
            return False

        if color_column is not None and color_column in data_results_df.columns and len(data_results_df) > 0:
            data_groups = set(data_results_df[color_column].map(lambda x: f'{x}').astype(str).unique())
        elif len(figure_groups) == 1:
            data_groups = set(figure_groups)
        elif len(data_results_df) == 0:
            data_groups = set()
        else:
            # Multi-group figure but no usable color column to split rows — cannot restyle safely
            return False

        # New groups with no existing traces require a full rebuild
        if len(data_groups - figure_groups) > 0:
            return False

        pre_delta_df = data_results_df[data_results_df['delta_aligned_start_t'] <= 0]
        post_delta_df = data_results_df[data_results_df['delta_aligned_start_t'] > 0]

        def _group_mask(df: pd.DataFrame, group_key: str) -> pd.Series:
            if color_column is not None and color_column in df.columns:
                return df[color_column].map(lambda x: f'{x}').astype(str) == str(group_key)
            return pd.Series(True, index=df.index)
        ## END def _group_mask...

        hidden_groups = set(str(g) for g in (legend_groups_to_hide or []))

        batch_cm = fig.batch_update() if hasattr(fig, 'batch_update') else contextlib.nullcontext()
        with batch_cm:
            if main_title is not None:
                cls.update_subplot_title(fig, row=1, col=2, new_title=main_title)

            for group_key in figure_groups:
                scatter_trace = traces_by_kind_group.get(('scatter', group_key))
                pre_hist_trace = traces_by_kind_group.get(('pre_hist', group_key))
                post_hist_trace = traces_by_kind_group.get(('post_hist', group_key))

                if group_key in data_groups:
                    group_df = data_results_df.loc[_group_mask(data_results_df, group_key)]
                    pre_group_df = pre_delta_df.loc[_group_mask(pre_delta_df, group_key)]
                    post_group_df = post_delta_df.loc[_group_mask(post_delta_df, group_key)]
                else:
                    group_df = data_results_df.iloc[0:0]
                    pre_group_df = pre_delta_df.iloc[0:0]
                    post_group_df = post_delta_df.iloc[0:0]

                if scatter_trace is not None:
                    scatter_trace.x = group_df[x_col].to_numpy()
                    scatter_trace.y = group_df[y_col].to_numpy()
                    if size_col is not None and size_col in group_df.columns:
                        scatter_trace.marker.size = group_df[size_col].to_numpy()
                    if group_key in hidden_groups:
                        scatter_trace.visible = 'legendonly'
                    elif scatter_trace.visible == 'legendonly' and group_key not in hidden_groups:
                        scatter_trace.visible = True
                ## END if scatter_trace is not None...

                if pre_hist_trace is not None:
                    # Horizontal histogram: samples live on y; Plotly recomputes bins client-side
                    pre_hist_trace.y = pre_group_df[histogram_variable_name].to_numpy()
                    if group_key in hidden_groups:
                        pre_hist_trace.visible = 'legendonly'
                    elif pre_hist_trace.visible == 'legendonly' and group_key not in hidden_groups:
                        pre_hist_trace.visible = True
                ## END if pre_hist_trace is not None...

                if post_hist_trace is not None:
                    post_hist_trace.y = post_group_df[histogram_variable_name].to_numpy()
                    if group_key in hidden_groups:
                        post_hist_trace.visible = 'legendonly'
                    elif post_hist_trace.visible == 'legendonly' and group_key not in hidden_groups:
                        post_hist_trace.visible = True
                ## END if post_hist_trace is not None...
            ## END for group_key in figure_groups...

            if forced_range_y is not None:
                fig.update_layout(yaxis=dict(range=forced_range_y), barmode='overlay')
            fig.update_yaxes(row=1, range=[-0.05, 1.05], autorange=False, fixedrange=True)
        ## END with batch_cm...

        return True


    @classmethod
    def _helper_build_pre_post_delta_figure_if_needed(cls, extant_figure=None, main_title: str='', use_latex_labels: bool = False, figure_class=go.Figure, n_rows: int = 1, row_titles: Optional[List[str]] = None, vertical_spacing: Optional[float] = None):
        """ 
        Called by `DataFrameFilter._setup_widgets(...)` to build the main interactive plotly figure showing the scatterplot flanked by the two (long/short) histograms

        `n_rows>1` builds one pre-Δ | scatter | post-Δ row per `facet_row` value. An extant figure is reused only when its subplot grid already matches `n_rows`.


        Usage:
            from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import PlotlyFigureContainer
            fig, did_create_new_figure = PlotlyFigureContainer._helper_build_pre_post_delta_figure_if_needed(extant_figure=extant_figure, use_latex_labels=use_latex_labels, main_title=main_title)
        
        """
        import plotly.subplots as sp
        import plotly.express as px
        import plotly.graph_objs as go

        if use_latex_labels:
            # Match Figure 2 publication xticklabels (`PaperFigureTwo._apply_publication_grouped_xticklabels`: pre-$\Delta$ / post-$\Delta$)
            pre_delta_label: str = r'$\text{pre-}\Delta$'
            post_delta_label: str = r'$\text{post-}\Delta$'
        else:
            pre_delta_label: str = 'pre-Δ'
            post_delta_label: str = 'post-Δ'

        n_rows = max(int(n_rows), 1)
        if (row_titles is None) or (len(row_titles) != n_rows):
            row_titles = [main_title] * n_rows
        if vertical_spacing is None:
            vertical_spacing = min(0.04, 1.0 / float(max(n_rows - 1, 1)) - 1e-4) if (n_rows > 1) else None

        subplot_titles: List[str] = []
        for a_row_title in row_titles:
            subplot_titles.extend([pre_delta_label, str(a_row_title), post_delta_label])
        ## END for a_row_title in row_titles...

        make_subplots_kwargs = dict(rows=n_rows, cols=3, column_widths=[0.10, 0.80, 0.10], horizontal_spacing=0.02, shared_yaxes=True)
        if n_rows == 1:
            make_subplots_kwargs['column_titles'] = [pre_delta_label, main_title, post_delta_label]
        else:
            make_subplots_kwargs['subplot_titles'] = subplot_titles
            make_subplots_kwargs['vertical_spacing'] = vertical_spacing

        # ==================================================================================================================== #
        # Build Figure                                                                                                         #
        # ==================================================================================================================== #
        # creating subplots
        has_valid_extant_figure: bool = False
        if extant_figure is not None:
            assert isinstance(extant_figure, (go.Figure, go.FigureWidget)), f"extant_figure is not a go.Figure object, instead it is of type: {type(extant_figure)}"
            extant_n_rows, extant_n_cols = cls.get_figure_subplot_indicies(extant_figure)[0]
            if (extant_n_rows == n_rows) and (extant_n_cols == 3):
                fig = extant_figure ## reuse the extant figure
                has_valid_extant_figure = True
            elif isinstance(extant_figure, go.FigureWidget):
                figure_class = go.FigureWidget
            
        if not has_valid_extant_figure:	
            ## create a new figure if needed:
            if figure_class == go.Figure:
                fig = sp.make_subplots(**make_subplots_kwargs) ## figure created here, using `go.FigureWidget`
            elif figure_class == go.FigureWidget:
                fig = go.FigureWidget().set_subplots(**make_subplots_kwargs)
            else:
                raise NotImplementedError(f'Unknown figure_class: {figure_class}')
                
        did_create_new_figure: bool = (not has_valid_extant_figure)
        return fig, did_create_new_figure

    @classmethod
    def get_figure_subplot_indicies(cls, fig):
        """ Gets the valid subplot indicies for the figure
        Usage:
            (n_row, n_col), (row_indicies, column_indicies) = PlotlyFigureContainer.get_figure_subplot_indicies(fig)
            (n_row, n_col)
            row_indicies
            column_indicies
        """
        row_indicies, column_indicies = fig._get_subplot_rows_columns()
        row_indicies = list(row_indicies)
        column_indicies = list(column_indicies)
        n_row = len(row_indicies)
        n_col = len(column_indicies)
        return (n_row, n_col), (row_indicies, column_indicies)




    @classmethod
    def clear_specific_annotations(cls, fig, should_remove_fn: Callable):
        """ 
        should_remove_annotation_fn = lambda annotation: (annotation.name in ('figure_footer_text_annotation', 'figure_sup_huge_title_text_annotation'))
        fig = PlotlyFigureContainer.clear_specific_annotations(fig, should_remove_fn=(lambda annotation: (annotation.name in ('figure_footer_text_annotation', 'figure_sup_huge_title_text_annotation')))

        """
        items_to_keep = []
        for annotation in fig.layout.annotations:
            should_remove: bool = should_remove_fn(annotation)
            should_keep = not should_remove
            if should_keep:
                items_to_keep.append(annotation)
            else:
                continue
        fig = fig.update_layout(
            annotations=items_to_keep
        )        
        return fig
    

    @classmethod
    def clear_specific_shapes(cls, fig, should_remove_fn: Callable):
        """ 
        fig = PlotlyFigureContainer.clear_specific_shapes(fig, should_remove_fn=(lambda annotation: (annotation.name in ['figure_sup_huge_title_text_line']))

        """
        items_to_keep = []
        for annotation in fig.layout.shapes:
            should_remove: bool = should_remove_fn(annotation)
            should_keep = not should_remove
            if should_keep:
                items_to_keep.append(annotation)
            else:
                continue
            
        # fig.layout.shapes = items_to_keep
        fig = fig.update_layout(
            shapes=items_to_keep
        )
        return fig
    

    @classmethod
    def clear_subplot(cls, fig, row, col):
        # Get the axis IDs for the specified subplot
        # xaxis_key = fig.get_subplot(row, col)['xaxis']
        # yaxis_key = fig.get_subplot(row, col)['yaxis']
        a_subplot = fig.get_subplot(row, col)
        xaxis_key: str = a_subplot.xaxis.plotly_name # 'xaxis'
        yaxis_key: str = a_subplot.yaxis.plotly_name # 'yaxis'
        
        # Map 'xaxis1' -> 'x1', 'xaxis' -> 'x', etc.
        xaxis_id = xaxis_key.replace('xaxis', 'x')
        yaxis_id = yaxis_key.replace('yaxis', 'y')

        # Collect indices of traces to remove
        indices_to_remove = []
        for i, trace in enumerate(fig.data):
            trace_xaxis = trace.xaxis if 'xaxis' in trace else 'x'
            trace_yaxis = trace.yaxis if 'yaxis' in trace else 'y'

            if trace_xaxis == xaxis_id and trace_yaxis == yaxis_id:
                indices_to_remove.append(i)

        # Remove traces in reverse order to maintain correct indexing
        for i in reversed(indices_to_remove):
            fig.data = fig.data[:i] + fig.data[i+1:]


    @classmethod
    def clear_annotations_in_subplot(cls, fig, row, col):
        xaxis_key = fig.get_subplot(row, col)['xaxis']
        yaxis_key = fig.get_subplot(row, col)['yaxis']

        annotations_to_keep = []
        for annotation in fig.layout.annotations:
            if annotation.xref == xaxis_key and annotation.yref == yaxis_key:
                continue  # Skip annotations in the specified subplot
            annotations_to_keep.append(annotation)

        fig.layout.annotations = annotations_to_keep

    @classmethod
    def clear_shapes_in_subplot(cls, fig, row, col):
        xaxis_key = fig.get_subplot(row, col)['xaxis']
        yaxis_key = fig.get_subplot(row, col)['yaxis']

        shapes_to_keep = []
        for shape in fig.layout.shapes:
            if shape.xref == xaxis_key and shape.yref == yaxis_key:
                continue  # Skip shapes in the specified subplot
            shapes_to_keep.append(shape)

        fig.layout.shapes = shapes_to_keep


    @classmethod
    def update_subplot_title(cls, fig, row, col, new_title):
        """ Function to update subplot title
        
        # Update the title of the second subplot
        update_subplot_title(fig, row=1, col=2, new_title="Updated Title 2")

        # Display the updated figure
        fig


        """
        # Get the number of columns in the figure
        (n_row, n_col), (row_indicies, column_indicies) = cls.get_figure_subplot_indicies(fig)
        
        # Calculate the index of the subplot title annotation
        index = (row - 1) * n_col + (col - 1)

        # Check if the index is within the range of annotations
        if index < len(fig.layout.annotations):
            # Update the annotation text
            fig.layout.annotations[index].text = new_title
        else:
            print(f"No subplot at row {row}, col {col}")


    @classmethod
    def subplot_box_paper(cls, fig, row=1, col=1):
        """
        Usage:
            from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import PlotlyFigureContainer

            fig = deepcopy(new_fig)
            boxes_paper = [PlotlyFigureContainer.subplot_box_paper(fig, 1, c) for c in (1, 2, 3)]
            boxes_paper
            pixel_rects = [PlotlyFigureContainer.subplot_box_pixels(fig, 1, c, scale=1) for c in (1, 2, 3)]
            pixel_rects

        """
        sp = fig.get_subplot(row, col)  # SubplotXY
        x0, x1 = sp.xaxis.domain
        y0, y1 = sp.yaxis.domain
        return dict(x0=x0, x1=x1, y0=y0, y1=y1)  # plot-fraction rect


    @classmethod
    def subplot_box_pixels(cls, fig, row=1, col=1, scale: float = 1.0):
        """
        Usage:
            from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import PlotlyFigureContainer

            fig = deepcopy(new_fig)
            boxes_paper = [PlotlyFigureContainer.subplot_box_paper(fig, 1, c) for c in (1, 2, 3)]
            boxes_paper
            pixel_rects = [PlotlyFigureContainer.subplot_box_pixels(fig, 1, c, scale=1) for c in (1, 2, 3)]
            pixel_rects

        """
        layout = fig.layout
        W, H = layout.width, layout.height
        ml, mr = layout.margin.l or 0, layout.margin.r or 0
        mt, mb = layout.margin.t or 0, layout.margin.b or 0
        plot_w, plot_h = W - ml - mr, H - mt - mb

        box = cls.subplot_box_paper(fig, row, col)
        left   = ml + box["x0"] * plot_w
        right  = ml + box["x1"] * plot_w
        # PNG y grows downward:
        top    = mt + (1.0 - box["y1"]) * plot_h
        bottom = mt + (1.0 - box["y0"]) * plot_h

        return dict(
            # ltrb (PIL crop)
            left=left*scale, top=top*scale, right=right*scale, bottom=bottom*scale,
            # xywh (your crop_box convention)
            x=left*scale, y=top*scale,
            width=(right-left)*scale, height=(bottom-top)*scale,
        )


    @classmethod
    def shape_to_pixels(cls, shape, fig, scale: float = 1.0):
        """
        Usage:
            from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import PlotlyFigureContainer

            fig = deepcopy(new_fig)
            pixel_shapes = [PlotlyFigureContainer.shape_to_pixels(s, fig) for s in fig.layout.shapes]
            # pixel_shapes
            x_values = [v['x'] for v in pixel_shapes if (v['name'] is None) and (v['type'] == 'line')] ## list of the horizontal lines # [(80.0, 240.72), (257.12, 1542.88), (1559.28, 1720.0)]
            y_values = [v['y'] for v in pixel_shapes] ## list of the horizontal lines # [(80.0, 240.72), (257.12, 1542.88), (1559.28, 1720.0)]
            x_values
            y_values

        """
        def _subfn_margins(layout, default=dict(l=80, r=80, t=100, b=80)):
            m = layout.margin
            return {k: (default[k] if getattr(m, k) is None else getattr(m, k)) for k in "lrtb"}

        def _subfn_to_plot_fraction(val, ref: str, layout) -> float:
            """Map a shape coord + ref → plot-fraction in [~0,1] (full inner plot area)."""
            def _subfn_axis(layout, name: str):
                # name like 'x2', 'y2' -> layout.xaxis2 / layout.yaxis2
                key = ("xaxis" if name.startswith("x") else "yaxis") + name[1:]
                return layout[key]

            if ref == "paper":
                return float(val)

            if ref.endswith(" domain"):
                axis_id = ref.replace(" domain", "")          # 'x2' / 'y2'
                dom = _subfn_axis(layout, axis_id).domain
                return dom[0] + float(val) * (dom[1] - dom[0])

            # data ref: 'x', 'x2', 'y', 'y2', ...
            ax = _subfn_axis(layout, ref)
            r0, r1 = ax.range
            frac = (float(val) - r0) / (r1 - r0)              # linear axes
            dom = ax.domain
            return dom[0] + frac * (dom[1] - dom[0])

        def _subfn_xy_px(x, xref, y, yref, layout, scale, plot_w, plot_h):
            """ Captures: _subfn_to_plot_fraction
            """
            xf = _subfn_to_plot_fraction(x, xref, layout)
            yf = _subfn_to_plot_fraction(y, yref, layout)       # 0=bottom in Plotly
            px = m["l"] + xf * plot_w
            py = m["t"] + (1.0 - yf) * plot_h             # PNG y downward
            return px * scale, py * scale


        # BEGIN FUNCTION BODY ________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________ #
        full = fig.full_figure_for_development(warn=False)
        layout = full.layout
        W, H = layout.width, layout.height
        m = _subfn_margins(layout)
        plot_w, plot_h = W - m["l"] - m["r"], H - m["t"] - m["b"]

        xref, yref = shape.xref, shape.yref
        x0, y0 = _subfn_xy_px(shape.x0, xref, shape.y0, yref, layout=layout, scale=scale, plot_w=plot_w, plot_h=plot_h)
        x1, y1 = _subfn_xy_px(shape.x1, xref, shape.y1, yref, layout=layout, scale=scale, plot_w=plot_w, plot_h=plot_h)

        left, right = sorted([x0, x1])
        top, bottom = sorted([y0, y1])
        width = right - left
        height = bottom - top
        _out_dict = {"x": (left, right), "y": (bottom, top)}

        if shape.type == "rect":
            return {
                "name": shape.name,
                "type": "rect",
                "ltrb": (left, top, right, bottom),
                "xywh": (left, top, width, height),
                **_out_dict,
            }
        # line
        elif shape.type == 'line':
            return {
                "name": getattr(shape, "name", None),
                "type": "line",
                "p0": (x0, y0),
                "p1": (x1, y1),
                **_out_dict,
            }
        else:
            raise ValueError(f'Expected either a "line" or "rect" but got type: shape.type: "{shape.type}". shape: {shape}')

        return shape




@function_attributes(short_name=None, tags=['plotly', 'scatter'], input_requires=[], output_provides=[], uses=['PlotlyFigureContainer'], used_by=[], creation_date='2024-05-27 09:07', related_items=[])
def plotly_pre_post_delta_scatter(data_results_df: pd.DataFrame, data_context: Optional[IdentifyingContext]=None, out_scatter_fig=None, histogram_bins:int=25,
                                   common_plot_kwargs=None, px_scatter_kwargs=None,
                                   histogram_variable_name='P_Long', hist_kwargs=None,
                                   forced_range_y=[0.0, 1.0], time_delta_tuple=None, is_dark_mode: bool = True,
                                   figure_sup_huge_title_text: str=None, is_top_supertitle: bool = False, main_title: Optional[str]=None, figure_footer_text: Optional[str]=None, is_publication_ready_figure: bool=False,
                                   extant_figure=None, # an existing plotly figure
                                    curr_fig_width=1800, should_set_hist_same_magnitude_axes: bool = True, position_hist_bars_inside_data_range: bool = False,
                                    epoch_label_mode: str = 'none',
                                    **kwargs):
    """ Plots a scatter plot of a variable pre/post delta, with a histogram on each end corresponding to the pre/post delta distribution

    px_scatter_kwargs: only used if out_scatter_fig is None
    time_delta_tuple=(earliest_delta_aligned_t_start, t_delta, latest_delta_aligned_t_end)

    `curr_fig_width` is only used to get the properly sized annotations/titles
    `should_set_hist_same_magnitude_axes`: bool = True -- If True, the counts/magnitude axes of each histogram are set the the same limits (determined by the highest count amongst both of the hists) so they can be directly compared instead of auto-scaled.
    `position_hist_bars_inside_data_range`: bool = False -- If True, the entirety of the histogram's outermost bars have their outer edges aligned with 0.0 and 1.0 respectively, meaning no portion of this goes outside the (0.0, 1.0) range. Otherwise they are centered.
        ## NOTE: this option does NOT affect the counts at all, only the display/formatting of the bars.
    `epoch_label_mode`: str = 'none' -- no Long/Short text (default); 'annotation_above' draws readable labels above the scatter; 'vrect' keeps tiny inset labels.
    `background_data_results_df`: optional pre-predicate series drawn first as a grey low-opacity scatter+hists; `data_results_df` is the post-predicate foreground series.

    Usage:

        import plotly.io as pio
        template: str = 'plotly_dark' # set plotl template
        pio.templates.default = template
        from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import plotly_pre_post_delta_scatter


        histogram_bins: int = 25

        new_laps_fig = plotly_pre_post_delta_scatter(data_results_df=deepcopy(all_sessions_laps_df), out_scatter_fig=fig_laps, histogram_bins=histogram_bins, px_scatter_kwargs = dict(title='Laps'))
        new_laps_fig

    """
    import plotly.subplots as sp
    import plotly.express as px
    import plotly.graph_objs as go
    import contextlib  # For contextlib.nullcontext()

    data_results_df = data_results_df.copy()
    use_latex_labels: bool = False
    debug_print = kwargs.get('debug_print', False)
    epoch_text_labels_kwargs = kwargs.pop('epoch_text_labels_kwargs', None)
    background_data_results_df = kwargs.pop('background_data_results_df', None)
    # Darker secondary grey for excluded/background overlay series (was rgb(170,170,170) @ ~0.45). Ultra-low marker.opacity + tiny pub sizes get dropped by Kaleido SVG export.
    background_scatter_opacity: float = float(kwargs.pop('background_scatter_opacity', 0.45))
    background_hist_opacity: float = float(kwargs.pop('background_hist_opacity', 0.45))
    _PRE_PREDICATE_BG_COLOR: str = 'rgb(100,100,100)'
    _PRE_PREDICATE_BG_LEGENDGROUP: str = '__pre_predicate_bg__'
    
    if use_latex_labels:
        # Match Figure 2 publication xticklabels (`PaperFigureTwo._apply_publication_grouped_xticklabels`: pre-$\Delta$ / post-$\Delta$)
        pre_delta_label: str = r'$\text{pre-}\Delta$'
        post_delta_label: str = r'$\text{post-}\Delta$'
    else:
        pre_delta_label: str = 'pre-Δ'
        post_delta_label: str = 'post-Δ'

    # figure_context_dict ________________________________________________________________________________________________ #
    if data_context is None:
        data_context = IdentifyingContext() ## empty context
        
    data_context = data_context.adding_context_if_missing(variable_name=histogram_variable_name)
    
    figure_context_dict = {'histogram_variable_name': histogram_variable_name}

    # unique_sessions = data_results_df['session_name'].unique()
    # num_unique_sessions: int = data_results_df['session_name'].nunique(dropna=True) # number of unique sessions, ignoring the NA entries
    if 'session_name' in data_results_df.columns:
        num_unique_sessions: int = data_results_df['session_name'].nunique(dropna=True)
    else:
        num_unique_sessions: int = 1

    data_context = data_context.adding_context_if_missing(num_sessions=num_unique_sessions)        
    figure_context_dict['num_unique_sessions'] = num_unique_sessions

    dataframe_name = data_context.to_dict().get('dataframe_name', None) ## TODO: dataframe_name
    
    
    ## Extract the unique time bin sizes:
    num_unique_time_bin_sizes: int = data_results_df.time_bin_size.nunique(dropna=True)
    unique_time_bin_sizes: NDArray = np.unique(data_results_df.time_bin_size.to_numpy())
    if debug_print:
        print(f'num_unique_sessions: {num_unique_sessions}, num_unique_time_bins: {num_unique_time_bin_sizes}')
    if num_unique_time_bin_sizes == 1:
        assert len(unique_time_bin_sizes) == 1
        figure_context_dict['t_bin_size'] = unique_time_bin_sizes[0]
    else:
        figure_context_dict['n_unique_t_bin_sizes'] = num_unique_time_bin_sizes

    ## Initialize the plotting kwargs as needed if empty:
    if hist_kwargs is None:
        hist_kwargs = {}

    if px_scatter_kwargs is None:
        px_scatter_kwargs = {}
        
    if common_plot_kwargs is None:
        common_plot_kwargs = {}
        


    if num_unique_time_bin_sizes > 1:
        figure_context_dict['n_tbin'] = num_unique_time_bin_sizes
                
    # f"Across Sessions ({num_unique_sessions} Sessions) - {num_unique_time_bins} Time Bin Sizes"
    if (main_title is None) and (not is_publication_ready_figure):
        # main_title: str = f"Across Sessions ({num_unique_sessions} Sessions) - {num_unique_time_bins} Time Bin Sizes"
        if num_unique_sessions == 1:
            # print(f'single-session mode')
            main_title: str = f"Session {px_scatter_kwargs.get('title', 'UNKNOWN')}"
        else:
            main_title: str = f"Across Sessions {px_scatter_kwargs.get('title', 'UNKNOWN')} ({num_unique_sessions} Sessions)"

        if num_unique_time_bin_sizes > 1:
            main_title = main_title + f" - {num_unique_time_bin_sizes} Time Bin Sizes"
            # figure_context_dict['n_tbin'] = num_unique_time_bin_sizes
        elif num_unique_time_bin_sizes == 1:
            time_bin_size: float = unique_time_bin_sizes[0]
            main_title = main_title + f" - time bin size: {time_bin_size} sec"
        else:
            main_title = main_title + f" - ERR: <No Entries in DataFrame>"
            

    if main_title:
        figure_context_dict['title'] = main_title

    if debug_print:
        print(f'num_unique_sessions: {num_unique_sessions}, num_unique_time_bins: {num_unique_time_bin_sizes}')

    hist_kwargs = dict(opacity=0.5, range_y=[0.0, 1.0], nbins=histogram_bins, barmode='overlay') | hist_kwargs

    def _subfn_build_categorical_color_kwargs(shared_color_key: str):
        """ captures: data_results_df, 
        
        kwargs_update_dict = _subfn_build_categorical_color_kwargs(shared_color_key=shared_color_key)
        common_plot_kwargs.update(kwargs_update_dict)
        """
        ## duplicate the `shared_color_key` column by adding the "_col_" prefix
        categorical_color_shared_color_key: str = f"_col_{shared_color_key}"
        if debug_print:
            print(f'categorical_color_shared_color_key: "{categorical_color_shared_color_key}"')
        # data_results_df[shared_color_key].dtype != str:
        data_results_df[categorical_color_shared_color_key] = deepcopy(data_results_df[shared_color_key])
        # data_results_df[categorical_color_shared_color_key] = data_results_df[categorical_color_shared_color_key].map(lambda x: f'{x:.3f}').astype(str) # string type
        # category_orders = {shared_color_key: [f'{v:.3f}' for v in sorted(data_results_df[categorical_color_shared_color_key].astype(float).unique())]} # should this be `categorical_color_shared_color_key` or `shared_color_key`
        data_results_df[categorical_color_shared_color_key] = data_results_df[categorical_color_shared_color_key].map(lambda x: f'{x}').astype(str) # string type
        try:
            category_orders = {shared_color_key: [f'{v}' for v in sorted(data_results_df[categorical_color_shared_color_key].astype(float).unique())]} # should this be `categorical_color_shared_color_key` or `shared_color_key`
        except ValueError as e:
            # "ValueError: could not convert string to float: 'kdiba_gor01_one_2006-6-08_14-26-15'"
            category_orders = {shared_color_key: sorted(data_results_df[categorical_color_shared_color_key].unique())} # use the raw sorted strings        
        except Exception as e:
            raise
        
        # color_sequence = px.colors.qualitative.Plotly # `color_discrete_sequence`
        # Get the original colors and remove red and blue
        # color_sequence = [color for color in px.colors.qualitative.Plotly if color not in ['#636EFA', '#EF553B']]
        color_sequence = px.colors.qualitative.Plotly[3:]

        # color_sequence = px.colors.color_continuous_scale() # `color_continuous_scale`
        kwargs_update_dict = dict(category_orders=category_orders, color_discrete_sequence=color_sequence,
                                    # color=shared_color_key,
                                    color=categorical_color_shared_color_key, ## override color to be `categorical_color_shared_color_key` instead of `shared_color_key`
                                    )
        return kwargs_update_dict
    


    # Build legends: _____________________________________________________________________________________________________ #
    if 'color' in common_plot_kwargs:
        ## have color
        if ('color' not in hist_kwargs):
            hist_kwargs['color'] = common_plot_kwargs['color']
        else:
            is_different: bool = (hist_kwargs['color'] != common_plot_kwargs['color'])
            if is_different:
                print(f"WARNING: is_different: common_plot_kwargs['color']: {common_plot_kwargs['color']}, hist_kwargs['color']: {hist_kwargs['color']}")
        if ('color' not in px_scatter_kwargs):
            px_scatter_kwargs['color'] = common_plot_kwargs['color']
        else:
            is_different: bool = (px_scatter_kwargs['color'] != common_plot_kwargs['color'])
            if is_different:
                print(f"WARNING: is_different: common_plot_kwargs['color']: {common_plot_kwargs['color']}, px_scatter_kwargs['color']: {px_scatter_kwargs['color']}")   


    if (('color' in hist_kwargs) and ('color' in px_scatter_kwargs)):
        if (hist_kwargs['color'] == px_scatter_kwargs['color']):
            # if the value is the same
            shared_color_key: str = hist_kwargs.pop('color')
            del px_scatter_kwargs['color'] # remove from px_scatter_kwargs too
            ## add to shared instead
            # Categorical 'time_bin_size' as color _______________________________________________________________________________ #
            if debug_print:
                print(f'shared_color_key: "{shared_color_key}"')

            # 'color_discrete_sequence'
            # Always ensure categorical helper runs to create the duplicated _col_<key> even if a color sequence was provided
            a_kwargs_update_dict = _subfn_build_categorical_color_kwargs(shared_color_key=shared_color_key)
            if 'color_discrete_sequence' in common_plot_kwargs:
                print(f'already have common_plot_kwargs["color_discrete_sequence"]: {common_plot_kwargs["color_discrete_sequence"]}, will not override!')
                # Preserve existing sequence, but still use returned category_orders and color column mapping
                a_kwargs_update_dict.pop('color_discrete_sequence', None)
            common_plot_kwargs.update(a_kwargs_update_dict)
            
            # shared_color_key: 'time_bin_size'
            

    # Facet rows: PX `facet_row` cannot survive being copied into a fixed 1x3 host figure, so split here and grow the grid.
    _facet_px_keys = ('facet_row', 'facet_col', 'facet_row_spacing', 'facet_col_spacing', 'facet_col_wrap')
    px_scatter_kwargs = dict(px_scatter_kwargs)
    hist_kwargs = dict(hist_kwargs)
    common_plot_kwargs = dict(common_plot_kwargs)
    facet_row_col: Optional[str] = px_scatter_kwargs.get('facet_row', None) or hist_kwargs.get('facet_row', None) or common_plot_kwargs.get('facet_row', None)
    for _facet_kwargs_dict in (px_scatter_kwargs, hist_kwargs, common_plot_kwargs):
        for _facet_key in _facet_px_keys:
            _facet_kwargs_dict.pop(_facet_key, None)
        ## END for _facet_key in _facet_px_keys...
    ## END for _facet_kwargs_dict in (px_scatter_kwargs, hist_kwargs, common_plot_kwargs)...

    facet_values: Optional[List] = None
    n_facet_rows: int = 1
    facet_row_titles: Optional[List[str]] = None
    if facet_row_col is not None:
        if facet_row_col not in data_results_df.columns:
            raise KeyError(f'facet_row={facet_row_col!r} is not in data_results_df.columns')
        _facet_series_list = [data_results_df[facet_row_col]]
        if (background_data_results_df is not None) and (facet_row_col in background_data_results_df.columns):
            _facet_series_list.append(background_data_results_df[facet_row_col])
        _facet_unique = pd.unique(pd.concat(_facet_series_list, ignore_index=True).dropna())
        facet_values = sorted(_facet_unique, key=lambda v: str(v))
        n_facet_rows = max(len(facet_values), 1)
        facet_row_titles = [str(v) for v in facet_values] if (n_facet_rows > 1) else None
        if n_facet_rows == 1:
            facet_values = None
            facet_row_col = None
    ## END if facet_row_col is not None...

    # get the pre-delta epochs
    pre_delta_df = data_results_df[data_results_df['delta_aligned_start_t'] <= 0]
    post_delta_df = data_results_df[data_results_df['delta_aligned_start_t'] > 0]
    
    # ==================================================================================================================== #
    # Build Figure                                                                                                         #
    # ==================================================================================================================== #
    # creating subplots
    fig, did_create_new_figure = PlotlyFigureContainer._helper_build_pre_post_delta_figure_if_needed(extant_figure=extant_figure, use_latex_labels=use_latex_labels, main_title=main_title, n_rows=n_facet_rows, row_titles=facet_row_titles)

    if not did_create_new_figure:
        ## need to update properties of the existing figure:
        if n_facet_rows == 1:
            PlotlyFigureContainer.update_subplot_title(fig, row=1, col=2, new_title=main_title) ## update the `main_title`
        else:
            for a_row_i, a_row_title in enumerate(facet_row_titles, start=1):
                PlotlyFigureContainer.update_subplot_title(fig, row=a_row_i, col=2, new_title=a_row_title)
            ## END for a_row_i, a_row_title in enumerate(facet_row_titles, start=1)...
        # fig.layout.annotations = [] ## clear initial annotations
        fig.layout.annotations = fig.layout.annotations[:(3 * n_facet_rows)] # keep subplot titles
        fig.layout.shapes = []
        fig.data = [] ## clear all data/traces
        
        # fig.update_layout(
        #     annotations=[],
        #     shapes=[],            
        # )
        # PlotlyFigureContainer.clear_subplot(fig=fig, row=1, col=1)
        # PlotlyFigureContainer.clear_subplot(fig=fig, row=1, col=2)
        # PlotlyFigureContainer.clear_subplot(fig=fig, row=1, col=3)


    ## use `did_create_new_figure` to prevent duplicate traces in legend:
    legend_entries = [trace.name for trace in fig.data if trace.showlegend]
    # legend_entries = list(set([trace.legendgroup for trace in fig.data if trace.showlegend]))
    already_added_legend_entries = set(legend_entries)
    
    # already_added_legend_entries = set()  # Keep track of trace names that are already added
    # print(f'already_added_legend_entries: {already_added_legend_entries}')
    
    # Shared hist count magnitude: horizontal hist (y=variable) puts # Events (or density) on x — share that x-range only.
    # Does not touch figure y-limits (those stay at the existing update_yaxes(... [-0.05, 1.05] ...) below).
    hist_count_max: Optional[float] = None
    _histnorm = hist_kwargs.get('histnorm', None) or common_plot_kwargs.get('histnorm', None)
    if should_set_hist_same_magnitude_axes:
        _hist_range_y = hist_kwargs.get('range_y', forced_range_y) or [0.0, 1.0]
        _hist_nbins: int = int(hist_kwargs.get('nbins', histogram_bins))
        _hist_count_bin_edges = np.linspace(float(_hist_range_y[0]), float(_hist_range_y[1]), _hist_nbins + 1)

        def _subfn_horizontal_hist_count_max(a_trace) -> float:
            """Max bar magnitude for a horizontal Histogram trace.

            When `histnorm` is set, use plotted bar heights on `x` (density/probability).
            Otherwise recompute raw counts from `y` values.
            """
            if _histnorm:
                x_vals = np.asarray(a_trace.x, dtype=float)
                x_vals = x_vals[np.isfinite(x_vals)]
                if x_vals.size == 0:
                    return 0.0
                return float(np.max(x_vals))
            y_vals = np.asarray(a_trace.y, dtype=float)
            y_vals = y_vals[np.isfinite(y_vals)]
            if y_vals.size == 0:
                return 0.0
            counts, _ = np.histogram(y_vals, bins=_hist_count_bin_edges)
            return float(np.max(counts)) if counts.size > 0 else 0.0
    else:
        def _subfn_horizontal_hist_count_max(a_trace) -> float:
            return 0.0


    def _subfn_update_hist_count_max(a_trace) -> None:
        nonlocal hist_count_max
        if not should_set_hist_same_magnitude_axes:
            return
        a_count_max: float = _subfn_horizontal_hist_count_max(a_trace)
        if (hist_count_max is None) or (a_count_max > hist_count_max):
            hist_count_max = a_count_max


    def _subfn_update_hist_count_max_from_df(hist_df: pd.DataFrame) -> None:
        """Use row values (not trace state) so shared x-ranges stay correct with bg+fg histogram layers."""
        nonlocal hist_count_max
        if (not should_set_hist_same_magnitude_axes) or _histnorm or (len(hist_df) == 0):
            return
        y_vals = pd.to_numeric(hist_df[histogram_variable_name], errors='coerce').to_numpy(dtype=float)
        y_vals = y_vals[np.isfinite(y_vals)]
        if y_vals.size == 0:
            return
        counts, _ = np.histogram(y_vals, bins=_hist_count_bin_edges)
        if counts.size == 0:
            return
        a_count_max: float = float(np.max(counts))
        if (hist_count_max is None) or (a_count_max > hist_count_max):
            hist_count_max = a_count_max


    def _subfn_px_histogram_kwargs(layer_common_plot_kwargs: Dict, layer_hist_kwargs: Dict) -> Dict:
        """`barmode` is layout-only; drop it before px.histogram."""
        merged_px_hist_kwargs = dict(layer_common_plot_kwargs) | dict(layer_hist_kwargs)
        merged_px_hist_kwargs.pop('barmode', None)
        return merged_px_hist_kwargs


    def _subfn_px_facet_category_orders(layer_common_plot_kwargs: Dict, layer_hist_or_scatter_kwargs: Dict) -> Dict:
        """Keep existing PX category_orders and pin facet_row to the host subplot order."""
        merged_orders = dict(layer_common_plot_kwargs.get('category_orders') or {})
        merged_orders.update(dict(layer_hist_or_scatter_kwargs.get('category_orders') or {}))
        if facet_values is not None:
            merged_orders[facet_row_col] = list(facet_values)
        return merged_orders
    ## END def _subfn_px_facet_category_orders...


    def _subfn_host_row_from_px_facet_trace(a_trace) -> int:
        """Map a PX facet_row trace onto the host  N×3 grid. PX puts category_orders[0] on the top row."""
        if facet_values is None:
            return 1
        axis_id: str = str(getattr(a_trace, 'yaxis', None) or 'y')
        axis_digits: str = ''.join(ch for ch in axis_id if ch.isdigit())
        axis_index: int = int(axis_digits) if axis_digits else 1
        return (n_facet_rows - axis_index + 1)
    ## END def _subfn_host_row_from_px_facet_trace...


    def _subfn_add_pre_scatter_post_layers(layer_df: pd.DataFrame, *, layer_common_plot_kwargs: Dict, layer_hist_kwargs: Dict, layer_px_scatter_kwargs: Optional[Dict],
                                           scatter_opacity: float, is_background: bool = False, layer_out_scatter_fig=None, row: int = 1) -> None:
        """Add pre-Δ hist, scatter, and post-Δ hist for one data layer. Background traces are greyed, no legend/hover."""
        layer_df = layer_df.copy()
        if len(layer_df) == 0:
            return
        layer_pre_delta_df = layer_df[layer_df['delta_aligned_start_t'] <= 0]
        layer_post_delta_df = layer_df[layer_df['delta_aligned_start_t'] > 0]
        use_px_facet_row: bool = (facet_values is not None)
        px_facet_kwargs: Dict = {}
        if use_px_facet_row:
            px_facet_kwargs = dict(facet_row=facet_row_col, category_orders=_subfn_px_facet_category_orders(layer_common_plot_kwargs, layer_hist_kwargs))
        pending_traces = []
        pending_rows = []
        pending_cols = []

        def _subfn_queue_layer_trace(a_trace, a_row: int, a_col: int, *, trace_name_prefix: str) -> None:
            if is_background:
                a_trace.name = trace_name_prefix
            else:
                PlotlyFigureContainer.add_trace_with_legend_handling(fig=fig, trace=a_trace, row=a_row, col=a_col, already_added_legend_entries=already_added_legend_entries, trace_name_prefix=trace_name_prefix, add_to_figure=False)
            pending_traces.append(a_trace)
            pending_rows.append(a_row)
            pending_cols.append(a_col)
        ## END def _subfn_queue_layer_trace...

        def _subfn_finalize_layer_trace(a_trace, *, hist_opacity: Optional[float] = None, hist_panel: Optional[str] = None):
            trace_type: str = getattr(a_trace, 'type', None) or ''
            if (hist_panel is not None) and (trace_type == 'histogram'):
                # Plotly defaults all marginal hists to bingroup='y', which merges pre/post panels when bg+fg layers are both present.
                if is_background:
                    a_trace.bingroup = f'{_PRE_PREDICATE_BG_LEGENDGROUP}_{hist_panel}'
                else:
                    a_trace.bingroup = f'__fg_hist__{hist_panel}'
            if is_background:
                a_trace.showlegend = False
                a_trace.legendgroup = _PRE_PREDICATE_BG_LEGENDGROUP
                a_trace.hoverinfo = 'skip'
                if hist_opacity is not None:
                    a_trace.opacity = hist_opacity
                # Force solid grey on marker (px color_discrete_sequence alone is unreliable under Kaleido for tiny pub markers)
                a_trace.marker.color = _PRE_PREDICATE_BG_COLOR
                a_trace.marker.line = dict(width=0)
            ## END if is_background...


        # Pre-Delta Histogram
        trace_name_prefix: str = f'{_PRE_PREDICATE_BG_LEGENDGROUP}_pre_hist' if is_background else ''
        _subfn_update_hist_count_max_from_df(layer_pre_delta_df)
        _pre_hist_px_kwargs = _subfn_px_histogram_kwargs(layer_common_plot_kwargs, layer_hist_kwargs) | px_facet_kwargs
        _tmp_pre_delta_fig = px.histogram(layer_pre_delta_df, y=histogram_variable_name, **_pre_hist_px_kwargs, title=pre_delta_label)
        for a_trace in _tmp_pre_delta_fig.data:
            a_row: int = _subfn_host_row_from_px_facet_trace(a_trace) if use_px_facet_row else row
            if position_hist_bars_inside_data_range:
                a_trace.ybins.start = 0.0
                a_trace.ybins.end = 1.0
                a_trace.ybins.size = 1.0 / float(histogram_bins)
            _subfn_finalize_layer_trace(a_trace, hist_opacity=background_hist_opacity if is_background else None, hist_panel='pre')
            _subfn_queue_layer_trace(a_trace, a_row, 1, trace_name_prefix=trace_name_prefix)
            _subfn_update_hist_count_max(a_trace)
        ## END for a_trace in _tmp_pre_delta_fig.data...

        # Scatter Plot
        trace_name_prefix = f'{_PRE_PREDICATE_BG_LEGENDGROUP}_scatter' if is_background else 'trace_scatter'
        if (not is_background) and (layer_out_scatter_fig is not None):
            _tmp_scatter_fig = layer_out_scatter_fig
        else:
            assert layer_px_scatter_kwargs is not None
            _scatter_px_kwargs = dict(layer_common_plot_kwargs | layer_px_scatter_kwargs)
            if use_px_facet_row:
                _scatter_px_kwargs['facet_row'] = facet_row_col
                _scatter_px_kwargs['category_orders'] = _subfn_px_facet_category_orders(layer_common_plot_kwargs, layer_px_scatter_kwargs or {})
            _tmp_scatter_fig = px.scatter(layer_df, **_scatter_px_kwargs)
        for a_trace in _tmp_scatter_fig.data:
            a_row: int = _subfn_host_row_from_px_facet_trace(a_trace) if use_px_facet_row else row
            a_trace.marker.line.width = 0
            a_trace.marker.opacity = scatter_opacity
            _subfn_finalize_layer_trace(a_trace)
            if is_background:
                # Prefer fill-opacity over ultra-low marker.opacity so Kaleido keeps grey points in SVG
                a_trace.marker.opacity = 1.0
                a_trace.opacity = scatter_opacity
            _subfn_queue_layer_trace(a_trace, a_row, 2, trace_name_prefix=trace_name_prefix)
        ## END for a_trace in _tmp_scatter_fig.data...

        # Post-Delta Histogram
        #TODO 2025-07-03 21:42: - [X] plotly histogram for data strictly between 0.0-1.0 has its outermost bins from -[0.5-0.5], ... [0.95, 1.05]. How can I fix this?
        #TODO 2026-09-24 10:55: - [X] Does this affect the actual counts or just the display of the bars? There's fixed 11 bins in the hist, and the data can only possibly take on values from (0.0, 1.0) so the ranges
            # ((-0.5, 0.0) and (1.0, 1.05) are guaranteed to have no points in them. Does the above binning artificially reduce the counts in these extrema bins by only allowing for half the possible points?
                ### CONCLUSION: No, this doesn't affect the actual counts, that comes from above.
        trace_name_prefix = f'{_PRE_PREDICATE_BG_LEGENDGROUP}_post_hist' if is_background else 'trace_post_delta_hist'
        _subfn_update_hist_count_max_from_df(layer_post_delta_df)
        _post_hist_px_kwargs = _subfn_px_histogram_kwargs(layer_common_plot_kwargs, layer_hist_kwargs) | px_facet_kwargs
        _tmp_post_delta_fig = px.histogram(layer_post_delta_df, y=histogram_variable_name, **_post_hist_px_kwargs, title=post_delta_label)
        for a_trace in _tmp_post_delta_fig.data:
            a_row: int = _subfn_host_row_from_px_facet_trace(a_trace) if use_px_facet_row else row
            if position_hist_bars_inside_data_range:
                a_trace.ybins.start = 0.0
                a_trace.ybins.end = 1.0
                a_trace.ybins.size = 1.0 / float(histogram_bins)
            _subfn_finalize_layer_trace(a_trace, hist_opacity=background_hist_opacity if is_background else None, hist_panel='post')
            _subfn_queue_layer_trace(a_trace, a_row, 3, trace_name_prefix=trace_name_prefix)
            _subfn_update_hist_count_max(a_trace)
        ## END for a_trace in _tmp_post_delta_fig.data...

        if len(pending_traces) > 0:
            fig.add_traces(pending_traces, rows=pending_rows, cols=pending_cols)
    ## END def _subfn_add_pre_scatter_post_layers...


    def _subfn_add_pre_scatter_post_layers_maybe_faceted(layer_df: pd.DataFrame, **layer_kwargs) -> None:
        """Draw one hist/scatter/hist layer, optionally split onto `facet_row` subplot rows."""
        _subfn_add_pre_scatter_post_layers(layer_df, **layer_kwargs)
    ## END def _subfn_add_pre_scatter_post_layers_maybe_faceted...


    # Optional grey low-opacity pre-predicate series drawn first; foreground is post-predicate
    should_draw_background: bool = False
    if background_data_results_df is not None:
        background_data_results_df = background_data_results_df.copy()
        fg_index = data_results_df.index
        bg_index = background_data_results_df.index
        should_draw_background = (len(background_data_results_df) != len(data_results_df)) or (not fg_index.equals(bg_index))
    ## END if background_data_results_df is not None...

    if should_draw_background:
        bg_df = background_data_results_df
        bg_df['_pre_predicate_layer'] = 'background'
        # Ensure required size column exists when foreground scatter used it
        if ('size' in (px_scatter_kwargs or {})) and ((px_scatter_kwargs or {}).get('size') not in bg_df.columns):
            size_col = px_scatter_kwargs['size']
            if size_col in data_results_df.columns:
                bg_df[size_col] = data_results_df[size_col].iloc[0] if len(data_results_df) > 0 else 1.0
            else:
                bg_df[size_col] = 1.0
        bg_common_plot_kwargs = dict(color='_pre_predicate_layer', color_discrete_sequence=[_PRE_PREDICATE_BG_COLOR], category_orders={'_pre_predicate_layer': ['background']})
        bg_hist_kwargs = dict(hist_kwargs) | dict(opacity=background_hist_opacity, color='_pre_predicate_layer', color_discrete_sequence=[_PRE_PREDICATE_BG_COLOR])
        bg_px_scatter_kwargs = dict(px_scatter_kwargs or {})
        # Drop foreground color/hover mappings so background stays single grey non-interactive series
        for _drop_key in ('color', 'color_discrete_sequence', 'color_discrete_map', 'category_orders', 'custom_data', 'hover_data', 'hover_name'):
            bg_px_scatter_kwargs.pop(_drop_key, None)
        bg_px_scatter_kwargs = bg_px_scatter_kwargs | dict(color='_pre_predicate_layer', color_discrete_sequence=[_PRE_PREDICATE_BG_COLOR], category_orders={'_pre_predicate_layer': ['background']})
        # Ensure required x/y present
        if 'x' not in bg_px_scatter_kwargs:
            bg_px_scatter_kwargs['x'] = 'delta_aligned_start_t'
        if 'y' not in bg_px_scatter_kwargs:
            bg_px_scatter_kwargs['y'] = histogram_variable_name
        _subfn_add_pre_scatter_post_layers_maybe_faceted(bg_df, layer_common_plot_kwargs=bg_common_plot_kwargs, layer_hist_kwargs=bg_hist_kwargs, layer_px_scatter_kwargs=bg_px_scatter_kwargs,
                                           scatter_opacity=background_scatter_opacity, is_background=True, layer_out_scatter_fig=None)
    ## END if should_draw_background...

    # Foreground (filtered) layer
    _subfn_add_pre_scatter_post_layers_maybe_faceted(data_results_df, layer_common_plot_kwargs=common_plot_kwargs, layer_hist_kwargs=hist_kwargs, layer_px_scatter_kwargs=px_scatter_kwargs,
                                       scatter_opacity=0.5, is_background=False, layer_out_scatter_fig=out_scatter_fig)

    # Update layouts and axes
    if forced_range_y is not None:
        fig.update_layout(yaxis=dict(range=forced_range_y))
    _active_barmode = hist_kwargs.get('barmode', 'overlay')
    fig.update_layout(yaxis=dict(range=forced_range_y), barmode=_active_barmode)

    # fig = fig.update_yaxes(col=1, range=[-0.05, 1.05])
    # fig = fig.update_yaxes(col=3, range=[-0.05, 1.05])
    # # df_filter.figure_widget = df_filter.figure_widget.update_yaxes(col=2, range=[0.0, 1.0])
    # fig = fig.update_yaxes(col=2, range=[0.0, 5.0])

    if should_set_hist_same_magnitude_axes:
        # Shared # Events / density (x) range for both horizontal histograms — leave scatter time axis (col=2) alone
        if (hist_count_max is not None) and (hist_count_max > 0):
            # Nice-ceil the midpoint (dense 1–10 steps), then max = 2*mid so ticks [0, mid, max] stay tight
            # and round (e.g. 10500 → mid 6000 → [0, 6000, 12000], not [0, 10k, 20k]).
            # For density/probability histnorm values (<~10), keep float mids so axes are not forced to integers.
            _mid_raw = float(hist_count_max) / 2.0
            _exp = int(np.floor(np.log10(max(_mid_raw, 1e-12))))
            nice_hist_count_mid: Optional[float] = None
            for _e in (_exp, _exp + 1):
                for _candidate in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
                    _mid = float(_candidate * (10 ** _e))
                    if (not _histnorm) and (_mid >= 1.0):
                        _mid = float(int(np.round(_mid)))
                    if (2 * _mid) >= hist_count_max:
                        nice_hist_count_mid = _mid
                        break
                ## END for _candidate in (1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)...
                if nice_hist_count_mid is not None:
                    break
            ## END for _e in (_exp, _exp + 1)...

            if nice_hist_count_mid is None:
                nice_hist_count_mid = float(np.ceil(_mid_raw)) if (not _histnorm) else float(_mid_raw)
            nice_hist_count_max: float = float(2 * nice_hist_count_mid)
            shared_hist_x_range = [0, nice_hist_count_max]
            hist_count_tickvals = [0, nice_hist_count_mid, nice_hist_count_max]
            if debug_print:
                print(f'should_set_hist_same_magnitude_axes: True, shared hist count (x) range: {shared_hist_x_range} (raw max={hist_count_max})')
            # tickangle = 0 ## horizontal
            tickangle = -45
            # tickangle = 90

            # fig.update_xaxes(range=shared_hist_x_range, autorange=False, tickmode='array', tickvals=hist_count_tickvals, tickangle=tickangle, row=1, col=1) ## normal left hist orientation
            # Left: FLIPPED ORIENTATION, max on outside, 0 next to scatter (avoids max vs -2000 collision)
            fig.update_xaxes(range=[nice_hist_count_max, 0], autorange=False, tickmode='array', tickvals=hist_count_tickvals, tickangle=tickangle, ticks='outside', ticklen=5, tickwidth=1, col=1)
            # Right: unchanged orientation
            fig.update_xaxes(range=shared_hist_x_range, autorange=False, tickmode='array', tickvals=hist_count_tickvals, tickangle=tickangle, ticks='outside', ticklen=5, tickwidth=1, col=3)


    # Add epoch shapes if provided
    if time_delta_tuple is not None:
        assert len(time_delta_tuple) == 3
        earliest_delta_aligned_t_start, t_delta, latest_delta_aligned_t_end = time_delta_tuple
        delta_relative_t_start, delta_relative_t_delta, delta_relative_t_end = (
            np.array([earliest_delta_aligned_t_start, t_delta, latest_delta_aligned_t_end]) - t_delta
        )
        _extras_output_dict = plotly_helper_add_epoch_shapes(
            fig, scatter_column_index=2, t_start=delta_relative_t_start,
            t_split=delta_relative_t_delta, t_end=delta_relative_t_end, is_dark_mode=is_dark_mode,
            epoch_text_labels_kwargs=epoch_text_labels_kwargs, epoch_label_mode=epoch_label_mode, total_rows=n_facet_rows,
        )
        # Pin scatter x to the same bounds as the epoch vrects (avoids white flanks from autorange/stale range)
        fig.update_xaxes(range=[delta_relative_t_start, delta_relative_t_end], autorange=False, col=2)
    else:
        _extras_output_dict = {}

    # Set Figure Metadata
    figure_context = IdentifyingContext(**figure_context_dict)
    figure_context = figure_context.adding_context_if_missing(
        **data_context.get_subset(subset_includelist=['epochs_name', 'data_grain']).to_dict(),
        plot_type='scatter+hist', comparison='pre-post-delta', variable_name=histogram_variable_name
    )
    preferred_filename: str = sanitize_filename_for_Windows(figure_context.get_subset(subset_excludelist=[]).get_description())
    fig.update_layout(meta={'figure_context': figure_context.to_dict(), 'preferred_filename': preferred_filename})

    # Build Legend and Titles
    legend_title_text = kwargs.get('legend_title_text', None)
    if legend_title_text is None:
        legend_key: str = common_plot_kwargs.get('color', None)
        legend_title_text = legend_key.removeprefix('_col_') if legend_key else None

    if legend_title_text is not None:
        fig.update_layout(legend_title_text=legend_title_text)

    fig.update_layout(
        legend=dict(
            itemsizing='constant',
            traceorder='grouped',
        ),
    )

    data_grain = data_context.to_dict().get('data_grain', None)
    _histnorm_for_title = hist_kwargs.get('histnorm', None) or common_plot_kwargs.get('histnorm', None)
    if _histnorm_for_title:
        # Density / probability / percent modes: relative magnitude, not raw counts (Figure S3)
        hist_count_axis_title: str = "% t_bins" if (data_grain == 'per_time_bin') else "% Events"
    else:
        hist_count_axis_title: str = "# t_bins" if (data_grain == 'per_time_bin') else "# Events"
    fig.update_xaxes(title_text=hist_count_axis_title, col=1)
    fig.update_xaxes(title_text="Delta-aligned Event Time (seconds)", col=2)
    fig.update_xaxes(title_text=hist_count_axis_title, col=3)

    ## #TODO 2024-11-18 08:52: - [ ] Needs updated based on the plotted variable name:
    fig.update_yaxes(
        title_text="Probability of Short Track", row=1, col=1, range=[0, 1],
        autorange=False, fixedrange=True
    )
    

    ## Override y-axis for whole row
    fig.update_yaxes(range=[-0.05, 1.05], autorange=False, fixedrange=True)
    ## Pre/post histograms: y tick labels were already drawn; add the matching outside tick marks (same style as the hist count x-axes).
    fig.update_yaxes(ticks='outside', ticklen=5, tickwidth=1, col=1)
    fig.update_yaxes(ticks='outside', ticklen=5, tickwidth=1, col=3)

    if n_facet_rows > 1:
        _facet_row_height_px: int = 180
        fig.update_layout(height=max(int(fig.layout.height or 0), n_facet_rows * _facet_row_height_px))
    
    
    # fig.update_yaxes(
    #     title_text="Probability of Short Track", row=1, col=0, range=[0, 1],
    #     autorange=False, fixedrange=True
    # )

    # fig.update_yaxes(
    #     title_text="Probability of Short Track", row=1, col=2, range=[0, 1],
    #     autorange=False, fixedrange=True
    # )


    # Add super title if provided
    if figure_sup_huge_title_text is not None:
        if is_top_supertitle:
            fig.update_layout(
                margin=dict(l=80, r=80, t=100, b=(80-10)),
            )
            # fig.update_annotations
            ## #TODO 2024-11-18 08:52: - [ ] update instead of add
            # fig.update_annotations
            
            fig.add_annotation(
                text=figure_sup_huge_title_text,
                x=0.11, y=1.25,
                xref="paper", yref="paper",
                showarrow=False,
                font=dict(size=40),
                xanchor='left', yanchor='top',
                name='figure_sup_huge_title_text_annotation',
            )
        else:
            # Horizontal (Left Edge) Supertitle __________________________________________________________________________________________________________________________________________________________________________________________________________________________________________________ #
            suptitle_kwarg_fig_width_dict = {
                1080: {'annotation_kwargs': dict(x=-0.11,), 'line_x_pos': -0.078},
                1800: {'annotation_kwargs': dict(x=-0.057,), 'line_x_pos': -0.04},
            }
            annotation_kwargs = suptitle_kwarg_fig_width_dict[curr_fig_width]['annotation_kwargs']
            lines = figure_sup_huge_title_text.splitlines()
            figure_sup_huge_title_text_nlines: int = len(lines)
            if len(lines) >= 2:
                font_size_px: float = round(25 / figure_sup_huge_title_text_nlines)
                integer_font_size_px: int = int(round(font_size_px))
                annotation_kwargs.update(dict(font=dict(size=font_size_px)))
                top_line = f"<span style='font-weight:bold; font-size:{integer_font_size_px}px;'>{lines[0]}</span>"
                bottom_lines = [
                    f"<span style='font-size:{integer_font_size_px}px;'>{line}</span>" for line in lines[1:]
                ]
                styled_text = '<br>'.join([top_line] + bottom_lines)
            else:
                annotation_kwargs.update(dict(font=dict(size=25)))
                styled_text = f"<span style='font-weight:bold; font-size:25px;'>{figure_sup_huge_title_text}</span>"
            figure_sup_huge_title_text = styled_text
            fig.update_layout(
                margin=dict(l=(80+30), r=80, t=(100-60), b=(80-10)),
            )
            line_x_pos: float = suptitle_kwarg_fig_width_dict[curr_fig_width]['line_x_pos']

            fig.add_annotation(
                text=figure_sup_huge_title_text,
                **annotation_kwargs,
                y=0.5,
                xref="paper",
                yref="paper",
                showarrow=False,
                textangle=-90,
                xanchor='center',
                yanchor='middle',
                name='figure_sup_huge_title_text_annotation',
            )
            fig.add_shape(
                type="line",
                x0=line_x_pos,
                y0=-0.5,
                x1=line_x_pos,
                y1=1.5,
                xref="paper",
                yref="paper",
                line=dict(color="Black", width=2),
                name='figure_sup_huge_title_text_line'
            )
        # END if is_top_supertitle
    # END if figure_sup_huge_title_text is not None

    # Add footer text if provided
    if figure_footer_text:
        fig.add_annotation(
            text=figure_footer_text,
            **{
                'x': 0.5, 'y': -0.15000000000000002, 'xref': 'paper', 'yref': 'paper',
                'showarrow': False, 'font': {'size': 12, 'color': 'gray'},
                'textangle': 0, 'xanchor': 'center', 'yanchor': 'middle',
                'name': 'figure_footer_text_annotation'
            },
        )
    # END if figure_footer_text 
    return fig, figure_context


@function_attributes(short_name=None, tags=['plotly', 'helper', 'epoch', 'track'], input_requires=[], output_provides=[], uses=[], used_by=['_helper_build_figure'], creation_date='2024-03-01 13:58', related_items=[])
def plotly_helper_add_epoch_shapes(fig, scatter_column_index: int, t_start: float, t_split:float, t_end: float, is_dark_mode: bool = True, total_rows:int=1, epoch_text_labels_kwargs=None, epoch_label_mode: str = 'none'):
    """ adds shapes representing the epochs to the scatter plot at index scatter_column_index

        from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import plotly_helper_add_epoch_shapes
        _extras_output_dict = plotly_helper_add_epoch_shapes(fig, scatter_column_index=scatter_column, t_start=earliest_delta_aligned_t_start, t_split=t_split, t_end=latest_delta_aligned_t_end)

    epoch_label_mode: 'none' (default) — shaded regions only, no Long/Short text;
        'annotation_above' — readable annotations just above y=1 with a light halo;
        'vrect' — tiny inset labels on the vrects.
    """
    from pyphoplacecellanalysis.General.Model.Configs.LongShortDisplayConfig import LongShortDisplayConfigManager

    assert epoch_label_mode in ('none', 'vrect', 'annotation_above'), f"epoch_label_mode must be 'none', 'vrect', or 'annotation_above', got {epoch_label_mode!r}"

    if epoch_label_mode == 'annotation_above':
        epoch_text_labels_kwargs = dict(size=12, family="Arial") | (epoch_text_labels_kwargs or {})
    else:
        # epoch_text_labels_kwargs = dict(size=9, family="Arial") | (epoch_text_labels_kwargs or {}) #TODO 2025-07-03 19:05: - [ ] Corresponding to an exported size of 6.75pt
        epoch_text_labels_kwargs = dict(size=6.666666666666666, family="Arial") | (epoch_text_labels_kwargs or {}) #TODO 2025-07-03 19:05: - [ ] Corresponding to an exported size of 5pt

    _extras_output_dict = {}
    ## Get the track configs for the colors:
    long_short_display_config_manager = LongShortDisplayConfigManager()

    if is_dark_mode:
        long_epoch_kwargs = dict(fillcolor=long_short_display_config_manager.long_epoch_config.mpl_color)
        short_epoch_kwargs = dict(fillcolor=long_short_display_config_manager.short_epoch_config.mpl_color)
        y_zero_line_color = "rgba(0.2,0.2,0.2,.25)" # very dark grey
        vertical_epoch_divider_line_color = "rgba(0,0,0,.25)"
        annotation_bgcolor = "rgba(0,0,0,0.55)"
    else:
        long_epoch_kwargs = dict(fillcolor=long_short_display_config_manager.long_epoch_config_light_mode.mpl_color)
        short_epoch_kwargs = dict(fillcolor=long_short_display_config_manager.short_epoch_config_light_mode.mpl_color)
        y_zero_line_color = "rgba(0.8,0.8,0.8,.25)" # very light grey
        vertical_epoch_divider_line_color = "rgba(1,1,1,.25)" # white
        annotation_bgcolor = "rgba(255,255,255,0.75)"

    # One spanning call per shape type: Plotly already defaults row='all'. Repeating add_vrect per facet row is what made redraws paint one subplot at a time.
    spanning_row = 'all' if (total_rows > 1) else 1
    row_column_kwargs = dict(row=spanning_row, col=scatter_column_index, exclude_empty_subplots=False)
    fig.add_hline(y=0.0, line=dict(color=y_zero_line_color, width=9), **row_column_kwargs, name='y_zero_line')
    fig.add_vline(x=0.0, line=dict(color=vertical_epoch_divider_line_color, width=3, ), **row_column_kwargs, name='vertical_divider_line')

    if epoch_label_mode == 'vrect':
        fig.add_vrect(x0=t_start, x1=t_split, label=dict(text="Long", textposition="top center", font=epoch_text_labels_kwargs, ), layer="below", opacity=0.5, line_width=1, **long_epoch_kwargs, **row_column_kwargs, name="long_region") # , fillcolor="green", opacity=0.25
        fig.add_vrect(x0=t_split, x1=t_end, label=dict(text="Short", textposition="top center", font=epoch_text_labels_kwargs, ), layer="below", opacity=0.5, line_width=1, **short_epoch_kwargs, **row_column_kwargs, name="short_region")
    else:
        # 'none' or 'annotation_above': shapes without vrect labels
        fig.add_vrect(x0=t_start, x1=t_split, layer="below", opacity=0.5, line_width=1, **long_epoch_kwargs, **row_column_kwargs, name="long_region")
        fig.add_vrect(x0=t_split, x1=t_end, layer="below", opacity=0.5, line_width=1, **short_epoch_kwargs, **row_column_kwargs, name="short_region")
        if epoch_label_mode == 'annotation_above':
            long_mid_x = (t_start + t_split) / 2.0
            short_mid_x = (t_split + t_end) / 2.0
            annotation_common = dict(y=1.0, yanchor='bottom', yshift=5, showarrow=False, font=epoch_text_labels_kwargs, bgcolor=annotation_bgcolor, borderpad=2)
            for row in range(1, total_rows + 1):
                fig.add_annotation(x=long_mid_x, text="Long", name=f"long_epoch_label_{row}", **annotation_common, row=row, col=scatter_column_index)
                fig.add_annotation(x=short_mid_x, text="Short", name=f"short_epoch_label_{row}", **annotation_common, row=row, col=scatter_column_index)
                _extras_output_dict[f"long_epoch_label_{row}"] = 'annotation'
                _extras_output_dict[f"short_epoch_label_{row}"] = 'annotation'
            ## END for row in range(1, total_rows + 1)...

    for row in range(1, total_rows + 1):
        _extras_output_dict[f"y_zero_line_{row}"] = 'line'
        _extras_output_dict[f"vertical_divider_line_{row}"] = 'line'
        _extras_output_dict[f"long_region_{row}"] = 'shape'
        _extras_output_dict[f"short_region_{row}"] = 'shape'
    ## END for row in range(1, total_rows + 1)...

    return _extras_output_dict


@function_attributes(short_name=None, tags=['plotly', 'histogram'], input_requires=[], output_provides=[], uses=[], used_by=['plot_across_sessions_scatter_results'], creation_date='2024-05-28 07:01', related_items=[])
def _helper_build_figure(data_results_df: pd.DataFrame, histogram_bins:int=25, earliest_delta_aligned_t_start: float=0.0, latest_delta_aligned_t_end: float=666.0,
                                          enabled_time_bin_sizes=None, main_plot_mode: str = 'separate_row_per_session', variable_name: str = 'P_Short', is_dark_mode: bool=True,
                                          px_scatter_kwargs=None, px_histogram_kwargs=None,
                                          **build_fig_kwargs):
    """ factored out of the subfunction in plot_across_sessions_scatter_results
    adds scatterplots as well
    Captures: None
    """
    import plotly.subplots as sp
    import plotly.express as px
    import plotly.graph_objects as go

    figure_context_dict = {'main_plot_mode': main_plot_mode}

    # variable_name: str = 'P_Long'

    barmode='overlay'
    # barmode='stack'
    histogram_kwargs = dict(barmode=barmode)
    # px_histogram_kwargs = dict(nbins=histogram_bins, barmode='stack', opacity=0.5, range_y=[0.0, 1.0])
    scatter_title = build_fig_kwargs.pop('title', None)
    debug_print: bool = build_fig_kwargs.pop('debug_print', False)
    epoch_label_mode: str = build_fig_kwargs.pop('epoch_label_mode', 'none')
    epoch_text_labels_kwargs = build_fig_kwargs.pop('epoch_text_labels_kwargs', None)

    if scatter_title is not None:
        figure_context_dict['title'] = scatter_title

    # Filter dataframe by chosen bin sizes
    if (enabled_time_bin_sizes is not None) and (len(enabled_time_bin_sizes) > 0):
        print(f'filtering data_results_df to enabled_time_bin_sizes: {enabled_time_bin_sizes}...')
        data_results_df = data_results_df[data_results_df.time_bin_size.isin(enabled_time_bin_sizes)]

    data_results_df = deepcopy(data_results_df)

    # convert time_bin_sizes column to a string so it isn't colored continuously
    data_results_df["time_bin_size"] = data_results_df["time_bin_size"].astype(str)


    unique_sessions = data_results_df['session_name'].unique()
    num_unique_sessions: int = data_results_df['session_name'].nunique(dropna=True) # number of unique sessions, ignoring the NA entries
    figure_context_dict['num_unique_sessions'] = num_unique_sessions

    ## Extract the unique time bin sizes:
    num_unique_time_bin_sizes: int = data_results_df.time_bin_size.nunique(dropna=True)
    unique_time_bin_sizes: NDArray = np.unique(data_results_df.time_bin_size.to_numpy())

    print(f'num_unique_sessions: {num_unique_sessions}, num_unique_time_bins: {num_unique_time_bin_sizes}')
    if num_unique_time_bin_sizes == 1:
        assert len(unique_time_bin_sizes) == 1
        figure_context_dict['t_bin_size'] = unique_time_bin_sizes[0]
    else:
        figure_context_dict['num_unique_time_bin_sizes'] = num_unique_time_bin_sizes

    ## Build KWARGS
    known_main_plot_modes = ['default', 'separate_facet_row_per_session', 'separate_row_per_session']
    assert main_plot_mode in known_main_plot_modes
    print(f'main_plot_mode: {main_plot_mode}')

    enable_histograms: bool = True
    enable_scatter_plot: bool = True
    enable_epoch_shading_shapes: bool = True
    px_histogram_kwargs = {'nbins': histogram_bins, 'barmode': barmode, 'opacity': 0.5, 'range_y': [0.0, 1.0], 'histnorm': 'probability density'} | (px_histogram_kwargs or {}) #, 'histnorm': 'probability density'

    if (main_plot_mode == 'default'):
        # main_plot_mode: str = 'default'
        enable_scatter_plot: bool = False
        num_cols: int = int(enable_scatter_plot) + 2 * int(enable_histograms) # 2 histograms and one scatter
        print(f'num_cols: {num_cols}')
        is_col_included = np.array([enable_histograms, enable_scatter_plot, enable_histograms])
        column_widths = list(np.array([0.1, 0.8, 0.1])[is_col_included])
        column_titles = ["pre-Δ", f"{scatter_title} - Across Sessions ({num_unique_sessions} Sessions) - {num_unique_time_bin_sizes} Time Bin Sizes", "post-Δ"]

        # sp_make_subplots_kwargs = {'rows': 1, 'cols': 3, 'column_widths': [0.1, 0.8, 0.1], 'horizontal_spacing': 0.01, 'shared_yaxes': True, 'column_titles': column_titles}
        sp_make_subplots_kwargs = {'rows': 1, 'cols': num_cols, 'column_widths': column_widths, 'horizontal_spacing': 0.01, 'shared_yaxes': True, 'column_titles': list(np.array(column_titles)[is_col_included])}
        # px_scatter_kwargs = {'x': 'delta_aligned_start_t', 'y': variable_name, 'color': 'session_name', 'size': 'time_bin_size', 'title': scatter_title, 'range_y': [0.0, 1.0], 'labels': {'session_name': 'Session', 'time_bin_size': 'tbin_size'}}
        px_scatter_kwargs = {'x': 'delta_aligned_start_t', 'y': variable_name, 'color': 'time_bin_size', 'title': scatter_title, 'range_y': [0.0, 1.0], 'labels': {'session_name': 'Session', 'time_bin_size': 'tbin_size'}} | (px_scatter_kwargs or {})

        # px_histogram_kwargs = {'nbins': histogram_bins, 'barmode': barmode, 'opacity': 0.5, 'range_y': [0.0, 1.0], 'histnorm': 'probability'}

    elif (main_plot_mode == 'separate_facet_row_per_session'):
        # main_plot_mode: str = 'separate_facet_row_per_session'
        raise NotImplementedError(f"DOES NOT WORK")
        sp_make_subplots_kwargs = {'rows': 1, 'cols': 3, 'column_widths': [0.1, 0.8, 0.1], 'horizontal_spacing': 0.01, 'shared_yaxes': True, 'column_titles': ["pre-Δ",f"{scatter_title} - Across Sessions ({num_unique_sessions} Sessions) - {num_unique_time_bin_sizes} Time Bin Sizes", "post-Δ"]}
        px_scatter_kwargs = {'x': 'delta_aligned_start_t', 'y': variable_name, 'color': 'time_bin_size', 'title': scatter_title, 'range_y': [0.0, 1.0],
                            'facet_row': 'session_name', 'facet_row_spacing': 0.04, # 'facet_col_wrap': 2, 'facet_col_spacing': 0.04,
                            'height': (num_unique_sessions*200), 'width': 1024,
                            'labels': {'session_name': 'Session', 'time_bin_size': 'tbin_size'}}
        px_histogram_kwargs = {**px_histogram_kwargs,
                                'facet_row': 'session_name', 'facet_row_spacing': 0.04, 'facet_col_wrap': 2, 'facet_col_spacing': 0.04, 'height': (num_unique_sessions*200), 'width': 1024}
        enable_histograms = False
        enable_epoch_shading_shapes = False

    elif (main_plot_mode == 'separate_row_per_session'):
        # main_plot_mode: str = 'separate_row_per_session'
        # , subplot_titles=("Plot 1", "Plot 2")
        # column_titles = ["pre-Δ", f"{scatter_title} - Across Sessions ({num_unique_sessions} Sessions) - {num_unique_time_bins} Time Bin Sizes", "post-Δ"]
        column_titles = ["pre-Δ", f"{scatter_title}", "post-Δ"]
        session_titles = [str(v) for v in unique_sessions]
        subplot_titles = []
        for a_row_title in session_titles:
            subplot_titles.extend(["pre-Δ", f"{a_row_title}", "post-Δ"])
        # subplot_titles = [["pre-Δ", f"{a_row_title}", "post-Δ"] for a_row_title in session_titles].flatten()

        sp_make_subplots_kwargs = {'rows': num_unique_sessions, 'cols': 3, 'column_widths': [0.1, 0.8, 0.1], 'horizontal_spacing': 0.01, 'vertical_spacing': 0.04, 'shared_yaxes': True,
                                    'column_titles': column_titles,
                                    'row_titles': session_titles,
                                    'subplot_titles': subplot_titles,
                                    }
        px_scatter_kwargs = {'x': 'delta_aligned_start_t', 'y': variable_name, 'color': 'time_bin_size', 'range_y': [0.0, 1.0],
                            'height': (num_unique_sessions*200), 'width': 1024,
                            'labels': {'session_name': 'Session', 'time_bin_size': 'tbin_size'}}  | (px_scatter_kwargs or {})
        # px_histogram_kwargs = {'nbins': histogram_bins, 'barmode': barmode, 'opacity': 0.5, 'range_y': [0.0, 1.0], 'histnorm': 'probability'}
    else:
        raise ValueError(f'main_plot_mode is not a known mode: main_plot_mode: "{main_plot_mode}", known modes: known_main_plot_modes: {known_main_plot_modes}')


    def __sub_subfn_plot_histogram(fig, histogram_data_df, hist_title="post-Δ", row=1, col=3):
        """ captures: px_histogram_kwargs, histogram_kwargs

        """
        is_first_item: bool = ((row == 1) and (col == 1))
        a_hist_fig = px.histogram(histogram_data_df, y=variable_name, color="time_bin_size", **px_histogram_kwargs, title=hist_title)

        for a_trace in a_hist_fig.data:
            if debug_print:
                print(f'a_trace.legend: {a_trace.legend}, a_trace.legendgroup: {a_trace.legendgroup}, a_trace.legendgrouptitle: {a_trace.legendgrouptitle}, a_trace.showlegend: {a_trace.showlegend}, a_trace.offsetgroup: {a_trace.offsetgroup}')

            if (not is_first_item):
                a_trace.showlegend = False

            fig.add_trace(a_trace, row=row, col=col)
            fig.update_layout(yaxis=dict(range=[0.0, 1.0]), **histogram_kwargs)


    # get the pre-delta epochs
    pre_delta_df = data_results_df[data_results_df['delta_aligned_start_t'] <= 0]
    post_delta_df = data_results_df[data_results_df['delta_aligned_start_t'] > 0]
    # creating subplots
    fig = sp.make_subplots(**sp_make_subplots_kwargs)
    next_subplot_col_idx: int = 1

    # Pre-Delta Histogram ________________________________________________________________________________________________ #
    # adding first histogram
    if enable_histograms:
        histogram_col_idx: int = next_subplot_col_idx
        if (main_plot_mode == 'separate_row_per_session'):
            for a_session_i, a_session_name in enumerate(unique_sessions):
                row_index: int = a_session_i + 1 # 1-indexed
                a_session_pre_delta_df: pd.DataFrame = pre_delta_df[pre_delta_df['session_name'] == a_session_name]
                __sub_subfn_plot_histogram(fig, histogram_data_df=a_session_pre_delta_df, hist_title="pre-Δ", row=row_index, col=histogram_col_idx)
                fig.update_yaxes(title_text=f"{a_session_name}", row=row_index, col=1, range=[0, 1], # Set the desired range
                    autorange=False,      # Disable autorange
                    fixedrange=True       # Prevent zooming/panning (optional)
                )

        else:
            __sub_subfn_plot_histogram(fig, histogram_data_df=pre_delta_df, hist_title="pre-Δ", row=1, col=histogram_col_idx)
        next_subplot_col_idx = next_subplot_col_idx + 1 # increment the next column

    # Scatter Plot _______________________________________________________________________________________________________ #
    if enable_scatter_plot:
        scatter_column: int = next_subplot_col_idx # default 2

        if (main_plot_mode == 'separate_row_per_session'):
            for a_session_i, a_session_name in enumerate(unique_sessions):
                row_index: int = a_session_i + 1 # 1-indexed
                is_first_item: bool = ((row_index == 1) and (scatter_column == 1))
                a_session_data_results_df: pd.DataFrame = data_results_df[data_results_df['session_name'] == a_session_name]
                #  fig.add_scatter(x=a_session_data_results_df['delta_aligned_start_t'], y=a_session_data_results_df[variable_name], row=row_index, col=2, name=a_session_name)
                scatter_fig = px.scatter(a_session_data_results_df, **px_scatter_kwargs, title=f"{a_session_name}")
                for a_trace in scatter_fig.data:
                    if (not is_first_item):
                        a_trace.showlegend = False

                    fig.add_trace(a_trace, row=row_index, col=scatter_column)
                    # fig.update_layout(yaxis=dict(range=[0.0, 1.0]))

                fig.update_xaxes(title_text="Delta-Relative Time (seconds)", row=row_index, col=scatter_column)
                #  fig.update_yaxes(title_text=f"{a_session_name}", row=row_index, col=scatter_column, # Set the desired range
                #     autorange=False,      # Disable autorange
                #     fixedrange=True       # Prevent zooming/panning (optional)
                # )
                fig.update_layout(yaxis=dict(range=[0.0, 1.0], autorange=False, fixedrange=True))

            #  fig.update_xaxes(matches='x')

        else:
            scatter_fig = px.scatter(data_results_df, **px_scatter_kwargs)

            # for a_trace in scatter_traces:
            for a_trace in scatter_fig.data:
                # a_trace.legend = "legend"
                # a_trace['visible'] = 'legendonly'
                # a_trace['visible'] = 'legendonly' # 'legendonly', # this trace will be hidden initially
                fig.add_trace(a_trace, row=1, col=scatter_column)
                fig.update_layout(yaxis=dict(range=[0.0, 1.0], autorange=False, fixedrange=True))

            # Update xaxis properties
            fig.update_xaxes(title_text="Delta-Relative Time (seconds)", row=1, col=scatter_column)

        next_subplot_col_idx = next_subplot_col_idx + 1 # increment the next column
    # else:
    #     # no scatter
    #     next_subplot_col_idx = next_subplot_col_idx


    # Post-Delta Histogram _______________________________________________________________________________________________ #
    # adding the second histogram
    if enable_histograms:
        histogram_col_idx: int = next_subplot_col_idx #default 3

        if (main_plot_mode == 'separate_row_per_session'):
            for a_session_i, a_session_name in enumerate(unique_sessions):
                row_index: int = a_session_i + 1 # 1-indexed
                a_session_post_delta_df: pd.DataFrame = post_delta_df[post_delta_df['session_name'] == a_session_name]
                __sub_subfn_plot_histogram(fig, histogram_data_df=a_session_post_delta_df, hist_title="post-Δ", row=row_index, col=histogram_col_idx)
        else:
            __sub_subfn_plot_histogram(fig, histogram_data_df=post_delta_df, hist_title="post-Δ", row=1, col=histogram_col_idx)

        next_subplot_col_idx = next_subplot_col_idx + 1 # increment the next column

    ## Add the delta indicator:
    if (enable_scatter_plot and enable_epoch_shading_shapes):

        t_split: float = 0.0
        #TODO 2024-02-02 04:36: - [ ] Should get the specific session t_start/t_end instead of using the general `earliest_delta_aligned_t_start`
        # _extras_output_dict = PlottingHelpers.helper_plotly_add_long_short_epoch_indicator_regions(fig, t_split=t_split, t_start=earliest_delta_aligned_t_start, t_end=latest_delta_aligned_t_end, build_only=True)
        # for a_shape_name, a_shape in _extras_output_dict.items():
        #     if (main_plot_mode == 'separate_row_per_session'):
        #         for a_session_i, a_session_name in enumerate(unique_sessions):
        #             row_index: int = a_session_i + 1 # 1-indexed
        #             fig.add_shape(a_shape, name=a_shape_name, row=row_index, col=scatter_column)
        #     else:
        #         fig.add_shape(a_shape, name=a_shape_name, row=1, col=scatter_column)

        ## Inputs: fig, t_start: float, t_end: float
        _extras_output_dict = plotly_helper_add_epoch_shapes(fig, scatter_column_index=scatter_column, t_start=earliest_delta_aligned_t_start, t_split=t_split, t_end=latest_delta_aligned_t_end, is_dark_mode=is_dark_mode, epoch_text_labels_kwargs=epoch_text_labels_kwargs, epoch_label_mode=epoch_label_mode)


    # Update title and height

    if (main_plot_mode == 'separate_row_per_session'):
        row_height = 250
        required_figure_height = (num_unique_sessions*row_height)
    elif (main_plot_mode == 'separate_facet_row_per_session'):
        row_height = 200
        required_figure_height = (num_unique_sessions*row_height)
    else:
        required_figure_height = 700

    fig.update_layout(title_text=scatter_title, width=2048, height=required_figure_height)
    fig.update_layout(yaxis=dict(range=[0.0, 1.0], autorange=False, fixedrange=True)) # , template='plotly_dark'
    # Update y-axis range for all created figures
    fig.update_yaxes(range=[0.0, 1.0], # Set the desired range
                    autorange=False,      # Disable autorange
                    fixedrange=True       # Prevent zooming/panning (optional)
                )

    # Add a footer
    fig.update_layout(
        legend_title_text='tBin Size',
        # annotations=[
        #     dict(x=0.5, y=-0.15, showarrow=False, text="Footer text here", xref="paper", yref="paper")
        # ],
        # margin=dict(b=140), # increase bottom margin to show the footer
    )


    ## would be nice to export context as well:
    figure_context = IdentifyingContext(**figure_context_dict)

    return fig, figure_context

@function_attributes(short_name=None, tags=['plotly', 'blue_yellow'], input_requires=[], output_provides=[], uses=['plotly_plot_1D_most_likely_position_comparsions'], used_by=[], creation_date='2024-02-06 06:04', related_items=[])
def plot_blue_yellow_points(a_df, specific_point_list):
    """ Renders a figure containing one or more yellow-blue plots (marginals) for a given hoverred point. Used with Dash app.

    specific_point_list: List[Dict] - specific_point_list = [{'session_name': 'kdiba_vvp01_one_2006-4-10_12-25-50', 'time_bin_size': 0.03, 'epoch_idx': 0, 'delta_aligned_start_t': -713.908702568122}]
    """
    time_window_centers_list = []
    posterior_list = []

    # for a_single_epoch_row_idx, a_single_epoch_idx in enumerate(selected_epoch_idxs):
    for a_single_epoch_row_idx, a_single_custom_data_dict in enumerate(specific_point_list):
        # a_single_epoch_idx = selected_epoch_idxs[a_single_epoch_row_idx]
        a_single_epoch_idx: int = int(a_single_custom_data_dict['epoch_idx'])
        a_single_session_name: str = str(a_single_custom_data_dict['session_name'])
        a_single_time_bin_size: float = float(a_single_custom_data_dict['time_bin_size'])
        ## Get the dataframe entries:
        a_single_epoch_df = a_df.copy()
        a_single_epoch_df = a_single_epoch_df[a_single_epoch_df.epoch_idx == a_single_epoch_idx] ## filter by epoch idx
        a_single_epoch_df = a_single_epoch_df[a_single_epoch_df.session_name == a_single_session_name] ## filter by session
        a_single_epoch_df = a_single_epoch_df[a_single_epoch_df.time_bin_size == a_single_time_bin_size] ## filter by time-bin-size

        posterior = a_single_epoch_df[['P_Long', 'P_Short']].to_numpy().T
        time_window_centers = a_single_epoch_df['delta_aligned_start_t'].to_numpy()
        xbin = np.arange(2)
        time_window_centers_list.append(time_window_centers)
        posterior_list.append(posterior)

        # fig = plotly_plot_1D_most_likely_position_comparsions(time_window_centers=time_window_centers, xbin=xbin, posterior=posterior)
        # fig.show()

    fig = plotly_plot_1D_most_likely_position_comparsions(time_window_centers_list=time_window_centers_list, xbin=xbin, posterior_list=posterior_list)
    return fig


# def plotly_plot_1D_most_likely_position_comparsions(time_window_centers, xbin, posterior): # , ax=None
#     """
#     Analagous to `plot_1D_most_likely_position_comparsions`
#     """
#     import plotly.graph_objects as go

#     # Posterior distribution heatmap:
#     assert posterior is not None

#     # print(f'time_window_centers: {time_window_centers}, posterior: {posterior}')
#     # Compute extents
#     xmin, xmax, ymin, ymax = (time_window_centers[0], time_window_centers[-1], xbin[0], xbin[-1])
#     # Create a heatmap
#     fig = go.Figure(data=go.Heatmap(
#                     z=posterior,
#                     x=time_window_centers,  y=xbin,
#                     zmin=0, zmax=1,
#                     # colorbar=dict(title='z'),
#                     showscale=False,
#                     colorscale='Viridis', # The closest equivalent to Matplotlib 'viridis'
#                     hoverongaps = False))

#     # Update layout
#     fig.update_layout(
#         autosize=False,
#         xaxis=dict(type='linear', range=[xmin, xmax]),
#         yaxis=dict(type='linear', range=[ymin, ymax]))

#     return fig


@function_attributes(short_name=None, tags=['plotly'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-02-06 06:04', related_items=[])
def plotly_plot_1D_most_likely_position_comparsions(time_window_centers_list, xbin, posterior_list): # , ax=None
    """
    Analagous to `plot_1D_most_likely_position_comparsions`
    """
    import plotly.graph_objects as go
    import plotly.subplots as sp
    # Ensure input lists are of the same length
    assert len(time_window_centers_list) == len(posterior_list)

    # Compute layout grid dimensions
    num_rows = len(time_window_centers_list)

    # Create subplots
    fig = sp.make_subplots(rows=num_rows, cols=1)

    for row_idx, (time_window_centers, posterior) in enumerate(zip(time_window_centers_list, posterior_list)):
        # Compute extents
        xmin, xmax, ymin, ymax = (time_window_centers[0], time_window_centers[-1], xbin[0], xbin[-1])
        # Add heatmap trace to subplot
        fig.add_trace(go.Heatmap(
                        z=posterior,
                        x=time_window_centers,  y=xbin,
                        zmin=0, zmax=1,
                        # colorbar=dict(title='z'),
                        showscale=False,
                        colorscale='Viridis', # The closest equivalent to Matplotlib 'viridis'
                        hoverongaps = False),
                      row=row_idx+1, col=1)

        # Update layout for each subplot
        fig.update_xaxes(range=[xmin, xmax], row=row_idx+1, col=1)
        fig.update_yaxes(range=[ymin, ymax], row=row_idx+1, col=1)

    return fig


@function_attributes(short_name=None, tags=['Dash', 'plotly'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2024-02-06 06:04', related_items=[])
def _build_dash_app(final_dfs_dict, earliest_delta_aligned_t_start: float, latest_delta_aligned_t_end: float):
    """ builds an interactive Across Sessions Dash app

    Usage:
        from pyphoplacecellanalysis.SpecificResults.PendingNotebookCode import _build_dash_app

        app = _build_dash_app(final_dfs_dict, earliest_delta_aligned_t_start=earliest_delta_aligned_t_start, latest_delta_aligned_t_end=latest_delta_aligned_t_end)




    #TODO 2024-06-05 09:11: - [ ] Explicit listing of options for dropdown lists:
    
    # new_fig_ripples.get_subplot(
    # import kaleido

    # new_fig_ripples.layout
    new_fig_ripples.layout.width

    # from kaleido._version import __version__ # '0.1.0.post1'
    # __version__

    ## for dash:
    possible_plotly_figure_option_values = {'color':['session_name','is_user_annotated_epoch', 'time_bin_size', 'pre_post_delta_category'],
    'x': ['delta_aligned_start_t', 'ripple_start_t'],
    'y': ['P_LR', 'P_RL', 'P_Long', 'P_Short', 'P_Long_LR', 'score_long_LR', 'velocity_long_LR', 'intercept_long_LR', 'speed_long_LR', 'wcorr_long_LR', 'pearsonr_long_LR', 'travel_long_LR', 'coverage_long_LR', 'jump_long_LR', 'longest_sequence_length_ratio_long_LR', 'direction_change_bin_ratio_long_LR', 'congruent_dir_bins_ratio_long_LR', 'total_congruent_direction_change_long_LR', 'P_Long_RL', 'score_long_RL', 'velocity_long_RL', 'intercept_long_RL', 'speed_long_RL', 'wcorr_long_RL', 'pearsonr_long_RL', 'travel_long_RL', 'coverage_long_RL', 'jump_long_RL', 'longest_sequence_length_ratio_long_RL', 'direction_change_bin_ratio_long_RL', 'congruent_dir_bins_ratio_long_RL', 'total_congruent_direction_change_long_RL', 'P_Short_LR', 'score_short_LR', 'velocity_short_LR', 'intercept_short_LR', 'speed_short_LR', 'wcorr_short_LR', 'pearsonr_short_LR', 'travel_short_LR', 'coverage_short_LR', 'jump_short_LR', 'longest_sequence_length_ratio_short_LR', 'direction_change_bin_ratio_short_LR', 'congruent_dir_bins_ratio_short_LR', 'total_congruent_direction_change_short_LR', 'P_Short_RL', 'score_short_RL', 'velocity_short_RL', 'intercept_short_RL', 'speed_short_RL', 'wcorr_short_RL', 'pearsonr_short_RL', 'travel_short_RL', 'coverage_short_RL', 'jump_short_RL', 'longest_sequence_length_ratio_short_RL', 'direction_change_bin_ratio_short_RL', 'congruent_dir_bins_ratio_short_RL', 'total_congruent_direction_change_short_RL', 'long_best_P_decoder', 'short_best_P_decoder', 'P_decoder_diff', 'long_best_score', 'short_best_score', 'score_diff', 'long_best_velocity', 'short_best_velocity', 'velocity_diff', 'long_best_intercept', 'short_best_intercept', 'intercept_diff', 'long_best_speed', 'short_best_speed', 'speed_diff', 'long_best_wcorr', 'short_best_wcorr', 'wcorr_diff', 'long_best_pearsonr', 'short_best_pearsonr', 'pearsonr_diff', 'long_best_travel', 'short_best_travel', 'travel_diff', 'long_best_coverage', 'short_best_coverage', 'coverage_diff', 'long_best_jump', 'short_best_jump', 'jump_diff', 'long_best_longest_sequence_length_ratio', 'short_best_longest_sequence_length_ratio', 'longest_sequence_length_ratio_diff', 'long_best_direction_change_bin_ratio', 'short_best_direction_change_bin_ratio', 'direction_change_bin_ratio_diff', 'long_best_congruent_dir_bins_ratio', 'short_best_congruent_dir_bins_ratio', 'congruent_dir_bins_ratio_diff', 'long_best_total_congruent_direction_change', 'short_best_total_congruent_direction_change', 'total_congruent_direction_change_diff'],
    }


    color_options = ["is_user_annotated_epoch", "pre_post_delta_category"]

    variable_options = {'pre_post_delta_category': ['pre-delta', 'post-delta']
    }

    concatenated_ripple_df


    """
    from dash import Dash, html,  dcc, callback, Output, Input
    from dash.dash_table import DataTable

    import dash_bootstrap_components as dbc
    import pandas as pd
    # import plotly.express as px
    import plotly.io as pio
    template: str = 'plotly_dark' # set plotl template
    pio.templates.default = template


    ## DATA:
    options_list = list(final_dfs_dict.keys())
    initial_option = options_list[0]
    initial_dataframe: pd.DataFrame = final_dfs_dict[initial_option].copy()
    unique_sessions: List[str] = initial_dataframe['session_name'].unique().tolist()
    num_unique_sessions: int = initial_dataframe['session_name'].nunique(dropna=True) # number of unique sessions, ignoring the NA entries
    assert 'epoch_idx' in initial_dataframe.columns

    ## Extract the unique time bin sizes:
    time_bin_sizes: List[float] = initial_dataframe['time_bin_size'].unique().tolist()
    num_unique_time_bins: int = initial_dataframe.time_bin_size.nunique(dropna=True)
    print(f'num_unique_sessions: {num_unique_sessions}, num_unique_time_bins: {num_unique_time_bins}')
    enabled_time_bin_sizes = [time_bin_sizes[0], time_bin_sizes[-1]] # [0.03, 0.058, 0.10]

    ## prune to relevent columns:
    all_column_names = [
        ['P_Long', 'P_Short', 'P_LR', 'P_RL'],
        ['delta_aligned_start_t'], # 'lap_idx',
        ['session_name'],
        ['time_bin_size'],
        ['epoch_idx'],
    ]
    all_column_names_flat = [item for sublist in all_column_names for item in sublist]
    print(f'\tall_column_names_flat: {all_column_names_flat}')
    initial_dataframe = initial_dataframe[all_column_names_flat]

    # Initialize the app
    # app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
    # app = Dash(__name__, external_stylesheets=[dbc.themes.CYBORG])
    app = Dash(__name__, external_stylesheets=[dbc.themes.SLATE])
    # Slate

    # # money = FormatTemplate.money(2)
    # percentage = FormatTemplate.percentage(2)
    # # percentage = FormatTemplate.deci
    # column_designators = [
    #     dict(id='a', name='delta_aligned_start_t', type='numeric', format=Format()),
    #     dict(id='a', name='session_name', type='text', format=Format()),
    #     dict(id='a', name='time_bin_size', type='numeric', format=Format(padding=Padding.yes).padding_width(9)),
    #     dict(id='a', name='P_Long', type='numeric', format=dict(specifier='05')),
    #     dict(id='a', name='P_LR', type='numeric', format=dict(specifier='05')),
    # ]

    # App layout
    app.layout = dbc.Container([
        dbc.Row([
                html.Div(children='My Custom App with Data, Graph, and Controls'),
                html.Hr()
        ]),
        dbc.Row([
            dbc.Col(dcc.RadioItems(options=options_list, value=initial_option, id='controls-and-radio-item'), width=3),
            dbc.Col(dcc.Checklist(options=time_bin_sizes, value=enabled_time_bin_sizes, id='time-bin-checkboxes', inline=True), width=3), # Add CheckboxGroup for time_bin_sizes
        ]),
        dbc.Row([
            dbc.Col(DataTable(data=initial_dataframe.to_dict('records'), page_size=16, id='tbl-datatable',
                        # columns=column_designators,
                        columns=[{"name": i, "id": i} for i in initial_dataframe.columns],
                        style_data_conditional=[
                            {
                                'if': {'row_index': 'odd'},
                                'backgroundColor': 'rgb(50, 50, 50)',
                                'color': 'white'
                            },
                            {
                                'if': {'row_index': 'even'},
                                'backgroundColor': 'rgb(70, 70, 70)',
                                'color': 'white'
                            },
                            {
                                'if': {'column_editable': True},
                                'backgroundColor': 'rgb(100, 100, 100)',
                                'color': 'white'
                            }
                        ],
                        style_header={
                            'backgroundColor': 'rgb(30, 30, 30)',
                            'color': 'white'
                        },
                        row_selectable="multi",
                ) # end DataTable
            , align='stretch', width=3),
            dbc.Col(dcc.Graph(figure={}, id='controls-and-graph', hoverData={'points': [{'customdata': []}]},
                            ), align='end', width=9),
        ]), # end Row
        dbc.Row(dcc.Graph(figure={}, id='selected-yellow-blue-marginals-graph')),
    ]) # end Container

    # Add controls to build the interaction
    @callback(
        Output(component_id='controls-and-graph', component_property='figure'),
        [Input(component_id='controls-and-radio-item', component_property='value'),
        Input(component_id='time-bin-checkboxes', component_property='value'),
        ]
    )
    def update_graph(col_chosen, chose_bin_sizes):
        print(f'update_graph(col_chosen: {col_chosen}, chose_bin_sizes: {chose_bin_sizes})')
        data_results_df: pd.DataFrame = final_dfs_dict[col_chosen].copy()
        # Filter dataframe by chosen bin sizes
        data_results_df = data_results_df[data_results_df.time_bin_size.isin(chose_bin_sizes)]

        unique_sessions: List[str] = data_results_df['session_name'].unique().tolist()
        num_unique_sessions: int = data_results_df['session_name'].nunique(dropna=True) # number of unique sessions, ignoring the NA entries

        ## Extract the unique time bin sizes:
        time_bin_sizes: List[float] = data_results_df['time_bin_size'].unique().tolist()
        num_unique_time_bins: int = data_results_df.time_bin_size.nunique(dropna=True)
        print(f'num_unique_sessions: {num_unique_sessions}, num_unique_time_bins: {num_unique_time_bins}')
        enabled_time_bin_sizes = chose_bin_sizes
        fig, figure_context = _helper_build_figure(data_results_df=data_results_df, histogram_bins=25, earliest_delta_aligned_t_start=earliest_delta_aligned_t_start, latest_delta_aligned_t_end=latest_delta_aligned_t_end, enabled_time_bin_sizes=enabled_time_bin_sizes, main_plot_mode='separate_row_per_session', title=f"{col_chosen}", variable_name=col_chosen)
        # 'delta_aligned_start_t', 'session_name', 'time_bin_size'
        tuples_data = data_results_df[['session_name', 'time_bin_size', 'epoch_idx', 'delta_aligned_start_t']].to_dict(orient='records')
        print(f'tuples_data: {tuples_data}')
        fig.update_traces(customdata=tuples_data)
        fig.update_layout(hovermode='closest') # margin={'l': 40, 'b': 40, 't': 10, 'r': 0},
        return fig


    @callback(
        Output(component_id='tbl-datatable', component_property='data'),
        [Input(component_id='controls-and-radio-item', component_property='value'),
            Input(component_id='time-bin-checkboxes', component_property='value'),
        ]
    )
    def update_datatable(col_chosen, chose_bin_sizes):
        """ captures: final_dfs_dict, all_column_names_flat
        """
        print(f'update_datatable(col_chosen: {col_chosen}, chose_bin_sizes: {chose_bin_sizes})')
        a_df = final_dfs_dict[col_chosen].copy()
        ## prune to relevent columns:
        a_df = a_df[all_column_names_flat]
        # Filter dataframe by chosen bin sizes
        a_df = a_df[a_df.time_bin_size.isin(chose_bin_sizes)]
        data = a_df.to_dict('records')
        return data

    @callback(
        Output('selected-yellow-blue-marginals-graph', 'figure'),
        [Input(component_id='controls-and-radio-item', component_property='value'),
        Input(component_id='time-bin-checkboxes', component_property='value'),
        Input(component_id='tbl-datatable', component_property='selected_rows'),
        Input(component_id='controls-and-graph', component_property='hoverData'),
        ]
    )
    def get_selected_rows(col_chosen, chose_bin_sizes, indices, hoverred_rows):
        print(f'get_selected_rows(col_chosen: {col_chosen}, chose_bin_sizes: {chose_bin_sizes}, indices: {indices}, hoverred_rows: {hoverred_rows})')
        data_results_df: pd.DataFrame = final_dfs_dict[col_chosen].copy()
        data_results_df = data_results_df[data_results_df.time_bin_size.isin(chose_bin_sizes)] # Filter dataframe by chosen bin sizes
        # ## prune to relevent columns:
        data_results_df = data_results_df[all_column_names_flat]

        unique_sessions: List[str] = data_results_df['session_name'].unique().tolist()
        num_unique_sessions: int = data_results_df['session_name'].nunique(dropna=True) # number of unique sessions, ignoring the NA entries

        ## Extract the unique time bin sizes:
        time_bin_sizes: List[float] = data_results_df['time_bin_size'].unique().tolist()
        num_unique_time_bins: int = data_results_df.time_bin_size.nunique(dropna=True)
        # print(f'num_unique_sessions: {num_unique_sessions}, num_unique_time_bins: {num_unique_time_bins}')
        enabled_time_bin_sizes = chose_bin_sizes

        print(f'hoverred_rows: {hoverred_rows}')
        # get_selected_rows(col_chosen: AcrossSession_Laps_per-Epoch, chose_bin_sizes: [0.03, 0.1], indices: None, hoverred_rows: {'points': [{'curveNumber': 26, 'pointNumber': 8, 'pointIndex': 8, 'x': -713.908702568122, 'y': 0.6665361938589899, 'bbox': {'x0': 1506.896, 'x1': 1512.896, 'y0': 283.62, 'y1': 289.62}, 'customdata': {'delta_aligned_start_t': -713.908702568122, 'session_name': 'kdiba_vvp01_one_2006-4-10_12-25-50', 'time_bin_size': 0.03}}]})
        # hoverred_rows:
        hoverred_row_points = hoverred_rows.get('points', [])
        num_hoverred_points: int = len(hoverred_row_points)
        extracted_custom_data = [p['customdata'] for p in hoverred_row_points if (p.get('customdata', None) is not None)] # {'delta_aligned_start_t': -713.908702568122, 'session_name': 'kdiba_vvp01_one_2006-4-10_12-25-50', 'time_bin_size': 0.03}
        num_custom_data_hoverred_points: int = len(extracted_custom_data)

        print(f'extracted_custom_data: {extracted_custom_data}')
        # {'points': [{'curveNumber': 26, 'pointNumber': 8, 'pointIndex': 8, 'x': -713.908702568122, 'y': 0.6665361938589899, 'bbox': {'x0': 1506.896, 'x1': 1512.896, 'y0': 283.62, 'y1': 289.62}, 'customdata': {'delta_aligned_start_t': -713.908702568122, 'session_name': 'kdiba_vvp01_one_2006-4-10_12-25-50', 'time_bin_size': 0.03}}]}
            # selection empty!

        # a_df = final_dfs_dict[col_chosen].copy()
        # ## prune to relevent columns:
        # a_df = a_df[all_column_names_flat]
        # # Filter dataframe by chosen bin sizes
        # a_df = a_df[a_df.time_bin_size.isin(chose_bin_sizes)]
        # data = a_df.to_dict('records')
        if (indices is not None) and (len(indices) > 0):
            selected_rows = data_results_df.iloc[indices, :]
            print(f'\tselected_rows: {selected_rows}')
        else:
            print(f'\tselection empty!')

        if (extracted_custom_data is not None) and (num_custom_data_hoverred_points > 0):
            # selected_rows = data_results_df.iloc[indices, :]
            print(f'\tnum_custom_data_hoverred_points: {num_custom_data_hoverred_points}')
            fig = plot_blue_yellow_points(a_df=data_results_df.copy(), specific_point_list=extracted_custom_data)
        else:
            print(f'\thoverred points empty!')
            fig = go.Figure()

        return fig

    return app


@function_attributes(short_name=None, tags=['plotly', 'scatter', 'hist', 'posterior'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-03-13 15:04', related_items=[])
def build_single_plotly_marginal_scatter_and_hist_over_time(a_decoded_posterior_df: pd.DataFrame, a_target_context: IdentifyingContext, histogram_bins: int = 25, debug_print = False):
    """ builds a single [hist_Long, ScatterTimeSeries, hist_Short] plotly figure, returned a dictionary.
    
    Usage:
        from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import build_single_plotly_marginal_scatter_and_hist_over_time
                
        #INPUTS: a_target_context: IdentifyingContext, a_result: DecodedFilterEpochsResult, a_decoded_marginal_posterior_df: pd.DataFrame, a_decoder: BasePositionDecoder
        _flat_out_figs_dict = {}
        a_fig, a_figure_context = build_single_plotly_marginal_scatter_and_hist_over_time(a_decoded_posterior_df=a_decoded_marginal_posterior_df, a_target_context=a_target_context)
        _flat_out_figs_dict[a_figure_context] = a_fig

        a_fig.show()

    """
    import plotly.io as pio
    template: str = 'plotly_dark' # set plotl template
    pio.templates.default = template
    from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import plotly_pre_post_delta_scatter

    if 'time_bin_size' not in a_decoded_posterior_df:
        ## add the missing column from the context
        found_time_bin_size: float = a_target_context.get('time_bin_size', None)
        assert found_time_bin_size is not None
        a_decoded_posterior_df['time_bin_size'] = float(found_time_bin_size)
        
    assert 'delta_aligned_start_t' in a_decoded_posterior_df
    # plot_row_identifier: str = f'{a_known_decoded_epochs_type.capitalize()} - {masking_bin_fill_mode.capitalize()} decoder' # should be like 'Laps (Masked) from Non-PBE decoder'    
    plot_row_identifier: str = a_target_context.get_description(subset_includelist=['a_known_decoded_epochs_type', 'masking_bin_fill_mode'], include_property_names=True)
    plot_row_identifier = f"{plot_row_identifier} decoder" # should be like 'Laps (Masked) from Non-PBE decoder'"
    fig, figure_context = plotly_pre_post_delta_scatter(data_results_df=deepcopy(a_decoded_posterior_df), data_context=deepcopy(a_target_context), out_scatter_fig=None, 
                                    histogram_variable_name='P_Short', hist_kwargs=dict(), histogram_bins=histogram_bins,
                                    common_plot_kwargs=dict(height=300),
                                    px_scatter_kwargs = dict(x='delta_aligned_start_t', y='P_Short', title=plot_row_identifier))
    fig = fig.update_layout(height=300, margin=dict(t=20, b=0),  # Set top and bottom margins to 0
                    )  # Set your desired height
        

    return fig, figure_context





@function_attributes(short_name=None, tags=['scatter', 'multi-session', 'plot', 'figure', 'plotly', 'IMPORTANT'], input_requires=[], output_provides=[], uses=['_helper_build_figure'], used_by=[], creation_date='2024-01-29 20:47', related_items=[])
def plot_across_sessions_scatter_results(directory: Union[Path, str], concatenated_laps_df: pd.DataFrame, concatenated_ripple_df: pd.DataFrame,
                                          earliest_delta_aligned_t_start: float=0.0, latest_delta_aligned_t_end: float=666.0,
                                          enabled_time_bin_sizes=None, main_plot_mode: str = 'separate_row_per_session',
                                          laps_title_prefix: str = f"Laps", ripple_title_prefix: str = f"Ripples", variable_name: str = 'P_Short',
                                          save_figures=False, figure_save_extension='.png', is_dark_mode:bool=False, debug_print=False):
    """ takes the directory containing the .csv pairs that were exported by `export_marginals_df_csv`

    - Processes both ripple and laps
    - generates a single column of plots with the scatter plot in the middle flanked on both sides by the Pre/Post-delta histograms


    Produces and then saves figures out the the f'{directory}/figures/' subfolder

    Unknowingly captured: session_name

    - [ ] Truncate each session to their start/end instead of the global x bounds.

    main_plot_mode='separate_row_per_session'
    main_plot_mode='separate_row_per_session'

    """
    from pyphocorehelpers.Filesystem.path_helpers import file_uri_from_path

    # BEGIN FUNCTION BODY ________________________________________________________________________________________________ #
    if not isinstance(directory, Path):
        directory = Path(directory).resolve()
    assert directory.exists()
    print(f'plot_across_sessions_results(directory: {directory})')
    if save_figures:
        # Create a 'figures' subfolder if it doesn't exist
        figures_folder = Path(directory, 'figures')
        figures_folder.mkdir(parents=False, exist_ok=True)
        assert figures_folder.exists()
        print(f'\tfigures_folder: {file_uri_from_path(figures_folder)}')

    # Create an empty list to store the figures
    all_figures = []

    ## delta_t aligned:
    if concatenated_laps_df is not None:
        # num_unique_sessions: int = len(concatenated_laps_df['session_name'].unique())
        # Create a bubble chart for laps
        laps_num_unique_sessions: int = concatenated_laps_df.session_name.nunique(dropna=True) # number of unique sessions, ignoring the NA entries
        laps_num_unique_time_bins: int = concatenated_laps_df.time_bin_size.nunique(dropna=True)
        laps_title_string_suffix: str = f'{laps_num_unique_sessions} Sessions'
        laps_title: str = f"{laps_title_prefix} - {laps_title_string_suffix}"
        fig_laps, figure_laps_context = _helper_build_figure(data_results_df=concatenated_laps_df, histogram_bins=25, earliest_delta_aligned_t_start=earliest_delta_aligned_t_start, latest_delta_aligned_t_end=latest_delta_aligned_t_end, enabled_time_bin_sizes=enabled_time_bin_sizes, main_plot_mode=main_plot_mode, title=laps_title, variable_name=variable_name, is_dark_mode=is_dark_mode)
    else:
        fig_laps = None


    # Create a bubble chart for ripples\
    if concatenated_ripple_df is not None:
        # num_unique_sessions: int = len(concatenated_ripple_df['session_name'].unique())
        ripple_num_unique_sessions: int = concatenated_ripple_df.session_name.nunique(dropna=True) # number of unique sessions, ignoring the NA entries
        ripple_num_unique_time_bins: int = concatenated_ripple_df.time_bin_size.nunique(dropna=True)
        ripple_title_string_suffix: str = f'{ripple_num_unique_sessions} Sessions'
        ripple_title: str = f"{ripple_title_prefix} - {ripple_title_string_suffix}"
        fig_ripples, figure_ripples_context = _helper_build_figure(data_results_df=concatenated_ripple_df, histogram_bins=25, earliest_delta_aligned_t_start=earliest_delta_aligned_t_start, latest_delta_aligned_t_end=latest_delta_aligned_t_end, enabled_time_bin_sizes=enabled_time_bin_sizes, main_plot_mode=main_plot_mode, title=ripple_title, variable_name=variable_name, is_dark_mode=is_dark_mode)
    else:
        fig_ripples = None

    if save_figures:
        # Save the figures to the 'figures' subfolder
        assert figure_save_extension is not None
        if isinstance(figure_save_extension, str):
             figure_save_extension = [figure_save_extension] # a list containing only this item

        print(f'\tsaving figures...')
        for a_fig_save_extension in figure_save_extension:
            if a_fig_save_extension.lower() == '.html':
                 a_save_fn = lambda a_fig, a_save_name: a_fig.write_html(a_save_name)
            else:
                 a_save_fn = lambda a_fig, a_save_name: a_fig.write_image(a_save_name)

            if fig_laps is not None:
                fig_laps_name = Path(figures_folder, f"{laps_title_string_suffix.replace(' ', '-')}_{laps_title_prefix.lower()}_marginal{a_fig_save_extension}").resolve()
                print(f'\tsaving "{file_uri_from_path(fig_laps_name)}"...')
                a_save_fn(fig_laps, fig_laps_name)
                
            if fig_ripples is not None:
                fig_ripple_name = Path(figures_folder, f"{ripple_title_string_suffix.replace(' ', '-')}_{ripple_title_prefix.lower()}_marginal{a_fig_save_extension}").resolve()
                print(f'\tsaving "{file_uri_from_path(fig_ripple_name)}"...')
                a_save_fn(fig_ripples, fig_ripple_name)


    # Append both figures to the list
    _out_list = []
    # if fig_laps is not None:
    _out_list.append(fig_laps)
        
    # if fig_ripples is not None:
    _out_list.append(fig_ripples)

    all_figures.append(tuple(_out_list))

    return all_figures



@function_attributes(short_name=None, tags=['plotly', 'scatter'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2025-03-17 12:27', related_items=[])
def build_single_plotly_marginal_scatter_and_hist_over_time(a_decoded_posterior_df: pd.DataFrame, a_target_context: IdentifyingContext, histogram_bins: int = 25, x:str='delta_aligned_start_t', y:str='P_Short', debug_print = False):
    """ adds new tracks
    
    Adds 3 tracks like: ['ContinuousDecode_longnon-PBE-pseudo2D marginals', 'ContinuousDecode_shortnon-PBE-pseudo2D marginals', 'non-PBE_marginal_over_track_ID_ContinuousDecode - t_bin_size: 0.05']

    
    from pyphoplacecellanalysis.Pho2D.plotly.Extensions.plotly_helpers import build_single_plotly_marginal_scatter_and_hist_over_time
    
    ## Compute and plot the new tracks:
    non_PBE_all_directional_pf1D_Decoder, pseudo2D_continuous_specific_decoded_result, continuous_decoded_results_dict, non_PBE_marginal_over_track_ID, (time_bin_containers, time_window_centers) = nonPBE_results._build_merged_joint_placefields_and_decode(spikes_df=deepcopy(get_proper_global_spikes_df(curr_active_pipeline)))
    unique_added_track_identifiers = nonPBE_results.add_to_SpikeRaster2D_tracks(active_2d_plot=active_2d_plot, non_PBE_all_directional_pf1D_Decoder=non_PBE_all_directional_pf1D_Decoder, pseudo2D_continuous_specific_decoded_result=pseudo2D_continuous_specific_decoded_result, continuous_decoded_results_dict=continuous_decoded_results_dict, non_PBE_marginal_over_track_ID=non_PBE_marginal_over_track_ID, time_window_centers=time_window_centers)
    
    _flat_out_figs_dict = {}
    
    
    _flat_out_figs_dict[figure_context] = fig
    
    """
    import plotly.io as pio
    template: str = 'plotly_dark' # set plotl template
    pio.templates.default = template

    if 'time_bin_size' not in a_decoded_posterior_df:
        ## add the missing column from the context
        found_time_bin_size: float = a_target_context.get('time_bin_size', None)
        assert found_time_bin_size is not None
        a_decoded_posterior_df['time_bin_size'] = float(found_time_bin_size)
        
    assert x in a_decoded_posterior_df
    # plot_row_identifier: str = f'{a_known_decoded_epochs_type.capitalize()} - {masking_bin_fill_mode.capitalize()} decoder' # should be like 'Laps (Masked) from Non-PBE decoder'    
    plot_row_identifier: str = a_target_context.get_description(subset_includelist=['known_named_decoding_epochs_type', 'masked_time_bin_fill_type'], include_property_names=True, key_value_separator=':', separator='|', replace_separator_in_property_names='-')
    plot_row_identifier = f"{plot_row_identifier} decoder" # should be like 'Laps (Masked) from Non-PBE decoder'"
    fig, figure_context = plotly_pre_post_delta_scatter(data_results_df=deepcopy(a_decoded_posterior_df), data_context=deepcopy(a_target_context), out_scatter_fig=None, 
                                    histogram_variable_name=y, hist_kwargs=dict(), histogram_bins=histogram_bins,
                                    common_plot_kwargs=dict(),
                                    px_scatter_kwargs = dict(x=x, y=y, title=plot_row_identifier))
    return fig, figure_context

