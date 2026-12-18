"""Track-identity summary bars for Figure S4 / S8.

Synthetic sessions exercise metric selection, Laps-as-control, overlay predicates,
split groups, time-bin separation, and the four-bar export. They do not load lab pickles.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

tests_folder = Path(os.path.dirname(__file__))
root_project_folder = tests_folder.parent
src_folder = root_project_folder.joinpath('src')
if str(src_folder) not in sys.path:
    sys.path.insert(0, str(src_folder))

from pyphoplacecellanalysis.SpecificResults.PhoDiba2023Paper import FigureS8, PrePostDeltaDistributionComparison


_FAST_ANALYSIS = dict(n_bootstrap=40, n_permutations=32, random_state=0)


def _rows(animal: str, session: str, period: str, values, *, time_bin_size: float = 0.075, novel: bool = False, sig: bool = True) -> list:
    rows = []
    for bin_i, value in enumerate(values):
        short_like = float(value) > 0.5
        rows.append(dict(
            animal=animal,
            session_name=session,
            pre_post_delta_category=period,
            P_Short=float(value),
            time_bin_size=float(time_bin_size),
            is_novel_exposure=bool(novel),
            sig_spearman_z=bool(sig) and (not short_like or period != 'post-delta'),
            parent_epoch_id=f'{session}|{period}|{bin_i // 2}',
        ))
    ## END for bin_i, value in enumerate(values)...

    return rows


def _frame(kind: str) -> pd.DataFrame:
    """Two animals. Post-Δ laps are short-like; post-Δ PBEs are a 3:1 short:long mix (fraction 0.75, mean 0.55)."""
    values = {
        'pre-delta': [0.1, 0.1, 0.2, 0.5],
        'post-delta': [0.9, 0.9, 0.9, 0.9] if kind == 'laps' else [0.6, 0.6, 0.2, 0.8],
    }
    rows = []
    for animal, session, novel in (('gor01', 'gor01_s1', False), ('vvp01', 'vvp01_s1', True)):
        for period, period_values in values.items():
            rows.extend(_rows(animal, session, period, period_values, novel=novel))
        ## END for period, period_values in values.items()...

    ## END for animal, session, novel in (('gor01', 'gor01_s1', False), ('vvp01', 'vvp01_s1', True))...

    return pd.DataFrame(rows)


def _predicates():
    def _sig_spearman_z(df: pd.DataFrame) -> pd.Series:
        return df['sig_spearman_z'].astype(bool)

    def _is_not_novel_exposure(df: pd.DataFrame) -> pd.Series:
        return ~df['is_novel_exposure'].astype(bool)

    def _is_long_duration(df: pd.DataFrame) -> pd.Series:
        return df['keep_constraint'].astype(bool)

    return dict(sig_spearman_z=_sig_spearman_z, is_not_novel_exposure=_is_not_novel_exposure, is_long_duration=_is_long_duration)


class TestTrackIdentitySummaryBars(unittest.TestCase):


    def test_metric_selector_defaults(self):
        empty = {}
        selected = FigureS8.consume_summary_bar_figure_config(empty)
        self.assertEqual(selected['summary_bar_primary'], 'extreme_occupancy')
        self.assertTrue(selected['primary_is_extreme'])
        self.assertFalse(selected['primary_is_track_identity'])
        self.assertEqual(empty, {})

        removed = {'enable_extreme_occupancy_summary_bars': False, 'enabled_epoch_kinds': ('PBEs',)}
        with self.assertRaises(ValueError):
            FigureS8.consume_summary_bar_figure_config(removed)
        self.assertEqual(removed, {'enabled_epoch_kinds': ('PBEs',)})

        explicit_mean = {'summary_bar_primary': 'mean_P_Short'}
        self.assertEqual(FigureS8.consume_summary_bar_figure_config(explicit_mean)['summary_bar_primary'], 'mean_P_Short')

        figure_s8 = {
            'summary_bar_primary': 'track_identity',
            'enabled_epoch_kinds': ('PBEs',),
            'overlay_filter_panels': (('S8a', 'sig_spearman_z'),),
            'track_identity_analysis_kwargs': dict(n_bootstrap=10),
            'track_identity_summary_bar_kwargs': dict(ylabel='Fraction of short-like decoded time bins'),
            'summary_bar_kwargs': dict(title='should stay with mean bars'),
        }
        selected_track = FigureS8.consume_summary_bar_figure_config(figure_s8)
        self.assertEqual(selected_track['summary_bar_primary'], 'track_identity')
        self.assertTrue(selected_track['primary_is_track_identity'])
        self.assertFalse(selected_track['primary_is_extreme'])
        self.assertEqual(selected_track['track_identity_analysis_kwargs'], dict(n_bootstrap=10))
        self.assertNotIn('summary_bar_primary', figure_s8)
        self.assertNotIn('track_identity_analysis_kwargs', figure_s8)
        self.assertNotIn('track_identity_summary_bar_kwargs', figure_s8)
        self.assertNotIn('summary_bar_kwargs', figure_s8)
        self.assertEqual(figure_s8['enabled_epoch_kinds'], ('PBEs',))
        self.assertEqual(figure_s8['overlay_filter_panels'], (('S8a', 'sig_spearman_z'),))

        with self.assertRaises(ValueError):
            FigureS8.consume_summary_bar_figure_config({'summary_bar_primary': 'not_a_metric'})
        with self.assertRaises(TypeError):
            FigureS8._filter_track_identity_analysis_kwargs({'not_a_parameter': 1})


    def test_short_like_fraction_is_not_mean_p_short_or_extreme_occupancy(self):
        laps_df = _frame('laps')
        pbe_df = _frame('pbes')
        bundle = FigureS8.compute_track_identity_summary_groups(laps_df, pbe_df, analysis_kwargs=_FAST_ANALYSIS)
        analysis = bundle['groups']['all']['analysis']
        self.assertEqual(bundle['grouping'], 'pooled')
        self.assertFalse(analysis.get('skipped', False))
        pbe_summary = analysis['pbes']['session_summary'].set_index('session')
        self.assertTrue(np.allclose(pbe_summary['mean_post'].to_numpy(dtype=float), 0.75))
        self.assertTrue(np.allclose(pbe_summary['mean_P_short_post'].to_numpy(dtype=float), 0.55))
        laps_summary = analysis['laps']['session_summary'].set_index('session')
        self.assertTrue(np.allclose(laps_summary['mean_pre'].to_numpy(dtype=float), 0.0))
        self.assertTrue(np.allclose(laps_summary['mean_post'].to_numpy(dtype=float), 1.0))
        self.assertTrue((laps_summary['frac_tied_or_unclassified_pre'] > 0).all())
        planned = set(analysis['planned_tests_df']['test'])
        self.assertTrue({'pre_delta_pbe_long_like', 'post_delta_pbe_approximately_balanced', 'post_delta_laps_short_like', 'post_delta_pbe_less_short_like_than_laps', 'event_type_by_period_interaction'}.issubset(planned))
        self.assertIn('estimate', analysis['interaction'])
        self.assertIn('effect_ci', analysis['interaction'])
        self.assertIn('mean_normalized_entropy_post', pbe_summary.columns)
        self.assertIsNotNone(analysis['event_weighted_sensitivity'])
        self.assertEqual(int(analysis['n_complete_sessions']), 2)
        self.assertIsNone(FigureS8._track_identity_plot_payload(analysis['pbes']).get('p_value'))
        self.assertIsNotNone(analysis['pbes'].get('p_value'))

        extreme = PrePostDeltaDistributionComparison.compute_extreme_context_occupancy(pbe_df, n_permutations=32, random_state=0)
        self.assertFalse(np.allclose(extreme['session_summary']['mean_post'].to_numpy(dtype=float), pbe_summary['mean_post'].to_numpy(dtype=float)))


    def test_figure_s8_overlays_keep_unfiltered_laps_for_pbe_only_predicates(self):
        """PBEs-only scatter configs still pass Laps into this summary. PBE predicates do not filter that control."""
        laps_df = _frame('laps')
        pbe_df = _frame('pbes')
        predicates = _predicates()
        bundle = FigureS8.compute_track_identity_summary_groups(
            laps_df, pbe_df,
            overlay_filter_panels=(('S8a', 'sig_spearman_z'), ('S4a', 'is_not_novel_exposure')),
            additional_filter_predicates=predicates,
            analysis_kwargs=_FAST_ANALYSIS,
        )
        analysis = bundle['groups']['all']['analysis']
        overlays = bundle['groups']['all']['overlay_analyses']
        spearman = overlays['sig_spearman_z']
        prior = overlays['is_not_novel_exposure']
        self.assertFalse(spearman.get('skipped', False))
        self.assertFalse(prior.get('skipped', False))
        main_laps = analysis['laps']['session_summary'].set_index('session')['mean_post']
        spearman_laps = spearman['laps']['session_summary'].set_index('session')['mean_post']
        pd.testing.assert_series_equal(main_laps.sort_index(), spearman_laps.sort_index())
        self.assertTrue(np.allclose(spearman['pbes']['session_summary']['mean_post'].to_numpy(dtype=float), 0.0))
        self.assertLess(int(prior['laps']['n_sessions']), int(analysis['laps']['n_sessions']))
        self.assertEqual(bundle['groups']['all']['overlay_plot_series'][0]['label'], 'spearman-Passing')
        self.assertEqual(bundle['groups']['all']['overlay_plot_series'][0]['color'], FigureS8.overlay_filter_passing_color('sig_spearman_z'))
        self.assertEqual(bundle['groups']['all']['overlay_plot_series'][1]['label'], 'prior Short exposure')


    def test_laps_control_is_built_without_an_enabled_epoch_kind_argument(self):
        laps = pd.DataFrame({'keep_constraint': [True, False], 'P_Short': [0.2, 0.9], 'animal': ['gor01', 'gor01']})
        pbes = pd.DataFrame({'keep_constraint': [False, True], 'P_Short': [0.1, 0.8], 'animal': ['gor01', 'vvp01']})
        captured = {
            'base_df_dict_dict': {'_perTimeBin': {'Laps': laps, 'PBEs': pbes}},
            'base_constraint_keys_dict': {'_perTimeBin': ('is_long_duration',)},
        }
        laps_out, pbes_out = FigureS8._final_per_time_bin_track_identity_frames(captured, _predicates())
        self.assertEqual(laps_out['P_Short'].tolist(), [0.2])
        self.assertEqual(pbes_out['P_Short'].tolist(), [0.8])


    def test_split_groups_and_time_bins_are_not_pooled(self):
        rows = []
        for animal, post_pbe in (('gor01', 0.1), ('vvp01', 0.9)):
            session = f'{animal}_s1'
            for kind, post_value in (('laps', 0.9), ('pbes', post_pbe)):
                rows.append((kind, _rows(animal, session, 'pre-delta', [0.1, 0.1])))
                rows.append((kind, _rows(animal, session, 'post-delta', [post_value, post_value])))
            ## END for kind, post_value in (('laps', 0.9), ('pbes', post_pbe))...

        ## END for animal, post_pbe in (('gor01', 0.1), ('vvp01', 0.9))...
        laps_df = pd.DataFrame([row for kind, batch in rows if kind == 'laps' for row in batch])
        pbe_df = pd.DataFrame([row for kind, batch in rows if kind == 'pbes' for row in batch])
        split = FigureS8.compute_track_identity_summary_groups(laps_df, pbe_df, analysis_kwargs=_FAST_ANALYSIS, split_by_column='animal')
        self.assertEqual(split['grouping'], 'animal')
        self.assertEqual(split['groups']['gor01']['analysis']['pbes']['session_summary']['mean_post'].iloc[0], 0.0)
        self.assertEqual(split['groups']['vvp01']['analysis']['pbes']['session_summary']['mean_post'].iloc[0], 1.0)

        tbin_rows_laps = _rows('gor01', 'gor01_s1', 'pre-delta', [0.1, 0.1], time_bin_size=0.025) + _rows('gor01', 'gor01_s1', 'post-delta', [0.9, 0.9], time_bin_size=0.025)
        tbin_rows_laps += _rows('gor01', 'gor01_s1', 'pre-delta', [0.1, 0.1], time_bin_size=0.05) + _rows('gor01', 'gor01_s1', 'post-delta', [0.9, 0.9], time_bin_size=0.05)
        tbin_rows_pbe = _rows('gor01', 'gor01_s1', 'pre-delta', [0.1, 0.1], time_bin_size=0.025) + _rows('gor01', 'gor01_s1', 'post-delta', [0.1, 0.1], time_bin_size=0.025)
        tbin_rows_pbe += _rows('gor01', 'gor01_s1', 'pre-delta', [0.1, 0.1], time_bin_size=0.05) + _rows('gor01', 'gor01_s1', 'post-delta', [0.9, 0.9], time_bin_size=0.05)
        tbin = FigureS8.compute_track_identity_summary_groups(pd.DataFrame(tbin_rows_laps), pd.DataFrame(tbin_rows_pbe), analysis_kwargs=_FAST_ANALYSIS, color_by_time_bin_size=True)
        self.assertEqual(tbin['grouping'], 'time_bin_size')
        self.assertEqual(set(tbin['group_order']), {'0.025', '0.05'})
        self.assertEqual(tbin['groups']['0.025']['analysis']['pbes']['session_summary']['mean_post'].iloc[0], 0.0)
        self.assertEqual(tbin['groups']['0.05']['analysis']['pbes']['session_summary']['mean_post'].iloc[0], 1.0)
        warned = FigureS8.compute_track_identity_summary_groups(pd.DataFrame(tbin_rows_laps), pd.DataFrame(tbin_rows_pbe), analysis_kwargs=_FAST_ANALYSIS, color_by_time_bin_size=False)
        self.assertEqual(warned['grouping'], 'time_bin_size')
        self.assertEqual(len(warned['group_order']), 2)


    def test_missing_paired_periods_are_skipped_or_dropped(self):
        laps_df = _frame('laps')
        pbe_df = _frame('pbes')
        laps_df = laps_df.loc[~((laps_df['session_name'] == 'vvp01_s1') & (laps_df['pre_post_delta_category'] == 'post-delta'))].copy()
        partial = FigureS8.compute_track_identity_summary_groups(laps_df, pbe_df, analysis_kwargs=_FAST_ANALYSIS)
        self.assertEqual(int(partial['groups']['all']['analysis']['n_complete_sessions']), 1)

        pre_only = pbe_df.loc[pbe_df['pre_post_delta_category'] == 'pre-delta'].copy()
        skipped = FigureS8.compute_track_identity_summary_groups(laps_df, pre_only, analysis_kwargs=_FAST_ANALYSIS)
        self.assertTrue(skipped['groups']['all']['analysis']['skipped'])


    def test_summary_exports_use_distinct_filenames_and_ylabels(self):
        laps_df = _frame('laps')
        pbe_df = _frame('pbes')
        analysis = FigureS8.compute_track_identity_summary_groups(laps_df, pbe_df, analysis_kwargs=_FAST_ANALYSIS)['groups']['all']['analysis']
        extreme = PrePostDeltaDistributionComparison.compute_extreme_context_occupancy(laps_df, n_permutations=32, random_state=0)
        extreme_pbe = PrePostDeltaDistributionComparison.compute_extreme_context_occupancy(pbe_df, n_permutations=32, random_state=0)
        with TemporaryDirectory() as tmp:
            export_folder = Path(tmp)
            extreme_out = PrePostDeltaDistributionComparison.plot_fig2_style_summary_four_bar(
                extreme, extreme_pbe,
                ylabel=r'Session extreme-bin fraction',
                title=r'Pre Short-like vs post Long-like',
                fig_file_name='Figure S8_SummaryStats_all_perTimeBin',
                fignum='Figure S8_SummaryStats_all_perTimeBin',
                save_figure=True, export_folder=export_folder, defer_show=True, write_png=False,
            )
            track_out = PrePostDeltaDistributionComparison.plot_fig2_style_summary_four_bar(
                FigureS8._track_identity_plot_payload(analysis['laps']),
                FigureS8._track_identity_plot_payload(analysis['pbes']),
                ylabel='Fraction of short-like decoded time bins',
                title='Decoded track identity across Δ',
                laps_panel_title=None, pbe_panel_title=None, laps_panel_metric_name='', pbe_panel_metric_name='',
                fig_file_name='Figure S8_SummaryStats_track_identity_all_perTimeBin',
                fignum='Figure S8_SummaryStats_track_identity_all_perTimeBin',
                save_figure=True, export_folder=export_folder, defer_show=True, write_png=False,
            )
            extreme_names = [Path(path).name for path in (extreme_out.get('saved_paths') or [])]
            track_names = [Path(path).name for path in (track_out.get('saved_paths') or [])]
            self.assertTrue(extreme_names)
            self.assertTrue(track_names)
            self.assertTrue(all('track_identity' not in name for name in extreme_names))
            self.assertTrue(any('track_identity' in name for name in track_names))
            self.assertEqual(extreme_out['ax'].get_ylabel(), r'Session extreme-bin fraction')
            self.assertEqual(track_out['ax'].get_ylabel(), 'Fraction of short-like decoded time bins')
            self.assertIsNone(track_out['laps_p_value'])
            self.assertIsNone(track_out['pbe_p_value'])
            self.assertFalse(np.allclose(np.concatenate(track_out['y_values']), np.concatenate(extreme_out['y_values'])))
        plt.close('all')


if __name__ == '__main__':
    unittest.main()
