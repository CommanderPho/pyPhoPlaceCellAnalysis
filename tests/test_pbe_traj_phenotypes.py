"""Synthetic tests for dual-method traj-like PBE phenotype taxonomy."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

tests_folder = Path(__file__).parent
root_project_folder = tests_folder.parent
src_folder = root_project_folder.joinpath('src')
if str(src_folder) not in sys.path:
    sys.path.insert(0, str(src_folder))

for _mod_name in (
    'PyQt5Singleton', 'plotly', 'plotly.express', 'plotly.graph_objects', 'awkward', 'pyqtgraph',
    'pyvista', 'pyvistaqt', 'vtk', 'vtkmodules', 'sip', 'vedo',
    'pyphoplacecellanalysis.Pho3D.PyVista.animations',
    'pyphoplacecellanalysis.PhoPositionalData.plotting.placefield',
    'pyphoplacecellanalysis.PhoPositionalData.plotting',
):
    sys.modules.setdefault(_mod_name, MagicMock())
## END for _mod_name in (...)...

from pyphoplacecellanalysis.Analysis.Decoder.pbe_traj_phenotypes import (
    TrajLikeMethod,
    TrajPhenotype,
    classify_both_methods,
    classify_parent_epochs_from_traj_runs,
    qualify_traj_runs,
    runs_from_flow_trajectories_df,
    runs_from_spatial_subsequences_df,
)


def _import_across_session_helpers():
    for _heavy in (
        'pyphoplacecellanalysis.SpecificResults.PhoDiba2023Paper',
        'pyphoplacecellanalysis.General.Pipeline.Stages.DisplayFunctions.MultiContextComparingDisplayFunctions.LongShortTrackComparingDisplayFunctions',
        'pyphoplacecellanalysis.PhoPositionalData.plotting',
        'pyphoplacecellanalysis.PhoPositionalData.plotting.placefield',
        'pyphoplacecellanalysis.Pho3D.PyVista.animations',
        'vedo',
    ):
        sys.modules.setdefault(_heavy, MagicMock())
    ## END for _heavy in (...)...
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionHelpers
    return AcrossSessionHelpers


def _parent_epochs():
    return pd.DataFrame([
        {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5},
        {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 1, 'parent_epoch_start': 200.0, 'parent_epoch_stop': 200.4},
        {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 2, 'parent_epoch_start': 300.0, 'parent_epoch_stop': 300.3},
        {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 3, 'parent_epoch_start': 400.0, 'parent_epoch_stop': 400.2},
    ])


class TestPBETrajPhenotypes(unittest.TestCase):
    def test_flow_adapter_maps_score_to_quality(self):
        flow_df = pd.DataFrame([{
            'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0,
            'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
            'decoder_name': 'long_LR', 'start_t': 100.05, 'end_t': 100.20,
            'n_bins': 5, 'score': 1.25,
        }])
        runs = runs_from_flow_trajectories_df(flow_df)
        self.assertEqual(len(runs), 1)
        self.assertAlmostEqual(float(runs['quality'].iloc[0]), 1.25)
        self.assertEqual(str(runs['track_context'].iloc[0]), 'Long')
        self.assertEqual(str(runs['method'].iloc[0]), TrajLikeMethod.flow.value)

    def test_spatial_adapter_maps_n_member_bins_and_detects_concurrent_via_overlap(self):
        spatial_df = pd.DataFrame([
            {
                'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0,
                'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
                'joint_subsequence_idx': 0, 'decoder_name': 'long_LR', 'direction': 1,
                'start_t': 100.05, 'end_t': 100.25, 'start_bin': 1, 'end_bin': 5,
                'n_member_bins': 5, 'n_intrusion_bins': 0, 'total_distance_traveled': 40.0,
                'track_coverage_score': 0.4, 'n_decoders_in_joint': 2,
            },
            {
                'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0,
                'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
                'joint_subsequence_idx': 0, 'decoder_name': 'short_LR', 'direction': 1,
                'start_t': 100.10, 'end_t': 100.30, 'start_bin': 2, 'end_bin': 6,
                'n_member_bins': 5, 'n_intrusion_bins': 0, 'total_distance_traveled': 35.0,
                'track_coverage_score': 0.35, 'n_decoders_in_joint': 2,
            },
        ])
        runs = runs_from_spatial_subsequences_df(spatial_df)
        self.assertEqual(len(runs), 2)
        self.assertEqual(int(runs['n_bins'].iloc[0]), 5)
        self.assertIn('n_decoders_in_joint', runs.columns)
        phenotypes = classify_parent_epochs_from_traj_runs(runs, parent_epochs_df=_parent_epochs().iloc[[0]], method=TrajLikeMethod.spatial_pli.value)
        self.assertEqual(str(phenotypes['phenotype'].iloc[0]), TrajPhenotype.concurrent.value)

    def test_concurrent_from_overlapping_flow_runs(self):
        flow_df = pd.DataFrame([
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
             'decoder_name': 'long_LR', 'start_t': 100.05, 'end_t': 100.25, 'n_bins': 5, 'score': 2.0},
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
             'decoder_name': 'short_LR', 'start_t': 100.10, 'end_t': 100.30, 'n_bins': 5, 'score': 1.5},
        ])
        phenotypes = classify_parent_epochs_from_traj_runs(runs_from_flow_trajectories_df(flow_df), parent_epochs_df=_parent_epochs().iloc[[0]], method='flow')
        self.assertEqual(str(phenotypes['phenotype'].iloc[0]), TrajPhenotype.concurrent.value)
        self.assertTrue(bool(phenotypes['is_concurrent'].iloc[0]))

    def test_time_multiplex_non_overlapping_long_then_short(self):
        flow_df = pd.DataFrame([
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 1, 'parent_epoch_start': 200.0, 'parent_epoch_stop': 200.4,
             'decoder_name': 'long_RL', 'start_t': 200.05, 'end_t': 200.15, 'n_bins': 4, 'score': 1.0},
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 1, 'parent_epoch_start': 200.0, 'parent_epoch_stop': 200.4,
             'decoder_name': 'short_RL', 'start_t': 200.20, 'end_t': 200.35, 'n_bins': 4, 'score': 1.1},
        ])
        phenotypes = classify_parent_epochs_from_traj_runs(runs_from_flow_trajectories_df(flow_df), parent_epochs_df=_parent_epochs().iloc[[1]], method='flow')
        self.assertEqual(str(phenotypes['phenotype'].iloc[0]), TrajPhenotype.time_multiplex.value)
        self.assertTrue(bool(phenotypes['is_time_multiplex'].iloc[0]))

    def test_solo_context_single_decoder(self):
        flow_df = pd.DataFrame([
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 2, 'parent_epoch_start': 300.0, 'parent_epoch_stop': 300.3,
             'decoder_name': 'long_RL', 'start_t': 300.05, 'end_t': 300.20, 'n_bins': 4, 'score': 0.8},
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 2, 'parent_epoch_start': 300.0, 'parent_epoch_stop': 300.3,
             'decoder_name': 'long_LR', 'start_t': 300.22, 'end_t': 300.28, 'n_bins': 3, 'score': 0.5},
        ])
        phenotypes = classify_parent_epochs_from_traj_runs(runs_from_flow_trajectories_df(flow_df), parent_epochs_df=_parent_epochs().iloc[[2]], method='flow')
        self.assertEqual(str(phenotypes['phenotype'].iloc[0]), TrajPhenotype.solo_context.value)
        self.assertEqual(str(phenotypes['dominant_track_context'].iloc[0]), 'Long')

    def test_non_replay_empty_runs_with_parent_universe(self):
        phenotypes = classify_parent_epochs_from_traj_runs(pd.DataFrame(), parent_epochs_df=_parent_epochs().iloc[[3]], method='flow')
        self.assertEqual(len(phenotypes), 1)
        self.assertEqual(str(phenotypes['phenotype'].iloc[0]), TrajPhenotype.non_replay.value)
        self.assertTrue(bool(phenotypes['is_non_replay'].iloc[0]))

    def test_overlap_beats_multiplex_when_both_patterns_present(self):
        # overlapping long/short plus a later short-only run — still concurrent
        flow_df = pd.DataFrame([
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
             'decoder_name': 'long_LR', 'start_t': 100.05, 'end_t': 100.20, 'n_bins': 4, 'score': 1.0},
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
             'decoder_name': 'short_LR', 'start_t': 100.10, 'end_t': 100.22, 'n_bins': 4, 'score': 1.0},
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
             'decoder_name': 'short_RL', 'start_t': 100.30, 'end_t': 100.40, 'n_bins': 4, 'score': 0.9},
        ])
        phenotypes = classify_parent_epochs_from_traj_runs(runs_from_flow_trajectories_df(flow_df), parent_epochs_df=_parent_epochs().iloc[[0]], method='flow')
        self.assertEqual(str(phenotypes['phenotype'].iloc[0]), TrajPhenotype.concurrent.value)

    def test_qualify_filters_short_and_low_quality(self):
        runs = pd.DataFrame([
            {'n_bins': 5, 'quality': 1.0, 'decoder_name': 'long_LR', 'start_t': 0.0, 'end_t': 0.1},
            {'n_bins': 2, 'quality': 5.0, 'decoder_name': 'long_LR', 'start_t': 0.2, 'end_t': 0.3},
            {'n_bins': 5, 'quality': 0.0, 'decoder_name': 'short_LR', 'start_t': 0.4, 'end_t': 0.5},
        ])
        kept = qualify_traj_runs(runs, quality_thresh=0.5, min_bins=3)
        self.assertEqual(len(kept), 1)
        self.assertAlmostEqual(float(kept['quality'].iloc[0]), 1.0)

    def test_classify_both_methods_and_disagreement(self):
        # spatial: concurrent overlap; flow: only long solo
        spatial_df = pd.DataFrame([
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
             'decoder_name': 'long_LR', 'start_t': 100.05, 'end_t': 100.25, 'n_member_bins': 5, 'track_coverage_score': 0.5, 'n_decoders_in_joint': 2},
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
             'decoder_name': 'short_LR', 'start_t': 100.10, 'end_t': 100.30, 'n_member_bins': 5, 'track_coverage_score': 0.4, 'n_decoders_in_joint': 2},
        ])
        flow_df = pd.DataFrame([
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
             'decoder_name': 'long_LR', 'start_t': 100.05, 'end_t': 100.25, 'n_bins': 5, 'score': 1.0},
        ])
        both = classify_both_methods(spatial_df, flow_df, parent_epochs_df=_parent_epochs().iloc[[0]])
        self.assertIn(TrajLikeMethod.spatial_pli.value, both)
        self.assertIn(TrajLikeMethod.flow.value, both)
        self.assertEqual(str(both['spatial_pli']['phenotype'].iloc[0]), TrajPhenotype.concurrent.value)
        self.assertEqual(str(both['flow']['phenotype'].iloc[0]), TrajPhenotype.solo_context.value)

    def test_merge_onto_fat_prefixes_and_agreement(self):
        fat_df = pd.DataFrame([
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'known_named_decoding_epochs_type': 'ripple',
             'parent_epoch_start_t': 100.0, 'parent_epoch_end_t': 100.5, 'epoch_idx': 0},
            {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'known_named_decoding_epochs_type': 'ripple',
             'parent_epoch_start_t': 200.0, 'parent_epoch_end_t': 200.4, 'epoch_idx': 1},
        ])
        phenotypes_by_method = {
            'spatial_pli': pd.DataFrame([
                {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
                 'method': 'spatial_pli', 'phenotype': 'concurrent', 'is_concurrent': True, 'is_time_multiplex': False, 'is_solo_context': False, 'is_non_replay': False,
                 'n_qualifying_runs': 2, 'n_active_decoders': 2, 'n_active_track_contexts': 2, 'max_concurrent_decoders': 2, 'coverage_frac': 0.5, 'dominant_track_context': 'Long', 'best_quality': 1.0},
                {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 1, 'parent_epoch_start': 200.0, 'parent_epoch_stop': 200.4,
                 'method': 'spatial_pli', 'phenotype': 'solo_context', 'is_concurrent': False, 'is_time_multiplex': False, 'is_solo_context': True, 'is_non_replay': False,
                 'n_qualifying_runs': 1, 'n_active_decoders': 1, 'n_active_track_contexts': 1, 'max_concurrent_decoders': 1, 'coverage_frac': 0.3, 'dominant_track_context': 'Long', 'best_quality': 0.8},
            ]),
            'flow': pd.DataFrame([
                {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 0, 'parent_epoch_start': 100.0, 'parent_epoch_stop': 100.5,
                 'method': 'flow', 'phenotype': 'solo_context', 'is_concurrent': False, 'is_time_multiplex': False, 'is_solo_context': True, 'is_non_replay': False,
                 'n_qualifying_runs': 1, 'n_active_decoders': 1, 'n_active_track_contexts': 1, 'max_concurrent_decoders': 1, 'coverage_frac': 0.4, 'dominant_track_context': 'Long', 'best_quality': 1.2},
                {'session_name': 'kdiba-gor01-one-2006-6-08_14-26-15', 'epoch_idx': 1, 'parent_epoch_start': 200.0, 'parent_epoch_stop': 200.4,
                 'method': 'flow', 'phenotype': 'solo_context', 'is_concurrent': False, 'is_time_multiplex': False, 'is_solo_context': True, 'is_non_replay': False,
                 'n_qualifying_runs': 1, 'n_active_decoders': 1, 'n_active_track_contexts': 1, 'max_concurrent_decoders': 1, 'coverage_frac': 0.3, 'dominant_track_context': 'Long', 'best_quality': 0.7},
            ]),
        }
        AcrossSessionHelpers = _import_across_session_helpers()
        n_before = len(fat_df)
        out = AcrossSessionHelpers.merge_pbe_traj_phenotypes_onto_fat_df(fat_df, phenotypes_by_method, debug_print=False)
        self.assertEqual(len(out), n_before)
        self.assertIn('spatial_pli_phenotype', out.columns)
        self.assertIn('flow_phenotype', out.columns)
        self.assertIn('traj_phenotype_agree', out.columns)
        self.assertEqual(str(out.loc[0, 'spatial_pli_phenotype']), 'concurrent')
        self.assertEqual(str(out.loc[0, 'flow_phenotype']), 'solo_context')
        self.assertFalse(bool(out.loc[0, 'traj_phenotype_agree']))
        self.assertTrue(bool(out.loc[1, 'traj_phenotype_agree']))


if __name__ == '__main__':
    unittest.main()
