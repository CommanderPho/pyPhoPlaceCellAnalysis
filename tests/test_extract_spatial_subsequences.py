"""Synthetic tests for 1D PLI stack scoring and extract_spatial_subsequences."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from test_position_like_posterior_scoring_1d import _load_position_like_posterior_scoring_1d
from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction


def _gaussian_stack(x_centers: np.ndarray, mu_cm: np.ndarray, sigma_cm: float) -> np.ndarray:
    """``(n_pos, n_t)`` posterior with a narrow Gaussian at each ``mu_cm`` (uniform if non-finite)."""
    n_pos = int(len(x_centers))
    n_t = int(len(mu_cm))
    stack = np.empty((n_pos, n_t), dtype=float)
    for t_idx, mu in enumerate(mu_cm):
        if not np.isfinite(mu):
            stack[:, t_idx] = 1.0 / float(n_pos)
        else:
            stack[:, t_idx] = np.exp(-0.5 * ((x_centers - float(mu)) / float(sigma_cm)) ** 2)
        total = float(np.sum(stack[:, t_idx]))
        stack[:, t_idx] = stack[:, t_idx] / total if (total > 0.0) else (1.0 / float(n_pos))
    ## END for t_idx, mu in enumerate(mu_cm)...

    return stack


class _EpochResult:
    def __init__(self, mats):
        self.p_x_given_n_list = list(mats)
        self.marginal_x_list = None
        self.time_bin_edges = None


class TestExtractSpatialSubsequences(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.PLS = _load_position_like_posterior_scoring_1d()
        cls.n_pos = 40
        cls.x_edges = np.linspace(0.0, 200.0, cls.n_pos + 1)
        cls.x_centers = 0.5 * (cls.x_edges[:-1] + cls.x_edges[1:])
        cls.sigma_cm = 4.0
        cls.same_thresh_cm = 10.0
        cls.dt = 0.025

    def _edges(self, n_t: int, t0: float = 10.0):
        return t0 + np.arange(n_t + 1, dtype=float) * self.dt

    def _extract(self, posterior_by_decoder, n_t: int, t0: float = 10.0, **kwargs):
        edges = self._edges(n_t, t0=t0)
        x_edges = {name: self.x_edges for name in posterior_by_decoder.keys()}
        defaults = dict(position_like_score_cutoff=0.55, same_thresh_cm=self.same_thresh_cm, max_ignore_bins=2, max_jump_distance_cm=60.0, max_stationary_bins=4, min_moving_bins=3, max_bridge_bins=2, pli_score_stack_fn=self.PLS.calculate_pli_1d_scores_stack, return_debug=False, decoder_track_length_by_decoder={name: 200.0 for name in posterior_by_decoder.keys()})
        defaults.update(kwargs)
        return SpatialSubsequenceExtraction.extract_spatial_subsequences(posterior_by_decoder, x_edges, edges, parent_epoch_start=float(edges[0]), parent_epoch_stop=float(edges[-1]), epoch_idx=0, **defaults)

    def _ramp(self, n_bins: int, mu0: float, step_cm: float) -> np.ndarray:
        return mu0 + step_cm * np.arange(n_bins, dtype=float)

    def test_vectorized_pli_matches_scalar(self):
        mu = np.array([np.nan, 40.0, 80.0])
        stack = _gaussian_stack(self.x_centers, mu, self.sigma_cm)
        stack[:, 0] = 1.0
        delta = np.zeros((self.n_pos,), dtype=float)
        delta[10] = 1.0
        stack = np.concatenate([stack, delta.reshape(-1, 1)], axis=1)
        scored = self.PLS.calculate_pli_1d_scores_stack(stack, self.x_edges)
        for t_idx in range(stack.shape[1]):
            score, comps = self.PLS.calculate_pli_1d_score(stack[:, t_idx], x_edges=self.x_edges)
            self.assertAlmostEqual(float(scored['score'][t_idx]), float(score), places=6)
            self.assertAlmostEqual(float(scored['sharpness'][t_idx]), float(comps['sharpness']), places=6)
            self.assertAlmostEqual(float(scored['locality'][t_idx]), float(comps['locality']), places=6)
            self.assertAlmostEqual(float(scored['rms_cm'][t_idx]), float(comps['rms_cm']), places=5)
        ## END for t_idx in range(stack.shape[1])...

    def test_diffuse_epoch_yields_no_rows(self):
        n_t = 12
        uniform = np.ones((self.n_pos, n_t), dtype=float) / float(self.n_pos)
        df, _debug = self._extract({'long_LR': uniform}, n_t)
        self.assertEqual(len(df), 0)

    def test_ramp_trims_prefix_and_suffix(self):
        ramp = self._ramp(8, 30.0, 15.0)
        mu = np.concatenate([np.full(5, np.nan), ramp, np.full(5, np.nan)])
        stack = _gaussian_stack(self.x_centers, mu, self.sigma_cm)
        edges = self._edges(len(mu))
        df, _debug = self._extract({'long_LR': stack}, len(mu))
        self.assertEqual(int(df['joint_subsequence_idx'].nunique()), 1)
        self.assertGreater(float(df['start_t'].iloc[0]), float(edges[0]) + (2.0 * self.dt))
        self.assertLess(float(df['end_t'].iloc[0]), float(edges[-1]) - (2.0 * self.dt))

    def test_reversal_becomes_two_joint_subsequences(self):
        up = self._ramp(8, 20.0, 15.0)
        down = self._ramp(8, float(up[-1]), -15.0)
        stack = _gaussian_stack(self.x_centers, np.concatenate([up, down]), self.sigma_cm)
        df, _debug = self._extract({'long_LR': stack}, len(up) + len(down))
        self.assertGreaterEqual(int(df['joint_subsequence_idx'].nunique()), 2)
        directions = set(int(v) for v in df['direction'].tolist())
        self.assertIn(1, directions)
        self.assertIn(-1, directions)

    def test_overlapping_decoders_are_one_concurrent_subsequence(self):
        ramp = self._ramp(8, 30.0, 15.0)
        stack = _gaussian_stack(self.x_centers, ramp, self.sigma_cm)
        df, _debug = self._extract({'long_LR': stack, 'short_LR': stack.copy()}, len(ramp))
        self.assertEqual(int(df['joint_subsequence_idx'].nunique()), 1)
        self.assertEqual(int(df['n_decoders_in_joint'].iloc[0]), 2)
        self.assertEqual(set(df['decoder_name'].tolist()), {'long_LR', 'short_LR'})

    def test_one_bin_hole_stays_one_run_with_intrusion(self):
        ramp = self._ramp(8, 30.0, 15.0)
        ramp[4] = np.nan
        stack = _gaussian_stack(self.x_centers, ramp, self.sigma_cm)
        df, _debug = self._extract({'long_LR': stack}, len(ramp))
        self.assertEqual(int(df['joint_subsequence_idx'].nunique()), 1)
        self.assertGreaterEqual(int(df['n_intrusion_bins'].iloc[0]), 1)

    def test_long_stationary_run_is_dropped(self):
        mu = np.full(12, 80.0)
        stack = _gaussian_stack(self.x_centers, mu, self.sigma_cm)
        df, _debug = self._extract({'long_LR': stack}, len(mu))
        self.assertEqual(len(df), 0)

    def test_long_gap_splits_and_keeps_original_clock(self):
        ramp = self._ramp(6, 25.0, 18.0)
        mu = np.concatenate([ramp, np.full(8, np.nan), ramp + 40.0])
        stack = _gaussian_stack(self.x_centers, mu, self.sigma_cm)
        edges = self._edges(len(mu), t0=100.0)
        df, _debug = self._extract({'long_LR': stack}, len(mu), t0=100.0)
        self.assertGreaterEqual(int(df['joint_subsequence_idx'].nunique()), 2)
        ordered = df.sort_values('start_t')
        first_end = float(ordered['end_t'].iloc[0])
        second_start = float(ordered['start_t'].iloc[-1])
        self.assertGreater(second_start - first_end, 3.0 * self.dt)
        self.assertGreater(second_start, float(edges[6]))

    def test_outcome_and_steps_pngs(self):
        ramp = self._ramp(8, 30.0, 15.0)
        other = self._ramp(8, 140.0, -15.0)
        mu = np.concatenate([ramp, np.full(6, np.nan), other])
        stack = _gaussian_stack(self.x_centers, mu, self.sigma_cm)
        edges = self._edges(len(mu), t0=5.0)
        posts = {'long_LR': stack, 'short_LR': stack.copy()}
        df, _debug = self._extract(posts, len(mu), t0=5.0)
        self.assertGreater(len(df), 0)
        decoded = {name: _EpochResult([posts[name]]) for name in posts.keys()}
        with tempfile.TemporaryDirectory() as tmp:
            outcome = SpatialSubsequenceExtraction.save_outcome_concat_png(df, decoded, list(posts.keys()), Path(tmp) / 'outcome.png', px_per_bin=8, dpi=80)
            steps = SpatialSubsequenceExtraction.save_steps_png(posts, {name: self.x_edges for name in posts.keys()}, edges, parent_epoch_start=float(edges[0]), parent_epoch_stop=float(edges[-1]), epoch_idx=0, out_path=Path(tmp) / 'steps.png', same_thresh_cm=self.same_thresh_cm, pli_score_stack_fn=self.PLS.calculate_pli_1d_scores_stack, dpi=80)
            self.assertTrue(os.path.getsize(outcome) > 1000)
            self.assertTrue(os.path.getsize(steps) > 1000)


    def test_member_bin_mask_span(self):
        epoch_df = pd.DataFrame([
            dict(epoch_idx=0, joint_subsequence_idx=0, decoder_name='long_LR', start_bin=2, end_bin=5),
            dict(epoch_idx=0, joint_subsequence_idx=0, decoder_name='short_LR', start_bin=3, end_bin=4),
            dict(epoch_idx=0, joint_subsequence_idx=1, decoder_name='long_LR', start_bin=8, end_bin=9),
        ])
        mask = SpatialSubsequenceExtraction._member_bin_mask(epoch_df, n_t=12)
        self.assertEqual(len(mask), 12)
        expected = np.zeros(12, dtype=bool)
        expected[2:6] = True
        expected[8:10] = True
        np.testing.assert_array_equal(mask, expected)
        empty_mask = SpatialSubsequenceExtraction._member_bin_mask(SpatialSubsequenceExtraction._empty_spatial_df(), n_t=5)
        self.assertFalse(bool(np.any(empty_mask)))


    def test_full_timeline_dual_cmap_wider_than_cutout(self):
        ## Epoch 0: junk prefix + ramp + junk suffix; epoch 1: diffuse (no spatial rows).
        n_t0, n_t1 = 14, 10
        ramp = self._ramp(8, 30.0, 15.0)
        mu0 = np.concatenate([np.full(3, np.nan), ramp, np.full(3, np.nan)])
        self.assertEqual(len(mu0), n_t0)
        stack0 = _gaussian_stack(self.x_centers, mu0, self.sigma_cm)
        stack1 = np.ones((self.n_pos, n_t1), dtype=float) / float(self.n_pos)
        posts0 = {'long_LR': stack0, 'short_LR': stack0.copy()}
        df0, _debug = self._extract(posts0, n_t0, t0=5.0)
        self.assertGreater(len(df0), 0)
        spatial_df = df0.copy()
        spatial_df['epoch_idx'] = 0
        decoded = {
            'long_LR': _EpochResult([stack0, stack1]),
            'short_LR': _EpochResult([stack0.copy(), stack1.copy()]),
        }
        gap_bins = 2
        member = SpatialSubsequenceExtraction._member_bin_mask(spatial_df[spatial_df['epoch_idx'] == 0], n_t=n_t0)
        n_member = int(np.sum(member))
        n_full = int(n_t0 + gap_bins + n_t1)
        self.assertGreater(n_member, 0)
        self.assertLess(n_member, n_t0)
        self.assertGreater(n_full, n_member)
        with tempfile.TemporaryDirectory() as tmp:
            ## Large px_per_bin so figure width tracks bin count (avoids shared figsize floor).
            cut_path = SpatialSubsequenceExtraction.save_outcome_concat_png(spatial_df, decoded, ['long_LR', 'short_LR'], Path(tmp) / 'cut.png', px_per_bin=40, gap_bins=gap_bins, dpi=80)
            dual_path = SpatialSubsequenceExtraction.save_full_timeline_dual_cmap_png(spatial_df, decoded, ['long_LR', 'short_LR'], Path(tmp) / 'dual.png', px_per_bin=40, gap_bins=gap_bins, dpi=80, cmap_member='Blues', cmap_remainder='Reds', t_delta=12.0, parent_epoch_starts=np.asarray([5.0, 20.0], dtype=float))
            self.assertIsNotNone(cut_path)
            self.assertIsNotNone(dual_path)
            self.assertTrue(os.path.getsize(dual_path) > 1000)
            from PIL import Image
            with Image.open(cut_path) as cut_im, Image.open(dual_path) as dual_im:
                cut_w, dual_w = cut_im.size[0], dual_im.size[0]
            ## END with Image.open...

            ## Full timeline includes epoch0 + gap + epoch1; cut-out is only member bins of epoch0.
            self.assertGreater(dual_w, cut_w)


if __name__ == '__main__':
    unittest.main()
