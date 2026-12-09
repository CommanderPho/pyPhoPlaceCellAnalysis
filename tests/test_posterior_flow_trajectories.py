"""Synthetic tests for detect_posterior_flow_trajectories (1D posterior optical flow)."""
import unittest

import numpy as np
import pandas as pd

from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction, detect_posterior_flow_trajectories


def _gaussian_stack(x_centers: np.ndarray, mu_cm: np.ndarray, sigma_cm: float) -> np.ndarray:
    """``(n_pos, n_t)`` posterior with a narrow Gaussian at each ``mu_cm``."""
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


class TestPosteriorFlowTrajectories(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n_pos = 40
        cls.x_edges = np.linspace(0.0, 200.0, cls.n_pos + 1)
        cls.x_centers = 0.5 * (cls.x_edges[:-1] + cls.x_edges[1:])
        cls.sigma_cm = 4.0

    def _times(self, n_t: int, t0: float = 10.0, dt: float = 0.025):
        return t0 + np.arange(n_t + 1, dtype=float) * dt

    def test_constant_velocity_ramp_is_one_positive_run(self):
        mu = 20.0 + 10.0 * np.arange(12, dtype=float)
        stack = _gaussian_stack(self.x_centers, mu, self.sigma_cm)
        edges = self._times(len(mu))
        df = detect_posterior_flow_trajectories(stack, self.x_edges, time_bin_edges=edges)
        self.assertEqual(len(df), 1)
        self.assertEqual(int(df['direction'].iloc[0]), 1)
        self.assertGreater(float(df['score'].iloc[0]), 0.0)
        self.assertGreater(float(df['travel_cm'].iloc[0]), 50.0)
        self.assertAlmostEqual(float(df['start_t'].iloc[0]), float(edges[int(df['start_bin'].iloc[0])]), places=6)
        self.assertAlmostEqual(float(df['end_t'].iloc[0]), float(edges[int(df['end_bin'].iloc[0]) + 1]), places=6)
        for col in ('decoder_name', 'start_bin', 'end_bin', 'start_t', 'end_t', 'direction', 'n_bins', 'travel_cm', 'smoothness', 'detail', 'mean_coherence', 'score'):
            self.assertIn(col, df.columns)
        ## END for col in (...)...

    def test_sigmoid_stays_one_run(self):
        t = np.arange(18, dtype=float)
        mu = 30.0 + 120.0 / (1.0 + np.exp(-(t - 8.0) / 2.0))
        stack = _gaussian_stack(self.x_centers, mu, self.sigma_cm)
        df = detect_posterior_flow_trajectories(stack, self.x_edges)
        self.assertEqual(len(df), 1)
        self.assertEqual(int(df['direction'].iloc[0]), 1)
        self.assertGreaterEqual(int(df['n_bins'].iloc[0]), 12)
        self.assertGreater(float(df['smoothness'].iloc[0]), 0.5)

    def test_teleport_scores_below_clean_ramp(self):
        mu_clean = 20.0 + 10.0 * np.arange(12, dtype=float)
        mu_jump = mu_clean.copy()
        mu_jump[6:] = mu_jump[6:] + 70.0
        clean = detect_posterior_flow_trajectories(_gaussian_stack(self.x_centers, mu_clean, self.sigma_cm), self.x_edges)
        jumpy = detect_posterior_flow_trajectories(_gaussian_stack(self.x_centers, mu_jump, self.sigma_cm), self.x_edges)
        self.assertEqual(len(clean), 1)
        self.assertGreater(len(jumpy), 0)
        clean_score = float(clean['score'].iloc[0])
        if len(jumpy) == 1:
            self.assertLess(float(jumpy['score'].iloc[0]), clean_score)
        else:
            self.assertGreaterEqual(len(jumpy), 2)
            self.assertLess(float(jumpy['score'].max()), clean_score)

    def test_diffuse_uniform_yields_no_rows(self):
        stack = np.ones((self.n_pos, 12), dtype=float) / float(self.n_pos)
        df = detect_posterior_flow_trajectories(stack, self.x_edges)
        self.assertEqual(len(df), 0)
        self.assertIn('score', df.columns)

    def test_decoder_dict_rows_are_independent(self):
        mu_up = 20.0 + 10.0 * np.arange(12, dtype=float)
        mu_down = 180.0 - 10.0 * np.arange(12, dtype=float)
        posterior = {
            'long_LR': _gaussian_stack(self.x_centers, mu_up, self.sigma_cm),
            'short_RL': _gaussian_stack(self.x_centers, mu_down, self.sigma_cm),
        }
        df = detect_posterior_flow_trajectories(posterior, self.x_edges)
        self.assertEqual(set(df['decoder_name'].astype(str)), {'long_LR', 'short_RL'})
        up = df[df['decoder_name'] == 'long_LR']
        down = df[df['decoder_name'] == 'short_RL']
        self.assertEqual(len(up), 1)
        self.assertEqual(len(down), 1)
        self.assertEqual(int(up['direction'].iloc[0]), 1)
        self.assertEqual(int(down['direction'].iloc[0]), -1)
        self.assertGreater(float(up['score'].iloc[0]), 0.0)
        self.assertGreater(float(down['score'].iloc[0]), 0.0)

    def test_extract_flow_stamps_epoch_and_per_decoder_mask(self):
        """One epoch: long_LR ramp vs short_LR uniform. Rows and the blue mask stay on long_LR."""
        class _EpochResult:
            def __init__(self, mats):
                self.p_x_given_n_list = list(mats)
                self.marginal_x_list = None
                self.time_bin_edges = None

        n_t = 12
        mu = 20.0 + 10.0 * np.arange(n_t, dtype=float)
        ramp = _gaussian_stack(self.x_centers, mu, self.sigma_cm)
        uniform = np.ones((self.n_pos, n_t), dtype=float) / float(self.n_pos)
        decoded = {
            'long_LR': _EpochResult([ramp]),
            'short_LR': _EpochResult([uniform]),
        }
        x_edges = {'long_LR': self.x_edges, 'short_LR': self.x_edges}
        parents = pd.DataFrame({'start': [10.0], 'stop': [10.3]})
        df = SpatialSubsequenceExtraction.extract_flow_trajectories_from_decoded_results(decoded, ['long_LR', 'short_LR'], x_edges, parents)
        self.assertGreater(len(df), 0)
        self.assertTrue((df['decoder_name'].astype(str) == 'long_LR').all())
        self.assertTrue((df['epoch_idx'].astype(int) == 0).all())
        self.assertTrue(np.allclose(df['parent_epoch_start'].to_numpy(dtype=float), 10.0))
        self.assertTrue(np.allclose(df['parent_epoch_stop'].to_numpy(dtype=float), 10.3))
        long_mask = SpatialSubsequenceExtraction._member_bin_mask(df, n_t, decoder_name='long_LR')
        short_mask = SpatialSubsequenceExtraction._member_bin_mask(df, n_t, decoder_name='short_LR')
        self.assertEqual(int(len(long_mask)), n_t)
        self.assertFalse(bool(np.any(short_mask)))
        self.assertTrue(bool(np.any(long_mask)))
        for _, row in df.iterrows():
            start_bin = int(row['start_bin'])
            end_bin = int(row['end_bin'])
            self.assertTrue(bool(np.all(long_mask[start_bin:end_bin + 1])))
            self.assertGreaterEqual(int(end_bin - start_bin), 8)
        ## END for _, row in df.iterrows()...


if __name__ == '__main__':
    unittest.main()
