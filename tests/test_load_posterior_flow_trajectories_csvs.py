"""Unit tests for AcrossSessionHelpers.load_posterior_flow_trajectories_csvs."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


FLOW_COLS = ['epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'decoder_name', 'start_bin', 'end_bin', 'start_t', 'end_t', 'direction', 'n_bins', 'travel_cm', 'smoothness', 'detail', 'mean_coherence', 'score']


def _import_helpers():
    from pyphoplacecellanalysis.SpecificResults.AcrossSessionResults import AcrossSessionHelpers
    return AcrossSessionHelpers


def _write_flow_csv(folder: Path, session: str, tbin: str, export_date: str = '2026-12-08', n_rows: int = 2) -> Path:
    rows = []
    for i in range(int(n_rows)):
        rows.append(dict(
            epoch_idx=int(i),
            parent_epoch_start=100.0 + float(i),
            parent_epoch_stop=100.2 + float(i),
            decoder_name='long_LR' if (i % 2 == 0) else 'short_RL',
            start_bin=0,
            end_bin=8,
            start_t=100.0 + float(i),
            end_t=100.2 + float(i),
            direction=1 if (i % 2 == 0) else -1,
            n_bins=9,
            travel_cm=40.0 + float(i),
            smoothness=0.8,
            detail=0.5,
            mean_coherence=0.7,
            score=1.2 + 0.1 * float(i),
        ))
    ## END for i in range(int(n_rows))...

    df = pd.DataFrame(rows, columns=FLOW_COLS)
    fname = f'{export_date}_GL-{session}__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-(posterior_flow_trajectories_df)_tbin-{tbin}.csv'
    path = folder.joinpath(fname)
    df.to_csv(path)
    return path


class TestLoadPosteriorFlowTrajectoriesCsvs(unittest.TestCase):


    def test_parse_posterior_flow_trajectories_filename(self):
        AcrossSessionHelpers = _import_helpers()
        stem = '2026-12-08_GL-kdiba_gor01_one_2006-6-08_14-26-15__withNormalComputedReplays-qclu_[1, 2, 4, 6, 7, 8, 9]-frateThresh_2.0-(posterior_flow_trajectories_df)_tbin-0.025'
        export_datetime, session_str, custom_replay_name, export_file_type, decoding_time_bin_size_str = AcrossSessionHelpers.parse_posterior_flow_trajectories_filename(stem, should_print_unparsable_filenames=False)
        self.assertEqual(export_file_type, 'posterior_flow_trajectories_df')
        self.assertEqual(decoding_time_bin_size_str, '0.025')
        self.assertIsNotNone(session_str)
        self.assertIn('kdiba_gor01_one', str(session_str))
        self.assertIsNotNone(export_datetime)


    def test_load_posterior_flow_trajectories_csvs_prefers_tbin(self):
        AcrossSessionHelpers = _import_helpers()
        session = 'kdiba_gor01_one_2006-6-08_14-26-15'
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            path_025 = _write_flow_csv(tmp_path, session=session, tbin='0.025', export_date='2026-12-07', n_rows=2)
            path_050 = _write_flow_csv(tmp_path, session=session, tbin='0.050', export_date='2026-12-08', n_rows=3)
            self.assertTrue(path_025.exists() and path_050.exists())

            all_df, selected_files_df = AcrossSessionHelpers.load_posterior_flow_trajectories_csvs(collected_outputs_directory=tmp_path, preferred_tbin=0.025, cuttoff_date=None, debug_print=False)
            self.assertEqual(len(selected_files_df), 1)
            self.assertTrue(np.isclose(float(selected_files_df.iloc[0]['decoding_time_bin_size']), 0.025))
            self.assertEqual(len(all_df), 2)
            self.assertIn('session_name', all_df.columns)
            self.assertEqual(str(all_df['session_name'].iloc[0]), session)
            self.assertNotIn('joint_subsequence_idx', all_df.columns)
            for col in FLOW_COLS:
                self.assertIn(col, all_df.columns)
            ## END for col in FLOW_COLS...


    def test_load_posterior_flow_trajectories_csvs_cutoff_and_empty(self):
        AcrossSessionHelpers = _import_helpers()
        session = 'kdiba_vvp01_one_2006-4-09_17-29-30'
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _write_flow_csv(tmp_path, session=session, tbin='0.025', export_date='2026-11-01', n_rows=1)
            all_df, selected_files_df = AcrossSessionHelpers.load_posterior_flow_trajectories_csvs(collected_outputs_directory=tmp_path, preferred_tbin=0.025, cuttoff_date=datetime(2026, 12, 1), debug_print=False)
            self.assertEqual(len(all_df), 0)
            self.assertEqual(len(selected_files_df), 0)

            empty_dir = tmp_path.joinpath('empty_collected')
            empty_dir.mkdir()
            all_df2, selected2 = AcrossSessionHelpers.load_posterior_flow_trajectories_csvs(collected_outputs_directory=empty_dir, preferred_tbin=0.025, debug_print=False)
            self.assertEqual(len(all_df2), 0)
            self.assertEqual(len(selected2), 0)


if __name__ == '__main__':
    unittest.main()
