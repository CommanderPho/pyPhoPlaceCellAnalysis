"""Post-hoc four-way PBE phenotype taxonomy from traj-like CSV substrates.

Applies identical concurrent / time_multiplex / solo_context / non_replay rules to:
  1. spatial_pli — `(spatial_subsequences_df)` (PLI + heuristic partition + joints)
  2. flow — `(posterior_flow_trajectories_df)` (posterior optical-flow runs)

No pipeline recompute; CSV interval algebra only. Does not use PBEFlickering labels.
"""
from __future__ import annotations

from copy import deepcopy
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from pyphocorehelpers.function_helpers import function_attributes
from pyphocorehelpers.programming_helpers import metadata_attributes


COMMON_RUN_COLUMNS: List[str] = [
    'session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop',
    'decoder_name', 'start_t', 'end_t', 'n_bins', 'quality', 'track_context', 'method',
]

PHENOTYPE_SUMMARY_COLUMNS: List[str] = [
    'phenotype', 'is_concurrent', 'is_time_multiplex', 'is_solo_context', 'is_non_replay',
    'n_qualifying_runs', 'n_active_decoders', 'n_active_track_contexts', 'max_concurrent_decoders',
    'coverage_frac', 'dominant_track_context', 'best_quality',
]


class TrajPhenotype(str, Enum):
    """Mutually exclusive primary traj-like phenotype for a parent PBE."""
    concurrent = 'concurrent'
    time_multiplex = 'time_multiplex'
    solo_context = 'solo_context'
    non_replay = 'non_replay'


class TrajLikeMethod(str, Enum):
    """CSV substrate used to build traj-like runs."""
    spatial_pli = 'spatial_pli'
    flow = 'flow'


def track_context_from_decoder_name(decoder_name: Any) -> Optional[str]:
    """Map ``long_*`` / ``short_*`` decoder names to Long/Short; else None."""
    if decoder_name is None:
        return None
    name = str(decoder_name).strip()
    if len(name) == 0 or name.lower() in ('nan', 'none'):
        return None
    lower = name.lower()
    if lower.startswith('long'):
        return 'Long'
    if lower.startswith('short'):
        return 'Short'
    return None


def _empty_runs_df() -> pd.DataFrame:
    return pd.DataFrame(columns=COMMON_RUN_COLUMNS)


def _empty_phenotypes_df(method: Optional[str] = None) -> pd.DataFrame:
    cols = ['session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'method'] + PHENOTYPE_SUMMARY_COLUMNS
    out = pd.DataFrame(columns=cols)
    if method is not None:
        out['method'] = out['method'].astype(object)
    return out


def _coerce_session_name(series: pd.Series) -> pd.Series:
    return series.astype(str).str.replace('_', '-', regex=False)


@function_attributes(short_name=None, tags=['traj', 'phenotype', 'adapter', 'spatial'], input_requires=[], output_provides=[], uses=[], used_by=['classify_both_methods'], creation_date='2026-12-09 07:50', related_items=[])
def runs_from_spatial_subsequences_df(spatial_df: Optional[pd.DataFrame], method: str = TrajLikeMethod.spatial_pli.value) -> pd.DataFrame:
    """Normalize `(spatial_subsequences_df)` rows into the common run schema.

    One run per decoder member of a joint. ``quality`` prefers ``track_coverage_score``, else ``total_distance_traveled``.
    Keeps ``n_decoders_in_joint`` as a diagnostic column when present (not used for concurrent gating).
    """
    if (spatial_df is None) or (len(spatial_df) == 0):
        return _empty_runs_df()

    df = deepcopy(spatial_df)
    out = pd.DataFrame(index=df.index)
    out['session_name'] = _coerce_session_name(df['session_name']) if ('session_name' in df.columns) else ''
    out['epoch_idx'] = pd.to_numeric(df['epoch_idx'], errors='coerce') if ('epoch_idx' in df.columns) else np.nan
    out['parent_epoch_start'] = pd.to_numeric(df['parent_epoch_start'], errors='coerce') if ('parent_epoch_start' in df.columns) else np.nan
    out['parent_epoch_stop'] = pd.to_numeric(df['parent_epoch_stop'], errors='coerce') if ('parent_epoch_stop' in df.columns) else np.nan
    out['decoder_name'] = df['decoder_name'].astype(str) if ('decoder_name' in df.columns) else ''
    out['start_t'] = pd.to_numeric(df['start_t'], errors='coerce') if ('start_t' in df.columns) else np.nan
    out['end_t'] = pd.to_numeric(df['end_t'], errors='coerce') if ('end_t' in df.columns) else np.nan
    out['n_bins'] = pd.to_numeric(df['n_member_bins'], errors='coerce') if ('n_member_bins' in df.columns) else (pd.to_numeric(df['n_bins'], errors='coerce') if ('n_bins' in df.columns) else np.nan)
    if 'track_coverage_score' in df.columns:
        quality = pd.to_numeric(df['track_coverage_score'], errors='coerce')
    else:
        quality = pd.Series(np.nan, index=df.index, dtype=float)
    if 'total_distance_traveled' in df.columns:
        fallback = pd.to_numeric(df['total_distance_traveled'], errors='coerce')
        quality = quality.where(quality.notna(), fallback)
    out['quality'] = quality.fillna(0.0)
    out['track_context'] = out['decoder_name'].map(track_context_from_decoder_name)
    out['method'] = str(method)
    if 'n_decoders_in_joint' in df.columns:
        out['n_decoders_in_joint'] = pd.to_numeric(df['n_decoders_in_joint'], errors='coerce')
    if 'joint_subsequence_idx' in df.columns:
        out['joint_subsequence_idx'] = pd.to_numeric(df['joint_subsequence_idx'], errors='coerce')

    valid = out['start_t'].notna() & out['end_t'].notna() & (out['end_t'] > out['start_t']) & out['decoder_name'].astype(str).str.len().gt(0)
    out = out.loc[valid].reset_index(drop=True)
    return out


@function_attributes(short_name=None, tags=['traj', 'phenotype', 'adapter', 'flow'], input_requires=[], output_provides=[], uses=[], used_by=['classify_both_methods'], creation_date='2026-12-09 07:50', related_items=[])
def runs_from_flow_trajectories_df(flow_df: Optional[pd.DataFrame], method: str = TrajLikeMethod.flow.value) -> pd.DataFrame:
    """Normalize `(posterior_flow_trajectories_df)` rows into the common run schema."""
    if (flow_df is None) or (len(flow_df) == 0):
        return _empty_runs_df()

    df = deepcopy(flow_df)
    out = pd.DataFrame(index=df.index)
    out['session_name'] = _coerce_session_name(df['session_name']) if ('session_name' in df.columns) else ''
    out['epoch_idx'] = pd.to_numeric(df['epoch_idx'], errors='coerce') if ('epoch_idx' in df.columns) else np.nan
    out['parent_epoch_start'] = pd.to_numeric(df['parent_epoch_start'], errors='coerce') if ('parent_epoch_start' in df.columns) else np.nan
    out['parent_epoch_stop'] = pd.to_numeric(df['parent_epoch_stop'], errors='coerce') if ('parent_epoch_stop' in df.columns) else np.nan
    out['decoder_name'] = df['decoder_name'].astype(str) if ('decoder_name' in df.columns) else ''
    out['start_t'] = pd.to_numeric(df['start_t'], errors='coerce') if ('start_t' in df.columns) else np.nan
    out['end_t'] = pd.to_numeric(df['end_t'], errors='coerce') if ('end_t' in df.columns) else np.nan
    out['n_bins'] = pd.to_numeric(df['n_bins'], errors='coerce') if ('n_bins' in df.columns) else np.nan
    out['quality'] = pd.to_numeric(df['score'], errors='coerce').fillna(0.0) if ('score' in df.columns) else 0.0
    out['track_context'] = out['decoder_name'].map(track_context_from_decoder_name)
    out['method'] = str(method)

    valid = out['start_t'].notna() & out['end_t'].notna() & (out['end_t'] > out['start_t']) & out['decoder_name'].astype(str).str.len().gt(0)
    out = out.loc[valid].reset_index(drop=True)
    return out


@function_attributes(short_name=None, tags=['traj', 'phenotype', 'qualify'], input_requires=[], output_provides=[], uses=[], used_by=['classify_parent_epochs_from_traj_runs'], creation_date='2026-12-09 07:50', related_items=[])
def qualify_traj_runs(runs_df: Optional[pd.DataFrame], quality_thresh: float = 0.0, min_bins: int = 3) -> pd.DataFrame:
    """Keep runs with ``n_bins >= min_bins`` and ``quality >= quality_thresh``."""
    if (runs_df is None) or (len(runs_df) == 0):
        return _empty_runs_df()
    df = deepcopy(runs_df)
    n_bins = pd.to_numeric(df['n_bins'], errors='coerce') if ('n_bins' in df.columns) else pd.Series(np.nan, index=df.index)
    quality = pd.to_numeric(df['quality'], errors='coerce') if ('quality' in df.columns) else pd.Series(np.nan, index=df.index)
    mask = n_bins.fillna(-1).ge(float(min_bins)) & quality.fillna(-np.inf).ge(float(quality_thresh))
    return df.loc[mask].reset_index(drop=True)


def _subfn_intervals_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return (a_start < b_end) and (b_start < a_end)


def _subfn_max_concurrent_decoders(starts: np.ndarray, ends: np.ndarray, decoder_names: np.ndarray) -> int:
    """Max number of distinct decoders with overlapping coverage at any instant (sweep-line)."""
    n = int(len(starts))
    if n == 0:
        return 0
    if n == 1:
        return 1
    events: List[Tuple[float, int, str]] = []
    for i in range(n):
        s = float(starts[i])
        e = float(ends[i])
        d = str(decoder_names[i])
        if (not np.isfinite(s)) or (not np.isfinite(e)) or (e <= s):
            continue
        events.append((s, 0, d))  # open before close at same time
        events.append((e, 1, d))
    ## END for i in range(n)...
    if len(events) == 0:
        return 0
    events.sort(key=lambda x: (x[0], x[1]))
    active: Dict[str, int] = {}
    max_n = 0
    for _t, kind, dec in events:
        if kind == 0:
            active[dec] = int(active.get(dec, 0)) + 1
        else:
            left = int(active.get(dec, 0)) - 1
            if left <= 0:
                active.pop(dec, None)
            else:
                active[dec] = left
        max_n = max(max_n, len(active))
    ## END for _t, kind, dec in events...
    return int(max_n)


def _subfn_has_multi_decoder_overlap(starts: np.ndarray, ends: np.ndarray, decoder_names: np.ndarray) -> bool:
    n = int(len(starts))
    for i in range(n):
        for j in range(i + 1, n):
            if str(decoder_names[i]) == str(decoder_names[j]):
                continue
            if _subfn_intervals_overlap(float(starts[i]), float(ends[i]), float(starts[j]), float(ends[j])):
                return True
        ## END for j in range(i + 1, n)...
    ## END for i in range(n)...
    return False


def _subfn_union_duration(starts: np.ndarray, ends: np.ndarray) -> float:
    pairs = [(float(s), float(e)) for s, e in zip(starts, ends) if np.isfinite(s) and np.isfinite(e) and (e > s)]
    if len(pairs) == 0:
        return 0.0
    pairs.sort(key=lambda p: p[0])
    total = 0.0
    cur_s, cur_e = pairs[0]
    for s, e in pairs[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += (cur_e - cur_s)
            cur_s, cur_e = s, e
    ## END for s, e in pairs[1:]...
    total += (cur_e - cur_s)
    return float(total)


def _subfn_is_time_multiplex(starts: np.ndarray, ends: np.ndarray, track_contexts: np.ndarray) -> bool:
    """True when ≥2 distinct Long/Short contexts appear as non-overlapping successive runs (no multi-decoder overlap assumed)."""
    contexts = [str(c) for c in track_contexts if (c is not None) and (str(c) in ('Long', 'Short'))]
    if len(set(contexts)) < 2:
        return False
    order = np.argsort(starts.astype(float), kind='mergesort')
    prev_context: Optional[str] = None
    prev_end: Optional[float] = None
    saw_switch = False
    for idx in order:
        ctx = track_contexts[int(idx)]
        if (ctx is None) or (str(ctx) not in ('Long', 'Short')):
            continue
        ctx_s = str(ctx)
        s = float(starts[int(idx)])
        e = float(ends[int(idx)])
        if prev_context is None:
            prev_context = ctx_s
            prev_end = e
            continue
        if ctx_s != prev_context:
            # successive non-overlapping (or touching) contexts
            if (prev_end is not None) and (s >= prev_end - 1e-12):
                saw_switch = True
            elif (prev_end is not None) and (s < prev_end):
                # overlap of different contexts without multi-decoder concurrent already ruled out → still multiplex-ish; treat as switch
                saw_switch = True
            prev_context = ctx_s
        prev_end = e if (prev_end is None) else max(prev_end, e)
    ## END for idx in order...
    return bool(saw_switch) and (len(set(contexts)) >= 2)


def _subfn_classify_one_epoch_runs(epoch_runs: pd.DataFrame, parent_start: float, parent_stop: float) -> Dict[str, Any]:
    n_runs = int(len(epoch_runs))
    if n_runs == 0:
        return {
            'phenotype': TrajPhenotype.non_replay.value,
            'is_concurrent': False,
            'is_time_multiplex': False,
            'is_solo_context': False,
            'is_non_replay': True,
            'n_qualifying_runs': 0,
            'n_active_decoders': 0,
            'n_active_track_contexts': 0,
            'max_concurrent_decoders': 0,
            'coverage_frac': 0.0,
            'dominant_track_context': None,
            'best_quality': np.nan,
        }

    starts = epoch_runs['start_t'].to_numpy(dtype=float)
    ends = epoch_runs['end_t'].to_numpy(dtype=float)
    decoder_names = epoch_runs['decoder_name'].astype(str).to_numpy()
    track_contexts = epoch_runs['track_context'].to_numpy()
    qualities = pd.to_numeric(epoch_runs['quality'], errors='coerce').to_numpy(dtype=float)

    active_decoders = sorted({str(d) for d in decoder_names if str(d)})
    active_contexts = sorted({str(c) for c in track_contexts if (c is not None) and (str(c) in ('Long', 'Short'))})
    max_conc = _subfn_max_concurrent_decoders(starts, ends, decoder_names)
    has_overlap = _subfn_has_multi_decoder_overlap(starts, ends, decoder_names)
    is_multiplex = (not has_overlap) and _subfn_is_time_multiplex(starts, ends, track_contexts)

    if has_overlap:
        phenotype = TrajPhenotype.concurrent.value
    elif is_multiplex:
        phenotype = TrajPhenotype.time_multiplex.value
    elif n_runs > 0:
        phenotype = TrajPhenotype.solo_context.value
    else:
        phenotype = TrajPhenotype.non_replay.value

    parent_dur = float(parent_stop - parent_start) if (np.isfinite(parent_start) and np.isfinite(parent_stop) and (parent_stop > parent_start)) else np.nan
    union_dur = _subfn_union_duration(starts, ends)
    coverage_frac = float(union_dur / parent_dur) if (np.isfinite(parent_dur) and (parent_dur > 0.0)) else np.nan

    # dominant context by total duration
    dominant = None
    if len(active_contexts) > 0:
        dur_by_ctx: Dict[str, float] = {c: 0.0 for c in active_contexts}
        for i in range(n_runs):
            ctx = track_contexts[i]
            if (ctx is None) or (str(ctx) not in dur_by_ctx):
                continue
            dur_by_ctx[str(ctx)] += max(0.0, float(ends[i]) - float(starts[i]))
        ## END for i in range(n_runs)...
        dominant = max(dur_by_ctx.keys(), key=lambda k: dur_by_ctx[k])

    best_q = float(np.nanmax(qualities)) if np.any(np.isfinite(qualities)) else np.nan

    return {
        'phenotype': phenotype,
        'is_concurrent': bool(phenotype == TrajPhenotype.concurrent.value),
        'is_time_multiplex': bool(phenotype == TrajPhenotype.time_multiplex.value),
        'is_solo_context': bool(phenotype == TrajPhenotype.solo_context.value),
        'is_non_replay': bool(phenotype == TrajPhenotype.non_replay.value),
        'n_qualifying_runs': int(n_runs),
        'n_active_decoders': int(len(active_decoders)),
        'n_active_track_contexts': int(len(active_contexts)),
        'max_concurrent_decoders': int(max_conc),
        'coverage_frac': coverage_frac,
        'dominant_track_context': dominant,
        'best_quality': best_q,
    }


def _subfn_parent_key_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build unique parent-epoch keys from a runs or parent-epochs dataframe."""
    rows = []
    has_session = 'session_name' in df.columns
    has_epoch = 'epoch_idx' in df.columns
    has_start = 'parent_epoch_start' in df.columns
    has_stop = 'parent_epoch_stop' in df.columns
    work = df.copy()
    if has_session:
        work['session_name'] = _coerce_session_name(work['session_name'].fillna(''))
    else:
        work['session_name'] = ''
    if has_epoch:
        work['epoch_idx'] = pd.to_numeric(work['epoch_idx'], errors='coerce')
    if has_start:
        work['parent_epoch_start'] = pd.to_numeric(work['parent_epoch_start'], errors='coerce')
    if has_stop:
        work['parent_epoch_stop'] = pd.to_numeric(work['parent_epoch_stop'], errors='coerce')

    group_cols: List[str] = ['session_name']
    if has_epoch and work['epoch_idx'].notna().any():
        group_cols.append('epoch_idx')
    elif has_start:
        group_cols.append('parent_epoch_start')
    else:
        group_cols.append('epoch_idx')

    for keys, grp in work.groupby(group_cols, dropna=False, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = dict(zip(group_cols, keys))
        session_name = str(key_map.get('session_name', ''))
        epoch_idx = key_map.get('epoch_idx', np.nan)
        if ('epoch_idx' not in key_map) and has_epoch:
            epoch_idx = pd.to_numeric(grp['epoch_idx'], errors='coerce').iloc[0] if (len(grp) > 0) else np.nan
        parent_start = float(pd.to_numeric(grp['parent_epoch_start'], errors='coerce').dropna().iloc[0]) if (has_start and grp['parent_epoch_start'].notna().any()) else (float(key_map['parent_epoch_start']) if ('parent_epoch_start' in key_map) else np.nan)
        parent_stop = float(pd.to_numeric(grp['parent_epoch_stop'], errors='coerce').dropna().iloc[0]) if (has_stop and grp['parent_epoch_stop'].notna().any()) else np.nan
        rows.append({
            'session_name': session_name,
            'epoch_idx': epoch_idx,
            'parent_epoch_start': parent_start,
            'parent_epoch_stop': parent_stop,
        })
    ## END for keys, grp in work.groupby(group_cols, dropna=False, sort=False)...
    if len(rows) == 0:
        return pd.DataFrame(columns=['session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop'])
    return pd.DataFrame(rows).drop_duplicates(subset=['session_name', 'epoch_idx', 'parent_epoch_start'], keep='first').reset_index(drop=True)


@metadata_attributes(short_name='PBETrajPhenotypes', tags=['traj', 'phenotype', 'PBE', 'spatial', 'flow'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-12-09 07:50', related_items=['detect_posterior_flow_trajectories', 'SpatialSubsequenceExtraction'])
@function_attributes(short_name=None, tags=['traj', 'phenotype', 'classify'], input_requires=[], output_provides=[], uses=['qualify_traj_runs'], used_by=['classify_both_methods'], creation_date='2026-12-09 07:50', related_items=[])
def classify_parent_epochs_from_traj_runs(runs_df: Optional[pd.DataFrame], parent_epochs_df: Optional[pd.DataFrame] = None,
                                          method: Optional[str] = None, quality_thresh: float = 0.0, min_bins: int = 3) -> pd.DataFrame:
    """Classify each parent PBE into concurrent / time_multiplex / solo_context / non_replay.

    ``parent_epochs_df`` supplies the parent-PBE universe so epochs with zero qualifying runs become ``non_replay``.
    When omitted, only epochs present in ``runs_df`` are labeled (zero-run epochs are missing).
    """
    method_str = str(method) if (method is not None) else None
    qualified = qualify_traj_runs(runs_df, quality_thresh=quality_thresh, min_bins=min_bins)
    if method_str is None:
        if (qualified is not None) and (len(qualified) > 0) and ('method' in qualified.columns) and qualified['method'].notna().any():
            method_str = str(qualified['method'].dropna().iloc[0])
        else:
            method_str = ''

    if parent_epochs_df is not None and len(parent_epochs_df) > 0:
        parents = _subfn_parent_key_frame(parent_epochs_df)
    elif (qualified is not None) and (len(qualified) > 0):
        parents = _subfn_parent_key_frame(qualified)
    else:
        return _empty_phenotypes_df(method=method_str)

    if (qualified is None) or (len(qualified) == 0):
        qualified = _empty_runs_df()
    else:
        if 'session_name' in qualified.columns:
            qualified = qualified.copy()
            qualified['session_name'] = _coerce_session_name(qualified['session_name'].fillna(''))

    records: List[Dict[str, Any]] = []
    for _, parent in parents.iterrows():
        session_name = str(parent.get('session_name', ''))
        epoch_idx = parent.get('epoch_idx', np.nan)
        parent_start = float(parent.get('parent_epoch_start', np.nan)) if pd.notna(parent.get('parent_epoch_start', np.nan)) else np.nan
        parent_stop = float(parent.get('parent_epoch_stop', np.nan)) if pd.notna(parent.get('parent_epoch_stop', np.nan)) else np.nan

        mask = pd.Series(True, index=qualified.index)
        if 'session_name' in qualified.columns:
            mask = mask & (qualified['session_name'].astype(str) == session_name)
        if pd.notna(epoch_idx) and ('epoch_idx' in qualified.columns):
            mask = mask & (pd.to_numeric(qualified['epoch_idx'], errors='coerce') == float(epoch_idx))
        elif np.isfinite(parent_start) and ('parent_epoch_start' in qualified.columns):
            mask = mask & np.isclose(pd.to_numeric(qualified['parent_epoch_start'], errors='coerce').to_numpy(dtype=float), parent_start, atol=1e-6, equal_nan=False)

        epoch_runs = qualified.loc[mask]
        if (not np.isfinite(parent_start)) and (len(epoch_runs) > 0) and ('parent_epoch_start' in epoch_runs.columns):
            parent_start = float(pd.to_numeric(epoch_runs['parent_epoch_start'], errors='coerce').dropna().iloc[0]) if epoch_runs['parent_epoch_start'].notna().any() else np.nan
        if (not np.isfinite(parent_stop)) and (len(epoch_runs) > 0) and ('parent_epoch_stop' in epoch_runs.columns):
            parent_stop = float(pd.to_numeric(epoch_runs['parent_epoch_stop'], errors='coerce').dropna().iloc[0]) if epoch_runs['parent_epoch_stop'].notna().any() else np.nan

        summary = _subfn_classify_one_epoch_runs(epoch_runs, parent_start, parent_stop)
        records.append({
            'session_name': session_name,
            'epoch_idx': epoch_idx,
            'parent_epoch_start': parent_start,
            'parent_epoch_stop': parent_stop,
            'method': method_str,
            **summary,
        })
    ## END for _, parent in parents.iterrows()...

    return pd.DataFrame.from_records(records)


@function_attributes(short_name=None, tags=['traj', 'phenotype', 'both'], input_requires=[], output_provides=[], uses=['runs_from_spatial_subsequences_df', 'runs_from_flow_trajectories_df', 'classify_parent_epochs_from_traj_runs'], used_by=[], creation_date='2026-12-09 07:50', related_items=[])
def classify_both_methods(spatial_df: Optional[pd.DataFrame], flow_df: Optional[pd.DataFrame], parent_epochs_df: Optional[pd.DataFrame] = None,
                          spatial_quality_thresh: float = 0.0, flow_quality_thresh: float = 0.0, min_bins: int = 3) -> Dict[str, pd.DataFrame]:
    """Classify parent PBEs independently for spatial_pli and flow substrates.

    Returns:
        ``{'spatial_pli': phenotypes_df, 'flow': phenotypes_df}``
    """
    spatial_runs = runs_from_spatial_subsequences_df(spatial_df, method=TrajLikeMethod.spatial_pli.value)
    flow_runs = runs_from_flow_trajectories_df(flow_df, method=TrajLikeMethod.flow.value)
    return {
        TrajLikeMethod.spatial_pli.value: classify_parent_epochs_from_traj_runs(spatial_runs, parent_epochs_df=parent_epochs_df, method=TrajLikeMethod.spatial_pli.value, quality_thresh=float(spatial_quality_thresh), min_bins=int(min_bins)),
        TrajLikeMethod.flow.value: classify_parent_epochs_from_traj_runs(flow_runs, parent_epochs_df=parent_epochs_df, method=TrajLikeMethod.flow.value, quality_thresh=float(flow_quality_thresh), min_bins=int(min_bins)),
    }


def parent_epochs_from_fat_df(fat_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Extract unique PBE/ripple parent epochs from FAT for ``non_replay`` coverage."""
    if (fat_df is None) or (len(fat_df) == 0):
        return pd.DataFrame(columns=['session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop'])
    df = fat_df.copy()
    if 'known_named_decoding_epochs_type' in df.columns:
        df = df[df['known_named_decoding_epochs_type'].astype(str).str.lower().isin(['pbe', 'ripple'])].copy()
    start_col = None
    for cand in ('parent_epoch_start_t', 'parent_epoch_start', 'epoch_start_t', 'ripple_start_t', 'start'):
        if cand in df.columns:
            start_col = cand
            break
    ## END for cand in (...)...
    stop_col = None
    for cand in ('parent_epoch_end_t', 'parent_epoch_stop', 'epoch_end_t', 'ripple_end_t', 'stop'):
        if cand in df.columns:
            stop_col = cand
            break
    ## END for cand in (...)...
    out = pd.DataFrame()
    out['session_name'] = _coerce_session_name(df['session_name']) if ('session_name' in df.columns) else ''
    out['epoch_idx'] = pd.to_numeric(df['epoch_idx'], errors='coerce') if ('epoch_idx' in df.columns) else np.nan
    out['parent_epoch_start'] = pd.to_numeric(df[start_col], errors='coerce') if (start_col is not None) else np.nan
    out['parent_epoch_stop'] = pd.to_numeric(df[stop_col], errors='coerce') if (stop_col is not None) else np.nan
    return out.drop_duplicates(subset=['session_name', 'epoch_idx', 'parent_epoch_start'], keep='first').reset_index(drop=True)
