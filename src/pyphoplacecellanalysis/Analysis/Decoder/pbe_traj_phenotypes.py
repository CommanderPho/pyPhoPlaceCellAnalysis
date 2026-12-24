"""Post-hoc four-way PBE phenotype taxonomy from traj-like CSV substrates.

Applies identical concurrent / time_multiplex / solo_context / non_replay rules to:
  1. spatial_pli — `(spatial_subsequences_df)` (PLI + heuristic partition + joints)
  2. flow — `(posterior_flow_trajectories_df)` (posterior optical-flow runs)

No pipeline recompute; CSV interval algebra only. Does not use PBEFlickering labels.

The second half of this module (``compute_multi_template_replay`` and the ``plot_figure*_analog`` functions) reproduces the
outputs and figures of Mou & Ji (2026, Neuron, "Simultaneous awake replay of multiple spatial representations"; MATLAB code
github.com/DaoyunJiLab/DM2021) on the same run tables: sRE/dRE/tRE event classes, coincidence / random-combination /
(optional) chance shuffle nulls, dRE time overlap, same-track vs cross-track and end-converging dREs, and
context-congruent vs incongruent dREs. See the mapping table above ``DECODER_RUN_DIRECTION``.
"""
from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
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
def runs_from_spatial_subsequences_df(spatial_df: Optional[pd.DataFrame], method: str = TrajLikeMethod.spatial_pli.value, drop_redundant: bool = True) -> pd.DataFrame:
    """Normalize `(spatial_subsequences_df)` / `(spatial_subsequences_v2_df)` rows into the common run schema.

    One run per decoder member of a joint. ``quality`` prefers ``track_coverage_score``, else ``span_cm`` (v2) / ``total_distance_traveled`` (v1).
    Keeps ``n_decoders_in_joint`` as a diagnostic column when present (not used for concurrent gating); on v2 tables also carries ``n_decoders_in_joint_nonredundant``.

    ``algorithm='v2'`` tables also carry ``redundant_with`` (the decoder whose MAP path this run duplicates, e.g. LR vs RL decoding the same spikes);
    it becomes ``redundant_with`` (str, '' when not redundant) and ``is_redundant``. ``drop_redundant=True`` (default) removes those runs, so a duplicated path
    counts as one decoder in every downstream concurrency count (phenotypes, sRE/dRE/tRE/qRE, context-switch gating). v1 tables have no such column
    and are unaffected. ``travel_cm`` prefers v2 ``displacement_cm`` (|last−first|), else falls back to ``total_distance_traveled`` (path length).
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
    ## v2 coverage is span/track_length; when coverage is missing fall back to span_cm then path length:
    if 'span_cm' in df.columns:
        quality = quality.where(quality.notna(), pd.to_numeric(df['span_cm'], errors='coerce'))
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
    ## Carried for the multi-template (sRE/dRE) analysis; not used by the phenotype classifier:
    out['direction'] = pd.to_numeric(df['direction'], errors='coerce') if ('direction' in df.columns) else np.nan
    ## v2 travel gate uses net displacement; v1 only has path length (`total_distance_traveled`):
    if 'displacement_cm' in df.columns:
        out['travel_cm'] = pd.to_numeric(df['displacement_cm'], errors='coerce').abs()
    elif 'total_distance_traveled' in df.columns:
        out['travel_cm'] = pd.to_numeric(df['total_distance_traveled'], errors='coerce')
    else:
        out['travel_cm'] = np.nan
    ## `SpatialSubsequenceExtraction` algorithm='v2' diagnostics (carried only; not used for gating):
    for v2_col in ('displacement_cm', 'span_cm', 'duration_s', 'linear_fit_r', 'n_decoders_in_joint_nonredundant'):
        if v2_col in df.columns:
            out[v2_col] = pd.to_numeric(df[v2_col], errors='coerce')
    ## END for v2_col in (...)...
    if 'redundant_with' in df.columns:
        ## CSV round-trips write '' and read it back as NaN:
        redundant_with = df['redundant_with'].astype(object).where(df['redundant_with'].notna(), '').astype(str).str.strip()
        redundant_with = redundant_with.where(~redundant_with.str.lower().isin(('nan', 'none')), '')
        out['redundant_with'] = redundant_with
        out['is_redundant'] = redundant_with.str.len().gt(0)

    ## Carried for ContextSwitchGrammar bin-level traj gating:
    out['start_bin'] = pd.to_numeric(df['start_bin'], errors='coerce') if ('start_bin' in df.columns) else np.nan
    out['end_bin'] = pd.to_numeric(df['end_bin'], errors='coerce') if ('end_bin' in df.columns) else np.nan

    valid = out['start_t'].notna() & out['end_t'].notna() & (out['end_t'] > out['start_t']) & out['decoder_name'].astype(str).str.len().gt(0)
    if bool(drop_redundant) and ('is_redundant' in out.columns):
        valid = valid & (~out['is_redundant'].astype(bool))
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
    ## Carried for the multi-template (sRE/dRE) analysis; not used by the phenotype classifier:
    out['direction'] = pd.to_numeric(df['direction'], errors='coerce') if ('direction' in df.columns) else np.nan
    out['travel_cm'] = pd.to_numeric(df['travel_cm'], errors='coerce') if ('travel_cm' in df.columns) else np.nan
    ## Carried for ContextSwitchGrammar bin-level traj gating:
    out['start_bin'] = pd.to_numeric(df['start_bin'], errors='coerce') if ('start_bin' in df.columns) else np.nan
    out['end_bin'] = pd.to_numeric(df['end_bin'], errors='coerce') if ('end_bin' in df.columns) else np.nan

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
                          spatial_quality_thresh: float = 0.0, flow_quality_thresh: float = 0.0, min_bins: int = 3, drop_redundant_spatial_runs: bool = True) -> Dict[str, pd.DataFrame]:
    """Classify parent PBEs independently for spatial_pli and flow substrates.

    ``drop_redundant_spatial_runs`` (default True): with an ``algorithm='v2'`` spatial table, ignore runs flagged ``redundant_with`` (see ``runs_from_spatial_subsequences_df``).

    Returns:
        ``{'spatial_pli': phenotypes_df, 'flow': phenotypes_df}``
    """
    spatial_runs = runs_from_spatial_subsequences_df(spatial_df, method=TrajLikeMethod.spatial_pli.value, drop_redundant=bool(drop_redundant_spatial_runs))
    flow_runs = runs_from_flow_trajectories_df(flow_df, method=TrajLikeMethod.flow.value)
    return {
        TrajLikeMethod.spatial_pli.value: classify_parent_epochs_from_traj_runs(spatial_runs, parent_epochs_df=parent_epochs_df, method=TrajLikeMethod.spatial_pli.value, quality_thresh=float(spatial_quality_thresh), min_bins=int(min_bins)),
        TrajLikeMethod.flow.value: classify_parent_epochs_from_traj_runs(flow_runs, parent_epochs_df=parent_epochs_df, method=TrajLikeMethod.flow.value, quality_thresh=float(flow_quality_thresh), min_bins=int(min_bins)),
    }


def _subfn_full_session_names(df: pd.DataFrame) -> pd.Series:
    """Full ``{format_name}_{animal}_{exper_name}_{session_name}`` names. Raw per-session FAT CSVs store only the bare session
    (e.g. ``2006-6-08_14-26-15``) in ``session_name``, while the run CSVs use the full name; names that already start with
    ``format_name`` are left unchanged."""
    sess = df['session_name'].astype(str)
    if not all(c in df.columns for c in ('format_name', 'animal', 'exper_name')):
        return sess
    prefixes = df['format_name'].astype(str) + '_' + df['animal'].astype(str) + '_' + df['exper_name'].astype(str) + '_'
    fmts = df['format_name'].astype(str)
    return pd.Series([s if s.startswith(f) else (p + s) for s, p, f in zip(sess, prefixes, fmts)], index=df.index, dtype=object)


def parent_epochs_from_fat_df(fat_df: Optional[pd.DataFrame], epoch_types: Sequence[str] = ('pbe', 'ripple'), trained_compute_epochs: Optional[Sequence[str]] = None,
                              masked_time_bin_fill_types: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Extract unique PBE/ripple parent epochs from FAT for ``non_replay`` coverage.

    ``epoch_types`` filters ``known_named_decoding_epochs_type``. Pass ``('pbe',)`` when the runs came from PBE decodes (the
    ``(spatial_subsequences_df)`` default) so ripple rows do not inflate the PBE universe used by the shuffle nulls.

    ``trained_compute_epochs`` / ``masked_time_bin_fill_types`` (None = no filter) pick one decoding variant. FAT stacks several
    variants of the same PBEs: laps-trained decodes have shifted starts, and the ``dropped`` fill type trims stops to whole bins.
    The exported spatial / flow CSVs (as of 2026-12) were decoded from ``trained_compute_epochs='non_pbe'``, so for the
    multi-template analysis use ``trained_compute_epochs=('non_pbe',), masked_time_bin_fill_types=('ignore',)``.
    Carries ``pre_post_delta_category`` when FAT has it (a fallback for ``epoch_group`` when no t_delta is given).
    """
    if (fat_df is None) or (len(fat_df) == 0):
        return pd.DataFrame(columns=['session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop'])
    df = fat_df.copy()
    if 'known_named_decoding_epochs_type' in df.columns:
        df = df[df['known_named_decoding_epochs_type'].astype(str).str.lower().isin([str(t).lower() for t in epoch_types])].copy()
    for col, allowed in (('trained_compute_epochs', trained_compute_epochs), ('masked_time_bin_fill_type', masked_time_bin_fill_types)):
        if (allowed is not None) and (col in df.columns):
            df = df[df[col].astype(str).str.lower().isin([str(v).lower() for v in allowed])].copy()
    ## END for col, allowed in (...)...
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
    out['session_name'] = _coerce_session_name(_subfn_full_session_names(df)) if ('session_name' in df.columns) else ''
    out['epoch_idx'] = pd.to_numeric(df['epoch_idx'], errors='coerce') if ('epoch_idx' in df.columns) else np.nan
    out['parent_epoch_start'] = pd.to_numeric(df[start_col], errors='coerce') if (start_col is not None) else np.nan
    out['parent_epoch_stop'] = pd.to_numeric(df[stop_col], errors='coerce') if (stop_col is not None) else np.nan
    if 'pre_post_delta_category' in df.columns:
        out['pre_post_delta_category'] = df['pre_post_delta_category'].values
    return out.drop_duplicates(subset=['session_name', 'epoch_idx', 'parent_epoch_start'], keep='first').reset_index(drop=True)


# ==================================================================================================================== #
# Multi-template replay events (Mou & Ji 2026, Neuron): sRE/dRE/tRE taxonomy, shuffle nulls, paper-style outputs       #
# ==================================================================================================================== #
# Paper concept                                   -> analogue here
#   4 place-cell templates (T-maze trajectories)   -> 4 directional decoders (long_LR, long_RL, short_LR, short_RL)
#   maze side (left / right)                       -> track context (Long / Short)
#   outbound / inbound trajectory                  -> running direction (LR / RL)
#   RE of one template within a PBE                -> >= 1 qualifying traj-like run of that decoder inside the PBE
#   forward / reverse (sign of R)                  -> run travel direction equals / opposes the decoder's running direction
#   sRE / dRE / tRE (mRE = >= 2 templates)         -> 1 / 2 / 3 (4 = qRE) distinct decoders replayed in the PBE
#   ipsilateral dRE (2 combinations)               -> same_track dRE (long_LR + long_RL, short_LR + short_RL)
#   contralateral dRE (4 combinations)             -> cross_track dRE
#   reward-converging ipsilateral dRE              -> end-converging same_track dRE: both runs travel toward the same track end
#                                                     (a linear track has a reward well at each end, so 2 of the 4 direction
#                                                     combinations converge, versus 1 of 4 onto the T-maze reward site)
#   box / maze                                     -> epoch_group: pre_delta / post_delta (from each session's t_delta), else 'all'
#   correct / wrong ipsilateral dRE                -> context-congruent / incongruent same_track dRE: the replayed track is / is not
#                                                     the track in effect (Long pre-delta, Short post-delta)
#   chance distribution (global cell-ID shuffle)   -> optional ``chance_runs_df`` with a ``shuffle_idx`` column. It needs re-decoding of
#                                                     cell-ID-shuffled spikes, so it cannot be built from the exported CSVs alone.
#   coincidence distribution                       -> each decoder's REs re-placed at random among all PBEs of the session-group
#   random-combination distribution                -> decoder identities (with their directions) re-paired among all dRE members
#   replay strength                                -> z of the actual count against the chance distribution (NaN without chance)
#   time overlap of a dRE                          -> overlap of the two RE spans / max(span1, span2) x 100 (paper), plus a stricter
#                                                     overlap of the run intervals themselves
# Differences that matter when comparing numbers: RE spans here are the first/last bin of qualifying runs (the paper uses the
# first/last spike of any template cell in the PBE); RE detection is the traj-like run gate (the paper uses circular-shuffle
# P < 0.05, |R| >= 0.5, >= 60 ms and >= 25 cm; ``min_duration_s`` / ``min_travel_cm`` mirror the last two); rates are per minute
# of the supplied durations (the paper uses reward-consumption minutes) or per 100 PBEs when no durations are given; paired
# comparisons use a Wilcoxon signed-rank test across sessions (the paper uses linear mixed-effects models).

DECODER_RUN_DIRECTION: Dict[str, int] = {'long_LR': -1, 'long_RL': 1, 'short_LR': -1, 'short_RL': 1}  # mirrors heuristic_replay_scoring.DECODER_DIRECTION_MAP (LR = leftward = decreasing x)
CANONICAL_DECODER_NAMES: Tuple[str, ...] = ('long_LR', 'long_RL', 'short_LR', 'short_RL')
SAME_TRACK_DECODER_PAIRS: Dict[str, Tuple[str, str]] = {'Long': ('long_LR', 'long_RL'), 'Short': ('short_LR', 'short_RL')}
CURRENT_TRACK_CONTEXT_BY_EPOCH_GROUP: Dict[str, Optional[str]] = {'pre_delta': 'Long', 'post_delta': 'Short', 'all': None}
EPOCH_GROUP_ORDER: Tuple[str, ...] = ('pre_delta', 'post_delta', 'all')
RE_CLASS_BY_N_DECODERS: Dict[int, str] = {0: 'none', 1: 'sRE', 2: 'dRE', 3: 'tRE', 4: 'qRE'}


class ShuffleNullType(str, Enum):
    """Null distributions of Mou & Ji (2026)."""
    chance = 'chance'  # global cell-ID shuffle, re-decoded; its z is the paper's "replay strength"
    coincidence = 'coincidence'  # REs of each decoder re-placed among all PBEs (keeps per-decoder RE counts and directions)
    random_combination = 'random_combination'  # decoder identities re-paired among dRE members (keeps the number of dREs)


MULTI_TEMPLATE_CATEGORIES: Tuple[str, ...] = ('RE', 'sRE', 'dRE', 'tRE', 'qRE', 'mRE',
    'dRE_same_track', 'dRE_cross_track', 'dRE_converging', 'dRE_nonconverging',
    'dRE_congruent', 'dRE_incongruent', 'dRE_converging_congruent', 'dRE_converging_incongruent',
    'sRE_congruent', 'sRE_incongruent')
## The random-combination null only re-pairs dRE members, so it applies to the dRE sub-types:
RANDOM_COMBINATION_CATEGORIES: Tuple[str, ...] = ('dRE_same_track', 'dRE_cross_track', 'dRE_converging', 'dRE_nonconverging',
    'dRE_congruent', 'dRE_incongruent', 'dRE_converging_congruent', 'dRE_converging_incongruent')
## Combinations each category spans, for per-combination occurrence rates (the paper averages ipsi/contra and converging/non-converging rates over their combinations):
N_COMBINATIONS_BY_CATEGORY: Dict[str, int] = {'sRE': 4, 'dRE': 6, 'tRE': 4, 'qRE': 1, 'dRE_same_track': 2, 'dRE_cross_track': 4, 'dRE_converging': 2, 'dRE_nonconverging': 2, 'sRE_congruent': 2, 'sRE_incongruent': 2}
_CONTEXT_DEPENDENT_CATEGORIES: Tuple[str, ...] = ('dRE_congruent', 'dRE_incongruent', 'dRE_converging_congruent', 'dRE_converging_incongruent', 'sRE_congruent', 'sRE_incongruent')

RE_COLUMNS: List[str] = ['session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'decoder_name', 'track_context',
    're_start_t', 're_end_t', 're_duration_s', 'n_runs', 'n_bins', 'best_quality', 'travel_cm', 'abs_direction', 'is_mixed_direction',
    'replay_direction', 'end_toward', 'method']


def _subfn_norm_sf(z: float) -> float:
    """One-sided normal tail P(Z > |z|); the paper's z-test p values are one-sided in the direction of the effect."""
    if not np.isfinite(z):
        return 0.0
    return float(0.5 * math.erfc(abs(float(z)) / math.sqrt(2.0)))


def _subfn_z_against_null(actual: float, null_values: Any) -> Tuple[float, float, float, float]:
    """(null_mean, null_std, z, p_one_sided) of ``actual`` against a shuffle distribution."""
    vals = np.asarray(null_values, dtype=float).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if (len(vals) < 2) or (actual is None) or (not np.isfinite(actual)):
        return np.nan, np.nan, np.nan, np.nan
    null_mean = float(np.mean(vals))
    null_std = float(np.std(vals, ddof=1))
    if null_std > 0.0:
        z = (float(actual) - null_mean) / null_std
    elif float(actual) == null_mean:
        z = 0.0
    else:
        z = float(np.sign(float(actual) - null_mean) * np.inf)
    return null_mean, null_std, float(z), _subfn_norm_sf(z)


def _subfn_t_delta_frame(t_delta_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Normalize a per-session ``t_delta_df`` (session_name as a column or the index) to session_name / t_start / t_delta / t_end."""
    if (t_delta_df is None) or (len(t_delta_df) == 0):
        return None
    td = t_delta_df.copy()
    if 'session_name' not in td.columns:
        td = td.reset_index()
        if 'session_name' not in td.columns:
            td = td.rename(columns={td.columns[0]: 'session_name'})
    if 't_delta' not in td.columns:
        return None
    keep = [c for c in ('session_name', 't_start', 't_delta', 't_end') if c in td.columns]
    td = td[keep].copy()
    td['session_name'] = _coerce_session_name(td['session_name'])
    for c in keep[1:]:
        td[c] = pd.to_numeric(td[c], errors='coerce')
    return td.drop_duplicates('session_name', keep='first').reset_index(drop=True)


@function_attributes(short_name=None, tags=['multi-template', 'replay', 'delta', 'group'], input_requires=[], output_provides=[], uses=[], used_by=['compute_multi_template_replay'], creation_date='2026-12-10 13:00', related_items=[])
def assign_epoch_groups(epochs_df: pd.DataFrame, t_delta_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Add ``epoch_group`` (``pre_delta`` / ``post_delta``; ``all`` without a t_delta) and ``current_track_context`` (Long / Short / None).

    Uses an existing ``t_delta`` column first, then ``t_delta_df`` by session, then FAT's ``pre_post_delta_category`` (``pre-delta`` /
    ``post-delta``) when present. Pre/post-delta plays the role of the paper's box/maze split.
    """
    out = epochs_df.copy()
    t_delta = pd.to_numeric(out['t_delta'], errors='coerce') if ('t_delta' in out.columns) else pd.Series(np.nan, index=out.index, dtype=float)
    td = _subfn_t_delta_frame(t_delta_df)
    if (td is not None) and ('session_name' in out.columns):
        mapped = _coerce_session_name(out['session_name'].fillna('')).map(td.set_index('session_name')['t_delta'])
        t_delta = t_delta.where(t_delta.notna(), pd.to_numeric(mapped, errors='coerce'))
    start = pd.to_numeric(out['parent_epoch_start'], errors='coerce') if ('parent_epoch_start' in out.columns) else pd.Series(np.nan, index=out.index, dtype=float)
    is_unknown = (t_delta.isna() | start.isna()).to_numpy()
    groups = np.where(is_unknown, 'all', np.where((start < t_delta).to_numpy(), 'pre_delta', 'post_delta')).astype(object)
    if 'pre_post_delta_category' in out.columns:
        fat_groups = out['pre_post_delta_category'].astype(str).str.lower().str.replace('-', '_', regex=False).to_numpy()
        use_fat = is_unknown & np.isin(fat_groups, ('pre_delta', 'post_delta'))
        groups[use_fat] = fat_groups[use_fat]
    out['epoch_group'] = groups
    out['current_track_context'] = out['epoch_group'].map(CURRENT_TRACK_CONTEXT_BY_EPOCH_GROUP)
    return out


@function_attributes(short_name=None, tags=['multi-template', 'replay', 'delta', 'rate'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-12-10 13:00', related_items=['compute_multi_template_replay'])
def group_durations_from_t_delta_df(t_delta_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """(session_name, epoch_group, duration_s) with pre_delta = t_delta - t_start and post_delta = t_end - t_delta.

    These are whole-epoch durations, running included. The paper's rates are per minute of reward consumption, so pass immobility
    (or PBE-eligible) durations instead when you have them.
    """
    td = _subfn_t_delta_frame(t_delta_df)
    if (td is None) or ('t_start' not in td.columns) or ('t_end' not in td.columns):
        return None
    rows: List[Dict[str, Any]] = []
    for _, r in td.iterrows():
        rows.append({'session_name': r['session_name'], 'epoch_group': 'pre_delta', 'duration_s': float(r['t_delta'] - r['t_start'])})
        rows.append({'session_name': r['session_name'], 'epoch_group': 'post_delta', 'duration_s': float(r['t_end'] - r['t_delta'])})
    ## END for _, r in td.iterrows()...
    return pd.DataFrame(rows)


def _subfn_duration_lookup(group_durations_df: Optional[pd.DataFrame]) -> Dict[Tuple[str, str], float]:
    if (group_durations_df is None) or (len(group_durations_df) == 0):
        return {}
    df = group_durations_df.copy()
    if ('duration_s' not in df.columns) and ('duration_min' in df.columns):
        df['duration_s'] = pd.to_numeric(df['duration_min'], errors='coerce') * 60.0
    if ('duration_s' not in df.columns) or ('session_name' not in df.columns) or ('epoch_group' not in df.columns):
        return {}
    sessions = _coerce_session_name(df['session_name'].fillna(''))
    durations = pd.to_numeric(df['duration_s'], errors='coerce')
    return {(str(s), str(g)): float(d) for s, g, d in zip(sessions, df['epoch_group'].astype(str), durations)}


def _subfn_qualify_runs_for_re(runs_df: Optional[pd.DataFrame], quality_thresh: float, min_bins: int, min_duration_s: Optional[float] = None,
                               min_travel_cm: Optional[float] = None, debug_print: bool = False) -> pd.DataFrame:
    """``qualify_traj_runs`` plus the paper-style duration / travel gates; coerces session names and fills ``track_context``."""
    qualified = qualify_traj_runs(runs_df, quality_thresh=quality_thresh, min_bins=min_bins)
    if len(qualified) == 0:
        return qualified
    mask = pd.Series(True, index=qualified.index)
    if min_duration_s is not None:
        dur = pd.to_numeric(qualified['end_t'], errors='coerce') - pd.to_numeric(qualified['start_t'], errors='coerce')
        mask = mask & dur.ge(float(min_duration_s))
    if min_travel_cm is not None:
        if ('travel_cm' in qualified.columns) and pd.to_numeric(qualified['travel_cm'], errors='coerce').notna().any():
            mask = mask & pd.to_numeric(qualified['travel_cm'], errors='coerce').fillna(-np.inf).ge(float(min_travel_cm))
        elif debug_print:
            print('WARN: min_travel_cm was given but the runs carry no travel_cm; travel gate skipped.')
    out = qualified.loc[mask].reset_index(drop=True)
    out['session_name'] = _coerce_session_name(out['session_name'].fillna('')) if ('session_name' in out.columns) else ''
    if 'track_context' not in out.columns:
        out['track_context'] = out['decoder_name'].map(track_context_from_decoder_name)
    return out


@function_attributes(short_name=None, tags=['multi-template', 'replay', 'RE'], input_requires=[], output_provides=[], uses=[], used_by=['compute_multi_template_replay'], creation_date='2026-12-10 13:00', related_items=[])
def replay_events_from_qualified_runs(qualified_runs: Optional[pd.DataFrame], extra_key_cols: Sequence[str] = ()) -> pd.DataFrame:
    """Collapse qualified runs to one replay event (RE) per (parent PBE, decoder[, extra keys]): the analogue of one template's RE.

    Span = first run start to last run end. ``abs_direction`` is the travel sign of the longest run (+1 toward high x).
    ``replay_direction`` is ``forward`` when that sign equals ``DECODER_RUN_DIRECTION[decoder]``, else ``reverse``.
    ``end_toward`` is the track end the replay moves toward (``high_x`` / ``low_x``).
    """
    extra_key_cols = [c for c in extra_key_cols if (qualified_runs is not None) and (c in qualified_runs.columns)]
    out_cols = RE_COLUMNS + list(extra_key_cols) + ['_run_intervals']
    if (qualified_runs is None) or (len(qualified_runs) == 0):
        return pd.DataFrame(columns=out_cols)
    df = qualified_runs.copy()
    for c in ('epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 'direction', 'travel_cm'):
        if c not in df.columns:
            df[c] = np.nan
    if 'method' not in df.columns:
        df['method'] = ''
    df['_start'] = pd.to_numeric(df['start_t'], errors='coerce')
    df['_end'] = pd.to_numeric(df['end_t'], errors='coerce')
    df['_n_bins'] = pd.to_numeric(df['n_bins'], errors='coerce').fillna(0.0)
    df['_quality'] = pd.to_numeric(df['quality'], errors='coerce')
    df['_dir'] = np.sign(pd.to_numeric(df['direction'], errors='coerce'))
    key_cols = ['session_name', 'parent_epoch_start'] + list(extra_key_cols) + ['decoder_name']

    rows: List[Dict[str, Any]] = []
    for keys, grp in df.groupby(key_cols, dropna=False, sort=False):
        key_map = dict(zip(key_cols, keys if isinstance(keys, tuple) else (keys,)))
        decoder_name = str(key_map['decoder_name'])
        order = np.lexsort((-grp['_quality'].fillna(-np.inf).to_numpy(dtype=float), -grp['_n_bins'].to_numpy(dtype=float)))  # longest run first, then best quality
        dominant_dir = float(grp['_dir'].to_numpy(dtype=float)[int(order[0])])
        finite_dirs = grp['_dir'].to_numpy(dtype=float)
        finite_dirs = finite_dirs[np.isfinite(finite_dirs) & (finite_dirs != 0.0)]
        if np.isfinite(dominant_dir) and (dominant_dir != 0.0):
            abs_dir = dominant_dir
        else:
            abs_dir = float(finite_dirs[0]) if (len(finite_dirs) > 0) else np.nan
        run_dir = DECODER_RUN_DIRECTION.get(decoder_name, None)
        replay_direction = (('forward' if (int(abs_dir) == int(run_dir)) else 'reverse') if (np.isfinite(abs_dir) and (run_dir is not None)) else None)
        end_toward = (('high_x' if (abs_dir > 0) else 'low_x') if np.isfinite(abs_dir) else None)
        intervals = sorted([(float(s), float(e)) for s, e in zip(grp['_start'], grp['_end']) if np.isfinite(s) and np.isfinite(e) and (e > s)])
        re_start = float(min(s for s, _ in intervals)) if (len(intervals) > 0) else np.nan
        re_end = float(max(e for _, e in intervals)) if (len(intervals) > 0) else np.nan
        qualities = grp['_quality'].to_numpy(dtype=float)
        travel = pd.to_numeric(grp['travel_cm'], errors='coerce')
        row = {
            'session_name': str(key_map['session_name']),
            'epoch_idx': pd.to_numeric(grp['epoch_idx'], errors='coerce').iloc[0],
            'parent_epoch_start': key_map['parent_epoch_start'],
            'parent_epoch_stop': pd.to_numeric(grp['parent_epoch_stop'], errors='coerce').iloc[0],
            'decoder_name': decoder_name,
            'track_context': track_context_from_decoder_name(decoder_name),
            're_start_t': re_start,
            're_end_t': re_end,
            're_duration_s': (re_end - re_start) if (np.isfinite(re_start) and np.isfinite(re_end)) else np.nan,
            'n_runs': int(len(grp)),
            'n_bins': float(grp['_n_bins'].sum()),
            'best_quality': float(np.nanmax(qualities)) if np.any(np.isfinite(qualities)) else np.nan,
            'travel_cm': float(travel.sum()) if travel.notna().any() else np.nan,
            'abs_direction': abs_dir,
            'is_mixed_direction': bool(len(np.unique(finite_dirs)) > 1),
            'replay_direction': replay_direction,
            'end_toward': end_toward,
            'method': str(grp['method'].iloc[0]),
            '_run_intervals': intervals,
        }
        for c in extra_key_cols:
            row[c] = key_map[c]
        rows.append(row)
    ## END for keys, grp in df.groupby(key_cols, dropna=False, sort=False)...
    return pd.DataFrame(rows, columns=out_cols)


def _subfn_parent_universe(parent_epochs_df: Optional[pd.DataFrame], fallback_df: Optional[pd.DataFrame], t_delta_df: Optional[pd.DataFrame], debug_print: bool,
                           start_tol_sec: float = 0.05) -> pd.DataFrame:
    """Unique (session, parent start) PBE universe with ``epoch_group`` / ``current_track_context``; RangeIndex sorted by session then start.
    Warns when distinct PBEs start within ``start_tol_sec`` of each other, the sign of a universe that stacks several FAT decoding variants."""
    base_cols = ['session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop']
    have_parents = (parent_epochs_df is not None) and (len(parent_epochs_df) > 0)
    src = parent_epochs_df if have_parents else fallback_df
    if (not have_parents) and debug_print:
        print('WARN: no parent_epochs_df, so the PBE universe is only the epochs with >= 1 RE. The coincidence null then over-predicts co-occurrence (dRE z biased low). '
              'Pass parent_epochs_from_fat_df(FAT_df, epoch_types=("pbe",), trained_compute_epochs=("non_pbe",), masked_time_bin_fill_types=("ignore",)).')
    if (src is None) or (len(src) == 0):
        return pd.DataFrame(columns=base_cols + ['epoch_group', 'current_track_context'])
    work = pd.DataFrame(index=src.index)
    work['session_name'] = _coerce_session_name(src['session_name'].fillna('')) if ('session_name' in src.columns) else ''
    for c in base_cols[1:]:
        work[c] = pd.to_numeric(src[c], errors='coerce') if (c in src.columns) else np.nan
    if 't_delta' in src.columns:
        work['t_delta'] = pd.to_numeric(src['t_delta'], errors='coerce')
    if 'pre_post_delta_category' in src.columns:
        work['pre_post_delta_category'] = src['pre_post_delta_category']
    work = work.dropna(subset=['parent_epoch_start'])
    work['_start_key'] = work['parent_epoch_start'].round(4)
    work = work.drop_duplicates(subset=['session_name', '_start_key'], keep='first').drop(columns=['_start_key'])
    work = assign_epoch_groups(work, t_delta_df=t_delta_df)
    work = work.sort_values(['session_name', 'parent_epoch_start'], kind='mergesort').reset_index(drop=True)
    if have_parents and debug_print and (len(work) > 1):
        same_sess = (work['session_name'].to_numpy()[1:] == work['session_name'].to_numpy()[:-1])
        n_close = int(np.sum(same_sess & (np.diff(work['parent_epoch_start'].to_numpy(dtype=float)) < float(start_tol_sec))))
        if n_close > (0.01 * len(work)):
            print(f'WARN: {n_close}/{len(work)} parent PBEs start within {start_tol_sec} s of another in the same session. The universe probably stacks several FAT '
                  f'decoding variants, which inflates n_pbe and the coincidence-null z. Filter it: parent_epochs_from_fat_df(FAT_df, epoch_types=("pbe",), '
                  f'trained_compute_epochs=("non_pbe",), masked_time_bin_fill_types=("ignore",)).')
    return work


def _subfn_match_to_parent_rows(df: pd.DataFrame, parents: pd.DataFrame, start_tol_sec: float) -> np.ndarray:
    """Row index into ``parents`` of the nearest parent start within ``start_tol_sec`` in the same session; -1 when none."""
    out = np.full((len(df),), -1, dtype=int)
    if (len(df) == 0) or (len(parents) == 0):
        return out
    df_sess = _coerce_session_name(df['session_name'].fillna('')).to_numpy()
    df_start = pd.to_numeric(df['parent_epoch_start'], errors='coerce').to_numpy(dtype=float)
    for sess, p_grp in parents.groupby('session_name', sort=False):
        p_starts = p_grp['parent_epoch_start'].to_numpy(dtype=float)
        p_rows = p_grp.index.to_numpy()
        keep = np.isfinite(p_starts)
        p_starts, p_rows = p_starts[keep], p_rows[keep]
        if len(p_starts) == 0:
            continue
        order = np.argsort(p_starts, kind='mergesort')
        p_starts, p_rows = p_starts[order], p_rows[order]
        sel = np.flatnonzero((df_sess == sess) & np.isfinite(df_start))
        if len(sel) == 0:
            continue
        pos = np.searchsorted(p_starts, df_start[sel])
        lo = np.clip(pos - 1, 0, len(p_starts) - 1)
        hi = np.clip(pos, 0, len(p_starts) - 1)
        d_lo = np.abs(df_start[sel] - p_starts[lo])
        d_hi = np.abs(df_start[sel] - p_starts[hi])
        best = np.where(d_hi < d_lo, hi, lo)
        ok = np.minimum(d_lo, d_hi) <= float(start_tol_sec)
        out[sel[ok]] = p_rows[best[ok]]
    ## END for sess, p_grp in parents.groupby('session_name', sort=False)...
    return out


def _subfn_interval_union(intervals: Sequence[Tuple[float, float]]) -> List[List[float]]:
    merged: List[List[float]] = []
    for s, e in sorted(intervals):
        if merged and (s <= merged[-1][1]):
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([float(s), float(e)])
    ## END for s, e in sorted(intervals)...
    return merged


def _subfn_union_intersection_duration(a: Sequence[Tuple[float, float]], b: Sequence[Tuple[float, float]]) -> float:
    """Total time covered by both interval sets."""
    ua, ub = _subfn_interval_union(a), _subfn_interval_union(b)
    i = j = 0
    total = 0.0
    while (i < len(ua)) and (j < len(ub)):
        lo = max(ua[i][0], ub[j][0])
        hi = min(ua[i][1], ub[j][1])
        if hi > lo:
            total += (hi - lo)
        if ua[i][1] < ub[j][1]:
            i += 1
        else:
            j += 1
    ## END while (i < len(ua)) and (j < len(ub))...
    return float(total)


def _subfn_build_events_df(re_df: pd.DataFrame, qualified: pd.DataFrame, parents: pd.DataFrame, method: str) -> pd.DataFrame:
    """One row per parent PBE: RE class, replayed decoders, dRE pair type / overlap / convergence / congruence, and the existing traj phenotype."""
    re_by_parent = {int(k): g for k, g in re_df.groupby('_parent_row', sort=False)} if (len(re_df) > 0) else {}
    runs_by_parent = {int(k): g for k, g in qualified.groupby('_parent_row', sort=False)} if ((len(qualified) > 0) and ('_parent_row' in qualified.columns)) else {}
    dec_rank = {d: i for i, d in enumerate(CANONICAL_DECODER_NAMES)}
    records: List[Dict[str, Any]] = []
    for p_row, parent in parents.iterrows():
        start = float(parent['parent_epoch_start']) if pd.notna(parent['parent_epoch_start']) else np.nan
        stop = float(parent['parent_epoch_stop']) if pd.notna(parent['parent_epoch_stop']) else np.nan
        current_track = parent.get('current_track_context', None)
        current_track = current_track if (current_track in SAME_TRACK_DECODER_PAIRS) else None
        rec: Dict[str, Any] = {
            'session_name': parent['session_name'], 'epoch_idx': parent['epoch_idx'], 'parent_epoch_start': start, 'parent_epoch_stop': stop,
            'pbe_duration_s': (stop - start) if (np.isfinite(start) and np.isfinite(stop)) else np.nan,
            'epoch_group': parent['epoch_group'], 'current_track_context': current_track, 'method': method,
            'n_replayed_decoders': 0, 're_class': 'none', 'is_RE': False, 'is_mRE': False,
            'replayed_decoders': '', 'replayed_track_contexts': '', 'replay_directions': '', 'best_quality': np.nan,
            'pair_type': None, 'pair_track_context': None, 'is_end_converging': None, 'converging_end': None, 'is_context_congruent': None,
            'span_overlap_s': np.nan, 'span_overlap_pct': np.nan, 'run_overlap_s': np.nan, 'run_overlap_pct': np.nan,
        }
        res = re_by_parent.get(int(p_row), None)
        if (res is not None) and (len(res) > 0):
            res = res.assign(_rank=res['decoder_name'].map(lambda d: dec_rank.get(str(d), 99))).sort_values(['_rank', 'decoder_name'], kind='mergesort')
            res = res.drop_duplicates('decoder_name', keep='first')
            decs = res['decoder_name'].astype(str).tolist()
            tracks = [t for t in res['track_context'].tolist() if t is not None]
            n = int(len(decs))
            rec['n_replayed_decoders'] = n
            rec['re_class'] = RE_CLASS_BY_N_DECODERS.get(n, 'qRE')
            rec['is_RE'] = True
            rec['is_mRE'] = bool(n >= 2)
            rec['replayed_decoders'] = '|'.join(decs)
            rec['replayed_track_contexts'] = '|'.join(sorted(set(tracks)))
            rec['replay_directions'] = '|'.join(f"{d}:{({'forward': 'fwd', 'reverse': 'rev'}).get(rd, '?')}" for d, rd in zip(decs, res['replay_direction'].tolist()))
            q = pd.to_numeric(res['best_quality'], errors='coerce')
            rec['best_quality'] = float(q.max()) if q.notna().any() else np.nan
            if (n == 1) and (current_track is not None) and (len(tracks) == 1):
                rec['is_context_congruent'] = bool(tracks[0] == current_track)
            if n == 2:
                r_a, r_b = res.iloc[0], res.iloc[1]
                is_same = (r_a['track_context'] is not None) and (r_a['track_context'] == r_b['track_context'])
                rec['pair_type'] = 'same_track' if is_same else 'cross_track'
                if is_same:
                    rec['pair_track_context'] = r_a['track_context']
                    dir_a, dir_b = float(r_a['abs_direction']), float(r_b['abs_direction'])
                    if np.isfinite(dir_a) and np.isfinite(dir_b):
                        rec['is_end_converging'] = bool(dir_a == dir_b)
                        rec['converging_end'] = (r_a['end_toward'] if (dir_a == dir_b) else None)
                    if current_track is not None:
                        rec['is_context_congruent'] = bool(r_a['track_context'] == current_track)
                span_a = (float(r_a['re_start_t']), float(r_a['re_end_t']))
                span_b = (float(r_b['re_start_t']), float(r_b['re_end_t']))
                max_dur = max(span_a[1] - span_a[0], span_b[1] - span_b[0])
                span_ov = max(0.0, min(span_a[1], span_b[1]) - max(span_a[0], span_b[0]))
                rec['span_overlap_s'] = span_ov
                rec['span_overlap_pct'] = (100.0 * span_ov / max_dur) if (max_dur > 0.0) else np.nan
                run_ov = _subfn_union_intersection_duration(r_a['_run_intervals'], r_b['_run_intervals'])
                rec['run_overlap_s'] = run_ov
                rec['run_overlap_pct'] = (100.0 * run_ov / max_dur) if (max_dur > 0.0) else np.nan
        ## END if (res is not None) and (len(res) > 0)...
        epoch_runs = runs_by_parent.get(int(p_row), None)
        if epoch_runs is None:
            epoch_runs = _empty_runs_df()
        summary = _subfn_classify_one_epoch_runs(epoch_runs, start, stop)
        rec['traj_phenotype'] = summary['phenotype']
        rec['max_concurrent_decoders'] = summary['max_concurrent_decoders']
        rec['coverage_frac'] = summary['coverage_frac']
        records.append(rec)
    ## END for p_row, parent in parents.iterrows()...
    events_df = pd.DataFrame.from_records(records)
    for c in ('is_end_converging', 'is_context_congruent'):
        if c in events_df.columns:
            events_df[c] = events_df[c].astype('boolean')
    return events_df


def _subfn_count_categories(present: Dict[str, np.ndarray], absdir: Dict[str, np.ndarray], current_track: Optional[str]) -> Dict[str, np.ndarray]:
    """Count every category for (n_shuffles, n_pbe) presence / direction matrices. Returns ``{category: (n_shuffles,) float}``."""
    n_rows, n_cols = np.shape(next(iter(present.values())))
    zeros_b = np.zeros((n_rows, n_cols), dtype=bool)
    zeros_d = np.zeros((n_rows, n_cols), dtype=np.int8)
    P = {d: present.get(d, zeros_b) for d in set(present.keys()) | set(CANONICAL_DECODER_NAMES)}
    D = {d: absdir.get(d, zeros_d) for d in P.keys()}
    n = np.zeros((n_rows, n_cols), dtype=np.int16)
    for d in present.keys():
        n += present[d].astype(np.int16)
    ## END for d in present.keys()...
    is_s, is_d = (n == 1), (n == 2)
    pair_by_track = {'Long': P['long_LR'] & P['long_RL'], 'Short': P['short_LR'] & P['short_RL']}
    conv_by_track = {
        'Long': pair_by_track['Long'] & (D['long_LR'] == D['long_RL']) & (D['long_LR'] != 0),
        'Short': pair_by_track['Short'] & (D['short_LR'] == D['short_RL']) & (D['short_LR'] != 0),
    }
    is_same = is_d & (pair_by_track['Long'] | pair_by_track['Short'])
    is_conv = is_d & (conv_by_track['Long'] | conv_by_track['Short'])
    out = {
        'RE': (n >= 1).sum(axis=1), 'sRE': is_s.sum(axis=1), 'dRE': is_d.sum(axis=1), 'tRE': (n == 3).sum(axis=1), 'qRE': (n >= 4).sum(axis=1), 'mRE': (n >= 2).sum(axis=1),
        'dRE_same_track': is_same.sum(axis=1), 'dRE_cross_track': (is_d & ~is_same).sum(axis=1),
        'dRE_converging': is_conv.sum(axis=1), 'dRE_nonconverging': (is_same & ~is_conv).sum(axis=1),
    }
    out = {k: v.astype(float) for k, v in out.items()}
    if current_track in SAME_TRACK_DECODER_PAIRS:
        other = 'Short' if (current_track == 'Long') else 'Long'
        cur0, cur1 = SAME_TRACK_DECODER_PAIRS[current_track]
        oth0, oth1 = SAME_TRACK_DECODER_PAIRS[other]
        out['dRE_congruent'] = (is_d & pair_by_track[current_track]).sum(axis=1).astype(float)
        out['dRE_incongruent'] = (is_d & pair_by_track[other]).sum(axis=1).astype(float)
        out['dRE_converging_congruent'] = (is_d & conv_by_track[current_track]).sum(axis=1).astype(float)
        out['dRE_converging_incongruent'] = (is_d & conv_by_track[other]).sum(axis=1).astype(float)
        out['sRE_congruent'] = (is_s & (P[cur0] | P[cur1])).sum(axis=1).astype(float)
        out['sRE_incongruent'] = (is_s & (P[oth0] | P[oth1])).sum(axis=1).astype(float)
    else:
        for c in _CONTEXT_DEPENDENT_CATEGORIES:
            out[c] = np.full((n_rows,), np.nan)
    return out


def _subfn_coincidence_null(dirs_by_decoder: Dict[str, np.ndarray], n_pbe: int, current_track: Optional[str], n_shuffles: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Re-place each decoder's REs (with their directions) on random distinct PBEs; counts per shuffle."""
    present: Dict[str, np.ndarray] = {}
    absdir: Dict[str, np.ndarray] = {}
    for d, dirs in dirs_by_decoder.items():
        P = np.zeros((n_shuffles, n_pbe), dtype=bool)
        D = np.zeros((n_shuffles, n_pbe), dtype=np.int8)
        k = int(min(len(dirs), n_pbe))
        if k > 0:
            if k == n_pbe:
                idx = np.tile(np.arange(n_pbe), (n_shuffles, 1))
            else:
                idx = np.argpartition(rng.random((n_shuffles, n_pbe)), k - 1, axis=1)[:, :k]
            np.put_along_axis(P, idx, True, axis=1)
            np.put_along_axis(D, idx, np.broadcast_to(np.asarray(dirs[:k], dtype=np.int8), (n_shuffles, k)), axis=1)
        present[str(d)] = P
        absdir[str(d)] = D
    ## END for d, dirs in dirs_by_decoder.items()...
    if len(present) == 0:
        present = {CANONICAL_DECODER_NAMES[0]: np.zeros((n_shuffles, n_pbe), dtype=bool)}
    return _subfn_count_categories(present, absdir, current_track)


def _subfn_repair_duplicate_decoder_pairs(pairs: np.ndarray, member_decoders: np.ndarray, rng: np.random.Generator, max_tries: int = 200) -> None:
    """In place: swap members so no shuffled dRE pairs a decoder with itself (left as-is when no valid swap is found)."""
    n_pairs = int(pairs.shape[0])
    if n_pairs < 2:
        return
    bad = np.flatnonzero(member_decoders[pairs[:, 0]] == member_decoders[pairs[:, 1]])
    for i in bad:
        if member_decoders[pairs[i, 0]] != member_decoders[pairs[i, 1]]:
            continue  # already fixed by an earlier swap
        for _ in range(int(max_tries)):
            j = int(rng.integers(n_pairs))
            k = int(rng.integers(2))
            if j == i:
                continue
            m_i, m_j = pairs[i, 1], pairs[j, k]
            if (member_decoders[m_j] != member_decoders[pairs[i, 0]]) and (member_decoders[m_i] != member_decoders[pairs[j, 1 - k]]):
                pairs[i, 1], pairs[j, k] = m_j, m_i
                break
        ## END for _ in range(int(max_tries))...
    ## END for i in bad...


def _subfn_random_combination_null(member_decoders: np.ndarray, member_dirs: np.ndarray, current_track: Optional[str], n_shuffles: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Re-pair all dRE members (decoder + direction) at random, keeping the number of dREs; counts of each dRE sub-type per shuffle."""
    out = {c: np.zeros((n_shuffles,), dtype=float) for c in RANDOM_COMBINATION_CATEGORIES}
    if current_track not in SAME_TRACK_DECODER_PAIRS:
        for c in RANDOM_COMBINATION_CATEGORIES:
            if c in _CONTEXT_DEPENDENT_CATEGORIES:
                out[c] = np.full((n_shuffles,), np.nan)
    n_members = int(len(member_decoders))
    n_pairs = n_members // 2
    if n_pairs < 1:
        return out
    member_decoders = np.asarray(member_decoders, dtype=object)
    member_dirs = np.asarray(member_dirs, dtype=np.int8)
    track_of = np.asarray([(track_context_from_decoder_name(d) or '') for d in member_decoders], dtype=object)
    for s in range(int(n_shuffles)):
        pairs = rng.permutation(n_members)[:(2 * n_pairs)].reshape(n_pairs, 2)
        _subfn_repair_duplicate_decoder_pairs(pairs, member_decoders, rng)
        a, b = pairs[:, 0], pairs[:, 1]
        valid = member_decoders[a] != member_decoders[b]
        same = valid & (track_of[a] == track_of[b]) & (track_of[a] != '')
        conv = same & (member_dirs[a] == member_dirs[b]) & (member_dirs[a] != 0)
        out['dRE_same_track'][s] = same.sum()
        out['dRE_cross_track'][s] = (valid & ~same).sum()
        out['dRE_converging'][s] = conv.sum()
        out['dRE_nonconverging'][s] = (same & ~conv).sum()
        if current_track in SAME_TRACK_DECODER_PAIRS:
            is_cur = (track_of[a] == current_track)
            out['dRE_congruent'][s] = (same & is_cur).sum()
            out['dRE_incongruent'][s] = (same & ~is_cur).sum()
            out['dRE_converging_congruent'][s] = (conv & is_cur).sum()
            out['dRE_converging_incongruent'][s] = (conv & ~is_cur).sum()
    ## END for s in range(int(n_shuffles))...
    return out


def _subfn_presence_from_re(sub_re: pd.DataFrame, local_index: pd.Series, n_rows: int, n_pbe: int, shuffle_pos: Optional[Dict[Any, int]] = None) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """(n_rows, n_pbe) presence / direction matrices from RE rows already matched to ``_parent_row``. Row 0 unless ``shuffle_pos`` maps ``shuffle_idx`` to rows."""
    present: Dict[str, np.ndarray] = {}
    absdir: Dict[str, np.ndarray] = {}
    for d, d_grp in sub_re.groupby('decoder_name', sort=False):
        P = np.zeros((n_rows, n_pbe), dtype=bool)
        D = np.zeros((n_rows, n_pbe), dtype=np.int8)
        if shuffle_pos is None:
            row_idx = np.zeros((len(d_grp),), dtype=int)
            valid = np.ones((len(d_grp),), dtype=bool)
        else:
            mapped = d_grp['shuffle_idx'].map(shuffle_pos)
            valid = mapped.notna().to_numpy()
            row_idx = mapped.fillna(-1).astype(int).to_numpy()
        col_idx = local_index.loc[d_grp['_parent_row']].to_numpy(dtype=int)
        dirs = np.nan_to_num(pd.to_numeric(d_grp['abs_direction'], errors='coerce').to_numpy(dtype=float)).astype(np.int8)
        P[row_idx[valid], col_idx[valid]] = True
        D[row_idx[valid], col_idx[valid]] = dirs[valid]
        present[str(d)] = P
        absdir[str(d)] = D
    ## END for d, d_grp in sub_re.groupby('decoder_name', sort=False)...
    if len(present) == 0:
        present = {CANONICAL_DECODER_NAMES[0]: np.zeros((n_rows, n_pbe), dtype=bool)}
    return present, absdir


@dataclass
class MultiTemplateReplayResult:
    """Outputs of ``compute_multi_template_replay`` (Mou & Ji 2026-style analysis) for one run substrate (``method``).

    re_df: one row per (PBE, decoder) replay event.  events_df: one row per candidate PBE (``re_class`` none/sRE/dRE/tRE/qRE, dRE pair
    type / overlap / convergence / congruence, and the existing ``traj_phenotype``).  session_counts_df: long table of counts, percentages
    and occurrence rates per session x epoch_group x category.  session_null_df / pooled_null_df: actual vs null (mean, std, z, one-sided p)
    per null type; pooled sums over sessions within an epoch_group as in the paper's histograms.  pooled_null_distributions:
    ``{(null_type, epoch_group, category): (n_shuffles,) pooled counts}``.
    """
    method: str
    params: Dict[str, Any]
    re_df: pd.DataFrame
    events_df: pd.DataFrame
    session_counts_df: pd.DataFrame
    session_null_df: pd.DataFrame
    pooled_null_df: pd.DataFrame
    pooled_null_distributions: Dict[Tuple[str, str, str], np.ndarray] = field(default_factory=dict)
    epoch_groups: List[str] = field(default_factory=list)

    @property
    def has_chance(self) -> bool:
        return bool((self.pooled_null_df is not None) and (len(self.pooled_null_df) > 0) and (self.pooled_null_df['null_type'] == ShuffleNullType.chance.value).any())

    @property
    def rate_column(self) -> str:
        """``rate_per_min`` when durations were supplied, else ``rate_per_100_pbe``."""
        if (self.session_counts_df is not None) and ('rate_per_min' in self.session_counts_df.columns) and pd.to_numeric(self.session_counts_df['rate_per_min'], errors='coerce').notna().any():
            return 'rate_per_min'
        return 'rate_per_100_pbe'

    @property
    def rate_label(self) -> str:
        return 'Occurrence rate (/min)' if (self.rate_column == 'rate_per_min') else 'Occurrence (/100 PBEs)'

    @property
    def strength_null_type(self) -> str:
        return ShuffleNullType.chance.value if self.has_chance else ShuffleNullType.coincidence.value

    @property
    def strength_label(self) -> str:
        return 'Replay strength\n(z vs chance)' if self.has_chance else 'z vs coincidence\n(no chance null)'

    def pooled_lookup(self, null_type: str, epoch_group: str, category: str) -> Tuple[float, float]:
        """(actual, p_one_sided) for one pooled null comparison; NaNs when absent."""
        df = self.pooled_null_df
        if (df is None) or (len(df) == 0):
            return np.nan, np.nan
        sel = df[(df['null_type'] == str(null_type)) & (df['epoch_group'] == str(epoch_group)) & (df['category'] == str(category))]
        if len(sel) == 0:
            return np.nan, np.nan
        return float(sel['actual'].iloc[0]), float(sel['p_one_sided'].iloc[0])

    def session_metric_table(self, categories: Sequence[str], epoch_group: Optional[str] = None, per_combination: bool = False) -> pd.DataFrame:
        """Wide per-session table with ``rate:{category}`` and ``strength:{category}`` (z vs chance, or vs coincidence without a chance null)."""
        rate_col = self.rate_column + ('_per_combination' if per_combination else '')
        counts = self.session_counts_df
        sel = counts['category'].isin(list(categories))
        if epoch_group is not None:
            sel = sel & (counts['epoch_group'] == epoch_group)
        rates = counts.loc[sel].pivot_table(index=['session_name', 'epoch_group'], columns='category', values=rate_col, aggfunc='first', dropna=False)
        rates.columns = [f'rate:{c}' for c in rates.columns]
        nulls = self.session_null_df
        nsel = nulls['category'].isin(list(categories)) & (nulls['null_type'] == self.strength_null_type)
        if epoch_group is not None:
            nsel = nsel & (nulls['epoch_group'] == epoch_group)
        if nsel.any():
            strengths = nulls.loc[nsel].pivot_table(index=['session_name', 'epoch_group'], columns='category', values='z', aggfunc='first', dropna=False)
            strengths.columns = [f'strength:{c}' for c in strengths.columns]
            rates = rates.join(strengths, how='outer')
        return rates.reset_index()

    def session_metric_by_group(self, category: str, per_combination: bool = False) -> pd.DataFrame:
        """One row per session with ``rate:{group}`` / ``strength:{group}`` for one category (Fig. 2D-style box-vs-maze pairing)."""
        wide = self.session_metric_table([category], epoch_group=None, per_combination=per_combination)
        out = None
        for value_prefix in ('rate', 'strength'):
            col = f'{value_prefix}:{category}'
            if col not in wide.columns:
                continue
            piv = wide.pivot_table(index='session_name', columns='epoch_group', values=col, aggfunc='first', dropna=False)
            piv.columns = [f'{value_prefix}:{g}' for g in piv.columns]
            out = piv if (out is None) else out.join(piv, how='outer')
        ## END for value_prefix in ('rate', 'strength')...
        return out.reset_index() if (out is not None) else pd.DataFrame(columns=['session_name'])

    def paper_style_summary(self) -> pd.DataFrame:
        """The quantities Mou & Ji (2026) report in their Results text, one column per epoch_group (index = metric)."""
        counts = self.session_counts_df
        columns: Dict[str, Dict[str, Any]] = {}
        for grp in self.epoch_groups:
            c = counts[counts['epoch_group'] == grp]

            def _cat(cat: str, col: str) -> pd.Series:
                return pd.to_numeric(c.loc[c['category'] == cat, col], errors='coerce')

            col: Dict[str, Any] = {}
            n_pbe = float(_cat('RE', 'n_pbe').sum())
            n_re = float(_cat('RE', 'count').sum())
            col['n_sessions'] = int(c['session_name'].nunique())
            col['n_candidate_PBEs'] = n_pbe
            col['n_REs'] = n_re
            col['pct_PBEs_with_RE'] = (100.0 * n_re / n_pbe) if (n_pbe > 0) else np.nan
            col['n_mREs'] = float(_cat('mRE', 'count').sum())
            col['pct_mRE_of_RE_pooled'] = (100.0 * col['n_mREs'] / n_re) if (n_re > 0) else np.nan
            col['mREs_per_session_mean'] = float(_cat('mRE', 'count').mean())
            col['mREs_per_session_sem'] = float(_cat('mRE', 'count').sem())
            col[f'mRE_{self.rate_column}_mean'] = float(_cat('mRE', self.rate_column).mean())
            col[f'mRE_{self.rate_column}_sem'] = float(_cat('mRE', self.rate_column).sem())
            col[f'dRE_{self.rate_column}_mean'] = float(_cat('dRE', self.rate_column).mean())
            col[f'dRE_{self.rate_column}_sem'] = float(_cat('dRE', self.rate_column).sem())
            for cat in ('sRE', 'dRE', 'tRE', 'qRE'):
                col[f'pct_{cat}_of_RE_mean'] = float(_cat(cat, 'pct_of_RE').mean())
                col[f'pct_{cat}_of_RE_sem'] = float(_cat(cat, 'pct_of_RE').sem())
            ## END for cat in ('sRE', 'dRE', 'tRE', 'qRE')...
            pooled = self.pooled_null_df
            for null_type in (ShuffleNullType.chance.value, ShuffleNullType.coincidence.value):
                for cat in ('sRE', 'dRE', 'tRE'):
                    sel = pooled[(pooled['null_type'] == null_type) & (pooled['epoch_group'] == grp) & (pooled['category'] == cat)] if (len(pooled) > 0) else pooled
                    col[f'{cat}_z_vs_{null_type}'] = float(sel['z'].iloc[0]) if (len(sel) > 0) else np.nan
                    col[f'{cat}_p_vs_{null_type}'] = float(sel['p_one_sided'].iloc[0]) if (len(sel) > 0) else np.nan
                    if null_type == ShuffleNullType.chance.value:
                        col[f'{cat}_false_positive_rate_pct'] = (100.0 * float(sel['false_positive_rate'].iloc[0])) if ((len(sel) > 0) and ('false_positive_rate' in sel.columns)) else np.nan
                ## END for cat in ('sRE', 'dRE', 'tRE')...
            ## END for null_type in (...)...
            if self.has_chance:
                nulls = self.session_null_df
                dre_z = pd.to_numeric(nulls.loc[(nulls['null_type'] == ShuffleNullType.chance.value) & (nulls['epoch_group'] == grp) & (nulls['category'] == 'dRE'), 'z'], errors='coerce')
                col['n_sessions_dRE_strength_gt_1.96'] = int((dre_z > 1.96).sum())
            ev = self.events_df
            dre = ev[(ev['epoch_group'] == grp) & (ev['re_class'] == 'dRE')]
            span_pct = pd.to_numeric(dre['span_overlap_pct'], errors='coerce').dropna()
            run_pct = pd.to_numeric(dre['run_overlap_pct'], errors='coerce').dropna()
            ov_ms = 1000.0 * pd.to_numeric(dre['span_overlap_s'], errors='coerce').dropna()
            col['n_dREs'] = int(len(dre))
            col['dRE_span_overlap_pct_median'] = float(span_pct.median()) if (len(span_pct) > 0) else np.nan
            col['dRE_span_overlap_pct_q25'] = float(span_pct.quantile(0.25)) if (len(span_pct) > 0) else np.nan
            col['dRE_span_overlap_pct_q75'] = float(span_pct.quantile(0.75)) if (len(span_pct) > 0) else np.nan
            col['dRE_run_overlap_pct_median'] = float(run_pct.median()) if (len(run_pct) > 0) else np.nan
            col['dRE_pct_with_zero_run_overlap'] = float(100.0 * (run_pct <= 0.0).mean()) if (len(run_pct) > 0) else np.nan
            col['dRE_overlap_ms_mean'] = float(ov_ms.mean()) if (len(ov_ms) > 0) else np.nan
            col['dRE_overlap_ms_sem'] = float(ov_ms.sem()) if (len(ov_ms) > 1) else np.nan
            same = dre[dre['pair_type'] == 'same_track']
            col['pct_dRE_same_track'] = float(100.0 * len(same) / len(dre)) if (len(dre) > 0) else np.nan
            conv = same['is_end_converging'].dropna()
            col['pct_same_track_dRE_end_converging'] = float(100.0 * conv.astype(bool).mean()) if (len(conv) > 0) else np.nan
            columns[grp] = col
        ## END for grp in self.epoch_groups...
        out = pd.DataFrame(columns)
        out.index.name = 'metric'
        return out

    def export_csvs(self, out_dir: Union[str, Path], prefix: Optional[str] = None) -> Dict[str, Path]:
        """Write the result tables (private ``_`` columns dropped) as ``{prefix}_{table}.csv``; returns the paths."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = prefix or f'multi_template_replay_{self.method}'

        def _public(df: pd.DataFrame) -> pd.DataFrame:
            return df[[c for c in df.columns if not str(c).startswith('_')]]

        tables = {'events': _public(self.events_df), 're': _public(self.re_df), 'session_counts': self.session_counts_df, 'session_null': self.session_null_df,
                  'pooled_null': self.pooled_null_df, 'paper_summary': self.paper_style_summary().reset_index()}
        paths: Dict[str, Path] = {}
        for name, df in tables.items():
            a_path = out_dir / f'{prefix}_{name}.csv'
            df.to_csv(a_path, index=False)
            paths[name] = a_path
        ## END for name, df in tables.items()...
        return paths

    def plot_figure2_analog(self, **kwargs):
        return plot_figure2_analog(self, **kwargs)

    def plot_figure4_analog(self, epoch_group: Optional[str] = None, **kwargs):
        return plot_figure4_analog(self, epoch_group=epoch_group, **kwargs)

    def plot_figure5_analog(self, epoch_group: Optional[str] = None, **kwargs):
        return plot_figure5_analog(self, epoch_group=epoch_group, **kwargs)

    def plot_re_class_properties(self, **kwargs):
        return plot_re_class_properties(self, **kwargs)


@metadata_attributes(short_name='MouJi2026MultiTemplateReplay', tags=['multi-template', 'replay', 'sRE', 'dRE', 'shuffle', 'Mou-Ji-2026'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-12-10 13:00', related_items=['classify_parent_epochs_from_traj_runs', 'SpatialSubsequenceExtraction', 'detect_posterior_flow_trajectories'])
@function_attributes(short_name=None, tags=['multi-template', 'replay', 'sRE', 'dRE', 'shuffle'], input_requires=[], output_provides=[], uses=['replay_events_from_qualified_runs', 'assign_epoch_groups'], used_by=['compute_multi_template_replay_both_methods'], creation_date='2026-12-10 13:00', related_items=[])
def compute_multi_template_replay(runs_df: Optional[pd.DataFrame], parent_epochs_df: Optional[pd.DataFrame] = None, t_delta_df: Optional[pd.DataFrame] = None,
                                  group_durations_df: Optional[pd.DataFrame] = None, chance_runs_df: Optional[pd.DataFrame] = None, method: Optional[str] = None,
                                  quality_thresh: float = 0.0, min_bins: int = 3, min_duration_s: Optional[float] = None, min_travel_cm: Optional[float] = None,
                                  start_tol_sec: float = 0.05, n_shuffles: int = 1000, random_seed: int = 0, chance_shuffle_ids: Optional[Sequence[Any]] = None,
                                  debug_print: bool = True) -> MultiTemplateReplayResult:
    """Mou & Ji (2026)-style multi-template replay analysis of traj-like runs (see the mapping table above ``DECODER_RUN_DIRECTION``).

    ``runs_df``: normalized runs (``runs_from_spatial_subsequences_df`` / ``runs_from_flow_trajectories_df``).
    ``parent_epochs_df``: the full candidate-PBE universe (``parent_epochs_from_fat_df(FAT_df, epoch_types=('pbe',), trained_compute_epochs=('non_pbe',), masked_time_bin_fill_types=('ignore',))``); required for an unbiased coincidence null.
    ``t_delta_df``: per-session t_delta (session_name column or index) for the pre/post-delta split; without it everything is ``all``.
    ``group_durations_df``: (session_name, epoch_group, duration_s) for per-minute rates (see ``group_durations_from_t_delta_df``); else rates are per 100 PBEs.
    ``chance_runs_df``: runs from cell-ID-shuffled decodes with a ``shuffle_idx`` column; enables the chance null and replay strength.
    ``min_duration_s`` / ``min_travel_cm``: optional paper-style RE gates (paper: 0.060 s, 25 cm).

    from pyphoplacecellanalysis.Analysis.Decoder.pbe_traj_phenotypes import compute_multi_template_replay, runs_from_spatial_subsequences_df, parent_epochs_from_fat_df
    result = compute_multi_template_replay(runs_from_spatial_subsequences_df(spatial_df), parent_epochs_df=parent_epochs_from_fat_df(FAT_df, epoch_types=('pbe',), trained_compute_epochs=('non_pbe',)), t_delta_df=t_delta_df)
    result.paper_style_summary(); result.plot_figure2_analog(); result.plot_figure4_analog('pre_delta')
    """
    params = dict(quality_thresh=float(quality_thresh), min_bins=int(min_bins), min_duration_s=min_duration_s, min_travel_cm=min_travel_cm, start_tol_sec=float(start_tol_sec),
                  n_shuffles=int(n_shuffles), random_seed=int(random_seed), has_parent_epochs_df=bool((parent_epochs_df is not None) and (len(parent_epochs_df) > 0)),
                  has_t_delta_df=bool((t_delta_df is not None) and (len(t_delta_df) > 0)), has_group_durations_df=bool((group_durations_df is not None) and (len(group_durations_df) > 0)),
                  has_chance_runs_df=bool((chance_runs_df is not None) and (len(chance_runs_df) > 0)))
    qualified = _subfn_qualify_runs_for_re(runs_df, quality_thresh=quality_thresh, min_bins=min_bins, min_duration_s=min_duration_s, min_travel_cm=min_travel_cm, debug_print=debug_print)
    method_str = str(method) if (method is not None) else (str(qualified['method'].dropna().iloc[0]) if ((len(qualified) > 0) and ('method' in qualified.columns) and qualified['method'].notna().any()) else '')
    unknown_decoders = sorted(set(qualified['decoder_name'].astype(str)) - set(CANONICAL_DECODER_NAMES)) if (len(qualified) > 0) else []
    if (len(unknown_decoders) > 0) and debug_print:
        print(f'WARN: decoders outside {CANONICAL_DECODER_NAMES} count toward sRE/dRE/tRE but never toward same-track / converging / congruent: {unknown_decoders}')
    re_df = replay_events_from_qualified_runs(qualified)

    parents = _subfn_parent_universe(parent_epochs_df, re_df, t_delta_df, debug_print, start_tol_sec=start_tol_sec)
    re_rows = _subfn_match_to_parent_rows(re_df, parents, start_tol_sec)
    n_unmatched = int(np.sum(re_rows < 0))
    if n_unmatched > 0:
        if debug_print:
            print(f'WARN: {n_unmatched}/{len(re_df)} REs had no parent PBE within {start_tol_sec} s; their parents were added to the universe.')
        keep_cols = [c for c in ('session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop', 't_delta', 'pre_post_delta_category') if c in parents.columns]
        extra = re_df.loc[re_rows < 0, ['session_name', 'epoch_idx', 'parent_epoch_start', 'parent_epoch_stop']]
        parents = _subfn_parent_universe(pd.concat([parents[keep_cols], extra], ignore_index=True), None, t_delta_df, False)
        re_rows = _subfn_match_to_parent_rows(re_df, parents, start_tol_sec)
    re_df['_parent_row'] = re_rows
    qualified = qualified.copy()
    qualified['_parent_row'] = _subfn_match_to_parent_rows(qualified, parents, start_tol_sec) if (len(qualified) > 0) else np.zeros((0,), dtype=int)

    events_df = _subfn_build_events_df(re_df, qualified, parents, method_str)
    durations = _subfn_duration_lookup(group_durations_df)
    present_groups = list(pd.unique(parents['epoch_group'])) if (len(parents) > 0) else []
    epoch_groups = [g for g in EPOCH_GROUP_ORDER if g in present_groups] + [g for g in present_groups if g not in EPOCH_GROUP_ORDER]

    count_rows: List[Dict[str, Any]] = []
    null_rows: List[Dict[str, Any]] = []
    pooled_actual: Dict[Tuple[str, str, str], float] = {}
    pooled_null: Dict[Tuple[str, str, str], np.ndarray] = {}
    pooled_n_sessions: Dict[Tuple[str, str, str], int] = {}
    pooled_n_pbe: Dict[Tuple[str, str, str], float] = {}
    actual_by_sg: Dict[Tuple[str, str], Dict[str, float]] = {}

    def _subfn_accumulate(null_type: str, sess_grp: Tuple[str, str], counts: Dict[str, np.ndarray], categories: Sequence[str], n_pbe: int):
        sess, grp = sess_grp
        for cat in categories:
            arr = np.asarray(counts.get(cat, np.full((1,), np.nan)), dtype=float)
            actual = actual_by_sg[sess_grp].get(cat, np.nan)
            null_mean, null_std, z, p = _subfn_z_against_null(actual, arr)
            null_rows.append({'session_name': sess, 'epoch_group': grp, 'null_type': null_type, 'category': cat, 'actual': actual, 'null_mean': null_mean, 'null_std': null_std,
                              'z': z, 'p_one_sided': p, 'n_shuffles': int(np.sum(np.isfinite(arr))), 'n_pbe': int(n_pbe),
                              'false_positive_rate': (null_mean / n_pbe) if ((null_type == ShuffleNullType.chance.value) and (n_pbe > 0) and np.isfinite(null_mean)) else np.nan})
            if (not np.all(np.isfinite(arr))) or (not np.isfinite(actual)):
                continue
            key = (null_type, grp, cat)
            pooled_null[key] = (pooled_null[key] + arr) if (key in pooled_null) else arr.copy()
            pooled_actual[key] = pooled_actual.get(key, 0.0) + float(actual)
            pooled_n_sessions[key] = pooled_n_sessions.get(key, 0) + 1
            pooled_n_pbe[key] = pooled_n_pbe.get(key, 0.0) + float(n_pbe)
        ## END for cat in categories...

    sg_items = list(parents.groupby(['session_name', 'epoch_group'], sort=True)) if (len(parents) > 0) else []
    child_seeds = np.random.SeedSequence(int(random_seed)).spawn(max(1, len(sg_items)))
    for ((sess, grp), p_grp), child_seed in zip(sg_items, child_seeds):
        rng = np.random.default_rng(child_seed)
        n_pbe = int(len(p_grp))
        current_track = CURRENT_TRACK_CONTEXT_BY_EPOCH_GROUP.get(str(grp), None)
        local_index = pd.Series(np.arange(n_pbe), index=p_grp.index)
        sub_re = re_df[re_df['_parent_row'].isin(p_grp.index)].drop_duplicates(['_parent_row', 'decoder_name'], keep='first')
        present, absdir = _subfn_presence_from_re(sub_re, local_index, n_rows=1, n_pbe=n_pbe)
        actual = {k: float(v[0]) for k, v in _subfn_count_categories(present, absdir, current_track).items()}
        actual_by_sg[(sess, grp)] = actual

        ## Coincidence null: each decoder's REs (with directions) re-placed among this session-group's PBEs
        dirs_by_decoder = {str(d): np.nan_to_num(pd.to_numeric(g['abs_direction'], errors='coerce').to_numpy(dtype=float)).astype(np.int8) for d, g in sub_re.groupby('decoder_name', sort=False)}
        coinc = _subfn_coincidence_null(dirs_by_decoder, n_pbe, current_track, int(n_shuffles), rng)
        _subfn_accumulate(ShuffleNullType.coincidence.value, (sess, grp), coinc, MULTI_TEMPLATE_CATEGORIES, n_pbe)

        ## Random-combination null: dRE members re-paired
        n_vec = np.zeros((n_pbe,), dtype=int)
        for d in present.keys():
            n_vec += present[d][0].astype(int)
        mem_dec: List[str] = []
        mem_dir: List[int] = []
        for i in np.flatnonzero(n_vec == 2):
            for d in present.keys():
                if present[d][0, i]:
                    mem_dec.append(str(d))
                    mem_dir.append(int(absdir[d][0, i]) if (d in absdir) else 0)
        ## END for i in np.flatnonzero(n_vec == 2)...
        rand_comb = _subfn_random_combination_null(np.asarray(mem_dec, dtype=object), np.asarray(mem_dir, dtype=np.int8), current_track, int(n_shuffles), rng)
        _subfn_accumulate(ShuffleNullType.random_combination.value, (sess, grp), rand_comb, RANDOM_COMBINATION_CATEGORIES, n_pbe)

        duration_s = durations.get((str(sess), str(grp)), np.nan)
        duration_min = (duration_s / 60.0) if (np.isfinite(duration_s) and (duration_s > 0)) else np.nan
        n_re = actual.get('RE', np.nan)
        for cat in MULTI_TEMPLATE_CATEGORIES:
            cnt = actual.get(cat, np.nan)
            n_comb = int(N_COMBINATIONS_BY_CATEGORY.get(cat, 1))
            rate_min = (cnt / duration_min) if (np.isfinite(duration_min) and np.isfinite(cnt)) else np.nan
            rate_pbe = (100.0 * cnt / n_pbe) if ((n_pbe > 0) and np.isfinite(cnt)) else np.nan
            count_rows.append({'session_name': sess, 'epoch_group': grp, 'category': cat, 'count': cnt, 'n_pbe': n_pbe, 'n_RE': n_re,
                               'pct_of_RE': (100.0 * cnt / n_re) if (np.isfinite(cnt) and np.isfinite(n_re) and (n_re > 0)) else np.nan,
                               'rate_per_100_pbe': rate_pbe, 'duration_min': duration_min, 'rate_per_min': rate_min, 'n_combinations': n_comb,
                               'rate_per_min_per_combination': (rate_min / n_comb) if np.isfinite(rate_min) else np.nan,
                               'rate_per_100_pbe_per_combination': (rate_pbe / n_comb) if np.isfinite(rate_pbe) else np.nan})
        ## END for cat in MULTI_TEMPLATE_CATEGORIES...
    ## END for ((sess, grp), p_grp), child_seed in zip(sg_items, child_seeds)...

    ## Chance null (global cell-ID shuffle, re-decoded upstream): counts per shuffle_idx from the same RE pipeline
    if (chance_runs_df is not None) and (len(chance_runs_df) > 0):
        if 'shuffle_idx' not in chance_runs_df.columns:
            if debug_print:
                print('WARN: chance_runs_df has no shuffle_idx column; chance null skipped.')
        else:
            shuffle_ids = list(chance_shuffle_ids) if (chance_shuffle_ids is not None) else sorted(pd.unique(chance_runs_df['shuffle_idx'].dropna()))
            shuffle_pos = {sid: i for i, sid in enumerate(shuffle_ids)}
            chance_sessions = set(_coerce_session_name(chance_runs_df['session_name'].fillna('')).tolist()) if ('session_name' in chance_runs_df.columns) else set()
            q_chance = _subfn_qualify_runs_for_re(chance_runs_df, quality_thresh=quality_thresh, min_bins=min_bins, min_duration_s=min_duration_s, min_travel_cm=min_travel_cm, debug_print=False)
            re_chance = replay_events_from_qualified_runs(q_chance, extra_key_cols=['shuffle_idx'])
            chance_rows = _subfn_match_to_parent_rows(re_chance, parents, start_tol_sec)
            re_chance = re_chance.loc[chance_rows >= 0].copy()
            re_chance['_parent_row'] = chance_rows[chance_rows >= 0]
            for (sess, grp), p_grp in sg_items:
                if sess not in chance_sessions:
                    continue
                n_pbe = int(len(p_grp))
                local_index = pd.Series(np.arange(n_pbe), index=p_grp.index)
                sub = re_chance[re_chance['_parent_row'].isin(p_grp.index)].drop_duplicates(['shuffle_idx', '_parent_row', 'decoder_name'], keep='first')
                present, absdir = _subfn_presence_from_re(sub, local_index, n_rows=len(shuffle_ids), n_pbe=n_pbe, shuffle_pos=shuffle_pos)
                chance_counts = _subfn_count_categories(present, absdir, CURRENT_TRACK_CONTEXT_BY_EPOCH_GROUP.get(str(grp), None))
                _subfn_accumulate(ShuffleNullType.chance.value, (sess, grp), chance_counts, MULTI_TEMPLATE_CATEGORIES, n_pbe)
            ## END for (sess, grp), p_grp in sg_items...
            if debug_print:
                print(f'chance null: {len(shuffle_ids)} shuffles over {len(chance_sessions)} sessions.')

    pooled_rows: List[Dict[str, Any]] = []
    for key, arr in pooled_null.items():
        null_type, grp, cat = key
        actual = pooled_actual.get(key, np.nan)
        null_mean, null_std, z, p = _subfn_z_against_null(actual, arr)
        n_pbe_total = pooled_n_pbe.get(key, np.nan)
        pooled_rows.append({'epoch_group': grp, 'null_type': null_type, 'category': cat, 'actual': actual, 'null_mean': null_mean, 'null_std': null_std, 'z': z, 'p_one_sided': p,
                            'n_sessions': pooled_n_sessions.get(key, 0), 'n_shuffles': int(len(arr)), 'n_pbe': n_pbe_total,
                            'false_positive_rate': (null_mean / n_pbe_total) if ((null_type == ShuffleNullType.chance.value) and np.isfinite(null_mean) and (n_pbe_total > 0)) else np.nan})
    ## END for key, arr in pooled_null.items()...

    session_counts_df = pd.DataFrame(count_rows)
    session_null_df = pd.DataFrame(null_rows)
    pooled_null_df = pd.DataFrame(pooled_rows, columns=['epoch_group', 'null_type', 'category', 'actual', 'null_mean', 'null_std', 'z', 'p_one_sided', 'n_sessions', 'n_shuffles', 'n_pbe', 'false_positive_rate'])
    if debug_print:
        n_by_class = events_df['re_class'].value_counts().to_dict() if (len(events_df) > 0) else {}
        print(f'compute_multi_template_replay[{method_str}]: {len(events_df)} PBEs in {len(sg_items)} session-groups ({epoch_groups}); RE classes: {n_by_class}')
    return MultiTemplateReplayResult(method=method_str, params=params, re_df=re_df, events_df=events_df, session_counts_df=session_counts_df, session_null_df=session_null_df,
                                     pooled_null_df=pooled_null_df, pooled_null_distributions=pooled_null, epoch_groups=epoch_groups)


@function_attributes(short_name=None, tags=['multi-template', 'replay', 'both'], input_requires=[], output_provides=[], uses=['compute_multi_template_replay', 'runs_from_spatial_subsequences_df', 'runs_from_flow_trajectories_df'], used_by=[], creation_date='2026-12-10 13:00', related_items=['classify_both_methods'])
def compute_multi_template_replay_both_methods(spatial_df: Optional[pd.DataFrame], flow_df: Optional[pd.DataFrame], parent_epochs_df: Optional[pd.DataFrame] = None,
                                               t_delta_df: Optional[pd.DataFrame] = None, group_durations_df: Optional[pd.DataFrame] = None,
                                               chance_runs_by_method: Optional[Dict[str, pd.DataFrame]] = None, spatial_quality_thresh: float = 0.0,
                                               flow_quality_thresh: float = 0.0, drop_redundant_spatial_runs: bool = True, **kwargs) -> Dict[str, MultiTemplateReplayResult]:
    """``compute_multi_template_replay`` on both substrates. ``chance_runs_by_method`` maps ``spatial_pli`` / ``flow`` to *normalized* shuffled runs. Returns ``{method: result}``.

    ``drop_redundant_spatial_runs`` (default True): with an ``algorithm='v2'`` spatial table, ignore runs flagged ``redundant_with`` (a duplicated LR/RL path then counts once, not as a dRE). Pass False to keep the pre-V2 all-decoder count.
    """
    chance_runs_by_method = chance_runs_by_method or {}
    out: Dict[str, MultiTemplateReplayResult] = {}
    spatial_adapter = (lambda a_df, method: runs_from_spatial_subsequences_df(a_df, method=method, drop_redundant=bool(drop_redundant_spatial_runs)))
    for method_name, raw_df, adapter, q_thresh in ((TrajLikeMethod.spatial_pli.value, spatial_df, spatial_adapter, spatial_quality_thresh),
                                                   (TrajLikeMethod.flow.value, flow_df, runs_from_flow_trajectories_df, flow_quality_thresh)):
        if (raw_df is None) or (len(raw_df) == 0):
            continue
        out[method_name] = compute_multi_template_replay(adapter(raw_df, method=method_name), parent_epochs_df=parent_epochs_df, t_delta_df=t_delta_df, group_durations_df=group_durations_df,
                                                         chance_runs_df=chance_runs_by_method.get(method_name, None), method=method_name, quality_thresh=float(q_thresh), **kwargs)
    ## END for method_name, raw_df, adapter, q_thresh in (...)...
    return out


# ==================================================================================================================== #
# Figures (Mou & Ji 2026 Figure 2 / 4 / 5 / S2 analogues)                                                               #
# ==================================================================================================================== #

def _subfn_stars(p: float) -> str:
    if (p is None) or (not np.isfinite(p)):
        return ''
    return '***' if (p < 0.001) else ('**' if (p < 0.01) else ('*' if (p < 0.05) else 'n.s.'))


def _subfn_paired_wilcoxon(a: Any, b: Any) -> float:
    a = np.asarray(a if (a is not None) else [], dtype=float)
    b = np.asarray(b if (b is not None) else [], dtype=float)
    if (len(a) == 0) or (len(a) != len(b)):
        return np.nan
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 3:
        return np.nan
    if np.allclose(a[m], b[m]):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(a[m], b[m]).pvalue)
    except Exception:
        return np.nan


def _subfn_style_axis(ax, fontsize: float = 7.0) -> None:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(labelsize=fontsize, length=2.0)


def _subfn_panel_letter(ax, letter: str) -> None:
    ax.text(-0.35, 1.18, letter, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom', ha='left')


def _subfn_plot_null_hist(ax, null_values: Any, actual: float, p: float = np.nan, title: Optional[str] = None, xlabel: Optional[str] = None, ylabel: Optional[str] = 'Fraction', na_text: str = 'n/a') -> None:
    """Black histogram (fraction) of a shuffle distribution with the actual count as a red line and z-test stars, as in the paper."""
    _subfn_style_axis(ax)
    vals = np.asarray(null_values if (null_values is not None) else [], dtype=float).reshape(-1)
    vals = vals[np.isfinite(vals)]
    if title:
        ax.set_title(title, fontsize=7)
    if (len(vals) == 0) or (actual is None) or (not np.isfinite(actual)):
        ax.text(0.5, 0.5, na_text, ha='center', va='center', transform=ax.transAxes, fontsize=7, color='0.45')
        ax.set_xticks([])
        ax.set_yticks([])
        return
    v_min, v_max = float(vals.min()), float(vals.max())
    step = max(1.0, float(np.ceil((v_max - v_min + 1.0) / 25.0)))
    edges = np.arange(np.floor(v_min) - 0.5, np.ceil(v_max) + step + 0.5, step)
    ax.hist(vals, bins=edges, weights=np.full((len(vals),), 1.0 / len(vals)), color='k', edgecolor='k', linewidth=0.2)
    ax.axvline(float(actual), color='r', lw=1.5)
    lo, hi = min(v_min, float(actual)), max(v_max, float(actual))
    pad = max(1.0, 0.08 * (hi - lo))
    ax.set_xlim(lo - pad, hi + pad)
    star = _subfn_stars(p)
    if star:
        ax.annotate(star, xy=(float(actual), 0.86), xycoords=('data', 'axes fraction'), ha='center', va='bottom', fontsize=8, color='k')
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=7)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7)


def _subfn_plot_paired_sessions(ax, values_a: Any, values_b: Any, labels: Tuple[str, str], ylabel: Optional[str], hline: Optional[float] = None) -> None:
    """Thin grey line per session, thick black mean line, Wilcoxon signed-rank stars (paper: linear mixed-effects)."""
    _subfn_style_axis(ax)
    a = np.asarray(values_a if (values_a is not None) else [], dtype=float).reshape(-1)
    b = np.asarray(values_b if (values_b is not None) else [], dtype=float).reshape(-1)
    if len(a) != len(b):
        a, b = np.zeros((0,)), np.zeros((0,))
    m = np.isfinite(a) & np.isfinite(b)
    for va, vb in zip(a[m], b[m]):
        ax.plot([0, 1], [va, vb], color='0.65', lw=0.7, marker='o', ms=3.0, mfc='white', mec='0.35', mew=0.6, zorder=1)
    if int(m.sum()) > 0:
        ax.plot([0, 1], [float(np.mean(a[m])), float(np.mean(b[m]))], color='k', lw=2.0, marker='o', ms=4.5, mfc='k', zorder=3)
    else:
        ax.text(0.5, 0.5, 'n/a', ha='center', va='center', transform=ax.transAxes, fontsize=7, color='0.45')
    star = _subfn_stars(_subfn_paired_wilcoxon(a, b))
    if star:
        ax.text(0.5, 0.98, star, transform=ax.transAxes, ha='center', va='top', fontsize=8)
    if hline is not None:
        ax.axhline(float(hline), color='r', ls='--', lw=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(list(labels), rotation=40, ha='right', fontsize=7)
    ax.set_xlim(-0.4, 1.4)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7)


def _subfn_plot_session_dots(ax, values_by_label: Dict[str, Any], ylabel: Optional[str]) -> None:
    """Open circle per session with a mean bar, per category (paper Fig. 2A)."""
    _subfn_style_axis(ax)
    labels = list(values_by_label.keys())
    for i, lab in enumerate(labels):
        v = np.asarray(values_by_label[lab], dtype=float).reshape(-1)
        v = v[np.isfinite(v)]
        if len(v) == 0:
            continue
        jitter = np.linspace(-0.16, 0.16, len(v)) if (len(v) > 1) else np.zeros((1,))
        ax.scatter(i + jitter, v, s=11, facecolors='none', edgecolors='k', linewidths=0.6, zorder=2)
        ax.hlines(float(np.mean(v)), i - 0.28, i + 0.28, color='k', lw=1.6, zorder=3)
    ## END for i, lab in enumerate(labels)...
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=7)


@function_attributes(short_name=None, tags=['multi-template', 'replay', 'figure', 'Mou-Ji-2026'], input_requires=[], output_provides=[], uses=[], used_by=['MultiTemplateReplayResult.plot_figure2_analog'], creation_date='2026-12-10 13:00', related_items=[])
def plot_figure2_analog(result: MultiTemplateReplayResult, figsize: Optional[Tuple[float, float]] = None, show_qRE: Optional[bool] = None):
    """Figure 2 analogue, one row per epoch_group: (A) % sRE/dRE/tRE among REs per session, (B) counts vs chance, (C) counts vs coincidence,
    (D) dRE occurrence rate and replay strength paired across groups, (E) dRE overlap %, (F) dRE overlap duration."""
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

    groups = list(result.epoch_groups) if (len(result.epoch_groups) > 0) else ['all']
    n_g = len(groups)
    fig = plt.figure(figsize=figsize or (19.0, 2.7 * n_g + 1.3))
    gs = GridSpec(n_g, 10, figure=fig, width_ratios=[1.3, 1, 1, 1, 1, 1, 1, 1.1, 0.7, 0.9], wspace=0.75, hspace=0.85, left=0.05, right=0.985, top=0.84 if (n_g > 1) else 0.78, bottom=0.14)
    counts = result.session_counts_df
    ev = result.events_df
    classes = ['sRE', 'dRE', 'tRE']
    if show_qRE is None:
        show_qRE = bool(pd.to_numeric(counts.loc[counts['category'] == 'qRE', 'count'], errors='coerce').fillna(0).sum() > 0) if (len(counts) > 0) else False
    for gi, grp in enumerate(groups):
        c = counts[counts['epoch_group'] == grp] if (len(counts) > 0) else counts
        is_last = (gi == (n_g - 1))
        ax = fig.add_subplot(gs[gi, 0])
        dot_classes = classes + (['qRE'] if show_qRE else [])
        _subfn_plot_session_dots(ax, {cat: pd.to_numeric(c.loc[c['category'] == cat, 'pct_of_RE'], errors='coerce').to_numpy() for cat in dot_classes}, ylabel=f'{grp}\nPercent of REs (%)')
        if gi == 0:
            _subfn_panel_letter(ax, 'A')
        for block_i, (null_type, block_letter, na_text) in enumerate(((ShuffleNullType.chance.value, 'B', 'no chance null\n(chance_runs_df)'), (ShuffleNullType.coincidence.value, 'C', 'n/a'))):
            for k, cat in enumerate(classes):
                ax = fig.add_subplot(gs[gi, 1 + 3 * block_i + k])
                actual, p = result.pooled_lookup(null_type, grp, cat)
                _subfn_plot_null_hist(ax, result.pooled_null_distributions.get((null_type, grp, cat)), actual, p, title=(f'{cat} vs {null_type}' if (gi == 0) else cat),
                                      xlabel=('Number of replay' if is_last else None), ylabel=('Fraction' if (k == 0) else None), na_text=na_text)
                if (gi == 0) and (k == 0):
                    _subfn_panel_letter(ax, block_letter)
            ## END for k, cat in enumerate(classes)...
        ## END for block_i, (...) in enumerate(...)...
        dre = ev[(ev['epoch_group'] == grp) & (ev['re_class'] == 'dRE')] if (len(ev) > 0) else ev
        ax = fig.add_subplot(gs[gi, 7])
        _subfn_style_axis(ax)
        span_pct = pd.to_numeric(dre['span_overlap_pct'], errors='coerce').dropna().to_numpy() if (len(dre) > 0) else np.zeros((0,))
        run_pct = pd.to_numeric(dre['run_overlap_pct'], errors='coerce').dropna().to_numpy() if (len(dre) > 0) else np.zeros((0,))
        bins = np.linspace(0.0, 100.0, 21)
        if len(span_pct) > 0:
            ax.hist(span_pct, bins=bins, weights=np.full((len(span_pct),), 1.0 / len(span_pct)), color='k', label='RE spans (paper)')
        if len(run_pct) > 0:
            ax.hist(run_pct, bins=bins, weights=np.full((len(run_pct),), 1.0 / len(run_pct)), histtype='step', color='tab:red', lw=1.0, label='run intervals')
        if (len(span_pct) > 0) or (len(run_pct) > 0):
            ax.legend(fontsize=5.5, frameon=False, loc='upper left')
        ax.set_title(f'dRE overlap (n={len(dre)})', fontsize=7)
        ax.set_ylabel('Fraction', fontsize=7)
        if is_last:
            ax.set_xlabel('Overlap (%)', fontsize=7)
        if gi == 0:
            _subfn_panel_letter(ax, 'E')
        ax = fig.add_subplot(gs[gi, 8])
        ov_ms = 1000.0 * pd.to_numeric(dre['span_overlap_s'], errors='coerce').dropna().to_numpy() if (len(dre) > 0) else np.zeros((0,))
        _subfn_plot_session_dots(ax, {grp: ov_ms}, ylabel='Overlap duration (ms)')
        ax.set_xticklabels([''])
        if gi == 0:
            _subfn_panel_letter(ax, 'F')
    ## END for gi, grp in enumerate(groups)...

    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[:, 9], hspace=0.9)
    ax_rate, ax_strength = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    by_group = result.session_metric_by_group('dRE')
    if len(groups) >= 2:
        g0, g1 = groups[0], groups[1]
        _subfn_plot_paired_sessions(ax_rate, by_group.get(f'rate:{g0}'), by_group.get(f'rate:{g1}'), (g0, g1), f'dRE {result.rate_label}')
        _subfn_plot_paired_sessions(ax_strength, by_group.get(f'strength:{g0}'), by_group.get(f'strength:{g1}'), (g0, g1), f'dRE {result.strength_label}', hline=(1.96 if result.has_chance else None))
    else:
        g0 = groups[0]
        _subfn_plot_session_dots(ax_rate, {g0: by_group.get(f'rate:{g0}', pd.Series(dtype=float))}, ylabel=f'dRE {result.rate_label}')
        _subfn_plot_session_dots(ax_strength, {g0: by_group.get(f'strength:{g0}', pd.Series(dtype=float))}, ylabel=f'dRE {result.strength_label}')
    _subfn_panel_letter(ax_rate, 'D')
    fig.suptitle(f'Figure 2 analogue (Mou & Ji 2026): simultaneous multi-decoder replay - {result.method}', fontsize=10)
    return fig


@function_attributes(short_name=None, tags=['multi-template', 'replay', 'figure', 'Mou-Ji-2026'], input_requires=[], output_provides=[], uses=[], used_by=['plot_figure4_analog', 'plot_figure5_analog'], creation_date='2026-12-10 13:00', related_items=[])
def plot_category_pair_figure(result: MultiTemplateReplayResult, pair_specs: Sequence[Tuple[str, str, str, str]], epoch_group: Optional[str] = None, per_combination: bool = False,
                              title: Optional[str] = None, figsize: Optional[Tuple[float, float]] = None, panel_letters: Optional[Sequence[str]] = None):
    """For each ``(category_a, category_b, label_a, label_b)``: occurrence rate + replay strength paired by session, then the actual counts
    against the coincidence and random-combination distributions (paper Fig. 4B-D / 4H-J / 5C-H layout)."""
    import matplotlib.pyplot as plt

    grp = epoch_group or (result.epoch_groups[0] if (len(result.epoch_groups) > 0) else 'all')
    n_spec = int(len(pair_specs))
    fig, axs = plt.subplots(2, 3 * n_spec, figsize=figsize or (3.6 * 3 * n_spec * 0.62, 5.4), squeeze=False)
    categories = [c for spec in pair_specs for c in spec[:2]]
    wide = result.session_metric_table(categories, epoch_group=grp, per_combination=per_combination)
    rate_label = result.rate_label + ('\nper combination' if per_combination else '')
    for si, (cat_a, cat_b, lab_a, lab_b) in enumerate(pair_specs):
        c0 = 3 * si
        _subfn_plot_paired_sessions(axs[0, c0], wide.get(f'rate:{cat_a}'), wide.get(f'rate:{cat_b}'), (lab_a, lab_b), rate_label)
        _subfn_plot_paired_sessions(axs[1, c0], wide.get(f'strength:{cat_a}'), wide.get(f'strength:{cat_b}'), (lab_a, lab_b), result.strength_label, hline=(1.96 if result.has_chance else None))
        for row, (cat, lab) in enumerate(((cat_a, lab_a), (cat_b, lab_b))):
            for col_off, null_type in ((1, ShuffleNullType.coincidence.value), (2, ShuffleNullType.random_combination.value)):
                actual, p = result.pooled_lookup(null_type, grp, cat)
                _subfn_plot_null_hist(axs[row, c0 + col_off], result.pooled_null_distributions.get((null_type, grp, cat)), actual, p,
                                      title=f"{lab}\nvs {null_type.replace('_', '-')}", xlabel=('Number of dREs' if (row == 1) else None), ylabel=('Fraction' if (col_off == 1) else None))
            ## END for col_off, null_type in (...)...
        ## END for row, (cat, lab) in enumerate(...)...
        if panel_letters is not None:
            for k, letter in enumerate(panel_letters[3 * si:3 * si + 3]):
                _subfn_panel_letter(axs[0, c0 + k], letter)
    ## END for si, (cat_a, cat_b, lab_a, lab_b) in enumerate(pair_specs)...
    fig.suptitle(title or f'{result.method} - {grp}', fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    return fig


def plot_figure4_analog(result: MultiTemplateReplayResult, epoch_group: Optional[str] = None, **kwargs):
    """Figure 4 analogue: same-track (ipsilateral) vs cross-track (contralateral) dREs, then end-converging vs non-converging same-track dREs.
    Rates are per combination (2 vs 4 decoder pairs; 2 vs 2 direction combinations), as the paper averages over combinations."""
    grp = epoch_group or (result.epoch_groups[0] if (len(result.epoch_groups) > 0) else 'all')
    specs = [('dRE_same_track', 'dRE_cross_track', 'Same track', 'Cross track'), ('dRE_converging', 'dRE_nonconverging', 'End-converging', 'Non-converging')]
    return plot_category_pair_figure(result, specs, epoch_group=grp, per_combination=True, panel_letters=('B', 'C', 'D', 'H', 'I', 'J'),
                                     title=f'Figure 4 analogue (Mou & Ji 2026): dRE content - {result.method}, {grp}', **kwargs)


def plot_figure5_analog(result: MultiTemplateReplayResult, epoch_group: Optional[str] = None, **kwargs):
    """Figure 5 analogue: context-congruent vs incongruent same-track dREs (paper: correct vs wrong), then the end-converging subset.
    Needs a pre_delta / post_delta epoch_group (pass ``t_delta_df``); returns None for ``all``."""
    candidates = [g for g in result.epoch_groups if CURRENT_TRACK_CONTEXT_BY_EPOCH_GROUP.get(g, None) is not None]
    grp = epoch_group or (candidates[0] if (len(candidates) > 0) else None)
    if (grp is None) or (CURRENT_TRACK_CONTEXT_BY_EPOCH_GROUP.get(grp, None) is None):
        print('plot_figure5_analog: needs a pre_delta / post_delta epoch_group (pass t_delta_df to compute_multi_template_replay).')
        return None
    current = CURRENT_TRACK_CONTEXT_BY_EPOCH_GROUP[grp]
    other = 'Short' if (current == 'Long') else 'Long'
    specs = [('dRE_congruent', 'dRE_incongruent', f'Congruent ({current})', f'Incongruent ({other})'),
             ('dRE_converging_congruent', 'dRE_converging_incongruent', f'Congruent conv. ({current})', f'Incongruent conv. ({other})')]
    return plot_category_pair_figure(result, specs, epoch_group=grp, per_combination=False, panel_letters=('C', 'D', 'E', 'F', 'G', 'H'),
                                     title=f'Figure 5 analogue (Mou & Ji 2026): context-congruent vs incongruent dREs - {result.method}, {grp}', **kwargs)


def plot_re_class_properties(result: MultiTemplateReplayResult, columns: Sequence[str] = ('pbe_duration_s', 'best_quality', 'coverage_frac'), figsize: Optional[Tuple[float, float]] = None):
    """Figure S2 analogue: per-PBE properties by RE class (sRE / dRE / tRE), one row per epoch_group, with Kruskal-Wallis p."""
    import matplotlib.pyplot as plt

    groups = list(result.epoch_groups) if (len(result.epoch_groups) > 0) else ['all']
    classes = ['sRE', 'dRE', 'tRE']
    ev = result.events_df
    fig, axs = plt.subplots(len(groups), len(columns), figsize=figsize or (3.0 * len(columns), 2.6 * len(groups)), squeeze=False)
    for gi, grp in enumerate(groups):
        for ci, col in enumerate(columns):
            ax = axs[gi, ci]
            _subfn_style_axis(ax)
            data = [pd.to_numeric(ev.loc[(ev['epoch_group'] == grp) & (ev['re_class'] == cls), col], errors='coerce').dropna().to_numpy() if (col in ev.columns) else np.zeros((0,)) for cls in classes]
            nonempty = [i for i, d in enumerate(data) if len(d) > 0]
            if len(nonempty) > 0:
                ax.boxplot([data[i] for i in nonempty], positions=nonempty, widths=0.55, showfliers=False, medianprops=dict(color='k'))
            ax.set_xticks(range(len(classes)))
            ax.set_xticklabels([f'{cls}\n(n={len(d)})' for cls, d in zip(classes, data)], fontsize=6.5)
            p = np.nan
            if len(nonempty) >= 2:
                try:
                    from scipy.stats import kruskal
                    p = float(kruskal(*[data[i] for i in nonempty]).pvalue)
                except Exception:
                    p = np.nan
            ax.set_title(f'{col}' + (f'  (KW p={p:.2g})' if np.isfinite(p) else ''), fontsize=7)
            if ci == 0:
                ax.set_ylabel(grp, fontsize=7)
        ## END for ci, col in enumerate(columns)...
    ## END for gi, grp in enumerate(groups)...
    fig.suptitle(f'Figure S2 analogue: PBE properties by RE class - {result.method}', fontsize=10)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    return fig


# ==================================================================================================================== #
# Context-switch grammar over the 4-context marginal (solo / multiplex / edge-dwell)                                    #
# ==================================================================================================================== #

class ContextSwitchPhenotype(str, Enum):
    """Run-length grammar phenotype of a two-way share signal (track level or within-track direction level)."""
    solo = 'solo'
    multiplex_switch = 'multiplex_switch'
    multiplex_crossfade = 'multiplex_crossfade'
    multi_switch = 'multi_switch'
    flicker = 'flicker'
    edge_dwell = 'edge_dwell'
    non_replay = 'non_replay'


@metadata_attributes(short_name='ContextSwitchGrammar', tags=['context', 'marginal', 'grammar', 'multiplex', 'concurrent', 'PBE'], input_requires=[], output_provides=[], uses=['qualify_traj_runs', 'runs_from_spatial_subsequences_df', 'runs_from_flow_trajectories_df'], used_by=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-12-10 14:20', related_items=['PBEFlickeringAnalyzer', 'classify_both_methods'])
class ContextSwitchGrammar:
    """Run-length grammar over the per-bin 4-context marginal of each parent PBE.

    Two levels: track share ``r = P(Short)`` (A=Long, B=Short), then within each committed track run the direction share
    ``d = P(RL | track)`` (A=LR, B=RL). Each bin is labeled A / B / X (mixed) with hysteresis thresholds fitted per session,
    runs shorter than ``k_min`` are absorbed into X, and the run sequence is matched against:

    - ``solo``: one committed symbol only.
    - ``multiplex_switch``: ConstA then ConstB without a qualifying monotone crossfade (gap 0, or a non-monotone / long gap).
    - ``multiplex_crossfade``: ``A{>=k} X{1..w_max} B{>=k}`` where the X window is a monotone ramp from A to B.
    - ``multi_switch``: two or more committed switches.
    - ``flicker``: alternation only in runs shorter than ``k_min``.
    - ``edge_dwell``: a flat plateau ``X{>=k_edge}`` with share inside ``edge_band`` and mass concentrated on one pair (candidate concurrent).
    - ``non_replay``: nothing committed.

    Usage:
        result = ContextSwitchGrammar.compute_session(per_event_context_marginals, parent_epochs_df, decoder_names, spatial_df=spatial_subsequences_df, flow_df=posterior_flow_trajectories_df)
        result['phenotypes_df'], result['runs_df'], result['thresholds'], result['agreement']
    """
    DEFAULT_TH_HI: float = 0.75
    DEFAULT_TH_LO: float = 0.65
    RUN_COLUMNS: List[str] = ['symbol', 'start_bin', 'end_bin', 'n_bins', 'mean_r', 'delta_r', 'kendall_tau', 'frac_nan']
    TRACK_SYMBOL_LABELS: Dict[str, str] = {'A': 'Long', 'B': 'Short', 'X': 'mixed'}
    DIR_SYMBOL_LABELS: Dict[str, str] = {'A': 'LR', 'B': 'RL', 'X': 'mixed'}
    PHENOTYPE_CODES: Dict[str, str] = {'solo': 'SOLO', 'multiplex_switch': 'MUX', 'multiplex_crossfade': 'MUX', 'multi_switch': 'MULTI', 'flicker': 'FLK', 'edge_dwell': 'EDGE', 'non_replay': 'NR'}
    PHENOTYPE_COLORS: Dict[str, str] = {'solo': '#ffd166', 'multiplex_switch': '#f78c6b', 'multiplex_crossfade': '#ef476f', 'multi_switch': '#b5179e', 'flicker': '#7209b7', 'edge_dwell': '#9b5de5', 'non_replay': '#e0e0e0'}
    TRACK_SYMBOL_COLORS: Dict[str, str] = {'A': '#ff9f1c', 'B': '#2ec4b6', 'X': '#bdbdbd'}
    DIR_SYMBOL_COLORS: Dict[str, str] = {'A': '#fee440', 'B': '#06d6a0', 'X': '#bdbdbd'}
    EDGE_DWELL_COLOR: str = '#9b5de5'


    @classmethod
    def _context_indices(cls, decoder_names: Sequence[str]) -> Dict[str, Dict[str, int]]:
        """``{'Long': {'LR': i, 'RL': j}, 'Short': {...}}``; marginal rows follow ``decoder_names`` order (``TrackTemplates.get_decoder_names()``)."""
        out: Dict[str, Dict[str, int]] = {'Long': {}, 'Short': {}}
        for row_i, a_name in enumerate(decoder_names):
            track = track_context_from_decoder_name(a_name)
            if track is None:
                continue
            upper = str(a_name).upper()
            direction = 'LR' if upper.endswith('LR') else ('RL' if upper.endswith('RL') else None)
            if direction is None:
                continue
            out[track][direction] = int(row_i)
        ## END for row_i, a_name in enumerate(decoder_names)...

        missing = [f'{t}_{d}' for t in ('Long', 'Short') for d in ('LR', 'RL') if d not in out[t]]
        if len(missing) > 0:
            raise ValueError(f'ContextSwitchGrammar: decoder_names {list(decoder_names)} missing contexts {missing}')
        return out


    @classmethod
    def _share_series(cls, ctx: Any, decoder_names: Sequence[str]) -> Dict[str, np.ndarray]:
        """Per-bin normalized contexts ``c`` (4, T), track share ``r_track = P(Short)``, direction shares ``d_long``/``d_short = P(RL | track)``, track masses, and ``track_pair_mass`` (best Long row + best Short row)."""
        idx = cls._context_indices(decoder_names)
        c = np.asarray(ctx, dtype=float)
        if c.ndim == 1:
            c = c.reshape(-1, 1)
        if (c.ndim == 2) and (c.shape[0] != 4) and (c.shape[1] == 4):
            c = c.T
        n_t = int(c.shape[1]) if (c.ndim == 2) else 0
        if n_t < 1:
            empty = np.zeros((0,), dtype=float)
            return dict(c=np.zeros((4, 0), dtype=float), r_track=empty, d_long=empty, d_short=empty, mass_long=empty, mass_short=empty, track_pair_mass=empty)
        total = np.nansum(c, axis=0)
        valid = np.isfinite(total) & (total > 0.0)
        c_norm = np.where(valid[None, :], c / np.where(valid, total, 1.0)[None, :], np.nan)
        l_lr, l_rl = c_norm[idx['Long']['LR']], c_norm[idx['Long']['RL']]
        s_lr, s_rl = c_norm[idx['Short']['LR']], c_norm[idx['Short']['RL']]
        mass_long = l_lr + l_rl
        mass_short = s_lr + s_rl
        with np.errstate(invalid='ignore', divide='ignore'):
            both = mass_long + mass_short
            r_track = np.where(both > 0.0, mass_short / both, np.nan)
            d_long = np.where(mass_long > 0.0, l_rl / mass_long, np.nan)
            d_short = np.where(mass_short > 0.0, s_rl / mass_short, np.nan)
        track_pair_mass = np.fmax(l_lr, l_rl) + np.fmax(s_lr, s_rl)
        return dict(c=c_norm, r_track=r_track, d_long=d_long, d_short=d_short, mass_long=mass_long, mass_short=mass_short, track_pair_mass=track_pair_mass)


    @classmethod
    def _otsu(cls, u: np.ndarray, n_hist_bins: int = 50) -> Tuple[float, float, float, float]:
        """Otsu split of ``u`` on [0, 1]: ``(u_star, eta, mean_low_class, mean_high_class)``; ``eta`` is between/total variance."""
        u = np.asarray(u, dtype=float)
        u = u[np.isfinite(u)]
        if len(u) < 2:
            return np.nan, np.nan, np.nan, np.nan
        hist, edges = np.histogram(u, bins=int(n_hist_bins), range=(0.0, 1.0))
        p = hist.astype(float) / float(max(hist.sum(), 1))
        centers = 0.5 * (edges[:-1] + edges[1:])
        w0 = np.cumsum(p)
        w1 = 1.0 - w0
        mu = np.cumsum(p * centers)
        mu_t = float(mu[-1])
        with np.errstate(invalid='ignore', divide='ignore'):
            sigma_b = ((mu_t * w0) - mu) ** 2 / (w0 * w1)
        sigma_b = np.where(np.isfinite(sigma_b) & (w0 > 0.0) & (w1 > 1e-12), sigma_b, 0.0)
        k = int(np.argmax(sigma_b))
        sigma_t = float(np.sum(p * (centers - mu_t) ** 2))
        eta = float(sigma_b[k] / sigma_t) if (sigma_t > 0.0) else np.nan
        mean_lo = float(mu[k] / w0[k]) if (w0[k] > 0.0) else np.nan
        mean_hi = float((mu_t - mu[k]) / w1[k]) if (w1[k] > 1e-12) else np.nan
        return float(edges[k + 1]), eta, mean_lo, mean_hi


    @classmethod
    def _kendall_tau(cls, y: np.ndarray) -> float:
        y = np.asarray(y, dtype=float).reshape(-1)
        m = np.isfinite(y)
        if int(m.sum()) < 3:
            return np.nan
        if np.nanstd(y[m]) <= 0.0:
            return 0.0
        from scipy.stats import kendalltau
        tau = kendalltau(np.arange(len(y))[m], y[m])[0]
        return float(tau) if np.isfinite(tau) else np.nan


    @classmethod
    @function_attributes(short_name=None, tags=['context', 'grammar', 'threshold', 'fit', 'otsu'], input_requires=[], output_provides=[], uses=['cls._otsu', 'cls._share_series'], used_by=['cls.compute_session'], creation_date='2026-12-10 14:20', related_items=[])
    def fit_session_thresholds(cls, per_event_context_marginals: Sequence[Optional[np.ndarray]], decoder_names: Sequence[str], min_fit_bins: int = 200, n_hist_bins: int = 50, th_hi_clip: Tuple[float, float] = (0.6, 0.9), lo_gap: float = 0.1, th_lo_min: float = 0.55, min_mode_separation: float = 0.1) -> Dict[str, Dict[str, Any]]:
        """Per-session hysteresis thresholds from the pooled bin distribution, separately for the track and direction levels.

        Confidence ``u = |2r - 1|``; Otsu split ``u*`` gives ``th_hi = (1 + u*) / 2`` (clipped to ``th_hi_clip``) and ``th_lo = max(th_lo_min, th_hi - lo_gap)``.
        Direction level pools ``d`` only on bins committed to a track at the fitted track ``th_hi``. Falls back to 0.75 / 0.65 when
        there are fewer than ``min_fit_bins`` bins, no spread, or the two Otsu class means are closer than ``min_mode_separation``.
        """
        def _subfn_fit_level(u_all: np.ndarray) -> Dict[str, Any]:
            u_fin = u_all[np.isfinite(u_all)]
            out = dict(th_hi=float(cls.DEFAULT_TH_HI), th_lo=float(cls.DEFAULT_TH_LO), n_bins=int(len(u_fin)), fit_fallback=True, otsu_u_star=np.nan, otsu_eta=np.nan)
            if (len(u_fin) < int(min_fit_bins)) or (float(np.std(u_fin)) < 1e-6):
                return out
            u_star, eta, m_lo, m_hi = cls._otsu(u_fin, n_hist_bins=int(n_hist_bins))
            out.update(otsu_u_star=u_star, otsu_eta=eta)
            if (not np.isfinite(u_star)) or (not np.isfinite(m_lo)) or (not np.isfinite(m_hi)) or ((m_hi - m_lo) < float(min_mode_separation)):
                return out
            th_hi = float(np.clip(0.5 * (1.0 + u_star), th_hi_clip[0], th_hi_clip[1]))
            th_lo = float(min(th_hi, max(float(th_lo_min), th_hi - float(lo_gap))))
            out.update(th_hi=th_hi, th_lo=th_lo, fit_fallback=False)
            return out

        series_list: List[Dict[str, np.ndarray]] = []
        for ctx in per_event_context_marginals:
            if ctx is None:
                continue
            series_list.append(cls._share_series(ctx, decoder_names))
        ## END for ctx in per_event_context_marginals...

        track_u = np.concatenate([np.abs(2.0 * s['r_track'] - 1.0) for s in series_list]) if (len(series_list) > 0) else np.zeros((0,), dtype=float)
        track_fit = _subfn_fit_level(track_u)
        dir_u_parts: List[np.ndarray] = []
        for s in series_list:
            with np.errstate(invalid='ignore'):
                committed_long = (1.0 - s['r_track']) >= float(track_fit['th_hi'])
                committed_short = s['r_track'] >= float(track_fit['th_hi'])
            dir_u_parts.append(np.abs(2.0 * s['d_long'][committed_long] - 1.0))
            dir_u_parts.append(np.abs(2.0 * s['d_short'][committed_short] - 1.0))
        ## END for s in series_list...

        dir_u = np.concatenate(dir_u_parts) if (len(dir_u_parts) > 0) else np.zeros((0,), dtype=float)
        dir_fit = _subfn_fit_level(dir_u)
        return {'track': track_fit, 'dir': dir_fit}


    @classmethod
    @function_attributes(short_name=None, tags=['context', 'grammar', 'hysteresis', 'rle'], input_requires=[], output_provides=[], uses=['cls._kendall_tau'], used_by=['cls.classify_epoch'], creation_date='2026-12-10 14:20', related_items=['PBEFlickeringAnalyzer.hysteresis_commit_states'])
    def label_runs(cls, r: np.ndarray, th_hi: float, th_lo: float, k_min: int = 3) -> Tuple[pd.DataFrame, Dict[str, int]]:
        """Hysteresis A (``r <= 1 - th``) / B (``r >= th``) / X labels, collapsed into runs; committed runs shorter than ``k_min`` become X.

        Returns ``(runs_df, info)`` where ``runs_df`` has ``RUN_COLUMNS`` (bins inclusive) and ``info`` holds the pre-absorption
        ``n_raw_switches`` / ``n_raw_short_runs`` (used for ``flicker``).
        """
        def _subfn_rle(sym_arr: np.ndarray) -> List[Tuple[str, int, int]]:
            runs: List[Tuple[str, int, int]] = []
            run_start = 0
            for t in range(1, len(sym_arr) + 1):
                if (t == len(sym_arr)) or (sym_arr[t] != sym_arr[run_start]):
                    runs.append((str(sym_arr[run_start]), int(run_start), int(t - 1)))
                    run_start = t
            ## END for t in range(1, len(sym_arr) + 1)...
            return runs

        r = np.asarray(r, dtype=float).reshape(-1)
        n = int(r.size)
        if n < 1:
            return pd.DataFrame(columns=cls.RUN_COLUMNS), {'n_raw_switches': 0, 'n_raw_short_runs': 0}
        sym = np.full((n,), 'X', dtype='<U1')
        state = 'X'
        for t in range(n):
            v = r[t]
            if not np.isfinite(v):
                state = 'X'
            elif (v >= float(th_hi)) or ((state == 'B') and (v >= float(th_lo))):
                state = 'B'
            elif (v <= (1.0 - float(th_hi))) or ((state == 'A') and (v <= (1.0 - float(th_lo)))):
                state = 'A'
            else:
                state = 'X'
            sym[t] = state
        ## END for t in range(n)...

        raw_runs = _subfn_rle(sym)
        raw_committed = [a_run for a_run in raw_runs if a_run[0] != 'X']
        n_raw_switches = int(sum(1 for prev_run, next_run in zip(raw_committed[:-1], raw_committed[1:]) if prev_run[0] != next_run[0]))
        n_raw_short = int(sum(1 for a_run in raw_committed if (a_run[2] - a_run[1] + 1) < int(k_min)))
        for a_sym, a_start, a_end in raw_runs:
            if (a_sym != 'X') and ((a_end - a_start + 1) < int(k_min)):
                sym[a_start:a_end + 1] = 'X'
        ## END for a_sym, a_start, a_end in raw_runs...

        rows: List[Dict[str, Any]] = []
        for a_sym, a_start, a_end in _subfn_rle(sym):
            seg = r[a_start:a_end + 1]
            fin = np.isfinite(seg)
            fin_vals = seg[fin]
            rows.append({'symbol': a_sym, 'start_bin': int(a_start), 'end_bin': int(a_end), 'n_bins': int(a_end - a_start + 1),
                         'mean_r': float(np.mean(fin_vals)) if (len(fin_vals) > 0) else np.nan, 'delta_r': float(fin_vals[-1] - fin_vals[0]) if (len(fin_vals) > 1) else 0.0,
                         'kendall_tau': cls._kendall_tau(seg), 'frac_nan': float(1.0 - np.mean(fin))})
        ## END for a_sym, a_start, a_end in _subfn_rle(sym)...

        return pd.DataFrame(rows, columns=cls.RUN_COLUMNS), {'n_raw_switches': n_raw_switches, 'n_raw_short_runs': n_raw_short}


    @classmethod
    @function_attributes(short_name=None, tags=['context', 'grammar', 'multiplex', 'crossfade', 'edge-dwell'], input_requires=[], output_provides=[], uses=['cls._kendall_tau'], used_by=['cls.classify_epoch'], creation_date='2026-12-10 14:20', related_items=[])
    def match_grammar(cls, runs_df: Optional[pd.DataFrame], r: np.ndarray, k_min: int = 3, w_max: int = 4, k_edge: int = 3, tau_mono: float = 0.6, delta_r_min: float = 0.5, edge_band: Tuple[float, float] = (0.25, 0.75), slope_flat: float = 0.05, pair_mass: Optional[np.ndarray] = None, pair_mass_min: float = 0.8, n_raw_switches: int = 0) -> Dict[str, Any]:
        """Match the run sequence against the solo / multiplex / multi_switch / flicker / edge_dwell / non_replay grammar.

        ConstA / ConstB are the two runs around the first committed switch (or the longest committed run for ``solo``). The crossfade
        window spans the last ConstA bin through the first ConstB bin; it is monotone when ``sign * kendall_tau >= tau_mono`` and
        ``sign * delta_r >= delta_r_min`` (sign = +1 for A->B). ``crossfade_width_bins`` counts window bins with share in (0.1, 0.9).
        Edge dwell = an X run of ``>= k_edge`` bins with mean share inside ``edge_band``, ``|slope| <= slope_flat`` per bin, and mean ``pair_mass >= pair_mass_min``.
        """
        r = np.asarray(r, dtype=float).reshape(-1)
        n_t = int(r.size)
        out: Dict[str, Any] = dict(phenotype=ContextSwitchPhenotype.non_replay.value, n_t=n_t, n_switches=0, n_raw_switches=int(n_raw_switches), n_committed_runs=0, committed_bins=0, is_eligible_multiplex=bool(n_t >= 2 * int(k_min)),
                                   constA_symbol=None, constA_start_bin=np.nan, constA_end_bin=np.nan, constB_symbol=None, constB_start_bin=np.nan, constB_end_bin=np.nan,
                                   transition_gap_bins=np.nan, crossfade_width_bins=np.nan, crossfade_t0_bin=np.nan, crossfade_kendall_tau=np.nan, crossfade_delta_r=np.nan, crossfade_monotone=False,
                                   has_edge_dwell=False, edge_dwell_bins=0, edge_dwell_start_bin=np.nan, edge_dwell_end_bin=np.nan, edge_dwell_mean_r=np.nan)
        if (runs_df is None) or (len(runs_df) < 1) or (n_t < 1):
            return out

        ## Edge dwell (flat mixed plateau on one pair):
        best_edge: Optional[Tuple[int, int, float]] = None
        edge_bins_total: int = 0
        for _, run in runs_df.loc[runs_df['symbol'] == 'X'].iterrows():
            s_i, e_i = int(run['start_bin']), int(run['end_bin'])
            n_run = int(e_i - s_i + 1)
            if n_run < int(k_edge):
                continue
            seg = r[s_i:e_i + 1]
            fin = np.isfinite(seg)
            if int(fin.sum()) < int(k_edge):
                continue
            mean_r = float(np.mean(seg[fin]))
            if not (float(edge_band[0]) <= mean_r <= float(edge_band[1])):
                continue
            slope = float(np.polyfit(np.arange(n_run)[fin].astype(float), seg[fin], 1)[0])
            if abs(slope) > float(slope_flat):
                continue
            if pair_mass is not None:
                pm = np.asarray(pair_mass, dtype=float).reshape(-1)[s_i:e_i + 1]
                pm_mean = float(np.nanmean(pm)) if np.any(np.isfinite(pm)) else np.nan
                if (not np.isfinite(pm_mean)) or (pm_mean < float(pair_mass_min)):
                    continue
            edge_bins_total += n_run
            if (best_edge is None) or (n_run > (best_edge[1] - best_edge[0] + 1)):
                best_edge = (s_i, e_i, mean_r)
        ## END for _, run in runs_df.loc[runs_df['symbol'] == 'X'].iterrows()...

        has_edge = best_edge is not None
        if has_edge:
            out.update(has_edge_dwell=True, edge_dwell_bins=int(edge_bins_total), edge_dwell_start_bin=int(best_edge[0]), edge_dwell_end_bin=int(best_edge[1]), edge_dwell_mean_r=float(best_edge[2]))

        committed = runs_df.loc[runs_df['symbol'].isin(['A', 'B'])].sort_values('start_bin').reset_index(drop=True)
        n_committed = int(len(committed))
        committed_bins = int(pd.to_numeric(committed['n_bins'], errors='coerce').sum()) if (n_committed > 0) else 0
        out.update(n_committed_runs=n_committed, committed_bins=committed_bins)
        if n_committed == 0:
            if has_edge:
                out['phenotype'] = ContextSwitchPhenotype.edge_dwell.value
            elif int(n_raw_switches) >= 2:
                out['phenotype'] = ContextSwitchPhenotype.flicker.value
            return out

        syms = committed['symbol'].astype(str).to_numpy()
        starts = committed['start_bin'].astype(int).to_numpy()
        ends = committed['end_bin'].astype(int).to_numpy()
        switch_idxs = [i for i in range(1, n_committed) if syms[i] != syms[i - 1]]
        out['n_switches'] = int(len(switch_idxs))
        if len(switch_idxs) == 0:
            j = int(np.argmax(committed['n_bins'].astype(int).to_numpy()))
            out.update(constA_symbol=str(syms[j]), constA_start_bin=int(starts[j]), constA_end_bin=int(ends[j]))
            out['phenotype'] = ContextSwitchPhenotype.edge_dwell.value if (has_edge and (edge_bins_total >= committed_bins)) else ContextSwitchPhenotype.solo.value
            return out

        b = int(switch_idxs[0])
        a = b - 1
        gap = int(starts[b] - ends[a] - 1)
        sign = 1.0 if (syms[b] == 'B') else -1.0
        win = r[int(ends[a]):int(starts[b]) + 1]
        win_fin = win[np.isfinite(win)]
        delta = float(win_fin[-1] - win_fin[0]) if (len(win_fin) > 1) else np.nan
        tau = cls._kendall_tau(win)
        width = int(np.sum(np.isfinite(win) & (win > 0.1) & (win < 0.9)))
        t0 = np.nan
        for k_i, v in enumerate(win):
            if np.isfinite(v) and ((sign * (v - 0.5)) >= 0.0):
                t0 = int(ends[a]) + int(k_i)
                break
        ## END for k_i, v in enumerate(win)...

        monotone = bool((gap > 0) and np.isfinite(tau) and ((sign * tau) >= float(tau_mono)) and np.isfinite(delta) and ((sign * delta) >= float(delta_r_min)))
        out.update(constA_symbol=str(syms[a]), constA_start_bin=int(starts[a]), constA_end_bin=int(ends[a]), constB_symbol=str(syms[b]), constB_start_bin=int(starts[b]), constB_end_bin=int(ends[b]),
                   transition_gap_bins=gap, crossfade_width_bins=width, crossfade_t0_bin=t0, crossfade_kendall_tau=tau, crossfade_delta_r=delta, crossfade_monotone=monotone)
        edge_in_gap = has_edge and (best_edge[0] > int(ends[a])) and (best_edge[1] < int(starts[b]))
        if len(switch_idxs) >= 2:
            out['phenotype'] = ContextSwitchPhenotype.multi_switch.value
        elif gap == 0:
            out['phenotype'] = ContextSwitchPhenotype.multiplex_switch.value
        elif (gap <= int(w_max)) and monotone:
            out['phenotype'] = ContextSwitchPhenotype.multiplex_crossfade.value
        elif edge_in_gap:
            out['phenotype'] = ContextSwitchPhenotype.edge_dwell.value
        else:
            out['phenotype'] = ContextSwitchPhenotype.multiplex_switch.value
        return out


    @classmethod
    @function_attributes(short_name=None, tags=['context', 'grammar', 'two-level', 'epoch'], input_requires=[], output_provides=[], uses=['cls._share_series', 'cls.label_runs', 'cls.match_grammar'], used_by=['cls.compute_session'], creation_date='2026-12-10 14:20', related_items=[])
    def classify_epoch(cls, ctx: Any, thresholds: Dict[str, Dict[str, Any]], decoder_names: Sequence[str], k_min: int = 3, w_max: int = 4, k_edge: int = 3, tau_mono: float = 0.6, delta_r_min: float = 0.5, edge_band: Tuple[float, float] = (0.25, 0.75), slope_flat: float = 0.05, pair_mass_min: float = 0.8) -> Tuple[Dict[str, Any], pd.DataFrame]:
        """Two-level grammar for one PBE: track share first, then direction share inside each committed track run.

        Returns ``(row, runs_df)``: ``row`` has ``track_*`` grammar keys, ``dir_*`` summaries, ``constA_decoder`` / ``constB_decoder``
        and ``composite_label``; ``runs_df`` has one row per run with ``level`` in ``track`` / ``dir_long`` / ``dir_short`` (absolute bins).
        """
        grammar_kwargs = dict(k_min=int(k_min), w_max=int(w_max), k_edge=int(k_edge), tau_mono=float(tau_mono), delta_r_min=float(delta_r_min), edge_band=tuple(edge_band), slope_flat=float(slope_flat), pair_mass_min=float(pair_mass_min))
        names = [str(n) for n in decoder_names]
        idx = cls._context_indices(names)
        s = cls._share_series(ctx, names)
        th_t = thresholds['track']
        th_d = thresholds['dir']
        track_runs, track_info = cls.label_runs(s['r_track'], th_t['th_hi'], th_t['th_lo'], k_min=int(k_min))
        track_res = cls.match_grammar(track_runs, s['r_track'], pair_mass=s['track_pair_mass'], n_raw_switches=int(track_info['n_raw_switches']), **grammar_kwargs)
        row: Dict[str, Any] = {f'track_{k}': v for k, v in track_res.items()}
        track_runs = track_runs.copy()
        track_runs['level'] = 'track'
        track_runs['symbol_label'] = track_runs['symbol'].map(cls.TRACK_SYMBOL_LABELS)
        track_runs['track_run_idx'] = np.nan
        all_runs: List[pd.DataFrame] = [track_runs]

        dominant_by_span: Dict[Tuple[int, int], str] = {}
        dir_res_by_span: Dict[Tuple[int, int], Dict[str, Any]] = {}
        dir_switch_descs: List[str] = []
        dir_n_switches_total: int = 0
        for run_i, run in track_runs.iterrows():
            if run['symbol'] not in ('A', 'B'):
                continue
            track = 'Long' if (run['symbol'] == 'A') else 'Short'
            st, en = int(run['start_bin']), int(run['end_bin'])
            d_seg = (s['d_long'] if (track == 'Long') else s['d_short'])[st:en + 1]
            mass_seg = (s['mass_long'] if (track == 'Long') else s['mass_short'])[st:en + 1]
            dir_runs, dir_info = cls.label_runs(d_seg, th_d['th_hi'], th_d['th_lo'], k_min=int(k_min))
            dir_res = cls.match_grammar(dir_runs, d_seg, pair_mass=mass_seg, n_raw_switches=int(dir_info['n_raw_switches']), **grammar_kwargs)
            dir_res_by_span[(st, en)] = dir_res
            i_lr, i_rl = idx[track]['LR'], idx[track]['RL']
            c_seg = s['c'][:, st:en + 1]
            lr_mean = float(np.nanmean(c_seg[i_lr])) if np.any(np.isfinite(c_seg[i_lr])) else 0.0
            rl_mean = float(np.nanmean(c_seg[i_rl])) if np.any(np.isfinite(c_seg[i_rl])) else 0.0
            dominant_by_span[(st, en)] = names[i_lr] if (lr_mean >= rl_mean) else names[i_rl]
            if int(dir_res['n_switches']) > 0:
                dir_n_switches_total += int(dir_res['n_switches'])
                dir_switch_descs.append(f"{track}:{cls.DIR_SYMBOL_LABELS.get(str(dir_res['constA_symbol']), '?')}->{cls.DIR_SYMBOL_LABELS.get(str(dir_res['constB_symbol']), '?')}")
            if len(dir_runs) > 0:
                dir_runs = dir_runs.copy()
                dir_runs['start_bin'] = dir_runs['start_bin'].astype(int) + st
                dir_runs['end_bin'] = dir_runs['end_bin'].astype(int) + st
                dir_runs['level'] = f'dir_{track.lower()}'
                dir_runs['symbol_label'] = dir_runs['symbol'].map(cls.DIR_SYMBOL_LABELS)
                dir_runs['track_run_idx'] = int(run_i)
                all_runs.append(dir_runs)
        ## END for run_i, run in track_runs.iterrows()...

        def _subfn_span(prefix: str) -> Optional[Tuple[int, int]]:
            s_v, e_v = track_res.get(f'{prefix}_start_bin', np.nan), track_res.get(f'{prefix}_end_bin', np.nan)
            if (s_v is None) or (e_v is None) or (not np.isfinite(s_v)) or (not np.isfinite(e_v)):
                return None
            return (int(s_v), int(e_v))

        span_a = _subfn_span('constA')
        span_b = _subfn_span('constB')
        dec_a = dominant_by_span.get(span_a) if (span_a is not None) else None
        dec_b = dominant_by_span.get(span_b) if (span_b is not None) else None
        dir_res_a = dir_res_by_span.get(span_a) if (span_a is not None) else None
        pheno = str(track_res['phenotype'])
        if pheno in (ContextSwitchPhenotype.multiplex_switch.value, ContextSwitchPhenotype.multiplex_crossfade.value, ContextSwitchPhenotype.multi_switch.value):
            composite = f'{pheno}:{dec_a}->{dec_b}'
        elif pheno == ContextSwitchPhenotype.solo.value:
            composite = f'solo:{dec_a}' + (f" (dir switch {';'.join(dir_switch_descs)})" if (len(dir_switch_descs) > 0) else '')
        elif (pheno == ContextSwitchPhenotype.edge_dwell.value) and track_res['has_edge_dwell']:
            e_s, e_e = int(track_res['edge_dwell_start_bin']), int(track_res['edge_dwell_end_bin'])
            c_dw = s['c'][:, e_s:e_e + 1]
            row_means = np.array([float(np.nanmean(c_dw[i])) if np.any(np.isfinite(c_dw[i])) else -1.0 for i in range(c_dw.shape[0])])
            long_best = max([idx['Long']['LR'], idx['Long']['RL']], key=lambda i: row_means[i])
            short_best = max([idx['Short']['LR'], idx['Short']['RL']], key=lambda i: row_means[i])
            composite = f'edge_dwell:{names[long_best]}+{names[short_best]}'
        else:
            composite = pheno

        row.update(dir_phenotype=(dir_res_a['phenotype'] if (dir_res_a is not None) else None), dir_n_switches_total=int(dir_n_switches_total), dir_switch_desc=';'.join(dir_switch_descs),
                   constA_decoder=dec_a, constB_decoder=dec_b, composite_label=composite)
        runs_out = pd.concat(all_runs, axis='index', ignore_index=True) if (len(all_runs) > 0) else pd.DataFrame(columns=cls.RUN_COLUMNS + ['level', 'symbol_label', 'track_run_idx'])
        return row, runs_out


    @classmethod
    @function_attributes(short_name=None, tags=['context', 'grammar', 'traj', 'gating', 'concurrent'], input_requires=[], output_provides=[], uses=['_subfn_has_multi_decoder_overlap'], used_by=['cls.compute_session'], creation_date='2026-12-10 14:20', related_items=[])
    def gate_with_traj_runs(cls, row: Dict[str, Any], epoch_runs: Optional[pd.DataFrame], method: str, min_frac: float = 0.5) -> Dict[str, Any]:
        """Add ``{method}_*`` traj-gating columns from qualified common-schema runs (with ``start_bin``/``end_bin``) of one epoch.

        ``trajA_frac`` / ``trajB_frac``: fraction of ConstA / ConstB bins covered by runs on the matching track. ``traj_gate_pass``:
        solo needs A; multiplex / multi_switch need A and B; edge_dwell needs both tracks covering ``>= min_frac`` of the dwell.
        ``traj_in_crossfade`` in none / A / B / both (``n/a`` without a gap). ``1d_concurrent``: any overlap of runs from different decoders.
        """
        out = dict(row)
        p = str(method)
        has_runs = (epoch_runs is not None) and (len(epoch_runs) > 0) and ('start_bin' in epoch_runs.columns) and ('end_bin' in epoch_runs.columns)

        def _subfn_track_coverage(track: Optional[str], s_v: Any, e_v: Any) -> float:
            if (track is None) or (s_v is None) or (e_v is None) or (not np.isfinite(s_v)) or (not np.isfinite(e_v)):
                return np.nan
            s_i, e_i = int(s_v), int(e_v)
            n_span = int(e_i - s_i + 1)
            if n_span < 1:
                return np.nan
            if not has_runs:
                return 0.0
            covered = np.zeros((n_span,), dtype=bool)
            sub = epoch_runs.loc[epoch_runs['track_context'].astype(str) == str(track)] if ('track_context' in epoch_runs.columns) else epoch_runs.iloc[0:0]
            for _, rr in sub.iterrows():
                sb, eb = rr['start_bin'], rr['end_bin']
                if (not np.isfinite(sb)) or (not np.isfinite(eb)):
                    continue
                lo, hi = max(s_i, int(sb)), min(e_i, int(eb))
                if hi >= lo:
                    covered[lo - s_i:hi - s_i + 1] = True
            ## END for _, rr in sub.iterrows()...
            return float(np.mean(covered))

        sym_to_track = {'A': 'Long', 'B': 'Short'}
        pheno = str(row.get('track_phenotype', ''))
        track_a = sym_to_track.get(str(row.get('track_constA_symbol')), None)
        track_b = sym_to_track.get(str(row.get('track_constB_symbol')), None)
        frac_a = _subfn_track_coverage(track_a, row.get('track_constA_start_bin'), row.get('track_constA_end_bin'))
        frac_b = _subfn_track_coverage(track_b, row.get('track_constB_start_bin'), row.get('track_constB_end_bin'))
        edge_long = _subfn_track_coverage('Long', row.get('track_edge_dwell_start_bin'), row.get('track_edge_dwell_end_bin')) if row.get('track_has_edge_dwell', False) else np.nan
        edge_short = _subfn_track_coverage('Short', row.get('track_edge_dwell_start_bin'), row.get('track_edge_dwell_end_bin')) if row.get('track_has_edge_dwell', False) else np.nan

        def _subfn_ok(v: float) -> bool:
            return bool(np.isfinite(v) and (v >= float(min_frac)))

        if pheno == ContextSwitchPhenotype.solo.value:
            gate = _subfn_ok(frac_a)
        elif pheno in (ContextSwitchPhenotype.multiplex_switch.value, ContextSwitchPhenotype.multiplex_crossfade.value, ContextSwitchPhenotype.multi_switch.value):
            gate = _subfn_ok(frac_a) and _subfn_ok(frac_b)
        elif pheno == ContextSwitchPhenotype.edge_dwell.value:
            gate = _subfn_ok(edge_long) and _subfn_ok(edge_short)
        else:
            gate = False

        in_xf = 'n/a'
        gap = row.get('track_transition_gap_bins', np.nan)
        if (gap is not None) and np.isfinite(gap) and (int(gap) > 0):
            xs, xe = int(row['track_constA_end_bin']) + 1, int(row['track_constB_start_bin']) - 1
            cov_a = _subfn_track_coverage(track_a, xs, xe)
            cov_b = _subfn_track_coverage(track_b, xs, xe)
            a_in = bool(np.isfinite(cov_a) and (cov_a > 0.0))
            b_in = bool(np.isfinite(cov_b) and (cov_b > 0.0))
            in_xf = 'both' if (a_in and b_in) else ('A' if a_in else ('B' if b_in else 'none'))

        is_conc = False
        n_runs = int(len(epoch_runs)) if (epoch_runs is not None) else 0
        if (n_runs > 1) and all(c in epoch_runs.columns for c in ('start_t', 'end_t', 'decoder_name')):
            is_conc = bool(_subfn_has_multi_decoder_overlap(epoch_runs['start_t'].to_numpy(dtype=float), epoch_runs['end_t'].to_numpy(dtype=float), epoch_runs['decoder_name'].astype(str).to_numpy()))

        out.update({f'{p}_n_qualifying_runs': n_runs, f'{p}_trajA_frac': frac_a, f'{p}_trajB_frac': frac_b, f'{p}_edge_dwell_long_frac': edge_long, f'{p}_edge_dwell_short_frac': edge_short,
                    f'{p}_traj_gate_pass': bool(gate), f'{p}_traj_in_crossfade': in_xf, f'{p}_1d_concurrent': is_conc})
        return out


    @classmethod
    def _agreement(cls, marginal_flags: pd.Series, one_d_flags: pd.Series) -> Dict[str, Any]:
        """2x2 counts (marginal edge dwell vs 1D overlap) and Cohen's kappa."""
        m = marginal_flags.fillna(False).astype(bool).to_numpy()
        o = one_d_flags.fillna(False).astype(bool).to_numpy()
        n_both, n_m_only, n_o_only, n_neither = int(np.sum(m & o)), int(np.sum(m & ~o)), int(np.sum(~m & o)), int(np.sum(~m & ~o))
        n = int(n_both + n_m_only + n_o_only + n_neither)
        kappa = np.nan
        if n > 0:
            po = float(n_both + n_neither) / float(n)
            pe = float(((n_both + n_m_only) * (n_both + n_o_only)) + ((n_o_only + n_neither) * (n_m_only + n_neither))) / float(n * n)
            kappa = float((po - pe) / (1.0 - pe)) if (pe < 1.0) else np.nan
        return dict(n=n, n_both=n_both, n_marginal_only=n_m_only, n_1d_only=n_o_only, n_neither=n_neither, cohen_kappa=kappa)


    @classmethod
    @function_attributes(short_name=None, tags=['context', 'grammar', 'session', 'csv'], input_requires=[], output_provides=[], uses=['cls.fit_session_thresholds', 'cls.classify_epoch', 'cls.gate_with_traj_runs', 'qualify_traj_runs', 'runs_from_spatial_subsequences_df', 'runs_from_flow_trajectories_df'], used_by=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-12-10 14:20', related_items=['merge_pbe_traj_phenotypes_onto_fat_df'])
    def compute_session(cls, per_event_context_marginals: Sequence[Optional[np.ndarray]], parent_epochs_df: Optional[pd.DataFrame], decoder_names: Sequence[str], spatial_df: Optional[pd.DataFrame] = None, flow_df: Optional[pd.DataFrame] = None, session_name: Optional[str] = None,
                        one_d_n_t_by_epoch: Optional[Sequence[Optional[int]]] = None, quality_thresh: float = 0.0, min_bins: int = 3, traj_min_frac: float = 0.5, fit_kwargs: Optional[Dict[str, Any]] = None,
                        drop_redundant_spatial_runs: bool = True, **grammar_kwargs) -> Dict[str, Any]:
        """Fit thresholds, classify every parent PBE, gate with spatial_pli / flow runs, and summarize marginal-vs-1D concurrency agreement.

        ``spatial_df`` may be a v1 or an ``algorithm='v2'`` table; ``drop_redundant_spatial_runs`` (default True) ignores v2 runs flagged ``redundant_with``.

        ``per_event_context_marginals[i]`` is the (4, T) marginal of parent PBE ``i`` (rows in ``decoder_names`` order); ``parent_epochs_df``
        rows (``start`` / ``stop``) align with it. When ``one_d_n_t_by_epoch[i]`` differs from T, the marginal is truncated to the shorter
        length and ``bin_count_mismatch=True``.

        Returns ``{'phenotypes_df', 'runs_df', 'thresholds', 'agreement'}``; ``phenotypes_df`` carries ``parent_epoch_start`` so it can be passed to
        ``merge_pbe_traj_phenotypes_onto_fat_df(fat_df, {'ctxswitch': phenotypes_df})``.
        """
        names = [str(n) for n in decoder_names]
        thresholds = cls.fit_session_thresholds(per_event_context_marginals, names, **(fit_kwargs or {}))
        runs_by_method: Dict[str, pd.DataFrame] = {
            TrajLikeMethod.spatial_pli.value: qualify_traj_runs(runs_from_spatial_subsequences_df(spatial_df, method=TrajLikeMethod.spatial_pli.value, drop_redundant=bool(drop_redundant_spatial_runs)), quality_thresh=float(quality_thresh), min_bins=int(min_bins)),
            TrajLikeMethod.flow.value: qualify_traj_runs(runs_from_flow_trajectories_df(flow_df, method=TrajLikeMethod.flow.value), quality_thresh=float(quality_thresh), min_bins=int(min_bins)),
        }
        runs_by_method_epoch: Dict[str, Dict[int, pd.DataFrame]] = {}
        for a_method, a_runs in runs_by_method.items():
            grouped: Dict[int, pd.DataFrame] = {}
            if (a_runs is not None) and (len(a_runs) > 0) and ('epoch_idx' in a_runs.columns):
                for ep_key, ep_df in a_runs.groupby(pd.to_numeric(a_runs['epoch_idx'], errors='coerce'), sort=True):
                    if np.isfinite(ep_key):
                        grouped[int(ep_key)] = ep_df
                ## END for ep_key, ep_df in a_runs.groupby(...)...
            runs_by_method_epoch[a_method] = grouped
        ## END for a_method, a_runs in runs_by_method.items()...

        has_parents = (parent_epochs_df is not None) and ('start' in parent_epochs_df.columns)
        records: List[Dict[str, Any]] = []
        run_frames: List[pd.DataFrame] = []
        for ei, ctx in enumerate(per_event_context_marginals):
            parent_start = float(parent_epochs_df['start'].iloc[ei]) if (has_parents and (ei < len(parent_epochs_df))) else np.nan
            parent_stop = float(parent_epochs_df['stop'].iloc[ei]) if (has_parents and ('stop' in parent_epochs_df.columns) and (ei < len(parent_epochs_df))) else np.nan
            ctx_arr = np.zeros((4, 0), dtype=float) if (ctx is None) else np.asarray(ctx, dtype=float)
            if ctx_arr.ndim == 1:
                ctx_arr = ctx_arr.reshape(-1, 1)
            if (ctx_arr.shape[0] != 4) and (ctx_arr.shape[1] == 4):
                ctx_arr = ctx_arr.T
            mismatch = False
            if (one_d_n_t_by_epoch is not None) and (ei < len(one_d_n_t_by_epoch)) and (one_d_n_t_by_epoch[ei] is not None):
                n_1d = int(one_d_n_t_by_epoch[ei])
                if n_1d != int(ctx_arr.shape[1]):
                    mismatch = True
                    ctx_arr = ctx_arr[:, :int(min(n_1d, int(ctx_arr.shape[1])))]
            row, epoch_runs_df = cls.classify_epoch(ctx_arr, thresholds, names, **grammar_kwargs)
            row = {'session_name': session_name, 'epoch_idx': int(ei), 'parent_epoch_start': parent_start, 'parent_epoch_stop': parent_stop, 'bin_count_mismatch': bool(mismatch), **row}
            for a_method in runs_by_method_epoch.keys():
                row = cls.gate_with_traj_runs(row, runs_by_method_epoch[a_method].get(int(ei), None), method=a_method, min_frac=float(traj_min_frac))
            ## END for a_method in runs_by_method_epoch.keys()...
            for lvl in ('track', 'dir'):
                for k in ('th_hi', 'th_lo', 'fit_fallback'):
                    row[f'fit_{lvl}_{k}'] = thresholds[lvl][k]
                ## END for k in ('th_hi', 'th_lo', 'fit_fallback')...
            ## END for lvl in ('track', 'dir')...
            records.append(row)
            if (epoch_runs_df is not None) and (len(epoch_runs_df) > 0):
                epoch_runs_df = epoch_runs_df.copy()
                epoch_runs_df.insert(0, 'parent_epoch_start', parent_start)
                epoch_runs_df.insert(0, 'epoch_idx', int(ei))
                epoch_runs_df.insert(0, 'session_name', session_name)
                run_frames.append(epoch_runs_df)
        ## END for ei, ctx in enumerate(per_event_context_marginals)...

        phenotypes_df = pd.DataFrame.from_records(records)
        runs_df = pd.concat(run_frames, axis='index', ignore_index=True) if (len(run_frames) > 0) else pd.DataFrame(columns=['session_name', 'epoch_idx', 'parent_epoch_start'] + cls.RUN_COLUMNS + ['level', 'symbol_label', 'track_run_idx'])
        agreement: Dict[str, Any] = {}
        if len(phenotypes_df) > 0:
            for a_method in runs_by_method_epoch.keys():
                agreement[a_method] = cls._agreement(phenotypes_df['track_has_edge_dwell'], phenotypes_df[f'{a_method}_1d_concurrent'])
            ## END for a_method in runs_by_method_epoch.keys()...
        return dict(phenotypes_df=phenotypes_df, runs_df=runs_df, thresholds=thresholds, agreement=agreement)


    @classmethod
    @function_attributes(short_name=None, tags=['context', 'grammar', 'figure', 'dual-cmap', 'overlay', 'validation'], input_requires=[], output_provides=[], uses=['SpatialSubsequenceExtraction.save_full_timeline_dual_cmap_png', 'cls._share_series'], used_by=['figures_export_pbe_4decoder_pseudo2D_concat_completion_function'], creation_date='2026-12-10 14:20', related_items=['cls.compute_session'])
    def save_overlay_png(cls, session_result: Dict[str, Any], per_event_context_marginals: Sequence[Optional[np.ndarray]], decoder_results: Dict[str, Any], decoder_names: Sequence[str], out_path, spatial_df: Optional[pd.DataFrame] = None, flow_df: Optional[pd.DataFrame] = None,
                         traj_method: str = TrajLikeMethod.spatial_pli.value, min_bins: int = 3, quality_thresh: float = 0.0, px_per_bin: int = 10, gap_bins: int = 2, max_chunk_width_px: int = 30000, dpi: int = 120,
                         t_delta: Optional[float] = None, parent_epoch_starts: Optional[np.ndarray] = None, pseudo2d_by_epoch: Optional[List[Optional[np.ndarray]]] = None, figsize_height: float = 27.0) -> Optional[str]:
        """Full-timeline dual-cmap figure (Blues = ``traj_method`` runs per decoder) with three extra validation rows under the 4-context marginal.

        Rows: track share ``P(Short)`` with fitted thresholds and per-run spans (Long / Short / mixed; crossfade hatched, edge dwell purple);
        direction share ``P(RL | track)`` on committed track runs; phenotype strip per PBE (code, spatial_pli / flow traj-gate marks, concurrency
        agreement ``M`` / ``1D`` / ``M+1D``). ConstA / crossfade / ConstB / edge-dwell brackets are outlined on the context row.
        """
        from matplotlib.patches import Rectangle
        from pyphoplacecellanalysis.Analysis.Decoder.heuristic_replay_scoring import SpatialSubsequenceExtraction

        names = [str(n) for n in decoder_names]
        thresholds = session_result.get('thresholds', {}) or {}
        th_track = thresholds.get('track', {'th_hi': cls.DEFAULT_TH_HI, 'th_lo': cls.DEFAULT_TH_LO})
        th_dir = thresholds.get('dir', {'th_hi': cls.DEFAULT_TH_HI, 'th_lo': cls.DEFAULT_TH_LO})
        pheno_df = session_result.get('phenotypes_df', None)
        runs_df = session_result.get('runs_df', None)
        pheno_by_epoch: Dict[int, Dict[str, Any]] = {int(rec['epoch_idx']): rec for rec in pheno_df.to_dict('records')} if ((pheno_df is not None) and (len(pheno_df) > 0)) else {}
        runs_by_epoch: Dict[int, pd.DataFrame] = {int(k): g for k, g in runs_df.groupby('epoch_idx', sort=True)} if ((runs_df is not None) and (len(runs_df) > 0)) else {}
        series_by_epoch: Dict[int, Dict[str, np.ndarray]] = {}
        for ei, ctx in enumerate(per_event_context_marginals):
            if ctx is not None:
                series_by_epoch[int(ei)] = cls._share_series(ctx, names)
        ## END for ei, ctx in enumerate(per_event_context_marginals)...

        ## Blues member mask = qualifying traj runs of the chosen method:
        src_df = spatial_df if (str(traj_method) == TrajLikeMethod.spatial_pli.value) else flow_df
        member_df: Optional[pd.DataFrame] = None
        if (src_df is not None) and (len(src_df) > 0):
            n_col = 'n_member_bins' if ('n_member_bins' in src_df.columns) else 'n_bins'
            q_col = 'track_coverage_score' if ('track_coverage_score' in src_df.columns) else ('score' if ('score' in src_df.columns) else None)
            keep = pd.to_numeric(src_df[n_col], errors='coerce').fillna(-1).ge(float(min_bins)) if (n_col in src_df.columns) else pd.Series(True, index=src_df.index)
            if q_col is not None:
                keep = keep & pd.to_numeric(src_df[q_col], errors='coerce').fillna(-np.inf).ge(float(quality_thresh))
            member_df = src_df.loc[keep]

        def _subfn_finite(v: Any) -> bool:
            try:
                return (v is not None) and bool(np.isfinite(float(v)))
            except (TypeError, ValueError):
                return False

        def _subfn_phenotype_label(prow: Dict[str, Any]) -> str:
            pheno = str(prow.get('track_phenotype', ''))
            sym_short = {'A': 'L', 'B': 'S'}
            a_s = sym_short.get(str(prow.get('track_constA_symbol')), '?')
            b_s = sym_short.get(str(prow.get('track_constB_symbol')), '?')
            if pheno == ContextSwitchPhenotype.solo.value:
                code = f'SOLO {a_s}' + (' d' if int(prow.get('dir_n_switches_total', 0) or 0) > 0 else '')
            elif pheno == ContextSwitchPhenotype.multiplex_switch.value:
                code = f'MUX {a_s}>{b_s}'
            elif pheno == ContextSwitchPhenotype.multiplex_crossfade.value:
                xf_w = prow.get('track_crossfade_width_bins', np.nan)
                code = f'MUX {a_s}>{b_s} xf{int(xf_w) if _subfn_finite(xf_w) else "?"}'
            elif pheno == ContextSwitchPhenotype.multi_switch.value:
                code = f"MULTI n{int(prow.get('track_n_switches', 0) or 0)}"
            else:
                code = cls.PHENOTYPE_CODES.get(pheno, pheno)
            gates = ('S+' if bool(prow.get(f'{TrajLikeMethod.spatial_pli.value}_traj_gate_pass', False)) else 'S-') + ('F+' if bool(prow.get(f'{TrajLikeMethod.flow.value}_traj_gate_pass', False)) else 'F-')
            marg_conc = bool(prow.get('track_has_edge_dwell', False))
            one_d_conc = bool(prow.get(f'{TrajLikeMethod.spatial_pli.value}_1d_concurrent', False)) or bool(prow.get(f'{TrajLikeMethod.flow.value}_1d_concurrent', False))
            conc = 'M+1D' if (marg_conc and one_d_conc) else ('M' if marg_conc else ('1D' if one_d_conc else ''))
            return f'{code} | {gates}' + (f' | {conc}' if conc else '')

        def _subfn_draw_extra_rows(extra_axes, ax_marg, col0: int, col1: int, epoch_idxs: List[int], epoch_col0s: List[int], epoch_col1s: List[int], is_first_chunk: bool, is_last_chunk: bool) -> None:
            ax_track, ax_dir, ax_pheno = extra_axes[0], extra_axes[1], extra_axes[2]
            for ax in (ax_track, ax_dir, ax_pheno):
                ax.set_facecolor('white')
                ax.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            ## END for ax in (ax_track, ax_dir, ax_pheno)...

            for ax, th in ((ax_track, th_track), (ax_dir, th_dir)):
                ax.set_ylim(0.0, 1.0)
                for y_v, ls in ((float(th['th_hi']), '--'), (1.0 - float(th['th_hi']), '--'), (float(th['th_lo']), ':'), (1.0 - float(th['th_lo']), ':')):
                    ax.axhline(y_v, color='#555555', linewidth=0.6, linestyle=ls, zorder=3.0)
                ## END for y_v, ls in (...)...
                ax.axhline(0.5, color='#999999', linewidth=0.4, zorder=3.0)
            ## END for ax, th in ((ax_track, th_track), (ax_dir, th_dir))...

            ax_pheno.set_ylim(0.0, 1.0)
            for ei, ec0, ec1 in zip(epoch_idxs, epoch_col0s, epoch_col1s):
                if (ec1 <= col0) or (ec0 >= col1):
                    continue
                x_off = float(ec0 - col0)
                width = int(ec1 - ec0)
                prow = pheno_by_epoch.get(int(ei), None)
                ep_runs = runs_by_epoch.get(int(ei), None)
                series = series_by_epoch.get(int(ei), None)
                committed_track = np.full((width,), '', dtype=object)
                if ep_runs is not None:
                    for _, run in ep_runs.iterrows():
                        sb, eb = int(run['start_bin']), int(run['end_bin'])
                        if sb >= width:
                            continue
                        eb = min(eb, width - 1)
                        sym = str(run['symbol'])
                        is_track = (str(run['level']) == 'track')
                        ax = ax_track if is_track else ax_dir
                        color = (cls.TRACK_SYMBOL_COLORS if is_track else cls.DIR_SYMBOL_COLORS).get(sym, '#bdbdbd')
                        hatch = None
                        if is_track and (sym in ('A', 'B')):
                            committed_track[sb:eb + 1] = 'Long' if (sym == 'A') else 'Short'
                        if is_track and (sym == 'X') and (prow is not None):
                            if bool(prow.get('track_has_edge_dwell', False)) and _subfn_finite(prow.get('track_edge_dwell_start_bin')) and (sb == int(prow['track_edge_dwell_start_bin'])):
                                color = cls.EDGE_DWELL_COLOR
                            elif (str(prow.get('track_phenotype')) == ContextSwitchPhenotype.multiplex_crossfade.value) and _subfn_finite(prow.get('track_constA_end_bin')) and (sb == int(prow['track_constA_end_bin']) + 1):
                                hatch = '////'
                        ax.axvspan(x_off + sb, x_off + eb + 1, facecolor=color, alpha=0.35, hatch=hatch, edgecolor='#666666' if hatch else 'none', linewidth=0.0, zorder=1.0)
                    ## END for _, run in ep_runs.iterrows()...

                if series is not None:
                    r_tr = np.asarray(series['r_track'], dtype=float)[:width]
                    if len(r_tr) > 0:
                        xs = x_off + np.arange(len(r_tr) + 1, dtype=float)
                        ax_track.step(xs, np.append(r_tr, r_tr[-1]), where='post', color='black', linewidth=0.8, zorder=5.0)
                        d_long = np.asarray(series['d_long'], dtype=float)[:len(r_tr)]
                        d_short = np.asarray(series['d_short'], dtype=float)[:len(r_tr)]
                        ct = committed_track[:len(r_tr)]
                        d_comb = np.where(ct == 'Long', d_long, np.where(ct == 'Short', d_short, np.nan))
                        ax_dir.step(xs, np.append(d_comb, d_comb[-1]), where='post', color='black', linewidth=0.8, zorder=5.0)
                if prow is not None:
                    pheno = str(prow.get('track_phenotype', ''))
                    ax_pheno.axvspan(x_off, x_off + width, facecolor=cls.PHENOTYPE_COLORS.get(pheno, '#e0e0e0'), alpha=0.85, edgecolor='white', linewidth=0.6, zorder=1.0)
                    ax_pheno.text(x_off + 0.5 * width, 0.5, _subfn_phenotype_label(prow), rotation=90, ha='center', va='center', fontsize=5.5, color='black', clip_on=True, zorder=5.0)
                    if ax_marg is not None:
                        for prefix in ('constA', 'constB'):
                            s_v, e_v, sym_v = prow.get(f'track_{prefix}_start_bin'), prow.get(f'track_{prefix}_end_bin'), str(prow.get(f'track_{prefix}_symbol'))
                            if _subfn_finite(s_v) and _subfn_finite(e_v):
                                ax_marg.add_patch(Rectangle((x_off + float(s_v), 0.04), float(e_v) - float(s_v) + 1.0, 3.92, fill=False, edgecolor=cls.TRACK_SYMBOL_COLORS.get(sym_v, '#bdbdbd'), linewidth=1.4, zorder=30.0))
                        ## END for prefix in ('constA', 'constB')...
                        gap_v = prow.get('track_transition_gap_bins')
                        if _subfn_finite(gap_v) and (int(gap_v) > 0) and _subfn_finite(prow.get('track_constA_end_bin')):
                            xf_s = float(prow['track_constA_end_bin']) + 1.0
                            ax_marg.add_patch(Rectangle((x_off + xf_s, 0.04), float(gap_v), 3.92, fill=False, hatch='////', edgecolor='#ff006e', linewidth=0.8, zorder=31.0))
                        if bool(prow.get('track_has_edge_dwell', False)) and _subfn_finite(prow.get('track_edge_dwell_start_bin')):
                            dw_s, dw_e = float(prow['track_edge_dwell_start_bin']), float(prow['track_edge_dwell_end_bin'])
                            ax_marg.add_patch(Rectangle((x_off + dw_s, 0.04), dw_e - dw_s + 1.0, 3.92, fill=False, edgecolor=cls.EDGE_DWELL_COLOR, linewidth=1.6, linestyle='--', zorder=32.0))
            ## END for ei, ec0, ec1 in zip(epoch_idxs, epoch_col0s, epoch_col1s)...

            SpatialSubsequenceExtraction._style_export_chunk_axis(ax_track, is_first_chunk, is_last_chunk, ylabel='Track share\nP(Short)')
            SpatialSubsequenceExtraction._style_export_chunk_axis(ax_dir, is_first_chunk, is_last_chunk, ylabel='Dir share\nP(RL | track)')
            SpatialSubsequenceExtraction._style_export_chunk_axis(ax_pheno, is_first_chunk, is_last_chunk, ylabel='Phenotype', show_yticklabels=False)
            ax_pheno.set_yticks([])

        title = (f'Context-switch grammar overlay (Blues={traj_method} traj run, Reds=remainder; '
                 f"track th_hi/lo={float(th_track['th_hi']):.2f}/{float(th_track['th_lo']):.2f}, dir th_hi/lo={float(th_dir['th_hi']):.2f}/{float(th_dir['th_lo']):.2f}; "
                 'orange=Long, teal=Short, purple=edge dwell, hatched=crossfade)')
        return SpatialSubsequenceExtraction.save_full_timeline_dual_cmap_png(spatial_df=member_df, decoder_results=decoder_results, decoder_names=names, out_path=out_path, px_per_bin=int(px_per_bin), gap_bins=int(gap_bins), max_chunk_width_px=int(max_chunk_width_px), dpi=int(dpi),
                                                                             cmap_member='Blues', cmap_remainder='Reds', per_decoder_member_mask=True, title=title, t_delta=t_delta, parent_epoch_starts=parent_epoch_starts,
                                                                             pseudo2d_by_epoch=pseudo2d_by_epoch, context_marginals_by_epoch=list(per_event_context_marginals), figsize_height=float(figsize_height),
                                                                             extra_row_ratios=[1.0, 0.8, 1.6], extra_rows_draw_fn=_subfn_draw_extra_rows)
