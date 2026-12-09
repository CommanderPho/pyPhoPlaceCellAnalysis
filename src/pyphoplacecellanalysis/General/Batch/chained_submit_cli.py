"""Lightweight chained-submit `--status` / `--cancel` helpers (stdlib-only).

Importable before heavy Batch / Neuropy / matplotlib stacks so
`ipython ProcessBatchOutputs_*.ipy -- ... --status` can exit in ~1s instead of ~80s.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import List, Literal, Optional, Union


_DEFAULT_GEN_SCRIPTS_CANDIDATES: List[Path] = [
    Path('/scratch/kdiba_root/kdiba99/halechr/Data/Output/gen_scripts'),
    Path('/gpfs/accounts/kdiba_root/kdiba99/halechr/Data/Output/gen_scripts'),
    Path('/home/halechr/FastData/gen_scripts'),
    Path('/home/halechr/cloud/turbo/Data/Output/gen_scripts'),
    Path('/nfs/turbo/umms-kdiba/Data/Output/gen_scripts'),
    Path('K:/scratch/gen_scripts'),
    Path('output/gen_scripts'),
]


def resolve_default_scripts_output_path(extra_candidates: Optional[List[Union[str, Path]]] = None) -> Path:
    """Return first extant gen_scripts directory (scratch preferred on GL)."""
    candidates: List[Path] = []
    if extra_candidates:
        candidates.extend([Path(p).expanduser() for p in extra_candidates])
    ## END if extra_candidates...
    candidates.extend(_DEFAULT_GEN_SCRIPTS_CANDIDATES)
    for cand in candidates:
        try:
            resolved = cand.expanduser().resolve()
        except OSError:
            continue
        if resolved.exists() and resolved.is_dir():
            return resolved
        ## END if resolved.exists()...
    ## END for cand in candidates...
    raise FileNotFoundError(f'No extant gen_scripts directory among {[str(c) for c in candidates]}')


def parse_tbin_ms_token(s: Optional[Union[str, float, int]], default_s: float = 0.025) -> int:
    """Parse `--tbin` to integer milliseconds (0.025 / '25ms' -> 25)."""
    if s is None:
        return int(round(float(default_s) * 1000.0))
    if isinstance(s, (float, int)) and (not isinstance(s, bool)):
        return int(round(float(s) * 1000.0))
    raw: str = str(s).strip().lower()
    if not raw:
        return int(round(float(default_s) * 1000.0))
    if raw.endswith('ms'):
        return int(raw[:-2])
    return int(round(float(raw) * 1000.0))


def find_matching_chained_submit_scripts(scripts_output_path: Union[str, Path], host_suffix: str, job_suffix: str,
                                         batch_date_to_use: Optional[str] = None, extensions: Optional[List[str]] = None) -> List[Path]:
    """Find `submit_phase_chains_*` scripts whose name ends with `{host_suffix}{job_suffix}{ext}` (newest mtime first).

    When `batch_date_to_use` is set, prefer scripts whose sibling `.json` manifest has that `batch_date_to_use`;
    if none match the manifest filter, fall back to all name matches.
    """
    scripts_output_path = Path(scripts_output_path)
    if extensions is None:
        extensions = ['.sh', '.ps1']
    name_tail: str = f'{host_suffix}{job_suffix}'
    matches: List[Path] = []
    for ext in extensions:
        for path in scripts_output_path.glob(f'submit_phase_chains_*{ext}'):
            if path.name.endswith(f'{name_tail}{ext}'):
                matches.append(path)
            ## END if path.name.endswith...
        ## END for path in scripts_output_path.glob...
    ## END for ext in extensions...
    matches = sorted(matches, key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    if (batch_date_to_use is None) or (len(matches) == 0):
        return matches
    date_filtered: List[Path] = []
    for path in matches:
        manifest_path = path.with_suffix('.json')
        if not manifest_path.exists():
            continue
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                manifest = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if str(manifest.get('batch_date_to_use') or '') == str(batch_date_to_use):
            date_filtered.append(path)
        ## END if str(manifest.get...
    ## END for path in matches...
    return date_filtered if len(date_filtered) > 0 else matches


def run_matching_chained_submit_mode(scripts_output_path: Union[str, Path], host_suffix: str, job_suffix: str,
                                     mode: Literal['status', 'cancel'], batch_date_to_use: Optional[str] = None,
                                     execution_backend: Literal['slurm', 'bash', 'powershell'] = 'slurm',
                                     execute: bool = True) -> Optional[Path]:
    """Locate the newest matching chained submit script and print/run it with `--status` or `--cancel` (Slurm only).

    Always prints the copy-paste line (`Chain status: bash '...' --status`). When `execute=True` (default), also runs it.
    Returns the submit script path that was invoked, or None if none matched / mode unsupported for this backend.
    """
    if mode not in ('status', 'cancel'):
        raise ValueError(f"mode must be 'status' or 'cancel', got {mode!r}")
    matches = find_matching_chained_submit_scripts(scripts_output_path, host_suffix=host_suffix, job_suffix=job_suffix, batch_date_to_use=batch_date_to_use)
    if len(matches) == 0:
        print(f'No matching submit_phase_chains_* script under {scripts_output_path} for host_suffix={host_suffix!r} job_suffix={job_suffix!r}' + (f' batch_date_to_use={batch_date_to_use!r}' if batch_date_to_use else ''))
        print('Generate a chain first (same --computer / --tbin / job suffix), then re-run with --status / --cancel.')
        return None
    submit_path = matches[0]
    if len(matches) > 1:
        print(f'Found {len(matches)} matching submit scripts; using newest:')
        for i, path in enumerate(matches[:5]):
            print(f'  [{"*" if i == 0 else " "}] {path}')
        ## END for i, path in enumerate(matches[:5])...
        if len(matches) > 5:
            print(f'  ... and {len(matches) - 5} more')
    else:
        print(f'Matched submit script: {submit_path}')
    ## END if len(matches) > 1...

    # Prefer backend recorded in the sibling manifest when present:
    manifest_path = submit_path.with_suffix('.json')
    resolved_backend: str = execution_backend
    if manifest_path.exists():
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                manifest = json.load(f)
            resolved_backend = str(manifest.get('execution_backend') or execution_backend)
        except (OSError, json.JSONDecodeError) as e:
            print(f'WARN: could not read manifest {manifest_path} ({type(e).__name__}: {e}); using execution_backend={execution_backend!r}')
    ## END if manifest_path.exists()...

    if resolved_backend != 'slurm':
        print(f'--{mode} is only supported for Slurm chained submit scripts (this match has execution_backend={resolved_backend!r}).')
        print(f"  bash submit_phase_chains_<stamp>.sh --{mode}")
        return None

    shell_cmd: str = f"bash '{submit_path}' --{mode}"
    # Same copy-paste line the generate path prints after submit:
    if mode == 'status':
        print(f"Chain status: {shell_cmd}")
    else:
        print(f"Cancel remaining jobs: {shell_cmd}")
    ## END if mode == 'status'...

    if execute:
        print(f"Attempting to run (chained_{mode}): {shell_cmd}")
        try:
            result = subprocess.run(shell_cmd, shell=True, check=False)
            if result.returncode != 0:
                print(f'WARN: run failed (chained_{mode}) exit {result.returncode}; continuing.')
        except Exception as e:
            print(f'WARN: could not run (chained_{mode}) ({type(e).__name__}: {e}); continuing.')
    ## END if execute...
    return submit_path


def ipython_friendly_exit(code: int = 0) -> None:
    """Exit the process without IPython turning `SystemExit` into a traceback/UserWarning."""
    os._exit(int(code))
