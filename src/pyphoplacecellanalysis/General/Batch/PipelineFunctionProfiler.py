import json
import os
import sys
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import pandas as pd

from pyphocorehelpers.function_helpers import function_attributes
from pyphocorehelpers.print_helpers import get_now_rounded_time_str


_ACTIVE_PROFILER: ContextVar[Optional["PipelineFunctionProfiler"]] = ContextVar('pipeline_function_profiler', default=None)
_CURRENT_FILTER_NAME: ContextVar[Optional[str]] = ContextVar('pipeline_function_profiler_filter_name', default=None)


class PipelineFunctionProfiler:
    """Process-local wall-clock profiler for pipeline function grain (load/filter/computation/completion).

    Profiling I/O never raises into the pipeline. If no profiler is active, hooks are no-ops.
    Timings are written to JSON/CSV files only; nothing is printed per function because batch stdout/stderr are captured.
    """

    PROFILE_DIRNAME: str = 'pipeline_profiling'
    DATA_IDENTIFIER_STR: str = '(pipeline_profiling)'
    FLUSH_EVERY_N_RECORDS: int = 8
    _warned_messages = set()


    def __init__(self, run_params: Optional[Dict[str, Any]] = None, output_dirs: Optional[List[Path]] = None):
        self.run_params: Dict[str, Any] = dict(run_params or {})
        self.output_dirs: List[Path] = []
        self.records: List[Dict[str, Any]] = []
        self.written_paths: List[Path] = []
        self._lock = threading.Lock()
        self._token = None
        self._output_stems_by_dir: Dict[str, str] = {}
        for a_dir in (output_dirs or []):
            self.add_output_dir(a_dir)
        ## END for a_dir in (output_dirs or [])...


    @classmethod
    def get_active(cls) -> Optional["PipelineFunctionProfiler"]:
        try:
            return _ACTIVE_PROFILER.get()
        except Exception:
            return None


    @classmethod
    def get_current_filter_name(cls) -> Optional[str]:
        try:
            return _CURRENT_FILTER_NAME.get()
        except Exception:
            return None


    @classmethod
    def warn(cls, message: str) -> None:
        """Emit each distinct profiler warning at most once. Batch stdout/stderr are captured, so this must stay quiet."""
        try:
            if message in cls._warned_messages:
                return
            cls._warned_messages.add(message)
            print(f'WARN: PipelineFunctionProfiler: {message}')
        except Exception:
            pass


    @classmethod
    def json_safe(cls, value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, Path):
            return value.as_posix()
        if isinstance(value, datetime):
            return value.isoformat(timespec='seconds')
        if isinstance(value, dict):
            return {str(k): cls.json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set)):
            return [cls.json_safe(v) for v in value]
        try:
            return str(value)
        except Exception:
            return None


    @classmethod
    def sanitize_filename_part(cls, value: Any) -> str:
        text = '' if value is None else str(value)
        for a_bad in ['<', '>', ':', '"', '/', '\\', '|', '?', '*']:
            text = text.replace(a_bad, '_')
        ## END for a_bad in ['<', '>', ':', '"', '/', '\\', '|', '?', '*']...
        return text.strip() or 'unknown'


    @classmethod
    def infer_script_type(cls, script_path: Optional[Union[str, Path]] = None) -> str:
        try:
            path = Path(script_path) if script_path is not None else Path(sys.argv[0])
            stem = path.resolve().stem
            prefix = stem.split('_')[0]
            if prefix in ('run', 'figures'):
                return prefix
            return stem or 'run'
        except Exception:
            return 'run'


    @classmethod
    def infer_gen_scripts_dir(cls, existing_task_logger=None) -> Optional[Path]:
        try:
            if existing_task_logger is not None:
                for a_handler in (existing_task_logger.handlers or []):
                    base_filename = getattr(a_handler, 'baseFilename', None)
                    if base_filename:
                        return Path(base_filename).resolve().parent
                ## END for a_handler in (existing_task_logger.handlers or [])...
            if sys.argv and sys.argv[0]:
                script_path = Path(sys.argv[0]).resolve()
                if script_path.stem.split('_')[0] in ('run', 'figures') and script_path.parent.exists():
                    return script_path.parent
        except Exception as e:
            cls.warn(f'could not infer gen_scripts dir: {e}')
        return None


    @classmethod
    def extract_time_bin_params(cls, override_parameters_flat_keypaths_dict: Optional[Dict]=None, extra_dicts: Optional[Iterable[Dict]]=None) -> Dict[str, Any]:
        found: Dict[str, Any] = {}
        candidate_dicts: List[Dict] = []
        if override_parameters_flat_keypaths_dict:
            candidate_dicts.append(override_parameters_flat_keypaths_dict)
        for a_dict in (extra_dicts or []):
            if isinstance(a_dict, dict):
                candidate_dicts.append(a_dict)
                for a_val in a_dict.values():
                    if isinstance(a_val, dict):
                        candidate_dicts.append(a_val)
                    ## END if isinstance(a_val, dict)...
                ## END for a_val in a_dict.values()...
        ## END for a_dict in (extra_dicts or [])...

        key_aliases = {
            'time_bin_size': ('time_bin_size',),
            'laps_decoding_time_bin_size': ('laps_decoding_time_bin_size', 'laps_decoding_time_bin_size_override', 'active_laps_decoding_time_bin_size'),
            'ripple_decoding_time_bin_size': ('ripple_decoding_time_bin_size', 'ripple_decoding_time_bin_size_override', 'epochs_decoding_time_bin_size'),
            'num_shuffles': ('num_shuffles',),
            'minimum_inclusion_fr_Hz': ('minimum_inclusion_fr_Hz', 'rank_order_shuffle_analysis.minimum_inclusion_fr_Hz'),
            'included_qclu_values': ('included_qclu_values', 'rank_order_shuffle_analysis.included_qclu_values'),
        }
        for a_candidate in candidate_dicts:
            for out_key, aliases in key_aliases.items():
                if out_key in found:
                    continue
                for a_alias in aliases:
                    if a_alias in a_candidate and a_candidate[a_alias] is not None:
                        found[out_key] = a_candidate[a_alias]
                        break
                    ## END if a_alias in a_candidate and a_candidate[a_alias] is not None...
                ## END for a_alias in aliases...
            ## END for out_key, aliases in key_aliases.items()...
        ## END for a_candidate in candidate_dicts...
        return found


    @classmethod
    def build_run_params(cls, curr_session_context=None, curr_session_basedir=None, active_pickle_filename=None, override_parameters_flat_keypaths_dict=None, existing_task_logger=None, extra_params: Optional[Dict]=None) -> Dict[str, Any]:
        run_start_dt = datetime.now()
        try:
            rounded_stamp = get_now_rounded_time_str(rounded_minutes=5, time_separator='-')
        except Exception:
            rounded_stamp = run_start_dt.strftime('%Y-%m-%d_%I-%M%p')

        session_identifier = None
        try:
            if curr_session_context is not None:
                session_identifier = curr_session_context.get_description(separator='_', include_property_names=False)
        except Exception:
            session_identifier = str(curr_session_context) if curr_session_context is not None else None

        run_params: Dict[str, Any] = {
            'run_start_datetime': run_start_dt.isoformat(timespec='seconds'),
            'run_start_datetime_rounded_5min': rounded_stamp,
            'day_date': None,
            'BATCH_DATE_TO_USE': None,
            'session_context': str(curr_session_context) if curr_session_context is not None else None,
            'session_identifier': session_identifier,
            'session_basedir': Path(curr_session_basedir).as_posix() if curr_session_basedir is not None else None,
            'job_suffix': None,
            'curr_session_complete_identifier': None,
            'script_type': cls.infer_script_type(),
            'SLURM_JOB_ID': os.environ.get('SLURM_JOB_ID'),
            'active_pickle_filename': str(active_pickle_filename) if active_pickle_filename is not None else None,
            'time_bin_size': None,
            'laps_decoding_time_bin_size': None,
            'ripple_decoding_time_bin_size': None,
            'decoding_time_bin_filename_suffix': None,
            'override_custom_pickle_suffix': None,
            'num_shuffles': None,
            'minimum_inclusion_fr_Hz': None,
            'included_qclu_values': None,
        }
        run_params.update(cls.extract_time_bin_params(override_parameters_flat_keypaths_dict=override_parameters_flat_keypaths_dict))
        if extra_params:
            for k, v in extra_params.items():
                if v is not None:
                    run_params[k] = v
            ## END for k, v in extra_params.items()...
        if run_params.get('BATCH_DATE_TO_USE') and not run_params.get('day_date'):
            run_params['day_date'] = run_params['BATCH_DATE_TO_USE']
        return run_params


    @classmethod
    @function_attributes(short_name='start_for_batch_run', tags=['profiling', 'batch'], input_requires=[], output_provides=[], uses=[], used_by=['run_specific_batch'], creation_date='2026-12-23 14:50', related_items=[])
    def start_for_batch_run(cls, curr_session_context=None, curr_session_basedir=None, active_pickle_filename=None, override_parameters_flat_keypaths_dict=None, existing_task_logger=None, collected_outputs_path=None, extra_params: Optional[Dict]=None) -> Optional["PipelineFunctionProfiler"]:
        try:
            output_dirs: List[Path] = []
            gen_scripts_dir = cls.infer_gen_scripts_dir(existing_task_logger=existing_task_logger)
            if gen_scripts_dir is not None:
                output_dirs.append(gen_scripts_dir)
            if collected_outputs_path is not None:
                output_dirs.append(Path(collected_outputs_path).joinpath(cls.PROFILE_DIRNAME))
            run_params = cls.build_run_params(curr_session_context=curr_session_context, curr_session_basedir=curr_session_basedir, active_pickle_filename=active_pickle_filename, override_parameters_flat_keypaths_dict=override_parameters_flat_keypaths_dict, existing_task_logger=existing_task_logger, extra_params=extra_params)
            if not run_params.get('job_suffix'):
                try:
                    script_stem = Path(sys.argv[0]).resolve().stem if sys.argv and sys.argv[0] else ''
                    session_identifier = run_params.get('session_identifier') or ''
                    for a_prefix in ('run_', 'figures_'):
                        if script_stem.startswith(a_prefix):
                            remainder = script_stem[len(a_prefix):]
                            if session_identifier and remainder.startswith(str(session_identifier)):
                                inferred_suffix = remainder[len(str(session_identifier)):]
                                if inferred_suffix:
                                    run_params['job_suffix'] = inferred_suffix
                            break
                        ## END if script_stem.startswith(a_prefix)...
                    ## END for a_prefix in ('run_', 'figures_')...
                except Exception as e:
                    cls.warn(f'could not infer job_suffix from script name: {e}')
            profiler = cls(run_params=run_params, output_dirs=output_dirs)
            profiler._token = _ACTIVE_PROFILER.set(profiler)
            return profiler
        except Exception as e:
            cls.warn(f'start_for_batch_run failed: {e}')
            return None


    @classmethod
    def stop_active(cls) -> List[Path]:
        written_paths: List[Path] = []
        profiler = cls.get_active()
        try:
            if profiler is not None:
                written_paths = profiler.flush() or []
        except Exception as e:
            cls.warn(f'stop_active flush failed: {e}')
        try:
            if profiler is not None and profiler._token is not None:
                _ACTIVE_PROFILER.reset(profiler._token)
            else:
                _ACTIVE_PROFILER.set(None)
        except Exception as e:
            cls.warn(f'stop_active reset failed: {e}')
            try:
                _ACTIVE_PROFILER.set(None)
            except Exception:
                pass
        return written_paths


    @classmethod
    def update_run_params(cls, extra_params: Optional[Dict]=None, collected_outputs_path=None, output_dirs: Optional[Iterable]=None) -> None:
        profiler = cls.get_active()
        if profiler is None:
            return
        try:
            if extra_params:
                profiler.run_params.update({k: v for k, v in extra_params.items() if v is not None})
                if profiler.run_params.get('BATCH_DATE_TO_USE') and not profiler.run_params.get('day_date'):
                    profiler.run_params['day_date'] = profiler.run_params['BATCH_DATE_TO_USE']
            if collected_outputs_path is not None:
                profiler.add_output_dir(Path(collected_outputs_path).joinpath(cls.PROFILE_DIRNAME))
            for a_dir in (output_dirs or []):
                profiler.add_output_dir(a_dir)
            ## END for a_dir in (output_dirs or [])...
            profiler.flush()
        except Exception as e:
            cls.warn(f'update_run_params failed: {e}')


    @classmethod
    @contextmanager
    def timed(cls, kind: str, function_name: str, filter_name: Optional[str] = None):
        profiler = cls.get_active()
        if profiler is None:
            yield
            return
        t0 = time.perf_counter()
        start_dt = datetime.now()
        status = 'ok'
        try:
            yield
        except Exception:
            status = 'error'
            raise
        finally:
            try:
                profiler.record(kind=kind, function_name=function_name, start_datetime=start_dt, elapsed_s=(time.perf_counter() - t0), status=status, filter_name=filter_name if filter_name is not None else cls.get_current_filter_name())
                if (len(profiler.records) % cls.FLUSH_EVERY_N_RECORDS) == 0:
                    profiler.flush()
            except Exception as e:
                cls.warn(f'timed record failed: {e}')


    @classmethod
    def set_current_filter_name(cls, filter_name: Optional[str]) -> None:
        try:
            _CURRENT_FILTER_NAME.set(filter_name)
        except Exception as e:
            cls.warn(f'set_current_filter_name failed: {e}')


    @classmethod
    @contextmanager
    def filter_context(cls, filter_name: Optional[str]):
        token = None
        try:
            token = _CURRENT_FILTER_NAME.set(filter_name)
        except Exception as e:
            cls.warn(f'filter_context set failed: {e}')
        try:
            yield
        finally:
            try:
                if token is not None:
                    _CURRENT_FILTER_NAME.reset(token)
            except Exception as e:
                cls.warn(f'filter_context reset failed: {e}')


    @classmethod
    def register_written_paths(cls, curr_active_pipeline=None, result_handler=None) -> None:
        profiler = cls.get_active()
        if profiler is None:
            return
        try:
            for a_path in list(profiler.written_paths):
                if curr_active_pipeline is not None:
                    try:
                        curr_active_pipeline.register_output_file(output_path=a_path, output_metadata=dict(kind='pipeline_profiling'))
                    except Exception as e:
                        cls.warn(f'register_output_file failed for {a_path}: {e}')
                if result_handler is not None:
                    try:
                        if not hasattr(result_handler, 'session_run_output_paths') or result_handler.session_run_output_paths is None:
                            result_handler.session_run_output_paths = []
                        if a_path not in result_handler.session_run_output_paths:
                            result_handler.session_run_output_paths.append(a_path)
                    except Exception as e:
                        cls.warn(f'session_run_output_paths append failed for {a_path}: {e}')
            ## END for a_path in list(profiler.written_paths)...
        except Exception as e:
            cls.warn(f'register_written_paths failed: {e}')


    @classmethod
    @function_attributes(short_name='concat_profile_csvs', tags=['profiling', 'batch', 'collected_outputs'], input_requires=[], output_provides=[], uses=[], used_by=[], creation_date='2026-12-23 14:50', related_items=[])
    def concat_profile_csvs(cls, collected_outputs_path: Union[str, Path], sort_by: str = 'elapsed_s', ascending: bool = False) -> pd.DataFrame:
        """Load per-session profile CSVs from collected_outputs/pipeline_profiling and rank by elapsed_s."""
        profile_dir = Path(collected_outputs_path).joinpath(cls.PROFILE_DIRNAME)
        csv_paths = sorted(profile_dir.glob(f'*{cls.DATA_IDENTIFIER_STR}.csv')) if profile_dir.exists() else []
        frames: List[pd.DataFrame] = []
        for a_csv_path in csv_paths:
            try:
                frames.append(pd.read_csv(a_csv_path))
            except Exception as e:
                cls.warn(f'could not read profile CSV {a_csv_path}: {e}')
        ## END for a_csv_path in csv_paths...
        if not frames:
            return pd.DataFrame()
        out_df = pd.concat(frames, axis='index', ignore_index=True)
        if sort_by in out_df.columns:
            out_df = out_df.sort_values(by=sort_by, ascending=ascending, kind='mergesort').reset_index(drop=True)
        return out_df


    def add_output_dir(self, output_dir: Union[str, Path]) -> None:
        try:
            resolved = Path(output_dir)
            if resolved not in self.output_dirs:
                self.output_dirs.append(resolved)
        except Exception as e:
            self.warn(f'add_output_dir failed: {e}')


    def record(self, kind: str, function_name: str, start_datetime: datetime, elapsed_s: float, status: str, filter_name: Optional[str] = None) -> None:
        end_dt = datetime.now()
        row = {
            'kind': kind,
            'function_name': function_name,
            'filter_name': filter_name,
            'elapsed_s': float(elapsed_s),
            'start_datetime': start_datetime.isoformat(timespec='milliseconds'),
            'end_datetime': end_dt.isoformat(timespec='milliseconds'),
            'status': status,
        }
        for k, v in self.run_params.items():
            row[k] = self.json_safe(v)
        ## END for k, v in self.run_params.items()...
        with self._lock:
            self.records.append(row)


    def build_output_stem(self) -> str:
        rounded = self.sanitize_filename_part(self.run_params.get('run_start_datetime_rounded_5min') or 'unknown_start')
        session = self.sanitize_filename_part(self.run_params.get('session_identifier') or self.run_params.get('session_context') or 'unknown_session')
        job_suffix_raw = self.run_params.get('job_suffix') or ''
        script_type = self.sanitize_filename_part(self.run_params.get('script_type') or 'run')
        parts = [rounded, session]
        if job_suffix_raw:
            parts.append(self.sanitize_filename_part(job_suffix_raw))
        parts.append(script_type)
        slurm_job_id = self.run_params.get('SLURM_JOB_ID')
        if slurm_job_id:
            parts.append(f'slurm_{self.sanitize_filename_part(slurm_job_id)}')
        parts.append(self.DATA_IDENTIFIER_STR)
        return '-'.join([p for p in parts if p])


    def resolve_unique_stem(self, output_dir: Path) -> str:
        dir_key = str(output_dir)
        if dir_key in self._output_stems_by_dir:
            return self._output_stems_by_dir[dir_key]
        stem = self.build_output_stem()
        csv_path = output_dir.joinpath(f'{stem}.csv')
        json_path = output_dir.joinpath(f'{stem}.json')
        if (csv_path.exists() or json_path.exists()):
            exact_stamp = self.sanitize_filename_part(str(self.run_params.get('run_start_datetime') or datetime.now().isoformat(timespec='seconds')).replace(':', ''))
            stem = f'{stem}-{exact_stamp}'
        self._output_stems_by_dir[dir_key] = stem
        return stem


    def atomic_write_text(self, dest_path: Path, text: str) -> None:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.with_name(dest_path.name + f'.tmp.{os.getpid()}')
        with open(tmp_path, 'w', encoding='utf-8') as f:
            f.write(text)
        os.replace(tmp_path, dest_path)


    def flush(self) -> List[Path]:
        written: List[Path] = []
        try:
            with self._lock:
                records_snapshot = list(self.records)
                run_params_snapshot = dict(self.run_params)
                output_dirs_snapshot = list(self.output_dirs)
            payload = {
                'run_params': self.json_safe(run_params_snapshot),
                'records': self.json_safe(records_snapshot),
            }
            json_text = json.dumps(payload, indent=2)
            df = pd.DataFrame.from_records(records_snapshot) if records_snapshot else pd.DataFrame()
            csv_text = df.to_csv(index=False) if not df.empty else ''
            for a_dir in output_dirs_snapshot:
                try:
                    a_dir = Path(a_dir)
                    a_dir.mkdir(parents=True, exist_ok=True)
                    stem = self.resolve_unique_stem(a_dir)
                    json_path = a_dir.joinpath(f'{stem}.json')
                    csv_path = a_dir.joinpath(f'{stem}.csv')
                    self.atomic_write_text(json_path, json_text)
                    self.atomic_write_text(csv_path, csv_text)
                    written.extend([json_path, csv_path])
                except Exception as e:
                    self.warn(f'flush write failed for {a_dir}: {e}')
            ## END for a_dir in output_dirs_snapshot...
            with self._lock:
                for a_path in written:
                    if a_path not in self.written_paths:
                        self.written_paths.append(a_path)
                    ## END if a_path not in self.written_paths...
                ## END for a_path in written...
        except Exception as e:
            self.warn(f'flush failed: {e}')
        return written
