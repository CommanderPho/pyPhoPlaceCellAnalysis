"""Lightweight decoding time-bin filename helpers.

Kept separate from NeuropyPipeline so batch script generation can parse `--tbin`
without importing the Qt / Computation / Display pipeline stack.
"""
import re
from typing import Optional, Union

from pyphocorehelpers.function_helpers import function_attributes


@function_attributes(short_name=None, tags=['filename', 'tbin', 'time_bin_size'], input_requires=[], output_provides=[], uses=[], used_by=['_get_custom_filenames_from_computation_metadata', 'global_computation_results_pickle_path'], creation_date='2026-10-21 12:55', related_items=[])
def build_decoding_time_bin_size_filename_suffix(laps_decoding_time_bin_size: Optional[float] = None, ripple_decoding_time_bin_size: Optional[float] = None) -> str:
    """ Filename fragment for decoding time_bin_size: '-tbin_25ms' or '-tbin_laps25ms_ripple75ms'.

    0.025 -> '25ms'; 0.075 -> '75ms'; 0.250 -> '250ms'
    """
    def _format_ms_token(time_bin_size: Optional[float]) -> str:
        if time_bin_size is None:
            return ''
        ms: int = int(round(float(time_bin_size) * 1000.0))
        return f"{ms}ms"

    laps_token: str = _format_ms_token(laps_decoding_time_bin_size)
    ripple_token: str = _format_ms_token(ripple_decoding_time_bin_size)
    if (not laps_token) and (not ripple_token):
        return ''
    if laps_token and ripple_token:
        if laps_token == ripple_token:
            return f"-tbin_{laps_token}"
        return f"-tbin_laps{laps_token}_ripple{ripple_token}"
    token: str = laps_token or ripple_token
    return f"-tbin_{token}"


@function_attributes(short_name=None, tags=['filename', 'tbin', 'time_bin_size', 'parse'], input_requires=[], output_provides=[], uses=[], used_by=['try_convert_to_float'], creation_date='2026-10-21 12:55', related_items=[])
def parse_decoding_time_bin_size_str(s: Optional[Union[str, float, int]]) -> Optional[float]:
    """ Parse a decoding time_bin_size from filename tokens.

    Accepts: 0.025, '0.025', '25ms', 'tbin-0.025', 'tbin_25ms', '-tbin_25ms', '_tbin-0.025'.
    For combined tokens like 'laps25ms_ripple75ms', returns the ripple value.
    """
    if s is None:
        return None
    if isinstance(s, (float, int)) and (not isinstance(s, bool)):
        return float(s)
    raw: str = str(s).strip()
    if not raw:
        return None
    text: str = raw
    lowered: str = text.lower()
    for prefix in ('-tbin_', '-tbin-', '_tbin_', '_tbin-', 'tbin_', 'tbin-'):
        if lowered.startswith(prefix):
            text = text[len(prefix):]
            lowered = text.lower()
            break
    ## END for prefix in ('-tbin_', '-tbin-', '_tbin_', '_tbin-', 'tbin_', 'tbin-')...

    if ('laps' in lowered) and ('ripple' in lowered):
        ripple_match = re.search(r'ripple(\d+)ms', lowered)
        if ripple_match is not None:
            return float(int(ripple_match.group(1))) / 1000.0
        return None
    if lowered.endswith('ms'):
        num_str: str = lowered[:-2]
        try:
            return float(int(round(float(num_str)))) / 1000.0
        except ValueError:
            return None
    try:
        return float(text)
    except ValueError:
        return None
