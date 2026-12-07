import numpy as np

def serial(value):
    if isinstance(value, np.ndarray):
        return serial(value.tolist())
    if isinstance(value, dict):
        return {str(k): serial(v) for k, v in value.items() if not str(k).startswith('_')}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value

def merge_intervals(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if hi < lo: continue
        if out and lo <= out[-1][1] + 1e-8:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([float(lo), float(hi)])
    return out

def input_segment_ids(row, uv):
    """Respect explicitly declared observation gaps; never insert peak points."""
    if row.get('observation_segments') is not None:
        segments = [np.asarray(s, dtype=float).reshape(-1, 2)
                    for s in row['observation_segments'] if len(s)]
        flattened = np.concatenate(segments) if segments else np.empty((0, 2))
        if flattened.shape != uv.shape or not np.allclose(flattened, uv, rtol=0., atol=1e-7):
            raise ValueError('observation_segments must concatenate exactly to uv in source order')
        return np.concatenate([np.full(len(s), i, dtype=int) for i, s in enumerate(segments)])
    step = row.get('nominal_row_step_px')
    if step is not None:
        step = float(step)
        if not np.isfinite(step) or step <= 0: raise ValueError('Invalid nominal_row_step_px')
        return np.r_[0, np.cumsum(np.abs(np.diff(uv[:, 1])) > step*(1.+1e-6))].astype(int)
    # Native polyline detectors predict continuous curves between their anchors.
    # Missing-anchor adapters must explicitly declare their sampling grid/gaps.
    return np.zeros(len(uv), dtype=int)

def segment_ids_after_mask(segment_ids, mask):
    """ROI clipping or invalid projection cannot reconnect a removed anchor."""
    indices = np.flatnonzero(mask)
    if not len(indices): return np.empty(0, dtype=int)
    original = np.asarray(segment_ids)[indices]
    return np.r_[0, np.cumsum((np.diff(indices) > 1) | (np.diff(original) != 0))].astype(int)
