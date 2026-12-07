"""Width-free robust spline kernel retained from the frozen Dec05 estimator."""
from pathlib import Path
import hashlib
import numpy as np
from scipy.linalg import null_space

CONFIG = dict(knot_spacing_m=4., smoothing_weight=4., observation_sigma_m=.12,
 maximum_prediction_age_s=None,map_heading_limit_deg=15.,map_window_frames=12,
 association_gate_m=.65,minimum_current_left_m=.30,maximum_current_right_m=-.30,
 bootstrap_replicates=400,bootstrap_block_frames=2,seed=20261202,section_m=6.5,
 min_x_m=4.5,max_x_m=16.,innovation_gate_95_df2=5.991464547107979,
 cluster_distance_m=.27,cluster_slope_gate=.2,min_variants=2,
 pair_width_bounds_m=[2.65,4.25],pair_max_abs_centre_m=1.65,pair_slope_gate=.2)
GRID = np.linspace(4.5,15.,43)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def plain(obj):
    if isinstance(obj, dict): return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray): return plain(obj.tolist())
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.bool_): return bool(obj)
    return obj

def basis(x, knots):
    """Unchanged Catmull--Rom basis from gated_memory.py."""
    x = np.asarray(x); h = knots[1] - knots[0]
    j = np.floor((x - knots[0]) / h).astype(int)
    j = np.clip(j, 1, len(knots) - 3); t = (x - knots[j]) / h
    vals = .5 * np.column_stack((-t + 2*t*t - t**3, 2 - 5*t*t + 3*t**3,
                                 t + 4*t*t - 3*t**3, -t*t + t**3))
    out = np.zeros((len(x), len(knots)))
    for i in range(4): out[np.arange(len(x)), j+i-1] = vals[:, i]
    return out

def knot_vector(xmin, xmax, cfg=CONFIG):
    h = cfg['knot_spacing_m']
    k = np.arange(np.floor(xmin/h)*h-h, np.ceil(xmax/h)*h+2.01*h, h)
    if len(k) < 6: k = np.arange(k[0], k[0]+6*h, h)
    return k

def polynomial_matrix(x, centre):
    d = np.asarray(x) - centre
    return np.column_stack((np.ones(len(d)), d, .5*d*d))

def constrained_solve(H, rhs, C=None, target=None):
    """Gaussian MAP with exact constraints for zero-variance prior components."""
    n = len(rhs)
    if C is None or not len(C):
        cov = np.linalg.inv(H)
        return cov @ rhs, (cov+cov.T)/2
    beta0 = np.linalg.lstsq(C, target, rcond=None)[0]
    N = null_space(C)
    cov_sub = np.linalg.inv(N.T @ H @ N)
    beta = beta0 + N @ (cov_sub @ (N.T @ (rhs-H@beta0)))
    cov = N @ cov_sub @ N.T
    return beta, (cov+cov.T)/2

def fit_spline(records, cfg=CONFIG, prior=None, knots=None, support=None):
    """Original weighted Huber fit; a single marking, no side or width column.

    Every curve's anchor weights sum to its score / number of TTA variants.
    The optional Gaussian factor constrains only the local quadratic projection
    of the spline; the remaining spline shape retains the original D2 penalty.
    The posterior is not supplied as an additional prior during window refits.
    """
    if records:
        xyz = np.concatenate([r['xyz'] for r in records])
        wt = np.concatenate([np.full(len(r['xyz']), r['weight']/len(r['xyz'])) for r in records])
    else:
        xyz = np.empty((0, 3)); wt = np.empty(0)
    if support is None:
        if not records: raise ValueError('No support for fit')
        support = [float(xyz[:, 0].min()), float(xyz[:, 0].max())]
    if knots is None: knots = knot_vector(*support, cfg)
    n = len(knots); X = basis(xyz[:, 0], knots)
    D = np.diff(np.eye(n), n=2, axis=0)
    reg = cfg['smoothing_weight'] * D.T @ D + np.eye(n)*1e-7
    factor_precision = np.zeros((n,n)); factor_rhs = np.zeros(n)
    C = None; target = None
    if prior is not None:
        L, m, P = prior['L'], prior['mean'], prior['cov']
        ev, V = np.linalg.eigh((P+P.T)/2)
        positive = ev > max(1e-14, ev.max()*1e-9)
        precision = (V[:,positive] / ev[positive]) @ V[:,positive].T
        factor_precision = L.T @ precision @ L
        factor_rhs = L.T @ precision @ m
        if (~positive).any():
            C = V[:,~positive].T @ L; target = V[:,~positive].T @ m
    w0 = wt / cfg['observation_sigma_m']**2
    weights = w0.copy(); beta = np.zeros(n)
    for _ in range(10):
        H = X.T @ (weights[:,None]*X) + reg + factor_precision
        rhs = X.T @ (weights*xyz[:,1]) + factor_rhs
        update, cov = constrained_solve(H, rhs, C, target)
        residual = xyz[:,1] - X @ update
        if len(residual):
            scale = max(.03, 1.4826*np.median(abs(residual-np.median(residual))))
            weights = w0*np.minimum(1., 1.345*scale/np.maximum(abs(residual),1e-10))
        if np.max(abs(update-beta)) < 1e-5:
            beta = update; break
        beta = update
    rmse = float(np.sqrt(np.average((xyz[:,1]-X@beta)**2, weights=wt))) if len(wt) else 0.
    return dict(knots=knots, beta=beta, cov=cov, xmin=support[0], xmax=support[1],
                residual=rmse, prior_factor_count=int(prior is not None),
                observation_ids=[r['observation_id'] for r in records],
                frame_weight_sums={int(f): sum(r['weight'] for r in records if r['frame']==f)
                                  for f in sorted(set(r['frame'] for r in records))})
