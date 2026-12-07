"""Snow-only position/slope measurements, one TTA cluster per frame.

No clear-reference or evaluation data are loaded. No side/width/candidate is
chosen against a target. Short supported fragments are first-order measurements.
"""
from pathlib import Path
import argparse,json,hashlib,sys
from collections import defaultdict,Counter
import numpy as np

HERE=None
REPO=None
from codes.geometry import Geometry,transform_points,novatel_rotation

CFG=dict(cluster_distance_m=.27,cluster_slope_gate=.2,min_variants=2,
         bootstrap_replicates=100,seed=2026120409,min_numerical_s_span_m=1e-6,
         physical_roi=dict(x_min=4.5,x_max=16.,max_abs_y=7.))


def plain(v):
    if isinstance(v,np.ndarray):return plain(v.tolist())
    if isinstance(v,dict):return {str(k):plain(x) for k,x in v.items() if not str(k).startswith('_')}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    if isinstance(v,(np.integer,)):return int(v)
    if isinstance(v,(np.bool_,)):return bool(v)
    if isinstance(v,(np.floating,float)):
        if not np.isfinite(v):raise ValueError('Nonfinite output is not an observation')
        return float(v)
    return v


def intersections(a,b):
    out=[]
    for x0,x1 in a:
        for y0,y1 in b:
            lo,hi=max(x0,y0),min(x1,y1)
            if hi-lo>CFG['min_numerical_s_span_m']:out.append([lo,hi])
    return out


def robust_line(s,y,mid):
    s=np.asarray(s,float);y=np.asarray(y,float)
    if len(s)<2 or np.ptp(s)<CFG['min_numerical_s_span_m']:raise ValueError('nonidentifiable_station_span')
    X=np.column_stack((np.ones(len(s)),s-mid));w=np.ones(len(s))/len(s)
    beta=np.linalg.lstsq(X,y,rcond=None)[0]
    for _ in range(20):
        r=y-X@beta;scale=max(1e-6,1.4826*np.median(abs(r-np.median(r))))
        rw=np.minimum(1.,1.345*scale/np.maximum(abs(r),1e-12));w=rw/rw.sum()
        new=np.linalg.lstsq(X*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0]
        if np.max(abs(new-beta))<1e-9:beta=new;break
        beta=new
    residual=y-X@beta;variance=float(np.sum(w*residual**2))
    if len(s)>2:variance*=len(s)/(len(s)-2)
    information=X.T@(w[:,None]*X)
    # W sums to one. This is one correlated curve's residual sensitivity,
    # not an anchor-count-reduced standard error of an independent-point mean.
    residual_cov=variance*np.linalg.pinv(information)
    return beta,residual_cov,float(np.sqrt(np.sum(w*residual**2)))


def at(record,mid):
    return np.array([record['_beta'][0]+record['_beta'][1]*(mid-record['_mid']),record['_beta'][1]])


def representatives(group):
    best={}
    for r in group:
        v=r['variant']
        if v not in best or r['score']>best[v]['score']:best[v]=r
    return [best[v] for v in sorted(best)]


def compatible(a,b):
    overlaps=intersections(a['world_support_intervals_m'],b['world_support_intervals_m'])
    if not overlaps:return None
    lo,hi=max(overlaps,key=lambda z:z[1]-z[0]);xx=np.linspace(lo,hi,9)
    aa=a['_beta'][0]+a['_beta'][1]*(xx-a['_mid'])
    bb=b['_beta'][0]+b['_beta'][1]*(xx-b['_mid'])
    distance=float(np.median(abs(aa-bb)));slope=abs(a['_beta'][1]-b['_beta'][1])
    if distance>=CFG['cluster_distance_m'] or slope>=CFG['cluster_slope_gate']:return None
    return distance+.5*slope


def psd(matrix,name):
    matrix=np.asarray(matrix,float);matrix=(matrix+matrix.T)/2
    if not np.isfinite(matrix).all():raise ValueError(name+':nonfinite')
    eigen,vectors=np.linalg.eigh(matrix)
    if eigen.min() < -1e-10*max(1.,np.trace(matrix)):
        raise ValueError(name+':negative_eigenvalue')
    return vectors@np.diag(np.maximum(eigen,0.))@vectors.T


def make_measurement(group,frame,cid,g,origin,axes,draw_count):
    reps=representatives(group)
    if len(reps)<CFG['min_variants']:return None,'fewer_than_two_variants'
    common=[list(p) for p in reps[0]['world_support_intervals_m']]
    for r in reps[1:]:common=intersections(common,r['world_support_intervals_m'])
    if not common:return None,'no_common_observed_station_interval'
    lo,hi=max(common,key=lambda z:z[1]-z[0]);mid=(lo+hi)/2
    parameters=[];residual_covs=[];rmses=[]
    for r in reps:
        beta,cov,rmse=robust_line(r['world_s_m'],r['world_y_m'],mid)
        parameters.append(beta);residual_covs.append(psd(cov,'residual'));rmses.append(rmse)
    parameters=np.asarray(parameters);centre=np.median(parameters,axis=0)
    R_tta=psd(np.cov(parameters,rowvar=False,ddof=1),'tta')
    R_residual=psd(np.mean(residual_covs,axis=0),'residual_mixture')
    mean_parameters=parameters.mean(axis=0)
    # Uniform TTA draws corrected to the sample covariance, never covariance/n.
    tta_scale=np.sqrt(len(reps)/(len(reps)-1))
    rng=np.random.default_rng(CFG['seed']+frame*100003+cid)
    i=g.frame_index(frame);T_imu_lidar=np.linalg.inv(g.calibration.T_lidar_imu)
    coeff=np.array(reps[0]['plane_coefficients']);coeff_cov=np.array(reps[0]['plane_coefficient_covariance'])
    geom_deltas=[];combined=[];skips=Counter()
    for _ in range(draw_count):
        j=int(rng.integers(len(reps)));r=reps[j]
        sampled_plane=rng.multivariate_normal(coeff,coeff_cov)
        vector=np.array([-sampled_plane[0],-sampled_plane[1],1.,-sampled_plane[2]])
        xyz=g.pixel_to_ground(np.asarray(r['uv']),vector)
        valid=np.isfinite(xyz).all(1)&(xyz[:,0]>=4.5)&(xyz[:,0]<=16.)&(abs(xyz[:,1])<7.)
        if valid.sum()<2:skips['fewer_than_two_projected_points']+=1;continue
        T=g.poses_world_imu[i].copy()
        T[:3,3]+=rng.normal(0.,g.pose_std['position_enu_std_m'][i])
        T[:3,:3]=novatel_rotation(g.novatel[i,7:10]+rng.normal(0.,g.pose_std['roll_pitch_azimuth_std_deg'][i]))
        T=T@T_imu_lidar
        sy=(transform_points(xyz,T)[:,:2]-origin)@axes
        kept=np.flatnonzero(valid);ids=np.asarray(r['segment_ids'])[kept]
        breaks=np.r_[0,np.cumsum((np.diff(kept)>1)|(np.diff(ids)!=0))]
        local=sy[valid];supported=False
        for segment in np.unique(breaks):
            points=local[breaks==segment]
            if len(points)>=2 and points[:,0].min()<=mid<=points[:,0].max():supported=True;break
        if not supported:skips['mid_outside_perturbed_actual_support']+=1;continue
        try:sampled,_,_=robust_line(local[:,0],local[:,1],mid)
        except ValueError:skips['nonidentifiable_station_span']+=1;continue
        delta_geometry=sampled-parameters[j]
        delta_residual=rng.multivariate_normal(np.zeros(2),residual_covs[j])
        delta_tta=tta_scale*(parameters[j]-mean_parameters)
        geom_deltas.append(delta_geometry)
        combined.append(centre+delta_geometry+delta_residual+delta_tta)
    if len(combined)<max(20,draw_count//2):return None,'insufficient_supported_bootstrap_draws'
    combined=np.asarray(combined);geom_deltas=np.asarray(geom_deltas)
    R_geometry=psd(np.cov(geom_deltas,rowvar=False,ddof=1),'geometry_pose')
    R=psd(np.cov(combined,rowvar=False,ddof=1),'combined_bootstrap')
    eig=np.linalg.eigvalsh(R);trace=float(np.trace(R))
    if not trace>0 or not np.isfinite(trace):return None,'nonpositive_or_nonfinite_covariance_trace'
    measurement=dict(frame=frame,time_s=reps[0]['time_s'],cluster_id=f'{frame:03d}_{cid:03d}',
        s_mid=float(mid),z=centre,R=R,variants=[r['variant'] for r in reps],
        source_observation_ids=[r['observation_id'] for r in reps],
        all_member_observation_ids=[r['observation_id'] for r in group],
        scores=[r['score'] for r in reps],support_intervals_m=common,
        measurement_order=['road_lateral_position_m','dy_ds_slope'],
        heading_rad=float(np.arctan(centre[1])),
        R_components=dict(tta_sample_covariance=R_tta,residual_mixture_covariance=R_residual,
                          geometry_pose_bootstrap_covariance=R_geometry,
                          additive_covariance_diagnostic=R_tta+R_residual+R_geometry),
        bootstrap_replicates_requested=draw_count,bootstrap_valid=len(combined),bootstrap_skips=dict(skips),
        diagnostics=dict(eigenvalues=eig,trace=trace,symmetry_error=float(np.max(abs(R-R.T))),
            variant_fit_rmse_m=rmses,variant_parameter_estimates=parameters,
            bootstrap_mean_minus_nominal=np.mean(combined,axis=0)-centre,
            minimum_source_x_span_m=min(r['observed_x_span_m'] for r in reps),
            numerical_common_station_span_m=float(hi-lo)),
        source_kind='same_frame_TTA_cluster_position_and_slope',
        evidence_group=f'frame:{frame}',candidate_semantics='unverified_network_marking_candidate',
        no_curvature_parameter=True,no_extrapolation=True,clear_reference_used=False,
        _draws=combined)
    return measurement,None


def build(repo, output, draw_count=100):
    global REPO,HERE
    REPO=Path(repo);HERE=Path(output)
    CFG['bootstrap_replicates']=draw_count
    data=defaultdict(list);source=HERE/'all_raw_observations.jsonl'
    meta=json.loads((HERE/'manifest.json').read_text());origin=np.array(meta['road_origin_xy_m']);axes=np.array(meta['road_axes'])
    rejected=[]
    for r in map(json.loads,source.read_text().splitlines()):
        spans=r['world_support_intervals_m']
        lo,hi=max(spans,key=lambda z:z[1]-z[0]);mid=(lo+hi)/2
        try:beta,_,_=robust_line(r['world_s_m'],r['world_y_m'],mid)
        except ValueError:
            rejected.append(dict(frame=r['frame'],source_observation_ids=[r['observation_id']],reason='nonidentifiable_station_span'));continue
        r['_beta']=beta;r['_mid']=mid;data[r['frame']].append(r)
    g=Geometry(REPO/'datas/cadc');frames=[];draws={};measurements=[]
    with (HERE/'clusters.jsonl').open('w',encoding='utf8') as stream:
        for frame in range(100):
            groups=[]
            # Confidence orders greedy grouping only; it never picks a lane side.
            for r in sorted(data[frame],key=lambda r:-r['score']):
                choices=[]
                for k,group in enumerate(groups):
                    distances=[compatible(r,q) for q in representatives(group)]
                    if distances and all(x is not None for x in distances):
                        choices.append((float(np.median(distances)),k))
                if choices:groups[min(choices)[1]].append(r)
                else:groups.append([r])
            ids=[]
            for cid,group in enumerate(groups):
                result,reason=make_measurement(group,frame,cid,g,origin,axes,draw_count)
                if result is None:
                    rejected.append(dict(frame=frame,cluster_id=f'{frame:03d}_{cid:03d}',
                        source_observation_ids=[r['observation_id'] for r in group],reason=reason));continue
                draws[result['cluster_id']]=result.pop('_draws')
                measurements.append(result);ids.append(result['cluster_id'])
                stream.write(json.dumps(plain(result),allow_nan=False)+'\n')
            frames.append(dict(frame=frame,raw_observations=len(data[frame]),groups=len(groups),
                               measurement_clusters=len(ids),cluster_ids=ids))
            stream.flush()
            if frame%10==0:print(f'frame {frame}: {len(groups)} raw groups -> {len(ids)} position/slope clusters',flush=True)
    traces=[r['diagnostics']['trace'] for r in measurements]
    eigs=[min(r['diagnostics']['eigenvalues']) for r in measurements]
    report=dict(passed=bool(all(x>=-1e-12 for x in eigs) and all(np.isfinite(traces)) and all(x>0 for x in traces)),
        frames=100,measurement_clusters=len(measurements),frames_with_clusters=sum(bool(r['measurement_clusters']) for r in frames),
        min_eigenvalue=min(eigs) if eigs else None,trace_quantiles=np.quantile(traces,[0,.25,.5,.75,1]) if traces else [],
        covariance_symmetry_max=max(r['diagnostics']['symmetry_error'] for r in measurements) if measurements else 0,
        bootstrap_valid_min=min(r['bootstrap_valid'] for r in measurements) if measurements else 0,
        rejection_reasons=dict(Counter(r['reason'] for r in rejected)),
        frame9_clusters=[r for r in measurements if r['frame']==9],config=CFG,
        input_file=str(source),input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        no_clear_reference_read=True,no_test_driven_selection=True,no_fixed_side_selection=True,
        covariance_definition='Sample covariance of combined TTA + correlated-curve residual + plane/absolute-pose perturbation draws. TTA spread is not divided by variant count.',
        residual_definition='rmse_squared * inverse(X.T W X), with W normalized to total 1 within a curve; mixture over variants, not covariance of their independent mean.',
        time_correlation='One cluster is one frame-level candidate measurement. TTA/anchors are correlated. Consecutive frames may share detector bias, static scene and pose error; cross-time covariance is unavailable and not estimated.',
        uncertainty_limits='Conditional on ground-plane fit, fixed road axes and candidate association. Semantic bias, extrinsic calibration error and cross-frame/global map alignment are not validated by this covariance.')
    assert report['passed']
    for filename,value in [('clusters_frame_index.json',frames),('clusters_rejected.json',rejected),('clusters_audit.json',report)]:
        (HERE/filename).write_text(json.dumps(plain(value),ensure_ascii=False,indent=2),encoding='utf8')
    np.savez_compressed(HERE/'clusters_bootstrap.npz',**draws)
    print(json.dumps(plain({k:v for k,v in report.items() if k!='frame9_clusters'}),ensure_ascii=False,indent=2))


