"""Causal, pose-compensated lane fitting and block-bootstrap uncertainty.

The detector supplies paint candidates, never tyre tracks extracted by intensity.
Width and smoothness are explicit priors; missing-side estimates are labelled.
Intervals describe sensitivity to available evidence, not validated ground truth.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .geometry import Geometry, transform_points

DEFAULTS = dict(section_m=6.5, min_x_m=4.5, max_x_m=16., window_frames=7,
                maximum_heading_difference_deg=12., association_gate_m=.65,
                lane_width_mean_m=3.375, lane_width_std_m=.15,
                lane_width_bounds_m=[2.9,4.0], bootstrap_replicates=200,
                bootstrap_block_frames=2, seed=20261201)

def design(x, side, section=6.5):
    q = np.asarray(x)-section
    return np.column_stack((np.ones(len(q)), q, q*q, .5*np.asarray(side)))

def robust_fit(records, cfg, width_prior=None):
    xyz = np.concatenate([r['xyz'] for r in records])
    side = np.concatenate([np.full(len(r['xyz']),r['side']) for r in records])
    weights = np.concatenate([np.full(len(r['xyz']),r['weight']/len(r['xyz'])) for r in records])
    X = design(xyz[:,0],side,cfg['section_m']); y = xyz[:,1]
    # Each polyline has total weight <=1: correlated anchors are not independent views.
    reg = np.diag([1.e-6, .03, 5., .25])
    prior = np.array([0.,0.,0.,cfg['lane_width_mean_m'] if width_prior is None else width_prior])
    beta = np.linalg.solve(X.T@(weights[:,None]*X)+reg, X.T@(weights*y)+reg@prior)
    for _ in range(12):
        residual = y-X@beta
        scale = max(.02,1.4826*np.median(np.abs(residual-np.median(residual))))
        robust = np.minimum(1.,1.345*scale/np.maximum(np.abs(residual),1.e-10))
        w = weights*robust
        update = np.linalg.solve(X.T@(w[:,None]*X)+reg,X.T@(w*y)+reg@prior)
        constrained_width = np.clip(update[3],*cfg['lane_width_bounds_m'])
        if constrained_width != update[3]:
            # Solve the remaining coefficients conditional on the active width bound.
            update[3] = constrained_width
            Z=X[:,:3]; rr=reg[:3,:3]
            update[:3]=np.linalg.solve(Z.T@(w[:,None]*Z)+rr,
                                      Z.T@(w*(y-X[:,3]*constrained_width)))
        if np.max(np.abs(update-beta)) < 1.e-6:
            beta = update
            break
        beta = update
    return beta, float(np.sqrt(np.average((y-X@beta)**2,weights=weights)))

def cluster_candidates(rows, ground, geometry, frame, cfg):
    candidates=[]
    for row in rows:
        xyz=geometry.pixel_to_ground(np.asarray(row['uv']),ground)
        use=(np.isfinite(xyz).all(1)&(xyz[:,0]>=cfg['min_x_m'])&
             (xyz[:,0]<=cfg['max_x_m'])&(np.abs(xyz[:,1])<7))
        xyz=xyz[use]
        if len(xyz)<4 or np.ptp(xyz[:,0])<2:
            continue
        coef=np.polyfit(xyz[:,0]-cfg['section_m'],xyz[:,1],1)
        # Permit at most 2m extrapolation to the common near-road section.
        if xyz[:,0].min()>cfg['section_m']+2 or abs(coef[0])>.65:
            continue
        candidates.append(dict(xyz=xyz,uv=np.asarray(row['uv'])[use],variant=row['variant'],score=row['score'],
                               y=float(coef[1]),slope=float(coef[0]),frame=frame))
    clusters=[]
    for row in sorted(candidates,key=lambda p:p['y']):
        group=next((g for g in clusters if abs(np.median([r['y'] for r in g])-row['y'])<.27),None)
        if group is None:
            clusters.append([row])
        else:
            group.append(row)
    output=[]
    for group in clusters:
        output.append(dict(rows=group,y=float(np.median([r['y'] for r in group])),
            slope=float(np.median([r['slope'] for r in group])),
            strength=float(np.mean([r['score'] for r in group]))*
                (.3+.7*len(set(r['variant'] for r in group))/6)))
    return output

def select_lanes(clusters,cfg,predicted=None):
    options=[]
    for left in clusters:
        for right in clusters:
            width=left['y']-right['y']; centre=(left['y']+right['y'])/2
            if not 2.65<width<4.25 or not right['y']<-.3 or not left['y']>.3:
                continue
            if abs(centre)>1.65 or abs(left['slope']-right['slope'])>.2:
                continue
            cost=((width-cfg['lane_width_mean_m'])/.45)**2+.3*centre**2
            cost-=2*(left['strength']+right['strength'])
            if predicted is not None:
                cost+=((centre-predicted[0])/.6)**2
            options.append((cost,left,right))
    if options:
        _,left,right=min(options,key=lambda a:a[0]); return [(1,left),(-1,right)]
    # A single detected line constrains one side; width prior supplies the other.
    options=[]
    for group in clusters:
        for side in [-1,1]:
            expected=(predicted[0] if predicted is not None else 0)+side*cfg['lane_width_mean_m']/2
            distance=abs(group['y']-expected)
            implied_centre=group['y']-side*cfg['lane_width_mean_m']/2
            inside=abs(implied_centre)<cfg['lane_width_mean_m']/2-.35
            if distance<.9 and side*group['y']>.35 and inside:
                options.append((distance-2*group['strength'],side,group))
    if options:
        _,side,group=min(options,key=lambda a:a[0]); return [(side,group)]
    return []

def block_resample(frames,block,rng):
    frames=list(frames); out=[]; block=min(block,len(frames))
    while len(out)<len(frames):
        start=int(rng.integers(0,len(frames)-block+1))
        out.extend(frames[start:start+block])
    return out[:len(frames)]

def record_lane_reason(xyz, side, cfg):
    """Validate a stored marking in the current vehicle coordinate frame.

    Sign and implied-centre limits match the single-line checks in select_lanes.
    The reported cross-section must lie inside the actual observed x span.
    """
    xyz=np.asarray(xyz)
    if len(xyz)<4 or not np.isfinite(xyz).all():
        return 'insufficient_finite_points'
    section=cfg['section_m']
    if not xyz[:,0].min()<=section<=xyz[:,0].max():
        return 'section_outside_observed_support'
    if np.ptp(xyz[:,0])<1.e-6:
        return 'insufficient_longitudinal_span'
    at=float(np.polyfit(xyz[:,0]-section,xyz[:,1],1)[1])
    implied_centre=at-side*cfg['lane_width_mean_m']/2
    if side*at<=.35 or abs(implied_centre)>=cfg['lane_width_mean_m']/2-.35:
        return 'marking_outside_current_lane'
    return None


def fitted_lane_reason(beta, records, cfg):
    """Require the fitted current-lane cross-section to contain the vehicle."""
    if not np.isfinite(beta).all():
        return 'nonfinite_lane_fit'
    centre,width=float(beta[0]),float(beta[3])
    if not cfg['lane_width_bounds_m'][0]<=width<=cfg['lane_width_bounds_m'][1]:
        return 'fitted_width_outside_domain'
    left,right=centre+width/2,centre-width/2
    sides=set(record['side'] for record in records)
    if len(sides)==2:
        if not left>.3 or not right<-.3 or abs(centre)>1.65:
            return 'fitted_lane_does_not_contain_vehicle'
    elif not left>.35 or not right<-.35:
        return 'fitted_lane_does_not_contain_vehicle'
    for side in sides:
        x=np.concatenate([record['xyz'][:,0] for record in records if record['side']==side])
        if not x.min()<=cfg['section_m']<=x.max():
            return 'section_outside_observed_support'
    return None


def estimate_sequence(root,config=None):
    root=Path(root); cfg=dict(DEFAULTS); cfg.update(config or {})
    g=Geometry(root/'datas/cadc')
    detected=json.loads((root/'datas/derived/detections.json').read_text())
    frames=sorted(map(int,detected)); ground={f:g.fit_ground(f) for f in frames}
    samples={}; rows=[]; record_history={}; plane_rows=[]; previous=None; previous_frame=None
    for frame in frames:
        clusters=cluster_candidates(detected[str(frame)],ground[frame],g,frame,cfg)
        predicted=None
        if previous is not None:
            xx=np.linspace(5,16,20); yy=design(xx,np.zeros(len(xx)),cfg['section_m'])@previous
            zz=np.column_stack((xx,yy,np.zeros(len(xx))))
            zz[:,2]=zz[:,:2]@ground[previous_frame].coefficients[:2]+ground[previous_frame].coefficients[2]
            warped=g.transform_between_frames(zz,previous_frame,frame)
            p=np.polyfit(warped[:,0]-cfg['section_m'],warped[:,1],2)
            predicted=np.array([p[2],p[1],p[0],previous[3]])
        selected=select_lanes(clusters,cfg,predicted)
        current=[]
        for side,group in selected:
            count=len(group['rows'])
            for r in group['rows']:
                current.append(dict(r,side=side,weight=r['score']/count))
        record_history[frame]=current
        records=[]; rejection_reasons=[]
        for old in frames[max(0,frames.index(frame)-cfg['window_frames']+1):frames.index(frame)+1]:
            rotation=g.poses_world_lidar[frame,:3,:3].T@g.poses_world_lidar[old,:3,:3]
            if abs(np.rad2deg(np.arctan2(rotation[1,0],rotation[0,0])))>cfg['maximum_heading_difference_deg']:
                continue
            for source in record_history.get(old,[]):
                xyz=g.transform_between_frames(source['xyz'],old,frame)
                valid=(xyz[:,0]>=cfg['min_x_m'])&(xyz[:,0]<=cfg['max_x_m'])
                xyz=xyz[valid]
                if len(xyz)<4: continue
                reason=record_lane_reason(xyz,source['side'],cfg)
                if reason is not None:
                    rejection_reasons.append(reason)
                    continue
                target=next((c for s,c in selected if s==source['side']),None)
                if target is not None:
                    at=np.polyfit(xyz[:,0]-cfg['section_m'],xyz[:,1],1)[1]
                    if abs(at-target['y'])>cfg['association_gate_m']: continue
                records.append(dict(source,xyz=xyz,uv=source['uv'][valid],
                                    weight=source['weight']*np.exp(-(frame-old)/8)))
        plane_rows.append(dict(frame=frame,**{k:v for k,v in ground[frame].quality.items() if isinstance(v,(int,float,str))}))
        if not records:
            rows.append(dict(frame=frame,time_s=g.timestamps_s[frame],status='no_lane_evidence',
                             current_sides=0,history_frames=0,
                             reason=';'.join(sorted(set(rejection_reasons))) if rejection_reasons else
                                    'no_accepted_current_or_history_observation'))
            previous=None; previous_frame=None
            continue
        beta,residual=robust_fit(records,cfg)
        reason=fitted_lane_reason(beta,records,cfg)
        if reason is not None:
            rows.append(dict(frame=frame,time_s=g.timestamps_s[frame],status='no_lane_evidence',
                             current_sides=0,history_frames=0,reason=reason))
            previous=None; previous_frame=None
            continue
        bootstrap=[]; rng=np.random.default_rng(cfg['seed']+frame)
        history=sorted(set(r['frame'] for r in records))
        for _ in range(cfg['bootstrap_replicates']):
            simulated=[]
            transforms=g.sample_relative_transforms(history,frame,rng)
            sampled_planes={old:rng.multivariate_normal(ground[old].coefficients,
                            ground[old].coefficient_covariance) for old in history}
            for old in block_resample(history,cfg['bootstrap_block_frames'],rng):
                available=[r for r in records if r['frame']==old]
                variants=sorted(set(r['variant'] for r in available))
                variant=rng.choice(variants)
                chosen=[r for r in available if r['variant']==variant]
                plane=sampled_planes[old]
                plane_vector=np.array([-plane[0],-plane[1],1.,-plane[2]])
                for record in chosen:
                    xyz=g.pixel_to_ground(record['uv'],plane_vector)
                    xyz=transform_points(xyz,transforms[old])
                    xyz=xyz[np.isfinite(xyz).all(1)]
                    if len(xyz)<4: continue
                    # Common per-curve errors avoid pretending each anchor is an independent measurement.
                    xyz[:,1]+=rng.normal(0,residual)
                    total=sum(r['weight'] for r in available if r['side']==record['side'])
                    selected_total=sum(r['weight'] for r in chosen if r['side']==record['side'])
                    simulated.append(dict(record,xyz=xyz,weight=record['weight']*total/selected_total))
            if simulated:
                b,_=robust_fit(simulated,cfg,rng.normal(cfg['lane_width_mean_m'],cfg['lane_width_std_m']))
                bootstrap.append(b)
        bootstrap=np.asarray(bootstrap); samples[str(frame)]=bootstrap
        row=dict(frame=frame,time_s=g.timestamps_s[frame],status='two_sides_observed' if len(selected)==2 else
                 'one_side_and_width_prior' if len(selected)==1 else 'history_only',
                 current_sides=len(selected),history_frames=len(history),fit_rmse_m=residual,
                 c0=beta[0],slope=beta[1],curvature_coefficient=beta[2],width=beta[3],
                 reason='accepted_current_lane_geometry' if selected else 'valid_history_in_current_lane')
        for name,side in [('left',1),('centre',0),('right',-1)]:
            distribution=bootstrap[:,0]+side*bootstrap[:,3]/2
            lo,hi=np.quantile(distribution,[.05,.95])
            mode=beta[0]+side*beta[3]/2
            lo,hi=min(lo,mode),max(hi,mode)
            row.update({name+'_lower':lo,name+'_mode':mode,name+'_upper':hi})
        rows.append(row); previous=beta; previous_frame=frame
        if frame%10==0: print(f'Estimation frame {frame}: {row["status"]}, {len(history)} past frames',flush=True)
    out=root/'datas/derived'; out.mkdir(parents=True,exist_ok=True)
    estimates=pd.DataFrame(rows)
    estimates.to_csv(out/'lane_estimates.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(plane_rows).to_csv(out/'ground_quality.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'bootstrap_curves.npz',**samples)
    (out/'settings.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    summary=dict(frames=len(rows),status_counts=estimates.status.value_counts().to_dict(),
                 method='CLRNet + LiDAR ground projection + pose-compensated Huber fit + block bootstrap',
                 interval='Huber estimate as centre; 5/95% bootstrap endpoints expanded to include centre; triangular membership is a representation choice',
                 lane_width_prior=dict(mean_m=cfg['lane_width_mean_m'],std_m=cfg['lane_width_std_m']),
                 ground_truth_evaluation='No CADC 0027 lane annotations supplied; no accuracy/RMSE against truth claimed.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return estimates
