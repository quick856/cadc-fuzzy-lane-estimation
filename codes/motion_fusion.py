"""Causal pose-aided Catmull--Rom lane mapping and controlled motion baselines.

The detector is shared; no future observations or human labels enter estimation.
This is a fixed-NovAtel-pose adaptation, not a reproduction of full MonoLaM SLAM.
"""
from pathlib import Path
import argparse
import json
import copy
import warnings
import numpy as np
import pandas as pd
from .geometry import Geometry, transform_points
from .estimation import DEFAULTS, cluster_candidates, select_lanes, block_resample

CONFIG = dict(DEFAULTS, knot_spacing_m=4., smoothing_weight=4.,
              observation_sigma_m=.12, maximum_prediction_age_s=.9,
              map_heading_limit_deg=15., map_window_frames=12,
              minimum_current_left_m=.30, maximum_current_right_m=-.30,
              seed=20261202)
GRID = np.linspace(4.5, 15., 43)  # includes exactly 6.5 m
SIDES = [('left', 1), ('centre', 0), ('right', -1)]


def basis(x, knots):
    """Uniform Catmull--Rom interpolating spline basis (control-point ordinates)."""
    x = np.asarray(x)
    h = knots[1]-knots[0]
    j = np.floor((x-knots[0])/h).astype(int)
    j = np.clip(j, 1, len(knots)-3)
    t = (x-knots[j])/h
    vals = .5*np.column_stack((-t+2*t*t-t**3, 2-5*t*t+3*t**3,
                               t+4*t*t-3*t**3, -t*t+t**3))
    out = np.zeros((len(x), len(knots)))
    for i in range(4):
        out[np.arange(len(x)), j+i-1] = vals[:, i]
    return out


def fit_spline(records, cfg, knots=None, width_prior=None):
    xyz = np.concatenate([r['xyz'] for r in records])
    side = np.concatenate([np.full(len(r['xyz']), r['side']) for r in records])
    wt = np.concatenate([np.full(len(r['xyz']), r['weight']/len(r['xyz'])) for r in records])
    if knots is None:
        h = cfg['knot_spacing_m']
        knots = np.arange(np.floor(xyz[:, 0].min()/h)*h-h,
                          np.ceil(xyz[:, 0].max()/h)*h+2.01*h, h)
        if len(knots) < 6:
            knots = np.arange(knots[0], knots[0]+6*h, h)
    B = basis(xyz[:, 0], knots)
    X = np.column_stack((B, side/2))
    n = len(knots)
    D = np.diff(np.eye(n), n=2, axis=0)
    reg = np.zeros((n+1,n+1))
    reg[:n,:n] = cfg['smoothing_weight']*D.T@D + np.eye(n)*1e-7
    reg[-1,-1] = 1/.30**2
    prior = np.zeros(n+1)
    prior[-1] = cfg['lane_width_mean_m'] if width_prior is None else width_prior
    w0 = wt/cfg['observation_sigma_m']**2
    weights = w0.copy()
    beta = np.zeros(n+1)
    for _ in range(10):
        XX = X.T@(weights[:,None]*X)+reg
        rhs = X.T@(weights*xyz[:,1])+reg@prior
        update = np.linalg.solve(XX,rhs)
        update[-1] = np.clip(update[-1], *cfg['lane_width_bounds_m'])
        update[:-1] = np.linalg.solve(XX[:-1,:-1], rhs[:-1]-XX[:-1,-1]*update[-1])
        residual = xyz[:,1]-X@update
        scale = max(.03, 1.4826*np.median(np.abs(residual-np.median(residual))))
        weights = w0*np.minimum(1,1.345*scale/np.maximum(np.abs(residual),1e-10))
        if np.max(np.abs(update-beta)) < 1e-5:
            beta = update
            break
        beta = update
    rmse = float(np.sqrt(np.average((xyz[:,1]-X@beta)**2,weights=wt)))
    return dict(knots=knots, beta=beta, xmin=float(xyz[:,0].min()),
                xmax=float(xyz[:,0].max()), residual=rmse)


def output_curve(model, anchor, frame, geometry, ground):
    """Transform only the observed map extent; never extend it to fill the grid."""
    xx = np.linspace(model['xmin'],model['xmax'],160)
    centre = basis(xx,model['knots'])@model['beta'][:-1]
    result = []
    for _,side in SIDES:
        yy = centre+side*model['beta'][-1]/2
        xyz = np.column_stack((xx,yy,np.zeros(len(xx))))
        xyz[:,2] = xyz[:,:2]@ground[anchor].coefficients[:2]+ground[anchor].coefficients[2]
        xyz = geometry.transform_between_frames(xyz,anchor,frame)
        if np.any(np.diff(xyz[:,0])<=0):
            result.append(np.full(len(GRID),np.nan))
        else:
            result.append(np.interp(GRID,xyz[:,0],xyz[:,1],left=np.nan,right=np.nan))
    return np.asarray(result)


def current_lane_valid(curve,cfg):
    q = int(np.argmin(abs(GRID-cfg['section_m'])))
    left,centre,right = curve[:,q]
    if not np.isfinite([left,centre,right]).all():
        return False,'section_not_observed'
    if left < cfg['minimum_current_left_m'] or right > cfg['maximum_current_right_m']:
        return False,'outside_current_lane'
    if abs(centre) > (left-right)/2-.35:
        return False,'outside_current_lane'
    return True,'valid'


def selection_records(selected):
    result=[]
    for side,group in selected:
        for r in group['rows']:
            result.append(dict(r,side=side,weight=r['score']/len(group['rows'])))
    return result


class Experiment:
    def __init__(self,root,cfg):
        self.root=Path(root); self.cfg=cfg
        self.g=Geometry(self.root/'datas/cadc')
        self.detections=json.loads((self.root/'datas/derived/detections.json').read_text())
        self.ground={f:self.g.fit_ground(f) for f in range(len(self.g))}
        self.observations={}
        self.single={}
        for f in range(len(self.g)):
            clusters=cluster_candidates(self.detections[str(f)],self.ground[f],self.g,f,cfg)
            records=selection_records(select_lanes(clusters,cfg,None))
            self.observations[f]=records
            if records:
                model=fit_spline(records,cfg)
                curve=output_curve(model,f,f,self.g,self.ground)
                good,reason=current_lane_valid(curve,cfg)
                if good: self.single[f]=dict(model=model,anchor=f,records=records,curve=curve)

    def to_anchor(self,records,anchor):
        return [dict(r,xyz=self.g.transform_between_frames(r['xyz'],r['frame'],anchor)) for r in records]

    def sample_curves(self,state,frame,tag):
        cfg=self.cfg; g=self.g
        rng=np.random.default_rng(cfg['seed']+frame*37+tag*10007)
        records=state['records']; anchor=state['anchor']; model=state['model']
        history=sorted(set(r['frame'] for r in records))
        # Disconnected times are sampled in contiguous runs, never as a fictitious block.
        consecutive=all(b-a==1 for a,b in zip(history[:-1],history[1:]))
        block=cfg['bootstrap_block_frames'] if consecutive else 1
        draws=[]
        for _ in range(cfg['bootstrap_replicates']):
            trans=g.sample_relative_transforms(history,frame,rng)
            cached={}
            for old in history:
                available=[r for r in records if r['frame']==old]
                variant=rng.choice(sorted(set(r['variant'] for r in available)))
                chosen=[r for r in available if r['variant']==variant]
                plane=rng.multivariate_normal(self.ground[old].coefficients,
                                               self.ground[old].coefficient_covariance)
                pv=np.array([-plane[0],-plane[1],1.,-plane[2]])
                shared_shift=rng.normal(0,max(.03,model['residual']))
                cached[old]=[]
                for r in chosen:
                    xyz=g.pixel_to_ground(r['uv'],pv)
                    xyz=transform_points(xyz,trans[old])
                    xyz=g.transform_between_frames(xyz,frame,anchor)
                    xyz=xyz[np.isfinite(xyz).all(1)]
                    if len(xyz)<4: continue
                    xyz[:,1]+=shared_shift
                    total=sum(a['weight'] for a in available if a['side']==r['side'])
                    denom=sum(a['weight'] for a in chosen if a['side']==r['side'])
                    cached[old].append(dict(r,xyz=xyz,weight=r['weight']*total/denom))
            sampled=[]
            for old in block_resample(history,block,rng): sampled.extend(cached[old])
            if not sampled: continue
            m=fit_spline(sampled,cfg,model['knots'],rng.normal(cfg['lane_width_mean_m'],cfg['lane_width_std_m']))
            # Nominal evidence extent defines the evaluation domain in every draw.
            m['xmin'],m['xmax']=model['xmin'],model['xmax']
            draws.append(output_curve(m,anchor,frame,g,self.ground))
        return np.asarray(draws)

    def motion_state(self,last,frame):
        if last is None: return None,'no_previous_detection'
        age=self.g.timestamps_s[frame]-self.g.timestamps_s[last['anchor']]
        if age>self.cfg['maximum_prediction_age_s']+1e-8:return None,'prediction_expired'
        curve=output_curve(last['model'],last['anchor'],frame,self.g,self.ground)
        ok,why=current_lane_valid(curve,self.cfg)
        return (dict(last,curve=curve) if ok else None),why

    def replay(self,withheld=None,draws=True,save_maps=False,draw_frames=None):
        withheld=set(withheld or [])
        state=None;last=None;track=-1; rows=[]; arrays={};map_records=[]
        for f in range(len(self.g)):
            obs=[] if f in withheld else self.observations[f]
            single=None if f in withheld else self.single.get(f)
            motion,motion_reason=self.motion_state(last,f)
            # A current single-frame observation must pass the same ego-lane test.
            if obs and single is None: obs=[]
            reason='no_current_observation'
            if state is not None:
                R=self.g.relative_transform(state['anchor'],f)[:3,:3]
                angle=abs(np.degrees(np.arctan2(R[1,0],R[0,0])))
                pred=output_curve(state['model'],state['anchor'],f,self.g,self.ground)
                ok,reason=current_lane_valid(pred,self.cfg)
                if angle>self.cfg['map_heading_limit_deg']:
                    ok=False;reason='road_direction_changed'
                if f-state['latest']>int(round(self.cfg['maximum_prediction_age_s']/.3)):
                    ok=False;reason='prediction_expired'
                if not ok:
                    if save_maps:map_records.append(self.map_record(state,f,reason))
                    state=None
            if obs:
                if state is not None:
                    cur=self.to_anchor(obs,state['anchor'])
                    errors=[]
                    for r in cur:
                        overlap=(r['xyz'][:,0]>=state['model']['xmin'])&(r['xyz'][:,0]<=state['model']['xmax'])
                        if overlap.sum()>=3:
                            xx=r['xyz'][overlap,0]
                            estimate=basis(xx,state['model']['knots'])@state['model']['beta'][:-1]+r['side']*state['model']['beta'][-1]/2
                            errors.append(np.median(abs(r['xyz'][overlap,1]-estimate)))
                    if not errors or np.median(errors)>self.cfg['association_gate_m']:
                        if save_maps:map_records.append(self.map_record(state,f,'new_lane_association'))
                        state=None
                if state is None:
                    track+=1
                    state=dict(anchor=f,records=list(obs),latest=f,track=track)
                else:
                    state['records']=[r for r in state['records'] if r['frame']>=f-self.cfg['map_window_frames']+1]+list(obs)
                    state['latest']=f
                state['model']=fit_spline(self.to_anchor(state['records'],state['anchor']),self.cfg)
            fused=None
            if state is not None:
                curve=output_curve(state['model'],state['anchor'],f,self.g,self.ground)
                ok,reason=current_lane_valid(curve,self.cfg)
                if ok:fused=dict(state,curve=curve)
                else:
                    if save_maps:map_records.append(self.map_record(state,f,reason))
                    state=None
            for name,item,tag,why in [('image',single,0,'no_valid_current_detection'),
                                      ('motion',motion,1,motion_reason),('fusion',fused,2,reason)]:
                row=dict(frame=f,time_s=float(self.g.timestamps_s[f]),method=name,
                         available=item is not None,reason='valid' if item is not None else why,
                         withheld=f in withheld)
                if item is not None:
                    sample_here=draws and (draw_frames is None or f in draw_frames)
                    mode=item['curve']; sampled=self.sample_curves(item,f,tag) if sample_here else np.empty((0,3,len(GRID)))
                    if sample_here:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore',RuntimeWarning)
                            low,high=np.nanquantile(sampled,[.05,.95],axis=0)
                        low=np.minimum(low,mode);high=np.maximum(high,mode)
                    else:low=mode.copy();high=mode.copy()
                    key=f'{name}_{f:03d}'
                    arrays[key+'_mode']=mode;arrays[key+'_lower']=low;arrays[key+'_upper']=high
                    if sample_here:arrays[key+'_samples']=sampled
                    q=np.argmin(abs(GRID-self.cfg['section_m']))
                    for j,(side,_) in enumerate(SIDES):
                        row.update({side+'_mode':float(mode[j,q]),side+'_lower':float(low[j,q]),side+'_upper':float(high[j,q])})
                    row.update(track=item.get('track',-1),source_frames=','.join(map(str,sorted(set(r['frame'] for r in item['records'])))),
                               age_s=float(self.g.timestamps_s[f]-self.g.timestamps_s[max(r['frame'] for r in item['records'])]),
                               support_points=int(np.isfinite(mode[1]).sum()))
                rows.append(row)
            if single is not None:last=single
            if draws and draw_frames is None and f%10==0:print(f'frame {f}: image={single is not None}, motion={motion is not None}, fusion={fused is not None}',flush=True)
        if state is not None and save_maps:map_records.append(self.map_record(state,len(self.g)-1,'sequence_end'))
        return pd.DataFrame(rows),arrays,map_records

    def map_record(self,state,frame,reason):
        model=state['model'];xx=np.linspace(model['xmin'],model['xmax'],100)
        c=basis(xx,model['knots'])@model['beta'][:-1]
        rec=dict(track=state['track'],anchor_frame=state['anchor'],last_frame=state['latest'],closed_at=frame,reason=reason,curves={})
        for name,side in SIDES:
            yy=c+side*model['beta'][-1]/2
            xyz=np.column_stack((xx,yy,np.zeros(len(xx))))
            a=state['anchor']; xyz[:,2]=xyz[:,:2]@self.ground[a].coefficients[:2]+self.ground[a].coefficients[2]
            rec['curves'][name]=transform_points(xyz,self.g.poses_world_lidar[a]).tolist()
        return rec


def numeric_summary(table):
    result=[]
    for method in ['image','motion','fusion']:
        data=table[(table.method==method)&table.available]
        r=dict(method=method,available_frames=len(data),total_frames=len(table[table.method==method]))
        for side,_ in SIDES:
            r[side+'_mean_width_m']=float((data[side+'_upper']-data[side+'_lower']).mean())
        r['prediction_only_frames']=int((data.age_s>1e-8).sum())
        result.append(r)
    return result


def holdout_evaluation(exp,out):
    # Predetermined by frame number, not by achieved errors. Three frames = 0.9 s.
    windows=[list(range(s,s+3)) for s in [24,30,36,57,63,69,75,81,87,93]]
    results=[];predictions={};manifest=[]
    for wid,window in enumerate(windows):
        table,arrays,_=exp.replay(withheld=window,draws=True,draw_frames=set(window))
        for f in window:
            for method in ['motion','fusion']:
                for part in ['mode','lower','upper']:
                    key=f'{method}_{f:03d}_{part}'
                    if key in arrays:predictions[f'w{wid}_{key}']=arrays[key]
        valid_reference=0
        for f in window:
            reference=[r for r in exp.observations[f] if r['variant']==0]
            if not reference:continue
            for record in reference:
                side='left' if record['side']==1 else 'right';j=0 if side=='left' else 2
                points=record['xyz'];order=np.argsort(points[:,0]);points=points[order]
                reference_y=np.interp(GRID,points[:,0],points[:,1],left=np.nan,right=np.nan)
                finite=np.isfinite(reference_y)
                candidates=[]
                for method in ['motion','fusion']:
                    key=f'{method}_{f:03d}'
                    if key+'_mode' not in arrays:continue
                    estimate=arrays[key+'_mode'][j]
                    candidates.append((method,estimate))
                # Pairwise common section support, independent of error magnitude.
                if len(candidates)!=2:continue
                common=finite.copy()
                for _,estimate in candidates:common &=np.isfinite(estimate)
                if common.sum()<3:continue
                valid_reference+=1
                for method,estimate in candidates:
                    err=estimate[common]-reference_y[common]
                    lo=arrays[f'{method}_{f:03d}_lower'][j,common]
                    hi=arrays[f'{method}_{f:03d}_upper'][j,common]
                    results.append(dict(window=wid,frame=f,time_s=float(exp.g.timestamps_s[f]),
                        method=method,side=side,points=int(common.sum()),mse_m2=float(np.mean(err*err)),mae_m=float(np.mean(abs(err))),
                        coverage=float(np.mean((reference_y[common]>=lo)&(reference_y[common]<=hi))),
                        mean_width_m=float(np.mean(hi-lo)),
                        withheld_start=window[0],withheld_end=window[-1]))
        manifest.append(dict(window=wid,frames=window,paired_side_observations=valid_reference,
            image_frames=0,motion_frames=int(table[(table.method=='motion')&table.frame.isin(window)].available.sum()),
            fusion_frames=int(table[(table.method=='fusion')&table.frame.isin(window)].available.sum())))
        print(f'holdout {wid+1}/{len(windows)}: {valid_reference} paired observations',flush=True)
    data=pd.DataFrame(results);data.to_csv(out/'holdout_errors.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'holdout_curves.npz',grid_x=GRID,**predictions)
    pd.DataFrame(manifest).to_csv(out/'holdout_windows.csv',index=False,encoding='utf-8-sig')
    summary=[]
    if len(data):
        # Equal frame weight within each window, then equal window weight.
        metrics=['mse_m2','mae_m','coverage','mean_width_m']
        frames=data.groupby(['method','window','frame'])[metrics].mean().reset_index()
        group=frames.groupby(['method','window'])[metrics].mean().reset_index()
        for method,d in group.groupby('method'):
            summary.append(dict(method=method,windows=len(d),frame_count=int((frames.method==method).sum()),
                rmse_m=float(np.sqrt(d.mse_m2.mean())),mae_m=float(d.mae_m.mean()),
                coverage=float(d.coverage.mean()),mean_width_m=float(d.mean_width_m.mean()),
                reference='held-out original-image CLRNet detections; not lane ground truth'))
    return dict(windows=manifest,paired_metrics=summary,protocol='10 fixed windows; three consecutive full frames removed; all TTA withheld; causal replay; equal-window paired metric')


def run(root,out,replicates=200):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg=dict(CONFIG,bootstrap_replicates=replicates)
    exp=Experiment(root,cfg)
    table,arrays,maps=exp.replay(draws=True,save_maps=True)
    table.to_csv(out/'method_estimates.csv',index=False,encoding='utf-8-sig')
    np.savez_compressed(out/'method_curves.npz',grid_x=GRID,**arrays)
    (out/'lane_maps.json').write_text(json.dumps(maps,ensure_ascii=False,indent=2),encoding='utf-8')
    summary=dict(config=cfg,methods=numeric_summary(table),holdout=holdout_evaluation(exp,out),
        scope='fixed-pose Catmull-Rom map; no steering or wheel speed inputs; observed extent only',
        reference='no verified paint ground truth supplied',triangular_rule='5/95% resampling endpoints expanded to contain robust mode')
    (out/'comparison_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary


def verify(out):
    """Audit saved results and causality; does not assert physical lane accuracy."""
    out=Path(out)
    table=pd.read_csv(out/'method_estimates.csv')
    summary=json.loads((out/'comparison_summary.json').read_text())
    cfg=summary['config']
    arrays=np.load(out/'method_curves.npz',allow_pickle=False)
    assert len(table)==300
    assert np.allclose(arrays['grid_x'],GRID)
    checked=0
    for method in ['image','motion','fusion']:
        sub=table[table.method==method]
        assert list(sub.frame)==list(range(100))
        assert np.allclose(sub.time_s,np.arange(100)*.3)
        for _,row in sub.iterrows():
            key=f'{method}_{int(row.frame):03d}'
            if not row.available:
                assert key+'_mode' not in arrays
                continue
            sources=[int(x) for x in str(row.source_frames).split(',')]
            assert max(sources)<=row.frame
            if method=='motion': assert max(sources)<row.frame
            if method=='image': assert sources==[row.frame]
            assert row.age_s<=cfg['maximum_prediction_age_s']+1e-8
            mode=arrays[key+'_mode'];lo=arrays[key+'_lower'];hi=arrays[key+'_upper']
            samples=arrays[key+'_samples']
            assert samples.shape==(cfg['bootstrap_replicates'],3,len(GRID))
            finite=np.isfinite(mode)
            assert np.all(lo[finite]<=mode[finite]) and np.all(mode[finite]<=hi[finite])
            assert current_lane_valid(mode,cfg)[0]
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                qlo,qhi=np.nanquantile(samples,[.05,.95],axis=0)
            assert np.allclose(lo,np.minimum(qlo,mode),equal_nan=True)
            assert np.allclose(hi,np.maximum(qhi,mode),equal_nan=True)
            checked+=1
    data=pd.read_csv(out/'holdout_errors.csv')
    for _,group in data.groupby(['window','frame','side']):
        assert set(group.method)=={'motion','fusion'}
        assert group.points.nunique()==1
    metrics=['mse_m2','mae_m','coverage','mean_width_m']
    perframe=data.groupby(['method','window','frame'])[metrics].mean().reset_index()
    perwindow=perframe.groupby(['method','window'])[metrics].mean().reset_index()
    for rec in summary['holdout']['paired_metrics']:
        d=perwindow[perwindow.method==rec['method']]
        assert np.isclose(np.sqrt(d.mse_m2.mean()),rec['rmse_m'])
        assert np.isclose(d.coverage.mean(),rec['coverage'])
    report=dict(passed=True,frames_per_method=100,verified_estimates=checked,
        bootstrap_replicates=cfg['bootstrap_replicates'],no_future_sources=True,
        prediction_does_not_use_current_detection=True,ordered_intervals=True,
        interval_endpoints_match_stored_samples=True,paired_metrics_recomputed=True,
        scientific_scope='numerical and causal checks; not an accuracy certificate')
    (out/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out',type=Path)
    parser.add_argument('--bootstrap',type=int,default=200)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    destination=args.out or args.root/'datas/derived/motion_fusion'
    if args.verify:print(json.dumps(verify(destination),indent=2))
    else:run(args.root,destination,args.bootstrap)
