"""Numerical/causal checks for the sequence tracker; no reference labels loaded."""
from pathlib import Path
import argparse,json,sys,warnings
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sequence_tracker import SequenceTracker,inside,uncertainty_summary
from sequence_core import plain,sha


def read_rows(folder):
    return [json.loads(s) for s in (Path(folder)/'sequence_results.jsonl').read_text(encoding='utf8').splitlines()]


def numerical_equal(a,b):
    return np.allclose(np.asarray(a,float),np.asarray(b,float),atol=1e-10,rtol=1e-10,equal_nan=True)


def synthetic_checks():
    # This pair is admissible near the ego vehicle but crosses farther ahead.
    x=np.arange(4.5,15.01,.25);y=np.where(x<=10,1.7,1.7-.74*(x-10))
    left=dict(x=x,mode=y);right=dict(x=x,mode=-y)
    support=SequenceTracker.pair_supported_intervals(left,right,[[4.5,15.]])
    assert support and support[-1][1]<=10
    assert not inside(np.array([15.]),support)[0]
    # Ego motion must change the coordinate of a stationary world marking.
    point=np.array([10.,2.,0.,1.]);T0=np.eye(4);T1=np.eye(4);T1[0,3]=3
    after=np.linalg.inv(T1)@T0@point
    assert np.allclose(after[:2],[7,2])
    T1=np.eye(4);T1[1,3]=.5
    assert np.allclose((np.linalg.inv(T1)@T0@point)[:2],[10,1.5])
    # A triangular representation never changes the actual quantile endpoints.
    samples=np.tile(np.arange(10.)[:,None],(1,2));samples[:6,1]=np.nan
    q=uncertainty_summary(samples,np.array([12.,2.]))
    assert np.isclose(q['upper_m'][0],8.55) and q['fuzzy_upper_m'][0]==12
    assert not q['interval_valid_mask'][1] and np.isnan(q['fuzzy_upper_m'][1])
    return dict(crossing_pair_support=support,forward_motion_sign=True,
        lateral_motion_sign=True,quantiles_unchanged_by_fuzzy_representation=True,
        insufficient_mc_support_not_filled=True)


def audit_rows(rows):
    seen=set();numbers={name:dict(position_frames=0,points=0,interval_points=0,
        outside_quantiles=0,interval_missing_points=0) for name in ['left','right','center','clear_target']}
    missing_observation_prediction=[]
    for row in rows:
        frame=row['frame'];ids=[]
        for line in row['all_tracks']:
            assert all(s<=frame for s in line['source_frames'])
            assert len(line['current_source_ids'])==len(set(line['current_source_ids']))
            ids.extend(line['current_source_ids'])
            if line.get('prior_used'):assert line.get('physical_marking_id')
        assert len(ids)==len(set(ids));assert not seen.intersection(ids);seen.update(ids)
        for line in row['motion_before_update']:
            assert not line['current_source_ids']
            assert all(s<frame for s in line['source_frames'])
        for line in row['image_only_tracks']:
            assert line['source_frames']==[frame]
            assert not line['prior_used']
        if row['current_cluster_count']==0 and any(q['status']=='predicted' for q in row['lanes'].values()):
            missing_observation_prediction.append(frame)
        for name in numbers:
            q=row['clear_target'] if name=='clear_target' else row['lanes'][name]
            x=np.asarray(q['x_m'],float);mode=np.asarray(q['mode_m'],float)
            lo=np.asarray(q['lower_m'],float);hi=np.asarray(q['upper_m'],float)
            assert len(x)==len(mode)==len(lo)==len(hi)
            assert np.isfinite(mode).all()
            if len(x):assert inside(x,q['support_intervals_m']).all()
            valid=np.isfinite(lo+hi)
            assert np.all(lo[valid]<=hi[valid])
            if 'interval_valid_mask' in q:
                assert np.array_equal(valid,np.asarray(q['interval_valid_mask'],bool))
                assert numerical_equal(lo,q['q05_m']) and numerical_equal(hi,q['q95_m'])
                fl=np.asarray(q['fuzzy_lower_m'],float);fu=np.asarray(q['fuzzy_upper_m'],float)
                assert np.all(fl[valid]<=mode[valid]) and np.all(fu[valid]>=mode[valid])
                assert not np.isfinite(fl[~valid]).any() and not np.isfinite(fu[~valid]).any()
            numbers[name]['position_frames']+=bool(len(x));numbers[name]['points']+=len(x)
            numbers[name]['interval_points']+=int(valid.sum())
            numbers[name]['interval_missing_points']+=int((~valid).sum())
            numbers[name]['outside_quantiles']+=int(np.sum(valid&((mode<lo)|(mode>hi))))
        center=row['lanes']['center']
        if center['status']!='unavailable':
            l=row['lanes']['left'];r=row['lanes']['right'];x=np.asarray(center['x_m'])
            assert l['track_id']!=r['track_id'] and center['track_id']==[l['track_id'],r['track_id']]
            yl=np.interp(x,l['x_m'],l['mode_m']);yr=np.interp(x,r['x_m'],r['mode_m'])
            assert np.all(yl>yr) and np.all(yl-yr>2.65-1e-9) and np.all(yl-yr<4.25+1e-9)
            assert numerical_equal((yl+yr)/2,center['mode_m'])
            assert row['pairing']['candidate_pairs']>0
    return dict(frames=len(rows),unique_current_sources=len(seen),
        no_image_but_motion_prediction_frames=missing_observation_prediction,
        interval_counts=numbers,source_causality=True,no_duplicate_assimilation=True,
        pre_update_motion_excludes_current_observation=True,
        independent_current_image_intermediate=True,center_from_valid_independent_pair=True)


def prefix_check(full,prefix):
    assert len(prefix)<=len(full)
    for a,b in zip(full,prefix):
        assert a['frame']==b['frame']
        assert a['current_associations']==b['current_associations']
        assert a['pairing']==b['pairing']
        for name in ['left','right','center']:
            aa=a['lanes'][name];bb=b['lanes'][name]
            for key in ['track_id','status','source_frames','current_source_ids','prior_used']:
                assert aa[key]==bb[key],(a['frame'],name,key)
            for key in ['x_m','mode_m']:
                assert numerical_equal(aa[key],bb[key]),(a['frame'],name,key)
    return dict(frames=len(prefix),identical_centers_associations_and_sources=True)


def mc_diagnostics(folder):
    path=Path(folder)/'sequence_samples.npz'
    if not path.is_file():return dict(available=False)
    result={};groups={};data=np.load(path)
    for key in data.files:
        samples=data[key];n=len(samples)
        if n<400:continue
        prefix=samples[:n//2]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            a=np.nanquantile(prefix,[.05,.95],axis=0);b=np.nanquantile(samples,[.05,.95],axis=0)
        good=(np.isfinite(prefix).sum(0)>=len(prefix)/2)&(np.isfinite(samples).sum(0)>=n/2)&np.isfinite(a+b).all(0)
        delta=abs(a[:,good]-b[:,good]).ravel()
        name=key.rsplit('_',1)[0];groups.setdefault(name,[]).extend(delta.tolist())
    for name,values in groups.items():
        v=np.asarray(values)
        result[name]=dict(compared_endpoints=len(v),max_change_m=float(v.max()) if len(v) else None,
            p95_change_m=float(np.quantile(v,.95)) if len(v) else None,
            fraction_within_2cm=float(np.mean(v<=.02)) if len(v) else None)
    return dict(available=bool(result),kind='nested-prefix Monte Carlo numerical diagnostic; not a coverage guarantee',
        comparison='first half versus all saved Monte Carlo draws',results=result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True)
    p.add_argument('--prefix',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();rows=read_rows(args.results)
    result=dict(synthetic=synthetic_checks(),audit=audit_rows(rows),mc=mc_diagnostics(args.results),
        prediction_sha256=sha(args.results/'sequence_results.jsonl'),test_labels_read=False)
    if args.prefix:result['prefix_causality']=prefix_check(rows,read_rows(args.prefix))
    out=args.output or args.results/'algorithm_validation.json'
    out.write_text(json.dumps(plain(result),indent=2,ensure_ascii=False),encoding='utf8')
    print(json.dumps(plain(result),ensure_ascii=False))


if __name__=='__main__':main()
