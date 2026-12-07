"""Rebuild geometry, snowy measurements, and clear spatial prior offline.

Example: python codes/prepare_inputs.py --stage all --output datas/derived/preparation
Input reference labels are not surveyed truth. Test CSVs never enter prior fit.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, hashlib, json, sys
import numpy as np

def find_root(explicit=None):
    if explicit is not None:
        root=Path(explicit).resolve()
    else:
        root=next((p for p in Path(__file__).resolve().parents if (p/'datas/cadc').exists()),None)
    if root is None or not (root/'datas/cadc').is_dir():
        raise ValueError('Specify --repo-root containing datas/cadc')
    return root

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_raw_geometry(root,out):
    from codes.geometry import Geometry,load_calibration,novatel_to_poses
    snow=Geometry(root/'datas/cadc')
    clear=root/'datas/clear_reference'
    rows=np.vstack([np.loadtxt(clear/'labeled/novatel/data'/f'{k:010d}.txt') for k in range(100)])
    poses,std=novatel_to_poses(rows)
    poses[:,:3,3]+=std['utm_origin_m']-snow.pose_std['utm_origin_m']
    poses=poses@np.linalg.inv(load_calibration(clear/'calib/calib').T_lidar_imu)
    cached=np.load(root/'datas/clear_assistance/reference/paired_poses.npz')
    errors={'clear':float(np.max(abs(poses-cached['clear']))),
            'snow':float(np.max(abs(snow.poses_world_lidar-cached['snow'])))}
    if max(errors.values())>1e-9: raise ValueError(f'Raw pose/reference coordinate mismatch: {errors}')
    np.savez_compressed(out/'recomputed_paired_poses.npz',clear=poses,snow=snow.poses_world_lidar)
    frames=[int(p.stem) for p in sorted((clear/'labeled/image_00/data').glob('*.png'))]
    stamps=np.array([s.strip().replace(' ','T') for s in (clear/'labeled/image_00/timestamps.txt').read_text().splitlines() if s.strip()],dtype='datetime64[ns]')
    span=lambda ids:float((stamps[ids[-1]]-stamps[ids[0]]).astype('timedelta64[ns]').astype(float)/1e9)
    report=dict(raw_pose_reconstruction_max_abs_error=errors,snow_frames=len(snow.timestamps_s),
        snow_span_seconds=float(snow.timestamps_s[-1]-snow.timestamps_s[0]),
        clear_image_frames=len(frames),clear_original_timestamps=len(stamps),
        clear_available_image_span_seconds=span(frames),clear_all_timestamp_span_seconds=span(list(range(len(stamps)))),
        clear_opposite_travel_direction=True,fixed_lane_width_used=False)
    (out/'geometry_input_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo-root',type=Path)
    p.add_argument('--stage',choices=['all','geometry','snow','clear','prior'],default='all')
    p.add_argument('--output',type=Path)
    p.add_argument('--cluster-draws',type=int,default=100)
    args=p.parse_args();root=find_root(args.repo_root)
    sys.path.insert(0,str(root))
    out=(args.output or root/'datas/derived/preparation').resolve();out.mkdir(parents=True,exist_ok=True)
    manifest={'repository':str(root),'output':str(out),'stage':args.stage,'input_policy':'Only repository-local files; no network or external datasets.'}
    if args.stage in ['all','geometry']:
        manifest['geometry']=verify_raw_geometry(root,out)
    if args.stage in ['all','snow']:
        from codes.preparation import snow_observations,linear_clusters
        snow_observations.build(root,out/'observations')
        linear_clusters.build(root,out/'observations',args.cluster_draws)
        manifest['snow_measurements']='observations/clusters.jsonl'
    if args.stage in ['all','clear']:
        from codes.preparation import clear_labels
        clear_labels.build(root,out/'labels')
        # Spatial partition is applied to raw points before interpolation.
        # The current core includes all test raw points s>=0, including the
        # endpoint bracketing points beyond the 6.5 m evaluation grid.
        for role in ['train','calibration','test']:
            import csv
            a=list(csv.DictReader((out/'labels'/f'{role}_supported.csv').open(encoding='utf-8-sig')))
            b=list(csv.DictReader((root/'datas/clear_assistance/labels'/f'{role}_supported.csv').open(encoding='utf-8-sig')))
            if len(a)!=len(b):raise AssertionError(f'{role} row count changed')
            delta=max(abs(float(x[k])-float(y[k])) for x,y in zip(a,b) for k in ['s_m','y_m'])
            if delta>1e-9:raise AssertionError(f'{role} label reconstruction changed: {delta}')
        manifest['spatial_split_reconstruction']='all supported station positions agree with frozen inputs within 1e-9 m'
    if args.stage in ['all','prior']:
        from codes.preparation import clear_spatial_model as sm
        labels=out/'labels'
        if not (labels/'train_supported.csv').exists():labels=root/'datas/clear_assistance/labels'
        priorout=out/'filter';priorout.mkdir(exist_ok=True)
        sm.fit(SimpleNamespace(train=labels/'train_supported.csv',output=priorout))
        sm.calibrate(SimpleNamespace(model=priorout/'model.json',calibration=labels/'calibration_supported.csv',output=priorout))
        fitted=json.loads((priorout/'frozen_prior.json').read_text())
        original=json.loads((root/'datas/clear_assistance/filter/frozen_prior.json').read_text())
        changes={k:float(np.max(abs(np.asarray(fitted[k])-np.asarray(original[k])))) for k in ['anchor_s','state_mean3','state_cov3x3','q','train_R_m2']}
        if max(changes.values())>1e-9:raise AssertionError(f'Clear prior changed: {changes}')
        manifest['prior_numeric_max_abs_change']=changes
        manifest['test_labels_used_for_fit']=False
        manifest['historical_calibration_scale_used_by_snow_tracker']=False
    (out/'preparation_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
