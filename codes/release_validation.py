"""Numerical, causality, completeness and offline-input checks for this release."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import numpy as np


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def validate_inputs(root):
    from codes.geometry import Geometry
    root=Path(root).resolve()
    geo=Geometry(root/'datas/cadc')
    assert list(geo.frame_ids)==list(range(100)), 'Expected all 100 snow frame IDs'
    assert abs(geo.timestamps_s[-1]-29.7)<1e-8
    assert sha256(root/'checkpoints/culane_dla34.onnx')=='e50e749faead640caa422927621d069d7a2e5c84b6f99ee2acde9d4b9718a8f8'
    return {'snow_frames':len(geo),'first_last_camera_duration_s':float(geo.timestamps_s[-1]),
            'checkpoint_sha256_verified':True}


def longest_run(mask):
    best=run=0
    for v in mask:
        run=run+1 if v else 0
        best=max(best,run)
    return best


def verify(root, result_dir=None, require_figures=True):
    root=Path(root).resolve()
    result_dir=Path(result_dir) if result_dir else root/'datas/derived/current'
    report={'inputs':validate_inputs(root)}
    rows=[json.loads(s) for s in (result_dir/'sequence_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
    assert [r['frame'] for r in rows]==list(range(100)), 'Result must preserve every frame, including unavailable ones'
    checked_points=0
    source_checks=0
    for row in rows:
        assert abs(row['time_s']-.3*row['frame'])<1e-7
        for key in ('left','right','center'):
            lane=row['lanes'][key]
            assert lane['status'] in ('observed','predicted','clear_prior','unavailable')
            for source in lane.get('source_frames',[]):
                assert int(source)<=row['frame'], 'Future image entered current estimate'
                source_checks+=1
            if lane['status']=='unavailable':
                continue
            x=np.asarray(lane['x_m'],float)
            mode,lo,hi=[np.asarray(lane[k],float) for k in ('mode_m','lower_m','upper_m')]
            assert len(x)==len(mode)==len(lo)==len(hi)
            assert len(x)>=2 and np.all(np.diff(x)>0), 'Longitudinal grid must increase'
            valid=np.isfinite(mode)
            assert valid.any()
            valid_band=valid & np.isfinite(lo) & np.isfinite(hi)
            assert np.all(lo[valid_band]<=hi[valid_band]), 'Quantiles must be ordered'
            fuzzy_lo=np.asarray(lane.get('fuzzy_lower_m',lane['lower_m']),float)
            fuzzy_hi=np.asarray(lane.get('fuzzy_upper_m',lane['upper_m']),float)
            assert np.all(fuzzy_lo[valid_band]<=mode[valid_band]+1e-7) and np.all(mode[valid_band]<=fuzzy_hi[valid_band]+1e-7), 'Fuzzy support must enclose the mode'
            if not valid_band[valid].all():
                assert 'interval_valid_mask' in lane or 'interval_status' in lane or 'uncertainty_status' in lane, 'Missing uncertainty must have explicit status'
            checked_points+=int(valid.sum())
        if row['lanes']['center']['status']!='unavailable':
            assert all(row['lanes'][side]['status']!='unavailable' for side in ('left','right')), 'Center requires both independently supported sides'
    summaries={}
    for key in ('left','right','center'):
        counts=Counter(r['lanes'][key]['status'] for r in rows)
        summaries[key]={'states':dict(counts),'available_frames':sum(v for k,v in counts.items() if k!='unavailable'),
                        'longest_missing_frames':longest_run([r['lanes'][key]['status']=='unavailable' for r in rows])}
        summaries[key]['frames_with_finite_interval']=sum(
            bool(np.any(np.isfinite(np.asarray(r['lanes'][key].get('lower_m',[]),float)) &
                        np.isfinite(np.asarray(r['lanes'][key].get('upper_m',[]),float)))) for r in rows)
    external=[]
    for path in (root/'codes').rglob('*.py'):
        content=path.read_text(encoding='utf-8-sig')
        if re.search(r'[CD]:[/\\]+(?:Desktop|Users)',content):
            external.append(str(path.relative_to(root)))
    assert not external, f'External absolute path remains in current source: {external}'
    if require_figures:
        for frame in range(100):
            for path in (root/f'figs/raw/{frame:03d}.png',root/f'figs/intermediate/clrnet/{frame:03d}.jpg',root/f'figs/final/frames/{frame:03d}.jpg'):
                assert path.exists(), f'Missing frame figure {path}'
        assert (root/'查看全部结果.html').exists()
    report.update({'result_frames':len(rows),'finite_lane_points_checked':checked_points,
                   'causal_source_references_checked':source_checks,'summary':summaries,
                   'external_source_path_literals':external,'all_100_figures_checked':require_figures,
                   'status':'passed'})
    (result_dir/'release_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    return report


def make_manifest(root):
    root=Path(root).resolve()
    paths=[]
    for folder in ('codes','notebooks','datas','checkpoints','figs'):
        for p in sorted((root/folder).rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or '.ipynb_checkpoints' in p.parts:
                continue
            if p==root/'datas/release_manifest.json':
                continue
            # Runtime dependency manifest separately locks thousands of package files.
            relative=p.relative_to(root)
            if 'site-packages' in p.parts or 'python' in relative.parts[:4]:
                continue
            if len(relative.parts)>2 and relative.parts[:2]==('datas','runtime') and relative.parts[2] in ('cache','config','ipython','jupyter'):
                continue
            paths.append({'path':p.relative_to(root).as_posix(),'bytes':p.stat().st_size,'sha256':sha256(p)})
    for p in sorted(root.iterdir()):
        if p.is_file() and p.suffix.lower() in ('.txt','.html','.cmd'):
            paths.append({'path':p.name,'bytes':p.stat().st_size,'sha256':sha256(p)})
    value={'version':'2026-12-07','hash':'sha256','relative_to':'repository root','files':paths,
           'file_count':len(paths),'total_bytes':sum(p['bytes'] for p in paths)}
    (root/'datas/release_manifest.json').write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    return {'file_count':value['file_count'],'total_bytes':value['total_bytes']}


if __name__=='__main__':
    import argparse,sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--inputs-only',action='store_true');p.add_argument('--without-figures',action='store_true')
    a=p.parse_args();print(json.dumps(validate_inputs(a.root) if a.inputs_only else verify(a.root,require_figures=not a.without_figures),ensure_ascii=False,indent=2))
