"""Export every legacy CLRNet core candidate as position measurements only.

Inputs: snowy detections, snowy LiDAR planes/calibration/poses. This script does
not load clear images, reference CSVs, evaluation files, or lane-position priors.
No curvature fitting, side selection, width completion or extrapolation occurs.
"""
from pathlib import Path
import sys,json,hashlib
from collections import Counter
import numpy as np

REPO=None
OUT=None
from codes.geometry import Geometry,transform_points
from .observation_utils import input_segment_ids,segment_ids_after_mask,merge_intervals,serial


def build(repo, output):
    global REPO,OUT
    REPO=Path(repo);OUT=Path(output)
    OUT.mkdir(parents=True,exist_ok=True)
    source=REPO/'datas/derived/detections.json'
    planes_file=OUT/'ground_quality.jsonl'
    g=Geometry(REPO/'datas/cadc')
    # Refit all 100 local road planes from packaged LiDAR, using unchanged seeds.
    with planes_file.open('w',encoding='utf8') as stream:
        for frame in range(100):
            plane=g.fit_ground(frame)
            row=dict(frame=frame,coefficients=plane.coefficients,coefficient_covariance=plane.coefficient_covariance,**plane.quality)
            stream.write(json.dumps(serial(row),allow_nan=False)+'\n')
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    detections=json.loads(source.read_text(encoding='utf8'))
    planes={r['frame']:r for r in map(json.loads,planes_file.read_text().splitlines())}
    g=Geometry(REPO/'datas/cadc')
    first=g.poses_world_lidar[g.frame_index(0)]
    forward=first[:2,0]/np.linalg.norm(first[:2,0])
    axes=np.column_stack([forward,[-forward[1],forward[0]]]);origin=first[:2,3]
    frame_index=[];rejected=[];count=0;all_points=0;short=0;frame9=[]
    with (OUT/'all_raw_observations.jsonl').open('w',encoding='utf8') as stream:
        for frame in sorted(map(int,detections)):
            plane=planes[frame];coef=np.array(plane['coefficients'])
            vector=np.array([-coef[0],-coef[1],1.,-coef[2]])
            fi=g.frame_index(frame);T=g.poses_world_lidar[fi];observations=[]
            for did,row in enumerate(detections[str(frame)]):
                source_uv=np.asarray(row['uv'],float)
                # Legacy detector's 72 source-image row anchors have this fixed
                # spacing. Declare it so missing anchors never reconnect.
                ids=input_segment_ids(dict(row,nominal_row_step_px=409/71),source_uv)
                xyz=g.pixel_to_ground(source_uv,vector)
                valid=(np.isfinite(xyz).all(1)&(xyz[:,0]>=4.5)&(xyz[:,0]<=16.)&(abs(xyz[:,1])<7.))
                if valid.sum()<2:
                    rejected.append(dict(frame=frame,variant=row['variant'],detection_id=did,
                        valid_points=int(valid.sum()),reason='fewer_than_two_finite_points_inside_physical_roi'))
                    continue
                keep=np.flatnonzero(valid);segments=segment_ids_after_mask(ids,valid)
                xyz=xyz[valid];uv=source_uv[valid]
                world=transform_points(xyz,T);road=(world[:,:2]-origin)@axes
                support=[]
                for sid in np.unique(segments):
                    ix=np.flatnonzero(segments==sid);s=road[ix,0];dy=np.diff(s)
                    support.append(dict(segment_id=int(sid),point_indices=ix.tolist(),
                        source_anchor_indices=keep[ix].tolist(),uv=uv[ix].tolist(),
                        world_s_m=s.tolist(),world_y_m=road[ix,1].tolist(),
                        s_min_m=float(s.min()),s_max_m=float(s.max()),
                        monotonic_s=bool(len(s)<2 or np.all(dy>0) or np.all(dy<0))))
                intervals=merge_intervals([(s['s_min_m'],s['s_max_m']) for s in support])
                oid=f'original:{frame}:{did}'
                observation=dict(frame=frame,time_s=float(g.timestamps_s[fi]),variant=int(row['variant']),
                    score=float(row['score']),detection_id=did,observation_id=oid,
                    uv=uv,source_uv=source_uv,source_anchor_indices=keep,segment_ids=segments,
                    lidar_xyz_m=xyz,world_xyz_m=world,world_s_m=road[:,0],world_y_m=road[:,1],
                    world_road_sy_m=road,world_support_segments=support,world_support_intervals_m=intervals,
                    local_x_support_range_m=[float(xyz[:,0].min()),float(xyz[:,0].max())],
                    observed_x_span_m=float(np.ptp(xyz[:,0])),valid_point_count=len(xyz),
                    plane_coefficients=coef,plane_coefficient_covariance=plane['coefficient_covariance'],
                    plane_quality={k:v for k,v in plane.items() if k not in ('frame','coefficients','coefficient_covariance')},
                    pose_world_lidar=T,position_enu_std_m=g.pose_std['position_enu_std_m'][fi],
                    roll_pitch_azimuth_std_deg=g.pose_std['roll_pitch_azimuth_std_deg'][fi],
                    image_path=g.image_path(frame).relative_to(REPO).as_posix(),source_dataset='original_legacy_CLRNet_t025',
                    evidence_group=f'frame:{frame}',measurement_kind='unverified_network_core_anchor_positions',
                    core_only=True,predicted_extension_used=False,fitted_curve=False,
                    coordinates='world XYZ relative to initial snowy IMU UTM origin; world s/y in fixed snowy-first-LiDAR road axes')
                stream.write(json.dumps(serial(observation),allow_nan=False)+'\n')
                observations.append(oid);count+=1;all_points+=len(xyz);short+=int(np.ptp(xyz[:,0])<2.)
                if frame==9 and did in [18,23]:frame9.append(serial(observation))
            frame_index.append(dict(frame=frame,time_s=float(g.timestamps_s[fi]),
                input_candidates=len(detections[str(frame)]),retained_candidates=len(observations),observation_ids=observations))
    assert source_hash==hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(frame9)==2 and all(r['valid_point_count']==10 and r['observed_x_span_m']<2 for r in frame9)
    assert count+len(rejected)==sum(map(len,detections.values()))
    manifest=dict(input_file=str(source),input_sha256=source_hash,ground_file=str(planes_file),
        ground_sha256=hashlib.sha256(planes_file.read_bytes()).hexdigest(),
        output_file=str(OUT/'all_raw_observations.jsonl'),frames=len(frame_index),
        input_candidates=sum(map(len,detections.values())),retained_candidates=count,retained_points=all_points,
        retained_candidates_under_2m_span=short,rejected_candidates=len(rejected),
        selection_rule='At least 2 finite projected input points; 4.5<=LiDAR x<=16, abs(LiDAR y)<7. No span/slope/side/reference gate.',
        world_origin_utm_m=g.pose_std['utm_origin_m'],road_origin_xy_m=origin,road_axes=axes,
        no_clear_reference_read=True,no_test_based_candidate_selection=True,no_curve_fitting=True,
        no_width_prior=True,no_extrapolation=True,core_only=True,old_inputs_unchanged=True,
        provenance_note='These are the exact legacy CLRNet candidates used by the original baseline. Legacy postprocessing differs from the separately audited official decoder; no mixing or double-counting with corrected025 occurs.',
        correlation_note='All anchors of one curve and six augmentations of one frame are correlated. Do not assimilate them as independent images.',
        interpolation_note='Use each world_support_segments polyline separately; do not bridge missing anchors or assume a nonmonotonic segment is a single-valued y(s).',
        semantic_note='Detector positions are unverified candidate markings, not visible paint annotations.',
        frame9_observation_ids=[r['observation_id'] for r in frame9])
    for filename,value in [('manifest.json',manifest),('frame_index.json',frame_index),
                           ('rejected_candidates.json',rejected),('frame009_candidates.json',frame9)]:
        (OUT/filename).write_text(json.dumps(serial(value),ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(serial(manifest),ensure_ascii=False,indent=2))



