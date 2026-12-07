"""Evaluate the identified physical marking against frozen clear paint reference.

No fitting or prediction changes occur. Positions are compared at common world
road stations, restricted to the current camera/ground ROI and actual curve
support. Raw Monte Carlo quantile bounds and expanded fuzzy support are scored
separately. The clear reference is a visible-paint reconstruction, not a survey.
"""
from pathlib import Path
import argparse,csv,hashlib,json,sys
from collections import Counter
import numpy as np
from PIL import Image


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [clean(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,(bool,np.bool_)):return bool(value)
    if isinstance(value,(int,np.integer)):return int(value)
    return value


def write_csv(path,rows):
    if not rows:return
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(clean(rows))


def supported_interp(stations,x,y,intervals,T,plane,origin,axes):
    """Transform each contiguous, finite supported polyline, then interpolate.

    NaNs and declared support gaps terminate a piece. Neither extrapolation nor
    interpolation across a missing interval is allowed. Ambiguous nonmonotone
    world-station pieces are not scored.
    """
    from codes.geometry import transform_points
    x=np.asarray(x,float);y=np.asarray(y,float);stations=np.asarray(stations,float)
    result=np.full(len(stations),np.nan)
    if len(x)!=len(y) or len(x)<2:return result
    for lo,hi in intervals:
        finite=np.isfinite(x)&np.isfinite(y)&(x>=lo-1e-9)&(x<=hi+1e-9)
        idx=np.flatnonzero(finite)
        if len(idx)<2:continue
        for run in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1):
            if len(run)<2:continue
            xx,yy=x[run],y[run]
            xyz=np.column_stack((xx,yy,plane[0]*xx+plane[1]*yy+plane[2]))
            world=transform_points(xyz,T);road=(world[:,:2]-origin)@axes
            ds=np.diff(road[:,0])
            if np.all(ds < -1e-9):road=road[::-1]
            elif not np.all(ds > 1e-9):continue
            use=(stations>=road[0,0]-1e-9)&(stations<=road[-1,0]+1e-9)
            result[use]=np.interp(stations[use],road[:,0],road[:,1])
    return result


def reference_visibility(stations,values,T,plane,origin,axes,g,image_size):
    from codes.geometry import transform_points
    xy=np.column_stack((stations,values))@axes.T+origin
    normal=T[:3,:3]@np.array([-plane[0],-plane[1],1.])
    on_plane=transform_points(np.array([[0.,0.,plane[2]]]),T)[0]
    z=(normal@on_plane-xy@normal[:2])/normal[2]
    local=transform_points(np.column_stack((xy,z)),np.linalg.inv(T))
    uv=g.ground_to_pixel(local);width,height=image_size
    bottom=min(754,height);top=round(bottom*270/590)
    visible=np.isfinite(uv).all(1)&(local[:,0]>=4.5)&(local[:,0]<=16.)&(
        np.abs(local[:,1])<7.)&(uv[:,0]>=0)&(uv[:,0]<width)&(uv[:,1]>=top)&(uv[:,1]<bottom)
    return visible,local,uv


def metrics(rows):
    eligible=[r for r in rows if r['eligible']]
    points=[r for r in eligible if r['point_available']]
    intervals=[r for r in eligible if r['quantile_interval_available']]
    fuzzy=[r for r in eligible if r['fuzzy_interval_available']]
    avg=lambda rr,k:float(np.mean([r[k] for r in rr])) if rr else None
    stations=sorted(set(r['station_m'] for r in eligible))
    station_rows=[]
    for station in stations:
        e=[r for r in eligible if r['station_m']==station]
        p=[r for r in e if r['point_available']]
        q=[r for r in e if r['quantile_interval_available']]
        f=[r for r in e if r['fuzzy_interval_available']]
        station_rows.append(dict(station_m=station,mean_squared_error_m2=avg(p,'squared_error_m2'),
            mae_m=avg(p,'absolute_error_m'),bias_m=avg(p,'error_m'),PICP90=avg(q,'quantile_covered'),
            MPIW_m=avg(q,'quantile_width_m'),IS90_m=avg(q,'interval_score90_m'),
            fuzzy_coverage=avg(f,'fuzzy_covered'),fuzzy_width_m=avg(f,'fuzzy_width_m'),
            point_availability=len(p)/len(e),interval_availability=len(q)/len(e),
            effective_quantile_coverage=sum(r['quantile_covered'] for r in q)/len(e),
            eligible_samples=len(e),point_samples=len(p),interval_samples=len(q)))
    def mean_station(key):
        values=[r[key] for r in station_rows if r[key] is not None]
        return float(np.mean(values)) if values else None
    mse=mean_station('mean_squared_error_m2')
    balanced=dict(RMSE_m=np.sqrt(mse) if mse is not None else None,
        MAE_m=mean_station('mae_m'),bias_m=mean_station('bias_m'),
        PICP90=mean_station('PICP90'),MPIW_m=mean_station('MPIW_m'),IS90_m=mean_station('IS90_m'),
        fuzzy_support_coverage=mean_station('fuzzy_coverage'),fuzzy_support_mean_width_m=mean_station('fuzzy_width_m'),
        point_availability=mean_station('point_availability'),interval_availability=mean_station('interval_availability'),
        effective_quantile_coverage=mean_station('effective_quantile_coverage'))
    pooled=dict(RMSE_m=np.sqrt(avg(points,'squared_error_m2')) if points else None,
        MAE_m=avg(points,'absolute_error_m'),bias_m=avg(points,'error_m'),
        PICP90=avg(intervals,'quantile_covered'),MPIW_m=avg(intervals,'quantile_width_m'),
        IS90_m=avg(intervals,'interval_score90_m'),fuzzy_support_coverage=avg(fuzzy,'fuzzy_covered'),
        fuzzy_support_mean_width_m=avg(fuzzy,'fuzzy_width_m'))
    return dict(eligible_frame_station_samples=len(eligible),point_samples=len(points),
        quantile_interval_samples=len(intervals),fuzzy_interval_samples=len(fuzzy),
        eligible_frames=len(set(r['frame'] for r in eligible)),output_frames=len(set(r['frame'] for r in points)),
        eligible_unique_stations=len(stations),output_unique_stations=len(set(r['station_m'] for r in points)),
        interval_unique_stations=len(set(r['station_m'] for r in intervals)),
        station_balanced=balanced,frame_station_pooled=pooled),station_rows


def evaluate(root,results,historical=False):
    root=Path(root).resolve();results=Path(results).resolve();sys.path.insert(0,str(root))
    from codes.geometry import Geometry
    prediction=results/'sequence_results.jsonl'
    frozen_hash=sha(prediction)  # Freeze prediction before opening any test file.
    predictions=[json.loads(line) for line in prediction.read_text(encoding='utf8').splitlines() if line]
    if [r['frame'] for r in predictions]!=list(range(100)):
        raise ValueError('Evaluation requires a complete 100-frame record, including unavailable frames')
    assets=root/'datas/clear_assistance'
    scope=json.loads((assets/'prior_scope.json').read_text(encoding='utf8'))
    road=json.loads((assets/'reference/road_frame.json').read_text(encoding='utf8'))
    origin=np.asarray(road['origin_xy']);axes=np.asarray(road['axes'])
    target_id=scope['physical_marking_id'];g=Geometry(root/'datas/cadc')
    ground_path=root/'datas/derived/preparation/observations/ground_quality.jsonl'
    ground={}
    if ground_path.exists():
        ground={int(r['frame']):np.asarray(r['coefficients']) for r in map(json.loads,ground_path.read_text().splitlines())}
    paths=[('strict_test',assets/'labels/test_supported.csv')]
    if historical:paths.append(('historical_reference_sensitivity',assets/'reference/clear_visible_yellow_reference.csv'))
    out=results/'reference_evaluation';out.mkdir(parents=True,exist_ok=True)
    report=dict(prediction_sha256=frozen_hash,reference_kind='Semiautomatic clear-weather visible-paint reconstruction; not surveyed ground truth.',
        physical_marking_id=target_id,error_interpretation='Includes clear/snow coordinate registration and image-to-road projection errors.',
        right_marking_accuracy_available=False,center_accuracy_available=False,
        no_prediction_refit_or_reference_based_selection=True,
        same_physical_identity_required=True,nominal_quantile_content=.90,
        interpolation='Separate finite supported polylines in fixed-world coordinates, with no extrapolation or bridging gaps.',
        quantile_scoring='Transform the unexpanded pointwise Q05/Q95 boundary curves to common world-road sections; score that geometric envelope. It is distinct from the optionally expanded fuzzy support.',
        visibility='Reference XY lifted onto each current snow road plane; local x [4.5,16] m, abs(y)<7 m and actual CLRNet crop inside the image.',
        aggregation='Primary results give every eligible physical road station equal weight after averaging repeated views. Pooled frame-station metrics are also retained.',
        sources={})
    summary_table=[]
    for name,reference in paths:
        with reference.open(encoding='utf-8-sig',newline='') as f:labels=list(csv.DictReader(f))
        labels=[r for r in labels if float(r['s_m'])>=scope['prediction_support_world_s_m'][0] and float(r['s_m'])<=scope['prediction_support_world_s_m'][1]]
        labels.sort(key=lambda r:float(r['s_m']))
        stations=np.array([float(r['s_m']) for r in labels]);reference_y=np.array([float(r['y_m']) for r in labels])
        samples=[];frame_status=[]
        for row in predictions:
            frame=int(row['frame']);T=g.poses_world_lidar[g.frame_index(frame)]
            if not np.allclose(T,row['pose_world_lidar'],rtol=0,atol=1e-8):raise ValueError('Stored/current pose mismatch')
            plane=ground.get(frame)
            if plane is None:plane=g.fit_ground(frame).coefficients;ground[frame]=plane
            with Image.open(g.image_path(frame)) as image:size=image.size
            visible,local,uv=reference_visibility(stations,reference_y,T,plane,origin,axes,g,size)
            line=row.get('clear_target',{})
            identified=line.get('physical_marking_id')==target_id and line.get('status')!='unavailable'
            values={key:np.full(len(stations),np.nan) for key in ['mode','q05','q95','fuzzy_lower','fuzzy_upper']}
            if identified:
                x=np.asarray(line['x_m'],float);support=line['support_intervals_m']
                fields={'mode':'mode_m','q05':'q05_m' if 'q05_m' in line else 'lower_m',
                        'q95':'q95_m' if 'q95_m' in line else 'upper_m',
                        'fuzzy_lower':'fuzzy_lower_m','fuzzy_upper':'fuzzy_upper_m'}
                for key,field in fields.items():
                    if field in line:values[key]=supported_interp(stations,x,line[field],support,T,plane,origin,axes)
            predicted_visible,_,_=reference_visibility(stations,values['mode'],T,plane,origin,axes,g,size)
            frame_samples=[]
            for k,station in enumerate(stations):
                m,lo,hi,fl,fu=[values[field][k] for field in ['mode','q05','q95','fuzzy_lower','fuzzy_upper']]
                # Reversed travel can reverse the lateral axis. Compare the
                # transformed geometric envelope, not left/right field names.
                if np.isfinite(lo+hi):lo,hi=min(lo,hi),max(lo,hi)
                if np.isfinite(fl+fu):fl,fu=min(fl,fu),max(fl,fu)
                eligible=bool(visible[k]);point=eligible and np.isfinite(m) and bool(predicted_visible[k])
                interval=point and np.isfinite(lo+hi) and lo<=hi
                fuzzy=point and np.isfinite(fl+fu) and fl<=fu
                reason='outside_current_camera_or_ground_roi' if not eligible else 'physical_marking_not_available' if not identified else 'outside_supported_curve' if not np.isfinite(m) else 'predicted_point_outside_camera_roi' if not predicted_visible[k] else 'point_only_quantile_unavailable' if not interval else 'evaluated'
                error=m-reference_y[k] if point else np.nan
                r=dict(frame=frame,time_s=row['time_s'],station_m=float(station),reference_y_m=float(reference_y[k]),
                    eligible=eligible,point_available=bool(point),quantile_interval_available=bool(interval),
                    fuzzy_interval_available=bool(fuzzy),status=reason,track_status=line.get('status','unavailable'),
                    track_id=line.get('track_id'),physical_marking_id=line.get('physical_marking_id'),
                    mode_m=m if point else np.nan,q05_m=lo if interval else np.nan,q95_m=hi if interval else np.nan,
                    error_m=error,absolute_error_m=abs(error),squared_error_m2=error*error,
                    quantile_covered=bool(interval and lo<=reference_y[k]<=hi),quantile_width_m=hi-lo if interval else np.nan,
                    interval_score90_m=(hi-lo+20*max(lo-reference_y[k],0)+20*max(reference_y[k]-hi,0)) if interval else np.nan,
                    fuzzy_lower_m=fl if fuzzy else np.nan,fuzzy_upper_m=fu if fuzzy else np.nan,
                    fuzzy_covered=bool(fuzzy and fl<=reference_y[k]<=fu),fuzzy_width_m=fu-fl if fuzzy else np.nan,
                    reference_local_x_m=float(local[k,0]),reference_local_y_m=float(local[k,1]),
                    reference_u_px=float(uv[k,0]),reference_v_px=float(uv[k,1]))
                samples.append(r);frame_samples.append(r)
            n=sum(r['point_available'] for r in frame_samples);ni=sum(r['quantile_interval_available'] for r in frame_samples)
            frame_status.append(dict(frame=frame,time_s=row['time_s'],reference_visible_stations=int(visible.sum()),
                matched_point_stations=n,matched_quantile_stations=ni,
                matched_fuzzy_stations=sum(r['fuzzy_interval_available'] for r in frame_samples),
                physical_identity_available=identified,track_status=line.get('status','unavailable'),
                evaluation_status='evaluated' if ni else 'point_only' if n else 'no_visible_reference' if not visible.any() else 'no_matching_supported_prediction'))
        result,per_station=metrics(samples)
        result['reference_sha256']=sha(reference);result['reference_path']=reference.relative_to(root).as_posix()
        result['frames_total']=100;result['frame_status_counts']=dict(Counter(r['evaluation_status'] for r in frame_status))
        result['evaluated_frame_track_status_counts']=dict(Counter(r['track_status'] for r in frame_status if r['matched_point_stations']))
        result['comparison_role']='primary held-out spatial test reference' if name=='strict_test' else 'sensitivity to the unchanged historical reference; not a separate model baseline'
        report['sources'][name]=result
        write_csv(out/f'{name}_frame_station_samples.csv',samples)
        write_csv(out/f'{name}_frame_status.csv',frame_status)
        write_csv(out/f'{name}_station_metrics.csv',per_station)
        summary_table.append(dict(reference=name,**result['station_balanced'],
            unique_stations=result['output_unique_stations'],frames=result['output_frames'],
            point_samples=result['point_samples'],quantile_samples=result['quantile_interval_samples']))
    assert sha(prediction)==frozen_hash,'Evaluation altered predictions'
    write_csv(out/'accuracy_table.csv',summary_table)
    (out/'metrics.json').write_text(json.dumps(clean(report),ensure_ascii=False,indent=2),encoding='utf8')
    return clean(report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--results',type=Path)
    p.add_argument('--historical-sensitivity',action='store_true')
    a=p.parse_args();results=a.results or a.root/'datas/derived/current'
    report=evaluate(a.root,results,a.historical_sensitivity)
    print(json.dumps(report['sources'],ensure_ascii=False,indent=2))

if __name__=='__main__':main()
