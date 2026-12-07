"""Rebuild clear-weather color evidence with spatial splits before interpolation.

No neural outputs, fixed-width lines, snow estimates, global curve fit, or
cross-split interpolation are used. Original reference files are never edited.
"""
from pathlib import Path
import ast,csv,hashlib,importlib.util,json,sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter1d,median_filter

ROOT=None
OUT=None
REF=None
BASE=None
GEOMETRY=None
SPLITS=('train','calibration','test')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_csv(path,rows,fields=None):
    if fields is None:fields=list(rows[0]) if rows else []
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def write_json(path,obj):path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def role(s):
    if s < -4:return 'train'
    if -4 <= s < 0:return 'calibration'
    if s >= 0:return 'test'
    return 'outside_requested_support'

def build(repo, output):
    global ROOT,OUT,REF,BASE,GEOMETRY
    repo=Path(repo);ROOT=Path(output).parent;OUT=Path(output)
    REF=repo/'datas/clear_assistance/reference'
    BASE=repo/'datas/clear_reference'
    GEOMETRY=repo/'codes/geometry.py'
    OUT.mkdir(parents=True,exist_ok=True)
    old_files=[REF/n for n in ['clear_paint_search_corridors.json','visible_paint_polylines.json','visible_paint_points.csv','clear_visible_yellow_reference.csv','reference_metadata.json','road_frame.json','paired_poses.npz']]
    original_hashes={str(p):sha(p) for p in old_files}
    anchors={int(k):v for k,v in json.loads((REF/'clear_paint_search_corridors.json').read_text(encoding='utf8')).items()}
    from codes import geometry as g
    cal=g.load_calibration(BASE/'calib/calib')
    poses=np.load(REF/'paired_poses.npz')['clear']
    road=json.loads((REF/'road_frame.json').read_text(encoding='utf8'))
    axes=np.asarray(road['axes']);origin=np.asarray(road['origin_xy']);utm=np.asarray(road['world_origin_utm'])
    raw=[];all_peaks=[];planes=[];input_files=[];frame_counts=[]
    colors={'train':(240,150,35),'calibration':(45,205,85),'test':(65,160,255),'outside_requested_support':(150,150,150)}
    overlays=OUT/'overlays';overlays.mkdir(exist_ok=True)
    font=ImageFont.load_default(size=18)
    for frame,(ub,ut) in anchors.items():
        image_path=BASE/'labeled/image_00/data'/f'{frame:010d}.png'
        lidar_path=BASE/'labeled/lidar_points/data'/f'{frame:010d}.bin'
        image=np.asarray(Image.open(image_path).convert('RGB'))
        points=np.fromfile(lidar_path,dtype=np.float32).reshape(-1,4)
        plane=g.fit_ground_plane(points,seed=431+frame)
        planes.append({'frame':frame,'coefficients_z_ax_by_c':plane.coefficients.tolist(),'quality':plane.quality})
        col=np.minimum(image[:,:,0].astype(float),image[:,:,1].astype(float))-image[:,:,2]
        accepted=[]
        for v in range(540 if frame<54 else 580,{40:580,42:590,44:600,46:610,48:624,50:647,52:665}.get(frame,780)+1,2):
            prediction=ut+(v-580)*(ub-ut)/200;a=int(prediction-20);b=int(prediction+21)
            profile=gaussian_filter1d(np.mean(col[v-2:v+3],axis=0),1.2)
            bg=median_filter(profile,size=41);merit=profile-bg
            selected=a+np.argmax(merit[a:b]);strength=float(merit[selected]);yellow=float(profile[selected])
            if strength<2.3 or yellow<3.5:continue
            lo=max(a,selected-7);hi=min(b,selected+8);weights=np.maximum(merit[lo:hi]-.5*strength,0)
            if weights.sum()==0:continue
            u=float(np.sum(np.arange(lo,hi)*weights)/weights.sum())
            accepted.append([u,float(v),strength,yellow])
        # Deliberately no frame-wide polynomial fit or residual-based rejection.
        accepted=np.asarray(accepted,dtype=float).reshape(-1,4)
        xyz=g.pixel_to_ground(accepted[:,:2],plane,cal)
        world=g.transform_points(xyz,poses[frame])
        road_xy=(world[:,:2]-origin)@axes
        valid=np.isfinite(world).all(axis=1)&(xyz[:,0]>=4.5)&(xyz[:,0]<=25)&(xyz[:,1]>.1)&(xyz[:,1]<4)
        preview=Image.fromarray(image);draw=ImageDraw.Draw(preview)
        for i,(pix,local,w,r) in enumerate(zip(accepted,xyz,world,road_xy)):
            point_id=f'{frame:03d}_v{int(pix[1]):04d}'
            item={'point_id':point_id,'frame':frame,'u_px':float(pix[0]),'v_px':float(pix[1]),'color_contrast':float(pix[2]),'yellow_score':float(pix[3]),'geometry_valid':bool(valid[i])}
            if not valid[i]:
                item.update({'split':'geometry_invalid','rejection':'nonfinite or outside original local x[4.5,25], y(0.1,4) gate'})
                all_peaks.append(item);continue
            split=role(float(r[0]))
            item.update({'split':split,'s_m':float(r[0]),'y_m':float(r[1]),'local_x_m':float(local[0]),'local_y_m':float(local[1]),'local_z_m':float(local[2]),'world_relative_x_m':float(w[0]),'world_relative_y_m':float(w[1]),'world_relative_z_m':float(w[2]),'easting_utm_m':float(w[0]+utm[0]),'northing_utm_m':float(w[1]+utm[1]),'height_utm_m':float(w[2]+utm[2])})
            raw.append(item);all_peaks.append(item)
            u,v=pix[:2];draw.ellipse((u-2,v-2,u+2,v+2),fill=colors[split])
        draw.rectangle((15,15,1015,43),fill=(20,20,20))
        draw.text((22,18),f'Frame {frame} | orange: train s<-4 | green: calibration -4<=s<0 | blue: held-out test s>=0; score grid <=6.5',font=font,fill=(255,255,255))
        preview.save(overlays/f'frame_{frame:03d}.jpg',quality=93)
        frame_counts.append({'frame':frame,'raw_color_peaks':len(accepted),'geometry_valid_points':int(valid.sum()),**{s:sum(r['frame']==frame and r['split']==s for r in raw) for s in SPLITS}})
        input_files.extend([{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in [image_path,lidar_path]])
        print(frame,frame_counts[-1],flush=True)
    write_json(OUT/'raw_color_peaks_with_geometry_status.json',all_peaks)
    write_json(OUT/'raw_points_grouped.json',{s:[r for r in raw if r['split']==s] for s in (*SPLITS,'outside_requested_support')})
    write_csv(OUT/'raw_projected_points.csv',raw)
    write_csv(OUT/'frame_point_counts.csv',frame_counts)
    write_json(OUT/'clear_road_planes.json',planes)
    summaries={};all_interpolated=[];all_rows={};by_id={r['point_id']:r for r in raw}
    for split in SPLITS:
        selected=[r for r in raw if r['split']==split]
        write_csv(OUT/f'{split}_raw_points.csv',selected,fields=list(raw[0]))
        if split=='train':
            grid=np.arange(np.ceil(min(r['s_m'] for r in selected)*4)/4,-4.25+.001,.25) if selected else np.array([])
        elif split=='calibration':grid=np.arange(-4,-.25+.001,.25)
        else:grid=np.arange(0,6.5+.001,.25)
        interpolated=[]
        for frame in sorted(set(r['frame'] for r in selected)):
            samples=sorted((r for r in selected if r['frame']==frame),key=lambda r:r['s_m'])
            dedup=[]
            for row in samples:
                if not dedup or abs(row['s_m']-dedup[-1]['s_m'])>1e-10:dedup.append(row)
            sx=np.array([r['s_m'] for r in dedup])
            for station in grid:
                if len(sx)==0 or station<sx[0] or station>sx[-1]:continue
                j=int(np.searchsorted(sx,station,side='left'))
                if j<len(sx) and abs(sx[j]-station)<1e-10:
                    left=right=dedup[j];fraction=0.;gap=0.
                elif j==0 or j==len(sx):continue
                else:
                    left,right=dedup[j-1],dedup[j];gap=right['s_m']-left['s_m']
                    if gap>.85:continue
                    fraction=(station-left['s_m'])/gap
                y=left['y_m']+fraction*(right['y_m']-left['y_m'])
                wz=left['world_relative_z_m']+fraction*(right['world_relative_z_m']-left['world_relative_z_m'])
                interpolated.append({'split':split,'frame':frame,'s_m':float(station),'y_m':float(y),'world_relative_z_m':float(wz),'left_raw_point_id':left['point_id'],'right_raw_point_id':right['point_id'],'source_gap_m':float(gap)})
        write_csv(OUT/f'{split}_per_frame_samples.csv',interpolated,fields=['split','frame','s_m','y_m','world_relative_z_m','left_raw_point_id','right_raw_point_id','source_gap_m'])
        all_interpolated.extend(interpolated)
        rows=[]
        for station in grid:
            group=[r for r in interpolated if r['s_m']==float(station)]
            row={'split':split,'s_m':float(station),'supported':len(group)>=3,'n_frames':len(group),'y_m':'','reference_q05_m':'','reference_q95_m':'','std_across_frames_m':'','mad_scale_m':'','clear_frames':','.join(str(r['frame']) for r in group),'world_relative_x_m':'','world_relative_y_m':'','world_relative_z_m':'','missing_reason':'' if len(group)>=3 else 'fewer_than_3_independently_interpolated_frames'}
            if len(group)>=3:
                yy=np.array([r['y_m'] for r in group]);mid=float(np.median(yy));xy=origin+np.array([station,mid])@axes.T
                row.update({'y_m':mid,'reference_q05_m':float(np.quantile(yy,.05)),'reference_q95_m':float(np.quantile(yy,.95)),'std_across_frames_m':float(np.std(yy,ddof=1)),'mad_scale_m':float(1.4826*np.median(abs(yy-mid))),'world_relative_x_m':float(xy[0]),'world_relative_y_m':float(xy[1]),'world_relative_z_m':float(np.median([r['world_relative_z_m'] for r in group]))})
            rows.append(row)
        write_csv(OUT/f'{split}.csv',rows)
        supported=[r for r in rows if r['supported']]
        write_csv(OUT/f'{split}_supported.csv',supported,fields=list(rows[0]) if rows else [])
        all_rows[split]=rows
        summaries[split]={'raw_points':len(selected),'raw_frames':sorted(set(r['frame'] for r in selected)),'raw_s_range_m':[min(r['s_m'] for r in selected),max(r['s_m'] for r in selected)] if selected else None,'grid_rows':len(rows),'supported_rows':len(supported),'supported_s_range_m':[supported[0]['s_m'],supported[-1]['s_m']] if supported else None,'missing_grid_s_m':[r['s_m'] for r in rows if not r['supported']]}
    # Audit the actual endpoints that generated every per-frame sample.
    for row in all_interpolated:
        lhs,rhs=by_id[row['left_raw_point_id']],by_id[row['right_raw_point_id']]
        assert lhs['split']==rhs['split']==row['split']
        assert lhs['frame']==rhs['frame']==row['frame']
        assert row['source_gap_m']<=.85+1e-12
        assert min(lhs['s_m'],rhs['s_m'])-1e-10<=row['s_m']<=max(lhs['s_m'],rhs['s_m'])+1e-10
        assert role(row['s_m'])==row['split']
    for split in SPLITS:
        for row in all_rows[split]:
            assert row['supported']==(row['n_frames']>=3)
            assert (row['y_m']=='')==(not row['supported'])
    assert all(sha(p)==value for p,value in original_hashes.items())
    metadata={'purpose':'Independent spatial train/calibration/test clear visible-paint evidence for clear-assisted state initialization; not a predictor and not neural training labels generated from fixed width','input_sequence':'2018_04_02/0070','frames':list(anchors),'anchors_preserved':anchors,'color_settings':{'search_actual_half_width_px':20,'row_step_px':2,'profile_gaussian_sigma':1.2,'background_median_size':41,'minimum_strength':2.3,'minimum_yellow_score':3.5,'centroid_half_window_px':7,'centroid_subtraction_fraction':.5},'removed_processing':['Whole-frame quadratic least_squares fit','Whole-frame residual <=4px outlier filter'],'preserved_geometry_gate':'local_x 4.5..25m inclusive; local_y >0.1m and <4m; finite own-date plane projection','coordinate_units':{'u_px':'original undistorted image pixel u','v_px':'original undistorted image pixel v','s_m':'meters along initial snow-heading road axis','y_m':'meters left of that road axis','world_relative_xyz':'meters relative to world_origin_utm','easting_northing_height_utm':'meters'},'road_frame':road,'split_rule_raw':{'train':'s < -4.0','calibration':'-4.0 <= s < 0.0','test':'s >= 0.0; all remaining held-out raw evidence','outside':'none among geometry-valid points; evaluation grid alone ends at6.5'},'split_rule_grid':{'spacing_m':.25,'train':'s <= -4.25, starting at first 0.25m grid inside raw train support','calibration':'-4.0..-0.25','test':'0.0..6.5'},'interpolation':'After raw split only; each frame separately; linear within actual endpoint spans; neighboring source-point s gap <=0.85m; no extrapolation or cross-split interpolation','aggregation':'At least 3 distinct frames; median and q05/q95/std/MAD across those frame values; no across-frame outlier selection','uncovered':'Grid retained with empty y/scatter columns and supported=False; *_supported.csv offers only supported rows','interpretation':'Semiautomatic visible-color ridge evidence, not surveyed truth; scatter is cross-frame projection variation, not calibrated accuracy','splits':summaries,'raw_total_projected':len(raw),'raw_total_color_peaks':len(all_peaks),'geometry_invalid':sum(not r['geometry_valid'] for r in all_peaks),'outside_requested_support':sum(r['split']=='outside_requested_support' for r in raw),'source_reference_files_unchanged':original_hashes,'source_inputs':input_files,'snow_lane_outputs_used':False,'fixed_lane_width_used':False,'neural_training_performed':False}
    write_json(OUT/'metadata.json',metadata)
    audit={'passed':True,'anchors_and_color_settings_preserved':True,'global_polynomial_filter_removed':True,'raw_points_disjoint_by_spatial_split':True,'all_interpolation_endpoints_same_split_and_frame':True,'max_interpolation_source_gap_m':max((r['source_gap_m'] for r in all_interpolated),default=0),'cross_split_interpolation_count':0,'extrapolation_count':0,'minimum_frames_enforced':3,'unsupported_values_empty':True,'original_reference_hashes_unchanged':True,'grid_counts':{s:{'total':summaries[s]['grid_rows'],'supported':summaries[s]['supported_rows']} for s in SPLITS},'units':'pixels and meters as declared in metadata.json'}
    write_json(OUT/'verification.json',audit)
    artifact_files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='manifest.json']
    manifest={'root':str(OUT),'files':[{'path':str(p.relative_to(OUT)).replace('\\','/'),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(artifact_files)],'generator':{'path':str(Path(__file__)),'sha256':sha(Path(__file__))},'original_sources_unchanged':True,'labels_not_neural_predictions':True}
    write_json(OUT/'manifest.json',manifest)
    print(json.dumps({'splits':summaries,'audit':audit},indent=2),flush=True)


