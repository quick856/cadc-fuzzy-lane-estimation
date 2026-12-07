"""Full-sequence independent-marking tracker with scoped clear assistance.

Preserved kernel: ego-motion propagation -> Huber Catmull--Rom fitting ->
GUM Monte Carlo propagation of TTA/plane/pose/residual/block uncertainty.
Necessary sequence extension: one-to-one gated Hungarian track association;
left/right roles are selected from independently supported marking tracks.
No missing side is generated from a lane-width constant.
"""
from pathlib import Path
import argparse,copy,json,sys,warnings
from collections import defaultdict,Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
try:
    from .sequence_core import CONFIG,GRID,basis,knot_vector,polynomial_matrix,fit_spline,plain,sha
except ImportError:
    from codes.sequence_core import CONFIG,GRID,basis,knot_vector,polynomial_matrix,fit_spline,plain,sha


def merged(intervals):
    result=[]
    for a,b in sorted(intervals):
        if b<=a:continue
        if result and a<=result[-1][1]+1e-8:result[-1][1]=max(b,result[-1][1])
        else:result.append([float(a),float(b)])
    return result


def intersection(a,b):
    return merged([[max(x,u),min(y,v)] for x,y in a for u,v in b if min(y,v)>max(x,u)])


def inside(x,intervals):
    x=np.asarray(x);ok=np.zeros(len(x),bool)
    for a,b in intervals:ok|=(x>=a-1e-8)&(x<=b+1e-8)
    return ok


def uncertainty_summary(samples, mode):
    """Keep propagated quantiles distinct from the optional triangular support.

    A nominal support endpoint can be absent in more than half the perturbed
    projections. Such endpoints retain a point estimate but no interval; no
    extrapolation is made. The fuzzy support contains the unchanged nominal
    estimate, while q05/q95 remain the actual Monte Carlo quantiles.
    """
    mode=np.asarray(mode,float);samples=np.asarray(samples,float)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        lo,hi=np.nanquantile(samples,[.05,.95],axis=0)
    count=np.isfinite(samples).sum(0)
    valid=(count>=len(samples)/2)&np.isfinite(mode)&np.isfinite(lo+hi)
    lo[~valid]=np.nan;hi[~valid]=np.nan
    included=valid&(mode>=lo)&(mode<=hi)
    fuzzy_lo=np.where(valid,np.minimum(lo,mode),np.nan)
    fuzzy_hi=np.where(valid,np.maximum(hi,mode),np.nan)
    return dict(lower_m=lo,upper_m=hi,q05_m=lo,q95_m=hi,
        fuzzy_lower_m=fuzzy_lo,fuzzy_upper_m=fuzzy_hi,
        valid_mc_draws=count,interval_valid_mask=valid,
        interval_status=['valid' if good else 'insufficient_supported_draws' for good in valid],
        centre_inside_quantile_interval=included,
        fuzzy_support_expanded=valid&~included,
        minimum_valid_draws=int(np.ceil(len(samples)/2)))


def polyline_support(xyz,segment_ids):
    result=[]
    for sid in np.unique(segment_ids):
        p=xyz[np.asarray(segment_ids)==sid]
        if len(p)>=2:result.append([float(p[:,0].min()),float(p[:,0].max())])
    return merged(result)


def robust_line(x,y,at):
    x=np.asarray(x);y=np.asarray(y);X=np.column_stack((np.ones(len(x)),x-at))
    if len(x)<2 or np.ptp(x)<1e-6:raise ValueError('insufficient linear support')
    b=np.linalg.lstsq(X,y,rcond=None)[0];w=np.ones(len(x))/len(x)
    for _ in range(20):
        r=y-X@b;scale=max(1e-6,1.4826*np.median(abs(r-np.median(r))))
        w=np.minimum(1.,1.345*scale/np.maximum(abs(r),1e-12));w/=w.sum()
        new=np.linalg.lstsq(X*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0]
        if np.max(abs(new-b))<1e-9:b=new;break
        b=new
    variance=float(w@((y-X@b)**2))
    if len(x)>2:variance*=len(x)/(len(x)-2)
    return b,variance*np.linalg.pinv(X.T@(w[:,None]*X))


class SequenceTracker:
    def __init__(self,repo_root,clear_assets=None,mc_draws=400,no_clear=False,limit_frames=None,observations=None):
        self.root=Path(repo_root).resolve();sys.path.insert(0,str(self.root))
        from codes.geometry import Geometry,transform_points,novatel_rotation
        self.transform_points=transform_points;self.novatel_rotation=novatel_rotation
        self.g=Geometry(self.root/'datas/cadc');self.cfg=dict(CONFIG,bootstrap_replicates=int(mc_draws))
        self.frames=list(map(int,self.g.frame_ids))[:limit_frames]
        self.assets=Path(clear_assets) if clear_assets else self.root/'datas/clear_assistance'
        prepared=self.root/'datas/derived/preparation'
        self.observation_dir=Path(observations) if observations else (prepared/'observations' if (prepared/'observations/all_raw_observations.jsonl').is_file() else self.assets/'observations')
        self.raw=defaultdict(list);self.ground={};self.ground_cov={};self.clusters={}
        self.prior=None;self.scope=None;self.prior_origin=None;self.prior_axes=None
        if not no_clear and (self.assets/'prior_scope.json').is_file():
            self.scope=json.loads((self.assets/'prior_scope.json').read_text(encoding='utf8'))
            prior_path=prepared/'filter/frozen_prior.json' if (prepared/'filter/frozen_prior.json').is_file() else self.assets/'filter/frozen_prior.json'
            self.prior=json.loads(prior_path.read_text(encoding='utf8'));self.prior_file=prior_path
            fr=json.loads((self.assets/'reference/road_frame.json').read_text(encoding='utf8'))
            self.prior_origin=np.array(fr['origin_xy']);self.prior_axes=np.array(fr['axes'])
        self._pose_draws={};self._plane_draws={};self._permutations={};self._residual_draws={}
        self._ensemble_cache={};self._nominal_cache={};self._sample_curve_cache={}
        self.retired=[];self.created=0;self.seen_ids=set();self.association_rows=[]
        self.prepare_observations()

    def prepare_observations(self):
        ground_file=self.observation_dir/'ground_quality.jsonl'
        if ground_file.is_file():
            for line in ground_file.read_text(encoding='utf-8-sig').splitlines():
                r=json.loads(line);f=int(r['frame'])
                if f in self.frames:
                    self.ground[f]=np.asarray(r['coefficients']);self.ground_cov[f]=np.asarray(r['coefficient_covariance'])
        cache=self.observation_dir/'all_raw_observations.jsonl'
        if cache.exists():
            for line in cache.read_text(encoding='utf-8-sig').splitlines():
                r=json.loads(line);f=int(r['frame'])
                if f not in self.frames:continue
                xyz=np.asarray(r['lidar_xyz_m']);uv=np.asarray(r['uv']);seg=np.asarray(r['segment_ids'])
                self.ground[f]=np.asarray(r['plane_coefficients']);self.ground_cov[f]=np.asarray(r['plane_coefficient_covariance'])
                self.raw[f].append(dict(frame=f,variant=int(r['variant']),score=float(r['score']),
                    observation_id=r['observation_id'],xyz_native=xyz,xyz=xyz,uv=uv,segments=seg,
                    support=polyline_support(xyz,seg)))
            self.observation_source='portable exact legacy CLRNet projected-anchor cache'
        else:
            detected=json.loads((self.root/'datas/derived/detections.json').read_text(encoding='utf8'))
            for f in self.frames:
                p=self.g.fit_ground(f);self.ground[f]=p.coefficients;self.ground_cov[f]=p.coefficient_covariance
                for i,r in enumerate(detected[str(f)]):
                    uv=np.asarray(r['uv']);xyz=self.g.pixel_to_ground(uv,p)
                    use=np.isfinite(xyz).all(1)&(xyz[:,0]>=4.5)&(xyz[:,0]<=16.)&(abs(xyz[:,1])<7.)
                    ids=np.flatnonzero(use)
                    if len(ids)<2:continue
                    seg=np.r_[0,np.cumsum(np.diff(ids)>1)]
                    q=xyz[use]
                    self.raw[f].append(dict(frame=f,variant=int(r['variant']),score=float(r['score']),
                        observation_id=f'original:{f}:{i}',xyz_native=q,xyz=q,uv=uv[use],segments=seg,
                        support=polyline_support(q,seg)))
            self.observation_source='reprojected repository legacy CLRNet detections with supplied sensor geometry'
        # Image-free frames still need their own LiDAR ground plane for motion
        # propagation and prior visibility; absence of a detection is not absence
        # of the frame's sensor geometry.
        for f in self.frames:
            if f not in self.ground:
                p=self.g.fit_ground(f);self.ground[f]=p.coefficients;self.ground_cov[f]=p.coefficient_covariance
        for f in self.frames:self.clusters[f]=self.make_clusters(f)

    def make_clusters(self,f):
        rows=[]
        for raw in self.raw[f]:
            if not raw['support']:continue
            r=dict(raw);q=r['xyz'];at=float(q[:,0].mean())
            try:b,_=robust_line(q[:,0],q[:,1],at)
            except ValueError:continue
            r['_b']=b;r['_at']=at;rows.append(r)
        groups=[]
        for r in sorted(rows,key=lambda r:-r['score']):
            choices=[]
            for j,group in enumerate(groups):
                best={}
                for q in group:
                    if q['variant'] not in best or q['score']>best[q['variant']]['score']:best[q['variant']]=q
                distances=[]
                for q in best.values():
                    overlap=intersection(r['support'],q['support'])
                    if not overlap:break
                    a,b=max(overlap,key=lambda ab:ab[1]-ab[0]);xx=np.linspace(a,b,9)
                    yy=r['_b'][0]+r['_b'][1]*(xx-r['_at'])
                    zz=q['_b'][0]+q['_b'][1]*(xx-q['_at'])
                    d=float(np.median(abs(yy-zz)));s=abs(r['_b'][1]-q['_b'][1])
                    if d>=.27 or s>=.2:break
                    distances.append(d+.5*s)
                else:
                    if distances:choices.append((float(np.median(distances)),j))
            if choices:groups[min(choices)[1]].append(r)
            else:groups.append([r])
        output=[]
        for number,group in enumerate(groups):
            best={}
            for r in group:
                if r['variant'] not in best or r['score']>best[r['variant']]['score']:best[r['variant']]=r
            reps=[best[k] for k in sorted(best)]
            if len(reps)<2:continue
            common=reps[0]['support']
            for r in reps[1:]:common=intersection(common,r['support'])
            if not common:continue
            a,b=max(common,key=lambda ab:ab[1]-ab[0]);mid=(a+b)/2
            params=[];Rres=[];Rplane=[]
            for r in reps:
                xyz=r['xyz'];bb,rr=robust_line(xyz[:,0],xyz[:,1],mid);params.append(bb);Rres.append(rr)
                J=np.empty((2,3));p=self.ground[f]
                for k in range(3):
                    values=[]
                    for sign in [-1.,1.]:
                        pp=p.copy();pp[k]+=sign*1e-5
                        q=self.g.pixel_to_ground(r['uv'],[-pp[0],-pp[1],1.,-pp[2]])
                        good=np.isfinite(q).all(1)
                        values.append(robust_line(q[good,0],q[good,1],mid)[0])
                    J[:,k]=(values[1]-values[0])/(2e-5)
                Rplane.append(J@self.ground_cov[f]@J.T)
            params=np.asarray(params);R=np.cov(params,rowvar=False)+np.mean(Rres,axis=0)+np.mean(Rplane,axis=0)
            R=(R+R.T)/2+np.eye(2)*1e-12
            records=[dict(r,weight=r['score']/len(reps)) for r in reps]
            assert len({r['variant'] for r in records})==len(records)
            assert sum(r['weight'] for r in records)<=1.+1e-10
            output.append(dict(cluster_id=f'{f:03d}_{number:03d}',frame=f,records=records,
                x_mid=float(mid),z=np.median(params,axis=0),R=R,support=common,
                strength=float(np.mean([r['score'] for r in reps]))*(.3+.7*len(reps)/6)))
        return output

    def to_anchor(self,records,anchor):
        return [dict(r,xyz=self.g.transform_between_frames(r['xyz_native'],r['frame'],anchor)) for r in records]

    def transformed_support(self,records,anchor):
        ranges=[]
        for r in self.to_anchor(records,anchor):ranges.extend(polyline_support(r['xyz'],r['segments']))
        return merged(ranges)

    def prior_parameters(self):
        m=np.asarray(self.prior['state_mean3']);P=np.asarray(self.prior['state_cov3x3']);line=m.copy();line[2]=0.
        C=np.zeros((3,3));C[:2,:2]=P[:2,:2]
        return [line,m],[C,P]

    def prior_local(self,s,values,anchor,pose=None,plane=None):
        xy=np.column_stack((s,values))@self.prior_axes.T+self.prior_origin
        T=self.g.poses_world_lidar[self.g.frame_index(anchor)] if pose is None else pose
        p=self.ground[anchor] if plane is None else plane
        normal=T[:3,:3]@np.array([-p[0],-p[1],1.]);point=self.transform_points(np.array([[0.,0.,p[2]]]),T)[0]
        z=(normal@point-xy@normal[:2])/normal[2]
        return self.transform_points(np.column_stack((xy,z)),np.linalg.inv(T))

    def prior_support(self,anchor,pose=None,plane=None):
        a,b=self.scope['prediction_support_world_s_m'];s=np.linspace(a,b,81)
        m,_=self.prior_parameters();q=self.prior_local(s,polynomial_matrix(s,self.prior['anchor_s'])@m[0],anchor,pose,plane)
        return [[float(q[:,0].min()),float(q[:,0].max())]]

    def prior_factor(self,anchor,knots,j,draw=None,pose=None,plane=None):
        means,covs=self.prior_parameters();m=means[j];P=covs[j]
        a,b=self.scope['prediction_support_world_s_m'];s=np.linspace(a,b,81);Hs=polynomial_matrix(s,self.prior['anchor_s'])
        nominal=self.prior_local(s,Hs@m,anchor,pose,plane);centre=float(nominal[:,0].mean())
        L=np.linalg.pinv(polynomial_matrix(nominal[:,0],centre))@basis(nominal[:,0],knots)
        def local(mm):
            p=self.prior_local(s,Hs@mm,anchor,pose,plane)
            return np.linalg.lstsq(polynomial_matrix(p[:,0],centre),p[:,1],rcond=None)[0]
        mu=local(m if draw is None else draw);J=np.empty((3,3))
        for k in range(3):
            step=np.zeros(3);step[k]=1e-5;J[:,k]=(local(m+step)-local(m-step))/(2e-5)
        cov=J@P@J.T
        if j==0:mu[2]=0.;cov[2,:]=0.;cov[:,2]=0.
        return dict(L=L,mean=mu,cov=(cov+cov.T)/2)

    def refit(self,state,frame,current_records=()):
        state=copy.deepcopy(state);state['records']=[r for r in state['records'] if r['frame']>=frame-self.cfg['map_window_frames']+1]+list(current_records)
        ids=[r['observation_id'] for r in state['records']]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate observation in a track objective')
        support=self.transformed_support(state['records'],state['anchor'])
        if state['prior_active']:support=merged(support+self.prior_support(state['anchor']))
        if not support:return None
        knots=knot_vector(support[0][0],support[-1][1]);records=self.to_anchor(state['records'],state['anchor'])
        models=[]
        for j in range(2 if state['prior_active'] else 1):
            fac=self.prior_factor(state['anchor'],knots,j) if state['prior_active'] else None
            models.append(fit_spline(records,self.cfg,prior=fac,knots=knots,support=[support[0][0],support[-1][1]]))
        state.update(models=models,support=support,version=state.get('version',0)+1)
        if not state['prior_active']:state['weights']=np.ones(1)
        if current_records:
            state['last_update']=frame;state['strength']=float(np.mean([r['score'] for r in current_records]));state['observed_ever']=True
        return state

    def new_track(self,frame,cluster=None,clear=False):
        tid=f'T{self.created:04d}';self.created+=1
        state=dict(track_id=tid,anchor=frame,records=[],prior_active=clear,clear_history_used=clear,
                   observed_ever=False,last_update=None,created=frame,strength=1. if clear else cluster['strength'],
                   weights=np.array([.5,.5]) if clear else np.ones(1),version=0,
                   physical_marking_id=self.scope['physical_marking_id'] if clear else None)
        return self.refit(state,frame,[] if cluster is None else cluster['records'])

    def dense_segments(self,state,frame,model=None,pose_anchor=None,pose_current=None,plane=None):
        model=state['models'][0] if model is None else model;p=self.ground[state['anchor']] if plane is None else plane
        T=self.g.relative_transform(state['anchor'],frame) if pose_anchor is None else np.linalg.inv(pose_current)@pose_anchor
        result=[]
        for a,b in state['support']:
            xx=np.linspace(a,b,max(12,int(np.ceil((b-a)/.08))+1));yy=basis(xx,model['knots'])@model['beta']
            xyz=np.column_stack((xx,yy,p[0]*xx+p[1]*yy+p[2]));q=self.transform_points(xyz,T)
            if np.any(np.diff(q[:,0])<=1e-8):continue
            result.append(q)
        return result

    def nominal(self,state,frame):
        key=(state['track_id'],state['version'],frame)
        if key in self._nominal_cache:return self._nominal_cache[key]
        segs=[self.dense_segments(state,frame,m) for m in state['models']]
        supports=[merged([[max(4.5,float(q[0,0])),min(16.,float(q[-1,0]))] for q in ss if q[-1,0]>=4.5 and q[0,0]<=16.]) for ss in segs]
        support=supports[0]
        for ss in supports[1:]:support=intersection(support,ss)
        x=np.unique(np.r_[GRID,[v for pair in support for v in pair]])
        x=x[inside(x,support)];means=[]
        for ss in segs:
            y=np.full(len(x),np.nan)
            for q in ss:
                use=(x>=q[0,0]-1e-8)&(x<=q[-1,0]+1e-8);y[use]=np.interp(x[use],q[:,0],q[:,1])
            means.append(y)
        mean=state['weights']@np.asarray(means) if len(x) else np.empty(0)
        out=dict(x=x,mode=mean,support=support,segments=segs)
        self._nominal_cache[key]=out;return out

    def prior_visible(self,frame):
        if self.prior is None:return False
        a,b=self.scope['prediction_support_world_s_m'];s=np.linspace(a,b,41);m,_=self.prior_parameters()
        q=self.prior_local(s,polynomial_matrix(s,self.prior['anchor_s'])@m[0],frame)
        return q[:,0].max()>=4.5 and q[:,0].min()<=16.

    def predict(self,state,frame):
        T=self.g.relative_transform(state['anchor'],frame);angle=abs(np.degrees(np.arctan2(T[1,0],T[0,0])))
        if angle>self.cfg['map_heading_limit_deg']:return None,'road_direction_changed'
        if state['prior_active'] and not self.prior_visible(frame):
            state=dict(state,prior_active=False)
            state=self.refit(state,frame)
            if state is None:return None,'clear_support_passed_without_snow_support'
        curve=self.nominal(state,frame)
        if not len(curve['x']):return None,'past_observed_segment_outside_current_range'
        return state,'motion_prediction'

    def gate(self,state,cluster,frame):
        records=self.to_anchor(cluster['records'],state['anchor']);metrics=[]
        for model in state['models']:
            errors=[]
            for r in records:
                q=r['xyz'];use=inside(q[:,0],state['support'])
                if use.sum()>=2:errors.append(float(np.median(abs(q[use,1]-basis(q[use,0],model['knots'])@model['beta']))))
            if not errors:metrics.append(dict(pass_gate=False));continue
            d=float(np.median(errors));segs=self.dense_segments(state,frame,model);mid=cluster['x_mid']
            q=next((p for p in segs if p[0,0]<=mid<=p[-1,0]),None)
            if q is None:metrics.append(dict(pass_gate=False));continue
            y=float(np.interp(mid,q[:,0],q[:,1]));slope=float(np.interp(mid,q[:,0],np.gradient(q[:,1],q[:,0])))
            # Transform the conditional spline Hessian covariance to local position/slope.
            point=np.array([[mid,y,float(np.interp(mid,q[:,0],q[:,2]))]])
            aa=self.g.transform_between_frames(point,frame,state['anchor'])[0,0];h=1e-4
            B=basis(np.array([aa]),model['knots'])[0];der=(basis(np.array([aa+h]),model['knots'])[0]-basis(np.array([aa-h]),model['knots'])[0])/(2*h)
            der2=(basis(np.array([aa+h]),model['knots'])[0]-2*B+basis(np.array([aa-h]),model['knots'])[0])/(h*h)
            T=self.g.relative_transform(state['anchor'],frame);p=self.ground[state['anchor']]
            A=T[0,0]+T[0,2]*p[0];BB=T[0,1]+T[0,2]*p[1]
            C=T[1,0]+T[1,2]*p[0];D=T[1,1]+T[1,2]*p[1]
            yp=float(der@model['beta']);ypp=float(der2@model['beta']);den=A+BB*yp
            dxa=-BB/den*B
            H=np.vstack(((D-slope*BB)*B,(D*A-C*BB)/(den*den)*(der+ypp*dxa)))
            P=H@model['cov']@H.T
            R=cluster['R'].copy()
            if state['prior_active']:R[0,0]+=float(self.prior['train_R_m2'])
            S=P+R;delta=cluster['z']-[y,slope];nis=float(delta@np.linalg.solve(S,delta));sg,ld=np.linalg.slogdet(S)
            heading=abs(float(np.degrees(np.arctan(cluster['z'][1])-np.arctan(slope))))
            good=d<=.65 and heading<=15. and nis<=self.cfg['innovation_gate_95_df2']
            metrics.append(dict(distance_m=d,heading_difference_deg=heading,nis=nis,
                loglik=-.5*(nis+ld+2*np.log(2*np.pi)) if sg>0 else -np.inf,pass_gate=good))
        valid=[m for m in metrics if m['pass_gate']]
        return (min(m['distance_m'] for m in valid) if valid else None),metrics

    def match(self,states,clusters,frame):
        if not states or not clusters:return {},set(),[]
        nt=len(states);nc=len(clusters);cost=np.full((nt,nc+nt),.65+1e-9);cost[:,:nc]=1e6
        details={};log=[]
        for i,state in enumerate(states):
            for j,c in enumerate(clusters):
                value,metrics=self.gate(state,c,frame);details[i,j]=metrics
                log.append(dict(frame=frame,track_id=state['track_id'],cluster_id=c['cluster_id'],metrics=metrics,
                                admitted=value is not None,assigned=False))
                if value is not None:cost[i,j]=value
        rows,cols=linear_sum_assignment(cost);matched={};used=set()
        for i,j in zip(rows,cols):
            if j>=nc or cost[i,j]>.65:continue
            matched[i]=(j,details[i,j]);used.add(j)
            next(r for r in log if r['track_id']==states[i]['track_id'] and r['cluster_id']==clusters[j]['cluster_id'])['assigned']=True
        return matched,used,log

    def pose_draw(self,frame,j):
        key=(frame,j)
        if key not in self._pose_draws:
            rng=np.random.default_rng(self.cfg['seed']+frame*100003+j*1009+1);i=self.g.frame_index(frame)
            T=self.g.poses_world_imu[i].copy();T[:3,3]+=rng.normal(0,self.g.pose_std['position_enu_std_m'][i])
            T[:3,:3]=self.novatel_rotation(self.g.novatel[i,7:10]+rng.normal(0,self.g.pose_std['roll_pitch_azimuth_std_deg'][i]))
            self._pose_draws[key]=T@np.linalg.inv(self.g.calibration.T_lidar_imu)
        return self._pose_draws[key]

    def plane_draw(self,frame,j):
        key=(frame,j)
        if key not in self._plane_draws:
            rng=np.random.default_rng(self.cfg['seed']+frame*100003+j*1009+2)
            self._plane_draws[key]=rng.multivariate_normal(self.ground[frame],self.ground_cov[frame])
        return self._plane_draws[key]

    def variant_order(self,frame,j):
        key=(frame,j)
        if key not in self._permutations:
            self._permutations[key]=np.random.default_rng(self.cfg['seed']+frame*100003+j*1009+3).permutation(6)
        return self._permutations[key]

    def ensemble(self,state):
        key=(state['track_id'],state['version'])
        if key in self._ensemble_cache:return self._ensemble_cache[key]
        history=sorted(set(r['frame'] for r in state['records']));anchor=state['anchor'];draws=[]
        block=2 if len(history)>1 and all(b-a==1 for a,b in zip(history[:-1],history[1:])) else 1
        means,covs=self.prior_parameters() if state['prior_active'] else (None,None)
        for j in range(self.cfg['bootstrap_replicates']):
            rng=np.random.default_rng(self.cfg['seed']+j*1009+7);cached={};Ta=self.pose_draw(anchor,j)
            for f in history:
                available=[r for r in state['records'] if r['frame']==f];variants={r['variant'] for r in available}
                v=next(int(v) for v in self.variant_order(f,j) if v in variants);chosen=[r for r in available if r['variant']==v]
                total=sum(r['weight'] for r in available);denom=sum(r['weight'] for r in chosen)
                p=self.plane_draw(f,j);tf=np.linalg.inv(Ta)@self.pose_draw(f,j)
                shift=np.random.default_rng(self.cfg['seed']+f*100003+j*1009+4).normal()*max(.03,max(m['residual'] for m in state['models']))
                cached[f]=[]
                for r in chosen:
                    xyz=self.g.pixel_to_ground(r['uv'],[-p[0],-p[1],1.,-p[2]])
                    xyz=self.transform_points(xyz,tf);ok=np.isfinite(xyz).all(1)
                    if ok.sum()<2:continue
                    xyz=xyz[ok];xyz[:,1]+=shift
                    cached[f].append(dict(r,xyz=xyz,weight=r['weight']*total/denom))
            sampled=[];picked=[]
            while len(picked)<len(history):
                start=int(rng.integers(max(1,len(history)-block+1)));picked.extend(history[start:start+block])
            for f in picked[:len(history)]:sampled.extend(cached[f])
            component=int(rng.choice(len(state['models']),p=state['weights']));model=state['models'][component]
            factor=None
            if state['prior_active']:
                prior_draw=rng.multivariate_normal(means[component],covs[component]);factor=self.prior_factor(anchor,model['knots'],component,prior_draw,Ta,self.plane_draw(anchor,j))
            if not sampled and factor is None:draws.append(None);continue
            fit=fit_spline(sampled,self.cfg,prior=factor,knots=model['knots'],support=[model['xmin'],model['xmax']])
            draws.append(fit)
        result=dict(models=draws,history=history,temporal_block_length=block,temporal_bootstrap_degenerate=len(history)<=1)
        self._ensemble_cache[key]=result;return result

    def sampled_curves(self,state,frame,x):
        key=(state['track_id'],state['version'],frame,tuple(x))
        if key in self._sample_curve_cache:return self._sample_curve_cache[key]
        ensemble=self.ensemble(state);curves=[]
        for j,model in enumerate(ensemble['models']):
            y=np.full(len(x),np.nan)
            if model is not None:
                ss=self.dense_segments(state,frame,model,self.pose_draw(state['anchor'],j),self.pose_draw(frame,j),self.plane_draw(state['anchor'],j))
                for q in ss:
                    use=(x>=q[0,0]-1e-8)&(x<=q[-1,0]+1e-8);y[use]=np.interp(x[use],q[:,0],q[:,1])
            curves.append(y)
        arr=np.asarray(curves);self._sample_curve_cache[key]=arr;return arr

    def summarize(self,state,frame,with_uncertainty=True):
        c=self.nominal(state,frame);x=c['x'];mode=c['mode']
        current=[r['observation_id'] for r in state['records'] if r['frame']==frame]
        status='observed' if current else 'predicted' if state['observed_ever'] else 'clear_prior'
        out=dict(track_id=state['track_id'],status=status,x_m=x,mode_m=mode,
            lower_m=np.full(len(x),np.nan),upper_m=np.full(len(x),np.nan),support_intervals_m=c['support'],
            source_frames=sorted(set(r['frame'] for r in state['records'])),current_source_ids=current,
            prior_used=state['prior_active'],clear_history_used=state['clear_history_used'],
            physical_marking_id=state['physical_marking_id'],clear_target=state['physical_marking_id'] is not None,anchor_frame=state['anchor'],
            relative_transform=self.g.relative_transform(state['anchor'],frame),last_image_update=state['last_update'],
            confidence_kind='detector candidate; physical paint semantics unverified',reason='independently_supported_marking')
        if with_uncertainty and len(x):
            arr=self.sampled_curves(state,frame,x)
            out.update(uncertainty_summary(arr,mode))
            out['temporal_bootstrap_degenerate']=self.ensemble(state)['temporal_bootstrap_degenerate']
        return out

    def pick_pair(self,states,frame):
        candidates=[]
        for i,left in enumerate(states):
            lc=self.nominal(left,frame)
            for j,right in enumerate(states):
                if i==j:continue
                rc=self.nominal(right,frame);support=intersection(lc['support'],rc['support'])
                if not support:continue
                # Use the closest shared supported cross-section; never extrapolate
                # short fragments to 6.5m merely to force a pair.
                a,b=min(support,key=lambda z:min(abs(np.asarray(z)-6.5)))
                at=float(np.clip(6.5,a,b));yl=float(np.interp(at,lc['x'],lc['mode']));yr=float(np.interp(at,rc['x'],rc['mode']))
                if not yl>.3 or not yr<-.3:continue
                width=yl-yr;centre=(yl+yr)/2
                if not 2.65<width<4.25 or abs(centre)>1.65:continue
                sl=float(np.interp(at,lc['x'],np.gradient(lc['mode'],lc['x']))) if len(lc['x'])>=2 else np.inf
                sr=float(np.interp(at,rc['x'],np.gradient(rc['mode'],rc['x']))) if len(rc['x'])>=2 else np.inf
                if abs(sl-sr)>.2:continue
                support=self.pair_supported_intervals(lc,rc,support)
                if not support:continue
                rank=(not (left['prior_active'] or right['prior_active']),width,abs(centre),-left['strength']-right['strength'])
                candidates.append((rank,i,j,support,at))
        if candidates:
            best=min(candidates,key=lambda a:a[0]);return (best[1],best[2]),dict(candidate_pairs=len(candidates),
                shared_support=best[3],selection_section_m=best[4],rule='nearest geometrically admissible enclosing pair; scoped clear-identified marking preferred')
        # A lone side is still shown, without inventing its partner or centre.
        left=[];right=[]
        for i,state in enumerate(states):
            c=self.nominal(state,frame)
            if len(c['x'])<2:continue
            at=float(np.clip(6.5,c['x'].min(),c['x'].max()));y=float(np.interp(at,c['x'],c['mode']))
            if y>.3:left.append((not state['prior_active'],y,i))
            if y<-.3:right.append((not state['prior_active'],-y,i))
        li=min(left)[2] if left else None;ri=min(right)[2] if right else None
        return (li,ri),dict(candidate_pairs=0,shared_support=[],selection_section_m=None,rule='individual sides only; no admissible same-lane pair')

    @staticmethod
    def pair_supported_intervals(left,right,support):
        """Do not extend a valid near pair through crossing/incompatible curves."""
        valid=[]
        for a,b in support:
            x=np.unique(np.r_[a,b,left['x'][(left['x']>a)&(left['x']<b)],right['x'][(right['x']>a)&(right['x']<b)]])
            # Midpoints detect invalid subintervals as well as invalid vertices.
            x=np.sort(np.r_[x,(x[:-1]+x[1:])/2])
            yl=np.interp(x,left['x'],left['mode']);yr=np.interp(x,right['x'],right['mode'])
            sl=np.interp(x,left['x'],np.gradient(left['mode'],left['x']))
            sr=np.interp(x,right['x'],np.gradient(right['mode'],right['x']))
            good=np.isfinite(yl+yr)&(yl>yr)&(yl-yr>2.65)&(yl-yr<4.25)&(abs(sl-sr)<=.2)
            # Only adjacent valid knots create support; never connect across a failed point.
            valid.extend([[float(x[i]),float(x[i+1])] for i in range(len(x)-1) if good[i] and good[i+1]])
        return merged(valid)

    def centre(self,left,right,frame,support,with_uncertainty):
        x=np.unique(np.r_[GRID,[v for p in support for v in p]]);x=x[inside(x,support)]
        lc=self.nominal(left,frame);rc=self.nominal(right,frame)
        mode=(np.interp(x,lc['x'],lc['mode'])+np.interp(x,rc['x'],rc['mode']))/2
        states=[left,right];source=sorted(set(r['frame'] for st in states for r in st['records']))
        current=[r['observation_id'] for st in states for r in st['records'] if r['frame']==frame]
        out=dict(track_id=[left['track_id'],right['track_id']],status='observed' if all(s['last_update']==frame for s in states) else 'predicted',
            x_m=x,mode_m=mode,lower_m=np.full(len(x),np.nan),upper_m=np.full(len(x),np.nan),support_intervals_m=support,
            source_frames=source,current_source_ids=current,prior_used=any(s['prior_active'] for s in states),
            reason='midpoint of independently supported same-lane boundaries',derived_only=True)
        if with_uncertainty and len(x):
            # The same draw index shares source-frame pose/plane/TTA perturbations.
            arr=(self.sampled_curves(left,frame,x)+self.sampled_curves(right,frame,x))/2
            out.update(uncertainty_summary(arr,mode))
        return out

    @staticmethod
    def unavailable(reason):
        return dict(track_id=None,status='unavailable',x_m=[],mode_m=[],lower_m=[],upper_m=[],support_intervals_m=[],
                    source_frames=[],current_source_ids=[],prior_used=False,reason=reason)

    def run(self,output,with_uncertainty=True):
        out=Path(output);out.mkdir(parents=True,exist_ok=True);states=[];rows=[];samples={};all_maps=[]
        if self.prior is not None and self.prior_visible(self.frames[0]):states.append(self.new_track(self.frames[0],clear=True))
        for frame in self.frames:
            predicted=[];retired=[]
            for state in states:
                p,why=self.predict(state,frame)
                if p is None:
                    retired.append(dict(track_id=state['track_id'],reason=why));all_maps.append(self.map_record(state,frame,why))
                else:predicted.append(p)
            motion_before=[self.summarize(st,frame,False) for st in predicted]
            clusters=self.clusters[frame];image_only=[]
            for cluster in clusters:
                temporary=dict(track_id=cluster['cluster_id'],anchor=frame,models=[fit_spline(cluster['records'],self.cfg)],
                    records=cluster['records'],weights=np.ones(1),support=merged([v for r in cluster['records'] for v in r['support']]),
                    prior_active=False,clear_history_used=False,observed_ever=True,last_update=frame,physical_marking_id=None,version=0)
                image_only.append(self.summarize(temporary,frame,False))
            matched,used,logs=self.match(predicted,clusters,frame);self.association_rows.extend(logs)
            states=[]
            for i,state in enumerate(predicted):
                if i in matched:
                    j,metrics=matched[i];c=clusters[j]
                    if state['prior_active']:
                        ll=np.array([m.get('loglik',-np.inf) for m in metrics]);lw=np.log(np.maximum(state['weights'],np.finfo(float).tiny))+ll
                        state=dict(state,weights=np.exp(lw-logsumexp(lw)))
                    state=self.refit(state,frame,c['records'])
                if state is not None:states.append(state)
            for j,c in enumerate(clusters):
                if j not in used:
                    new=self.new_track(frame,c)
                    if new is not None:states.append(new)
            # One current cluster enters exactly one track; augmentation curves share its weight.
            current_ids=[r['observation_id'] for st in states for r in st['records'] if r['frame']==frame]
            if len(current_ids)!=len(set(current_ids)) or self.seen_ids.intersection(current_ids):raise ValueError('Repeated image assimilation')
            self.seen_ids.update(current_ids)
            (li,ri),pair=self.pick_pair(states,frame)
            lanes={}
            for name,i in [('left',li),('right',ri)]:
                lanes[name]=self.unavailable('no independently supported candidate on this side') if i is None else self.summarize(states[i],frame,with_uncertainty)
                if with_uncertainty and i is not None:
                    samples[f'{name}_{frame:03d}']=self.sampled_curves(states[i],frame,np.asarray(lanes[name]['x_m']))
            if pair['candidate_pairs'] and li is not None and ri is not None:
                lanes['center']=self.centre(states[li],states[ri],frame,pair['shared_support'],with_uncertainty)
                if with_uncertainty:
                    xx=np.asarray(lanes['center']['x_m']);samples[f'center_{frame:03d}']=(self.sampled_curves(states[li],frame,xx)+self.sampled_curves(states[ri],frame,xx))/2
            else:lanes['center']=self.unavailable('left/right candidates do not establish a valid same-lane pair')
            diagnostics=[self.summarize(st,frame,False) for st in states]
            clear_state=next((st for st in states if st['physical_marking_id'] is not None),None)
            clear_target=self.unavailable('known clear-reference physical segment has no current supported projection') if clear_state is None else self.summarize(clear_state,frame,with_uncertainty)
            if with_uncertainty and clear_state is not None:samples[f'clear_target_{frame:03d}']=self.sampled_curves(clear_state,frame,np.asarray(clear_target['x_m']))
            rows.append(dict(frame=frame,time_s=float(self.g.timestamps_s[frame]),lanes=lanes,all_tracks=diagnostics,
                clear_target=clear_target,motion_before_update=motion_before,image_only_tracks=image_only,
                pairing=pair,retired_tracks=retired,current_cluster_count=len(clusters),
                current_associations=[r for r in logs if r['assigned']],pose_world_lidar=self.g.poses_world_lidar[self.g.frame_index(frame)]))
            if frame%10==0:print(f'Frame {frame:03d}: tracks={len(states)}, left={lanes["left"]["status"]}, right={lanes["right"]["status"]}, center={lanes["center"]["status"]}',flush=True)
        for state in states:all_maps.append(self.map_record(state,self.frames[-1],'end_of_sequence'))
        prediction=out/'sequence_results.jsonl'
        prediction.write_text('\n'.join(json.dumps(plain(r),ensure_ascii=False) for r in rows)+'\n',encoding='utf8')
        (out/'track_maps.json').write_text(json.dumps(plain(all_maps),ensure_ascii=False),encoding='utf8')
        (out/'associations.jsonl').write_text('\n'.join(json.dumps(plain(r)) for r in self.association_rows)+'\n',encoding='utf8')
        if samples:np.savez_compressed(out/'sequence_samples.npz',**samples)
        summary=dict(frames=len(rows),frame_ids=self.frames,config=self.cfg,observation_source=self.observation_source,
            counts={name:dict(Counter(r['lanes'][name]['status'] for r in rows)) for name in ['left','right','center']},
            line_point_counts={name:int(sum(len(r['lanes'][name]['x_m']) for r in rows)) for name in ['left','right','center']},
            unique_current_sources=len(self.seen_ids),tracks_created=self.created,clear_prior_available=self.prior is not None,
            clear_prior_scope=None if self.scope is None else self.scope['prediction_support_world_s_m'],
            prior_scope_enforced='Prior factor disabled when known physical segment leaves current spatial range; no prior applies to new branch tracks',
            fixed_lane_width_used=False,opposite_side_synthesized=False,
            pair_geometry_bounds_are_calibrated_width=False,
            center_definition='Pointwise midpoint only where independently supported left/right same-lane tracks overlap',
            algorithm='Original motion-compensated Catmull-Rom Huber fitting, independent marking tracks, scoped Gaussian clear prior',
            association_extension='Hungarian one-to-one assignment after unchanged median-residual/direction/chi-square gates',
            uncertainty_method='GUM/JCGM101 Monte Carlo propagation: common-frame TTA/plane/pose/residual and moving-block resampling; Q05/Q95',
            cross_track_uncertainty='Same physical source-frame pose, plane, augmentation ordering, and residual-normal draw are shared. Temporal blocks are resampled from each track own available history; cross-track temporal block correlation is not claimed.',
            mc_draws=self.cfg['bootstrap_replicates'],test_labels_read=False,
            prediction_sha256=sha(prediction),source_sha256=sha(__file__),kernel_sha256=sha(Path(__file__).with_name('sequence_core.py')))
        summary['interval_availability']={}
        for name in ['left','right','center']:
            lines=[r['lanes'][name] for r in rows]
            summary['interval_availability'][name]=dict(
                position_frames=sum(bool(len(q['x_m'])) for q in lines),
                frames_with_any_interval=sum(bool(np.any(q.get('interval_valid_mask',[]))) for q in lines),
                frames_with_complete_interval=sum(bool(len(q['x_m'])) and bool(np.all(q.get('interval_valid_mask',[False]))) for q in lines),
                position_points=sum(len(q['x_m']) for q in lines),
                valid_interval_points=sum(int(np.sum(q.get('interval_valid_mask',[]))) for q in lines),
                fuzzy_support_expanded_points=sum(int(np.sum(q.get('fuzzy_support_expanded',[]))) for q in lines))
        summary['interval_definition']='lower_m/upper_m and q05_m/q95_m are unaltered Monte Carlo quantiles. fuzzy_lower_m/fuzzy_upper_m minimally contain the unchanged robust central estimate. Unsupported endpoints remain null.'
        (out/'summary.json').write_text(json.dumps(plain(summary),ensure_ascii=False,indent=2),encoding='utf8')
        self.write_csv(rows,out/'frame_summary.csv')
        print(json.dumps(plain(summary['counts']),ensure_ascii=False));return rows,summary

    def map_record(self,state,end,reason):
        components=[]
        for model in state['models']:
            ss=self.dense_segments(state,state['anchor'],model);world=[self.transform_points(q,self.g.poses_world_lidar[self.g.frame_index(state['anchor'])]) for q in ss]
            components.append(world)
        return dict(track_id=state['track_id'],start_frame=state['created'],end_frame=end,reason=reason,
            anchor=state['anchor'],world_components=components,weights=state['weights'],
            sources=sorted(set(r['frame'] for r in state['records'])),prior_active=state['prior_active'])

    @staticmethod
    def write_csv(rows,path):
        import csv
        data=[]
        for r in rows:
            q=dict(frame=r['frame'],time_s=r['time_s'],candidate_pairs=r['pairing']['candidate_pairs'])
            for name,line in r['lanes'].items():
                q[name+'_status']=line['status'];q[name+'_track_id']=str(line['track_id']);q[name+'_prior_used']=line['prior_used']
                x=np.asarray(line['x_m']);use=bool(len(x) and inside(np.array([6.5]),line['support_intervals_m'])[0])
                for field in ['mode','lower','upper']:
                    arr=np.asarray(line[field+'_m']);q[name+'_'+field+'_at6p5_m']=float(np.interp(6.5,x,arr)) if use else None
                q[name+'_point_count']=len(x)
            data.append(q)
        with path.open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--clear-assets',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--observations',type=Path,help='Recomputed raw-observation directory; defaults to datas/derived/preparation/observations')
    p.add_argument('--mc-draws',type=int,default=400);p.add_argument('--no-clear',action='store_true')
    p.add_argument('--deterministic-only',action='store_true');p.add_argument('--limit-frames',type=int)
    args=p.parse_args();tracker=SequenceTracker(args.repo_root,args.clear_assets,args.mc_draws,args.no_clear,args.limit_frames,args.observations)
    tracker.run(args.output,not args.deterministic_only)


if __name__=='__main__':main()
