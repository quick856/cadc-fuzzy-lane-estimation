"""Three-state single-marking geometry; no width, reference-test input or detector.

State [y, dy/ds, d2y/ds2] is expressed at a fixed-world road station.
The transition is an exact quadratic change of expansion origin. White-noise
curvature change yields the integrated random-walk process covariance below.
"""
from pathlib import Path
import argparse,csv,hashlib,json,math
import numpy as np

Z90=1.6448536269514722
CITATIONS=[
 {'authors':'Thomaidis et al.','year':2013,'doi':'10.1049/iet-its.2011.0166',
  'url':'https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/iet-its.2011.0166'},
 {'authors':'Berntorp and Greiff','year':2024,'doi':'10.1016/j.conengprac.2024.106112',
  'url':'https://www.merl.com/publications/docs/TR2024-163.pdf'}]

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def transition(ds):
    return np.array([[1.,ds,.5*ds*ds],[0.,1.,ds],[0.,0.,1.]])

def process_covariance(ds,q):
    if q<0:raise ValueError('q must be nonnegative')
    L=abs(float(ds));r=np.sign(ds)
    return q*np.array([[L**5/20,r*L**4/8,L**3/6],
                       [r*L**4/8,L**3/3,r*L**2/2],
                       [L**3/6,r*L**2/2,L]])

# Stable public name requested by the tracking implementation.
process_cov=process_covariance

def predict_state(state,covariance,ds,q):
    F=transition(ds);P=F@covariance@F.T+process_covariance(ds,q)
    return F@state,.5*(P+P.T)

def update_scalar(state,covariance,measurement,H,R):
    """One scalar update with Joseph covariance; caller handles association."""
    H=np.asarray(H,float);innovation=float(measurement-H@state)
    S=float(H@covariance@H+R)
    if S<=0 or not np.isfinite(S):raise ValueError('Invalid innovation covariance')
    K=covariance@H/S
    state=state+K*innovation
    A=np.eye(3)-np.outer(K,H)
    P=A@covariance@A.T+np.outer(K,K)*R
    return state,.5*(P+P.T),innovation,S

def read_split(path,split):
    # Called only on physically separate train or calibration files. The program
    # has no test argument and never searches directories or opens a total table.
    with Path(path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('Empty split')
    for r in rows:
        if r.get('split',split)!=split:raise ValueError('Mixed split file refused')
        s=float(r['s_m'])
        if not (s < -4 if split=='train' else -4<=s<0):
            raise ValueError('Forbidden station in input split')
        if r.get('supported','True').lower()!='true':raise ValueError('Unsupported section')
    rows.sort(key=lambda r:float(r['s_m']))
    s=np.array([float(r['s_m']) for r in rows]);y=np.array([float(r['y_m']) for r in rows])
    std=np.array([float(r['std_across_frames_m']) for r in rows])
    mad=np.array([float(r['mad_scale_m']) for r in rows])
    if not (np.isfinite(s).all() and np.isfinite(y).all() and np.isfinite(std).all() and np.isfinite(mad).all()):
        raise ValueError('Nonfinite split observation')
    if np.any(np.diff(s)<=0):raise ValueError('Stations must be unique')
    if np.any(std<0) or np.any(mad<0):raise ValueError('Negative scatter')
    return rows,s,y,std,mad

def save_csv(path,rows):
    if not rows:raise ValueError('No rows')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def initialize(s,y,R,n):
    anchor=float(s[n-1]);d=s[:n]-anchor
    H=np.column_stack([np.ones(n),d,.5*d*d]);W=1/R[:n]
    normal=H.T@(W[:,None]*H)
    if np.linalg.cond(normal)>1e12:raise ValueError('Initial geometry ill conditioned')
    covariance=np.linalg.inv(normal)
    state=covariance@(H.T@(W*y[:n]))
    normalized_sse=float(np.sum((y[:n]-H@state)**2/R[:n]))
    variance_inflation=max(1.,normalized_sse/(n-3))
    return state,covariance*variance_inflation,anchor,variance_inflation

def filter_train(s,y,R,initial,q):
    initial_state,initial_cov,anchor,_,n=initial
    state=initial_state.copy();cov=initial_cov.copy();nll=0.;logs=[]
    for i in range(n,len(s)):
        state,cov=predict_state(state,cov,float(s[i]-anchor),q)
        predicted_mean=float(state[0]);predicted_var=float(cov[0,0])
        state,cov,innovation,S=update_scalar(state,cov,float(y[i]),[1.,0.,0.],float(R[i]))
        nll+=.5*(math.log(2*math.pi*S)+innovation**2/S)
        anchor=float(s[i])
        logs.append({'s_m':anchor,'y_m':float(y[i]),'predicted_mean_m':predicted_mean,
                     'predicted_state_variance_m2':predicted_var,'R_m2':float(R[i]),
                     'innovation_m':innovation,'innovation_variance_m2':S,
                     'standardized_innovation':innovation/math.sqrt(S),
                     'posterior_y_m':float(state[0])})
    return state,cov,float(anchor),float(nll),logs

def forecast(model,station):
    ds=float(station-model['anchor_s'])
    mean,cov=predict_state(np.array(model['posterior_state']),np.array(model['posterior_cov']),ds,model['q'])
    state_variance=max(float(cov[0,0]),0.)
    # Predict a held-out reference measurement, not a surveyed latent truth.
    reference_variance=state_variance+model['R']
    sigma=math.sqrt(reference_variance)
    return {'s_m':float(station),'mode_m':float(mean[0]),'state_sigma_m':math.sqrt(state_variance),
            'reference_prediction_sigma_m':sigma,'raw_lower90_m':float(mean[0]-Z90*sigma),
            'raw_upper90_m':float(mean[0]+Z90*sigma),'distance_from_train_end_m':ds,
            'prediction_kind':'clear_initialized_prior_propagation',
            'snow_observation_used':False}

def structural_checks():
    x=np.array([1.7,.06,-.008]);P=np.diag([.04,.002,.0001]);q=.00023
    d1,d2=1.25,2.75
    one,Qone=predict_state(x,P,d1+d2,q)
    mid,Qmid=predict_state(x,P,d1,q);two,Qtwo=predict_state(mid,Qmid,d2,q)
    mean_error=float(abs(one-two).max());cov_error=float(abs(Qone-Qtwo).max())
    assert mean_error<1e-12 and cov_error<1e-12
    for d in [-4.,0.,4.]:assert np.linalg.eigvalsh(process_covariance(d,q)).min()>-1e-12
    xp,Pp=predict_state(x,P,2.,q)
    xu,Pu,_,_=update_scalar(xp,Pp,float(xp[0]),[1.,0.,0.],.01)
    assert np.array_equal(xp,xu) and np.linalg.eigvalsh(Pu).min()>-1e-12
    return {'polynomial_origin_transport_max_error':mean_error,
            'process_covariance_semigroup_max_error':cov_error,
            'positive_and_negative_distance_Q_psd':True,'Joseph_update_psd':True,
            'zero_innovation_keeps_mean':True}

def fit(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    rows,s,y,std,mad=read_split(args.train,'train')
    if len(s)<16:raise ValueError('Insufficient training sections for three-state model')
    # Fixed before calibration: conservative across-frame scatter, not divided by
    # the number of repeated views; median floor limits overcounting tiny scatter.
    scatter=np.maximum(std,mad)
    positive=scatter[scatter>0]
    if not len(positive):raise ValueError('No measurable training scatter')
    R_floor=float(np.median(positive**2))
    R=np.maximum(scatter**2,R_floor)
    R_nominal=float(np.median(R))
    n=max(8,int(math.ceil(len(s)*.25)))
    initial=(*initialize(s,y,R,n),n)
    spacing=float(np.median(np.diff(s)))
    q_unit=R_nominal/spacing**5
    grid=np.r_[0.,q_unit*np.logspace(-10,2,97)]
    profile=[];best=None
    for q in grid:
        state,cov,anchor,nll,logs=filter_train(s,y,R,initial,float(q))
        profile.append({'q_m_minus3':float(q),'training_negative_log_likelihood':nll})
        if best is None or nll<best[3]:best=(state,cov,anchor,nll,logs,float(q))
    state,cov,anchor,nll,logs,q=best
    if q==float(grid[-1]):raise ValueError('Training optimum at upper q boundary; inspect training profile')
    if np.linalg.eigvalsh(cov).min()<-1e-10:raise ValueError('Posterior covariance not PSD')
    checks=structural_checks()
    model={'model':'three_state_single_marking_spatial_KF','version':1,
      'state_definition':['y(s_anchor)','dy/ds(s_anchor)','d2y/ds2(s_anchor)'],
      'anchor_s':anchor,'posterior_state':state.tolist(),'posterior_cov':cov.tolist(),
      'q':q,'q_units':'m^-3','R':R_nominal,'R_units':'m^2',
      'R_definition':'Median of max(std_across_frames,mad_scale)^2, with its training median as per-section floor; no division by n_frames',
      'observation_H_at_offset':'[1, ds, 0.5*ds^2]',
      'F':'[[1,ds,ds^2/2],[0,1,ds],[0,0,1]]',
      'Q':'q*[[L^5/20,r*L^4/8,L^3/6],[r*L^4/8,L^3/3,r*L^2/2],[L^3/6,r*L^2/2,L]], L=abs(ds), r=sign(ds)',
      'training_file':str(args.train.resolve()),'training_sha256':sha256(args.train),
      'training_section_count':len(s),'training_station_range_m':[float(s[0]),float(s[-1])],
      'training_only_fit':True,'calibration_read_during_fit':False,'test_read':False,
      'initialization':{'prefix_sections':n,'anchor_s':initial[2],
                       'state':initial[0].tolist(),'covariance':initial[1].tolist(),
                       'weighted_residual_variance_inflation':initial[3]},
      'q_selection':{'method':'Training-only conditional Gaussian innovation likelihood',
         'negative_log_likelihood':nll,'profile_grid_points':len(grid),
         'q_grid_unit':q_unit,'q_positive_grid_multipliers':'logspace(-10,2,97)',
         'zero_process_noise_also_tested':True,'optimum_is_zero':q==0.,
         'training_innovations_count':len(logs)},
      'prediction_domain_s_m':[0.,6.5],'prediction_spacing_m':.25,
      'confidence_label':'Nominal 90% Gaussian reference-prediction interval before empirical calibration',
      'latent_paint_survey_accuracy_claimed':False,'finite_sample_coverage_guarantee':False,
      'fixed_lane_width_used':False,'snow_update_applied':False,
      'citations':CITATIONS,
      'limitations':['Training sections and repeated clear frames are spatially correlated; innovation likelihood is a working model.',
                    'Scatter is repeatability relative to this clear reference, not complete absolute registration uncertainty.',
                    'Forecast is extrapolated clear-initialized geometry, not a visible snowy-paint observation.',
                    'c is a second derivative; geometric curvature is c/(1+b*b)^(3/2).']}
    (out/'model.json').write_text(json.dumps(model,indent=2,ensure_ascii=False),encoding='utf8')
    save_csv(out/'training_q_profile.csv',profile)
    save_csv(out/'training_innovations.csv',logs)
    predictions=[forecast(model,float(t)) for t in np.arange(0.,6.5001,.25)]
    save_csv(out/'predictions_raw.csv',predictions)
    diagnostics={'checks':checks,'R_floor_m2':R_floor,'training_scatter_sigma_range_m':[float(scatter.min()),float(scatter.max())],
       'training_scatter_sigma_median_m':float(np.median(scatter)),
       'training_standardized_innovation_rms':float(np.sqrt(np.mean([l['standardized_innovation']**2 for l in logs]))),
       'model_sha256':sha256(out/'model.json'),'predictions_raw_sha256':sha256(out/'predictions_raw.csv'),
       'forecast_rows':len(predictions),'forecast_max_distance_m':predictions[-1]['distance_from_train_end_m'],
       'input_files_opened':[str(args.train.resolve())],
       'no_calibration_or_test_input':True}
    (out/'training_diagnostics.json').write_text(json.dumps(diagnostics,indent=2),encoding='utf8')
    print(json.dumps({'anchor_s':anchor,'posterior_state':state.tolist(),'q':q,'R':R_nominal,
                      'training_nll':nll,'forecast_rows':len(predictions),'output':str(out)},ensure_ascii=False),flush=True)

def calibrate(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    before=sha256(args.model)
    model=json.loads(args.model.read_text(encoding='utf8'))
    rows,s,y,std,mad=read_split(args.calibration,'calibration')
    cal=[]
    for station,label in zip(s,y):
        p=forecast(model,float(station));p['reference_y_m']=float(label)
        p['residual_m']=float(label-p['mode_m'])
        p['absolute_standardized_residual']=abs(p['residual_m'])/p['reference_prediction_sigma_m']
        cal.append(p)
    scores=np.array([p['absolute_standardized_residual'] for p in cal])
    # Empirical higher quantile, explicitly not a conformal finite-sample rank.
    empirical_q90=float(np.quantile(scores,.9,method='higher'))
    scale=empirical_q90/Z90
    predictions=[]
    for t in np.arange(0.,6.5001,.25):
        p=forecast(model,float(t));half=empirical_q90*p['reference_prediction_sigma_m']
        p.update(lower90_m=p['mode_m']-half,upper90_m=p['mode_m']+half,
                 empirical_scale90=scale,calibrated=True)
        predictions.append(p)
    report={'calibration_file':str(args.calibration.resolve()),'calibration_sha256':sha256(args.calibration),
      'model_file':str(args.model.resolve()),'frozen_model_sha256':before,
      'calibration_sections':len(cal),'calibration_station_range_m':[float(s[0]),float(s[-1])],
      'calibration_max_distance_from_train_end_m':max(p['distance_from_train_end_m'] for p in cal),
      'forecast_max_distance_from_train_end_m':predictions[-1]['distance_from_train_end_m'],
      'quantile_method':'np.quantile(abs_standardized_residual,0.90,method=higher)',
      'absolute_standardized_residual_quantile90':empirical_q90,
      'gaussian_z90':Z90,'empirical_scale90':scale,
      'calibration_empirical_coverage':float(np.mean(scores<=empirical_q90)),
      'calibration_raw_gaussian_coverage':float(np.mean(scores<=Z90)),
      'calibration_residual_rmse_m':float(np.sqrt(np.mean([p['residual_m']**2 for p in cal]))),
      'calibration_residual_bias_m':float(np.mean([p['residual_m'] for p in cal])),
      'point_prediction_shift':0.,'state_updated_from_calibration':False,'q_or_R_changed':False,
      'test_read':False,'finite_sample_coverage_guarantee':False,
      'scope':'Empirical prior-only reference-prediction calibration on spatially correlated sections; not validation of a future snow-updated tracker',
      'input_files_opened':[str(args.model.resolve()),str(args.calibration.resolve())]}
    save_csv(out/'calibration_predictions.csv',cal)
    save_csv(out/'predictions.csv',predictions)
    (out/'calibration.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    artifact={k:model[k] for k in ['anchor_s','posterior_state','posterior_cov','q','R','state_definition']}
    artifact.update(empirical_scale90=scale,absolute_standardized_residual_quantile90=empirical_q90,
                    gaussian_z90=Z90,frozen_model_sha256=before,calibration_sha256=sha256(args.calibration),
                    valid_for='prior_only',calibration_labels_are_not_KF_updates=True,
                    no_test_read=True,prediction_domain_s_m=[0.,6.5],prediction_spacing_m=.25)
    (out/'frozen_interface.json').write_text(json.dumps(artifact,indent=2),encoding='utf8')
    frozen_prior={'anchor_s':model['anchor_s'],'state_mean3':model['posterior_state'],
      'state_cov3x3':model['posterior_cov'],'q':model['q'],
      'calibration_scale':scale,'train_R_m2':model['R'],
      'gaussian_z90':Z90,'calibration_q90_standardized':empirical_q90,
      'state_units':['m','dimensionless','m^-1'],'q_units':'m^-3',
      'scale_usage':'half_width = gaussian_z90 * calibration_scale * sqrt(state_position_variance + train_R_m2)',
      'calibration_scope':'prior_only; no finite-sample coverage guarantee; not a calibrated snowy-update tracker',
      'training_model_sha256':before,'calibration_sha256':report['calibration_sha256'],
      'test_labels_read':False,'point_prediction_shift':0.}
    (out/'frozen_prior.json').write_text(json.dumps(frozen_prior,indent=2),encoding='utf8')
    save_csv(out/'prior_predictions.csv',[{'s':p['s_m'],'mode':p['mode_m'],
      'raw_lower':p['raw_lower90_m'],'raw_upper':p['raw_upper90_m'],
      'lower':p['lower90_m'],'upper':p['upper90_m']} for p in predictions])
    assert sha256(args.model)==before
    raw_modes=np.array([forecast(model,p['s_m'])['mode_m'] for p in predictions])
    assert np.array_equal(raw_modes,np.array([p['mode_m'] for p in predictions]))
    print(json.dumps(report,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='command',required=True)
    a=sp.add_parser('fit');a.add_argument('--train',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
    b=sp.add_parser('calibrate');b.add_argument('--model',type=Path,required=True);b.add_argument('--calibration',type=Path,required=True);b.add_argument('--output',type=Path,required=True)
    args=p.parse_args();fit(args) if args.command=='fit' else calibrate(args)

if __name__=='__main__':main()
