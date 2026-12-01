"""Publication-sized, inspectable figures generated from saved numeric results."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Polygon
from .geometry import Geometry
from .estimation import design

COLORS={'left':'#E9B632','right':'#F4F4EF','centre':'#4A8871'}

def style():
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],
        'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'savefig.facecolor':'white'})

def save(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=220,bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    plt.close(fig)

def plot_all(root,selected=(31,37,77,95)):
    root=Path(root); style(); out=root/'figs'
    for part in ['raw','intermediate','final']: (out/part).mkdir(parents=True,exist_ok=True)
    g=Geometry(root/'datas/cadc')
    data=pd.read_csv(root/'datas/derived/lane_estimates.csv').set_index('frame')
    draws=np.load(root/'datas/derived/bootstrap_curves.npz')
    predictions=json.loads((root/'datas/derived/detections.json').read_text())
    settings=json.loads((root/'datas/derived/settings.json').read_text())
    selected=[f for f in selected if f in data.index]
    for frame in selected:
        shutil.copyfile(g.image_path(frame),out/'raw'/f'{frame:04d}.png')
    fig,axes=plt.subplots(2,2,figsize=(11.5,5.5),layout='constrained')
    rawfig,rawaxes=plt.subplots(2,2,figsize=(11.5,5.5),layout='constrained')
    for ax,rax,frame in zip(axes.flat,rawaxes.flat,selected):
        original=np.asarray(Image.open(g.image_path(frame)))
        ax.imshow(original); rax.imshow(original)
        for candidate in predictions[str(frame)]:
            if candidate['variant']==0:
                uv=np.asarray(candidate['uv']); rax.plot(uv[:,0],uv[:,1],color='#56C8D0',lw=1.5)
        row=data.loc[frame]
        if str(frame) in draws:
            xx=np.linspace(4.8,15,70); ensemble=draws[str(frame)]
            beta=row[['c0','slope','curvature_coefficient','width']].to_numpy(float)
            ground=g.fit_ground(frame)
            for name,side in [('left',1),('right',-1)]:
                X=design(xx,np.full(len(xx),side),settings['section_m'])
                curve=ensemble@X.T
                lo,hi=np.quantile(curve,[.05,.95],axis=0)
                centre=X@beta; lo=np.minimum(lo,centre); hi=np.maximum(hi,centre)
                def project(yy):
                    xyz=np.column_stack((xx,yy,np.zeros(len(xx))))
                    xyz[:,2]=xyz[:,:2]@ground.coefficients[:2]+ground.coefficients[2]
                    return g.ground_to_pixel(xyz)
                polygon=np.vstack((project(lo),project(hi)[::-1]))
                ax.add_patch(Polygon(polygon,closed=True,facecolor=COLORS[name],
                                    edgecolor=COLORS[name],alpha=.42,lw=.8))
                uv=project(centre); ax.plot(uv[:,0],uv[:,1],color=COLORS[name],lw=1.6)
        for panel in [ax,rax]:
            panel.set_xlim(0,1280);panel.set_ylim(790,310);panel.axis('off')
            panel.set_title(f'第 {frame} 帧（{g.timestamps_s[frame]:.1f} s）',loc='left')
    fig.legend(handles=[Patch(color=COLORS['left'],alpha=.6,label='左侧标线估计范围'),
                        Patch(facecolor=COLORS['right'],edgecolor='#999',label='右侧标线估计范围')],
               loc='outside lower center',ncol=2,frameon=False)
    rawfig.legend(handles=[plt.Line2D([],[],color='#56C8D0',label='CLRNet 原始候选标线')],
                  loc='outside lower center',frameon=False)
    save(fig,out/'final/lane_position_overlays')
    save(rawfig,out/'intermediate/clrnet_candidates')
    fig,axes=plt.subplots(3,1,figsize=(10,7.5),sharex=True,layout='constrained')
    for ax,(name,label,color) in zip(axes,[('left','左侧标线','#BD8A19'),('centre','车道中心','#4A8871'),('right','右侧标线','#626A73')]):
        ax.fill_between(data.time_s,data[name+'_lower'],data[name+'_upper'],color=color,alpha=.2)
        ax.plot(data.time_s,data[name+'_mode'],color=color,lw=1.5)
        ax.set_ylabel(label+'位置 (m)');ax.grid(alpha=.16)
    axes[-1].set_xlabel('时间 (s)')
    axes[0].legend(handles=[plt.Line2D([],[],color='#555',label='估计中心'),Patch(color='#999',alpha=.25,label='估计范围')],
                   frameon=False,ncol=2)
    save(fig,out/'final/lane_positions_over_time')
    fig,ax=plt.subplots(figsize=(10,3.6),layout='constrained')
    for name,label,color in [('left','左侧标线','#BD8A19'),('centre','车道中心','#4A8871'),('right','右侧标线','#626A73')]:
        ax.plot(data.time_s,data[name+'_upper']-data[name+'_lower'],color=color,lw=1.6,label=label)
    ax.set_xlabel('时间 (s)');ax.set_ylabel('估计范围总宽度 (m)');ax.grid(alpha=.17)
    ax.legend(frameon=False,ncol=3)
    save(fig,out/'final/uncertainty_widths')
    # A metric bird's-eye example distinguishes paint position from uncertainty width.
    frame=next(f for f in selected if str(f) in draws);row=data.loc[frame]
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    xx=np.linspace(4.8,15,70);ensemble=draws[str(frame)]
    for name,side,color,label in [('left',1,'#BD8A19','左侧标线'),('centre',0,'#4A8871','车道中心'),('right',-1,'#626A73','右侧标线')]:
        X=design(xx,np.full(len(xx),side),settings['section_m'])
        beta=row[['c0','slope','curvature_coefficient','width']].to_numpy(float)
        mode=X@beta;lo,hi=np.quantile(ensemble@X.T,[.05,.95],axis=0)
        ax.fill_between(xx,np.minimum(lo,mode),np.maximum(hi,mode),color=color,alpha=.2)
        ax.plot(xx,mode,color=color,lw=1.7,label=label)
    ax.set_xlabel('车辆前方距离 (m)');ax.set_ylabel('横向位置 (m，左为正)')
    ax.legend(frameon=False,ncol=3);ax.grid(alpha=.15)
    save(fig,out/'final/metric_lane_geometry')
    # The radar plot is an intermediate geometric result, not a paint detector.
    plane=g.fit_ground(frame);points=g.load_points(frame)
    use=(points[:,0]>3)&(points[:,0]<18)&(np.abs(points[:,1])<4)
    cloud=points[use];residual=cloud[:,2]-(cloud[:,:2]@plane.coefficients[:2]+plane.coefficients[2])
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    dots=ax.scatter(cloud[:,0],cloud[:,1],c=np.clip(residual,-.2,.2),s=3,cmap='coolwarm',vmin=-.2,vmax=.2)
    ax.set_xlabel('车辆前方距离 (m)');ax.set_ylabel('横向位置 (m，左为正)')
    fig.colorbar(dots,ax=ax,label='相对拟合路面的高度 (m)')
    save(fig,out/'intermediate/lidar_road_surface')
    return str(out)
