"""Render every frame, using only stored predictions and local CADC inputs."""
from pathlib import Path
import json
import hashlib
import shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = {'left': '#c49824', 'right': '#e9edef', 'center': '#25af93'}
LABELS = {'left': '左标线', 'right': '右标线', 'center': '车道中心'}
AVAILABILITY = {'available': '有估计结果', 'unavailable': '暂无结果'}


def display_information(row):
    """Presentation only: retain the original numerical states and source IDs."""
    labels = ('left', 'center', 'right')
    missing = [LABELS[k] for k in labels if row['lanes'][k]['status'] == 'unavailable']
    status = [f'{LABELS[k]}：' + ('暂无结果' if row['lanes'][k]['status'] == 'unavailable' else '有估计结果')
              for k in labels]
    # The center inherits evidence from both sides; it has no independent image measurement.
    sides = ('left', 'right')
    current = [LABELS[k] for k in sides if row['lanes'][k].get('current_source_ids')]
    historical = [LABELS[k] for k in sides if any(f < row['frame'] for f in row['lanes'][k].get('source_frames', []))]
    clear = [LABELS[k] for k in sides if row['lanes'][k].get('prior_used')]
    group = lambda names: '、'.join(names) if names else '无'
    sources = [f'本帧接入图像观测：{group(current)}',
               f'历史雪天观测参与：{group(historical)}',
               f'当前晴天约束：{group(clear)}',
               '车道中心由两侧估计共同确定，继承两侧的信息。']
    summary = f'暂无结果：{group(missing)}' if missing else '本帧左标线、车道中心和右标线均有估计结果。'
    return status, sources, summary


def font(root, size):
    candidates = list((Path(root) / 'datas/runtime/fonts').glob('*.ttf'))
    candidates += list((Path(root) / 'datas/runtime/fonts').glob('*.otf'))
    if not candidates:
        raise FileNotFoundError('Bundled Chinese font is missing: datas/runtime/fonts')
    return ImageFont.truetype(str(candidates[0]), size)


def setup_plot_font(root):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager
    for path in (Path(root) / 'datas/runtime/fonts').glob('*'):
        if path.suffix.lower() in ('.otf', '.ttf'):
            font_manager.fontManager.addfont(str(path))
            name = font_manager.FontProperties(fname=str(path)).get_name()
            matplotlib.rcParams['font.family'] = name
            matplotlib.rcParams['axes.unicode_minus'] = False
            break


def segments(mask):
    indices = np.flatnonzero(mask)
    return np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1) if len(indices) else []


def lane_overlay(image, lane, key, ground, calibration):
    from codes.geometry import ground_to_pixel
    if lane.get('status') == 'unavailable' or not lane.get('x_m'):
        return image
    x = np.asarray(lane['x_m'], float)
    curves = [np.asarray(lane[k], float) for k in ('mode_m',
              'fuzzy_lower_m' if 'fuzzy_lower_m' in lane else 'lower_m',
              'fuzzy_upper_m' if 'fuzzy_upper_m' in lane else 'upper_m')]
    uv = []
    for y in curves:
        xy = np.column_stack((x, y))
        uv.append(ground_to_pixel(np.column_stack((xy, ground.height(xy))), calibration))
    valid = np.isfinite(x) & np.isfinite(curves[0]) & np.isfinite(uv[0]).all(axis=1)
    valid &= (uv[0][:, 0] >= -image.width) & (uv[0][:, 0] <= 2 * image.width)
    valid &= (uv[0][:, 1] >= 0) & (uv[0][:, 1] < image.height)
    support = lane.get('support_intervals_m')
    if support:
        valid &= np.any([(x >= a - 1e-7) & (x <= b + 1e-7) for a, b in support], axis=0)
    color = tuple(int(COLORS[key][i:i+2], 16) for i in (1, 3, 5))
    layer = Image.new('RGBA', image.size)
    draw = ImageDraw.Draw(layer)
    bandvalid=valid.copy()
    for y, points in zip(curves[1:],uv[1:]):
        bandvalid &= np.isfinite(y) & np.isfinite(points).all(axis=1)
        bandvalid &= (points[:,1]>=0) & (points[:,1]<image.height)
    for group in segments(bandvalid):
        for idx in np.split(group,np.flatnonzero(np.diff(x[group])>.6)+1):
            if len(idx)<2:continue
            polygon=np.vstack((uv[1][idx],uv[2][idx][::-1]))
            draw.polygon([tuple(p) for p in polygon],fill=color+(65,))
    for group in segments(valid):
        # Keep unsupported longitudinal holes empty.
        for idx in np.split(group, np.flatnonzero(np.diff(x[group]) > .6) + 1):
            if len(idx) < 2:
                continue
            points = [tuple(p) for p in uv[0][idx]]
            if key == 'center':
                for j in range(0, len(points) - 1, 4):
                    draw.line(points[j:j+3], fill=color + (255,), width=3)
            else:
                draw.line(points, fill=(30, 35, 38, 170), width=6)
                draw.line(points, fill=color + (255,), width=3)
    return Image.alpha_composite(image.convert('RGBA'), layer).convert('RGB')


def _clean_axes(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#e3e7e9', linewidth=.7)


def render(root, result_dir=None):
    from codes.geometry import Geometry
    root = Path(root).resolve()
    result_dir = Path(result_dir) if result_dir else root / 'datas/derived/current'
    records = [json.loads(s) for s in (result_dir / 'sequence_results.jsonl').read_text(encoding='utf-8').splitlines() if s]
    det = json.loads((root / 'datas/derived/detections.json').read_text(encoding='utf-8'))
    geo = Geometry(root / 'datas/cadc')
    dirs = {key: root / value for key, value in {
        'raw': 'figs/raw', 'candidates': 'figs/intermediate/clrnet',
        'frames': 'figs/final/frames', 'pages': 'figs/final/contact_sheets'}.items()}
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    items = []
    textfont, smallfont = font(root, 23), font(root, 20)
    for row in records:
        frame = row['frame']
        original = Image.open(geo.image_path(frame)).convert('RGB')
        raw_dest = dirs['raw'] / f'{frame:03d}.png'
        if not raw_dest.exists():
            shutil.copy2(geo.image_path(frame), raw_dest)
        ground = geo.fit_ground(frame)
        over = original.copy()
        for key in ('left', 'right', 'center'):
            over = lane_overlay(over, row['lanes'][key], key, ground, geo.calibration)
        candidates = original.copy()
        drawing = ImageDraw.Draw(candidates)
        for obs in det.get(str(frame), []):
            if obs['variant'] == 0:
                drawing.line([tuple(p) for p in obs['uv']], fill='#ffbc36', width=3)
        candidates.save(dirs['candidates'] / f'{frame:03d}.jpg', quality=93)
        # Minimal labels in one header, keeping all image pixels and full field of view.
        header, footer, gap = 42, 48, 12
        panel = Image.new('RGB', (2*original.width + gap, original.height + header + footer), 'white')
        panel.paste(original, (0, header))
        panel.paste(over, (original.width + gap, header))
        d = ImageDraw.Draw(panel)
        d.text((14, 7), f'原图  ·  第 {frame} 帧  {row["time_s"]:.1f} s', font=textfont, fill='#22282c')
        d.text((original.width + gap + 14, 7), '车道线融合估计', font=textfont, fill='#22282c')
        status, sources, summary = display_information(row)
        legend_y = original.height + header + 23
        for x0, key in zip((18, 218, 438), ('left', 'center', 'right')):
            d.line((x0, legend_y, x0+42, legend_y), fill='#68747b', width=7)
            d.line((x0, legend_y, x0+42, legend_y), fill=COLORS[key], width=4)
            d.text((x0+53, legend_y-15), LABELS[key], font=smallfont, fill='#333b40')
        d.rectangle((655, legend_y-8, 695, legend_y+8), fill='#d8e5df')
        d.text((706, legend_y-15), '模糊范围', font=smallfont, fill='#333b40')
        if any(row['lanes'][k]['status'] == 'unavailable' for k in ('left','center','right')):
            d.text((930, legend_y-15), summary, font=smallfont, fill='#333b40')
        panel.save(dirs['frames'] / f'{frame:03d}.jpg', quality=95)
        items.append({'frame': frame, 'time_s': row['time_s'], 'status': status,
                      'information_sources': sources, 'summary': summary,
                      'image': f'figs/final/frames/{frame:03d}.jpg',
                      'candidate': f'figs/intermediate/clrnet/{frame:03d}.jpg'})
        if frame % 20 == 0:
            print(f'Render frame {frame}', flush=True)
    # Contact sheets cover all 100 frames rather than a handpicked subset.
    for start in range(0, len(items), 12):
        # Six rows of two, large enough to inspect both original and estimate.
        page = Image.new('RGB', (1600, 6*280), 'white')
        for j, item in enumerate(items[start:start+12]):
            img = Image.open(root / item['image'])
            img.thumbnail((790, 275))
            page.paste(img, (800*(j % 2), 280*(j // 2)))
        page.save(dirs['pages'] / f'{start:03d}-{min(start+11,len(items)-1):03d}.jpg', quality=94)
    plot_sequence(root, records)
    write_browser(root, items)
    source_name=(result_dir.relative_to(root) if result_dir.is_relative_to(root) else Path(result_dir.name))
    manifest = {'frame_count': len(items), 'raw_frame_count': len(list(dirs['raw'].glob('[0-9][0-9][0-9].png'))),
                'predictions': str(source_name / 'sequence_results.jsonl'),
                'prediction_sha256':hashlib.sha256((result_dir/'sequence_results.jsonl').read_bytes()).hexdigest(),
                'mc_draws':json.loads((result_dir/'summary.json').read_text(encoding='utf-8')).get('mc_draws'),
                'overlay_note': 'Only supported current-camera projections are drawn; no extension beyond support.',
                'frames': items}
    (root/'figs/figure_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest


def plot_sequence(root, records):
    setup_plot_font(root)
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    colors = {'left': '#b8891c', 'center': '#438c76', 'right': '#626d78'}
    times = np.array([r['time_s'] for r in records])
    fig, axes = plt.subplots(3, 1, figsize=(11.6, 7.8), sharex=True)
    for ax, key in zip(axes, ('left', 'center', 'right')):
        data = np.full((len(records), 3), np.nan)
        ids = []
        for j, row in enumerate(records):
            lane = row['lanes'][key]
            ids.append(str(lane.get('track_id')))
            x = np.asarray(lane.get('x_m', []), float)
            if lane.get('status') == 'unavailable' or len(x) < 2:
                continue
            intervals = lane.get('support_intervals_m', [[x.min(), x.max()]])
            if not any(a <= 6.5 <= b for a, b in intervals):
                continue
            for k, value in enumerate(('mode_m', 'fuzzy_lower_m' if 'fuzzy_lower_m' in lane else 'lower_m',
                                      'fuzzy_upper_m' if 'fuzzy_upper_m' in lane else 'upper_m')):
                y = np.asarray(lane[value], float)
                data[j,k] = np.interp(6.5, x, y)
        # Never connect different physical track identities by a sloped line.
        boundaries = [0]+[i for i in range(1,len(records)) if ids[i]!=ids[i-1]]+[len(records)]
        for a,b in zip(boundaries[:-1],boundaries[1:]):
            ax.plot(times[a:b], data[a:b,0], color=colors[key], lw=1.7)
            ax.scatter(times[a:b], data[a:b,0], color=colors[key], s=7)
            ax.fill_between(times[a:b], data[a:b,1], data[a:b,2], color=colors[key], alpha=.19)
        ax.set_ylabel(f'{LABELS[key]}位置 (m)')
        _clean_axes(ax)
    axes[-1].set_xlabel('时间 (s)')
    fig.tight_layout()
    fig.savefig(root/'figs/final/位置与模糊范围.png', dpi=190)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11.6, 2.5))
    statecolors = {'available':'#258c70', 'unavailable':'#e6e9ec'}
    for j,key in enumerate(('left','center','right')):
        for row in records:
            status = 'unavailable' if row['lanes'][key].get('status') == 'unavailable' else 'available'
            ax.barh(2-j, .29, left=row['time_s']-.145, height=.55, color=statecolors[status])
    ax.set_yticks([2,1,0], [LABELS[k] for k in ('left','center','right')])
    ax.set_xlabel('时间 (s)')
    ax.set_xlim(-.2, max(times)+.2)
    ax.legend(handles=[Patch(facecolor=c,label=AVAILABILITY[s]) for s,c in statecolors.items()], ncol=2,
              loc='upper center', bbox_to_anchor=(.5,1.36), frameon=False)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.tight_layout()
    fig.savefig(root/'figs/final/逐帧输出状态.png', dpi=190, bbox_inches='tight')
    plt.close(fig)


def write_browser(root, items):
    document = '''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<title>CADC 0027 全序列结果</title><style>
body{font:16px system-ui,sans-serif;color:#24343e;background:#f4f6f7;margin:0;padding:24px}
main{max-width:1500px;margin:auto}h1{font-size:25px}img{max-width:100%;background:white;border-radius:6px}
.bar{display:flex;gap:16px;align-items:center;padding:12px;background:white;position:sticky;top:0}
input{flex:1}button,select{font:inherit;padding:5px 12px}a{color:#176955}
</style><main><h1>CADC 0027 全序列结果</h1>
<p>100 帧 · 29.7 秒。左侧为原图，右侧统一展示车道线融合估计：左标线、车道中心、右标线及其模糊范围。</p>
<p>统一流程结合图像识别、车辆运动时序补全和可用的晴天先验。当前晴天约束主要作用于已配准的那段左侧黄色标线；车道中心由两侧估计共同确定。</p>
<div class="bar"><button onclick="step(-1)">上一帧</button><input id="slider" type="range" min="0" max="99" value="0" oninput="show()"><button onclick="step(1)">下一帧</button><button id="play" onclick="toggle()">播放</button><select id="kind" onchange="show()"><option value="image">原图与融合估计</option><option value="candidate">CLRNet 初步检测（中间结果）</option></select><span id="info"></span></div>
<img id="frame"><p id="status"></p>
<details id="sourceDetails"><summary>查看本帧信息来源</summary><p>以下说明同一融合过程使用的信息，不表示不同的估计方法。</p><ul id="sources"></ul></details>
<p><a href="datas/derived/current/frame_summary.csv">逐帧数值表</a> · <a href="datas/derived/current/all_curve_points.csv">全部曲线与范围</a> · <a href="datas/derived/current/sequence_results.jsonl">完整 JSONL</a> · <a href="datas/derived/current/reference_evaluation/accuracy_table.csv">晴天参考误差表</a> · <a href="notebooks/05_全序列结果与核验.ipynb">结果 notebook</a></p>
<img src="figs/final/逐帧输出状态.png"><p>以下位置位于随车前移的 6.5 米断面；横坐标向左为正，数值变化不代表油漆标线在地面移动。不同物理标线不连线。</p><img src="figs/final/位置与模糊范围.png">
<p><a href="README.txt">运行和方法说明</a></p></main><script>
const rows=DATA;let timer=null;const slider=document.getElementById('slider');
function show(){const r=rows[Number(slider.value)];const kind=document.getElementById('kind').value;document.getElementById('frame').src=r[kind];document.getElementById('info').textContent=r.frame+' / 99 · '+r.time_s.toFixed(1)+' s';document.getElementById('status').textContent=kind==='image'?r.summary:'CLRNet从当前原图直接检出的候选线，尚未经过后续融合筛选。';document.getElementById('sourceDetails').hidden=kind!=='image';const list=document.getElementById('sources');list.replaceChildren();for(const text of r.information_sources){const item=document.createElement('li');item.textContent=text;list.appendChild(item)}}
function step(d){slider.value=(Number(slider.value)+d+rows.length)%rows.length;show()}
function toggle(){if(timer){clearInterval(timer);timer=null;document.getElementById('play').textContent='播放'}else{timer=setInterval(()=>step(1),300);document.getElementById('play').textContent='暂停'}}
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')step(1);if(e.key==='ArrowLeft')step(-1)});show();
</script></html>'''
    (Path(root)/'查看全部结果.html').write_text(document.replace('DATA',json.dumps(items,ensure_ascii=False)),encoding='utf-8')


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--results',type=Path)
    a=p.parse_args();render(a.root,a.results)
