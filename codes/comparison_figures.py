"""Render CADC comparison figures from saved results, without refitting models."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon


METHODS = ('image', 'motion', 'fusion')
LABELS = {'image': '图像估计', 'motion': '运动预测', 'fusion': '融合估计'}
METHOD_COLORS = {'image': '#B46832', 'motion': '#447C9B', 'fusion': '#40836A'}
FEATURE_COLORS = {'left': '#E4B12A', 'centre': '#50A47D', 'right': '#EEEEEA'}
SIDES = ('left', 'centre', 'right')


def style():
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'],
        'font.size': 10, 'axes.labelsize': 10.5, 'axes.titlesize': 11,
        'axes.unicode_minus': False, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': .8,
        'savefig.facecolor': 'white', 'pdf.fonttype': 42,
        'grid.color': '#DCE1E3', 'grid.linewidth': .65})


def save(fig, path):
    fig.savefig(path.with_suffix('.png'), dpi=300, bbox_inches='tight', pad_inches=.08)
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def load_geometry(root):
    name = '_cadc_comparison_geometry'
    spec = importlib.util.spec_from_file_location(name, root/'codes/geometry.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.Geometry(root/'datas/cadc')


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def number(row, field):
    value = row.get(field, '')
    return float(value) if value not in ('', None) else np.nan


def available(row):
    return str(row['available']).lower() == 'true'


def segments(mask):
    starts = np.flatnonzero(mask & np.r_[True, ~mask[:-1]])
    ends = np.flatnonzero(mask & np.r_[~mask[1:], True])+1
    return [slice(start, end) for start, end in zip(starts, ends) if end-start >= 2]


def choose_frames(rows, requested):
    eligible = set.intersection(*[{int(row['frame']) for row in rows
        if row['method'] == method and available(row)} for method in METHODS])
    chosen = []
    mapping = []
    for frame in requested:
        pool = eligible-set(chosen)
        selection = min(pool, key=lambda other: (abs(other-frame), other)) if pool else frame
        chosen.append(selection)
        mapping.append({'requested': frame, 'displayed': selection,
                        'rule': 'requested frame if available in all methods; otherwise nearest common available frame'})
    return chosen, mapping


def overlays(geometry, rows, curves, frames, out):
    grid = curves['grid_x']
    lookup = {(row['method'], int(row['frame'])): row for row in rows}
    for method in METHODS:
        fig, axes = plt.subplots(2, 2, figsize=(11.7, 5.9))
        fig.subplots_adjust(left=.015, right=.985, top=.93, bottom=.12, wspace=.025, hspace=.19)
        for ax, frame in zip(axes.flat, frames):
            raw = np.asarray(Image.open(geometry.image_path(frame)))
            ax.imshow(raw)
            key = f'{method}_{frame:03d}'
            if key+'_mode' in curves and available(lookup[(method, frame)]):
                plane = geometry.fit_ground(frame)
                mode, lower, upper = [curves[key+'_'+part] for part in ('mode', 'lower', 'upper')]
                def project(y):
                    xyz = np.column_stack((grid, y, np.zeros(len(grid))))
                    xyz[:, 2] = xyz[:, :2]@plane.coefficients[:2]+plane.coefficients[2]
                    return geometry.ground_to_pixel(xyz)
                for index, side in enumerate(SIDES):
                    uv = project(mode[index])
                    lo, hi = project(lower[index]), project(upper[index])
                    mask = np.isfinite(uv).all(1) & np.isfinite(lo).all(1) & np.isfinite(hi).all(1)
                    for segment in segments(mask):
                        boundary = np.vstack((lo[segment], hi[segment][::-1]))
                        color = FEATURE_COLORS[side]
                        ax.add_patch(Polygon(boundary, closed=True, facecolor=color,
                            edgecolor='#777777' if side == 'right' else color,
                            linewidth=.45, alpha=.28 if side == 'centre' else .5))
                        ax.plot(uv[segment, 0], uv[segment, 1], color=color,
                            lw=1.3 if side == 'centre' else 1.6,
                            ls='--' if side == 'centre' else '-')
            else:
                ax.text(.035, .07, '本帧无可用估计', transform=ax.transAxes,
                        color='white', fontsize=10, bbox={'facecolor': '#333333', 'alpha': .6, 'edgecolor': 'none'})
            height, width = raw.shape[:2]
            ax.set_xlim(0, width-1)
            ax.set_ylim(min(height-1, 805), 300)
            ax.axis('off')
            ax.set_title(f'第 {frame} 帧  {geometry.timestamps_s[frame]:.1f} s', loc='left', pad=5)
        legend = [Patch(facecolor=FEATURE_COLORS[side], edgecolor='#999999' if side == 'right' else 'none',
                        alpha=.6, label=label) for side, label in
                  [('left', '左侧标线位置及范围'), ('centre', '车道中心位置及范围'), ('right', '右侧标线位置及范围')]]
        fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .035),
                   ncol=3, frameon=False, handlelength=2.)
        fig.suptitle(LABELS[method], y=.99, fontsize=12.5, fontweight='bold')
        save(fig, out/f'{method}_overlays')


def time_bands(rows, out):
    fig, axes = plt.subplots(3, 1, figsize=(10.6, 7.3), sharex=True)
    fig.subplots_adjust(left=.105, right=.985, top=.91, bottom=.09, hspace=.15)
    for ax, side, side_label in zip(axes, SIDES, ['左侧标线', '车道中心', '右侧标线']):
        for method in METHODS:
            data = sorted([row for row in rows if row['method'] == method], key=lambda row: int(row['frame']))
            time = np.asarray([number(row, 'time_s') for row in data])
            matrix = np.asarray([[number(row, side+'_'+part) for part in ('lower', 'mode', 'upper')] for row in data])
            matrix[[not available(row) for row in data]] = np.nan
            # Separate road-map tracks; a new track must not be connected by a line.
            track = [row.get('track', '') for row in data]
            break_before = [index for index in range(1, len(data))
                            if track[index] and track[index-1] and track[index] != track[index-1]]
            if break_before:
                time = np.insert(time, break_before, np.nan)
                matrix = np.insert(matrix, break_before, np.nan, axis=0)
            color = METHOD_COLORS[method]
            ax.fill_between(time, matrix[:, 0], matrix[:, 2], color=color, alpha=.14, linewidth=0)
            ax.plot(time, matrix[:, 1], lw=1.5, color=color, label=LABELS[method])
        ax.set_ylabel(side_label+'位置 (m)')
        ax.grid(axis='both', alpha=.7)
        ax.margins(x=.01)
    axes[-1].set_xlabel('相对首帧时间 (s)')
    axes[-1].set_xlim(0, 29.7)
    fig.legend(handles=[Line2D([], [], color=METHOD_COLORS[method], lw=2, label=LABELS[method])
                        for method in METHODS], loc='upper center', bbox_to_anchor=(.54, .985),
               ncol=3, frameon=False)
    save(fig, out/'positions_and_fuzzy_ranges')


def world_map(geometry, rows, out, section=6.5):
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    line_colors = {'left': '#B78D20', 'centre': '#378367', 'right': '#4F7183'}
    by_track = {}
    data = sorted([row for row in rows if row['method'] == 'fusion' and available(row)],
                  key=lambda row: int(row['frame']))
    for row in data:
        frame = int(row['frame'])
        plane = geometry.fit_ground(frame)
        xy = np.asarray([[section, number(row, side+'_mode')] for side in SIDES])
        xyz = np.column_stack((xy, xy@plane.coefficients[:2]+plane.coefficients[2]))
        pose = geometry.poses_world_lidar[geometry.frame_index(frame)]
        world = xyz@pose[:3, :3].T+pose[:3, 3]
        by_track.setdefault(row['track'], []).append((frame, world))
    for observations in by_track.values():
        # A track discontinuity or missing frame remains a gap in the drawing.
        groups = []
        for observation in observations:
            if not groups or observation[0] != groups[-1][-1][0]+1:
                groups.append([])
            groups[-1].append(observation)
        for group in groups:
            if len(group) < 2:
                continue
            points = np.asarray([item[1] for item in group])
            for index, side in enumerate(SIDES):
                ax.plot(points[:, index, 0], points[:, index, 1], color=line_colors[side],
                        lw=1.4, alpha=.95, ls='--' if side == 'centre' else '-')
    route = geometry.poses_world_lidar[:, :2, 3]
    ax.plot(route[:, 0], route[:, 1], color='#999999', ls='--', lw=.9, zorder=0)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('东向位置 (m)')
    ax.set_ylabel('北向位置 (m)')
    ax.grid(alpha=.55)
    ax.margins(.06)
    handles = [Line2D([], [], color=line_colors[side], lw=1.5,
                     ls='--' if side == 'centre' else '-', label=label)
               for side, label in [('left', '左侧标线估计'), ('centre', '车道中心估计'), ('right', '右侧标线估计')]]
    handles.append(Line2D([], [], color='#999999', ls='--', lw=1, label='车辆行驶轨迹'))
    fig.legend(handles=handles, loc='upper center', ncol=2, frameon=False)
    fig.subplots_adjust(top=.85, left=.08, right=.985, bottom=.13)
    save(fig, out/'world_lane_map')


def holdout_plot(rows, out):
    if not rows:
        return False
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    windows = sorted(set(int(row['window']) for row in rows))
    for method in ('motion', 'fusion'):
        for window in windows:
            observations = [row for row in rows if row['method'] == method and int(row['window']) == window]
            frames = sorted(set(int(row['frame']) for row in observations))
            time, error = [], []
            for frame in frames:
                values = [row for row in observations if int(row['frame']) == frame]
                time.append(number(values[0], 'time_s'))
                error.append(np.sqrt(np.mean([number(row, 'mse_m2') for row in values])))
            ax.plot(time, error, color=METHOD_COLORS[method], marker='o' if method == 'motion' else 's',
                    markersize=4.2, lw=1.4, markeredgecolor='white', markeredgewidth=.5)
    ax.set_xlabel('相对首帧时间 (s)')
    ax.set_ylabel('与留出图像观测的均方根偏差 (m)')
    ax.grid(alpha=.65)
    ax.set_ylim(bottom=0)
    handles = [Line2D([], [], color=METHOD_COLORS[m], marker='o' if m == 'motion' else 's',
                      markersize=4.5, lw=1.4, label=LABELS[m]) for m in ('motion', 'fusion')]
    ax.legend(handles=handles, frameon=False, loc='upper left', ncol=2)
    fig.tight_layout()
    save(fig, out/'heldout_observation_consistency')
    return True


def plot_comparison(root, results, out, requested=(31, 37, 77, 95)):
    root, results, out = Path(root).resolve(), Path(results).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    style()
    geometry = load_geometry(root)
    rows = read_rows(results/'method_estimates.csv')
    frames, frame_selection = choose_frames(rows, requested)
    with np.load(results/'method_curves.npz', allow_pickle=False) as curves:
        overlays(geometry, rows, curves, frames, out)
    time_bands(rows, out)
    world_map(geometry, rows, out)
    has_holdout = holdout_plot(read_rows(results/'holdout_errors.csv'), out)
    metadata = {'frame_selection': frame_selection,
        'overlay_rule': 'Same four frames for all methods; nearest available replacement, not error-ranked.',
        'world_coordinates': 'Per-frame fusion estimate at 6.5 m transformed to the fixed NovAtel local east/north origin; separate tracks and frame gaps are not joined. Vehicle route is a separate gray dashed line.',
        'time_plot': '6.5 m section in current vehicle coordinates; gaps retained; shade is fuzzy support.',
        'holdout': 'Frame-wise root mean square difference averaged equally over available sides; held-out CLRNet observations are not ground truth.',
        'holdout_figure_created': has_holdout}
    (out/'figure_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(plot_comparison(args.root, args.results, args.out), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
