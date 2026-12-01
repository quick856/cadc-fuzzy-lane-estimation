"""Validate the packaged sources and derived lane estimates without old folders.

Run ``python -m codes.validation`` from the release root, or call verify(root).
Only verification.json is written. No inference or estimation runs on import.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np


MODEL_SHA256 = 'e50e749faead640caa422927621d069d7a2e5c84b6f99ee2acde9d4b9718a8f8'
MODEL_PATH = 'checkpoints/culane_dla34.onnx'
STREAMS = {'image_00': '.png', 'lidar_points': '.bin', 'novatel': '.txt'}
PREFIX = 'datas/cadc/2019_02_27/0027/labeled'
SUCCESS_STATUSES = {'two_sides_observed': 2, 'one_side_and_width_prior': 1,
                    'history_only': 0}
ESTIMATE_COLUMNS = ('fit_rmse_m', 'c0', 'slope', 'curvature_coefficient', 'width',
                    'left_lower', 'left_mode', 'left_upper',
                    'centre_lower', 'centre_mode', 'centre_upper',
                    'right_lower', 'right_mode', 'right_upper')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _expected_sources():
    paths = {f'datas/cadc/2019_02_27/calib/{name}': 'calibration'
             for name in [*(f'{i:02d}.yaml' for i in range(8)),
                          'extrinsics.yaml', 'README.txt']}
    for stream, suffix in STREAMS.items():
        paths.update({f'{PREFIX}/{stream}/data/{frame:010d}{suffix}': stream
                      for frame in range(100)})
        paths[f'{PREFIX}/{stream}/timestamps.txt'] = stream
    paths[f'{PREFIX}/novatel/dataformat.txt'] = 'novatel'
    paths[MODEL_PATH] = 'checkpoint'
    return paths


def _validate_manifest_scope(records):
    expected = _expected_sources()
    names = [record['path'] for record in records]
    _require(len(names) == len(set(names)), 'Manifest contains duplicate file paths')
    _require(set(names) == set(expected),
             'Manifest must contain only the original 0027 labeled front-camera, '
             'LiDAR, NovAtel, calibration and checkpoint files; '
             f'missing={sorted(set(expected)-set(names))[:4]}, '
             f'extra={sorted(set(names)-set(expected))[:4]}')
    for record in records:
        _require(record['category'] == expected[record['path']],
                 f'Incorrect manifest category: {record["path"]}')
    return expected


def _contained(root, relative):
    relative = PurePosixPath(relative)
    _require(not relative.is_absolute() and '..' not in relative.parts,
             f'Nonrelative manifest path: {relative}')
    result = (root / relative).resolve()
    _require(root in result.parents, f'Path leaves release root: {relative}')
    return result


def _source_checks(root, manifest):
    expected = _validate_manifest_scope(manifest['files'])
    total_bytes = 0
    for record in manifest['files']:
        path = _contained(root, record['path'])
        _require(path.is_file(), f'Missing source: {record["path"]}')
        size = path.stat().st_size
        _require(size == record['bytes'], f'Source size mismatch: {record["path"]}')
        _require(_sha256(path) == record['sha256'],
                 f'Source SHA-256 mismatch: {record["path"]}')
        total_bytes += size
    _require(manifest['total_files'] == len(expected), 'Manifest total_files mismatch')
    _require(manifest['total_bytes'] == total_bytes, 'Manifest total_bytes mismatch')
    # Inventory the staged source folder as well: unlisted extra cameras are rejected.
    staged = {(path.relative_to(root)).as_posix()
              for path in (root / 'datas/cadc').rglob('*') if path.is_file()}
    _require(staged == set(expected) - {MODEL_PATH},
             'Staged CADC tree contains extra or missing files relative to the approved subset')
    checkpoint_hash = _sha256(root / MODEL_PATH)
    _require(checkpoint_hash == MODEL_SHA256,
             'Checkpoint does not match the verified CLRNet CULane DLA34 release asset')
    timestamps = {}
    for stream, suffix in STREAMS.items():
        folder = root / PREFIX / stream
        frames = sorted(p.name for p in (folder / 'data').iterdir() if p.is_file())
        _require(frames == [f'{i:010d}{suffix}' for i in range(100)],
                 f'{stream}: frame identities do not match 0000000000–0000000099')
        lines = [line.strip().replace(' ', 'T') for line in
                 (folder / 'timestamps.txt').read_text(encoding='utf-8-sig').splitlines()
                 if line.strip()]
        stamps = np.asarray(lines, dtype='datetime64[ns]')
        _require(len(stamps) == 100 and not np.isnat(stamps).any(),
                 f'{stream}: expected 100 valid timestamps')
        _require(np.all(np.diff(stamps).astype('timedelta64[ns]').astype(np.int64) > 0),
                 f'{stream}: timestamps must increase strictly')
        timestamps[stream] = stamps
    camera = timestamps['image_00']
    times = (camera-camera[0]).astype('timedelta64[ns]').astype(np.float64)*1e-9
    _require(np.allclose(np.diff(times), .3, rtol=0, atol=1e-8),
             'Front-camera timestamp spacing differs from the packaged sequence')
    alignment = {}
    for stream in ('lidar_points', 'novatel'):
        difference = np.abs((timestamps[stream]-camera).astype('timedelta64[ns]').astype(float))*1e-9
        _require(difference.max() < .01, f'{stream}: timestamps are not aligned to camera frames')
        alignment[stream] = float(difference.max())
    return times, dict(files=len(expected), bytes=total_bytes,
                      sha256_all_match=True, checkpoint_sha256=checkpoint_hash,
                      stream_frames={name: 100 for name in STREAMS},
                      duration_s=float(times[-1]), maximum_timestamp_offset_s=alignment)


def _number(row, name):
    value = row.get(name, '')
    return float('nan') if value in ('', None) else float(value)


def _integer(value, context):
    number = float(value)
    _require(np.isfinite(number) and number.is_integer(), f'{context} must be an integer')
    return int(number)


def _estimate_checks(rows, times, settings, samples):
    _require(len(rows) == 100, f'Expected 100 estimate rows, found {len(rows)}')
    frames = [_integer(row['frame'], 'frame') for row in rows]
    _require(frames == list(range(100)), 'Estimate frames must be exactly 0–99 in timestamp order')
    row_times = np.asarray([_number(row, 'time_s') for row in rows])
    _require(np.isfinite(row_times).all() and
             np.allclose(row_times, times, rtol=0, atol=1e-8),
             'Estimate times do not match original camera timestamps')
    replicates = _integer(settings['bootstrap_replicates'], 'bootstrap_replicates')
    _require(replicates > 0, 'bootstrap_replicates must be positive')
    bounds = np.asarray(settings['lane_width_bounds_m'], dtype=float)
    _require(bounds.shape == (2,) and np.isfinite(bounds).all() and 0 < bounds[0] < bounds[1],
             'Invalid lane_width_bounds_m')
    success = []
    empty = []
    for row, frame in zip(rows, frames):
        status = row['status']
        values = np.asarray([_number(row, name) for name in ESTIMATE_COLUMNS])
        side_count = _integer(row['current_sides'], f'frame {frame} current_sides')
        history = _integer(row['history_frames'], f'frame {frame} history_frames')
        if status == 'no_lane_evidence':
            _require(np.isnan(values).all(),
                     f'Frame {frame}: no-evidence row must not contain invented estimates')
            _require(history == 0 and side_count == 0,
                     f'Frame {frame}: no-evidence row has nonzero evidence counts')
            _require(str(frame) not in samples,
                     f'Frame {frame}: no-evidence row must not have bootstrap output')
            empty.append(frame)
            continue
        _require(status in SUCCESS_STATUSES, f'Unknown status at frame {frame}: {status}')
        _require(side_count == SUCCESS_STATUSES[status],
                 f'Frame {frame}: status and current_sides disagree')
        _require(0 < history <= _integer(settings['window_frames'], 'window_frames'),
                 f'Frame {frame}: invalid number of historical frames')
        _require(np.isfinite(values).all(), f'Frame {frame}: successful estimate is not finite')
        _require(_number(row, 'fit_rmse_m') >= 0, f'Frame {frame}: negative fitting RMSE')
        width = _number(row, 'width')
        _require(bounds[0]-1e-9 <= width <= bounds[1]+1e-9,
                 f'Frame {frame}: estimated width is outside configured bounds')
        modes = np.asarray([_number(row, f'{name}_mode') for name in ('left', 'centre', 'right')])
        _require(modes[0] > modes[1] > modes[2], f'Frame {frame}: left/centre/right order invalid')
        _require(np.isclose(modes[1], (modes[0]+modes[2])/2, rtol=0, atol=1e-9),
                 f'Frame {frame}: centre is not the left/right midpoint')
        _require(np.isclose(modes[0]-modes[2], width, rtol=0, atol=1e-9) and
                 np.isclose(modes[1], _number(row, 'c0'), rtol=0, atol=1e-9),
                 f'Frame {frame}: curve coefficients and reported lane geometry disagree')
        _require(str(frame) in samples, f'Frame {frame}: missing bootstrap samples')
        draws = np.asarray(samples[str(frame)])
        _require(draws.shape == (replicates, 4) and np.isfinite(draws).all(),
                 f'Frame {frame}: bootstrap must be finite [{replicates},4], found {draws.shape}')
        _require(np.all((draws[:, 3] >= bounds[0]-1e-9) & (draws[:, 3] <= bounds[1]+1e-9)),
                 f'Frame {frame}: bootstrap lane width is outside configured bounds')
        for name, side in (('left', 1), ('centre', 0), ('right', -1)):
            lo, mode, hi = [_number(row, f'{name}_{part}') for part in ('lower', 'mode', 'upper')]
            _require(lo <= mode <= hi, f'Frame {frame}: invalid triangular order for {name}')
            quantiles = np.quantile(draws[:, 0]+side*draws[:, 3]/2, [.05, .95])
            expected = [min(quantiles[0], mode), max(quantiles[1], mode)]
            _require(np.allclose([lo, hi], expected, rtol=0, atol=1e-8),
                     f'Frame {frame}: {name} endpoints do not match stored bootstrap draws')
        success.append(frame)
    _require(set(samples.keys()) == {str(frame) for frame in success},
             'Bootstrap archive contains unexpected or missing frame keys')
    return dict(rows=100, successful_frames=len(success), no_evidence_frames=empty,
                status_counts=dict(Counter(row['status'] for row in rows)),
                bootstrap_replicates=replicates, bootstrap_shape_per_success=[replicates, 4],
                lane_width_bounds_m=bounds.tolist(), ordered_triangles=True,
                centre_is_midpoint=True, no_evidence_has_no_fabricated_values=True)


def _code_checks(root):
    files = sorted((root/'codes').rglob('*.py'))
    _require(bool(files), 'No runtime Python files found')
    violations = []
    # Build the historic-folder token without placing it in a runtime path literal.
    old_folder = ''.join(chr(code) for code in (27599, 26085, 20219, 21153))
    for path in files:
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                if re.search(r'(?i)(?:^|[\s\"\x27])[a-z]:[\\/]', value) or old_folder in value:
                    violations.append(f'{path.relative_to(root)}:{node.lineno}')
    _require(not violations, 'Nonportable historical paths in runtime code: '+', '.join(violations))
    return dict(python_files=len(files), parsed_successfully=True,
                no_absolute_windows_paths=True, no_historical_daily_folder_paths=True)


def verify(root):
    """Check source integrity and numerical consistency; write a JSON audit result.

    Raises ValueError (or the underlying I/O error) on a failed check. A failed
    audit replaces any preceding passed record, so stale success is not reported.
    The audit does not assert that every frame must yield a lane estimate.
    """
    root = Path(root).resolve()
    _require(root.is_dir(), 'Release root does not exist')
    output = root/'datas/derived/verification.json'
    report = dict(passed=False, generated_utc=datetime.now(timezone.utc).isoformat())
    try:
        manifest = _read_json(root/'datas/source_manifest.json')
        times, report['sources'] = _source_checks(root, manifest)
        derived = root/'datas/derived'
        names = ['settings.json', 'lane_estimates.csv', 'bootstrap_curves.npz',
                 'detections.json', 'ground_quality.csv', 'summary.json']
        before = {name: _sha256(derived/name) for name in names}
        settings = _read_json(derived/'settings.json')
        with (derived/'lane_estimates.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        with np.load(derived/'bootstrap_curves.npz', allow_pickle=False) as samples:
            report['estimates'] = _estimate_checks(rows, times, settings, samples)
        detections = _read_json(derived/'detections.json')
        _require(set(detections) == {str(frame) for frame in range(100)},
                 'Detection frame identities do not match the 100 source frames')
        for frame, candidates in detections.items():
            for candidate in candidates:
                uv = np.asarray(candidate['uv'], dtype=float)
                _require(uv.ndim == 2 and uv.shape[1] == 2 and len(uv) >= 4 and np.isfinite(uv).all(),
                         f'Detection frame {frame}: invalid candidate coordinates')
                _require(np.isfinite(candidate['score']) and 0 <= candidate['score'] <= 1,
                         f'Detection frame {frame}: invalid score')
        with (derived/'ground_quality.csv').open(encoding='utf-8-sig', newline='') as stream:
            ground_rows = list(csv.DictReader(stream))
        _require([int(row['frame']) for row in ground_rows] == list(range(100)),
                 'Ground-fit frame identities do not match the 100 source frames')
        summary = _read_json(derived/'summary.json')
        _require(summary['frames'] == 100 and
                 summary['status_counts'] == report['estimates']['status_counts'],
                 'Summary counts do not agree with the estimate table')
        report['runtime_code'] = _code_checks(root)
        after = {name: _sha256(derived/name) for name in names}
        _require(before == after, 'Derived results changed during verification; rerun after estimation finishes')
        report['derived_sha256'] = after
        report['passed'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        raise
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    return report


def self_test():
    """Small in-memory regression checks for scope and missing-evidence handling."""
    expected = _expected_sources()
    records = [dict(path=path, category=category) for path, category in expected.items()]
    _validate_manifest_scope(records)
    invalid = records+[dict(path=PREFIX+'/image_01/data/0000000000.png', category='image_01')]
    try:
        _validate_manifest_scope(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError('Extra camera was not rejected')
    rows = [dict(frame=i, time_s=i*.3, status='no_lane_evidence',
                 current_sides=0, history_frames=0) for i in range(100)]
    config = dict(bootstrap_replicates=200, lane_width_bounds_m=[2.9, 4.0], window_frames=7)
    report = _estimate_checks(rows, np.arange(100)*.3, config, {})
    _require(report['successful_frames'] == 0, 'All-missing sequence was incorrectly rejected')
    rows[37]['left_mode'] = 1.7
    try:
        _estimate_checks(rows, np.arange(100)*.3, config, {})
    except ValueError:
        pass
    else:
        raise AssertionError('Invented no-evidence estimate was not rejected')
    return dict(passed=True, approved_source_scope=True, rejects_extra_camera=True,
                accepts_missing_evidence=True, rejects_invented_missing_estimate=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args(argv)
    result = self_test() if args.self_test else verify(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
