"""Small independent numerical/causality checks; no CADC files or inference needed."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

from . import motion_fusion as mf


class FakeGeometry:
    def __init__(self, length=7, lateral_positions=None):
        self.timestamps_s = np.arange(length) * .3
        self.poses_world_lidar = np.tile(np.eye(4), (length, 1, 1))
        self.poses_world_lidar[:, 0, 3] = np.arange(length) * .15
        if lateral_positions is not None:
            self.poses_world_lidar[:, 1, 3] = lateral_positions
        self.sample_calls = []

    def __len__(self):
        return len(self.timestamps_s)

    def relative_transform(self, old, current):
        return np.linalg.inv(self.poses_world_lidar[current]) @ self.poses_world_lidar[old]

    def transform_between_frames(self, points, old, current):
        T = self.relative_transform(old, current)
        return points @ T[:3, :3].T + T[:3, 3]

    def sample_relative_transforms(self, history, current, rng):
        self.sample_calls.append((tuple(history), current))
        result = {}
        for old in history:
            T = self.relative_transform(old, current)
            if old != current:
                T[1, 3] += rng.normal(0, .01)
            result[old] = T
        return result

    def pixel_to_ground(self, uv, plane):
        # A deliberately simple known camera model: uv already denotes x,y metres.
        return np.column_stack((uv, np.zeros(len(uv))))


def records(frame, *, centre=.15, slope=.025, xmin=4.5, xmax=16.):
    x = np.linspace(xmin, xmax, 40)
    result = []
    for side in [1, -1]:
        y = centre + slope * x + side * mf.CONFIG['lane_width_mean_m'] / 2
        xyz = np.column_stack((x, y, np.zeros(len(x))))
        result.append(dict(frame=frame, side=side, variant=0, score=.9,
                           weight=.9, xyz=xyz, uv=xyz[:, :2].copy()))
    return result


def experiment(length=7, observation_frames=None, lateral_positions=None):
    exp = mf.Experiment.__new__(mf.Experiment)
    exp.cfg = dict(mf.CONFIG, bootstrap_replicates=3)
    exp.g = FakeGeometry(length, lateral_positions)
    exp.ground = {f: SimpleNamespace(coefficients=np.zeros(3),
                    coefficient_covariance=np.zeros((3, 3))) for f in range(length)}
    exp.observations = {}
    exp.single = {}
    observation_frames = set(range(length) if observation_frames is None else observation_frames)
    for f in range(length):
        rec = records(f) if f in observation_frames else []
        exp.observations[f] = rec
        if rec:
            model = mf.fit_spline(rec, exp.cfg)
            curve = mf.output_curve(model, f, f, exp.g, exp.ground)
            exp.single[f] = dict(model=model, anchor=f, records=rec, curve=curve)
    return exp


class MotionFusionChecks(TestCase):
    def test_basis_preserves_affine_geometry(self):
        knots = np.arange(-4., 24., 4.)
        x = np.linspace(0., 15., 71)
        B = mf.basis(x, knots)
        np.testing.assert_allclose(B.sum(axis=1), 1., atol=1e-14)
        np.testing.assert_allclose(B @ (.2 + .07 * knots), .2 + .07*x, atol=1e-14)

    def test_fit_recovers_known_straight_parallel_lines(self):
        exp = experiment()
        rec = records(0, centre=.23, slope=.04)
        model = mf.fit_spline(rec, exp.cfg)
        curve = mf.output_curve(model, 0, 0, exp.g, exp.ground)
        expected = .23 + .04 * mf.GRID
        np.testing.assert_allclose(curve[1], expected, atol=2e-6)
        np.testing.assert_allclose(curve[0]-curve[2], mf.CONFIG['lane_width_mean_m'], atol=2e-6)
        np.testing.assert_allclose((curve[0]+curve[2])/2, curve[1], atol=1e-12)

    def test_output_does_not_extend_past_observed_extent(self):
        exp = experiment()
        model = mf.fit_spline(records(0, xmin=6., xmax=10.), exp.cfg)
        curve = mf.output_curve(model, 0, 0, exp.g, exp.ground)
        outside = (mf.GRID < 6.) | (mf.GRID > 10.)
        self.assertTrue(np.isnan(curve[:, outside]).all())
        self.assertTrue(np.isfinite(curve[:, ~outside]).all())
        moved = mf.output_curve(model, 0, 2, exp.g, exp.ground)
        outside_moved = (mf.GRID < 5.7) | (mf.GRID > 9.7)
        self.assertTrue(np.isnan(moved[:, outside_moved]).all())

    def test_no_detection_does_not_relabel_old_lane_as_current(self):
        exp = experiment(3, observation_frames={0}, lateral_positions=[0., 4., 4.])
        state, reason = exp.motion_state(exp.single[0], 1)
        self.assertIsNone(state)
        self.assertEqual(reason, 'outside_current_lane')
        table, _, _ = exp.replay(draws=False)
        current = table[(table.frame >= 1) & table.method.isin(['motion', 'fusion'])]
        self.assertFalse(current.available.any())

    def test_past_road_behind_vehicle_is_not_extended_forward(self):
        exp = experiment(3, observation_frames={0})
        exp.g.poses_world_lidar[1:, 0, 3] = 20.
        state, reason = exp.motion_state(exp.single[0], 1)
        self.assertIsNone(state)
        self.assertEqual(reason, 'section_not_observed')
        table, _, _ = exp.replay(draws=False)
        later = table[(table.frame >= 1) & table.method.isin(['motion', 'fusion'])]
        self.assertFalse(later.available.any())

    def test_history_expires_without_new_observations(self):
        exp = experiment(7, observation_frames={0})
        table, _, _ = exp.replay(draws=False)
        later = table[(table.time_s > exp.cfg['maximum_prediction_age_s'] + 1e-8)
                      & table.method.isin(['motion', 'fusion'])]
        self.assertGreater(len(later), 0)
        self.assertFalse(later.available.any())

    def test_changing_future_observations_does_not_change_prefix(self):
        exp = experiment()
        _, original, _ = exp.replay(draws=False)
        # Alter every observation strictly after frame 2, including its single-frame cache.
        for f in range(3, len(exp.g)):
            exp.observations[f] = records(f, centre=-.6, slope=-.04)
            model = mf.fit_spline(exp.observations[f], exp.cfg)
            exp.single[f] = dict(model=model, anchor=f, records=exp.observations[f],
                curve=mf.output_curve(model, f, f, exp.g, exp.ground))
        _, changed, _ = exp.replay(draws=False)
        for name, values in original.items():
            frame = int(name.split('_')[1])
            if frame <= 2:
                np.testing.assert_equal(values, changed[name], err_msg=name)

    def test_holdout_sources_exclude_all_masked_and_future_frames(self):
        exp = experiment()
        withheld = {2, 3}
        table, _, _ = exp.replay(withheld=withheld, draws=False)
        self.assertFalse(table[(table.method == 'image') & table.frame.isin(withheld)].available.any())
        for _, row in table[table.available].iterrows():
            used = {int(value) for value in str(row.source_frames).split(',')}
            self.assertTrue(used.isdisjoint(withheld), (row.frame, row.method, used))
            self.assertLessEqual(max(used), row.frame)

    def test_repeated_bootstrap_frame_reuses_common_perturbation(self):
        exp = experiment(3)
        rec = records(0) + records(1)
        state = dict(anchor=0, records=rec, model=mf.fit_spline(exp.to_anchor(rec, 0), exp.cfg))
        observed_records = []
        original_fit = mf.fit_spline

        def inspect_fit(data, cfg, *args, **kwargs):
            observed_records.append(data)
            return original_fit(data, cfg, *args, **kwargs)

        # Force a duplicate frame draw; its geometry must be reused, not re-perturbed.
        with patch.object(mf, 'block_resample', return_value=[0, 0]), \
             patch.object(mf, 'fit_spline', side_effect=inspect_fit):
            draws = exp.sample_curves(state, 1, 0)
        self.assertEqual(len(draws), exp.cfg['bootstrap_replicates'])
        self.assertEqual(len(exp.g.sample_calls), exp.cfg['bootstrap_replicates'])
        for data in observed_records:
            self.assertEqual([r['frame'] for r in data], [0, 0, 0, 0])
            np.testing.assert_array_equal(data[0]['xyz'], data[2]['xyz'])
            np.testing.assert_array_equal(data[1]['xyz'], data[3]['xyz'])
            # Left and right lines share each frame's lateral pose/residual perturbation.
            np.testing.assert_allclose(data[0]['xyz'][:, 1]-data[1]['xyz'][:, 1],
                                       mf.CONFIG['lane_width_mean_m'], atol=1e-12)


if __name__ == '__main__':
    main(verbosity=2)
