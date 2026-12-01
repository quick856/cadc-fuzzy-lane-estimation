"""Numerical checks for CADC geometry; run directly with --data-root PATH.

Tests use synthetic planes for exact inverses and real LiDAR for fit quality.
No outputs or source images are modified. A compact JSON report is printed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

try:
    from .geometry import Geometry, fit_ground_plane, transform_points
except ImportError:
    from geometry import Geometry, fit_ground_plane, transform_points


def run_checks(data_root: Path, all_frames: bool = False) -> dict:
    g = Geometry(data_root)
    np.testing.assert_allclose(g.timestamps_s[-1], 29.7, atol=1e-9)
    assert len(g) == 100
    # Independent Euler construction matches the official explicit formula.
    expected_rotation = Rotation.from_euler(
        "ZXY", np.column_stack((-g.novatel[:, 9], g.novatel[:, 8], g.novatel[:, 7])),
        degrees=True).as_matrix()
    np.testing.assert_allclose(g.poses_world_imu[:, :3, :3], expected_rotation, atol=2e-15)
    np.testing.assert_allclose(g.poses_world_imu[0, :3, 3], 0, atol=1e-15)
    # LiDAR->IMU->world must equal the stored LiDAR pose; using the other
    # extrinsic direction would fail this non-identity-frame check.
    np.testing.assert_allclose(g.poses_world_lidar @ g.calibration.T_lidar_imu,
                               g.poses_world_imu, atol=5e-14)
    # Synthetic floor includes nonzero slopes and diverse ranges/lateral values.
    xy = np.array([[4.5, -1.7], [6.5, 0.0], [11., 1.7], [16., -2.4], [9.3, 2.6]])
    synthetic = np.column_stack((xy, -2.3 + 0.015*xy[:, 0] - 0.012*xy[:, 1]))
    plane = np.array([-0.015, 0.012, 1., 2.3])
    projection_errors = {}
    for domain in ("undistorted", "raw"):
        pixels = g.ground_to_pixel(synthetic, image_domain=domain)
        recovered = g.pixel_to_ground(pixels, plane, image_domain=domain)
        np.testing.assert_allclose(recovered, synthetic, atol=2e-10)
        reprojection = g.ground_to_pixel(recovered, image_domain=domain)
        np.testing.assert_allclose(reprojection, pixels, atol=2e-10)
        projection_errors[domain] = {
            "xyz_max_abs_error_m": float(np.max(np.abs(recovered-synthetic))),
            "pixel_max_abs_error_px": float(np.max(np.abs(reprojection-pixels))),
        }
    moved = g.transform_between_frames(synthetic, 31, 37)
    restored = g.transform_between_frames(moved, 37, 31)
    np.testing.assert_allclose(restored, synthetic, atol=2e-12)
    direct_world = transform_points(synthetic, g.poses_world_lidar[g.frame_index(31)])
    moved_world = transform_points(moved, g.poses_world_lidar[g.frame_index(37)])
    np.testing.assert_allclose(direct_world, moved_world, atol=2e-12)
    source_frames = [31, 37, 31, 77]
    stochastic = g.sample_relative_transforms(source_frames, 37, np.random.default_rng(12345))
    assert sorted(stochastic) == [31, 37, 77]
    np.testing.assert_array_equal(stochastic[37], np.eye(4))
    # Independent reconstruction uses SciPy's Euler rotations and the same RNG;
    # it checks the clockwise-azimuth sign, lever arm, and shared current draw.
    rng_pose = np.random.default_rng(12345)
    expected_poses = {}
    for frame in [31, 37, 77]:
        i = g.frame_index(frame)
        position = g.poses_world_imu[i, :3, 3] + rng_pose.normal(0, g.pose_std['position_enu_std_m'][i])
        angles = g.novatel[i, 7:10] + rng_pose.normal(0, g.pose_std['roll_pitch_azimuth_std_deg'][i])
        T = np.eye(4)
        T[:3, :3] = Rotation.from_euler('ZXY', [-angles[2], angles[1], angles[0]], degrees=True).as_matrix()
        T[:3, 3] = position
        expected_poses[frame] = T @ np.linalg.inv(g.calibration.T_lidar_imu)
    stochastic_error = 0.0
    for frame in [31, 77]:
        expected = np.linalg.inv(expected_poses[37]) @ expected_poses[frame]
        np.testing.assert_allclose(stochastic[frame], expected, atol=2e-12)
        stochastic_error = max(stochastic_error, float(np.max(np.abs(stochastic[frame]-expected))))
    position_std = g.pose_std['position_enu_std_m'].copy()
    attitude_std = g.pose_std['roll_pitch_azimuth_std_deg'].copy()
    try:
        g.pose_std['position_enu_std_m'][:] = 0
        g.pose_std['roll_pitch_azimuth_std_deg'][:] = 0
        zero_error = g.sample_relative_transforms(source_frames, 37, np.random.default_rng(234))
        zero_std_error = 0.0
        for frame in [31, 37, 77]:
            nominal = g.relative_transform(frame, 37)
            np.testing.assert_allclose(zero_error[frame], nominal, atol=2e-12)
            zero_std_error = max(zero_std_error, float(np.max(np.abs(zero_error[frame]-nominal))))
    finally:
        g.pose_std['position_enu_std_m'][:] = position_std
        g.pose_std['roll_pitch_azimuth_std_deg'][:] = attitude_std
    # Plane estimator must recover an independently generated sloping road
    # despite 150 off-plane returns, without fitting the known coefficients.
    rng = np.random.default_rng(723)
    xy_train = np.column_stack((rng.uniform(4, 17, 600), rng.uniform(-3, 3, 600)))
    z = -2.3 + .015*xy_train[:, 0] - .012*xy_train[:, 1] + rng.normal(0, .012, 600)
    z[:150] += rng.uniform(.25, .9, 150)
    fitted = fit_ground_plane(np.column_stack((xy_train, z)), seed=345)
    np.testing.assert_allclose(fitted.coefficients, [.015, -.012, -2.3], atol=.006)
    assert np.linalg.eigvalsh(fitted.coefficient_covariance).min() >= -1e-12
    assert np.linalg.eigvalsh(fitted.covariance).min() >= -1e-12
    # Check analytic covariance Jacobian using numerical differentiation.
    a, b, c = fitted.coefficients
    def normalized(beta):
        a0, b0, c0 = beta
        return np.array([-a0, -b0, 1, -c0]) / np.sqrt(1+a0*a0+b0*b0)
    J = np.column_stack([(normalized(fitted.coefficients + np.eye(3)[i]*1e-6) -
                          normalized(fitted.coefficients - np.eye(3)[i]*1e-6))/(2e-6)
                         for i in range(3)])
    np.testing.assert_allclose(fitted.covariance, J@fitted.coefficient_covariance@J.T,
                               rtol=5e-8, atol=1e-13)
    frames = list(g.frame_ids) if all_frames else [0, 31, 37, 58, 65, 73, 77, 95, 99]
    rows = []
    for frame in frames:
        road = g.fit_ground(int(frame))
        assert road.quality["inlier_count"] >= 50
        assert -3.0 < road.quality["height_at_6_5m_m"] < -1.0
        assert road.quality["orthogonal_rmse_m"] < .075
        assert road.plane[2] > 0
        np.testing.assert_allclose(np.linalg.norm(road.plane[:3]), 1, atol=1e-12)
        section = np.column_stack((xy, road.height(xy)))
        reprojection = g.pixel_to_ground(g.ground_to_pixel(section), road)
        np.testing.assert_allclose(reprojection, section, atol=1e-10)
        rows.append({"frame": int(frame), **{k: road.quality[k] for k in
                    ("inlier_count", "inlier_fraction", "orthogonal_rmse_m", "height_at_6_5m_m", "tilt_deg")}})
    report = {
        "passed": True, "frame_count": len(g), "duration_s": float(g.timestamps_s[-1]),
        "image_domain": g.image_domain, "projection_roundtrip": projection_errors,
        "pose_roundtrip_max_abs_error_m": float(np.max(np.abs(restored-synthetic))),
        "official_rotation_max_abs_error": float(np.max(np.abs(expected_rotation-g.poses_world_imu[:, :3, :3]))),
        "sampled_pose_tests": {"zero_std_matches_nominal_max_error": zero_std_error,
                               "independent_scipy_reference_max_error": stochastic_error,
                               "current_to_current_exact_identity": True,
                               "distinct_source_count_with_duplicate_input": len(stochastic)},
        "lidar_camera_timestamp_max_offset_ms": float(np.max(np.abs(
            (g.timestamps["lidar"]-g.timestamps["camera"]).astype("timedelta64[ns]").astype(float))))/1e6,
        "novatel_camera_timestamp_max_offset_ms": float(np.max(np.abs(
            (g.timestamps["novatel"]-g.timestamps["camera"]).astype("timedelta64[ns]").astype(float))))/1e6,
        "ground_frames_tested": len(rows),
        "ground_rmse_range_m": [min(x["orthogonal_rmse_m"] for x in rows), max(x["orthogonal_rmse_m"] for x in rows)],
        "ground_height_range_m": [min(x["height_at_6_5m_m"] for x in rows), max(x["height_at_6_5m_m"] for x in rows)],
        "ground_quality": rows,
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1]/"datas"/"cadc")
    parser.add_argument("--all-frames", action="store_true")
    arguments = parser.parse_args()
    print(json.dumps(run_checks(arguments.data_root, arguments.all_frames), ensure_ascii=False, indent=2))
