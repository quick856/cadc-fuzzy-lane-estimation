"""CADC sensor geometry, road-plane fitting, and ego-motion compensation.

Coordinates are metres: LiDAR x forward, y left, z up; camera x right,
y down, z forward. T_A_B maps points from frame B into frame A.

The CADC *labeled* release has already undistorted images and motion-corrected
point clouds (Pitropov et al., CADC paper, VIII-A). Accordingly, its default
image_domain is 'undistorted'. Do not undistort these PNGs a second time.
The 'raw' projection option applies the supplied Brown--Conrady coefficients.

Primary references for the conventions implemented here:
https://arxiv.org/html/2001.10117 (V, VIII-A)
https://github.com/mpitropov/cadc_devkit/blob/master/convert_novatel_to_pose.py
https://github.com/mpitropov/cadc_devkit/blob/master/lidar_utils.py

This module reads only the supplied CADC files. It uses no lane annotations,
clear-weather images, prior detections, or other day's experiment code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import yaml
from pyproj import Transformer


Array = np.ndarray


def _yaml(path: Path) -> Dict[str, Any]:
    # CADC uses the legacy '%YAML 1.0' directive, unsupported by PyYAML.
    text = path.read_text(encoding="utf-8-sig")
    text = "\n".join(line for line in text.splitlines()
                     if not line.startswith("%YAML"))
    return yaml.safe_load(text)


@dataclass(frozen=True)
class CameraCalibration:
    K: Array
    distortion: Array
    T_lidar_camera: Array
    T_camera_lidar: Array
    T_lidar_imu: Array
    image_size: Tuple[int, int]  # (width, height)
    camera: int


def load_calibration(calibration_dir: Union[str, Path], camera: int = 0) -> CameraCalibration:
    """Read the official camera matrix and CAMxx-to-LiDAR extrinsic."""
    folder = Path(calibration_dir)
    intr = _yaml(folder / f"{camera:02d}.yaml")
    extr = _yaml(folder / "extrinsics.yaml")
    K = np.asarray(intr["camera_matrix"]["data"], dtype=float).reshape(3, 3)
    distortion = np.asarray(intr["distortion_coefficients"]["data"], dtype=float)
    if intr.get("distortion_model") != "plumb_bob" or distortion.size != 5:
        raise ValueError("Expected the five-coefficient CADC plumb_bob calibration")
    # CAM00 is the rectified/calibrated camera frame used by the official
    # projection demo. T_LIDAR_00CAMERA is a different intermediate transform.
    T_lidar_camera = np.asarray(extr[f"T_LIDAR_CAM{camera:02d}"], dtype=float)
    T_lidar_imu = np.asarray(extr["T_LIDAR_GPSIMU"], dtype=float)
    return CameraCalibration(K, distortion, T_lidar_camera,
                             np.linalg.inv(T_lidar_camera), T_lidar_imu,
                             (int(intr["image_width"]), int(intr["image_height"])), camera)


def transform_points(points: Array, transform: Array) -> Array:
    """Apply a 4x4 transform, preserving leading dimensions of (..., 3)."""
    points = np.asarray(points, dtype=float)
    if points.shape[-1] != 3:
        raise ValueError("Points must have a final dimension of three")
    return points @ np.asarray(transform)[:3, :3].T + np.asarray(transform)[:3, 3]


def _distort_normalized(xy: Array, coefficients: Array) -> Array:
    k1, k2, p1, p2, k3 = coefficients
    x, y = xy[:, 0], xy[:, 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    return np.column_stack((x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x*x),
                            y * radial + p1 * (r2 + 2 * y*y) + 2 * p2 * x * y))


def _undistort_normalized(xyd: Array, coefficients: Array) -> Array:
    """Invert Brown--Conrady distortion by Newton iteration, without OpenCV."""
    k1, k2, p1, p2, k3 = coefficients
    xy = xyd.copy()
    for _ in range(30):
        residual = _distort_normalized(xy, coefficients) - xyd
        x, y = xy[:, 0], xy[:, 1]
        r2 = x*x + y*y
        radial = 1 + k1*r2 + k2*r2**2 + k3*r2**3
        d = k1 + 2*k2*r2 + 3*k3*r2**2
        j11 = radial + 2*x*x*d + 2*p1*y + 6*p2*x
        j12 = 2*x*y*d + 2*p1*x + 2*p2*y
        j22 = radial + 2*y*y*d + 6*p1*y + 2*p2*x
        det = j11*j22 - j12*j12
        safe = np.abs(det) > 1e-14
        step = np.zeros_like(xy)
        step[safe, 0] = (j22[safe]*residual[safe, 0] - j12[safe]*residual[safe, 1]) / det[safe]
        step[safe, 1] = (-j12[safe]*residual[safe, 0] + j11[safe]*residual[safe, 1]) / det[safe]
        xy -= step
        if np.max(np.abs(step), initial=0.0) < 1e-12:
            break
    failed = np.linalg.norm(_distort_normalized(xy, coefficients) - xyd, axis=1) > 1e-7
    xy[failed] = np.nan
    return xy


def _check_domain(image_domain: str) -> None:
    if image_domain not in ("undistorted", "raw"):
        raise ValueError("image_domain must be 'undistorted' or 'raw'")


def ground_to_pixel(points: Array, calibration: CameraCalibration,
                    image_domain: str = "undistorted") -> Array:
    """Project LiDAR-frame 3-D points to pixels; behind-camera points are NaN.

    Pixel coordinates may lie outside the image. The caller can test the image
    dimensions when plotting or sampling. The full K, including its skew, is used.
    """
    _check_domain(image_domain)
    points = np.asarray(points, dtype=float)
    shape = points.shape[:-1]
    xyz = transform_points(points.reshape(-1, 3), calibration.T_camera_lidar)
    valid = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 1e-8)
    xy = np.full((len(xyz), 2), np.nan)
    xy[valid] = xyz[valid, :2] / xyz[valid, 2, None]
    if image_domain == "raw":
        xy[valid] = _distort_normalized(xy[valid], calibration.distortion)
    homogeneous = np.column_stack((xy, np.ones(len(xy)))) @ calibration.K.T
    uv = homogeneous[:, :2] / homogeneous[:, 2, None]
    return uv.reshape(shape + (2,))


def _plane_vector(plane: Union[Array, "GroundPlane"]) -> Array:
    value = plane.plane if isinstance(plane, GroundPlane) else np.asarray(plane, dtype=float)
    if value.shape != (4,) or not np.isfinite(value).all() or np.linalg.norm(value[:3]) < 1e-10:
        raise ValueError("Plane must be four finite coefficients [nx,ny,nz,d]")
    return value


def pixel_to_ground(uv: Array, plane: Union[Array, "GroundPlane"],
                    calibration: CameraCalibration, image_domain: str = "undistorted",
                    max_range: Optional[float] = 100.0) -> Array:
    """Intersect camera rays with n.x+d=0 in LiDAR coordinates.

    Rays parallel to the road, behind the camera, or beyond max_range yield NaN.
    A raw input is undistorted at the ray level; the PNG need not be resampled.
    """
    _check_domain(image_domain)
    uv = np.asarray(uv, dtype=float)
    if uv.shape[-1] != 2:
        raise ValueError("Pixels must have a final dimension of two")
    shape = uv.shape[:-1]
    uv = uv.reshape(-1, 2)
    ray_camera = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(calibration.K).T
    xy = ray_camera[:, :2] / ray_camera[:, 2, None]
    if image_domain == "raw":
        xy = _undistort_normalized(xy, calibration.distortion)
    ray_camera = np.column_stack((xy, np.ones(len(xy))))
    rays = ray_camera @ calibration.T_lidar_camera[:3, :3].T
    origin = calibration.T_lidar_camera[:3, 3]
    coefficients = _plane_vector(plane)
    denominator = rays @ coefficients[:3]
    valid = np.isfinite(rays).all(axis=1) & (np.abs(denominator) > 1e-10)
    scale = np.full(len(uv), np.nan)
    scale[valid] = -(origin @ coefficients[:3] + coefficients[3]) / denominator[valid]
    valid &= scale > 0
    xyz = origin + rays * scale[:, None]
    if max_range is not None:
        valid &= np.linalg.norm(xyz - origin, axis=1) <= max_range
    xyz[~valid] = np.nan
    return xyz.reshape(shape + (3,))


@dataclass
class GroundPlane:
    """Local road plane with conditional least-squares coefficient uncertainty.

    plane: [nx,ny,nz,d], unit upward normal, n.x+d=0.
    coefficients: [a,b,c] with z=a*x+b*y+c.
    covariance: first-order transform of coefficient_covariance, shape 4x4.
    The covariance describes the fitted plane given its selected ground points;
    it does not include camera/extrinsic errors or unobserved road curvature.
    """
    plane: Array
    covariance: Array
    coefficients: Array
    coefficient_covariance: Array
    ground_points: Array
    quality: Dict[str, Any]

    def height(self, xy: Array) -> Array:
        xy = np.asarray(xy, dtype=float)
        return xy[..., 0]*self.coefficients[0] + xy[..., 1]*self.coefficients[1] + self.coefficients[2]

    def height_std(self, xy: Array) -> Array:
        xy = np.asarray(xy, dtype=float)
        design = np.concatenate((xy, np.ones(xy.shape[:-1] + (1,))), axis=-1)
        var = np.einsum("...i,ij,...j->...", design, self.coefficient_covariance, design)
        return np.sqrt(np.maximum(var, 0))


def _huber_refit(design: Array, z: Array, initial: Array) -> Tuple[Array, Array, float]:
    beta = initial.copy()
    weights = np.ones(len(z))
    scale = 0.01
    for _ in range(30):
        residual = z - design @ beta
        scale = max(1.4826 * np.median(np.abs(residual - np.median(residual))), 1e-4)
        weights = np.minimum(1.0, 1.345*scale / np.maximum(np.abs(residual), 1e-12))
        root = np.sqrt(weights)
        updated = np.linalg.lstsq(design * root[:, None], z * root, rcond=None)[0]
        if np.linalg.norm(updated - beta) < 1e-10:
            beta = updated
            break
        beta = updated
    # Conditional WLS covariance. It is kept separate from point residual RMS.
    residual = z - design @ beta
    variance = float(np.sum(weights * residual**2) / max(len(z) - 3, 1))
    covariance = variance * np.linalg.pinv(design.T @ (weights[:, None]*design))
    return beta, covariance, scale


def fit_ground_plane(points: Array, *, x_limits: Tuple[float, float] = (3.5, 18.0),
                     y_limits: Tuple[float, float] = (-3.5, 3.5),
                     z_limits: Tuple[float, float] = (-3.0, -1.0),
                     distance_threshold: float = 0.075, max_tilt_deg: float = 15.0,
                     iterations: int = 400, min_inliers: int = 50,
                     seed: int = 431) -> GroundPlane:
    """RANSAC road consensus followed by Huber iteratively reweighted fitting.

    The configurable near-ground ROI prevents the own vehicle and roof returns
    from dominating. Candidate planes are scored by orthogonal inlier count,
    then residual size. No image brightness or lane position enters this fit.
    """
    xyz = np.asarray(points, dtype=float)[:, :3]
    if distance_threshold <= 0 or iterations < 1 or min_inliers < 4:
        raise ValueError("Invalid ground-fitting threshold/iterations/min_inliers")
    mask = np.isfinite(xyz).all(axis=1)
    for axis, limits in enumerate((x_limits, y_limits, z_limits)):
        if limits[0] >= limits[1]:
            raise ValueError("Each ground ROI minimum must be below its maximum")
        mask &= (xyz[:, axis] >= limits[0]) & (xyz[:, axis] <= limits[1])
    candidates = xyz[mask]
    if len(candidates) < min_inliers:
        raise ValueError(f"Only {len(candidates)} points in the ground ROI; need {min_inliers}")
    design = np.column_stack((candidates[:, :2], np.ones(len(candidates))))
    z = candidates[:, 2]
    rng = np.random.default_rng(seed)
    best = None
    best_score = (-1, -np.inf)
    slope_limit = np.tan(np.deg2rad(max_tilt_deg))
    for _ in range(iterations):
        indices = rng.choice(len(candidates), size=3, replace=False)
        local = design[indices]
        if abs(np.linalg.det(local)) < 0.05:
            continue
        beta = np.linalg.solve(local, z[indices])
        if np.linalg.norm(beta[:2]) > slope_limit:
            continue
        distance = np.abs(design @ beta - z) / np.sqrt(1 + beta[0]**2 + beta[1]**2)
        selected = distance <= distance_threshold
        count = int(selected.sum())
        score = (count, -float(np.median(distance[selected])) if count else -np.inf)
        if score > best_score:
            best_score, best = score, (beta, selected)
    if best is None or best_score[0] < min_inliers:
        raise ValueError("RANSAC did not find enough near-horizontal road points")
    beta, selected = best
    for _ in range(3):
        beta, covariance_beta, scale = _huber_refit(design[selected], z[selected], beta)
        if np.linalg.norm(beta[:2]) > slope_limit:
            raise ValueError("Refitted road plane exceeds max_tilt_deg")
        distance = np.abs(design @ beta - z) / np.sqrt(1 + beta[0]**2 + beta[1]**2)
        updated = distance <= distance_threshold
        if int(updated.sum()) < min_inliers:
            raise ValueError("Too few ground points after the robust refit")
        if np.array_equal(updated, selected):
            break
        selected = updated
    beta, covariance_beta, scale = _huber_refit(design[selected], z[selected], beta)
    a, b, c = beta
    norm = np.sqrt(1 + a*a + b*b)
    unnormalised = np.array([-a, -b, 1.0, -c])
    plane = unnormalised / norm
    jacobian = np.array([[-1., 0., 0.], [0., -1., 0.], [0., 0., 0.], [0., 0., -1.]]) / norm
    jacobian -= np.outer(unnormalised, np.array([a, b, 0.])) / norm**3
    covariance = jacobian @ covariance_beta @ jacobian.T
    ground = candidates[selected]
    signed_residual = ground @ plane[:3] + plane[3]
    quality = {
        "candidate_count": int(len(candidates)), "inlier_count": int(len(ground)),
        "inlier_fraction": float(len(ground)/len(candidates)),
        "orthogonal_rmse_m": float(np.sqrt(np.mean(signed_residual**2))),
        "orthogonal_median_abs_m": float(np.median(np.abs(signed_residual))),
        "vertical_robust_scale_m": float(scale),
        "tilt_deg": float(np.rad2deg(np.arctan(np.linalg.norm(beta[:2])))),
        "x_span_m": float(np.ptp(ground[:, 0])), "y_span_m": float(np.ptp(ground[:, 1])),
        "height_at_6_5m_m": float(a*6.5+c),
        "distance_threshold_m": float(distance_threshold), "ransac_iterations": int(iterations),
        "seed": int(seed), "roi_m": [list(x_limits), list(y_limits), list(z_limits)],
        "covariance_definition": "conditional Huber-weighted least-squares coefficient covariance",
    }
    return GroundPlane(plane, covariance, beta, covariance_beta, ground, quality)


def novatel_rotation(roll_pitch_azimuth_deg: Array) -> Array:
    """CADC/NovAtel orientation from (..., roll, pitch, azimuth) in degrees."""
    angles = np.asarray(roll_pitch_azimuth_deg, dtype=float)
    if angles.shape[-1] != 3:
        raise ValueError("NovAtel orientation requires roll, pitch, azimuth")
    roll, pitch, yaw = np.deg2rad(angles[..., 0]), np.deg2rad(angles[..., 1]), -np.deg2rad(angles[..., 2])
    cp, sp = np.cos(roll), np.sin(roll)
    ct, st = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rotation = np.empty(angles.shape[:-1] + (3, 3), dtype=float)
    rotation[..., 0, 0] = cy*cp - sy*st*sp
    rotation[..., 0, 1] = -sy*ct
    rotation[..., 0, 2] = cy*sp + sy*st*cp
    rotation[..., 1, 0] = sy*cp + cy*st*sp
    rotation[..., 1, 1] = cy*ct
    rotation[..., 1, 2] = sy*sp - cy*st*cp
    rotation[..., 2, 0] = -ct*sp
    rotation[..., 2, 1] = st
    rotation[..., 2, 2] = ct*cp
    return rotation


def novatel_to_poses(novatel: Array) -> Tuple[Array, Dict[str, Array]]:
    """Official CADC INSPVAX rotation and first-message UTM origin.

    The official devkit uses UTM East/North and altitude+undulation. Its axes
    are called local ENU; the horizontal coordinates are UTM grid coordinates.
    NovAtel angles here are degrees: roll about body y, pitch about body x,
    and clockwise azimuth from North. Applying a generic XYZ Euler conversion
    would not reproduce the official pose convention.
    """
    rows = np.asarray(novatel, dtype=float)
    if rows.ndim != 2 or rows.shape[1] < 13 or not np.isfinite(rows[:, :13]).all():
        raise ValueError("NovAtel data must contain finite CADC labeled fields 0..12")
    zones = np.floor((rows[:, 1]+180)/6).astype(int) + 1
    hemispheres = rows[:, 0] >= 0
    if not np.all(zones == zones[0]) or not np.all(hemispheres == hemispheres[0]):
        raise ValueError("A sequence must remain within one UTM zone and hemisphere")
    epsg = (32600 if hemispheres[0] else 32700) + int(zones[0])
    projection = Transformer.from_crs(4326, epsg, always_xy=True)
    east, north = projection.transform(rows[:, 1], rows[:, 0])
    positions = np.column_stack((east, north, rows[:, 2] + rows[:, 3]))
    origin = positions[0].copy()
    positions -= origin
    poses = np.tile(np.eye(4), (len(rows), 1, 1))
    poses[:, :3, :3] = novatel_rotation(rows[:, 7:10])
    poses[:, :3, 3] = positions
    std = {
        "position_enu_std_m": rows[:, [5, 4, 6]].copy(),
        "roll_pitch_azimuth_std_deg": rows[:, 10:13].copy(),
        "utm_epsg": np.array(epsg), "utm_origin_m": origin,
    }
    return poses, std


def _timestamps(path: Path) -> Array:
    return np.asarray([line.strip().replace(" ", "T")
                       for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()],
                      dtype="datetime64[ns]")


class Geometry:
    """Self-contained front-camera geometry for one CADC labeled sequence.

    data_root layout:
      data_root/2019_02_27/calib/{00.yaml,extrinsics.yaml}
      data_root/2019_02_27/0027/labeled/{image_00,lidar_points,novatel}/data/*
    Each sensor directory also contains its timestamps.txt.
    """

    def __init__(self, data_root: Union[str, Path], date: str = "2019_02_27",
                 sequence: str = "0027", camera: int = 0):
        self.data_root = Path(data_root).resolve()
        self.date, self.sequence, self.camera = date, sequence, camera
        self.sequence_dir = self.data_root / date / sequence / "labeled"
        self.calibration = load_calibration(self.data_root / date / "calib", camera)
        self.image_domain = "undistorted"
        self.image_dir = self.sequence_dir / f"image_{camera:02d}"
        self.lidar_dir = self.sequence_dir / "lidar_points"
        self.novatel_dir = self.sequence_dir / "novatel"
        self._image_files = {int(p.stem): p for p in (self.image_dir / "data").glob("*.png")}
        self._lidar_files = {int(p.stem): p for p in (self.lidar_dir / "data").glob("*.bin")}
        self._novatel_files = {int(p.stem): p for p in (self.novatel_dir / "data").glob("*.txt")}
        if not self._image_files or not (self._image_files.keys() == self._lidar_files.keys() == self._novatel_files.keys()):
            raise ValueError("The image, LiDAR, and NovAtel frame IDs must be nonempty and identical")
        self.frame_ids = np.array(sorted(self._image_files), dtype=int)
        self._index = {int(frame): i for i, frame in enumerate(self.frame_ids)}
        self.timestamps = {
            "camera": _timestamps(self.image_dir / "timestamps.txt"),
            "lidar": _timestamps(self.lidar_dir / "timestamps.txt"),
            "novatel": _timestamps(self.novatel_dir / "timestamps.txt"),
        }
        if any(len(value) != len(self.frame_ids) for value in self.timestamps.values()):
            raise ValueError("A sensor timestamps file has a different count from its data files")
        if any(np.any(np.diff(value.astype(np.int64)) <= 0) for value in self.timestamps.values()):
            raise ValueError("Sensor timestamps must increase strictly")
        self.timestamps_s = (self.timestamps["camera"] - self.timestamps["camera"][0]).astype("timedelta64[ns]").astype(float)*1e-9
        self.novatel = np.vstack([np.loadtxt(self._novatel_files[int(frame)]) for frame in self.frame_ids])
        self.poses_world_imu, self.pose_std = novatel_to_poses(self.novatel)
        self.poses_world_lidar = self.poses_world_imu @ np.linalg.inv(self.calibration.T_lidar_imu)

    def __len__(self) -> int:
        return len(self.frame_ids)

    def frame_index(self, frame: int) -> int:
        if int(frame) not in self._index:
            raise ValueError(f"Unknown frame {frame}; available {self.frame_ids[0]}..{self.frame_ids[-1]}")
        return self._index[int(frame)]

    def image_path(self, frame: int) -> Path:
        self.frame_index(frame)
        return self._image_files[int(frame)]

    def load_points(self, frame: int) -> Array:
        self.frame_index(frame)
        values = np.fromfile(self._lidar_files[int(frame)], dtype=np.float32)
        if len(values) % 4:
            raise ValueError(f"Invalid LiDAR binary size for frame {frame}")
        return values.reshape(-1, 4)

    def fit_ground(self, frame: int, **options: Any) -> GroundPlane:
        options.setdefault("seed", 431 + int(frame))
        return fit_ground_plane(self.load_points(frame), **options)

    def pixel_to_ground(self, uv: Array, plane: Union[Array, GroundPlane], **options: Any) -> Array:
        options.setdefault("image_domain", self.image_domain)
        return pixel_to_ground(uv, plane, self.calibration, **options)

    def ground_to_pixel(self, points: Array, **options: Any) -> Array:
        options.setdefault("image_domain", self.image_domain)
        return ground_to_pixel(points, self.calibration, **options)

    def relative_transform(self, previous: int, current: int) -> Array:
        """T_current_previous for static world geometry, including roll/pitch."""
        a, b = self.frame_index(previous), self.frame_index(current)
        return np.linalg.inv(self.poses_world_lidar[b]) @ self.poses_world_lidar[a]

    def transform_between_frames(self, points: Array, previous: int, current: int) -> Array:
        return transform_points(points, self.relative_transform(previous, current))

    def sample_relative_transforms(self, source_frames, current: int,
                                   rng: np.random.Generator) -> Dict[int, Array]:
        """Sample T_current_source using the supplied NovAtel standard deviations.

        Each distinct source frame and the current frame is sampled once. The
        same perturbed current pose is shared by every returned transform. A
        source equal to current returns exactly the identity. Translations stay
        in the common first-message UTM world frame; no origin is re-estimated.

        Position (ENU) and orientation (roll/pitch/azimuth) components are drawn
        independently as Gaussian errors. CADC's labeled records supply only
        marginal standard deviations, so cross-component and cross-time error
        correlations are unavailable and are assumed zero in this calculation.
        The IMU-to-LiDAR lever arm is applied after perturbing the IMU pose.
        """
        current = int(current)
        sources = sorted(set(int(frame) for frame in source_frames))
        unique_frames = sorted(set(sources) | {current})
        T_imu_lidar = np.linalg.inv(self.calibration.T_lidar_imu)
        sampled = {}
        for frame in unique_frames:
            i = self.frame_index(frame)
            position_std = self.pose_std["position_enu_std_m"][i]
            attitude_std = self.pose_std["roll_pitch_azimuth_std_deg"][i]
            if (not np.isfinite(position_std).all() or not np.isfinite(attitude_std).all()
                    or np.any(position_std < 0) or np.any(attitude_std < 0)):
                raise ValueError("Pose standard deviations must be finite and nonnegative")
            T_world_imu = self.poses_world_imu[i].copy()
            T_world_imu[:3, 3] += rng.normal(0.0, position_std)
            angles = self.novatel[i, 7:10] + rng.normal(0.0, attitude_std)
            T_world_imu[:3, :3] = novatel_rotation(angles)
            sampled[frame] = T_world_imu @ T_imu_lidar
        T_current_world = np.linalg.inv(sampled[current])
        return {frame: (np.eye(4) if frame == current else T_current_world @ sampled[frame])
                for frame in sources}

    def load_frame(self, frame: int) -> Dict[str, Any]:
        i = self.frame_index(frame)
        return {
            "frame": int(frame), "image_path": self.image_path(frame),
            "points": self.load_points(frame), "timestamp_s": float(self.timestamps_s[i]),
            "pose_world_lidar": self.poses_world_lidar[i].copy(),
            "position_enu_std_m": self.pose_std["position_enu_std_m"][i].copy(),
            "roll_pitch_azimuth_std_deg": self.pose_std["roll_pitch_azimuth_std_deg"][i].copy(),
            "sensor_timestamps": {key: value[i] for key, value in self.timestamps.items()},
        }


CADCSequence = Geometry
