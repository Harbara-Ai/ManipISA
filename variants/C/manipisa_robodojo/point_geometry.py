"""Ordered-point frames and calibrated pinhole geometry, in metres.

The camera uses +X right, +Y up and -Z forward. Pixel pairs are (row, col).
The public function signatures match the experimental interface.
"""
from dataclasses import dataclass

import numpy as np


def vec(value, name="point"):
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name}: expected three finite coordinates")
    return array


def pose_from_points(p0, p1, back):
    endpoints = np.stack((vec(p0), vec(p1)))
    origin = endpoints.mean(axis=0)
    forward = origin - vec(back)
    length = np.linalg.norm(forward)
    if length < 0.005:
        raise ValueError("back must be at least 5 mm from the midpoint")
    jaw = endpoints[1] - endpoints[0]
    width = np.linalg.norm(jaw)
    if width < 0.005 - 1e-9 or width > 0.085 + 1e-9:
        raise ValueError("ordered reference separation must be 5–85 mm")
    forward = forward / length
    # Cross products determine handedness without changing endpoint order.
    normal = np.cross(forward, jaw)
    area = np.linalg.norm(normal)
    if area < 0.001:
        raise ValueError("ordered references are nearly collinear")
    normal = normal / area
    frame = np.eye(4)
    frame[:3, :3] = np.stack((forward, np.cross(normal, forward), normal), axis=1)
    frame[:3, 3] = origin
    return frame


def points_from_pose(center, rotation):
    origin = vec(center)
    basis = np.asarray(rotation, dtype=float)
    if (basis.shape != (3, 3) or not np.isfinite(basis).all()
            or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-5)
            or np.linalg.det(basis) < 0.999):
        raise ValueError("rotation must be a proper orthonormal 3x3 matrix")
    local = np.array([[0, -0.02, 0], [0, 0.02, 0], [-0.05, 0, 0]])
    world = local @ basis.T + origin
    return dict(zip(("p0", "p1", "back"), world.tolist()))


@dataclass(frozen=True)
class _Camera:
    intrinsics: np.ndarray
    world_from_camera: np.ndarray

    @classmethod
    def read(cls, metadata):
        intrinsics = np.asarray(metadata["intrinsic_matrix"], dtype=float)
        transform = np.asarray(metadata["extrinsic_matrix"], dtype=float)
        if (intrinsics.shape != (3, 3) or transform.shape != (4, 4)
                or not np.isfinite(intrinsics).all() or not np.isfinite(transform).all()):
            raise ValueError("camera requires finite 3x3 intrinsics and 4x4 extrinsics")
        if min(intrinsics[0, 0], intrinsics[1, 1]) <= 0:
            raise ValueError("focal lengths must be positive")
        return cls(intrinsics, transform)

    def ray(self, row, col):
        if not np.isfinite([row, col]).all():
            raise ValueError("pixel coordinates must be finite")
        k = self.intrinsics
        local = np.array([(col - k[0, 2]) / k[0, 0], (k[1, 2] - row) / k[1, 1], -1])
        world = self.world_from_camera[:3, :3] @ local
        return self.world_from_camera[:3, 3].copy(), world / np.linalg.norm(world)

    def pixel(self, point):
        homogeneous = np.append(vec(point), 1.0)
        local = np.linalg.solve(self.world_from_camera, homogeneous)
        if local[2] >= -1e-9:
            raise ValueError("point is behind the camera or on its projection plane")
        k = self.intrinsics
        scaled = local[:2] / -local[2]
        return [float(k[1, 2] - k[1, 1] * scaled[1]),
                float(k[0, 2] + k[0, 0] * scaled[0])]


def camera_ray(meta, row, col):
    return _Camera.read(meta).ray(row, col)


def project(meta, point):
    return _Camera.read(meta).pixel(point)


def at_height(origin, direction, z):
    start, ray = vec(origin), vec(direction)
    if not np.isfinite(z) or abs(ray[2]) < 1e-9:
        raise ValueError("invalid height or ray parallel to the horizontal plane")
    scale = (float(z) - start[2]) / ray[2]
    if scale <= 0:
        raise ValueError("plane does not intersect the forward ray")
    return (start + ray * scale).tolist()
