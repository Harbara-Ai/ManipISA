"""Measured execution criteria, independent of the robot backend."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExecutionLimits:
    tracking_stops: bool = True
    settling: bool = True
    max_motion_steps: int = 75
    max_settling_steps: int = 12
    tracking_soft_rad: float = 0.2
    tracking_hard_rad: float = 0.5
    tracking_patience: int = 3
    settle_distance_m: float = 0.003
    settle_angle_deg: float = 3.0
    arrival_distance_m: float = 0.005
    arrival_angle_deg: float = 5.0


@dataclass
class TrackingMonitor:
    limits: ExecutionLimits
    consecutive_lags: int = 0

    def observe(self, actual, commanded):
        error = float(np.linalg.norm(np.asarray(actual) - np.asarray(commanded), ord=np.inf))
        if error <= self.limits.tracking_soft_rad:
            self.consecutive_lags = 0
        else:
            self.consecutive_lags += 1
        return error > self.limits.tracking_hard_rad or self.consecutive_lags >= self.limits.tracking_patience


@dataclass(frozen=True)
class PoseMeasurement:
    xyz: np.ndarray
    rotation: np.ndarray
    distance: float
    angle: float
    residual: np.ndarray

    @classmethod
    def compare(cls, xyz, rotation, target):
        xyz, rotation = np.asarray(xyz), np.asarray(rotation)
        residual = target[:3, 3] - xyz
        # Frobenius inner product gives trace(R_actual.T @ R_target).
        cosine = (np.sum(rotation * target[:3, :3]) - 1.0) * 0.5
        angle = float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))
        return cls(xyz, rotation, float(np.linalg.norm(residual)), angle, residual)

    def within(self, distance, angle):
        return self.distance <= distance and self.angle <= angle
