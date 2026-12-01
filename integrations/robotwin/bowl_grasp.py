"""Register a bowl pickup from public camera motion and gripper state."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def near_rim(tcp, regions):
    """Associate a manual close with a visible rim at the gripper's height."""
    nearby = []
    for region in regions:
        distance = np.linalg.norm(np.asarray(region['center_xy']) - tcp[:2])
        vertical = abs(region['rim_z'] - tcp[2])
        if distance <= .12 and vertical <= .045:
            nearby.append((abs(distance - region['radius']) + vertical, region))
    return min(nearby, key=lambda item: item[0])[1] if nearby else None


@dataclass(frozen=True)
class BowlPickup:
    tcp_at_close: tuple
    center_xy: tuple
    rim_z: float
    base_z: float

    def _displacement(self, tcp, point):
        old = Rotation.from_quat(self.tcp_at_close[3:], scalar_first=True)
        current = Rotation.from_quat(tcp[3:], scalar_first=True)
        return (current * old.inv()).apply(np.asarray(point) - self.tcp_at_close[:3])

    def match_lift(self, arm, regions):
        tcp = arm['tcp']
        if arm['jaw'] > .65 or tcp[2] - self.tcp_at_close[2] < .045:
            return None
        predicted = tcp[:3] + self._displacement(tcp, (*self.center_xy, self.rim_z))
        candidates = []
        for region in regions:
            xy_error = np.linalg.norm(np.asarray(region['center_xy']) - predicted[:2])
            z_error = abs(region['rim_z'] - predicted[2])
            if region['rim_z'] - self.rim_z >= .04 and xy_error <= .075 and z_error <= .027:
                candidates.append((xy_error + z_error, region))
        if not candidates:
            return None
        region = min(candidates, key=lambda item: item[0])[1]
        return {
            'source': 'public_rgbd_lift_and_gripper',
            'observed_rim_z': region['rim_z'],
            'observed_pixel': region['pixel'],
            'expected_rim_world': np.round(predicted, 4).tolist(),
            'estimated_bowl_base_world': np.round(tcp[:3] + self._displacement(tcp, (*self.center_xy, self.base_z)), 4).tolist(),
        }

    def placement_offset(self, tcp):
        return -self._displacement(tcp, (*self.center_xy, self.base_z))
