"""Read-only link3/link5 checks using the official X5 collision configuration.

No planner hooks or configuration overrides are installed by this module.
This pair check is not a full collision avoidance planner.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


PROFILE_PATH = Path(__file__).with_name('x5_collision_profile.json')


def profile():
    return json.loads(PROFILE_PATH.read_text(encoding='utf-8'))


class X5CollisionModel:
    """Same configured sphere pair used by the solver and interpolation guard."""

    def __init__(self, kinematics):
        self.profile = profile()
        geometry = {link: kinematics['collision_spheres'][link] for link in self.profile['pair']}
        digest = hashlib.sha256(json.dumps(geometry, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        urdf = Path(kinematics['urdf_path'])
        if digest != self.profile['geometry_sha256'] or hashlib.sha256(urdf.read_bytes()).hexdigest() != self.profile['urdf_sha256']:
            raise ValueError('X5 collision model does not match robot geometry')
        usd = urdf.with_name('ARX.usd')
        if hashlib.sha256(usd.read_bytes()).hexdigest() != self.profile['physical_usd_sha256']:
            raise ValueError('X5 collision model does not match physical USD')
        if float(kinematics.get('collision_sphere_buffer', 0)) != 0:
            raise ValueError('X5 collision check requires the official sphere buffer')
        ignored = kinematics.get('self_collision_ignore', {})
        if 'link5' in ignored.get('link3', []) or 'link3' in ignored.get('link5', []):
            raise ValueError('Official X5 pair must not be ignored')
        if not all(link in kinematics['collision_link_names'] for link in self.profile['pair']):
            raise ValueError('Missing official X5 collision links')
        for link in self.profile['pair']:
            if kinematics['self_collision_buffer'][link] != self.profile['self_collision_buffer_m'][link]:
                raise ValueError('X5 collision check requires official self-collision buffers')
        self.centers3 = np.asarray([s['center'] for s in geometry['link3']], dtype=float)
        self.centers5 = np.asarray([s['center'] for s in geometry['link5']], dtype=float)
        self.radii = (np.asarray([s['radius'] for s in geometry['link3']])[:, None]
                      + np.asarray([s['radius'] for s in geometry['link5']])[None, :])
        self.pair_buffer = sum(float(kinematics['self_collision_buffer'][link])
                               for link in self.profile['pair'])
        tree = ET.fromstring(urdf.read_bytes())
        self.origins = []
        for name, parent, child, axis in (('joint4', 'link3', 'link4', [0, 1, 0]),
                                         ('joint5', 'link4', 'link5', [0, 0, 1])):
            joint = tree.find(f"joint[@name='{name}']")
            if (joint is None or joint.find('parent').get('link') != parent
                    or joint.find('child').get('link') != child
                    or not np.array_equal(np.fromstring(joint.find('axis').get('xyz'), sep=' '), axis)):
                raise ValueError('Unexpected official X5 kinematic chain')
            origin = joint.find('origin')
            self.origins.append((np.fromstring(origin.get('xyz'), sep=' '),
                                 Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()))

    def gaps(self, joints):
        q = np.asarray(joints, dtype=float).reshape(-1, 6)
        if not np.isfinite(q).all():
            raise ValueError('Nonfinite collision state')
        rv4 = np.zeros((len(q), 3)); rv4[:, 1] = q[:, 3]
        rv5 = np.zeros((len(q), 3)); rv5[:, 2] = q[:, 4]
        xyz4, origin4 = self.origins[0]; xyz5, origin5 = self.origins[1]
        r4 = origin4 @ Rotation.from_rotvec(rv4).as_matrix()
        r5 = origin5 @ Rotation.from_rotvec(rv5).as_matrix()
        c5 = np.einsum('nij,kj->nki', r5, self.centers5) + xyz5
        c5 = np.einsum('nij,nkj->nki', r4, c5) + xyz4
        d = np.linalg.norm(self.centers3[None, :, None, :] - c5[:, None, :, :], axis=-1)
        return np.min(d - self.radii - self.pair_buffer, axis=(1, 2))

    def check_segment(self, current, target):
        """Certify the entire official linear joint interpolation, not just ends.

        The nearest sample is at most half a subdivision away. A bound on
        sphere-centre motion gives a conservative lower bound between samples.
        No alternate target or recovery trajectory is generated here.
        """
        current, target = np.asarray(current), np.asarray(target)
        delta = target - current
        lever5 = np.max(np.linalg.norm(self.centers5, axis=1))
        lever4 = np.linalg.norm(self.origins[1][0]) + lever5
        speed_bound = lever4 * abs(delta[3]) + lever5 * abs(delta[4])
        # The sample budget limits precision, not valid joint travel. Retain
        # a conservative certificate by subtracting the bound for the actual
        # spacing, including when a long endpoint motion reaches this cap.
        subdivisions = min(4096, max(1, int(np.ceil(speed_bound / .00005))))
        q = current + np.linspace(0., 1., subdivisions + 1)[:, None] * delta
        gaps = self.gaps(q)
        lower_bound = float(gaps.min() - speed_bound / (2 * subdivisions))
        return dict(collision_pair=['link3', 'link5'], min_collision_clearance_m=lower_bound,
                    collision_samples=subdivisions + 1, safe=lower_bound >= 0.)


