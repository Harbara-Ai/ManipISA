import unittest
import numpy as np
from scipy.spatial.transform import Rotation
import point_geometry as geom
from point_control import PANDA_TO_POINTS,osc_command

class BindingTests(unittest.TestCase):
    def test_ordered_pose_roundtrip_and_panda_frame(self):
        r=Rotation.from_euler('xyz',[.7,-.4,1.3]).as_matrix();p=np.array([.4,-.1,1.])
        pts=geom.points_from_pose(p,r@PANDA_TO_POINTS)
        target=geom.pose_from_points(**pts)
        np.testing.assert_allclose(target[:3,:3]@PANDA_TO_POINTS.T,r,atol=1e-12)
        np.testing.assert_allclose(target[:3,3],p)
        self.assertGreater(np.dot(target[:3,0],r[:,2]),.999)
    def test_world_to_base_controller_conversion(self):
        base=Rotation.from_euler('z',np.pi/2).as_matrix();r=np.eye(3)
        d,a=osc_command(np.array([.01,0,0]),r,np.zeros(3),r,base)
        np.testing.assert_allclose(base@d*.05,[.01,0,0],atol=1e-12)
        np.testing.assert_allclose(a,0)
    def test_rotation_direction(self):
        r=Rotation.from_rotvec([0,0,.04]).as_matrix()
        d,a=osc_command(np.zeros(3),r,np.zeros(3),np.eye(3),np.eye(3))
        np.testing.assert_allclose(a*.5,[0,0,.04],atol=1e-12)
    def test_invalid_reference_refused(self):
        with self.assertRaises(ValueError):geom.pose_from_points([0,0,0],[0,0,0],[0,0,-.1])
        with self.assertRaises(ValueError):geom.pose_from_points([float('nan'),0,0],[0,.04,0],[0,0,-.1])
    def test_rgb_projection_roundtrip(self):
        t=np.eye(4);t[:3,3]=[0,0,2]
        meta={'intrinsic_matrix':[[200,0,128],[0,200,128],[0,0,1]],'extrinsic_matrix':t.tolist()}
        for rc in ([40,70],[128,128],[200,220]):
            o,d=geom.camera_ray(meta,*rc);xyz=geom.at_height(o,d,1)
            np.testing.assert_allclose(geom.project(meta,xyz),rc,atol=1e-9)

if __name__=='__main__':unittest.main()
