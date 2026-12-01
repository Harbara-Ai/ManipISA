from types import SimpleNamespace
import unittest
import numpy as np
from manipisa_control.vision import LocalSam3, select_top, calibration, rgb, visual_hull

class Processor:
    def __init__(self):self.images=0;self.resets=0;self.prompts=[]
    def set_image(self,image):self.images+=1;return {'original_height':image.height,'original_width':image.width}
    def reset_all_prompts(self,state):self.resets+=1
    def set_text_prompt(self,prompt,state):
        self.prompts.append(prompt)
        return {'masks':np.ones((2,1,4,5)), 'scores':np.array([.3,.9]),'boxes':np.array([[0,0,5,4],[0,0,5,4]])}

class VisionTests(unittest.TestCase):
    def test_highest_candidate_and_threshold(self):
        masks=np.zeros((2,4,5));masks[1,1:3,2:4]=1
        result=select_top(masks,[.2,.8]);self.assertTrue(result.found)
        self.assertEqual(result.box,[2.,1.,4.,3.]);self.assertEqual(result.mask.sum(),4)
        self.assertFalse(select_top(masks,[.2,.8],min_score=.9).found)
        self.assertFalse(select_top([],[]).found)
        self.assertFalse(select_top(np.zeros((1,4,5)),[.9]).found)
    def test_malformed_outputs_refused(self):
        for scores in ([.1,.2],[float('nan')]):
            with self.assertRaises(ValueError):select_top(np.ones((1,4,5)),scores)
    def test_official_api_text_cache_and_prompt_reset(self):
        processor=Processor();sam=LocalSam3(processor=processor)
        image=np.zeros((4,5,3),np.uint8)
        self.assertTrue(sam.segment(image,text_prompt=' red cup ').found)
        sam.segment(image,text_prompt='blue cup')
        self.assertEqual(processor.images,1);self.assertEqual(processor.resets,2)
        self.assertEqual(processor.prompts,['red cup','blue cup'])
        sam.segment(image+1,text_prompt='cup');self.assertEqual(processor.images,2)
    def test_official_point_coordinates_are_xy(self):
        calls=[]
        def predict(state,**kw):calls.append(kw);return np.ones((1,4,5)),np.array([.9]),None
        sam=LocalSam3(processor=Processor(),model=SimpleNamespace(predict_inst=predict))
        sam.segment(np.zeros((4,5,3)),point=[2,3])
        np.testing.assert_array_equal(calls[0]['point_coords'],[[3,2]])
    def test_prompt_and_pixel_validation(self):
        sam=LocalSam3(processor=Processor());image=np.zeros((4,5,3))
        for args in ({},{'text_prompt':'cup','point':[1,1]},{'point':[-1,0]},{'point':[4,0]},{'point':[float('nan'),0]}):
            with self.assertRaises(ValueError):sam.segment(image,**args)
        with self.assertRaises(ValueError):rgb(np.zeros((3,3)))
    def test_invalid_precision_is_rejected_without_loading_gpu(self):
        with self.assertRaises(ValueError):LocalSam3(precision='invalid',processor=Processor())
    def test_multiview_visual_hull_bounds_a_synthetic_object(self):
        # Two calibrated cameras looking toward an object around z=1.
        k=[[100,0,50],[0,100,50],[0,0,1]]
        top=np.eye(4);top[:3,3]=[0,0,2]
        from scipy.spatial.transform import Rotation
        side=np.eye(4);side[:3,:3]=Rotation.from_euler('y',90,degrees=True).as_matrix();side[:3,3]=[1,0,1]
        masks=[]
        for transform in (top,side):
            mask=np.zeros((100,100),bool);mask[44:57,44:57]=True
            masks.append(dict(mask=mask,calibration={'intrinsic_matrix':k,'extrinsic_matrix':transform.tolist()}))
        result=visual_hull(masks,bounds=[[-.15,.15],[-.15,.15],[.85,1.15]],voxel_m=.01)
        self.assertTrue(result['found'],result)
        np.testing.assert_allclose(result['xyz'],[0,0,1],atol=.015)
        self.assertTrue(np.all(np.asarray(result['size_m'])<.2))
        self.assertIn('not measured depth',result['measurement'])
    def test_visual_hull_refuses_underconstrained_or_unbounded_work(self):
        self.assertFalse(visual_hull([])['found'])
        with self.assertRaises(ValueError):visual_hull([{},{}],voxel_m=1e-5)
    def test_explicit_calibration_and_fallback_shape(self):
        meta={'intrinsic_matrix':np.eye(3),'extrinsic_matrix':np.eye(4)}
        self.assertEqual(calibration('unknown',meta,{},(4,5,3))['calibration_source'],'observation')
        self.assertEqual(calibration('cam_head',{}, {},(480,640,3))['calibration_source'],'supplied-X5-calibration')
        with self.assertRaises(ValueError):calibration('cam_head',{}, {},(4,5,3))
