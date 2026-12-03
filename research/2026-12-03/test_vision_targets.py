"""Camera-only target extraction: distractors, missing depth and subpixel rays."""
import importlib.util
from pathlib import Path
import unittest
import torch

PATH=Path(__file__).parent/'iteration_1_candidate/source/iteration_1/iteration_1/tasks/manager_based/iteration_1/vision_targets.py'
spec=importlib.util.spec_from_file_location('vision_targets_test',PATH)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class VisionTests(unittest.TestCase):
    def example(self):
        rgb=torch.zeros((1,20,30,3))+.5
        # Gray-blue illumination passes the old RGB difference test, not HSV.
        rgb[:,:8,:]=torch.tensor([.45,.48,.55])
        rgb[:,10:12,15:18]=torch.tensor([0.,0.,1.])
        rgb[:,18,28]=torch.tensor([0.,0.,1.])
        v,u=torch.meshgrid(torch.arange(20),torch.arange(30),indexing='ij')
        kr=torch.tensor([[[20.,0.,15.],[0.,20.,10.],[0.,0.,1.]]])
        xyz=torch.stack(((u-15)*.1,(v-10)*.1,torch.ones_like(u)*2.),-1)[None]
        return rgb,xyz,u[None].float(),v[None].float(),torch.ones((1,20,30),dtype=torch.bool),kr,torch.eye(3),torch.zeros(3)

    def test_largest_saturated_component_and_subpixel_centroid(self):
        result=module.hsv_targets(*self.example())
        torch.testing.assert_close(result[0,:3]*4,torch.tensor([.1,.05,2.]))
        self.assertEqual(float(result[0,3]),.75)
        self.assertEqual(float(result[0,7]),0.)

    def test_missing_depth_is_not_an_observation(self):
        args=list(self.example());args[4][:]=False
        torch.testing.assert_close(module.hsv_targets(*args),torch.zeros((1,8)))

    def test_pale_green_marker_has_its_own_threshold(self):
        args=list(self.example())
        args[0][:,14:17,10:13]=torch.tensor([.60,.80,.65])
        result=module.hsv_targets(*args)
        self.assertGreater(float(result[0,7]),.9)


if __name__=='__main__':unittest.main()
