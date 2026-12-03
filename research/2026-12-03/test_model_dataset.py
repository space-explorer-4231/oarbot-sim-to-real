import importlib.util
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

path=Path(__file__).parent/'iteration_1_candidate/scripts/model_dataset.py'
spec=importlib.util.spec_from_file_location('dataset_test',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class DatasetTests(unittest.TestCase):
    def test_extracts_latest_internal_and_each_camera_frame(self):
        x=torch.arange(16104).float()[None]
        y=module.current_features(x,74)
        self.assertEqual(tuple(y.shape),(1,4026))
        self.assertEqual(float(y[0,0]),222.)
        self.assertEqual(float(y[0,74]),6224.)
        self.assertEqual(float(y[0,-1]),16103.)

    def test_terminal_reset_target_is_flagged_and_episode_ids_advance(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder=module.TransitionRecorder(folder,2,74,chunk_steps=2)
            x=torch.zeros((2,16104));a=torch.full((2,12),2.);r=torch.zeros(2)
            recorder.append(x,a,r,x,torch.tensor([True,False]),torch.zeros((2,2)))
            recorder.append(x,a,r,x,torch.tensor([False,False]),torch.ones((2,2)))
            data=np.load(Path(folder)/'transitions_00000.npz')
            self.assertEqual(data['dynamics_valid'].tolist(),[[False,True],[True,True]])
            self.assertEqual(data['episode_id'].tolist(),[[0,1],[2,1]])
            self.assertEqual(float(data['action'].max()),1.)
            data.close()


if __name__=='__main__':unittest.main()
