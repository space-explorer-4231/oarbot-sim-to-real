import unittest
import numpy as np
import torch
from fit_world_model import windows,ObservationModel,evaluate_heads


class ModelTests(unittest.TestCase):
    def test_constant_reward_and_end_baselines_use_training_statistics(self):
        class ZeroModel(torch.nn.Module):
            def forward(self,state,action):return state,state[:,0]*0,state[:,0]*0
        data={'observation':torch.zeros(2,1,20),'action':torch.zeros(2,1,12),
              'reward':torch.tensor([[0.],[2.]]),'done':torch.tensor([[False],[True]])}
        result=evaluate_heads(ZeroModel(),data,torch.ones(2,1,dtype=torch.bool),2.,1.,.1)
        self.assertAlmostEqual(result['constant_training_mean_reward_rmse'],2.)
        self.assertAlmostEqual(result['constant_prevalence_brier'],.41,places=6)

    def test_windows_never_cross_reset_and_hold_out_entire_episodes(self):
        data={'episode_id':np.array([[0,1],[0,1],[2,1],[2,3]]),
              'done':np.array([[False,False],[True,False],[False,True],[False,False]])}
        self.assertEqual(windows(data,2,True).tolist(),[[0,0]])
        self.assertEqual(windows(data,2,False).tolist(),[[0,1],[1,1],[2,0]])

    def test_fixed_model_allows_gradients_through_imagined_reward(self):
        torch.manual_seed(42)
        model=ObservationModel(20,width=32)
        for p in model.parameters():p.requires_grad_(False)
        action=torch.zeros((4,12),requires_grad=True)
        state=torch.zeros((4,20))
        objective=0.
        for _ in range(8):
            state,reward,done=model(state,action)
            objective=objective+reward.mean()
        objective.backward()
        self.assertTrue(torch.isfinite(action.grad).all())
        self.assertGreater(float(action.grad.abs().sum()),0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__=='__main__':unittest.main()
