"""Regression checks for failure cases in the proposed experimental adapters."""
import importlib.util
from pathlib import Path
import unittest
import torch

PATH=Path(__file__).parent/'iteration_1_candidate/source/iteration_1/iteration_1/tasks/manager_based/iteration_1/research_core.py'
spec=importlib.util.spec_from_file_location('research_core',PATH)
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)


class ReferenceTests(unittest.TestCase):
    def test_centered_action_holds_ready_reaches_full_range_and_inverts(self):
        torch.manual_seed(12)
        lo=torch.tensor([-6.,-2.3,-2.8,-6.,-6.,-6.],dtype=torch.float64)
        hi=-lo
        nominal=torch.tensor([.14,-.59,1.7,.25,-.97,1.97],dtype=torch.float64).expand(1000,-1)
        torch.testing.assert_close(core.centered_joint_target(torch.zeros_like(nominal),nominal,lo,hi),nominal)
        torch.testing.assert_close(core.centered_joint_target(torch.ones_like(nominal),nominal,lo,hi),hi.expand_as(nominal))
        torch.testing.assert_close(core.centered_joint_target(-torch.ones_like(nominal),nominal,lo,hi),lo.expand_as(nominal))
        a=torch.rand_like(nominal)*2-1
        q=core.centered_joint_target(a,nominal,lo,hi)
        recovered=core.centered_joint_action(q,nominal,lo,hi)
        torch.testing.assert_close(recovered,a,atol=1e-9,rtol=1e-9)

    def test_large_reversals_and_joint_stops(self):
        torch.manual_seed(42)
        q=torch.zeros((64,6),dtype=torch.float64)
        ref=core.JointReference(q,[-.3]*6,[.3]*6,[.4]*6,1.6,1/60)
        before_q=q.clone();before_v=q.clone()
        peak_a=0.
        for step in range(1500):
            # Sustained commands reach a hard stop; reversals exercise braking.
            a=torch.full_like(q,.4 if (step//180)%2 else -.4)
            a[32:]=torch.randn((32,6),dtype=q.dtype)*2
            after=ref.velocity(a)
            v=(after-before_q)*60
            acc=(v-before_v)*60
            self.assertLessEqual(float(after.max()),.3+1e-10)
            self.assertGreaterEqual(float(after.min()),-.3-1e-10)
            self.assertLessEqual(float(v.abs().max()),.4+1e-10)
            self.assertLessEqual(float(acc.abs().max()),1.6+1e-8)
            peak_a=max(peak_a,float(acc.abs().max()))
            before_q=after.clone();before_v=v.clone()
        self.assertGreater(peak_a,1.5)

    def test_position_step_reaches_goal(self):
        ref=core.JointReference(torch.zeros((1,1),dtype=torch.float64),[-1],[1],[.4],1.6,1/60)
        target=torch.tensor([[.8]],dtype=torch.float64)
        for _ in range(200):ref.position(target)
        self.assertAlmostEqual(float(ref.q.item()),.8,places=7)
        self.assertAlmostEqual(float(ref.v.item()),0,places=7)

    def test_one_environment_reset_does_not_move_other(self):
        ref=core.JointReference(torch.zeros((2,1)),[-1],[1],[.4],1.6,1/60)
        ref.velocity(torch.ones((2,1)))
        saved=ref.q[1].clone();saved_v=ref.v[1].clone()
        ref.reset(torch.tensor([0]),torch.tensor([[.2]]))
        torch.testing.assert_close(ref.q[1],saved)
        torch.testing.assert_close(ref.v[1],saved_v)
        self.assertEqual(float(ref.v[0]),0)


class CurriculumTests(unittest.TestCase):
    def test_zero_success_never_advances(self):
        gate=core.SuccessCurriculum()
        for i in range(10000):gate.observe(i%2,False,0)
        self.assertEqual(gate.stage,0)

    def test_partial_episodes_and_manual_resets_do_not_promote(self):
        gate=core.SuccessCurriculum(minimum=5)
        for i in range(100):
            gate.observe(i%2,True,0,warm_start=True)
            gate.observe(i%2,True,0,outcome='manual_reset')
        self.assertEqual(gate.stage,0)
        self.assertTrue(all(len(x)==0 for x in gate.history.values()))

    def test_each_mode_and_current_start_stage_required(self):
        gate=core.SuccessCurriculum(minimum=5)
        for i in range(5):gate.observe(0,True,0,outcome='success')
        self.assertEqual(gate.stage,0)
        for i in range(5):gate.observe(1,True,0,outcome='success')
        self.assertEqual(gate.stage,1)
        for i in range(100):gate.observe(i%2,True,0,outcome='success')
        self.assertEqual(gate.stage,1)
        restored=core.SuccessCurriculum(minimum=5)
        restored.load_state_dict(gate.state_dict())
        self.assertEqual(restored.state_dict(),gate.state_dict())
        with self.assertRaises(ValueError):
            core.SuccessCurriculum(minimum=6).load_state_dict(gate.state_dict())


class ObservationAndRewardTests(unittest.TestCase):
    def test_static_cube_zero_progress(self):
        d=torch.tensor([.12,.5,0.])
        torch.testing.assert_close(core.distance_progress(d,d,torch.ones(3,dtype=torch.bool)),torch.zeros(3))
        torch.testing.assert_close(core.distance_progress(d,d-.01,torch.ones(3,dtype=torch.bool)),torch.full((3,),.01))
        torch.testing.assert_close(core.distance_progress(d,d-.01,torch.zeros(3,dtype=torch.bool)),torch.zeros(3))

    def test_four_calls_do_not_fabricate_four_camera_frames(self):
        h=core.FreshFrameHistory(2,4,1)
        for i in range(8):
            frame=torch.tensor([i//4,i//4])
            # A repeated frame must ignore re-sampled features/noise.
            h.update(torch.full((2,1),float(i)),frame)
        torch.testing.assert_close(h.buffer[0,:,0],torch.tensor([0.,0.,0.,4.]))
        h.reset(torch.tensor([0]))
        h.update(torch.tensor([[9.],[99.]]),torch.tensor([2,1]))
        torch.testing.assert_close(h.buffer[0,:,0],torch.full((4,),9.))
        torch.testing.assert_close(h.buffer[1,:,0],torch.tensor([0.,0.,0.,4.]))
        prior=h.buffer.clone()
        h.update(torch.full((2,1),-99.),torch.tensor([1,0]))
        torch.testing.assert_close(h.buffer,prior)


if __name__=='__main__':unittest.main(verbosity=2)
