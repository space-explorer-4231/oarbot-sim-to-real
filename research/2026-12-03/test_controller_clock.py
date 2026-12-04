"""Clock histories must remain causal and preserve every original sensor feature."""
import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'iteration_1_candidate/scripts'))
from imitation_policy import add_controller_clock


class ControllerClockTests(unittest.TestCase):
    def test_interleaved_episodes_have_independent_causal_histories(self):
        rng=np.random.default_rng(4)
        x=rng.normal(size=(8,16112)).astype(np.float32)
        ids=np.array([10,20,10,20,10,20,10,20])
        y=add_controller_clock(x,ids)
        self.assertEqual(y.shape,(8,16116))
        h=y[:,:308].reshape(8,4,77)
        np.testing.assert_array_equal(h[:,:,:76],x[:,:304].reshape(8,4,76))
        np.testing.assert_array_equal(y[:,308:],x[:,304:])
        np.testing.assert_allclose(h[6,:,76],np.arange(4)/1200,rtol=1e-6)
        np.testing.assert_array_equal(h[0,:,76],np.zeros(4))
        np.testing.assert_array_equal(h[0,:,76],h[1,:,76])

    def test_time_does_not_reveal_teacher_phase_or_cross_reset(self):
        x=np.zeros((1205,16112),np.float16)
        ids=np.zeros(1205,np.int64);ids[-1]=1
        y=add_controller_clock(x,ids)
        self.assertEqual(float(y[-2,307]),1.)
        self.assertEqual(float(y[-1,307]),0.)
        self.assertTrue(np.all(y[:,:308].reshape(-1,4,77)[:,:,76]>=0))
        with self.assertRaises(ValueError):add_controller_clock(x[:,:-1],ids)


if __name__=='__main__':unittest.main()
