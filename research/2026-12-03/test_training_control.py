import importlib.util
from pathlib import Path
import tempfile
import unittest

path=Path(__file__).parent/'iteration_1_candidate/scripts/training_control.py'
spec=importlib.util.spec_from_file_location('training_control_test',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class TrainingControlTests(unittest.TestCase):
    def test_wall_cap_raises_outside_native_step_and_preserves_update_count(self):
        with tempfile.TemporaryDirectory() as temp:
            now=[0.]
            control=module.TrainingControl(Path(temp)/'logs/rsl_rl/experiment/run',1/3600,64,clock=lambda:now[0])
            control.start();step=control.wrap(lambda action:action+1)
            for i in range(65):self.assertEqual(step(i),i+1)
            self.assertEqual(control.completed_updates,1)
            now[0]=1.01
            with self.assertRaises(KeyboardInterrupt):step(0)
            self.assertEqual(control.calls,65)
            control.close();self.assertFalse(control.active_file.exists())

    def test_stop_file_and_partial_rollout_do_not_invent_an_update(self):
        with tempfile.TemporaryDirectory() as temp:
            control=module.TrainingControl(Path(temp)/'logs/rsl_rl/experiment/run',3,64)
            control.start();control.completed_before=3
            step=control.wrap(lambda action:action)
            for _ in range(20):step(0)
            self.assertEqual(control.completed_updates,3)
            control.stop_file.write_text('stop')
            with self.assertRaises(KeyboardInterrupt):step(0)
            control.close()


if __name__=='__main__':unittest.main()
