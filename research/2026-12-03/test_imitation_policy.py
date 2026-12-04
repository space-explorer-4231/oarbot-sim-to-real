import importlib.util
from pathlib import Path
import unittest
import torch
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).parent/'iteration_1_candidate/scripts'))
from fit_imitation import demonstration_split

path=Path(__file__).parent/'iteration_1_candidate/scripts/imitation_policy.py'
spec=importlib.util.spec_from_file_location('imitation_test',path)
student=importlib.util.module_from_spec(spec);spec.loader.exec_module(student)


class ImitationTests(unittest.TestCase):
    def test_successful_subset_without_modulo_zero_still_has_separate_validation(self):
        ids=np.repeat([1,2,3,4,6,7],10)
        mask,held_out=demonstration_split(ids,42)
        self.assertEqual(len(np.unique(ids[mask])),2)
        self.assertEqual(len(np.unique(ids[~mask])),4)
        self.assertTrue(set(ids[mask]).isdisjoint(set(ids[~mask])))
        np.testing.assert_array_equal(mask,demonstration_split(ids,42)[0])

    def test_rsl_export_and_reimport_preserve_actor_function(self):
        torch.manual_seed(42)
        model=student.StudentPolicy(20)
        model.mean.copy_(torch.randn(1,20));model.std.copy_(torch.rand(1,20)+.05)
        template={'mlp.'+k:v.clone() for k,v in model.mlp.state_dict().items()}
        template.update({'obs_normalizer._mean':torch.zeros(1,20),'obs_normalizer._var':torch.ones(1,20),
            'obs_normalizer._std':torch.ones(1,20),'obs_normalizer.count':torch.tensor(0),
            'distribution.std_param':torch.full((12,),.35)})
        exported=model.rsl_actor(template,123)
        restored=student.StudentPolicy(20);restored.load_rsl_actor(exported)
        x=torch.randn(32,20)
        torch.testing.assert_close(restored(x),model(x))
        self.assertEqual(int(exported['obs_normalizer.count']),123)

    def test_group_weighting_keeps_base_and_arm_equally_important(self):
        target=torch.zeros(2,12);base=target.clone();base[:,:3]=1
        arm=target.clone();arm[:,3:9]=1
        self.assertAlmostEqual(float(student.imitation_loss(base,target)),1/3,places=6)
        torch.testing.assert_close(student.imitation_loss(base,target),student.imitation_loss(arm,target))


if __name__=='__main__':unittest.main()
