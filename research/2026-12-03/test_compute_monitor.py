import importlib.util
from pathlib import Path
import sys
import unittest

scripts=Path(__file__).parent/'iteration_1_candidate/scripts'
sys.path.insert(0,str(scripts))
spec=importlib.util.spec_from_file_location('compute_monitor_test',scripts/'compute_monitor.py')
monitor=importlib.util.module_from_spec(spec);spec.loader.exec_module(monitor)


class ComputeTests(unittest.TestCase):
    def test_time_weighted_average_respects_irregular_sample_intervals(self):
        result=monitor.weighted_summary([{'elapsed_seconds':0,'memory':10.},
            {'elapsed_seconds':2,'memory':20.},{'elapsed_seconds':10,'memory':30.}])
        self.assertEqual(result['memory']['time_weighted_average'],23.)
        self.assertEqual(result['memory']['covered_seconds'],10.)

    def test_unavailable_memory_does_not_become_zero(self):
        self.assertIsNone(monitor.number('[N/A]'))
        self.assertIsNone(monitor.number('nan'))
        result=monitor.weighted_summary([{'elapsed_seconds':0,'memory':10.,'failed':False},
            {'elapsed_seconds':2,'memory':20.},{'elapsed_seconds':10,'memory':None}])
        self.assertEqual(result['memory']['time_weighted_average'],15.)
        self.assertEqual(result['memory']['covered_seconds'],2.)
        self.assertNotIn('failed',result)


if __name__=='__main__':unittest.main()
