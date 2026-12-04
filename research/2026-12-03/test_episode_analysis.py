import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('episode_analysis',Path(__file__).with_name('analyze_episodes.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class AnalysisTests(unittest.TestCase):
    def test_reach_lesson_is_kept_but_never_counted_as_full_lift(self):
        headers=['control_step','mode','outcome','steps_recorded','counter_steps','seconds_recorded',
                 'collision_frames','min_tool_error_m','warm_start','curriculum_stage']
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'episodes.csv'
            with path.open('w',newline='') as stream:
                w=csv.writer(stream);w.writerow(headers)
                w.writerow([100,'lift','reach_subtask_success',100,100,100/60,0,.01,0,0])
                w.writerow([200,'lift','success',100,100,100/60,0,.01,0,1])
            result,rows=module.analyze(path,1)
            self.assertEqual(result['all_complete']['episodes'],2)
            self.assertEqual(result['all_complete']['successes'],1)
            self.assertEqual(result['all_complete']['reach_subtask_successes'],1)
            self.assertEqual(result['by_mode_and_start_stage']['lift/stage0']['successes'],0)
            self.assertNotIn('unknown_outcome',result['excluded'])

    def test_partial_resets_excluded_and_zero_success_has_upper_uncertainty(self):
        headers=['control_step','mode','outcome','steps_recorded','counter_steps','seconds_recorded',
                 'collision_frames','min_tool_error_m','warm_start','curriculum_stage']
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'episodes.csv'
            with path.open('w',newline='') as stream:
                w=csv.writer(stream);w.writerow(headers)
                w.writerow([3000,'lift','timeout',1200,1200,20,0,.4,0,1])
                w.writerow([3000,'lift','success',10,200,10/60,0,.02,1,1])
                w.writerow([3000,'push','manual_reset',20,20,20/60,0,.3,0,1])
            result,rows=module.analyze(path,100,True)
            self.assertEqual(result['all_complete']['episodes'],1)
            self.assertEqual(result['all_complete']['success_rate'],0)
            self.assertGreater(result['all_complete']['wilson_95_descriptive'][1],0)
            self.assertEqual(rows[0]['curriculum_stage'],'0')
            self.assertEqual(result['by_mode']['push']['success_rate'],None)


if __name__=='__main__':unittest.main(verbosity=2)
