"""Process scope and cancellation ordering; no real process is signalled."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

SCRIPTS=Path(__file__).parent/'iteration_1_candidate/scripts'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


processes=load('project_process_test',SCRIPTS/'processes.py')
checkpoints=load('project_checkpoints_test',SCRIPTS/'verify_checkpoint.py')


class ProjectControlTests(unittest.TestCase):
    def test_only_exact_project_python_paths_match(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);allowed=root/'project/scripts/research_session.py'
            commands=[['python3','-u',str(allowed)],['python3',str(root/'other/scripts/research_session.py')],
                      ['bash',str(allowed)],['python3','-c',"print('research_session.py')"]]
            for i,args in enumerate(commands):
                entry=root/str(990000+i);entry.mkdir()
                (entry/'cmdline').write_bytes(b'\0'.join(a.encode() for a in args)+b'\0')
            with patch.object(processes.os,'getuid',return_value=root.stat().st_uid,create=True):
                self.assertEqual(processes._matching_tasks({allowed},root),[(990000,str(allowed))])

    def test_cancel_marks_only_verified_supervisor_session(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);session=root/'verification/research_sessions/run';session.mkdir(parents=True)
            path=session/'status.json';path.write_text(json.dumps({'running':'ppo','supervisor_pid':123,'completed':False}))
            with patch.object(processes,'ROOT',root),patch.object(processes,'_matching_tasks',side_effect=[[(123,'script')],[],[]]),patch.object(processes.os,'kill') as kill:
                self.assertEqual(processes.cancel_research_sessions(),[123])
                kill.assert_called_once_with(123,processes.signal.SIGTERM)
            status=json.loads(path.read_text())
            self.assertTrue(status['cancelled']);self.assertIsNone(status['running']);self.assertFalse(status['completed'])

    def test_stop_cancels_supervisor_before_native_stop(self):
        calls=[]
        stub=SimpleNamespace(cancel_research_sessions=lambda:calls.append('cancel') or [123],
                             active_tasks=lambda:[],request_stop=lambda:calls.append('native') or [])
        with patch.dict('sys.modules',{'processes':stub}),patch('builtins.print'):
            load('project_stop_test',SCRIPTS/'stop.py')
        self.assertEqual(calls,['cancel','native'])

    def test_checkpoint_inspection_selects_actual_first_and_latest(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for iteration,value in [(0,1.),(20,2.)]:
                torch.save({'iter':iteration,'actor_state_dict':{'layer.weight':torch.tensor([value])},
                            'critic_state_dict':{'layer.weight':torch.tensor([value])}},root/f'model_{iteration}.pt')
            result=checkpoints.inspect(root)
            self.assertEqual(result['last_checkpoint'],'model_20.pt')
            self.assertEqual(result['actor']['changed_layer_weight_values'],1)
            torch.save({'iter':30,'actor_state_dict':{'layer.weight':torch.tensor([float('nan')])},
                        'critic_state_dict':{'layer.weight':torch.tensor([3.])}},root/'model_30.pt')
            with self.assertRaises(AssertionError):checkpoints.inspect(root)


if __name__=='__main__':unittest.main()
