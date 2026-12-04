"""Inspect trusted project checkpoints for finite changed weights, not competence."""
import argparse
import json
from pathlib import Path
import re
import torch


def inspect(run):
    checkpoints=[p for p in Path(run).glob('model_*.pt') if re.fullmatch(r'model_\d+(?:_interrupted)?\.pt',p.name)]
    checkpoints.sort(key=lambda p:(int(re.search(r'\d+',p.stem).group()),p.stat().st_mtime_ns))
    if len(checkpoints)<2:raise ValueError('Need at least two saved checkpoints to measure weight changes')
    # These files were produced by our trainer. Do not use on untrusted pickle files.
    first=torch.load(checkpoints[0],map_location='cpu',weights_only=False)
    last=torch.load(checkpoints[-1],map_location='cpu',weights_only=False)
    result=dict(run=str(run),first_checkpoint=checkpoints[0].name,last_checkpoint=checkpoints[-1].name,
                initial_saved_iteration=first['iter'],final_saved_iteration=last['iter'],
                conclusion='Finite changed weights demonstrate training execution, not learned task success')
    for model in ('actor','critic'):
        original=first[model+'_state_dict'];current=last[model+'_state_dict']
        assert all(torch.isfinite(v).all() for v in current.values() if isinstance(v,torch.Tensor) and v.is_floating_point())
        weight_keys=[k for k,v in current.items() if isinstance(v,torch.Tensor) and k.endswith('weight')]
        assert weight_keys,'No neural-network layer weights found'
        changed=sum(int(torch.count_nonzero(current[k]-original[k])) for k in weight_keys)
        assert changed>0,f'{model} network did not update'
        result[model]=dict(finite=True,changed_layer_weight_values=changed)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'verification/checkpoint_check.json')
    args=parser.parse_args();result=inspect(args.run)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('CHECKPOINT_CHECK_PASS '+json.dumps(result))
