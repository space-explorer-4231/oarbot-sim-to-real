"""Read-only audit of one project/run; run with the server's Isaac Python.

Writes only the explicitly selected output JSON. Does not launch Kit, learn,
connect to ROS, modify the USD, stop processes, or load executable checkpoints.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess


def command(argv, timeout=15):
    try:
        r=subprocess.run(argv,text=True,capture_output=True,timeout=timeout)
        return {'code':r.returncode,'out':r.stdout.strip(),'err':r.stderr.strip()}
    except Exception as error:return {'error':str(error)}


def scalar(value):
    if value is None or isinstance(value,(bool,int,float,str)):return value
    if hasattr(value,'GetImaginary') and hasattr(value,'GetReal'):
        return [*map(float,value.GetImaginary()),float(value.GetReal())]
    try:return [scalar(v) for v in value]
    except TypeError:return str(value)


def asset_report(path):
    from pxr import Usd, UsdGeom, UsdPhysics
    stage=Usd.Stage.Open(str(path))
    if not stage:raise ValueError('Could not open USD')
    result={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'meters_per_unit':UsdGeom.GetStageMetersPerUnit(stage),
        'up_axis':str(UsdGeom.GetStageUpAxis(stage)),
        'default_prim':str(stage.GetDefaultPrim().GetPath()),'joints':[], 'masses':[],
        'materials':[], 'rigid_body_bind_transforms':{}}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            result['rigid_body_bind_transforms'][str(prim.GetPath())]=scalar(
                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            result['materials'].append({'path':str(prim.GetPath()),'attributes':{
                a.GetName():scalar(a.Get()) for a in prim.GetAttributes()
                if a.GetName().startswith(('physics:','physxMaterial:'))}})
        if prim.IsA(UsdPhysics.Joint):
            joint=UsdPhysics.Joint(prim)
            row={'path':str(prim.GetPath()),'type':prim.GetTypeName(),
                 'body0':[str(x) for x in joint.GetBody0Rel().GetTargets()],
                 'body1':[str(x) for x in joint.GetBody1Rel().GetTargets()]}
            for attr in prim.GetAttributes():
                name=attr.GetName()
                if name.startswith(('physics:','drive:','physxJoint:')):
                    row[name]=scalar(attr.Get())
            result['joints'].append(row)
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass=UsdPhysics.MassAPI(prim)
            result['masses'].append({'path':str(prim.GetPath()),'mass':mass.GetMassAttr().Get(),
                'diagonal_inertia':scalar(mass.GetDiagonalInertiaAttr().Get()),
                'center_of_mass':scalar(mass.GetCenterOfMassAttr().Get())})
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--run',default='2026-11-23_16-55-45')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    project=args.project.resolve()
    run=(project/'logs/rsl_rl/oarbot_iteration_1'/args.run).resolve()
    if not run.is_relative_to(project):raise ValueError('Run must be inside project')
    result={'captured_utc':datetime.now(timezone.utc).isoformat(),'project':str(project),'run':str(run),
        'run_exists':run.exists(),'os':command(['uname','-a']),
        'own_processes':command(['ps','-u',str(os.getuid()),'-o','pid,ppid,etime,pcpu,pmem,args']),
        'gpu':command(['nvidia-smi']),
        'git_head':command(['git','-C',str(project),'rev-parse','HEAD']),
        'git_status':command(['git','-C',str(project),'status','--short']),
        'guidance':{},'source_hashes':{},'checkpoints':[]}
    for parent in [*reversed(project.parents),project]:
        p=parent/'AGENTS.md'
        if p.is_file():result['guidance'][str(p)]=p.read_text()
    for sub in ('source','scripts'):
        for p in (project/sub).rglob('*'):
            if p.is_file() and p.suffix in ('.py','.sh','.json','.toml'):
                result['source_hashes'][str(p.relative_to(project))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(run.glob('model_*.pt')):
        st=p.stat();result['checkpoints'].append({'name':p.name,'bytes':st.st_size,'mtime':st.st_mtime})
    result['params']={str(p.relative_to(run)):p.read_text() for p in (run/'params').glob('*.yaml')}
    if (run/'episodes.csv').exists():
        result['episodes_csv_bytes']=(run/'episodes.csv').stat().st_size
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        acc=EventAccumulator(str(run),size_guidance={'scalars':0});acc.Reload()
        result['scalars']={tag:[{'step':v.step,'wall_time':v.wall_time,'value':v.value} for v in acc.Scalars(tag)]
                           for tag in acc.Tags().get('scalars',[])}
    except Exception as error:result['tensorboard_error']=str(error)
    try:result['asset']=asset_report(project/'assets/oarbot_iteration_1.usdc')
    except Exception as error:result['asset_error']=str(error)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(args.output),'run_exists':run.exists(),
        'checkpoints':len(result['checkpoints']),'scalar_tags':len(result.get('scalars',{})),
        'asset_joints':len(result.get('asset',{}).get('joints',[]))}))


if __name__=='__main__':main()
