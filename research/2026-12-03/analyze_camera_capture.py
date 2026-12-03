"""Controlled old/new target comparison on the same saved noise-free frame."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from audit_camera_geometry import rotation

ROOT=Path(__file__).parent
LEAF=ROOT/'iteration_1_candidate/source/iteration_1/iteration_1/tasks/manager_based/iteration_1'
spec=importlib.util.spec_from_file_location('vision_targets_capture',LEAF/'vision_targets.py')
vision=importlib.util.module_from_spec(spec);spec.loader.exec_module(vision)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('capture',type=Path)
    args=parser.parse_args();folder=args.capture
    report=json.loads((folder/'result.json').read_text())
    calibration=json.loads((ROOT/'iteration_1_candidate/assets/sensor_mounts.json').read_text())
    # The installed camera Xform API can be stale relative to moving Fabric
    # articulations. Reconstruct the wrist diagnostic transform independently.
    for phase in report['phases']:
        rt=rotation(phase['tool_quat_xyzw'])
        rw=rt@rotation([np.sqrt(.5),np.sqrt(.5),0.,0.]).T
        pw=np.array(phase['tool_world_m'])-rw@np.array([0.,0.,-.16])
        mount=calibration['wrist']['depth']
        rc=rw@rotation(mount['quat_xyzw'])@np.diag([1,-1,-1])
        pc=pw+rw@mount['pos']
        actual=(np.array(phase['cube_world_m'])-pc)@rc
        entry=phase['cameras']['wrist']
        entry['invalid_camera_api_true_cube_optical_m']=entry['true_cube_optical_m']
        entry['true_cube_optical_m']=actual.tolist()
        entry['diagnostic_truth_source']='reconstructed from measured tool frame and fixed wrist mounts'
        entry['blue_position_error_m']=float(np.linalg.norm(actual-entry['estimated_blue_optical_m'])) if entry['blue_confidence'] else None
    report['source_code_commit']='2fbfea7'
    report['wrist_metadata_correction']='Original Xform API comparison invalid; corrected using measured articulation/tool pose.'
    (ROOT/'results/scripted_physics_v2.json').write_text(json.dumps(report,indent=2)+'\n')
    row=next(x for x in report['phases'] if x['name']=='pregrasp')['cameras']['room']
    rgb=torch.tensor(np.asarray(Image.open(folder/'pregrasp_room_rgb.png')).copy()).float()[None]/255
    depth=torch.tensor(np.load(folder/'pregrasp_room_raw_depth.npz')['depth'])[None]
    kd=torch.tensor(row['depth_K'])[None];kr=torch.tensor(row['rgb_K'])[None]
    h,w=depth.shape[1:];v,u=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
    xyz=torch.stack(((u[None]-kd[:,0,2,None,None])*depth/kd[:,0,0,None,None],
                     (v[None]-kd[:,1,2,None,None])*depth/kd[:,1,1,None,None],depth),-1)
    # Authored room RGB and depth optical origins coincide in this capture.
    ru=kr[:,0,0,None,None]*xyz[...,0]/depth+kr[:,0,2,None,None]
    rv=kr[:,1,1,None,None]*xyz[...,1]/depth+kr[:,1,2,None,None]
    rh,rw=rgb.shape[1:3]
    valid=torch.isfinite(depth)&(depth>=.5)&(depth<=3.86)&(ru>=0)&(ru<=rw-1)&(rv>=0)&(rv<=rh-1)
    grid=torch.stack((2*ru/(rw-1)-1,2*rv/(rh-1)-1),-1)
    color=F.grid_sample(rgb.permute(0,3,1,2),grid,mode='nearest',align_corners=True).permute(0,2,3,1)
    mask=valid&(color[...,2]>color[...,0]+.04)&(color[...,2]>color[...,1]+.02)
    old=(xyz.nan_to_num()*mask[...,None]).sum((1,2))/mask.sum((1,2)).clamp_min(1)[:,None]
    new=vision.hsv_targets(rgb,xyz,ru,rv,valid,kr,torch.eye(3),torch.zeros(3))
    truth=torch.tensor(row['true_cube_optical_m'])
    result={'classification':'one saved pre-grasp room RGB-D frame; no injected sensor noise',
        'truth_cube_center_optical_m':truth.tolist(),
        'legacy_optical_m':old[0].tolist(),'hsv_optical_m':(new[0,:3]*4).tolist(),
        'legacy_position_error_m':float((old[0]-truth).norm()),
        'hsv_position_error_m':float((new[0,:3]*4-truth).norm()),
        'hsv_blue_confidence':float(new[0,3]),'hsv_false_green_confidence':float(new[0,7]),
        'limitations':['One frame, one scene, no statistical generalization.',
                      'Visible surface centroid differs from hidden cube center.',
                      'Physical camera calibration has not been measured.']}
    (ROOT/'results/camera_target_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
    print(json.dumps({k:report[k] for k in ['scripted_grasp_success','first_success_simulated_seconds',
          'cube_rise_m','max_measured_arm_acceleration_after_first_second_rad_s2']}))


if __name__=='__main__':main()
