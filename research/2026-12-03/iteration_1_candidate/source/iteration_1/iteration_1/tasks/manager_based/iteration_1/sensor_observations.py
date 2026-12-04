"""Actor observations: camera pixels/calibration, motor encoders, and task instruction.

No root/body/cube poses, semantic instance labels, or simulator velocities enter the actor.
Depth is unprojected in its own optical frame and registered onto RGB using static calibration.
"""
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from .whole_body_actions import tensor

PROJECT = Path(__file__).resolve().parents[6]
CALIBRATION = json.loads((PROJECT/'assets/sensor_mounts.json').read_text())

def internal_sensors(env):
    action = env.action_manager.get_term('whole_body')
    indices = torch.cat((action.wheel_ids, action.arm_ids, action.finger_ids))
    q = tensor(env.scene['robot'].data.joint_pos)[:, indices].clone()
    research = getattr(env.cfg, 'research_controls', False)
    q[:, 4:10] += env._encoder_bias if research else env._joint_bias
    q += torch.randn_like(q)*env.cfg.encoder_noise_std
    qd = tensor(env.scene['robot'].data.joint_vel)[:, indices]/10.0
    if research and getattr(env.cfg,'ros_finger_fields',False):
        # The referenced ROS2 Kinova driver publishes distal positions and all
        # finger velocities as zeros, not independent physical measurements.
        # Keep physical finger articulation, but do not reveal unavailable state.
        q[:,13:16]=0.
        qd=qd.clone();qd[:,10:16]=0.
    instruction = F.one_hot(env._task_mode, num_classes=2).float()
    fields = [q.sin(), q.cos(), qd.clamp(-3, 3), env.action_manager.action, instruction]
    if research:
        # Commands and reference velocity are controller memory available on a
        # real robot too. They reveal no scene poses or true calibration offsets.
        fields += [action._arm/(2*torch.pi), action._arm_reference.v/action.arm_speed]
    if getattr(env.cfg,'skill_curriculum',False):
        # Explicit lesson instruction supplied by the trainer, not a geometric
        # state or a grasp/contact flag. Deployment requests the full-lift lesson.
        fields += [F.one_hot((env._episode_start_stage>0).long(),num_classes=2).float()]
    if getattr(env.cfg,'controller_clock_feature',False):
        # A controller can count commands since reset on the real robot too.
        # This is elapsed time, never an expert phase or simulator object state.
        fields += [(env.episode_length_buf.float()/env.max_episode_length).clamp(0,1)[:,None]]
    return torch.cat(fields, -1)

def _rotation(q, device):
    x, y, z, w = q
    return torch.tensor([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], device=device)

def camera_features(env, device_name, near, far):
    if not getattr(env.cfg,'fresh_camera_history',False):
        return _camera_frame(env,device_name,near,far)
    from .research_core import FreshFrameHistory
    rgb_sensor=env.scene[device_name+'_rgb'];depth_sensor=env.scene[device_name+'_depth']
    # Reading data updates outdated buffers; frame IDs alone do not trigger it.
    _=rgb_sensor.data;_=depth_sensor.data
    frame=torch.minimum(tensor(rgb_sensor.frame),tensor(depth_sensor.frame)).long()
    if not hasattr(env,'_fresh_cameras'):env._fresh_cameras={}
    if device_name not in env._fresh_cameras:
        with torch.inference_mode(False):
            env._fresh_cameras[device_name]={
                'frame':torch.full_like(frame,-1),
                'feature':torch.zeros((env.num_envs,1976),device=env.device),
                'history':FreshFrameHistory(env.num_envs,4,1976,env.device)}
    cache=env._fresh_cameras[device_name]
    changed=frame!=cache['frame']
    if bool(changed.any()):
        feature=_camera_frame(env,device_name,near,far)
        cache['feature'][changed]=feature[changed]
        cache['frame'][changed]=frame[changed]
    return cache['history'].update(cache['feature'],frame)


def _camera_frame(env, device_name, near, far):
    rgb_sensor = env.scene[device_name+'_rgb']
    depth_sensor = env.scene[device_name+'_depth']
    rgb = tensor(rgb_sensor.data.output['rgb'])[..., :3].float()/255.0
    depth = tensor(depth_sensor.data.output['depth'])[..., 0].clone()
    valid = torch.isfinite(depth) & (depth >= near) & (depth <= far)
    # Approximate distance-dependent depth noise and 2% missing measurements.
    valid &= torch.rand_like(depth) >= env.cfg.depth_dropout
    depth = torch.where(valid, depth, torch.zeros_like(depth))
    sigma = env.cfg.depth_noise_base+env.cfg.depth_noise_distance*depth.square()
    depth = torch.where(valid, (depth+torch.randn_like(depth)*sigma).clamp_min(near), depth)
    rgb = (rgb+torch.randn_like(rgb)*env.cfg.rgb_noise_std).clamp(0, 1)
    n, h, w = depth.shape
    kd = tensor(depth_sensor.data.intrinsic_matrices)
    kr = tensor(rgb_sensor.data.intrinsic_matrices)
    v, u = torch.meshgrid(torch.arange(h, device=env.device), torch.arange(w, device=env.device), indexing='ij')
    x = (u[None]-kd[:, 0, 2, None, None])*depth/kd[:, 0, 0, None, None]
    y = (v[None]-kd[:, 1, 2, None, None])*depth/kd[:, 1, 1, None, None]
    xyz = torch.stack((x, y, depth), -1)
    # Source USD extrinsics use OpenGL camera axes; observations use optical ROS axes.
    extrinsic = CALIBRATION[device_name]['depth_to_rgb']
    c = torch.diag(depth.new_tensor([1., -1., -1.]))
    r = c@_rotation(extrinsic['quat_xyzw'], env.device)@c
    translation = depth.new_tensor(extrinsic['pos'])*depth.new_tensor([1., -1., -1.])
    in_rgb = xyz@r.T+translation
    z = in_rgb[..., 2].clamp_min(1e-4)
    ru = kr[:, 0, 0, None, None]*in_rgb[..., 0]/z+kr[:, 0, 2, None, None]
    rv = kr[:, 1, 1, None, None]*in_rgb[..., 1]/z+kr[:, 1, 2, None, None]
    rh, rw = rgb.shape[1:3]
    color_valid = valid & (in_rgb[..., 2] > 0) & (ru >= 0) & (ru <= rw-1) & (rv >= 0) & (rv <= rh-1)
    grid = torch.stack((2*ru/(rw-1)-1, 2*rv/(rh-1)-1), -1)
    registered = F.grid_sample(rgb.permute(0, 3, 1, 2), grid,
        mode='nearest', padding_mode='zeros', align_corners=True).permute(0, 2, 3, 1)
    registered = torch.where(color_valid[..., None], registered, torch.zeros_like(registered))
    cloud = torch.cat((xyz/4., registered, valid[..., None].float(), color_valid[..., None].float()), -1)
    cloud = F.interpolate(cloud.permute(0, 3, 1, 2), size=(12, 16), mode='nearest').flatten(1)
    rgb_grid = F.interpolate(rgb.permute(0, 3, 1, 2), size=(9, 16), mode='area').flatten(1)
    if getattr(env.cfg,'vision_target_mapping','legacy')=='hsv_component_v1':
        from .vision_targets import hsv_targets
        debug=getattr(env.cfg,'vision_diagnostics',False)
        targets=hsv_targets(rgb,in_rgb,ru,rv,color_valid,kr,r,translation,diagnostics=debug)
        if debug:
            targets,details=targets
            if not hasattr(env,'_vision_diagnostics'):env._vision_diagnostics={}
            env._vision_diagnostics[device_name]=details
        return torch.cat((cloud,rgb_grid,targets),-1).nan_to_num(0,posinf=0,neginf=0)
    blue = color_valid & (registered[..., 2] > registered[..., 0]+0.04) & (registered[..., 2] > registered[..., 1]+0.02)
    green = color_valid & (registered[..., 1] > registered[..., 0]+0.04) & (registered[..., 1] > registered[..., 2]+0.02)
    features = [cloud, rgb_grid]
    for mask in (blue, green):
        count = mask.sum((1, 2))
        center = (xyz*mask[..., None]).sum((1, 2))/count.clamp_min(1)[:, None]
        features += [center/4., (count.float()/8).clamp(0, 1)[:, None]]
    return torch.cat(features, -1).nan_to_num(0, posinf=0, neginf=0)
