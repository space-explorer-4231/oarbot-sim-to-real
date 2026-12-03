"""Project tool/grasp points through the saved wrist calibration.

Uses static mounting transforms and the training pinhole equations. This is a
geometry check, not a rendered image or a physical-camera calibration result.
"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULTS=[ROOT.parents[1]/'isaac_lab/iteration_1/assets/sensor_mounts.json',
          ROOT.parent/'oarbot-github-upload-20261123/isaac_lab/iteration_1/assets/sensor_mounts.json']


def rotation(q):
    x,y,z,w = np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def project(point, cal, size, near):
    gl = rotation(cal['quat_xyzw']).T@(np.asarray(point)-cal['pos'])
    optical = gl*np.array([1,-1,-1])
    w,h = size
    fx = w*cal['focal']/cal['h_ap']
    fy = fx  # Measured square-pixel behavior of the installed renderer.
    u = fx*optical[0]/optical[2]+w/2
    v = fy*optical[1]/optical[2]+h/2
    return {'optical_xyz_m':optical.tolist(), 'pixel_uv':[float(u),float(v)],
            'inside_image':bool(optical[2]>0 and 0<=u<w and 0<=v<h),
            'passes_training_depth_minimum':bool(optical[2]>=near),
            'vertical_angle_deg':float(np.rad2deg(np.arctan2(optical[1],optical[2]))),
            'vertical_half_fov_deg':float(np.rad2deg(np.arctan(h/(2*fy))))}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--calibration',type=Path,default=next((p for p in DEFAULTS if p.exists()),DEFAULTS[0]))
    args=parser.parse_args()
    cal = json.loads(args.calibration.read_text())['wrist']
    # Current tool frame has local Z opposite wrist Z. At the requested downward
    # pre-grasp orientation the cube is 45 mm below the tool in world coordinates.
    points = {'tool_origin':(0,0,-.16),
              'cube_center_at_downward_pregrasp':(0,0,-.205)}
    result = {'classification':'static analytical projection; not measured image visibility',
              'calibration':'baseline assets/sensor_mounts.json', 'points_wrist_link_frame_m':points, 'projection':{}}
    for name,point in points.items():
        result['projection'][name] = {
            'rgb':project(point,cal['rgb'],(160,90),.25),
            'depth':project(point,cal['depth'],(128,128),.25)}
    # Sweep along the desired pre-grasp approach axis to locate blind regions.
    sweep=[]
    for dz in np.linspace(0,.45,91):
        point=(0,0,-.205-float(dz))
        rgb=project(point,cal['rgb'],(160,90),.25)
        depth=project(point,cal['depth'],(128,128),.25)
        sweep.append({'distance_beyond_pregrasp_m':float(dz),
                      'rgb_inside':rgb['inside_image'],
                      'depth_accepted':depth['inside_image'] and depth['passes_training_depth_minimum']})
    result['additional_tool_to_cube_distance_for_both_channels_m'] = next(
        (x['distance_beyond_pregrasp_m'] for x in sweep if x['rgb_inside'] and x['depth_accepted']),None)
    result['notes'] = ['Projected point visibility does not guarantee unoccluded rendered visibility.',
        'Cube corners may enter the image even when the center is outside.',
        'Camera mounts are ideal authored estimates; verify against real calibration before changing the digital twin.',
        'Room-camera fusion and encoder feedback remain available near the wrist depth blind zone.']
    out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'camera_geometry.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
