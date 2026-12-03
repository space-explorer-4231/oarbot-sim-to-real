"""Numerical IK candidates from existing USD joints. No joint commands or stepping."""
import math
import numpy as np
from pxr import UsdGeom, UsdPhysics, Gf

def frame(joint, side):
    q = getattr(joint, f'GetLocalRot{side}Attr')().Get()
    p = getattr(joint, f'GetLocalPos{side}Attr')().Get()
    return np.array(Gf.Matrix4d().SetRotate(Gf.Quatd(q)).SetTranslateOnly(Gf.Vec3d(p))).T

def log_rotation(R):
    angle = math.acos(float(np.clip((np.trace(R)-1)/2, -1, 1)))
    skew = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])
    if angle < 1e-6:
        return skew/2
    if math.pi-angle < 1e-5:
        values, vectors = np.linalg.eig(R)
        axis = np.real(vectors[:, np.argmin(np.abs(values-1))])
        return angle*axis/np.linalg.norm(axis)
    return skew*angle/(2*math.sin(angle))

class IKPreview:
    def __init__(self, stage):
        cache = UsdGeom.XformCache()
        self.names = [f'j2n6s300_joint_{i}' for i in range(1, 7)]
        self.joints = [UsdPhysics.RevoluteJoint(stage.GetPrimAtPath('/oarbot/joints/'+n)) for n in self.names]
        if not all(self.joints):
            raise ValueError('Kinova six-joint chain is missing')
        self.f0 = [frame(j, 0) for j in self.joints]
        self.f1 = [np.linalg.inv(frame(j, 1)) for j in self.joints]
        self.axes = [{'X': 0, 'Y': 1, 'Z': 2}[j.GetAxisAttr().Get()] for j in self.joints]
        self.low = np.radians([j.GetLowerLimitAttr().Get() for j in self.joints])
        self.high = np.radians([j.GetUpperLimitAttr().Get() for j in self.joints])
        first = stage.GetPrimAtPath(self.joints[0].GetBody0Rel().GetTargets()[0])
        self.base = np.array(cache.GetLocalToWorldTransform(first)).T
        wrist = stage.GetPrimAtPath('/oarbot/j2n6s300_link_6')
        ee = stage.GetPrimAtPath('/oarbot/j2n6s300_link_6/j2n6s300_end_effector')
        if not ee:
            raise ValueError('Expected end-effector frame is missing')
        self.tool = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(wrist)).T) @ np.array(cache.GetLocalToWorldTransform(ee)).T
        # The first joint's parent is the riser, NOT the arm shoulder. Include
        # the actual tool frame instead of imposing an unverified catalogue reach.
        self.shoulder = (self.base @ self.f0[0])[:3, 3]
        self.reach_bound = sum(np.linalg.norm(f0[:3, 3])+np.linalg.norm(f1[:3, 3])
                               for f0, f1 in zip(self.f0[1:], self.f1[1:])) + np.linalg.norm(self.tool[:3, 3])

    def set_base_pose(self, position, quaternion_wxyz):
        q = np.asarray(quaternion_wxyz, float)
        if q.shape != (4,) or not np.isfinite(q).all() or not np.isclose(np.linalg.norm(q), 1, atol=1e-3):
            raise ValueError('Invalid measured riser orientation')
        matrix = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]), Gf.Vec3d(*q[1:])))
        matrix.SetTranslateOnly(Gf.Vec3d(*map(float, position)))
        self.base = np.array(matrix).T
        self.shoulder = (self.base @ self.f0[0])[:3, 3]

    def fk(self, q):
        result = self.base.copy()
        for angle, axis, f0, f1 in zip(q, self.axes, self.f0, self.f1):
            vector = np.zeros(3)
            vector[axis] = 1
            cross = np.array([[0, -vector[2], vector[1]], [vector[2], 0, -vector[0]], [-vector[1], vector[0], 0]])
            rotation = np.eye(4)
            rotation[:3, :3] = np.eye(3)+math.sin(angle)*cross+(1-math.cos(angle))*(cross@cross)
            result = result @ f0 @ rotation @ f1
        return result @ self.tool

    def solve(self, position, quaternion, seed):
        position, quaternion, q = np.asarray(position, float), np.asarray(quaternion, float), np.asarray(seed, float)
        if position.shape != (3,) or quaternion.shape != (4,) or q.shape != (6,):
            raise ValueError('Incorrect IK input dimensions')
        if not np.isfinite(np.r_[position, quaternion, q]).all() or not .999 <= np.linalg.norm(quaternion) <= 1.001:
            raise ValueError('Finite coordinates and a normalized WXYZ quaternion are required')
        target = np.array(Gf.Matrix4d().SetRotate(Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*quaternion[1:])))).T
        target[:3, 3] = position
        if np.linalg.norm(position-self.shoulder) > self.reach_bound + .001:
            return {'success': False, 'reason': 'Target exceeds geometric chain-length bound from shoulder', 'executed': False}
        q = np.clip(q, self.low, self.high)
        for step in range(200):
            T = self.fk(q)
            dp, dr = position-T[:3, 3], log_rotation(target[:3, :3]@T[:3, :3].T)
            if np.linalg.norm(dp) < .001 and np.linalg.norm(dr) < .01:
                return {'success': True, 'joint_names': self.names, 'q_rad': q.tolist(),
                        'position_error_m': float(np.linalg.norm(dp)), 'orientation_error_rad': float(np.linalg.norm(dr)),
                        'executed': False, 'collision_checked': False,
                        'note': 'IK endpoint only. No trajectory, speed, grasp or collision validation.'}
            J = np.empty((6, 6))
            for i in range(6):
                shifted = q.copy()
                shifted[i] += 1e-5
                other = self.fk(shifted)
                J[:3, i] = (other[:3, 3]-T[:3, 3])/1e-5
                J[3:, i] = .2*log_rotation(other[:3, :3]@T[:3, :3].T)/1e-5
            delta = J.T @ np.linalg.solve(J@J.T+.002**2*np.eye(6), np.r_[dp, .2*dr])
            q = np.clip(q+delta*min(1, .15/max(np.linalg.norm(delta), 1e-12)), self.low, self.high)
        return {'success': False, 'reason': 'IK did not converge', 'executed': False}
