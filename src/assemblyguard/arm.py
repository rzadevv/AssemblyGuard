"""The FR3 robot with a gripper. Units are metres, newtons and radians."""

from pathlib import Path

import mujoco
import numpy as np

FR3_SCENE = Path(__file__).resolve().parents[2] / 'assets' / 'franka_fr3' / 'scene.xml'
ARM_JOINTS = 7
PAD_OPENING_M = 0.059  # distance from the hand centre to a finger when open
TABLE_Z = 0.090
GRIP_N = 35.0
HARD = dict(solref=(0.002, 1.0), solimp=(0.99, 0.999, 0.001, 0.5, 2.0))  # stiff contact for plug, socket and pads
ABOVE_TABLE_QPOS = (-0.5415625731, 0.2585739712, 0.485389731, -2.5511810619, -0.3282274313, 2.7625055581, 0.2364139513)


def rotation_error(current, target):
    """Rotation vector from `current` to `target`, in world axes."""
    quat, error = np.empty(4), np.empty(3)
    mujoco.mju_mat2Quat(quat, (target @ current.T).ravel())
    mujoco.mju_quat2Vel(error, quat, 1.0)
    return error


def turned(rotation, vector):
    """Rotate by a rotation vector given in the local frame."""
    angle = np.linalg.norm(vector)
    quat, matrix = np.array([1.0, 0.0, 0.0, 0.0]), np.empty(9)
    if angle:
        mujoco.mju_axisAngle2Quat(quat, np.asarray(vector) / angle, angle)
    mujoco.mju_quat2Mat(matrix, quat)
    return rotation @ matrix.reshape(3, 3)


def pointing_down(yaw):
    """Rotation with z pointing down, turned by `yaw`."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def solve_pose(model, data, center, rotation, q):
    """Inverse kinematics with damped least squares. Starts from `q`, returns None if it finds no solution."""
    lower, upper = model.jnt_range[:ARM_JOINTS].T
    site = model.site('grasp_center').id
    data.qpos[:ARM_JOINTS] = q
    for _ in range(55):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        linear = center - data.site_xpos[site]
        angular = rotation_error(data.site_xmat[site].reshape(3, 3), rotation)
        if np.linalg.norm(linear) < 0.0003 and np.linalg.norm(angular) < 0.002:
            return data.qpos[:ARM_JOINTS].copy()
        jacobian = np.empty((6, model.nv))
        mujoco.mj_jacSite(model, data, jacobian[:3], jacobian[3:], site)
        jacobian = jacobian[:, :ARM_JOINTS]
        step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.0003 * np.eye(6), np.r_[linear, angular])
        q = data.qpos[:ARM_JOINTS] + np.clip(step, -0.13, 0.13)
        data.qpos[:ARM_JOINTS] = np.clip(q, lower + 0.015, upper - 0.015)
    return None


def start_configuration(model):
    """Joint angles above the table with the gripper pointing down."""
    return solve_pose(model, mujoco.MjData(model), [0.455, -0.085, 0.281], pointing_down(0.0), ABOVE_TABLE_QPOS)


def add_box(parent, name, center, half, *, mass=0.0, group=1):
    return parent.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=center,
        size=half,
        mass=mass,
        group=group,
        rgba=(0.37, 0.49, 0.55, 1.0),
        friction=(0.53, 0.006, 0.0001),
        solref=(0.012, 1.0),
    )


def robot_spec(dt):
    """FR3 with torque motors, gripper, wrist force sensor and table."""
    spec = mujoco.MjSpec.from_file(str(FR3_SCENE))
    spec.option.timestep = dt
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.delete(spec.key('home'))
    for actuator in spec.actuators:
        actuator.set_to_motor()
        actuator.inheritrange = 0
        actuator.ctrlrange = actuator.forcerange
        actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE

    flange = spec.site('attachment_site')
    hand = flange.parent.add_body(name='gripper', pos=flange.pos, quat=flange.quat)
    add_box(hand, 'jaw_palm', (0.0, 0.0, 0.020), (0.070, 0.023, 0.014), mass=0.28, group=3)
    hand.add_site(name='grasp_center', pos=(0.0, 0.0, 0.081), size=(0.003, 0.003, 0.003))
    for side, sign in (('left', -1.0), ('right', 1.0)):
        finger = hand.add_body(name=f'finger_{side}', pos=(sign * PAD_OPENING_M, 0.0, 0.081))
        jaw = f'jaw_{side}'
        finger.add_joint(
            name=jaw,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=(-sign, 0.0, 0.0),
            limited=True,
            range=(0.0, 0.048),
            damping=22.0,
        )
        pad = add_box(finger, f'pad_{side}', (0.0, 0.0, 0.0), (0.004, 0.008, 0.008), mass=0.045, group=3)
        pad.friction = (0.75, 0.005, 0.0001)
        pad.solref, pad.solimp = HARD['solref'], HARD['solimp']
        motor = spec.add_actuator(name=jaw, target=jaw, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.set_to_motor()
        motor.ctrlrange, motor.ctrllimited = (-2.0, 1.2 * GRIP_N), True
    # one motor moves both fingers in the real hand, so they mirror each other
    mirror = spec.add_equality(name='mirror', type=mujoco.mjtEq.mjEQ_JOINT, name1='jaw_left', name2='jaw_right', **HARD)
    mirror.objtype = mujoco.mjtObj.mjOBJ_JOINT
    mirror.data[:5] = 0.0, 1.0, 0.0, 0.0, 0.0

    hand.add_site(name='wrist', size=(0.002, 0.002, 0.002))
    for name, kind in (
        ('wrist_force', mujoco.mjtSensor.mjSENS_FORCE),
        ('wrist_torque', mujoco.mjtSensor.mjSENS_TORQUE),
    ):
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname='wrist')
    add_box(spec.worldbody, 'table', (0.55, 0.0, TABLE_Z - 0.025), (0.224, 0.238, 0.025))
    return spec
