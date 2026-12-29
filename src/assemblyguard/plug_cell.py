"""Simulation of the FR3 plugging in a connector with a latch. Units are metres, newtons and radians.

The socket frame starts at the opening and z points into the socket, so z is the depth.
The controller only gets `Cell.observe`. The true positions are hidden from it.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from assemblyguard.arm import (
    ARM_JOINTS,
    GRIP_N,
    HARD,
    PAD_OPENING_M,
    add_box,
    pointing_down,
    robot_spec,
    rotation_error,
    solve_pose,
    start_configuration,
    turned,
)

TICK_S = 0.05
CONTROL_S = 0.002
MOUTH_Z = 0.150
HALF_X, HALF_Y = 0.009, 0.0045
DEPTH = 0.012
TIP = 0.026  # distance from the grasp centre to the plug tip
CHAMFER = 0.0015
PIN_Z, PIN_R = 0.004, 0.0015
FORCE_GUARD_N = 45.0
PROOF_N = 10.0
STIFFNESS = np.array([3500.0, 3500.0, 1500.0])
DAMPING = 400.0  # slows the tip down, so the plug does not slam into the socket
TURN_STIFFNESS, TURN_DAMPING = 40.0, 4.0
LEAD = np.array([0.008, 0.008, 0.020])
# signals for the controller: position and speed of the tip, wrist force and torque,
# distance to the target, finger opening and twist error
OBSERVED = tuple('x y z rx ry rz vx vy vz fx fy fz mx my mz lead_x lead_y lead_z grip lead_twist'.split())


@dataclass(frozen=True)
class Part:
    clearance_m: float
    friction: float
    pin_npm: float
    cam_height_m: float
    overtravel_m: float
    rear_slope_rad: float
    terminal_npm: float


@dataclass(frozen=True)
class Setup:
    """Position of the socket and the hidden errors."""

    socket_xy: tuple[float, float]
    socket_yaw: float
    estimate_error: tuple[float, ...]  # x y z and rotation vector, in the socket frame
    grasp_error: tuple[float, ...]  # y, z and rotation around the jaw axis
    start: tuple[float, float, float]


def draw(rng):
    """Random part and setup with normal tolerances and errors."""
    part = Part(
        rng.uniform(0.00015, 0.00030),
        rng.uniform(0.15, 0.35),
        rng.uniform(2100.0, 3100.0),
        rng.uniform(0.0020, 0.0024),
        rng.uniform(0.0004, 0.0009),
        np.deg2rad(rng.uniform(0.0, 6.0)),
        rng.uniform(550.0, 850.0),
    )

    def bounded(sigma):
        return float(np.clip(rng.normal(0.0, sigma), -2.5 * sigma, 2.5 * sigma))

    error = [bounded(s) for s in (0.0008, 0.0008, 0.0004, np.deg2rad(0.5), np.deg2rad(0.5), np.deg2rad(0.7))]
    setup = Setup(
        tuple(rng.uniform(-0.02, 0.02, 2)),
        rng.uniform(-0.17, 0.17),
        tuple(error),
        (bounded(0.0004), bounded(0.0004), bounded(np.deg2rad(0.8))),
        (*rng.uniform(-0.015, 0.015, 2), rng.uniform(-0.045, -0.025)),
    )
    return part, setup


def add_socket(spec, part, setup, touch):
    """Socket: four walls with sloped entry, a stop, the latch pin and two spring contacts."""
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, pointing_down(setup.socket_yaw).ravel())
    position = 0.45 + setup.socket_xy[0], setup.socket_xy[1], MOUTH_Z
    socket = spec.worldbody.add_body(name='socket', quat=quat, pos=position)
    a, b, wide = HALF_X + part.clearance_m, HALF_Y + part.clearance_m, 0.008
    slab = 0.0008  # half thickness of a sloped face
    diagonal = np.sqrt(0.5)
    for sign in (-1.0, 1.0):
        for axis, inner, half in ((0, a, b + wide), (1, b, a + wide)):
            along = 1 - axis
            for name, lo, hi, top, bottom in (
                ('wall', inner, inner + wide, CHAMFER, DEPTH),
                ('rim', inner + CHAMFER, inner + wide, 0.0, CHAMFER),
            ):
                centre, size = np.zeros(3), np.zeros(3)
                centre[[axis, 2]] = sign * (lo + hi) / 2, (top + bottom) / 2
                size[[axis, along, 2]] = (hi - lo) / 2, half, (bottom - top) / 2
                touch(add_box(socket, f'{name}_{axis}_{sign:+.0f}', centre, size), 1, 1)
            centre, size, quat = np.zeros(3), np.zeros(3), np.zeros(4)
            centre[[axis, 2]] = sign * (inner + CHAMFER / 2 + slab * diagonal), CHAMFER / 2 + slab * diagonal
            size[[axis, along, 2]] = CHAMFER * diagonal, half, slab
            quat[[0, 1 + along]] = np.cos(np.pi / 8), (sign if axis == 0 else -sign) * np.sin(np.pi / 8)
            lead = add_box(socket, f'lead_{axis}_{sign:+.0f}', centre, size)
            lead.quat = quat
            touch(lead, 1, 1)
    touch(add_box(socket, 'stop', (0.0, 0.0, DEPTH + 0.002), (0.017, 0.013, 0.002)), 1, 1)
    add_box(socket, 'pedestal', (0.0, 0.0, 0.037), (0.017, 0.013, 0.021))

    def spring(name, pos, axis, stiffness, preload, damping, radius, mass, contype, conaffinity):
        body = socket.add_body(name=name, pos=pos)
        body.add_joint(
            name=name,
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=axis,
            range=(0.0, 0.006),
            limited=True,
            stiffness=stiffness,
            springref=-preload,
            damping=damping,
            solref_limit=HARD['solref'],
            solimp_limit=HARD['solimp'],
        )
        ball = body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(radius, 0.0, 0.0), mass=mass)
        touch(ball, contype, conaffinity)

    spring('pin', (0.0, HALF_Y + PIN_R - 0.0002, PIN_Z), (0.0, 1.0, 0.0), part.pin_npm, 0.001, 2.0, PIN_R, 0.010, 16, 8)
    for name, x in (('terminal_a', -0.004), ('terminal_b', 0.004)):
        spring(name, (x, 0.0, 0.009 + 0.0017), (0.0, 0.0, 1.0), part.terminal_npm, 0.0, 1.0, 0.0017, 0.005, 4, 0)


def add_plug(spec, part, touch):
    """Plug: a box with a cam that locks behind the pin."""
    plug = spec.worldbody.add_body(name='plug')
    plug.add_freejoint(name='plug')
    touch(add_box(plug, 'shell', (0.0, 0.0, 0.0085), (HALF_X, HALF_Y, 0.0175), mass=0.025), 1, 5)
    rear = DEPTH - part.overtravel_m - PIN_Z - PIN_R
    h = part.cam_height_m
    # shape of the cam: height over the plug and distance from the tip
    outline = [
        (0.0, rear - 0.0005 - h / np.tan(np.deg2rad(30.0))),
        (h, rear - 0.0005),
        (h, rear),
        (0.0, rear + h * np.tan(part.rear_slope_rad) + 1e-5),
    ]
    vertices = [(x, HALF_Y + y, TIP - z) for x in (-0.003, 0.003) for y, z in outline]
    spec.add_mesh(name='cam', uservert=np.ravel(vertices))
    touch(plug.add_geom(name='cam', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='cam', mass=0.001), 8, 16)
    plug.add_site(name='plug_tip', pos=(0.0, 0.0, TIP), size=(0.001, 0.001, 0.001))


def build(part, setup, dt=0.001):
    spec = robot_spec(dt)

    def touch(geom, contype, conaffinity):
        geom.contype, geom.conaffinity = contype, conaffinity
        geom.friction = part.friction, 0.002, 0.0001
        geom.solref, geom.solimp = HARD['solref'], HARD['solimp']

    add_socket(spec, part, setup, touch)
    add_plug(spec, part, touch)
    return spec.compile()


class SimulationError(RuntimeError):
    """The simulation failed. The part counts as not completed."""


class Cell:
    """One insertion attempt. A command is a tip position and a twist, in the estimated socket frame."""

    def __init__(self, part, setup, seed, dt=0.001, tilt_stiffness=TURN_STIFFNESS):
        self.model = model = build(part, setup, dt)
        self.data = data = mujoco.MjData(model)
        self.rng = np.random.default_rng([seed, 1])
        self.dt = dt
        self.tilt_stiffness = tilt_stiffness
        self.true_rotation = pointing_down(setup.socket_yaw)
        self.true_origin = np.array([0.45 + setup.socket_xy[0], setup.socket_xy[1], MOUTH_Z])
        error = np.asarray(setup.estimate_error)
        self.origin = self.true_origin + self.true_rotation @ error[:3]
        self.rotation = turned(self.true_rotation, error[3:])
        self.site = model.site('grasp_center').id
        self.hand = model.body('gripper').id
        self.wrist = model.site('wrist').id
        self.plug_site = model.site('plug_tip').id
        self.arm_limit = model.actuator_ctrlrange[:ARM_JOINTS, 1]
        self.force = model.sensor('wrist_force').adr[0]
        self.torque = model.sensor('wrist_torque').adr[0]
        self.grip_n = GRIP_N
        self.guard_n = FORCE_GUARD_N
        self.alpha = -np.expm1(-2 * np.pi * 40.0 * dt)
        self.peak_wrist_n = 0.0
        self.trace = []

        start = np.asarray(setup.start, float)
        centre = self.origin + self.rotation @ (start - [0.0, 0.0, TIP])
        q = solve_pose(model, data, centre, self.rotation, start_configuration(model))
        if q is None:
            raise SimulationError('Start pose is unreachable')
        data.qpos[:ARM_JOINTS] = q
        data.qpos[7:9] = PAD_OPENING_M - 0.004 - HALF_X
        mujoco.mj_kinematics(model, data)
        grasp = data.site_xmat[self.site].reshape(3, 3).copy()
        y, z, angle = setup.grasp_error
        address = model.joint('plug').qposadr[0]
        data.qpos[address : address + 3] = data.site_xpos[self.site] + grasp @ [0.0, y, z]
        mujoco.mju_mat2Quat(data.qpos[address + 3 : address + 7], turned(grasp, [angle, 0.0, 0.0]).ravel())
        mujoco.mj_forward(model, data)
        data.ctrl[:ARM_JOINTS] = data.qfrc_bias[:ARM_JOINTS]
        self.reference = np.r_[start, 0.0]
        self.filtered = np.zeros(6)
        self.tare = np.zeros(6)
        self.advance(self.reference, 0.30)
        self.tare = self.filtered.copy()
        self.filtered[:] = 0.0
        self.peak_wrist_n = 0.0
        self.trace.clear()

    def tip(self):
        """Position of the tip from the joint angles, if the plug sits in the middle of the fingers."""
        rotation = self.data.site_xmat[self.site].reshape(3, 3)
        return self.data.site_xpos[self.site] + TIP * rotation[:, 2], rotation

    def true_depth(self):
        return float((self.data.site_xpos[self.plug_site] - self.true_origin) @ self.true_rotation[:, 2])

    def _torque(self, target, turn):
        model, data = self.model, self.data
        tip, rotation = self.tip()
        jacobian = np.empty((6, model.nv))
        mujoco.mj_jac(model, data, jacobian[:3], jacobian[3:], tip, self.hand)
        jacobian = jacobian[:, :ARM_JOINTS]
        twist = jacobian @ data.qvel[:ARM_JOINTS]
        error = np.clip(self.rotation.T @ (target - tip), -LEAD, LEAD)
        tilt = rotation_error(rotation, turned(self.rotation, [0.0, 0.0, turn]))
        flat = self.rotation[:, :2]
        moment = TURN_STIFFNESS * tilt - (TURN_STIFFNESS - self.tilt_stiffness) * flat @ (flat.T @ tilt)
        wrench = np.r_[self.rotation @ (STIFFNESS * error) - DAMPING * twist[:3], moment - TURN_DAMPING * twist[3:]]
        drive = jacobian.T @ wrench
        drive += 0.6 * model.dof_frictionloss[:ARM_JOINTS] * np.tanh(drive / 0.15)
        command = np.clip(data.qfrc_bias[:ARM_JOINTS] + drive, -self.arm_limit, self.arm_limit)
        step = 500.0 * CONTROL_S
        return np.clip(command, data.ctrl[:ARM_JOINTS] - step, data.ctrl[:ARM_JOINTS] + step)

    def advance(self, reference, seconds=TICK_S):
        """Move to the target and simulate. Returns False if the force gets too high."""
        model, data = self.model, self.data
        begin, reference = self.reference, np.asarray(reference, float)
        steps = round(seconds / self.dt)
        for i in range(steps):
            mujoco.mj_step1(model, data)
            if i % round(CONTROL_S / self.dt) == 0:
                now = begin + (i + 1) / steps * (reference - begin)
                data.ctrl[:ARM_JOINTS] = self._torque(self.origin + self.rotation @ now[:3], now[3])
                data.ctrl[7:9] = self.grip_n
            mujoco.mj_step2(model, data)
            frame = self.rotation.T @ data.site_xmat[self.wrist].reshape(3, 3)
            # force and torque on the tool, minus the value measured at the start
            load = -np.r_[
                frame @ data.sensordata[self.force : self.force + 3],
                frame @ data.sensordata[self.torque : self.torque + 3],
            ]
            load += self.rng.normal(0.0, (0.15,) * 3 + (0.005,) * 3)
            self.filtered += self.alpha * (load - self.tare - self.filtered)
            self.peak_wrist_n = max(self.peak_wrist_n, float(np.linalg.norm(self.filtered[:3])))
            if i % round(0.005 / self.dt) == 0:
                self.trace.append([data.time, *self.observe(), self.true_depth()])
            if self.peak_wrist_n > self.guard_n:
                return False
        self.reference = reference
        if data.warning.number.any():
            raise SimulationError('MuJoCo warning during insertion')
        return True

    def observe(self):
        """Signals for the controller, in the order of OBSERVED."""
        tip, rotation = self.tip()
        position = self.rotation.T @ (tip - self.origin)
        jacobian = np.empty((3, self.model.nv))
        mujoco.mj_jac(self.model, self.data, jacobian, None, tip, self.hand)
        velocity = self.rotation.T @ (jacobian[:, :ARM_JOINTS] @ self.data.qvel[:ARM_JOINTS])
        turn = self.rotation.T @ rotation_error(self.rotation, rotation)
        return np.r_[
            position,
            turn,
            velocity,
            self.filtered,
            self.reference[:3] - position,
            2.0 * PAD_OPENING_M - self.data.qpos[7:9].sum(),
            self.reference[3] - turn[2],
        ]

    def release_and_prove(self):
        """Final check: open the gripper, move back and pull on the plug."""
        model, data = self.model, self.data
        before = self.true_depth()
        self.grip_n, self.guard_n = -2.0, np.inf
        hold = np.r_[self.observe()[:3], self.reference[3]]
        self.advance(hold, 0.30)
        self.advance(hold - [0.0, 0.0, 0.04, 0.0], 0.60)
        released = self.true_depth()
        plug = model.body('plug').id
        held, hand = (
            {model.geom(n).id for n in names} for names in (('shell', 'cam'), ('pad_left', 'pad_right', 'jaw_palm'))
        )
        clear = not any({*c.geom} & held and {*c.geom} & hand for c in data.contact if c.efc_address >= 0)
        weight = -model.opt.gravity * model.body_mass[plug]
        for i in range(round(1.1 / self.dt)):
            pull = PROOF_N * min(i * self.dt / 0.10, 1.0)
            data.xfrc_applied[plug, :3] = weight - pull * self.true_rotation[:, 2]
            mujoco.mj_step(model, data)
        if data.warning.number.any():
            raise SimulationError('MuJoCo warning during the pull')
        proven = self.true_depth()
        pin = float(data.joint('pin').qpos[0])
        return dict(
            depth_at_done_m=before,
            depth_released_m=released,
            depth_under_pull_m=proven,
            clear=clear,
            pin_travel_m=pin,
            holds=bool(clear and abs(proven - DEPTH) < 0.0015 and released - proven < 0.001),
        )
