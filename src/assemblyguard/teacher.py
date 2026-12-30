"""Scripted insertion. It gets the same signals as the policy."""

from dataclasses import dataclass

import numpy as np

from assemblyguard.plug_cell import DEPTH, STIFFNESS, TURN_STIFFNESS


@dataclass(frozen=True)
class Motion:
    """Parameters of the script that can be tuned."""

    reach: float = 0.003  # maximum search radius
    speed: float = 1.0  # search speed, 1 is 12 mm/s
    catch: float = 0.0015  # this much deeper than the first contact counts as inside
    descend_n: float = 10.0
    search_n: float = 6.0
    press_n: float = 8.0  # added to the measured force
    press_limit_n: float = 30.0
    seated_n: float = 22.0
    twist_gain: float = 0.5
    twist_limit: float = 0.09
    scatter: float = 0.0008  # random shift of the next try
    patience: int = 80  # maximum ticks of one search


WIDE = Motion(reach=0.0055, speed=11 / 6, catch=0.0008)
# numbers for the patient script
SHALLOW = 0.004
TURNING = np.deg2rad(0.04)  # slower than this per tick counts as not turning
LONGEST_TURN = 60  # ticks
SEATED = DEPTH - 0.0016  # depth from the first contact that counts as seated


class Teacher:
    """Scripted insertion: approach, descend, search, press, and lift to try again.

    `wide` searches a larger area and tries again from the place where the plug dropped in.
    `twist` turns the plug to reduce the measured torque.
    `patient` waits while the plug still turns, and measures the depth from the first contact.
    """

    def __init__(self, seed, wide=False, twist=False, patient=False, motion=None):
        self.wide, self.twist, self.patient = wide, twist, patient
        self.motion = motion or (WIDE if wide else Motion())
        self.centre = np.zeros(2)
        self.rng = np.random.default_rng([seed, 2])
        self.phase = 'approach'
        self.ticks = 0
        self.seated = 0
        self.stuck = 0
        self.turned = 0
        self.surface = None  # height of the first contact

    def enter(self, phase):
        self.phase, self.ticks = phase, 0

    def act(self, observed, reference):
        """Return the next target and if the plug is seated."""
        position, push = observed[:3], -observed[11]
        motion = self.motion
        target = reference.copy()
        self.ticks += 1
        relief = np.clip(
            reference[3] + motion.twist_gain * observed[14] / TURN_STIFFNESS, -motion.twist_limit, motion.twist_limit
        )
        if self.patient and self.phase in ('descend', 'search') and push > 3.0:
            self.surface = position[2] if self.surface is None else min(self.surface, position[2])
        if self.phase == 'approach':
            goal = np.array([0.0, 0.0, -0.006])  # above the socket
            step = goal - reference[:3]
            if np.linalg.norm(goal - position) > 0.004:
                target[:3] += step * min(1.0, 0.003 / max(np.linalg.norm(step), 1e-9))
            else:  # correct the small error from joint friction
                target[:3] += 0.3 * (goal - position)
            if np.linalg.norm(goal - position) < 0.0008:
                self.enter('descend')
        elif self.phase == 'descend':
            # this limits the contact force
            target[2] = position[2] + motion.descend_n / STIFFNESS[2]
            if position[2] > 0.0030:
                self.enter('press')
            elif push > 4.0:
                self.contact = position.copy()
                self.angle = self.rng.uniform(0.0, 2 * np.pi)
                self.enter('search')
        elif self.phase == 'search':
            radius = min(0.0004 + 0.0008 * self.ticks * 0.05 * motion.speed, motion.reach)
            self.angle += 0.0006 * motion.speed / radius
            target[:2] = self.contact[:2] + radius * np.array([np.cos(self.angle), np.sin(self.angle)])
            target[2] = position[2] + motion.search_n / STIFFNESS[2]
            if position[2] > self.contact[2] + motion.catch:
                if self.wide:
                    self.centre = position[:2].copy()
                self.enter('press')
            elif self.ticks > motion.patience:
                self.enter('lift')
        elif self.phase == 'lift':
            target = np.array([*self.centre + self.rng.normal(0.0, motion.scatter, 2), -0.004, 0.0])
            if self.ticks > 8:
                self.enter('descend')
        elif self.phase == 'press':
            if self.ticks == 1:
                self.seated = self.stuck = self.turned = 0
            target[:2] = 0.5 * reference[:2] + 0.5 * position[:2]
            target[2] = position[2] + min(max(push, 0.0) + motion.press_n, motion.press_limit_n) / STIFFNESS[2]
            deep = position[2] > DEPTH - 0.0025
            turning = False
            if self.surface is not None:
                depth = position[2] - self.surface
                deep = depth > SEATED
                turning = depth < SHALLOW and TURNING < abs(relief - reference[3]) and abs(relief) < motion.twist_limit
                turning = turning and self.turned < LONGEST_TURN
                self.turned += turning
            loaded = push > motion.seated_n and abs(observed[8]) < 0.002
            self.seated = self.seated + 1 if loaded and deep else 0
            self.stuck = (self.stuck if turning else self.stuck + 1) if loaded and not deep else 0
            if self.stuck > 10:
                self.enter('lift')
        inside = self.phase == 'press' or self.phase == 'search' and position[2] > self.contact[2] + 0.0004
        if self.twist and inside:
            target[3] = relief
        return target, self.seated >= 4
