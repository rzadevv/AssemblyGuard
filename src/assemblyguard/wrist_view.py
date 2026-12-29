"""Wrist camera that sees the plug and the socket. Units are metres and radians.

The hand frame starts where the plug tip should be, z points in the insertion direction.
"""

import mujoco
import numpy as np

from assemblyguard.arm import turned
from assemblyguard.plug_cell import TIP

SIZE = 224  # pixels
FOVY = 42.0  # degrees
CAMERA = np.array([0.0, -0.062, -0.080])  # camera position in the hand frame
AIM = np.array([0.0, 0.0, 0.016])
MOUNT = np.array([0.001] * 3 + [np.deg2rad(0.5)] * 3)  # standard deviation of the camera mounting error
FOCAL = 0.005  # relative error of the focal length
PER_CELL = 6  # pictures per cell in the training data


def looking(position, aim):
    """Camera axes in the hand frame, looking along -z."""
    back = position - aim
    back = back / np.linalg.norm(back)
    right = np.cross([0.0, 0.0, -1.0], back)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(back, right), back))


def offsets(cell):
    """True offset to the socket (x, y, z, twist), from the real plug tip and from the hand frame."""
    data = cell.data
    tip, hand = cell.tip()
    plug = data.site_xmat[cell.plug_site].reshape(3, 3)

    def twist(frame):
        relative = frame.T @ cell.true_rotation
        return np.arctan2(relative[1, 0], relative[0, 0])

    return np.array(
        [
            [*hand.T @ (cell.true_origin - data.site_xpos[cell.plug_site]), twist(plug)],
            [*hand.T @ (cell.true_origin - tip), twist(hand)],
        ]
    )


class WristCamera:
    """Camera for one cell, with random looks and a random mounting error."""

    def __init__(self, model, rng, look='plain', arm=False, bare=False, mount=1.0):
        self.model, self.rng = model, rng
        self.offset = mount * np.clip(rng.normal(size=6), -2.5, 2.5) * MOUNT
        self.fovy = FOVY * (1.0 + mount * FOCAL * np.clip(rng.normal(), -2.5, 2.5))
        for name in ('pad_left', 'pad_right', 'shell', 'cam'):
            # `bare` hides the plug
            model.geom_group[model.geom(name).id] = 3 if bare and name in ('shell', 'cam') else 1
        self.option = mujoco.MjvOption()
        self.option.geomgroup[:] = 1, 1, arm, 0, 0, 0
        self.option.sitegroup[:] = 0  # hide the markers, they would show the true position
        model.vis.quality.shadowsize, model.vis.quality.offsamples = 1024, 4
        model.vis.global_.offwidth = model.vis.global_.offheight = SIZE
        self.dress(look)
        self.renderer = mujoco.Renderer(model, SIZE, SIZE)
        self.site = model.site('grasp_center').id

    def dress(self, look):
        """Random colours, textures and light. `strange` is harder than `plain`."""
        model, rng = self.model, self.rng

        def grey(low=0.05, high=0.95):
            return np.r_[np.clip(rng.uniform(low, high) + rng.normal(0.0, 0.06, 3), 0.0, 1.0), 1.0]

        groups = [
            ['wall', 'rim', 'lead'],
            ['stop'],
            ['pedestal'],
            ['shell'],
            ['cam'],
            ['pin'],
            ['terminal'],
            ['pad'],
            ['table'],
            ['floor'],
        ]
        names = [model.geom(i).name for i in range(model.ngeom)]
        for prefixes in groups:
            colour = grey()
            for i, name in enumerate(names):
                if name.split('_')[0] in prefixes and not name.endswith('collision'):
                    model.geom_rgba[i] = colour
        if rng.random() < 0.5:  # often make the sloped entry brighter
            edge = grey()
            for i, name in enumerate(names):
                if name.startswith('lead'):
                    model.geom_rgba[i] = edge
        ground = model.texture('groundplane').id
        first, w, h, c = (
            model.tex_adr[ground],
            model.tex_width[ground],
            model.tex_height[ground],
            model.tex_nchannel[ground],
        )
        model.tex_data[first : first + w * h * c] = self.pattern(look, h, w, c).ravel()
        cloth = model.material('groundplane').id
        model.mat_texrepeat[cloth] = rng.uniform(1.0, 40.0)
        model.mat_reflectance[cloth] = 0.0
        model.mat_rgba[cloth] = 1.0
        textured = {'table'} | ({'wall', 'rim'} if rng.random() < (0.3 if look == 'plain' else 0.8) else set())
        for i, name in enumerate(names):
            if name.split('_')[0] in textured:
                model.geom_matid[i] = cloth
        strong = look == 'strange'
        direction = np.r_[rng.normal(0.0, 0.9 if strong else 0.45, 2), -1.0]
        direction /= np.linalg.norm(direction)
        model.light_pos[0], model.light_dir[0] = np.array([0.45, 0.0, 0.15]) - direction, direction
        model.light_diffuse[0] = rng.uniform(0.8, 1.3) if strong else rng.uniform(0.2, 0.9)
        model.light_specular[0] = rng.uniform(0.5, 1.0) if strong else rng.uniform(0.0, 0.4)
        model.light_castshadow[0] = strong or rng.random() < 0.7
        model.vis.headlight.ambient[:] = rng.uniform(0.06, 0.2) if strong else rng.uniform(0.1, 0.5)
        model.vis.headlight.diffuse[:] = rng.uniform(0.15, 0.4) if strong else rng.uniform(0.1, 0.5)

    def pattern(self, look, h, w, c):
        """Random texture: smooth spots for training, stripes for the harder looks."""
        rng = self.rng
        if look == 'plain':
            coarse = rng.uniform(0.0, 1.0, (rng.integers(2, 40), rng.integers(2, 40)))
            image = coarse[np.arange(h) * coarse.shape[0] // h][:, np.arange(w) * coarse.shape[1] // w]
            low, high = np.sort(rng.uniform(0.0, 1.0, 2))
            image = low + (high - low) * image
        else:
            angle, period = rng.uniform(0.0, np.pi), rng.uniform(6.0, 60.0)
            across = np.cos(angle) * np.arange(h)[:, None] + np.sin(angle) * np.arange(w)
            image = np.where(across % period < period * rng.uniform(0.2, 0.8), *rng.uniform(0.0, 1.0, 2))
        return np.repeat((255 * image).astype(np.uint8)[..., None], c, -1)

    def shoot(self, data):
        """Take one grey picture with blur and noise."""
        rng = self.rng
        rotation = data.site_xmat[self.site].reshape(3, 3)
        tip = data.site_xpos[self.site] + TIP * rotation[:, 2]
        axes = turned(looking(CAMERA, AIM), self.offset[3:])
        self.model.vis.global_.fovy = self.fovy
        self.renderer.update_scene(data, mujoco.MjvCamera(), self.option)
        position, axes = tip + rotation @ (CAMERA + self.offset[:3]), rotation @ axes
        near, half = 0.01, 0.01 * np.tan(np.deg2rad(self.fovy) / 2.0)
        for camera in self.renderer.scene.camera:
            camera.pos, camera.forward, camera.up = position, -axes[:, 2], axes[:, 1]
            camera.frustum_near, camera.frustum_far = near, 5.0
            camera.frustum_bottom, camera.frustum_top, camera.frustum_center, camera.frustum_width = (
                -half,
                half,
                0.0,
                half,
            )
        grey = self.renderer.render().astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32) / 255.0
        grey = np.clip(grey * rng.uniform(0.7, 1.4) + rng.uniform(-0.08, 0.08), 0.0, 1.0) ** rng.uniform(0.7, 1.4)
        weight = rng.uniform(0.0, 0.25)
        for axis in (0, 1):
            grey = (1.0 - 2.0 * weight) * grey + weight * (np.roll(grey, 1, axis) + np.roll(grey, -1, axis))
        return (255.0 * np.clip(grey + rng.normal(0.0, rng.uniform(0.002, 0.03), grey.shape), 0.0, 1.0)).astype(
            np.uint8
        )

    def close(self):
        self.renderer.close()
