"""Regression checks for the geometry actually compiled by MuJoCo.

Use python3 drink_geometry/test_models.py. Set MUJOCO_GL=egl or osmesa to
also render both camera frames and compare the pixels in a fixed pose.
"""
import copy
import os
from pathlib import Path
import unittest

os.environ.setdefault("MUJOCO_GL", "disable")
import mujoco as mj
import numpy as np
from measure_profiles import DRINK_GEOM, DRINK_INSET, DRINK_SPECS, evaluate, mesh, pad_support

PANDA = Path(__file__).resolve().parents[1]
THETA = np.deg2rad(np.arange(0., 360., 2.5))
NORMALS = np.column_stack((np.cos(THETA), np.sin(THETA)))


def contact_ids(model, body):
    return np.flatnonzero((model.geom_bodyid == model.body(body).id)
                          & ((model.geom_contype > 0) | (model.geom_conaffinity > 0)))


class DrinkGeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.new = (mj.MjModel.from_xml_path(str(PANDA / p))
                            for p in ("supermarket_panda.xml", "supermarket_panda_v2.xml"))

    def test_preserved_scene(self):
        self.assertEqual(self.old.opt.timestep, self.new.opt.timestep)
        for attr in ("qpos0", "body_mass", "body_inertia", "body_ipos", "body_iquat",
                     "jnt_range", "actuator_gainprm", "cam_pos", "cam_bodyid", "sensor_type"):
            np.testing.assert_array_equal(getattr(self.old, attr), getattr(self.new, attr))
        for name in ("wrist_cam_bracket", "wrist_cam_body", "wrist_cam_face"):
            for attr in ("pos", "quat", "size"):
                np.testing.assert_array_equal(getattr(self.old.geom(name), attr),
                                              getattr(self.new.geom(name), attr))
        for name, *_ in DRINK_SPECS:
            old = contact_ids(self.old, name)
            new = contact_ids(self.new, name)
            for attr in ("geom_friction", "geom_condim", "geom_contype", "geom_conaffinity",
                         "geom_priority", "geom_solimp", "geom_solref", "geom_margin", "geom_gap"):
                for m, gids in ((self.old, old), (self.new, new)):
                    self.assertTrue(np.all(getattr(m, attr)[gids] == getattr(self.old, attr)[old[0]]))
            def visual(model):
                bid = model.body(name).id
                gid, = set(np.flatnonzero(model.geom_bodyid == bid)) - set(contact_ids(model, name))
                return mesh(model, gid, False)
            for x, y in zip(visual(self.old), visual(self.new)):
                np.testing.assert_array_equal(x, y)

    def test_wrist_view_a(self):
        for name in ("quat", "fovy"):
            np.testing.assert_array_equal(getattr(self.old.camera("global_cam"), name),
                                          getattr(self.new.camera("global_cam"), name))
        cam = self.new.camera("wrist_cam")
        np.testing.assert_array_equal(cam.pos, [.054, 0., .052])
        self.assertEqual(self.old.camera("wrist_cam").fovy[0], 65.)
        self.assertEqual(cam.fovy[0], 75.)
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, cam.quat)
        rot = rot.reshape(3, 3)
        angle = np.deg2rad(37.)
        np.testing.assert_allclose(-rot[:, 2], [-np.sin(angle), 0., np.cos(angle)], atol=1e-10)
        # At the collector's 256 x 256 resolution, the TCP should be within a pixel of centre.
        p = (self.new.site("link_tcp").pos - cam.pos) @ rot
        self.assertLess(p[2], 0.)
        xy = p[:2] * (128. / np.tan(np.deg2rad(cam.fovy[0] / 2)) / -p[2])
        self.assertLess(np.linalg.norm(xy), 1.)

    def test_profile_limits_mm(self):
        for name, *_ in DRINK_SPECS:
            with self.subTest(product=name):
                r = evaluate(self.new, name, .1, NORMALS)
                self.assertEqual(r["collision"]["gaps_mm"], [])
                self.assertLess(r["full"]["p95_mm"], .20)
                self.assertLess(r["grasp"]["p95_mm"], .20)
                for pose in ("pad_standing", "pad_lying"):
                    self.assertLess(r[pose]["p95_mm"], .10)

    def test_pad_contact_bracket(self):
        # Probe the actual 3D hulls at +/-10 microns about first contact.
        m = self.new
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        pad = m.geom("left_finger_pad").id
        x, y, z = m.geom_size[pad] * 1000
        normals = NORMALS[::6]
        axis = np.array([0., 0., 1.])
        for name, *_ in DRINK_SPECS:
            bid = m.body(name).id
            ids = contact_ids(m, name)
            col = [mesh(m, gid, True) for gid in ids]
            grasp = (DRINK_GEOM[name][1] - DRINK_INSET[name]) * 1000
            rot = d.xmat[bid].reshape(3, 3)
            for axial, lateral, offset in ((z, x, 0.), (x, z, -1.)):
                limits = pad_support(col, normals, grasp, axial, lateral, offset)
                for normal, (dist, _) in zip(normals, limits):
                    tangent = np.array([-normal[1], normal[0], 0.])
                    n = np.r_[normal, 0.]
                    basis = (axis, n, tangent) if offset else (-tangent, n, axis)
                    d.geom_xmat[pad] = (rot @ np.column_stack(basis)).ravel()
                    for delta in (-.01, .01):
                        center = axis*grasp + tangent*offset + n*(dist + y + delta)
                        d.geom_xpos[pad] = d.xpos[bid] + .001*(rot @ center)
                        gap = min(mj.mj_geomDistance(m, d, pad, int(i), .001, None) for i in ids)
                        self.assertGreater(delta*gap, 0., (name, normal, offset, delta, gap))

    @unittest.skipIf(os.environ["MUJOCO_GL"] == "disable", "Needs an offscreen renderer")
    def test_camera_pixels(self):
        def render(m):
            d = mj.MjData(m)
            mj.mj_forward(m, d)
            with mj.Renderer(m, height=256, width=256) as camera:
                for name in ("global_cam", "wrist_cam"):
                    camera.update_scene(d, camera=name)
                    yield camera.render().copy()
        old_global, old_wrist = render(self.old)
        new_global, new_wrist = render(self.new)
        np.testing.assert_array_equal(old_global, new_global)
        self.assertFalse(np.array_equal(old_wrist, new_wrist))
        # With matching optics, both scenes must still render identical objects.
        reference = copy.copy(self.old)
        for attr in ("quat", "fovy"):
            getattr(reference.camera("wrist_cam"), attr)[:] = getattr(self.new.camera("wrist_cam"), attr)
        _, reference_wrist = render(reference)
        np.testing.assert_array_equal(reference_wrist, new_wrist)


if __name__ == "__main__":
    unittest.main(verbosity=2)
