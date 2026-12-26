# SPDX-License-Identifier: GPL-3.0-or-later
"""The numpy skin sheet and its package round trip."""

import numpy as np
from orrunfx_package_check import validate_path
from pxr import Usd

from orrunfx.character.core import conventions as C
from orrunfx.character.core.muscles import triangles
from orrunfx.character.core.package import publish, read_character
from orrunfx.character.core.sheet import seed_sheet
from orrunfx.character.core.stub import stub_arm


def _arm_with_sheet():
    ch = stub_arm(rings=41, segments=24)
    ch.sheet = seed_sheet(ch.body.points, triangles(ch.body), 0.006, ch.body.joint_indices, ch.body.joint_weights)
    return ch


def test_sheet_is_faceless_and_symmetric():
    sheet = _arm_with_sheet().sheet
    assert sheet.edges.shape[1] == 2 and (sheet.edges[:, 0] < sheet.edges[:, 1]).all()
    assert len(np.unique(sheet.edges, axis=0)) == len(sheet.edges)
    assert np.allclose(sheet.joint_weights.sum(1), 1)


def test_sheet_package_round_trip_and_validation(tmp_path):
    ch = _arm_with_sheet()
    sheet = ch.sheet
    sheet.fat_depth = np.full(len(sheet), 0.006)
    pub = publish(ch, tmp_path, note="sheet")
    errors = [i for i in validate_path(pub.path) if i.severity == "error"]
    assert not errors, errors
    stage = Usd.Stage.Open(str(pub.path))
    assert stage.GetDefaultPrim().GetAttribute(f"{C.NS}:formatVersion").Get() == "0.2"
    back = read_character(pub.path).sheet
    assert np.allclose(back.rest, sheet.rest, atol=1e-6) and np.array_equal(back.edges, sheet.edges)
    assert np.allclose(back.fat_depth, 0.006)


def test_validator_catches_bad_sheet_weights(tmp_path):
    ch = _arm_with_sheet()
    ch.sheet.joint_weights[0] *= 2
    pub = publish(ch, tmp_path)
    codes = {i.code for i in validate_path(pub.path) if i.severity == "error"}
    assert "sheet_weights" in codes


class _Sphere:
    """A field whose outer surface is a sphere of radius 0.1 m."""

    def sdf(self, p):
        return np.linalg.norm(p, axis=1) - 0.1

    def gradient(self, p):
        return p / np.linalg.norm(p, axis=1, keepdims=True)

    def project(self, p):
        return 0.1 * self.gradient(p)


def test_seed_sheet_can_rest_on_the_field_surface():
    # an octahedron-ish mesh 6 mm outside the field, like the neck fit residual
    pts = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float) * 0.106
    tris = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    on_mesh = seed_sheet(pts, tris, 0.01)
    assert np.abs(_Sphere().sdf(on_mesh.rest)).max() > 0.02  # flat faces sit inside, corners outside
    on_field = seed_sheet(pts, tris, 0.01, field=_Sphere(), max_move=0.05)
    assert np.abs(_Sphere().sdf(on_field.rest)).max() < 1e-9
    assert np.allclose(on_field.rest_normals, _Sphere().gradient(on_field.rest))
    part = seed_sheet(pts, tris, 0.01, field=_Sphere(), max_move=0.01)  # beyond max_move: left on the mesh
    far = np.abs(_Sphere().sdf(on_mesh.rest)) >= 0.01
    assert far.any() and np.allclose(part.rest[far], on_mesh.rest[far])
