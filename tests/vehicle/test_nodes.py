"""Vehicle and Drive in a scene: finding wheels, moving the real field, tire squash, trailers."""

import numpy as np
import pytest
from carts import field_at, scene, shape
from orrunfx.core.nodegraph import GraphError
from orrunfx.vehicle import nodes as N
from orrunfx.vehicle import parts as P


def test_it_finds_and_measures_wheels_by_name_or_by_shape():
    f = shape(2.0)
    assert len(P.find_wheels(f)) == 4
    e = scene()
    v = N.train_of(field_at(e, 1, "veh"))[0].v
    assert np.allclose(v.radius, 0.35, rtol=1e-3) and np.allclose(sorted(v.shape.hub[:, 0]), [-1.3, -1.3, 1.3, 1.3], atol=1e-3)


def test_drive_moves_the_whole_field_and_squashes_the_tires():
    e = scene(speed=5.0)
    e.set_node_param("veh", "softness", 0.1)
    f = field_at(e, 40)
    info = N.driven_of(f)["vehicles"][0]
    at = np.array(info["place"])
    assert np.linalg.norm(at[:2]) > 5
    d = f.distance(np.array([[*at[:2], at[2] + 0.9]]))
    assert d[0] < -0.3  # its body is there
    x, y = np.meshgrid(np.linspace(-3, 3, 181), np.linspace(-3, 3, 181))
    under = np.c_[at[0] + x.ravel(), at[1] + y.ravel(), np.full(x.size, 0.0)]
    assert abs(f.distance(under)).min() < 1e-3 and f.distance(under).min() > -1e-3  # flat feet on the ground, none in it
    foot = (f.distance(under + [0, 0, 0.001]) < 0).sum() * (6 / 180) ** 2
    assert 4 * 0.02 < foot < 1.25 * 4 * 0.22 * 0.35  # four real patches, not lines


def test_frames_come_out_the_same_in_any_order():
    e = scene()
    a = N.driven_of(field_at(e, 30))
    N._RUNS.clear()
    field_at(e, 12)
    assert N.driven_of(field_at(e, 30)) == a


def test_keys_and_expressions_drive_it():
    e = scene()
    far = N.driven_of(field_at(e, 25))["metres"]
    e.set_keyframe("go", "speed", 1, 2.0)
    e.set_keyframe("go", "speed", 24, 4.0)
    assert N.driven_of(field_at(e, 25))["metres"] < 0.6 * far
    e.clear_animation("go", "speed")
    e.set_expression("go", "speed", "2 + 0 * F")
    assert N.driven_of(field_at(e, 25))["metres"] == pytest.approx(2.0, rel=0.02)


def test_a_trailer_hangs_on_and_the_same_cart_goes_on_twice():
    e = scene(trailer=True)
    f = field_at(e, 30)
    assert len(N.driven_of(f)["vehicles"]) == 2
    rest = field_at(e, 1, "veh")
    assert rest.bounds()[0][0] < -4  # shown behind it at rest
    # the cart itself pulls another of its kind
    from orrunfx.vehicle.nodes import Unit, _own_names, train_of

    c = train_of(field_at(e, 1, "cart"))[0]
    two = _own_names([c, Unit(c.v, c.field)])
    assert not set(two[0].field.nodes) & set(two[1].field.nodes)
    p = np.random.default_rng(1).uniform(-1.5, 1.5, (200, 3))
    assert np.allclose(two[0].field.distance(p), two[1].field.distance(p))


def test_terrain_carries_it():
    e = scene(points=((0, 0, 0), (40, 0, 0)), speed=5.0)
    e.create_node("field_box", "land", {"size": [100, 40, 2], "center": [30, 0, 1.0], "rotation": [0, -5, 0]})
    e.connect("land", "field", "go", "ground")
    a, b = (N.driven_of(field_at(e, f))["vehicles"][0]["place"][2] for f in (2, 60))
    assert b - a > 0.8


def test_clear_words_when_something_is_missing():
    e = scene()
    e.disconnect("road", "field", "go", "curve")
    with pytest.raises(GraphError, match="needs a curve"):
        field_at(e, 3)
    e.create_node("field_box", "lonely", {})
    e.create_node("vehicle", "v2", {})
    e.connect("lonely", "field", "v2", "field")
    with pytest.raises(GraphError, match="no wheels"):
        field_at(e, 1, "v2")


def test_a_squashed_tire_leaves_its_rim_alone_and_grows_wider():
    e = scene(speed=5.0)
    e.set_node_param("veh", "softness", 0.1)
    v = N.train_of(field_at(e, 1, "veh"))[0].v
    f = field_at(e, 40)
    i = N.driven_of(f)["vehicles"][0]["press"].index(max(N.driven_of(f)["vehicles"][0]["press"]))
    foot = type(f)(f.nodes, f"{v.wheels[i].tire}:tire:foot")  # upright, its middle at 0 and its axle along Y
    a = np.linspace(0, 2 * np.pi, 72)
    rim, edge = float(v.shape.rim[i]) * 0.98, v.width[i] / 2
    ring = np.c_[rim * np.cos(a), np.full(72, edge), rim * np.sin(a)]
    assert abs(foot.distance(ring)).max() < 1e-3  # the rim's side is where it was, all the way round
    low = np.array([[0.0, edge + 0.002, -(0.5 * (0.3 + rim))]])
    assert foot.distance(low)[0] < 0.0  # and the tire bulges out beside the foot


def test_a_part_with_keys_goes_on_moving_while_it_drives():
    e = scene(speed=5.0)
    e.create_node("field_box", "arm", {"size": [0.2, 0.2, 0.2], "center": [0, 0, 2.0]})
    e.connect("arm", "field", "veh_model", "b")
    e.set_keyframe("arm", "center", 1, 2.0, component="z")
    e.set_keyframe("arm", "center", 30, 3.0, component="z")
    f = field_at(e, 30)
    at = np.array(N.driven_of(f)["vehicles"][0]["place"])
    assert f.distance((at + [0, 0, 3.0])[None])[0] < 0 < f.distance((at + [0, 0, 2.0])[None])[0]


def test_other_simulations_meet_it_where_it_is():
    from orrunfx.solvers.field_collider import collider_field

    e = scene(speed=5.0)
    e.field_collider("go", name="car")
    e.scene.settings.fps = 24
    f = collider_field(e.scene, e.scene.field_colliders[0], 40, {})
    at = np.array(N.driven_of(f)["vehicles"][0]["place"])
    assert at[0] > 5 and f.distance((at + [0, 0, 0.9])[None])[0] < -0.3
