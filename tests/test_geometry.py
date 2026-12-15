import numpy as np
from mri_twin.geometry import Scanner, ReceiveArray


def test_default_geometry():
    s = Scanner()
    assert s.b0_t == 3.
    assert np.isclose(s.larmor_mhz, 127.73243676)
    assert s.phantom.radius_m == .08
    assert len(s.receive.loops()) == 16


def test_array_symmetry_and_loop_geometry():
    array = ReceiveArray()
    loops = array.loops()
    centers = np.array([loop.center_m for loop in loops])
    normals = np.array([loop.normal for loop in loops])
    assert np.allclose(np.linalg.norm(centers[:, :2], axis=1), array.ring_radius_m)
    assert np.allclose(centers.mean(axis=0), 0)
    assert np.allclose(normals, -centers / array.ring_radius_m)
    distances = np.linalg.norm(centers - np.roll(centers, 1, axis=0), axis=1)
    assert np.allclose(distances, 2*array.ring_radius_m*np.sin(np.pi/16))
    for loop in loops:
        p = loop.points_m()
        delta = p - loop.center_m
        assert np.allclose(np.linalg.norm(delta, axis=1), loop.radius_m)
        assert np.allclose(delta @ loop.normal, 0)
        assert np.array_equal(p[0], p[-1])


def test_sphere_mask():
    s = Scanner()
    assert s.phantom.contains([[0, 0, 0], [.08, 0, 0], [0, 0, .081]]).tolist() == [True, True, False]
