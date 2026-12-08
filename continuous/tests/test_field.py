import numpy as np
import pytest

from odorsim.field import DENSITY_TO_PPM, GridGasField

H = 0.2
SHAPE = (10, 8, 6)
NF = 5
DT = 0.25
MESH = (-1.0, -1.0 + SHAPE[0] * H, 2.0, 2.0 + SHAPE[1] * H, 0.0, SHAPE[2] * H)
K = DENSITY_TO_PPM["PROPANE"]


def centres(axis):
    lo = MESH[2 * axis]
    return lo + (np.arange(SHAPE[axis]) + 0.5) * H


def linear_data(a=(0.3, -0.2, 0.5), b=0.1, c0=1.0):
    x, y, z = np.meshgrid(centres(0), centres(1), centres(2), indexing="ij")
    t = np.arange(NF) * DT
    return (c0 + a[0] * x + a[1] * y + a[2] * z)[..., None] + b * t, (a, b, c0)


def fds_to_habitat(p):
    p = np.atleast_2d(p)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def env_py_indices(field, hab):
    """env.py get_fds_indices_batch, verbatim logic."""
    x_min, x_max, y_min, y_max, z_min, z_max = MESH
    fx, fy, fz = hab[:, 0], -hab[:, 2], hab[:, 1]
    return (np.floor((fx - x_min) / H).astype(int),
            np.floor((fy - y_min) / H).astype(int),
            np.floor((fz - z_min) / H).astype(int))


def test_linear_field_is_reproduced_exactly():
    data, (a, b, c0) = linear_data()
    f = GridGasField(data, MESH, np.zeros(SHAPE, bool), DT, "PROPANE")
    rng = np.random.default_rng(0)
    lo = np.array([centres(i)[0] for i in range(3)])
    hi = np.array([centres(i)[-1] for i in range(3)])
    p = rng.uniform(lo, hi, size=(200, 3))
    t = rng.uniform(0, (NF - 1) * DT, size=200)
    ppm, valid = f.query(fds_to_habitat(p), t)
    expect = (c0 + p @ np.array(a) + b * t) * K
    assert valid.all()
    np.testing.assert_allclose(ppm, expect, rtol=1e-5)


def test_cell_centres_match_env_py_nearest_cell():
    rng = np.random.default_rng(1)
    data = rng.uniform(0, 1e-3, size=SHAPE + (NF,))
    f = GridGasField(data, MESH, np.zeros(SHAPE, bool), DT, "PROPANE")
    i, j, k = rng.integers(0, SHAPE[0], 50), rng.integers(0, SHAPE[1], 50), rng.integers(0, SHAPE[2], 50)
    p = np.stack([centres(0)[i], centres(1)[j], centres(2)[k]], axis=1)
    hab = fds_to_habitat(p)
    ei, ej, ek = env_py_indices(f, hab)
    assert (ei == i).all() and (ej == j).all() and (ek == k).all()
    for frame in range(NF):
        ppm, valid = f.query(hab, frame * DT)
        np.testing.assert_allclose(ppm, data[i, j, k, frame] * K, rtol=1e-5)


def test_solid_cells_do_not_leak_and_are_invalid():
    data = np.zeros(SHAPE + (NF,))
    solid = np.zeros(SHAPE, bool)
    solid[5, :, :] = True          # a one-cell wall
    data[5] = 1.0                  # garbage inside the wall
    data[4] = 1e-3
    f = GridGasField(data, MESH, solid, DT, "PROPANE")
    # point between the centres of cells 4 and 5 (still inside cell 4)
    x = MESH[0] + 4.9 * H
    p = np.array([[x, centres(1)[3], centres(2)[2]]])
    ppm, valid = f.query(fds_to_habitat(p), 0.5)
    assert valid[0]
    np.testing.assert_allclose(ppm[0], 1e-3 * K, rtol=1e-6)
    # inside the wall
    p[0, 0] = MESH[0] + 5.5 * H
    ppm, valid = f.query(fds_to_habitat(p), 0.5)
    assert not valid[0] and ppm[0] == 0


def test_passable_source_cell_takes_neighbour_values():
    data = np.zeros(SHAPE + (NF,))
    solid = np.zeros(SHAPE, bool)
    solid[3, 3, 0] = True
    data[..., :] = 2e-4
    f = GridGasField(data, MESH, solid, DT, "PROPANE", passable_cells=[(3, 3, 0)])
    p = np.array([[centres(0)[3], centres(1)[3], centres(2)[0]]])
    ppm, valid = f.query(fds_to_habitat(p), 0.3)
    assert valid[0]
    np.testing.assert_allclose(ppm[0], 2e-4 * K, rtol=1e-6)


def test_outside_domain_and_time_are_invalid():
    data, _ = linear_data()
    f = GridGasField(data, MESH, np.zeros(SHAPE, bool), DT, "PROPANE")
    inside = np.array([[0.0, 2.5, 0.5]])
    outside = np.array([[MESH[1] + 0.1, 2.5, 0.5]])
    _, v = f.query(fds_to_habitat(np.vstack([inside, outside])), 0.1)
    assert v.tolist() == [True, False]
    _, v = f.query(fds_to_habitat(inside), (NF - 1) * DT + 0.1)
    assert not v[0]


def test_near_boundary_is_clamped_not_extrapolated():
    data, _ = linear_data()
    f = GridGasField(data, MESH, np.zeros(SHAPE, bool), DT, "PROPANE")
    edge = np.array([[MESH[0] + 0.01, centres(1)[2], centres(2)[2]]])
    first = np.array([[centres(0)[0], centres(1)[2], centres(2)[2]]])
    a, _ = f.query(fds_to_habitat(edge), 0.0)
    b, _ = f.query(fds_to_habitat(first), 0.0)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_bounds_round_trip():
    data, _ = linear_data()
    f = GridGasField(data, MESH, np.zeros(SHAPE, bool), DT, "PROPANE")
    lo, hi = f.bounds
    corners = np.array([lo, hi])
    fds = GridGasField.habitat_to_fds(corners)
    assert np.allclose(np.sort(fds, axis=0), [[MESH[0], MESH[2], MESH[4]], [MESH[1], MESH[3], MESH[5]]])
