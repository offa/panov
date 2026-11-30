# panov - A viewer for 360° equirectangular panoramas
#
# Copyright (C) 2026  offa
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

"""Unit tests for the panorama projection and sampling math."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage

from panov.render import EquirectRenderer


def _make_renderer(width: int = 8, height: int = 4) -> EquirectRenderer:
    image = QImage(width, height, QImage.Format.Format_RGB888)
    assert not image.isNull()
    image.fill(QColor(0, 0, 0))
    return EquirectRenderer(image)


def test_renderer_rejects_null_image() -> None:
    with pytest.raises(ValueError, match="null QImage"):
        EquirectRenderer(QImage())


def test_camera_rays_are_unit_length_and_cached() -> None:
    renderer = _make_renderer()

    rays = renderer._camera_rays(101, 101, 75.0)
    dx, dy, dz = rays

    assert dx.shape == dy.shape == dz.shape == (101, 101)
    np.testing.assert_allclose(np.sqrt(dx * dx + dy * dy + dz * dz), 1.0, atol=1e-5)

    # Pixel (50, 50) is the centre of a 101x101 grid.
    np.testing.assert_allclose(dx[50, 50], 0.0, atol=1e-6)
    np.testing.assert_allclose(dy[50, 50], 0.0, atol=1e-6)
    np.testing.assert_allclose(dz[50, 50], 1.0, atol=1e-6)

    assert renderer._camera_rays(101, 101, 75.0) is rays
    assert renderer._camera_rays(101, 101, 60.0) is not rays


@pytest.mark.parametrize(
    ("pitch", "yaw", "expected"),
    [
        (0.0, 0.0, (0.0, 0.0, 1.0)),
        (0.0, 90.0, (1.0, 0.0, 0.0)),
        (90.0, 0.0, (0.0, 1.0, 0.0)),
        (0.0, -90.0, (-1.0, 0.0, 0.0)),
        (-90.0, 0.0, (0.0, -1.0, 0.0)),
    ],
)
def test_rotate_rays_conventions(
    pitch: float, yaw: float, expected: tuple[float, float, float]
) -> None:
    dx = np.array([0.0])
    dy = np.array([0.0])
    dz = np.array([1.0])

    x, y, z = EquirectRenderer._rotate_rays(dx, dy, dz, pitch, yaw)

    np.testing.assert_allclose([x[0], y[0], z[0]], expected, atol=1e-6)


def test_rotate_rays_preserves_length() -> None:
    rng = np.random.default_rng(1234)
    dx, dy, dz = rng.normal(size=(3, 16))
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    dx /= norm
    dy /= norm
    dz /= norm

    x, y, z = EquirectRenderer._rotate_rays(dx, dy, dz, 37.0, -21.0)

    np.testing.assert_allclose(x * x + y * y + z * z, 1.0, atol=1e-6)


@pytest.mark.parametrize(
    ("direction", "expected"),
    [
        ((0.0, 0.0, 1.0), (4.0, 2.0)),
        ((1.0, 0.0, 0.0), (6.0, 2.0)),
        ((-1.0, 0.0, 0.0), (2.0, 2.0)),
        ((0.0, 1.0, 0.0), (4.0, 0.0)),
        ((0.0, -1.0, 0.0), (4.0, 4.0)),
        ((0.0, 0.0, -1.0), (8.0, 2.0)),
    ],
)
def test_equirectangular_coords(
    direction: tuple[float, float, float],
    expected: tuple[float, float],
) -> None:
    renderer = _make_renderer(8, 4)
    x = np.array([direction[0]])
    y = np.array([direction[1]])
    z = np.array([direction[2]])

    u, v = renderer._equirectangular_coords(x, y, z)

    assert u[0] == pytest.approx(expected[0], abs=1e-9)
    assert v[0] == pytest.approx(expected[1], abs=1e-9)


def test_sample_nearest_wraps_horizontally() -> None:
    renderer = _make_renderer(4, 3)
    src = np.zeros((3, 4, 3), dtype=np.uint8)
    src[..., 0] = np.arange(12, dtype=np.uint8).reshape(3, 4)

    u = np.array([[-1.0, 0.0, 3.9, 4.0, 7.0]])
    v = np.zeros_like(u)

    out = renderer._sample_nearest(src, u, v)

    assert out.shape == (1, 5, 3)
    expected_columns = [3, 0, 3, 0, 3]
    assert out[0, :, 0].tolist() == [
        int(src[0, column, 0]) for column in expected_columns
    ]


def test_sample_nearest_clamps_vertically() -> None:
    renderer = _make_renderer(4, 3)
    src = np.zeros((3, 4, 3), dtype=np.uint8)
    src[..., 0] = np.arange(12, dtype=np.uint8).reshape(3, 4)

    u = np.array([[1.0, 1.0]])
    v = np.array([[-5.0, 99.0]])

    out = renderer._sample_nearest(src, u, v)

    assert out[0, 0, 0] == src[0, 1, 0]
    assert out[0, 1, 0] == src[2, 1, 0]


def test_sample_nearest_treats_nan_as_zero() -> None:
    renderer = _make_renderer(4, 3)
    src = np.zeros((3, 4, 3), dtype=np.uint8)
    src[..., 0] = np.arange(12, dtype=np.uint8).reshape(3, 4)

    u = np.array([[np.nan]])
    v = np.array([[np.nan]])

    out = renderer._sample_nearest(src, u, v)

    assert out[0, 0, 0] == src[0, 0, 0]


def test_bilinear_axis_wraps_horizontally() -> None:
    coords = np.array([-0.5, 0.0, 3.5, 4.0])

    i0, i1, fraction = EquirectRenderer._bilinear_axis(coords, 4, wrap=True)

    np.testing.assert_array_equal(i0, [3, 0, 3, 0])
    np.testing.assert_array_equal(i1, [0, 1, 0, 1])
    np.testing.assert_allclose(fraction, [0.5, 0.0, 0.5, 0.0])


def test_bilinear_axis_clamps_vertically() -> None:
    coords = np.array([-1.0, 0.25, 2.5, 5.0])

    i0, i1, fraction = EquirectRenderer._bilinear_axis(coords, 4, wrap=False)

    np.testing.assert_array_equal(i0, [0, 0, 2, 3])
    np.testing.assert_array_equal(i1, [1, 1, 3, 3])
    np.testing.assert_allclose(fraction, [0.0, 0.25, 0.5, 0.0])
    # The non-wrapping path clips its input in place.
    np.testing.assert_allclose(coords, [0.0, 0.25, 2.5, 3.0])


def test_interpolate_bilinear_averages_four_neighbours() -> None:
    src = np.array(
        [
            [[0, 0, 0], [10, 10, 10]],
            [[20, 20, 20], [30, 30, 30]],
        ],
        dtype=np.uint8,
    )
    u_bounds = (np.array([[0]]), np.array([[1]]))
    v_bounds = (np.array([[0]]), np.array([[1]]))
    weights = (np.array([[0.5]]), np.array([[0.5]]))

    out = EquirectRenderer._interpolate_bilinear(src, u_bounds, v_bounds, weights)

    assert out.dtype == np.uint8
    assert out.tolist() == [[[15, 15, 15]]]


def test_interpolate_bilinear_rounds_half_up() -> None:
    src = np.array(
        [
            [[0, 0, 0], [1, 1, 1]],
            [[0, 0, 0], [1, 1, 1]],
        ],
        dtype=np.uint8,
    )
    u_bounds = (np.array([[0]]), np.array([[1]]))
    v_bounds = (np.array([[0]]), np.array([[0]]))
    weights = (np.array([[0.5]]), np.array([[0.0]]))

    out = EquirectRenderer._interpolate_bilinear(src, u_bounds, v_bounds, weights)

    assert out.tolist() == [[[1, 1, 1]]]
