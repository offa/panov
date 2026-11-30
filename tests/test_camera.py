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

"""Unit tests for the Qt-free pinhole camera model."""

from __future__ import annotations

import pytest

from panov.camera import Camera, wrap180


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (180.0, -180.0),
        (-180.0, -180.0),
        (181.0, -179.0),
        (-181.0, 179.0),
        (360.0, 0.0),
        (-360.0, 0.0),
        (540.0, -180.0),
        (-540.0, -180.0),
        (720.5, 0.5),
    ],
)
def test_wrap180(angle: float, expected: float) -> None:
    assert wrap180(angle) == pytest.approx(expected)


def test_default_camera() -> None:
    camera = Camera()

    assert camera.yaw == 0.0
    assert camera.pitch == 0.0
    assert camera.fov == Camera.DEFAULT_FOV
    assert camera.zoom_level == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("fov", "expected"),
    [
        (1.0, Camera.MIN_FOV),
        (Camera.MIN_FOV, Camera.MIN_FOV),
        (Camera.DEFAULT_FOV, Camera.DEFAULT_FOV),
        (Camera.MAX_FOV, Camera.MAX_FOV),
        (200.0, Camera.MAX_FOV),
    ],
)
def test_constructor_clamps_fov(fov: float, expected: float) -> None:
    assert Camera(fov).fov == expected


@pytest.mark.parametrize("fov", [0.0, -1.0, -100.0])
def test_constructor_rejects_non_positive_fov(fov: float) -> None:
    with pytest.raises(ValueError, match="FOV must be positive"):
        Camera(fov)


def test_set_fov_clamps_instead_of_raising() -> None:
    camera = Camera()

    camera.set_fov(0.0)
    assert camera.fov == Camera.MIN_FOV

    camera.set_fov(1000.0)
    assert camera.fov == Camera.MAX_FOV


def test_rotate_accumulates_and_wraps_yaw() -> None:
    camera = Camera()

    camera.rotate(10.0, 20.0)
    assert camera.yaw == pytest.approx(10.0)
    assert camera.pitch == pytest.approx(20.0)

    camera.rotate(180.0, 0.0)
    assert camera.yaw == pytest.approx(-170.0)

    camera.rotate(-360.0, 0.0)
    assert camera.yaw == pytest.approx(-170.0)


def test_rotate_clamps_pitch() -> None:
    camera = Camera()

    camera.rotate(0.0, 80.0)
    assert camera.pitch == pytest.approx(80.0)

    camera.rotate(0.0, 20.0)
    assert camera.pitch == pytest.approx(90.0)

    camera.rotate(0.0, -200.0)
    assert camera.pitch == pytest.approx(-90.0)


def test_zoom_clamps_and_updates_zoom_level() -> None:
    camera = Camera()

    camera.zoom(0.5)
    assert camera.fov == pytest.approx(37.5)
    assert camera.zoom_level == pytest.approx(2.0)

    camera.zoom(0.0)
    assert camera.fov == Camera.MIN_FOV

    camera.zoom(1000.0)
    assert camera.fov == Camera.MAX_FOV


def test_reset_restores_defaults() -> None:
    camera = Camera()
    camera.rotate(45.0, 30.0)
    camera.set_fov(30.0)

    camera.reset()

    assert camera.yaw == 0.0
    assert camera.pitch == 0.0
    assert camera.fov == Camera.DEFAULT_FOV


@pytest.mark.parametrize(
    ("fov", "expected"),
    [
        (Camera.MIN_FOV, 5.0),
        (30.0, 2.5),
        (Camera.DEFAULT_FOV, 1.0),
        (Camera.MAX_FOV, 0.625),
    ],
)
def test_zoom_level(fov: float, expected: float) -> None:
    assert Camera(fov).zoom_level == pytest.approx(expected)
