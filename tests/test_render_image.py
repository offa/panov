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

"""Unit tests for QImage to NumPy conversion."""

from __future__ import annotations

import gc

import numpy as np
import pytest
from PySide6.QtGui import QColor, QImage

from panov.render import qimage_to_array


def _filled(
    width: int,
    height: int,
    color: QColor,
    image_format: QImage.Format = QImage.Format.Format_RGB888,
) -> QImage:
    image = QImage(width, height, image_format)
    assert not image.isNull()
    image.fill(color)
    return image


def test_null_qimage_raises() -> None:
    with pytest.raises(ValueError, match="null QImage"):
        qimage_to_array(QImage())


@pytest.mark.parametrize(("width", "height"), [(3, 2), (5, 3), (7, 2)])
def test_rgb888_returns_owned_rgb_array(width: int, height: int) -> None:
    image = _filled(width, height, QColor(10, 20, 30))

    array = qimage_to_array(image)

    assert array.shape == (height, width, 3)
    assert array.dtype == np.uint8
    assert array.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(
        array, np.full((height, width, 3), (10, 20, 30), dtype=np.uint8)
    )


def test_argb32_drops_alpha() -> None:
    image = _filled(2, 2, QColor(10, 20, 30, 40), QImage.Format.Format_ARGB32)

    array = qimage_to_array(image)

    np.testing.assert_array_equal(
        array, np.full((2, 2, 3), (10, 20, 30), dtype=np.uint8)
    )


def test_result_does_not_alias_source_image() -> None:
    image = _filled(4, 4, QColor(1, 2, 3))
    array = qimage_to_array(image)

    # Mutating the QImage must not change the returned array.  This is the
    # regression test for the constBits()/frombuffer lifetime bug.
    image.fill(QColor(9, 9, 9))

    np.testing.assert_array_equal(array, np.full((4, 4, 3), (1, 2, 3), dtype=np.uint8))


def test_result_survives_source_gc() -> None:
    image = _filled(4, 4, QColor(5, 6, 7))
    array = qimage_to_array(image)

    del image
    gc.collect()

    assert array[0, 0].tolist() == [5, 6, 7]
