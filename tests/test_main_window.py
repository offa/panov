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

"""Unit tests for the main window's image-loading logic."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QWidget

from panov.main_window import PanovMainWindow


class FakeViewer(QWidget):
    """Minimal stand-in that records the viewer calls made by the window."""

    def __init__(self) -> None:
        super().__init__()
        self.loaded_paths: list[str] = []
        self.release_count = 0

    def load_image(self, path: str) -> None:
        self.loaded_paths.append(path)

    def release_resources(self) -> None:
        self.release_count += 1


def _make_window(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[PanovMainWindow, FakeViewer, list[str]]:
    viewer = FakeViewer()
    window = PanovMainWindow(viewer)
    directories: list[str] = []
    monkeypatch.setattr(window.dock, "set_directory", directories.append)
    return window, viewer, directories


def test_load_image_deduplicates_same_path(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, viewer, directories = _make_window(monkeypatch)
    path = tmp_path / "pano.png"
    path.write_bytes(b"")

    window.load_image(str(path))
    window.load_image(str(path))

    assert viewer.loaded_paths == [os.path.abspath(path)]
    assert directories == [str(tmp_path)]
    assert window.windowTitle() == "Panov - pano.png"
    window.close()


def test_load_image_deduplicates_relative_and_absolute_paths(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, viewer, _ = _make_window(monkeypatch)
    path = tmp_path / "pano.png"
    path.write_bytes(b"")
    monkeypatch.chdir(tmp_path)

    window.load_image("pano.png")
    window.load_image(str(path))

    assert viewer.loaded_paths == [str(path)]
    window.close()


def test_load_image_loads_different_paths(
    qapp: QApplication,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window, viewer, _ = _make_window(monkeypatch)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(b"")
    second.write_bytes(b"")

    window.load_image(str(first))
    window.load_image(str(second))

    assert viewer.loaded_paths == [
        os.path.abspath(first),
        os.path.abspath(second),
    ]
    assert window.windowTitle() == "Panov - second.png"
    window.close()
