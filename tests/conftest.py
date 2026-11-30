"""Test-suite configuration.

Loaded by pytest before the test modules in this directory are imported,
so it runs ahead of the first PySide6 import / QApplication construction.

Runs the Qt widget tests on the offscreen platform so they work in
headless environments (CI, containers) without a display server.
"""

import os
import sys
from collections.abc import Iterator

import pytest
from PySide6.QtWidgets import QApplication

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    """Shared QApplication for tests that construct widgets."""
    application = QApplication.instance() or QApplication(sys.argv[:1])
    yield application
