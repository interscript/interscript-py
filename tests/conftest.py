from __future__ import annotations

from pathlib import Path

import pytest

from tests.isc_fixtures import write_corpus


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A map corpus in the release layout, with a dependency, a library, a
    legacy map and a cycle (``tests/isc_fixtures.py``)."""
    return write_corpus(tmp_path)
