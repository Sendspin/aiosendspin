"""The models package surfaces every model submodule."""

from __future__ import annotations

from aiosendspin import models


def test_all_model_submodules_are_exported() -> None:
    """The color module is exported like its siblings."""
    assert "color" in models.__all__
    assert hasattr(models, "color")
