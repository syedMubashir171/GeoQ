"""The workspace root follows GEOQ_WORKSPACE and defaults to Colab's Drive."""

from pathlib import Path

from geoq.workspace import COLAB_WORKSPACE, workspace


def test_default_is_colab_drive(monkeypatch):
    monkeypatch.delenv("GEOQ_WORKSPACE", raising=False)
    assert workspace() == Path(COLAB_WORKSPACE)


def test_environment_variable_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("GEOQ_WORKSPACE", str(tmp_path))
    assert workspace() == tmp_path
