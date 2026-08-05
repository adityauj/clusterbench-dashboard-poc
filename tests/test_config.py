import importlib
import os

import pytest

import config


@pytest.fixture(autouse=True)
def _reset_config_module():
    yield
    os.environ.pop("RESULTS_DB_PATH", None)
    importlib.reload(config)


def test_default_path_when_env_var_unset(monkeypatch):
    monkeypatch.delenv("RESULTS_DB_PATH", raising=False)
    importlib.reload(config)
    assert config.RESULTS_DB_PATH == "results.db"


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("RESULTS_DB_PATH", "/tmp/other.db")
    importlib.reload(config)
    assert config.RESULTS_DB_PATH == "/tmp/other.db"
