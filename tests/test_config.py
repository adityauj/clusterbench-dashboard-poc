import importlib
import os
import tempfile

import pytest

import config


@pytest.fixture(autouse=True)
def _reset_config_module():
    yield
    for name in ("RESULTS_DB_PATH", "RESULTS_CACHE_DIR", "USERS_DB_PATH",
                 "ADMIN_INITIAL_PASSWORD", "SESSION_TTL_HOURS"):
        os.environ.pop(name, None)
    importlib.reload(config)


def test_default_path_when_env_var_unset(monkeypatch):
    monkeypatch.delenv("RESULTS_DB_PATH", raising=False)
    importlib.reload(config)
    assert config.RESULTS_DB_PATH == "results.db"


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("RESULTS_DB_PATH", "/tmp/other.db")
    importlib.reload(config)
    assert config.RESULTS_DB_PATH == "/tmp/other.db"


def test_cache_dir_defaults_to_the_system_temp_dir(monkeypatch):
    monkeypatch.delenv("RESULTS_CACHE_DIR", raising=False)
    importlib.reload(config)
    assert config.RESULTS_CACHE_DIR == tempfile.gettempdir()


def test_cache_dir_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv("RESULTS_CACHE_DIR", "/scratch/cache")
    importlib.reload(config)
    assert config.RESULTS_CACHE_DIR == "/scratch/cache"
