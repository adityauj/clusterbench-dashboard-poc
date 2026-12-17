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


def test_account_settings_have_their_documented_defaults(monkeypatch):
    for name in ("USERS_DB_PATH", "ADMIN_INITIAL_PASSWORD", "SESSION_TTL_HOURS"):
        monkeypatch.delenv(name, raising=False)
    importlib.reload(config)
    assert config.USERS_DB_PATH == "users.db"
    assert config.ADMIN_INITIAL_PASSWORD == "Admin123"
    assert config.SESSION_TTL_HOURS == 8.0


def test_account_settings_read_the_environment(monkeypatch):
    monkeypatch.setenv("USERS_DB_PATH", "/state/users.db")
    monkeypatch.setenv("ADMIN_INITIAL_PASSWORD", "Something-long")
    monkeypatch.setenv("SESSION_TTL_HOURS", "0.5")
    importlib.reload(config)
    assert config.USERS_DB_PATH == "/state/users.db"
    assert config.ADMIN_INITIAL_PASSWORD == "Something-long"
    assert config.SESSION_TTL_HOURS == 0.5
