"""preflight.main(): the container's start-up check."""
import duckdb
import pytest

import auth
import config
import preflight
import source
from authfixture import write_fixture


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    results = tmp_path / "data" / "results.db"
    write_fixture(results)
    monkeypatch.setattr(config, "RESULTS_DB_PATH", str(results))
    monkeypatch.setattr(config, "USERS_DB_PATH", str(tmp_path / "state" / "users.db"))
    (tmp_path / "state").mkdir()
    return tmp_path


def test_a_ready_container_passes_and_is_seeded(capsys):
    assert preflight.main() == 0
    assert "preflight: ok" in capsys.readouterr().out
    assert [u.username for u in auth.list_users()] == ["admin"]


def test_a_missing_results_database_fails(monkeypatch, env, capsys):
    monkeypatch.setattr(config, "RESULTS_DB_PATH", str(env / "nowhere" / "results.db"))
    assert preflight.main() == 1
    assert "results database not found at" in capsys.readouterr().err


def test_an_unwritable_account_store_fails(monkeypatch, env, capsys):
    monkeypatch.setattr(config, "USERS_DB_PATH", str(env / "no-such-dir" / "users.db"))
    assert preflight.main() == 1
    assert "account store" in capsys.readouterr().err


def test_a_file_without_a_results_table_fails(monkeypatch, env, capsys):
    other = env / "other.db"
    duckdb.connect(str(other)).execute("CREATE TABLE something (x INTEGER)").close()
    monkeypatch.setattr(config, "RESULTS_DB_PATH", str(other))
    assert preflight.main() == 1
    assert "unreadable" in capsys.readouterr().err


def test_an_unreachable_s3_object_fails_naming_it(monkeypatch, capsys):
    monkeypatch.setattr(config, "RESULTS_DB_PATH", "s3://bench/results.db")

    def unreachable(location):
        raise source.SourceError("NoSuchKey")

    monkeypatch.setattr(source, "local_path", unreachable)
    assert preflight.main() == 1
    assert "s3://bench/results.db: NoSuchKey" in capsys.readouterr().err
