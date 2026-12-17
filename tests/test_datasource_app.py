"""AppTest coverage for the data-source checks in app.py and the Refresh
button's re-fetch. Signed in, against a generated results.db; S3 is replaced
by stubs on source.py, whose own behaviour test_source.py covers."""
import pytest
from streamlit.testing.v1 import AppTest

import db
import source
from authfixture import ready_admin, sign_in, use_fixture_results, use_temp_store

S3 = "s3://bench/results.db"


@pytest.fixture(autouse=True)
def results(monkeypatch, tmp_path):
    use_temp_store(monkeypatch, tmp_path)
    return use_fixture_results(monkeypatch, tmp_path)


def _app():
    at = sign_in(AppTest.from_file("../app.py"), ready_admin())
    at.run(timeout=30)
    assert not at.exception
    return at


def test_a_missing_local_database_is_named(monkeypatch, tmp_path):
    missing = str(tmp_path / "nowhere" / "results.db")
    monkeypatch.setattr(db, "RESULTS_DB_PATH", missing)
    at = _app()
    assert [e.value for e in at.error] == [
        f"Results database not found at {missing}. "
        "In a container, mount its directory at /data."
    ]
    assert [t.value for t in at.title] == []


def test_an_unreachable_s3_object_is_named(monkeypatch):
    monkeypatch.setattr(db, "RESULTS_DB_PATH", S3)

    def unreachable(location):
        raise source.SourceError("NoSuchKey")

    monkeypatch.setattr(source, "local_path", unreachable)
    at = _app()
    assert [e.value for e in at.error] == [
        f"Could not load the results database from {S3}: NoSuchKey"
    ]
    assert [t.value for t in at.title] == []


def test_a_failed_refresh_warns_and_keeps_the_pages(monkeypatch, results):
    monkeypatch.setattr(db, "RESULTS_DB_PATH", S3)
    monkeypatch.setattr(source, "local_path", lambda location: str(results))
    monkeypatch.setattr(
        source, "status",
        lambda location: source.SourceStatus("2026-12-17 10:00:00 UTC", "timeout"),
    )
    at = _app()
    assert ("Refresh failed: timeout. Showing data fetched 2026-12-17 10:00:00 UTC."
            in [w.value for w in at.warning])
    assert [t.value for t in at.title] == ["Histograms"]


def test_refresh_refetches_the_configured_location(monkeypatch):
    calls = []

    def record(location):
        calls.append(location)
        return source.RefreshResult("unchanged")

    monkeypatch.setattr(source, "refresh", record)
    at = AppTest.from_file("../views/histograms.py")
    at.run(timeout=30)
    at.button(key="filter_refresh").click().run(timeout=30)
    assert not at.exception
    assert calls == [db.RESULTS_DB_PATH]
