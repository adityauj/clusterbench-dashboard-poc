"""source.py against an in-process fake S3 (moto).

No network and no real bucket: moto patches botocore, so these exercise the
real boto3 calls -- head_object, get_object, the ETag on each -- against a
bucket that lives for one test.
"""
import os

import boto3
import pytest
from botocore import UNSIGNED
from moto import mock_aws

import config
import source

BUCKET = "bench"
KEY = "exports/results.db"
URI = f"s3://{BUCKET}/{KEY}"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """A fresh cache dir and fresh module state, as in a new process, and no
    credentials or endpoint leaking in from the developer's own machine."""
    monkeypatch.setattr(config, "RESULTS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(source, "_checked", set())
    monkeypatch.setattr(source, "_last_error", {})
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
                 "AWS_PROFILE", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_S3"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


def _put(client, body):
    client.put_object(Bucket=BUCKET, Key=KEY, Body=body)


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _new_process(monkeypatch):
    monkeypatch.setattr(source, "_checked", set())
    monkeypatch.setattr(source, "_last_error", {})


def test_a_local_path_passes_through_untouched():
    assert source.local_path("/srv/data/results.db") == "/srv/data/results.db"
    assert source.refresh("/srv/data/results.db") == source.RefreshResult("unchanged")
    assert source.status("/srv/data/results.db") == source.SourceStatus(None, None)


def test_the_first_call_downloads_into_the_cache_dir(s3):
    _put(s3, b"v1")
    path = source.local_path(URI)
    assert os.path.dirname(path) == config.RESULTS_CACHE_DIR
    assert _read(path) == b"v1"
    assert source.status(URI).fetched_at.endswith(" UTC")


def test_later_calls_do_not_recheck_until_refresh(s3):
    _put(s3, b"v1")
    path = source.local_path(URI)
    _put(s3, b"v2")
    assert _read(source.local_path(URI)) == b"v1"
    assert source.refresh(URI) == source.RefreshResult("updated")
    assert _read(path) == b"v2"


def test_an_unchanged_object_is_not_downloaded_again(s3):
    _put(s3, b"v1")
    path = source.local_path(URI)
    inode = os.stat(path).st_ino
    assert source.refresh(URI) == source.RefreshResult("unchanged")
    # os.replace would have given the cache file a new inode.
    assert os.stat(path).st_ino == inode


def test_a_failed_refresh_keeps_the_copy_and_reports_it(s3):
    _put(s3, b"v1")
    path = source.local_path(URI)
    s3.delete_object(Bucket=BUCKET, Key=KEY)
    result = source.refresh(URI)
    assert result.outcome == "failed"
    assert result.message
    assert _read(path) == b"v1"
    assert source.status(URI).last_error == result.message
    _put(s3, b"v3")
    assert source.refresh(URI).outcome == "updated"
    assert source.status(URI).last_error is None


def test_no_copy_and_no_object_raises(s3):
    with pytest.raises(source.SourceError):
        source.local_path(URI)


def test_a_malformed_location_is_named():
    with pytest.raises(source.SourceError, match=r"s3://<bucket>/<key>"):
        source.local_path("s3://bucket-only")


def test_a_new_process_reuses_an_unchanged_cached_copy(s3, monkeypatch):
    _put(s3, b"v1")
    path = source.local_path(URI)
    inode = os.stat(path).st_ino
    _new_process(monkeypatch)
    assert source.local_path(URI) == path
    assert os.stat(path).st_ino == inode


def test_a_new_process_falls_back_to_the_cached_copy_when_s3_fails(s3, monkeypatch):
    _put(s3, b"v1")
    path = source.local_path(URI)
    _new_process(monkeypatch)
    s3.delete_object(Bucket=BUCKET, Key=KEY)
    assert source.local_path(URI) == path
    assert _read(path) == b"v1"
    assert source.status(URI).last_error


def test_no_credentials_means_unsigned_requests():
    client = source._client()
    assert client.meta.config.signature_version is UNSIGNED


def test_aws_endpoint_url_selects_an_s3_compatible_store(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://minio.example:9000")
    assert source._client().meta.endpoint_url == "http://minio.example:9000"
