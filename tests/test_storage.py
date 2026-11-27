"""Object-storage upload/download round trip against a MOCK S3 server (no internet, no real bucket)."""
import boto3
import pytest

moto = pytest.importorskip("moto")


@pytest.fixture()
def mock_bucket(monkeypatch):
    monkeypatch.setenv("STORAGE_ENDPOINT_URL", "")
    monkeypatch.setenv("STORAGE_BUCKET", "test-bucket")
    monkeypatch.setenv("STORAGE_ACCESS_KEY", "testing")
    monkeypatch.setenv("STORAGE_SECRET_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with moto.mock_aws():
        boto3.client("s3", region_name="us-east-1").create_bucket(Bucket="test-bucket")
        yield


def test_upload_download_roundtrip(mock_bucket, tmp_path):
    from src.data import storage
    src_file = tmp_path / "in.csv"
    src_file.write_text("a,b\n1,2\n")
    uri = storage.upload_file(src_file, "raw/test/in.csv")
    assert uri == "s3://test-bucket/raw/test/in.csv"
    out = storage.download_file("raw/test/in.csv", tmp_path / "out" / "copy.csv")
    assert out.read_text() == "a,b\n1,2\n"
    assert storage.check_connection()


def test_missing_configuration_raises(monkeypatch):
    from src.data import storage
    for var in ["STORAGE_BUCKET", "DAGSHUB_REPO", "STORAGE_ACCESS_KEY", "DAGSHUB_TOKEN"]:
        monkeypatch.setenv(var, "")
    with pytest.raises(RuntimeError):
        storage.storage_settings()
