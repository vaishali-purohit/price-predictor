import os
import zipfile

import pandas as pd
import pytest

from src.ingest_data import DataIngestorFactory, ZipDataIngestor


@pytest.fixture
def zip_with_csv(tmp_path):
    csv_path = tmp_path / "data.csv"
    pd.DataFrame({"a": [1, 2], "b": [3, 4]}).to_csv(csv_path, index=False)

    zip_path = tmp_path / "archive.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(csv_path, arcname="data.csv")

    return zip_path


def test_factory_returns_zip_ingestor_for_zip_extension():
    ingestor = DataIngestorFactory.get_data_ingestor(".zip")
    assert isinstance(ingestor, ZipDataIngestor)


def test_factory_raises_for_unsupported_extension():
    with pytest.raises(ValueError):
        DataIngestorFactory.get_data_ingestor(".parquet")


def test_ingest_rejects_non_zip_path():
    ingestor = ZipDataIngestor()
    with pytest.raises(ValueError):
        ingestor.ingest("not_a_zip.csv")


def test_ingest_extracts_and_reads_csv(zip_with_csv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ingestor = ZipDataIngestor()

    df = ingestor.ingest(str(zip_with_csv))

    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_ingest_raises_when_no_csv_in_zip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    zip_path = tmp_path / "empty.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("readme.txt", "no csv here")

    ingestor = ZipDataIngestor()
    with pytest.raises(FileNotFoundError):
        ingestor.ingest(str(zip_path))


def test_ingest_raises_when_multiple_csvs_in_zip(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    zip_path = tmp_path / "multi.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("one.csv", "a,b\n1,2\n")
        zf.writestr("two.csv", "a,b\n3,4\n")

    ingestor = ZipDataIngestor()
    with pytest.raises(ValueError):
        ingestor.ingest(str(zip_path))


def test_ingest_rejects_zip_slip_path_traversal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    zip_path = tmp_path / "malicious.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        # ZipInfo lets us write an entry whose name escapes the extract dir,
        # bypassing zipfile's own path normalization for this test.
        zf.writestr(zipfile.ZipInfo("../../evil.csv"), "a,b\n1,2\n")

    ingestor = ZipDataIngestor()
    with pytest.raises(ValueError, match="Illegal zip entry"):
        ingestor.ingest(str(zip_path))
