import pandas as pd
import pytest

from dataset_lens.data import inspect_dataframe, load_csv


def test_load_csv_valid(tmp_path):
    csv_file = tmp_path / "valid.csv"
    csv_file.write_text("age,city,target\n25,Addis,1\n30,Adama,0\n", encoding="utf-8")

    df = load_csv(csv_file)
    assert df.shape == (2, 3)
    assert list(df.columns) == ["age", "city", "target"]


def test_load_csv_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_csv(tmp_path / "missing.csv")


def test_load_csv_wrong_extension(tmp_path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match=".csv"):
        load_csv(txt_file)


def test_load_csv_empty_file(tmp_path):
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_csv(empty_file)


def test_load_csv_headers_only(tmp_path):
    header_only = tmp_path / "headers.csv"
    header_only.write_text("col1,col2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="0 data rows"):
        load_csv(header_only)


def test_inspect_dataframe_stats_and_warnings():
    df = pd.DataFrame(
        {
            "customer_id": [1, 2, 3, 4],
            "age": [20.0, None, None, None],
            "country": ["ET", "ET", "ET", "ET"],
            "purchased": [True, False, True, False],
        }
    )

    summary = inspect_dataframe(df)
    assert summary["rows"] == 4
    assert summary["columns"] == 4
    assert summary["duplicate_rows"] == 0

    by_name = {c["name"]: c for c in summary["column_details"]}
    assert by_name["customer_id"]["kind"] == "numeric"
    assert "all_unique (possible ID)" in by_name["customer_id"]["warnings"]

    assert by_name["age"]["missing_count"] == 3
    assert by_name["age"]["missing_pct"] == 75.0
    assert "high_missing" in by_name["age"]["warnings"]

    assert "constant (zero variance)" in by_name["country"]["warnings"]
    assert by_name["purchased"]["kind"] == "categorical"