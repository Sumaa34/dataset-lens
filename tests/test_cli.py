import pytest
from dataset_lens.cli import main


def test_inspect_cli_success(tmp_path, capsys):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("price,rooms\n100000,3\n150000,4\n", encoding="utf-8")

    exit_code = main(["inspect", "--data", str(csv_file)])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Rows: 2 | Columns: 2" in captured.out
    assert "price" in captured.out


def test_inspect_cli_missing_file(tmp_path, capsys):
    exit_code = main(["inspect", "--data", str(tmp_path / "nope.csv")])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error:" in captured.err


def test_train_cli_stub(capsys):
    exit_code = main([
        "train",
        "--data", "train.csv",
        "--target", "price",
        "--task", "regression",
    ])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "regression" in captured.out


def test_missing_command_exits():
    with pytest.raises(SystemExit):
        main([])