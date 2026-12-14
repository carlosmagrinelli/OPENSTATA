import pandas as pd

from openstata.cli import main


def test_cli_analyzes_price_csv(tmp_path, capsys):
    path = tmp_path / "prices.csv"
    pd.DataFrame({"close": [100, 102, 101, 105]}).to_csv(path, index=False)
    assert main([str(path), "--column", "close", "--returns", "--periods-per-year", "252"]) == 0
    output = capsys.readouterr().out
    assert "volatility:" in output
    assert "max_drawdown:" in output


def test_cli_reports_missing_column(tmp_path, capsys):
    path = tmp_path / "prices.csv"
    path.write_text("close\n100\n", encoding="utf-8")
    try:
        main([str(path), "--column", "open"])
    except SystemExit as error:
        assert str(error) == "column not found: open"
    else:
        raise AssertionError("main should exit for a missing column")
