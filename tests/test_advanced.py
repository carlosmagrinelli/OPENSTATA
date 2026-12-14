import pandas as pd
import pytest

from openstata import difference_in_differences, export_table, fixed_effects, ols, render_report


def test_fixed_effects_recovers_within_coefficient():
    entity = pd.Series(["a", "a", "b", "b"])
    x = pd.Series([1.0, 2.0, 1.0, 3.0])
    y = pd.Series([4.0, 6.0, 10.0, 14.0])
    result = fixed_effects(y, pd.DataFrame({"x": x}), entity)
    assert result.params["x"] == pytest.approx(2.0)


def test_did_recovers_interaction_effect():
    treated = pd.Series([0, 0, 1, 1] * 3)
    post = pd.Series([0, 1, 0, 1] * 3)
    y = 10 + 2 * treated + 3 * post + 5 * treated * post
    result = difference_in_differences(y, treated, post)
    assert result.params["treated_post"] == pytest.approx(5.0)


def test_exports_are_reproducible(tmp_path):
    result = ols(pd.Series([1, 2, 3, 4]), pd.DataFrame({"x": [1, 2, 3, 4]}))
    csv_path = export_table(result, tmp_path / "table.csv")
    report_path = render_report({"model": result}, tmp_path / "report.md")
    assert "coefficient" in csv_path.read_text()
    assert "# openstata report" in report_path.read_text()
