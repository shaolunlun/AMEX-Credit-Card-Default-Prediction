"""Dashboard tests: the data layer, and a headless run of the whole Streamlit app.

Both need the pipeline outputs (gitignored data), so they are skipped when those are missing.
"""

import pytest

from amex import dashboard as dash
from amex.config import ROOT, path

needs_data = pytest.mark.skipif(bool(dash.missing_files()), reason="pipeline outputs not built")


@needs_data
def test_drivers_add_up_to_the_customers_probability():
    cust = dash.customers()
    for cid in cust.groupby("group").customer_ID.first():
        d, parts = dash.drivers(cid)
        row = cust.set_index("customer_ID").loc[cid]
        assert len(d) == 10
        assert parts["p_default_real"] == pytest.approx(row.p_default_real, rel=1e-6)


@needs_data
def test_threshold_summary_matches_phase4_test_results():
    import pandas as pd

    y, p = dash.predictions("test")
    curve = dash.threshold_table(y, p, 10, 1)
    s = dash.threshold_summary(curve, dash.chosen_threshold(), 10, 1)
    phase4 = pd.read_csv(path("reports_dir") / "test_results.csv", index_col=0).loc["lgbm"]
    assert s["recall"] == pytest.approx(phase4.recall, abs=1e-5)
    assert s["cost"] == pytest.approx(phase4.cost_per_1000, abs=1e-3)


@needs_data
def test_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 4
    # Move the threshold slider and switch to validation: the page must still render.
    opts = dash.threshold_options(dash.chosen_threshold())
    at.select_slider[0].set_value(opts[-20]).run()
    at.radio[1].set_value("valid").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Customers flagged" == m.label for m in at.metric)
