import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from passos import monitoring  # noqa: E402


def test_psi_is_zero_for_same_distribution_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = pd.Series(rng.normal(7, 1, 2000))
    assert monitoring.psi(ref, ref) < 0.01
    assert monitoring.psi(ref, pd.Series(rng.normal(7, 1, 2000))) < monitoring.PSI_ALERT
    assert monitoring.psi(ref, pd.Series(rng.normal(8, 1, 2000))) > monitoring.PSI_CRITICAL


def test_psi_status_bands():
    assert [monitoring.psi_status(v) for v in (0.05, 0.15, 0.4, float("nan"))] == ["ok", "alerta", "critico", "sem_dados"]


def test_drift_report_has_one_row_per_column():
    ref = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [5.0, 6, 7, 8]})
    rep = monitoring.drift_report(ref, ref, ["a", "b"])
    assert rep["metrica"].tolist() == ["psi_a", "psi_b"] and (rep["status"] == "ok").all()
