import pandas as pd

from src.load import exposure_files
from src.profile import common_rows


def test_exposure_files_are_found_and_sorted(tmp_path):
    for name in ["mu_0.1_agent_exposure.csv", "mu_0.007_agent_exposure.csv", "mu_1_agent_exposure.csv", "other.csv"]:
        (tmp_path / name).write_text("")
    assert exposure_files(tmp_path) == ["0.007", "0.1", "1"]


def test_common_rows_keeps_only_weeks_in_every_table():
    day = pd.to_datetime(["2024-06-06", "2024-06-13", "2024-06-20"])
    a = pd.DataFrame({"Agent": [1, 1, 1], "date": day, "exp": [1.0, 2.0, 3.0]})
    b = pd.DataFrame({"Agent": [1, 1], "date": day[1:], "exp": [5.0, 6.0]})
    out = common_rows({"0.07": a, "0.1": b})
    assert out["0.07"]["exp"].tolist() == [2.0, 3.0]
    assert out["0.1"]["exp"].tolist() == [5.0, 6.0]
