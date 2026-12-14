"""Count stroke participants at each relative event time.

Reads the longitudinal cognition panel and estimable group-time cells.
Writes event_time_support.csv for the primary event study.
"""

import pandas as pd

from common import ROOT, save

COHORT_YEARS = {2: 2013, 3: 2015, 4: 2018}
EVENT_TIMES = range(-3, 3)
LONGITUDINAL_CACHE = ROOT / "cache/longitudinal"


def event_time_counts(panel, cells):
    in_study = panel.longitudinal_eligible & panel.cog.notna() & panel.g.isin(COHORT_YEARS)
    treated = panel.loc[in_study, ["ID", "g", "wave"]]
    if treated.duplicated(["ID", "wave"]).any():
        raise ValueError("A participant has multiple observations at one survey wave")
    estimable = treated.merge(cells, on=["g", "wave"], how="inner", validate="many_to_one")
    observed_cells = estimable.groupby(["g", "wave"]).size().rename("observations")
    cell_support = cells.join(observed_cells, on=["g", "wave"]).fillna({"observations": 0})
    modeled = cell_support.loc[~cell_support.is_reference]
    if modeled.observations.ne(modeled.treated_at_period).any():
        raise ValueError("Treated observations differ from the group-time analysis counts")

    relative_time = estimable.wave - estimable.g
    rows = []
    for k in EVENT_TIMES:
        period = estimable.loc[relative_time.eq(k)]
        row = {
            "setting": "CS_never_main",
            "outcome": "cog",
            "event_time": k,
            "stroke_participants": period.ID.nunique(),
            "stroke_observations": len(period),
        }
        for cohort, year in COHORT_YEARS.items():
            row[f"first_report_{year}"] = period.loc[period.g.eq(cohort), "ID"].nunique()
        rows.append(row)
    return rows


def main():
    panel = pd.read_pickle(LONGITUDINAL_CACHE / "cognition_panel.pkl")
    cells = pd.read_pickle(LONGITUDINAL_CACHE / "event_time_cells.pkl")
    save("event_time_support.csv", event_time_counts(panel, cells))


if __name__ == "__main__":
    main()
