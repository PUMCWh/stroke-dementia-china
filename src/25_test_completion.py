"""Describe cognitive test completion and weighted predicted dementia cases.

Read scored CHARLS features and calibrated point probabilities for the primary sample.
Write test_completion.csv by stroke history, age group and completed test count.
"""

import numpy as np
import pandas as pd

from common import AGES, FEATURES, ROOT, save


def completion_rows(frame, branches):
    primary = branches["V0_main"]
    sample = primary["target"]
    people = frame.loc[sample]
    weights = primary["weights"][sample]
    completed = people[FEATURES["V2"]].notna().sum(axis=1).to_numpy()
    groups = {"<3": completed < 3, "3-8": (completed >= 3) & (completed < 9), "9": completed == 9}
    cases = {
        variant: weights * branches[key]["p"][sample]
        for variant, key in (("V0", "V0_main"), ("V1", "V1"))
    }
    if not all(np.isfinite(values).all() for values in cases.values()):
        raise ValueError("Both definitions require probabilities for the full primary sample")
    for stroke in (1, 0):
        for age in AGES:
            stratum = people.stroke.eq(stroke).to_numpy()
            if age != "all":
                stratum = stratum & people.age3.eq(age).to_numpy(dtype=bool)
            total_weight = weights[stratum].sum()
            for label, group in groups.items():
                members = stratum & group
                mass = weights[members].sum()
                row = {
                    "stroke": stroke,
                    "age_group": age,
                    "completed_tests": label,
                    "n": int(members.sum()),
                    "stratum_n": int(stratum.sum()),
                    "weighted_percent": 100 * mass / total_weight,
                }
                for variant, predicted in cases.items():
                    subtotal = predicted[members].sum()
                    row[variant + "_mean_probability"] = subtotal / mass if mass > 0 else np.nan
                    row[variant + "_case_percent"] = 100 * subtotal / predicted[stratum].sum()
                yield row


def main():
    frame = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    branches = pd.read_pickle(ROOT / "cache/point_branches.pkl")["branches"]
    save("test_completion.csv", list(completion_rows(frame, branches)))


if __name__ == "__main__":
    main()
