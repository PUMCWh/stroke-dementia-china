"""Translate source cognitive and informant items into bounded scores.
Takes the scoring module's survey records, value labels and item rules.
Returns harmonized item scores in memory.
"""

from common import *


def iqcode_mean(items, minimum_items):
    """Average valid IQCODE responses when enough items were answered."""
    scores = items.where(lambda values: values.isin([1, 2, 3, 4, 5]))
    return scores.mean(axis=1).where(scores.notna().sum(axis=1) >= minimum_items)


def serial_scores(refusal_zero=False, categories=None):
    source = CAT if categories is None else categories
    n = len(source)
    a = np.full((n, 5), np.nan)
    mode = np.full(n, "", object)
    for j in range(1, 6):
        q = source[f"serial7_step{j }"]
        num = q.isin(["correct", "incorrect"]).to_numpy()
        dk = q.eq("do not know").to_numpy()
        rf = q.eq("refusal").to_numpy()
        missing = q.eq("system missing").to_numpy()
        a[num, j - 1] = q[num].eq("correct").astype(float)
        a[dk, j - 1] = 0
        a[rf, j - 1] = 0 if refusal_zero else np.nan
        a[missing & (mode == "DK"), j - 1] = 0
        if refusal_zero:
            a[missing & (mode == "RF"), j - 1] = 0
        mode[dk] = "DK"
        mode[rf] = "RF"
        mode[num] = ""
    return pd.DataFrame(a, index=source.index, columns=[f"serial7_step{j }" for j in range(1, 6)])


def build(rule):
    config = RULES[rule]
    S = pd.DataFrame(np.nan, index=D.index, columns=CAT.columns)
    A = pd.DataFrame(True, index=D.index, columns=CAT.columns)

    illiterate = D.edu.eq("education_no_schooling") | (D.bd001_w2_4.eq(2) & D.bd001_w3_1.eq(2))
    A.loc[illiterate, ["dc019_w4", "dc023_w4"]] = False
    A.loc[D.dc045_w4.eq(4), "dc045_w4"] = False
    for test, items in GROUPS.items():
        cats = CAT[items]
        app = A[items]
        active = (cats.isin(["correct", "incorrect"]) & app).any(axis=1)
        for c in items:
            S[c] = cats[c].map(
                {"correct": 1.0, "incorrect": 0.0, "do not know": 0.0, "cannot answer": 0.0}
            )
            if config["refusal_zero"]:
                S.loc[cats[c].eq("refusal"), c] = 0
            if config["partial_not_assessed_zero"]:
                S.loc[cats[c].eq("not assessed") & active, c] = 0
        if test == "MMSE":
            se = serial_scores(config["refusal_zero"])
            S[se.columns] = se
        elif test == "animal_naming":
            for c in items:
                S[c] = D[c].where(D[c].ge(0))
        elif test == "CSI_D_self":

            for c in items:
                if c.startswith("csid_shared_dc"):
                    S[c] = S[c.removeprefix("csid_shared_")]
                elif c.startswith("csid_shared_recall"):
                    S[c] = S["dc015_w4_item" + c[-1]]

        unadmin = (cats.isin(["not assessed", "refusal", "system missing"]) | ~app).all(axis=1)
        S.loc[unadmin, items] = np.nan
    S = S.where(A)

    wr_not = D.wr101_intro.eq(2) | D.dc028_w4_1.isin([1, 2, 3, 4, 5])
    rf_not = D.rf101_intro.eq(2) | D.dc039_w4_1.isin([1, 2, 3, 4, 5])
    recog_not = D.wre_intro.eq(2) | wr_not | D.dc028_w4_s12.eq(12)
    for test, mask in [
        ("CERAD_immediate", wr_not),
        ("CERAD_delay", wr_not),
        ("animal_naming", rf_not),
        ("CERAD_recognition", recog_not),
    ]:
        S.loc[mask, GROUPS[test]] = np.nan
    return S
