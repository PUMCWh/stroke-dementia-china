"""Define survey-specific response groups for harmonized item scoring.
Takes value labels and response codes supplied by the scoring module.
Returns scoring categories in memory.
"""

from common import *
import re


def role(c, label):
    if (
        c in ["dc004", "dc024", "dc028", "versionID"]
        or re.fullmatch(r"dc0(09|10|11|12|13|14|15|16|17|18)", c)
        or re.fullmatch(r"dc0(42|43|44|46)_w3", c)
        or c == "dc046_w4"
    ):
        return "metadata"
    if c.startswith("bd"):
        return "education auxiliary"
    if (
        "Reason" in label
        or c in ["dc031_w4_0"]
        or "intro" in c
        or c.startswith(("dc068", "dc069", "dc070"))
        or re.match("dc031_w4_s", c)
    ):
        return "administration auxiliary"
    return "respondent test"


def classify(c, value, label):
    if pd.isna(value):
        return "system missing"
    lo = label.lower()
    if "refus" in lo:
        return "refusal"
    if "not assessed" in lo:
        return "not assessed"
    if "don't know" in lo or re.search(r"\bdk\b", lo):
        return "do not know"
    if any(
        x in lo
        for x in ["cannot answer", "unable to do", "cannot understand", "cannot read or write"]
    ):
        return "cannot answer"
    if c in ["dc044_w4", "dc045_w4"]:
        if value in [1, 2, 3]:
            return "correct"
        if c == "dc044_w4" and value == 4:
            return "incorrect"
        if c == "dc045_w4" and value == 4:
            return "other"
    if re.fullmatch("dc0(48|49|5[0-9]|6[0-7])_w4", c) and value in [1, 5]:
        correct = (int(c[2:5]) in TARGETS) == (value == 1)
        return "correct" if correct else "incorrect"
    if re.match(r"dc(013_w4_\d+|015_w4|0(28|29|30|47)_w4)_s", c):
        if value == 0:
            return "other"
        if "none" in lo:
            return "incorrect"
        if label:
            return "correct"
    if "incorrect" in lo or "error" in lo:
        return "incorrect"
    if "correct" in lo:
        return "correct"
    if value == 99 and c in ["dc025_w4", "dc026_w4", "dc027_w4", "dc026_w4_revised"]:
        if c == "dc026_w4":
            return "incorrect"
        return "other"
    if not label:
        if re.fullmatch(r"dc014_w4_\d_1", c):
            return "other"
        if re.match(r"dc0(29|30|31|32|33|34|35)_w3_", c):
            keys = {"dc031_w3_1": 9, "dc031_w3_2": 10, "dc031_w3_3": 4}
            if c in keys:
                return "correct" if value == keys[c] else "incorrect"
            return "other"
        if c in [f"dc{i :03d}_w4" for i in [33, 35, 37, 39]]:
            return "correct" if value > 0 else "incorrect"
        return "other"
    return "other"


def arithmetic_categories(values, reasons):
    n = len(values)
    ar = np.full((n, 5), "system missing", object)
    last = np.full(n, 100.0)
    laststep = np.zeros(n, int)
    had_dk = np.zeros(n, bool)
    for j in range(1, 6):
        raw = values[:, j - 1]
        reason = reasons[:, j - 1]
        dk = reason == 97
        rf = reason == 98
        num = np.isfinite(raw) & ~dk & ~rf
        correct_response = last - 7 * np.where(had_dk, j - laststep, 1)
        ok = (raw == correct_response) | (had_dk & (raw == (100 - 7 * j)))
        ar[num, j - 1] = np.where(ok[num], "correct", "incorrect")
        ar[dk, j - 1] = "do not know"
        ar[rf, j - 1] = "refusal"
        had_dk |= dk
        last[num] = raw[num]
        laststep[num] = j
    return ar


def logical(c):
    out = pd.DataFrame(index=D.index)
    groups = {}

    def put(name, s, test):
        out[name] = s
        groups.setdefault(test, []).append(name)

    for v in MMSE_SIMPLE:
        put(v, c[v], "MMSE")

    def words(prefix, n, none, flag, typ, test):
        selected = pd.DataFrame({j: D[f"{prefix}_s{j}"].eq(j) for j in range(1, n + 1)})
        seen = selected.any(axis=1) | D[f"{prefix}_s{none}"].eq(none)
        special = D[f"{prefix}_s{flag}"].eq(flag)
        for j in range(1, n + 1):
            s = pd.Series("system missing", index=D.index)
            s.loc[seen] = "incorrect"
            s.loc[selected[j] & seen] = "correct"
            s.loc[special] = typ
            put(prefix + f"_item{j}", s, test)

    words("dc013_w4_1", 3, 4, 97, "not assessed", "MMSE")
    words("dc015_w4", 3, 4, 97, "not assessed", "MMSE")
    ar = arithmetic_categories(
        D[[f"dc014_w4_{j}_1" for j in range(1, 6)]].to_numpy(float),
        D[[f"dc014_w4_{j}" for j in range(1, 6)]].to_numpy(float),
    )
    for j in range(1, 6):
        put(f"serial7_step{j}", pd.Series(ar[:, j - 1], index=D.index), "MMSE")
    for prefix in ["dc028_w4", "dc029_w4", "dc030_w4"]:
        words(prefix, 10, 11, 12, "refusal", "CERAD_immediate")
    words("dc047_w4", 10, 11, 12, "refusal", "CERAD_delay")
    for j in range(48, 68):
        v = f"dc{j:03d}_w4"
        put(v, c[v], "CERAD_recognition")
    for v in ["dc025_w4", "dc026_w4_revised"]:
        put(v, c[v], "TICS_naming")
    put("dc027_w4", c.dc027_w4, "TICS_president")
    for j in [33, 35, 37, 39]:
        v = f"dc{j:03d}_w4"
        put(v, c[v], "animal_naming")
    for j in range(42, 46):
        v = f"dc{j:03d}_w4"
        put(v, c[v], "CSI_D_self")
    for v in ["dc002_w4", "dc005_w4"]:
        put("csid_shared_" + v, c[v], "CSI_D_self")
    for j in range(1, 4):
        put(f"csid_shared_recall{j}", out[f"dc015_w4_item{j}"], "CSI_D_self")
    for j in range(1, 4):
        r = f"dc031_w4_{j}"
        v = f"dc031_w3_{j}"
        s = c[v].copy()
        s.loc[D[r].notna()] = c.loc[D[r].notna(), r]
        put(f"number_start{j}", s, "number_series_start")
    return (out, groups)
