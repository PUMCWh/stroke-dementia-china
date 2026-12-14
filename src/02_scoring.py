"""Score the harmonized cognitive and informant inputs.
Reads the linked survey caches, value labels and scoring crosswalks.
Writes scored feature caches for the dementia models.
"""

from common import *
import warnings
import scoring_categories as categories
import scoring_items as items

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def charls_score():
    d = pd.read_pickle(ROOT / "cache/charls_raw.pkl")
    m = categories
    m.D = d
    m.ORIENT = [f"dc{i:03d}_w4" for i in [1, 2, 3, 5, 6, 7, 8, 9, 10, 12]]
    m.LANG = [f"dc{i:03d}_w4" for i in range(16, 25)]
    m.MMSE_SIMPLE = m.ORIENT + m.LANG
    m.TARGETS = {50, 52, 53, 55, 58, 59, 61, 64, 66, 67}
    labels = json.loads((ROOT / "cache/charls_source_value_labels.json").read_text(encoding="utf8"))
    cats = pd.DataFrame(index=d.index)
    for p in labels:
        v = p["variable"]
        role = m.role(v, p["label"])
        if role == "metadata":
            continue
        lab = {float(k): x for k, x in p["labels"].items()}
        values = sorted(set(lab) | set(d[v].dropna().unique()))
        mapper = {}
        for val in values:
            mapper[val] = m.classify(v, val, lab.get(val, "unlabelled raw value"))
        cats[v] = d[v].map(mapper).fillna("system missing")
    logical, groups = m.logical(cats)
    b = items
    b.D = d
    b.CAT = logical
    b.GROUPS = groups
    b.RULES = {
        "main": {"refusal_zero": False, "partial_not_assessed_zero": True},
        "not_assessed_missing": {"refusal_zero": False, "partial_not_assessed_zero": False},
    }
    iqmap = pd.read_csv(INPUTS / "iqcode_crosswalk.csv")
    iqvars = iqmap.charls_variable.tolist()
    assert len(iqvars) == 16, "The IQCODE crosswalk must contain sixteen items"
    mapping = {
        "time5": ([f"dc{j:03d}_w4" for j in [1, 2, 3, 5, 6]], 5),
        "recall3": ([f"dc015_w4_item{j}" for j in range(1, 4)], 3),
        "serial7": ([f"serial7_step{j}" for j in range(1, 6)], 5),
        "immediate": ([f"dc{j:03d}_w4_item{k}" for j in [28, 29, 30] for k in range(1, 11)], 30),
        "delay": ([f"dc047_w4_item{j}" for j in range(1, 11)], 10),
        "recognition": ([f"dc{j:03d}_w4" for j in range(48, 68)], 20),
        "naming_command": ([f"dc{j:03d}_w4" for j in [16, 17, 18, 20, 21, 22]], 6),
        "draw": (["dc024_w4"], 1),
    }
    ranges = pd.read_csv(INPUTS / "score_ranges.csv")
    ranges = {(r.cohort, r.variable): r.maximum for r in ranges.itertuples()}

    def bounded(s, mx, v):
        if ("CHARLS", v) in ranges:
            assert (
                ranges["CHARLS", v] == mx
            ), "The score range must agree with the configured maximum"
        bad = s.notna() & ((s < 0) | (s > mx))
        return s.mask(bad)

    def score(parts, maxima, nominal):
        obs = parts.notna().mul(pd.Series(maxima, dtype=float), axis=1).sum(axis=1)
        total = float(sum(maxima.values()))
        z = (parts.sum(axis=1, min_count=1) / obs.replace(0, np.nan) * nominal).where(
            obs >= 0.8 * total
        )
        return z

    frames = {}
    for rule in ["main", "not_assessed_missing"]:
        s = b.build(rule)
        out = pd.DataFrame(
            {
                "ID": d.ID,
                "cluster": d.cluster,
                "age": d.age,
                "female": d.female,
                "edu": d.education_old,
                "edu_new": d.edu_new,
                "w": d.w,
                "stroke": d.stroke,
                "stroke_denial": d.stroke_denial,
                "urban": d.urban,
                "ADL_count": d.ADL_count,
                "ADL_cat": d.ADL_cat,
                "both": d.both_evidence,
                "frame": d.frame,
                "education_original": d.raeduc_c,
                "selection_eligible": d.selection_eligible,
                "age3": d.age3,
            }
        )
        for name, (vs, mx) in mapping.items():
            parts = pd.DataFrame({v: bounded(s[v], 1, v + "_earned") for v in vs})
            out[name] = score(parts, {v: 1 for v in vs}, mx)
        vs = [f"dc{j:03d}_w4" for j in [33, 35, 37, 39]]
        parts = pd.DataFrame({v: bounded(s[v], 30, v) for v in vs})
        out["animal"] = score(parts, {v: 30 for v in vs}, 120)
        out["naming3"] = score(
            s[[f"dc{j:03d}_w4" for j in [16, 17, 18]]],
            {f"dc{j:03d}_w4": 1 for j in [16, 17, 18]},
            3,
        )
        out["IQCODE"] = items.iqcode_mean(d[iqvars], 12)
        bl = d[[f"dd{i:03d}_w4" for i in [39, 40, 41]]].where(lambda z: z.isin([1, 2, 3, 4]))
        out["Blessed"] = score((bl - 1) / 3, {v: 1 for v in bl}, 9)
        out["standard"] = out[["age", "female", "edu", "w"]].notna().all(axis=1) & out.w.gt(0)
        frames[rule] = out.loc[d.frame].reset_index(drop=True)
    pd.to_pickle(frames, ROOT / "cache/charls_features.pkl")
    return frames["main"]


def lasi_score():
    d = pd.read_pickle(ROOT / "cache/lasi_harmonized_raw.pkl")
    raw = pd.read_pickle(ROOT / "cache/lasi_cognition_raw.pkl")
    inf = pd.read_pickle(ROOT / "cache/lasi_informant_raw.pkl")
    out = pd.DataFrame(
        {
            "ID": d.prim_key,
            "cluster": d.hhid,
            "age": d.r1agey,
            "female": d.ragender.map({1: 0, 2: 1}),
            "edu": pd.cut(
                d.raedyrs,
                [-0.1, 0.5, 5.5, np.inf],
                labels=[
                    "education_no_years",
                    "education_one_to_five_years",
                    "education_six_or_more_years",
                ],
            ).astype("string"),
            "w": d.r1wtrespb,
            "y": d.r1cdr_final.ge(1).astype(float).where(d.r1cdr_final.notna()),
            "stroke_inf": d.r1inf_strok,
            "stroke_self": d.stroke_self,
            "phase": d.r1phase,
        }
    )

    def bound(s, mx):
        s = pd.to_numeric(s, errors="coerce")
        bad = s.notna() & ((s < 0) | (s > mx))
        return s.mask(bad)

    def harm(v, mx):
        flag = "r1f" + v[2:]
        assert flag in d, "The harmonized item requires a source-status flag"
        s = d[v].where(d[flag].eq(0)).astype(float)
        s.loc[d[flag].isin([1, 6])] = 0
        return bound(s, mx)

    def binary(v, yes=(1,), no=(5,)):
        st = raw[v].astype(str)
        num = pd.to_numeric(st, errors="coerce")
        s = pd.Series(np.nan, index=d.index)
        s.loc[num.isin(yes)] = 1
        s.loc[num.isin(no) | st.isin([".d", ".e", ".c"])] = 0
        return bound(s, 1)

    def score(parts, maxima, nominal):
        obs = parts.notna().mul(pd.Series(maxima, dtype=float), axis=1).sum(axis=1)
        total = float(sum(maxima.values()))
        z = (parts.sum(axis=1, min_count=1) / obs.replace(0, np.nan) * nominal).where(
            obs >= 0.8 * total
        )
        return z

    ori = pd.DataFrame({v: harm(v, 1) for v in ["r1yr", "r1season", "r1date", "r1dw", "r1mo"]})
    out["time5"] = score(ori, {v: 1 for v in ori}, 5)
    p = pd.DataFrame({"r1dlrc3": harm("r1dlrc3", 3)})
    out["recall3"] = score(p, {"r1dlrc3": 3}, 3)
    arr = np.full((len(d), 5), np.nan)
    last = np.full(len(d), 100.0)
    laststep = np.zeros(len(d), int)
    mode = np.full(len(d), "", object)
    haddk = np.zeros(len(d), bool)
    for j in range(1, 6):
        v = "ss_1number" if j == 1 else f"ss_{j}"
        st = raw[v].astype(str)
        num = pd.to_numeric(st, errors="coerce").to_numpy()
        dk = st.isin([".d", ".e", ".c"]).to_numpy()
        rf = st.eq(".r").to_numpy()
        missing = st.isin([".", ".s"]).to_numpy()
        valid = np.isfinite(num)
        ok = (num == last - 7 * np.where(haddk, j - laststep, 1)) | haddk & (num == 100 - 7 * j)
        arr[valid, j - 1] = ok[valid]
        arr[dk, j - 1] = 0
        arr[missing & (mode == "DK"), j - 1] = 0
        mode[dk] = "DK"
        mode[rf] = "RF"
        mode[valid] = ""
        haddk |= dk
        last[valid] = num[valid]
        laststep[valid] = j
    p = pd.DataFrame(arr)
    out["serial7"] = score(p, {v: 1 for v in p}, 5)
    p = pd.DataFrame({v: harm(v, 10) for v in ["r1word1", "r1word2", "r1word3"]})
    out["immediate"] = score(p, {v: 10 for v in p}, 30)
    p = pd.DataFrame({"delay": harm("r1word_d", 10)})
    out["delay"] = score(p, {"delay": 10}, 10)
    target = {102, 104, 105, 107, 110, 111, 113, 116, 118, 119}
    p = pd.DataFrame(
        {
            f"wre_{j}": binary(
                f"wre_{j}", yes=(1,) if j in target else (5,), no=(5,) if j in target else (1,)
            )
            for j in range(100, 120)
        }
    )
    out["recognition"] = score(p, {v: 1 for v in p}, 20)
    p = pd.DataFrame({"animal": harm("r1verbal", 60)})
    out["animal"] = score(p, {"animal": 60}, 60)
    p = pd.DataFrame({v: harm(v, 1) for v in ["r1object1", "r1object2", "r1repeat"]})
    out["naming3"] = score(p, {v: 1 for v in p}, 3)
    for v in ["mmse118_hand", "mmse118_folds", "mmse118_back"]:
        p[v] = binary(v)
    out["naming_command"] = score(p, {v: 1 for v in p}, 6)
    p = pd.DataFrame({"draw": harm("r1draw", 1)})
    out["draw"] = score(p, {"draw": 1}, 1)
    iq = pd.DataFrame(
        {
            f"j{i}score": pd.to_numeric(inf[f"j{i}score"].astype(str), errors="coerce")
            for i in range(1, 17)
        }
    )
    out["IQCODE"] = items.iqcode_mean(iq, 12)
    bl = pd.DataFrame(
        {v: pd.to_numeric(inf[v].astype(str), errors="coerce") for v in ["bl2_2", "bl2_3", "bl2_4"]}
    ).where(lambda z: z.isin([1, 2, 3, 4]))
    out["Blessed"] = score((bl - 1) / 3, {v: 1 for v in bl}, 9)
    out["age3"] = pd.cut(out.age, [59, 69, 79, np.inf], labels=AGES[:3]).astype("string")
    out.to_pickle(ROOT / "cache/lasi_features.pkl")
    return out


def main():
    charls_score()
    lasi_score()


if __name__ == "__main__":
    main()
