"""Prepare the longitudinal panel and pre-stroke cognition for incident stroke comparisons.
Reads harmonized and raw CHARLS data and the cross-sectional analysis caches.
Writes the longitudinal and incident-stroke design caches.
"""

from common import *
import subprocess

LONG = ROOT / "cache/longitudinal"


def bridge():
    D = pd.read_pickle(ROOT / "cache/charls_features.pkl")["main"]
    LP = pd.read_pickle(ROOT / "cache/linear_predictors.pkl")
    MASK = pd.read_pickle(ROOT / "cache/population_masks.pkl")
    pan = pd.read_pickle(LONG / "cognition_panel.pkl")
    by = {w: pan[pan.wave.eq(w)].set_index("ID") for w in [1, 2, 3, 4]}
    hist = by[1]
    ix = np.isfinite(LP["V0"])
    z = D.loc[ix, ["ID", "age", "female", "edu", "w", "cluster"]].copy()
    rows = []
    for r in z.itertuples(index=False):
        ident = r.ID
        candidates = [w for w in [1, 2, 3] if pd.notna(by[w].loc[ident, "cog"])]
        row = r._asdict()
        row.update(
            group="excluded",
            reason="no_valid_baseline_cognition",
            baseline_wave=np.nan,
            pre_wave=np.nan,
        )
        if candidates:
            b = min(candidates)
            br = by[b].loc[ident]
            g = int(hist.loc[ident, "g"])
            first = int(hist.loc[ident, "first_positive"])
            group = (
                "P"
                if br.stroke == 1
                else (
                    "N"
                    if br.stroke == 0 and first == 0
                    else "I" if br.stroke == 0 and g > b else "excluded"
                )
            )
            pw = g - 1 if group == "I" else max(candidates)
            pr = by[pw].loc[ident]
            row.update(
                group=group,
                reason="classified_by_observed_history",
                baseline_wave=b,
                baseline_cog=br.cog,
                baseline_age=br.age,
                baseline_year=br.year,
                baseline_elapsed=by[4].loc[ident, "year"] - br.year,
                baseline_htn=br.htn,
                baseline_dm=br.dm,
                baseline_heart=br.heart,
                baseline_smoke=br.smoke,
                baseline_bmi=br.bmi,
                pre_wave=pw,
                pre_cog=pr.cog,
                first_stroke_wave=g if group == "I" else np.nan,
                any_denial=bool(hist.loc[ident, "any_raw_denial"]),
            )
        rows.append(row)
    Z = pd.DataFrame(rows)
    Z["baseline_bmi_group"] = pd.cut(
        Z.baseline_bmi,
        [0, 18.5, 25, 30, np.inf],
        right=False,
        labels=["underweight", "normal", "overweight", "obese"],
    )
    IN = Z.group.isin(["I", "N"])
    two_test_required = [
        "age",
        "female",
        "edu",
        "w",
        "baseline_cog",
        "pre_cog",
        "baseline_age",
        "baseline_wave",
        "pre_wave",
        "baseline_elapsed",
        "baseline_htn",
        "baseline_dm",
        "baseline_heart",
        "baseline_smoke",
        "baseline_bmi_group",
    ]
    two_test_complete = IN & Z[two_test_required].notna().all(axis=1)
    two_test_knots = {
        v: Z.loc[IN, v].dropna().quantile([0.1, 0.5, 0.9]).to_numpy()
        for v in ["age", "baseline_cog", "pre_cog"]
    }
    CbyID = pd.Series(MASK["common_sample"], index=D.ID)
    Z["in_C"] = Z.ID.map(CbyID).fillna(False)
    Z["D_position"] = Z.ID.map(pd.Series(np.arange(len(D)), index=D.ID))
    early = pan[pan.wave.le(3)].copy()
    for w in [1, 2, 3]:
        q = early.wave.eq(w)
        ref = q & early.age.ge(45) & early.respondent
        for v in ["imrc", "dlrc", "ser7", "draw"]:
            x = early.loc[ref, v]
            mu = x.mean()
            sd = x.std()
            early.loc[q, "z_" + v] = (early.loc[q, v] - mu) / sd
        zz = early[["z_" + v for v in ["imrc", "dlrc", "ser7", "draw"]]]
        score = zz.mean(axis=1).where(zz.notna().sum(axis=1) >= 3)
        mu = score[ref].mean()
        sd = score[ref].std()
        early.loc[q, "full_main"] = (score[q] - mu) / sd
    E = early.set_index(["ID", "wave"])
    keys = pd.MultiIndex.from_arrays([Z.ID, Z.baseline_wave])
    Z["base_full_main"] = E.full_main.reindex(keys).to_numpy()
    values = []
    waves = []
    for r in Z.itertuples():
        candidates = (
            [int(r.first_stroke_wave) - 1]
            if r.group == "I"
            else [3, 2, 1] if r.group == "N" else []
        )
        good = [
            w
            for w in candidates
            if (r.ID, w) in E.index and pd.notna(E.loc[(r.ID, w), "full_main"])
        ]
        w = good[0] if good else np.nan
        waves.append(w)
        values.append(E.loc[(r.ID, w), "full_main"] if good else np.nan)
    Z["pre_full_main"] = values
    Z["pre_full_main_wave"] = waves
    for v in ["V0", "V2"]:
        Z[v] = Z.ID.map(pd.Series(LP[v], index=D.ID))
    req = [
        "age",
        "female",
        "edu",
        "w",
        "baseline_cog",
        "pre_cog",
        "baseline_age",
        "baseline_wave",
        "pre_wave",
        "baseline_elapsed",
        "base_full_main",
        "pre_full_main",
        "pre_full_main_wave",
        "V0",
        "V2",
    ]
    four_test_complete = IN & Z[req].notna().all(axis=1) & Z.w.gt(0)
    demographics_sample_mask = two_test_complete & Z.in_C
    four_test_sample_mask = four_test_complete & Z.in_C
    knots = dict(two_test_knots)
    knots["pre_full_main"] = (
        Z.loc[four_test_complete, "pre_full_main"].quantile([0.1, 0.5, 0.9]).to_numpy()
    )
    pd.to_pickle(
        {
            "frame": Z,
            "demographics_sample_mask": demographics_sample_mask,
            "four_test_sample_mask": four_test_sample_mask,
            "knots": knots,
        },
        ROOT / "cache/bridge_design.pkl",
    )


def main():
    LONG.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-B", str(CODE / "longitudinal/prepare.py")], check=True)
    bridge()


if __name__ == "__main__":
    main()
