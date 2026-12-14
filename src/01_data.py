"""Load and link the source survey files and apply cohort eligibility rules.
Reads CHARLS and LASI survey releases and external inputs.
Writes linked survey, value-label and cohort-flow intermediates.
"""

from common import *


def validate_external_inputs():
    e = external()

    def require_consistency(label, calculated, supplied, tolerance=1e-8):
        assert abs(calculated - supplied) < tolerance, f"Inconsistent external input: {label}"

    require_consistency(
        "total population",
        e.loc[["J02", "J04", "J06", "J08"], "value"].sum(),
        e.loc["J10", "value"],
    )
    require_consistency(
        "population aged 80 or older",
        e.loc["J06", "value"] + e.loc["J08", "value"],
        e.loc["J24", "value"],
    )
    for target, cases, population in [
        ("J21", ["J01"], ["J02"]),
        ("J22", ["J03"], ["J04"]),
        ("J23", ["J05", "J07"], ["J06", "J08"]),
    ]:
        for column in ["value", "ci_low", "ci_high"]:
            require_consistency(
                f"{target} {column}",
                100 * e.loc[cases, column].sum() / e.loc[population, "value"].sum(),
                e.loc[target, column],
                0.001,
            )
    rates = []
    for cases, population, target in zip(
        ["J36", "J37", "J38"], ["J33", "J34", "J35"], ["J41", "J42", "J43"]
    ):
        rate = 100 * e.loc[cases, "value"] / e.loc[population, "value"]
        rates.append(rate)
        require_consistency(target, rate, e.loc[target, "value"], 0.001)
    for j, target in enumerate(["J44", "J45"]):
        require_consistency(target, rates[j] / rates[2], e.loc[target, "value"], 0.001)


def charls_raw():
    raw = CHARLS / "2018charls"
    d = source_read(raw / "Demographic_Background.dta")
    for fn in [
        "Cognition.dta",
        "Insider.dta",
        "Health_Status_and_Functioning.dta",
        "Weights.dta",
        "Sample_Infor.dta",
    ]:
        x = source_read(raw / fn)
        assert x.ID.is_unique, "The survey module must have unique participant IDs"
        overlap = set(d) & set(x) - {"ID"}
        x["_file_" + fn.split(".")[0]] = True
        d = d.merge(x.drop(columns=list(overlap)), on="ID", how="left", validate="one_to_one")
    hp = CHARLS / "Harmonized_CHARLS_D/H_CHARLS_D_Data.dta"
    h = source_read(hp)
    assert h.ID.is_unique, "The harmonized survey must have unique participant IDs"
    h.to_pickle(ROOT / "cache/harmonized_charls_raw.pkl")
    cols = [
        "ID",
        "ID_w1",
        "inw4",
        "r4agey",
        "r4iwy",
        "r4iwm",
        "ragender",
        "raeduc_c",
        "rabyear",
        "rabmonth",
        "h4rural",
    ] + [f"r{w}{s}" for w in [1, 2, 3, 4] for s in ["stroke", "strokf"]]
    d = d.merge(h[cols], on="ID", how="left", validate="one_to_one", indicator="_harm_match")
    d["stroke"] = d.r4stroke.where(d.r4stroke.isin([0, 1]))
    d["age_source_june_assumed"] = ~d.rabmonth.between(1, 12) & d.r4agey.notna()
    d["age"] = d.r4agey.where(~d.age_source_june_assumed)
    d["age_recomputed_YM"] = (d.r4iwy - d.rabyear - d.r4iwm.lt(d.rabmonth).astype(float)).where(
        d.rabmonth.between(1, 12) & d.r4iwm.between(1, 12)
    )
    agebad = d.age.notna() & d.age_recomputed_YM.notna() & d.age.ne(d.age_recomputed_YM)
    assert not agebad.any(), "Computed age differs from harmonized age"
    d["eligible60"] = d.age.ge(60)
    d["age3"] = pd.cut(d.age, [59, 69, 79, np.inf], labels=AGES[:3]).astype("string")
    d["edu"] = d.bd001_w2_4.map(
        {
            1: "education_no_schooling",
            2: "education_primary",
            3: "education_primary",
            4: "education_primary",
            **{i: "education_secondary_or_higher" for i in range(5, 12)},
        }
    )
    d["female"] = d.ragender.map({1: 0, 2: 1})
    d["education_old"] = d.raeduc_c.map(
        {
            1: "education_no_years",
            2: "education_one_to_five_years",
            3: "education_one_to_five_years",
            **{i: "education_six_or_more_years" for i in range(4, 11)},
        }
    )
    d["edu_new"] = d.raeduc_c.map(
        {1: "LT1", 2: "Y1_6", 3: "Y1_6", 4: "Y1_6", **{i: "GT6" for i in range(5, 11)}}
    )
    d["urban"] = 1 - d.h4rural.where(d.h4rural.isin([0, 1]))
    d["w"] = d.INDV_weight_ad2.where(d.INDV_weight_ad2.gt(0))
    d["psu"] = d.communityID.astype("string")
    d["cluster"] = d.psu
    d["stroke_denial"] = d.da010_w2_2_8_.eq(99)
    iq = d[[f"dd{i:03d}_w4" for i in range(12, 38)]].where(lambda z: z.isin([1, 2, 3, 4, 5]))
    bl = d[[f"dd{i:03d}_w4" for i in [39, 40, 41]]].where(lambda z: z.isin([1, 2, 3, 4]))
    cs = d[[f"dd{i:03d}_w4" for i in range(42, 48)]]
    special = [
        f"dc{i:03d}_w4" for i in [7, 8, 9, 10, 12, 16, 17, 18, 19, 20, 21, 22, 23, 25, 42, 43]
    ]
    d["respondent_test_evidence"] = d[special].isin([1, 2, 5]).any(axis=1)
    d["self_started_evidence"] = d[special].notna().any(axis=1)
    d["informant_evidence"] = (
        iq.notna().any(axis=1) | bl.notna().any(axis=1) | cs.isin([1, 2]).any(axis=1)
    )
    d["informant_file"] = d["_file_Insider"].fillna(False).astype(bool)
    d["hcap_entered"] = d.self_started_evidence | d.informant_file
    d["both_evidence"] = d.respondent_test_evidence & d.informant_evidence
    d["chen_scope"] = d.eligible60 & d.both_evidence
    d["frame"] = d.eligible60 & d.hcap_entered
    adl = d[[f"db{i:03d}" for i in range(10, 16)]].where(lambda z: z.isin([1, 2, 3, 4]))
    d["ADL_count"] = adl.isin([3, 4]).sum(axis=1).where(adl.notna().all(axis=1))
    d["ADL_cat"] = np.select(
        [d.ADL_count.eq(0), d.ADL_count.between(1, 2), d.ADL_count.ge(3)],
        ["0", "1_2", "3plus"],
        default="missing",
    )
    d["selection_eligible"] = (
        d.frame
        & d.stroke.notna()
        & d[["age", "female", "education_old", "urban", "w"]].notna().all(axis=1)
        & d.w.gt(0)
    )
    d.to_pickle(ROOT / "cache/charls_raw.pkl")
    profiles = []
    for fn in ["Cognition.dta", "Demographic_Background.dta"]:
        with pd.read_stata(raw / fn, iterator=True, convert_categoricals=False) as r:
            labs = r.variable_labels()
            vl = r.value_labels()
            ll = r._lbllist
        for i, (v, label) in enumerate(labs.items()):
            if (
                v in d
                and v not in ["ID", "householdID", "communityID"]
                and (fn == "Cognition.dta" or v in ["bd001_w2_4", "bd001_w3_1"])
            ):
                profiles.append(
                    {
                        "variable": v,
                        "label": label,
                        "labels": {str(k): x for k, x in vl.get(ll[i], {}).items()},
                    }
                )
    (ROOT / "cache/charls_source_value_labels.json").write_text(
        json.dumps(profiles, ensure_ascii=False), encoding="utf8"
    )
    flow = []
    for label, q in [
        ("2018 demographic respondents", pd.Series(True, index=d.index)),
        ("age60 source regardless birth month", d.r4agey.ge(60)),
        ("age60 observed birth month", d.eligible60),
        ("HCAP frame", d.frame),
        ("known stroke in frame", d.frame & d.stroke.notna()),
        ("positive weight known stroke", d.frame & d.stroke.notna() & d.w.gt(0)),
        ("selection model eligible", d.selection_eligible),
    ]:
        flow.append(
            {
                "stage": label,
                "n": int(q.sum()),
                "stroke_n": int((q & d.stroke.eq(1)).sum()),
                "nonstroke_n": int((q & d.stroke.eq(0)).sum()),
                "unknown_n": int((q & d.stroke.isna()).sum()),
            }
        )
    save("flow_counts.csv", flow, folder="cache")


def lasi_raw():
    h = source_read(LASI / "Harmonized LASI-DAD/h_dad_w1a3.dta")
    cog = source_read(LASI / "Raw LASI-DAD/dad_cog_w1a.dta", convert_missing=True)
    inf = source_read(LASI / "Raw LASI-DAD/dad_inf_w1a.dta", convert_missing=True)
    main = source_read(
        LASI / "Harmonized LASI (A.3)/H_LASI_a3.dta", columns=["prim_key", "hhid", "r1stroke"]
    )
    assert all(
        x.prim_key.is_unique for x in [h, cog, inf, main]
    ), "The LASI source files must have unique participant keys"
    h = h.merge(
        main.rename(columns={"hhid": "main_hhid", "r1stroke": "stroke_self"}),
        on="prim_key",
        how="left",
        validate="one_to_one",
        indicator="main_match",
    )
    cog = cog.set_index("prim_key").reindex(h.prim_key).set_axis(h.index)
    inf = inf.set_index("prim_key").reindex(h.prim_key).set_axis(h.index)
    h.to_pickle(ROOT / "cache/lasi_harmonized_raw.pkl")
    cog.to_pickle(ROOT / "cache/lasi_cognition_raw.pkl")
    inf.to_pickle(ROOT / "cache/lasi_informant_raw.pkl")


def main():
    validate_external_inputs()
    charls_raw()
    lasi_raw()


if __name__ == "__main__":
    main()
