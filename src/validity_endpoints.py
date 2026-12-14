"""Assemble wave 6 diagnosis and survival endpoints for the validation cohort.
Reads the linked CHARLS cohort and the official wave 6 files.
Returns endpoint data and exclusion counts in memory.
"""

from common import *
from functools import lru_cache
from io import BytesIO
from zipfile import ZipFile
import validity_base as base

YEARS = [2021, 2022, 2023]
HEALTH = "Health_Status_and_Functioning.dta"
COG = "Cognition_Depression.dta"
DEMO = "Demographics.dta"
ROSTER = "Sample_Infor.dta"
PERSON = [
    DEMO,
    HEALTH,
    COG,
    "Health_Care_Insurance.dta",
    "Work_Retirement.dta",
    "Pension.dta",
    "Individual_INC_Assets.dta",
]
DISEASES = [12, 13, 14]
STATUS = [
    "2021 interviewed",
    "2022 interviewed",
    "2023 interviewed",
    "Roster death",
    "Alive not interviewed",
    "Unknown",
    "Conflict",
    "Unmatched",
]


@lru_cache(maxsize=None)
def members(year):
    with ZipFile(WAVE6 / f"CHARLS-W6-{year}.zip") as z:
        return {Path(p).name: z.read(p) for p in z.namelist() if p.endswith(".dta")}


@lru_cache(maxsize=None)
def fields(year, name):
    with pd.read_stata(
        BytesIO(members(year)[name]), iterator=True, convert_categoricals=False
    ) as r:
        return list(r.variable_labels())


def dta(year, name, cols):
    frame = pd.read_stata(BytesIO(members(year)[name]), columns=cols, convert_categoricals=False)
    assert (
        frame.ID.str.fullmatch("[0-9]{12}").all() and frame.ID.is_unique
    ), "The source requires unique twelve-digit participant IDs"
    return frame.set_index("ID")


def keysets():
    return {
        year: {module: set(dta(year, module, ["ID"]).index) for module in PERSON} for year in YEARS
    }


def status(d, roster, ids):
    d = d.join(roster[["res_wave", "died", "iyear", "imonth"]].rename(columns={"died": "died6"}))
    matched = d.index.isin(roster.index)
    p = {y: set.union(*(ids[y][m] for m in PERSON)) for y in YEARS}
    p_any = d.index.isin(set.union(*p.values()))
    canonical = np.logical_or.reduce([d.res_wave.eq(y) & d.index.isin(p[y]) for y in YEARS])
    dead = d.died6.eq(1)
    alive = d.died6.eq(0)
    conflict = matched & dead & p_any
    d["status6"] = np.select(
        [
            ~matched,
            conflict,
            *[alive & canonical & d.res_wave.eq(y) for y in YEARS],
            dead,
            alive & ~canonical,
        ],
        [STATUS[7], STATUS[6], *STATUS[:3], STATUS[3], STATUS[4]],
        default=STATUS[5],
    )
    d["interviewed"] = d.status6.isin(STATUS[:3])
    return d


def diagnosis(d):
    fields = [
        f"{name}_{i}_"
        for name in [
            "da011",
            "da012",
            "zdisease",
        ]
        for i in DISEASES
    ]
    hx = []
    for y in YEARS:
        x = dta(y, HEALTH, ["ID", *fields]).reindex(d.index)
        hx.append(x.where(d.res_wave.eq(y), axis=0))
    x = hx[0].combine_first(hx[1]).combine_first(hx[2])
    return x


def outcomes():
    d, clusters, keep = base.assemble()
    d["neg4"] = d.memory_diagnosis_2018.eq(0)
    d["pos5"] = d.new_memory_diagnosis_2020.eq(1)
    roster = dta(2023, ROSTER, ["ID", "res_wave", "died", "iyear", "imonth"])
    d = status(d, roster, keysets())
    assert d.index.is_unique, "The follow-up cohort must have unique IDs"
    assert not d.status6.eq(
        "Conflict"
    ).any(), "The roster and interview records must have compatible vital status"
    alive = d.interviewed | d.status6.eq("Alive not interviewed")
    dead = d.death_by_2020.eq(1) | d.status6.eq("Roster death")
    assert not (alive & dead).any(), "Vital-status categories must be disjoint"
    x = diagnosis(d)
    in_health = np.logical_or.reduce(
        [d.res_wave.eq(y) & d.index.isin(dta(y, HEALTH, ["ID"]).index) for y in YEARS]
    )
    direct = x.da011_12_.isin([1, 2])
    earlier = d.pos5
    candidate = earlier & d.interviewed
    preload = x.zdisease_12_.eq(1) | x.da012_12_.isin([1, 2, 3, 99])
    if (candidate & ~direct & preload).any():
        raise RuntimeError("A preloaded diagnosis prevented a direct dementia response")

    no_answers = pd.Series(False, index=d.index)
    for y in YEARS:
        labels = fields(y, HEALTH)
        block = [
            name for name in labels if name.startswith(("da011_", "da012_", "da013_", "da014_"))
        ]
        values = dta(y, HEALTH, ["ID", *block])
        no_answers |= (
            d.res_wave.eq(y)
            & d.index.isin(values.index)
            & ~values[block].notna().any(axis=1).reindex(d.index, fill_value=False)
        )
    assert not (
        candidate & in_health & ~direct & ~no_answers & x.zdisease_12_.isna()
    ).any(), "Dementia response is missing and preload routing is unresolved"

    yes6 = pd.DataFrame(
        {i: x[f"da011_{i}_"].eq(1) | x[f"da012_{i}_"].isin([1, 2, 3]) for i in DISEASES}
    ).any(axis=1)
    no6 = x[[f"da011_{i}_" for i in DISEASES]].eq(2).all(axis=1)
    assert not (yes6 & no6).any(), "Diagnosis categories must be disjoint"
    d["new_memory_diagnosis_wave6_eligible"] = d.neg4 & d.interviewed
    d["dementia_diagnosis_wave6_eligible"] = d.new_memory_diagnosis_wave6_eligible
    d["new_memory_diagnosis_wave6"] = np.select(
        [
            d.new_memory_diagnosis_wave6_eligible & (earlier | yes6),
            d.new_memory_diagnosis_wave6_eligible & no6,
        ],
        [1.0, 0.0],
        default=np.nan,
    )
    d["dementia_diagnosis_wave6"] = x.da011_12_.map({1: 1.0, 2: 0.0}).where(
        d.dementia_diagnosis_wave6_eligible
    )
    d["death_by_wave6"] = np.select([dead, alive], [1.0, 0.0], default=np.nan)
    extras = {
        "new_memory_diagnosis_wave6": {
            "W6_combined_diagnosis_valid": d.new_memory_diagnosis_wave6_eligible & (yes6 | no6),
            "W6_combined_diagnosis_positive": d.new_memory_diagnosis_wave6_eligible & yes6,
        },
    }
    year6, year4, month6, month4 = (
        pd.to_numeric(d[c], errors="coerce")
        for c in ("iyear", "iyear_2018", "imonth", "imonth_2018")
    )
    d["followup_months"] = (12 * (year6 - year4) + month6 - month4).where(d.interviewed)
    assert (
        d.loc[d.interviewed, "followup_months"].gt(0).all()
    ), "Follow-up interviews must occur after baseline"

    return d, clusters, keep, extras
