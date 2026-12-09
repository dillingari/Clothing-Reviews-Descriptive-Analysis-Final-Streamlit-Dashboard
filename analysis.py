"""Descriptive analytics for the clothing-review dissatisfaction project.

All numbers shown in the Streamlit app, the slide deck and given to the chatbot
are produced by the functions in this module, so every figure is reproducible
from clothing_reviews_analysis_ready.csv.

Metric definitions
------------------
Low-rating %      = reviews with Rating in {1, 2} / reviews with a valid Rating (1-5) x 100
Recommendation %  = reviews with Recommended IND == 1 / reviews with a valid
                    Recommended IND (0 or 1) x 100
Differences are expressed in percentage points (pp).

No predictive modelling is performed. Wilson intervals are reported only to show
how imprecise a percentage is when its denominator is small.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

DATA_FILE = Path(__file__).with_name("clothing_reviews_analysis_ready.csv")

AGE_ORDER = ["Under 30", "30–39", "40–49", "50–59", "60+"]
DEPT = "Department Name"
CLASS = "Class Name"
AGE = "Age Group"
DEFAULT_MIN_N = 30          # initial practical warning threshold
MIN_AGE_CELLS = 3           # adequate age groups needed before claiming consistency
HIGH_VOLUME_SHARE = 10.0    # % of all low-rating reviews that marks a "high-volume" category

# Columns that define an "exact matching" review (derived columns excluded).
DUP_KEY = [
    "Clothing ID", "Age", "Title", "Review Text", "Rating", "Recommended IND",
    "Positive Feedback Count", "Division Name", "Department Name", "Class Name",
]

SCENARIOS = {
    "baseline": dict(label="Baseline (all 23,472 reviews)", dedupe=False, excl80=False, excl1119=False, min_n=30),
    "dedupe": dict(label="Exclude exact-match extras", dedupe=True, excl80=False, excl1119=False, min_n=30),
    "excl80": dict(label="Exclude reviewers aged 80+", dedupe=False, excl80=True, excl1119=False, min_n=30),
    "excl1119": dict(label="Exclude Clothing ID 1119 (class level)", dedupe=False, excl80=False, excl1119=True, min_n=30),
    "min50": dict(label="Minimum group size n ≥ 50", dedupe=False, excl80=False, excl1119=False, min_n=50),
}


# --------------------------------------------------------------------------- #
# Loading and flags
# --------------------------------------------------------------------------- #
def load_data(path: str | Path = DATA_FILE) -> pd.DataFrame:
    """Load the analysis-ready CSV and add transparent flag columns.

    Original labels (including the source spelling 'Initmates') are preserved.
    """
    df = pd.read_csv(path)
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")
    df["Recommended IND"] = pd.to_numeric(df["Recommended IND"], errors="coerce")
    df["valid_rating"] = df["Rating"].isin([1, 2, 3, 4, 5])
    df["valid_rec"] = df["Recommended IND"].isin([0, 1])
    df["is_low"] = df["valid_rating"] & df["Rating"].le(2)
    df["is_rec"] = df["valid_rec"] & df["Recommended IND"].eq(1)
    df["dup_extra"] = df.duplicated(subset=DUP_KEY, keep="first")
    df["dup_member"] = df.duplicated(subset=DUP_KEY, keep=False)
    df["age_80plus"] = df["Age"] >= 80
    df["is_1119"] = df["Clothing ID"] == 1119
    df.attrs["source_columns"] = 12
    return df


def apply_scenario(df: pd.DataFrame, scenario: str = "baseline", level: str = "department") -> pd.DataFrame:
    """Return the data for one sensitivity scenario.

    Clothing ID 1119 is only removed for class-level work, as specified.
    """
    s = SCENARIOS[scenario]
    out = df
    if s["dedupe"]:
        out = out[~out["dup_extra"]]
    if s["excl80"]:
        out = out[~out["age_80plus"]]
    if s["excl1119"] and level == "class":
        out = out[~out["is_1119"]]
    return out


# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #
def wilson(k: pd.Series | float, n: pd.Series | float, z: float = 1.96):
    """Wilson score interval (in %) for a proportion; NaN when n == 0."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    lo, hi = (centre - half) * 100, (centre + half) * 100
    lo = np.where(n > 0, lo, np.nan)
    hi = np.where(n > 0, hi, np.nan)
    return lo, hi


def overall_metrics(df: pd.DataFrame) -> dict:
    low_den = int(df["valid_rating"].sum())
    rec_den = int(df["valid_rec"].sum())
    low_n = int(df["is_low"].sum())
    rec_n = int(df["is_rec"].sum())
    return dict(
        reviews=int(len(df)),
        low_n=low_n, low_den=low_den,
        low_pct=100 * low_n / low_den if low_den else float("nan"),
        rec_n=rec_n, rec_den=rec_den,
        rec_pct=100 * rec_n / rec_den if rec_den else float("nan"),
    )


def _agg(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by, observed=True).agg(
        Reviews=("Rating", "size"),
        Low_ratings=("is_low", "sum"),
        Low_denominator=("valid_rating", "sum"),
        Rec_count=("is_rec", "sum"),
        Rec_denominator=("valid_rec", "sum"),
    ).reset_index()
    for c in ["Low_ratings", "Low_denominator", "Rec_count", "Rec_denominator"]:
        g[c] = g[c].astype(int)
    with np.errstate(divide="ignore", invalid="ignore"):
        g["Low_pct"] = np.where(g["Low_denominator"] > 0, 100 * g["Low_ratings"] / g["Low_denominator"], np.nan)
        g["Rec_pct"] = np.where(g["Rec_denominator"] > 0, 100 * g["Rec_count"] / g["Rec_denominator"], np.nan)
    return g


def category_metrics(df: pd.DataFrame, level: str = "department", min_n: int = DEFAULT_MIN_N,
                     baseline: dict | None = None) -> pd.DataFrame:
    """Metrics per department or per (department, class)."""
    by = [DEPT] if level == "department" else [DEPT, CLASS]
    base = baseline or overall_metrics(df)
    g = _agg(df, by)
    g["Low_CI_lo"], g["Low_CI_hi"] = wilson(g["Low_ratings"], g["Low_denominator"])
    g["Rec_CI_lo"], g["Rec_CI_hi"] = wilson(g["Rec_count"], g["Rec_denominator"])
    g["Low_vs_overall_pp"] = g["Low_pct"] - base["low_pct"]
    g["Rec_vs_overall_pp"] = g["Rec_pct"] - base["rec_pct"]
    total_low = max(base["low_n"], 1)
    g["Share_of_all_low_pct"] = 100 * g["Low_ratings"] / total_low
    g["Small_group"] = g["Reviews"] < min_n
    if level == "class":
        dept = _agg(df, [DEPT])[[DEPT, "Low_pct", "Rec_pct"]].rename(
            columns={"Low_pct": "Dept_low_pct", "Rec_pct": "Dept_rec_pct"})
        g = g.merge(dept, on=DEPT, how="left")
        g["Low_vs_dept_pp"] = g["Low_pct"] - g["Dept_low_pct"]
        g["Rec_vs_dept_pp"] = g["Rec_pct"] - g["Dept_rec_pct"]
    return g.sort_values("Low_pct", ascending=False).reset_index(drop=True)


def age_cells(df: pd.DataFrame, level: str = "department", min_n: int = DEFAULT_MIN_N) -> pd.DataFrame:
    """Category x age-group table on a COMPLETE grid.

    Missing combinations get Reviews = 0 and NaN percentages (never 0 %).
    Cells with 0 < Reviews < min_n keep their percentage but are flagged Small_cell.
    """
    by = [DEPT] if level == "department" else [DEPT, CLASS]
    g = _agg(df, by + [AGE])
    cats = df[by].drop_duplicates()
    grid = cats.merge(pd.DataFrame({AGE: AGE_ORDER}), how="cross")
    g = grid.merge(g, on=by + [AGE], how="left")
    for c in ["Reviews", "Low_ratings", "Low_denominator", "Rec_count", "Rec_denominator"]:
        g[c] = g[c].fillna(0).astype(int)
    g["Empty_cell"] = g["Reviews"] == 0
    g["Small_cell"] = (g["Reviews"] > 0) & (g["Reviews"] < min_n)
    g["Adequate_cell"] = g["Reviews"] >= min_n
    g[AGE] = pd.Categorical(g[AGE], categories=AGE_ORDER, ordered=True)
    return g.sort_values(by + [AGE]).reset_index(drop=True)


def age_group_overall(df: pd.DataFrame) -> pd.DataFrame:
    g = _agg(df, [AGE])
    g[AGE] = pd.Categorical(g[AGE], categories=AGE_ORDER, ordered=True)
    return g.sort_values(AGE).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Consistency across age groups and the shortlist
# --------------------------------------------------------------------------- #
def age_consistency(df: pd.DataFrame, level: str = "department", min_n: int = DEFAULT_MIN_N) -> pd.DataFrame:
    """For each category: in how many adequately sized age groups does the
    category's low-rating rate exceed (and recommendation rate fall below) that
    age group's own overall rate?  Comparing with the age group's own rate keeps
    the comparison fair when age groups differ in how generously they rate."""
    by = [DEPT] if level == "department" else [DEPT, CLASS]
    cells = age_cells(df, level, min_n)
    ref = age_group_overall(df)[[AGE, "Low_pct", "Rec_pct"]].rename(
        columns={"Low_pct": "Age_low_pct", "Rec_pct": "Age_rec_pct"})
    ref[AGE] = ref[AGE].astype(str)
    cells[AGE] = cells[AGE].astype(str)
    cells = cells.merge(ref, on=AGE, how="left")
    ad = cells[cells["Adequate_cell"]].copy()
    ad["low_above"] = ad["Low_pct"] > ad["Age_low_pct"]
    ad["rec_below"] = ad["Rec_pct"] < ad["Age_rec_pct"]
    res = ad.groupby(by).agg(
        Adequate_age_groups=("Adequate_cell", "sum"),
        Low_above_age_avg=("low_above", "sum"),
        Rec_below_age_avg=("rec_below", "sum"),
    ).reset_index()
    cats = cells[by].drop_duplicates()
    res = cats.merge(res, on=by, how="left").fillna({"Adequate_age_groups": 0, "Low_above_age_avg": 0, "Rec_below_age_avg": 0})
    for c in ["Adequate_age_groups", "Low_above_age_avg", "Rec_below_age_avg"]:
        res[c] = res[c].astype(int)
    res["Age_evidence_sufficient"] = res["Adequate_age_groups"] >= MIN_AGE_CELLS
    res["Low_consistent"] = res["Age_evidence_sufficient"] & (res["Low_above_age_avg"] > res["Adequate_age_groups"] / 2)
    res["Rec_consistent"] = res["Age_evidence_sufficient"] & (res["Rec_below_age_avg"] > res["Adequate_age_groups"] / 2)
    return res


def build_shortlist(df: pd.DataFrame, level: str = "department", min_n: int = DEFAULT_MIN_N,
                    scenario_for_level: str | None = None) -> pd.DataFrame:
    """Rule-based (not score-based) review shortlist.

    Tiers
    -----
    Insufficient sample  : fewer than min_n reviews -> inspect only, never ranked.
    Priority for review  : low-rating % above overall AND recommendation % below
                           overall AND low-rating rate above the age-group average
                           in a majority of >= 3 adequately sized age groups.
    Watch                : at least one rate signal (low-rating above / recommendation
                           below overall) but the other criteria are not all met.
    Not prioritised      : neither rate signal.
    Low-rating volume (count and share of all low ratings) is always reported so a
    reader can weigh rate against the number of unhappy reviews.
    """
    base = overall_metrics(df)
    m = category_metrics(df, level, min_n, base)
    cons = age_consistency(df, level, min_n)
    by = [DEPT] if level == "department" else [DEPT, CLASS]
    s = m.merge(cons, on=by, how="left")

    tiers, notes = [], []
    for _, r in s.iterrows():
        why = []
        if r["Reviews"] < min_n:
            tiers.append("Insufficient sample")
            notes.append(f"Only {int(r['Reviews'])} review(s); below n≥{min_n}. Percentages are not reliable for ranking.")
            continue
        a = r["Low_vs_overall_pp"] > 0
        b = r["Rec_vs_overall_pp"] < 0
        c = bool(r["Low_consistent"])
        why.append(f"low-rating {r['Low_pct']:.1f}% vs {base['low_pct']:.1f}% overall ({r['Low_vs_overall_pp']:+.1f} pp)")
        why.append(f"recommend {r['Rec_pct']:.1f}% vs {base['rec_pct']:.1f}% ({r['Rec_vs_overall_pp']:+.1f} pp)")
        if r["Age_evidence_sufficient"]:
            why.append(f"above age-group average in {int(r['Low_above_age_avg'])} of {int(r['Adequate_age_groups'])} adequate age groups")
        else:
            why.append(f"only {int(r['Adequate_age_groups'])} age group(s) with n≥{min_n}: age consistency cannot be judged")
        if a and b and c:
            tiers.append("Priority for review")
        elif a or b:
            tiers.append("Watch")
        else:
            tiers.append("Not prioritised")
        notes.append("; ".join(why))
    s["Tier"] = tiers
    s["Evidence"] = notes
    s["High_volume"] = s["Share_of_all_low_pct"] >= HIGH_VOLUME_SHARE
    order = {"Priority for review": 0, "Watch": 1, "Not prioritised": 2, "Insufficient sample": 3}
    s["_o"] = s["Tier"].map(order)
    s = s.sort_values(["_o", "Low_pct"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)
    return s


def sensitivity_shortlists(df: pd.DataFrame, level: str = "department") -> pd.DataFrame:
    """Tier of every category under every sensitivity scenario (wide table)."""
    by = [DEPT] if level == "department" else [DEPT, CLASS]
    frames = []
    for key, s in SCENARIOS.items():
        if key == "excl1119" and level == "department":
            continue  # 1119 exclusion is specified for class-level comparisons only
        d = apply_scenario(df, key, level)
        sl = build_shortlist(d, level, s["min_n"])
        keep = by + ["Reviews", "Low_ratings", "Low_pct", "Rec_pct", "Tier"]
        t = sl[keep].copy()
        t["Scenario"] = key
        frames.append(t)
    long = pd.concat(frames)
    return long


def sensitivity_wide(df: pd.DataFrame, level: str = "department") -> pd.DataFrame:
    by = [DEPT] if level == "department" else [DEPT, CLASS]
    long = sensitivity_shortlists(df, level)
    wide_tier = long.pivot_table(index=by, columns="Scenario", values="Tier", aggfunc="first")
    wide_low = long.pivot_table(index=by, columns="Scenario", values="Low_pct", aggfunc="first")
    wide_rec = long.pivot_table(index=by, columns="Scenario", values="Rec_pct", aggfunc="first")
    cols = [k for k in SCENARIOS if k in wide_tier.columns]
    wide_tier, wide_low, wide_rec = wide_tier[cols], wide_low[cols], wide_rec[cols]
    out = wide_tier.add_prefix("Tier: ").join(wide_low.add_prefix("Low %: ")).join(wide_rec.add_prefix("Rec %: "))
    out["Same tier in all scenarios"] = wide_tier.nunique(axis=1, dropna=True).eq(1)
    base_tier = wide_tier["baseline"]
    out["Scenarios matching baseline tier"] = wide_tier.eq(base_tier, axis=0).sum(axis=1)
    out["Scenarios evaluated"] = wide_tier.notna().sum(axis=1)
    return out.reset_index()


def scenario_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Overall effect of each data scenario on the headline metrics."""
    rows = []
    for key, s in SCENARIOS.items():
        d = apply_scenario(df, key, "class" if key == "excl1119" else "department")
        o = overall_metrics(d)
        rows.append(dict(Scenario=s["label"], Key=key, Reviews=o["reviews"],
                         Reviews_removed=len(df) - o["reviews"],
                         Low_pct=o["low_pct"], Rec_pct=o["rec_pct"], Min_n=s["min_n"]))
    return pd.DataFrame(rows)


def department_rank_shift(df: pd.DataFrame) -> pd.DataFrame:
    """Department low-rating % under each scenario (wide), for the sensitivity chart."""
    rows = []
    for key in SCENARIOS:
        if key in ("excl1119", "min50"):
            continue
        d = apply_scenario(df, key)
        m = category_metrics(d, "department")[[DEPT, "Reviews", "Low_pct", "Rec_pct"]]
        m["Scenario"] = key
        rows.append(m)
    return pd.concat(rows)


# --------------------------------------------------------------------------- #
# Data-quality summary
# --------------------------------------------------------------------------- #
def data_quality(df: pd.DataFrame) -> dict:
    j = df[df["is_1119"]]
    return dict(
        rows=int(len(df)), columns=int(df.attrs.get("source_columns", 12)),
        rating_min=int(df["Rating"].min()), rating_max=int(df["Rating"].max()),
        invalid_rating=int((~df["valid_rating"]).sum()), invalid_rec=int((~df["valid_rec"]).sum()),
        missing_title=int(df["Title"].isna().sum()), missing_text=int(df["Review Text"].isna().sum()),
        dup_members=int(df["dup_member"].sum()), dup_extras=int(df["dup_extra"].sum()),
        age_min=int(df["Age"].min()), age_max=int(df["Age"].max()),
        age80=int(df["age_80plus"].sum()),
        n_1119=int(len(j)),
        classes_1119={k: int(v) for k, v in j[CLASS].value_counts().items()},
        divisions={k: int(v) for k, v in df["Division Name"].value_counts().items()},
        chemises=int((df[CLASS] == "Chemises").sum()),
        casual_bottoms=int((df[CLASS] == "Casual bottoms").sum()),
        classes_in_multiple_departments=int((df.groupby(CLASS)[DEPT].nunique() > 1).sum()),
    )


def rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("Rating").size().rename("Reviews").reset_index()
    g["Pct"] = 100 * g["Reviews"] / g["Reviews"].sum()
    return g


# --------------------------------------------------------------------------- #
# Reproducibility self-check (independent re-computation with plain Python)
# --------------------------------------------------------------------------- #
def self_check(df: pd.DataFrame) -> list[str]:
    """Recompute department metrics with a plain loop and compare."""
    problems = []
    m = category_metrics(df, "department").set_index(DEPT)
    for dept, sub in df.groupby(DEPT):
        n = len(sub)
        low = sum(1 for r in sub["Rating"] if r <= 2)
        rec = sum(1 for r in sub["Recommended IND"] if r == 1)
        if m.loc[dept, "Reviews"] != n or m.loc[dept, "Low_ratings"] != low or m.loc[dept, "Rec_count"] != rec:
            problems.append(f"count mismatch in {dept}")
        if abs(m.loc[dept, "Low_pct"] - 100 * low / n) > 1e-9 or abs(m.loc[dept, "Rec_pct"] - 100 * rec / n) > 1e-9:
            problems.append(f"pct mismatch in {dept}")
    if m["Reviews"].sum() != len(df):
        problems.append("department counts do not sum to total")
    cm = category_metrics(df, "class")
    if cm["Reviews"].sum() != len(df):
        problems.append("class counts do not sum to total")
    cells = age_cells(df, "department")
    if cells["Reviews"].sum() != len(df):
        problems.append("age-cell counts do not sum to total")
    if cells.loc[cells["Empty_cell"], "Low_pct"].notna().any():
        problems.append("empty cell shown with a percentage")
    return problems


# --------------------------------------------------------------------------- #
# Age-group persistence summaries (RQ3)
# --------------------------------------------------------------------------- #
def age_extremes(df: pd.DataFrame, min_n: int = DEFAULT_MIN_N) -> pd.DataFrame:
    """Per age group: highest and lowest department low-rating % among cells with n >= min_n."""
    cells = age_cells(df, "department", min_n)
    rows = []
    for age, sub in cells[cells["Adequate_cell"]].groupby(AGE, observed=True):
        hi = sub.loc[sub["Low_pct"].idxmax()]
        lo = sub.loc[sub["Low_pct"].idxmin()]
        rows.append(dict(Age_group=str(age), Highest_low_dept=hi[DEPT], Highest_low_pct=hi["Low_pct"], Highest_n=int(hi["Reviews"]),
                         Lowest_low_dept=lo[DEPT], Lowest_low_pct=lo["Low_pct"], Lowest_n=int(lo["Reviews"])))
    return pd.DataFrame(rows)


def export_results(df: pd.DataFrame) -> dict:
    """Everything the deck / documentation needs, as plain Python types."""
    def recs(d):
        return json_safe(d.to_dict("records"))
    out = dict(
        overall=overall_metrics(df),
        quality=data_quality(df),
        rating_distribution=recs(rating_distribution(df)),
        departments=recs(category_metrics(df, "department")),
        classes=recs(category_metrics(df, "class")),
        age_groups=recs(age_group_overall(df).assign(**{AGE: lambda x: x[AGE].astype(str)})),
        dept_age_cells=recs(age_cells(df, "department").assign(**{AGE: lambda x: x[AGE].astype(str)})),
        dept_consistency=recs(age_consistency(df, "department")),
        class_consistency=recs(age_consistency(df, "class")),
        dept_shortlist=recs(build_shortlist(df, "department")),
        class_shortlist=recs(build_shortlist(df, "class")),
        scenario_overview=recs(scenario_overview(df)),
        dept_sensitivity=recs(sensitivity_wide(df, "department")),
        class_sensitivity=recs(sensitivity_wide(df, "class")),
        age_extremes=recs(age_extremes(df)),
        self_check_problems=self_check(df),
    )
    return out


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if (isinstance(obj, float) and math.isnan(obj)) or (isinstance(obj, np.floating) and np.isnan(obj)) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------- #
# Filtered views used by the app and the chatbot (so both always agree)
# --------------------------------------------------------------------------- #
def make_views(df: pd.DataFrame, scenario: str, depts, classes, ages) -> dict:
    """Apply scenario, age, department and class filters.

    Returns {'department': {...}, 'class': {...}} where each entry holds
      scn  : scenario data, all categories and ages (used for tiers/shortlists)
      age  : scn restricted to the selected age groups (reference for 'overall')
      view : age restricted to the selected departments and classes
    The Clothing ID 1119 scenario removes rows only in the 'class' entry.
    """
    out = {}
    for level in ("department", "class"):
        scn = apply_scenario(df, scenario, level)
        age = scn[scn[AGE].isin(list(ages))]
        view = age[age[DEPT].isin(list(depts)) & age[CLASS].isin(list(classes))]
        out[level] = dict(scn=scn, age=age, view=view)
    return out


def key_findings(df: pd.DataFrame, min_n: int = DEFAULT_MIN_N) -> list[str]:
    """Plain-language findings generated from the numbers (baseline data)."""
    o = overall_metrics(df)
    dm = category_metrics(df, "department", min_n, o)
    el = dm[~dm["Small_group"]]
    sl = build_shortlist(df, "department", min_n)
    cl = build_shortlist(df, "class", min_n)
    out = []
    out.append(f"Overall, {o['low_n']:,} of {o['low_den']:,} reviews ({o['low_pct']:.1f}%) are 1–2 stars and "
               f"{o['rec_n']:,} of {o['rec_den']:,} ({o['rec_pct']:.1f}%) recommend the item.")
    top = dm.iloc[0]
    out.append(f"RQ1 – {top[DEPT]} has the highest low-rating percentage ({top['Low_pct']:.1f}%, {int(top['Low_ratings'])} of {int(top['Low_denominator'])} reviews) "
               f"but is a small department that contributes only {top['Share_of_all_low_pct']:.1f}% of all low ratings; treat it as a watch item, not a ranking.")
    big = el[el[DEPT] != top[DEPT]].sort_values("Low_pct", ascending=False)
    txt = ", ".join(f"{r[DEPT]} {r['Low_pct']:.1f}% (n={int(r['Reviews']):,})" for _, r in big.head(3).iterrows())
    low_txt = ", ".join(f"{r[DEPT]} {r['Low_pct']:.1f}%" for _, r in el.sort_values("Low_pct").head(2).iterrows())
    out.append(f"Among the other departments the gaps are small: {txt} sit {big['Low_vs_overall_pp'].min():+.1f} to {big['Low_vs_overall_pp'].max():+.1f} pp from the overall rate, "
               f"while {low_txt} are lowest.")
    td = dm.sort_values("Share_of_all_low_pct", ascending=False).head(2)
    out.append(f"{td.iloc[0][DEPT]} and {td.iloc[1][DEPT]} together hold {td['Share_of_all_low_pct'].sum():.1f}% of all low-rating reviews, so even modest rate gaps there involve the largest number of unhappy reviews.")
    lo_rec = dm.sort_values("Rec_pct").iloc[0]
    hi_rec = el.sort_values("Rec_pct", ascending=False).iloc[0]
    out.append(f"RQ2 – Recommendation rates range from {lo_rec['Rec_pct']:.1f}% ({lo_rec[DEPT]}, n={int(lo_rec['Reviews'])}) to {hi_rec['Rec_pct']:.1f}% ({hi_rec[DEPT]}, n={int(hi_rec['Reviews']):,}); "
               f"departments with higher low-rating rates also tend to have lower recommendation rates.")
    cons = age_consistency(df, "department", min_n).set_index(DEPT)
    pr = sl[sl["Tier"] == "Priority for review"][DEPT].tolist()
    parts = []
    for d in pr:
        parts.append(f"{d} (above the age-group average in {int(cons.loc[d, 'Low_above_age_avg'])} of {int(cons.loc[d, 'Adequate_age_groups'])} age groups)")
    flat = [d for d in dm[DEPT] if d in cons.index and cons.loc[d, 'Age_evidence_sufficient'] and cons.loc[d, 'Low_above_age_avg'] == 0]
    out.append("RQ3 – The pattern only partly persists across age groups: " + "; ".join(parts) +
               (f". {', '.join(flat)} stay below the age-group average in every age group." if flat else "."))
    pc = cl[cl["Tier"] == "Priority for review"]
    out.append("Class-level review shortlist: " + ", ".join(f"{r[CLASS]} ({r[DEPT]}, {r['Low_pct']:.1f}%, n={int(r['Reviews']):,})" for _, r in pc.iterrows()) + ".")
    out.append("These are descriptive differences in observed reviews; they do not show causes, sales impact or time trends.")
    return out
