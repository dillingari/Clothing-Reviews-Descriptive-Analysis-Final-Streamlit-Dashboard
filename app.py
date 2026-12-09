"""Identifying Customer Dissatisfaction Across Clothing Categories
Streamlit dashboard (descriptive analytics) with an optional Groq explanatory chatbot.

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analysis as A
import chatbot as C

st.set_page_config(page_title="Clothing Review Dissatisfaction", page_icon="👗", layout="wide")

GOLD, DARK, GREY, RUST = "#CFB991", "#1F2933", "#B8BCC2", "#9A5B13"
TIER_COLORS = {"Priority for review": RUST, "Watch": GOLD, "Not prioritised": "#8FA3B8", "Insufficient sample": GREY}
SCENARIO_LABELS = {k: v["label"] for k, v in A.SCENARIOS.items() if k != "min50"}


# ----------------------------------------------------------------------------- helpers
def show_chart(fig, key=None):
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:  # older Streamlit
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_table(df, column_config=None):
    try:
        st.dataframe(df, width="stretch", hide_index=True, column_config=column_config)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, column_config=column_config)


@st.cache_data(show_spinner=False)
def load():
    return A.load_data()


def pct(x, d=1):
    return "n/a" if pd.isna(x) else f"{x:.{d}f}%"


def cat_label(df, level):
    return df[A.DEPT] if level == "department" else df[A.DEPT] + " / " + df[A.CLASS]


def empty_warning():
    st.warning("No reviews match the current filters. Widen the department, class or age-group selection, "
               "or press **Reset filters** in the sidebar.")


# ----------------------------------------------------------------------------- data + sidebar state
df = load()
ALL_DEPTS = sorted(df[A.DEPT].unique())
DEFAULTS = {"f_scn": "baseline", "f_min": 30, "f_dept": ALL_DEPTS, "f_age": A.AGE_ORDER}


def classes_for(depts):
    return sorted(df.loc[df[A.DEPT].isin(depts), A.CLASS].unique())


def reset_filters():
    for k, v in DEFAULTS.items():
        st.session_state[k] = list(v) if isinstance(v, list) else v
    st.session_state["f_cls"] = classes_for(ALL_DEPTS)
    st.session_state["cls_for"] = tuple(ALL_DEPTS)


for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, list(v) if isinstance(v, list) else v)

st.sidebar.title("Filters")
st.sidebar.selectbox("Data scenario", list(SCENARIO_LABELS), key="f_scn", format_func=lambda k: SCENARIO_LABELS[k],
                     help="Sensitivity scenarios are applied one at a time. Clothing ID 1119 is removed only in class-level views.")
st.sidebar.selectbox("Small-group threshold (minimum reviews)", [30, 50], key="f_min",
                     help="Groups below this size are flagged and kept out of priority tiers.")
st.sidebar.multiselect("Departments", ALL_DEPTS, key="f_dept")
sel_depts = st.session_state["f_dept"]
cls_options = classes_for(sel_depts)
if st.session_state.get("cls_for") != tuple(sel_depts) or "f_cls" not in st.session_state:
    st.session_state["f_cls"] = cls_options          # department change resets the class list
    st.session_state["cls_for"] = tuple(sel_depts)
else:
    st.session_state["f_cls"] = [c for c in st.session_state["f_cls"] if c in cls_options]
st.sidebar.multiselect("Classes (within selected departments)", cls_options, key="f_cls")
st.sidebar.multiselect("Age groups", A.AGE_ORDER, key="f_age")
st.sidebar.button("Reset filters", on_click=reset_filters)

scenario = st.session_state["f_scn"]
min_n = st.session_state["f_min"]
sel_classes = st.session_state["f_cls"]
sel_ages = [a for a in A.AGE_ORDER if a in st.session_state["f_age"]]
views = A.make_views(df, scenario, sel_depts, sel_classes, sel_ages)
dv, cv = views["department"], views["class"]
view_df = dv["view"]

all_classes = len(sel_classes) == len(cls_options)
class_note = "all classes in the selected departments" if all_classes else ", ".join(sel_classes) or "none"
active = (f"**Scenario:** {SCENARIO_LABELS[scenario]}  \n**Min n:** {min_n}  \n"
          f"**Departments:** {len(sel_depts)} of {len(ALL_DEPTS)}  \n"
          f"**Classes:** {'all' if all_classes else f'{len(sel_classes)} selected'}  \n"
          f"**Age groups:** {', '.join(sel_ages) if sel_ages else 'none'}  \n"
          f"**Reviews in view:** {len(view_df):,}")
st.sidebar.markdown("---")
st.sidebar.markdown("**Active filters**")
st.sidebar.info(active)

state = dict(scenario_label=SCENARIO_LABELS[scenario], departments=sel_depts, classes=sel_classes,
             class_note=class_note, ages=sel_ages, min_n=min_n, full_df=df)

st.title("Identifying Customer Dissatisfaction Across Clothing Categories")
st.caption("Descriptive analytics of 23,472 women's e-commerce clothing reviews from one anonymous retailer · "
           "AI for Business Analytics final project")
st.caption("Active filters → " + active.replace("  \n", " · ").replace("**", ""))

tabs = st.tabs(["A · Executive Overview", "B · Category Comparisons", "C · Age-Group Analysis",
                "D · Review Priorities", "E · Methodology & Data Quality", "F · Ask the Data (AI)"])

# ============================================================================= A
with tabs[0]:
    base_all = A.overall_metrics(df)
    st.subheader("Business problem")
    st.write("A retail customer-experience manager can only investigate so many product areas at once. "
             "This dashboard shows which clothing categories have the most customer dissatisfaction in the review data, "
             "how confident we can be in each comparison, and whether the pattern holds across reviewer age groups.")
    st.markdown("**Research questions**  \n"
                "1. Which clothing categories have the highest percentage of low ratings (1–2 stars)?  \n"
                "2. How do recommendation rates differ across clothing categories?  \n"
                "3. Do those differences persist within reviewer age groups?")

    st.subheader("Read this first: what this dataset can and cannot tell us")
    c1, c2 = st.columns(2)
    with c1:
        st.success("**Why it fits the question**  \n"
                   "• Every row is one customer review with a 1–5 rating and a recommend yes/no.  \n"
                   "• Each review is tagged with department and class, so dissatisfaction can be compared by category.  \n"
                   "• Reviewer age allows the same comparison within age groups.  \n"
                   "• 23,472 reviews give large samples for most categories.")
    with c2:
        st.warning("**Limits that shape every conclusion**  \n"
                   "• Women's clothing only, from **one anonymous retailer**: results do not generalise to other retailers or customers.  \n"
                   "• **No review dates**, so time trends cannot be analysed.  \n"
                   "• One row is one review, not one customer; reviewing is voluntary.  \n"
                   "• No sales, returns or cost data: no financial impact can be claimed.  \n"
                   "• **Small groups give unstable percentages**: 2 of 10 reviews is 20%, yet means very little. "
                   "Every percentage below is shown with its review count.")

    st.subheader("Dataset and metric definitions")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Reviews", f"{base_all['reviews']:,}")
    k2.metric("Low-rating (1–2★)", pct(base_all["low_pct"]), f"{base_all['low_n']:,} of {base_all['low_den']:,}", delta_color="off")
    k3.metric("Recommended", pct(base_all["rec_pct"]), f"{base_all['rec_n']:,} of {base_all['rec_den']:,}", delta_color="off")
    k4.metric("Departments / classes", f"{df[A.DEPT].nunique()} / {df[A.CLASS].nunique()}")
    st.markdown("- **Low-rating %** = reviews rated 1 or 2 ÷ reviews with a valid rating × 100  \n"
                "- **Recommendation %** = reviews with Recommended IND = 1 ÷ reviews with a valid recommendation × 100  \n"
                "- **Differences** are in percentage points (pp). **Age groups:** Under 30, 30–39, 40–49, 50–59, 60+.  \n"
                f"- **Small group:** fewer than {min_n} reviews (adjustable). Small groups are flagged and never ranked.")

    st.subheader("Key findings (baseline data, all reviews)")
    for line in A.key_findings(df, 30):
        st.markdown(f"- {line}")
    st.caption("Findings are generated from the same calculations as the charts. They describe observed reviews and do not establish causes.")

# ============================================================================= B
with tabs[1]:
    st.header("Category comparisons")
    level = st.radio("Level", ["Department", "Class (within department)"], horizontal=True, key="b_level")
    lvl = "department" if level == "Department" else "class"
    d = views[lvl]
    if len(d["view"]) == 0:
        empty_warning()
    else:
        base = A.overall_metrics(d["age"])
        m = A.category_metrics(d["view"], lvl, min_n, base)
        show_small = st.checkbox("Show small groups (shown in grey, never ranked)", value=True, key="b_small")
        if not show_small:
            m = m[~m["Small_group"]]
        if m.empty:
            st.info("All selected groups are below the minimum size; tick 'Show small groups' to inspect them.")
        else:
            m = m.copy()
            m["Label"] = cat_label(m, lvl)

            def bar(metric, title, ref, ci_lo, ci_hi, count, den):
                mm = m.sort_values(["Small_group", metric], ascending=[False, metric == "Low_pct"])
                colors = [GREY if s else (GOLD if metric == "Low_pct" else "#6B8CAE") for s in mm["Small_group"]]
                text = [f"{v:.1f}%  ({int(c):,}/{int(dn):,})" + ("  small n" if s else "")
                        for v, c, dn, s in zip(mm[metric], mm[count], mm[den], mm["Small_group"])]
                fig = go.Figure(go.Bar(
                    x=mm[metric], y=mm["Label"], orientation="h", marker_color=colors, text=text, textposition="outside",
                    error_x=dict(type="data", symmetric=False, array=(mm[ci_hi] - mm[metric]).clip(lower=0),
                                 arrayminus=(mm[metric] - mm[ci_lo]).clip(lower=0), color="#555", thickness=1),
                    hovertemplate="%{y}<br>%{x:.1f}%<extra></extra>"))
                fig.add_vline(x=ref, line_dash="dash", line_color=DARK,
                              annotation_text=f"overall {ref:.1f}%", annotation_position="top")
                fig.update_layout(title=title, height=max(320, 38 * len(mm) + 130), margin=dict(l=10, r=60, t=60, b=40),
                                  xaxis_title="Percent of reviews (whiskers: 95% range of the observed %)", yaxis_title=None,
                                  plot_bgcolor="white")
                fig.update_xaxes(range=[0, max(mm[ci_hi].max() * 1.25, ref * 1.5)])
                return fig

            show_chart(bar("Low_pct", "Low-rating percentage (1–2 stars)", base["low_pct"], "Low_CI_lo", "Low_CI_hi",
                           "Low_ratings", "Low_denominator"), key="b_low")
            show_chart(bar("Rec_pct", "Recommendation percentage", base["rec_pct"], "Rec_CI_lo", "Rec_CI_hi",
                           "Rec_count", "Rec_denominator"), key="b_rec")
            st.caption("Dashed line = overall rate for all categories in the chosen scenario and age groups. "
                       "Whiskers show how imprecise each percentage is: wide whiskers mean the group is small.")

            out = m[["Label", "Reviews", "Low_ratings", "Low_denominator", "Low_pct", "Low_vs_overall_pp",
                     "Rec_count", "Rec_denominator", "Rec_pct", "Rec_vs_overall_pp", "Share_of_all_low_pct", "Small_group"]].rename(
                columns={"Label": "Category", "Low_ratings": "Low ratings", "Low_denominator": "Low denominator",
                         "Low_pct": "Low-rating %", "Low_vs_overall_pp": "Low vs overall (pp)", "Rec_count": "Recommended",
                         "Rec_denominator": "Rec. denominator", "Rec_pct": "Recommend %", "Rec_vs_overall_pp": "Rec vs overall (pp)",
                         "Share_of_all_low_pct": "Share of all low ratings %", "Small_group": f"Small group (n<{min_n})"})
            show_table(out, {
                "Low-rating %": st.column_config.NumberColumn(format="%.2f"),
                "Recommend %": st.column_config.NumberColumn(format="%.2f"),
                "Low vs overall (pp)": st.column_config.NumberColumn(format="%+.2f"),
                "Rec vs overall (pp)": st.column_config.NumberColumn(format="%+.2f"),
                "Share of all low ratings %": st.column_config.NumberColumn(format="%.1f"),
            })
            n_small = int(m["Small_group"].sum())
            if n_small:
                st.warning(f"{n_small} group(s) have fewer than {min_n} reviews. Their percentages are unstable and are excluded from priority tiers.")

# ============================================================================= C
with tabs[2]:
    st.header("Age-group analysis")
    level = st.radio("Level", ["Department", "Class (within department)"], horizontal=True, key="c_level")
    lvl = "department" if level == "Department" else "class"
    d = views[lvl]
    if len(d["view"]) == 0 or not sel_ages:
        empty_warning()
    else:
        show_cells = st.checkbox(f"Also show small cells (n < {min_n}) for inspection", value=False, key="c_cells")
        cells = A.age_cells(d["view"], lvl, min_n).copy()
        cells["Label"] = cat_label(cells, lvl)
        cells[A.AGE] = cells[A.AGE].astype(str)
        ages = [a for a in A.AGE_ORDER if a in sel_ages]
        labels = list(dict.fromkeys(cells["Label"]))

        def heat(metric, title, scale):
            z, txt = [], []
            for lab in labels:
                zr, tr = [], []
                for a in ages:
                    r = cells[(cells["Label"] == lab) & (cells[A.AGE] == a)].iloc[0]
                    if r["Empty_cell"]:
                        zr.append(np.nan); tr.append("no reviews")
                    elif r["Small_cell"] and not show_cells:
                        zr.append(np.nan); tr.append(f"n={int(r['Reviews'])}<br>too small")
                    else:
                        zr.append(r[metric]); tr.append(f"{r[metric]:.1f}%<br>n={int(r['Reviews'])}" + (" ⚠" if r["Small_cell"] else ""))
                z.append(zr); txt.append(tr)
            fig = go.Figure(go.Heatmap(z=z, x=ages, y=labels, text=txt, texttemplate="%{text}", colorscale=scale,
                                       colorbar=dict(title="%"), hoverongaps=False, xgap=2, ygap=2))
            fig.update_layout(title=title, height=max(320, 46 * len(labels) + 130), margin=dict(l=10, r=10, t=60, b=40))
            fig.update_yaxes(autorange="reversed")
            return fig

        show_chart(heat("Low_pct", "Low-rating % by age group (each cell shows % and n)", "YlOrBr"), key="c_low")
        show_chart(heat("Rec_pct", "Recommendation % by age group (each cell shows % and n)", "Blues"), key="c_rec")
        st.caption("Grey cells are not 0%: they are either empty (no reviews) or smaller than the minimum size. "
                   "Colour scales differ between the two heatmaps.")

        sparse = cells[(cells["Empty_cell"] | cells["Small_cell"]) & cells[A.AGE].isin(ages)]
        if len(sparse):
            with st.expander(f"Small-sample warnings: {len(sparse)} sparse cell(s)", expanded=True):
                s = sparse[["Label", A.AGE, "Reviews"]].rename(columns={"Label": "Category", A.AGE: "Age group"})
                s["Status"] = np.where(sparse["Empty_cell"].values, "No reviews (not 0%)", f"Fewer than {min_n} reviews")
                show_table(s)
        else:
            st.success("Every displayed cell meets the minimum size.")

        ag = A.age_group_overall(d["age"])
        ag[A.AGE] = ag[A.AGE].astype(str)
        st.subheader("Age groups across all categories")
        show_table(ag[[A.AGE, "Reviews", "Low_ratings", "Low_denominator", "Low_pct", "Rec_count", "Rec_denominator", "Rec_pct"]].rename(
            columns={A.AGE: "Age group", "Low_ratings": "Low ratings", "Low_denominator": "Low denominator", "Low_pct": "Low-rating %",
                     "Rec_count": "Recommended", "Rec_denominator": "Rec. denominator", "Rec_pct": "Recommend %"}),
            {"Low-rating %": st.column_config.NumberColumn(format="%.2f"), "Recommend %": st.column_config.NumberColumn(format="%.2f")})

        st.subheader("Does the pattern persist? Consistency by category")
        cons = A.age_consistency(d["scn"], lvl, min_n)
        cons = cons[cons[A.DEPT].isin(sel_depts)]
        if lvl == "class":
            cons = cons[cons[A.CLASS].isin(sel_classes)]
        cons = cons.copy()
        cons["Category"] = cat_label(cons, lvl)
        cons["Evidence"] = np.where(cons["Age_evidence_sufficient"], "sufficient", f"<{A.MIN_AGE_CELLS} adequate age groups")
        show_table(cons[["Category", "Adequate_age_groups", "Low_above_age_avg", "Rec_below_age_avg", "Evidence"]].rename(
            columns={"Adequate_age_groups": f"Age groups with n≥{min_n}", "Low_above_age_avg": "Low-rating % above that age group's average",
                     "Rec_below_age_avg": "Recommend % below that age group's average"}))
        st.caption("Each category is compared with the overall rate of the same age group, so differences in how generously "
                   "age groups rate do not distort the comparison. Consistency is computed on all age groups in the chosen scenario.")

# ============================================================================= D
with tabs[3]:
    st.header("Review priorities")
    st.info("**How the shortlist is built (rules, not a score):** a category is *Priority for review* when its low-rating % is above "
            "overall **and** its recommendation % is below overall **and** its low-rating % is above the age-group average in a majority "
            f"of at least {A.MIN_AGE_CELLS} adequately sized age groups. *Watch* = a rate signal without all criteria. Groups under n={min_n} are never ranked. "
            "Low-rating volume is shown beside every rate. Tiers use all age groups; the sidebar controls which rows are listed.")
    lvl_name = st.radio("Level", ["Department", "Class (within department)"], horizontal=True, key="d_level")
    lvl = "department" if lvl_name == "Department" else "class"
    d = views[lvl]
    sl = A.build_shortlist(d["scn"], lvl, min_n)
    sl = sl[sl[A.DEPT].isin(sel_depts)]
    if lvl == "class":
        sl = sl[sl[A.CLASS].isin(sel_classes)]
    if sl.empty:
        empty_warning()
    else:
        sl = sl.copy()
        sl["Category"] = cat_label(sl, lvl)
        sens = A.sensitivity_wide(df, lvl)
        keycols = [A.DEPT] if lvl == "department" else [A.DEPT, A.CLASS]
        sl = sl.merge(sens[keycols + ["Scenarios matching baseline tier", "Scenarios evaluated"]], on=keycols, how="left")
        sl["Stable"] = sl["Scenarios matching baseline tier"].astype(int).astype(str) + " of " + sl["Scenarios evaluated"].astype(int).astype(str)

        for tier in ["Priority for review", "Watch"]:
            sub = sl[sl["Tier"] == tier]
            if sub.empty:
                continue
            st.subheader(tier)
            for _, r in sub.iterrows():
                vol = " · high volume" if r["High_volume"] else ""
                st.markdown(f"**{r['Category']}** — low-rating {r['Low_pct']:.1f}% ({int(r['Low_ratings']):,} of {int(r['Low_denominator']):,}; "
                            f"{r['Low_vs_overall_pp']:+.1f} pp), recommend {r['Rec_pct']:.1f}% ({int(r['Rec_count']):,} of {int(r['Rec_denominator']):,}; "
                            f"{r['Rec_vs_overall_pp']:+.1f} pp), {r['Share_of_all_low_pct']:.1f}% of all low ratings{vol}.  \n"
                            f"<span style='color:#555'>{r['Evidence']}. Same tier in {r['Stable']} sensitivity scenarios.</span>",
                            unsafe_allow_html=True)

        fig = go.Figure()
        for tier, color in TIER_COLORS.items():
            sub = sl[sl["Tier"] == tier]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["Low_pct"], y=sub["Rec_pct"], mode="markers+text", name=tier, text=sub["Category"], textposition="top center",
                marker=dict(size=np.clip(np.sqrt(sub["Reviews"]) * 1.1, 8, 70), color=color, line=dict(width=1, color=DARK), opacity=0.85),
                customdata=np.stack([sub["Reviews"], sub["Low_ratings"]], axis=-1),
                hovertemplate="%{text}<br>low %{x:.1f}% · recommend %{y:.1f}%<br>n=%{customdata[0]:,} · low ratings %{customdata[1]:,}<extra></extra>"))
        base = A.overall_metrics(d["scn"])
        fig.add_vline(x=base["low_pct"], line_dash="dash", line_color=GREY)
        fig.add_hline(y=base["rec_pct"], line_dash="dash", line_color=GREY)
        fig.update_layout(title="Low-rating % vs recommendation % (bubble size = number of reviews; dashed = overall)",
                          xaxis_title="Low-rating %", yaxis_title="Recommendation %", height=520, plot_bgcolor="white")
        show_chart(fig, key="d_scatter")

        show_table(sl[["Category", "Tier", "Reviews", "Low_ratings", "Low_pct", "Rec_pct", "Share_of_all_low_pct", "Adequate_age_groups",
                       "Low_above_age_avg", "Stable"]].rename(columns={
                           "Low_ratings": "Low ratings", "Low_pct": "Low-rating %", "Rec_pct": "Recommend %",
                           "Share_of_all_low_pct": "Share of all low ratings %", "Adequate_age_groups": "Age groups n≥min",
                           "Low_above_age_avg": "Above age avg (low-rating)", "Stable": "Same tier across scenarios"}),
            {"Low-rating %": st.column_config.NumberColumn(format="%.2f"), "Recommend %": st.column_config.NumberColumn(format="%.2f"),
             "Share of all low ratings %": st.column_config.NumberColumn(format="%.1f")})

        st.subheader("Business interpretation and areas for further investigation")
        st.markdown(
            "- **Gaps between the large categories are modest** (usually under about 1 percentage point from the overall rate). "
            "The shortlist says where to look first, not that a category is failing.  \n"
            "- **Volume matters:** the categories with the most low-rated reviews are where a small improvement would touch the most customers.  \n"
            "- **Small groups with high rates (e.g. Trend) are watch items:** collect more reviews before ranking them.  \n"
            "- **Suggested next steps (outside this dataset's evidence):** read the review text of shortlisted classes for recurring themes, "
            "compare with return and sales data if available, and re-run this analysis on dated data to see whether the pattern is stable over time.  \n"
            "- These results are descriptive and do not explain *why* customers rate items low.")

# ============================================================================= E
with tabs[4]:
    st.header("Methodology and data quality")
    dq = A.data_quality(df)
    st.subheader("Data preparation decisions")
    show_table(pd.DataFrame([
        ["Source file", f"{dq['rows']:,} rows × {dq['columns']} columns (already prepared; one derived Low Rating flag and Age Group)"],
        ["Ratings / recommendations", f"Ratings {dq['rating_min']}–{dq['rating_max']}; {dq['invalid_rating']} invalid ratings, {dq['invalid_rec']} invalid recommendation values → all rows valid, all used"],
        ["Missing titles / review text", f"{dq['missing_title']:,} titles and {dq['missing_text']:,} texts missing → not used for the core rates; never treated as dissatisfaction or filled in"],
        ["Division label 'Initmates'", f"Kept exactly as in the source ({dq['divisions'].get('Initmates', 0):,} rows); not recoded"],
        ["Exact-match records", f"{dq['dup_members']} rows in matching groups ({dq['dup_extras']} extra copies) → kept in baseline; removed in a sensitivity scenario"],
        ["Reviewers aged 80–99", f"{dq['age80']} reviews → kept in baseline; removed in a sensitivity scenario"],
        ["Clothing ID 1119", f"{dq['n_1119']} reviews labelled {dq['classes_1119']} → original labels kept; removed for class-level sensitivity"],
        ["Very small classes", f"Chemises n={dq['chemises']}, Casual bottoms n={dq['casual_bottoms']} → counts shown, never ranked"],
        ["Metric denominators", "Valid ratings (low-rating %) and valid recommendation values (recommendation %)"],
    ], columns=["Item", "Decision"]))

    st.subheader("Validation procedures")
    problems = A.self_check(df)
    if problems:
        st.error("Self-check found discrepancies: " + "; ".join(problems))
    else:
        st.success("Self-check passed: department metrics recomputed with a plain Python loop match the pandas results; "
                   "department, class and age-cell counts each sum to 23,472; empty age cells carry no percentage.")
    st.markdown("- Counts of low ratings, recommendations and their denominators are displayed next to every percentage.  \n"
                "- The chatbot receives only these Python-computed figures; its answers are scanned for numbers not found in that context.")

    st.subheader("Sensitivity analysis")
    st.caption("Each scenario changes one thing at a time. Tiers are recomputed from scratch in every scenario.")
    so = A.scenario_overview(df)
    show_table(so[["Scenario", "Reviews", "Reviews_removed", "Low_pct", "Rec_pct", "Min_n"]].rename(
        columns={"Reviews_removed": "Reviews removed", "Low_pct": "Overall low-rating %", "Rec_pct": "Overall recommend %", "Min_n": "Min n"}),
        {"Overall low-rating %": st.column_config.NumberColumn(format="%.2f"), "Overall recommend %": st.column_config.NumberColumn(format="%.2f")})
    for lvl in ["department", "class"]:
        sw = A.sensitivity_wide(df, lvl)
        cols = [c for c in sw.columns if str(c).startswith("Tier: ")]
        keycols = [A.DEPT] if lvl == "department" else [A.DEPT, A.CLASS]
        st.markdown(f"**{lvl.title()}-level tiers by scenario**")
        show_table(sw[keycols + cols + ["Same tier in all scenarios"]].rename(columns=lambda c: str(c).replace("Tier: ", "")))
    st.markdown("**How to read this:** if a category keeps its tier in every scenario, the conclusion does not hinge on the flagged records. "
                "A category that changes tier (for example when the minimum size rises from 30 to 50) should be described as less certain.")

    st.subheader("Dataset limitations")
    st.markdown("- Women's clothing, one anonymous retailer: findings cannot be generalised to other retailers or customers.  \n"
                "- No dates: time trends, seasonality and before/after effects cannot be studied.  \n"
                "- Reviews are voluntary and are not unique customers; the same person may appear several times.  \n"
                "- No sales, returns or cost data: nothing here estimates financial impact.  \n"
                "- Age groups are broad; the 60+ group pools older reviewers.  \n"
                "- Differences are descriptive; they do not show why customers are dissatisfied.")

# ============================================================================= F
with tabs[5]:
    st.header("Ask the Data")
    st.caption("An AI assistant (Groq) explains the figures this dashboard calculated for your current filters. "
               "It cannot calculate new numbers and may make mistakes: check important figures against the tables. "
               "The rest of the dashboard works without it.")
    context = C.build_context(state, views)
    api_key = None
    try:
        api_key = C.get_api_key(st.secrets)
    except Exception:
        api_key = None
    if not api_key:
        st.info("Chatbot not configured: add `GROQ_API_KEY` to Streamlit Secrets. All other tabs are unaffected.")
    st.session_state.setdefault("chat", [])
    cols = st.columns(3)
    for i, q in enumerate(C.SUGGESTED_QUESTIONS):
        if cols[i % 3].button(q, key=f"sq{i}"):
            st.session_state["pending_q"] = q
    if st.button("Clear conversation"):
        st.session_state["chat"] = []
    for msg in st.session_state["chat"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    typed = st.chat_input("Ask about the findings currently displayed…")
    question = typed or st.session_state.pop("pending_q", None)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.spinner("Thinking…"):
            answer, err = C.ask_groq(question, st.session_state["chat"], context, api_key, C.get_model(st.secrets))
        st.session_state["chat"].append({"role": "user", "content": question})
        with st.chat_message("assistant"):
            if err:
                st.warning(err)
            else:
                st.markdown(answer)
                bad = C.unverified_numbers(answer, context)
                if bad:
                    st.caption("⚠ Some numbers in this answer were not found in the dashboard's calculations "
                               f"({', '.join(bad[:6])}). Please verify them against the tables.")
                st.session_state["chat"].append({"role": "assistant", "content": answer})
    with st.expander("What the assistant is given (the exact context for your current filters)"):
        st.code(context, language="text")
