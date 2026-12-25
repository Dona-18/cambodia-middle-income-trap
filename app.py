"""Interactive Streamlit Dashboard: The Middle Income Trap in Cambodia.

Research question:
How long could Cambodia take to reach upper-middle income, and what could slow it down?

Layout order:
1. Income today, the target, and the gap between them
2. Income per person for the three countries (with $4,636 labelled "2025 threshold")
3. Sliders for income growth and target growth updating years + scenario chart
4. Scenario table (fast, middle, slow)
5. What could slow it down: GDP growth, manufacturing, agriculture, investment, FDI
6. Model results: baseline, Ridge and Decision Tree errors, and BFS best sets
"""

import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from charts import (
    make_agriculture_chart,
    make_fdi_chart,
    make_growth_chart,
    make_income_chart,
    make_investment_chart,
    make_manufacturing_chart,
    make_projection_chart,
)
from projection import (
    START_YEAR,
    TARGET_INCOME_USD,
    build_projection_series,
    build_scenario_table,
    format_reach_year,
    format_years,
    historical_gni_growth,
    years_to_target,
)

st.set_page_config(
    page_title="The Middle Income Trap in Cambodia",
    layout="wide",
)

FRIENDLY_FEATURES = {
    "gdp_growth_pct": "GDP growth",
    "manufacturing_pct_gdp": "Manufacturing",
    "agriculture_pct_gdp": "Agriculture",
    "investment_pct_gdp": "Investment",
    "fdi_pct_gdp": "FDI",
}


def pretty_features(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if text.startswith("constant"):
        return "Past average (5.83%)"
    parts = [p.strip() for p in text.split(",")]
    return ", ".join(FRIENDLY_FEATURES.get(p, p) for p in parts)


def pretty_model_name(name: str) -> str:
    mapping = {
        "Baseline (Train Mean)": "Baseline (Average Growth)",
        "Ridge (All 5)": "Ridge (All 5 indicators)",
        "DecisionTree (All 5)": "Decision Tree (All 5 indicators)",
        "Ridge (BFS Best)": "Ridge (BFS Best Set)",
        "DecisionTree (BFS Best)": "Decision Tree (BFS Best Set)",
        "Ridge (StandardScaler)": "Ridge",
        "DecisionTree (max_depth=2)": "Decision Tree",
    }
    return mapping.get(name, name)


@st.cache_data
def load_data():
    clean = pd.read_csv("data/clean.csv")
    bfs = pd.read_csv("data/bfs_results.csv")
    summary = pd.read_csv("data/model_summary.csv")
    test_pred = pd.read_csv("data/test_predictions.csv")
    stats = json.loads(Path("data/analysis_stats.json").read_text())
    return clean, bfs, summary, test_pred, stats


clean_df, bfs_df, summary_df, test_df, stats = load_data()

# Sidebar filters for historical charts
st.sidebar.header("Filter Historical Charts")
all_countries = ["Cambodia", "Vietnam", "Thailand"]
selected_countries = st.sidebar.multiselect(
    "Countries to compare",
    options=all_countries,
    default=all_countries,
)
min_year, max_year = int(clean_df["year"].min()), int(clean_df["year"].max())
year_range = st.sidebar.slider("Years", min_year, max_year, (min_year, max_year))

if not selected_countries:
    st.warning("Pick at least one country on the left to view the charts.")
    st.stop()

filtered = clean_df[
    clean_df["country"].isin(selected_countries)
    & clean_df["year"].between(year_range[0], year_range[1])
].copy()

cambodia_2025_gni = float(
    clean_df[(clean_df["country"] == "Cambodia") & (clean_df["year"] == START_YEAR)][
        "gni_per_capita_usd"
    ].iloc[0]
)
income_gap = TARGET_INCOME_USD - cambodia_2025_gni
hist_gni = historical_gni_growth(clean_df)

# Header
st.title("The Middle Income Trap in Cambodia")
st.subheader("How long could Cambodia take to reach upper-middle income, and what could slow it down?")
st.caption(
    "Data: World Bank WDI (1995–2025). Vietnam and Thailand are included only as comparison lines "
    "and extra model training data."
)

# ==============================================================================
# 1. Income today, the target, and the gap between them
# ==============================================================================
st.header("1. Cambodia's Income Today vs. Upper-Middle Target")
k1, k2, k3 = st.columns(3)
k1.metric("Cambodia Income (2025)", f"${cambodia_2025_gni:,.0f}", "Current US$ per person")
k2.metric("Upper-Middle Target", f"${TARGET_INCOME_USD:,.0f}", "World Bank FY2027 line")
k3.metric("Gap to Close", f"${income_gap:,.0f}", f"{(income_gap / cambodia_2025_gni) * 100:.0f}% above 2025 level")

st.info(
    "**Middle-income trap:** when a fast-growing country slows down after reaching middle income "
    "instead of continuing to climb. Cambodia sits at **$2,750** today and needs **+$1,886** per person "
    "just to cross the 2025 upper-middle threshold."
)

# ==============================================================================
# 2. Income per person for the three countries (with $4,636 "2025 threshold")
# ==============================================================================
st.header("2. Income per Person (1995–2025)")
st.markdown(
    "**Finding:** Cambodia's income per person rose more than 10x from **$260** (1995) to **$2,750** (2025), "
    "but still sits below the **$4,636** 2025 threshold. Vietnam (**$4,970**) just crossed that line in 2025, "
    "while Thailand (**$7,690**) has stayed in upper-middle income for years."
)
st.plotly_chart(make_income_chart(filtered), width="stretch")

# ==============================================================================
# 3. Sliders for income growth and target growth -> years + scenario chart
# ==============================================================================
st.header("3. Interactive Catch-Up Scenario")
st.markdown(
    "Move the sliders to build a **scenario** (not a forecast). We do **not** put real GDP growth "
    "predictions into this formula — GDP growth is after inflation, while income and the threshold "
    "are in current US dollars."
)

s_col1, s_col2 = st.columns(2)
with s_col1:
    income_growth_pct = st.slider(
        "Cambodia yearly income growth (%, current US$)",
        min_value=0.0,
        max_value=12.0,
        value=6.8,
        step=0.1,
    )
with s_col2:
    target_growth_pct = st.slider(
        "Yearly target threshold growth (%, inflation rise)",
        min_value=0.0,
        max_value=6.0,
        value=2.0,
        step=0.1,
    )

yrs_needed = years_to_target(
    cambodia_2025_gni,
    TARGET_INCOME_USD,
    income_growth_pct / 100.0,
    target_growth_pct / 100.0,
)

m1, m2, m3 = st.columns(3)
m1.metric("Years to Reach Target", format_years(yrs_needed))
m2.metric("Estimated Year", format_reach_year(yrs_needed, START_YEAR))
m3.metric(
    "Cambodia Past Income Pace",
    f"{hist_gni.loc[hist_gni['period'] == '2015–2025', 'avg_yearly_growth_pct'].iloc[0]:.2f}% / yr",
    "2015–2025 average (2005+: 8.79%, 2020+: 6.05%)",
)

if yrs_needed is None:
    st.warning(
        "**never catches up** — when income growth is less than or equal to target growth, "
        "the threshold moves away as fast as (or faster than) Cambodia's income."
    )

proj_df = build_projection_series(
    cambodia_2025_gni,
    TARGET_INCOME_USD,
    income_growth_pct / 100.0,
    target_growth_pct / 100.0,
    START_YEAR,
)
st.plotly_chart(make_projection_chart(proj_df, yrs_needed, START_YEAR), width="stretch")

# ==============================================================================
# 4. Scenario table
# ==============================================================================
st.header("4. Scenario Table (Fast, Middle, Slow)")
st.markdown(
    "Cambodia's actual average yearly income growth in current US$ was **8.79%** since 2005, "
    "**6.76%** since 2015, and **6.05%** since 2020. Notice how even a 2–3 point slowdown adds "
    "over a decade to the timeline:"
)
scenario_df = build_scenario_table(cambodia_2025_gni, TARGET_INCOME_USD, START_YEAR)
st.dataframe(
    scenario_df[[
        "Scenario",
        "Income Growth (%/yr)",
        "Target Growth (%/yr)",
        "Years to Reach Target",
        "Estimated Year",
        "Why This Rate",
    ]],
    width="stretch",
    hide_index=True,
)

# ==============================================================================
# 5. What could slow it down: GDP growth, manufacturing, agriculture, investment, FDI
# ==============================================================================
st.header("5. What Could Slow Cambodia Down?")
st.markdown(
    "These five economic indicators are tracked alongside Vietnam and Thailand (comparison lines) "
    "to spot patterns linked to slower growth."
)

st.subheader("Yearly GDP Growth")
st.markdown(
    "**Finding:** Cambodia's non-COVID growth slowed from **7.97%** (2013–2018) to **5.89%** "
    "(2019–2025 excluding 2020–2021), and COVID hit hard (**-3.56%** in 2020). Slower GDP growth "
    "is directly linked to longer catch-up times."
)
st.plotly_chart(make_growth_chart(filtered), width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Manufacturing (% of GDP)")
    st.markdown(
        "**Finding:** Cambodia's factory share climbed from **9.1%** (1995) to **29.0%** (2025). "
        "Keeping factories growing — and upgrading beyond basic goods — is key if growth is not to stall."
    )
    st.plotly_chart(make_manufacturing_chart(filtered), width="stretch")

with c2:
    st.subheader("Agriculture (% of GDP)")
    st.markdown(
        "**Finding:** Farming dropped from **47.7%** (1995) to **16.1%** (2025), showing a major shift "
        "into industry and services, though Cambodia still relies more on farming than Vietnam (**11.6%**) "
        "or Thailand (**8.7%**)."
    )
    st.plotly_chart(make_agriculture_chart(filtered), width="stretch")

c3, c4 = st.columns(2)
with c3:
    st.subheader("Investment (% of GDP)")
    st.markdown(
        "**Finding:** Cambodia's investment rose from **13.9%** (1995) to **30.9%** (2025), averaging "
        "**31.5%** in 2019–2025 — much higher than Thailand (**22.9%**). A drop in investment is linked "
        "to slower future growth."
    )
    st.plotly_chart(make_investment_chart(filtered), width="stretch")

with c4:
    st.subheader("Foreign Direct Investment — FDI (% of GDP)")
    st.markdown(
        "**Finding:** Cambodia relies heavily on foreign investment, averaging **9.7%** of GDP in "
        "2019–2025 (vs **4.4%** in Vietnam and **1.9%** in Thailand). A sudden pull-back in FDI is "
        "a clear slowdown risk."
    )
    st.plotly_chart(make_fdi_chart(filtered), width="stretch")

# ==============================================================================
# 6. Model results: baseline, Ridge and Decision Tree errors, and BFS best sets
# ==============================================================================
st.header("6. Model Results & BFS Feature Search")
st.markdown(
    f"To test which indicators best **predict** next year's GDP growth (not prove what makes it happen), "
    f"we trained on **1996–2012** ({stats['split_counts']['train_rows']} rows), picked the best indicator "
    f"sets using Breadth-First Search across all **31 sets** on **2013–2018** "
    f"({stats['split_counts']['val_rows']} rows), and ran a single final test on **2019–2025** "
    f"({stats['split_counts']['test_rows']} rows). Lower error (MAE) is better."
)

# Model error summary table
disp_summary = summary_df[[
    "model",
    "features",
    "train_mae",
    "val_mae",
    "test_mae_all",
    "test_mae_covid_2020_2021",
    "test_mae_non_covid",
]].copy()
disp_summary["model"] = disp_summary["model"].map(pretty_model_name)
disp_summary["features"] = disp_summary["features"].map(pretty_features)
for col in ["train_mae", "val_mae", "test_mae_all", "test_mae_covid_2020_2021", "test_mae_non_covid"]:
    disp_summary[col] = disp_summary[col].apply(lambda v: f"{v:.2f}" if pd.notna(v) else "—")
disp_summary.columns = [
    "Model",
    "Indicator Set",
    "Train MAE (<=2012)",
    "Val MAE (2013–18)",
    "Final Test MAE (2019–25)",
    "COVID Error (2020–21)",
    "Normal Years Error",
]
st.dataframe(disp_summary, width="stretch", hide_index=True)

# BFS scatter plot
st.subheader("BFS Results: All 31 Indicator Sets per Model")
bfs_plot = bfs_df.copy()
bfs_plot["Model"] = bfs_plot["model"].map(pretty_model_name)
bfs_plot["Indicators"] = bfs_plot["indicators"].map(pretty_features)
bfs_plot["Set Size"] = bfs_plot["subset_size"]
bfs_plot["Val MAE"] = bfs_plot["val_mae"].round(3)

fig_bfs = px.scatter(
    bfs_plot,
    x="bfs_order",
    y="val_mae",
    color="Model",
    symbol="Set Size",
    hover_data=["Indicators", "Val MAE"],
    labels={
        "bfs_order": "BFS Visit Order (1–5: 1 indicator, 6–15: 2 indicators, ..., 31: all 5)",
        "val_mae": "Validation MAE (2013–2018, lower is better)",
    },
    template="plotly_white",
)
fig_bfs.add_hline(
    y=float(summary_df.loc[summary_df["model"] == "Baseline (Train Mean)", "val_mae"].iloc[0]),
    line_dash="dot",
    line_color="#555555",
    annotation_text="Baseline Val MAE (1.93)",
)
st.plotly_chart(fig_bfs, width="stretch")

# Final Test actual vs predicted chart
st.subheader("Final Test (2019–2025, Used Once): Actual vs. Predicted Growth")
test_filtered = test_df[
    test_df["country"].isin(selected_countries)
    & test_df["target_year"].between(max(2019, year_range[0]), year_range[1])
].copy()

if not test_filtered.empty:
    melted = test_filtered.melt(
        id_vars=["country", "target_year"],
        value_vars=["next_gdp_growth_pct", "baseline_pred", "ridge_pred", "tree_pred"],
        var_name="series",
        value_name="growth_pct",
    )
    melted["series"] = melted["series"].map({
        "next_gdp_growth_pct": "Actual Growth",
        "baseline_pred": "Baseline (5.83%)",
        "ridge_pred": "Ridge (BFS Best)",
        "tree_pred": "Decision Tree (BFS Best)",
    })
    fig_test = px.line(
        melted,
        x="target_year",
        y="growth_pct",
        color="series",
        facet_col="country",
        markers=True,
        template="plotly_white",
        labels={"target_year": "Year", "growth_pct": "GDP Growth (%)", "series": "Series"},
    )
    st.plotly_chart(fig_test, width="stretch")

# Error analysis & conclusion
st.subheader("Error Analysis & Conclusion")
st.markdown(
    "- **Best predictors found by BFS:** **Ridge** worked best with just **GDP growth + FDI** "
    "(Val MAE **1.00**, Final Test MAE **2.41** overall and **1.43** outside COVID). "
    "**Decision Tree** worked best with **Agriculture + Investment** (Val MAE **1.19**, "
    "Final Test MAE **2.83** overall and **1.47** outside COVID). Both beat the baseline (**3.05** overall, **1.97** normal years).\n"
    "- **Why 2020 errors were huge:** In 2020, Cambodia fell **-3.56%** (Ridge predicted **+7.21%**, error **10.76** pp) "
    "and Thailand fell **-6.09%** (Ridge predicted **+3.73%**, error **9.82** pp). Past economic numbers cannot predict "
    "a sudden global shock like COVID.\n"
    "- **Bottom line:** At its 2015–2025 income pace (**6.76%/yr**) with a **2.0%** yearly threshold rise, "
    "Cambodia could cross the upper-middle-income line in about **11.5 years (~2036)** — or **8.1 years (~2033)** "
    "at its faster 2005–2025 pace (**8.79%/yr**). What could slow it down? Slower baseline growth (already down from "
    "**7.97%** to **5.89%** ex-COVID), any drop in **FDI** (linked to next-year growth in our best Ridge model) or "
    "**investment**, and external shocks like pandemics — plus rising global thresholds that move the finish line."
)

st.caption(
    "Source: World Bank World Development Indicators (CC BY 4.0) via Gapminder's GitHub mirror. "
    "Data cleaning kept Vietnam's missing 1995–2004 manufacturing values as NaN in charts and used 80 complete rows for modeling."
)
