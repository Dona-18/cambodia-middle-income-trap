"""Step 6: Interactive Streamlit Dashboard — The Middle Income Trap in Cambodia."""

import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from charts import (
    make_agriculture_chart,
    make_growth_chart,
    make_income_chart,
    make_manufacturing_chart,
)

st.set_page_config(
    page_title="The Middle Income Trap in Cambodia",
    layout="wide",
)

FRIENDLY_FEATURES = {
    "gdp_growth_pct": "GDP growth",
    "manufacturing_pct_gdp": "Manufacturing",
    "agriculture_pct_gdp": "Farming",
    "investment_pct_gdp": "Investment",
    "fdi_pct_gdp": "Foreign investment (FDI)",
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
        "Baseline (Train Mean)": "Simple Average Guess (5.83%)",
        "Ridge (All 5)": "Ridge Model (All 5 indicators)",
        "DecisionTree (All 5)": "Decision Tree (All 5 indicators)",
        "Ridge (BFS Best)": "Ridge Model (Best 2 via BFS)",
        "DecisionTree (BFS Best)": "Decision Tree (Best 2 via BFS)",
        "Ridge (StandardScaler)": "Ridge Model",
        "DecisionTree (max_depth=2)": "Decision Tree",
    }
    return mapping.get(name, name)


@st.cache_data
def load_data():
    clean = pd.read_csv("data/wdi_clean.csv")
    bfs = pd.read_csv("data/bfs_results.csv")
    summary = pd.read_csv("data/model_summary.csv")
    test_pred = pd.read_csv("data/test_predictions.csv")
    stats = json.loads(Path("data/analysis_stats.json").read_text())
    return clean, bfs, summary, test_pred, stats


clean_df, bfs_df, summary_df, test_df, stats = load_data()

st.title("The Middle Income Trap in Cambodia")
st.caption(
    "Does Cambodia look more like fast-growing Vietnam or slow-growing Thailand? "
    "(World Bank data, 1995–2025)"
)

# Sidebar filters
st.sidebar.header("Filter the Charts")
all_countries = ["Cambodia", "Vietnam", "Thailand"]
selected_countries = st.sidebar.multiselect(
    "Choose countries",
    options=all_countries,
    default=all_countries,
)
min_year, max_year = int(clean_df["year"].min()), int(clean_df["year"].max())
year_range = st.sidebar.slider("Choose years", min_year, max_year, (min_year, max_year))

if not selected_countries:
    st.warning("Pick at least one country on the left to view the charts.")
    st.stop()

filtered = clean_df[
    clean_df["country"].isin(selected_countries)
    & clean_df["year"].between(year_range[0], year_range[1])
].copy()

tab_compare, tab_models, tab_test, tab_notes = st.tabs([
    "1. Compare Countries",
    "2. Models & Search (BFS)",
    "3. Final Test & COVID",
    "4. Data Cleaning & Takeaway",
])

with tab_compare:
    st.info(
        "**Middle-income trap:** when a country grows fast at first, then slows down "
        "before becoming a high-income country."
    )

    latest_year = int(filtered["year"].max())
    latest = filtered[filtered["year"] == latest_year].set_index("country")
    cols = st.columns(len(selected_countries))
    for col, country in zip(cols, selected_countries):
        if country in latest.index:
            row = latest.loc[country]
            mfg_val = row["manufacturing_pct_gdp"]
            mfg_txt = f"{mfg_val:.1f}%" if pd.notna(mfg_val) else "No data"
            col.metric(
                f"{country} ({latest_year} Income / person)",
                f"${row['gni_per_capita_usd']:,.0f}",
                f"Growth: {row['gdp_growth_pct']:.1f}% | Factories: {mfg_txt}",
            )

    st.subheader("Average Income per Person")
    st.markdown(
        "**What it shows:** Cambodia and Vietnam both started at **$260** in 1995. "
        "By 2025, Vietnam reached **$4,970** (upper-middle income), Cambodia reached **$2,750** "
        "(where Thailand was in 1995), and Thailand stood at **$7,690**."
    )
    st.plotly_chart(make_income_chart(filtered), width="stretch")

    st.subheader("Yearly Economic Growth")
    st.markdown(
        "**What it shows:** Outside the 2020–2021 COVID years, Cambodia grew **5.89%** a year "
        "in 2019–2025 — slower than Vietnam (**7.19%**), but much faster than Thailand (**2.48%**)."
    )
    st.plotly_chart(make_growth_chart(filtered), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Factories & Manufacturing")
        st.markdown(
            "**What it shows:** Cambodia's factory share jumped from **9.1%** (1995) to **29.0%** (2025), "
            "similar to Vietnam's rise (**18.8%** in 2005 to **24.5%**), while Thailand slipped from "
            "**26.2%** to **23.7%**."
        )
        st.plotly_chart(make_manufacturing_chart(filtered), width="stretch")

    with c2:
        st.subheader("Farming & Agriculture")
        st.markdown(
            "**What it shows:** Cambodia moved away from farming quickly (**47.7%** down to **16.1%**), "
            "just like Vietnam (**27.2%** down to **11.6%**). Thailand stayed near **9%** the whole time."
        )
        st.plotly_chart(make_agriculture_chart(filtered), width="stretch")

with tab_models:
    st.subheader("Predicting Next Year's Growth (Lower Error = Better)")
    st.markdown(
        f"- **Goal:** Use this year's numbers to predict **next year's GDP growth** in the same country.\n"
        f"- **Time split (no peeking ahead):** Learn on **1996–2012** ({stats['split_counts']['train_rows']} rows), "
        f"pick best indicators on **2013–2018** ({stats['split_counts']['val_rows']} rows), "
        f"and run one final test on **2019–2025** ({stats['split_counts']['test_rows']} rows).\n"
        f"- **Simple guess to beat:** Always predict the past average (**{stats['baseline_train_mean']:.2f}%**).\n"
        f"- **Error score (MAE):** Average miss in percentage points. Smaller is better."
    )

    disp_summary = summary_df[["model", "features", "train_mae", "val_mae"]].copy()
    disp_summary["model"] = disp_summary["model"].map(pretty_model_name)
    disp_summary["features"] = disp_summary["features"].map(pretty_features)
    disp_summary["train_mae"] = disp_summary["train_mae"].round(2)
    disp_summary["val_mae"] = disp_summary["val_mae"].round(2)
    disp_summary.columns = [
        "Model",
        "Indicators Used",
        "Learning Error (<=2012)",
        "Practice Error (2013–2018)",
    ]
    st.dataframe(disp_summary, width="stretch", hide_index=True)

    st.subheader("Breadth-First Search (BFS): All 31 Indicator Combinations Tested")
    st.markdown(
        "BFS tests every possible combination of the 5 indicators in order: "
        "first 1 indicator at a time, then pairs, up to all 5 (31 sets per model). "
        "**Simpler 2-indicator models beat using all 5 indicators.**"
    )

    bfs_plot = bfs_df.copy()
    bfs_plot["Model"] = bfs_plot["model"].map(pretty_model_name)
    bfs_plot["Indicators"] = bfs_plot["indicators"].map(pretty_features)
    bfs_plot["Number of Indicators"] = bfs_plot["subset_size"]
    bfs_plot["Practice Error (MAE)"] = bfs_plot["val_mae"].round(3)

    fig_bfs = px.scatter(
        bfs_plot,
        x="bfs_order",
        y="val_mae",
        color="Model",
        symbol="Number of Indicators",
        hover_data=["Indicators", "Practice Error (MAE)"],
        labels={
            "bfs_order": "Search Step (1–5: 1 indicator, 6–15: 2 indicators, ..., 31: all 5)",
            "val_mae": "Practice Error (2013–2018, lower is better)",
        },
        template="plotly_white",
    )
    fig_bfs.add_hline(
        y=float(summary_df.loc[summary_df["model"] == "Baseline (Train Mean)", "val_mae"].iloc[0]),
        line_dash="dot",
        line_color="#555555",
        annotation_text="Simple Guess Error (1.93)",
    )
    st.plotly_chart(fig_bfs, width="stretch")

    col_r, col_t = st.columns(2)
    with col_r:
        st.markdown("**Best 5 Indicator Sets — Ridge Model**")
        top_r = (
            bfs_plot[bfs_plot["model"] == "Ridge (StandardScaler)"]
            .sort_values(["val_mae", "subset_size"])
            .head(5)[["Number of Indicators", "Indicators", "Practice Error (MAE)"]]
        )
        st.dataframe(top_r, width="stretch", hide_index=True)
    with col_t:
        st.markdown("**Best 5 Indicator Sets — Decision Tree**")
        top_t = (
            bfs_plot[bfs_plot["model"] == "DecisionTree (max_depth=2)"]
            .sort_values(["val_mae", "subset_size"])
            .head(5)[["Number of Indicators", "Indicators", "Practice Error (MAE)"]]
        )
        st.dataframe(top_t, width="stretch", hide_index=True)

with tab_test:
    st.subheader("Final Test Results (2019–2025, Tested Once)")
    test_summary = summary_df[summary_df["test_mae_all"].notna()][
        ["model", "features", "val_mae", "test_mae_all", "test_mae_covid_2020_2021", "test_mae_non_covid"]
    ].copy()
    test_summary["model"] = test_summary["model"].map(pretty_model_name)
    test_summary["features"] = test_summary["features"].map(pretty_features)
    for col in ["val_mae", "test_mae_all", "test_mae_covid_2020_2021", "test_mae_non_covid"]:
        test_summary[col] = test_summary[col].round(2)
    test_summary.columns = [
        "Model",
        "Indicators Used",
        "Practice Error (2013–18)",
        "Final Test Error (All 2019–25)",
        "COVID Years Error (2020–21)",
        "Normal Years Error",
    ]
    st.dataframe(test_summary, width="stretch", hide_index=True)

    st.markdown(
        "**Why errors jumped in 2020:** Both models beat the simple guess in normal years "
        "(**1.43** and **1.47** vs **1.97**), and **Ridge** won overall (**2.41** vs **3.05**). "
        "The biggest misses were in **2020** (Cambodia actually fell **-3.56%** vs Ridge's **+7.21%**; "
        "Thailand fell **-6.09%** vs **+3.73%**) because past economic numbers cannot predict a sudden pandemic."
    )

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
        label_map = {
            "next_gdp_growth_pct": "Actual Growth",
            "baseline_pred": "Simple Guess (5.83%)",
            "ridge_pred": "Ridge Prediction",
            "tree_pred": "Decision Tree Prediction",
        }
        melted["series"] = melted["series"].map(label_map)
        fig_test = px.line(
            melted,
            x="target_year",
            y="growth_pct",
            color="series",
            facet_col="country",
            markers=True,
            template="plotly_white",
            labels={"target_year": "Year", "growth_pct": "GDP Growth (%)", "series": "Line"},
        )
        st.plotly_chart(fig_test, width="stretch")

        st.subheader("Year-by-Year Final Test Numbers")
        show_df = test_filtered[[
            "country",
            "target_year",
            "next_gdp_growth_pct",
            "baseline_pred",
            "ridge_pred",
            "tree_pred",
            "ridge_abs_err",
            "tree_abs_err",
            "is_covid",
        ]].copy()
        for col in [
            "next_gdp_growth_pct",
            "baseline_pred",
            "ridge_pred",
            "tree_pred",
            "ridge_abs_err",
            "tree_abs_err",
        ]:
            show_df[col] = show_df[col].round(2)
        show_df["is_covid"] = show_df["is_covid"].map({True: "Yes", False: "No"})
        show_df.columns = [
            "Country",
            "Year",
            "Actual Growth (%)",
            "Simple Guess (%)",
            "Ridge Guess (%)",
            "Tree Guess (%)",
            "Ridge Error",
            "Tree Error",
            "COVID Year?",
        ]
        st.dataframe(show_df, width="stretch", hide_index=True)
    else:
        st.info("Move the year slider on the left to include 2019–2025 to see final test results.")

with tab_notes:
    st.subheader("How We Cleaned the Data")
    st.markdown(
        "- **Started with:** World Bank raw file (4,835 rows across 10 countries).\n"
        "- **Cleaned table:** 93 rows for Cambodia, Vietnam, and Thailand from 1995 to 2025 (0 duplicates).\n"
        "- **Only missing data:** Vietnam's manufacturing share is missing for **1995–2004** (10 years).\n"
        "- **How we handled it:** We did **not** guess those 10 missing years. Charts leave that gap blank, "
        "and models use the **80 complete rows** so all 31 indicator sets are tested fairly on the exact same data."
    )

    st.subheader("Main Answer: Vietnam's Path or Thailand's?")
    st.markdown(
        "- **Closer to Vietnam right now:** Cambodia's factories grew fast (**9.1%** to **29.0%**), "
        "farming shrank (**47.7%** to **16.1%**), investment (**31.5%**) and foreign investment (**9.7%**) "
        "are high, and growth outside COVID averaged **5.89%** (vs Thailand's **2.48%**).\n"
        "- **Stay careful (what this data cannot prove):** Cambodia's 2025 income (**$2,750**) is still "
        "much lower than Vietnam's (**$4,970**), growth cooled after 2018 (down from **7.97%**), and these "
        "5 indicators do not measure education, research, or high-tech exports — so we cannot prove Cambodia "
        "will avoid slowing down later."
    )

st.caption("Source: World Bank World Development Indicators (CC BY 4.0) via Gapminder's GitHub mirror.")
