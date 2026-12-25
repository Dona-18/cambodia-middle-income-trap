"""Step 6: Interactive Streamlit Dashboard — The Middle Income Trap in Cambodia."""

import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

from charts import (
    COUNTRY_COLORS,
    make_agriculture_chart,
    make_growth_chart,
    make_income_chart,
    make_manufacturing_chart,
)

st.set_page_config(
    page_title="The Middle Income Trap in Cambodia",
    layout="wide",
)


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
st.caption("Is Cambodia following Vietnam's catch-up path or Thailand's slowdown? (World Bank WDI, 1995–2025)")

# Sidebar filters
all_countries = ["Cambodia", "Vietnam", "Thailand"]
selected_countries = st.sidebar.multiselect(
    "Countries",
    options=all_countries,
    default=all_countries,
)
min_year, max_year = int(clean_df["year"].min()), int(clean_df["year"].max())
year_range = st.sidebar.slider("Years", min_year, max_year, (min_year, max_year))

if not selected_countries:
    st.warning("Select at least one country in the sidebar to view charts.")
    st.stop()

filtered = clean_df[
    clean_df["country"].isin(selected_countries)
    & clean_df["year"].between(year_range[0], year_range[1])
].copy()

tab_compare, tab_models, tab_test, tab_notes = st.tabs([
    "1. Country Comparison",
    "2. Models & BFS Search",
    "3. Final Test & COVID Errors",
    "4. Cleaning & Conclusions",
])

with tab_compare:
    # KPI snapshot at the end of the selected year range
    latest_year = int(filtered["year"].max())
    latest = filtered[filtered["year"] == latest_year].set_index("country")
    cols = st.columns(len(selected_countries))
    for col, country in zip(cols, selected_countries):
        if country in latest.index:
            row = latest.loc[country]
            mfg_val = row["manufacturing_pct_gdp"]
            mfg_txt = f"{mfg_val:.1f}%" if pd.notna(mfg_val) else "N/A"
            col.metric(
                f"{country} ({latest_year} GNI / cap)",
                f"${row['gni_per_capita_usd']:,.0f}",
                f"Growth: {row['gdp_growth_pct']:.2f}% | Mfg: {mfg_txt}",
            )

    st.subheader("Income Trajectory")
    st.markdown(
        "**Finding:** Cambodia and Vietnam both started at $260 GNI per capita in 1995; by 2025 "
        "Vietnam reached $4,970 (upper-middle threshold), while Cambodia reached $2,750 "
        "(matching Thailand's 1995 level) and Thailand stood at $7,690."
    )
    st.plotly_chart(make_income_chart(filtered), width="stretch")

    st.subheader("Annual GDP Growth")
    st.markdown(
        "**Finding:** Cambodia's average growth slowed from 7.97% (2013–2018) to 5.89% in non-COVID "
        "2019–2025 years—slower than Vietnam (7.19%) but well above Thailand (2.48%)."
    )
    st.plotly_chart(make_growth_chart(filtered), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Manufacturing Share of GDP")
        st.markdown(
            "**Finding:** Cambodia's manufacturing rose from 9.1% (1995) to 29.0% (2025), matching "
            "Vietnam's upward industrialization trend (18.8% in 2005 to 24.5% in 2025), while "
            "Thailand edged down from 26.2% to 23.7%."
        )
        st.plotly_chart(make_manufacturing_chart(filtered), width="stretch")

    with c2:
        st.subheader("Agriculture Share of GDP")
        st.markdown(
            "**Finding:** Cambodia shifted sharply away from agriculture (47.7% to 16.1%), echoing "
            "Vietnam's transition (27.2% to 11.6%), while Thailand stayed near 9% throughout."
        )
        st.plotly_chart(make_agriculture_chart(filtered), width="stretch")

with tab_models:
    st.subheader("Step 3 & 4: Baseline vs All-5 Models vs BFS Best (Validation: 2013–2018)")
    st.markdown(
        f"- **Target:** next year's GDP growth in the same country (`target_year = year + 1`).\n"
        f"- **Splits:** Train `<= 2012` ({stats['split_counts']['train_rows']} rows), "
        f"Validation `2013–2018` ({stats['split_counts']['val_rows']} rows), "
        f"Test `2019–2025` ({stats['split_counts']['test_rows']} rows, used once).\n"
        f"- **Baseline:** constant training-set mean growth = **{stats['baseline_train_mean']:.2f}%**."
    )

    disp_summary = summary_df[["model", "features", "train_mae", "val_mae"]].copy()
    disp_summary["train_mae"] = disp_summary["train_mae"].round(3)
    disp_summary["val_mae"] = disp_summary["val_mae"].round(3)
    st.dataframe(disp_summary, width="stretch", hide_index=True)

    st.subheader("Breadth-First Search Across All 31 Indicator Subsets (Once per Model)")
    fig_bfs = px.scatter(
        bfs_df,
        x="bfs_order",
        y="val_mae",
        color="model",
        symbol="subset_size",
        hover_data=["subset_size", "indicators", "train_mae", "val_mae"],
        labels={
            "bfs_order": "BFS Visit Order (1–5: size 1, 6–15: size 2, ..., 31: all 5)",
            "val_mae": "Validation MAE (2013–2018, percentage points)",
            "model": "Model",
        },
        template="plotly_white",
    )
    fig_bfs.add_hline(
        y=float(summary_df.loc[summary_df["model"] == "Baseline (Train Mean)", "val_mae"].iloc[0]),
        line_dash="dot",
        line_color="#555555",
        annotation_text="Baseline Val MAE (1.934)",
    )
    st.plotly_chart(fig_bfs, width="stretch")

    col_r, col_t = st.columns(2)
    with col_r:
        st.markdown("**Top 5 Ridge (StandardScaler) Subsets**")
        top_r = (
            bfs_df[bfs_df["model"] == "Ridge (StandardScaler)"]
            .sort_values(["val_mae", "subset_size"])
            .head(5)[["bfs_order", "subset_size", "indicators", "val_mae"]]
        )
        st.dataframe(top_r.round(3), width="stretch", hide_index=True)
    with col_t:
        st.markdown("**Top 5 DecisionTree (max_depth=2) Subsets**")
        top_t = (
            bfs_df[bfs_df["model"] == "DecisionTree (max_depth=2)"]
            .sort_values(["val_mae", "subset_size"])
            .head(5)[["bfs_order", "subset_size", "indicators", "val_mae"]]
        )
        st.dataframe(top_t.round(3), width="stretch", hide_index=True)

with tab_test:
    st.subheader("Step 5: Final Hold-Out Test (2019–2025, Evaluated Once)")
    test_summary = summary_df[summary_df["test_mae_all"].notna()][
        ["model", "features", "val_mae", "test_mae_all", "test_mae_covid_2020_2021", "test_mae_non_covid"]
    ].copy()
    for col in ["val_mae", "test_mae_all", "test_mae_covid_2020_2021", "test_mae_non_covid"]:
        test_summary[col] = test_summary[col].round(3)
    st.dataframe(test_summary, width="stretch", hide_index=True)

    st.markdown(
        "**Key error insight:** Overall Test MAE is dominated by the 2020 COVID shock "
        "(Cambodia actual `-3.56%` vs Ridge `+7.21%`; Thailand actual `-6.09%` vs Ridge `+3.73%`). "
        "Excluding 2020–2021, both BFS models beat the baseline (`1.43` and `1.47` vs `1.97` pp)."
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
            "next_gdp_growth_pct": "Actual GDP Growth",
            "baseline_pred": "Baseline (5.83%)",
            "ridge_pred": "Ridge (BFS Best)",
            "tree_pred": "DecisionTree (BFS Best)",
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
            labels={"target_year": "Target Year", "growth_pct": "GDP Growth (%)", "series": "Series"},
        )
        st.plotly_chart(fig_test, width="stretch")

        st.subheader("Test Predictions & Absolute Errors (Filtered)")
        show_cols = [
            "country",
            "target_year",
            "next_gdp_growth_pct",
            "baseline_pred",
            "ridge_pred",
            "tree_pred",
            "ridge_abs_err",
            "tree_abs_err",
            "is_covid",
        ]
        st.dataframe(test_filtered[show_cols].round(2), width="stretch", hide_index=True)
    else:
        st.info("Adjust the year slider to include 2019–2025 to view test-set predictions.")

with tab_notes:
    st.subheader("Data Cleaning & Gap Handling")
    st.markdown(
        "- **Raw data:** `data/wdi_raw.csv` (4,835 rows, 10 countries, 11 indicators, long format).\n"
        "- **Cleaned data:** `data/wdi_clean.csv` (93 rows: Cambodia, Vietnam, Thailand, 1995–2025, 0 duplicates).\n"
        "- **Only gap found:** Vietnam's `manufacturing_pct_gdp` is missing for 1995–2004 (10 leading years).\n"
        "- **Handling decision:** Left as `NaN` in charts (no backfilling/interpolation of 10 leading years) and "
        "dropped incomplete rows (plus 2025 rows without a 2026 target) for modeling, leaving 80 complete-case rows "
        "so all 31 BFS subsets train and validate on the exact same observations."
    )

    st.subheader("Evidence-Based Conclusion")
    st.markdown(
        "- **Where Cambodia resembles Vietnam:** Rapidly rising manufacturing share (9.1% to 29.0%), falling "
        "agriculture share (47.7% to 16.1%), high investment (31.5% of GDP) and FDI (9.7% of GDP), and solid "
        "non-COVID growth (5.89% in 2019–2025 vs Thailand's 2.48%).\n"
        "- **Important limits of the evidence:** Cambodia's 2025 GNI ($2,750) is still far below Vietnam ($4,970), "
        "post-COVID growth cooled from its 2013–2018 pace (7.97%), and these 5 macro indicators do not measure "
        "export complexity, R&D, or workforce skills. The data points closer to Vietnam's early catch-up path, "
        "but cannot prove Cambodia will avoid a middle-income slowdown later."
    )

st.caption("Source: World Bank World Development Indicators (CC BY 4.0) via Gapminder's GitHub mirror.")
