"""Plotly chart builders for The Middle Income Trap in Cambodia.

Historical comparison charts (Cambodia, with Vietnam and Thailand as comparison lines):
1. Income per person (GNI, current US$, with $4,636 labelled "2025 threshold")
2. Yearly GDP growth (%)
3. Manufacturing (% of GDP)
4. Agriculture (% of GDP)
5. Investment (% of GDP)
6. Foreign direct investment / FDI (% of GDP)

Scenario chart:
7. Cambodia income scenario vs moving upper-middle threshold

Run directly (`python3 charts.py`) to export standalone HTML charts to charts/.
"""

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from projection import TARGET_INCOME_USD

CLEAN_PATH = "data/clean.csv"
CHARTS_DIR = Path("charts")

COUNTRY_COLORS = {
    "Cambodia": "#1f77b4",
    "Vietnam": "#2ca02c",
    "Thailand": "#d62728",
}


def _style_fig(fig: go.Figure, title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title=y_title,
        legend_title_text="Country",
        hovermode="x unified",
        template="plotly_white",
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def make_income_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        df,
        x="year",
        y="gni_per_capita_usd",
        color="country",
        color_discrete_map=COUNTRY_COLORS,
        markers=True,
    )
    fig.add_hline(
        y=TARGET_INCOME_USD,
        line_dash="dot",
        line_color="#555555",
        annotation_text="2025 threshold ($4,636)",
        annotation_position="top left",
    )
    return _style_fig(
        fig,
        "Income per Person (Current US$) — Vietnam & Thailand Shown for Comparison",
        "GNI per capita (current US$)",
    )


def make_projection_chart(
    proj_df: pd.DataFrame,
    years_needed: float | None,
    start_year: int = 2025,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=proj_df["year"],
            y=proj_df["cambodia_income_usd"],
            mode="lines+markers",
            name="Cambodia income scenario",
            line=dict(color=COUNTRY_COLORS["Cambodia"], width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=proj_df["year"],
            y=proj_df["target_threshold_usd"],
            mode="lines",
            name="Upper-middle threshold",
            line=dict(color="#d62728", width=2, dash="dot"),
        )
    )

    if years_needed is not None:
        cross_year = start_year + years_needed
        cross_val = float(proj_df["cambodia_income_usd"].iloc[0]) * (
            (proj_df["cambodia_income_usd"].iloc[1] / proj_df["cambodia_income_usd"].iloc[0])
            ** years_needed
        )
        fig.add_vline(
            x=cross_year,
            line_dash="dash",
            line_color="#2ca02c",
            annotation_text=f"Reaches threshold (~{cross_year:.1f})",
            annotation_position="top right",
        )
        fig.add_trace(
            go.Scatter(
                x=[cross_year],
                y=[cross_val],
                mode="markers",
                name="Crossing point",
                marker=dict(color="#2ca02c", size=11, symbol="diamond"),
            )
        )
        title = f"Income Scenario: Reaches Upper-Middle Threshold in {years_needed:.1f} Years"
    else:
        title = "Income Scenario: Never Catches Up (Income Growth <= Target Growth)"

    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title="Current US$ per person",
        legend_title_text="Line",
        hovermode="x unified",
        template="plotly_white",
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def make_growth_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        df,
        x="year",
        y="gdp_growth_pct",
        color="country",
        color_discrete_map=COUNTRY_COLORS,
        markers=True,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#888888")
    if not df.empty and df["year"].min() <= 2021 and df["year"].max() >= 2020:
        fig.add_vrect(
            x0=2019.5,
            x1=2021.5,
            fillcolor="rgba(200, 50, 50, 0.08)",
            line_width=0,
            annotation_text="COVID-19",
            annotation_position="top left",
        )
    return _style_fig(fig, "Yearly GDP Growth (% after inflation)", "GDP growth (% per year)")


def make_manufacturing_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        df,
        x="year",
        y="manufacturing_pct_gdp",
        color="country",
        color_discrete_map=COUNTRY_COLORS,
        markers=True,
    )
    fig.update_traces(connectgaps=False)
    return _style_fig(
        fig,
        "Factories & Manufacturing (% of GDP) — Vietnam starts in 2005",
        "Manufacturing (% of GDP)",
    )


def make_agriculture_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        df,
        x="year",
        y="agriculture_pct_gdp",
        color="country",
        color_discrete_map=COUNTRY_COLORS,
        markers=True,
    )
    return _style_fig(
        fig,
        "Farming & Agriculture (% of GDP)",
        "Agriculture (% of GDP)",
    )


def make_investment_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        df,
        x="year",
        y="investment_pct_gdp",
        color="country",
        color_discrete_map=COUNTRY_COLORS,
        markers=True,
    )
    return _style_fig(
        fig,
        "Investment (% of GDP)",
        "Investment (% of GDP)",
    )


def make_fdi_chart(df: pd.DataFrame) -> go.Figure:
    fig = px.line(
        df,
        x="year",
        y="fdi_pct_gdp",
        color="country",
        color_discrete_map=COUNTRY_COLORS,
        markers=True,
    )
    fig.add_hline(y=0, line_dash="dash", line_color="#888888")
    return _style_fig(
        fig,
        "Foreign Direct Investment — FDI (% of GDP)",
        "FDI (% of GDP)",
    )


def export_all_charts() -> None:
    df = pd.read_csv(CLEAN_PATH)
    CHARTS_DIR.mkdir(exist_ok=True)

    outputs = {
        "income.html": make_income_chart(df),
        "growth.html": make_growth_chart(df),
        "manufacturing.html": make_manufacturing_chart(df),
        "agriculture.html": make_agriculture_chart(df),
        "investment.html": make_investment_chart(df),
        "fdi.html": make_fdi_chart(df),
    }
    for filename, fig in outputs.items():
        path = CHARTS_DIR / filename
        fig.write_html(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    export_all_charts()
