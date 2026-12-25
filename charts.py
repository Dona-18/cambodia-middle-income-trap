"""Step 2: Comparison charts for Cambodia, Vietnam, and Thailand (1995-2025).

Provides reusable Plotly figure builders for:
1. Income (GNI per capita, Atlas US$, with World Bank FY2027 thresholds)
2. Annual GDP growth (%)
3. Manufacturing (% of GDP)
4. Agriculture (% of GDP)

Run directly (`python3 charts.py`) to export standalone HTML charts to charts/.
"""

from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CLEAN_PATH = "data/wdi_clean.csv"
CHARTS_DIR = Path("charts")

COUNTRY_COLORS = {
    "Cambodia": "#1f77b4",
    "Vietnam": "#2ca02c",
    "Thailand": "#d62728",
}

# World Bank FY2027 GNI per capita cut-offs (apply to 2025 income, not earlier years)
WB_THRESHOLDS = [
    (1176, "Lower-middle ($1,176)"),
    (4636, "Upper-middle ($4,636)"),
    (14376, "High income ($14,376)"),
]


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
    if not df.empty:
        ymax = df["gni_per_capita_usd"].max()
        for threshold, label in WB_THRESHOLDS:
            if pd.notna(ymax) and threshold <= ymax * 1.35:
                fig.add_hline(
                    y=threshold,
                    line_dash="dot",
                    line_color="#666666",
                    annotation_text=label,
                    annotation_position="top left",
                )
    return _style_fig(
        fig,
        "GNI per Capita (Atlas US$, FY2027 cut-offs shown for 2025 reference)",
        "GNI per capita (current US$)",
    )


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
    # Highlight COVID shock window if within filtered years
    if not df.empty and df["year"].min() <= 2021 and df["year"].max() >= 2020:
        fig.add_vrect(
            x0=2019.5,
            x1=2021.5,
            fillcolor="rgba(200, 50, 50, 0.08)",
            line_width=0,
            annotation_text="COVID-19",
            annotation_position="top left",
        )
    return _style_fig(fig, "Annual GDP Growth (%)", "GDP growth (% per year)")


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
        "Manufacturing Value Added (% of GDP) — Vietnam starts in 2005 (1995–2004 missing)",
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
        "Agriculture, Forestry & Fishing Value Added (% of GDP)",
        "Agriculture (% of GDP)",
    )


def export_all_charts() -> None:
    df = pd.read_csv(CLEAN_PATH)
    CHARTS_DIR.mkdir(exist_ok=True)

    outputs = {
        "income.html": make_income_chart(df),
        "growth.html": make_growth_chart(df),
        "manufacturing.html": make_manufacturing_chart(df),
        "agriculture.html": make_agriculture_chart(df),
    }
    for filename, fig in outputs.items():
        path = CHARTS_DIR / filename
        fig.write_html(path)
        print(f"Saved {path}")


if __name__ == "__main__":
    export_all_charts()
