"""Scenario math for Cambodia reaching upper-middle income (World Bank FY2027 line).

Important rules:
- Income is Cambodia's GNI per capita in current US$ (2025 = $2,750).
- Target is the World Bank FY2027 upper-middle-income line ($4,636).
- Do NOT put real GDP growth predictions into this formula: GDP growth is after
  inflation, while GNI per capita and the target line are in current US dollars.
- Outputs are scenarios ("what if" paths), not forecasts.
"""

import math
import pandas as pd

CLEAN_PATH = "data/clean.csv"
START_YEAR = 2025
START_INCOME_USD = 2750.0
TARGET_INCOME_USD = 4636.0  # World Bank FY2027 upper-middle-income line (2025 threshold)

# Three scenarios (fast, middle, slow) grounded in Cambodia's real GNI growth history.
# Edit these rates anytime if you want to test different assumptions.
SCENARIOS = [
    {
        "name": "Fast",
        "income_growth": 0.0879,   # Matches Cambodia's 2005-2025 average GNI growth (8.79%/yr)
        "target_growth": 0.0200,   # Assumed 2.0%/yr inflation adjustment to the threshold
        "reason": "Matches Cambodia's 2005–2025 income pace (8.79%/yr) with 2.0% threshold rise.",
    },
    {
        "name": "Middle",
        "income_growth": 0.0676,   # Matches Cambodia's 2015-2025 average GNI growth (6.76%/yr)
        "target_growth": 0.0200,
        "reason": "Matches Cambodia's 2015–2025 income pace (6.76%/yr) with 2.0% threshold rise.",
    },
    {
        "name": "Slow",
        "income_growth": 0.0400,   # Slowdown case: ~2 points below the 2020-2025 pace (6.05%/yr)
        "target_growth": 0.0200,
        "reason": "Slowdown scenario (4.00%/yr) if growth cools below the 2020–2025 pace (6.05%/yr).",
    },
]


def years_to_target(
    income: float,
    target: float,
    income_growth: float,
    target_growth: float,
) -> float | None:
    """Return years needed for income to reach a moving target, or None if it never catches up.

    Formula:
        years = ln(target / income) / ln((1 + income_growth) / (1 + target_growth))
    """
    if income >= target:
        return 0.0
    if income_growth <= target_growth:
        return None
    return math.log(target / income) / math.log((1.0 + income_growth) / (1.0 + target_growth))


def format_years(years: float | None) -> str:
    if years is None:
        return "never catches up"
    return f"{years:.1f} years"


def format_reach_year(years: float | None, start_year: int = START_YEAR) -> str:
    if years is None:
        return "never catches up"
    return str(int(round(start_year + years)))


def historical_gni_growth(
    df: pd.DataFrame,
    country: str = "Cambodia",
    start_years: tuple[int, ...] = (2005, 2015, 2020),
) -> pd.DataFrame:
    """Compute Cambodia's compound average yearly GNI growth since each start year."""
    sub = df[df["country"] == country].sort_values("year")
    end_row = sub.iloc[-1]
    end_year = int(end_row["year"])
    end_val = float(end_row["gni_per_capita_usd"])

    rows = []
    for sy in start_years:
        start_row = sub[sub["year"] == sy].iloc[0]
        start_val = float(start_row["gni_per_capita_usd"])
        n_years = end_year - sy
        cagr = (end_val / start_val) ** (1.0 / n_years) - 1.0
        rows.append({
            "period": f"{sy}–{end_year}",
            "years": n_years,
            "start_gni_usd": start_val,
            "end_gni_usd": end_val,
            "avg_yearly_growth": cagr,
            "avg_yearly_growth_pct": cagr * 100.0,
        })
    return pd.DataFrame(rows)


def build_scenario_table(
    income: float = START_INCOME_USD,
    target: float = TARGET_INCOME_USD,
    start_year: int = START_YEAR,
    scenarios: list[dict] = SCENARIOS,
) -> pd.DataFrame:
    """Evaluate the fast, middle, and slow scenarios into a clean table."""
    rows = []
    for s in scenarios:
        yrs = years_to_target(income, target, s["income_growth"], s["target_growth"])
        rows.append({
            "Scenario": s["name"],
            "Income Growth (%/yr)": round(s["income_growth"] * 100.0, 2),
            "Target Growth (%/yr)": round(s["target_growth"] * 100.0, 2),
            "Years to Reach Target": format_years(yrs),
            "Estimated Year": format_reach_year(yrs, start_year),
            "Why This Rate": s["reason"],
            "years_numeric": yrs,
        })
    return pd.DataFrame(rows)


def build_projection_series(
    income: float,
    target: float,
    income_growth: float,
    target_growth: float,
    start_year: int = START_YEAR,
    horizon_years: int = 35,
) -> pd.DataFrame:
    """Generate year-by-year scenario curves for Cambodia income vs the moving threshold."""
    yrs = years_to_target(income, target, income_growth, target_growth)
    if yrs is not None:
        max_h = max(15, min(50, int(math.ceil(yrs)) + 4))
    else:
        max_h = horizon_years

    rows = []
    for t in range(max_h + 1):
        rows.append({
            "year": start_year + t,
            "cambodia_income_usd": income * ((1.0 + income_growth) ** t),
            "target_threshold_usd": target * ((1.0 + target_growth) ** t),
        })
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv(CLEAN_PATH)
    kh_2025 = float(
        df[(df["country"] == "Cambodia") & (df["year"] == START_YEAR)]["gni_per_capita_usd"].iloc[0]
    )
    gap = TARGET_INCOME_USD - kh_2025

    print("=== CAMBODIA UPPER-MIDDLE INCOME SCENARIO ===")
    print(f"Start ({START_YEAR} GNI per person): ${kh_2025:,.0f}")
    print(f"Target (2025 upper-middle threshold): ${TARGET_INCOME_USD:,.0f}")
    print(f"Gap today: ${gap:,.0f}\n")

    hist = historical_gni_growth(df)
    print("Cambodia average yearly GNI per capita growth (current US$):")
    for _, r in hist.iterrows():
        print(
            f"  Since {r['period'][:4]} ({int(r['years'])} yrs): "
            f"${r['start_gni_usd']:,.0f} -> ${r['end_gni_usd']:,.0f} "
            f"= {r['avg_yearly_growth_pct']:.2f}% / year"
        )

    table = build_scenario_table(income=kh_2025, target=TARGET_INCOME_USD)
    print("\nScenarios (not forecasts):")
    print(
        table[[
            "Scenario",
            "Income Growth (%/yr)",
            "Target Growth (%/yr)",
            "Years to Reach Target",
            "Estimated Year",
        ]].to_string(index=False)
    )

    # Verify edge case: income_growth <= target_growth
    edge = years_to_target(kh_2025, TARGET_INCOME_USD, 0.02, 0.02)
    print(f"\nEdge check (income growth 2% <= target growth 2%): {format_years(edge)}")


if __name__ == "__main__":
    main()
