"""Step 1: Clean World Bank WDI data for Cambodia, Vietnam, and Thailand (1995+).

Reads data/wdi_raw.csv (long format), filters to the 3 study countries, 1995+,
and selected indicators, reshapes to wide format to reveal implicit missing-row
gaps, reports missing values, and saves data/wdi_clean.csv.
"""

import pandas as pd

RAW_PATH = "data/wdi_raw.csv"
CLEAN_PATH = "data/wdi_clean.csv"

COUNTRIES = ["Cambodia", "Vietnam", "Thailand"]
START_YEAR = 1995

MODEL_INDICATORS = [
    "gdp_growth_pct",
    "manufacturing_pct_gdp",
    "agriculture_pct_gdp",
    "investment_pct_gdp",
    "fdi_pct_gdp",
]
CHART_EXTRA_INDICATORS = [
    "gni_per_capita_usd",
    "gdp_per_capita_real",
]
ALL_INDICATORS = CHART_EXTRA_INDICATORS + MODEL_INDICATORS


def clean_wdi() -> pd.DataFrame:
    raw = pd.read_csv(RAW_PATH)

    # Filter to study countries, period, and required indicators
    filtered = raw[
        raw["country"].isin(COUNTRIES)
        & (raw["year"] >= START_YEAR)
        & raw["indicator"].isin(ALL_INDICATORS)
    ].copy()

    # Verify there are no duplicate (country, year, indicator) rows
    dups = filtered.duplicated(subset=["country", "year", "indicator"]).sum()
    if dups:
        filtered = filtered.drop_duplicates(subset=["country", "year", "indicator"])

    # Pivot from long to wide so missing country-year rows become explicit NaNs
    wide = (
        filtered.pivot(index=["country", "year"], columns="indicator", values="value")
        .reset_index()
    )
    wide.columns.name = None

    # Reindex to a full (country x year) grid so completely missing years are visible
    max_year = int(wide["year"].max())
    full_index = pd.MultiIndex.from_product(
        [COUNTRIES, range(START_YEAR, max_year + 1)],
        names=["country", "year"],
    )
    wide = wide.set_index(["country", "year"]).reindex(full_index).reset_index()
    wide = wide[["country", "year"] + ALL_INDICATORS]

    # Sort cleanly and add next-year GDP growth target within each country
    wide = wide.sort_values(["country", "year"]).reset_index(drop=True)
    wide["next_gdp_growth_pct"] = wide.groupby("country")["gdp_growth_pct"].shift(-1)
    wide["target_year"] = wide["year"] + 1

    # Gap-handling policy:
    # 1) Keep missing values (Vietnam manufacturing_pct_gdp 1995-2004) as NaN in
    #    data/wdi_clean.csv rather than backfilling or interpolating 10 leading
    #    years, which would invent pre-2005 industrialization history.
    # 2) Charts plot available observations with honest gaps.
    # 3) Modeling scripts drop rows with missing features or missing target
    #    (complete-case rows across the 5 indicators) so all 31 BFS subsets
    #    train and validate on the exact same rows.
    wide.to_csv(CLEAN_PATH, index=False)

    print(f"Saved {len(wide)} rows to {CLEAN_PATH} ({START_YEAR}-{max_year}).")
    print(f"Duplicates removed: {dups}")
    print("\nMissing values per country (excluding next_gdp_growth_pct for final year):")
    missing_table = wide.groupby("country")[ALL_INDICATORS].apply(lambda g: g.isna().sum())
    print(missing_table.to_string())

    print("\nExact missing indicator years:")
    for country in COUNTRIES:
        sub = wide[wide["country"] == country]
        for col in ALL_INDICATORS:
            years = sub.loc[sub[col].isna(), "year"].tolist()
            if years:
                print(f"  {country} | {col}: {years[0]}-{years[-1]} ({len(years)} years)")

    model_complete = wide.dropna(subset=MODEL_INDICATORS + ["next_gdp_growth_pct"])
    print(
        f"\nComplete-case rows ready for modeling: {len(model_complete)} "
        f"(dropped {len(wide) - len(model_complete)} rows: "
        "3 final-year rows without next-year target + 10 Vietnam 1995-2004 rows missing manufacturing)."
    )
    return wide


if __name__ == "__main__":
    clean_wdi()
