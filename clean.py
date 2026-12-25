"""Clean World Bank WDI data for Cambodia, Vietnam, and Thailand (1995+).

Reads data/wdi_raw.csv (long format), filters to Cambodia, Vietnam, and Thailand
from 1995 onwards, pivots to wide format so missing rows become explicit NaNs,
adds next-year GDP growth as the modeling target, and saves data/clean.csv.
"""

import pandas as pd

RAW_PATH = "data/wdi_raw.csv"
CLEAN_PATH = "data/clean.csv"

COUNTRIES = ["Cambodia", "Vietnam", "Thailand"]
START_YEAR = 1995

MODEL_INDICATORS = [
    "gdp_growth_pct",
    "manufacturing_pct_gdp",
    "agriculture_pct_gdp",
    "investment_pct_gdp",
    "fdi_pct_gdp",
]
INCOME_INDICATORS = [
    "gni_per_capita_usd",
    "gdp_per_capita_real",
]
ALL_INDICATORS = INCOME_INDICATORS + MODEL_INDICATORS


def clean_wdi() -> pd.DataFrame:
    raw = pd.read_csv(RAW_PATH)

    filtered = raw[
        raw["country"].isin(COUNTRIES)
        & (raw["year"] >= START_YEAR)
        & raw["indicator"].isin(ALL_INDICATORS)
    ].copy()

    dups = filtered.duplicated(subset=["country", "year", "indicator"]).sum()
    if dups:
        filtered = filtered.drop_duplicates(subset=["country", "year", "indicator"])

    wide = (
        filtered.pivot(index=["country", "year"], columns="indicator", values="value")
        .reset_index()
    )
    wide.columns.name = None

    max_year = int(wide["year"].max())
    full_index = pd.MultiIndex.from_product(
        [COUNTRIES, range(START_YEAR, max_year + 1)],
        names=["country", "year"],
    )
    wide = wide.set_index(["country", "year"]).reindex(full_index).reset_index()
    wide = wide[["country", "year"] + ALL_INDICATORS]

    wide = wide.sort_values(["country", "year"]).reset_index(drop=True)
    wide["next_gdp_growth_pct"] = wide.groupby("country")["gdp_growth_pct"].shift(-1)
    wide["target_year"] = wide["year"] + 1

    # Gap policy:
    # - Keep Vietnam's missing manufacturing_pct_gdp (1995-2004) as NaN in charts
    #   rather than inventing 10 leading years.
    # - Drop incomplete rows only inside modeling.py so all 31 BFS sets use the
    #   exact same complete-case observations.
    wide.to_csv(CLEAN_PATH, index=False)

    print(f"Saved {len(wide)} rows to {CLEAN_PATH} ({START_YEAR}-{max_year}).")
    print(f"Duplicates removed: {dups}")
    print("\nMissing values per country:")
    missing = wide.groupby("country")[ALL_INDICATORS].apply(lambda g: g.isna().sum())
    print(missing.to_string())

    for country in COUNTRIES:
        sub = wide[wide["country"] == country]
        for col in ALL_INDICATORS:
            years = sub.loc[sub[col].isna(), "year"].tolist()
            if years:
                print(f"  Gap: {country} | {col}: {years[0]}-{years[-1]} ({len(years)} years)")

    model_complete = wide.dropna(subset=MODEL_INDICATORS + ["next_gdp_growth_pct"])
    print(f"\nComplete rows ready for modeling: {len(model_complete)}")
    return wide


if __name__ == "__main__":
    clean_wdi()
