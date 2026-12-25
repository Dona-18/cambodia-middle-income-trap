"""Rebuild data/wdi_raw.csv from Gapminder's GitHub mirror of the World Bank's
World Development Indicators (WDI). The data is NOT cleaned: that step is yours."""
import pandas as pd

BASE = ("https://raw.githubusercontent.com/open-numbers/"
        "ddf--world_bank--world_development_indicators/master/datapoints/"
        "ddf--datapoints--{}--by--economy--year.csv")

INDICATORS = {  # WDI code: readable name
    "NY.GNP.PCAP.CD": "gni_per_capita_usd",       # Atlas method, sets the income group
    "NY.GDP.PCAP.KD": "gdp_per_capita_real",      # constant US$
    "NY.GDP.MKTP.KD.ZG": "gdp_growth_pct",
    "NV.IND.MANF.ZS": "manufacturing_pct_gdp",
    "NV.AGR.TOTL.ZS": "agriculture_pct_gdp",
    "TX.VAL.TECH.MF.ZS": "hightech_exports_pct",  # % of manufactured exports
    "GB.XPD.RSDV.GD.ZS": "rnd_pct_gdp",
    "SE.SEC.ENRR": "secondary_enrol_pct",         # gross, can exceed 100
    "SE.TER.ENRR": "tertiary_enrol_pct",
    "NE.GDI.FTOT.ZS": "investment_pct_gdp",
    "BX.KLT.DINV.WD.GD.ZS": "fdi_pct_gdp",
}
COUNTRIES = {"KHM": "Cambodia", "VNM": "Vietnam", "LAO": "Laos", "THA": "Thailand",
             "MYS": "Malaysia", "IDN": "Indonesia", "PHL": "Philippines",
             "BGD": "Bangladesh", "CHN": "China", "KOR": "South Korea"}

frames = []
for code, name in INDICATORS.items():
    slug = code.lower().replace(".", "_")
    d = pd.read_csv(BASE.format(slug))
    d = d[d["economy"].str.upper().isin(COUNTRIES)]
    frames.append(pd.DataFrame({
        "country_code": d["economy"].str.upper(),
        "country": d["economy"].str.upper().map(COUNTRIES),
        "year": d["year"], "indicator_code": code, "indicator": name,
        "value": d[slug]}))
out = pd.concat(frames).sort_values(["indicator", "country", "year"])
out.to_csv("data/wdi_raw.csv", index=False)
print(f"{len(out):,} rows saved to data/wdi_raw.csv")
