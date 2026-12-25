# Slide Deck: The Middle Income Trap in Cambodia

---

## Slide 1: Title & Introduction
**The Middle Income Trap in Cambodia**
*Is Cambodia Following Vietnam's Path or Thailand's?*

- **Countries studied:** Cambodia, Vietnam, and Thailand (1995–2025)
- **What is the middle-income trap?** When a fast-growing economy reaches middle income and then slows down instead of climbing to high income.
- **Why this comparison matters:** In 1995, Cambodia and Vietnam both had a GNI per capita of **$260**, while Thailand stood at **$2,750** — the exact income level Cambodia reached in 2025.

---

## Slide 2: Problem & Objectives
**Research Question:** Does Cambodia's growth and economic structure look more like Vietnam's rapid catch-up or Thailand's slowdown?

**Objectives:**
1. Clean and audit World Bank data (1995–2025) for Cambodia, Vietnam, and Thailand.
2. Compare income, GDP growth, manufacturing, and agriculture trajectories.
3. Predict next-year GDP growth using **Ridge (StandardScaler)** and **DecisionTree (max_depth=2)** against a simple training-mean baseline.
4. Use **Breadth-First Search (BFS)** over all 31 non-empty subsets of 5 indicators to select the best feature set per model.
5. Evaluate once on 2019–2025 (including COVID years) and publish an interactive Streamlit dashboard.

---

## Slide 3: Dataset & Sources
- **Source:** World Bank World Development Indicators (CC BY 4.0), accessed via Gapminder's GitHub mirror (`data/wdi_raw.csv`).
- **Scope:** 3 countries (Cambodia, Vietnam, Thailand), 1995–2025 (**93 country-year rows**).
- **Target variable:** Next year's GDP growth (`next_gdp_growth_pct`) within the same country.
- **5 Modeling Indicators:** `gdp_growth_pct`, `manufacturing_pct_gdp`, `agriculture_pct_gdp`, `investment_pct_gdp`, `fdi_pct_gdp`.
- **Income Reference:** `gni_per_capita_usd` (Atlas method, compared against FY2027 World Bank thresholds: $1,176 lower-middle, $4,636 upper-middle, $14,376 high income).

---

## Slide 4: Tools & Architecture
- **Python & pandas:** Filtering, long-to-wide pivoting, gap auditing, and lagged target creation (`clean_data.py`).
- **scikit-learn:** `StandardScaler` + `Ridge`, `DecisionTreeRegressor(max_depth=2)`, and Mean Absolute Error (`modeling.py`).
- **Custom BFS (`collections.deque`):** Level-order traversal of all $2^5 - 1 = 31$ indicator subsets per model.
- **Plotly:** Interactive line, scatter, and actual-vs-predicted comparison charts (`charts.py`).
- **Streamlit, GitHub & Streamlit Cloud:** Web dashboard (`app.py`) with country/year filters and public cloud deployment.

---

## Slide 5: Cleaning & Analysis
**Data Cleaning (`clean_data.py`):**
- Reshaped long format to a full 3 × 31 wide grid (93 rows; 0 duplicates).
- Found **10 missing values**: Vietnam's `manufacturing_pct_gdp` for **1995–2004**.
- **Gap rule:** Kept as `NaN` in charts (no backfilling/interpolation across 10 leading years) and used **80 complete-case rows** for modeling so all 31 BFS subsets share the exact same rows.

**Time Splits & BFS Results (`modeling.py`, metric = MAE):**
- **Splits by target year (zero leakage):** Train `<= 2012` (41 rows), Validation `2013–2018` (18 rows), Test `2019–2025` (21 rows, used once).
- **Baseline (train mean = 5.83%):** Val MAE = **1.934**
- **All 5 indicators:** Ridge Val MAE = **1.660** | DecisionTree Val MAE = **2.279**
- **BFS Best (31 subsets each):**
  - **Ridge:** `gdp_growth_pct` + `fdi_pct_gdp` -> Val MAE = **0.996**
  - **DecisionTree:** `agriculture_pct_gdp` + `investment_pct_gdp` -> Val MAE = **1.193**

---

## Slide 6: Interactive Dashboard
**Streamlit App (`app.py`) Features:**
- **Sidebar Controls:** Multi-country selector (Cambodia, Vietnam, Thailand) and interactive year slider (1995–2025).
- **Tab 1 — Country Comparison:** KPI cards + 4 Plotly charts (GNI per capita, GDP growth with COVID highlight, manufacturing, agriculture) with one-sentence findings.
- **Tab 2 — Models & BFS Search:** Validation comparison table + scatter plot of all 31 BFS subsets by visit order and subset size.
- **Tab 3 — Final Test & COVID Errors:** Faceted Actual vs Predicted chart (2019–2025) and per-year error table.
- **Tab 4 — Cleaning & Conclusions:** Gap-handling documentation and balanced research takeaways.

---

## Slide 7: Findings (Structural Trends & Final Test)
**Structural Comparison (1995 vs 2025):**
- **Income (GNI/cap):** Cambodia `$260 -> $2,750`; Vietnam `$260 -> $4,970`; Thailand `$2,750 -> $7,690`.
- **Growth (2019–2025 ex-COVID):** Vietnam **7.19%** > Cambodia **5.89%** > Thailand **2.48%**.
- **Manufacturing (% GDP):** Cambodia rose **9.1% -> 29.0%**, Vietnam **18.8% (2005) -> 24.5%**, Thailand dipped **26.2% -> 23.7%**.
- **Agriculture (% GDP):** Cambodia fell **47.7% -> 16.1%**, Vietnam **27.2% -> 11.6%**, Thailand stayed near **8.7%**.

**Final Test Results (2019–2025, Used Once — MAE in percentage points):**
| Model | Overall Test MAE | COVID (2020–2021) | Non-COVID (2019, 2022–2025) |
|---|---:|---:|---:|
| Baseline (5.83%) | 3.052 | 5.759 | 1.969 |
| **Ridge (BFS Best)** | **2.407** | **4.850** | **1.430** |
| DecisionTree (BFS Best) | 2.831 | 6.227 | 1.472 |

- **COVID error driver:** Largest misses were **2020** (Cambodia actual `-3.56%` vs Ridge `+7.21%`, error `10.76` pp; Thailand `-6.09%` vs `+3.73%`, error `9.82` pp) — lagged macro data cannot predict an external pandemic shock.

---

## Slide 8: Conclusion & Limitations
**Answer to the Research Question:**
- On **structural momentum** (rising manufacturing, shrinking agriculture, high investment at 31.5% and FDI at 9.7% of GDP, and 5.89% non-COVID growth), Cambodia currently tracks **closer to Vietnam's catch-up path than Thailand's stagnation**.
- **Best predictive model:** BFS-selected **Ridge (`gdp_growth_pct`, `fdi_pct_gdp`)** achieved the lowest validation MAE (**0.996**) and test MAE (**2.407** overall; **1.430** outside COVID).

**Cautions (Do Not Overclaim):**
- Cambodia's 2025 GNI ($2,750) is still far below Vietnam ($4,970), and its non-COVID growth slowed compared to 2013–2018 (7.97%).
- Our 5 macro indicators do not capture export sophistication, R&D, or education quality, so high manufacturing share alone does not guarantee avoiding a future middle-income trap.

**AI Citation:** Built with AI assistance (Claude for starter data/script; Antigravity/Gemini for cleaning, modeling/BFS, dashboard, and slide drafting), using computed World Bank WDI outputs only.
