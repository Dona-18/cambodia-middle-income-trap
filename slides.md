# 8-Slide Outline: The Middle Income Trap in Cambodia

---

## Slide 1: Introduction
**The Middle Income Trap in Cambodia**
*How long could Cambodia take to reach upper-middle income, and what could slow it down?*

- **What is the middle-income trap?** When a fast-growing country slows down after reaching middle income instead of climbing further.
- **Where Cambodia stands (2025):** Income per person is **$2,750** (current US$).
- **Upper-middle target (2025 threshold):** **$4,636** (World Bank FY2027 line) — a gap of **$1,886**.
- **Scope:** Cambodia (1995–2025), with Vietnam and Thailand as comparison lines and extra model data.

---

## Slide 2: Problem & Objectives
- **Problem:** Cambodia's income has grown rapidly, yet the target line also rises over time with inflation — and slower growth or external shocks can add decades to the wait.
- **Objectives:**
  1. Clean World Bank data (1995–2025) for Cambodia, Vietnam, and Thailand (`clean.py` -> `data/clean.csv`).
  2. Build interactive catch-up **scenarios** (not forecasts) using Cambodia's current-USD income growth (`projection.py`).
  3. Explore 5 indicators linked to growth slowdowns: GDP growth, manufacturing, agriculture, investment, and FDI.
  4. Predict next-year GDP growth with **Ridge (StandardScaler)** and **DecisionTree (max_depth=2)** vs an average-growth baseline, using **BFS** over all 31 indicator sets per model.
  5. Test once on 2019–2025 (including COVID years) and share a live Streamlit dashboard.

---

## Slide 3: Dataset
- **Source:** World Bank World Development Indicators (CC BY 4.0) via Gapminder's GitHub mirror (`data/wdi_raw.csv`, 4,835 raw rows).
- **Cleaned table (`data/clean.csv`):** 3 countries (Cambodia, Vietnam, Thailand), 1995–2025 (**93 rows**, 0 duplicates).
- **Scenario variable:** `gni_per_capita_usd` (current US$ — matched to the current-USD `$4,636` threshold).
- **Model target:** Next year's real GDP growth (`next_gdp_growth_pct`) in the same country.
- **5 Model features:** `gdp_growth_pct`, `manufacturing_pct_gdp`, `agriculture_pct_gdp`, `investment_pct_gdp`, `fdi_pct_gdp`.
- **Important rule:** Real GDP growth predictions are **not** put into the income scenario formula (GDP growth is after inflation; GNI income is in current US dollars).

---

## Slide 4: Tools
- **Python & pandas:** Clean, filter, pivot, and audit gaps (`clean.py`).
- **Python `math` (`projection.py`):** Exact catch-up formula `years = ln(target/income) / ln((1 + g_inc) / (1 + g_tgt))`, returning `"never catches up"` when `g_inc <= g_tgt`.
- **scikit-learn (`modeling.py`):** `StandardScaler` + `Ridge`, `DecisionTreeRegressor(max_depth=2)`, and Mean Absolute Error (MAE).
- **Breadth-First Search (`collections.deque`):** Evaluates all $2^5 - 1 = 31$ indicator sets level by level, once per model.
- **Plotly, Streamlit & GitHub:** Interactive charts (`charts.py`) and live web dashboard (`app.py`).

---

## Slide 5: Cleaning & Analysis
- **Data Cleaning:**
  - Reshaping to wide format revealed **10 missing values**: Vietnam's `manufacturing_pct_gdp` (1995–2004).
  - Left as `NaN` in charts (no guessed history); modeling uses **80 complete rows** so all 31 BFS sets share identical rows.
- **Cambodia's Past Income Growth (Current US$ GNI per person):**
  - Since **2005** (`$510` -> `$2,750`): **8.79% / year**
  - Since **2015** (`$1,430` -> `$2,750`): **6.76% / year**
  - Since **2020** (`$2,050` -> `$2,750`): **6.05% / year**
- **Time-Split Modeling & BFS (MAE in percentage points, lower is better):**
  - Splits: Train `<= 2012` (41 rows), Validation `2013–2018` (18 rows), Final Test `2019–2025` (21 rows, used once).
  - Baseline (`5.83%` train mean): Val MAE **1.93**
  - All 5 features: Ridge Val MAE **1.66** | Decision Tree Val MAE **2.28**
  - BFS Best (31 sets each): **Ridge** (`gdp_growth_pct`, `fdi_pct_gdp`) = **1.00** | **Decision Tree** (`agriculture_pct_gdp`, `investment_pct_gdp`) = **1.19**

---

## Slide 6: Dashboard
**Streamlit App (`app.py`) — 6 Sections in Order:**
1. **Income today, target & gap:** `$2,750`, `$4,636`, and `$1,886` gap cards.
2. **Income per person chart:** Cambodia with Vietnam & Thailand comparison lines and `$4,636` labelled **"2025 threshold"**.
3. **Interactive sliders & scenario chart:** Adjust income growth and target growth to see years (or `"never catches up"`) update live.
4. **Scenario table:** Fast, Middle, and Slow scenarios side by side.
5. **What could slow it down:** All 5 charts (GDP growth, manufacturing, agriculture, investment, FDI).
6. **Model & BFS results:** Baseline/Ridge/Tree errors, 31-set BFS scatter plot, and 2019–2025 test chart.

---

## Slide 7: Findings
**Catch-Up Scenarios (Assuming 2.0%/yr Threshold Rise — Scenarios, Not Forecasts):**
| Scenario | Income Growth | Target Growth | Years | Est. Year |
|---|---:|---:|---:|---:|
| Fast (2005–2025 pace) | 8.79%/yr | 2.0%/yr | **8.1 years** | **2033** |
| Middle (2015–2025 pace) | 6.76%/yr | 2.0%/yr | **11.5 years** | **2036** |
| Slow (slowdown case) | 4.00%/yr | 2.0%/yr | **26.9 years** | **2052** |
| Stalled (`g_inc <= g_tgt`) | <= 2.0%/yr | 2.0%/yr | **never catches up** | — |

**Slowdown Signals & Final Test (2019–2025, Used Once — MAE):**
- **Growth cooled:** Cambodia's non-COVID GDP growth dropped from **7.97%** (2013–2018) to **5.89%** (2019–2025 ex-COVID), with a **-3.56%** COVID drop in 2020.
- **High external reliance:** FDI averaged **9.7%** of GDP (2019–2025) and investment **31.5%**.
- **Final Test MAE:** Baseline **3.05** (normal **1.97**, COVID **5.76**) | **Ridge BFS** **2.41** (normal **1.43**, COVID **4.85**) | **Decision Tree BFS** **2.83** (normal **1.47**, COVID **6.23**).
- **Biggest test errors:** 2020 COVID shock (Cambodia actual `-3.56%` vs Ridge `+7.21%`, error `10.76` pp; Thailand `-6.09%` vs `+3.73%`, error `9.82` pp).

---

## Slide 8: Conclusion
- **How long could it take?** Under our middle scenario (**6.76%/yr** income growth vs **2.0%/yr** threshold rise), Cambodia reaches upper-middle income in **11.5 years (~2036)** — **8.1 years (~2033)** in the fast scenario, or **26.9 years (~2052)** if growth slows to **4.0%**.
- **What could slow it down?**
  1. **Slower growth momentum:** Recent non-COVID GDP growth (**5.89%**) is already below the 2013–2018 pace (**7.97%**).
  2. **FDI and investment risks:** Both **FDI** (selected by BFS for Ridge) and **investment** (selected by BFS for Decision Tree) are linked to next-year growth — a drop in either would hurt momentum.
  3. **Sudden external shocks:** As 2020 showed (`-3.56%`), global shocks break past trends and cannot be predicted from lagged macro numbers.
  4. **Moving target:** If global inflation lifts the threshold faster than Cambodia's income grows, it **never catches up**.
- **Limitations & Future Work:** These 5 indicators predict growth rather than prove what drives it, and omit education, R&D, and export sophistication. Future work should add skills/innovation indicators once coverage improves.
- **AI Citation:** Claude (starter download/template) and Antigravity/Gemini (cleaning, projection, modeling/BFS, dashboard, slides); all numbers computed from World Bank WDI data.
