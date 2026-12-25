# The Middle Income Trap in Cambodia

Research question: **How long could Cambodia take to reach upper-middle income, and what could slow it down?**

*(Vietnam and Thailand are included only as comparison lines and extra training data for the models.)*

## Run Locally
```bash
pip install -r requirements.txt
python3 clean.py          # Cleans data/wdi_raw.csv -> data/clean.csv
python3 projection.py     # Computes Cambodia's past GNI growth and fast/middle/slow scenarios
python3 charts.py         # Exports 6 historical Plotly HTML charts to charts/
python3 modeling.py       # Runs baseline, Ridge, DecisionTree, BFS (31 sets each), and 2019+ test
streamlit run app.py      # Launches the interactive dashboard
```

## Project Files
- `data/wdi_raw.csv`: Raw World Bank WDI data (long format, 10 countries, 11 indicators).
- `clean.py` -> `data/clean.csv`: Filtered to Cambodia, Vietnam, and Thailand (1995–2025, 93 rows, 0 duplicates). Only gap is Vietnam's `manufacturing_pct_gdp` (1995–2004), left as `NaN` in charts and dropped inside `modeling.py` (80 complete rows).
- `projection.py`: Computes Cambodia's compound yearly GNI growth since 2005 (`8.79%`), 2015 (`6.76%`), and 2020 (`6.05%`), and evaluates fast/middle/slow scenarios for closing the `$2,750` -> `$4,636` gap (`years = ln(target/income) / ln((1+g_inc)/(1+g_tgt))`; returns `"never catches up"` when `g_inc <= g_tgt`). Does **not** plug real GDP growth predictions into the formula because GDP growth is after inflation while GNI is in current US dollars.
- `charts.py` -> `charts/`: Plotly charts for income (`$4,636` labelled `"2025 threshold"`), GDP growth, manufacturing, agriculture, investment, FDI, and the scenario chart.
- `modeling.py` -> `data/bfs_results.csv`, `data/model_summary.csv`, `data/test_predictions.csv`, `data/analysis_stats.json`: Predicts next year's GDP growth (Train `<=2012`, Validation `2013–2018`, Test `2019–2025` used once), using Ridge (`StandardScaler`), `DecisionTreeRegressor(max_depth=2)`, average-growth baseline, MAE, and BFS over all 31 indicator sets per model.
- `app.py`: Streamlit dashboard ordered in 6 sections: (1) income/target/gap, (2) 3-country income chart with `"2025 threshold"`, (3) interactive scenario sliders & chart, (4) scenario table, (5) 5 slowdown-risk charts, and (6) model & BFS results.
- `slides.md` & `presentation_script.md`: 8-slide outline and casual speaking script matched to the research question.

## Publish (GitHub + Streamlit Cloud)
1. Push changes to `https://github.com/Dona-18/cambodia-middle-income-trap` (`main`).
2. At [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, pick `Dona-18/cambodia-middle-income-trap`, branch `main`, main file `app.py`, and click **Deploy**.

## Contributions (AI Use Citation)
- **Starter template:** Claude (Anthropic) created `get_data.py`, `data/wdi_raw.csv`, initial `app.py`, and initial `README.md`.
- **AI assistance (Antigravity / Gemini):** Built `clean.py`, `projection.py`, `charts.py`, `modeling.py`, `app.py`, `slides.md`, `presentation_script.md`, and updated `requirements.txt` and `README.md` at the user's request; every result was computed directly from `data/wdi_raw.csv`.
- **My work:** Defined the research question, countries, indicators, split design, scenario formula, dashboard layout, reviewed all outputs, and managed deployment/presentation.
