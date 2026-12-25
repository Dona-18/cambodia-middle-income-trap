# The Middle Income Trap in Cambodia

Research question: **Is Cambodia following Vietnam's path or Thailand's?**

## Run Locally
```bash
pip install -r requirements.txt
python3 clean_data.py     # Step 1: builds data/wdi_clean.csv
python3 charts.py         # Step 2: exports interactive HTML charts to charts/
python3 modeling.py       # Steps 3-5: runs baseline, Ridge, DecisionTree, BFS (31 subsets), and test analysis
streamlit run app.py      # Step 6: launches the interactive dashboard
```

## Project Files
- `data/wdi_raw.csv`: Raw World Bank WDI data (long format, 10 countries, 11 indicators).
- `clean_data.py` -> `data/wdi_clean.csv`: Filtered to Cambodia, Vietnam, Thailand (1995–2025), wide format, explicit gap audit.
- `charts.py` -> `charts/`: Plotly charts for income, GDP growth, manufacturing, and agriculture.
- `modeling.py` -> `data/bfs_results.csv`, `data/model_summary.csv`, `data/test_predictions.csv`, `data/analysis_stats.json`: Time-split modeling, BFS over all 31 indicator subsets per model, and single hold-out test evaluation (2019–2025).
- `app.py`: Streamlit dashboard with country/year filters, comparison charts, BFS explorer, and COVID error analysis.
- `slides.md`: 8-slide presentation deck grounded in computed outputs.

## Publish (GitHub + Streamlit Cloud)
1. Initialize git (if needed), commit all files, and push to a public GitHub repository:
   ```bash
   git init
   git add .
   git commit -m "Complete Cambodia middle income trap project"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<your-repo>.git
   git push -u origin main
   ```
2. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, select your repository, and set the main file path to `app.py`.

## Contributions (AI Use Citation)
- **Starter template:** Claude (Anthropic) created `get_data.py`, `data/wdi_raw.csv`, initial `app.py`, and initial `README.md`.
- **AI assistance (Antigravity / Gemini):** Wrote `clean_data.py`, `charts.py`, `modeling.py`, rebuilt `app.py`, updated `requirements.txt` and `README.md`, and drafted `slides.md` after the user explicitly requested full end-to-end completion; all numbers were computed directly from `data/wdi_raw.csv`.
- **My work:** Defined the research question, countries, indicators, split design, model/BFS specifications, reviewed outputs, and prepared final presentation/deployment.
