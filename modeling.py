"""Steps 3, 4, and 5: Baseline, Models, BFS Feature Search, and Final Test Analysis.

Method:
- Data: data/wdi_clean.csv (Cambodia, Vietnam, Thailand, 1995-2025)
- Target: next_gdp_growth_pct (next year's GDP growth in the same country)
- Indicators (5): gdp_growth_pct, manufacturing_pct_gdp, agriculture_pct_gdp,
                  investment_pct_gdp, fdi_pct_gdp
- Time splits by target_year (zero leakage across boundaries):
    * Train: target_year <= 2012 (predicting 1996-2012 from 1995-2011)
    * Validation: 2013 <= target_year <= 2018 (predicting 2013-2018 from 2012-2017)
    * Test: target_year >= 2019 (predicting 2019-2025 from 2018-2024) — used ONCE
- Baseline: mean next-year GDP growth in the training years
- Models:
    1) Ridge (with StandardScaler)
    2) DecisionTreeRegressor(max_depth=2, random_state=42)
- Search: Breadth-First Search (BFS) over all 31 non-empty indicator sets, once per model
- Metric: Mean Absolute Error (MAE)
"""

from collections import deque
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

CLEAN_PATH = "data/wdi_clean.csv"
INDICATORS = [
    "gdp_growth_pct",
    "manufacturing_pct_gdp",
    "agriculture_pct_gdp",
    "investment_pct_gdp",
    "fdi_pct_gdp",
]
TARGET_COL = "next_gdp_growth_pct"
COVID_YEARS = [2020, 2021]


def build_ridge() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])


def build_tree() -> DecisionTreeRegressor:
    return DecisionTreeRegressor(max_depth=2, random_state=42)


def load_splits():
    df = pd.read_csv(CLEAN_PATH)
    # Complete-case modeling table so every subset trains and validates on the exact same rows
    model_df = df.dropna(subset=INDICATORS + [TARGET_COL]).copy()

    train = model_df[model_df["target_year"] <= 2012].copy()
    val = model_df[(model_df["target_year"] >= 2013) & (model_df["target_year"] <= 2018)].copy()
    test = model_df[model_df["target_year"] >= 2019].copy()
    return df, model_df, train, val, test


def bfs_feature_search(
    model_name: str,
    model_factory,
    train: pd.DataFrame,
    val: pd.DataFrame,
    indicators: list[str],
) -> tuple[pd.DataFrame, list[str], float]:
    """Breadth-First Search over all 2^5 - 1 = 31 non-empty indicator subsets."""
    n = len(indicators)
    queue: deque[tuple[int, ...]] = deque((i,) for i in range(n))
    results = []
    order = 0

    while queue:
        idx_tuple = queue.popleft()
        order += 1
        subset = [indicators[i] for i in idx_tuple]

        model = model_factory()
        model.fit(train[subset], train[TARGET_COL])
        val_pred = model.predict(val[subset])
        val_mae = float(mean_absolute_error(val[TARGET_COL], val_pred))
        train_pred = model.predict(train[subset])
        train_mae = float(mean_absolute_error(train[TARGET_COL], train_pred))

        results.append({
            "model": model_name,
            "bfs_order": order,
            "subset_size": len(subset),
            "indicators": ", ".join(subset),
            "train_mae": train_mae,
            "val_mae": val_mae,
        })

        # Enqueue next level (size + 1) in strictly increasing index order to avoid duplicates
        last_idx = idx_tuple[-1]
        for next_idx in range(last_idx + 1, n):
            queue.append(idx_tuple + (next_idx,))

    res_df = pd.DataFrame(results)
    best_row = res_df.sort_values(["val_mae", "subset_size", "bfs_order"]).iloc[0]
    best_subset = best_row["indicators"].split(", ")
    best_val_mae = float(best_row["val_mae"])
    return res_df, best_subset, best_val_mae


def compute_descriptive_stats(full_df: pd.DataFrame) -> dict:
    stats = {}
    for country, g in full_df.groupby("country"):
        g = g.sort_values("year")
        first = g.iloc[0]
        last = g.iloc[-1]
        pre_2013 = g[g["year"] <= 2012]
        mid = g[(g["year"] >= 2013) & (g["year"] <= 2018)]
        recent = g[g["year"] >= 2019]
        recent_no_covid = g[(g["year"] >= 2019) & (~g["year"].isin(COVID_YEARS))]
        mfg_non_null = g.dropna(subset=["manufacturing_pct_gdp"])

        stats[country] = {
            "gni_1995": float(first["gni_per_capita_usd"]),
            "gni_2025": float(last["gni_per_capita_usd"]),
            "gdp_pc_real_1995": float(first["gdp_per_capita_real"]),
            "gdp_pc_real_2025": float(last["gdp_per_capita_real"]),
            "growth_mean_1995_2012": float(pre_2013["gdp_growth_pct"].mean()),
            "growth_mean_2013_2018": float(mid["gdp_growth_pct"].mean()),
            "growth_mean_2019_2025": float(recent["gdp_growth_pct"].mean()),
            "growth_mean_2019_2025_ex_covid": float(recent_no_covid["gdp_growth_pct"].mean()),
            "growth_2020": float(g.loc[g["year"] == 2020, "gdp_growth_pct"].iloc[0]),
            "growth_2021": float(g.loc[g["year"] == 2021, "gdp_growth_pct"].iloc[0]),
            "mfg_first_year": int(mfg_non_null.iloc[0]["year"]),
            "mfg_first_val": float(mfg_non_null.iloc[0]["manufacturing_pct_gdp"]),
            "mfg_2025": float(last["manufacturing_pct_gdp"]),
            "agr_1995": float(first["agriculture_pct_gdp"]),
            "agr_2025": float(last["agriculture_pct_gdp"]),
            "inv_mean_2019_2025": float(recent["investment_pct_gdp"].mean()),
            "fdi_mean_2019_2025": float(recent["fdi_pct_gdp"].mean()),
        }
    return stats


def run_all():
    full_df, model_df, train, val, test = load_splits()

    print("=== SPLIT SIZES ===")
    print(f"Complete-case rows: {len(model_df)}")
    print(f"Train (target_year <= 2012): {len(train)} rows ({int(train['target_year'].min())}-{int(train['target_year'].max())})")
    print(f"Validation (2013-2018):      {len(val)} rows ({int(val['target_year'].min())}-{int(val['target_year'].max())})")
    print(f"Test (2019+):                {len(test)} rows ({int(test['target_year'].min())}-{int(test['target_year'].max())})")

    # --- STEP 3: Baseline + All-5-indicator models on Train & Validation ---
    baseline_value = float(train[TARGET_COL].mean())
    base_train_mae = float(mean_absolute_error(train[TARGET_COL], np.full(len(train), baseline_value)))
    base_val_mae = float(mean_absolute_error(val[TARGET_COL], np.full(len(val), baseline_value)))

    ridge_all = build_ridge().fit(train[INDICATORS], train[TARGET_COL])
    ridge_all_train_mae = float(mean_absolute_error(train[TARGET_COL], ridge_all.predict(train[INDICATORS])))
    ridge_all_val_mae = float(mean_absolute_error(val[TARGET_COL], ridge_all.predict(val[INDICATORS])))

    tree_all = build_tree().fit(train[INDICATORS], train[TARGET_COL])
    tree_all_train_mae = float(mean_absolute_error(train[TARGET_COL], tree_all.predict(train[INDICATORS])))
    tree_all_val_mae = float(mean_absolute_error(val[TARGET_COL], tree_all.predict(val[INDICATORS])))

    print("\n=== STEP 3: BASELINE VS ALL-5-INDICATOR MODELS ===")
    print(f"Baseline (train mean = {baseline_value:.3f}%): Train MAE = {base_train_mae:.3f}, Val MAE = {base_val_mae:.3f}")
    print(f"Ridge (all 5):                 Train MAE = {ridge_all_train_mae:.3f}, Val MAE = {ridge_all_val_mae:.3f}")
    print(f"DecisionTree (max_depth=2, 5): Train MAE = {tree_all_train_mae:.3f}, Val MAE = {tree_all_val_mae:.3f}")

    # --- STEP 4: BFS over all 31 subsets per model ---
    ridge_bfs, ridge_best_feats, ridge_best_val_mae = bfs_feature_search(
        "Ridge (StandardScaler)", build_ridge, train, val, INDICATORS
    )
    tree_bfs, tree_best_feats, tree_best_val_mae = bfs_feature_search(
        "DecisionTree (max_depth=2)", build_tree, train, val, INDICATORS
    )
    bfs_all = pd.concat([ridge_bfs, tree_bfs], ignore_index=True)
    bfs_all.to_csv("data/bfs_results.csv", index=False)

    print("\n=== STEP 4: BFS RESULTS (31 SUBSETS PER MODEL) ===")
    print(f"Ridge visited {len(ridge_bfs)} subsets | Best Val MAE = {ridge_best_val_mae:.3f} | Features: {ridge_best_feats}")
    print(f"Tree  visited {len(tree_bfs)} subsets | Best Val MAE = {tree_best_val_mae:.3f} | Features: {tree_best_feats}")
    print("\nTop 5 Ridge subsets by Validation MAE:")
    print(ridge_bfs.sort_values(["val_mae", "subset_size"]).head(5)[["bfs_order", "subset_size", "indicators", "val_mae"]].to_string(index=False))
    print("\nTop 5 DecisionTree subsets by Validation MAE:")
    print(tree_bfs.sort_values(["val_mae", "subset_size"]).head(5)[["bfs_order", "subset_size", "indicators", "val_mae"]].to_string(index=False))

    # --- STEP 5: Final Test (2019 onwards, evaluated ONCE) ---
    ridge_best = build_ridge().fit(train[ridge_best_feats], train[TARGET_COL])
    tree_best = build_tree().fit(train[tree_best_feats], train[TARGET_COL])

    test_eval = test[["country", "year", "target_year", TARGET_COL]].copy()
    test_eval["baseline_pred"] = baseline_value
    test_eval["ridge_pred"] = ridge_best.predict(test[ridge_best_feats])
    test_eval["tree_pred"] = tree_best.predict(test[tree_best_feats])

    test_eval["baseline_abs_err"] = (test_eval[TARGET_COL] - test_eval["baseline_pred"]).abs()
    test_eval["ridge_abs_err"] = (test_eval[TARGET_COL] - test_eval["ridge_pred"]).abs()
    test_eval["tree_abs_err"] = (test_eval[TARGET_COL] - test_eval["tree_pred"]).abs()
    test_eval["is_covid"] = test_eval["target_year"].isin(COVID_YEARS)
    test_eval.to_csv("data/test_predictions.csv", index=False)

    base_test_mae = float(test_eval["baseline_abs_err"].mean())
    ridge_test_mae = float(test_eval["ridge_abs_err"].mean())
    tree_test_mae = float(test_eval["tree_abs_err"].mean())

    covid_mask = test_eval["is_covid"]
    non_covid_mask = ~covid_mask

    summary_rows = [
        {
            "model": "Baseline (Train Mean)",
            "features": f"constant ({baseline_value:.2f}%)",
            "train_mae": base_train_mae,
            "val_mae": base_val_mae,
            "test_mae_all": base_test_mae,
            "test_mae_covid_2020_2021": float(test_eval.loc[covid_mask, "baseline_abs_err"].mean()),
            "test_mae_non_covid": float(test_eval.loc[non_covid_mask, "baseline_abs_err"].mean()),
        },
        {
            "model": "Ridge (All 5)",
            "features": ", ".join(INDICATORS),
            "train_mae": ridge_all_train_mae,
            "val_mae": ridge_all_val_mae,
            "test_mae_all": np.nan,
            "test_mae_covid_2020_2021": np.nan,
            "test_mae_non_covid": np.nan,
        },
        {
            "model": "DecisionTree (All 5)",
            "features": ", ".join(INDICATORS),
            "train_mae": tree_all_train_mae,
            "val_mae": tree_all_val_mae,
            "test_mae_all": np.nan,
            "test_mae_covid_2020_2021": np.nan,
            "test_mae_non_covid": np.nan,
        },
        {
            "model": "Ridge (BFS Best)",
            "features": ", ".join(ridge_best_feats),
            "train_mae": float(mean_absolute_error(train[TARGET_COL], ridge_best.predict(train[ridge_best_feats]))),
            "val_mae": ridge_best_val_mae,
            "test_mae_all": ridge_test_mae,
            "test_mae_covid_2020_2021": float(test_eval.loc[covid_mask, "ridge_abs_err"].mean()),
            "test_mae_non_covid": float(test_eval.loc[non_covid_mask, "ridge_abs_err"].mean()),
        },
        {
            "model": "DecisionTree (BFS Best)",
            "features": ", ".join(tree_best_feats),
            "train_mae": float(mean_absolute_error(train[TARGET_COL], tree_best.predict(train[tree_best_feats]))),
            "val_mae": tree_best_val_mae,
            "test_mae_all": tree_test_mae,
            "test_mae_covid_2020_2021": float(test_eval.loc[covid_mask, "tree_abs_err"].mean()),
            "test_mae_non_covid": float(test_eval.loc[non_covid_mask, "tree_abs_err"].mean()),
        },
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("data/model_summary.csv", index=False)

    print("\n=== STEP 5: FINAL TEST EVALUATION (2019-2025, USED ONCE) ===")
    print(summary_df[summary_df["test_mae_all"].notna()][
        ["model", "val_mae", "test_mae_all", "test_mae_covid_2020_2021", "test_mae_non_covid"]
    ].to_string(index=False))

    print("\nTest MAE by Country:")
    by_country = test_eval.groupby("country")[["baseline_abs_err", "ridge_abs_err", "tree_abs_err"]].mean()
    print(by_country.to_string())

    print("\nLargest 5 Test Errors (Ridge BFS Best):")
    print(
        test_eval.sort_values("ridge_abs_err", ascending=False)
        .head(5)[["country", "target_year", TARGET_COL, "ridge_pred", "ridge_abs_err"]]
        .to_string(index=False)
    )

    print("\nLargest 5 Test Errors (DecisionTree BFS Best):")
    print(
        test_eval.sort_values("tree_abs_err", ascending=False)
        .head(5)[["country", "target_year", TARGET_COL, "tree_pred", "tree_abs_err"]]
        .to_string(index=False)
    )

    # Save full descriptive + modeling metadata JSON for slides and dashboard
    stats_payload = {
        "split_counts": {
            "total_clean_rows": int(len(full_df)),
            "complete_case_rows": int(len(model_df)),
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "test_rows": int(len(test)),
        },
        "baseline_train_mean": baseline_value,
        "ridge_best_features": ridge_best_feats,
        "ridge_coefficients": {
            feat: float(coef)
            for feat, coef in zip(ridge_best_feats, ridge_best.named_steps["model"].coef_)
        },
        "tree_best_features": tree_best_feats,
        "by_country_test_mae": by_country.to_dict(orient="index"),
        "descriptive_stats": compute_descriptive_stats(full_df),
    }
    Path("data/analysis_stats.json").write_text(json.dumps(stats_payload, indent=2))
    print("\nSaved data/bfs_results.csv, data/model_summary.csv, data/test_predictions.csv, data/analysis_stats.json")


if __name__ == "__main__":
    run_all()
