import ast
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from dagster import asset, Definitions, MaterializeResult, MetadataValue
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

os.makedirs("artifacts", exist_ok=True)

BATCH_1_MATCHES = ["J03WPY", "J03WOH", "J03WQQ", "J03WOY", "J03WR9"]
BATCH_2_MATCHES = BATCH_1_MATCHES + ["J03WMX", "J03WN1"]


@asset(group_name="ingestion")
def raw_bundesliga_matches() -> dict:
    from floodlight.io.datasets import IDSSEDataset

    batch = os.getenv("DATA_BATCH", "batch1")
    match_ids = BATCH_2_MATCHES if batch == "batch2" else BATCH_1_MATCHES
    ds = IDSSEDataset(match_id="all")

    all_events = []
    for mid in match_ids:
        events, xy, possession, ballstatus, teamsheets, pitch = ds.get(
            match_id=mid, events=True, positions=True
        )
        for half_key, teams_dict in events.items():
            xy_half = xy.get(half_key, {})
            for team_key, ev_obj in teams_dict.items():
                df_ev = ev_obj.events.copy()
                df_ev["match_id"] = mid
                df_ev["half"] = half_key
                df_ev["team"] = team_key

                # Compute tracking-based pressure features at each event's frame
                opp_key = "Away" if team_key == "Home" else "Home"
                att_xy = xy_half.get(team_key)
                def_xy = xy_half.get(opp_key)

                nearest_def, defs_5m, nearest_mate = [], [], []
                for _, row in df_ev.iterrows():
                    frame = row.get("frameclock")
                    if frame is None or pd.isna(frame):
                        gc = row.get("gameclock")
                        frame = int(float(gc) * 25) if gc is not None and not pd.isna(gc) else None

                    ax, ay = row.get("at_x"), row.get("at_y")
                    if (
                        frame is None or pd.isna(ax) or pd.isna(ay)
                        or att_xy is None or def_xy is None
                    ):
                        nearest_def.append(np.nan)
                        defs_5m.append(np.nan)
                        nearest_mate.append(np.nan)
                        continue

                    f = int(min(max(int(frame), 0), len(def_xy.xy) - 1))
                    # Defender positions at frame f (shape: N x 2)
                    d_pts = def_xy.xy[f].reshape(-1, 2)
                    d_dists = np.sqrt((d_pts[:, 0] - float(ax)) ** 2 + (d_pts[:, 1] - float(ay)) ** 2)
                    d_dists = d_dists[~np.isnan(d_dists)]
                    nearest_def.append(float(d_dists.min()) if len(d_dists) else np.nan)
                    defs_5m.append(int((d_dists <= 5.0).sum()) if len(d_dists) else 0)

                    # Teammate positions at frame f
                    a_pts = att_xy.xy[f].reshape(-1, 2)
                    a_dists = np.sqrt((a_pts[:, 0] - float(ax)) ** 2 + (a_pts[:, 1] - float(ay)) ** 2)
                    a_dists = a_dists[(~np.isnan(a_dists)) & (a_dists > 0.5)]  # exclude passer
                    nearest_mate.append(float(a_dists.min()) if len(a_dists) else np.nan)

                df_ev["nearest_defender_dist"] = nearest_def
                df_ev["defenders_within_5m"] = defs_5m
                df_ev["nearest_teammate_dist"] = nearest_mate
                print(f"[{mid} {half_key} {team_key}] valid tracking rows: {pd.notna(nearest_def).sum()}/{len(nearest_def)}")
                all_events.append(df_ev)

    raw_df = pd.concat(all_events, ignore_index=True)
    out_path = "artifacts/raw_events.parquet"
    raw_df.to_parquet(out_path, index=False)
    return {"path": out_path, "batch": batch, "n_matches": len(match_ids), "rows": len(raw_df)}


@asset(group_name="features")
def clean_pass_features(raw_bundesliga_matches: dict) -> dict:
    df = pd.read_parquet(raw_bundesliga_matches["path"])

    # Keep all Pass events (Play_Pass, ThrowIn_Play_Pass, FreeKick_Play_Pass)
    passes = df[df["eID"].astype(str).str.contains("Pass", case=False, na=False)].copy()

    # Extract real pass outcome & attributes from the qualifier dict
    def parse_qual(q):
        if isinstance(q, dict):
            return q
        if isinstance(q, str):
            try:
                return ast.literal_eval(q)
            except Exception:
                return {}
        return {}

    quals = passes["qualifier"].apply(parse_qual)
    passes["evaluation"] = quals.apply(lambda d: d.get("Evaluation"))
    passes["qual_distance"] = quals.apply(lambda d: str(d.get("Distance", "unknown")))
    passes["qual_height"] = quals.apply(lambda d: str(d.get("Height", "unknown")))
    passes["play_angle"] = pd.to_numeric(
        quals.apply(lambda d: d.get("PlayAngle")), errors="coerce"
    ).fillna(0.0)

    # Map Evaluation -> binary target: 1 = successful, 0 = unsuccessful
    passes["target"] = passes["evaluation"].map({
        "successfullyCompleted": 1,
        "unsuccessful": 0,
    })
    passes = passes.dropna(subset=["target"]).copy()
    passes["target"] = passes["target"].astype(int)

    # Compute numeric pitch coordinates & distance
    for col, default in [("at_x", 52.5), ("at_y", 34.0), ("to_x", 52.5), ("to_y", 34.0), ("minute", 45.0)]:
        passes[col] = pd.to_numeric(passes.get(col, default), errors="coerce").fillna(default)

    # Clean tracking-based pressure features (safe fallback if all NaN)
    for col, fallback in [
        ("nearest_defender_dist", 10.0),
        ("defenders_within_5m", 0.0),
        ("nearest_teammate_dist", 10.0),
    ]:
        passes[col] = pd.to_numeric(passes.get(col), errors="coerce")
        med = passes[col].median()
        passes[col] = passes[col].fillna(fallback if pd.isna(med) else med)

    passes["pass_distance"] = np.sqrt(
        (passes["to_x"] - passes["at_x"]) ** 2 + (passes["to_y"] - passes["at_y"]) ** 2
    )
    passes["pass_angle"] = np.arctan2(
        passes["to_y"] - passes["at_y"], passes["to_x"] - passes["at_x"]
    )

    feature_cols = [
        "at_x", "at_y", "pass_distance", "pass_angle", "play_angle",
        "minute", "nearest_defender_dist", "defenders_within_5m",
        "nearest_teammate_dist", "half", "qual_distance", "qual_height", "match_id"
    ]
    clean_df = passes[feature_cols + ["target"]].dropna()

    out_path = "artifacts/clean_passes.parquet"
    clean_df.to_parquet(out_path, index=False)
    return {"path": out_path, "rows": len(clean_df), "batch": raw_bundesliga_matches["batch"]}


@asset(group_name="eda")
def eda_visuals(clean_pass_features: dict) -> MaterializeResult:
    df = pd.read_parquet(clean_pass_features["path"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(data=df, x="pass_distance", hue="target", bins=30, ax=axes[0], palette="viridis")
    axes[0].set_title("Pass Distance Distribution vs. Outcome")
    axes[0].set_xlabel("Distance (m)")

    success_by_match = df.groupby("match_id")["target"].mean().sort_values()
    success_by_match.plot(kind="barh", ax=axes[1], color="#1f77b4")
    axes[1].set_title("Pass Success Rate by Match")
    axes[1].set_xlabel("Completion Rate")

    plt.tight_layout()
    plot_path = "artifacts/eda_summary.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    return MaterializeResult(metadata={"plot": MetadataValue.path(plot_path), "rows": len(df)})


def _split_and_preprocessor(path: str):
    df = pd.read_parquet(path)
    num_cols = [
        "at_x", "at_y", "pass_distance", "pass_angle", "play_angle", "minute",
        "nearest_defender_dist", "defenders_within_5m", "nearest_teammate_dist",
    ]
    cat_cols = ["half", "qual_distance", "qual_height"]
    X = df[num_cols + cat_cols]
    y = df["target"]
    strat = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)
    pre = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    return X_train, X_test, y_train, y_test, pre


def _evaluate(name: str, model, path: str) -> dict:
    t0 = time.time()
    X_train, X_test, y_train, y_test, pre = _split_and_preprocessor(path)
    pipe = Pipeline([("pre", pre), ("clf", model)])
    pipe.fit(X_train, y_train)

    train_preds = pipe.predict(X_train)
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]
    elapsed = time.time() - t0

    train_acc = accuracy_score(y_train, train_preds)
    test_acc = accuracy_score(y_test, preds)

    return {
        "model": name,
        "train_accuracy": round(float(train_acc), 4),
        "test_accuracy": round(float(test_acc), 4),
        "gap": round(float(train_acc - test_acc), 4),
        "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4) if len(np.unique(y_test)) > 1 else 0.0,
        "train_seconds": round(elapsed, 3),
    }


@asset(group_name="models")
def logistic_regression_model(clean_pass_features: dict) -> dict:
    return _evaluate("Logistic Regression", LogisticRegression(max_iter=500), clean_pass_features["path"])


@asset(group_name="models")
def decision_tree_model(clean_pass_features: dict) -> dict:
    return _evaluate("Decision Tree", DecisionTreeClassifier(max_depth=6, random_state=42), clean_pass_features["path"])


@asset(group_name="models")
def random_forest_model(clean_pass_features: dict) -> dict:
    n_est = int(os.getenv("RF_ESTIMATORS", "150"))
    return _evaluate("Random Forest", RandomForestClassifier(n_estimators=n_est, max_depth=8, random_state=42, n_jobs=-1), clean_pass_features["path"])


@asset(group_name="models")
def xgboost_model(clean_pass_features: dict) -> dict:
    return _evaluate("XGBoost", XGBClassifier(n_estimators=120, max_depth=3, learning_rate=0.1, eval_metric="logloss", random_state=42), clean_pass_features["path"])


@asset(group_name="evaluation")
def model_comparison_report(
    logistic_regression_model: dict,
    decision_tree_model: dict,
    random_forest_model: dict,
    xgboost_model: dict,
) -> MaterializeResult:
    results = [logistic_regression_model, decision_tree_model, random_forest_model, xgboost_model]
    df_res = pd.DataFrame(results).sort_values("f1", ascending=False)
    df_res.to_csv("artifacts/model_comparison.csv", index=False)

    plt.figure(figsize=(8, 4))
    sns.barplot(data=df_res, x="model", y="f1", palette="mako")
    plt.title("Bundesliga Pass Prediction — Model F1 Comparison")
    plt.ylim(0, 1)
    plt.tight_layout()
    chart_path = "artifacts/model_comparison.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()

    return MaterializeResult(metadata={"table": MetadataValue.md(df_res.to_markdown(index=False))})


defs = Definitions(
    assets=[
        raw_bundesliga_matches,
        clean_pass_features,
        eda_visuals,
        logistic_regression_model,
        decision_tree_model,
        random_forest_model,
        xgboost_model,
        model_comparison_report,
    ]
)
