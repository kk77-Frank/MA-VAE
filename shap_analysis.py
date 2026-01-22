"""
SHAP analysis for the latest trained model + selected features.

Generates (both PNG and PDF formats):
1) global_shap_summary.png/.pdf - global beeswarm summary.
2) individual_case_<n>.png/.pdf - per-case bar chart (positive: orange, negative: blue).
   - By default it saves 4 cases: Case0/Case1 are positive label examples,
     Case2/Case3 are negative label examples (sorted by predicted probability).

Usage:
    python shap_analysis.py --sample-size 5000
    # optional: override counts or plot an extra manual case
    python shap_analysis.py --pos-cases 3 --neg-cases 3 --case-idx 10

Notes:
    - By default this script uses the latest feature list from:
        `output/results/selected_features_new.csv` (fallback: `output/model/selected_features.txt`)
    - By default this script uses the latest trained XGBoost model from:
        `output/model/xgboost.pkl`
    - To avoid loading the full 2M+ rows into memory, this script samples rows
      from `preprocessed_features.csv` in streaming mode.
"""
import argparse
import os
from pathlib import Path
from typing import Optional

import joblib
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd
try:
    import shap
except ModuleNotFoundError as e:
    raise SystemExit(
        "Missing dependency: `shap`.\n"
        "Install via:\n"
        "  pip install -r predict/requirements.txt\n"
        "or:\n"
        "  pip install shap==0.43.0"
    ) from e

# Global style
FONT_PATH = Path(__file__).resolve().parents[2] / "arial.ttf"
if FONT_PATH.exists():
    fm.fontManager.addfont(str(FONT_PATH))
    _arial_name = fm.FontProperties(fname=str(FONT_PATH)).get_name()
else:
    _arial_name = "Arial"

plt.rcParams["font.family"] = [_arial_name]
plt.rcParams["font.sans-serif"] = [_arial_name]
plt.rcParams["axes.unicode_minus"] = False

# Base paths (relative to repo/predict/)
BASE_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = BASE_DIR / "output" / "results"
MODEL_DIR = BASE_DIR / "output" / "model"

DATA_PATH = RESULTS_DIR / "preprocessed_features.csv"
LABEL_PATH = RESULTS_DIR / "labels.csv"

FEATURE_LIST_CSV = RESULTS_DIR / "selected_features_new.csv"
FEATURE_LIST_TXT = MODEL_DIR / "selected_features.txt"

MODEL_PATH = MODEL_DIR / "xgboost.pkl"
SAVE_DIR = Path(__file__).resolve().parent  # shap/ directory

# Colors for individual SHAP plots (match global summary colormap: coolwarm)
CMAP = plt.get_cmap("coolwarm")
NEG_COLOR = CMAP(0.0)  # low (blue)
POS_COLOR = CMAP(1.0)  # high (red)

# Mapping Chinese/raw names to English display names (extend as needed)
DISPLAY_NAME_MAP = {
    "体重": "Weight",
    "吸烟情况": "Smoking Status",
    "尿酮体": "KET",
    "左侧收缩压": "SBP",
    "左侧舒张压": "DBP",
    "年龄": "Age",
    "性别": "Sex",
    "总胆固醇": "TC",
    "甘油三酯": "TG",
    "空腹血糖": "FPG",
    "结合胆红素": "DBIL",
    "脉率": "HR",
    "腰围": "WC",
    "血小板": "PLT",
    "血尿素氮": "BUN",
    "血清肌酐": "SCr",
    "血清谷丙转氨酶": "ALT",
    "血清谷草转氨酶": "AST",
    "身高": "Height",
    "饮水": "Drinking Water",
    "饮酒情况": "Alcohol intake",
    "高": "HDL-c",
    "低": "LDL-c",
    "高血压标签": "HTN",
    "高密度脂蛋白胆固醇": "HDL-c",
}

# Map feature names in saved list to actual columns (encoded aliases, HDL name)
FEATURE_ALIAS_TO_COLUMNS = {
    "吸烟情况": "吸烟情况_encoded",
    "尿酮体": "尿酮体_encoded",
    "性别": "性别_encoded",
    "饮水": "饮水_encoded",
    "饮酒情况": "饮酒情况_encoded",
    "高密度脂蛋白胆固醇": "高",  # HDL column name in data
}


def _resolve_feature_list_path(user_path: Optional[str]) -> Path:
    if user_path:
        p = Path(user_path)
        if not p.is_absolute():
            p = (BASE_DIR / p).resolve()
        return p
    if FEATURE_LIST_CSV.exists():
        return FEATURE_LIST_CSV
    return FEATURE_LIST_TXT


def _load_selected_features(feature_list_path: Path) -> list[str]:
    """Load selected features from CSV (`feature` column) or a plain text list."""
    if not feature_list_path.exists():
        raise FileNotFoundError(f"Feature list not found: {feature_list_path}")

    if feature_list_path.suffix.lower() == ".csv":
        df = pd.read_csv(feature_list_path, encoding="utf-8-sig")
        if "feature" in df.columns:
            values = df["feature"]
        else:
            values = df.iloc[:, 0]
        feats = [str(v).strip() for v in values.tolist() if str(v).strip()]
        return feats

    feats = [
        line.strip()
        for line in feature_list_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    return feats


def _make_display_names(raw_feature_names: list[str]) -> list[str]:
    display_feats: list[str] = []
    for raw in raw_feature_names:
        base = raw
        if base.endswith("_encoded"):
            base = base[: -len("_encoded")]
        name = DISPLAY_NAME_MAP.get(base, base)
        try:
            name.encode("ascii")
            display_feats.append(name)
        except UnicodeEncodeError:
            sanitized = name.encode("ascii", "ignore").decode()
            if not sanitized:
                sanitized = f"feature_{len(display_feats)}"
            display_feats.append(sanitized)
    return display_feats


def _resolve_feature_columns(raw_feature_names: list[str], data_columns: list[str]) -> list[str]:
    """Map feature list names to actual dataframe columns (handles *_encoded and known aliases)."""
    columns = set(data_columns)
    resolved: list[str] = []
    missing: list[str] = []

    for raw in raw_feature_names:
        cand = raw
        if cand not in columns:
            cand = FEATURE_ALIAS_TO_COLUMNS.get(raw, cand)
        if cand not in columns and not cand.endswith("_encoded"):
            cand_encoded = f"{cand}_encoded"
            if cand_encoded in columns:
                cand = cand_encoded

        if cand not in columns:
            missing.append(raw)
            continue
        resolved.append(cand)

    if missing:
        raise ValueError(f"Missing features in data (after alias mapping): {missing}")

    return resolved


def _load_labels(label_path: Path) -> pd.Series:
    if not label_path.exists():
        raise FileNotFoundError(f"Label file not found: {label_path}")
    y_df = pd.read_csv(label_path, encoding="utf-8-sig")
    if "target" in y_df.columns:
        return y_df["target"]
    if y_df.shape[1] == 1:
        return y_df.iloc[:, 0]
    raise ValueError(f"Label file must contain a 'target' column: {label_path}")


def _read_feature_rows(
    data_path: Path,
    usecols: list[str],
    row_indices_sorted: np.ndarray,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """
    Read specific rows from a (large) CSV in streaming mode.

    Returns a DataFrame indexed by the original global row index.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    row_indices_sorted = np.asarray(row_indices_sorted, dtype=np.int64)
    if row_indices_sorted.size == 0:
        return pd.DataFrame(columns=usecols)

    parts: list[pd.DataFrame] = []
    idx_parts: list[np.ndarray] = []

    start = 0
    pos = 0
    for chunk in pd.read_csv(
        data_path,
        encoding="utf-8-sig",
        usecols=usecols,
        chunksize=chunksize,
        low_memory=False,
    ):
        end = start + len(chunk)
        if pos >= len(row_indices_sorted):
            break

        # Fast skip if next needed index is beyond this chunk.
        if row_indices_sorted[pos] >= end:
            start = end
            continue

        # Find indices that fall into [start, end)
        rel_end = pos + np.searchsorted(row_indices_sorted[pos:], end, side="left")
        rel_idx = row_indices_sorted[pos:rel_end] - start

        if rel_idx.size:
            parts.append(chunk.take(rel_idx))
            idx_parts.append(row_indices_sorted[pos:rel_end])
            pos = rel_end

        start = end

    if not parts:
        return pd.DataFrame(columns=usecols)

    X = pd.concat(parts, axis=0, ignore_index=True)
    X.index = np.concatenate(idx_parts)
    return X


def _load_sampled_data(
    data_path: Path,
    label_path: Path,
    feature_columns: list[str],
    sample_size: int,
    random_state: int,
    chunksize: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Uniformly sample rows (features + labels) without loading full X into memory."""
    y_all = _load_labels(label_path)
    n_rows = int(len(y_all))
    if n_rows == 0:
        raise ValueError("Empty labels file; cannot sample data.")

    sample_size = int(max(1, min(sample_size, n_rows)))
    rng = np.random.default_rng(random_state)
    sample_idx = rng.choice(n_rows, size=sample_size, replace=False).astype(np.int64)
    sample_idx_sorted = np.sort(sample_idx)

    X_sorted = _read_feature_rows(
        data_path=data_path,
        usecols=feature_columns,
        row_indices_sorted=sample_idx_sorted,
        chunksize=chunksize,
    )
    if len(X_sorted) != sample_size:
        raise RuntimeError(
            f"Sample read mismatch: expected {sample_size} rows, got {len(X_sorted)}"
        )

    # Reorder back to the original random order
    X = X_sorted.loc[sample_idx].reset_index(drop=True)
    y = y_all.iloc[sample_idx].reset_index(drop=True)

    # Safety: replace inf/NaN
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    X = X.fillna(0)

    return X, y


def load_model(model_path: Path):
    """Load trained XGBoost model."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = joblib.load(model_path)
    return model


def _get_shap_values(explainer, X):
    """Compute SHAP values using a prepared explainer."""
    shap_vals = explainer.shap_values(X)

    # XGBoost binary outputs list; take positive class if needed
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1] if len(shap_vals) > 1 else shap_vals[0]

    base_value = explainer.expected_value
    if isinstance(base_value, list):
        base_value = base_value[1] if len(base_value) > 1 else base_value[0]
    return shap_vals, base_value


def plot_global(shap_vals, X, display_feats, out_path):
    """Global SHAP beeswarm summary (force English column names)."""
    plt.figure(figsize=(8, 12))
    X_copy = X.copy()
    # Replace columns with English display names to avoid non-ASCII glyphs
    X_copy.columns = display_feats
    shap.summary_plot(
        shap_vals,
        X_copy,
        feature_names=display_feats,
        show=False,
        max_display=len(display_feats),
        color=plt.get_cmap("coolwarm"),
    )
    plt.title("Global SHAP Summary", fontsize=16, fontweight="bold")
    plt.xlabel("SHAP value (impact on model output)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    # Save both PNG and PDF formats
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = out_path.with_suffix('.pdf')
    plt.savefig(pdf_path, format='pdf', bbox_inches="tight")
    plt.close()


def plot_individual(shap_vals_row, display_feats, prob, case_label, out_path, top_k=5, xlim_max=None):
    """Per-case horizontal bar plot; others aggregated into one bar."""
    order = np.argsort(np.abs(shap_vals_row))[::-1]
    top_idx = order[:top_k]
    other_idx = order[top_k:]

    labels = [display_feats[i] for i in top_idx] + ["Sum of Other Features"]
    values = list(shap_vals_row[top_idx])
    if len(other_idx) > 0:
        values.append(shap_vals_row[other_idx].sum())

    colors = [POS_COLOR if v >= 0 else NEG_COLOR for v in values]

    plt.figure(figsize=(9, 3.5))
    # 缩小柱子间距：使用0.7倍的间距让柱子更紧凑
    y_pos = np.arange(len(values))[::-1] * 0.7
    plt.barh(y_pos, values, height=0.6, color=colors, edgecolor="black")
    plt.yticks(y_pos, labels, fontsize=12, fontweight="bold")
    plt.axvline(0, color="gray", linewidth=1.2)
    # Use provided xlim_max for consistent axis across all plots
    if xlim_max is None:
        max_abs = max(0.05, np.max(np.abs(values)))
    else:
        max_abs = xlim_max
    plt.xlim(-1.1 * max_abs, 1.1 * max_abs)
    plt.title(
        f"Case{case_label}: Probability = {prob:.3f}",
        fontsize=16,
        fontweight="bold",
        pad=12,
    )
    plt.xlabel(
        "SHAP Value (Impact on Model Output)", fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    # Save both PNG and PDF formats
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    pdf_path = out_path.with_suffix('.pdf')
    plt.savefig(pdf_path, format='pdf', bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
        default="",
        help="model path (relative to predict/ by default). Default: output/model/xgboost.pkl",
    )
    parser.add_argument(
        "--feature-list",
        type=str,
        default="",
        help="feature list path. Default: output/results/selected_features_new.csv (fallback: output/model/selected_features.txt)",
    )
    parser.add_argument(
        "--case-idx",
        type=int,
        default=-1,
        help="optional extra case index (zero-based); skipped if <0",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5000,
        help="rows for global SHAP (sampled from preprocessed_features.csv)",
    )
    parser.add_argument(
        "--case-pool-size",
        type=int,
        default=50000,
        help="rows to search for representative cases (sampled). Larger -> better coverage, but more compute.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="random seed for sampling",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=200000,
        help="CSV chunksize when sampling from large files",
    )
    parser.add_argument(
        "--pos-cases",
        type=int,
        default=2,
        help="number of positive-label cases to plot automatically",
    )
    parser.add_argument(
        "--neg-cases",
        type=int,
        default=2,
        help="number of negative-label cases to plot automatically",
    )
    args = parser.parse_args()

    os.makedirs(SAVE_DIR, exist_ok=True)

    model_path = (BASE_DIR / args.model_path).resolve() if args.model_path else MODEL_PATH
    feature_list_path = _resolve_feature_list_path(args.feature_list or None)

    # Resolve feature columns against the data header (cheap: read 0 rows)
    data_header = pd.read_csv(DATA_PATH, encoding="utf-8-sig", nrows=0)
    raw_feature_names = _load_selected_features(feature_list_path)
    feature_columns = _resolve_feature_columns(raw_feature_names, data_header.columns.tolist())
    display_feats = _make_display_names(raw_feature_names)

    if len(display_feats) != len(feature_columns):
        raise RuntimeError(
            f"Display names length mismatch: {len(display_feats)} != {len(feature_columns)}"
        )

    model = load_model(model_path)

    # Sample once, reuse for global SHAP + case selection
    pool_size = int(max(args.sample_size, args.case_pool_size))
    X_pool, y_pool = _load_sampled_data(
        data_path=DATA_PATH,
        label_path=LABEL_PATH,
        feature_columns=feature_columns,
        sample_size=pool_size,
        random_state=args.random_state,
        chunksize=args.chunksize,
    )

    X_global = X_pool.iloc[: min(args.sample_size, len(X_pool))].copy()
    X_case_pool = X_pool.iloc[: min(args.case_pool_size, len(X_pool))].copy()
    y_case_pool = y_pool.iloc[: len(X_case_pool)].copy()

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            f"Model does not implement predict_proba(); got: {type(model).__name__}"
        )

    proba_case_pool = model.predict_proba(X_case_pool)[:, 1]

    try:
        explainer = shap.TreeExplainer(model)
    except Exception as e:
        raise RuntimeError(
            "Failed to create shap.TreeExplainer(). "
            "If you are not using a tree-based model, pass a tree model via --model-path."
        ) from e

    shap_vals_sample, _ = _get_shap_values(explainer, X_global)
    plot_global(
        shap_vals_sample,
        X_global,
        display_feats,
        SAVE_DIR / "global_shap_summary.png",
    )

    # Targets to avoid extreme cases (pos: ~0.9/0.75, neg: ~0.2/0.1)
    pos_targets = [0.9, 0.75][: args.pos_cases]
    neg_targets = [0.2, 0.1][: args.neg_cases]

    pos_idx, neg_idx = select_cases(
        proba_case_pool,
        y_case_pool,
        pos_targets=pos_targets,
        neg_targets=neg_targets,
    )

    # Calculate global max for consistent x-axis across all individual plots
    all_idx = list(pos_idx) + list(neg_idx)
    global_max = 0.05
    for idx in all_idx:
        x_row = X_case_pool.iloc[[idx]]
        shap_vals_row, _ = _get_shap_values(explainer, x_row)
        shap_vals_row = np.asarray(shap_vals_row).reshape(-1)
        # Consider top_k features plus sum of others
        order = np.argsort(np.abs(shap_vals_row))[::-1]
        top_idx_calc = order[:5]
        other_idx_calc = order[5:]
        values_calc = list(shap_vals_row[top_idx_calc])
        if len(other_idx_calc) > 0:
            values_calc.append(shap_vals_row[other_idx_calc].sum())
        global_max = max(global_max, np.max(np.abs(values_calc)))

    case_counter = 0
    for idx in pos_idx:
        x_row = X_case_pool.iloc[[idx]]
        shap_vals_row, _ = _get_shap_values(explainer, x_row)
        shap_vals_row = np.asarray(shap_vals_row).reshape(-1)
        plot_individual(
            shap_vals_row,
            display_feats,
            prob=float(proba_case_pool[idx]),
            case_label=case_counter,
            out_path=SAVE_DIR / f"individual_case_{case_counter}.png",
            top_k=5,
            xlim_max=global_max,
        )
        case_counter += 1

    for idx in neg_idx:
        x_row = X_case_pool.iloc[[idx]]
        shap_vals_row, _ = _get_shap_values(explainer, x_row)
        shap_vals_row = np.asarray(shap_vals_row).reshape(-1)
        plot_individual(
            shap_vals_row,
            display_feats,
            prob=float(proba_case_pool[idx]),
            case_label=case_counter,
            out_path=SAVE_DIR / f"individual_case_{case_counter}.png",
            top_k=5,
            xlim_max=global_max,
        )
        case_counter += 1

    # Manual single case from the full dataset (read only that row)
    if args.case_idx >= 0:
        y_all = _load_labels(LABEL_PATH)
        full_idx = int(min(max(args.case_idx, 0), len(y_all) - 1))
        x_manual_sorted = _read_feature_rows(
            data_path=DATA_PATH,
            usecols=feature_columns,
            row_indices_sorted=np.array([full_idx], dtype=np.int64),
            chunksize=args.chunksize,
        )
        if len(x_manual_sorted) != 1:
            raise RuntimeError(f"Failed to load manual case at index {full_idx}")
        x_manual = x_manual_sorted.reset_index(drop=True)
        x_manual = x_manual.replace([np.inf, -np.inf], np.nan)
        x_manual = x_manual.fillna(x_manual.median(numeric_only=True)).fillna(0)

        manual_prob = float(model.predict_proba(x_manual)[:, 1][0])
        shap_vals_row, _ = _get_shap_values(explainer, x_manual)
        shap_vals_row = np.asarray(shap_vals_row).reshape(-1)
        plot_individual(
            shap_vals_row,
            display_feats,
            prob=manual_prob,
            case_label=f"Manual{full_idx}",
            out_path=SAVE_DIR / f"individual_case_manual_{full_idx}.png",
            top_k=5,
            xlim_max=global_max,
        )

    print(
        "Done.\n"
        f"  - Model: {model_path}\n"
        f"  - Feature list: {feature_list_path}\n"
        f"  - Figures: {SAVE_DIR}/"
    )


def select_cases(proba, y, pos_targets=None, neg_targets=None):
    """Pick cases closest to target probabilities (avoid extremes)."""
    y = np.asarray(y)
    proba = np.asarray(proba)
    pos_idx_all = np.where(y == 1)[0]
    neg_idx_all = np.where(y == 0)[0]

    if pos_targets is None:
        pos_targets = [0.9, 0.75]
    if neg_targets is None:
        neg_targets = [0.2, 0.1]

    def pick_closest(targets, candidates):
        chosen = []
        available = set(candidates.tolist())
        for t in targets:
            if not available:
                break
            cand_list = np.array(list(available))
            closest = cand_list[np.argmin(np.abs(proba[cand_list] - t))]
            chosen.append(int(closest))
            available.remove(int(closest))
        return chosen

    pos_selected = pick_closest(pos_targets, pos_idx_all)
    neg_selected = pick_closest(neg_targets, neg_idx_all)

    return pos_selected, neg_selected


if __name__ == "__main__":
    main()
