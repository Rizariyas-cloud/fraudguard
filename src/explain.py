"""Phase 4: SHAP explanations. Feature names are reported honestly: V1-V28 are latent PCA components."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.constants import FEATURES, display_name


def make_explainer(model, background: pd.DataFrame | None = None):
    import shap
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    if isinstance(model, LogisticRegression):
        return shap.LinearExplainer(model, background)
    if isinstance(model, DummyClassifier):
        raise ValueError("The no-skill baseline cannot be explained")
    return shap.TreeExplainer(model)


def positive_shap(explainer, X: pd.DataFrame) -> np.ndarray:
    """SHAP values for the fraud class, shape (n_rows, n_features)."""
    values = explainer.shap_values(X)
    if isinstance(values, list):                 # older shap: one array per class
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:                         # (rows, features, classes)
        values = values[:, :, 1]
    return values


def top_features(shap_row: np.ndarray, raw_row: pd.Series, k: int = 3) -> list[dict]:
    order = np.argsort(-np.abs(shap_row))[:k]
    return [{
        "feature": FEATURES[i],
        "label": display_name(FEATURES[i]),
        "value": float(raw_row[FEATURES[i]]),
        "shap": float(shap_row[i]),
        "direction": "raises risk" if shap_row[i] > 0 else "lowers risk",
    } for i in order]


def save_global_plots(explainer, X_scaled: pd.DataFrame, out_dir) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    values = positive_shap(explainer, X_scaled)
    names = [display_name(f) for f in FEATURES]
    pd.DataFrame({"feature": FEATURES, "label": names, "mean_abs_shap": np.abs(values).mean(axis=0)}).sort_values(
        "mean_abs_shap", ascending=False).to_csv(out_dir.parent / "shap_global.csv", index=False)
    paths = []
    shap.summary_plot(values, X_scaled, feature_names=names, show=False, max_display=15)
    plt.title("SHAP beeswarm (validation sample)")
    p = out_dir / "shap_beeswarm.png"
    plt.savefig(p, dpi=130, bbox_inches="tight"); plt.close("all"); paths.append(str(p))

    shap.summary_plot(values, X_scaled, feature_names=names, plot_type="bar", show=False, max_display=15,
                      color="#C8832A")
    plt.title("Mean |SHAP| (validation sample)")
    p = out_dir / "shap_bar.png"
    plt.savefig(p, dpi=130, bbox_inches="tight"); plt.close("all"); paths.append(str(p))
    return paths


def save_waterfalls(explainer, X_scaled: pd.DataFrame, X_raw: pd.DataFrame, out_dir, k: int = 5) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    values = positive_shap(explainer, X_scaled)
    base = explainer.expected_value
    base = float(np.ravel(base)[-1])
    paths = []
    for rank, i in enumerate(range(min(k, len(X_scaled))), start=1):
        exp = shap.Explanation(values=values[i], base_values=base, data=X_raw.iloc[i][FEATURES].to_numpy(),
                               feature_names=[display_name(f) for f in FEATURES])
        shap.plots.waterfall(exp, max_display=10, show=False)
        p = out_dir / f"shap_waterfall_top{rank}.png"
        plt.savefig(p, dpi=120, bbox_inches="tight"); plt.close("all"); paths.append(str(p))
    return paths
