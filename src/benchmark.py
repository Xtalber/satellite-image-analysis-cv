"""Benchmark PyTorch MLP and HistGradientBoosting on OpenML satimage."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.model import SatelliteMLP


def run_benchmark(root: Path):
    ds = fetch_openml(name="satimage", version=1, as_frame=True, parser="auto")
    df = ds.frame.copy()
    target = ds.target.name if ds.target is not None else df.columns[-1]
    X = df.drop(columns=[target]).astype(np.float32).values
    y = pd.Categorical(df[target]).codes.astype(np.int64)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    torch.manual_seed(42)
    model = SatelliteMLP(X_tr_s.shape[1], int(y.max() + 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    X_t, y_t = torch.from_numpy(X_tr_s), torch.from_numpy(y_tr)
    for _ in range(35):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(X_t), y_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        mlp_preds = model(torch.from_numpy(X_te_s)).argmax(dim=1).numpy()

    hgb = HistGradientBoostingClassifier(random_state=42).fit(X_tr_s, y_tr)
    hgb_preds = hgb.predict(X_te_s)

    metrics = {
        "n_pixels": int(len(df)),
        "pytorch_mlp_accuracy": round(float(accuracy_score(y_te, mlp_preds)), 4),
        "pytorch_mlp_f1": round(float(f1_score(y_te, mlp_preds, average="weighted")), 4),
        "hgb_accuracy": round(float(accuracy_score(y_te, hgb_preds)), 4),
        "hgb_f1": round(float(f1_score(y_te, hgb_preds, average="weighted")), 4),
    }
    (root / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(["PyTorch MLP", "HistGradientBoosting"], [metrics["pytorch_mlp_accuracy"], metrics["hgb_accuracy"]], color=["#2563eb", "#0ea5e9"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Landsat Satellite Land-Cover Accuracy")
    fig.tight_layout()
    fig.savefig(root / "reports" / "figures" / "model_comparison.png", dpi=150)
    plt.close(fig)
    (root / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_benchmark(Path(__file__).resolve().parent.parent)
