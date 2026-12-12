"""
train.py
Location: arsl_project/train.py

Usage (from the arsl_project folder, venv activated):
    python train.py                  # full pipeline: checks -> CV model selection -> train -> evaluate -> save
    python train.py --check-only     # only load/clean the data and save the sanity plots (no training)
    python train.py --model svm      # skip model selection, train one model (svm | rf | mlp)
"""
import argparse
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")                      # save figures to files, never block on a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config as C
from src import arsl_utils as U
from src.data_loader import find_data_file, load_dataset

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# ----------------------------------------------------------------------------- plots
def plot_class_distribution(labels, path):
    counts = pd.Series(labels).value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(12, 3.5))
    ax.bar([U.shape_arabic(C.DISPLAY_MAP.get(c, c)) for c in counts.index], counts.values, color="#3b82f6")
    ax.set_title("Samples per class")
    plt.xticks(rotation=90); plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_sample_hands(norm, labels, classes, path, n=12):
    """One skeleton per class. If these do not look like hands, the column mapping is wrong."""
    show = classes[:n]
    fig, axs = plt.subplots(2, 6, figsize=(15, 5))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, c in zip(axs.ravel(), show):
        p = norm[np.flatnonzero(labels == c)[0]]
        for a, b in HAND_EDGES:
            ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], "-", color="#64748b", lw=1.5)
        ax.scatter(p[:, 0], p[:, 1], s=10, color="#ef4444")
        ax.set_title(U.shape_arabic(C.DISPLAY_MAP.get(c, c))); ax.invert_yaxis(); ax.set_aspect("equal")
    plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_confusion(cm, classes, title, path):
    ticks = [U.shape_arabic(C.DISPLAY_MAP.get(c, c)) for c in classes]
    fig = plt.figure(figsize=(12, 10))
    sns.heatmap(cm, xticklabels=ticks, yticklabels=ticks, cmap="Blues", vmin=0, vmax=1, cbar_kws={"label": "recall"})
    plt.xlabel("predicted"); plt.ylabel("true"); plt.title(title)
    plt.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------- models
def build_candidates(seed):
    return {
        "svm": ("SVM (RBF)", make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, random_state=seed))),
        "rf": ("RandomForest", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)),
        "mlp": ("MLP", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3,
                                     early_stopping=True, max_iter=300, random_state=seed))),
    }


def select_model(candidates, X, y, seed, folds):
    """CV on NON-augmented train data (augmented copies across folds would inflate the scores)."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for key, (name, est) in candidates.items():
        t0 = time.time()
        r = cross_validate(est, X, y, cv=cv, scoring={"acc": "accuracy", "f1": "f1_macro"}, n_jobs=1)
        rows.append({"key": key, "model": name, "cv_acc": r["test_acc"].mean(), "cv_acc_std": r["test_acc"].std(),
                     "cv_macro_f1": r["test_f1"].mean(), "seconds": round(time.time() - t0)})
        print(f"  {name:14s} acc={rows[-1]['cv_acc']:.4f} +- {rows[-1]['cv_acc_std']:.4f}  "
              f"macro-F1={rows[-1]['cv_macro_f1']:.4f}  ({rows[-1]['seconds']}s)")
    table = pd.DataFrame(rows).sort_values("cv_macro_f1", ascending=False).reset_index(drop=True)
    return table.loc[0, "key"], table


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Train the ArSL hand-landmark classifier")
    ap.add_argument("--check-only", action="store_true", help="load/clean data and save sanity plots, then stop")
    ap.add_argument("--model", choices=["auto", "svm", "rf", "mlp"], default="auto")
    args = ap.parse_args()

    C.MODELS_DIR.mkdir(exist_ok=True); C.REPORTS_DIR.mkdir(exist_ok=True)
    rng = np.random.default_rng(C.SEED)

    # 1) data ---------------------------------------------------------------
    print("\n[1/6] Loading data")
    ds = load_dataset(find_data_file(C.DATA_DIR, C.DATA_FILE), C.LABEL_COLUMN, C.MANUAL_COLUMNS)
    classes_all = sorted(np.unique(ds.labels))
    counts = pd.Series(ds.labels).value_counts()
    print(f"{len(classes_all)} classes: {classes_all}")
    print(f"samples per class: min={counts.min()}  max={counts.max()}")
    if counts.min() < 10:
        raise SystemExit(f"Class(es) with < 10 samples cannot be split/cross-validated safely: {counts[counts < 10].to_dict()}")
    plot_class_distribution(ds.labels, C.REPORTS_DIR / "class_distribution.png")
    plot_sample_hands(ds.norm, ds.labels, classes_all, C.REPORTS_DIR / "sample_hands.png")
    print(f"Saved sanity plots in {C.REPORTS_DIR}  -> OPEN reports/sample_hands.png: the drawings must look like hands.")
    if args.check_only:
        return

    # 2) split (BEFORE augmentation) ----------------------------------------
    print("\n[2/6] Train/test split (stratified)")
    idx = np.arange(len(ds.labels))
    idx_tr, idx_te = train_test_split(idx, test_size=C.TEST_SIZE, stratify=ds.labels, random_state=C.SEED)
    Xn_tr, y_tr, y_te = ds.norm[idx_tr], ds.labels[idx_tr], ds.labels[idx_te]
    X_tr, X_te = U.batch_to_features(Xn_tr), U.batch_to_features(ds.norm[idx_te])
    print(f"train={X_tr.shape}  test={X_te.shape}")

    # 3) model selection ----------------------------------------------------
    candidates = build_candidates(C.SEED)
    if args.model == "auto":
        print(f"\n[3/6] Model selection ({C.CV_FOLDS}-fold CV on the train split)")
        best_key, table = select_model(candidates, X_tr, y_tr, C.SEED, C.CV_FOLDS)
        table.to_csv(C.REPORTS_DIR / "cv_results.csv", index=False)
    else:
        best_key = args.model
        print(f"\n[3/6] Model selection skipped (--model {best_key})")
    best_name, best_est = candidates[best_key]
    print("Selected:", best_name)

    # 4) final training with augmentation (train split only) -----------------
    print("\n[4/6] Final training with augmentation")
    Xn_aug = U.augment_normalized(Xn_tr, rng, C.AUG_COPIES, C.AUG_MAX_ROT_DEG, C.AUG_ANISO, C.AUG_NOISE_STD)
    y_aug = np.tile(y_tr, C.AUG_COPIES)
    assert len(Xn_aug) == len(y_aug)
    X_fit = np.vstack([X_tr, U.batch_to_features(Xn_aug)])
    y_fit = np.concatenate([y_tr, y_aug])
    t0 = time.time()
    model = clone(best_est).fit(X_fit, y_fit)
    print(f"trained on {X_fit.shape} in {time.time() - t0:.0f}s")

    # 5) evaluation on the untouched test split ------------------------------
    print("\n[5/6] Evaluation on the test split")
    y_pred = model.predict(X_te)
    acc, f1 = accuracy_score(y_te, y_pred), f1_score(y_te, y_pred, average="macro")
    print(f"TEST accuracy = {acc:.4f} | macro-F1 = {f1:.4f}\n")
    report = classification_report(y_te, y_pred, digits=4)
    print(report)
    (C.REPORTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    classes = list(model.classes_)
    cm = confusion_matrix(y_te, y_pred, labels=classes, normalize="true")
    plot_confusion(cm, classes, f"Normalised confusion matrix - {best_name}", C.REPORTS_DIR / "confusion_matrix.png")
    pairs = [(classes[i], classes[j], cm[i, j]) for i in range(len(classes)) for j in range(len(classes))
             if i != j and cm[i, j] > 0]
    if pairs:
        print("Most confused pairs (true -> predicted):")
        for t, p, v in sorted(pairs, key=lambda z: -z[2])[:8]:
            print(f"  {t} -> {p}: {v:.1%}")

    # 6) save + consistency checks ------------------------------------------
    print("\n[6/6] Saving and verifying")
    bundle = {"model": model, "classes": classes, "axes": ds.axes, "n_dims": len(ds.axes),
              "n_features": int(X_fit.shape[1]), "feature_version": U.FEATURE_VERSION,
              "model_name": best_name, "test_accuracy": float(acc), "test_macro_f1": float(f1)}
    joblib.dump(bundle, C.MODEL_PATH, compress=3)
    print(f"saved {C.MODEL_PATH} ({C.MODEL_PATH.stat().st_size / 1e6:.1f} MB)")

    loaded = joblib.load(C.MODEL_PATH)
    assert np.array_equal(loaded["model"].predict(X_te), y_pred), "reloaded model gives different predictions!"
    # feed RAW landmarks through the exact function the camera uses
    live_feats = np.stack([U.landmarks_to_features(ds.raw[i][:, :loaded["n_dims"]]) for i in idx_te])
    assert np.allclose(live_feats, X_te, atol=1e-5), "live feature path != training feature path"
    assert np.array_equal(loaded["model"].predict(live_feats), y_pred)
    print("checks OK: model reloads identically and the live feature path matches training.")

    print("\nCLASSES:", classes)
    low = {c.lower() for c in classes}
    controls = C.SPACE_LABELS | C.DELETE_LABELS | C.FINISH_LABELS | C.NOTHING_LABELS
    unmapped = [c for c in classes if c not in C.DISPLAY_MAP and c.lower() not in controls]
    if unmapped:
        print(f"  [note] these classes have no entry in config.DISPLAY_MAP (they will be typed as-is): {unmapped}")
    for nm in ("SPACE_LABELS", "DELETE_LABELS", "FINISH_LABELS"):
        if not (getattr(C, nm) & low):
            print(f"  [note] config.{nm} matches no class name yet.")
    print("\nNext:  python live.py")


if __name__ == "__main__":
    main()
