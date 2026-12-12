"""
data_loader.py
Location: arsl_project/src/data_loader.py
Loads the CSV, detects the columns, cleans the data and normalises the landmarks.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import arsl_utils as U


@dataclass
class Dataset:
    norm: np.ndarray        # (N, 21, d) normalised landmarks
    raw: np.ndarray         # (N, 21, d) raw landmarks (same rows as norm)
    labels: np.ndarray      # (N,) string labels
    axes: list              # e.g. ["x", "y", "z"]
    label_col: str
    report: dict


def find_data_file(data_dir: Path, explicit=None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"DATA_FILE not found: {p}")
        return p
    csvs = [p for p in Path(data_dir).glob("*.csv") if "encoded" not in p.name.lower()]
    if len(csvs) != 1:
        raise FileNotFoundError(
            f"Put exactly ONE (non-encoded) CSV in {data_dir}, or set DATA_FILE in config.py. "
            f"Found: {[p.name for p in Path(data_dir).glob('*.csv')]}"
        )
    return csvs[0]


def detect_label_column(df: pd.DataFrame, explicit=None) -> str:
    if explicit is not None:
        if explicit not in df.columns:
            raise KeyError(f"LABEL_COLUMN '{explicit}' not in the CSV columns")
        return explicit
    names = {str(c).strip().lower(): c for c in df.columns}
    for key in ("label", "labels", "class", "target", "letter", "sign", "char", "character", "y"):
        if key in names:
            return names[key]
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if len(non_numeric) == 1:
        return non_numeric[0]
    raise ValueError(f"Cannot infer the label column - set LABEL_COLUMN in config.py. Columns: {list(df.columns)}")


def read_table(path) -> pd.DataFrame:
    """Read a CSV whatever its separator is (, ; tab | space)."""
    for sep in (",", ";", "\t", "|", r"\s+"):
        df = pd.read_csv(path, sep=sep, engine="python" if sep == r"\s+" else "c", encoding="utf-8-sig")
        if df.shape[1] > 1:
            print(f"Detected separator: {sep!r}")
            return df
    raise ValueError(f"Could not split {path} into several columns - send the first 3 lines of the file.")


def load_dataset(data_file, label_column=None, manual_columns=None, verbose=True) -> Dataset:
    df = read_table(data_file)
    if verbose:
        print(f"Loaded {data_file} -> shape {df.shape}")

    label_col = detect_label_column(df, label_column)
    if manual_columns:
        axes = [a for a in "xyz" if a in manual_columns]
        cols = {a: list(manual_columns[a]) for a in axes}
        if not all(len(v) == 21 for v in cols.values()):
            raise ValueError("MANUAL_COLUMNS: each axis needs exactly 21 column names (landmark 0..20)")
    else:
        axes, cols = U.detect_landmark_columns(df.columns)

    feat_cols = [c for a in axes for c in cols[a]]
    ignored = [c for c in df.columns if c not in feat_cols and c != label_col]
    if verbose:
        print(f"Label column : {label_col!r}")
        print(f"Axes used    : {axes}  ({len(feat_cols)} raw columns, landmark order 0..20)")
        print(f"x columns    : {cols['x'][:3]} ... {cols['x'][-1]}")
        print(f"Ignored cols : {len(ignored)} {ignored[:6]}{' ...' if len(ignored) > 6 else ''}")

    sub = df[[label_col] + feat_cols].copy()
    n0 = len(sub)
    sub = sub.dropna();                     n_nan = n0 - len(sub)
    n1 = len(sub)
    sub = sub.drop_duplicates();            n_dup = n1 - len(sub)
    conflict = sub.duplicated(subset=feat_cols, keep=False)   # same landmarks, different label
    n_conf = int(conflict.sum())
    sub = sub[~conflict]

    raw_all = np.stack([sub[cols[a]].to_numpy(np.float64) for a in axes], axis=-1)
    labels_all = sub[label_col].astype(str).str.strip().to_numpy()
    norm, valid = U.normalize_batch(raw_all)
    raw, labels = raw_all[valid], labels_all[valid]

    report = {"start": n0, "nan": n_nan, "duplicates": n_dup, "conflicts": n_conf,
              "degenerate": int((~valid).sum()), "final": int(len(labels))}
    if verbose:
        print("Rows         : " + " | ".join(f"{k}={v}" for k, v in report.items()))
        for k, a in enumerate(axes):
            print(f"  raw {a}: min={raw_all[:, :, k].min():.3f}  max={raw_all[:, :, k].max():.3f}")
    return Dataset(norm=norm, raw=raw, labels=labels, axes=axes, label_col=label_col, report=report)
