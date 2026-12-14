"""
Fitted preprocessing of a data directory, saved as `<data dir>/preprocessor.joblib`.

The preprocessing scripts fit a scaler on the numeric columns and a one-hot encoder on the categorical columns of the
training split. `FittedPreprocessor` keeps both, so that raw flows can be turned into the model features of that data
directory (`transform`) and model features can be mapped back to raw units (`raw_numeric`).

    from preprocessor import FittedPreprocessor
    pre = FittedPreprocessor.load("Framework/data/nsl_none")
    X = pre.transform(raw_flows)              # DataFrame with the saved feature names
    raw = pre.raw_numeric(X)                  # numeric columns in raw units

Compare two data directories file by file (e.g. a fresh preprocessing run with the existing one):

    python Framework/preprocessor.py compare --a Framework/data/nsl_none --b /tmp/nsl_none
"""

import argparse
import glob
import json
import os
import pickle
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

FILE_NAME = "preprocessor.joblib"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def code_sha():
    root = os.path.dirname(BASE_DIR)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                           capture_output=True, text=True).stdout.strip()
    return sha + (" (dirty)" if dirty else "")


class FittedPreprocessor:
    """Scaler (numeric columns) + one-hot encoder (categorical columns), both fit on the training split."""

    def __init__(self, input_columns, numeric_columns, categorical_columns, scaler, encoder, feature_names, dtype,
                 dataset=None):
        self.input_columns = list(input_columns)
        self.numeric_columns = list(numeric_columns)
        self.categorical_columns = list(categorical_columns)
        self.scaler = scaler
        self.encoder = encoder
        self.feature_names = list(feature_names)
        self.dtype = np.dtype(dtype)
        self.dataset = dataset
        n_cat = sum(len(c) for c in encoder.categories_) if encoder is not None else 0
        if len(self.feature_names) != len(self.numeric_columns) + n_cat:
            raise ValueError(f"{len(self.feature_names)} feature names for {len(self.numeric_columns)} numeric "
                             f"and {n_cat} one-hot columns")
        if self.feature_names[:len(self.numeric_columns)] != self.numeric_columns:
            raise ValueError("The first feature names must be the numeric columns in order")
        if bool(self.categorical_columns) != (encoder is not None):
            raise ValueError("An encoder is needed exactly when there are categorical columns")

    # ------------------------------------------------------------------ transform

    def transform(self, df_raw, return_report=False):
        """Raw rows -> model features (same columns, order and dtype as the saved splits).

        Raises on missing input columns and on non-finite numeric values. Categorical values not seen in training
        are encoded as all zeros (as in preprocessing) and counted in the report.
        """
        missing = [c for c in self.input_columns if c not in df_raw.columns]
        if missing:
            raise ValueError(f"Missing input columns: {missing}")
        num = df_raw[self.numeric_columns].to_numpy(dtype=np.float64)
        bad = ~np.isfinite(num)
        if bad.any():
            cols = [self.numeric_columns[j] for j in np.flatnonzero(bad.any(axis=0))]
            raise ValueError(f"{int(bad.any(axis=1).sum())} rows have non-finite numeric values (columns {cols}); "
                             "training data drops such rows, so they cannot be scored")
        if hasattr(self.scaler, "feature_names_in_"):  # scaler was fit on a DataFrame
            num = pd.DataFrame(num, columns=self.numeric_columns)
        parts = [self.scaler.transform(num)]
        unseen = {}
        if self.categorical_columns:
            cat = df_raw[self.categorical_columns].astype(str)
            for col, cats in zip(self.categorical_columns, self.encoder.categories_):
                unseen[col] = int((~cat[col].isin(set(cats))).sum())
            parts.append(self.encoder.transform(cat))
        X = pd.DataFrame(np.hstack(parts).astype(self.dtype), columns=self.feature_names,
                         index=df_raw.index)
        report = {"rows": int(len(X)), "unseen_categories": unseen}
        if any(unseen.values()):
            print(f"[preprocessor] categorical values not seen in training (encoded as zeros): "
                  f"{ {k: v for k, v in unseen.items() if v} }")
        return (X, report) if return_report else X

    def raw_numeric(self, X):
        """Numeric columns of model features mapped back to raw units."""
        Z = (X[self.numeric_columns] if isinstance(X, pd.DataFrame) else
             np.asarray(X)[:, :len(self.numeric_columns)])
        raw = self.scaler.inverse_transform(np.asarray(Z, dtype=np.float64))
        index = X.index if isinstance(X, pd.DataFrame) else None
        return pd.DataFrame(raw, columns=self.numeric_columns, index=index)

    # ------------------------------------------------------------------ save / load

    def state(self):
        return {"input_columns": self.input_columns, "numeric_columns": self.numeric_columns,
                "categorical_columns": self.categorical_columns, "scaler": self.scaler, "encoder": self.encoder,
                "feature_names": self.feature_names, "dtype": self.dtype.str, "dataset": self.dataset}

    def save(self, data_dir):
        path = os.path.join(data_dir, FILE_NAME)
        joblib.dump({"state": self.state(), "sklearn_version": sklearn.__version__, "code_sha": code_sha()}, path)
        return path

    @classmethod
    def load(cls, data_dir):
        obj = joblib.load(os.path.join(data_dir, FILE_NAME))
        if obj["sklearn_version"] != sklearn.__version__:
            print(f"[preprocessor] saved with scikit-learn {obj['sklearn_version']}, running {sklearn.__version__}")
        return cls(**obj["state"])

    def meta(self):
        return {"file": FILE_NAME, "scaler": type(self.scaler).__name__,
                "sklearn_version": sklearn.__version__, "input_columns": self.input_columns}


def check_reproduces(pre, raw_frames, expected_frames):
    """Stop unless `transform` reproduces the saved splits exactly and `raw_numeric` inverts the scaler."""
    rel = 1e-9 if pre.dtype == np.float64 else 1e-6
    for name, raw in raw_frames.items():
        expected = expected_frames[name]
        got = pre.transform(raw)
        if list(got.columns) != list(expected.columns) or not (got.dtypes == expected.dtypes).all():
            raise RuntimeError(f"Fitted preprocessor: columns or dtypes differ from the saved {name} split")
        if not np.array_equal(got.to_numpy(), expected.to_numpy()):
            raise RuntimeError(f"Fitted preprocessor does not reproduce the saved {name} split")
        back = pre.raw_numeric(expected).to_numpy()
        orig = raw[pre.numeric_columns].to_numpy(dtype=np.float64)
        atol = rel * (np.abs(orig).max(axis=0) + 1.0)
        if not (np.abs(back - orig) <= atol).all():
            raise RuntimeError(f"Fitted preprocessor: raw_numeric does not invert the scaler on the {name} split")
    print(f"[preprocessor] transform reproduces the saved {sorted(raw_frames)} splits exactly")


# ---------------------------------------------------------------------- compare


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def compare_objects(a, b):
    """'' when identical (type, columns, dtypes, shape, values), otherwise a short reason."""
    if type(a) is not type(b):
        return f"type {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, pd.DataFrame):
        if list(a.columns) != list(b.columns):
            return "columns differ"
        if not (a.dtypes == b.dtypes).all():
            return "dtypes differ"
        a, b = a.to_numpy(), b.to_numpy()
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype:
        return f"dtype {a.dtype} vs {b.dtype}"
    if a.shape != b.shape:
        return f"shape {a.shape} vs {b.shape}"
    if not np.array_equal(a, b):
        return f"{int((a != b).sum())} values differ"
    return ""


def compare_dirs(dir_a, dir_b):
    """Compare the split pickles and meta.json of two data directories. Returns (rows, ok)."""
    rows, ok = [], True
    names = sorted({os.path.basename(p) for d in (dir_a, dir_b) for p in glob.glob(os.path.join(d, "*.pkl"))})
    for n in names:
        pa, pb = os.path.join(dir_a, n), os.path.join(dir_b, n)
        if not (os.path.exists(pa) and os.path.exists(pb)):
            rows.append((n, "missing in " + ("a" if not os.path.exists(pa) else "b")))
            ok = False
            continue
        reason = compare_objects(_load(pa), _load(pb))
        rows.append((n, "identical" if not reason else reason))
        ok &= not reason
    ma, mb = (json.load(open(os.path.join(d, "meta.json"))) for d in (dir_a, dir_b))
    changed = sorted(k for k in ma if k not in mb or ma[k] != mb[k])
    added = sorted(k for k in mb if k not in ma)
    rows.append(("meta.json", ("existing keys unchanged" if not changed else f"keys changed or removed: {changed}")
                 + (f"; keys added in b: {added}" if added else "")))
    ok &= not changed
    return rows, ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="Compare the split files of two data directories")
    c.add_argument("--a", required=True, help="Reference data directory (e.g. the existing one)")
    c.add_argument("--b", required=True, help="Data directory to check (e.g. a fresh preprocessing run)")
    args = p.parse_args()
    rows, ok = compare_dirs(args.a, args.b)
    print(f"| File | {args.a} vs {args.b} |\n|---|---|")
    for n, r in rows:
        print(f"| {n} | {r} |")
    print("ALL IDENTICAL" if ok else "DIFFERENCES FOUND")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
