"""Лабораторная №3, вариант 4: KDD Cup 1998.

"""
import argparse
import json
import random
import urllib.request
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("TkAgg")  # Отдельные окна вместо сохранения без интерфейса.
import matplotlib.pyplot as plt
plt.ioff()
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

BASE = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/kddcup98-mld/epsilon_mirror/cup98lrn.zip"

FEATURES = ["AVGGIFT", "LASTGIFT", "NGIFTALL", "NUMPROM"]
TARGET = "TARGET_D"
SEED = 42


def split_indices(n, test_fraction=0.2, seed=SEED):
    if n < 3 or not 0 < test_fraction < 1:
        raise ValueError("Нужны минимум 3 строки и доля между 0 и 1.")
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    n_test = max(1, min(n - 1, int(n * test_fraction)))
    return np.array(indices[n_test:]), np.array(indices[:n_test])


def download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    print("Downloading KDD Cup 1998 (~35 MB)...", flush=True)
    temporary = path.with_suffix(".part")
    urllib.request.urlretrieve(URL, temporary)
    if not zipfile.is_zipfile(temporary):
        raise ValueError("Сервер вернул не ZIP-архив.")
    temporary.replace(path)


def load_data(path):
    kwargs = dict(usecols=FEATURES + [TARGET], na_values=[" ", ""],
                  skipinitialspace=True, low_memory=False)
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist()
                     if Path(n).name.lower() == "cup98lrn.txt"]
            if len(names) != 1:
                raise ValueError("Нужен cup98lrn.zip с файлом cup98lrn.txt.")
            with archive.open(names[0]) as stream:
                df = pd.read_csv(stream, **kwargs)
    else:
        df = pd.read_csv(path, **kwargs)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    missing_target = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET]).reset_index(drop=True)
    if len(df) < 20 or df[TARGET].nunique() < 2:
        raise ValueError("Слишком мало данных или целевая переменная постоянна.")
    print(f"Rows: {len(df)}; missing targets removed: {missing_target}")
    print(f"Zero donation fraction: {(df[TARGET] == 0).mean():.3%}")
    return df[FEATURES], df[TARGET]


def make_model(degree=1, alpha=None):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("input_scale", StandardScaler()),
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("poly_scale", StandardScaler()),
        ("regression", LinearRegression() if alpha is None
         else Ridge(alpha=alpha, solver="svd")),
    ])


def metrics(y, prediction):
    return {"R2": r2_score(y, prediction),
            "RMSE": np.sqrt(mean_squared_error(y, prediction)),
            "MAE": mean_absolute_error(y, prediction)}


def evaluate(estimator, splits, **parameters):
    row = dict(parameters)
    for name, (x, y) in splits.items():
        row.update({f"{name}_{key}": value
                    for key, value in metrics(y, estimator.predict(x)).items()})
    return row


def plot_curves(table, parameter, path, logarithmic=False):
    fig, ax = plt.subplots(figsize=(10, 6))
    for split, label in [("train", "Обучающая выборка"), ("test", "Тестовая выборка")]:
        ax.plot(table[parameter], table[f"{split}_R2"], "o-", label=label)
    if logarithmic:
        ax.set_xscale("log")
    else:
        ax.set_xticks(table[parameter])
    xlabel = "Коэффициент регуляризации alpha" if logarithmic else "Степень полинома"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Качество регрессии R² (выше — лучше)")
    ax.set_title("Зависимость качества от " + ("регуляризации" if logarithmic else "степени полинома"))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.show(block=True)  # Следующий график появится после закрытия этого окна.
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data/cup98lrn.zip")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE / "results")
    args = parser.parse_args()
    if args.download:
        download(args.data)
    if not args.data.exists():
        parser.error("Файл не найден. Укажите --download или --data cup98lrn.zip")
    args.out.mkdir(parents=True, exist_ok=True)
    x, y = load_data(args.data)

    # Сначала 80% / 20%. Затем 25% от первых 80% — валидация.
    # Итого приблизительно 60% train, 20% validation, 20% test.
    development, test = split_indices(len(x), 0.2)
    local_train, local_val = split_indices(len(development), 0.25, SEED + 1)
    train, val = development[local_train], development[local_val]
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert len(train) + len(val) + len(test) == len(x)
    if x.iloc[train].isna().all().any():
        raise ValueError("Один из признаков полностью пуст в train.")
    splits = {name: (x.iloc[index], y.iloc[index]) for name, index in
              [("train", train), ("validation", val), ("test", test)]}
    print("Split sizes:", {name: len(pair[1]) for name, pair in splits.items()})
    np.savez(args.out / "split_indices.npz", train=train, validation=val, test=test)


    selection_splits = {name: splits[name] for name in ["train", "validation"]}
    polynomial_models, polynomial_rows = {}, []
    for degree in range(1, 5):
        model = make_model(degree).fit(*splits["train"])
        polynomial_models[degree] = model
        polynomial_rows.append(evaluate(model, selection_splits, degree=degree))
        print(f"Polynomial degree {degree}: done", flush=True)
    polynomial_table = pd.DataFrame(polynomial_rows)
    best_degree = int(polynomial_table.loc[
        polynomial_table.validation_RMSE.idxmin(), "degree"])


    ridge_models, ridge_rows = {}, []
    for alpha in np.logspace(-4, 6, 15):
        model = make_model(best_degree, float(alpha)).fit(*splits["train"])
        ridge_models[float(alpha)] = model
        ridge_rows.append(evaluate(model, selection_splits, alpha=float(alpha)))
    ridge_table = pd.DataFrame(ridge_rows)
    best_alpha = float(ridge_table.loc[ridge_table.validation_RMSE.idxmin(), "alpha"])


    configuration = {"seed": SEED, "features": FEATURES, "target": TARGET,
                     "degree": best_degree, "alpha": best_alpha,
                     "selection_metric": "validation_RMSE"}
    (args.out / "chosen_parameters.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8")
    polynomial_table = pd.DataFrame([
        evaluate(model, splits, degree=degree)
        for degree, model in polynomial_models.items()])
    ridge_table = pd.DataFrame([
        evaluate(model, splits, alpha=alpha)
        for alpha, model in ridge_models.items()])
    polynomial_table.to_csv(args.out / "polynomial_metrics.csv", index=False)
    ridge_table.to_csv(args.out / "ridge_metrics.csv", index=False)
    plot_curves(polynomial_table, "degree", args.out / "polynomial_curves.png")
    plot_curves(ridge_table, "alpha", args.out / "ridge_curves.png", True)


    summary = []
    baseline = {"model": "Mean baseline"}
    for name, (_, target) in splits.items():
        baseline.update({f"{name}_{k}": v for k, v in metrics(
            target, np.full(len(target), y.iloc[train].mean())).items()})
    summary.append(baseline)
    for name, model in [("Linear", polynomial_models[1]),
                        (f"Polynomial d={best_degree}", polynomial_models[best_degree]),
                        (f"Ridge d={best_degree}, alpha={best_alpha:.6g}", ridge_models[best_alpha])]:
        summary.append(evaluate(model, splits, model=name))
    summary = pd.DataFrame(summary)
    summary.to_csv(args.out / "summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print("Chosen on validation:", configuration)
    print("Results:", args.out.resolve())


if __name__ == "__main__":
    main()
