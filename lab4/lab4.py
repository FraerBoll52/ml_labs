"""Лабораторная 4, вариант 4"""
import argparse
import io
import json
import urllib.request
import warnings
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("TkAgg")  # Отдельные окна вместо сохранения без интерфейса.
import matplotlib.pyplot as plt
plt.ioff()
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             ConfusionMatrixDisplay)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/257/user+knowledge+modeling.zip"
FEATURES = ["STG", "SCG", "STR", "LPR", "PEG"]
CLASSES = ["Very Low", "Low", "Middle", "High"]
SEED = 42


def load_data(path):

    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".xls")]
            if len(names) != 1:
                raise ValueError("Ожидается один исходный XLS внутри архива UCI.")
            raw = io.BytesIO(z.read(names[0]))
    else:
        raw = path
    sheets = pd.read_excel(raw, sheet_name=None, engine="xlrd")
    result = {}
    for name, frame in sheets.items():
        kind = "train" if "training" in name.lower() else "test" if "test" in name.lower() else None
        if kind is None:
            continue
        frame.columns = [str(c).strip().upper() for c in frame.columns]
        frame = frame[FEATURES + ["UNS"]].dropna(how="all").copy()
        frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric, errors="raise")
        # В исходных листах встречаются Very Low и very_low: это один класс.
        frame["UNS"] = frame["UNS"].astype(str).str.strip().str.replace("_", " ").str.title()
        if frame.isna().any().any() or not np.isfinite(frame[FEATURES]).all().all():
            raise ValueError("Обнаружены неизвестные или некорректные значения.")
        if not set(frame.UNS).issubset(CLASSES):
            raise ValueError(f"Неизвестные классы: {set(frame.UNS)}")
        if kind in result:
            raise ValueError("Неоднозначные имена листов.")
        result[kind] = frame.reset_index(drop=True)
    if set(result) != {"train", "test"}:
        raise ValueError("В XLS должны быть листы Training_Data и Test_Data.")
    return result["train"], result["test"]


def validation_split(y, fraction=0.2):

    rng = np.random.default_rng(SEED)
    train, val = [], []
    for label in CLASSES:
        indices = np.flatnonzero(y.to_numpy() == label)
        if len(indices) < 2:
            raise ValueError("Для каждого класса нужны минимум две обучающие строки.")
        rng.shuffle(indices)
        n = max(1, min(len(indices) - 1, round(len(indices) * fraction)))
        val.extend(indices[:n])
        train.extend(indices[n:])
    rng.shuffle(train)
    rng.shuffle(val)
    assert not set(train) & set(val)
    assert len(train) + len(val) == len(y)
    return train, val


def build_model(kind, params):
    if kind == "Perceptron":
        estimator = Perceptron(penalty="l2", max_iter=3000,
                                tol=1e-4, random_state=SEED, **params)
    else:
        estimator = MLPClassifier(hidden_layer_sizes=(16,), activation="relu",
                                  max_iter=3000, max_fun=30000, tol=1e-5,
                                  early_stopping=False, random_state=SEED, **params)
    return make_pipeline(StandardScaler(), estimator)


def scores(model, x, y):
    prediction = model.predict(x)
    return {"accuracy": accuracy_score(y, prediction),
            "macro_f1": f1_score(y, prediction, labels=CLASSES,
                                 average="macro", zero_division=0)}


def configurations():
    for eta in [0.001, 0.01, 0.1, 1.0]:
        for alpha in [0.0001, 0.01, 1.0]:
            yield "Perceptron", {"eta0": eta, "alpha": alpha}
    for solver in ["sgd", "adam", "lbfgs"]:

        for alpha in [0.0001, 0.01, 1.0]:
            if solver == "lbfgs":
                yield "MLP", {"solver": solver, "alpha": alpha}
            else:
                for rate in [0.001, 0.01, 0.1]:
                    yield "MLP", {"solver": solver, "alpha": alpha,
                                  "learning_rate_init": rate}


def experiment_plots(table, output):
    # В каждом окне меняем один параметр, остальные фиксируем.
    for variable, filename in [("rate", "learning_rate_curves.png"),
                               ("alpha", "regularization_curves.png")]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
        for ax, kind, solver in zip(axes, ["Perceptron", "MLP", "MLP"], [None, "sgd", "adam"]):
            sub = table[table.model == kind]
            rate_column = "eta0" if kind == "Perceptron" else "learning_rate_init"
            if solver is not None:
                sub = sub[sub.solver == solver]
            if variable == "rate":
                sub = sub[np.isclose(sub.alpha, 0.01)]
                column, xlabel, fixed = rate_column, "Шаг обучения", "alpha=0.01"
            else:
                sub = sub[np.isclose(sub[rate_column], 0.01)]
                column, xlabel, fixed = "alpha", "Коэффициент регуляризации alpha", "шаг=0.01"
            sub = sub.sort_values(column)
            for part, label in [("train", "Обучающая"), ("validation", "Валидационная")]:
                ax.plot(sub[column], sub[part + "_accuracy"] * 100, "o-", label=label)
            ax.set_xscale("log")
            ax.set_xlabel(xlabel)
            ax.set_title(f"{kind} {solver or ''}\n{fixed}")
            ax.set_ylim(0, 105)
            ax.grid(alpha=0.3)
            ax.legend()
        axes[0].set_ylabel("Точность (accuracy), %")
        fig.suptitle("Точность в зависимости от " + ("шага обучения" if variable == "rate" else "регуляризации"))
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.show(block=True)
        plt.close(fig)
    # У L-BFGS нет управляемого learning_rate_init; сравниваем оптимизаторы отдельно.
    mlp = table[table.model == "MLP"]
    sub = mlp[np.isclose(mlp.alpha, 0.01) & ((mlp.solver == "lbfgs") | np.isclose(mlp.learning_rate_init, 0.01))]
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(sub))
    for offset, part, label in [(-0.18, "train", "Обучающая"), (0.18, "validation", "Валидационная")]:
        ax.bar(positions + offset, sub[part + "_accuracy"] * 100, width=0.36, label=label)
    ax.set_xticks(positions, sub.solver)
    ax.set_ylabel("Точность (accuracy), %")
    ax.set_title("Оптимизаторы MLP: alpha=0.01; шаг SGD/Adam=0.01")
    ax.set_ylim(0, 105)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "solver_comparison.png", dpi=160)
    plt.show(block=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data/user_knowledge.zip")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", type=Path, default=BASE / "results")
    args = parser.parse_args()
    if args.download and not args.data.exists():
        args.data.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.data.with_suffix(".part")
        urllib.request.urlretrieve(URL, temporary)
        if not zipfile.is_zipfile(temporary):
            raise ValueError("Загружен не ZIP-архив.")
        temporary.replace(args.data)
    if not args.data.exists():
        parser.error("Укажите --download.")
    args.out.mkdir(parents=True, exist_ok=True)
    source_train, test = load_data(args.data)
    train_idx, val_idx = validation_split(source_train.UNS)
    train, val = source_train.iloc[train_idx], source_train.iloc[val_idx]
    print(f"Train={len(train)}, validation={len(val)}, test={len(test)}", flush=True)
    counts = pd.DataFrame({name: frame.UNS.value_counts() for name, frame in
                          [("train", train), ("validation", val), ("test", test)]}).reindex(CLASSES)
    counts.to_csv(args.out / "class_counts.csv")
    np.savez(args.out / "split_indices.npz", train=train_idx, validation=val_idx)
    rows, models = [], []
    for number, (kind, params) in enumerate(configurations()):
        model = build_model(kind, params)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train[FEATURES], train.UNS)
        row = {"id": number, "model": kind, **params,
               "convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in caught)}
        for name, frame in [("train", train), ("validation", val)]:
            row.update({name + "_" + key: value for key, value in scores(model, frame[FEATURES], frame.UNS).items()})
        rows.append(row)
        models.append((model, params))
        print(f"{number + 1}/33 {kind}: validation accuracy={row['validation_accuracy']:.4f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.out / "experiments.csv", index=False)
    experiment_plots(table, args.out)
    # Сначала фиксируем победителей по validation; при равенстве — macro-F1 и id.
    winners = [table[table.model == kind].sort_values(
        ["validation_accuracy", "validation_macro_f1", "id"], ascending=[False, False, True]).iloc[0]
        for kind in ["Perceptron", "MLP"]]
    chosen = {row.model: models[int(row.id)][1] for row in winners}
    (args.out / "chosen_parameters.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    summary = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for row, ax in zip(winners, axes):
        model, _ = models[int(row.id)]
        prediction = model.predict(test[FEATURES])
        summary.append({"model": row.model, "validation_accuracy": row.validation_accuracy,
                        "convergence_warning": row.convergence_warning,
                        **scores(model, test[FEATURES], test.UNS)})
        (args.out / f"{row.model}_report.txt").write_text(classification_report(
            test.UNS, prediction, labels=CLASSES, zero_division=0), encoding="utf-8")
        ConfusionMatrixDisplay.from_predictions(test.UNS, prediction, labels=CLASSES,
                                               ax=ax, colorbar=False, cmap="Greys")
        ax.set_title(row.model)
    fig.tight_layout()
    fig.savefig(args.out / "confusion_matrices.png", dpi=160)
    plt.show(block=True)
    plt.close(fig)
    result = pd.DataFrame(summary)
    result.to_csv(args.out / "summary.csv", index=False)
    print(result.to_string(index=False))
    print("Chosen parameters:", chosen)
    print("Results:", args.out.resolve())


if __name__ == "__main__":
    main()
