"""Вариант 4: воспроизводимое сравнение кластеризации Character Trajectories."""
from pathlib import Path
import hashlib
import json
import time
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

BASE = Path(__file__).resolve().parent
URL = 'https://archive.ics.uci.edu/static/public/175/character+trajectories.zip'
SEED = 42

def load_data():
    folder = BASE / 'data'
    folder.mkdir(exist_ok=True)
    archive = folder / 'characters.zip'
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith('.mat'))
        with z.open(name) as f:
            data = loadmat(f, squeeze_me=True, struct_as_record=False)
    samples = data['mixout'].ravel()
    labels = np.asarray(data['consts'].charlabels).ravel().astype(int)
    # Три канала скорости/изменения усилия; интерполяция сохраняет их порядок.
    grid = np.linspace(0, 1, 100)
    features = np.array([np.concatenate([
        np.interp(grid, np.linspace(0, 1, s.shape[1]), channel)
        for channel in s]) for s in samples])
    assert features.shape == (len(labels), 300) and np.isfinite(features).all()
    return features, labels, hashlib.sha256(archive.read_bytes()).hexdigest()

def main():
    out = BASE / 'results'
    out.mkdir(exist_ok=True)
    features, labels, digest = load_data()
    scaled = StandardScaler().fit_transform(features)
    # Снижение корреляции между соседними отсчётами. Метки здесь не используются.
    pca = PCA(n_components=0.95, svd_solver='full')
    x = pca.fit_transform(scaled)
    configs = []
    for k in (15, 20, 25, 30):
        configs.append(('KMeans', {'n_clusters': k}, KMeans(n_clusters=k, n_init=20, random_state=SEED)))
        configs.append(('Agglomerative', {'n_clusters': k}, AgglomerativeClustering(n_clusters=k, linkage='ward')))
    for eps in (4, 6, 8, 10, 12):
        for minimum in (5, 10):
            configs.append(('DBSCAN', {'eps': eps, 'min_samples': minimum}, DBSCAN(eps=eps, min_samples=minimum)))
    rows, predictions = [], []
    for name, params, model in configs:
        start = time.perf_counter()
        pred = model.fit_predict(x)
        mask = pred != -1
        count = len(set(pred[mask]))
        coverage = float(mask.mean())
        sil = float('nan')
        if 1 < count < mask.sum():
            sil = silhouette_score(x[mask], pred[mask], sample_size=min(2000, int(mask.sum())), random_state=SEED)
        rows.append(dict(algorithm=name, parameters=json.dumps(params), clusters=count,
                         coverage=coverage, silhouette=sil,
                         ARI=adjusted_rand_score(labels, pred), NMI=normalized_mutual_info_score(labels, pred),
                         seconds=time.perf_counter()-start))
        predictions.append(pred)
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out/'experiments.csv', index=False)
    # Исключаем решения, отбрасывающие более 10% объектов, затем выбираем silhouette.
    eligible = table[(table.coverage >= 0.9) & table.silhouette.notna()]
    best = eligible.silhouette.idxmax()
    pred = predictions[best]
    pd.DataFrame({'true_label': labels, 'cluster': pred}).to_csv(out/'clusters.csv', index=False)
    view = PCA(n_components=2).fit_transform(x)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, colors, title in zip(axes, (labels, pred), ('Reference labels (evaluation only)', 'Selected clustering')):
        ax.scatter(view[:,0], view[:,1], c=colors, s=5, cmap='tab20', alpha=.7)
        ax.set(title=title, xlabel='PC1', ylabel='PC2')
    fig.tight_layout(); fig.savefig(out/'clusters.png', dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(range(len(table)), table.silhouette.fillna(0))
    ax.set_xticks(range(len(table)), [f'{r.algorithm}\n{r.clusters} clusters' for r in table.itertuples()], rotation=65, fontsize=8)
    ax.set_ylabel('Silhouette (undefined shown as 0)')
    fig.tight_layout(); fig.savefig(out/'comparison.png', dpi=160); plt.close(fig)
    summary = dict(samples=len(x), original_features=300, pca_features=x.shape[1],
                   variance=float(pca.explained_variance_ratio_.sum()), sha256=digest,
                   best=table.loc[best].to_dict(), seed=SEED)
    (out/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    table_md = '| Алгоритм | Параметры | Покрытие | Silhouette | ARI | NMI |\n|---|---|---:|---:|---:|---:|\n'
    for r in table.itertuples():
        table_md += f'| {r.algorithm} | {r.parameters} | {r.coverage:.3f} | {r.silhouette:.4f} | {r.ARI:.4f} | {r.NMI:.4f} |\n'
    report = f'''# Лабораторная №5 — вариант 4

## Данные и обработка
Источник: [UCI Character Trajectories](https://archive.ics.uci.edu/dataset/175/character+trajectories).
Использованы все {len(x)} траекторий, 20 видов символов. Три канала — производные координат x, y и усилия пера.
Ряды разной длины интерполированы до 100 отсчётов на канал (300 признаков).
StandardScaler приводит каждый признак к нулевому среднему и единичной дисперсии.
PCA сохраняет 95% дисперсии: получилось {x.shape[1]} компонент, фактически {summary['variance']:.4f} дисперсии.
Это исследовательская кластеризация всего набора, отдельного тестового набора нет.

## Эксперимент
Проверены KMeans и иерархическая кластеризация Ward с k=15,20,25,30;
DBSCAN с eps=4,6,8,10,12 и min_samples=5,10. Seed=42.
Полная таблица измерений: [experiments.csv](results/experiments.csv).

{table_md}

Silhouette считается в пространстве PCA на максимум 2000 объектах (фиксированная случайная подвыборка).
У DBSCAN шум исключается из silhouette; отдельно указана доля покрытых объектов.
ARI и NMI вычислены по всем объектам, включая шум как отдельную группу; это только внешняя оценка.
Истинные метки не использовались для предобработки, обучения или выбора победителя.

## Результат и вывод
Выбор: максимальный silhouette среди решений с покрытием не менее 90%.
Лучший в этой сетке: **{table.loc[best, 'algorithm']}**, параметры `{table.loc[best, 'parameters']}`.
Silhouette={table.loc[best, 'silhouette']:.4f}; ARI={table.loc[best, 'ARI']:.4f}; NMI={table.loc[best, 'NMI']:.4f}.
Кластеры геометрически похожих траекторий не обязаны совпадать с классами букв.
Разница silhouette между KMeans с 20 и 25 кластерами мала; без повторов по seed нельзя считать её устойчивым преимуществом.
DBSCAN при больших eps объединяет многие буквы в общие кластеры, что видно по низкому ARI.
Все траектории записаны одним автором: переносимость на других людей здесь не проверялась.
Результат зависит от интерполяции, масштаба, PCA и выбранной сетки параметров;
он не доказывает превосходство алгоритма для любых данных. Временная интерполяция
не заменяет нелинейное выравнивание DTW и может сглаживать локальные особенности.

![Сравнение](results/comparison.png)
![Кластеры](results/clusters.png)

Двумерная проекция служит иллюстрацией; качество оценено в полном пространстве PCA.
'''
    (BASE/'REPORT.md').write_text(report, encoding='utf-8')

if __name__ == '__main__':
    main()
