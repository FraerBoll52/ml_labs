# Лабораторная 4 — вариант 4

## Запуск

В папке с lab4.py выполните:

```powershell
python -m pip install -r requirements.txt
python lab4.py
```

В [user_knowledge.zip](data/user_knowledge.zip) находятся 258 обучающих и 145 тестовых примеров. Распаковывать архив не требуется. Если файл удалён, его можно восстановить командой `python lab4.py --download`.

H. Kahraman, I. Colak, S. Sagiroglu. [User Knowledge Modeling](https://doi.org/10.24432/C5231X). UCI Machine Learning Repository, 2009. Архив приведён без изменений по лицензии [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Что изучаем

Классификацию — выбор одной из четырех категорий уровня знаний. Набор User Knowledge Modeling содержит STG, SCG, STR, LPR, PEG (пять признаков учебной активности и результатов экзаменов), UNS (класс). Описание метода и результатов находится в отчёте ../lab4.docx.

## Как устроен код

1. `load_data` читает официальный XLS из ZIP; оставляет нужные столбцы, проверяет значения, объединяет варианты написания Very Low/very_low. Официальное разделение на 258 обучающих и 145 тестовых объектов сохраняется.
2. `validation_split` самостоятельно перемешивает индексы отдельно для каждого класса и выделяет около 20% обучающего листа в validation. Получается 205 train, 53 validation, 145 test. Стратификация сохраняет представительство классов.
3. `build_model` возвращает Pipeline из StandardScaler и классификатора. Средние и масштабы определяются только на train. Это предотвращает утечку из проверочных данных.
4. `configurations` задает 12 комбинаций Perceptron и 21 комбинацию MLP. У Perceptron варьируются eta0 и alpha, при этом penalty='l2' включает регуляризацию. У MLP варьируются solver, alpha и learning_rate_init; для L-BFGS шаг не перебирается, поскольку он не применяется этим оптимизатором.
5. В `main` метод `fit` обучает модель, `scores` считает accuracy и macro-F1 для train/validation. Предупреждения о несходимости не теряются: для них есть столбец в CSV.
6. `experiment_plots` рисует зависимости от параметров. В каждом сечении сетки остальные параметры фиксированы; они указаны на графиках.
7. Победитель каждой семьи выбирается по validation accuracy, затем macro-F1, затем порядку в сетке. Только после фиксации параметров оценивается test. Модели не переобучаются на объединенных train+validation.
8. На тесте формируются таблица итогов, classification_report и матрицы ошибок. Диагональ матрицы — правильные ответы, остальные клетки — ошибки.

`if __name__ == '__main__'` запускает программу при прямом запуске файла. `Path(__file__).resolve().parent` задает папку скрипта, поэтому файлы не зависят от рабочей папки PyCharm. `yield` в configurations по очереди возвращает настройки. `**params` передает словарь как именованные аргументы конструктора. `iloc` выбирает строки по позициям. `np.isclose` сравнивает дробные значения с допуском.

## Проверенные результаты

Запуск: Python 3.12, scikit-learn 1.9.1, seed=42. Результат может немного отличаться между версиями библиотек.

| Модель | Выбранные параметры | Validation accuracy | Test accuracy | Test macro-F1 |
|---|---|---:|---:|---:|
| Perceptron | eta0=0.1, alpha=0.0001, L2 | 0.792453 | 0.655172 | 0.573714 |
| MLP | (16,), ReLU, SGD, learning_rate_init=0.01, alpha=0.0001 | 1.000000 | 0.951724 | 0.949183 |

У выбранных моделей нет ConvergenceWarning. MLP правильно классифицировал 138 из 145 тестовых объектов; Perceptron — 95 из 145. В этом эксперименте MLP обобщает лучше линейного Perceptron. Это не доказывает превосходства любой нейросети над любой линейной моделью. Идеальная accuracy на небольшой validation не означает отсутствие ошибок на новых данных. Для более устойчивой оценки можно повторять выбор на нескольких seed или применять кросс-валидацию внутри обучающих данных, сохраняя тест независимым.

## Что включить в отчет

Источник и описание данных; размеры частей; масштабирование без утечки; различия Perceptron/MLP; исследованную сетку; графики из results; выбранные параметры и тестовые метрики; вывод по результатам. Все 33 запуска записаны в experiments.csv. Графики показывают сечения сетки, поэтому лучший результат всей сетки может лежать вне конкретного сечения.

Файлы: `perceptron_experiments.png`, `mlp_experiments.png`, `confusion_matrices.png`, `summary.csv`, `experiments.csv`, `class_counts.csv`, `chosen_parameters.json`, `Perceptron_report.txt`, `MLP_report.txt`. Индексы train/validation относительно исходного обучающего листа сохранены в split_indices.npz.

## Источники

- Набор: https://archive.ics.uci.edu/dataset/257/user+knowledge+modeling
- Авторы: Kahraman, Colak, Sagiroglu. DOI: https://doi.org/10.24432/C5231X
- MLP: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
- Perceptron: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Perceptron.html

На странице UCI встречаются несогласованные сведения о количестве объектов/классов. В работе размеры определяются непосредственно по официальным листам исходного файла.
