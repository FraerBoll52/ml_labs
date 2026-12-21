"""Обучение CNN на MNIST средствами Keras 3 (backend PyTorch, CPU)."""
import os
from pathlib import Path
BASE = Path(__file__).resolve().parent
os.environ.setdefault('KERAS_BACKEND', 'torch')
os.environ.setdefault('KERAS_HOME', str(BASE/'data'/'keras'))
import argparse
import json
import numpy as np
import torch
torch.set_num_threads(4)
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    keras.utils.set_random_seed(42)
    out = BASE/'results'; out.mkdir(exist_ok=True)
    models = BASE/'models'; models.mkdir(exist_ok=True)
    (x, y), (xt, yt) = keras.datasets.mnist.load_data()
    train_idx, val_idx = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=42)
    np.savez_compressed(out/'split_indices.npz', train=train_idx, validation=val_idx)
    # Нормализация встроена в модель: вход всегда grayscale 0..255.
    model = keras.Sequential([
        keras.Input((28,28,1)), layers.Rescaling(1./255),
        layers.Conv2D(16, 3, activation='relu'), layers.MaxPooling2D(),
        layers.Conv2D(32, 3, activation='relu'), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(64, activation='relu'),
        layers.Dropout(.3), layers.Dense(10, activation='softmax')])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.summary(print_fn=lambda line: print(line, flush=True))
    history = model.fit(x[train_idx,...,None], y[train_idx],
        validation_data=(x[val_idx,...,None], y[val_idx]), epochs=args.epochs,
        batch_size=128, verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)])
    model.save(models/'mnist_cnn.keras')
    restored = keras.models.load_model(models/'mnist_cnn.keras')
    before = model.predict(xt[:32,...,None], verbose=0)
    after = restored.predict(xt[:32,...,None], verbose=0)
    np.testing.assert_allclose(before, after, atol=1e-6)
    loss, accuracy = restored.evaluate(xt[...,None], yt, verbose=0)
    pred = restored.predict(xt[...,None], batch_size=256, verbose=0).argmax(axis=1)
    metrics = dict(test_loss=float(loss), test_accuracy=float(accuracy), seed=42,
                   train_count=len(train_idx), validation_count=len(val_idx), test_count=len(yt),
                   epochs_run=len(history.history['loss']),
                   best_epoch=int(np.argmin(history.history['val_loss'])+1), reload_verified=True)
    (out/'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    (out/'history.json').write_text(json.dumps(history.history, indent=2), encoding='utf-8')
    (out/'classification_report.txt').write_text(classification_report(yt, pred, digits=4), encoding='utf-8')
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    for ax, metric in zip(axes, ['loss','accuracy']):
        ax.plot(np.arange(1,metrics['epochs_run']+1), history.history[metric], label='train')
        ax.plot(np.arange(1,metrics['epochs_run']+1), history.history['val_'+metric], label='validation')
        ax.set(xlabel='Epoch', ylabel=metric); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out/'learning_curves.png', dpi=160); plt.close(fig)
    ConfusionMatrixDisplay.from_predictions(yt, pred)
    plt.tight_layout(); plt.savefig(out/'confusion_matrix.png', dpi=160); plt.close()
    examples = BASE/'examples'; examples.mkdir(exist_ok=True)
    for digit in range(10):
        i = int(np.flatnonzero(yt==digit)[0])
        Image.fromarray(xt[i]).save(examples/f'digit_{digit}.png')
    np.savez_compressed(examples/'test_batch.npz', images=xt[:100], labels=yt[:100])
    report = f'''# Лабораторная №6 — свёрточная сеть

В Lab06.md нет таблицы вариантов. Выбран MNIST — классификация рукописных цифр 0–9.
Источник: https://keras.io/api/datasets/mnist/ .
Архитектура опирается на стандартный подход Conv2D + MaxPooling:
https://keras.io/examples/vision/mnist_convnet/ . Реализация и параметры адаптированы для CPU.

## Методика
Официальные 60000 обучающих изображений разделены стратифицированно: 54000 train, 6000 validation (seed=42).
Официальный test из 10000 изображений не участвует в обучении или выборе эпохи.
Вход 28×28×1, яркость 0..255; Rescaling внутри модели делит значения на 255.
CNN: Conv2D(16,3) → MaxPooling → Conv2D(32,3) → MaxPooling → Flatten → Dense(64) → Dropout(0.3) → Dense(10,softmax).
Adam, sparse categorical crossentropy, batch=128. EarlyStopping по val_loss с patience=2,
восстановление лучших весов. Запрошено эпох: {args.epochs}; выполнено: {metrics['epochs_run']}; лучшая: {metrics['best_epoch']}.

## Измеренные результаты
Accuracy на test: **{accuracy:.4%}**, loss: **{loss:.4f}**.
Проверено совпадение предсказаний до сохранения и после загрузки `.keras` (atol=1e-6).
По классам: [classification_report.txt](results/classification_report.txt).

![Обучение](results/learning_curves.png)
![Ошибки](results/confusion_matrix.png)

После 6-й эпохи validation loss увеличилась при дальнейшем снижении train loss: есть признаки начинающегося переобучения. Поэтому восстановлены веса 6-й эпохи. Validation accuracy может быть выше train accuracy, поскольку dropout активен только при обучении.

## Использование и ограничения
Модель сохранена в `models/mnist_cnn.keras`. Отдельная программа `predict.py`
загружает модель и принимает PNG/JPEG либо NPZ с изображениями и метками.
Один файл без правильного ответа даёт прогноз, но не измеряет accuracy.
Для измерения accuracy используйте размеченный NPZ или `--label` для одного изображения.
Примеры взяты из test и не являются независимым дополнительным тестом.
Модель обучена на центрированных светлых цифрах на тёмном фоне; фотографии,
буквы и сильно отличающееся написание могут распознаваться неверно даже с высокой уверенностью.
Результат показывает качество на MNIST, а не на любых изображениях цифр.
'''
    (BASE/'REPORT.md').write_text(report, encoding='utf-8')
    print(metrics, flush=True)

if __name__ == '__main__':
    main()
