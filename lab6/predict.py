"""Загрузка сохранённой Keras CNN и проверка изображения либо размеченного NPZ."""
import os
os.environ.setdefault('KERAS_BACKEND', 'torch')
import argparse
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
import keras
from PIL import Image, ImageOps
BASE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--model', type=Path, default=BASE/'models'/'mnist_cnn.keras')
    parser.add_argument('--label', type=int, choices=range(10))
    parser.add_argument('--invert', action='store_true', help='Для тёмной цифры на светлом фоне')
    args = parser.parse_args()
    labels = None
    if args.input.suffix.lower() == '.npz':
        with np.load(args.input, allow_pickle=False) as data:
            images = data['images'].astype('float32')
            labels = data['labels'] if 'labels' in data else None
        if images.ndim == 3:
            images = images[...,None]
        if images.ndim != 4 or images.shape[1:] != (28,28,1) or len(images)==0:
            parser.error('NPZ images должны иметь форму (N,28,28) или (N,28,28,1), N>0')
        if not np.isfinite(images).all() or images.min()<0 or images.max()>255:
            parser.error('Яркость должна быть конечной в диапазоне 0..255')
        if labels is not None and (labels.shape != (len(images),) or not np.isin(labels, range(10)).all()):
            parser.error('labels должны иметь форму (N,) и содержать классы 0..9')
        if args.invert:
            images = 255-images
    else:
        with Image.open(args.input) as source:
            img = ImageOps.exif_transpose(source).convert('L')
            if args.invert:
                img = ImageOps.invert(img)
            img = ImageOps.pad(img, (28,28), method=Image.Resampling.LANCZOS, color=0)
            images = np.array(img, dtype='float32')[None,...,None]
        if args.label is not None:
            labels = np.array([args.label])
    model = keras.models.load_model(args.model)
    probabilities = model.predict(images, verbose=0)
    predicted = probabilities.argmax(axis=1)
    for i in range(min(20,len(images))):
        print(f'{i}: digit={predicted[i]}, confidence={probabilities[i,predicted[i]]:.4f}')
    if labels is not None:
        print(f'Accuracy: {(predicted==labels).mean():.4%} on {len(labels)} labeled images')
    else:
        print('No labels supplied: accuracy cannot be calculated.')

if __name__ == '__main__':
    main()
