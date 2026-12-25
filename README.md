# motorcycle-helmet-classification-cnn

# Motorcycle Helmet Type Classification Using a Custom CNN

A convolutional neural network built from scratch to classify motorcycle helmet types.

## Classes

1. Full-face helmet
2. Half-face helmet
3. Off-road helmet

Dataset details are in [data/dataset_info.md](data/dataset_info.md).

## Project structure

```
src/
  cnn_components.py   Manual CNN operations in NumPy (Part A)
  dataset.py          Loading images, labels and train/val/test splits
  preprocess.py       Resizing, RGB conversion and normalization
  find_breaks.py      Near-duplicate detection to prevent data leakage
data/
  dataset_info.md     Dataset source and preparation notes
```

## Setup

```bash
pip install -r requirements.txt
```

## Finding duplicate images

```bash
python src/find_breaks.py "path/to/image/folder"
```

## Status

- [ ] Part A: manual CNN forward pass
- [ ] Part B: trainable CNN with custom training loop
- [ ] Dataset loading and splits
- [ ] Experiments and evaluation
- [ ] Inference demo

## Dataset setup

Download the Helmet Wearing Image Dataset from https://data.mendeley.com/datasets/tm72fkfxd5/3
and extract it so the class folders are at:

data/raw/Helmet Wearing Image Dataset/Correct way/Correct way/