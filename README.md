# Detecting Speed and Tempo Alterations in Speech

**Author:** Awon Alnsour  
**University:** University of Sheffield  

This repository contains the implementation of machine learning pipelines for **detecting speed and tempo modifications in 1-second speech utterances**. Two distinct systems were developed:

- **Speed Detection:** Linear spectral averaging features classified with a Linear SVC.  
- **Tempo Detection:** Feature-engineered representation (MFCCs, modulation features, rhythm, temporal statistics) classified with an RBF SVM.  

Both models are trained and evaluated using classical machine learning techniques without embeddings or deep learning, highlighting the challenge of capturing subtle temporal patterns.

## Project Overview

The main scripts are located in `src/modified_fbank`:

- `train_speed.py` – trains the speed classification model  
- `train_tempo.py` – trains the tempo classification model  
- `evaluate.py` – evaluates trained models on the test set  

Trained models are saved in `models/modified_fbank`:

- `model.speed.joblib` – trained speed model  
- `model.tempo.joblib` – trained tempo model  

## Dependencies

- Python ≥ 3.9
- numpy, scipy
- scikit-learn
- imbalanced-learn
- matplotlib

You can install the main dependencies via:

```bash
pip install numpy scipy scikit-learn imbalanced-learn matplotlib
```

## How to run

You can evaluate the models by running the following command in the terminal.

**Evaluate speed model:**

```bash
python src/evaluate.py src/modified_fbank models/modified_fbank/model.speed.joblib data/fbank_speed.test1.joblib
```

**Evaluate tempo model:**

```bash
python src/evaluate.py src/modified_fbank models/modified_fbank/model.tempo.joblib data/fbank_tempo.test1.joblib
```

## Folder Structure

QSAR-speech-tempo/
├── src/
│   └── modified_fbank/
│       ├── train_speed.py  # train speed model
│       └── train_tempo.py  # train tempo model
│   ├── __init__.py
│   └── evaluate.py # evaluate models and produce confusion matrix
├── models/
│   └── modified_fbank/
│       ├── model.speed.joblib  # saved speed model
│       └── model.tempo.joblib  # saved tempo model
├── data/  
│   ├── fbank_speed.test1.joblib    # speed testing dataset
│   └── fbank_tempo.test1.joblib    # tempo training dataset   
├── README.md
└── requirements.txt
