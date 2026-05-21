"""Configuracao compartilhada entre coleta, treino e inferencia.

Mantenha estes valores iguais nos tres scripts. Se mudar `actions`,
`sequence_length` ou o tamanho do vetor de keypoints, sera preciso
coletar dados e treinar o modelo de novo.
"""

import os

import numpy as np
from pathlib import Path

MODEL_VERSION = "v2"

#Sinais que serao utilizados no modelo
signals = np.array([
    "oi", "nome", "h", "x", "k","a", "b", "f","tchau","t",
])


#?Record config
#Sinais para gravar
signals_to_record = np.array([
    "t"
])
# Quantos videos por classe gravar.
videos_per_class = 30

#Quantos frames gravar do video
frames_to_record = 20

start_record_index = 0

# Tamanho do vetor de keypoints do MediaPipe Holistic:
#   pose 33*4 + face 468*3 + mao esq 21*3 + mao dir 21*3 = 1662
NUM_KEYPOINTS = 33 * 4 + 468 * 3 + 21 * 3 + 21 * 3  # 1662

# PATHS
ROOT_DIR   = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
DATASET_PATH = ROOT_DIR / "dataset"
MODEL_PATH =   MODELS_DIR / MODEL_VERSION / "model.h5"
CLASSES_PATH = MODELS_DIR / MODEL_VERSION / "classes.npy"
LOG_DIR =      MODELS_DIR / "Logs"