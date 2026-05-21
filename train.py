"""Etapa 2 - Treino do modelo LSTM.

Le os .npy de dataset/poses/<sinal> (um arquivo por clipe, shape
frames x 1662), aplica features.select_features, treina a rede e salva
o modelo + classes.npy. Roda na GPU AMD via DirectML.

Mudancas vs. tutorial (que divergia em letras/palavras):
  - LSTM com tanh (padrao) em vez de relu -> nao explode mais.
  - clipnorm + learning rate menor -> treino estavel.
  - Dropout + modelo menor -> menos overfitting (dataset pequeno).
  - Validacao real + EarlyStopping no val_loss + ReduceLROnPlateau.
  - features.select_features (sem face, normalizado) -> aprende o gesto.
  - Split por ORDEM DE GRAVACAO (nao aleatorio): clipes vizinhos do
    mesmo sinal sao quase identicos; impedir que um caia no treino e
    o gemeo no teste -> acuracia de teste honesta (antes F/T saia
    100% no papel e falhava ao vivo).
"""

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, TensorBoard)
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

import config
from features import FEATURE_SIZE, select_features


def load_dataset():
    poses_dir = config.DATASET_PATH / "poses"
    if not poses_dir.is_dir():
        raise FileNotFoundError(
            f"Pasta nao encontrada: {poses_dir}. Rode collect_data.py antes."
        )
    label_to_index = {label: index
                      for index, label in enumerate(config.signals)}
    sequences, labels, recording_order = [], [], []
    for signal in config.signals:
        # Clipes do sinal: dataset/poses/<sinal>/<seq>.npy, ordenados
        # pelo numero da sequencia (nome do arquivo sem extensao).
        signal_dir = poses_dir / signal
        if not signal_dir.is_dir():
            raise FileNotFoundError(
                f"Pasta nao encontrada: {signal_dir}. Rode collect_data.py antes."
            )
            
        clip_paths = sorted(signal_dir.glob("*.npy"),
                            key=lambda p: int(p.stem))
        if not clip_paths:
            raise FileNotFoundError(
                f"Nenhum clipe .npy em {signal_dir}. Rode collect_data.py antes."
            )
        
        for path in clip_paths:
            clip = np.load(path)  # shape: (n_frames, 1662)
            n_frames_available = clip.shape[0]
            if n_frames_available < config.frames_to_record:
                raise ValueError(
                    f"{path} tem {n_frames_available} frames < "
                    f"frames_to_record={config.frames_to_record}.")

            start = (n_frames_available - config.frames_to_record) // 2
            window = [select_features(clip[i])
                      for i in range(start, start + config.frames_to_record)]
            sequences.append(window)
            labels.append(label_to_index[signal])
            recording_order.append(int(path.stem))  # ordem de gravacao

    X = np.array(sequences, dtype=np.float32)
    y = to_categorical(labels).astype(int)
    print("Dataset:", X.shape, "->", y.shape)
    return X, y, np.array(labels), np.array(recording_order)


def _split_by_recording_order(labels, recording_order,
                              holdout_fraction, pool_indices):
    """Por classe, tira de `pool_indices` os ULTIMOS `holdout_fraction`
    clipes (maior id de gravacao = gravados por ultimo) como held-out.
    Devolve (kept_indices, heldout_indices) sobre os arrays originais.

    Continua estratificado (toda classe nos dois lados) e nao deixa
    clipe vizinho cruzar a fronteira -> avaliacao honesta.
    """
    labels = np.asarray(labels)
    recording_order = np.asarray(recording_order)
    pool_indices = np.asarray(pool_indices)
    kept_indices, heldout_indices = [], []
    for class_label in np.unique(labels[pool_indices]):
        class_indices = pool_indices[labels[pool_indices] == class_label]
        class_indices = class_indices[
            np.argsort(recording_order[class_indices])]  # ordem de gravacao
        n_heldout = max(1, int(round(len(class_indices) * holdout_fraction)))
        heldout_indices.extend(class_indices[-n_heldout:])
        kept_indices.extend(class_indices[:-n_heldout])
    return (np.array(kept_indices, dtype=int),
            np.array(heldout_indices, dtype=int))


def build_model():
    # recurrent_dropout != 0 forca o kernel LSTM generico: o DirectML nao
    # implementa CudnnRNN (LSTM acelerada). Mantemos tanh (estavel) e ainda
    # ganhamos regularizacao recorrente, util com poucos dados.
    model = Sequential([
        LSTM(64, return_sequences=True, recurrent_dropout=0.25,
             input_shape=(config.frames_to_record, FEATURE_SIZE)),
        Dropout(0.2),
        LSTM(32, return_sequences=False, recurrent_dropout=0.25),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(config.signals.shape[0], activation="softmax"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=5e-4, clipnorm=1.0),
        loss="categorical_crossentropy",
        metrics=["categorical_accuracy"],
    )
    return model


def main(epochs=500):
    X, y, labels, recording_order = load_dataset()

    # 3 blocos por classe, sempre os clipes gravados POR ULTIMO p/ val
    # e teste (ver _split_by_recording_order). Split aleatorio vazava
    # clipes quase-gemeos treino<->teste e inflava a acuracia.
    all_indices = np.arange(len(labels))
    trainval_indices, test_indices = _split_by_recording_order(
        labels, recording_order, 0.15, all_indices)
    train_indices, val_indices = _split_by_recording_order(
        labels, recording_order, 0.18, trainval_indices)
    np.random.default_rng(42).shuffle(train_indices)  # batches misturadas

    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]
    X_test, y_test = X[test_indices], y[test_indices]
    print(f"Split (clipes) -> treino {len(train_indices)}, "
          f"val {len(val_indices)}, teste {len(test_indices)}")

    model = build_model()
    model.summary()

    callbacks = [
        TensorBoard(log_dir=config.LOG_DIR),
        EarlyStopping(monitor="val_loss", patience=40,
                      restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                          patience=15, min_lr=1e-5),
    ]
    model.fit(X_train, y_train, epochs=epochs, batch_size=16,
              validation_data=(X_val, y_val), callbacks=callbacks)

    y_pred = np.argmax(model.predict(X_test), axis=1).tolist()
    y_true = np.argmax(y_test, axis=1).tolist()
    # Classes fixas na ordem de config.signals, mesmo que alguma nao
    # apareca no split de teste (dataset pequeno).
    class_names = [str(s) for s in config.signals]
    class_label_indices = list(range(len(config.signals)))
    print("\nMatriz de confusao (linha = verdadeiro, coluna = predito;"
          "\nordem = config.signals):\n",
          confusion_matrix(y_true, y_pred, labels=class_label_indices))
    print("\nRelatorio de classificacao:\n",
          classification_report(y_true, y_pred,
                                 labels=class_label_indices,
                                 target_names=class_names,
                                 zero_division=0))

    model.save(config.MODEL_PATH)
    np.save(config.CLASSES_PATH, config.signals)
    print("Modelo salvo em:", config.MODEL_PATH)
    print("Labels salvas em:", config.CLASSES_PATH)


if __name__ == "__main__":
    main()
