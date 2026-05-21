"""Etapa 3 - Inferencia em tempo real.

Carrega action.h5 + actions.npy, le a webcam, mantem uma janela
deslizante de `sequence_length` frames e prediz o sinal.

Controles:  q = sair
"""

import os
import time

import cv2
import numpy as np


import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')

from tensorflow.keras.models import load_model

import config
from features import FEATURE_SIZE, select_features
from keypoints import (
    create_holistic,
    draw_styled_landmarks,
    extract_keypoints,
    mediapipe_detection,
    open_camera,
)

THRESHOLD = 0.9          # confianca minima para aceitar a predicao
STABILITY = 5            # nº de inferencias consistentes antes de confirmar

# --- Performance / responsividade (mexa aqui pra calibrar) ---
INFER_EVERY = 2        # roda o modelo a cada N frames 
HOLISTIC_EVERY = 1       # roda o MediaPipe a cada N frames 
                         # 1 = todo frame (mais preciso). 2 = ~2x fps,
                         # mas amostra o gesto mais esparso (perde um
                         # pouco de acuracia). Suba/baixe e compare.
HAND_LOST_GRACE = 30     # frames sem mao ate ir pra IDLE. Enquanto isso
                         # mantem a janela e continua inferindo -> abaixar
                         # a mao no fim do sinal NAO corta a deteccao.

COLORS = [(245, 117, 16), (117, 245, 16), (16, 117, 245),
          (117, 16, 245), (16, 245, 117), (245, 16, 117)]


def visualize_probabilities(res, actions, frame, colors):
    """Desenha uma barra de probabilidade por sinal sobre o frame.

    Args:
        res: vetor softmax devolvido pelo modelo -- uma probabilidade
            (float 0..1) por sinal, na MESMA ordem de `actions`. E o
            `infer(...).numpy()[0]` do main: shape (len(actions),).
        actions: array de nomes dos sinais (rotulos), len == len(res).
        frame: imagem BGR (np.ndarray) onde desenhar; nao e modificada
            (trabalha sobre uma copia).
        colors: lista de cores BGR; ciclada se houver mais sinais que
            cores.

    Returns:
        Copia do frame com uma barra horizontal por sinal: o
        comprimento e proporcional a `res[i]` e o texto mostra
        "<sinal> <prob>".
    """
    out = frame.copy()
    bar_h = 30          # altura da barra
    row_h = 40          # espacamento vertical entre barras
    top = 60            # y da primeira barra
    max_w = 100         # largura (px) que corresponde a prob 1.0
    for num, prob in enumerate(res):
        color = colors[num % len(colors)]
        y0 = top + num * row_h
        cv2.rectangle(out, (0, y0), (int(prob * max_w), y0 + bar_h),
                      color, -1)
        cv2.putText(out, f"{actions[num]} {prob:.2f}",
                    (0, y0 + bar_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out


def make_predictor(model):
    spec = tf.TensorSpec(
        [1, config.frames_to_record, FEATURE_SIZE], tf.float32)

    @tf.function(input_signature=[spec])
    def _infer(x):
        return model(x, training=False)

    return _infer


def main():
    actions = np.load(config.CLASSES_PATH)
    model = load_model(config.MODEL_PATH)
    infer = make_predictor(model) 

    sequence = []
    sentence = []
    predictions = []
    last_word, last_conf = "", 0.0
    frame_idx = 0
    results = None
    fps, t_prev = 0.0, time.time()
    res = None

    cap = open_camera(0)
    with create_holistic() as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                continue
            frame_idx += 1

            run_mp = results is None or frame_idx % HOLISTIC_EVERY == 0
            if run_mp:
                image, results = mediapipe_detection(frame, holistic)
            else:
                image = frame

            hands_present = results is not None and (
                results.left_hand_landmarks is not None
                or results.right_hand_landmarks is not None)

            if hands_present:
                state, active = "DETECTANDO", True
                if run_mp:  # so empilha keypoints realmente novos
                    sequence.append(
                        select_features(extract_keypoints(results)))
                    sequence = sequence[-config.frames_to_record:]
            else:
                state, active = "IDLE - mostre as maos", False
                sequence.clear()
                predictions.clear()
                last_word, last_conf = "", 0.0

            #inferencia compilada, so com a janela cheia e
            # a cada INFER_EVERY frames.
            if (active and len(sequence) == config.frames_to_record
                    and frame_idx % INFER_EVERY == 0):
                x = np.expand_dims(
                    np.asarray(sequence, dtype=np.float32), axis=0)
                res = infer(tf.constant(x)).numpy()[0]
                pred = int(np.argmax(res))
                predictions.append(pred)
                last_word, last_conf = str(actions[pred]), float(res[pred])
                

                stable = (len(predictions) >= STABILITY
                          and np.unique(predictions[-STABILITY:]).size == 1)
                if stable and res[pred] > THRESHOLD:
                    word = str(actions[pred])
                    if not sentence or word != sentence[-1]:
                    # if not sentence:
                        sentence.append(word)
                    sentence = sentence[-5:]

            # now = time.time()
            # fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            # t_prev = now
            
            if res is not None:
                image = visualize_probabilities(res, actions, image, COLORS)
                
            cv2.rectangle(image, (0, 0), (image.shape[1], 40),
                          (245, 117, 16), -1)
            cv2.putText(image, " ".join(sentence), (3, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2,
                        cv2.LINE_AA)
            hud = f"{state} | {fps:4.1f} fps"
            if last_word:
                hud += f" | {last_word} {last_conf:.2f}"
            cv2.putText(image, hud, (3, image.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                        cv2.LINE_AA)
            cv2.imshow("LIBRAS - tempo real", image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
