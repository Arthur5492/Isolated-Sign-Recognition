"""Etapa 1 - Coleta de dados.

Para cada sinal em config.signals_to_record (so o que voce quer gravar
agora), grava `videos_per_class` videos de `frames_to_record` frames,
salvando:
  - o video bruto em  dataset/videos/<sinal>/<seq>.mp4
  - as poses de TODOS os frames do clipe (vetor bruto 1662 por frame,
    empilhado em video_poses_array) num unico arquivo
    dataset/poses/<sinal>/<seq>.npy  (shape: frames x 1662)

Sinal estatico: NAO precisa mover nada, so segure a forma da mao
parada durante os frames. Varie um pouco posicao/distancia/angulo
ENTRE as sequencias (nao dentro do clipe) pra generalizar.

Controles:
  - ESPACO : comeca a gravar a proxima sequencia
  - q      : sair a qualquer momento
"""

import os

import cv2
import numpy as np

import config
from keypoints import (
    create_holistic,
    draw_styled_landmarks,
    extract_keypoints,
    mediapipe_detection,
    open_camera,
)

VIDEOS_DIR = config.DATASET_PATH / "videos"
POSES_DIR = config.DATASET_PATH / "poses"
FOURCC = cv2.VideoWriter_fourcc(*"mp4v")

def ensure_dirs():
    for signal in config.signals_to_record:
        os.makedirs(VIDEOS_DIR / signal, exist_ok=True)
        os.makedirs(POSES_DIR / signal, exist_ok=True)


def wait_for_start(cap, holistic, action, sequence):
    """Mostra preview e espera ESPACO (gravar) ou q (sair). Retorna False p/ sair."""
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        image, results = mediapipe_detection(frame, holistic)
        draw_styled_landmarks(image, results)
        cv2.putText(image, f"Sinal: {action}  |  Sequencia {sequence}",
                    (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(image, "ESPACO = gravar   |   q = sair",
                    (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                    cv2.LINE_AA)
        cv2.imshow("Coleta - LIBRAS", image)
        key = cv2.waitKey(10) & 0xFF
        if key == ord("q"):
            return False
        if key == ord(" "):
            return True


def main():
    ensure_dirs()
    cap = open_camera(0)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0  # algumas webcams retornam 0
    
    with create_holistic() as holistic:
        for signal in config.signals_to_record:
            for sequence in range(config.start_record_index,
                                  config.start_record_index + config.videos_per_class):
    
                if not wait_for_start(cap, holistic, signal, sequence):
                    cap.release()
                    cv2.destroyAllWindows()
                    return
                
                video_path = str(VIDEOS_DIR / signal / f"{sequence}.mp4")
                poses_path = str(POSES_DIR / signal / f"{sequence}.npy")

                video_poses_array = []
                video_writer = None
                for frame_index in range(config.frames_to_record):
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    
                    if video_writer is None:
                        h, w = frame.shape[:2]
                        video_writer = cv2.VideoWriter(video_path, FOURCC, fps, (w, h))

                    image, results = mediapipe_detection(frame, holistic)
                    draw_styled_landmarks(image, results)

                    if frame_index == 0:
                        cv2.putText(image, "INICIANDO COLETA", (120, 200),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0),
                                    4, cv2.LINE_AA)
                    cv2.putText(image,
                                f"{signal} - seq {sequence} - frame {frame_index}",
                                (15, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0, 0, 255), 2, cv2.LINE_AA)
                    cv2.imshow("Coleta - LIBRAS", image)
                    if frame_index == 0:
                        cv2.waitKey(500)  # pausa para o usuario se posicionar

                    video_writer.write(frame)
                    keypoints = extract_keypoints(results)
                    video_poses_array.append(keypoints)

                    if cv2.waitKey(10) & 0xFF == ord("q"):
                        if video_writer is not None:
                            video_writer.release()
                        cap.release()
                        cv2.destroyAllWindows()
                        return

                if video_writer is not None:
                    video_writer.release()
                np.save(poses_path, np.array(video_poses_array))

    cap.release()
    cv2.destroyAllWindows()
    print("Coleta concluida. Dados em:", config.DATASET_PATH)


if __name__ == "__main__":
    main()
