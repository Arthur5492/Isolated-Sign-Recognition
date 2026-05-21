"""Transformacao do vetor bruto (1662) em features boas para sinais.

Os .npy salvos por collect_data.py guardam o vetor cru do Holistic
(1662 numeros). Aqui ele e convertido em algo que o modelo consegue
aprender de verdade. A MESMA funcao e usada no treino e na inferencia.

Por que isto resolve os problemas:
  1. Descarta a FACE (1404 de 1662 dims) -> as maos param de ser ruido.
  2. Maos relativas ao pulso + escala -> invariante a onde/quao longe
     voce esta da camera (antes ele aprendia a posicao, nao o gesto).
  3. Pose so do tronco/bracos, relativa ao centro dos ombros + escala.
  4. Features geometricas por mao (dist polegar->dedos, angulos de
     flexao) -> amplificam diferencas finas de FORMA que se diluem
     nas coords cruas (ex.: F x T, que mudam so o indicador em
     relacao ao polegar). Invariantes tambem a rotacao da mao.

Layout do vetor bruto de 1662:
  pose 0:132    (33 x [x,y,z,visibility])
  face 132:1536 (468 x [x,y,z])           -> DESCARTADA
  mao esquerda  1536:1599 (21 x [x,y,z])
  mao direita   1599:1662 (21 x [x,y,z])
"""

import numpy as np

# Pontos da pose usados: ombros, cotovelos, pulsos, dedos grossos e quadril
# (indices 11..24 do BlazePose). Removidos rosto e pernas (ruido/zerados).
POSE_LANDMARK_INDICES = list(range(11, 25))  # 14 pontos

# --- Indices dos 21 landmarks de uma mao (topologia MediaPipe Hands) ---
# Cada dedo tem 3 pontos que usamos: BASE (junta na palma, "junta do
# soco"), MIDDLE_JOINT (junta do meio do dedo) e TIP (ponta).
WRIST = 0
THUMB_BASE, THUMB_MIDDLE_JOINT, THUMB_TIP = 2, 3, 4
INDEX_FINGER_BASE, INDEX_FINGER_MIDDLE_JOINT, INDEX_FINGER_TIP = 5, 6, 8
MIDDLE_FINGER_BASE, MIDDLE_FINGER_MIDDLE_JOINT, MIDDLE_FINGER_TIP = 9, 10, 12
RING_FINGER_BASE, RING_FINGER_MIDDLE_JOINT, RING_FINGER_TIP = 13, 14, 16
PINKY_FINGER_BASE, PINKY_FINGER_MIDDLE_JOINT, PINKY_FINGER_TIP = 17, 18, 20

# Dedos (sem polegar) como (base, junta do meio, ponta) para os angulos
# de flexao.
_FINGER_JOINT_TRIPLETS = (
    (INDEX_FINGER_BASE, INDEX_FINGER_MIDDLE_JOINT, INDEX_FINGER_TIP),
    (MIDDLE_FINGER_BASE, MIDDLE_FINGER_MIDDLE_JOINT, MIDDLE_FINGER_TIP),
    (RING_FINGER_BASE, RING_FINGER_MIDDLE_JOINT, RING_FINGER_TIP),
    (PINKY_FINGER_BASE, PINKY_FINGER_MIDDLE_JOINT, PINKY_FINGER_TIP),
)
_FINGERTIPS = (INDEX_FINGER_TIP, MIDDLE_FINGER_TIP,
               RING_FINGER_TIP, PINKY_FINGER_TIP)
_FINGER_BASES = (INDEX_FINGER_BASE, MIDDLE_FINGER_BASE,
                 RING_FINGER_BASE, PINKY_FINGER_BASE)

# 4 dist polegar->ponta + 4 dist polegar->base + 4 angulos de dedo
# + 1 angulo do polegar + 1 abertura = 14 features por mao.
HAND_GEOMETRY_FEATURE_COUNT = 14

FEATURE_SIZE = (len(POSE_LANDMARK_INDICES) * 3 + 21 * 3 + 21 * 3
                + 2 * HAND_GEOMETRY_FEATURE_COUNT)  # 42+63+63+28 = 196

_EPSILON = 1e-6


def _center_and_scale(points, origin, scale):
    """Centraliza em `origin` e divide por `scale` (com guarda p/ zero)."""
    if scale < _EPSILON:
        scale = 1.0
    return (points - origin) / scale


def _flexion_cosine(base_point, middle_point, tip_point):
    """cos do desvio da cadeia base->meio->ponta.

    ~1 esticado (reto), ~-1 dobrado: dedo reto = segmentos alinhados
    = cos ~ +1; dedo fechado = cos -> -1.
    """
    first_segment = middle_point - base_point
    second_segment = tip_point - middle_point
    lengths_product = (np.linalg.norm(first_segment)
                       * np.linalg.norm(second_segment))
    if lengths_product < _EPSILON:
        return 0.0
    return float(np.clip(
        np.dot(first_segment, second_segment) / lengths_product,
        -1.0, 1.0))


def hand_shape_features(hand_landmarks):
    """Uma mao (21,3) -> vetor (HAND_GEOMETRY_FEATURE_COUNT,) de geometria.

    Foco: separar sinais ESTATICOS parecidos (ex.: F x T) que mudam
    so a forma da mao -- detalhe que se dilui nas 63 coords cruas.
    Tudo dividido pela escala da mao (pulso->base do dedo medio, o
    mesmo fator de select_features) e baseado em distancias/angulos
    -> invariante a posicao, tamanho e rotacao da mao.

    Mao nao detectada (bloco todo zero) -> zeros, seguindo a mesma
    convencao do resto do modulo.
    """
    hand_landmarks = np.asarray(hand_landmarks, dtype=np.float32)
    if not hand_landmarks.any():
        return np.zeros(HAND_GEOMETRY_FEATURE_COUNT, dtype=np.float32)

    hand_scale = np.linalg.norm(
        hand_landmarks[MIDDLE_FINGER_BASE] - hand_landmarks[WRIST])
    if hand_scale < _EPSILON:
        hand_scale = 1.0

    thumb_tip = hand_landmarks[THUMB_TIP]
    # Polegar -> ponta de cada dedo. No F o polegar faz pinca com a
    # ponta do indicador (distancia pequena); no T ele encosta na lateral.
    thumb_to_fingertip_distances = [
        np.linalg.norm(thumb_tip - hand_landmarks[fingertip]) / hand_scale
        for fingertip in _FINGERTIPS]
    # Polegar -> base de cada dedo (polegar enfiado/cruzado entre eles).
    thumb_to_finger_base_distances = [
        np.linalg.norm(thumb_tip - hand_landmarks[finger_base]) / hand_scale
        for finger_base in _FINGER_BASES]
    # Flexao de cada dedo (esticado ~1 vs dobrado ~-1).
    finger_flexions = [
        _flexion_cosine(hand_landmarks[base],
                        hand_landmarks[middle],
                        hand_landmarks[tip])
        for base, middle, tip in _FINGER_JOINT_TRIPLETS]
    # Flexao do polegar (base -> junta do meio -> ponta).
    thumb_flexion = _flexion_cosine(hand_landmarks[THUMB_BASE],
                                    hand_landmarks[THUMB_MIDDLE_JOINT],
                                    hand_landmarks[THUMB_TIP])
    # Abertura geral da mao: indicador <-> mindinho.
    hand_spread = np.linalg.norm(
        hand_landmarks[INDEX_FINGER_TIP]
        - hand_landmarks[PINKY_FINGER_TIP]) / hand_scale

    return np.array(thumb_to_fingertip_distances
                    + thumb_to_finger_base_distances
                    + finger_flexions
                    + [thumb_flexion, hand_spread], dtype=np.float32)


def select_features(raw_keypoints):
    """raw_keypoints: vetor bruto (1662) -> vetor de FEATURE_SIZE (196)."""
    raw_keypoints = np.asarray(raw_keypoints, dtype=np.float32)

    # x,y,z (sem visibility)
    pose_landmarks = raw_keypoints[0:132].reshape(33, 4)[:, :3]
    left_hand = raw_keypoints[1536:1599].reshape(21, 3)
    right_hand = raw_keypoints[1599:1662].reshape(21, 3)

    # --- Pose: relativa ao centro dos ombros, escala = largura dos ombros
    left_shoulder, right_shoulder = pose_landmarks[11], pose_landmarks[12]
    shoulder_center = (left_shoulder + right_shoulder) / 2.0
    shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)
    selected_pose = pose_landmarks[POSE_LANDMARK_INDICES]
    pose_normalized = _center_and_scale(
        selected_pose, shoulder_center, shoulder_width)

    # --- Maos: relativas ao pulso (0), escala = pulso->base do dedo medio.
    # Se a mao nao foi detectada o bloco vem todo zero -> mantem zero.
    if left_hand.any():
        left_hand_normalized = _center_and_scale(
            left_hand, left_hand[0],
            np.linalg.norm(left_hand[9] - left_hand[0]))
    else:
        left_hand_normalized = left_hand
    if right_hand.any():
        right_hand_normalized = _center_and_scale(
            right_hand, right_hand[0],
            np.linalg.norm(right_hand[9] - right_hand[0]))
    else:
        right_hand_normalized = right_hand

    # Geometria da forma da mao, a partir das maos CRUAS (a funcao faz
    # a propria escala). E o que separa F de T.
    left_hand_shape = hand_shape_features(left_hand)
    right_hand_shape = hand_shape_features(right_hand)

    return np.concatenate([pose_normalized.flatten(),
                           left_hand_normalized.flatten(),
                           right_hand_normalized.flatten(),
                           left_hand_shape,
                           right_hand_shape]).astype(np.float32)
