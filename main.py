import cv2
import mediapipe as mp
import numpy as np
import math
from collections import deque

# =====================
# 設定値（ここだけ調整可）
# =====================
ANGLE_THRESHOLD = 160        # 伸び切った判定角度
SPEED_THRESHOLD = 12         # ジャブ検出用スピード
SMOOTH_ALPHA = 0.7           # 平滑化係数（大きいほど安定）
DISPLAY_FRAMES = 8           # 数値を表示し続けるフレーム数

# =====================
# 角度計算
# =====================


def calc_angle(a, b, c):
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba)
                                  * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))


# =====================
# MediaPipe
# =====================
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

# =====================
# 状態保持用
# =====================
prev_wrist = None
smooth_wrist = None
display_counter = 0
last_score = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if result.pose_landmarks:
        lm = result.pose_landmarks.landmark

        shoulder = np.array([
            lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x * w,
            lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y * h
        ])
        elbow = np.array([
            lm[mp_pose.PoseLandmark.LEFT_ELBOW].x * w,
            lm[mp_pose.PoseLandmark.LEFT_ELBOW].y * h
        ])
        wrist = np.array([
            lm[mp_pose.PoseLandmark.LEFT_WRIST].x * w,
            lm[mp_pose.PoseLandmark.LEFT_WRIST].y * h
        ])

        # ===== 平滑化 =====
        if smooth_wrist is None:
            smooth_wrist = wrist
        else:
            smooth_wrist = SMOOTH_ALPHA * \
                smooth_wrist + (1 - SMOOTH_ALPHA) * wrist

        # ===== スピード計算 =====
        speed = 0
        if prev_wrist is not None:
            speed = np.linalg.norm(smooth_wrist - prev_wrist)

        prev_wrist = smooth_wrist.copy()

        # ===== 角度 =====
        angle = calc_angle(shoulder, elbow, smooth_wrist)

        # ===== ジャブ瞬間検出 =====
        if angle > ANGLE_THRESHOLD and speed > SPEED_THRESHOLD:
            straight_score = max(0, 100 - abs(180 - angle) * 2)
            last_score = int(straight_score)
            display_counter = DISPLAY_FRAMES

        # ===== 描画 =====
        cv2.line(frame, shoulder.astype(int),
                 elbow.astype(int), (0, 255, 0), 2)
        cv2.line(frame, elbow.astype(int),
                 smooth_wrist.astype(int), (0, 255, 0), 2)

    # ===== スコア表示（ピーク時のみ） =====
    if display_counter > 0:
        display_counter -= 1

        text = str(last_score)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 3.2
        thickness = 6

        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        x = w // 2 - tw // 2
        y = h // 2 + th // 2

        cv2.rectangle(
            frame,
            (x - 25, y - th - 25),
            (x + tw + 25, y + 25),
            (0, 0, 0),
            -1
        )

        color = (0, 255, 255) if last_score >= 70 else (0, 0, 255)

        cv2.putText(
            frame,
            text,
            (x, y),
            font,
            scale,
            color,
            thickness
        )

    cv2.imshow("Jab Analysis", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
