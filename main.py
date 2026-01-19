import cv2
import mediapipe as mp
import numpy as np

# ===== MediaPipe設定 =====
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

trajectory = []
recording = False
score = None


def point_line_distance(p, a, b):
    """点pから直線abへの距離"""
    p = np.array(p)
    a = np.array(a)
    b = np.array(b)
    if np.linalg.norm(a - b) == 0:
        return 0
    return np.linalg.norm(np.cross(b - a, a - p)) / np.linalg.norm(b - a)


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(img_rgb)

    key = cv2.waitKey(1) & 0xFF

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark

        wrist = (
            int(lm[mp_pose.PoseLandmark.RIGHT_WRIST].x * w),
            int(lm[mp_pose.PoseLandmark.RIGHT_WRIST].y * h)
        )

        # 計測開始
        if key == ord("s"):
            trajectory = [wrist]
            recording = True
            score = None

        # 計測中
        if recording:
            trajectory.append(wrist)
            for p in trajectory:
                cv2.circle(frame, p, 2, (0, 255, 0), -1)

        # 計測終了
        if key == ord("e") and len(trajectory) > 5:
            recording = False
            start = trajectory[0]
            end = trajectory[-1]

            distances = [
                point_line_distance(p, start, end)
                for p in trajectory
            ]

            avg_dist = np.mean(distances)
            score = max(0, 100 - avg_dist * 0.5)

        mp_drawing.draw_landmarks(
            frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS
        )

    # 表示
    cv2.putText(
        frame,
        "s: start  e: end  ESC: quit",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    if score is not None:
        cv2.putText(
            frame,
            f"Straightness Score: {score:.1f}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 0, 255),
            3,
        )

    cv2.imshow("Jab Form Evaluation", frame)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
