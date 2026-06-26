import cv2
import numpy as np
import mediapipe as mp
import torch
import torch.nn.functional as F
from torchvision import transforms
from collections import deque
from pathlib import Path
from train_rgbd_lstm import RGBD_LSTM_Fusion

# ---------------- CONFIG ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "checkpoints" / "best_rgbd_lstm_segmented_newdata.pth"
SEQ_LENGTH = 70     # must match training
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GESTURE_LABELS = ["come", "push", "thumbs_up"]  # <-- update based on your training output
USE_REALSENSE = False   # set True if using RealSense D435i live depth
# ----------------------------------------

# ---------------- TRANSFORM (same as training) ----------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])
# ---------------------------------------------------------------

# ---------------- MEDIAPIPE SETUP ----------------
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
# ---------------------------------------------------------------

# ---------------- SEGMENTATION ----------------
def segment_hand_mediapipe_fullhand(rgb_frame):
    img_rgb = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2RGB)
    results = hands_detector.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

    h, w, _ = rgb_frame.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    for hand_landmarks in results.multi_hand_landmarks:
        points = np.array([[int(lm.x * w), int(lm.y * h)] for lm in hand_landmarks.landmark])
        hull = cv2.convexHull(points)
        cv2.fillPoly(mask, [hull], 255)

    mask = cv2.dilate(mask, np.ones((15, 15), np.uint8), iterations=1)
    return cv2.bitwise_and(rgb_frame, rgb_frame, mask=mask)
# ---------------------------------------------------------------

# ---------------- MODEL LOADING ----------------
model = RGBD_LSTM_Fusion(feature_dim=512, hidden_dim=256, num_classes=len(GESTURE_LABELS)).to(DEVICE)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print(f"Loaded trained model from {MODEL_PATH}")
# ---------------------------------------------------------------

# ---------------- FRAME BUFFERS ----------------
rgb_buffer = deque(maxlen=SEQ_LENGTH)
depth_buffer = deque(maxlen=SEQ_LENGTH)
# ---------------------------------------------------------------

# ---------------- CAPTURE ----------------
if USE_REALSENSE:
    import pyrealsense2 as rs
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    pipeline.start(config)
else:
    cap = cv2.VideoCapture(0)
# ---------------------------------------------------------------

print("Starting live gesture recognition (press 'q' to quit)")

with torch.no_grad():
    while True:
        # ----------- READ FRAME -----------
        if USE_REALSENSE:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            depth_frame = frames.get_depth_frame()
            if not color_frame or not depth_frame:
                continue
            frame = np.asanyarray(color_frame.get_data())
            depth_raw = np.asanyarray(depth_frame.get_data())
            depth_8bit = cv2.convertScaleAbs(depth_raw, alpha=0.03)
        else:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            depth_8bit = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

        # ----------- SEGMENT HAND -----------
        segmented_rgb = segment_hand_mediapipe_fullhand(frame)
        if segmented_rgb is None:
            cv2.putText(frame, "No hand detected", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Live Gesture Recognition", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        segmented_depth = cv2.bitwise_and(depth_8bit, depth_8bit,
                                          mask=cv2.cvtColor(cv2.cvtColor(segmented_rgb, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)[:, :, 0])

        # ----------- APPLY TRANSFORMS -----------
        rgb_tensor = transform(cv2.cvtColor(segmented_rgb, cv2.COLOR_BGR2RGB))
        depth_tensor = transform(cv2.cvtColor(segmented_depth, cv2.COLOR_GRAY2RGB))

        rgb_buffer.append(rgb_tensor)
        depth_buffer.append(depth_tensor)

        # ----------- INFERENCE -----------
        if len(rgb_buffer) == SEQ_LENGTH:
            rgb_seq = torch.stack(list(rgb_buffer)).unsqueeze(0).to(DEVICE)
            depth_seq = torch.stack(list(depth_buffer)).unsqueeze(0).to(DEVICE)

            outputs = model(rgb_seq, depth_seq)
            probs = F.softmax(outputs, dim=1)
            pred_idx = probs.argmax(1).item()
            pred_label = GESTURE_LABELS[pred_idx]
            conf = probs[0][pred_idx].item()

            cv2.putText(frame, f"{pred_label} ({conf*100:.1f}%)", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.imshow("Live Gesture Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# ---------------- CLEANUP ----------------
if USE_REALSENSE:
    pipeline.stop()
else:
    cap.release()
cv2.destroyAllWindows()
print("Inference stopped.")
