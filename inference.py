import json
import os

import cv2
import torch

from config import Config
from model import GestureClassifier

cfg = Config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (cfg.IMG_SIZE, cfg.IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    tensor_img = torch.from_numpy(resized).float().div(255.0)
    tensor_img = (tensor_img - 0.5) / 0.5
    return tensor_img.unsqueeze(0).unsqueeze(0).to(device)


def load_class_names():
    if os.path.exists(cfg.CLASSES_FILE):
        with open(cfg.CLASSES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    if os.path.isdir(cfg.DATASET_DIR):
        return sorted(
            d for d in os.listdir(cfg.DATASET_DIR)
            if os.path.isdir(os.path.join(cfg.DATASET_DIR, d))
        )

    return [f"class_{i}" for i in range(cfg.NUM_CLASSES)]


def run_inference():
    if not os.path.exists(cfg.MODEL_WEIGHTS):
        return "[ERROR] Model weights not found. Train the network first (menu option 1)."

    classes = load_class_names()

    model = GestureClassifier(num_classes=len(classes)).to(device)
    try:
        model.load_state_dict(torch.load(cfg.MODEL_WEIGHTS, map_location=device))
    except Exception as e:
        return (
            "[ERROR] Failed to load the weights. They may belong to a different architecture "
            f"or to a different number of classes; retrain the network. Details: {e}"
        )

    model.eval()

    print("\n--- VIDEO SOURCE SELECTION ---")
    source_input = input("Enter a webcam index (e.g., 0) or a path to a video file: ").strip()
    video_source = int(source_input) if source_input.isdigit() else source_input

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        return f"[ERROR] Unable to open the video source: {source_input}"

    print("[INFO] Inference started. Press ESC in the video window to exit.")

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] The video stream has ended or is unavailable.")
                break

            h, w, _ = frame.shape

            outputs = model(preprocess(frame))
            probabilities = torch.softmax(outputs, dim=1)[0].cpu().numpy()
            sorted_indices = probabilities.argsort()[::-1]

            panel_width = 320
            overlay = frame.copy()
            cv2.rectangle(overlay, (w - panel_width, 0), (w, h), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            cv2.putText(frame, "Class probabilities", (w - panel_width + 15, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            y_offset = 75
            for idx in sorted_indices:
                class_name = classes[idx]
                conf = probabilities[idx] * 100

                cv2.putText(frame, f"{class_name}: {conf:.1f}%", (w - panel_width + 15, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                bar_x = w - panel_width + 15
                bar_y = y_offset + 6
                bar_max_width = panel_width - 30
                filled_width = int(bar_max_width * (conf / 100.0))

                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_max_width, bar_y + 8), (50, 50, 50), -1)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_width, bar_y + 8), (0, 255, 0), -1)

                y_offset += 32

            top_idx = sorted_indices[0]
            top_name = classes[top_idx]
            top_conf = probabilities[top_idx] * 100

            cv2.rectangle(frame, (20, 20), (320, 90), (0, 0, 0), -1)
            cv2.rectangle(frame, (20, 20), (320, 90), (0, 255, 255), 2)
            cv2.putText(frame, f"Prediction: {top_name}", (35, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Confidence: {top_conf:.1f}%", (35, 78),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            cv2.imshow("Gesture Recognition - Live Inference", frame)

            if cv2.waitKey(1) == 27:
                break

    cap.release()
    cv2.destroyAllWindows()
    return "[INFO] Inference finished."
