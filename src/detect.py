import argparse
import csv
import math
import os
import subprocess
import sys
import time
import cv2
import numpy as np
import pygame
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.io import wavfile
from torchvision import models, transforms
from ultralytics import YOLO

# ==========================================
# 1. PARSE ARGUMENTS
# ==========================================
parser = argparse.ArgumentParser(description="Multimodal Dog Behavior, Audio & Visual Tracker")
parser.add_argument(
    "--source",
    type=str,
    default="0",
    help="'0' for webcam, or path to video file (e.g., 'data/videos/Dog_Bark.mp4')",
)
parser.add_argument(
    "--output-csv",
    type=str,
    default="dog_features.csv",
    help="CSV file path to save extracted features",
)
parser.add_argument(
    "--output-video",
    type=str,
    default="dog_analysis.mp4",
    help="Output video file path",
)
parser.add_argument(
    "--audio-threshold",
    type=float,
    default=1500.0,
    help="Audio RMS volume threshold to classify barking/vocalization",
)
parser.add_argument(
    "--cnn-model",
    type=str,
    default="models/visual_cnn.pth",
    help="Path to trained visual CNN weights",
)
parser.add_argument(
    "--visual-threshold",
    type=float,
    default=0.60,
    help="Probability threshold (0-1) to flag visual rabies symptoms",
)
args = parser.parse_args()

is_webcam = args.source.isdigit()
source = int(args.source) if is_webcam else args.source

# ==========================================
# 2. LOAD VISUAL CNN (MobileNetV2)
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
visual_cnn = None

cnn_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

if os.path.exists(args.cnn_model):
    visual_cnn = models.mobilenet_v2(weights=None)
    visual_cnn.classifier[1] = nn.Linear(visual_cnn.classifier[1].in_features, 2)
    visual_cnn.load_state_dict(torch.load(args.cnn_model, map_location=device))
    visual_cnn = visual_cnn.to(device)
    visual_cnn.eval()
    print(f"[+] Visual CNN loaded from {args.cnn_model} (running on {device})")
else:
    print(f"[!] Warning: {args.cnn_model} not found. Running behavioral + audio mode only.")

# ==========================================
# 3. EXTRACT & LOAD AUDIO FROM VIDEO
# ==========================================
audio_data = None
audio_sample_rate = 0
temp_audio_file = "extracted_audio.wav"

pygame.mixer.init()

if not is_webcam:
    print(f"[+] Extracting audio track from {args.source}...")
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        args.source,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "22050",
        "-ac",
        "1",
        temp_audio_file,
    ]
    subprocess.run(
        ffmpeg_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

    if os.path.exists(temp_audio_file) and os.path.getsize(temp_audio_file) > 0:
        try:
            audio_sample_rate, audio_data = wavfile.read(temp_audio_file)
            print(f"[+] Audio track extracted successfully ({audio_sample_rate} Hz).")
            pygame.mixer.music.load(temp_audio_file)
            pygame.mixer.music.play()
        except Exception as e:
            print(f"[-] Could not read extracted audio: {e}")
            audio_data = None
    else:
        print("[-] No audio stream detected in the video file.")

# ==========================================
# 4. INITIALIZE CAPTURE & YOLO
# ==========================================
model = YOLO("yolo11s.pt")
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print(f"[-] ERROR: Could not open source: {args.source}")
    sys.exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
if fps <= 0 or math.isnan(fps):
    fps = 30.0

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_writer = cv2.VideoWriter(
    args.output_video, fourcc, fps, (frame_width, frame_height)
)

# CSV feature logger (overwrites previous run automatically)
csv_output = open(args.output_csv, "w", newline="")
csv_writer = csv.writer(csv_output)
csv_writer.writerow([
    "timestamp_or_sec",
    "dog_id",
    "center_x",
    "center_y",
    "movement_pixels",
    "speed_pixels_per_second",
    "activity_level",
    "audio_rms_volume",
    "bark_detected",
    "movement_anomaly",
    "visual_rabies_prob",
    "visual_anomaly",
    "confidence",
])

previous_positions = {}
movement_history = {}
frame_count = 0

print("[+] Multimodal Processing Started. Press 'q' to quit.")

# ==========================================
# 5. PROCESSING LOOP
# ==========================================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    if is_webcam:
        current_time = time.time()
        time_log_value = time.strftime("%Y-%m-%d %H:%M:%S")
        audio_volume = 0.0
        bark_detected = 0
    else:
        frame_count += 1
        current_time = frame_count / fps
        time_log_value = f"{current_time:.2f}s"

        audio_volume = 0.0
        bark_detected = 0
        if audio_data is not None and audio_sample_rate > 0:
            sample_start = int(current_time * audio_sample_rate)
            sample_len = int(audio_sample_rate / fps)
            sample_end = min(sample_start + sample_len, len(audio_data))

            if sample_start < len(audio_data):
                chunk = audio_data[sample_start:sample_end]
                if len(chunk) > 0:
                    audio_volume = float(np.sqrt(np.mean(chunk.astype(float) ** 2)))
                    if audio_volume > args.audio_threshold:
                        bark_detected = 1

    # YOLO Tracking
    results = model.track(
        frame,
        persist=True,
        classes=[16],
        tracker="bytetrack.yaml",
        verbose=False,
    )

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            confidence = float(box.conf[0])
            if confidence < 0.40:
                continue

            dog_id = int(box.id[0]) if box.id is not None else -1

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            center_x, center_y = int((x1 + x2) / 2), int((y1 + y2) / 2)

            # --------------------------------------
            # VISUAL SYMPTOM CLASSIFICATION (CNN)
            # --------------------------------------
            visual_rabies_prob = 0.0
            visual_anomaly = 0
            crop = frame[y1:y2, x1:x2]

            if visual_cnn is not None and crop.size > 0:
                rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb_crop)
                input_tensor = cnn_transform(pil_img).unsqueeze(0).to(device)

                with torch.no_grad():
                    logits = visual_cnn(input_tensor)
                    probs = F.softmax(logits, dim=1)[0]
                    # Class 0 = healthy, Class 1 = rabid
                    visual_rabies_prob = float(probs[1].item())
                    if visual_rabies_prob >= args.visual_threshold:
                        visual_anomaly = 1

            # --------------------------------------
            # MOVEMENT & SPEED CALCULATION
            # --------------------------------------
            movement, speed = 0.0, 0.0
            if dog_id != -1 and dog_id in previous_positions:
                old_x, old_y, old_time = previous_positions[dog_id]
                dx, dy = center_x - old_x, center_y - old_y
                movement = math.sqrt(dx**2 + dy**2)

                if movement < 5.0:
                    movement = 0.0

                time_diff = current_time - old_time
                if time_diff > 0:
                    speed = movement / time_diff

            if dog_id != -1:
                previous_positions[dog_id] = (center_x, center_y, current_time)
                movement_history[dog_id] = movement_history.get(dog_id, 0.0) + movement

            # Movement classification
            if speed < 20.0:
                activity_level = "LOW"
                movement_anomaly = 0
            elif speed < 80.0:
                activity_level = "NORMAL"
                movement_anomaly = 0
            else:
                activity_level = "HIGH"
                movement_anomaly = 1

            # Overall anomaly: visual symptoms OR erratic movement OR loud barking
            is_overall_anomaly = (
                visual_anomaly == 1 or movement_anomaly == 1 or bark_detected == 1
            )

            # Visual annotations
            box_color = (0, 0, 255) if is_overall_anomaly else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            status_tag = "RABID ALERT" if visual_anomaly else ("ALERT" if is_overall_anomaly else "NORMAL")
            label_status = f"Dog ID: {dog_id} | {status_tag} (Vis: {visual_rabies_prob*100:.0f}%)"
            label_metrics = f"Spd: {speed:.1f}px/s | Vol: {audio_volume:.0f}"

            cv2.putText(
                frame,
                label_status,
                (x1, max(y1 - 30, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                box_color,
                2,
            )
            cv2.putText(
                frame,
                label_metrics,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                box_color,
                2,
            )

            # Banner display for active anomalies
            if is_overall_anomaly:
                reasons = []
                if visual_anomaly:
                    reasons.append("VISUAL RABIES SYMPTOMS")
                if bark_detected:
                    reasons.append("VOCALIZATION / BARK")
                if movement_anomaly:
                    reasons.append("ERRATIC MOVEMENT")

                cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 255), -1)
                cv2.putText(
                    frame,
                    f"WARNING: {' + '.join(reasons)}",
                    (20, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

            # Log to CSV
            csv_writer.writerow([
                time_log_value,
                dog_id,
                center_x,
                center_y,
                round(movement, 2),
                round(speed, 2),
                activity_level,
                round(audio_volume, 1),
                bark_detected,
                movement_anomaly,
                round(visual_rabies_prob, 3),
                visual_anomaly,
                round(confidence, 2),
            ])
            csv_output.flush()

    video_writer.write(frame)

    display_frame = cv2.resize(frame, (960, 540))
    cv2.imshow("Multimodal Dog Rabies Surveillance", display_frame)

    wait_time = 1 if is_webcam else max(1, int(1000 / fps))
    if cv2.waitKey(wait_time) & 0xFF == ord("q"):
        break

# ==========================================
# 6. CLEANUP & H.264 CONVERSION
# ==========================================
cap.release()
video_writer.release()
csv_output.close()
cv2.destroyAllWindows()
pygame.mixer.quit()

if os.path.exists(temp_audio_file):
    os.remove(temp_audio_file)

# Convert OpenCV mp4v to browser-compatible H.264 for Streamlit
print("[+] Converting output video to browser-compatible H.264...")
temp_h264 = "temp_h264.mp4"
subprocess.run(
    [
        "ffmpeg",
        "-y",
        "-i",
        args.output_video,
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        temp_h264,
    ],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
if os.path.exists(temp_h264):
    os.replace(temp_h264, args.output_video)

print(f"[+] Processing complete. Features saved to {args.output_csv} and video to {args.output_video}")