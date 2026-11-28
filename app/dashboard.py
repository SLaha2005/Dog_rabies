import json
import math
import os
import subprocess
import tempfile
import threading
import time
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.io import wavfile
from torchvision import datasets, models, transforms
from ultralytics import YOLO

# ==========================================
# 1. PATHS & PAGE CONFIG
# ==========================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CNN_PATH = os.path.join(BASE_DIR, "models", "visual_cnn.pth")
META_PATH = os.path.join(BASE_DIR, "models", "cnn_meta.json")
YOLO_PATH = os.path.join(BASE_DIR, "yolo11s.pt")
CSV_PATH = os.path.join(BASE_DIR, "dog_features.csv")
VIDEO_OUT_PATH = os.path.join(BASE_DIR, "dog_analysis.mp4")

DATA_IMG_DIR = os.path.join(BASE_DIR, "data", "images")
if not os.path.exists(DATA_IMG_DIR):
    DATA_IMG_DIR = os.path.join(BASE_DIR, "dog_images")

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# COCO non-dog animal class IDs in YOLOv11 for clear diagnostic rejection
NON_DOG_ANIMALS = {
    14: "Bird",
    15: "Cat",
    17: "Horse",
    18: "Sheep",
    19: "Cow",
    20: "Elephant",
    21: "Bear",
    22: "Zebra",
    23: "Giraffe",
}

st.set_page_config(page_title="Multimodal Rabies Surveillance", layout="wide")
st.title("Multimodal Dog Rabies Surveillance & Diagnostic System")

cnn_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ==========================================
# 2. CACHED MODELS & SESSION STATE
# ==========================================
@st.cache_resource
def load_cnn(weights_path, meta_file_path):
    if not os.path.exists(weights_path):
        return None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(weights_path, map_location=device)
    num_classes = state_dict["classifier.1.weight"].shape[0]

    if os.path.exists(meta_file_path):
        with open(meta_file_path, "r") as f:
            meta = json.load(f)
        classes = meta.get("classes", ["healthy", "rabid"] if num_classes == 2 else ["healthy", "not_dog", "rabid"])
    else:
        classes = ["healthy", "rabid"] if num_classes == 2 else ["healthy", "not_dog", "rabid"]

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, device, classes

@st.cache_resource
def load_yolo(model_path):
    return YOLO(model_path)

if "assessment" not in st.session_state:
    st.session_state["assessment"] = {
        "image": None,
        "audio": None,
        "video": None,
        "webcam": None,
    }

if "webcam_history" not in st.session_state:
    st.session_state["webcam_history"] = []

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================
def predict_crop_probs(crop_bgr, cnn_model, device, class_names):
    """Returns dict with probabilities for 'healthy', 'rabid', and 'not_dog'."""
    rgb_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb_crop)
    tensor = cnn_transform(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(cnn_model(tensor), dim=1)[0].cpu().numpy()

    prob_map = {cls_name: float(probs[idx]) for idx, cls_name in enumerate(class_names)}
    return {
        "healthy": prob_map.get("healthy", 0.0),
        "rabid": prob_map.get("rabid", 0.0),
        "not_dog": prob_map.get("not_dog", 0.0),
    }

def analyze_audio_file(input_audio_path, rms_threshold=1500.0):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
        wav_path = tmp_wav.name

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", input_audio_path,
            "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", wav_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    if not os.path.exists(wav_path) or os.path.getsize(wav_path) == 0:
        return None

    sr, data = wavfile.read(wav_path)
    os.remove(wav_path)

    if len(data) == 0:
        return None

    data_float = data.astype(np.float32)
    window_size = max(1, int(sr * 0.25))
    rms_series = []
    zcr_series = []
    window_probs = []

    for start in range(0, len(data_float), window_size):
        chunk = data_float[start : start + window_size]
        if len(chunk) == 0:
            continue
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        zcr = float(np.mean(np.abs(np.diff(np.sign(chunk)))) / 2.0)
        rms_series.append(rms)
        zcr_series.append(zcr)

        w_vol = min(1.0, rms / (rms_threshold * 2.0))
        w_harsh = min(1.0, zcr / 0.25)
        w_prob = float(np.clip(0.70 * w_vol + 0.30 * w_harsh, 0.0, 0.99))
        window_probs.append(w_prob)

    rms_arr = np.array(rms_series)
    peak_rms = float(np.max(rms_arr))
    mean_rms = float(np.mean(rms_arr))
    bark_windows = int(np.sum(rms_arr > rms_threshold))
    bark_ratio = float(bark_windows / max(1, len(rms_arr)))
    mean_zcr = float(np.mean(zcr_series))

    vol_score = min(1.0, peak_rms / (rms_threshold * 3.0))
    burst_score = min(1.0, bark_ratio * 2.5)
    harsh_score = min(1.0, mean_zcr / 0.25)
    audio_rabies_prob = float(np.clip(0.45 * vol_score + 0.35 * burst_score + 0.20 * harsh_score, 0.0, 0.99))

    return {
        "sr": sr,
        "duration_sec": round(len(data_float) / sr, 2),
        "rms_series": rms_arr,
        "peak_rms": round(peak_rms, 1),
        "mean_rms": round(mean_rms, 1),
        "bark_windows": bark_windows,
        "bark_ratio": round(bark_ratio * 100, 1),
        "mean_zcr": round(mean_zcr, 4),
        "prob": round(audio_rabies_prob, 4),
        "sample_probs": window_probs,
        "sample_preds": [1 if p >= 0.55 else 0 for p in window_probs],
    }

def start_live_mic_reader(audio_state, stop_event):
    cmd = ["arecord", "-q", "-f", "S16_LE", "-r", "16000", "-c", "1", "-t", "raw"]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except Exception:
        audio_state["available"] = False
        return

    audio_state["available"] = True
    chunk_bytes = 3200
    try:
        while not stop_event.is_set():
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
            if len(samples) > 0:
                rms = float(np.sqrt(np.mean(samples ** 2)))
                audio_state["rms"] = rms
                audio_state["peak"] = max(audio_state["peak"], rms)
    finally:
        proc.terminate()
        proc.wait()

def render_webcam_results_panel(container, data, history, live_frame_prob=None, live_rms=None, live_speed=None):
    with container:
        r1, r2 = st.columns(2)
        r1.metric("Session Fused Rabies Prob", f"{data['prob'] * 100:.1f}%")
        r2.metric(
            "Mean Visual Symptom Prob",
            f"{data['visual_prob'] * 100:.1f}%",
            delta=f"Live: {live_frame_prob * 100:.1f}%" if live_frame_prob is not None else None,
        )

        r3, r4 = st.columns(2)
        r3.metric(
            "Bark Alerts / Movement Alerts",
            f"{data['bark_alerts']} / {data['move_alerts']}",
        )
        r4.metric(
            "Peak Mic RMS / Max Speed",
            f"{data['peak_rms']:.0f} / {data['max_speed']:.0f} px/s",
            delta=f"Mic: {live_rms:.0f} | Spd: {live_speed:.0f}" if live_rms is not None else None,
        )

        if data["prob"] >= 0.55:
            st.error(f"RESULT: Abnormal Multimodal Rabies Indicators ({data['prob'] * 100:.1f}%)")
        else:
            st.success(f"RESULT: Normal Live Visual, Acoustic & Movement Profile ({(1.0 - data['prob']) * 100:.1f}% Healthy)")

        if history:
            df_hist = pd.DataFrame(history[-80:])
            st.line_chart(df_hist, height=220)

def build_confusion_metrics(y_true, y_pred):
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    total = max(1, tn + fp + fn + tp)
    accuracy = (tp + tn) / total
    precision = f"{(tp / (tp + fp)) * 100:.1f}%" if (tp + fp) > 0 else "N/A"
    recall = f"{(tp / (tp + fn)) * 100:.1f}%" if (tp + fn) > 0 else "N/A"
    specificity = f"{(tn / (tn + fp)) * 100:.1f}%" if (tn + fp) > 0 else "N/A"

    if (2 * tp + fp + fn) > 0:
        f1 = f"{(2 * tp / (2 * tp + fp + fn)) * 100:.1f}%"
    else:
        f1 = "N/A"

    return {
        "cm": cm,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total": int(tn + fp + fn + tp),
        "accuracy": f"{accuracy * 100:.1f}%",
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }

def plot_confusion_matrix_fig(cm, title, labels=None, cmap="Blues"):
    if labels is None:
        labels = ["healthy", "rabid"]
    n = len(labels)
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    im = ax.imshow(cm, cmap=cmap)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"Pred {c}" for c in labels])
    ax.set_yticklabels([f"True {c}" for c in labels])
    ax.set_title(title)

    max_val = max(1, cm.max())
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            text_color = "white" if val > max_val / 2 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=13, fontweight="bold")

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    return fig

def compute_dataset_confusion_matrix(dataset_dir, cnn_model, device):
    if not os.path.exists(dataset_dir):
        return None
    ds = datasets.ImageFolder(
        root=dataset_dir,
        transform=cnn_transform,
        is_valid_file=lambda p: p.lower().endswith(VALID_EXTS),
    )
    if len(ds) == 0 or len(ds.classes) < 2:
        return None

    n = len(ds.classes)
    cm = np.zeros((n, n), dtype=int)
    correct = 0
    with torch.no_grad():
        for img_tensor, label in ds:
            out = cnn_model(img_tensor.unsqueeze(0).to(device))
            pred = int(torch.argmax(out, dim=1).item())
            cm[int(label), pred] += 1
            if pred == int(label):
                correct += 1

    return {
        "cm": cm,
        "classes": ds.classes,
        "total": len(ds),
        "accuracy": f"{(correct / max(1, len(ds))) * 100:.1f}%",
    }

# ==========================================
# 4. NAVIGATION TABS
# ==========================================
tab_img, tab_aud, tab_vid, tab_cam, tab_res = st.tabs([
    "1. Image Identifier",
    "2. Audio Identifier",
    "3. Video Detector (A/V)",
    "4. Live Webcam (A/V)",
    "5. Final Assessment & Confusion Matrix",
])

loaded_cnn = load_cnn(CNN_PATH, META_PATH)
yolo_model = load_yolo(YOLO_PATH)

# ==========================================
# TAB 1: IMAGE IDENTIFIER (WITH DOG GATEKEEPER)
# ==========================================
with tab_img:
    st.subheader("Static Image Dog Verification & Symptom Identifier")
    if loaded_cnn is None:
        st.error(f"CNN weights missing at `{CNN_PATH}`. Run `python src/train_cnn.py` first.")
    else:
        cnn_model, device, class_names = loaded_cnn
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            yolo_dog_conf = st.slider(
                "YOLOv11 Dog Detection Confidence Gate",
                min_value=0.20,
                max_value=0.85,
                value=0.45,
                step=0.05,
                key="yolo_dog_gate",
            )
        with g_col2:
            strict_dog_only = st.checkbox(
                "Reject Non-Dog Subjects (Disable Full-Frame Fallback)",
                value=True,
                key="strict_dog_only",
            )

        img_file = st.file_uploader("Upload an image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"], key="img_up")

        if img_file is not None:
            pil_img = Image.open(img_file).convert("RGB")
            bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            # Stage 1: YOLOv11 checks for dog (16) AND other animals
            all_classes = [16] + list(NON_DOG_ANIMALS.keys())
            results = yolo_model(bgr_img, classes=all_classes, verbose=False)

            dog_boxes = []
            other_animals_found = []
            for res in results:
                if res.boxes is None:
                    continue
                for box in res.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    if cls_id == 16 and conf >= yolo_dog_conf:
                        dog_boxes.append((conf, box.xyxy[0]))
                    elif cls_id in NON_DOG_ANIMALS and conf >= 0.40:
                        other_animals_found.append(f"{NON_DOG_ANIMALS[cls_id]} ({conf*100:.0f}%)")

            annotated = bgr_img.copy()
            bbox_found = len(dog_boxes) > 0
            crop = bgr_img
            dog_det_conf = 0.0

            if bbox_found:
                dog_boxes.sort(key=lambda item: item[0], reverse=True)
                dog_det_conf, best_xyxy = dog_boxes[0]
                x1, y1, x2, y2 = map(int, best_xyxy)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(bgr_img.shape[1], x2), min(bgr_img.shape[0], y2)
                if x2 > x1 and y2 > y1:
                    crop = bgr_img[y1:y2, x1:x2]

            # Stage 2: 3-Class CNN (healthy / not_dog / rabid)
            probs = predict_crop_probs(crop, cnn_model, device, class_names)
            not_dog_prob = probs["not_dog"]
            rabies_prob = probs["rabid"]
            healthy_prob = probs["healthy"]

            # Reject if YOLO found no dog (when strict gate is on) OR if CNN classifies as not_dog
            is_non_dog = (strict_dog_only and not bbox_found) or (
                "not_dog" in class_names and not_dog_prob >= max(healthy_prob, rabies_prob)
            )

            c1, c2 = st.columns(2)
            if is_non_dog:
                with c1:
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Uploaded Subject (Rejected)", use_container_width=True)
                with c2:
                    st.metric("Dog Detection Status", "NOT A DOG")
                    if "not_dog" in class_names:
                        st.metric("CNN Non-Dog Probability", f"{not_dog_prob * 100:.1f}%")
                    if other_animals_found:
                        st.info(f"Non-dog animal detected by YOLO: **{', '.join(other_animals_found)}**")
                    st.warning(
                        "**NON-DOG SUBJECT DETECTED — Rabies Diagnosis Skipped**\n\n"
                        "This surveillance system only evaluates domestic/stray dogs. "
                        "No false positive was added to the Final Assessment."
                    )
            else:
                is_rabid = rabies_prob >= 0.60
                if bbox_found:
                    color = (0, 0, 255) if is_rabid else (0, 255, 0)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

                with c1:
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Verified Dog Subject", use_container_width=True)
                with c2:
                    m_a, m_b = st.columns(2)
                    m_a.metric("Rabies Visual Probability", f"{rabies_prob * 100:.1f}%")
                    m_b.metric("Healthy Probability", f"{healthy_prob * 100:.1f}%")
                    if "not_dog" in class_names:
                        st.caption(f"YOLO Dog Conf: {dog_det_conf*100:.1f}% | CNN Not-a-Dog Score: {not_dog_prob*100:.1f}%")
                    else:
                        st.caption(f"YOLO Dog Conf: {dog_det_conf*100:.1f}%")

                    if is_rabid:
                        st.error("RESULT: Visual Rabies Symptoms Detected")
                    else:
                        st.success("RESULT: Visually Healthy Dog")

                st.session_state["assessment"]["image"] = {
                    "prob": rabies_prob,
                    "label": "RABID" if is_rabid else "HEALTHY",
                    "bbox_found": bbox_found,
                    "filename": img_file.name,
                    "sample_probs": [rabies_prob],
                    "sample_preds": [1 if is_rabid else 0],
                }

# ==========================================
# TAB 2: AUDIO IDENTIFIER
# ==========================================
with tab_aud:
    st.subheader("Dog Vocalization & Bark Anomaly Identifier")
    aud_threshold = st.slider("Bark / Vocalization RMS Threshold", 500.0, 5000.0, 1500.0, 100.0, key="aud_thresh")
    aud_file = st.file_uploader("Upload dog audio file (WAV, MP3, OGG, M4A)", type=["wav", "mp3", "ogg", "m4a"], key="aud_up")

    if aud_file is not None:
        st.audio(aud_file)
        with tempfile.NamedTemporaryFile(suffix=os.path.splitext(aud_file.name)[1], delete=False) as tmp_in:
            tmp_in.write(aud_file.read())
            tmp_in_path = tmp_in.name

        aud_res = analyze_audio_file(tmp_in_path, rms_threshold=aud_threshold)
        os.remove(tmp_in_path)

        if aud_res is None:
            st.error("Could not decode audio stream from the uploaded file.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Acoustic Rabies Risk", f"{aud_res['prob'] * 100:.1f}%")
            m2.metric("Peak RMS Energy", f"{aud_res['peak_rms']}")
            m3.metric("Bark Burst Ratio", f"{aud_res['bark_ratio']}%")
            m4.metric("Zero-Crossing Rate", f"{aud_res['mean_zcr']}")

            st.line_chart(pd.DataFrame({"Audio RMS Energy": aud_res["rms_series"]}))

            if aud_res["prob"] >= 0.55:
                st.error("RESULT: Abnormal / Aggressive Vocalization Pattern Detected")
            else:
                st.success("RESULT: Normal Vocalization Acoustic Profile")

            aud_res["filename"] = aud_file.name
            st.session_state["assessment"]["audio"] = aud_res

# ==========================================
# TAB 3: VIDEO DETECTOR (AUDIO + VIDEO)
# ==========================================
with tab_vid:
    st.subheader("Multimodal Video Detector (Visual CNN + ByteTrack Movement + Audio RMS)")
    v_col1, v_col2 = st.columns(2)
    with v_col1:
        vid_vis_thresh = st.slider("Visual Probability Threshold", 0.30, 0.95, 0.60, 0.05, key="vid_vis")
    with v_col2:
        vid_aud_thresh = st.slider("Audio RMS Threshold", 500.0, 5000.0, 1500.0, 100.0, key="vid_aud")

    vid_file = st.file_uploader("Upload a dog video (MP4, AVI, MOV, MKV)", type=["mp4", "avi", "mov", "mkv"], key="vid_up")

    if vid_file is not None and st.button("Analyze Uploaded Video"):
        if loaded_cnn is None:
            st.error("CNN model missing. Run `python src/train_cnn.py` first.")
        else:
            cnn_model, device, class_names = loaded_cnn
            with tempfile.NamedTemporaryFile(suffix=os.path.splitext(vid_file.name)[1], delete=False) as tmp_vid:
                tmp_vid.write(vid_file.read())
                in_vid_path = tmp_vid.name

            tmp_wav_path = in_vid_path + ".wav"
            subprocess.run(
                ["ffmpeg", "-y", "-i", in_vid_path, "-vn", "-acodec", "pcm_s16le", "-ar", "22050", "-ac", "1", tmp_wav_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            audio_sr, audio_data = (0, None)
            if os.path.exists(tmp_wav_path) and os.path.getsize(tmp_wav_path) > 0:
                audio_sr, audio_data = wavfile.read(tmp_wav_path)

            cap = cv2.VideoCapture(in_vid_path)
            total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0 or math.isnan(fps):
                fps = 30.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            raw_out = in_vid_path + "_raw.mp4"
            writer = cv2.VideoWriter(raw_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            rows = []
            prev_pos = {}
            frame_idx = 0
            prog = st.progress(0, text="Processing video frames...")

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                cur_sec = frame_idx / fps

                audio_vol, bark_flag = 0.0, 0
                if audio_data is not None and audio_sr > 0:
                    s0 = int(cur_sec * audio_sr)
                    s1 = min(s0 + int(audio_sr / fps), len(audio_data))
                    if s0 < len(audio_data) and s1 > s0:
                        chunk = audio_data[s0:s1].astype(np.float32)
                        audio_vol = float(np.sqrt(np.mean(chunk ** 2)))
                        if audio_vol > vid_aud_thresh:
                            bark_flag = 1

                results = yolo_model.track(frame, persist=True, classes=[16], tracker="bytetrack.yaml", verbose=False)
                for res in results:
                    if res.boxes is None:
                        continue
                    for box in res.boxes:
                        conf = float(box.conf[0])
                        if conf < 0.45:
                            continue
                        dog_id = int(box.id[0]) if box.id is not None else -1
                        x1, y1, x2, y2 = map(int, box.xyxy[0])
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                        crop = frame[y1:y2, x1:x2]
                        if crop.size == 0:
                            continue

                        probs = predict_crop_probs(crop, cnn_model, device, class_names)
                        # Skip non-dog false detections if CNN classifies crop as not_dog
                        if "not_dog" in class_names and probs["not_dog"] >= max(probs["healthy"], probs["rabid"]):
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)
                            cv2.putText(frame, "NON-DOG IGNORED", (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
                            continue

                        vis_prob = probs["rabid"]
                        vis_flag = 1 if vis_prob >= vid_vis_thresh else 0

                        speed = 0.0
                        if dog_id != -1 and dog_id in prev_pos:
                            ox, oy, ot = prev_pos[dog_id]
                            dist = math.hypot(cx - ox, cy - oy)
                            if dist >= 5.0 and (cur_sec - ot) > 0:
                                speed = dist / (cur_sec - ot)
                        if dog_id != -1:
                            prev_pos[dog_id] = (cx, cy, cur_sec)

                        move_flag = 1 if speed >= 80.0 else 0
                        anomaly = vis_flag or move_flag or bark_flag
                        color = (0, 0, 255) if anomaly else (0, 255, 0)

                        frame_risk = float(np.clip(0.60 * vis_prob + 0.25 * bark_flag + 0.15 * move_flag, 0.0, 0.99))

                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(
                            frame,
                            f"ID:{dog_id} Vis:{vis_prob*100:.0f}% Spd:{speed:.0f} Vol:{audio_vol:.0f}",
                            (x1, max(25, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2,
                        )

                        rows.append({
                            "time_sec": round(cur_sec, 2),
                            "dog_id": dog_id,
                            "speed_px_s": round(speed, 2),
                            "audio_rms": round(audio_vol, 1),
                            "bark_detected": bark_flag,
                            "movement_anomaly": move_flag,
                            "visual_rabies_prob": round(vis_prob, 3),
                            "visual_anomaly": vis_flag,
                            "frame_fused_prob": round(frame_risk, 3),
                        })

                writer.write(frame)
                if frame_idx % 5 == 0 or frame_idx == total_frames:
                    prog.progress(min(1.0, frame_idx / total_frames), text=f"Processed {frame_idx}/{total_frames} frames")

            cap.release()
            writer.release()

            subprocess.run(
                ["ffmpeg", "-y", "-i", raw_out, "-vcodec", "libx264", "-pix_fmt", "yuv420p", VIDEO_OUT_PATH],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            for p in [in_vid_path, tmp_wav_path, raw_out]:
                if os.path.exists(p):
                    os.remove(p)

            prog.empty()

            if len(rows) == 0:
                st.warning("No verified dogs were detected in the uploaded video (non-dog subjects were filtered out).")
            else:
                df_vid = pd.DataFrame(rows)
                df_vid.to_csv(CSV_PATH, index=False)

                mean_vis = float(df_vid["visual_rabies_prob"].mean())
                max_vis = float(df_vid["visual_rabies_prob"].max())
                bark_cnt = int(df_vid["bark_detected"].sum())
                move_cnt = int(df_vid["movement_anomaly"].sum())
                max_spd = float(df_vid["speed_px_s"].max())
                peak_rms = float(df_vid["audio_rms"].max())

                acoustic_factor = min(1.0, bark_cnt / max(1, len(df_vid) * 0.25))
                motion_factor = min(1.0, move_cnt / max(1, len(df_vid) * 0.25))
                fused_vid_prob = float(np.clip(0.55 * mean_vis + 0.25 * acoustic_factor + 0.20 * motion_factor, 0.0, 0.99))

                frame_probs = df_vid["frame_fused_prob"].tolist()
                frame_preds = [1 if p >= 0.55 else 0 for p in frame_probs]

                st.session_state["assessment"]["video"] = {
                    "prob": fused_vid_prob,
                    "visual_prob": mean_vis,
                    "max_vis": max_vis,
                    "bark_alerts": bark_cnt,
                    "move_alerts": move_cnt,
                    "max_speed": max_spd,
                    "peak_rms": peak_rms,
                    "frames_detected": len(df_vid),
                    "filename": vid_file.name,
                    "sample_probs": frame_probs,
                    "sample_preds": frame_preds,
                }

                st.success("Video analysis complete and saved to Final Assessment!")
                vc1, vc2 = st.columns(2)
                with vc1:
                    st.video(VIDEO_OUT_PATH)
                with vc2:
                    st.metric("Video Fused Rabies Probability", f"{fused_vid_prob * 100:.1f}%")
                    st.metric("Mean Visual Symptom Prob", f"{mean_vis * 100:.1f}%")
                    st.metric("Bark Alerts / Movement Alerts", f"{bark_cnt} / {move_cnt}")
                    st.line_chart(df_vid[["visual_rabies_prob"]])

# ==========================================
# TAB 4: LIVE WEBCAM DETECTOR (AUDIO + VIDEO)
# ==========================================
with tab_cam:
    st.subheader("Real-Time Live Webcam & Microphone Surveillance")
    if loaded_cnn is None:
        st.error("CNN model missing. Run `python src/train_cnn.py` first.")
    else:
        cnn_model, device, class_names = loaded_cnn
        wc1, wc2, wc3 = st.columns(3)
        with wc1:
            run_live = st.toggle("Start Live Audio + Video Capture", value=False)
        with wc2:
            live_vis_thresh = st.slider("Live Visual Threshold", 0.30, 0.95, 0.60, 0.05, key="live_vis")
        with wc3:
            live_aud_thresh = st.slider("Live Mic Bark Threshold", 200.0, 4000.0, 1000.0, 100.0, key="live_aud")

        alert_box = st.empty()
        cam_col, res_col = st.columns([1.15, 1.0])

        with cam_col:
            st.markdown("#### Live Camera Feed")
            cam_placeholder = st.empty()

        with res_col:
            st.markdown("#### Live & Session Assessment Results")
            summary_placeholder = st.empty()

        if run_live:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Could not open webcam `/dev/video0`. Close any other camera script first.")
            else:
                audio_state = {"rms": 0.0, "peak": 0.0, "available": False}
                stop_event = threading.Event()
                mic_thread = threading.Thread(target=start_live_mic_reader, args=(audio_state, stop_event), daemon=True)
                mic_thread.start()

                prev_center = None
                prev_time = time.time()
                vis_history = []
                live_sample_probs = []
                chart_history = []
                bark_count = 0
                move_count = 0
                max_speed = 0.0

                try:
                    while run_live:
                        ret, frame = cap.read()
                        if not ret:
                            break

                        now = time.time()
                        dt = max(1e-3, now - prev_time)
                        prev_time = now

                        cur_rms = audio_state["rms"]
                        is_barking = cur_rms >= live_aud_thresh
                        if is_barking:
                            bark_count += 1

                        results = yolo_model(frame, classes=[16], verbose=False)
                        frame_vis_prob = 0.0
                        frame_speed = 0.0
                        dog_seen = False

                        for res in results:
                            if res.boxes is None:
                                continue
                            for box in res.boxes:
                                if float(box.conf[0]) < 0.45:
                                    continue
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                x1, y1 = max(0, x1), max(0, y1)
                                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                                crop = frame[y1:y2, x1:x2]
                                if crop.size == 0:
                                    continue

                                probs = predict_crop_probs(crop, cnn_model, device, class_names)
                                if "not_dog" in class_names and probs["not_dog"] >= max(probs["healthy"], probs["rabid"]):
                                    cv2.rectangle(frame, (x1, y1), (x2, y2), (180, 180, 180), 1)
                                    cv2.putText(frame, "NON-DOG IGNORED", (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
                                    continue

                                dog_seen = True
                                if prev_center is not None:
                                    dist = math.hypot(cx - prev_center[0], cy - prev_center[1])
                                    if dist >= 5.0:
                                        frame_speed = dist / dt
                                prev_center = (cx, cy)
                                max_speed = max(max_speed, frame_speed)
                                if frame_speed >= 80.0:
                                    move_count += 1

                                prob = probs["rabid"]
                                frame_vis_prob = max(frame_vis_prob, prob)

                                is_anom = (frame_vis_prob >= live_vis_thresh) or is_barking or (frame_speed >= 80.0)
                                color = (0, 0, 255) if is_anom else (0, 255, 0)
                                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                cv2.putText(
                                    frame,
                                    f"Vis:{frame_vis_prob*100:.0f}% | Spd:{frame_speed:.0f}px/s | Mic:{cur_rms:.0f}",
                                    (x1, max(25, y1 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    color,
                                    2,
                                )

                        live_instant_risk = float(
                            np.clip(
                                0.60 * frame_vis_prob
                                + 0.25 * min(1.0, cur_rms / max(1.0, live_aud_thresh * 2.0))
                                + 0.15 * min(1.0, frame_speed / 150.0),
                                0.0,
                                0.99,
                            )
                        )

                        if dog_seen:
                            vis_history.append(frame_vis_prob)
                            live_sample_probs.append(live_instant_risk)

                        chart_history.append({
                            "Visual Rabies Prob": round(frame_vis_prob, 3),
                            "Normalized Mic Level": round(min(1.0, cur_rms / max(1.0, live_aud_thresh * 2.0)), 3),
                        })

                        avg_vis = float(np.mean(vis_history)) if vis_history else 0.0
                        mic_score = min(1.0, audio_state["peak"] / max(1.0, live_aud_thresh * 2.5))
                        spd_score = min(1.0, max_speed / 150.0)
                        session_fused = float(np.clip(0.60 * avg_vis + 0.25 * mic_score + 0.15 * spd_score, 0.0, 0.99))

                        webcam_summary = {
                            "prob": session_fused,
                            "visual_prob": avg_vis,
                            "bark_alerts": bark_count,
                            "move_alerts": move_count,
                            "max_speed": round(max_speed, 1),
                            "peak_rms": round(audio_state["peak"], 1),
                            "sample_probs": list(live_sample_probs),
                            "sample_preds": [1 if p >= 0.55 else 0 for p in live_sample_probs],
                        }
                        if dog_seen:
                            st.session_state["assessment"]["webcam"] = webcam_summary
                        st.session_state["webcam_history"] = chart_history[-100:]

                        if not dog_seen:
                            alert_box.info("Scanning live feed — No verified dog in frame (non-dogs ignored).")
                        elif live_instant_risk >= 0.60:
                            alert_box.error(f"LIVE ALERT: High Rabies Risk Detected ({live_instant_risk * 100:.1f}%)")
                        else:
                            alert_box.success("Live Audio + Video Stream Active — Monitoring Verified Dog")

                        cam_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)

                        render_webcam_results_panel(
                            summary_placeholder.container(),
                            webcam_summary,
                            chart_history,
                            live_frame_prob=frame_vis_prob,
                            live_rms=cur_rms,
                            live_speed=frame_speed,
                        )
                finally:
                    stop_event.set()
                    cap.release()
        else:
            cam_placeholder.info("Toggle **Start Live Audio + Video Capture** above to start real-time webcam + mic detection.")
            if st.session_state["assessment"]["webcam"] is not None:
                render_webcam_results_panel(
                    summary_placeholder.container(),
                    st.session_state["assessment"]["webcam"],
                    st.session_state["webcam_history"],
                )
            else:
                summary_placeholder.info("Live probabilities, alerts, and trend charts will appear here during and after capture.")

# ==========================================
# TAB 5: FINAL ASSESSMENT & CONFUSION MATRIX
# ==========================================
with tab_res:
    st.subheader("Unified Multimodal Rabies Assessment & Confusion Matrix")

    assess = st.session_state["assessment"]
    active_scores = {}

    if assess["image"] is not None:
        active_scores["Image Identifier (Visual CNN)"] = assess["image"]["prob"]
    if assess["audio"] is not None:
        active_scores["Audio Identifier (Acoustic RMS/ZCR)"] = assess["audio"]["prob"]
    if assess["video"] is not None:
        active_scores["Video Detector (Audio + Video + Motion)"] = assess["video"]["prob"]
    if assess["webcam"] is not None:
        active_scores["Live Webcam Detector (Realtime A/V)"] = assess["webcam"]["prob"]

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("1. Image Module", f"{assess['image']['prob']*100:.1f}%" if assess["image"] else "Not Run")
    s2.metric("2. Audio Module", f"{assess['audio']['prob']*100:.1f}%" if assess["audio"] else "Not Run")
    s3.metric("3. Video Module", f"{assess['video']['prob']*100:.1f}%" if assess["video"] else "Not Run")
    s4.metric("4. Live Webcam", f"{assess['webcam']['prob']*100:.1f}%" if assess["webcam"] else "Not Run")

    st.divider()

    if len(active_scores) == 0:
        st.warning("Run at least one module (Image, Audio, Video, or Live Webcam) in Tabs 1–4 to generate the diagnostic assessment and session confusion matrix.")
    else:
        weight_map = {
            "Image Identifier (Visual CNN)": 0.30,
            "Audio Identifier (Acoustic RMS/ZCR)": 0.20,
            "Video Detector (Audio + Video + Motion)": 0.25,
            "Live Webcam Detector (Realtime A/V)": 0.25,
        }
        total_w = sum(weight_map[k] for k in active_scores)
        final_prob = sum(active_scores[k] * weight_map[k] for k in active_scores) / total_w
        rabies_positive = final_prob >= 0.55

        verdict_col, breakdown_col = st.columns([1, 1])

        with verdict_col:
            st.markdown("### Final Diagnostic Verdict")
            st.metric("Overall Fused Rabies Probability", f"{final_prob * 100:.2f}%")
            if rabies_positive:
                st.error(
                    f"**POSITIVE — HIGH SUSPICION OF RABIES ({final_prob * 100:.1f}%)**\n\n"
                    "Immediate isolation and veterinary quarantine protocol recommended."
                )
            else:
                st.success(
                    f"**NEGATIVE — LOW PROBABILITY OF RABIES ({final_prob * 100:.1f}%)**\n\n"
                    "Subject exhibits normal visual, acoustic, and behavioral indicators."
                )

            if st.button("Reset Assessment Session"):
                st.session_state["assessment"] = {"image": None, "audio": None, "video": None, "webcam": None}
                st.session_state["webcam_history"] = []
                st.rerun()

        with breakdown_col:
            st.markdown("### Modality Risk Contribution")
            df_scores = pd.DataFrame({
                "Modality": list(active_scores.keys()),
                "Rabies Probability (%)": [round(v * 100, 2) for v in active_scores.values()],
            })
            st.bar_chart(df_scores.set_index("Modality"))

        # ==========================================
        # SESSION ASSESSING DATA CONFUSION MATRIX
        # ==========================================
        st.divider()
        st.markdown("### Confusion Matrix for Current Assessing Data")

        uploaded_names = " ".join([
            str(assess[m].get("filename", "")).lower()
            for m in ["image", "audio", "video"]
            if assess[m] is not None
        ])
        default_gt_idx = 1 if "healthy" in uploaded_names and "rabid" not in uploaded_names else 0

        gt_col1, gt_col2 = st.columns([1, 1])
        with gt_col1:
            gt_choice = st.radio(
                "Ground Truth Condition of Assessed Subject (for Confusion Matrix):",
                options=["Rabid (Positive)", "Healthy (Negative)"],
                index=default_gt_idx,
                horizontal=True,
                key="session_gt_radio",
            )
        with gt_col2:
            granularity = st.radio(
                "Evaluation Granularity:",
                options=["All Assessed Frames & Windows", "Modality Summary (1 per Active Tab)"],
                index=0,
                horizontal=True,
                key="session_granularity_radio",
            )

        gt_label = 1 if gt_choice == "Rabid (Positive)" else 0
        y_true_session, y_pred_session = [], []
        modality_breakdown_rows = []

        modality_titles = {
            "image": "1. Image Identifier",
            "audio": "2. Audio Identifier",
            "video": "3. Video Detector (A/V)",
            "webcam": "4. Live Webcam (A/V)",
        }

        for mod_key, mod_label in modality_titles.items():
            mod_data = assess[mod_key]
            if mod_data is None:
                continue

            if granularity == "All Assessed Frames & Windows":
                preds = mod_data.get("sample_preds", [1 if mod_data["prob"] >= 0.55 else 0])
            else:
                preds = [1 if mod_data["prob"] >= 0.55 else 0]

            y_true_session.extend([gt_label] * len(preds))
            y_pred_session.extend(preds)

            pred_rabid_cnt = int(sum(preds))
            pred_healthy_cnt = int(len(preds) - pred_rabid_cnt)
            modality_breakdown_rows.append({
                "Assessed Module": mod_label,
                "Evaluated Units": len(preds),
                "Pred Healthy (0)": pred_healthy_cnt,
                "Pred Rabid (1)": pred_rabid_cnt,
                "Module Match Rate": f"{(sum(1 for p in preds if p == gt_label) / max(1, len(preds))) * 100:.1f}%",
            })

        sess_stats = build_confusion_metrics(y_true_session, y_pred_session)

        scm_col, smet_col = st.columns([1, 1])
        with scm_col:
            fig_sess = plot_confusion_matrix_fig(
                sess_stats["cm"],
                title=f"Session Assessing Data Confusion Matrix (N={sess_stats['total']})",
                labels=["healthy", "rabid"],
                cmap="Greens" if gt_label == 0 else "Oranges",
            )
            st.pyplot(fig_sess)
            plt.close(fig_sess)

        with smet_col:
            st.markdown("#### Session Assessing Data Metrics")
            sm1, sm2 = st.columns(2)
            sm1.metric("Session Accuracy", sess_stats["accuracy"])
            sm2.metric("Session F1-Score", sess_stats["f1"])

            sm3, sm4 = st.columns(2)
            sm3.metric("Recall (Sensitivity)", sess_stats["recall"])
            sm4.metric("Specificity", sess_stats["specificity"])

            st.metric("Precision", sess_stats["precision"])
            st.caption(
                f"Assessed Units: {sess_stats['total']} | "
                f"TP={sess_stats['tp']}, TN={sess_stats['tn']}, FP={sess_stats['fp']}, FN={sess_stats['fn']}"
            )
            st.dataframe(pd.DataFrame(modality_breakdown_rows), use_container_width=True, hide_index=True)

        st.markdown("### Detailed Multimodal Findings")
        findings = []
        if assess["image"]:
            findings.append({
                "Source": "Uploaded Image",
                "Visual Rabies Prob": f"{assess['image']['prob']*100:.1f}%",
                "Peak Audio RMS": "N/A",
                "Max Speed (px/s)": "N/A",
                "Key Finding": f"Classified as {assess['image']['label']}",
            })
        if assess["audio"]:
            findings.append({
                "Source": "Uploaded Audio",
                "Visual Rabies Prob": "N/A",
                "Peak Audio RMS": f"{assess['audio']['peak_rms']}",
                "Max Speed (px/s)": "N/A",
                "Key Finding": f"Bark burst ratio {assess['audio']['bark_ratio']}%, ZCR {assess['audio']['mean_zcr']}",
            })
        if assess["video"]:
            findings.append({
                "Source": "Uploaded Video (A/V)",
                "Visual Rabies Prob": f"{assess['video']['visual_prob']*100:.1f}%",
                "Peak Audio RMS": f"{assess['video']['peak_rms']}",
                "Max Speed (px/s)": f"{assess['video']['max_speed']}",
                "Key Finding": f"{assess['video']['bark_alerts']} bark alerts, {assess['video']['move_alerts']} speed anomalies",
            })
        if assess["webcam"]:
            findings.append({
                "Source": "Live Webcam (A/V)",
                "Visual Rabies Prob": f"{assess['webcam']['visual_prob']*100:.1f}%",
                "Peak Audio RMS": f"{assess['webcam']['peak_rms']}",
                "Max Speed (px/s)": f"{assess['webcam']['max_speed']}",
                "Key Finding": f"{assess['webcam']['bark_alerts']} live bark triggers, {assess['webcam']['move_alerts']} speed spikes",
            })
        st.table(pd.DataFrame(findings))

    st.divider()

    # ==========================================
    # REFERENCE: LABELED DATASET CONFUSION MATRIX
    # ==========================================
    with st.expander("Reference: Visual CNN Validation Confusion Matrix (Labeled Training Dataset)", expanded=False):
        if loaded_cnn is None:
            st.warning("Train `models/visual_cnn.pth` first to view the dataset confusion matrix.")
        else:
            cnn_model, device, _ = loaded_cnn
            eval_res = compute_dataset_confusion_matrix(DATA_IMG_DIR, cnn_model, device)

            if eval_res is None:
                st.warning(f"Could not find labeled class folders inside `{DATA_IMG_DIR}`.")
            else:
                cm_col, met_col = st.columns([1, 1])
                with cm_col:
                    fig_ds = plot_confusion_matrix_fig(
                        eval_res["cm"],
                        title=f"Dataset Confusion Matrix ({len(eval_res['classes'])}-Class CNN)",
                        labels=eval_res["classes"],
                        cmap="Blues",
                    )
                    st.pyplot(fig_ds)
                    plt.close(fig_ds)

                with met_col:
                    st.markdown("#### Dataset Evaluation Summary")
                    st.metric("Overall Dataset Accuracy", eval_res["accuracy"])
                    st.caption(f"Evaluated on {eval_res['total']} labeled images across classes: {eval_res['classes']}")