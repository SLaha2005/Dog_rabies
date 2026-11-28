from ultralytics import YOLO
import cv2
import math
import time
import csv
import os
import sys

# ==========================================
# 1. LOAD YOLO MODEL
# ==========================================

model = YOLO("yolo11s.pt")  # Small model for better dark-dog detection


# ==========================================
# 2. OPEN WEBCAM
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    sys.exit()

print("Dog Movement + Activity Analysis Started")
print("Press Q to quit.")


# ==========================================
# 3. GET WEBCAM VIDEO PROPERTIES
# ==========================================

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Some webcams return 0 FPS
if fps <= 0:
    fps = 30.0


# ==========================================
# 4. CREATE OUTPUT VIDEO
# ==========================================

output_video = "dog_analysis.mp4"

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

video_writer = cv2.VideoWriter(
    output_video,
    fourcc,
    fps,
    (frame_width, frame_height)
)


# ==========================================
# 5. DATA STORAGE
# ==========================================

previous_positions = {}
movement_history = {}
start_time = {}


# ==========================================
# 6. CSV FILE
# ==========================================

csv_file = "dog_features.csv"

file_exists = os.path.exists(csv_file)

csv_output = open(
    csv_file,
    "a",
    newline=""
)

csv_writer = csv.writer(csv_output)

if not file_exists:
    csv_writer.writerow([
        "timestamp",
        "dog_id",
        "center_x",
        "center_y",
        "movement_pixels",
        "speed_pixels_per_second",
        "activity_level",
        "confidence"
    ])


# ==========================================
# 7. MAIN WEBCAM LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read webcam.")
        break

    # Use real-world time for live webcam
    current_time = time.time()


    # ======================================
    # YOLO DOG TRACKING
    # ======================================

    results = model.track(
        frame,
        persist=True,
        classes=[16],          # 16 = dog
        tracker="bytetrack.yaml",
        verbose=False
    )


    # ======================================
    # PROCESS DETECTIONS
    # ======================================

    for result in results:

        if result.boxes is None:
            continue

        # ==================================
        # PROCESS EACH DOG
        # ==================================

        for box in result.boxes:

            # --------------------------------
            # CONFIDENCE
            # --------------------------------
            confidence = float(box.conf[0])

            # Lowered to 0.40 to catch darker dogs
            if confidence < 0.40:
                continue

            # --------------------------------
            # DOG TRACKING ID
            # --------------------------------
            if box.id is None:
                continue

            dog_id = int(box.id[0])

            # --------------------------------
            # BOUNDING BOX
            # --------------------------------
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # --------------------------------
            # DOG CENTER
            # --------------------------------
            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # ==================================
            # MOVEMENT CALCULATION
            # ==================================
            movement = 0
            speed = 0

            if dog_id in previous_positions:
                old_x, old_y, old_time = previous_positions[dog_id]

                dx = center_x - old_x
                dy = center_y - old_y
                movement = math.sqrt(dx ** 2 + dy ** 2)

                # JITTER DEADZONE: Ignore microscopic bounding box shifts
                if movement < 5:
                    movement = 0

                time_difference = current_time - old_time

                if time_difference > 0:
                    speed = movement / time_difference

            # Save current position
            previous_positions[dog_id] = (center_x, center_y, current_time)

            # ==================================
            # MOVEMENT HISTORY
            # ==================================
            if dog_id not in movement_history:
                movement_history[dog_id] = 0

            movement_history[dog_id] += movement

            # ==================================
            # START TIME
            # ==================================
            if dog_id not in start_time:
                start_time[dog_id] = current_time

            # ==================================
            # ACTIVITY LEVEL
            # ==================================
            if speed < 20:
                activity_level = "LOW"
            elif speed < 80:
                activity_level = "NORMAL"
            else:
                activity_level = "HIGH"

            # ==================================
            # DRAW DOG BOX
            # ==================================
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # ==================================
            # DISPLAY INFORMATION
            # ==================================
            label1 = f"Dog ID: {dog_id}"
            label2 = f"Speed: {speed:.1f}"
            label3 = f"Activity: {activity_level}"

            cv2.putText(frame, label1, (x1, max(y1 - 45, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, label2, (x1, max(y1 - 23, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, label3, (x1, y2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            # ==================================
            # SAVE FEATURES TO CSV
            # ==================================
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

            csv_writer.writerow([
                timestamp,
                dog_id,
                center_x,
                center_y,
                round(movement, 2),
                round(speed, 2),
                activity_level,
                round(confidence, 2)
            ])
            csv_output.flush()

    # ======================================
    # SAVE PROCESSED FRAME
    # ======================================
    video_writer.write(frame)

    # ======================================
    # DISPLAY WEBCAM
    # ======================================
    cv2.imshow("Dog Movement + Activity", frame)

    # ======================================
    # PRESS Q TO EXIT
    # ======================================
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================================
# 8. CLEANUP
# ==========================================

cap.release()
video_writer.release()
csv_output.close()
cv2.destroyAllWindows()

print("--------------------------------------")
print("Dog Movement + Activity Analysis Stopped")
print("--------------------------------------")
print("Processed video saved as:")
print(output_video)
print("Feature data saved as:")
print(csv_file)