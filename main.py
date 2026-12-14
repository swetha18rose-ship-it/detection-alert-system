
import cv2
import os
import csv
import time
from datetime import datetime

# SETTINGS
VIDEO_PATH = "input.mp4"
PLAYBACK_SPEED = 0.5

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_FILE = os.path.join(BASE_DIR, VIDEO_PATH)

SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

CSV_FILE = os.path.join(BASE_DIR, "entry_exit_records.csv")

# OPEN VIDEO
cap = cv2.VideoCapture(VIDEO_FILE)

if not cap.isOpened():
    print("ERROR: Cannot open video")
    raise SystemExit

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 25

delay = max(1, int(1000 / (fps * PLAYBACK_SPEED)))

# SELECT BOUNDARY
ret, first_frame = cap.read()

if not ret:
    print("ERROR: Cannot read video")
    cap.release()
    raise SystemExit

roi = cv2.selectROI("Select Boundary", first_frame, False)
cv2.destroyWindow("Select Boundary")

x, y, w, h = roi

if w == 0 or h == 0:
    print("Please select a valid boundary")
    cap.release()
    raise SystemExit

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

# HOG PERSON DETECTOR
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# VARIABLES
person_inside = False
inside_count = 0
outside_count = 0

ENTRY_FRAMES = 4
EXIT_FRAMES = 10

frame_number = 0
event_number = 0

entry_datetime = None
entry_start_time = None
entry_screenshot = ""

alert_text = ""
alert_until = 0

# CSV FILE
with open(CSV_FILE, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Event Number",
        "Entry Date",
        "Entry Time",
        "Exit Date",
        "Exit Time",
        "Duration",
        "Entry Screenshot",
        "Exit Screenshot"
    ])

    print("VIDEO STARTED")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame_number += 1

        boxes, weights = hog.detectMultiScale(
            frame,
            winStride=(8, 8),
            padding=(8, 8),
            scale=1.05
        )

        detected_inside = False

        for (bx, by, bw, bh), weight in zip(boxes, weights):

            if float(weight) < 0:
                continue

            person_x = bx + bw // 2
            person_y = by + int(bh * 0.90)

            cv2.rectangle(
                frame,
                (bx, by),
                (bx + bw, by + bh),
                (255, 0, 0),
                2
            )

            if (
                x <= person_x <= x + w
                and y <= person_y <= y + h
            ):
                detected_inside = True

        # DETECT ENTRY AND EXIT
        if detected_inside:
            inside_count += 1
            outside_count = 0
        else:
            outside_count += 1
            inside_count = 0

        new_event = ""

        # ENTRY
        if not person_inside and inside_count >= ENTRY_FRAMES:

            person_inside = True
            event_number += 1

            entry_datetime = datetime.now()
            entry_start_time = time.monotonic()

            alert_text = "ENTRY ALERT"
            alert_until = time.monotonic() + 3
            new_event = "ENTRY"

            entry_screenshot = os.path.join(
                SCREENSHOT_DIR,
                f"ENTRY_{event_number}.jpg"
            )

            print("ENTRY ALERT:", entry_datetime.strftime("%Y-%m-%d %H:%M:%S"))

        # EXIT
        elif person_inside and outside_count >= EXIT_FRAMES:

            person_inside = False

            exit_datetime = datetime.now()

            duration = time.monotonic() - entry_start_time

            minutes = int(duration // 60)
            seconds = int(duration % 60)

            duration_text = f"{minutes} min {seconds} sec"

            alert_text = "EXIT ALERT"
            alert_until = time.monotonic() + 3
            new_event = "EXIT"

            exit_screenshot = os.path.join(
                SCREENSHOT_DIR,
                f"EXIT_{event_number}.jpg"
            )

            print("EXIT ALERT:", exit_datetime.strftime("%Y-%m-%d %H:%M:%S"))
            print("DURATION:", duration_text)

        # DRAW BOUNDARY
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        # DISPLAY ALERT
        if time.monotonic() < alert_until:

            cv2.putText(
                frame,
                alert_text,
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3
            )

        # SAVE ENTRY SCREENSHOT
        if new_event == "ENTRY":

            cv2.imwrite(entry_screenshot, frame)

        # SAVE EXIT SCREENSHOT AND CSV RECORD
        elif new_event == "EXIT":

            cv2.imwrite(exit_screenshot, frame)

            writer.writerow([
                event_number,
                entry_datetime.strftime("%Y-%m-%d"),
                entry_datetime.strftime("%H:%M:%S"),
                exit_datetime.strftime("%Y-%m-%d"),
                exit_datetime.strftime("%H:%M:%S"),
                duration_text,
                entry_screenshot,
                exit_screenshot
            ])

            file.flush()

        # SAVE EVERY INDIVIDUAL FRAME
        frame_path = os.path.join(
            SCREENSHOT_DIR,
            f"FRAME_{frame_number:06d}.jpg"
        )

        cv2.imwrite(frame_path, frame)

        # DISPLAY VIDEO
        cv2.imshow("ENTRY EXIT ALERT SYSTEM", frame)

        key = cv2.waitKey(delay) & 0xFF

        if key == ord("q"):
            break

    # RECORD IF VIDEO ENDS BEFORE EXIT
    if person_inside and entry_datetime is not None:

        writer.writerow([
            event_number,
            entry_datetime.strftime("%Y-%m-%d"),
            entry_datetime.strftime("%H:%M:%S"),
            "",
            "",
            "Exit not detected",
            entry_screenshot,
            ""
        ])

        file.flush()

cap.release()
cv2.destroyAllWindows()

print("VIDEO COMPLETED")
print("Total frames saved:", frame_number)
print("Screenshots folder:", SCREENSHOT_DIR)
print("CSV file:", CSV_FILE)


