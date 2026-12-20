"""
AI-Based Hairnet and Face Mask Compliance Monitoring
Local CPU Ollama vision model + OpenCV Haar Cascade
No YOLO, no YuNet, no training.

Keys:
  SPACE = capture one frame, analyze workers, and save capture
  T     = test alarm
  Q     = quit

All output is saved in the same folder where this script file is kept:
  captures/    -> every captured frame
  violations/  -> violation evidence images + violation_log.txt
  alarm.wav    -> alarm sound
"""

import base64
import json
import math
import os
import struct
import threading
import time
import wave
from datetime import datetime

import cv2
import requests

try:
    import winsound
except ImportError:
    winsound = None


# ---------------- SETTINGS ----------------

MODEL = "qwen2.5vl:3b"
OLLAMA_URL = "http://localhost:11434/api/chat"

CAMERA_INDEX = 0
MAX_WORKERS = 10

# All files are saved next to this script, wherever the folder is kept.
BASE_DIR = r"C:\Users\SiliCon\Desktop\ai based harienet\Hairnet-Mask-Detection"

CAPTURES_DIR = os.path.join(BASE_DIR, "captures")
VIOLATIONS_DIR = os.path.join(BASE_DIR, "violations")
LOG_FILE = os.path.join(VIOLATIONS_DIR, "violation_log.txt")
ALARM_FILE = os.path.join(BASE_DIR, "alarm.wav")

os.makedirs(CAPTURES_DIR, exist_ok=True)
os.makedirs(VIOLATIONS_DIR, exist_ok=True)


PROMPT = """Check the one worker shown in this image.
1. Hairnet: Is the worker wearing a hairnet or protective cap that covers the hair?
2. Face mask: Is a face mask covering both the nose and mouth?
Answer only valid JSON with exactly these keys:
{"hairnet":"Yes or No","mask":"Yes or No"}
Use "No" if the required item is clearly not being worn.
Do not add explanations."""

CHOICE_SCHEMA = {"type": "string", "enum": ["Yes", "No"]}
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "hairnet": CHOICE_SCHEMA,
        "mask": CHOICE_SCHEMA
    },
    "required": ["hairnet", "mask"]
}

RED = (0, 0, 255)
GREEN = (0, 180, 0)
CYAN = (255, 200, 0)
ORANGE = (0, 165, 255)

state_lock = threading.Lock()
alarm_lock = threading.Lock()
busy = False
status_text = "Ready - press SPACE"
result_view = None


# ---------------- ALARM ----------------

def make_alarm_file():
    """Create alarm.wav if it does not already exist."""
    if os.path.exists(ALARM_FILE):
        return

    sample_rate = 22050
    audio = bytearray()

    for _ in range(3):
        for frequency in (1800, 1000):
            for i in range(int(sample_rate * 0.3)):
                sample = int(
                    26000 * math.sin(2 * math.pi * frequency * i / sample_rate)
                )
                audio += struct.pack("<h", sample)

    with wave.open(ALARM_FILE, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(bytes(audio))


def play_alarm():
    def alarm_task():
        if not alarm_lock.acquire(blocking=False):
            return
        try:
            if winsound:
                winsound.PlaySound(ALARM_FILE, winsound.SND_FILENAME)
            else:
                print("\a", end="", flush=True)
        except Exception as exc:
            print("Alarm error:", exc)
        finally:
            alarm_lock.release()

    threading.Thread(target=alarm_task, daemon=True).start()


# ---------------- FACE / WORKER DETECTION ----------------

def create_face_detector():
    cascade_path = (
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise RuntimeError("OpenCV Haar face detector could not be loaded.")

    return detector


def detect_workers(detector, frame):
    """Detect faces and expand each face box to include head and upper body."""
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(45, 45)
    )

    if len(faces) == 0:
        return []

    faces = sorted(faces, key=lambda item: item[2] * item[3], reverse=True)
    faces = faces[:MAX_WORKERS]

    boxes = []
    for x, y, w, h in faces:
        # Include the hair/head above the face and a little area below it.
        x1 = max(0, int(x - 0.45 * w))
        y1 = max(0, int(y - 0.85 * h))
        x2 = min(width, int(x + 1.45 * w))
        y2 = min(height, int(y + 1.55 * h))

        if x2 - x1 >= 30 and y2 - y1 >= 30:
            boxes.append((x1, y1, x2, y2))

    return sorted(boxes, key=lambda box: box[0])


# ---------------- DISPLAY ----------------

def draw_box(image, box, label, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 1
    (text_width, text_height), _ = cv2.getTextSize(
        label, font, scale, thickness
    )

    top = max(0, y1 - text_height - 10)
    left = max(0, min(x1, image.shape[1] - text_width - 8))

    cv2.rectangle(
        image,
        (left, top),
        (left + text_width + 8, top + text_height + 8),
        color,
        -1
    )
    cv2.putText(
        image,
        label,
        (left + 4, top + text_height + 3),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


# ---------------- OLLAMA PPE CHECK ----------------

def check_ppe(worker_crop):
    if worker_crop is None or worker_crop.size == 0:
        raise ValueError("Empty worker image crop.")

    max_side = max(worker_crop.shape[:2])
    scale = min(1.0, 640 / max_side)
    if scale != 1.0:
        worker_crop = cv2.resize(
            worker_crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

    success, buffer = cv2.imencode(
        ".jpg",
        worker_crop,
        [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    if not success:
        raise ValueError("Could not encode worker image.")

    payload = {
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": PROMPT,
            "images": [base64.b64encode(buffer.tobytes()).decode("utf-8")]
        }],
        "stream": False,
        "format": RESPONSE_SCHEMA,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "num_predict": 100
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=(10, 600)
    )
    response.raise_for_status()

    content = response.json()["message"]["content"]
    answer = json.loads(content)

    hairnet = str(answer.get("hairnet", "")).strip().capitalize()
    mask = str(answer.get("mask", "")).strip().capitalize()

    if hairnet not in ("Yes", "No") or mask not in ("Yes", "No"):
        raise ValueError(f"Invalid AI response: {content}")

    return hairnet, mask


# ---------------- SAVE IMAGES / LOG ----------------

def save_capture(frame):
    now = datetime.now()
    filename = f"capture_{now:%Y-%m-%d_%H-%M-%S_%f}.jpg"
    path = os.path.join(CAPTURES_DIR, filename)

    if not cv2.imwrite(path, frame):
        raise IOError(f"Could not save capture image: {path}")

    print("Capture saved:", path)
    return path


def save_violation_image(image, violations, now):
    filename = f"violation_{now:%Y-%m-%d_%H-%M-%S_%f}.jpg"
    path = os.path.join(VIOLATIONS_DIR, filename)

    if not cv2.imwrite(path, image):
        raise IOError(f"Could not save violation image: {path}")

    with open(LOG_FILE, "a", encoding="utf-8") as log_file:
        for worker_number, hairnet, mask in violations:
            log_file.write(
                f"{now:%Y-%m-%d %H:%M:%S} | Worker {worker_number} | "
                f"Hairnet: {hairnet} | Mask: {mask} | {path}\n"
            )

    print("Violation evidence saved:", path)
    print("Violation log saved:", LOG_FILE)


# ---------------- ANALYZE ONE CAPTURE ----------------

def analyze(frame, boxes):
    global busy, status_text, result_view

    image = frame.copy()
    workers = len(boxes)
    violations = []
    compliant = 0
    errors = 0

    for number, box in enumerate(boxes, 1):
        draw_box(image, box, f"Worker {number}: checking...", CYAN)

    with state_lock:
        result_view = image.copy()
        status_text = "AI analysis running..."

    # Save every manually captured frame in captures folder.
    try:
        save_capture(frame)
    except Exception as exc:
        print("Capture save error:", exc)

    try:
        if not boxes:
            print("No workers/faces detected. No AI check performed.")
            summary = "Workers: 0 | Violations: 0 | OK: 0 | Errors: 0"
            with state_lock:
                status_text = summary
                result_view = image.copy()
            print(summary)
            return

        for number, box in enumerate(boxes, 1):
            with state_lock:
                status_text = f"Checking worker {number}/{workers}..."

            x1, y1, x2, y2 = box
            crop = frame[y1:y2, x1:x2]

            try:
                hairnet, mask = check_ppe(crop)

                if hairnet == "Yes" and mask == "Yes":
                    status = "OK"
                    color = GREEN
                    compliant += 1
                else:
                    status = "VIOLATION"
                    color = RED
                    violations.append((number, hairnet, mask))
                    play_alarm()

                label = (
                    f"W{number} {status} | H:{hairnet.upper()} "
                    f"M:{mask.upper()}"
                )
                print(
                    f"Worker {number} | Hairnet: {hairnet} | "
                    f"Mask: {mask} | {status}"
                )

            except Exception as exc:
                errors += 1
                color = ORANGE
                label = f"W{number} AI ERROR"
                print(f"Worker {number} | AI/processing error: {exc}")

            draw_box(image, box, label, color)

            with state_lock:
                result_view = image.copy()

        summary = (
            f"Workers: {workers} | Violations: {len(violations)} | "
            f"OK: {compliant} | Errors: {errors}"
        )
        print(summary)

        if violations:
            now = datetime.now()
            save_violation_image(image, violations, now)

        with state_lock:
            status_text = summary
            result_view = image.copy()

    except requests.exceptions.ConnectionError:
        message = "Cannot connect to Ollama. Start Ollama first."
        print(message)
        with state_lock:
            status_text = message
    except Exception as exc:
        print("Analysis error:", exc)
        with state_lock:
            status_text = f"Analysis error: {exc}"
    finally:
        with state_lock:
            busy = False


# ---------------- MAIN WEBCAM LOOP ----------------

def main():
    global busy, status_text

    make_alarm_file()
    detector = create_face_detector()

    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    camera = cv2.VideoCapture(CAMERA_INDEX, backend)

    if not camera.isOpened():
        print("Camera could not open. Try CAMERA_INDEX = 1.")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("Webcam successfully started!")
    print("SPACE = capture and AI analyze")
    print("T = test alarm")
    print("Q = quit")
    print("AI model:", MODEL)
    print("Base folder:", BASE_DIR)
    print("Captures folder:", CAPTURES_DIR)
    print("Violations folder:", VIOLATIONS_DIR)

    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Camera frame unavailable.")
                break

            boxes = detect_workers(detector, frame)
            live = frame.copy()

            for number, box in enumerate(boxes, 1):
                draw_box(live, box, f"Worker {number}", CYAN)

            with state_lock:
                current_status = status_text
                current_result = (
                    None if result_view is None else result_view.copy()
                )
                is_busy = busy

            cv2.putText(
                live,
                f"Detected: {len(boxes)} | {current_status}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            cv2.imshow("Live Webcam", live)

            if current_result is not None:
                cv2.imshow("AI Results", current_result)

            key = cv2.waitKey(10) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            if key in (ord("t"), ord("T")):
                play_alarm()

            if key == ord(" ") and not is_busy:
                with state_lock:
                    if not busy:
                        busy = True
                        status_text = "Starting AI analysis..."
                        threading.Thread(
                            target=analyze,
                            args=(frame.copy(), list(boxes)),
                            daemon=True
                        ).start()

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()