import cv2
import json
import base64
import queue
import threading
import urllib.request
import urllib.error

try:
    import winsound  # sirf Windows par
except ImportError:
    winsound = None

from pathlib import Path
from datetime import datetime

# Project folder
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"

# Ollama Vision Model
MODEL_NAME = "qwen2.5vl:3b"
OLLAMA_URL = "http://localhost:11434/api/generate"
WINDOW = "Automatic AI Dataset Capture"

# Violation par yeh sound bajegi (script ke folder mein ya us se ek upar wale folder mein)
ALARM_FILE = "alarm.wav"

# Automatically create folders
FOLDERS = [
    "hairnet_yes",
    "hairnet_no",
    "hairnet_unclear",
    "mask_yes",
    "mask_no",
    "mask_unclear",
    "failed"
]

for folder in FOLDERS:
    (DATASET_DIR / folder).mkdir(parents=True, exist_ok=True)

PROMPT = """Look at the person in this photo and check two things.

hairnet:
YES = a hairnet or disposable hair cover is on the head.
NO = the head is visible and has no hairnet (bare hair, bald head, normal cap).
UNCLEAR = the top of the head is not visible.

mask:
YES = a face mask covers BOTH the nose and the mouth.
NO = no mask, or the nose or mouth is uncovered (mask on chin or in hand).
UNCLEAR = the face is not visible.
"""

# Model sirf in values mein hi jawab de sakta hai
CHOICES = {"type": "string", "enum": ["YES", "NO", "UNCLEAR"]}
SCHEMA = {
    "type": "object",
    "properties": {"hairnet": CHOICES, "mask": CHOICES},
    "required": ["hairnet", "mask"]
}


def call_ollama(payload):
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.loads(response.read().decode("utf-8"))


def load_model():
    # Model pehle se load karo taake pehli photo par zyada wait na ho
    try:
        call_ollama({"model": MODEL_NAME, "keep_alive": "30m"})
        print("AI model ready.")
    except Exception as error:
        print("WARNING: Model load nahi hua:", error)


def analyze_image(frame):
    # Bari image ko chota karo, analysis tez hota hai
    height, width = frame.shape[:2]
    if width > 768:
        frame = cv2.resize(frame, (768, int(height * 768 / width)))

    success, buffer = cv2.imencode(".jpg", frame)
    if not success:
        raise Exception("Image encoding failed")

    result = call_ollama({
        "model": MODEL_NAME,
        "prompt": PROMPT,
        "images": [base64.b64encode(buffer.tobytes()).decode("utf-8")],
        "stream": False,
        "format": SCHEMA,
        "options": {"temperature": 0},
        "keep_alive": "30m"
    })

    answer = json.loads(result.get("response", ""))

    values = []
    for item in ["hairnet", "mask"]:
        value = str(answer.get(item, "UNCLEAR")).upper()
        values.append(value if value in ["YES", "NO"] else "UNCLEAR")

    return values


def save_image(frame, category, timestamp):
    image_path = DATASET_DIR / category / f"{category}_{timestamp}.jpg"

    # imencode + write_bytes: Urdu/special naam wale folder mein bhi save hota hai
    success, buffer = cv2.imencode(".jpg", frame)
    if not success:
        raise Exception("Image save failed: " + str(image_path))

    image_path.write_bytes(buffer.tobytes())
    print("SAVED:", image_path)


def find_alarm():
    for folder in (BASE_DIR, BASE_DIR.parent):
        path = folder / ALARM_FILE
        if path.exists():
            return path
    return None


def play_alarm():
    if winsound is None:
        print("\a")
        return
    alarm = find_alarm()
    try:
        if alarm:
            winsound.PlaySound(str(alarm), winsound.SND_FILENAME | winsound.SND_ASYNC)
        else:
            winsound.Beep(1000, 800)
    except Exception as error:
        print("Sound error:", error)


def worker(frame, timestamp, results):
    # Background mein chalta hai taake camera window freeze na ho
    try:
        hairnet, mask = analyze_image(frame)
        print("Hairnet:", hairnet, "| Mask:", mask)

        save_image(frame, "hairnet_" + hairnet.lower(), timestamp)
        save_image(frame, "mask_" + mask.lower(), timestamp)

        # Violation: mask nahi ya hairnet nahi
        if hairnet == "NO" or mask == "NO":
            print("VIOLATION!")
            play_alarm()
            results.put(f"VIOLATION! Hairnet: {hairnet} | Mask: {mask}")
        else:
            results.put(f"OK. Hairnet: {hairnet} | Mask: {mask}")

    except Exception as error:
        print("ERROR:", error)
        if isinstance(error, urllib.error.HTTPError):
            print(error.read().decode("utf-8", errors="replace"))

        # AI fail ho to bhi photo zaya na ho
        try:
            save_image(frame, "failed", timestamp)
            results.put("AI failed: photo 'failed' folder mein")
        except Exception as save_error:
            print("ERROR:", save_error)
            results.put("ERROR: photo save nahi hui")


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Webcam start nahi ho raha!")
        return

    print("Webcam successfully started!")
    print("SPACE = AI Analyze and Save")
    print("Q = Quit")

    threading.Thread(target=load_model, daemon=True).start()

    results = queue.Queue()
    busy = False
    status_message = "Press SPACE to analyze"

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Camera frame nahi mil raha!")
            break

        if not results.empty():
            status_message = results.get()
            busy = False

        display = frame.copy()
        cv2.putText(display, "SPACE: AI ANALYZE | Q: QUIT", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(display, status_message, (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow(WINDOW, display)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q")):
            print("Webcam closed.")
            break

        if key == 32 and not busy:
            busy = True
            status_message = "Photo li gayi. AI analyzing..."
            print("\nAnalyzing image with Ollama AI...")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            threading.Thread(
                target=worker,
                args=(frame.copy(), timestamp, results),
                daemon=True
            ).start()

    # Q dabane par chal raha analysis poora hone do, warna photo kho jayegi
    if busy:
        print("Aakhri photo save ho rahi hai, wait karein...")
        results.get()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()