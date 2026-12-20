import cv2
import requests
import base64
import json
import os
import re
import winsound
from datetime import datetime

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5vl:3b"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIOLATIONS_DIR = os.path.join(BASE_DIR, "violations")
LOG_FILE = os.path.join(VIOLATIONS_DIR, "violation_log.txt")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
LAST_FRAME = os.path.join(BASE_DIR, "last_frame.jpg")

os.makedirs(VIOLATIONS_DIR, exist_ok=True)
for _folder in ("mask_yes_hairnet_yes", "mask_yes_hairnet_no",
                "mask_no_hairnet_yes", "mask_no_hairnet_no", "unclear",
                "mask_yes", "mask_no", "hairnet_yes", "hairnet_no"):
    os.makedirs(os.path.join(DATASET_DIR, _folder), exist_ok=True)

CHOICE = {"type": "string", "enum": ["Yes", "No", "Not visible"]}
SCHEMA = {
    "type": "object",
    "properties": {
        "person_visible": {"type": "boolean"},
        "hairnet": CHOICE,
        "mask": CHOICE,
        "description": {"type": "string"}
    },
    "required": ["person_visible", "hairnet", "mask", "description"]
}


def play_alarm():
    try:
        for _ in range(3):
            winsound.PlaySound("SystemHand", winsound.SND_ALIAS)
        print("Audio alarm played.")
    except Exception as alarm_error:
        print("Alarm error:", alarm_error)


def analyze_frame(frame):

    cv2.imwrite(LAST_FRAME, frame)

    success, buffer = cv2.imencode(".jpg", frame)

    if not success:
        print("Image encoding failed.")
        return

    image_base64 = base64.b64encode(buffer.tobytes()).decode("utf-8")

    prompt = """
    Look at the person in this photo and check two things.

    hairnet:
    "Yes" = a thin hairnet or disposable hair cover is on the head (any colour).
    "No" = you can see the person's hair or head and there is no hairnet on it.
    A normal cap or hat is also "No".
    "Not visible" = ONLY when the head is cut off by the edge of the photo.
    If you can see hair or the top of the head, answer "No", never "Not visible".

    mask:
    "Yes" = a real fabric or surgical mask is worn and covers BOTH the nose
    and the mouth. A mask can be any colour, including black. It has a clear
    edge across the nose bridge or cheeks and straps over the ears.
    A beard, a moustache, dark skin, a shadow or a dark jacket is NOT a mask.
    If you can see the mouth, the lips, the nose, or only facial hair,
    answer "No".
    "No" = no mask, or the nose or mouth is uncovered
    (mask under the nose, on the chin or in the hand).
    "Not visible" = ONLY when the face is not in the photo.

    person_visible: true when a real person is in the photo,
    false when nobody is there.

    If a person is in the photo but has no hairnet or no mask on, the answer
    for that item is "No". Do not use "Not visible" for that.

    First look at the lower face: is there a mask, or only skin and beard?
    Give the answers first, then one short sentence of what you see.
    """

    try:

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                        "images": [image_base64]
                    }
                ],
                "stream": False,
                "format": SCHEMA,
                "options": {"temperature": 0}
            },
            timeout=600
        )

        response.raise_for_status()

        answer = response.json()["message"]["content"]

        match = re.search(r"\{.*\}", answer, re.S)

        if not match:
            print("AI did not return valid JSON:")
            print(answer)
            return

        data = json.loads(match.group())

        hairnet = str(data.get("hairnet", "Not visible")).strip().lower()
        mask = str(data.get("mask", "Not visible")).strip().lower()
        reason = str(data.get("description", "Not provided"))

        person_visible = data.get("person_visible", True)

        if hairnet not in ["yes", "no"]:
            hairnet = "not visible"

        if mask not in ["yes", "no"]:
            mask = "not visible"

        if person_visible is not False:
            if hairnet == "not visible":
                hairnet = "no"
            if mask == "not visible":
                mask = "no"

        if hairnet == "no" or mask == "no":
            status = "VIOLATION"
        elif hairnet == "yes" and mask == "yes":
            status = "COMPLIANT"
        else:
            status = "UNCERTAIN"

        print("\n========== AI RESULT ==========")
        print("Hairnet:", hairnet)
        print("Mask:", mask)
        print("Compliance:", status)
        print("Description:", reason)

        data_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        if mask == "not visible" or hairnet == "not visible":
            category = "unclear"
        else:
            category = "mask_" + mask + "_hairnet_" + hairnet

        folders_to_save = [category]

        if mask != "not visible":
            folders_to_save.append("mask_" + mask)

        if hairnet != "not visible":
            folders_to_save.append("hairnet_" + hairnet)

        for folder_name in folders_to_save:

            data_path = os.path.join(
                DATASET_DIR,
                folder_name,
                f"{folder_name}_{data_stamp}.jpg"
            )

            if cv2.imwrite(data_path, frame):
                print("Dataset image saved:", data_path)
            else:
                print("ERROR: Dataset image could not be saved:", data_path)

        if status == "VIOLATION":

            print("\nWARNING! PPE VIOLATION DETECTED!")

            now = datetime.now()
            timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
            readable_time = now.strftime("%Y-%m-%d %H:%M:%S")

            filename = os.path.join(
                VIOLATIONS_DIR,
                f"violation_{timestamp}.jpg"
            )

            if cv2.imwrite(filename, frame):
                print("Evidence image saved:", filename)
            else:
                print("ERROR: Evidence image could not be saved.")

            play_alarm()

            try:
                with open(LOG_FILE, "a", encoding="utf-8") as file:
                    file.write(
                        f"Date/Time: {readable_time} | "
                        f"Hairnet: {hairnet} | "
                        f"Mask: {mask} | "
                        f"Status: {status} | "
                        f"Reason: {reason} | "
                        f"Image: {filename}\n"
                    )
                print("Violation date/time log saved:", LOG_FILE)

            except Exception as log_error:
                print("Log saving error:", log_error)

        elif status == "COMPLIANT":

            print("Worker is PPE compliant.")

        else:

            if hairnet == "not visible":
                print("UNCERTAIN: Hairnet saaf nazar nahi aa raha.")
            if mask == "not visible":
                print("UNCERTAIN: Mask saaf nazar nahi aa raha.")
            print("No violation alarm or evidence saved.")

        print("================================")

    except requests.exceptions.RequestException as error:
        print("Ollama connection error:", error)

    except (ValueError, KeyError, TypeError) as error:
        print("AI response processing error:", error)

    except Exception as error:
        print("Unexpected error:", error)


camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("Camera could not open!")
    raise SystemExit

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("\nWebcam opened successfully!")
print("NEW VERSION:", os.path.abspath(__file__))
print("SPACE = Analyze worker")
print("T = Test alarm")
print("Q = Quit application")

while True:

    ret, frame = camera.read()

    if not ret:
        print("Camera frame unavailable.")
        break

    cv2.imshow("Local AI PPE Monitoring", frame)

    key = cv2.waitKey(1) & 0xFF

    if key in (ord("q"), ord("Q")):
        break

    elif key in (ord("t"), ord("T")):
        play_alarm()

    elif key == 32:
        print("\nAnalyzing with Local Qwen LLM...")
        analyze_frame(frame)

camera.release()
cv2.destroyAllWindows()

print("\nPPE Monitoring stopped.")
