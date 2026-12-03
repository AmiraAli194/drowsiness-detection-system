"""Drowsiness detection, simple version.

Camera -> find the face (MediaPipe) -> are the eyes closed? are we yawning? -> alarm.
Run:  python detect.py            (keys: q = quit, m = change how closed eyes are decided)
Test without a camera:  python detect.py --video some_video.mp4
"""
import os, sys, time, urllib.request
import cv2
import numpy as np
import mediapipe as mp
import onnxruntime
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------------- settings (change these if you want) ----------------
CAMERA = 0              # try 1 if the camera does not open
EAR_LIMIT = 0.10        # EAR below this = eyes closed
MAR_LIMIT = 0.6         # MAR above this = mouth wide open
WARNING_SECONDS = 0.5   # eyes closed this long -> WARNING
DANGER_SECONDS = 1.0    # eyes closed this long -> DANGER + beep
YAWN_SECONDS = 1.5      # mouth open this long = one yawn
MODES = ["EAR", "CNN", "BOTH"]   # EAR = geometry only, CNN = the model only, BOTH = both must say closed
MODE = "EAR"            # start mode (EAR, like the first version). Press m to change it.

# face landmark numbers from MediaPipe (6 points around each eye)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_CORNERS = (61, 291)
MOUTH_PAIRS = [(81, 178), (13, 14), (311, 402)]   # (upper lip, lower lip)

HERE = os.path.dirname(os.path.abspath(__file__))
FACE_MODEL = os.path.join(HERE, "face_landmarker.task")
FACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task")


# ---------------- small helper functions ----------------
def dist(a, b):
    return float(np.linalg.norm(a - b))


def eye_aspect_ratio(p):
    """EAR: how open is the eye (height / width). Small number = closed."""
    return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2 * dist(p[0], p[3]))


def mouth_aspect_ratio(face, w, h):
    """MAR: how open is the mouth (height / width). Big number = wide open."""
    pt = lambda i: np.array([face[i].x * w, face[i].y * h])
    width = dist(pt(MOUTH_CORNERS[0]), pt(MOUTH_CORNERS[1]))
    height = sum(dist(pt(a), pt(b)) for a, b in MOUTH_PAIRS)
    return height / (2 * width)


def eye_points(face, ids, w, h):
    return np.array([[face[i].x * w, face[i].y * h] for i in ids])


def prob_open(model, gray, pts):
    """Cut out the eye, shrink it to 64x64, ask the CNN: how likely is it open? (0 to 1)"""
    cx, cy = pts.mean(axis=0)
    half = (pts[:, 0].max() - pts[:, 0].min()) * 0.9
    crop = gray[max(int(cy - half), 0):int(cy + half), max(int(cx - half), 0):int(cx + half)]
    if crop.size == 0:
        return None
    x = cv2.resize(crop, (64, 64)).astype(np.float32) / 255.0
    logit = model.run(None, {"x": x[None, None]})[0][0, 0]
    return float(1 / (1 + np.exp(-logit)))          # sigmoid: logit -> probability


def eyes_closed(mode, ear, p_open):
    ear_says_closed = ear < EAR_LIMIT
    if mode == "EAR" or p_open is None:
        return ear_says_closed
    cnn_says_closed = p_open < 0.5
    return cnn_says_closed if mode == "CNN" else (ear_says_closed and cnn_says_closed)


class Timers:
    """Remembers since when the eyes / mouth are closed / open, and gives the level."""
    def __init__(self):
        self.closed_since = None
        self.mouth_since = None
        self.yawns = 0
        self.counted = False      # did we already count the current yawn?

    def update(self, now, closed, mar):
        if not closed:
            self.closed_since = None
        elif self.closed_since is None:
            self.closed_since = now
        closed_for = 0.0 if self.closed_since is None else now - self.closed_since
        if mar > MAR_LIMIT:
            if self.mouth_since is None:
                self.mouth_since = now
            if now - self.mouth_since >= YAWN_SECONDS and not self.counted:
                self.counted = True
                self.yawns += 1
        else:
            self.mouth_since, self.counted = None, False
        if closed_for >= DANGER_SECONDS:
            return "DANGER"
        if closed_for >= WARNING_SECONDS or self.counted:
            return "WARNING"
        return "ALERT"


def beep():
    try:
        import winsound                      # Windows
        winsound.Beep(1000, 300)
    except ImportError:
        print("\a", end="", flush=True)      # other systems: terminal bell


# ---------------- main program ----------------
COLORS = {"ALERT": (0, 200, 0), "WARNING": (0, 165, 255), "DANGER": (0, 0, 255), "NO FACE": (150, 150, 150)}
TEXT = {"ALERT": "NO SIGN DETECTED", "WARNING": "SIGN DETECTED", "DANGER": "DROWSY SIGN!", "NO FACE": "NO FACE"}


def main():
    global MODE
    video = sys.argv[sys.argv.index("--video") + 1] if "--video" in sys.argv else None
    cam = cv2.VideoCapture(video if video else CAMERA)
    if not cam.isOpened():
        raise SystemExit("Cannot open the camera. Close other programs using it, or set CAMERA = 1.")
    if not os.path.exists(FACE_MODEL):
        print("Downloading the face model (one time, about 4 MB)...")
        urllib.request.urlretrieve(FACE_URL, FACE_MODEL)
    face_finder = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))
    cnn = onnxruntime.InferenceSession(os.path.join(HERE, "eye_cnn.onnx"), providers=["CPUExecutionProvider"])
    timers = Timers()
    start, frames = time.time(), 0
    last_level = None

    while True:
        ok, frame = cam.read()
        if not ok:
            break
        if not video:
            frame = cv2.flip(frame, 1)                       # mirror view
        frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        now = time.time() if not video else frames / 30.0    # video file: assume 30 frames per second
        result = face_finder.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), int(now * 1000) if video else int((now - start) * 1000))

        info = ""
        if result.face_landmarks:
            face = result.face_landmarks[0]
            left, right = eye_points(face, LEFT_EYE, w, h), eye_points(face, RIGHT_EYE, w, h)
            ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2
            mar = mouth_aspect_ratio(face, w, h)
            probs = [p for p in (prob_open(cnn, gray, left), prob_open(cnn, gray, right)) if p is not None]
            p_open = float(np.mean(probs)) if probs else None
            level = timers.update(now, eyes_closed(MODE, ear, p_open), mar)
            info = f"EAR {ear:.2f}  MAR {mar:.2f}  CNN P(open) {p_open if p_open is None else round(p_open, 2)}"
        else:
            level = "NO FACE"
            timers.update(now, False, 0.0)
        if level == "DANGER":
            beep()
        if video and level != last_level:
            print(f"t={now:5.1f}s  {level}  {info}")
            last_level = level

        cv2.putText(frame, TEXT[level], (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLORS[level], 3)
        cv2.putText(frame, info, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Yawns: {timers.yawns}   Eye mode: {MODE} (m to change)", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        frames += 1
        if not os.environ.get("NO_WINDOW"):
            cv2.imshow("Drowsiness detection (q = quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                MODE = MODES[(MODES.index(MODE) + 1) % 3]

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
