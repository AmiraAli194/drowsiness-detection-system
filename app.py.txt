"""Web version of the drowsiness dashboard (camera from the browser + video test mode).

Run locally:   streamlit run app.py
Deploy: Streamlit Community Cloud, main file app.py (steps at the end of README.md).

Two ways to try it:
- Live camera: the visitor's browser sends its camera video (WebRTC) and the page
  shows the detection live.
- Test with a video file: upload a short clip and the app analyzes it frame by frame
  (same logic as detect.py --video), with the alarm timing measured in video time.

The detection logic itself is the same as detect.py (imported, not changed).
"""
import io
import tempfile
import threading
import time
import wave

import av
import cv2
import numpy as np
import streamlit as st
import mediapipe as mp
import onnxruntime
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

import detect as D

st.set_page_config(page_title="Drowsiness detection", layout="wide")
st.title("Drowsiness detection")

COLORS = {"ALERT": "#2ecc71", "WARNING": "#ffa500", "DANGER": "#ff4040", "NO FACE": "#999999"}
RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})

# performance settings: the free server is weak, so keep every frame cheap
CAMERA_CONSTRAINTS = {"video": {"width": 640, "height": 480, "frameRate": 15}, "audio": False}
DETECT_WIDTH = 320   # frames are shrunk to this width before detection
DETECT_EVERY = 2     # run the models on every 2nd frame, reuse the last result in between


@st.cache_resource
def load_cnn():
    """The eye CNN is stateless and thread-safe: load once, share."""
    return onnxruntime.InferenceSession(D.os.path.join(D.HERE, "eye_cnn.onnx"),
                                        providers=["CPUExecutionProvider"])


def make_face_finder():
    """A NEW face landmarker per caller. The VIDEO-mode landmarker keeps internal
    state (frame timestamps), so sharing one between the camera thread and the
    video analyzer can crash it - each worker gets its own."""
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=D.FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))


def beep_wav_bytes():
    """A short beep as a .wav in memory, so the browser can play the alarm sound."""
    rate = 22050
    t = np.arange(int(rate * 0.3)) / rate
    tone = (np.sin(2 * np.pi * 1000 * t) * 32767 * 0.5).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(tone.tobytes())
    return buf.getvalue()


BEEP = beep_wav_bytes()


def analyze_frame(img, face_finder, cnn, mode, timers, now, stamp_ms):
    """One BGR frame in, results out. Same math as detect.py, on a small copy for speed."""
    small = cv2.resize(img, (DETECT_WIDTH, int(img.shape[0] * DETECT_WIDTH / img.shape[1])))
    h, w = small.shape[:2]
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    result = face_finder.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), stamp_ms)
    if result.face_landmarks:
        face = result.face_landmarks[0]
        left_eye = D.eye_points(face, D.LEFT_EYE, w, h)
        right_eye = D.eye_points(face, D.RIGHT_EYE, w, h)
        ear = (D.eye_aspect_ratio(left_eye) + D.eye_aspect_ratio(right_eye)) / 2
        mar = D.mouth_aspect_ratio(face, w, h)
        probs = [p for p in (D.prob_open(cnn, gray, left_eye), D.prob_open(cnn, gray, right_eye))
                 if p is not None]
        p_open = float(np.mean(probs)) if probs else None
        closed = D.eyes_closed(mode, ear, p_open)
        level = timers.update(now, closed, mar)
        return {"level": level, "ear": ear, "mar": mar, "p_open": p_open,
                "eyes": "Closed" if closed else "Open", "yawns": timers.yawns}
    timers.update(now, False, 0.0)
    return {"level": "NO FACE", "ear": None, "mar": None, "p_open": None,
            "eyes": "-", "yawns": timers.yawns}


def draw_overlay(img, r, mode):
    """Draw the status on the frame itself, so the video shows it even if the page lags."""
    info = ""
    if r["ear"] is not None:
        p = "-" if r["p_open"] is None else round(r["p_open"], 2)
        info = f"EAR {r['ear']:.2f}  MAR {r['mar']:.2f}  CNN P(open) {p}"
    cv2.putText(img, D.TEXT[r["level"]], (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                D.COLORS[r["level"]], 3)
    cv2.putText(img, info, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, f"Yawns: {r['yawns']}   Eye mode: {mode}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


class DrowsinessProcessor(VideoProcessorBase):
    """Camera frames from the browser: detect on every 2nd frame, draw, send back."""

    def __init__(self):
        self.mode = D.MODE
        self.timers = D.Timers()
        self.face_finder = make_face_finder()
        self.cnn = load_cnn()
        self.frame_id = 0
        self.lock = threading.Lock()
        self.last = {"level": "NO FACE", "ear": None, "mar": None, "p_open": None,
                     "eyes": "-", "yawns": 0}

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)  # mirror view, like detect.py
        self.frame_id += 1
        run_models = (self.frame_id % DETECT_EVERY == 1) or self.last["level"] == "NO FACE"
        if run_models:
            r = analyze_frame(img, self.face_finder, self.cnn, self.mode,
                              self.timers, time.time(), self.frame_id * 33)
            with self.lock:
                self.last = r
        else:
            r = self.last
        disp = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])))
        return av.VideoFrame.from_ndarray(draw_overlay(disp, r, self.mode), format="bgr24")


def iter_video_results(path, mode):
    """Analyze a video file frame by frame (like detect.py --video). Yields
    (frame_number, total_frames, annotated_frame, results). Alarm timing uses
    video time, not processing time, so the thresholds mean the same as live."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    face_finder = make_face_finder()
    cnn = load_cnn()
    timers = D.Timers()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        now = idx / fps                      # video time: alarm thresholds stay exact
        r = analyze_frame(frame, face_finder, cnn, mode, timers, now, int(now * 1000))
        yield idx, total, draw_overlay(frame, r, mode), r
    cap.release()


def show_level_banner(level):
    st.markdown(
        f"<div style='padding:14px;border-radius:8px;background:{COLORS[level]};color:white;"
        f"font-size:28px;font-weight:700;text-align:center'>{D.TEXT[level]}</div>",
        unsafe_allow_html=True)


def show_metrics(r):
    c1, c2, c3 = st.columns(3)
    c1.metric("EAR", "-" if r["ear"] is None else f"{r['ear']:.2f}")
    c2.metric("MAR", "-" if r["mar"] is None else f"{r['mar']:.2f}")
    c3.metric("CNN P(open)", "-" if r["p_open"] is None else f"{r['p_open']:.2f}")
    c4, c5 = st.columns(2)
    c4.metric("Eyes", r["eyes"])
    c5.metric("Yawns", r["yawns"])


# ---------------- page ----------------
mode = st.sidebar.selectbox("Eye mode", D.MODES, index=D.MODES.index(D.MODE))
st.sidebar.caption("EAR = geometry only, CNN = the model only, BOTH = both must agree.")

tab_live, tab_video = st.tabs(["Live camera", "Test with a video file"])

with tab_live:
    ctx = webrtc_streamer(
        key="drowsiness",
        video_processor_factory=DrowsinessProcessor,
        rtc_configuration=RTC_CONFIG,
        media_stream_constraints=CAMERA_CONSTRAINTS,
        async_processing=True,   # drop stale frames instead of piling up delay
    )

    @st.fragment(run_every=0.5)
    def live_panel():
        """Refreshes the numbers twice a second. This replaces the old endless loop:
        each refresh is a separate tiny run, so nothing piles up and the page
        stays responsive."""
        if ctx is None or ctx.video_processor is None or not ctx.state.playing:
            st.info("Press START and allow the camera in the browser to begin.")
            return
        ctx.video_processor.mode = mode
        with ctx.video_processor.lock:
            r = dict(ctx.video_processor.last)
        show_level_banner(r["level"])
        show_metrics(r)
        if r["level"] == "DANGER" and st.session_state.get("live_level") != "DANGER":
            st.audio(BEEP, format="audio/wav", autoplay=True)
        st.session_state["live_level"] = r["level"]

    live_panel()

with tab_video:
    st.caption("Upload a short clip to test the detection and the alarm timing "
               "without a camera. Works like detect.py --video.")
    uploaded = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv"])
    if uploaded is not None and st.button("Analyze video"):
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(uploaded.read())
            path = f.name
        video_box = st.empty()
        level_box = st.empty()
        metrics_box = st.empty()
        progress = st.progress(0.0)
        last = None
        for idx, total, frame, r in iter_video_results(path, mode):
            last = (idx, r)
            if idx % 2 == 0 or idx == total:   # update the page on every 2nd frame
                video_box.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                channels="RGB", use_container_width=True)
                with level_box.container():
                    show_level_banner(r["level"])
                with metrics_box.container():
                    show_metrics(r)
                if total:
                    progress.progress(min(idx / total, 1.0))
        if last is not None:
            idx, r = last
            st.success(f"Done: {idx} frames analyzed. Final state: {D.TEXT[r['level']]}, "
                       f"yawns counted: {r['yawns']}.")
        else:
            st.error("Could not read any frames from that file. Try an .mp4 clip.")
