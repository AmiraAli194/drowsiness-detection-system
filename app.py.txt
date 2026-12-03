"""Web version of the drowsiness dashboard (the camera works from the browser).

Run locally:   streamlit run app.py
Deploy: upload this folder to GitHub and connect it to Streamlit Community Cloud
(steps at the end of README.md).

The detection logic itself is the same as detect.py (imported, not changed).
Only the camera is different: instead of the laptop camera on your device,
the video comes from the browser of whoever opens the page (WebRTC).
"""
import io
import threading
import time
import wave

import av
import base64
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
st.title("Drowsiness detection (browser camera)")

COLORS = {"ALERT": "#2ecc71", "WARNING": "#ffa500", "DANGER": "#ff4040", "NO FACE": "#999999"}
RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})


@st.cache_resource
def load_models():
    """Load the face landmarker and the eye CNN once (shared by all visitors)."""
    face_finder = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=D.FACE_MODEL),
        running_mode=vision.RunningMode.VIDEO, num_faces=1))
    cnn = onnxruntime.InferenceSession(D.os.path.join(D.HERE, "eye_cnn.onnx"),
                                       providers=["CPUExecutionProvider"])
    return face_finder, cnn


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
BEEP_B64 = base64.b64encode(BEEP).decode()
face_finder, cnn = load_models()


class DrowsinessProcessor(VideoProcessorBase):
    """Receives each frame from the browser camera, runs detection, returns the frame
    with the status text drawn on it (same idea as detect.py)."""

    def __init__(self):
        self.mode = D.MODE
        self.timers = D.Timers()
        self.frame_id = 0
        self.lock = threading.Lock()
        self.level = "NO FACE"
        self.ear = self.mar = self.p_open = None
        self.eyes = "-"
        self.yawns = 0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)  # mirror view, like detect.py
        img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])))
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # VIDEO mode needs increasing timestamps; 33 ms per frame (~30 fps)
        self.frame_id += 1
        stamp = self.frame_id * 33
        result = face_finder.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), stamp)

        now = time.time()
        ear = mar = p_open = None
        eyes = "-"
        if result.face_landmarks:
            face = result.face_landmarks[0]
            left_eye, right_eye = D.eye_points(face, D.LEFT_EYE, w, h), D.eye_points(face, D.RIGHT_EYE, w, h)
            ear = (D.eye_aspect_ratio(left_eye) + D.eye_aspect_ratio(right_eye)) / 2
            mar = D.mouth_aspect_ratio(face, w, h)
            probs = [p for p in (D.prob_open(cnn, gray, left_eye), D.prob_open(cnn, gray, right_eye))
                     if p is not None]
            p_open = float(np.mean(probs)) if probs else None
            closed = D.eyes_closed(self.mode, ear, p_open)
            level = self.timers.update(now, closed, mar)
            eyes = "Closed" if closed else "Open"
        else:
            level = "NO FACE"
            self.timers.update(now, False, 0.0)

        with self.lock:
            self.level, self.ear, self.mar, self.p_open = level, ear, mar, p_open
            self.eyes, self.yawns = eyes, self.timers.yawns

        cv2.putText(img, D.TEXT[level], (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, D.COLORS[level], 3)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


mode = st.sidebar.selectbox("Eye mode", D.MODES, index=D.MODES.index(D.MODE))
st.sidebar.caption("EAR = geometry only, CNN = the model only, BOTH = both must agree.")

ctx = webrtc_streamer(
    key="drowsiness",
    video_processor_factory=DrowsinessProcessor,
    rtc_configuration=RTC_CONFIG,
    media_stream_constraints={"video": True, "audio": False},
)

left, right = st.columns([3, 2])
level_box = right.empty()
c1, c2, c3 = right.columns(3)
ear_box, mar_box, cnn_box = c1.empty(), c2.empty(), c3.empty()
c4, c5 = right.columns(2)
eyes_box, yawn_box = c4.empty(), c5.empty()
alarm_box = st.empty()

if ctx is not None and ctx.video_processor:
    ctx.video_processor.mode = mode
    last_level = None
    alarm_count = 0
    while ctx.state.playing:
        with ctx.video_processor.lock:
            level = ctx.video_processor.level
            ear, mar, p_open = ctx.video_processor.ear, ctx.video_processor.mar, ctx.video_processor.p_open
            eyes, yawns = ctx.video_processor.eyes, ctx.video_processor.yawns
        level_box.markdown(
            f"<div style='padding:14px;border-radius:8px;background:{COLORS[level]};color:white;"
            f"font-size:28px;font-weight:700;text-align:center'>{D.TEXT[level]}</div>",
            unsafe_allow_html=True)
        ear_box.metric("EAR", "-" if ear is None else f"{ear:.2f}")
        mar_box.metric("MAR", "-" if mar is None else f"{mar:.2f}")
        cnn_box.metric("CNN P(open)", "-" if p_open is None else f"{p_open:.2f}")
        eyes_box.metric("Eyes", eyes)
        yawn_box.metric("Yawns", yawns)
        if level == "DANGER" and last_level != "DANGER":
            # the counter makes each alarm's HTML unique: replaying identical content
            # in one run raises StreamlitDuplicateElementId
            alarm_count += 1
            alarm_box.markdown(
                f'<audio autoplay src="data:audio/wav;base64,{BEEP_B64}"></audio><!-- {alarm_count} -->',
                unsafe_allow_html=True)
        if level != "DANGER":
            alarm_box.empty()
        last_level = level
        time.sleep(0.2)
else:
    st.info("Press START and allow the camera in the browser to begin.")
    st.stop()
