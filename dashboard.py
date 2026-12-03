"""Dashboard for drowsiness_simple (Streamlit).

Put this file next to detect.py and run:   streamlit run dashboard.py
All detection logic is imported from detect.py (nothing is changed there); this file only shows it.
Test without a camera: type a video file name in the sidebar (Source), for example  test.mp4
"""
import os, time, urllib.request
import cv2
import numpy as np
import streamlit as st
import mediapipe as mp
import onnxruntime
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import detect as D

st.set_page_config(page_title="Drowsiness dashboard", layout="wide")
st.title("Drowsiness dashboard")

COLORS = {"ALERT": "#2ecc71", "WARNING": "#ffa500", "DANGER": "#ff4040", "NO FACE": "#999999"}

# sidebar: eye mode, source (camera number or video file), run switch
mode = st.sidebar.selectbox("Eye mode", D.MODES, index=D.MODES.index(D.MODE))
source = st.sidebar.text_input("Source (camera number or video file)", "0")
run = st.sidebar.toggle("Run", value=False)

# places on the page that we fill in on every frame
left, right = st.columns([3, 2])
video_box = left.empty()
level_box = right.empty()
c1, c2, c3 = right.columns(3)
ear_box, mar_box, cnn_box = c1.empty(), c2.empty(), c3.empty()
c4, c5 = right.columns(2)
eyes_box, yawn_box = c4.empty(), c5.empty()

hint = st.empty()
if not run:
    hint.info("Turn on 'Run' in the sidebar to start.")
    st.stop()
hint.empty()

# load the models once
if not os.path.exists(D.FACE_MODEL):
    urllib.request.urlretrieve(D.FACE_URL, D.FACE_MODEL)
cnn = onnxruntime.InferenceSession(os.path.join(D.HERE, "eye_cnn.onnx"), providers=["CPUExecutionProvider"])
face_finder = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=D.FACE_MODEL),
    running_mode=vision.RunningMode.VIDEO, num_faces=1))

is_video = not source.strip().isdigit()
cam = cv2.VideoCapture(source.strip() if is_video else int(source.strip()))
if not cam.isOpened():
    st.error("Cannot open the source. Close other programs using the camera, or try camera number 1.")
    st.stop()

timers = D.Timers()
frames, start = 0, time.time()

while True:
    ok, frame = cam.read()
    if not ok:
        break
    if not is_video:
        frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (640, int(frame.shape[0] * 640 / frame.shape[1])))
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    now = frames / 30.0 if is_video else time.time()
    stamp = int(now * 1000) if is_video else int((now - start) * 1000)
    result = face_finder.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), stamp)

    if result.face_landmarks:
        face = result.face_landmarks[0]
        left_eye, right_eye = D.eye_points(face, D.LEFT_EYE, w, h), D.eye_points(face, D.RIGHT_EYE, w, h)
        ear = (D.eye_aspect_ratio(left_eye) + D.eye_aspect_ratio(right_eye)) / 2
        mar = D.mouth_aspect_ratio(face, w, h)
        probs = [p for p in (D.prob_open(cnn, gray, left_eye), D.prob_open(cnn, gray, right_eye)) if p is not None]
        p_open = float(np.mean(probs)) if probs else None
        closed = D.eyes_closed(mode, ear, p_open)
        level = timers.update(now, closed, mar)
        ear_box.metric("EAR", f"{ear:.2f}")
        mar_box.metric("MAR", f"{mar:.2f}")
        cnn_box.metric("CNN P(open)", "-" if p_open is None else f"{p_open:.2f}")
        eyes_box.metric("Eyes", "Closed" if closed else "Open")
    else:
        level = "NO FACE"
        timers.update(now, False, 0.0)
    yawn_box.metric("Yawns", timers.yawns)

    level_box.markdown(f"<div style='padding:14px;border-radius:8px;background:{COLORS[level]};color:white;"
                       f"font-size:28px;font-weight:700;text-align:center'>{D.TEXT[level]}</div>", unsafe_allow_html=True)
    if level == "DANGER":
        D.beep()
    cv2.putText(frame, D.TEXT[level], (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, D.COLORS[level], 3)
    video_box.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
    frames += 1

cam.release()
