import streamlit as st
from ultralytics import YOLO
import cv2
import tempfile
import os
from PIL import Image
import numpy as np

st.set_page_config(page_title="Follicle Detection App", page_icon="🩺", layout="wide")

st.title("🩺 AI-Powered Follicle Detection & Measurement")
st.write("Upload an image or video to detect and measure mature follicles (18–20mm).")

# Load YOLOv8 model
MODEL_PATH = "best.pt"  # update path if stored elsewhere
model = YOLO(MODEL_PATH)

# Sidebar controls
st.sidebar.header("⚙️ Settings")
conf = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5, 0.05)

# Upload section
option = st.radio("Select Input Type:", ("Image", "Video"))

if option == "Image":
    uploaded_image = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    if uploaded_image is not None:
        image = Image.open(uploaded_image)
        img_array = np.array(image)

        st.image(image, caption="Uploaded Image", use_container_width=True)

        with st.spinner("Detecting follicles..."):
            results = model.predict(source=img_array, conf=conf, save=False)

        for r in results:
            img_array = r.plot()  # draw detections on image

        st.image(img_array, caption="Detected Follicles", use_container_width=True)

elif option == "Video":
    uploaded_video = st.file_uploader("Upload Video", type=["mp4", "avi", "mov"])
    if uploaded_video is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        video_path = tfile.name

        st.video(video_path)
        st.info("Processing video... please wait ⏳")

        cap = cv2.VideoCapture(video_path)
        out_vid = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(out_vid.name, fourcc, fps, (w, h))

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = model.predict(source=frame, conf=conf, save=False)
            for r in results:
                frame = r.plot()
            out.write(frame)

        cap.release()
        out.release()
        st.success("✅ Detection Complete! Download or preview below.")
        st.video(out_vid.name)
        st.download_button("⬇️ Download Processed Video", open(out_vid.name, "rb"), file_name="follicle_detected.mp4")

else:
    st.warning("Please upload an image or video file.")

st.markdown("---")
st.caption("Built by Vaishnavi 💜 | Powered by YOLOv8 & Streamlit")
