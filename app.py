import streamlit as st
from ultralytics import YOLO
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import cv2
import time
from PIL import Image
import os

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Leogad Live Detection",
    page_icon="📷",
    layout="centered"
)

# ===================== CUSTOM CSS =====================
st.markdown("""
<style>

/* ===== HIDE HUGGING FACE HEADER (VISUAL HACK) ===== */
header,
div[class*="hf"],
div[data-testid="stToolbar"],
iframe[title="streamlitApp"] + div {
    display: none !important;
}

/* Pull content upward */
.block-container {
    padding-top: 0rem !important;
    margin-top: -70px !important;
}

/* ===== YOUR ORIGINAL STYLES ===== */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}

@keyframes glow {
    0% { text-shadow: 0 0 5px #00f2fe; }
    50% { text-shadow: 0 0 20px #4facfe; }
    100% { text-shadow: 0 0 5px #00f2fe; }
}

.title {
    font-size: 48px;
    font-weight: bold;
    text-align: center;
    animation: glow 2s infinite;
}

.card {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 15px;
    margin-top: 15px;
}

.stButton>button {
    background: linear-gradient(90deg, #00f2fe, #4facfe);
    color: black;
    border-radius: 30px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ===================== SAVE DIRECTORY =====================
SAVE_DIR = "saved_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# ===================== LOAD YOLO MODEL =====================
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")  # replace with "best.pt" if you have one

model = load_model()

# ===================== HEADER =====================
st.markdown('<div class="title">📷 Leogad Live Detection</div>', unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Real-time AI object detection 🚀</p>", unsafe_allow_html=True)
st.divider()

# ===================== SIDEBAR =====================
st.sidebar.header("⚙️ Detection Settings")
conf = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25)

# ===================== INPUT METHOD =====================
option = st.radio(
    "Choose Input Method",
    ["📷 Single Image", "📤 Upload Image", "🎥 Live Video"],
    horizontal=True
)

# ===================== IMAGE DETECTION =====================
image = None

if option == "📷 Single Image":
    cam_image = st.camera_input("Take a picture")
    if cam_image:
        image = Image.open(cam_image)

elif option == "📤 Upload Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    if uploaded:
        image = Image.open(uploaded)

if image:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.image(image, caption="📸 Input Image", use_column_width=True)

    if st.button("🚀 Run Detection"):
        with st.spinner("🧠 Detecting objects..."):
            results = model(image, conf=conf)

        result_img = results[0].plot()
        st.image(result_img, caption="✅ Detection Result", use_column_width=True)

        # ===================== SAVE ANALYZED IMAGE =====================
        if st.button("💾 Save Result Image"):
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            save_path = f"{SAVE_DIR}/detection_{timestamp}.jpg"

            cv2.imwrite(
                save_path,
                cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
            )

            st.success("Image saved successfully ✅")
            st.caption(f"📁 {save_path}")

        st.subheader("📊 Detected Objects")
        if len(results[0].boxes) == 0:
            st.warning("No objects detected.")
        else:
            for box in results[0].boxes:
                st.success(f"{model.names[int(box.cls)]} ({float(box.conf):.2f})")

    st.markdown('</div>', unsafe_allow_html=True)

# ===================== LIVE VIDEO DETECTION =====================
elif option == "🎥 Live Video":

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.info("🎬 Live browser camera with YOLOv8 detection")

    class YOLOVideoProcessor(VideoProcessorBase):
        def __init__(self):
            self.prev_time = time.time()

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")

            results = model(img, conf=conf)
            img = results[0].plot()

            curr_time = time.time()
            fps = 1 / (curr_time - self.prev_time + 1e-6)
            self.prev_time = curr_time

            cv2.putText(
                img,
                f"FPS: {int(fps)}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            return frame.from_ndarray(img, format="bgr24")

    RTC_CONFIGURATION = RTCConfiguration(
        {
            "iceServers": [
                {"urls": ["stun:openrelay.metered.ca:80"]},
                {
                    "urls": ["turn:openrelay.metered.ca:80"],
                    "username": "openrelayproject",
                    "credential": "openrelayproject"
                },
                {
                    "urls": ["turn:openrelay.metered.ca:443"],
                    "username": "openrelayproject",
                    "credential": "openrelayproject"
                }
            ]
        }
    )

    webrtc_streamer(
        key="yolo-webcam",
        video_processor_factory=YOLOVideoProcessor,
        rtc_configuration=RTC_CONFIGURATION,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=False
    )

    st.markdown('</div>', unsafe_allow_html=True)

# ===================== FOOTER =====================
st.markdown(
    "<hr><p style='text-align:center;'>✨ | Leogad AI | </p>",
    unsafe_allow_html=True
)
