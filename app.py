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

/* ===== GLOBAL BACKGROUND ===== */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
    animation: bgShift 15s ease infinite;
}

@keyframes bgShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* ===== TITLE GLOW ===== */
@keyframes neonGlow {
    0% { text-shadow: 0 0 10px #00f2fe; }
    50% { text-shadow: 0 0 30px #4facfe, 0 0 60px #00f2fe; }
    100% { text-shadow: 0 0 10px #00f2fe; }
}

.title {
    font-size: 48px;
    font-weight: bold;
    text-align: center;
    animation: neonGlow 2.5s infinite alternate, fadeDown 1.2s ease;
}

/* ===== FADE / SLIDE ===== */
@keyframes fadeDown {
    from { opacity: 0; transform: translateY(-30px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fadeUp {
    from { opacity: 0; transform: translateY(40px); }
    to { opacity: 1; transform: translateY(0); }
}

/* ===== CARD (GLASS EFFECT) ===== */
.card {
    background: rgba(255,255,255,0.08);
    backdrop-filter: blur(12px);
    padding: 20px;
    border-radius: 18px;
    margin-top: 15px;
    animation: fadeUp 0.9s ease;
    transition: all 0.4s ease;
}

.card:hover {
    transform: translateY(-6px) scale(1.01);
    box-shadow: 0 15px 40px rgba(79,172,254,0.35);
}

/* ===== BUTTONS ===== */
.stButton>button {
    background: linear-gradient(90deg, #00f2fe, #4facfe);
    color: black;
    border-radius: 30px;
    height: 52px;
    font-size: 18px;
    font-weight: bold;
    transition: all 0.35s ease;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(79,172,254,0.6); }
    70% { box-shadow: 0 0 0 18px rgba(79,172,254,0); }
    100% { box-shadow: 0 0 0 0 rgba(79,172,254,0); }
}

.stButton>button:hover {
    transform: scale(1.06);
    box-shadow: 0 12px 30px rgba(0,242,254,0.6);
}

/* ===== RADIO & INPUT SMOOTH ===== */
div[role="radiogroup"] {
    animation: fadeUp 1s ease;
}

input, textarea {
    transition: all 0.3s ease;
}

/* ===== IMAGE ANIMATION ===== */
img {
    animation: fadeUp 0.8s ease;
    border-radius: 14px;
}

/* ===== FOOTER ===== */
footer {
    animation: fadeUp 1.2s ease;
}

</style>
""", unsafe_allow_html=True)

# ===================== SAVE DIRECTORY =====================
SAVE_DIR = "saved_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# ===================== LOAD YOLO MODEL =====================
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# ===================== HEADER =====================
st.markdown('<div class="title">📷 Leogad Live Detection</div>', unsafe_allow_html=True)
st.markdown("<p style='text-align:center; animation: fadeDown 1.5s;'>Real-time AI object detection 🚀</p>", unsafe_allow_html=True)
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

        if st.button("💾 Save Result Image"):
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            save_path = f"{SAVE_DIR}/detection_{timestamp}.jpg"
            cv2.imwrite(save_path, cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR))
            st.success("Image saved successfully ✅")
            st.caption(f"📁 {save_path}")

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

            fps = 1 / (time.time() - self.prev_time + 1e-6)
            self.prev_time = time.time()

            cv2.putText(img, f"FPS: {int(fps)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

            return frame.from_ndarray(img, format="bgr24")

    RTC_CONFIGURATION = RTCConfiguration({
        "iceServers": [{"urls": ["stun:openrelay.metered.ca:80"]}]
    })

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
    "<hr><p style='text-align:center; opacity:0.8;'>✨ | Leogad AI | </p>",
    unsafe_allow_html=True
)
