import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# ===================== PAGE CONFIG =====================
st.set_page_config(
    page_title="Leogad Live Detection",
    page_icon="📷",
    layout="centered"
)

# ===================== CUSTOM CSS =====================
st.markdown("""
<style>
/* Background */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}

/* Animated title */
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

/* Card style */
.card {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 15px;
    margin-top: 15px;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(90deg, #00f2fe, #4facfe);
    color: black;
    border-radius: 30px;
    height: 50px;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.05);
    background: linear-gradient(90deg, #4facfe, #00f2fe);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141e30, #243b55);
}
</style>
""", unsafe_allow_html=True)

# ===================== LOAD MODEL =====================
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# ===================== HEADER =====================
st.markdown('<div class="title">📷 YOLOv8 Live Camera Detection</div>', unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Real-time object detection using AI 🚀</p>", unsafe_allow_html=True)
st.divider()

# ===================== SIDEBAR =====================
st.sidebar.header("⚙️ Detection Settings")
conf = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25)

# ===================== INPUT OPTION =====================
option = st.radio(
    "Choose Input Method",
    ["📷 Camera", "📤 Upload Image"],
    horizontal=True
)

image = None

# ===================== CAMERA =====================
if option == "📷 Camera":
    cam_image = st.camera_input("Take a picture")
    if cam_image:
        image = Image.open(cam_image)

# ===================== UPLOAD =====================
if option == "📤 Upload Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    if uploaded:
        image = Image.open(uploaded)

# ===================== DETECTION =====================
if image:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.image(image, caption="📸 Input Image", use_column_width=True)

    if st.button("🚀 Run Detection"):
        with st.spinner("🧠 AI is detecting objects..."):
            results = model(image, conf=conf)

        result_img = results[0].plot()
        st.image(result_img, caption="✅ Detection Result", use_column_width=True)

        st.subheader("📊 Detected Objects")
        if len(results[0].boxes) == 0:
            st.warning("No objects detected.")
        else:
            for box in results[0].boxes:
                st.success(
                    f"{model.names[int(box.cls)]} "
                    f"({float(box.conf):.2f})"
                )

    st.markdown('</div>', unsafe_allow_html=True)

else:
    st.info("📌 Use camera or upload an image to start detection.")

# ===================== FOOTER =====================
st.markdown(
    "<hr><p style='text-align:center;'>✨ Powered by YOLOv8 & Streamlit | Leogad AI</p>",
    unsafe_allow_html=True
)
