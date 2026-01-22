import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Page config
st.set_page_config(
    page_title="Leogad Live Detection",
    page_icon="📷",
    layout="centered"
)

# Load model once
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# Header
st.markdown("<h1 style='text-align:center;'>📷 YOLOv8 Live Camera Detection</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Use camera or upload an image</p>", unsafe_allow_html=True)
st.divider()

# Sidebar settings
st.sidebar.header("⚙️ Detection Settings")
conf = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.25)

# Choose input method
option = st.radio("Choose Input Method", ["📷 Camera", "📤 Upload Image"])

image = None

# 📷 Camera input
if option == "📷 Camera":
    cam_image = st.camera_input("Take a picture")
    if cam_image:
        image = Image.open(cam_image)

# 📤 Upload image
if option == "📤 Upload Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])
    if uploaded:
        image = Image.open(uploaded)

# Run detection
if image:
    st.image(image, caption="Input Image", use_column_width=True)

    if st.button("🚀 Run Detection"):
        with st.spinner("Detecting..."):
            results = model(image, conf=conf)

        # Show result image
        result_img = results[0].plot()
        st.image(result_img, caption="Detection Result", use_column_width=True)

        # Show detections
        st.subheader("📊 Detections")
        if len(results[0].boxes) == 0:
            st.warning("No objects detected.")
        else:
            for box in results[0].boxes:
                st.write(
                    f"• **{model.names[int(box.cls)]}** "
                    f"({float(box.conf):.2f})"
                )

else:
    st.info("Use camera or upload an image to start detection.")

# Footer
st.markdown(
    "<hr><p style='text-align:center;'>YOLO • Streamlit Live Camera</p>",
    unsafe_allow_html=True
)
