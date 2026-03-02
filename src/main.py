import streamlit as st

from config.model_loader import load_model
from core.image_processing import process_image
from core.video_processing import process_video
from core.webcam_processing import process_webcam
from utils.log_history import generate_report

#  CẤU HÌNH
st.set_page_config(
    page_title="Helmet Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

#  TRẠNG THÁI BAN ĐẦU
if "report_data" not in st.session_state:
    st.session_state.report_data = []

# Tải model
model = load_model()


#  SIDEBAR
with st.sidebar:
    st.title("Settings")

    st.markdown("---")
    st.markdown("Cài đặt thông số")
    confidence_threshold = st.slider("Ngưỡng tin cậy", 0.1, 1.0, 0.5, 0.05)
    iou_threshold = st.slider("Ngưỡng IoU", 0.1, 1.0, 0.4, 0.05)

    st.markdown("---")
    st.markdown("Chú thích")
    st.markdown(
        """
    🟢: Có đội mũ bảo hiểm
    🔴: Không đội mũ bảo hiểm
    """
    )

#  GIAO DIỆN CHÍNH
st.markdown(
    """
    <h2 style="text-align:center; color: ffffff;">HỆ THỐNG PHÁT HIỆN HÀNH VI KHÔNG ĐỘI MŨ BẢO HIỂM</h2>
    <p style="text-align:center; color:gray;">Nguyễn Công Trường_22111061801</p>
    """,
    unsafe_allow_html=True,
)

source = st.radio(
    "Chọn nguồn dữ liệu:",
    ["📸 Hình ảnh", "🎥 Video", "📹 Webcam"],
    horizontal=True,
    index=0,
)

if source == "📸 Hình ảnh":
    process_image(model, confidence_threshold, iou_threshold)

elif source == "🎥 Video":
    process_video(model, confidence_threshold, iou_threshold)

elif source == "📹 Webcam":
    process_webcam(model, confidence_threshold, iou_threshold)

# Thống kê tổng quan
if st.session_state.report_data:
    st.markdown("---")
    st.subheader("Lịch sử")

    df = generate_report()
    st.dataframe(df, use_container_width=True)
