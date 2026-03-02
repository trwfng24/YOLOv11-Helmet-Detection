import cv2
import numpy as np
import streamlit as st
from PIL import Image

from utils.log_history import add_report_entry
from utils.visualization import draw_boxes


def process_image(model, confidence_threshold, iou_threshold):

    file = st.file_uploader(
        "Tải ảnh lên",
        type=["jpg", "jpeg", "png"],
        help="Chọn ảnh chứa người để phát hiện mũ bảo hiểm",
    )
    if file:
        image = Image.open(file)

        with st.expander("Kết quả nhận diện", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Ảnh gốc", use_container_width=True)

            with col2:
                with st.spinner("Đang tiến hành nhận diện..."):

                    image_array = np.array(image)
                    results = model(
                        image_array,
                        conf=confidence_threshold,
                        iou=iou_threshold,
                        verbose=False,
                    )[0]

                    image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
                    annotated_image, stats = draw_boxes(image_bgr, results)

                    stats["safety_rate"] = (
                        (stats["helmet"] / stats["total"] * 100)
                        if stats["total"] > 0
                        else 0
                    )

                    add_report_entry(stats, "Ảnh")

                    result = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)

                st.image(result, caption="Kết quả phát hiện", use_container_width=True)

        st.subheader("Kết quả thống kê")
        cols = st.columns(4)
        with cols[0]:
            st.metric("👤 Tổng đối tượng", stats["total"])
        with cols[1]:
            st.metric("🟢 Có mũ", stats["helmet"])
        with cols[2]:
            st.metric("🔴 Không mũ", stats["no_helmet"])
        with cols[3]:
            st.metric("⚠️ Tỷ lệ an toàn", f"{stats['safety_rate']:.1f}%")
