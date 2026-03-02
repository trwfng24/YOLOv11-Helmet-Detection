import cv2
import numpy as np
import streamlit as st

from utils.log_history import add_report_entry
from utils.visualization import draw_boxes


def process_webcam(model, confidence_threshold, iou_threshold, camera_index=0):

    st.markdown("### Phát hiện theo thời gian thực từ Webcam")

    start_button = st.button("▶️ Bắt đầu", type="primary", use_container_width=True)
    stop_button = st.button("⏹️ Dừng", type="secondary", use_container_width=True)

    if "webcam_running" not in st.session_state:
        st.session_state.webcam_running = False
    if "webcam_stats" not in st.session_state:
        st.session_state.webcam_stats = None

    if start_button:
        st.session_state.webcam_running = True
        st.session_state.webcam_stats = {
            "helmet_counts": [],
            "no_helmet_counts": [],
            "frames": 0,
        }

    if stop_button:
        st.session_state.webcam_running = False

        if (
            st.session_state.webcam_stats
            and st.session_state.webcam_stats["frames"] > 0
        ):
            frames = st.session_state.webcam_stats["frames"]

            median_helmet = (
                int(np.median(st.session_state.webcam_stats["helmet_counts"]))
                if st.session_state.webcam_stats["helmet_counts"]
                else 0
            )
            median_no_helmet = (
                int(np.median(st.session_state.webcam_stats["no_helmet_counts"]))
                if st.session_state.webcam_stats["no_helmet_counts"]
                else 0
            )
            median_total = median_helmet + median_no_helmet

            if median_total > 0:
                safety_rate = median_helmet / median_total * 100
                add_report_entry(
                    {
                        "total": median_total,
                        "helmet": median_helmet,
                        "no_helmet": median_no_helmet,
                        "safety_rate": safety_rate,
                    },
                    "Webcam",
                )
                st.success(f"Đã lưu thống kê webcam (từ {frames} frames)")
            st.session_state.webcam_stats = None
        st.info("Đã dừng webcam")

    if st.session_state.webcam_running:
        with st.expander("Kết quả nhận diện", expanded=True):
            stframe = st.empty()

            cap = cv2.VideoCapture(camera_index)

            if not cap.isOpened():
                st.error(
                    f"Không thể mở camera {camera_index}. Vui lòng kiểm tra kết nối."
                )
                st.session_state.webcam_running = False
            else:
                while st.session_state.webcam_running:
                    ret, frame = cap.read()

                    if not ret:
                        st.error("Không thể đọc frame từ webcam")
                        break

                    frame = cv2.flip(frame, 1)

                    results = model(
                        frame,
                        conf=confidence_threshold,
                        iou=iou_threshold,
                        verbose=False,
                    )[0]

                    annotated_frame, frame_stats = draw_boxes(frame, results)

                    if st.session_state.webcam_stats is not None:
                        st.session_state.webcam_stats["helmet_counts"].append(
                            frame_stats["helmet"]
                        )
                        st.session_state.webcam_stats["no_helmet_counts"].append(
                            frame_stats["no_helmet"]
                        )
                        st.session_state.webcam_stats["frames"] += 1

                    display_frame = cv2.resize(annotated_frame, (1080, 600))
                    stframe.image(
                        display_frame, channels="BGR", use_container_width=True
                    )

                    if not st.session_state.webcam_running:
                        break

                cap.release()
