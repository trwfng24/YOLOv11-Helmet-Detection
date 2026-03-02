import os
import tempfile
from datetime import datetime

import cv2
import numpy as np
import streamlit as st

from utils.log_history import add_report_entry
from utils.visualization import draw_boxes


def process_video(model, confidence_threshold, iou_threshold, skip_frames=3):
    file = st.file_uploader(
        "Tải video lên",
        type=["mp4", "mov", "avi"],
        help="Chọn video để phân tích theo thời gian thực",
    )

    if not file:
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tfile:
        tfile.write(file.read())
        video_path = tfile.name

    try:

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            st.error("Không mở được video. Vui lòng kiểm tra file.")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        with st.expander("Kết quả nhận diện", expanded=True):
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Video gốc**")
                stframe_original = st.empty()

            with col2:
                st.markdown("**Kết quả phát hiện**")
                stframe_result = st.empty()

            progress_bar = st.progress(0)
            status_text = st.empty()
            status_text.info(f"Đang xử lý video ({total_frames} frames)...")

            stats = {
                "processed_frames": 0,
                "helmet_counts": [],
                "no_helmet_counts": [],
                "start_time": datetime.now(),
            }

            frame_count = 0
            annotated_frame = None

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1

                if frame_count % skip_frames == 0:

                    original_frame = frame.copy()

                    results = model(
                        frame,
                        verbose=False,
                        conf=confidence_threshold,
                        iou=iou_threshold,
                    )[0]
                    annotated_frame, frame_stats = draw_boxes(frame.copy(), results)

                    stats["helmet_counts"].append(frame_stats["helmet"])
                    stats["no_helmet_counts"].append(frame_stats["no_helmet"])
                    stats["processed_frames"] += 1

                    stframe_original.image(
                        original_frame, channels="BGR", use_container_width=True
                    )
                    stframe_result.image(
                        annotated_frame, channels="BGR", use_container_width=True
                    )

                progress_bar.progress(frame_count / total_frames)
                status_text.info(
                    f"Đang xử lý... {frame_count / total_frames * 100:.1f}% hoàn thành"
                )

            cap.release()
            stats["processing_time"] = datetime.now() - stats["start_time"]
            status_text.success(
                f"Thời gian xử lý: {stats['processing_time'].seconds} giây"
            )

        median_helmet = (
            int(np.median(stats["helmet_counts"])) if stats["helmet_counts"] else 0
        )
        median_no_helmet = (
            int(np.median(stats["no_helmet_counts"]))
            if stats["no_helmet_counts"]
            else 0
        )

        median_total = median_helmet + median_no_helmet
        safety_rate = (median_helmet / median_total * 100) if median_total > 0 else 0

        st.subheader("Kết quả thống kê")
        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric("👤 Tổng đối tượng", f"{median_total}")
        with col2:
            st.metric("🟢 Có mũ", f"{median_helmet}")
        with col3:
            st.metric("🔴 Không mũ", f"{median_no_helmet}")
        with col4:
            st.metric("⚠️ Tỷ lệ an toàn", f"{safety_rate:.2f}%")
        with col5:
            st.metric("🎞️ Frame đã xử lý", f"{stats['processed_frames']}")

        add_report_entry(
            {
                "total": median_total,
                "helmet": median_helmet,
                "no_helmet": median_no_helmet,
                "safety_rate": safety_rate,
                "frames": stats["processed_frames"],
            },
            "Video",
        )

    finally:
        if os.path.exists(video_path):
            os.remove(video_path)
