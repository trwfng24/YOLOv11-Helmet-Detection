import os

import streamlit as st
from ultralytics import YOLO  # type: ignore


@st.cache_resource
def load_model():
    try:
        model_path = "../models/best.onnx"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Không tìm thấy model tại: {model_path}")
        return YOLO(model_path)
    except FileNotFoundError as e:
        st.error(f"{str(e)}")
        st.stop()
    except Exception as e:
        st.error(f"Lỗi khi tải model: {str(e)}")
        st.stop()
