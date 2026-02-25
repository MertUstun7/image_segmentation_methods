import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, Form, Depends

from associated_func.business import EdgeMethod, ColorSpace
from associated_func.common import create_plot_response
from edge_based_segmentation.business_logic.edge_segmentation import run_edge_pipeline

edge_based_segmentation_router=APIRouter()

@edge_based_segmentation_router.post("/edge-detection")
async def perform_edge_detection(
        file: UploadFile = File(...),
        method: EdgeMethod = Form(...),
        space: ColorSpace = Form(...),
        kernel: int = Form(3),
        sensitivity: int = Form(100, description="Canny eşik değeri veya hassasiyet.")

):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Edge Pipeline'ı çağır
    result = run_edge_pipeline(img_bgr, method, space, kernel,sensitivity)

    return create_plot_response(img_bgr, result, f"{method.value} ({space.value})")