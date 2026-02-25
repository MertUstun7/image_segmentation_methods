import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, Form

from associated_func.business import DeepLearningMethods
from associated_func.common import create_plot_response
from deep_learning_based_segmentation.business_logic.deep_segmentation import run_deep_pipeline

deep_learning_based_segmentation_router=APIRouter()

@deep_learning_based_segmentation_router.post("/deep-detection")
async def perform_edge_detection(
        file: UploadFile = File(...),
        method: DeepLearningMethods = Form(...),

):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Edge Pipeline'ı çağır
    result = run_deep_pipeline(img_bgr, method)

    return create_plot_response(img_bgr, result, f"{method.value})")