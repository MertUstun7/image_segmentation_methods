import base64
import io

import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, Form, File, HTTPException, Depends

from matplotlib import pyplot as plt
from starlette.responses import StreamingResponse

from associated_func.business import ColorSpace, ThresholdMethodName
from associated_func.common import create_plot_response
from threshold_based_segmentation.business_logic.threshold_segmentation import apply_threshold_on_channel, \
    run_segmentation_pipeline

threshold_base_router=APIRouter()

# --- 3. ANA API ENDPOINT ---
@threshold_base_router.post("/segment")
async def perform_segmentation(
        file: UploadFile = File(...),
        method: ThresholdMethodName = Form(...),
        space: ColorSpace = Form(...),
        window_size: int = Form(25),
        k_value: float = Form(0.8),
        threshold_value: int = Form(127)
):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Segmentation Pipeline'ı çağır
    result = run_segmentation_pipeline(img_bgr, method, space, window_size, k_value, threshold_value)

    return create_plot_response(img_bgr, result, f"{method.value} ({space.value})")
