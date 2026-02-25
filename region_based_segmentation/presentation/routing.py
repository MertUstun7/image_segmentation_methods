import json
import cv2
import numpy as np
from fastapi import UploadFile, APIRouter, File, Form

from associated_func.business import RegionMethods, ColorSpace
from associated_func.common import create_plot_response
from region_based_segmentation.business_logic.region_segmentation import run_region_pipeline

region_based_segmentation_router=APIRouter()
@region_based_segmentation_router.post("/region-segmentation")
async def perform_region_segmentation(
    file: UploadFile = File(...),
    method: RegionMethods = Form(...),
    space: ColorSpace = Form(...),
    seeds_json: str = Form("[]"),
    tolerance: int = Form(20),
    connectivity: int = Form(4),
    merge_thresh: int = Form(15),
    fixed_range: str = Form("true"),
    alpha: float = Form(0.35),
    rpe_iters: int = Form(1),
    max_depth: int = Form(10)
):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # Convert string to boolean
    fixed_range_bool = fixed_range.lower() in ('true', '1', 'yes')

    try:
        seeds_list = json.loads(seeds_json)
        if not seeds_list and method == RegionMethods.region_growing:
            h, w = img_bgr.shape[:2]
            seeds_list = [[w // 2, h // 2]]
    except:
        h, w = img_bgr.shape[:2]
        seeds_list = [[w // 2, h // 2]]

    # Pipeline'a parametreleri gönder
    result = run_region_pipeline(img_bgr, connectivity, method, seeds_list, tolerance, space, merge_thresh, fixed_range_bool, alpha, rpe_iters, max_depth)

    return create_plot_response(img_bgr, result, f"{method.value} ({space.value})")