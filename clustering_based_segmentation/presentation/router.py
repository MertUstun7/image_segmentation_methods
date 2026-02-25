import cv2
import numpy as np
from fastapi import APIRouter, UploadFile, File, Form, Depends

from associated_func.business import ClusteringMethods,  ColorSpace
from associated_func.common import create_plot_response
from clustering_based_segmentation.business_logic.clustering_segmentation import run_clustering_pipeline

clustering_based_segmentation_router = APIRouter()

@clustering_based_segmentation_router.post("/clustering-segmentation")
async def perform_clustering(
    file: UploadFile = File(...),
    method: ClusteringMethods = Form(...),
    space: ColorSpace = Form(...),
    cluster_k: int = Form(8),
    segment_num: int = Form(200),
    sp: int = Form(20),
    sr: int = Form(40),
):
    # 1. Dosyayı Oku
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # 2. Pipeline Çalıştır
    result = run_clustering_pipeline(img_bgr=img_bgr, method=method, space=space, k=cluster_k,segment=segment_num,sp=sp,sr=sr)

    # 3. Sonucu Döndür (Renkli olduğu için create_plot_response düzgün çalışır)
    return create_plot_response(img_bgr, result, f"{method.value}")