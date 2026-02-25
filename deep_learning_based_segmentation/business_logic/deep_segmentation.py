import cv2
import numpy as np
import torch
import random
from ultralytics import YOLO, SAM
from torchvision import models, transforms
from associated_func.business import DeepLearningMethods
from torchvision.models.detection import maskrcnn_resnet50_fpn

loaded_models = {}


def get_model(method: DeepLearningMethods):
    global loaded_models
    if method in loaded_models:
        return loaded_models[method]

    print(f"{method.value} modeli yükleniyor...")

    if method == DeepLearningMethods.yolo:
        loaded_models[method] = YOLO("yolo11n-seg.pt")
    elif method == DeepLearningMethods.sam:
        loaded_models[method] = SAM("sam2_t.pt")
    elif method == DeepLearningMethods.deeplab:
        model = models.segmentation.deeplabv3_resnet50(weights='DEFAULT')
        model.eval()
        loaded_models[method] = model

    elif method == DeepLearningMethods.maskrcnn:
        model = maskrcnn_resnet50_fpn(weights='DEFAULT')
        model.eval()
        loaded_models[method] = model

    return loaded_models[method]


def apply_maskrcnn_segmentation(img_bgr):
    model = get_model(DeepLearningMethods.maskrcnn)

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = transforms.ToTensor()(img_rgb)
    input_batch = [img_tensor]

    with torch.no_grad():
        prediction = model(input_batch)[0]

    score_threshold = 0.5

    overlay_img = img_bgr.copy()

    for i in range(len(prediction['masks'])):
        score = prediction['scores'][i].item()

        if score > score_threshold:

            mask_raw = prediction['masks'][i, 0].mul(255).byte().cpu().numpy()

            ret, binary_mask = cv2.threshold(mask_raw, 127, 255, cv2.THRESH_BINARY)

            if np.any(binary_mask):
                color = get_random_color()

                mask_indices = binary_mask > 0
                colored_layer = np.zeros_like(overlay_img, dtype=np.uint8)
                colored_layer[:] = color

                overlay_img[mask_indices] = cv2.addWeighted(
                    overlay_img[mask_indices], 0.5,
                    colored_layer[mask_indices], 0.5, 0
                )

                contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay_img, contours, -1, color, 2)

    return overlay_img

def get_random_color():

    return (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))


def apply_yolo_segmentation(img_bgr):
    model = get_model(DeepLearningMethods.yolo)
    results = model(img_bgr, verbose=False)

    overlay_img = img_bgr.copy()
    h, w = img_bgr.shape[:2]

    for r in results:
        if r.masks is not None:

            masks_data = r.masks.data.cpu().numpy()

            for mask in masks_data:

                if mask.shape[:2] != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

                binary_mask = (mask > 0).astype(np.uint8)

                if np.any(binary_mask):
                    color = get_random_color()

                    mask_indices = binary_mask > 0

                    colored_layer = np.zeros_like(overlay_img, dtype=np.uint8)
                    colored_layer[:] = color

                    overlay_img[mask_indices] = cv2.addWeighted(
                        overlay_img[mask_indices], 0.5,
                        colored_layer[mask_indices], 0.5, 0
                    )

                    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay_img, contours, -1, color, 2)

    return overlay_img


def apply_sam_segmentation(img_bgr):
    model = get_model(DeepLearningMethods.sam)
    results = model(img_bgr, verbose=False)

    overlay_img = img_bgr.copy()
    h, w = img_bgr.shape[:2]

    for r in results:
        if r.masks is not None:
            masks_data = r.masks.data.cpu().numpy()

            for mask in masks_data:
                if mask.shape[:2] != (h, w):
                    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

                binary_mask = (mask > 0).astype(np.uint8)

                if np.any(binary_mask):
                    color = get_random_color()

                    colored_mask = np.zeros_like(overlay_img, dtype=np.uint8)
                    colored_mask[:] = color

                    colored_region = cv2.bitwise_and(colored_mask, colored_mask, mask=binary_mask)

                    mask_indices = binary_mask > 0

                    overlay_img[mask_indices] = cv2.addWeighted(
                        overlay_img[mask_indices], 0.5,
                        colored_region[mask_indices], 0.5, 0
                    )

                    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay_img, contours, -1, (255, 255, 255), 1)  # Beyaz ince çizgi

    return overlay_img


def apply_deeplab_segmentation(img_bgr):
    model = get_model(DeepLearningMethods.deeplab)

    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(520),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    input_tensor = preprocess(img_rgb)
    input_batch = input_tensor.unsqueeze(0)

    with torch.no_grad():
        output = model(input_batch)['out'][0]

    output_predictions = output.argmax(0).byte().cpu().numpy()

    h, w = img_bgr.shape[:2]
    mask_resized = cv2.resize(output_predictions, (w, h), interpolation=cv2.INTER_NEAREST)


    mask_colored = cv2.applyColorMap(mask_resized * 10, cv2.COLORMAP_JET)


    background_mask = (mask_resized == 0)
    overlay_img = cv2.addWeighted(img_bgr, 0.6, mask_colored, 0.4, 0)

    overlay_img[background_mask] = img_bgr[background_mask]

    return overlay_img

def run_deep_pipeline(img_bgr, method: DeepLearningMethods):
    if method == DeepLearningMethods.yolo:
        return apply_yolo_segmentation(img_bgr)
    elif method == DeepLearningMethods.sam:
        return apply_sam_segmentation(img_bgr)
    elif method == DeepLearningMethods.deeplab:
        return apply_deeplab_segmentation(img_bgr)
    elif method == DeepLearningMethods.maskrcnn:
        return apply_maskrcnn_segmentation(img_bgr)

    return img_bgr