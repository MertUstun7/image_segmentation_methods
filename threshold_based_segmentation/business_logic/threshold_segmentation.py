import cv2
import numpy as np
from pygments.formatters import img
from skimage.filters import threshold_sauvola, threshold_niblack, threshold_multiotsu
from skimage.util import img_as_ubyte

from associated_func.business import ThresholdMethodName, ColorSpace


def apply_threshold_on_channel(channel_img, method: ThresholdMethodName,window_size = 25, k_value = 0.8,threshold_value=50):

    if method == ThresholdMethodName.otsu:
        ret, th = cv2.threshold(channel_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return th
    elif method == ThresholdMethodName.manual:
        ret, th = cv2.threshold(channel_img, threshold_value, 255, cv2.THRESH_BINARY)
        return th
    elif method == ThresholdMethodName.adaptive_mean:
        th = cv2.adaptiveThreshold(channel_img, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY, window_size, 10)
        return th

    elif method == ThresholdMethodName.sauvola:
        thresh_val = threshold_sauvola(channel_img, window_size=window_size)
        binary = channel_img > thresh_val
        return img_as_ubyte(binary)

    elif method == ThresholdMethodName.niblack:
        thresh_val = threshold_niblack(channel_img, window_size=window_size, k=k_value)
        binary = channel_img > thresh_val
        return img_as_ubyte(binary)

    elif method == ThresholdMethodName.multi_otsu:
        try:
            classes = 3
            thresholds = threshold_multiotsu(channel_img, classes=classes)
            regions = np.digitize(channel_img, bins=thresholds)
            regions_display = (regions * (255 / (classes - 1))).astype(np.uint8)
            return regions_display
        except:

            ret, th = cv2.threshold(channel_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return th

    return channel_img



def run_segmentation_pipeline(img, method: ThresholdMethodName, space: ColorSpace, window_size, k_value, threshold_value):
    processed_img = None
    if space == ColorSpace.grayscale:

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        processed_img = apply_threshold_on_channel(gray, method, window_size=window_size,k_value=k_value, threshold_value=threshold_value)

    elif space == ColorSpace.rgb:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        r, g, b = cv2.split(img_rgb)

        mask_r = apply_threshold_on_channel(r, method, window_size=window_size,k_value=k_value, threshold_value=threshold_value)
        mask_g = apply_threshold_on_channel(g, method, window_size=window_size,k_value=k_value, threshold_value=threshold_value)
        mask_b = apply_threshold_on_channel(b, method, window_size=window_size,k_value=k_value, threshold_value=threshold_value)

        merged = cv2.bitwise_or(mask_r, mask_g)
        processed_img = cv2.bitwise_or(merged, mask_b)

    elif space == ColorSpace.hsv:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        processed_img = apply_threshold_on_channel(s, method, window_size=window_size, k_value=k_value, threshold_value=threshold_value)

    return processed_img