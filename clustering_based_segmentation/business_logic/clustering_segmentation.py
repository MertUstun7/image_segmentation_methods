import cv2
import numpy as np
from skimage.segmentation import slic, mark_boundaries
from skimage.util import img_as_float

from associated_func.business import ColorSpace, ClusteringMethods


def convert_image_space(img_bgr, space: ColorSpace, to_target: bool = True):

    if space == ColorSpace.grayscale:
        if to_target:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        else:

            return img_bgr

    elif space == ColorSpace.hsv:
        if to_target:
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        else:
            return cv2.cvtColor(img_bgr, cv2.COLOR_HSV2BGR)

    elif space == ColorSpace.rgb:
        if to_target:
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        else:
            return cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR)

    return img_bgr


def apply_kmeans(img_bgr, k=8, space: ColorSpace = ColorSpace.rgb):
    working_img = convert_image_space(img_bgr, space, to_target=True)


    pixel_values = working_img.reshape((-1, 3))

    pixel_values = np.float32(pixel_values)


    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)

    _, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    centers = np.uint8(centers)
    flattened_result = centers[labels.flatten()]
    result_img = flattened_result.reshape(working_img.shape)

    final_bgr = convert_image_space(result_img, space, to_target=False)

    return final_bgr


def apply_meanshift(img_bgr, space: ColorSpace = ColorSpace.rgb, sp=20, sr=40):
    working_img = convert_image_space(img_bgr, space, to_target=True)


    shifted = cv2.pyrMeanShiftFiltering(working_img, sp=sp, sr=sr)

    final_bgr = convert_image_space(shifted, space, to_target=False)

    return final_bgr


def apply_slic(img_bgr, n_segments=200, space: ColorSpace = ColorSpace.rgb):
    working_img = convert_image_space(img_bgr, space, to_target=True)

    img_float = img_as_float(working_img)

    convert2lab = (space == ColorSpace.rgb)
    segments = slic(img_float, n_segments=n_segments, compactness=0.5, sigma=1, start_label=1, channel_axis=-1, convert2lab=convert2lab)

    display_img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    out_with_boundaries = mark_boundaries(img_as_float(display_img), segments, color=(1, 1, 0))

    result_img = (out_with_boundaries * 255).astype(np.uint8)
    final_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)

    return final_bgr


def run_clustering_pipeline(img_bgr, method: ClusteringMethods, space: ColorSpace, k, segment,sp,sr):
    if method == ClusteringMethods.k_means:
        k_val = k if k > 0 else 8
        return apply_kmeans(img_bgr, k=k_val, space=space)

    elif method == ClusteringMethods.mean_shift:
        return apply_meanshift(img_bgr, space=space,sp=sp,sr=sr)

    elif method == ClusteringMethods.slic:
        seg_val = segment if segment > 0 else 200
        return apply_slic(img_bgr, n_segments=seg_val, space=space)

    return img_bgr