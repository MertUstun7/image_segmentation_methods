from enum import Enum

from fastapi import Form
from pydantic import BaseModel


class ThresholdMethodName(str, Enum):
    otsu = "otsu"
    adaptive_mean = "adaptive_mean"
    sauvola = "sauvola"
    niblack = "niblack"
    multi_otsu = "multi_otsu"
    manual = "manual"

class ColorSpace(str, Enum):
    grayscale = "grayscale"
    rgb = "rgb"
    hsv = "hsv"


class EdgeMethod(str, Enum):
    canny = "canny"
    sobel = "sobel"
    laplacian = "laplacian"
    prewitt = "prewitt"
    roberts = "roberts"
    dog = "dog"

class DeepLearningMethods(str, Enum):
    yolo = "yolov11"
    sam = "sam2"
    maskrcnn = "maskrcnn"
    deeplab = "deeplab"

class ClusteringMethods(str, Enum):
    k_means = "k_means"
    mean_shift = "mean_shift"
    slic = "slic"


class RegionMethods(str, Enum):
    region_growing = "region_growing"
    watershed = "watershed"
    paper_rgb_channels = "paper_rgb_channels"
    split_merge = "split_merge"