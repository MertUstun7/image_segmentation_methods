import cv2
import numpy as np

from associated_func.business import EdgeMethod, ColorSpace


def apply_edge_on_channel(channel_img, method: EdgeMethod, sensitivity: int = 100,kernel_size=3):

    if method == EdgeMethod.canny:

        lower = int(max(0, sensitivity * 0.5))
        upper = int(min(255, sensitivity * 1.5))
        edges = cv2.Canny(channel_img, lower, upper)
        return edges

    elif method == EdgeMethod.sobel:

        grad_x = cv2.Sobel(channel_img, cv2.CV_64F, 1, 0, ksize=kernel_size)
        grad_y = cv2.Sobel(channel_img, cv2.CV_64F, 0, 1, ksize=kernel_size)

        mag = cv2.magnitude(grad_x, grad_y)
        edges = cv2.convertScaleAbs(mag)
        return edges


    elif method == EdgeMethod.laplacian:

        blurred = cv2.GaussianBlur(channel_img, (3, 3), 0)
        laplacian = cv2.Laplacian(blurred, cv2.CV_64F)
        return cv2.convertScaleAbs(laplacian)

    elif method == EdgeMethod.prewitt:
        kernelx = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=int)
        kernely = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=int)

        x = cv2.filter2D(channel_img, cv2.CV_64F, kernelx)
        y = cv2.filter2D(channel_img, cv2.CV_64F, kernely)

        return cv2.addWeighted(cv2.convertScaleAbs(x), 0.5, cv2.convertScaleAbs(y), 0.5, 0)

    elif method == EdgeMethod.roberts:

        roberts_cross_v = np.array([[1, 0], [0, -1]], dtype=int)
        roberts_cross_h = np.array([[0, 1], [-1, 0]], dtype=int)

        vertical = cv2.filter2D(channel_img, cv2.CV_64F, roberts_cross_v)
        horizontal = cv2.filter2D(channel_img, cv2.CV_64F, roberts_cross_h)

        return cv2.addWeighted(cv2.convertScaleAbs(vertical), 0.5, cv2.convertScaleAbs(horizontal), 0.5, 0)

    elif method == EdgeMethod.dog:

        g1 = cv2.GaussianBlur(channel_img, (kernel_size, kernel_size), 0)

        ksize2 = kernel_size + 2
        g2 = cv2.GaussianBlur(channel_img, (ksize2, ksize2), 0)

        dog = cv2.absdiff(g1, g2)

        return cv2.normalize(dog, None, 0, 255, cv2.NORM_MINMAX)

    return channel_img


def run_edge_pipeline(img_bgr, method: EdgeMethod, space: ColorSpace, kernel, sensitivity):
    processed_img = None

    if space == ColorSpace.grayscale:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        processed_img = apply_edge_on_channel(gray, method, sensitivity, kernel_size=kernel)

    elif space == ColorSpace.rgb:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        r, g, b = cv2.split(img_rgb)

        edge_r = apply_edge_on_channel(r, method, sensitivity, kernel_size=kernel)
        edge_g = apply_edge_on_channel(g, method, sensitivity, kernel_size=kernel)
        edge_b = apply_edge_on_channel(b, method, sensitivity, kernel_size=kernel)

        merged = cv2.bitwise_or(edge_r, edge_g)
        processed_img = cv2.bitwise_or(merged, edge_b)

    elif space == ColorSpace.hsv:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        processed_img = apply_edge_on_channel(v, method, sensitivity,kernel_size=kernel)

    return processed_img