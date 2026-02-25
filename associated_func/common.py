import io

import cv2
from matplotlib import pyplot as plt
from starlette.responses import StreamingResponse


def create_plot_response(original_bgr, processed, title_suffix):
    img_rgb_display = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(img_rgb_display)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    if len(processed.shape) == 3:

        processed_rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        axes[1].imshow(processed_rgb)
    else:
        axes[1].imshow(processed, cmap='gray', vmin=0, vmax=255)

    axes[1].set_title(f"Result: {title_suffix}")
    axes[1].axis("off")

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=100)
    buf.seek(0)
    plt.close(fig)

    return StreamingResponse(buf, media_type="image/png")