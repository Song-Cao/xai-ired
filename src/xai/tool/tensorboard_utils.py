from __future__ import annotations

"""
TensorBoard/logger helpers.
"""

from io import BytesIO

import numpy as np
import PIL.Image
from matplotlib.figure import Figure


def fig_to_tensor(fig: Figure) -> np.ndarray:
    """
    Convert a Matplotlib ``Figure`` into a CHW uint8 NumPy array suitable for
    ``TensorBoardLogger.add_image`` or WandB image logging.

    Args:
        fig: Matplotlib figure.

    Returns:
        NumPy array with shape ``(C, H, W)`` in the RGB colour-space.
    """
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    img = PIL.Image.open(buf)
    img_array = np.asarray(img)
    if img_array.shape[-1] == 4:  # strip alpha if present
        img_array = img_array[:, :, :3]
    return img_array.transpose(2, 0, 1)
