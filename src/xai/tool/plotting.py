from __future__ import annotations

"""Reusable plotting helpers to avoid code duplication in callbacks and reports."""

from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.metrics import ConfusionMatrixDisplay

__all__ = [
    "add_text_box",
    "create_confusion_matrix",
    "create_scatter",
]


def add_text_box(
    ax: plt.Axes,
    text: str,
    loc: tuple[float, float] = (0.02, 0.98),
) -> None:
    """Add a mono-spaced text box to the given axes.

    Args:
        ax: The Matplotlib ``Axes`` to annotate.
        text: Multi-line string to display.
        loc: Tuple of fractional ``(x, y)`` coordinates in *axes* space.
    """
    bbox_props = {
        "boxstyle": "round,pad=0.5",
        "facecolor": "white",
        "edgecolor": "gray",
        "alpha": 0.5,
    }
    ax.text(
        *loc,
        text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=bbox_props,
    )


def create_scatter(
    x: np.ndarray,
    y: np.ndarray,
    x_label: str,
    y_label: str,
    title: str,
    metrics_text: str | None = None,
    make_square: bool = False,
    color: Sequence[str] | None = None,
    datapoint_labels: Sequence[str] | None = None,
    datapoints_limit: int = 30,
) -> tuple[plt.Figure, plt.Axes]:
    """Generate a scatter plot with identity line & optional metrics overlay."""
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(x, y, alpha=0.6, color=color if color is not None else None)

    lims = [min(x.min(), y.min()), max(x.max(), y.max())]
    ax.plot(lims, lims, "k--", lw=1, alpha=0.1)

    pad = 0.05 * (lims[1] - lims[0])
    if make_square:
        ax.set_xlim(lims[0] - pad, lims[1] + pad)
        ax.set_ylim(ax.get_xlim())
    else:
        x_delta = x.max() - x.min()
        y_delta = y.max() - y.min()
        ax.set_xlim(x.min() - x_delta * 0.05, x.max() + x_delta * 0.05)
        ax.set_ylim(y.min() - y_delta * 0.05, y.max() + y_delta * 0.05)

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if metrics_text:
        add_text_box(ax, metrics_text)

    # if datapoints exceed the limit, keep only a random subset of 'datapoints_limit' datapoints
    #  where we choose the random subset to roughly represent the distribution of the datapoints
    #  via a square grid stratification
    # Handle datapoint labels with stratified sampling if necessary
    if datapoint_labels is not None:
        x_delta = x.max() - x.min()
        y_delta = y.max() - y.min()

        if len(datapoint_labels) > datapoints_limit:
            # Use square grid stratification to select representative subset
            grid_size = int(np.sqrt(datapoints_limit))

            # Create grid boundaries
            x_bins = np.linspace(x.min(), x.max(), grid_size + 1)
            y_bins = np.linspace(y.min(), y.max(), grid_size + 1)

            # Assign each point to a grid cell
            x_indices = np.digitize(x, x_bins) - 1
            y_indices = np.digitize(y, y_bins) - 1

            # Ensure indices are within bounds
            x_indices = np.clip(x_indices, 0, grid_size - 1)
            y_indices = np.clip(y_indices, 0, grid_size - 1)

            # Select one point from each occupied grid cell
            selected_indices = []
            for i in range(grid_size):
                for j in range(grid_size):
                    # Find all points in this grid cell
                    mask = (x_indices == i) & (y_indices == j)
                    cell_indices = np.where(mask)[0]

                    if len(cell_indices) > 0:
                        # Randomly select one point from this cell
                        selected_idx = np.random.choice(cell_indices)
                        selected_indices.append(selected_idx)

            # If we still have too many points, randomly sample to exact limit
            if len(selected_indices) > datapoints_limit:
                selected_indices = np.random.choice(
                    selected_indices, datapoints_limit, replace=False
                )

            # Apply labels only to selected points
            for idx in selected_indices:
                ax.annotate(
                    datapoint_labels[idx],
                    (x[idx] + x_delta * 0.01, y[idx] + y_delta * 0.01),
                    fontsize=6,
                    ha="center",
                    va="bottom",
                    fontfamily="Verdana",
                )
        else:
            # If within limit, label all points
            for i, label in enumerate(datapoint_labels):
                ax.annotate(
                    label,
                    (x[i] + x_delta * 0.01, y[i] + y_delta * 0.01),
                    fontsize=6,
                    ha="center",
                    va="bottom",
                    fontfamily="Verdana",
                )

    return fig, ax


def create_confusion_matrix(
    true_label: Sequence[int],
    pred_label: Sequence[int],
    labels: Sequence[int],
    display_labels: Sequence[str],
    title: str,
    normalize_colorbar: bool = True,
    normalize: Literal["true", "pred", "all"] | None = "true",
) -> tuple[plt.Figure, plt.Axes]:
    """Generate a row-normalised confusion matrix with side colour-bar."""

    if normalize_colorbar:
        assert normalize in ("true", "pred", "all")
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay.from_predictions(
        true_label,
        pred_label,
        labels=labels,
        display_labels=display_labels,
        normalize=normalize,
        cmap="Blues",
        ax=ax,
        colorbar=not normalize_colorbar,
    )

    if normalize_colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        im = disp.im_
        cbar = fig.colorbar(im, cax=cax)
        im.set_clim(0, 1)
        cbar.set_ticks([0, 0.25, 0.5, 0.75, 1])
        cbar.set_ticklabels(["0", "0.25", "0.5", "0.75", "1"])

    ax.set_title(title)
    return fig, ax
