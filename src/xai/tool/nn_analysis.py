import matplotlib.pyplot as plt
import numpy as np
from jaxtyping import Float, Int
from torch import Tensor


def plot_tensor_hist(
    hist_values: Float[Tensor, "N M"],
    name: str = "",
    norms: Float[Tensor, "N"] = None,
    steps: Int[Tensor, "N"] = None,
    log_scale: bool = True,
) -> plt.Figure:
    """
    Plot a histogram of tensor values over time, optionally including norm values.

    Args:
        hist_values: Tensor of shape (N, M) containing histogram values for N steps and M bins.
        name: Title for the plot, usually the name of the parameter being plotted.
        norms: Optional tensor of shape (N,) containing norm values for each step.
        steps: Optional tensor of shape (N,) containing step indices. If None, uses range(N).
        log_scale: If True, applies log1p to histogram values before plotting.

    Returns:
        A matplotlib Figure object containing the plotted histogram.

    Example:
        >>> hist_values = torch.randn(100, 50)  # 100 steps, 50 bins
        >>> norms = torch.norm(hist_values, dim=1)
        >>> fig = plot_tensor_hist(hist_values, name="Weight Distribution", norms=norms)
        >>> plt.show()
    """
    font_size = 8
    with plt.rc_context({"font.size": font_size}):
        n_steps, n_bins = hist_values.shape  # (N, M)
        if log_scale:
            hist_values = np.log1p(hist_values)
        if steps is None:
            steps = np.arange(n_steps)
        fig, ax = plt.subplots(
            figsize=(6, 2), constrained_layout=True
        )  # Added constrained_layout
        mat = ax.matshow(hist_values.T, aspect="auto")
        ax.set_xlabel("step")

        # Get the automatically determined tick positions from matplotlib
        locs = ax.get_xticks()
        valid_locs = locs[(locs >= 0) & (locs < n_steps)].astype(int)
        ax.set_xticks(valid_locs)
        ax.set_xticklabels(steps[valid_locs])
        ax.set_ylabel("bins")

        # Create twin axis
        if norms is not None:
            ax2 = ax.twinx()
            ax2.plot(np.arange(len(norms)), norms, color="black")
            ax2.set_ylabel("norm")
            ax2.set_xlim(0, n_steps - 1)
            ax2.set_ylim(min(norms), max(norms))  # Independent scaling
            ax2.set_xticks(valid_locs)
            ax2.set_xticklabels(steps[valid_locs])

        # Add colorbar - constrained_layout will handle spacing automatically
        cbar = plt.colorbar(mat, ax=ax)
        cbar.ax.set_ylabel("log(1+count)" if log_scale else "count")

        ax.set_xlim(0, n_steps - 1)
        ax.set_ylim(0, n_bins - 1)
        if name:
            ax.set_title(name, pad=20, fontsize=8)

        return fig


def plot_tensor_stats(
    steps: Int[Tensor, "N"],
    mean: Float[Tensor, "N"] = None,
    std: Float[Tensor, "N"] = None,
    min_val: Float[Tensor, "N"] = None,
    max_val: Float[Tensor, "N"] = None,
    norm: Float[Tensor, "N"] = None,
    name: str = "",
    height_ratios: tuple[float, float] = (5, 1),
):
    """
    Plot comprehensive statistics with mean/std/min/max in top panel and norm in bottom panel.

    Args:
        steps: Training step indices
        mean: Mean values over time (optional)
        std: Standard deviation values over time (optional, requires mean)
        min_val: Minimum values over time (optional)
        max_val: Maximum values over time (optional)
        norm: Norm values over time (optional)
        name: Title for the plot, usually the name of the parameter being plotted.
        height_ratios: Relative heights of (stats_panel, norm_panel)

    Returns:
        matplotlib Figure object
    """
    # Determine what to plot
    has_stats = any([mean is not None, min_val is not None, max_val is not None])
    has_norm = norm is not None

    if not has_stats and not has_norm:
        raise ValueError(
            "At least one of mean, min_val, max_val, or norm must be provided"
        )

    # Create subplot layout based on available data
    if has_stats and has_norm:
        fig, (ax1, ax2) = plt.subplots(
            2,
            1,
            figsize=(5, 3),
            gridspec_kw={"height_ratios": height_ratios},
            sharex=True,
            constrained_layout=True,
        )
        norm_ax = ax2
        stats_ax = ax1
    elif has_stats:
        fig, ax1 = plt.subplots(figsize=(5, 3))
        stats_ax = ax1
        norm_ax = None
    else:  # only norm
        fig, ax2 = plt.subplots(figsize=(5, 3))
        norm_ax = ax2
        stats_ax = None

    # Top panel: statistics (if available)
    if has_stats and stats_ax is not None:
        if mean is not None:
            stats_ax.plot(steps, mean, label="mean", color="C0")
            if std is not None:
                stats_ax.fill_between(
                    steps, mean - std, mean + std, alpha=0.2, color="C0", label="±1 std"
                )

        if min_val is not None and max_val is not None:
            stats_ax.plot(
                steps, min_val, "--", color="gray", alpha=0.7, label="min/max"
            )
            stats_ax.plot(steps, max_val, "--", color="gray", alpha=0.7)
        elif min_val is not None:
            stats_ax.plot(steps, min_val, "--", color="gray", alpha=0.7, label="min")
        elif max_val is not None:
            stats_ax.plot(steps, max_val, "--", color="gray", alpha=0.7, label="max")

        stats_ax.ticklabel_format(style="plain", useOffset=False)
        stats_ax.set_ylabel("Stats", labelpad=0)
        if name:
            stats_ax.set_title(name, pad=5, fontsize=9)
        stats_ax.grid(True, alpha=0.3)
        stats_ax.legend(loc="upper right", bbox_to_anchor=(1, 1), ncol=2)

        # Set xlabel only if this is the only panel
        if not has_norm:
            stats_ax.set_xlabel("Step")

    # Bottom panel: norm (if available)
    if has_norm and norm_ax is not None:
        norm_ax.plot(steps, norm, label="norm", color="C1")
        norm_ax.set_ylabel("Norm", labelpad=0)
        norm_ax.set_xlabel("Step")
        norm_ax.grid(True, alpha=0.3)
        norm_ax.legend(loc="upper right", bbox_to_anchor=(1, 1))
        norm_ax.ticklabel_format(style="plain", useOffset=False)

        # Set title if this is the only panel and no stats panel exists
        if not has_stats and name:
            norm_ax.set_title(name, pad=5, fontsize=9)

    plt.tight_layout(pad=0.5, h_pad=0.5, w_pad=0.5)
    return fig
