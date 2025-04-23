import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def plot_replica_count_correlation(
    df, sources: list[str], avg: str | list[str] | dict[str, dict] = None
):
    if isinstance(avg, str):
        avg = {avg: {}}
    elif isinstance(avg, list):
        avg = {col: {} for col in avg}

    df = df.copy()
    n = len(sources)
    fig, axes = plt.subplots(n, n, figsize=(n * 4, n * 4))

    # Loop through each pair of sources
    for i, source1 in enumerate(sources):
        for j, source2 in enumerate(sources):
            ax = axes[i, j]

            # Diagonal: Distribution of counts per variant
            if i == j:
                # Get the counts for this source
                counts = df[source1].values
                counts[counts == 0] = 0.5  # for log

                # Plot the distribution of counts (log scale for y-axis)
                ax.plot(range(len(counts)), counts, "o", markersize=0.5, alpha=0.7)
                ax.set_yscale("log")
                ax.set_xlim(0, len(counts))
                ax.set_ylim(0.5, counts.max() * 1.1)

                # Add labels
                ax.set_xlabel("Variant rank")
                ax.set_ylabel("Count")

                # Create secondary axis for ECDF
                ax2 = ax.twinx()
                if avg:
                    for avg_col, kwargs in avg.items():
                        kwargs["linestyle"] = kwargs.get("linestyle", "--")
                        kwargs["color"] = kwargs.get("color", "gray")
                        ax2.plot(
                            range(len(counts)),
                            np.cumsum(df[avg_col + "_frac"].values)
                            / np.sum(df[avg_col + "_frac"].values),
                            drawstyle="steps-post",
                            label=avg_col,
                            **kwargs,
                        )
                ax2.plot(
                    range(len(counts)),
                    np.cumsum(df[source1 + "_frac"].values)
                    / np.sum(df[source1 + "_frac"].values),
                    drawstyle="steps-post",
                    color="r",
                )
                ax2.set_ylabel("Cumulative population fraction")
                ax2.tick_params(axis="y")

                # Add statistics
                non_zero = counts[counts > 0]
                stats_text = (
                    f"Total variants: {len(counts)}\n"
                    f"Non-zero: {len(non_zero)} ({len(non_zero) / len(counts):.1%})\n"
                    f"Mean: {counts.mean():.1f}\n"
                    f"Median: {np.median(counts):.1f}"
                )
                ax.text(
                    0.5,
                    0.05,
                    stats_text,
                    transform=ax.transAxes,
                    va="bottom",
                    ha="center",
                    fontsize=8,
                    bbox=dict(facecolor="white", alpha=0.9),
                )

                ax.set_title(source1)

            # Upper triangle: QQ-plot and correlation values
            elif i < j:
                frac1 = df[source1 + "_frac"].values
                frac2 = df[source2 + "_frac"].values

                # Get data for QQ-plot
                q1 = frac1.cumsum() / np.sum(frac1)
                q2 = frac2.cumsum() / np.sum(frac2)

                # Calculate correlations
                pearson, p_pearson = stats.pearsonr(frac1, frac2)
                spearman, p_spearman = stats.spearmanr(frac1, frac2)
                kendall, p_kendall = stats.kendalltau(frac1, frac2)

                # Calculate QQ-plot
                ax.scatter(q2, q1, alpha=0.5, s=1, color="gray")
                ax.plot([0, 1], [0, 1], color="black", linestyle="--")
                ax.set_xlabel(source2)
                ax.set_ylabel(source1)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                ax.set_aspect("equal")

                # Add quantitative metrics for QQ plot
                # 1. Calculate KS statistic (quantifies maximum distance between distributions)
                ks_stat, ks_pval = stats.kstest(q1, q2)
                # 2. Calculate RMSE between points and diagonal line
                rmse = np.sqrt(np.mean((q1 - q2) ** 2))

                # Add metrics as text in the plot
                text_str = (
                    f"KS stat: {ks_stat:.3f} (p: {ks_pval:.3g})\n"
                    f"RMSE: {rmse:.3f}\n\n"
                    f"Pearson r: {pearson:.3f}\n"
                    f"Spearman ρ: {spearman:.3f}\n"
                    f"Kendall τ: {kendall:.3f}"
                )

                # Position the text box in the bottom right
                ax.text(
                    0.05,
                    0.95,
                    text_str,
                    transform=ax.transAxes,
                    fontsize=8,
                    verticalalignment="top",
                )

                # # Get data for correlation calculation
                # x = df_ngs[source1].values
                # y = df_ngs[source2].values

                # # Calculate correlations
                # pearson, p_pearson = stats.pearsonr(x, y)
                # spearman, p_spearman = stats.spearmanr(x, y)
                # kendall, p_kendall = stats.kendalltau(x, y)

                # ax.text(0.5, 0.5,
                #     f"Pearson: {pearson:.3f}\n" +
                #     f"Spearman: {spearman:.3f}\n" +
                #     f"Kendall: {kendall:.3f}",
                #     ha='center', va='center', fontsize=20)
                # ax.axis('off')

            # Lower triangle: Scatter plot
            else:  # i > j
                # For scatter plots with many points, use hexbin for better visualization
                x = df[source2 + "_frac"].values
                y = df[source1 + "_frac"].values

                # Add small epsilon to zeros for log scale if needed
                epsilon = 2 * max(np.max(x), np.max(y))
                x_plot = np.where(x > 0, x, epsilon)
                y_plot = np.where(y > 0, y, epsilon)

                # First create the hexbin plot for density visualization
                hb = ax.hexbin(
                    x_plot,
                    y_plot,
                    gridsize=50,
                    cmap="Blues",
                    xscale="log",
                    yscale="log",
                    mincnt=1,
                    bins="log",
                    alpha=0.7,
                )  # Reduced alpha to see scatter points better

                # Draw vertical line at x=0.5
                ax.axvline(x=epsilon / 1.5, color="black", linestyle="--", alpha=0.5)
                # Draw horizontal line at y=0.5
                ax.axhline(y=epsilon / 1.5, color="black", linestyle="--", alpha=0.5)

                # Add colorbar
                plt.colorbar(hb, ax=ax)

                # Then overlay scatter plot for individual points (especially useful for outliers)
                # Use small size and low alpha for the points to not overwhelm the hexbin
                # ax.scatter(x, y, s=0.5, alpha=0.3, color='gray')

                # Handle zeros in the data
                zero_x = (x == 0).sum()
                zero_y = (y == 0).sum()
                if zero_x > 0 or zero_y > 0:
                    ax.text(
                        0.05,
                        0.85,
                        f"Zeros in {source2}: {zero_x}\nZeros in {source1}: {zero_y}",
                        transform=ax.transAxes,
                        va="top",
                        fontsize=8,
                    )

                ax.set_xlabel(source2)
                ax.set_ylabel(source1)

    plt.tight_layout()
    return fig, axes
