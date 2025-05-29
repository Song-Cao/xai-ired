import os
from typing import Any


class CSVLogger:
    """
    A simple CSV logger for tracking metrics during training.

    Args:
        - filename (str): Path to the CSV file where metrics will be saved.
        - flush_every (int, optional): Flush to disk every N steps. Defaults to 10.
    """

    def __init__(self, filename: str, flush_every: int = 10):
        self.filename = filename
        self.flush_every = flush_every
        self.metrics = []
        self.step_count = 0

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

        # Initialize the CSV file with a header
        self.header_written = False

    def log(self, metrics_dict: dict[str, Any], step: int | None = None) -> None:
        """
        Log metrics for the current step.

        Args:
            - metrics_dict (Dict[str, Any]): Dictionary of metrics to log.
            - step (Optional[int]): Current step. If None, uses internal counter.
        """
        if step is None:
            step = self.step_count
            self.step_count += 1

        # Add step to metrics
        if isinstance(metrics_dict, list):
            self.metrics.extend([{"step": step, **m} for m in metrics_dict])
        else:
            self.metrics.append({"step": step, **metrics_dict})

        # Write to file if needed
        if len(self.metrics) >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        """Flush metrics to disk."""
        if not self.metrics:
            return

        import pandas as pd

        # Convert to DataFrame
        df = pd.DataFrame(self.metrics)

        # Write header only once
        mode = "a"
        header = not self.header_written
        if not self.header_written:
            mode = "w"
            self.header_written = True

        # Write to CSV
        df.to_csv(self.filename, mode=mode, header=header, index=False)

        # Clear metrics
        self.metrics = []

    def __del__(self):
        """Ensure all metrics are written when the logger is destroyed."""
        self.flush()
