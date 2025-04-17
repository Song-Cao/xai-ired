import os
import subprocess
import tempfile

from loguru import logger

num_cores = os.cpu_count()


def process_paired_end_fastq(
    fastq_forward: str,
    fastq_reverse: str,
    merged_dir: str,
    trimmed_dir: str | None = None,
    overlap_len_require: int = 30,
    overlap_diff_limit: int = 5,
    length_required: int = 10,
) -> str:
    """
    Process paired-end FASTQ files using fastp to trim and merge reads.

    Args:
        - fastq_forward: Path to forward reads FASTQ file
        - fastq_reverse: Path to reverse reads FASTQ file
        - merged_dir: Directory to store merged output
        - trimmed_dir: Optional directory to store trimmed reads. If None, uses a temporary directory
        - overlap_len_require: Minimum overlap length required
        - overlap_diff_limit: Maximum allowed difference in overlap length between mates
        - length_required: Minimum length of reads to be considered

    Returns:
        - str: Path to the merged output file
    """
    # Use provided trimmed_dir or create temporary one
    temp_dir = None
    if trimmed_dir is None:
        temp_dir = tempfile.TemporaryDirectory()
        trimmed_dir = temp_dir.name

    try:
        trimmed_forward_path = os.path.join(
            trimmed_dir,
            os.path.basename(fastq_forward).replace(".fastq.gz", "_trimmed.fastq.gz"),
        )
        trimmed_reverse_path = os.path.join(
            trimmed_dir,
            os.path.basename(fastq_reverse).replace(".fastq.gz", "_trimmed.fastq.gz"),
        )
        merged_path = os.path.join(
            merged_dir, os.path.basename(fastq_forward).replace("R1", "merged")
        )
        json_report_path = os.path.join(
            merged_dir,
            os.path.basename(fastq_forward)
            .replace("R1", "merged")
            .replace(".fastq.gz", "_fastp_report.json"),
        )
        html_report_path = os.path.join(
            merged_dir,
            os.path.basename(fastq_forward)
            .replace("R1", "merged")
            .replace(".fastq.gz", "_fastp_report.html"),
        )

        logger.info(f"Processing {fastq_forward} and {fastq_reverse} with fastp")

        # fmt: off
        cmd = [
            "fastp",
            "-i", fastq_forward,
            "-I", fastq_reverse,
            "-o", trimmed_forward_path,
            "-O", trimmed_reverse_path,
            "-m",  # write out a merged file
            "-c",  # enable base correction in overlapped regions (only for PE data)
            "-j", json_report_path,
            "-h", html_report_path,
            "--merged_out", merged_path,
            "--detect_adapter_for_pe",
            "--dont_eval_duplication",
            "--thread", f"{num_cores-1}"
        ]
        # fmt: on
        if length_required is not None:
            cmd += ["--length_required", f"{length_required}"]
        if overlap_len_require is not None:
            cmd += ["--overlap_len_require", f"{overlap_len_require}"]
        if overlap_diff_limit is not None:
            cmd += ["--overlap_diff_limit", f"{overlap_diff_limit}"]

        subprocess.run(cmd, check=True)

        return merged_path
    except subprocess.CalledProcessError as e:
        logger.error(
            f"Error processing {fastq_forward} and {fastq_reverse} with fastp: {e}"
        )
        raise

    finally:
        # Clean up temporary directory if we created one
        if temp_dir is not None:
            temp_dir.cleanup()
