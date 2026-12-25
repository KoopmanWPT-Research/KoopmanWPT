"""WADE: Within-Day Alignment and Day-to-Day Extrapolation for Cloud Workload Forecasting."""

from .model import KoopmanWPT, build

# Keep the original class path for existing imports and serialized checkpoints.
WADE = KoopmanWPT

__all__ = ["WADE", "KoopmanWPT", "build"]
