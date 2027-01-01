"""Stratified evaluation of medical image classifiers (protocol P1-P4)."""
from .metrics import auroc, balanced_accuracy, ece, fit_temperature, macro_f1, sensitivity_at_specificity, softmax
from .protocol import (loglinear_size_fit, operating_point_transport, paired_difference, pooled_optimism,
                       recalibration_budget, size_matched_direction)
from .resampling import cluster_bootstrap, holm, percentile_interval, image_bootstrap

__version__ = "1.0.0"
__all__ = ["auroc", "balanced_accuracy", "ece", "fit_temperature", "macro_f1", "sensitivity_at_specificity", "softmax",
           "loglinear_size_fit", "operating_point_transport", "paired_difference", "pooled_optimism",
           "recalibration_budget", "size_matched_direction", "cluster_bootstrap", "holm", "percentile_interval",
           "image_bootstrap"]
