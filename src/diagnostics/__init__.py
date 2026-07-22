"""Diagnostic helpers for rising-bubble simulations."""

from .audit_flags import DEFAULT_DISABLED_AUDIT_ENV, describe_audit_flags
from .bottom_response import (
    amplitude,
    center_side_contrast,
    demean,
    normal_velocity,
    normal_velocity_amplitude,
    response_ratio,
    sigma_nn_rgh,
    viscous_normal_stress,
)
from .interface_motion import bottom_mask, displacement_error_summary, normal_displacements
from .transfer_gradient import gradient_metrics, layerwise_gradient_metrics, relative_metric_change, strain_rate

__all__ = [
    "DEFAULT_DISABLED_AUDIT_ENV",
    "amplitude",
    "bottom_mask",
    "center_side_contrast",
    "demean",
    "describe_audit_flags",
    "displacement_error_summary",
    "gradient_metrics",
    "layerwise_gradient_metrics",
    "normal_displacements",
    "normal_velocity",
    "normal_velocity_amplitude",
    "relative_metric_change",
    "response_ratio",
    "sigma_nn_rgh",
    "strain_rate",
    "viscous_normal_stress",
]
