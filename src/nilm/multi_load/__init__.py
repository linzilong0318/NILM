"""Multi-load NILM algorithms: event detection, differential features, and disaggregation."""

from nilm.multi_load.diff_features import DIFF_20_FEATURE_NAMES, DifferentialFeatureExtractor
from nilm.multi_load.disaggregation import (
    EnergyEvent,
    EventEnergyAccountant,
    fista_nonneg_lasso,
    fuse_disagg_median,
)
from nilm.multi_load.event_detector import StepEvent, StepEventDetector
from nilm.multi_load.fusion_event_detector import (
    BusEvent,
    CusumDetector,
    MeanShiftDetector,
    TransientEnergyDetector,
    evaluate_event_matches,
    merge_detection_votes_robust,
    postprocess_events,
    run_jiaxing_event_fusion,
)
from nilm.multi_load.state_manager import ActiveLoad, LoadStateManager

__all__ = [
    "ActiveLoad",
    "BusEvent",
    "CusumDetector",
    "DIFF_20_FEATURE_NAMES",
    "DifferentialFeatureExtractor",
    "EnergyEvent",
    "EventEnergyAccountant",
    "LoadStateManager",
    "MeanShiftDetector",
    "StepEvent",
    "StepEventDetector",
    "TransientEnergyDetector",
    "evaluate_event_matches",
    "fista_nonneg_lasso",
    "fuse_disagg_median",
    "merge_detection_votes_robust",
    "postprocess_events",
    "run_jiaxing_event_fusion",
]
