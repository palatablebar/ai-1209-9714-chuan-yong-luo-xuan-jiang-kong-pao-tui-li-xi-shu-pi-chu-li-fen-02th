"""Contracts for sparse target-condition thrust prediction and supplement decisions."""

from dataclasses import dataclass, field


# Prediction verdicts.  ``PREDICT_*`` verdicts carry numeric Kt/Kq values; the
# remaining verdicts deliberately carry ``predicted_kt = None`` so a caller can
# never mistake a "wait for supplemental taps" answer for a prediction.
STATUS_PREDICT_TARGET_ONLY = "PREDICT_TARGET_ONLY"
STATUS_PREDICT_WITH_NEIGHBORS = "PREDICT_WITH_NEIGHBORS"
STATUS_WAIT_SUPPLEMENT = "WAIT_SUPPLEMENT"
STATUS_INSUFFICIENT_TARGET = "INSUFFICIENT_TARGET"


@dataclass(frozen=True)
class PredictionPolicy:
    """Stability, donor, and spike thresholds governing a target-condition prediction.

    A target condition that owns at least ``target_sufficient_samples`` healthy
    taps is predicted from its own taps only, so donor contamination cannot
    perturb it.  A sparse target borrows healthy neighbouring-condition taps at
    ``neighbor_weight`` within ``neighbor_radius`` scaled operating units, and
    only predicts when the joined healthy support reaches ``min_support_samples``
    and the donor weighted share stays below ``max_donor_share``; otherwise the
    system waits for supplemental taps.
    """

    policy_version: str
    revision: int
    target_sufficient_samples: int = 6
    min_support_samples: int = 8
    min_neighbor_samples: int = 2
    max_neighbor_samples: int = 12
    neighbor_weight: float = 0.5
    neighbor_radius: float = 2.0
    max_donor_share: float = 0.9
    target_atol: float = 1e-6
    tail_cavitation_sigma: float = 0.45
    tail_downweight: float = 0.65
    acoustic_spike_db: float = 132.0
    max_abs_kt: float = 2.5
    max_abs_kq: float = 0.5
    max_condition_proxy: float = 1e10
    ridge_lambda: float = 1e-4

    def __post_init__(self) -> None:
        if self.revision < 0:
            raise ValueError("revision must be non-negative")
        if self.target_sufficient_samples <= 0:
            raise ValueError("target_sufficient_samples must be positive")
        if self.min_support_samples <= 1:
            raise ValueError("min_support_samples must be greater than one")
        if self.min_neighbor_samples < 0:
            raise ValueError("min_neighbor_samples must be non-negative")
        if self.max_neighbor_samples < self.min_neighbor_samples:
            raise ValueError("max_neighbor_samples must be >= min_neighbor_samples")
        if not (0.0 < self.neighbor_weight <= 1.0):
            raise ValueError("neighbor_weight must lie in (0, 1]")
        if self.neighbor_radius < 0.0:
            raise ValueError("neighbor_radius must be non-negative")
        if not (0.0 < self.max_donor_share <= 1.0):
            raise ValueError("max_donor_share must lie in (0, 1]")
        if self.target_atol < 0.0:
            raise ValueError("target_atol must be non-negative")
        if self.tail_cavitation_sigma < 0.0:
            raise ValueError("tail_cavitation_sigma must be non-negative")
        if not (0.0 < self.tail_downweight <= 1.0):
            raise ValueError("tail_downweight must lie in (0, 1]")
        if self.max_abs_kt <= 0.0 or self.max_abs_kq <= 0.0:
            raise ValueError("plausibility bounds must be positive")
        if self.max_condition_proxy <= 1.0:
            raise ValueError("max_condition_proxy must exceed one")
        if self.ridge_lambda < 0.0:
            raise ValueError("ridge_lambda must be non-negative")


@dataclass(frozen=True)
class TargetSelection:
    """Which taps belong to the target condition and which may donate.

    ``target_runs`` selects a whole tunnel run (or several).  ``target_point``
    selects an operating point ``(J, sigma_n, Re_1e6, P/D)``; a ``None`` entry
    disables matching on that channel.  ``neighbor_runs`` pins the donor runs;
    when empty, donors are those inside ``PredictionPolicy.neighbor_radius`` of
    the target operating centroid in scaled operating coordinates.
    """

    target_runs: tuple[str, ...] = ()
    target_point: tuple[float | None, float | None, float | None, float | None] | None = None
    neighbor_runs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.target_runs and self.target_point is None:
            raise ValueError("a target run id or target operating point is required")
        if self.target_point is not None and len(self.target_point) != 4:
            raise ValueError("target_point must contain (J, sigma_n, Re_1e6, P/D)")

    @property
    def label(self) -> str:
        if self.target_runs:
            return "runs:" + ",".join(self.target_runs)
        point = self.target_point or ()
        rendered = ",".join("*" if v is None else f"{float(v):.6f}" for v in point)
        return f"point:{rendered}"


@dataclass(frozen=True)
class QuarantinedPredictionSample:
    """Record of a target/donor tap excluded before the prediction fit."""

    sample_id: str
    run_id: str
    reason: str
    acoustic_db: float


@dataclass(frozen=True)
class ConditionPrediction:
    """Version-bound target-condition Kt/Kq prediction or a supplement verdict."""

    target_label: str
    policy_version: str
    revision: int
    status: str
    decision: str
    allow_predict: bool
    reason: str
    predicted_kt: float | None
    predicted_kq: float | None
    target_features: tuple[float, ...]
    target_point_raw: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    kq_coefficients: tuple[float, ...]
    kq_intercept: float
    support_count: int
    target_valid_count: int
    neighbor_valid_count: int
    target_tail_count: int
    neighbor_tail_count: int
    donor_weight_share: float
    quarantined: tuple[QuarantinedPredictionSample, ...]
    dead_taps: int
    padding_skipped: int
    residual_rms: float
    kq_residual_rms: float
    condition_proxy: float
    prediction_digest: str
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def kt_prediction(self) -> float | None:
        """Alias matching the hydrodynamic coefficient naming used by clients."""
        return self.predicted_kt

    @property
    def kq_prediction(self) -> float | None:
        """Alias matching the hydrodynamic coefficient naming used by clients."""
        return self.predicted_kq
