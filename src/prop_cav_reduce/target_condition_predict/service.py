"""Sparse target-condition thrust/torque prediction with neighbour donors.

Design invariants
-----------------
* **Row-local hygiene first.**  Padding, dead pressure taps, non-finite
  readings, acoustic spikes, and implausible coefficients are excluded *before*
  feature statistics are formed.  Their signatures therefore never reach the
  standardizer or the fit.
* **Weight-independent donor selection.**  Neighbours are chosen by scaled
  operating-point distance over the *already hygienic* candidate pool.  Mixing a
  spike or a dead hole into a neighbouring condition cannot change which clean
  donor rows are selected or how they are weighted, so the prediction is
  unchanged.
* **Permutation/split invariance.**  Valid rows are ordered by canonical tunnel
  key and reduced with ``math.fsum`` (order-independent) before a high-precision
  ridge solve.  Reordering or re-slicing healthy taps yields the same result.
* **Target precedence.**  A target with enough healthy taps is fit from target
  taps only, so neighbours cannot perturb it.
* **Leg gating.**  A numeric prediction is issued only when the target owns a
  valid tap, joined support is large enough, the donor weighted share is
  bounded, and the fit is finite/plausible.  Otherwise the verdict is
  ``WAIT_SUPPLEMENT`` (or ``INSUFFICIENT_TARGET``), with no predicted value.
* **Long-tail preservation.**  Low-sigma cavitation tails are downweighted, not
  discarded, so borrowing neighbours cannot mask the low-pressure region.
"""

import hashlib
import math
from typing import Sequence

from prop_cav_reduce.blade_shard_sum.contracts import ShardMoments
from prop_cav_reduce.blade_shard_sum.service import solve_normal_equations
from prop_cav_reduce.cavitation_norm.contracts import (
    POLY_FEATURE_NAMES,
    FeatureScaleStats,
    NormalizedSample,
    NormPolicyConfig,
)
from prop_cav_reduce.cavitation_norm.service import (
    compute_shifted_feature_stats,
    extract_poly_features,
    normalize_tunnel_samples,
)
from prop_cav_reduce.hydro_ckpt_wal.contracts import StalePolicyError
from prop_cav_reduce.tunnel_run_intake.contracts import TunnelSample, WindowGateConfig
from prop_cav_reduce.tunnel_run_intake.service import parse_tunnel_sample, slice_micro_batches

from .contracts import (
    STATUS_INSUFFICIENT_TARGET,
    STATUS_PREDICT_TARGET_ONLY,
    STATUS_PREDICT_WITH_NEIGHBORS,
    STATUS_WAIT_SUPPLEMENT,
    ConditionPrediction,
    PredictionPolicy,
    QuarantinedPredictionSample,
    TargetSelection,
)

_FEATURE_DIM = len(POLY_FEATURE_NAMES)
_OPS_FIELDS = ("advance_ratio", "cavitation_number", "reynolds_e6", "pitch_ratio")


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

def _poly_from_ops(j_val: float, sig_val: float, re6: float, pitch: float) -> tuple[float, ...]:
    """Build the polynomial feature row from raw operating channels consistently."""
    return (
        j_val,
        sig_val,
        j_val * j_val,
        sig_val * sig_val,
        j_val * sig_val,
        math.log1p(max(re6, 0.0)),
        pitch,
    )


def _ops_centroid(rows: Sequence[NormalizedSample]) -> tuple[float, float, float, float]:
    """Weighted centroid of the four raw operating channels of healthy rows."""
    total = math.fsum(r.weight for r in rows)
    if total <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    return (
        math.fsum(r.weight * float(r.raw_poly[0]) for r in rows) / total,
        math.fsum(r.weight * float(r.raw_poly[1]) for r in rows) / total,
        math.expm1(math.fsum(r.weight * float(r.raw_poly[5]) for r in rows) / total),
        math.fsum(r.weight * float(r.raw_poly[6]) for r in rows) / total,
    )


def _target_raw_poly(
    selection: TargetSelection,
    target_rows: Sequence[NormalizedSample],
) -> tuple[float, ...]:
    """Resolve the target feature row, consistently filling unspecified channels.

    A run-selected target is evaluated at the weighted operating centroid of its
    healthy taps; the polynomial is rebuilt from those channels so ``J^2`` equals
    ``(mean J)^2`` rather than the mean of each channel.  For a partial operating
    point, any ``None`` channel is taken from that same centroid, so pinning only
    J and sigma does not silently zero Re/P/D and extrapolate outside the
    observed envelope.
    """
    cen_j, cen_sig, cen_re, cen_pitch = _ops_centroid(target_rows)
    if selection.target_point is None:
        return _poly_from_ops(cen_j, cen_sig, cen_re, cen_pitch)
    point = selection.target_point
    j_val = float(point[0]) if point[0] is not None else cen_j
    sig_val = float(point[1]) if point[1] is not None else cen_sig
    re6 = float(point[2]) if point[2] is not None else cen_re
    pitch = float(point[3]) if point[3] is not None else cen_pitch
    return _poly_from_ops(j_val, sig_val, re6, pitch)


def _standardize(raw_poly: Sequence[float], stats: FeatureScaleStats) -> tuple[float, ...]:
    return tuple(
        (float(raw_poly[i]) - stats.means[i]) / stats.stds[i] for i in range(_FEATURE_DIM)
    )


def _predict(coeffs: Sequence[float], intercept: float, features: Sequence[float]) -> float:
    return intercept + math.fsum(w * x for w, x in zip(coeffs, features))


# ---------------------------------------------------------------------------
# Weighted centered moments and ridge solve
# ---------------------------------------------------------------------------

def _replace_response(row: NormalizedSample, response: float) -> NormalizedSample:
    return NormalizedSample(
        sample_id=row.sample_id,
        run_id=row.run_id,
        blade_seq=row.blade_seq,
        tap_id=row.tap_id,
        policy_version=row.policy_version,
        canonical_key=row.canonical_key,
        features=row.features,
        raw_poly=row.raw_poly,
        target_kt=response,
        target_kq=row.target_kq,
        cavitation_number=row.cavitation_number,
        acoustic_db=row.acoustic_db,
        valid_mask=row.valid_mask,
        weight=row.weight,
        isolation_reason=row.isolation_reason,
    )


def _replace_weight(row: NormalizedSample, weight: float) -> NormalizedSample:
    return NormalizedSample(
        sample_id=row.sample_id,
        run_id=row.run_id,
        blade_seq=row.blade_seq,
        tap_id=row.tap_id,
        policy_version=row.policy_version,
        canonical_key=row.canonical_key,
        features=row.features,
        raw_poly=row.raw_poly,
        target_kt=row.target_kt,
        target_kq=row.target_kq,
        cavitation_number=row.cavitation_number,
        acoustic_db=row.acoustic_db,
        valid_mask=row.valid_mask,
        weight=weight,
        isolation_reason=row.isolation_reason,
    )


def _empty_moments(feature_dim: int) -> ShardMoments:
    zeros = (0.0,) * feature_dim
    return ShardMoments(
        "pred-weighted", "", 0, feature_dim, zeros, 0.0, 0.0, zeros,
        tuple(zeros for _ in range(feature_dim)), zeros, 0.0, 0.0,
        hashlib.sha256(b"empty-weighted-moments").hexdigest()[:16],
    )


def _weighted_moments(rows: Sequence[NormalizedSample]) -> ShardMoments:
    """Weighted centered first/second moments over valid, weighted rows.

    ``math.fsum`` makes every sum independent of row order, so shuffling or
    re-slicing the input cannot change the moments.
    """
    valid = sorted(
        (r for r in rows if r.valid_mask == 1 and r.weight > 0.0),
        key=lambda s: s.canonical_key,
    )
    if not valid:
        return _empty_moments(_FEATURE_DIM)

    weights = [float(r.weight) for r in valid]
    xs = [tuple(float(v) for v in r.features) for r in valid]
    ys = [float(r.target_kt) for r in valid]
    kqs = [float(r.target_kq) for r in valid]
    w_sum = math.fsum(weights)
    if w_sum <= 0.0:
        return _empty_moments(_FEATURE_DIM)

    mean_x = [math.fsum(w * x[j] for w, x in zip(weights, xs)) / w_sum for j in range(_FEATURE_DIM)]
    mean_y = math.fsum(w * y for w, y in zip(weights, ys)) / w_sum
    mean_kq = math.fsum(w * k for w, k in zip(weights, kqs)) / w_sum

    # Collect every term and sum exactly once with ``fsum`` so the moments are
    # bit-for-bit independent of the row order they arrived in.
    xx_terms = [[[] for _ in range(_FEATURE_DIM)] for _ in range(_FEATURE_DIM)]
    xy_terms: list[list[float]] = [[] for _ in range(_FEATURE_DIM)]
    yy_terms: list[float] = []
    for w, x, y in zip(weights, xs, ys):
        dx = [x[j] - mean_x[j] for j in range(_FEATURE_DIM)]
        dy = y - mean_y
        yy_terms.append(w * dy * dy)
        for j in range(_FEATURE_DIM):
            xy_terms[j].append(w * dx[j] * dy)
            for k in range(j, _FEATURE_DIM):
                xx_terms[j][k].append(w * dx[j] * dx[k])
    cov_xx = [[math.fsum(xx_terms[j][k]) if k >= j else math.fsum(xx_terms[k][j])
               for k in range(_FEATURE_DIM)] for j in range(_FEATURE_DIM)]
    cov_xy = [math.fsum(xy_terms[j]) for j in range(_FEATURE_DIM)]
    m2_y = math.fsum(yy_terms)

    mean_x_f = tuple(mean_x)
    cov_xx_f = tuple(tuple(v for v in row) for row in cov_xx)
    cov_xy_f = tuple(cov_xy)
    digest_payload = "|".join(
        f"{v:.12g}" for v in (*mean_x_f, mean_y, mean_kq, *cov_xy_f)
    )
    return ShardMoments(
        "pred-weighted",
        valid[0].policy_version,
        len(valid),
        _FEATURE_DIM,
        mean_x_f,
        mean_y,
        mean_kq,
        tuple(cov_xx_f[j][j] for j in range(_FEATURE_DIM)),
        cov_xx_f,
        cov_xy_f,
        m2_y,
        w_sum,
        hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16],
    )


def _parse_input(raw_samples: Sequence[TunnelSample | dict]) -> tuple[list[TunnelSample], int]:
    parsed: list[TunnelSample] = []
    invalid = 0
    for entry in raw_samples:
        if isinstance(entry, TunnelSample):
            parsed.append(entry)
        else:
            try:
                parsed.append(parse_tunnel_sample(entry))
            except (TypeError, ValueError):
                invalid += 1
    return parsed, invalid


def _ops_vector(sample: TunnelSample) -> tuple[float, float, float, float]:
    return tuple(float(getattr(sample, field)) for field in _OPS_FIELDS)  # type: ignore[return-value]


def _select_conditions(
    samples: Sequence[TunnelSample],
    selection: TargetSelection,
    atol: float,
) -> tuple[list[TunnelSample], list[TunnelSample]]:
    if selection.target_runs:
        target_ids = set(selection.target_runs)
        target = [s for s in samples if s.run_id in target_ids]
        rest = [s for s in samples if s.run_id not in target_ids]
        return target, rest

    point = selection.target_point or ()
    target, rest = [], []
    for s in samples:
        vector = _ops_vector(s)
        ok = True
        for idx, want in enumerate(point):
            if want is not None and abs(vector[idx] - float(want)) > atol:
                ok = False
                break
        (target if ok else rest).append(s)
    return target, rest


def _hygiene_reason(sample: TunnelSample, policy: PredictionPolicy, norm_cfg: NormPolicyConfig) -> str:
    """Return a row-local exclusion reason (``""`` when the row is healthy).

    Precedence: dead sentinel/dead tap first (its readings are meaningless),
    then an acoustic tip-vortex spike (even if its Kt looks extreme), then an
    implausible but finite coefficient (a bad hole/telemetry glitch).
    """
    _, feature_reason = extract_poly_features(sample, norm_cfg)
    if feature_reason:
        return feature_reason
    if sample.acoustic_db >= policy.acoustic_spike_db:
        return "tip_vortex_acoustic_spike"
    if not (
        math.isfinite(sample.kt_measured)
        and math.isfinite(sample.kq_measured)
        and abs(sample.kt_measured) <= policy.max_abs_kt
        and abs(sample.kq_measured) <= policy.max_abs_kq
    ):
        return "implausible_coefficient"
    return ""


def _screened(
    samples: Sequence[TunnelSample],
    policy: PredictionPolicy,
    norm_cfg: NormPolicyConfig,
) -> tuple[list[TunnelSample], list[QuarantinedPredictionSample], int]:
    kept: list[TunnelSample] = []
    quarantined: list[QuarantinedPredictionSample] = []
    dead = 0
    for sample in samples:
        reason = _hygiene_reason(sample, policy, norm_cfg)
        if not reason:
            kept.append(sample)
            continue
        if reason in {"non_finite", "dead_tap_sentinel", "out_of_range", "invalid_reynolds", "implausible_coefficient"}:
            dead += 1
        else:
            quarantined.append(
                QuarantinedPredictionSample(
                    sample_id=sample.sample_id,
                    run_id=sample.run_id,
                    reason=reason,
                    acoustic_db=sample.acoustic_db,
                )
            )
    return kept, quarantined, dead


def _donor_scale(
    target: Sequence[TunnelSample],
    candidates: Sequence[TunnelSample],
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    centroid_vecs = [_ops_vector(t) for t in target]
    centroid = tuple(math.fsum(vec[i] for vec in centroid_vecs) / len(centroid_vecs) for i in range(4))
    pool_vecs = [_ops_vector(t) for t in target] + [_ops_vector(c) for c in candidates]
    scales = []
    for i in range(4):
        values = [vec[i] for vec in pool_vecs]
        span = max(values) - min(values) if values else 0.0
        scales.append(span if span > 0.0 else 1.0)
    return centroid, tuple(scales)  # type: ignore[return-value]


def _select_donors(
    target: Sequence[TunnelSample],
    candidates: Sequence[TunnelSample],
    policy: PredictionPolicy,
    pinned_runs: Sequence[str],
) -> list[TunnelSample]:
    if pinned_runs:
        pinned = set(pinned_runs)
        return [c for c in candidates if c.run_id in pinned]
    if not target or not candidates:
        return []
    centroid, scales = _donor_scale(target, candidates)

    def distance(sample: TunnelSample) -> float:
        vec = _ops_vector(sample)
        total = 0.0
        for i in range(4):
            delta = (vec[i] - centroid[i]) / max(scales[i], 1e-12)
            total += delta * delta
        return math.sqrt(total)

    ordered = sorted(((distance(c), c) for c in candidates), key=lambda p: (p[0], p[1].run_id, p[1].blade_seq, p[1].tap_id, p[1].sample_id))
    inside = [c for d, c in ordered if d <= policy.neighbor_radius]
    selected = inside if inside else [c for _, c in ordered]
    return selected[: policy.max_neighbor_samples]


# ---------------------------------------------------------------------------
# Prediction assembly
# ---------------------------------------------------------------------------

def _digest(parts: Sequence[object]) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:16]


def _defer(
    selection: TargetSelection,
    policy: PredictionPolicy,
    active_policy_version: str,
    status: str,
    reason: str,
    *,
    support_count: int,
    target_valid: int,
    neighbor_valid: int,
    target_tail: int,
    donor_share: float,
    quarantined: Sequence[QuarantinedPredictionSample],
    dead: int,
    padding: int,
    diagnostics: dict[str, float],
) -> ConditionPrediction:
    return ConditionPrediction(
        target_label=selection.label,
        policy_version=active_policy_version,
        revision=policy.revision,
        status=status,
        decision="defer_to_supplement",
        allow_predict=False,
        reason=reason,
        predicted_kt=None,
        predicted_kq=None,
        target_features=(),
        target_point_raw=tuple(
            float(v) if v is not None else 0.0 for v in (selection.target_point or ())
        ),
        coefficients=(),
        intercept=0.0,
        kq_coefficients=(),
        kq_intercept=0.0,
        support_count=support_count,
        target_valid_count=target_valid,
        neighbor_valid_count=neighbor_valid,
        target_tail_count=target_tail,
        neighbor_tail_count=0,
        donor_weight_share=donor_share,
        quarantined=tuple(quarantined),
        dead_taps=dead,
        padding_skipped=padding,
        residual_rms=0.0,
        kq_residual_rms=0.0,
        condition_proxy=0.0,
        prediction_digest=_digest((selection.label, status, reason, support_count)),
        diagnostics=diagnostics,
    )


def predict_target_condition(
    batch_id: str,
    raw_samples: Sequence[TunnelSample | dict],
    selection: TargetSelection,
    policy: PredictionPolicy,
    active_policy_version: str,
    *,
    window_cfg: WindowGateConfig | None = None,
) -> ConditionPrediction:
    """Predict a sparse target condition's Kt/Kq, borrowing healthy neighbours.

    The returned ``status``/``allow_predict`` decide whether a numeric prediction
    is safe to issue or whether the system should wait for supplemental taps.
    When ``allow_predict`` is false, ``predicted_kt``/``predicted_kq`` are
    ``None`` by construction.
    """
    if policy.policy_version != active_policy_version:
        raise StalePolicyError(
            f"prediction policy {policy.policy_version} != active ledger {active_policy_version}"
        )

    parsed, invalid_meta = _parse_input(raw_samples)

    if window_cfg is not None:
        intake = slice_micro_batches(
            batch_id=batch_id,
            raw_samples=parsed,
            micro_batch_size=max(1, len(parsed)),
            window_cfg=window_cfg,
            pad_to_multiple=False,
        )
        accepted = [s for s in intake.accepted if not s.is_padding]
        padding = intake.padding_slots
    else:
        accepted = [s for s in parsed if not s.is_padding]
        padding = sum(1 for s in parsed if s.is_padding)

    norm_cfg = NormPolicyConfig(
        policy_version=active_policy_version,
        revision=policy.revision,
        is_frozen=False,
    )

    target_raw, donor_raw = _select_conditions(accepted, selection, policy.target_atol)
    target_clean, target_quarantined, target_dead = _screened(target_raw, policy, norm_cfg)
    donor_clean, donor_quarantined, donor_dead = _screened(donor_raw, policy, norm_cfg)
    quarantined = [*target_quarantined, *donor_quarantined]

    target_tail = sum(
        1
        for s in target_clean
        if s.cavitation_number <= policy.tail_cavitation_sigma
    )

    if not target_clean:
        return _defer(
            selection, policy, active_policy_version, STATUS_INSUFFICIENT_TARGET,
            "no_valid_target_taps",
            support_count=len(donor_clean), target_valid=0, neighbor_valid=len(donor_clean),
            target_tail=0, donor_share=0.0, quarantined=quarantined,
            dead=target_dead + donor_dead, padding=padding,
            diagnostics={"invalid_metadata": float(invalid_meta)},
        )

    target_only = len(target_clean) >= policy.target_sufficient_samples
    if target_only:
        fit_target = target_clean
        fit_donors: list[TunnelSample] = []
        status = STATUS_PREDICT_TARGET_ONLY
        reason = "target_sufficient_target_only_fit"
    else:
        donors = _select_donors(target_clean, donor_clean, policy, selection.neighbor_runs)
        if len(donors) < policy.min_neighbor_samples:
            return _defer(
                selection, policy, active_policy_version, STATUS_WAIT_SUPPLEMENT,
                "insufficient_neighbor_taps",
                support_count=len(target_clean) + len(donors), target_valid=len(target_clean),
                neighbor_valid=len(donors), target_tail=target_tail, donor_share=0.0,
                quarantined=quarantined, dead=target_dead + donor_dead, padding=padding,
                diagnostics={"required_neighbor_samples": float(policy.min_neighbor_samples)},
            )
        fit_target = target_clean
        fit_donors = donors
        status = STATUS_PREDICT_WITH_NEIGHBORS
        reason = "sparse_target_neighbor_donated_fit"

    fit_raw = [*fit_target, *fit_donors]
    support_count = len(fit_raw)
    if status == STATUS_PREDICT_WITH_NEIGHBORS and support_count < policy.min_support_samples:
        return _defer(
            selection, policy, active_policy_version, STATUS_WAIT_SUPPLEMENT,
            "insufficient_valid_support",
            support_count=support_count, target_valid=len(target_clean),
            neighbor_valid=len(fit_donors), target_tail=target_tail, donor_share=0.0,
            quarantined=quarantined, dead=target_dead + donor_dead, padding=padding,
            diagnostics={"required_support": float(policy.min_support_samples)},
        )

    # Feature statistics are built strictly from the rows that will be fit, so
    # excluded spikes/holes and unselected donors cannot shift the standardizer.
    stats = compute_shifted_feature_stats(fit_raw, norm_cfg)
    norm_batch = normalize_tunnel_samples(batch_id, fit_raw, norm_cfg, stats=stats)
    target_ids = {s.sample_id for s in fit_target}
    donor_ids = {s.sample_id for s in fit_donors}

    weighted_rows: list[NormalizedSample] = []
    neighbor_tail = 0
    for row in sorted(norm_batch.samples, key=lambda s: s.canonical_key):
        if row.valid_mask == 0:
            continue
        is_tail = row.cavitation_number <= policy.tail_cavitation_sigma
        if row.sample_id in donor_ids:
            weight = policy.neighbor_weight
            if is_tail:
                neighbor_tail += 1
        else:
            weight = policy.tail_downweight if is_tail else 1.0
        weighted_rows.append(_replace_weight(row, weight))

    total_weight = math.fsum(r.weight for r in weighted_rows)
    donor_weight = math.fsum(r.weight for r in weighted_rows if r.sample_id in donor_ids)
    donor_share = donor_weight / total_weight if total_weight > 0.0 else 0.0

    if donor_share > policy.max_donor_share:
        return _defer(
            selection, policy, active_policy_version, STATUS_WAIT_SUPPLEMENT,
            "donor_share_dominates_target",
            support_count=support_count, target_valid=len(target_clean),
            neighbor_valid=len(fit_donors), target_tail=target_tail, donor_share=donor_share,
            quarantined=quarantined, dead=target_dead + donor_dead, padding=padding,
            diagnostics={"max_donor_share": policy.max_donor_share},
        )

    kt_moments = _weighted_moments(weighted_rows)
    kq_moments = _weighted_moments([_replace_response(r, r.target_kq) for r in weighted_rows])
    kt_sol = solve_normal_equations(kt_moments, ridge_lambda=policy.ridge_lambda)
    kq_sol = solve_normal_equations(kq_moments, ridge_lambda=policy.ridge_lambda)

    target_rows_weighted = [r for r in weighted_rows if r.sample_id in target_ids]
    if not target_rows_weighted:  # defensive: target rows always survive hygiene
        target_rows_weighted = [r for r in weighted_rows if r.sample_id not in donor_ids]
    target_raw_poly = _target_raw_poly(selection, target_rows_weighted)
    target_poly = _standardize(target_raw_poly, stats)

    pred_kt = _predict(kt_sol.coefficients, kt_sol.intercept, target_poly)
    pred_kq = _predict(kq_sol.coefficients, kq_sol.intercept, target_poly)

    plausible = (
        math.isfinite(pred_kt)
        and math.isfinite(pred_kq)
        and abs(pred_kt) <= policy.max_abs_kt
        and abs(pred_kq) <= policy.max_abs_kq
        and math.isfinite(kt_sol.condition_proxy)
        and kt_sol.condition_proxy <= policy.max_condition_proxy
    )
    if not plausible:
        return _defer(
            selection, policy, active_policy_version, STATUS_WAIT_SUPPLEMENT,
            "unstable_or_implausible_fit",
            support_count=support_count, target_valid=len(target_clean),
            neighbor_valid=len(fit_donors), target_tail=target_tail, donor_share=donor_share,
            quarantined=quarantined, dead=target_dead + donor_dead, padding=padding,
            diagnostics={"condition_proxy": kt_sol.condition_proxy, "predicted_kt": pred_kt},
        )

    return ConditionPrediction(
        target_label=selection.label,
        policy_version=active_policy_version,
        revision=policy.revision,
        status=status,
        decision="issue_prediction",
        allow_predict=True,
        reason=reason,
        predicted_kt=pred_kt,
        predicted_kq=pred_kq,
        target_features=target_poly,
        target_point_raw=target_raw_poly,
        coefficients=kt_sol.coefficients,
        intercept=kt_sol.intercept,
        kq_coefficients=kq_sol.coefficients,
        kq_intercept=kq_sol.intercept,
        support_count=support_count,
        target_valid_count=len(target_clean),
        neighbor_valid_count=len(fit_donors),
        target_tail_count=target_tail,
        neighbor_tail_count=neighbor_tail,
        donor_weight_share=donor_share,
        quarantined=tuple(quarantined),
        dead_taps=target_dead + donor_dead,
        padding_skipped=padding,
        residual_rms=kt_sol.residual_rms,
        kq_residual_rms=kq_sol.residual_rms,
        condition_proxy=kt_sol.condition_proxy,
        prediction_digest=_digest(
            (
                selection.label,
                status,
                f"{pred_kt:.12g}",
                f"{pred_kq:.12g}",
                support_count,
                len(target_clean),
                len(fit_donors),
            )
        ),
        diagnostics={
            "invalid_metadata": float(invalid_meta),
            "required_support": float(policy.min_support_samples),
        },
    )
