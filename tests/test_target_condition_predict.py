import math
import random
import unittest

from prop_cav_reduce.hydro_ckpt_wal import StalePolicyError
from prop_cav_reduce.prop_parity_suite import generate_synthetic_tunnel_runs
from prop_cav_reduce.target_condition_predict import (
    STATUS_INSUFFICIENT_TARGET,
    STATUS_PREDICT_TARGET_ONLY,
    STATUS_PREDICT_WITH_NEIGHBORS,
    STATUS_WAIT_SUPPLEMENT,
    ConditionPrediction,
    PredictionPolicy,
    TargetSelection,
    predict_target_condition,
)
from prop_cav_reduce.tunnel_run_intake import TunnelSample, WindowGateConfig


def _policy(**overrides) -> PredictionPolicy:
    kwargs = dict(
        policy_version="v1.0-baseline",
        revision=1,
        target_sufficient_samples=6,
        min_support_samples=8,
        min_neighbor_samples=2,
        max_neighbor_samples=12,
        neighbor_weight=0.5,
        neighbor_radius=2.0,
        max_donor_share=0.9,
        tail_cavitation_sigma=0.45,
        tail_downweight=0.65,
        acoustic_spike_db=132.0,
        max_abs_kt=2.5,
        max_abs_kq=0.5,
        ridge_lambda=1e-4,
    )
    kwargs.update(overrides)
    return PredictionPolicy(**kwargs)


def _sparse_fixture(target_run: str = "RUN-000", keep: int = 3):
    base = generate_synthetic_tunnel_runs(70, seed=2026, include_padding=False)
    target = [s for s in base if s.run_id == target_run][:keep]
    rest = [s for s in base if s.run_id != target_run]
    return target, rest


def _true_kt(j: float, sig: float, re6: float, pitch: float) -> float:
    return (
        0.58
        - 0.36 * j
        + 0.035 * sig
        - 0.08 * j * j
        + 0.025 * math.log1p(re6)
        + 0.11 * (pitch - 1.0)
    )


def _true_kq(j: float, sig: float, pitch: float) -> float:
    return 0.072 - 0.042 * j + 0.004 * sig + 0.015 * (pitch - 1.0)


class TestTargetConditionPredict(unittest.TestCase):
    def test_sparse_target_borrows_neighbours_and_predicts_accurately(self) -> None:
        target, rest = _sparse_fixture()
        result = predict_target_condition(
            "SPARSE", [*target, *rest], TargetSelection(target_runs=("RUN-000",)),
            _policy(), "v1.0-baseline",
        )
        self.assertTrue(result.allow_predict)
        self.assertEqual(result.status, STATUS_PREDICT_WITH_NEIGHBORS)
        self.assertEqual(result.target_valid_count, 3)
        self.assertGreaterEqual(result.neighbor_valid_count, 2)

        j = math.fsum(s.advance_ratio for s in target) / len(target)
        sig = math.fsum(s.cavitation_number for s in target) / len(target)
        re6 = math.fsum(s.reynolds_e6 for s in target) / len(target)
        pitch = math.fsum(s.pitch_ratio for s in target) / len(target)
        self.assertLess(abs(result.predicted_kt - _true_kt(j, sig, re6, pitch)), 5e-3)
        self.assertLess(abs(result.predicted_kq - _true_kq(j, sig, pitch)), 1e-3)

    def test_target_without_valid_taps_never_issues_a_prediction(self) -> None:
        _, rest = _sparse_fixture()
        dead_target = [
            TunnelSample(
                "TGT-DEAD", "RUN-000", 0, "tap-0", 1000,
                -9999.0, 1.2, 2.0, 1.0, 0.3, 0.04, 95.0,
            )
        ]
        result = predict_target_condition(
            "DEAD", [*dead_target, *rest], TargetSelection(target_runs=("RUN-000",)),
            _policy(), "v1.0-baseline",
        )
        self.assertEqual(result.status, STATUS_INSUFFICIENT_TARGET)
        self.assertFalse(result.allow_predict)
        self.assertIsNone(result.predicted_kt)
        self.assertIsNone(result.predicted_kq)

    def test_neighbour_spikes_and_bad_holes_do_not_change_prediction(self) -> None:
        target, rest = _sparse_fixture()
        base = predict_target_condition(
            "BASE", [*target, *rest], TargetSelection(target_runs=("RUN-000",)),
            _policy(), "v1.0-baseline",
        )
        neighbor_run = "RUN-003"
        spike = TunnelSample(
            "N-SPIKE", neighbor_run, 50, "tap-spike", 1000,
            0.8, 1.5, 2.0, 1.0, 2.8, 0.3, 150.0,
        )
        dead = TunnelSample(
            "N-DEAD", neighbor_run, 51, "tap-dead", 1000,
            -9999.0, 1.5, 2.0, 1.0, 0.3, 0.04, 95.0,
        )
        contaminated = predict_target_condition(
            "CONTAM", [*target, *rest, spike, dead], TargetSelection(target_runs=("RUN-000",)),
            _policy(), "v1.0-baseline",
        )
        self.assertEqual(contaminated.predicted_kt, base.predicted_kt)
        self.assertEqual(contaminated.predicted_kq, base.predicted_kq)
        self.assertEqual(contaminated.support_count, base.support_count)
        self.assertEqual(contaminated.dead_taps, base.dead_taps + 1)
        self.assertIn("N-SPIKE", {q.sample_id for q in contaminated.quarantined})

    def test_shuffled_healthy_points_are_bit_for_bit_invariant(self) -> None:
        target, rest = _sparse_fixture()
        samples = [*target, *rest]
        reference = predict_target_condition(
            "REF", samples, TargetSelection(target_runs=("RUN-000",)), _policy(), "v1.0-baseline",
        )
        for seed in range(4):
            shuffled = list(samples)
            random.Random(seed).shuffle(shuffled)
            got = predict_target_condition(
                "SHUF", shuffled, TargetSelection(target_runs=("RUN-000",)), _policy(), "v1.0-baseline",
            )
            self.assertEqual(got.predicted_kt, reference.predicted_kt)
            self.assertEqual(got.predicted_kq, reference.predicted_kq)
            self.assertEqual(got.prediction_digest, reference.prediction_digest)

    def test_target_sufficient_taps_are_fit_without_donors(self) -> None:
        base = generate_synthetic_tunnel_runs(70, seed=2026, include_padding=False)
        all_samples = list(base)
        result = predict_target_condition(
            "CLOSED", all_samples, TargetSelection(target_runs=("RUN-001",)), _policy(), "v1.0-baseline",
        )
        self.assertTrue(result.allow_predict)
        self.assertEqual(result.status, STATUS_PREDICT_TARGET_ONLY)
        self.assertEqual(result.neighbor_valid_count, 0)

        # Junk injected into other runs cannot perturb a closed target.
        junk = [
            TunnelSample("X-SPIKE", "RUN-003", 40, "t", 1000, 0.8, 1.5, 2.0, 1.0, 2.8, 0.3, 150.0),
            TunnelSample("X-DEAD", "RUN-004", 41, "t", 1000, -9999.0, 1.5, 2.0, 1.0, 0.3, 0.04, 95.0),
        ]
        contaminated = predict_target_condition(
            "CLOSED-C", all_samples + junk, TargetSelection(target_runs=("RUN-001",)),
            _policy(), "v1.0-baseline",
        )
        self.assertEqual(contaminated.predicted_kt, result.predicted_kt)
        self.assertEqual(contaminated.predicted_kq, result.predicted_kq)

    def test_insufficient_support_defers_to_supplement(self) -> None:
        target, _ = _sparse_fixture()
        tiny_neighbor = [s for s in generate_synthetic_tunnel_runs(70, seed=2026, include_padding=False)
                         if s.run_id == "RUN-001"][:2]
        result = predict_target_condition(
            "TINY", [*target, *tiny_neighbor], TargetSelection(target_runs=("RUN-000",)),
            _policy(min_support_samples=12, min_neighbor_samples=2), "v1.0-baseline",
        )
        self.assertEqual(result.status, STATUS_WAIT_SUPPLEMENT)
        self.assertFalse(result.allow_predict)
        self.assertIsNone(result.predicted_kt)

    def test_donor_share_guard_blocks_neighbor_domination(self) -> None:
        target, rest = _sparse_fixture()
        result = predict_target_condition(
            "SHARE", [*target, *rest], TargetSelection(target_runs=("RUN-000",)),
            _policy(max_donor_share=0.55), "v1.0-baseline",
        )
        self.assertFalse(result.allow_predict)
        self.assertEqual(result.status, STATUS_WAIT_SUPPLEMENT)
        self.assertEqual(result.reason, "donor_share_dominates_target")

    def test_low_sigma_tail_is_downweighted_not_dropped(self) -> None:
        target, rest = _sparse_fixture()
        result = predict_target_condition(
            "TAIL", [*target, *rest], TargetSelection(target_runs=("RUN-000",)),
            _policy(), "v1.0-baseline",
        )
        tails = [s for s in target if s.cavitation_number <= 0.45]
        if tails:
            self.assertGreaterEqual(result.target_tail_count, 1)
        # A tail sample that is still healthy must remain in the support.
        self.assertGreater(result.target_valid_count, 0)

    def test_target_point_selection_predicts_without_run_ids(self) -> None:
        _, rest = _sparse_fixture()
        point_j, point_sigma = 0.52, 1.20
        cluster = [
            TunnelSample(
                f"PT-{i}", "RUN-POINT", i, f"tap-{i}", 1000,
                point_j, point_sigma, 2.4, 1.05,
                _true_kt(point_j, point_sigma, 2.4, 1.05), 0.036, 96.0,
            )
            for i in range(3)
        ]
        result = predict_target_condition(
            "POINT", [*cluster, *rest],
            TargetSelection(target_point=(point_j, point_sigma, None, None)),
            _policy(), "v1.0-baseline",
        )
        self.assertEqual(result.target_valid_count, 3)
        self.assertTrue(result.allow_predict)
        self.assertIsNotNone(result.predicted_kt)

    def test_window_gate_excludes_future_and_padding_before_fitting(self) -> None:
        target, rest = _sparse_fixture()
        base_ts = 1_700_000_000_000
        future = TunnelSample(
            "FUT", "RUN-000", 0, "tap-0", base_ts + 99_999,
            0.7, 1.2, 2.0, 1.0, 0.32, 0.045, 95.0,
        )
        cfg = WindowGateConfig(window_start_ms=base_ts, window_end_ms=base_ts + 1000)
        result = predict_target_condition(
            "WIN", [*target, *rest, future], TargetSelection(target_runs=("RUN-000",)),
            _policy(), "v1.0-baseline", window_cfg=cfg,
        )
        self.assertTrue(result.allow_predict)
        self.assertEqual(result.target_valid_count, 3)

    def test_stale_policy_version_raises(self) -> None:
        target, rest = _sparse_fixture()
        with self.assertRaises(StalePolicyError):
            predict_target_condition(
                "STALE", [*target, *rest], TargetSelection(target_runs=("RUN-000",)),
                _policy(policy_version="v2.0-high-cav"), "v1.0-baseline",
            )

    def test_prediction_is_deterministic_and_bounded_at_scale(self) -> None:
        samples = generate_synthetic_tunnel_runs(600, seed=11, include_padding=True)
        target = [s for s in samples if s.run_id == "RUN-000"]
        # Thin the target to force the neighbour path at scale.
        data = target[:2] + [s for s in samples if s.run_id != "RUN-000"]
        first = predict_target_condition(
            "SCALE", data, TargetSelection(target_runs=("RUN-000",)), _policy(), "v1.0-baseline",
        )
        second = predict_target_condition(
            "SCALE2", data, TargetSelection(target_runs=("RUN-000",)), _policy(), "v1.0-baseline",
        )
        self.assertEqual(first.predicted_kt, second.predicted_kt)
        self.assertLessEqual(abs(first.predicted_kt), 2.5)
        self.assertLessEqual(abs(first.predicted_kq), 0.5)

    def test_policy_validation_rejects_impossible_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            PredictionPolicy(policy_version="v1", revision=1, min_support_samples=1)
        with self.assertRaises(ValueError):
            PredictionPolicy(policy_version="v1", revision=1, min_neighbor_samples=5, max_neighbor_samples=2)
        with self.assertRaises(ValueError):
            PredictionPolicy(policy_version="v1", revision=1, neighbor_weight=0.0)
        with self.assertRaises(ValueError):
            TargetSelection()
        with self.assertRaises(ValueError):
            TargetSelection(target_point=(0.7, 1.2, 2.0))


if __name__ == "__main__":
    unittest.main()
