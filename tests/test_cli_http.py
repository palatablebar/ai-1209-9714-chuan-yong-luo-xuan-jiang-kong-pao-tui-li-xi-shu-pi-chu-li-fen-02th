from dataclasses import asdict
import io
import json
from contextlib import redirect_stdout
import threading
import unittest
import urllib.request

from prop_cav_reduce.cli import main as cli_main
from prop_cav_reduce.coordinator import HydroCoordinator
from prop_cav_reduce.http_api import HydroApiRouter, create_server
from prop_cav_reduce.prop_parity_suite import generate_synthetic_tunnel_runs
from prop_cav_reduce.tunnel_run_intake import TunnelSample


class TestCliAndHttpApi(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = HydroCoordinator(":memory:")
        self.router = HydroApiRouter(self.coord)

    def tearDown(self) -> None:
        self.coord.close()

    def test_http_healthz_routes_state_and_404(self) -> None:
        status, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "ok")

        status, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(status, 200)
        self.assertIn("POST /api/v1/hydro/batches", routes["routes"])

        status, state = self.router.dispatch("GET", "/api/v1/hydro/state")
        self.assertEqual(status, 200)
        self.assertEqual(state["active_policy"]["policy_version"], "v1.0-baseline")

        status, missing = self.router.dispatch("GET", "/unknown/endpoint")
        self.assertEqual(status, 404)
        self.assertEqual(missing["error"], "not_found")

    def test_http_batch_commit_idempotency_and_conflict(self) -> None:
        samples = [asdict(s) for s in generate_synthetic_tunnel_runs(16, seed=4, include_padding=True)]
        payload = {
            "batch_id": "HTTP-B1",
            "policy_version": "v1.0-baseline",
            "expected_revision": 1,
            "batch_size": 4,
            "samples": samples,
        }
        raw = json.dumps(payload).encode("utf-8")
        status, body = self.router.dispatch("POST", "/api/v1/hydro/batches", raw)
        self.assertEqual(status, 200)
        self.assertFalse(body["receipt"]["deduplicated"])
        self.assertEqual(body["receipt"]["revision"], 2)

        status2, body2 = self.router.dispatch("POST", "/api/v1/hydro/batches", raw)
        self.assertEqual(status2, 200)
        self.assertTrue(body2["receipt"]["deduplicated"])

        stale_payload = json.dumps({**payload, "batch_id": "HTTP-B2", "expected_revision": 1}).encode("utf-8")
        status3, err = self.router.dispatch("POST", "/api/v1/hydro/batches", stale_payload)
        self.assertEqual(status3, 409)
        self.assertEqual(err["error"], "conflict")

    def test_http_prediction_endpoint_supplement_ladder_and_idempotency(self) -> None:
        base = generate_synthetic_tunnel_runs(70, seed=2026, include_padding=False)
        target = [s for s in base if s.run_id == "RUN-000"][:3]
        rest = [s for s in base if s.run_id != "RUN-000"]
        payload = {
            "batch_id": "HTTP-PRED-1",
            "policy_version": "v1.0-baseline",
            "target_runs": ["RUN-000"],
            "samples": [asdict(s) for s in [*target, *rest]],
        }
        raw = json.dumps(payload).encode("utf-8")
        status, body = self.router.dispatch("POST", "/api/v1/hydro/predictions", raw)
        self.assertEqual(status, 200)
        self.assertTrue(body["allow_predict"])
        self.assertIsNotNone(body["predicted_kt"])
        self.assertFalse(body["receipt"]["deduplicated"])

        status2, body2 = self.router.dispatch("POST", "/api/v1/hydro/predictions", raw)
        self.assertEqual(status2, 200)
        self.assertTrue(body2["receipt"]["deduplicated"])

        # A target with no valid taps must not issue a prediction.
        dead = TunnelSample(
            "DEAD-P", "RUN-000", 0, "tap-0", 1000, -9999.0, 1.2, 2.0, 1.0, 0.3, 0.04, 95.0
        )
        dead_payload = {**payload, "batch_id": "HTTP-PRED-DEAD", "samples": [asdict(dead), *[asdict(s) for s in rest]]}
        st_dead, body_dead = self.router.dispatch(
            "POST", "/api/v1/hydro/predictions", json.dumps(dead_payload).encode("utf-8")
        )
        self.assertEqual(st_dead, 200)
        self.assertFalse(body_dead["allow_predict"])
        self.assertIsNone(body_dead["predicted_kt"])
        self.assertEqual(body_dead["status"], "INSUFFICIENT_TARGET")

    def test_http_prediction_requires_target_selection(self) -> None:
        payload = json.dumps(
            {"batch_id": "HTTP-NO-TARGET", "samples": [asdict(s) for s in generate_synthetic_tunnel_runs(4)]}
        ).encode("utf-8")
        status, body = self.router.dispatch("POST", "/api/v1/hydro/predictions", payload)
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "bad_request")

    def test_concurrent_voyages_do_not_interfere(self) -> None:
        base = generate_synthetic_tunnel_runs(70, seed=2026, include_padding=False)
        serial = {}
        for target_run in ("RUN-000", "RUN-001", "RUN-002"):
            target = [s for s in base if s.run_id == target_run][:3]
            rest = [s for s in base if s.run_id != target_run]
            payload = {
                "batch_id": f"SER-{target_run}",
                "policy_version": "v1.0-baseline",
                "target_runs": [target_run],
                "samples": [asdict(s) for s in [*target, *rest]],
            }
            _, body = self.router.dispatch("POST", "/api/v1/hydro/predictions", json.dumps(payload).encode())
            serial[target_run] = (body["predicted_kt"], body["predicted_kq"])

        concurrent: dict[str, tuple] = {}
        errors: list = []

        def worker(target_run: str) -> None:
            try:
                target = [s for s in base if s.run_id == target_run][:3]
                rest = [s for s in base if s.run_id != target_run]
                payload = {
                    "batch_id": f"CON-{target_run}",
                    "policy_version": "v1.0-baseline",
                    "target_runs": [target_run],
                    "samples": [asdict(s) for s in [*target, *rest]],
                }
                status, body = self.router.dispatch(
                    "POST", "/api/v1/hydro/predictions", json.dumps(payload).encode()
                )
                concurrent[target_run] = (body["predicted_kt"], body["predicted_kq"])
                self.assertEqual(status, 200)
            except Exception as exc:  # pragma: no cover - regression surface
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(run,)) for run in serial]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        for run, values in serial.items():
            self.assertEqual(concurrent[run], values)

    def test_http_rollback_and_audit_endpoint(self) -> None:
        self.coord.ledger.activate_policy("v2.0-high-cav", expected_revision=1)
        samples = [asdict(s) for s in generate_synthetic_tunnel_runs(12, seed=6, include_padding=False)]
        b_body = json.dumps(
            {"batch_id": "HTTP-V2", "policy_version": "v2.0-high-cav", "expected_revision": 2, "samples": samples}
        ).encode("utf-8")
        st_b, _ = self.router.dispatch("POST", "/api/v1/hydro/batches", b_body)
        self.assertEqual(st_b, 200)

        rb_body = json.dumps({"target_version": "v1.0-baseline", "expected_revision": 3}).encode("utf-8")
        st_rb, rb_res = self.router.dispatch("POST", "/api/v1/hydro/policies/rollback", rb_body)
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb_res["rollback"]["frozen_batches"], 1)

        st_aud, aud = self.router.dispatch("GET", "/api/v1/hydro/audit")
        self.assertEqual(st_aud, 200)
        self.assertTrue(any(row["status"] == "FROZEN" for row in aud["batches"]))

    def test_live_ephemeral_server_smoke(self) -> None:
        server = create_server("127.0.0.1", 0, self.coord)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_cli_demo_and_bench_commands(self) -> None:
        buf_demo = io.StringIO()
        with redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertTrue(demo_out["five_way_parity"]["passed"])

        buf_bench = io.StringIO()
        with redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--items", "60", "--batch-size", "15"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_out["items"], 60)

    def test_cli_fault_replay_and_fuzz_alias(self) -> None:
        for cmd in ("fault-replay", "fuzz"):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([cmd])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["all_passed"])
