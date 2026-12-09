# Interface & Data Specification (`prop_cav_reduce`)

## Hydrodynamic Sample Schema

Each cavitation tunnel observation contains:

| Field | Type | Description |
| --- | --- | --- |
| `sample_id` | `str` | Unique tap measurement identifier |
| `run_id` | `str` | Cavitation tunnel run identifier |
| `blade_seq` | `int` | Blade passage sequence index |
| `tap_id` | `str` | Pressure tap channel identifier |
| `timestamp_ms` | `int` | Acquisition timestamp in epoch milliseconds |
| `advance_ratio` | `float` | Advance coefficient $J$ |
| `cavitation_number` | `float` | Tunnel cavitation number $\sigma_n$ |
| `reynolds_e6` | `float` | Reynolds number scaled by $10^6$ |
| `pitch_ratio` | `float` | Propeller pitch-to-diameter ratio $P/D$ |
| `kt_measured` | `float` | Measured thrust coefficient $K_T$ |
| `kq_measured` | `float` | Measured torque coefficient $K_Q$ |
| `acoustic_db` | `float` | Tip-vortex acoustic emission level (dB) |
| `is_padding` | `bool` | Structural micro-batch alignment slot marker |

Polynomial feature vector $\phi$:
`[advance_ratio, cavitation_number, J^2, sigma_n^2, J * sigma_n, log1p(reynolds_e6), pitch_ratio]`.

## CLI Commands (`python3 -m prop_cav_reduce.cli`)

- `demo`: Runs an end-to-end cavitation tunnel batch demonstration with dead-tap isolation, padding masking, acoustic spike gating, SQLite WAL commit, and five-way parity diagnostics.
- `bench --items 1500 --batch-size 50`: Benchmarks linear scaling and `tracemalloc` peak memory across `N/2` and `N` samples.
- `fault-replay` (alias `fuzz`): Replays adversarial boundary conditions (offset cancellation, zero-variance channels, all-padding micro-batches, future-window leakage, tip-vortex spikes vs. low-sigma cavitation tails, policy rollback, and late retraction).
- `predict --target-run RUN-000` (or `--target-point "J,sigma,Re,P/D"`, `*` = unspecified): Predicts a sparse target condition's Kt/Kq from healthy neighbouring-condition taps, or returns a supplement decision. `--neighbor-run` pins donors.
- `serve --host 0.0.0.0 --port 8000`: Launches `ThreadingHTTPServer`.

## HTTP API Endpoints

| Method | Path | Purpose | Status Codes |
| --- | --- | --- | --- |
| `GET` | `/healthz` | Liveness and storage check | `200` |
| `GET` | `/routes` | Route inventory | `200` |
| `GET` | `/api/v1/hydro/state` | Active policy version, revision, and latest checkpoint | `200` |
| `POST` | `/api/v1/hydro/batches` | Ingest, reduce, gate, and commit a tunnel batch | `200`, `400`, `409`, `422` |
| `POST` | `/api/v1/hydro/predictions` | Predict a sparse target condition or defer to supplemental taps | `200`, `400`, `409`, `422` |
| `POST` | `/api/v1/hydro/policies/rollback` | Roll back active policy and freeze superseded state | `200`, `400`, `404`, `409` |
| `GET` | `/api/v1/hydro/audit` | Commit ledger, prediction records, quarantined spikes, and frozen batches | `200` |

## Target-Condition Prediction

Request shape for `POST /api/v1/hydro/predictions`:

```json
{
  "batch_id": "P-1",
  "policy_version": "v1.0-baseline",
  "target_runs": ["RUN-000"],
  "target_point": [0.52, 1.2, null, null],
  "neighbor_runs": ["RUN-003"],
  "samples": [ ... ]
}
```

Provide `target_runs` or `target_point` (`null`/`*` leaves a channel free to be taken from the target centroid). The response `status` is one of:

| Status | `allow_predict` | Meaning |
| --- | --- | --- |
| `PREDICT_TARGET_ONLY` | `true` | Target owns enough healthy taps; fit from target taps only. |
| `PREDICT_WITH_NEIGHBORS` | `true` | Sparse target; healthy neighbours donate at `neighbor_weight`. |
| `WAIT_SUPPLEMENT` | `false` | Joined support too small, donor share too high, or fit unstable. |
| `INSUFFICIENT_TARGET` | `false` | Target has no valid (healthy) tap. |

When `allow_predict` is `false`, `predicted_kt` and `predicted_kq` are always `null`; the verdict is recorded idempotently in the ledger so a replay cannot emit a second prediction.
