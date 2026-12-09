# Architecture & Design (`prop_cav_reduce`)

## Domain Overview

Cavitation water tunnel experiments capture hydrodynamic measurements across varying advance ratios ($J$), cavitation numbers ($\sigma_n$), Reynolds numbers ($Re$), and blade pitch ratios ($P/D$) to estimate thrust ($K_T$) and torque ($K_Q$) regression models. Tunnel streams arrive across distributed pressure-tap shards, uneven micro-batches, and asynchronous run sequences.

`prop_cav_reduce` enforces deterministic numerical equivalence across batching layouts, shard boundaries, and sample permutations while isolating dead pressure-tap readings, padding slots, and out-of-window telemetry.

## Dependency Graph (Strict DAG)

```
tunnel_run_intake ──┐
                    ├──▶ cavitation_norm ──▶ blade_shard_sum ──▶ thrust_coeff_accum ──▶ vortex_outlier_gate
hydro_ckpt_wal ─────┘                                                                            │
       ▲                                                                                         │
       └─────────── coordinator & prop_parity_suite & target_condition_predict ◀────────────────┘
```

`target_condition_predict` sits on top of `cavitation_norm`, `blade_shard_sum`, and the WAL ledger: it normalises only hygiene-screened rows, fits weighted ridge normal equations (Kt and Kq independently), and turns the result into a version-bound prediction or a supplement decision.

All cross-package imports go through public package facades (`contracts.py`, `service.py`, `__init__.py`).

## Version & Checkpoint Propagation

1. `hydro_ckpt_wal` stores active tunnel operating-condition policy versions (`v1.0-baseline`, `v2.0-high-cav`, or custom registered policies) and monotonically increasing ledger revisions in SQLite WAL mode.
2. Downstream stages (`cavitation_norm`, `blade_shard_sum`, `thrust_coeff_accum`, `vortex_outlier_gate`) bind every intermediate artifact to the active `policy_version` and `revision`.
3. When a policy rollback or late batch retraction occurs in `hydro_ckpt_wal`, superseded batch commits and checkpoints are marked `FROZEN`, preventing stale accumulated gradients or outdated shard moments from contaminating subsequent updates.

## Numerical Consistency Strategy

- **Window & Mask Isolation**: Out-of-window runs (future timestamps or expired late runs) are rejected before feature extraction. Structural padding slots receive `valid_mask = 0` and zero contribution across normalization, moment reduction, and gradient steps.
- **High-Offset Stability**: Normalization and shard statistics use anchor-shifted centered deviations and high-precision parallel moment merging so large baseline offsets do not cancel significant digits.
- **Invariant Reduction**: Valid records are ordered by canonical tunnel key `(run_id, blade_seq, tap_id, sample_id)` and accumulated without local micro-batch averaging bias, ensuring single-item, micro-batch, full-batch, shuffled, and sharded runs converge to matching normal-equation solutions and gradient updates.

## Sparse Target-Condition Prediction

When a target condition (a run or an operating point) has too few healthy taps, its Kt/Kq is unstable if fit alone, while blindly pooling a neighbouring condition pulls the low-pressure tail toward the neighbours' normal region. `target_condition_predict` resolves this with four ordering rules:

1. **Row-local hygiene before statistics.** Padding, dead pressure taps, non-finite readings, acoustic tip-vortex spikes, and implausible coefficients are dropped per row *before* the standardizer is formed, so a spike or bad hole cannot move the mean/scale of the surviving rows.
2. **Weight-independent donor selection.** Neighbours are selected by scaled operating-point distance over the hygienic pool, up to `max_neighbor_samples`; donor weighting is fixed by `neighbor_weight`. Adding a spike/dead row to a neighbouring condition therefore cannot change which clean donors are chosen or how the prediction is formed.
3. **Canonical, order-free reduction.** Surviving rows are sorted by canonical tunnel key and reduced with `math.fsum`, then solved with the high-precision ridge solver; shuffling or re-slicing healthy taps is bit-for-bit invariant.
4. **Leg gating.** A numeric prediction is issued only when the target owns a valid tap, joined support reaches `min_support_samples`, donor weighted share is below `max_donor_share`, and the fit is finite, plausible, and well-conditioned. Otherwise the verdict is `WAIT_SUPPLEMENT`/`INSUFFICIENT_TARGET` with `predicted_kt = predicted_kq = null`.

Target precedence means a condition with at least `target_sufficient_samples` healthy taps is fit from target taps only; neighbours are never mixed in. Low-sigma cavitation tails (`cavitation_number <= tail_cavitation_sigma`) are downweighted to `tail_downweight` rather than discarded, so a borrowed neighbourhood cannot mask the low-pressure long tail. The ledger's single SQLite connection is serialised by a reentrant lock, so concurrent voyages sharing one service cannot interleave transactions or contaminate each other's support sets.
