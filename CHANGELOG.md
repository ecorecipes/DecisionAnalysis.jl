# Changelog

All notable changes to `DecisionAnalysis.jl` are documented in this file.

## [0.1.7] - 2026-12-08

### Added
- Exact preposterior marginalisation (Rao–Blackwellised EVSI) for passing built-in
  `AbstractStudyDesign` objects directly to `evsi(problem, study; method=:auto, max_outcomes=4096, tail_tol=1e-14, datasets=nothing, seed=1)`:
  - Exact discrete enumeration in log-sum-exp form for `BinomialStudy`,
    `TwoArmBinomialStudy`, `OccupancyStudy`, and `CaptureRecaptureStudy` (including
    exact combinatorial normalising constants for zero-truncated binomial sums).
  - Exact upper-tail-truncated summation for `CountStudy` (Poisson and Negative
    Binomial) using `SpecialFunctions.gamma_inc` / `beta_inc`, with certified
    per-draw tail-regret truncation bounds in `details.truncation_bound`.
  - Adaptive 15-point Gauss–Kronrod (G7–K15) quadrature on the merged Gaussian
    mixture support for 1D `NormalStudy` (and 1D `MvNormalStudy`), covering
    multi-modal and heavy-tailed `SampleBelief`s cleanly.
  - Dispatch control via `method` (`:auto`, `:exact`, `:importance_sampling`),
    reporting `datasets_standard_error = 0.0`, exact draw-level delta-method
    `draws_standard_error`, `evaluation_method`, `n_outcomes`, `truncation_bound`,
    and preposterior effective sample sizes in `VOIEstimate.details`, with
    transparent fallback to `ImportanceSampling` for unsupported or high-cardinality
    designs under `:auto` and typed `ArgumentError` refusal under `:exact`.
- Direct `AbstractStudyDesign` support in `optimal_design` and `value_of_waiting`.

## [0.1.6] - 2026-12-05

### Added
- `ConceptionSet`, `ConceptionAdmissible`, `ConceptionMinimaxRegret`, `conception_audit`,
  `representational_curvature_audit`, `conception_guardrail_audit`,
  `conception-robustness-certificate/1`, and Lean 4.30 `ConceptionRobustness` proofs.

## [0.1.5] - 2026-12-04

### Added
- Conjunctive multi-experiment VOI (`conjunctive_voi_screen`, `select_studies_under_budget`),
  guardrailed VOI (`guardrailed_value`, `guardrailed_evpi`, `guardrailed_evppi`,
  `guardrailed_evsi`, `guardrailed_enbs`), multi-frame VOI (`value_frame_voi`),
  `JointStudyDesign`, `voi-certificate/1`, `robust-voi-certificate/1`, and Lean 4.30 proofs.

## [0.1.4] - 2026-12-03

### Changed
- Separated baseline erosion from guardrail shortfall in `GuardrailAudit`.

## [0.1.3] - 2026-12-03

### Added
- `ChanceGuardrail`, `GuardrailAudit`, `shadow_cost_curve`, `proxy_monitor_bound`,
  `guardrail-certificate/1`, and Lean 4.30 proofs.
