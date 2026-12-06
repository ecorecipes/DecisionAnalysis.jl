# Linear programmes, reports, certificates and exceptions

## Linear programmes

Every linear programme of the package is stated once, as a JuMP model, by an
exported builder. [`solve_program`](@ref) solves one by the built-in exact simplex
or by any JuMP optimiser; the functions above ([`decide`](@ref) with
[`EAdmissible`](@ref), [`is_garbling_of`](@ref), [`deficiency`](@ref),
[`robust_evpi`](@ref)) build, solve and verify.

```@docs
eadmissibility_model
garbling_model
deficiency_model
evpi_envelope_model
evpi_envelope_dual_model
mixed_dominance_model
separating_payoff_model
budget_selection_model
constrained_policy_model
guardrail_dual_model
conception_admissibility_model
generator_redundancy_model
prune_generators
DecisionProgram
solve_program
ProgramSolution
```

## Safe Minimum Standard guardrails and shadow costs

```@docs
ChanceGuardrail
GuardrailAudit
guardrail_satisfaction
guardrail_audit
shadow_cost_curve
guardrailed_value
guardrailed_evpi
guardrailed_evppi
guardrailed_evsi
guardrailed_enbs
```

## Reports and certificates

```@docs
DecisionReport
export_decision_certificate
CERTIFICATE_SCHEMA
export_garbling_witness
GARBLING_WITNESS_SCHEMA
export_eadmissible_witness
NOT_EADMISSIBLE_WITNESS_SCHEMA
export_not_eadmissible_witness
NOT_GARBLING_WITNESS_SCHEMA
export_not_garbling_witness
EADMISSIBLE_WITNESS_SCHEMA
REDUNDANT_GENERATOR_WITNESS_SCHEMA
export_redundant_generator_witness
STOCHASTIC_DOMINANCE_SCHEMA
export_stochastic_dominance_certificate
INFO_GAP_CERTIFICATE_SCHEMA
export_info_gap_certificate
GUARDRAIL_CERTIFICATE_SCHEMA
export_guardrail_certificate
VOI_CERTIFICATE_SCHEMA
export_voi_certificate
ROBUST_VOI_CERTIFICATE_SCHEMA
export_robust_voi_certificate
CONCEPTION_ROBUSTNESS_SCHEMA
export_conception_robustness_certificate
```

## Exceptions

```@docs
DecisionAnalysisError
InvalidBeliefError
InvalidPayoffError
InvalidExperimentError
LabelMismatchError
BeliefFormError
NoFeasibleActionError
InvalidBaselineError
MissingBaselineError
InexactCertificateError
WitnessError
LinearProgramError
ExactVerificationError
InvalidOutcomeError
MissingExtensionError
```
