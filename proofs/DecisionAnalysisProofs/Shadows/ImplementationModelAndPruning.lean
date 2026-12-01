import DecisionAnalysisProofs.Finite.ImplementationAndModel

/-!
# SA-PASS shadow module: Implementation VOI, model improvement VOI, generator pruning, and constrained policy duality

Claim `da.implementation-model-pruning`, from `ImplementationAndModel.lean`.
Splits the four Track 3 algebraic results into four independent atomic shadows: implementation
value (`evpim`, `evsim`), ensemble and pairwise model-improvement value (`evmi`), credal
redundant-generator pruning invariance, and constrained policy LP weak duality.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.ImplementationModelAndPruning

open Finset DecisionAnalysisProofs

abbrev Candidate : Prop :=
  (∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (π π' : A → K),
      ((∀ a, 0 ≤ π a) → ∑ a, π a = 1 → 0 ≤ evpim u p π) ∧
      (∑ a, π a = 1 → (∀ a, π a ≠ 0 → IsBayes u p a) → evpim u p π = 0) ∧
      ((∀ a, 0 ≤ π' a) → ∑ a, π' a = 1 → evsim u p π π' ≤ evpim u p π) ∧
      valueWithInformation u p e - ∑ a, π a * expectedUtility u p a =
        evpim u p π + evsi u p e) ∧
  (∀ {A M K : Type} [Fintype A] [Nonempty A] [Fintype M] [Nonempty M]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (w : M → K) (E : M → A → K) (euTruth : A → K) (aApprox : A),
      ((∀ m, 0 ≤ w m) →
        0 ≤ evmiEnsemble w E ∧
        (evmiEnsemble w E = 0 ↔ ∃ a, ∀ m, 0 < w m → ∀ a', E m a' ≤ E m a)) ∧
      0 ≤ maxOver euTruth - euTruth aApprox ∧
      (maxOver euTruth - euTruth aApprox = 0 ↔ ∀ a', euTruth a' ≤ euTruth aApprox)) ∧
  (∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
      [DecidableEq I] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (P : I → Θ → K) (k : I) [Nonempty { i : I // i ≠ k }] (u : A → Θ → K) (a : A),
      IsRedundantGenerator P k →
      (∀ w : I → K, (∀ i, 0 ≤ w i) → ∑ i, w i = 1 →
        ∃ w' : { i : I // i ≠ k } → K, (∀ i, 0 ≤ w' i) ∧ ∑ i, w' i = 1 ∧
          mixture w' (fun i => P i.1) = mixture w P) ∧
      lowerExpectedUtility u (fun i : { i : I // i ≠ k } => P i.1) a =
        lowerExpectedUtility u P a ∧
      upperExpectedUtility u (fun i : { i : I // i ≠ k } => P i.1) a =
        upperExpectedUtility u P a ∧
      (IsEAdmissible u (fun i : { i : I // i ≠ k } => P i.1) a ↔ IsEAdmissible u P a) ∧
      (IsMaximal u (fun i : { i : I // i ≠ k } => P i.1) a ↔ IsMaximal u P a)) ∧
  (∀ {A C₁ C₂ K : Type} [Fintype A] [Nonempty A] [Fintype C₁] [Fintype C₂]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (eu : A → K) (cLe : C₁ → A → K) (bLe : C₁ → K) (cGe : C₂ → A → K) (bGe : C₂ → K)
      (μ : A → K) (ν : K) (yLe : C₁ → K) (yGe : C₂ → K),
      ConstrainedPolicyFeasible cLe bLe cGe bGe μ →
      ConstrainedDualFeasible eu cLe cGe ν yLe yGe →
      ∑ a, eu a * μ a ≤ ν + (∑ i, yLe i * bLe i) - ∑ j, yGe j * bGe j)

/-- Implementation VOI: `0 ≤ EVPIM`, zero on Bayes support, `EVSIM ≤ EVPIM`, and additive decomposition with EVSI. -/
abbrev Shadow1 : Prop :=
  ∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (π π' : A → K),
    ((∀ a, 0 ≤ π a) → ∑ a, π a = 1 → 0 ≤ evpim u p π) ∧
    (∑ a, π a = 1 → (∀ a, π a ≠ 0 → IsBayes u p a) → evpim u p π = 0) ∧
    ((∀ a, 0 ≤ π' a) → ∑ a, π' a = 1 → evsim u p π π' ≤ evpim u p π) ∧
    valueWithInformation u p e - ∑ a, π a * expectedUtility u p a =
      evpim u p π + evsi u p e

/-- Model improvement VOI: ensemble and pairwise EVMI are nonnegative with exact zero-value characterisations. -/
abbrev Shadow2 : Prop :=
  ∀ {A M K : Type} [Fintype A] [Nonempty A] [Fintype M] [Nonempty M]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (w : M → K) (E : M → A → K) (euTruth : A → K) (aApprox : A),
    ((∀ m, 0 ≤ w m) →
      0 ≤ evmiEnsemble w E ∧
      (evmiEnsemble w E = 0 ↔ ∃ a, ∀ m, 0 < w m → ∀ a', E m a' ≤ E m a)) ∧
    0 ≤ maxOver euTruth - euTruth aApprox ∧
    (maxOver euTruth - euTruth aApprox = 0 ↔ ∀ a', euTruth a' ≤ euTruth aApprox)

/-- Pruning a redundant generator leaves the credal convex hull, lower/upper expectations, E-admissibility, and maximality invariant. -/
abbrev Shadow3 : Prop :=
  ∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
    [DecidableEq I] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (P : I → Θ → K) (k : I) [Nonempty { i : I // i ≠ k }] (u : A → Θ → K) (a : A),
    IsRedundantGenerator P k →
    (∀ w : I → K, (∀ i, 0 ≤ w i) → ∑ i, w i = 1 →
      ∃ w' : { i : I // i ≠ k } → K, (∀ i, 0 ≤ w' i) ∧ ∑ i, w' i = 1 ∧
        mixture w' (fun i => P i.1) = mixture w P) ∧
    lowerExpectedUtility u (fun i : { i : I // i ≠ k } => P i.1) a =
      lowerExpectedUtility u P a ∧
    upperExpectedUtility u (fun i : { i : I // i ≠ k } => P i.1) a =
      upperExpectedUtility u P a ∧
    (IsEAdmissible u (fun i : { i : I // i ≠ k } => P i.1) a ↔ IsEAdmissible u P a) ∧
    (IsMaximal u (fun i : { i : I // i ≠ k } => P i.1) a ↔ IsMaximal u P a)

/-- Constrained policy LP weak duality: every dual-feasible multiplier upper-bounds every feasible mixed policy. -/
abbrev Shadow4 : Prop :=
  ∀ {A C₁ C₂ K : Type} [Fintype A] [Nonempty A] [Fintype C₁] [Fintype C₂]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (eu : A → K) (cLe : C₁ → A → K) (bLe : C₁ → K) (cGe : C₂ → A → K) (bGe : C₂ → K)
    (μ : A → K) (ν : K) (yLe : C₁ → K) (yGe : C₂ → K),
    ConstrainedPolicyFeasible cLe bLe cGe bGe μ →
    ConstrainedDualFeasible eu cLe cGe ν yLe yGe →
    ∑ a, eu a * μ a ≤ ν + (∑ i, yLe i * bLe i) - ∑ j, yGe j * bGe j

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `ImplementationAndModel.lean` proves `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro A Θ Z K _ _ _ _ _ _ _ u p e π π'
    exact ⟨fun h0 h1 => evpim_nonneg u p h0 h1,
      fun h1 hs => evpim_eq_zero_of_bayes_support u p h1 hs,
      fun h0 h1 => evsim_le_evpim u p π h0 h1,
      evim_with_experiment_eq_add u p e π⟩
  · intro A M K _ _ _ _ _ _ _ w E euTruth aApprox
    exact ⟨fun hw => ⟨evmiEnsemble_nonneg hw E, evmiEnsemble_eq_zero_iff hw E⟩,
      evmiPair_nonneg euTruth aApprox,
      evmiPair_eq_zero_iff euTruth aApprox⟩
  · intro A Θ I K _ _ _ _ _ _ _ _ _ P k _ u a hred
    exact ⟨fun w hw0 hw1 => prune_redundant_preserves_hull hred w hw0 hw1,
      prune_redundant_lowerExpectedUtility hred u a,
      prune_redundant_upperExpectedUtility hred u a,
      prune_redundant_isEAdmissible hred u a,
      prune_redundant_isMaximal hred u a⟩
  · intro A C₁ C₂ K _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ hP hD
    exact constrained_policy_le_dual hP hD

end DecisionAnalysisProofs.Shadows.ImplementationModelAndPruning
