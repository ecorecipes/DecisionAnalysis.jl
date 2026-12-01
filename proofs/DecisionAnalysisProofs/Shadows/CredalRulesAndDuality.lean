import DecisionAnalysisProofs.Finite.Credal
import DecisionAnalysisProofs.Finite.Alternative
import DecisionAnalysisProofs.Finite.Envelope

/-!
# SA-PASS shadow module: Credal decision rules, mixed-dominance duality, and EVPI envelope

Claim `da.credal-rules-duality`, from `Credal.lean`, `Alternative.lean`, and `Envelope.lean`.
Separates the inclusion hierarchy of credal decision rules, exact E-admissibility/mixed-dominance
duality, concavity and generator attainment of the lower EVPI envelope, and LP characterisation
of the upper EVPI envelope (with interior maximum witness).
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.CredalRulesAndDuality

open Finset DecisionAnalysisProofs

abbrev Candidate : Prop :=
  (∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (P : I → Θ → K),
      (∀ i a, IsBayes u (P i) a → IsEAdmissible u P a) ∧
      (∀ a, IsEAdmissible u P a → IsMaximal u P a) ∧
      (∀ a, IsGammaMaximin u P a → IsMaximal u P a) ∧
      (∀ a, IsMaximal u P a → IsIntervalUndominated u P a) ∧
      (∀ i, gammaMaximinValue u P ≤ actNowValue u (P i))) ∧
  (∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (P : I → Θ → K) (a : A),
      ¬ IsEAdmissible u P a ↔ IsMixedDominated u P a) ∧
  (∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (P : I → Θ → K),
      (∀ w : I → K, (∀ i, 0 ≤ w i) → ∑ i, w i * evpi u (P i) ≤ evpi u (mixture w P)) ∧
      (∃ i, ∀ w : I → K, (∀ j, 0 ≤ w j) → ∑ j, w j = 1 →
        evpi u (P i) ≤ evpi u (mixture w P))) ∧
  ((∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
        [Field K] [LinearOrder K] [IsStrictOrderedRing K]
        (u : A → Θ → K) (P : I → Θ → K) (lam : I → K) (t : K),
        EvpiEnvelopeFeasible u P lam t →
        (∀ lam' t', EvpiEnvelopeFeasible u P lam' t' →
          evpiEnvelopeObjective u P lam' t' ≤ evpiEnvelopeObjective u P lam t) →
        evpiEnvelopeObjective u P lam t = evpi u (mixture lam P) ∧
        (∀ w : I → K, (∀ k, 0 ≤ w k) → ∑ k, w k = 1 →
          evpi u (mixture w P) ≤ evpiEnvelopeObjective u P lam t)) ∧
   ((∀ i, evpi guessU (pointMasses i) = 0) ∧
     evpi guessU (mixture (fun _ => 1/2) pointMasses) = 1/2))

/-- Credal decision-rule hierarchy: member-Bayes ⊆ E-admissible ⊆ maximal ⊆ interval-undominated, and Γ-maximin ⊆ maximal. -/
abbrev Shadow1 : Prop :=
  ∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (P : I → Θ → K),
    (∀ i a, IsBayes u (P i) a → IsEAdmissible u P a) ∧
    (∀ a, IsEAdmissible u P a → IsMaximal u P a) ∧
    (∀ a, IsGammaMaximin u P a → IsMaximal u P a) ∧
    (∀ a, IsMaximal u P a → IsIntervalUndominated u P a) ∧
    (∀ i, gammaMaximinValue u P ≤ actNowValue u (P i))

/-- Soundness and completeness of mixed-dominance refutation for E-admissibility. -/
abbrev Shadow2 : Prop :=
  ∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (P : I → Θ → K) (a : A),
    ¬ IsEAdmissible u P a ↔ IsMixedDominated u P a

/-- EVPI is concave in the prior and attains its minimum over the credal hull at a generating point. -/
abbrev Shadow3 : Prop :=
  ∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (P : I → Θ → K),
    (∀ w : I → K, (∀ i, 0 ≤ w i) → ∑ i, w i * evpi u (P i) ≤ evpi u (mixture w P)) ∧
    (∃ i, ∀ w : I → K, (∀ j, 0 ≤ w j) → ∑ j, w j = 1 →
      evpi u (P i) ≤ evpi u (mixture w P))

/-- An optimal EVPI-envelope LP solution attains the hull maximum, which can lie strictly in the interior. -/
abbrev Shadow4 : Prop :=
  (∀ {A Θ I K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (P : I → Θ → K) (lam : I → K) (t : K),
      EvpiEnvelopeFeasible u P lam t →
      (∀ lam' t', EvpiEnvelopeFeasible u P lam' t' →
        evpiEnvelopeObjective u P lam' t' ≤ evpiEnvelopeObjective u P lam t) →
      evpiEnvelopeObjective u P lam t = evpi u (mixture lam P) ∧
      (∀ w : I → K, (∀ k, 0 ≤ w k) → ∑ k, w k = 1 →
        evpi u (mixture w P) ≤ evpiEnvelopeObjective u P lam t)) ∧
  ((∀ i, evpi guessU (pointMasses i) = 0) ∧
    evpi guessU (mixture (fun _ => 1/2) pointMasses) = 1/2)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `Credal.lean`, `Alternative.lean`, and `Envelope.lean`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ⟨?_, evpi_max_not_at_generating_point⟩⟩
  · intro A Θ I K _ _ _ _ _ _ _ _ u P
    exact ⟨fun _ _ h => h.isEAdmissible, fun _ h => h.isMaximal,
      fun _ h => h.isMaximal, fun _ h => h.isIntervalUndominated,
      fun i => gammaMaximinValue_le_actNowValue u P i⟩
  · intro A Θ I K _ _ _ _ _ _ _ _ u P a
    exact not_isEAdmissible_iff_isMixedDominated u P a
  · intro A Θ I K _ _ _ _ _ _ _ _ u P
    exact ⟨fun _ hw => sum_mul_evpi_le_evpi_mixture u hw P,
      exists_forall_evpi_le_evpi_mixture u P⟩
  · intro A Θ I K _ _ _ _ _ _ _ _ u P lam t hf hopt
    have h := evpiEnvelope_optimum hf hopt
    exact ⟨h.1, h.2.1⟩

end DecisionAnalysisProofs.Shadows.CredalRulesAndDuality
