import DecisionAnalysisProofs.Finite.Guardrails
import DecisionAnalysisProofs.Certificate.Track3

/-!
# SA-PASS shadow module: Chance-constrained Safe Minimum Standard guardrails & shadow cost

Claim `da.guardrails-shadow-cost`, from `Finite/Guardrails.lean` and `Certificate/Track3.lean`.
Separates guardrail satisfaction & confidence antitonicity, shadow-cost nonnegativity /
coerced-resilience strict positivity, LP strong-duality optimality & shadow-cost monotonicity /
dual sensitivity, and Blackwell proxy-monitor bounds + `"guardrail-certificate/1"` soundness.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.GuardrailsAndShadowCost

open Finset DecisionAnalysisProofs DecisionAnalysisProofs.Certificate

/-- Satisfaction bounds and threshold/confidence antitonicity for chance guardrails. -/
abbrev Shadow1 : Prop :=
  ∀ {A Θ K : Type} [Fintype A] [Nonempty A] [DecidableEq A] [Fintype Θ]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K] {m : ℕ}
    (r : A → Θ → K) (p : Θ → K) (τ τ' : K) (a : A)
    (s : Fin m → A → K) (c c' : Fin m → K) (μ : A → K),
    (NonnegPrior p → NormalisedPrior p →
      0 ≤ guardrailSatProb r p τ a ∧ guardrailSatProb r p τ a ≤ 1 ∧
      (τ ≤ τ' → guardrailSatProb r p τ' a ≤ guardrailSatProb r p τ a)) ∧
    ((∀ k, c k ≤ c' k) →
      (GuardrailFeasible s c' μ → GuardrailFeasible s c μ) ∧
      (PureGuardrailFeasible s c' a → PureGuardrailFeasible s c a)) ∧
    (PureGuardrailFeasible s c a → GuardrailFeasible s c (diracPolicy a))

/-- Shadow cost is nonnegative, zero if a Bayes action is compliant, and strictly positive under coerced resilience. -/
abbrev Shadow2 : Prop :=
  ∀ {A Θ K : Type} [Fintype A] [Nonempty A] [DecidableEq A] [Fintype Θ]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K] {m : ℕ}
    (u : A → Θ → K) (p : Θ → K) (s : Fin m → A → K) (c : Fin m → K)
    (μ : A → K) (a : A) (k : Fin m),
    (GuardrailFeasible s c μ → 0 ≤ shadowCost u p μ) ∧
    (IsBayes u p a → PureGuardrailFeasible s c a →
      GuardrailFeasible s c (diracPolicy a) ∧ shadowCost u p (diracPolicy a) = 0) ∧
    ((∀ b, IsBayes u p b → s k b < c k) → GuardrailFeasible s c μ → 0 < shadowCost u p μ)

/-- LP strong duality certifies global guardrail optimality, shadow-cost monotonicity in confidence, pure-vs-mixed dominance, and dual shadow-price sensitivity. -/
abbrev Shadow3 : Prop :=
  ∀ {A Θ K : Type} [Fintype A] [Nonempty A] [DecidableEq A] [Fintype Θ]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K] {m : ℕ}
    (u : A → Θ → K) (p : Θ → K) (s : Fin m → A → K) (c₁ c₂ : Fin m → K)
    (μ₁ μ₂ : A → K) (y₀ : K) (y : Fin m → K) (a : A),
    (GuardrailFeasible s c₁ μ₁ → GuardrailDualFeasible u p s y₀ y →
      mixedExpectedUtility u p μ₁ ≤ y₀ - ∑ k, y k * c₁ k) ∧
    (GuardrailFeasible s c₁ μ₁ → GuardrailDualFeasible u p s y₀ y →
      mixedExpectedUtility u p μ₁ = y₀ - ∑ k, y k * c₁ k →
      IsGuardrailOptimal u p s c₁ μ₁) ∧
    ((∀ k, c₁ k ≤ c₂ k) → IsGuardrailOptimal u p s c₁ μ₁ → GuardrailFeasible s c₂ μ₂ →
      shadowCost u p μ₁ ≤ shadowCost u p μ₂) ∧
    (IsGuardrailOptimal u p s c₁ μ₁ → PureGuardrailFeasible s c₁ a →
      shadowCost u p μ₁ ≤ actNowValue u p - expectedUtility u p a) ∧
    (GuardrailDualFeasible u p s y₀ y →
      mixedExpectedUtility u p μ₁ = y₀ - ∑ k, y k * c₁ k →
      GuardrailFeasible s c₂ μ₂ →
      shadowCost u p μ₁ + ∑ k, y k * (c₂ k - c₁ k) ≤ shadowCost u p μ₂)

/-- Blackwell proxy-monitor value bounds on latent metrics and soundness of `"guardrail-certificate/1"`. -/
abbrev Shadow4 : Prop :=
  (∀ {A Θ Z Z' K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z] [Fintype Z']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (r : A → Θ → K) (p : Θ → K) (proxy : Θ → Z → K) (ref : Θ → Z' → K) (δ B : K),
      (IsGarblingOf proxy ref → evsi r p proxy ≤ evsi r p ref) ∧
      (IsDeficientWithin proxy ref δ → NormalisedKernel proxy → NormalisedKernel ref →
        NonnegPrior p → NormalisedPrior p → (∀ θ a a', r a θ - r a' θ ≤ B) →
        evsi r p ref - evsi r p proxy ≤ B * δ)) ∧
  (∀ (raw : RawGuardrail), checkGuardrail raw = true →
      NonnegPrior raw.p ∧ NormalisedPrior raw.p ∧
      IsGuardrailOptimal raw.u raw.p raw.s raw.c raw.μ ∧
      raw.shadowCostMixed = shadowCost raw.u raw.p raw.μ ∧
      0 ≤ raw.shadowCostMixed)

abbrev Candidate : Prop := Shadow1 ∧ Shadow2 ∧ Shadow3 ∧ Shadow4

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `Guardrails.lean` and `Certificate/Track3.lean` prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro A Θ K _ _ _ _ _ _ _ m r p τ τ' a s c c' μ
    refine ⟨fun hp0 hp1 => ⟨guardrailSatProb_nonneg r hp0 τ a,
        guardrailSatProb_le_one r hp0 hp1 τ a,
        fun hτ => guardrailSatProb_antitone_threshold r hp0 hτ a⟩,
      fun hc => ⟨guardrailFeasible_antitone_confidence hc,
        pureGuardrailFeasible_antitone_confidence hc⟩,
      pure_embed_feasible⟩
  · intro A Θ K _ _ _ _ _ _ _ m u p s c μ a k
    exact ⟨shadowCost_nonneg u p,
      shadowCost_zero_of_bayes_feasible u p,
      fun hco hμ => shadowCost_pos_of_coerced u p k hco hμ⟩
  · intro A Θ K _ _ _ _ _ _ _ m u p s c₁ c₂ μ₁ μ₂ y₀ y a
    exact ⟨guardrail_weak_duality u p,
      guardrail_strong_duality_optimal u p,
      fun hc hopt hfeas => shadowCost_monotone_in_confidence u p hc hopt hfeas,
      fun hopt ha => pure_shadowCost_ge_mixed_shadowCost u p hopt ha,
      dual_sensitivity_lower_bound u p⟩
  · refine ⟨?_, ?_⟩
    · intro A Θ Z Z' K _ _ _ _ _ _ _ _ r p proxy ref δ B
      exact ⟨fun hgarb => proxy_monitor_garbling_evsi_le hgarb r p,
        fun hdef hpr href hp0 hp1 hB =>
          proxy_monitor_deficiency_gap_bound hdef hpr href r hp0 hp1 hB⟩
    · intro raw hok
      obtain ⟨hp0, hp1, hopt, hsc, hnn, -, -⟩ := RawGuardrail.accepts_sound hok
      exact ⟨hp0, hp1, hopt, hsc, hnn⟩

end DecisionAnalysisProofs.Shadows.GuardrailsAndShadowCost
