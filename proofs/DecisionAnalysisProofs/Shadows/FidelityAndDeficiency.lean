import DecisionAnalysisProofs.Finite.Fidelity
import DecisionAnalysisProofs.Finite.TotalVariationEvents
import DecisionAnalysisProofs.Finite.Deficiency

/-!
# SA-PASS shadow module: Total variation, decision-loss bound, and Le Cam deficiency

Claim `da.tv-fidelity-deficiency`, from `Fidelity.lean`, `TotalVariationEvents.lean`, and
`Deficiency.lean`. Separates total-variation metric and event-maximum properties, the `2 B ε`
decision-loss bound, exact tightness of the constant `2 B`, and Le Cam's `B δ` deficiency bound.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.FidelityAndDeficiency

open Finset DecisionAnalysisProofs

abbrev Candidate : Prop :=
  (∀ {Θ K : Type} [Fintype Θ] [DecidableEq Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (p q r : Θ → K),
      0 ≤ totalVariation p q ∧
      totalVariation p q = totalVariation q p ∧
      (totalVariation p q = 0 ↔ p = q) ∧
      totalVariation p r ≤ totalVariation p q + totalVariation q r ∧
      (NonnegPrior p → NormalisedPrior p → NonnegPrior q → NormalisedPrior q →
        totalVariation p q ≤ 1) ∧
      (∑ θ, p θ = ∑ θ, q θ →
        totalVariation p q = maxOver fun A : Finset Θ => |eventMass p A - eventMass q A|)) ∧
  (∀ {A Θ K : Type} [Fintype A] [Nonempty A] [Fintype Θ]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (p q : Θ → K) (B : K),
      ∑ θ, p θ = ∑ θ, q θ →
      (∀ a θ θ', u a θ - u a θ' ≤ B) →
      (∀ a, |expectedUtility u p a - expectedUtility u q a| ≤ B * totalVariation p q) ∧
      (∀ a, IsBayes u q a →
        0 ≤ actNowValue u p - expectedUtility u p a ∧
        actNowValue u p - expectedUtility u p a ≤ 2 * B * totalVariation p q)) ∧
  ((∀ a θ θ', tightU a θ - tightU a θ' ≤ 1) ∧ totalVariation tightP tightQ = 1/4 ∧
    IsBayes tightU tightQ 1 ∧
    actNowValue tightU tightP - expectedUtility tightU tightP 1 = 2 * 1 * (1/4)) ∧
  (∀ {A Θ Z Z' K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z] [Fintype Z']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (e : Θ → Z → K) (e' : Θ → Z' → K) (δ B : K) (u : A → Θ → K) (p : Θ → K),
      (IsDeficientWithin e e' 0 ↔ IsGarblingOf e' e) ∧
      (IsDeficientWithin e e' δ → NormalisedKernel e → NormalisedKernel e' →
        NonnegPrior p → NormalisedPrior p → (∀ θ a a', u a θ - u a' θ ≤ B) →
        valueWithInformation u p e' ≤ valueWithInformation u p e + B * δ ∧
        evsi u p e' ≤ evsi u p e + B * δ))

/-- Total variation is a metric on `[0, 1]` for priors and equals the maximum event probability gap. -/
abbrev Shadow1 : Prop :=
  ∀ {Θ K : Type} [Fintype Θ] [DecidableEq Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (p q r : Θ → K),
    0 ≤ totalVariation p q ∧
    totalVariation p q = totalVariation q p ∧
    (totalVariation p q = 0 ↔ p = q) ∧
    totalVariation p r ≤ totalVariation p q + totalVariation q r ∧
    (NonnegPrior p → NormalisedPrior p → NonnegPrior q → NormalisedPrior q →
      totalVariation p q ≤ 1) ∧
    (∑ θ, p θ = ∑ θ, q θ →
      totalVariation p q = maxOver fun A : Finset Θ => |eventMass p A - eventMass q A|)

/-- Expected utilities move by at most `B · TV(p, q)` and a `q`-Bayes choice loses at most `2 B · TV(p, q)`. -/
abbrev Shadow2 : Prop :=
  ∀ {A Θ K : Type} [Fintype A] [Nonempty A] [Fintype Θ]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (p q : Θ → K) (B : K),
    ∑ θ, p θ = ∑ θ, q θ →
    (∀ a θ θ', u a θ - u a θ' ≤ B) →
    (∀ a, |expectedUtility u p a - expectedUtility u q a| ≤ B * totalVariation p q) ∧
    (∀ a, IsBayes u q a →
      0 ≤ actNowValue u p - expectedUtility u p a ∧
      actNowValue u p - expectedUtility u p a ≤ 2 * B * totalVariation p q)

/-- Tightness witness: `B = 1`, `TV = 1/4`, and exact decision loss `1/2 = 2 B ε`. -/
abbrev Shadow3 : Prop :=
  (∀ a θ θ', tightU a θ - tightU a θ' ≤ 1) ∧ totalVariation tightP tightQ = 1/4 ∧
  IsBayes tightU tightQ 1 ∧
  actNowValue tightU tightP - expectedUtility tightU tightP 1 = 2 * 1 * (1/4)

/-- Zero deficiency is exact garbling, and `δ`-deficiency bounds the value and EVSI gaps by `B · δ`. -/
abbrev Shadow4 : Prop :=
  ∀ {A Θ Z Z' K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z] [Fintype Z']
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (e : Θ → Z → K) (e' : Θ → Z' → K) (δ B : K) (u : A → Θ → K) (p : Θ → K),
    (IsDeficientWithin e e' 0 ↔ IsGarblingOf e' e) ∧
    (IsDeficientWithin e e' δ → NormalisedKernel e → NormalisedKernel e' →
      NonnegPrior p → NormalisedPrior p → (∀ θ a a', u a θ - u a' θ ≤ B) →
      valueWithInformation u p e' ≤ valueWithInformation u p e + B * δ ∧
      evsi u p e' ≤ evsi u p e + B * δ)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `Fidelity.lean`, `TotalVariationEvents.lean`, and `Deficiency.lean`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, decision_loss_bound_tight, ?_⟩
  · intro Θ K _ _ _ _ _ p q r
    exact ⟨totalVariation_nonneg p q, totalVariation_comm p q,
      totalVariation_eq_zero_iff p q, totalVariation_triangle p q r,
      fun hp hp1 hq hq1 => totalVariation_le_one hp hp1 hq hq1,
      fun hpq => totalVariation_eq_maxOver_event hpq⟩
  · intro A Θ K _ _ _ _ _ _ u p q B hpq hB
    exact ⟨fun a => abs_expectedUtility_sub_le u hpq a (hB a),
      fun a ha => ⟨decision_loss_nonneg u p a, ha.decision_loss_le hpq hB⟩⟩
  · intro A Θ Z Z' K _ _ _ _ _ _ _ _ e e' δ B u p
    exact ⟨isDeficientWithin_zero_iff e e',
      fun hd he he' hp hp1 hB =>
        ⟨hd.valueWithInformation_le he he' u hp hp1 hB,
         hd.evsi_le he he' u hp hp1 hB⟩⟩

end DecisionAnalysisProofs.Shadows.FidelityAndDeficiency
