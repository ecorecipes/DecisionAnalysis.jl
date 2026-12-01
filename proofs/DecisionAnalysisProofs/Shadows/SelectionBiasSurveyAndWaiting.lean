import DecisionAnalysisProofs.Finite.SelectionBias
import DecisionAnalysisProofs.Finite.SurveyOrAct
import DecisionAnalysisProofs.Finite.Waiting

/-!
# SA-PASS shadow module: Selection bias, survey-or-act thresholds, and the value of waiting

Claim `da.bias-survey-waiting`, from `SelectionBias.lean`, `SurveyOrAct.lean`, and `Waiting.lean`.
Separates optimiser's curse and indefinite EVPI bias sign, Raymond et al.'s survey-first
cost-effectiveness threshold with Dinkelbach's parametric test, and the value-of-waiting
decomposition with its timeless-EVSI upper bound and negative-value witness.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.SelectionBiasSurveyAndWaiting

open Finset DecisionAnalysisProofs

abbrev Candidate : Prop :=
  ((∀ {Ω A Θ Z K : Type} [Fintype Ω] [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
        [Field K] [LinearOrder K] [IsStrictOrderedRing K]
        (w : Ω → K) (U : Ω → A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (c : Ω → A),
        (∀ ω, 0 ≤ w ω) →
        actNowValue (meanTable w U) p ≤ ∑ ω, w ω * actNowValue (U ω) p ∧
        (NonnegPrior p → perfectValue (meanTable w U) p ≤ ∑ ω, w ω * perfectValue (U ω) p) ∧
        valueWithInformation (meanTable w U) p e ≤ ∑ ω, w ω * valueWithInformation (U ω) p e ∧
        (∑ ω, w ω = 1 → (∀ ω, IsBayes (U ω) p (c ω)) →
          ∑ ω, w ω * expectedUtility (meanTable w U) p (c ω) ≤
            ∑ ω, w ω * expectedUtility (U ω) p (c ω))) ∧
   ((evpi (meanTable halves biasUpU) halves = 0 ∧
       ∑ ω, halves ω * evpi (biasUpU ω) halves = 1) ∧
    (evpi (meanTable halves biasDownU) halves = 5 ∧
       ∑ ω, halves ω * evpi (biasDownU ω) halves = 9/2))) ∧
  (∀ {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K],
      (∀ (p C M d : K), 0 < p → 0 < C → 0 < M → 0 < d →
        (p / C < d * p / (d * p * C + M) ↔ M < d * C * (1 - p)) ∧
        (M = d * C * (1 - p) → p / C = d * p / (d * p * C + M))) ∧
      (∀ (v C M : K), 0 < v → 0 < C → 0 < M → v / (C + M) < v / C) ∧
      (∀ {P : Type} (g c : P → K) (π₀ : P), (∀ π, 0 < c π) →
        (∀ π, g π - g π₀ / c π₀ * c π ≤ g π₀ - g π₀ / c π₀ * c π₀) →
        ∀ π, g π / c π ≤ g π₀ / c π₀)) ∧
  ((∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
        [Field K] [LinearOrder K] [IsStrictOrderedRing K]
        (u u' : A → Θ → K) (p : Θ → K) (e : Θ → Z → K),
        valueOfWaiting u u' p e = evsi u' p e - delayCost u u' p ∧
        (0 < valueOfWaiting u u' p e ↔ delayCost u u' p < evsi u' p e) ∧
        valueOfWaiting u u' p constantExperiment = -delayCost u u' p ∧
        (NonnegPrior p → NonnegKernel e → (∀ a θ, u' a θ ≤ u a θ) →
          valueOfWaiting u u' p e ≤ evsi u p e)) ∧
   (let u : Fin 2 → Fin 2 → ℚ := fun a θ => if a = θ then 4 else 0
    let u' : Fin 2 → Fin 2 → ℚ := fun a θ => if a = θ then 1 else -3
    let p : Fin 2 → ℚ := fun _ => 1 / 2
    let e : Fin 2 → Fin 2 → ℚ := fun θ z => if z = θ then 1 else 0
    evsi u p e = 2 ∧ valueOfWaiting u u' p e = -1))

/-- Optimiser's curse: estimated payoff tables bias values upwards and disappoint post-decision, while EVPI bias has indefinite sign. -/
abbrev Shadow1 : Prop :=
  (∀ {Ω A Θ Z K : Type} [Fintype Ω] [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (w : Ω → K) (U : Ω → A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (c : Ω → A),
      (∀ ω, 0 ≤ w ω) →
      actNowValue (meanTable w U) p ≤ ∑ ω, w ω * actNowValue (U ω) p ∧
      (NonnegPrior p → perfectValue (meanTable w U) p ≤ ∑ ω, w ω * perfectValue (U ω) p) ∧
      valueWithInformation (meanTable w U) p e ≤ ∑ ω, w ω * valueWithInformation (U ω) p e ∧
      (∑ ω, w ω = 1 → (∀ ω, IsBayes (U ω) p (c ω)) →
        ∑ ω, w ω * expectedUtility (meanTable w U) p (c ω) ≤
          ∑ ω, w ω * expectedUtility (U ω) p (c ω))) ∧
  ((evpi (meanTable halves biasUpU) halves = 0 ∧
      ∑ ω, halves ω * evpi (biasUpU ω) halves = 1) ∧
   (evpi (meanTable halves biasDownU) halves = 5 ∧
      ∑ ω, halves ω * evpi (biasDownU ω) halves = 9/2))

/-- Survey-or-act threshold `M < d C (1 - p)`, boundary tie, dominated constant-action survey, and Dinkelbach stopping test. -/
abbrev Shadow2 : Prop :=
  ∀ {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K],
    (∀ (p C M d : K), 0 < p → 0 < C → 0 < M → 0 < d →
      (p / C < d * p / (d * p * C + M) ↔ M < d * C * (1 - p)) ∧
      (M = d * C * (1 - p) → p / C = d * p / (d * p * C + M))) ∧
    (∀ (v C M : K), 0 < v → 0 < C → 0 < M → v / (C + M) < v / C) ∧
    (∀ {P : Type} (g c : P → K) (π₀ : P), (∀ π, 0 < c π) →
      (∀ π, g π - g π₀ / c π₀ * c π ≤ g π₀ - g π₀ / c π₀ * c π₀) →
      ∀ π, g π / c π ≤ g π₀ / c π₀)

/-- Value of waiting equals delayed EVSI minus delay cost, is bounded by timeless EVSI under payoff decay, and can be negative despite positive EVSI. -/
abbrev Shadow3 : Prop :=
  (∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u u' : A → Θ → K) (p : Θ → K) (e : Θ → Z → K),
      valueOfWaiting u u' p e = evsi u' p e - delayCost u u' p ∧
      (0 < valueOfWaiting u u' p e ↔ delayCost u u' p < evsi u' p e) ∧
      valueOfWaiting u u' p constantExperiment = -delayCost u u' p ∧
      (NonnegPrior p → NonnegKernel e → (∀ a θ, u' a θ ≤ u a θ) →
        valueOfWaiting u u' p e ≤ evsi u p e)) ∧
  (let u : Fin 2 → Fin 2 → ℚ := fun a θ => if a = θ then 4 else 0
   let u' : Fin 2 → Fin 2 → ℚ := fun a θ => if a = θ then 1 else -3
   let p : Fin 2 → ℚ := fun _ => 1 / 2
   let e : Fin 2 → Fin 2 → ℚ := fun θ z => if z = θ then 1 else 0
   evsi u p e = 2 ∧ valueOfWaiting u u' p e = -1)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Candidate :=
  fun s1 s2 s3 => ⟨s1, s2, s3⟩

/-- SA-PASS anchor: `SelectionBias.lean`, `SurveyOrAct.lean`, and `Waiting.lean`. -/
theorem anchor : Candidate := by
  refine ⟨⟨?_, evpi_bias_sign_indefinite⟩, ?_, ⟨?_, valueOfWaiting_neg_example⟩⟩
  · intro Ω A Θ Z K _ _ _ _ _ _ _ _ w U p e c hw
    exact ⟨actNowValue_meanTable_le hw U p,
      fun hp => perfectValue_meanTable_le hw U hp,
      valueWithInformation_meanTable_le hw U p e,
      fun hw1 hc => sum_mul_expectedUtility_meanTable_le hw hw1 U p hc⟩
  · intro K _ _ _
    exact ⟨fun _ _ _ _ hp hC hM hd =>
        ⟨survey_first_iff hp hC hM hd, survey_first_tie hp hC hM hd⟩,
      fun _ _ _ hv hC hM => survey_same_action_lt hv hC hM,
      fun g c π₀ hc h π => ratio_le_of_parametric g c π₀ hc h π⟩
  · intro A Θ Z K _ _ _ _ _ _ _ u u' p e
    exact ⟨valueOfWaiting_eq u u' p e,
      valueOfWaiting_pos_iff u u' p e,
      valueOfWaiting_constant u u' p,
      fun hp he h => valueOfWaiting_le_evsi hp he h⟩

end DecisionAnalysisProofs.Shadows.SelectionBiasSurveyAndWaiting
