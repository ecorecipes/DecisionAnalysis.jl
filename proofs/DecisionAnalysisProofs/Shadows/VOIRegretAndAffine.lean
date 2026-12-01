import DecisionAnalysisProofs.Finite.Regret
import DecisionAnalysisProofs.Finite.Affine
import DecisionAnalysisProofs.Finite.Selection
import DecisionAnalysisProofs.Finite.ValueOfInformation
import DecisionAnalysisProofs.Finite.Posterior
import DecisionAnalysisProofs.Finite.MinimaxRegretIIA

/-!
# SA-PASS shadow module: VOI bounds, regret duality, posterior form, and affine invariance

Claim `da.voi-regret-affine`, from `Regret.lean`, `Affine.lean`, `Selection.lean`,
`ValueOfInformation.lean`, `Posterior.lean`, and `MinimaxRegretIIA.lean`.
Decomposes the core single-prior VOI and decision-rule properties into four independent
semantic shadows: regret-EVPI duality, VOI inequalities and zero-EVSI characterisation,
Bayesian posterior equivalence, and positive affine invariance contrasted with minimax-regret
violation of independence of irrelevant alternatives.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.VOIRegretAndAffine

open Finset DecisionAnalysisProofs

abbrev Candidate : Prop :=
  (∀ {A Θ K : Type} [Fintype A] [Nonempty A] [Fintype Θ]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (p : Θ → K),
      minOver (expectedRegret u p) = evpi u p ∧
      (∀ a, IsBayes u p a ↔ ∀ a', expectedRegret u p a ≤ expectedRegret u p a')) ∧
  (∀ {A Θ Z C C' K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [DecidableEq Θ]
      [Fintype Z] [Fintype C] [DecidableEq C] [Fintype C'] [DecidableEq C']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (f : Θ → C) (h : C → C'),
      NonnegPrior p → StochasticKernel e →
      0 ≤ evpi u p ∧
      0 ≤ evsi u p e ∧ evsi u p e ≤ evpi u p ∧
      0 ≤ evppi u p f ∧ evppi u p f ≤ evpi u p ∧
      evppi u p (h ∘ f) ≤ evppi u p f ∧
      (evsi u p e = 0 ↔ ∃ a, ∀ z, 0 < signalProbability p e z →
        ∀ a', signalValue u p e z a' ≤ signalValue u p e z a)) ∧
  (∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K),
      NonnegPrior p → StochasticKernel e →
      (∀ z, signalProbability p e z ≠ 0 → ∑ θ, posterior p e z θ = 1) ∧
      (∀ z θ, 0 ≤ posterior p e z θ) ∧
      (∀ θ, ∑ z, signalProbability p e z * posterior p e z θ = p θ) ∧
      valueWithInformation u p e =
        ∑ z, signalProbability p e z * maxOver fun a => expectedUtility u (posterior p e z) a) ∧
  ((∀ {A Θ Z C K : Type} [Fintype A] [Nonempty A] [LinearOrder A] [Fintype Θ] [Nonempty Θ]
        [Fintype Z] [Fintype C] [DecidableEq C]
        [Field K] [LinearOrder K] [IsStrictOrderedRing K]
        (s : K) (b : Θ → K) (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (f : Θ → C),
        0 < s → NormalisedKernel e →
        (∀ a, IsBayes (rescale s b u) p a ↔ IsBayes u p a) ∧
        bayesAction (rescale s b u) p = bayesAction u p ∧
        (∀ a, IsMinimaxRegret (rescale s b u) a ↔ IsMinimaxRegret u a) ∧
        evpi (rescale s b u) p = s * evpi u p ∧
        evsi (rescale s b u) p e = s * evsi u p e ∧
        evppi (rescale s b u) p f = s * evppi u p f) ∧
   (∃ (u : Fin 3 → Fin 2 → ℚ) (v : Fin 2 → Fin 2 → ℚ),
      (∀ a θ, v a θ = u a.castSucc θ) ∧
      IsMinimaxRegret v 0 ∧ ¬ IsMinimaxRegret v 1 ∧
      IsMinimaxRegret u 1 ∧ ¬ IsMinimaxRegret u 0 ∧ ¬ IsMinimaxRegret u 2))

/-- Minimum expected regret equals EVPI, and Bayes actions are exactly expected-regret minimisers. -/
abbrev Shadow1 : Prop :=
  ∀ {A Θ K : Type} [Fintype A] [Nonempty A] [Fintype Θ]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (p : Θ → K),
    minOver (expectedRegret u p) = evpi u p ∧
    (∀ a, IsBayes u p a ↔ ∀ a', expectedRegret u p a ≤ expectedRegret u p a')

/-- Fundamental VOI inequalities (`0 ≤ EVSI, EVPPI ≤ EVPI`), EVPPI monotonicity, and zero-EVSI iff. -/
abbrev Shadow2 : Prop :=
  ∀ {A Θ Z C C' K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [DecidableEq Θ]
    [Fintype Z] [Fintype C] [DecidableEq C] [Fintype C'] [DecidableEq C']
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (f : Θ → C) (h : C → C'),
    NonnegPrior p → StochasticKernel e →
    0 ≤ evpi u p ∧
    0 ≤ evsi u p e ∧ evsi u p e ≤ evpi u p ∧
    0 ≤ evppi u p f ∧ evppi u p f ≤ evpi u p ∧
    evppi u p (h ∘ f) ≤ evppi u p f ∧
    (evsi u p e = 0 ↔ ∃ a, ∀ z, 0 < signalProbability p e z →
      ∀ a', signalValue u p e z a' ≤ signalValue u p e z a)

/-- Bayesian posterior validity, martingale averaging to the prior, and joint-vs-posterior value equality. -/
abbrev Shadow3 : Prop :=
  ∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K),
    NonnegPrior p → StochasticKernel e →
    (∀ z, signalProbability p e z ≠ 0 → ∑ θ, posterior p e z θ = 1) ∧
    (∀ z θ, 0 ≤ posterior p e z θ) ∧
    (∀ θ, ∑ z, signalProbability p e z * posterior p e z θ = p θ) ∧
    valueWithInformation u p e =
      ∑ z, signalProbability p e z * maxOver fun a => expectedUtility u (posterior p e z) a

/-- Positive affine rescaling invariance of rules and linear scaling of VOI, plus minimax-regret IIA failure. -/
abbrev Shadow4 : Prop :=
  (∀ {A Θ Z C K : Type} [Fintype A] [Nonempty A] [LinearOrder A] [Fintype Θ] [Nonempty Θ]
      [Fintype Z] [Fintype C] [DecidableEq C]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (s : K) (b : Θ → K) (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (f : Θ → C),
      0 < s → NormalisedKernel e →
      (∀ a, IsBayes (rescale s b u) p a ↔ IsBayes u p a) ∧
      bayesAction (rescale s b u) p = bayesAction u p ∧
      (∀ a, IsMinimaxRegret (rescale s b u) a ↔ IsMinimaxRegret u a) ∧
      evpi (rescale s b u) p = s * evpi u p ∧
      evsi (rescale s b u) p e = s * evsi u p e ∧
      evppi (rescale s b u) p f = s * evppi u p f) ∧
  (∃ (u : Fin 3 → Fin 2 → ℚ) (v : Fin 2 → Fin 2 → ℚ),
    (∀ a θ, v a θ = u a.castSucc θ) ∧
    IsMinimaxRegret v 0 ∧ ¬ IsMinimaxRegret v 1 ∧
    IsMinimaxRegret u 1 ∧ ¬ IsMinimaxRegret u 0 ∧ ¬ IsMinimaxRegret u 2)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: verified theorems across `Regret`, `ValueOfInformation`, `Posterior`, `Affine`,
`Selection`, and `MinimaxRegretIIA` prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_, minimaxRegret_violates_iia⟩
  · intro A Θ K _ _ _ _ _ _ u p
    exact ⟨minOver_expectedRegret_eq_evpi u p, fun a => isBayes_iff_expectedRegret_le u p a⟩
  · intro A Θ Z C C' K _ _ _ _ _ _ _ _ _ _ _ _ u p e f h hp he
    exact ⟨evpi_nonneg u hp, evsi_nonneg u p he.2, evsi_le_evpi u hp he,
      evppi_nonneg u p f, evppi_le_evpi u hp f, evppi_mono u p f h,
      evsi_eq_zero_iff_of_pos u hp he⟩
  · intro A Θ Z K _ _ _ _ _ _ _ u p e hp he
    exact ⟨fun _ hz => posterior_normalised p e hz,
      fun z θ => posterior_nonneg hp he.1 z θ,
      fun θ => sum_signalProbability_mul_posterior hp he θ,
      valueWithInformation_eq_posterior_form u hp he.1⟩
  · intro A Θ Z C K _ _ _ _ _ _ _ _ _ _ _ s b u p e f hs he
    exact ⟨fun a => isBayes_rescale hs b u p a,
      bayesAction_rescale hs b u p,
      fun a => isMinimaxRegret_rescale hs b u a,
      evpi_rescale hs.le b u p,
      evsi_rescale hs.le b u p he,
      evppi_rescale hs.le b u p f⟩

end DecisionAnalysisProofs.Shadows.VOIRegretAndAffine
