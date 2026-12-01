import DecisionAnalysisProofs.Finite.CertaintyEquivalentVOI

/-!
# SA-PASS shadow module: Certainty-equivalent VOI, Howard's buying price, and KMM smooth ambiguity

Claim `da.ce-voi-smooth-ambiguity`, from `CertaintyEquivalentVOI.lean`.
Decomposes the risk- and ambiguity-aversion results into four shadows: linear certainty-equivalent
VOI invariance, CARA certainty-equivalent axioms (including Jensen risk aversion and concavity),
Howard's (1966) buying-price theorem for CARA, and KMM smooth ambiguity bounds and concavity.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.CertaintyEquivalentAndSmoothAmbiguity

open Finset DecisionAnalysisProofs

abbrev Candidate : Prop :=
  (∀ {A Θ Z C K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
      [Fintype C] [DecidableEq C] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (x : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (cell : Θ → C) (a b : K),
      NormalisedPrior p → NormalisedKernel e → 0 < a →
      (valueWithInformation (fun act θ => a * x act θ + b) p e - b) / a -
        (actNowValue (fun act θ => a * x act θ + b) p - b) / a = evsi x p e ∧
      (perfectValue (fun act θ => a * x act θ + b) p - b) / a -
        (actNowValue (fun act θ => a * x act θ + b) p - b) / a = evpi x p ∧
      (partialValue (fun act θ => a * x act θ + b) p cell - b) / a -
        (actNowValue (fun act θ => a * x act θ + b) p - b) / a = evppi x p cell) ∧
  (∀ {Θ : Type} [Fintype Θ] [Nonempty Θ]
      (r : ℝ) (p x y : Θ → ℝ) (c m t : ℝ),
      0 < r → NonnegPrior p → NormalisedPrior p →
      caraCE r p x = m - (1 / r) * Real.log (∑ θ, p θ * Real.exp (-r * (x θ - m))) ∧
      caraCE r p (fun θ => x θ + c) = caraCE r p x + c ∧
      caraCE r p (fun _ => c) = c ∧
      minOver x ≤ caraCE r p x ∧ caraCE r p x ≤ maxOver x ∧
      caraCE r p x ≤ ∑ θ, p θ * x θ ∧
      ((∀ θ, x θ ≤ y θ) → caraCE r p x ≤ caraCE r p y) ∧
      (0 ≤ t → t ≤ 1 →
        (1 - t) * caraCE r p x + t * caraCE r p y ≤
          caraCE r p (fun θ => (1 - t) * x θ + t * y θ))) ∧
  (∀ {A Θ Z : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Nonempty Θ] [Fintype Z]
      (r : ℝ) (x : A → Θ → ℝ) (p : Θ → ℝ) (e : Θ → Z → ℝ) (v : ℝ),
      0 < r → NonnegPrior p → NormalisedPrior p → StochasticKernel e →
      caraActNowCE r x p = maxOver (fun a => caraCE r p (x a)) ∧
      (caraInformedVal r x p e v = caraActNowVal r x p ↔
        v = caraInformedCE r x p e - caraActNowCE r x p) ∧
      0 ≤ caraInformedCE r x p e - caraActNowCE r x p) ∧
  (∀ {A Θ I : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Nonempty Θ] [Fintype I] [Nonempty I]
      (η : ℝ) (μ : I → ℝ) (u : A → Θ → ℝ) (P : I → Θ → ℝ) (x y : Θ → ℝ) (a : A) (c t : ℝ),
      0 < η → NonnegPrior μ → NormalisedPrior μ →
      (∀ i, NonnegPrior (P i)) → (∀ i, NormalisedPrior (P i)) →
      lowerExpectedUtility u P a ≤ expSmoothAmbiguity η μ P (u a) ∧
      expSmoothAmbiguity η μ P x ≤ ∑ θ, mixture μ P θ * x θ ∧
      expSmoothAmbiguity η μ P (u a) ≤ upperExpectedUtility u P a ∧
      expSmoothAmbiguity η μ P (fun θ => x θ + c) = expSmoothAmbiguity η μ P x + c ∧
      expSmoothAmbiguity η μ P (fun _ => c) = c ∧
      ((∀ θ, x θ ≤ y θ) → expSmoothAmbiguity η μ P x ≤ expSmoothAmbiguity η μ P y) ∧
      (0 ≤ t → t ≤ 1 →
        (1 - t) * expSmoothAmbiguity η μ P x + t * expSmoothAmbiguity η μ P y ≤
          expSmoothAmbiguity η μ P (fun θ => (1 - t) * x θ + t * y θ)) ∧
      (∀ φ φInv : ℝ → ℝ, ConcaveOn ℝ Set.univ φ → StrictMono φ →
        (∀ z, φInv (φ z) = z) → Monotone φInv →
        smoothAmbiguity φ φInv μ P x ≤ ∑ θ, mixture μ P θ * x θ))

/-- Linear certainty-equivalent EVSI, EVPI, and EVPPI equal plain outcome VOI identically. -/
abbrev Shadow1 : Prop :=
  ∀ {A Θ Z C K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
    [Fintype C] [DecidableEq C] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (x : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (cell : Θ → C) (a b : K),
    NormalisedPrior p → NormalisedKernel e → 0 < a →
    (valueWithInformation (fun act θ => a * x act θ + b) p e - b) / a -
      (actNowValue (fun act θ => a * x act θ + b) p - b) / a = evsi x p e ∧
    (perfectValue (fun act θ => a * x act θ + b) p - b) / a -
      (actNowValue (fun act θ => a * x act θ + b) p - b) / a = evpi x p ∧
    (partialValue (fun act θ => a * x act θ + b) p cell - b) / a -
      (actNowValue (fun act θ => a * x act θ + b) p - b) / a = evppi x p cell

/-- CARA certainty equivalent: log-sum-exp identity, translation equivariance, bounds, monotonicity, risk aversion, and concavity. -/
abbrev Shadow2 : Prop :=
  ∀ {Θ : Type} [Fintype Θ] [Nonempty Θ]
    (r : ℝ) (p x y : Θ → ℝ) (c m t : ℝ),
    0 < r → NonnegPrior p → NormalisedPrior p →
    caraCE r p x = m - (1 / r) * Real.log (∑ θ, p θ * Real.exp (-r * (x θ - m))) ∧
    caraCE r p (fun θ => x θ + c) = caraCE r p x + c ∧
    caraCE r p (fun _ => c) = c ∧
    minOver x ≤ caraCE r p x ∧ caraCE r p x ≤ maxOver x ∧
    caraCE r p x ≤ ∑ θ, p θ * x θ ∧
    ((∀ θ, x θ ≤ y θ) → caraCE r p x ≤ caraCE r p y) ∧
    (0 ≤ t → t ≤ 1 →
      (1 - t) * caraCE r p x + t * caraCE r p y ≤
        caraCE r p (fun θ => (1 - t) * x θ + t * y θ))

/-- Howard's (1966) CARA buying-price theorem: `V_info(v) = V_0 ↔ v = CE_info - CE_0 ≥ 0`. -/
abbrev Shadow3 : Prop :=
  ∀ {A Θ Z : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Nonempty Θ] [Fintype Z]
    (r : ℝ) (x : A → Θ → ℝ) (p : Θ → ℝ) (e : Θ → Z → ℝ) (v : ℝ),
    0 < r → NonnegPrior p → NormalisedPrior p → StochasticKernel e →
    caraActNowCE r x p = maxOver (fun a => caraCE r p (x a)) ∧
    (caraInformedVal r x p e v = caraActNowVal r x p ↔
      v = caraInformedCE r x p e - caraActNowCE r x p) ∧
    0 ≤ caraInformedCE r x p e - caraActNowCE r x p

/-- KMM smooth ambiguity: sandwiched between lower and mixture/upper expectations, monotone, translation-equivariant, and concave. -/
abbrev Shadow4 : Prop :=
  ∀ {A Θ I : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Nonempty Θ] [Fintype I] [Nonempty I]
    (η : ℝ) (μ : I → ℝ) (u : A → Θ → ℝ) (P : I → Θ → ℝ) (x y : Θ → ℝ) (a : A) (c t : ℝ),
    0 < η → NonnegPrior μ → NormalisedPrior μ →
    (∀ i, NonnegPrior (P i)) → (∀ i, NormalisedPrior (P i)) →
    lowerExpectedUtility u P a ≤ expSmoothAmbiguity η μ P (u a) ∧
    expSmoothAmbiguity η μ P x ≤ ∑ θ, mixture μ P θ * x θ ∧
    expSmoothAmbiguity η μ P (u a) ≤ upperExpectedUtility u P a ∧
    expSmoothAmbiguity η μ P (fun θ => x θ + c) = expSmoothAmbiguity η μ P x + c ∧
    expSmoothAmbiguity η μ P (fun _ => c) = c ∧
    ((∀ θ, x θ ≤ y θ) → expSmoothAmbiguity η μ P x ≤ expSmoothAmbiguity η μ P y) ∧
    (0 ≤ t → t ≤ 1 →
      (1 - t) * expSmoothAmbiguity η μ P x + t * expSmoothAmbiguity η μ P y ≤
        expSmoothAmbiguity η μ P (fun θ => (1 - t) * x θ + t * y θ)) ∧
    (∀ φ φInv : ℝ → ℝ, ConcaveOn ℝ Set.univ φ → StrictMono φ →
      (∀ z, φInv (φ z) = z) → Monotone φInv →
      smoothAmbiguity φ φInv μ P x ≤ ∑ θ, mixture μ P θ * x θ)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `CertaintyEquivalentVOI.lean` proves `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro A Θ Z C K _ _ _ _ _ _ _ _ _ x p e cell a b hp1 he ha
    exact ⟨ceEvsi_linear_eq_evsi x hp1 he ha b,
      ceEvpi_linear_eq_evpi x hp1 ha b,
      ceEvppi_linear_eq_evppi x hp1 cell ha b⟩
  · intro Θ _ _ r p x y c m t hr hp hp1
    exact ⟨caraCE_logSumExp_eq hr.ne' hp hp1 x m,
      caraCE_add_const hr.ne' hp hp1 x c,
      caraCE_const hr.ne' hp1 c,
      minOver_le_caraCE hr hp hp1 x,
      caraCE_le_maxOver hr hp hp1 x,
      caraCE_le_mean hr hp hp1 x,
      fun hxy => caraCE_mono hr hp hp1 hxy,
      fun ht0 ht1 => caraCE_concave hr hp hp1 x y ht0 ht1⟩
  · intro A Θ Z _ _ _ _ _ r x p e v hr hp hp1 he
    exact ⟨caraActNowCE_eq_maxOver_caraCE hr x hp hp1,
      cara_buying_price_eq_ce_gain hr x hp hp1 he v,
      cara_buying_price_nonneg hr x hp hp1 he⟩
  · intro A Θ I _ _ _ _ _ _ η μ u P x y a c t hη hμ hμ1 hPn hP1
    exact ⟨lowerExpectedUtility_le_expSmoothAmbiguity hη hμ hμ1 u P a,
      expSmoothAmbiguity_le_mixture hη hμ hμ1 P x,
      expSmoothAmbiguity_le_upperExpectedUtility hη hμ hμ1 u P a,
      expSmoothAmbiguity_add_const hη.ne' hμ hμ1 hP1 x c,
      expSmoothAmbiguity_const hη.ne' hμ1 hP1 c,
      fun hxy => expSmoothAmbiguity_mono hη hμ hμ1 hPn hxy,
      fun ht0 ht1 => expSmoothAmbiguity_concave hη hμ hμ1 P x y ht0 ht1,
      fun _ _ hconc hmono hinv hinvM =>
        smoothAmbiguity_le_mixture_of_concave hconc hmono hinv hinvM hμ hμ1 P x⟩

end DecisionAnalysisProofs.Shadows.CertaintyEquivalentAndSmoothAmbiguity
