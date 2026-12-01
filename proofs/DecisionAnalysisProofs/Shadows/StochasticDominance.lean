import DecisionAnalysisProofs.Finite.StochasticDominance

/-!
# SA-PASS shadow module: First- and second-order stochastic dominance

Claim `da.stochastic-dominance`, from `StochasticDominance.lean`.
Decomposes FSD/SSD theory into four atomic shadows: preorder/strict-order hierarchy and
statewise dominance, expected-utility and Rockafellar-Uryasev CVaR soundness, efficiency-set
nesting and nonemptiness, and finite-support exactness.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.StochasticDominance

open Finset DecisionAnalysisProofs

abbrev Candidate : Prop :=
  (∀ {Θ Θ' Θ'' K : Type} [Fintype Θ] [Fintype Θ'] [Fintype Θ'']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (x : Θ → K) (p : Θ → K) (y : Θ' → K) (q : Θ' → K) (z : Θ'' → K) (r : Θ'' → K),
      (FSD x p x p ∧ (FSD x p y q → FSD y q z r → FSD x p z r) ∧
        ¬ StrictFSD x p x p ∧ (StrictFSD x p y q → StrictFSD y q z r → StrictFSD x p z r)) ∧
      (SSD x p x p ∧ (SSD x p y q → SSD y q z r → SSD x p z r) ∧
        ¬ StrictSSD x p x p ∧ (StrictSSD x p y q → StrictSSD y q z r → StrictSSD x p z r)) ∧
      (NormalisedPrior p → NormalisedPrior q →
        (FSD x p y q → SSD x p y q) ∧ (StrictFSD x p y q → StrictSSD x p y q))) ∧
  (∀ {Θ Θ' K : Type} [Fintype Θ] [Fintype Θ']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (x : Θ → K) (p : Θ → K) (y : Θ' → K) (q : Θ' → K),
      NormalisedPrior p → NormalisedPrior q →
      (FSD x p y q → ∀ g : K → K, Monotone g → ∑ θ', q θ' * g (y θ') ≤ ∑ θ, p θ * g (x θ)) ∧
      (SSD x p y q →
        (∑ θ', q θ' * y θ' ≤ ∑ θ, p θ * x θ) ∧
        (∀ α t : K, 0 < α → cvarObj y q α t ≤ cvarObj x p α t) ∧
        (∀ g : K → K, Monotone g → ConcaveOn K Set.univ g →
          ∑ θ', q θ' * g (y θ') ≤ ∑ θ, p θ * g (x θ)))) ∧
  (∀ {A Θ K : Type} [Fintype A] [Nonempty A] [Fintype Θ]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (p : Θ → K),
      (∃ a, IsFSDUndominated u p a) ∧
      (∃ a, IsSSDUndominated u p a) ∧
      (NormalisedPrior p →
        (∀ a, IsSSDUndominated u p a → IsFSDUndominated u p a) ∧
        (∀ a, (∀ b, b ≠ a → expectedUtility u p b < expectedUtility u p a) →
          IsSSDUndominated u p a))) ∧
  (∀ {Θ Θ' K : Type} [Fintype Θ] [Fintype Θ']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K] [DecidableEq K]
      (x : Θ → K) (p : Θ → K) (y : Θ' → K) (q : Θ' → K),
      (FSD x p y q ↔ ∀ t ∈ (Finset.univ.image x ∪ Finset.univ.image y), cdf x p t ≤ cdf y q t) ∧
      (StrictFSD x p y q ↔
        (∀ t ∈ (Finset.univ.image x ∪ Finset.univ.image y), cdf x p t ≤ cdf y q t) ∧
        (∃ t ∈ (Finset.univ.image x ∪ Finset.univ.image y), cdf x p t < cdf y q t)) ∧
      (NormalisedPrior p → NormalisedPrior q →
        (SSD x p y q ↔
          ∀ z ∈ (Finset.univ.image x ∪ Finset.univ.image y),
            integratedCdf x p z ≤ integratedCdf y q z) ∧
        (StrictSSD x p y q ↔
          (∀ z ∈ (Finset.univ.image x ∪ Finset.univ.image y),
            integratedCdf x p z ≤ integratedCdf y q z) ∧
          (∃ z ∈ (Finset.univ.image x ∪ Finset.univ.image y),
            integratedCdf x p z < integratedCdf y q z))))

/-- FSD and SSD order laws (preorders, strict partial orders) and `FSD → SSD` / `StrictFSD → StrictSSD`. -/
abbrev Shadow1 : Prop :=
  ∀ {Θ Θ' Θ'' K : Type} [Fintype Θ] [Fintype Θ'] [Fintype Θ'']
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (x : Θ → K) (p : Θ → K) (y : Θ' → K) (q : Θ' → K) (z : Θ'' → K) (r : Θ'' → K),
    (FSD x p x p ∧ (FSD x p y q → FSD y q z r → FSD x p z r) ∧
      ¬ StrictFSD x p x p ∧ (StrictFSD x p y q → StrictFSD y q z r → StrictFSD x p z r)) ∧
    (SSD x p x p ∧ (SSD x p y q → SSD y q z r → SSD x p z r) ∧
      ¬ StrictSSD x p x p ∧ (StrictSSD x p y q → StrictSSD y q z r → StrictSSD x p z r)) ∧
    (NormalisedPrior p → NormalisedPrior q →
      (FSD x p y q → SSD x p y q) ∧ (StrictFSD x p y q → StrictSSD x p y q))

/-- Expected-utility soundness of FSD (all monotone utilities) and SSD (mean, CVaR, and all monotone concave utilities). -/
abbrev Shadow2 : Prop :=
  ∀ {Θ Θ' K : Type} [Fintype Θ] [Fintype Θ']
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (x : Θ → K) (p : Θ → K) (y : Θ' → K) (q : Θ' → K),
    NormalisedPrior p → NormalisedPrior q →
    (FSD x p y q → ∀ g : K → K, Monotone g → ∑ θ', q θ' * g (y θ') ≤ ∑ θ, p θ * g (x θ)) ∧
    (SSD x p y q →
      (∑ θ', q θ' * y θ' ≤ ∑ θ, p θ * x θ) ∧
      (∀ α t : K, 0 < α → cvarObj y q α t ≤ cvarObj x p α t) ∧
      (∀ g : K → K, Monotone g → ConcaveOn K Set.univ g →
        ∑ θ', q θ' * g (y θ') ≤ ∑ θ, p θ * g (x θ)))

/-- Efficiency sets are nonempty, `SSD-undominated ⊆ FSD-undominated`, and unique Bayes actions are SSD-undominated. -/
abbrev Shadow3 : Prop :=
  ∀ {A Θ K : Type} [Fintype A] [Nonempty A] [Fintype Θ]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (p : Θ → K),
    (∃ a, IsFSDUndominated u p a) ∧
    (∃ a, IsSSDUndominated u p a) ∧
    (NormalisedPrior p →
      (∀ a, IsSSDUndominated u p a → IsFSDUndominated u p a) ∧
      (∀ a, (∀ b, b ≠ a → expectedUtility u p b < expectedUtility u p a) →
        IsSSDUndominated u p a))

/-- Checking FSD, StrictFSD, SSD, and StrictSSD over all thresholds reduces exactly to the finite support union. -/
abbrev Shadow4 : Prop :=
  ∀ {Θ Θ' K : Type} [Fintype Θ] [Fintype Θ']
    [Field K] [LinearOrder K] [IsStrictOrderedRing K] [DecidableEq K]
    (x : Θ → K) (p : Θ → K) (y : Θ' → K) (q : Θ' → K),
    (FSD x p y q ↔ ∀ t ∈ (Finset.univ.image x ∪ Finset.univ.image y), cdf x p t ≤ cdf y q t) ∧
    (StrictFSD x p y q ↔
      (∀ t ∈ (Finset.univ.image x ∪ Finset.univ.image y), cdf x p t ≤ cdf y q t) ∧
      (∃ t ∈ (Finset.univ.image x ∪ Finset.univ.image y), cdf x p t < cdf y q t)) ∧
    (NormalisedPrior p → NormalisedPrior q →
      (SSD x p y q ↔
        ∀ z ∈ (Finset.univ.image x ∪ Finset.univ.image y),
          integratedCdf x p z ≤ integratedCdf y q z) ∧
      (StrictSSD x p y q ↔
        (∀ z ∈ (Finset.univ.image x ∪ Finset.univ.image y),
          integratedCdf x p z ≤ integratedCdf y q z) ∧
        (∃ z ∈ (Finset.univ.image x ∪ Finset.univ.image y),
          integratedCdf x p z < integratedCdf y q z)))

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `StochasticDominance.lean` proves `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro Θ Θ' Θ'' K _ _ _ _ _ _ x p y q z r
    exact ⟨⟨fsd_refl x p, fsd_trans, strictFSD_irrefl x p, strictFSD_trans⟩,
      ⟨ssd_refl x p, ssd_trans, strictSSD_irrefl x p, strictSSD_trans⟩,
      fun hp1 hq1 => ⟨ssd_of_fsd hp1 hq1, strictSSD_of_strictFSD hp1 hq1⟩⟩
  · intro Θ Θ' K _ _ _ _ _ x p y q hp1 hq1
    exact ⟨fun h _ hg => expected_le_of_fsd hp1 hq1 h hg,
      fun h => ⟨mean_le_of_ssd hp1 hq1 h, fun _ t hα => cvarObj_le_of_ssd h hα t,
        fun _ hg hconc => expected_le_of_ssd hp1 hq1 h hg hconc⟩⟩
  · intro A Θ K _ _ _ _ _ _ u p
    exact ⟨exists_isFSDUndominated u p, exists_isSSDUndominated u p,
      fun hp1 => ⟨fun _ h => h.isFSDUndominated hp1,
        fun _ huniq => isSSDUndominated_of_unique_bayes hp1 huniq⟩⟩
  · intro Θ Θ' K _ _ _ _ _ _ x p y q
    exact ⟨fsd_iff_on_support, strictFSD_iff_on_support,
      fun hp1 hq1 => ⟨ssd_iff_on_support hp1 hq1, strictSSD_iff_on_support hp1 hq1⟩⟩

end DecisionAnalysisProofs.Shadows.StochasticDominance
