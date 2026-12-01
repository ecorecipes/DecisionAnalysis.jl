import DecisionAnalysisProofs.Finite.InfoGap

/-!
# SA-PASS shadow module: Total-variation info-gap robustness and opportuneness

Claim `da.info-gap-robustness`, from `InfoGap.lean`.
Separates horizon monotonicity and boundary characterisations (`α = 0, 1`), exact TV-ball
mass-shift duality for worst-case drop, exact mass-shift duality for best-case gain, and global
optimality of greedy threshold-saturating shifts certifying `GuaranteedAt` / `¬ AchievableAt`.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.InfoGapRobustness

open Finset DecisionAnalysisProofs

abbrev Candidate : Prop :=
  (∀ {Θ K : Type} [Fintype Θ] [Nonempty Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (q p₀ : Θ → K) (r w α α' : K),
      NonnegPrior p₀ → NormalisedPrior p₀ →
      (α ≤ α' → GuaranteedAt q p₀ r α' → GuaranteedAt q p₀ r α) ∧
      (α ≤ α' → AchievableAt q p₀ w α → AchievableAt q p₀ w α') ∧
      (GuaranteedAt q p₀ r 0 ↔ r ≤ ∑ θ, p₀ θ * q θ) ∧
      (GuaranteedAt q p₀ r 1 ↔ r ≤ minOver q) ∧
      (AchievableAt q p₀ w 0 ↔ w ≤ ∑ θ, p₀ θ * q θ) ∧
      (AchievableAt q p₀ w 1 ↔ w ≤ maxOver q)) ∧
  (∀ {Θ K : Type} [Fintype Θ] [Nonempty Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (q p₀ : Θ → K) (α : K),
      NonnegPrior p₀ → NormalisedPrior p₀ →
      (∀ p, InTVBall p₀ α p → ∃ δ : Θ → K, ShiftFeasible p₀ α δ ∧
        ∑ θ, p₀ θ * q θ - ∑ θ, p θ * q θ ≤ ∑ θ, δ θ * (q θ - minOver q)) ∧
      (∀ δ, ShiftFeasible p₀ α δ → ∃ p : Θ → K, InTVBall p₀ α p ∧
        ∑ θ, p₀ θ * q θ - ∑ θ, p θ * q θ = ∑ θ, δ θ * (q θ - minOver q))) ∧
  (∀ {Θ K : Type} [Fintype Θ] [Nonempty Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (q p₀ : Θ → K) (α : K),
      NonnegPrior p₀ → NormalisedPrior p₀ →
      (∀ p, InTVBall p₀ α p → ∃ δ : Θ → K, ShiftFeasible p₀ α δ ∧
        ∑ θ, p θ * q θ - ∑ θ, p₀ θ * q θ ≤ ∑ θ, δ θ * (maxOver q - q θ)) ∧
      (∀ δ, ShiftFeasible p₀ α δ → ∃ p : Θ → K, InTVBall p₀ α p ∧
        ∑ θ, p θ * q θ - ∑ θ, p₀ θ * q θ = ∑ θ, δ θ * (maxOver q - q θ))) ∧
  (∀ {Θ K : Type} [Fintype Θ] [Nonempty Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (q p₀ δStar : Θ → K) (r w α t : K),
      NonnegPrior p₀ → NormalisedPrior p₀ →
      (minOver q ≤ t → (∀ θ, t < q θ → δStar θ = p₀ θ) → (∀ θ, q θ < t → δStar θ = 0) →
        (t - minOver q) * (α - ∑ θ, δStar θ) = 0 →
        (∀ δ, ShiftFeasible p₀ α δ →
          ∑ θ, δ θ * (q θ - minOver q) ≤ ∑ θ, δStar θ * (q θ - minOver q)) ∧
        (r ≤ ∑ θ, p₀ θ * q θ - ∑ θ, δStar θ * (q θ - minOver q) → GuaranteedAt q p₀ r α)) ∧
      (t ≤ maxOver q → (∀ θ, q θ < t → δStar θ = p₀ θ) → (∀ θ, t < q θ → δStar θ = 0) →
        (maxOver q - t) * (α - ∑ θ, δStar θ) = 0 →
        (∀ δ, ShiftFeasible p₀ α δ →
          ∑ θ, δ θ * (maxOver q - q θ) ≤ ∑ θ, δStar θ * (maxOver q - q θ)) ∧
        (∑ θ, p₀ θ * q θ + ∑ θ, δStar θ * (maxOver q - q θ) < w → ¬ AchievableAt q p₀ w α)))

/-- Robustness is antitone and opportuneness is monotone in horizon `α`, with exact `α = 0` and `α = 1` characterisations. -/
abbrev Shadow1 : Prop :=
  ∀ {Θ K : Type} [Fintype Θ] [Nonempty Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (q p₀ : Θ → K) (r w α α' : K),
    NonnegPrior p₀ → NormalisedPrior p₀ →
    (α ≤ α' → GuaranteedAt q p₀ r α' → GuaranteedAt q p₀ r α) ∧
    (α ≤ α' → AchievableAt q p₀ w α → AchievableAt q p₀ w α') ∧
    (GuaranteedAt q p₀ r 0 ↔ r ≤ ∑ θ, p₀ θ * q θ) ∧
    (GuaranteedAt q p₀ r 1 ↔ r ≤ minOver q) ∧
    (AchievableAt q p₀ w 0 ↔ w ≤ ∑ θ, p₀ θ * q θ) ∧
    (AchievableAt q p₀ w 1 ↔ w ≤ maxOver q)

/-- Exact mass-shift equivalence for worst-case expected payoff drop over `InTVBall p₀ α`. -/
abbrev Shadow2 : Prop :=
  ∀ {Θ K : Type} [Fintype Θ] [Nonempty Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (q p₀ : Θ → K) (α : K),
    NonnegPrior p₀ → NormalisedPrior p₀ →
    (∀ p, InTVBall p₀ α p → ∃ δ : Θ → K, ShiftFeasible p₀ α δ ∧
      ∑ θ, p₀ θ * q θ - ∑ θ, p θ * q θ ≤ ∑ θ, δ θ * (q θ - minOver q)) ∧
    (∀ δ, ShiftFeasible p₀ α δ → ∃ p : Θ → K, InTVBall p₀ α p ∧
      ∑ θ, p₀ θ * q θ - ∑ θ, p θ * q θ = ∑ θ, δ θ * (q θ - minOver q))

/-- Exact mass-shift equivalence for best-case expected payoff gain over `InTVBall p₀ α`. -/
abbrev Shadow3 : Prop :=
  ∀ {Θ K : Type} [Fintype Θ] [Nonempty Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (q p₀ : Θ → K) (α : K),
    NonnegPrior p₀ → NormalisedPrior p₀ →
    (∀ p, InTVBall p₀ α p → ∃ δ : Θ → K, ShiftFeasible p₀ α δ ∧
      ∑ θ, p θ * q θ - ∑ θ, p₀ θ * q θ ≤ ∑ θ, δ θ * (maxOver q - q θ)) ∧
    (∀ δ, ShiftFeasible p₀ α δ → ∃ p : Θ → K, InTVBall p₀ α p ∧
      ∑ θ, p θ * q θ - ∑ θ, p₀ θ * q θ = ∑ θ, δ θ * (maxOver q - q θ))

/-- Greedy threshold-saturating shifts are globally optimal and certify `GuaranteedAt` / `¬ AchievableAt`. -/
abbrev Shadow4 : Prop :=
  ∀ {Θ K : Type} [Fintype Θ] [Nonempty Θ] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (q p₀ δStar : Θ → K) (r w α t : K),
    NonnegPrior p₀ → NormalisedPrior p₀ →
    (minOver q ≤ t → (∀ θ, t < q θ → δStar θ = p₀ θ) → (∀ θ, q θ < t → δStar θ = 0) →
      (t - minOver q) * (α - ∑ θ, δStar θ) = 0 →
      (∀ δ, ShiftFeasible p₀ α δ →
        ∑ θ, δ θ * (q θ - minOver q) ≤ ∑ θ, δStar θ * (q θ - minOver q)) ∧
      (r ≤ ∑ θ, p₀ θ * q θ - ∑ θ, δStar θ * (q θ - minOver q) → GuaranteedAt q p₀ r α)) ∧
    (t ≤ maxOver q → (∀ θ, q θ < t → δStar θ = p₀ θ) → (∀ θ, t < q θ → δStar θ = 0) →
      (maxOver q - t) * (α - ∑ θ, δStar θ) = 0 →
      (∀ δ, ShiftFeasible p₀ α δ →
        ∑ θ, δ θ * (maxOver q - q θ) ≤ ∑ θ, δStar θ * (maxOver q - q θ)) ∧
      (∑ θ, p₀ θ * q θ + ∑ θ, δStar θ * (maxOver q - q θ) < w → ¬ AchievableAt q p₀ w α))

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `InfoGap.lean` proves `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro Θ K _ _ _ _ _ q p₀ r w α α' hp0 hp1
    exact ⟨fun hle h => guaranteedAt_antitone hle h,
      fun hle h => achievableAt_monotone hle h,
      guaranteedAt_zero_iff hp0 hp1 r,
      guaranteedAt_one_iff hp0 hp1 r,
      achievableAt_zero_iff hp0 hp1 w,
      achievableAt_one_iff hp0 hp1 w⟩
  · intro Θ K _ _ _ _ _ q p₀ α hp0 hp1
    exact ⟨fun _ hp => tvBall_drop_le q hp0 hp1 hp,
      fun _ hδ => exists_tvBall_attaining_shift q hp1 hδ⟩
  · intro Θ K _ _ _ _ _ q p₀ α hp0 hp1
    exact ⟨fun _ hp => tvBall_gain_le q hp0 hp1 hp,
      fun _ hδ => exists_tvBall_attaining_gain_shift q hp1 hδ⟩
  · intro Θ K _ _ _ _ _ q p₀ δStar r w α t hp0 hp1
    exact ⟨fun ht hh hl hs =>
        ⟨fun _ hδ => greedy_drop_shift_optimal q ht hh hl hs hδ,
         fun hr => guaranteedAt_of_greedy_drop q hp0 hp1 ht hh hl hs hr⟩,
      fun ht hl hh hs =>
        ⟨fun _ hδ => greedy_gain_shift_optimal q ht hl hh hs hδ,
         fun hw => not_achievableAt_of_greedy_gain q hp0 hp1 ht hl hh hs hw⟩⟩

end DecisionAnalysisProofs.Shadows.InfoGapRobustness
