import DecisionAnalysisProofs.Finite.ConceptionRobustness
import DecisionAnalysisProofs.Certificate.Track3

/-!
# SA-PASS shadow module: Conception sets and dual epistemic–normative decision analysis

Claim `da.conception-robustness`, from `Finite/ConceptionRobustness.lean` and
`Certificate/Track3.lean`. Separates monotone deterministic order invariance and
constructive strictly-convex EU/EVPI reversal under uncertainty, unanimous optimality
over the convex hull of conceptions and statewise-dominance full post-information
consensus, separating-pair upper bounds on post-information consensus probability, and
soundness of `"conception-robustness/1"` in both unanimous and contested modes.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.ConceptionRobustness

open Finset DecisionAnalysisProofs DecisionAnalysisProofs.Certificate

/-- Monotone maps preserve deterministic statewise optimality, strictly monotone maps
preserve exact statewise `argmax` and post-information state consensus, while the strictly
increasing convex map `x ↦ x²` on `ℚ≥0` strictly reverses the EU winner and strictly
changes EVPI on a nonnegative 2×2 rational problem. -/
abbrev Shadow1 : Prop :=
  (∀ {A Θ K : Type} [Fintype A] [Nonempty A] [Fintype Θ]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (φ : K → K) (u : A → Θ → K) (θ : Θ) (a : A),
      (Monotone φ → IsStateOptimal u θ a → IsStateOptimal (transformPayoff φ u) θ a) ∧
      (StrictMono φ → (IsStateOptimal (transformPayoff φ u) θ a ↔ IsStateOptimal u θ a))) ∧
  (NonnegPrior curvP ∧ NormalisedPrior curvP ∧
    (∀ a θ, 0 ≤ curvU a θ) ∧
    (∀ x y : ℚ, 0 ≤ x → x < y → sqMap x < sqMap y) ∧
    (∀ x y : ℚ, x ≠ y → sqMap ((x + y) / 2) < (sqMap x + sqMap y) / 2) ∧
    expectedUtility curvU curvP 0 < expectedUtility curvU curvP 1 ∧
    expectedUtility (transformPayoff sqMap curvU) curvP 1 <
      expectedUtility (transformPayoff sqMap curvU) curvP 0 ∧
    evpi curvU curvP = 1 / 2 ∧
    evpi (transformPayoff sqMap curvU) curvP = 2 ∧
    evpi curvU curvP ≠ evpi (transformPayoff sqMap curvU) curvP)

/-- Unanimous Bayes optimality across generator conceptions extends to every nonnegative
linear (hence convex) combination, and statewise dominance across all conceptions yields
`postInfoConsensusProb = 1` and `residualNormativeConflict = 0`. -/
abbrev Shadow2 : Prop :=
  (∀ {A Θ C K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype C]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (U : C → A → Θ → K) (p : Θ → K) (a : A) (w : C → K),
      IsUnanimousOptimal U p a → (∀ c, 0 ≤ w c) →
      IsBayes (weightedPayoff w U) p a) ∧
  (∀ {A Θ C K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype C]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (U : C → A → Θ → K) (p : Θ → K),
      NormalisedPrior p →
      (∃ a : A, ∀ c θ, IsStateOptimal (U c) θ a) →
      postInfoConsensusProb U p = 1 ∧ residualNormativeConflict U p = 0)

/-- Separating conception pairs on a state subset `S` bound `postInfoConsensusProb` above
by `1 - ∑ θ ∈ S, p θ` and bound `residualNormativeConflict` below by `∑ θ ∈ S, p θ`. -/
abbrev Shadow3 : Prop :=
  ∀ {A Θ C K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [DecidableEq Θ] [Fintype C]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (U : C → A → Θ → K) (p : Θ → K) (S : Finset Θ),
      NonnegPrior p → NormalisedPrior p →
      (∀ θ ∈ S, HasSeparatingPair U θ) →
      postInfoConsensusProb U p ≤ 1 - ∑ θ ∈ S, p θ ∧
      ∑ θ ∈ S, p θ ≤ residualNormativeConflict U p

/-- Soundness of `"conception-robustness/1"` certifying either convex-hull optimality of a
unanimous action or an exact strict upper bound `< 1` on `postInfoConsensusProb` via
pairwise separating state witnesses. -/
abbrev Shadow4 : Prop :=
  ∀ (raw : RawConceptionRobustness), checkConceptionRobustness raw = true →
    NonnegPrior raw.p ∧ NormalisedPrior raw.p ∧
    (raw.mode = "unanimous" ∨ raw.mode = "contested_post_info") ∧
    (raw.mode = "unanimous" →
      ∃ (a : ℕ) (ha : a < raw.nA),
        raw.unanimousAction = some a ∧
        IsUnanimousOptimal raw.U raw.p ⟨a, ha⟩ ∧
        ∀ w : Fin raw.nC → ℚ, (∀ c, 0 ≤ w c) →
          IsBayes (weightedPayoff w raw.U) raw.p ⟨a, ha⟩) ∧
    (raw.mode = "contested_post_info" →
      ∃ (ub lb : ℚ),
        raw.consensusUpperBound = some ub ∧
        raw.residualConflictLowerBound = some lb ∧
        0 < lb ∧ ub = 1 - lb ∧
        postInfoConsensusProb raw.U raw.p ≤ ub ∧
        lb ≤ residualNormativeConflict raw.U raw.p ∧
        postInfoConsensusProb raw.U raw.p < 1)

abbrev Candidate : Prop := Shadow1 ∧ Shadow2 ∧ Shadow3 ∧ Shadow4

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `ConceptionRobustness.lean` and `Certificate/Track3.lean` prove
`Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨?_, ?_⟩
    · intro A Θ K _ _ _ _ _ _ φ u θ a
      exact ⟨fun hm hopt => monotone_preserves_deterministic_order hm u θ hopt,
        fun hsm => strictMono_preserves_argMax hsm u θ a⟩
    · obtain ⟨hp0, hp1, hu0, hm, hc, hlt1, hlt2, he1, he2, hne, -⟩ :=
        strictly_convex_reverses_eu_and_evpi
      exact ⟨hp0, hp1, hu0, hm, hc, hlt1, hlt2, he1, he2, hne⟩
  · refine ⟨?_, ?_⟩
    · intro A Θ C K _ _ _ _ _ _ _ U p a w hu hw
      exact unanimous_optimal_convex_hull U p hu hw
    · intro A Θ C K _ _ _ _ _ _ _ U p hp1 hdom
      exact statewise_dominance_full_consensus U hp1 hdom
  · intro A Θ C K _ _ _ _ _ _ _ _ U p S hp0 hp1 hsep
    exact separating_pair_bounds_consensus U hp0 hp1 S hsep
  · intro raw hok
    exact RawConceptionRobustness.accepts_sound hok

end DecisionAnalysisProofs.Shadows.ConceptionRobustness
