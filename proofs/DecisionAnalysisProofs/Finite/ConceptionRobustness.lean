import DecisionAnalysisProofs.Finite.ValueOfInformation
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.NormNum

/-!
# DecisionAnalysisProofs.Finite.ConceptionRobustness

Conception sets and dual epistemic–normative decision analysis (`src/conceptions.jl`,
`src/certificates.jl`), operationalising Newman & Peres-Neto (2026, *Ecological Monographs*,
`10.1002/ecm.70098`).

## Conventions

* A family of rival conceptions (substantive value frames or representational transforms) is
  `U : C → A → Θ → K`, sharing finite actions `A`, states `Θ`, and single prior `p : Θ → K`.
* Deterministic (statewise) optimality in state `θ` is `IsStateOptimal u θ a : ∀ a', u a' θ ≤ u a θ`.
* Post-information consensus holds in state `θ` when all conceptions share at least one
  statewise-optimal action (`HasStateConsensus U θ`); `postInfoConsensusProb U p` sums `p θ`
  over consensus states and `residualNormativeConflict U p = 1 - postInfoConsensusProb U p`
  measures irreducible normative conflict even under perfect empirical information.

## Main theorems

* **`monotone_preserves_deterministic_order`**, **`strictMono_preserves_argMax`**,
  **`strictMono_preserves_stateConsensus`**: monotone (respectively strictly monotone)
  re-expressions preserve deterministic order, exact statewise `argmax` sets, and
  post-information state consensus.
* **`strictly_convex_reverses_eu_and_evpi`**: constructive 2-action, 2-state rational
  witness with nonnegative payoffs and uniform belief where the strictly increasing convex
  map `φ(x) = x²` on `ℚ≥0` **strictly reverses the expected-utility winner AND strictly
  changes EVPI** (and scale-normalised EVPI), proving representational normativity under
  empirical uncertainty.
* **`unanimous_optimal_convex_hull`**: if action `a*` is Bayes-optimal under every
  generator conception `c ∈ C`, it is Bayes-optimal under every nonnegative linear (hence
  every convex) combination `∑ c, w c · U c`.
* **`statewise_dominance_full_consensus`**: if one action `a*` statewise dominates all
  rivals under every conception, then `postInfoConsensusProb U p = 1` and
  `residualNormativeConflict U p = 0`.
* **`separating_pair_bounds_consensus`**: if every state `θ ∈ S` admits a separating pair
  of conceptions `(c₁, c₂)` whose statewise optimal sets are disjoint, then
  `postInfoConsensusProb U p ≤ 1 - ∑ θ ∈ S, p θ` and
  `∑ θ ∈ S, p θ ≤ residualNormativeConflict U p`.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace DecisionAnalysisProofs

open Finset

variable {A Θ C : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype C]
  {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-! ### Deterministic statewise optimality and monotone re-expression -/

/-- Action `a` is statewise optimal in state `θ` for payoff table `u`. -/
def IsStateOptimal (u : A → Θ → K) (θ : Θ) (a : A) : Prop :=
  ∀ a', u a' θ ≤ u a θ

instance (u : A → Θ → K) (θ : Θ) (a : A) : Decidable (IsStateOptimal u θ a) := by
  unfold IsStateOptimal; infer_instance

/-- Pointwise composition of a payoff table with a scalar representational map `φ`. -/
def transformPayoff (φ : K → K) (u : A → Θ → K) : A → Θ → K :=
  fun a θ => φ (u a θ)

omit [Fintype A] [Nonempty A] [Fintype Θ] in
/-- Any monotone re-expression `φ` preserves deterministic statewise order and optimality. -/
theorem monotone_preserves_deterministic_order {φ : K → K} (hφ : Monotone φ)
    (u : A → Θ → K) (θ : Θ) {a : A} (hopt : IsStateOptimal u θ a) :
    IsStateOptimal (transformPayoff φ u) θ a :=
  fun a' => hφ (hopt a')

omit [Fintype A] [Nonempty A] [Fintype Θ] in
/-- Any strictly monotone re-expression `φ` preserves the exact statewise `argmax` set. -/
theorem strictMono_preserves_argMax {φ : K → K} (hφ : StrictMono φ)
    (u : A → Θ → K) (θ : Θ) (a : A) :
    IsStateOptimal (transformPayoff φ u) θ a ↔ IsStateOptimal u θ a := by
  constructor
  · intro h a'
    exact hφ.le_iff_le.mp (h a')
  · intro h a'
    exact hφ.monotone (h a')

/-! ### Representational normativity under uncertainty: constructive convex reversal -/

/-- Concrete 2-action, 2-state nonnegative rational payoff table:
action `0` is risky `[0, 3]`, action `1` is safe `[2, 2]`. -/
def curvU : Fin 2 → Fin 2 → ℚ
  | 0, 0 => 0
  | 0, 1 => 3
  | 1, 0 => 2
  | 1, 1 => 2

/-- Uniform rational prior `[1/2, 1/2]` over the two states. -/
def curvP : Fin 2 → ℚ := fun _ => 1 / 2

/-- Strictly increasing strictly convex quadratic map `φ(x) = x²` on `ℚ≥0`. -/
def sqMap (x : ℚ) : ℚ := x * x

/-- **Representational normativity under uncertainty.** On the nonnegative 2-action,
2-state rational table `curvU` under uniform belief `curvP`, the strictly increasing
strictly convex map `φ(x) = x²` on `ℚ≥0`:
1. reverses the strict expected-utility winner (`EU(0) = 3/2 < 2 = EU(1)` becomes
   `EU'(1) = 4 < 9/2 = EU'(0)`), and
2. strictly changes EVPI (`1/2 ≠ 2`) as well as range-normalised EVPI (`1/6 ≠ 2/9`). -/
theorem strictly_convex_reverses_eu_and_evpi :
    NonnegPrior curvP ∧ NormalisedPrior curvP ∧
    (∀ a θ, 0 ≤ curvU a θ) ∧
    (∀ x y : ℚ, 0 ≤ x → x < y → sqMap x < sqMap y) ∧
    (∀ x y : ℚ, x ≠ y → sqMap ((x + y) / 2) < (sqMap x + sqMap y) / 2) ∧
    expectedUtility curvU curvP 0 < expectedUtility curvU curvP 1 ∧
    expectedUtility (transformPayoff sqMap curvU) curvP 1 <
      expectedUtility (transformPayoff sqMap curvU) curvP 0 ∧
    evpi curvU curvP = 1 / 2 ∧
    evpi (transformPayoff sqMap curvU) curvP = 2 ∧
    evpi curvU curvP ≠ evpi (transformPayoff sqMap curvU) curvP ∧
    evpi curvU curvP / 3 ≠ evpi (transformPayoff sqMap curvU) curvP / 9 := by
  have hp0 : NonnegPrior curvP := by
    intro θ; unfold curvP; norm_num
  have hp1 : NormalisedPrior curvP := by
    unfold NormalisedPrior curvP
    rw [Fin.sum_univ_two]; norm_num
  have hu0 : ∀ a θ, 0 ≤ curvU a θ := by
    intro a θ
    fin_cases a <;> fin_cases θ <;> simp [curvU]
  have hmono : ∀ x y : ℚ, 0 ≤ x → x < y → sqMap x < sqMap y := by
    intro x y hx hxy
    unfold sqMap
    nlinarith
  have hconv : ∀ x y : ℚ, x ≠ y → sqMap ((x + y) / 2) < (sqMap x + sqMap y) / 2 := by
    intro x y hne
    unfold sqMap
    have hdiff : x - y ≠ 0 := sub_ne_zero.mpr hne
    have hsq : 0 < (x - y) * (x - y) := mul_self_pos.mpr hdiff
    linarith
  have heu0 : expectedUtility curvU curvP 0 = 3 / 2 := by
    unfold expectedUtility curvU curvP
    rw [Fin.sum_univ_two]; norm_num
  have heu1 : expectedUtility curvU curvP 1 = 2 := by
    unfold expectedUtility curvU curvP
    rw [Fin.sum_univ_two]; norm_num
  have heuSq0 : expectedUtility (transformPayoff sqMap curvU) curvP 0 = 9 / 2 := by
    unfold expectedUtility transformPayoff sqMap curvU curvP
    rw [Fin.sum_univ_two]; norm_num
  have heuSq1 : expectedUtility (transformPayoff sqMap curvU) curvP 1 = 4 := by
    unfold expectedUtility transformPayoff sqMap curvU curvP
    rw [Fin.sum_univ_two]; norm_num
  have hevpi1 : evpi curvU curvP = 1 / 2 := by
    unfold evpi perfectValue actNowValue
    rw [Fin.sum_univ_two, maxOver_fin_two, maxOver_fin_two, maxOver_fin_two, heu0, heu1]
    simp [curvU, curvP]
    norm_num
  have hevpi2 : evpi (transformPayoff sqMap curvU) curvP = 2 := by
    unfold evpi perfectValue actNowValue
    rw [Fin.sum_univ_two, maxOver_fin_two, maxOver_fin_two, maxOver_fin_two, heuSq0, heuSq1]
    simp [transformPayoff, sqMap, curvU, curvP]
    norm_num
  refine ⟨hp0, hp1, hu0, hmono, hconv, ?_, ?_, hevpi1, hevpi2, ?_, ?_⟩
  · linarith
  · linarith
  · rw [hevpi1, hevpi2]; norm_num
  · rw [hevpi1, hevpi2]; norm_num

/-! ### Conception-hull convexity and unanimous optimality -/

/-- Convex/nonnegative linear combination of a conception family `U : C → A → Θ → K`. -/
def weightedPayoff (w : C → K) (U : C → A → Θ → K) : A → Θ → K :=
  fun a θ => ∑ c, w c * U c a θ

/-- Action `a` is unanimously Bayes-optimal across every conception `c ∈ C`. -/
def IsUnanimousOptimal (U : C → A → Θ → K) (p : Θ → K) (a : A) : Prop :=
  ∀ c : C, IsBayes (U c) p a

/-- Action `a` is conception-admissible: Bayes-optimal under some convex combination
`w ∈ Δ(C)` of conceptions (`ConceptionAdmissible`, `src/conceptions.jl`). -/
def IsConceptionAdmissible (U : C → A → Θ → K) (p : Θ → K) (a : A) : Prop :=
  ∃ w : C → K, (∀ c, 0 ≤ w c) ∧ ∑ c, w c = 1 ∧ IsBayes (weightedPayoff w U) p a

omit [Fintype A] [Nonempty A] in
/-- Expected utility is linear in the conception weights. -/
theorem expectedUtility_weightedPayoff (w : C → K) (U : C → A → Θ → K) (p : Θ → K) (a : A) :
    expectedUtility (weightedPayoff w U) p a = ∑ c, w c * expectedUtility (U c) p a := by
  simp only [expectedUtility, weightedPayoff, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun θ _ => by ring

omit [Fintype A] [Nonempty A] in
/-- **Unanimous optimality extends to the entire convex hull of conceptions.**
If action `a` is Bayes-optimal under every generator conception `c ∈ C`, then `a` is
Bayes-optimal under every nonnegative linear combination `∑ c, w c · U c`. -/
theorem unanimous_optimal_convex_hull (U : C → A → Θ → K) (p : Θ → K) {a : A}
    (hu : IsUnanimousOptimal U p a) {w : C → K} (hw : ∀ c, 0 ≤ w c) :
    IsBayes (weightedPayoff w U) p a := by
  intro a'
  rw [expectedUtility_weightedPayoff, expectedUtility_weightedPayoff]
  exact Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (hu c a') (hw c)

omit [Fintype A] [Nonempty A] in
/-- Any action that is Bayes-optimal for a single generator conception `c` is
conception-admissible. -/
theorem IsBayes.isConceptionAdmissible {U : C → A → Θ → K} {p : Θ → K} {a : A} {c : C}
    (h : IsBayes (U c) p a) : IsConceptionAdmissible U p a := by
  classical
  refine ⟨fun c' => if c' = c then 1 else 0, fun c' => ?_, by simp, ?_⟩
  · by_cases hc : c' = c <;> simp [hc]
  · have hwp : weightedPayoff (fun c' => if c' = c then (1 : K) else 0) U = U c := by
      funext b θ
      simp [weightedPayoff]
    rw [hwp]
    exact h

/-! ### Post-information consensus probability and residual normative conflict -/

/-- State `θ` admits post-information consensus: some action is simultaneously statewise
optimal under every conception `c ∈ C`. -/
def HasStateConsensus (U : C → A → Θ → K) (θ : Θ) : Prop :=
  ∃ a : A, ∀ c : C, IsStateOptimal (U c) θ a

instance (U : C → A → Θ → K) (θ : Θ) : Decidable (HasStateConsensus U θ) := by
  unfold HasStateConsensus; infer_instance

omit [Nonempty A] [Fintype Θ] in
/-- Strictly monotone per-conception re-expressions preserve post-information state
consensus. -/
theorem strictMono_preserves_stateConsensus {φ : C → K → K} (hφ : ∀ c, StrictMono (φ c))
    (U : C → A → Θ → K) (θ : Θ) :
    HasStateConsensus (fun c => transformPayoff (φ c) (U c)) θ ↔ HasStateConsensus U θ := by
  unfold HasStateConsensus
  refine exists_congr fun a => forall_congr' fun c => ?_
  exact strictMono_preserves_argMax (hφ c) (U c) θ a

/-- Exact probability under `p` that learning `θ` perfectly produces consensus across all
conceptions (`post_info_consensus_prob`, `src/conceptions.jl`). -/
def postInfoConsensusProb (U : C → A → Θ → K) (p : Θ → K) : K :=
  ∑ θ, if HasStateConsensus U θ then p θ else 0

/-- Irreducible normative conflict remaining even after learning `θ` perfectly
(`residual_normative_conflict`, `src/conceptions.jl`). -/
def residualNormativeConflict (U : C → A → Θ → K) (p : Θ → K) : K :=
  1 - postInfoConsensusProb U p

omit [Nonempty A] in
theorem postInfoConsensusProb_nonneg (U : C → A → Θ → K) {p : Θ → K} (hp : NonnegPrior p) :
    0 ≤ postInfoConsensusProb U p := by
  unfold postInfoConsensusProb
  refine Finset.sum_nonneg fun θ _ => ?_
  split_ifs
  · exact hp θ
  · exact le_rfl

omit [Nonempty A] in
theorem postInfoConsensusProb_le_one (U : C → A → Θ → K) {p : Θ → K}
    (hp0 : NonnegPrior p) (hp1 : NormalisedPrior p) :
    postInfoConsensusProb U p ≤ 1 := by
  unfold postInfoConsensusProb
  calc ∑ θ, (if HasStateConsensus U θ then p θ else 0)
      ≤ ∑ θ, p θ := Finset.sum_le_sum fun θ _ => by
        split_ifs
        · exact le_rfl
        · exact hp0 θ
    _ = 1 := hp1

omit [Nonempty A] in
theorem residualNormativeConflict_nonneg (U : C → A → Θ → K) {p : Θ → K}
    (hp0 : NonnegPrior p) (hp1 : NormalisedPrior p) :
    0 ≤ residualNormativeConflict U p := by
  unfold residualNormativeConflict
  linarith [postInfoConsensusProb_le_one U hp0 hp1]

omit [Nonempty A] in
theorem residualNormativeConflict_le_one (U : C → A → Θ → K) {p : Θ → K}
    (hp0 : NonnegPrior p) :
    residualNormativeConflict U p ≤ 1 := by
  unfold residualNormativeConflict
  linarith [postInfoConsensusProb_nonneg U hp0]

omit [Nonempty A] in
/-- **Statewise dominance guarantees full post-information consensus.**
If a single action `a*` statewise dominates all rivals under every conception, then
`postInfoConsensusProb U p = 1` and `residualNormativeConflict U p = 0`. -/
theorem statewise_dominance_full_consensus (U : C → A → Θ → K) {p : Θ → K}
    (hp1 : NormalisedPrior p)
    (hdom : ∃ a : A, ∀ c θ, IsStateOptimal (U c) θ a) :
    postInfoConsensusProb U p = 1 ∧ residualNormativeConflict U p = 0 := by
  obtain ⟨a, ha⟩ := hdom
  have hcons : ∀ θ, HasStateConsensus U θ := fun θ => ⟨a, fun c => ha c θ⟩
  have hprob : postInfoConsensusProb U p = 1 := by
    unfold postInfoConsensusProb
    calc ∑ θ, (if HasStateConsensus U θ then p θ else 0)
        = ∑ θ, p θ := Finset.sum_congr rfl fun θ _ => if_pos (hcons θ)
      _ = 1 := hp1
  exact ⟨hprob, by unfold residualNormativeConflict; rw [hprob, sub_self]⟩

/-! ### Separating conception pairs and irreducible normative conflict bounds -/

/-- State `θ` has a separating pair of conceptions `(c₁, c₂)` whose statewise optimal
action sets are disjoint. -/
def HasSeparatingPair (U : C → A → Θ → K) (θ : Θ) : Prop :=
  ∃ c₁ c₂ : C, ∀ a : A, ¬ (IsStateOptimal (U c₁) θ a ∧ IsStateOptimal (U c₂) θ a)

omit [Nonempty A] [Fintype Θ] in
theorem not_hasStateConsensus_of_separatingPair {U : C → A → Θ → K} {θ : Θ}
    (hsep : HasSeparatingPair U θ) : ¬ HasStateConsensus U θ := by
  obtain ⟨c₁, c₂, hdisj⟩ := hsep
  rintro ⟨a, ha⟩
  exact hdisj a ⟨ha c₁, ha c₂⟩

omit [Nonempty A] [Fintype Θ] in
/-- Concrete witness criterion matching `"conception-robustness/1"` (`contested_post_info`
mode): if `a₁` is maximal in `c₁`, `a₂` is maximal in `c₂`, and every action falls strictly
short of the maximum in at least one of `c₁` or `c₂`, then `(c₁, c₂)` separates state `θ`. -/
theorem hasSeparatingPair_of_witness {U : C → A → Θ → K} {θ : Θ}
    {c₁ c₂ : C} {a₁ a₂ : A}
    (hdisj : ∀ a : A, U c₁ a θ < U c₁ a₁ θ ∨ U c₂ a θ < U c₂ a₂ θ) :
    HasSeparatingPair U θ := by
  refine ⟨c₁, c₂, fun a ⟨h1, h2⟩ => ?_⟩
  rcases hdisj a with hlt1 | hlt2
  · linarith [h1 a₁]
  · linarith [h2 a₂]

omit [Nonempty A] in
/-- **Separating conception pairs upper-bound post-information consensus probability.**
If every state `θ ∈ S` has two conceptions with disjoint statewise optimal sets, then even
perfect empirical information leaves at least `∑ θ ∈ S, p θ` probability mass in
irreducible normative conflict:
`postInfoConsensusProb U p ≤ 1 - ∑ θ ∈ S, p θ`. -/
theorem separating_pair_bounds_consensus [DecidableEq Θ] (U : C → A → Θ → K) {p : Θ → K}
    (hp0 : NonnegPrior p) (hp1 : NormalisedPrior p) (S : Finset Θ)
    (hsep : ∀ θ ∈ S, HasSeparatingPair U θ) :
    postInfoConsensusProb U p ≤ 1 - ∑ θ ∈ S, p θ ∧
    ∑ θ ∈ S, p θ ≤ residualNormativeConflict U p := by
  have hzeroS : ∑ θ ∈ S, (if HasStateConsensus U θ then p θ else 0) = 0 := by
    refine Finset.sum_eq_zero fun θ hθ => ?_
    exact if_neg (not_hasStateConsensus_of_separatingPair (hsep θ hθ))
  have hcompl :
      ∑ θ ∈ Sᶜ, (if HasStateConsensus U θ then p θ else 0) ≤ ∑ θ ∈ Sᶜ, p θ :=
    Finset.sum_le_sum fun θ _ => by
      split_ifs
      · exact le_rfl
      · exact hp0 θ
  have hsplit_cons :
      ∑ θ ∈ S, (if HasStateConsensus U θ then p θ else 0) +
        ∑ θ ∈ Sᶜ, (if HasStateConsensus U θ then p θ else 0) =
      postInfoConsensusProb U p :=
    Finset.sum_add_sum_compl S (fun θ => if HasStateConsensus U θ then p θ else 0)
  have hsplit_p : ∑ θ ∈ S, p θ + ∑ θ ∈ Sᶜ, p θ = 1 :=
    (Finset.sum_add_sum_compl S p).trans hp1
  have hbound : postInfoConsensusProb U p ≤ 1 - ∑ θ ∈ S, p θ := by
    linarith
  exact ⟨hbound, by unfold residualNormativeConflict; linarith⟩

end DecisionAnalysisProofs
