import DecisionAnalysisProofs.Finite.Fidelity
import Mathlib.Data.Finset.Powerset

/-!
# DecisionAnalysisProofs.Finite.TotalVariationEvents

Event-maximum characterisation and metric triangle inequality for `totalVariation`
(`total_variation`, `src/fidelity.jl`).

## What each result backs

* **`totalVariation_triangle`**: the triangle inequality for `total_variation(p, r) ≤
  total_variation(p, q) + total_variation(q, r)`.
* **`totalVariation_eq_sum_pos_diff`**: for equal-mass vectors `∑ p = ∑ q`, half the ℓ¹
  distance equals the sum of positive excesses `∑_{θ : q θ < p θ} (p θ - q θ)`.
* **`abs_eventMass_sub_le_totalVariation`**: for every event `A : Finset Θ`,
  `|p(A) − q(A)| ≤ totalVariation p q`.
* **`exists_event_eq_totalVariation`** and **`totalVariation_eq_maxOver_event`**: backs
  the docstring identity `TV(p, q) = max_A |p(A) − q(A)|` in `src/fidelity.jl`, attained
  at the event `A⁺ = {θ | q θ < p θ}`.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace DecisionAnalysisProofs

open Finset

variable {Θ : Type} [Fintype Θ] [DecidableEq Θ]
  {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- Total mass of an event `A : Finset Θ` under weight vector `p`. -/
def eventMass (p : Θ → K) (A : Finset Θ) : K := ∑ θ ∈ A, p θ

/-- Triangle inequality for `totalVariation`. -/
theorem totalVariation_triangle (p q r : Θ → K) :
    totalVariation p r ≤ totalVariation p q + totalVariation q r := by
  unfold totalVariation
  have h : ∑ θ, |p θ - r θ| ≤ ∑ θ, (|p θ - q θ| + |q θ - r θ|) :=
    Finset.sum_le_sum fun θ _ => by
      have htri := abs_add_le (p θ - q θ) (q θ - r θ)
      have heq : (p θ - q θ) + (q θ - r θ) = p θ - r θ := by ring
      rw [heq] at htri
      exact htri
  rw [Finset.sum_add_distrib] at h
  linarith

/-- For equal-mass vectors, `totalVariation p q` equals the sum of `p θ - q θ` over the
positive-excess event `A⁺ = {θ | q θ < p θ}`. -/
theorem totalVariation_eq_pos_eventMass_sub {p q : Θ → K} (hpq : ∑ θ, p θ = ∑ θ, q θ) :
    totalVariation p q =
      eventMass p (Finset.univ.filter fun θ => q θ < p θ) -
        eventMass q (Finset.univ.filter fun θ => q θ < p θ) := by
  let A : Finset Θ := Finset.univ.filter fun θ => q θ < p θ
  have habs : ∀ θ, |p θ - q θ| =
      (if q θ < p θ then p θ - q θ else 0) + (if q θ < p θ then 0 else q θ - p θ) := by
    intro θ
    split_ifs with h
    · rw [abs_of_pos (sub_pos.mpr h)]; ring
    · rw [abs_of_nonpos (sub_nonpos.mpr (not_lt.mp h))]; ring
  have hdiff : ∀ θ, p θ - q θ =
      (if q θ < p θ then p θ - q θ else 0) - (if q θ < p θ then 0 else q θ - p θ) := by
    intro θ
    split_ifs <;> ring
  have hzero : ∑ θ, (p θ - q θ) = 0 := by
    rw [Finset.sum_sub_distrib, hpq, sub_self]
  rw [Finset.sum_congr rfl fun θ _ => hdiff θ, Finset.sum_sub_distrib] at hzero
  have htv : totalVariation p q = ∑ θ, if q θ < p θ then p θ - q θ else 0 := by
    unfold totalVariation
    rw [Finset.sum_congr rfl fun θ _ => habs θ, Finset.sum_add_distrib]
    linarith
  rw [htv, ← Finset.sum_filter]
  unfold eventMass
  rw [← Finset.sum_sub_distrib]

/-- For equal-mass vectors, every event `A` satisfies `|p(A) − q(A)| ≤ totalVariation p q`. -/
theorem abs_eventMass_sub_le_totalVariation {p q : Θ → K} (hpq : ∑ θ, p θ = ∑ θ, q θ)
    (A : Finset Θ) : |eventMass p A - eventMass q A| ≤ totalVariation p q := by
  have hsub : ∀ S : Finset Θ, eventMass p S - eventMass q S ≤ totalVariation p q := by
    intro S
    rw [totalVariation_eq_pos_eventMass_sub hpq]
    unfold eventMass
    rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
    have hle1 : ∑ θ ∈ S, (p θ - q θ) ≤ ∑ θ ∈ S, if q θ < p θ then p θ - q θ else 0 :=
      Finset.sum_le_sum fun θ _ => by
        split_ifs with h
        · exact le_refl _
        · linarith [not_lt.mp h]
    have hle2 : ∑ θ ∈ S, (if q θ < p θ then p θ - q θ else 0) ≤
        ∑ θ ∈ Finset.univ, if q θ < p θ then p θ - q θ else 0 :=
      Finset.sum_le_univ_sum_of_nonneg fun θ => by
        split_ifs with h
        · exact le_of_lt (sub_pos.mpr h)
        · exact le_refl 0
    rw [Finset.sum_filter]
    exact hle1.trans hle2
  have h1 := hsub A
  have h2 : eventMass q A - eventMass p A ≤ totalVariation q p := by
    have hsub' : ∀ S : Finset Θ, eventMass q S - eventMass p S ≤ totalVariation q p := by
      intro S
      rw [totalVariation_eq_pos_eventMass_sub hpq.symm]
      unfold eventMass
      rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
      have hle1 : ∑ θ ∈ S, (q θ - p θ) ≤ ∑ θ ∈ S, if p θ < q θ then q θ - p θ else 0 :=
        Finset.sum_le_sum fun θ _ => by
          split_ifs with h
          · exact le_refl _
          · linarith [not_lt.mp h]
      have hle2 : ∑ θ ∈ S, (if p θ < q θ then q θ - p θ else 0) ≤
          ∑ θ ∈ Finset.univ, if p θ < q θ then q θ - p θ else 0 :=
        Finset.sum_le_univ_sum_of_nonneg fun θ => by
          split_ifs with h
          · exact le_of_lt (sub_pos.mpr h)
          · exact le_refl 0
      rw [Finset.sum_filter]
      exact hle1.trans hle2
    exact hsub' A
  rw [totalVariation_comm q p] at h2
  exact abs_le.mpr ⟨by linarith, h1⟩

/-- The positive-excess event `A⁺ = {θ | q θ < p θ}` attains `|p(A⁺) − q(A⁺)| = totalVariation p q`. -/
theorem exists_event_eq_totalVariation {p q : Θ → K} (hpq : ∑ θ, p θ = ∑ θ, q θ) :
    ∃ A : Finset Θ, |eventMass p A - eventMass q A| = totalVariation p q := by
  refine ⟨Finset.univ.filter fun θ => q θ < p θ, ?_⟩
  rw [← totalVariation_eq_pos_eventMass_sub hpq, abs_of_nonneg (totalVariation_nonneg p q)]

/-- **Event-maximum characterisation of total variation** (backs the docstring of
`total_variation` in `src/fidelity.jl`): for equal-mass vectors,
`totalVariation p q = max_A |p(A) − q(A)|`. -/
theorem totalVariation_eq_maxOver_event {p q : Θ → K} (hpq : ∑ θ, p θ = ∑ θ, q θ) :
    totalVariation p q = maxOver fun A : Finset Θ => |eventMass p A - eventMass q A| := by
  obtain ⟨A, hA⟩ := exists_event_eq_totalVariation hpq
  exact (maxOver_eq_of A hA (abs_eventMass_sub_le_totalVariation hpq)).symm

end DecisionAnalysisProofs
