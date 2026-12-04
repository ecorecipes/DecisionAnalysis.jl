import DecisionAnalysisProofs.Finite.ValueOfInformation
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.NormNum

/-!
# DecisionAnalysisProofs.Finite.ConjunctiveVOI

Conjunctive (joint) multi-experiment value of information (`src/experiments.jl`:
`joint_experiment`; `src/voi.jl`: `conjunctive_voi_screen`, `select_studies_under_budget`).

For two experiments `e₁ : Θ → Z₁ → K` and `e₂ : Θ → Z₂ → K` over the same state space `Θ`,
their conditionally independent product experiment is the column-wise Kronecker product:

    jointExperiment e₁ e₂ θ (z₁, z₂) = e₁ θ z₁ * e₂ θ z₂.

## Main theorems

* **`jointExperiment_stochastic`**: if `e₁` and `e₂` are stochastic kernels, so is
  `jointExperiment e₁ e₂`.
* **`jointExperiment_garbles_to_left`**, **`jointExperiment_garbles_to_right`**:
  projecting onto the first or second coordinate is a Blackwell garbling from
  `jointExperiment e₁ e₂` to `e₁` and `e₂`, respectively.
* **`jointExperiment_evsi_ge_left`**, **`jointExperiment_evsi_ge_right`**:
  observing both signals is worth at least as much as observing either signal alone.
* **`jointExperiment_evsi_le_evpi`**: observing both signals is still bounded above by EVPI.
* **`conjunctive_superadditivity_exists`**: constructive 4-state parity (XOR) witness over `ℚ`
  where `evsi u p e₁ = 0`, `evsi u p e₂ = 0`, yet `evsi u p (jointExperiment e₁ e₂) = 1/2 > 0`
  (strict superadditivity and hidden conjunctive value).
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace DecisionAnalysisProofs

open Finset

variable {A Θ Z₁ Z₂ : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z₁] [Fintype Z₂]
  {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- Column-wise Kronecker product of two conditionally independent experiments
(`joint_experiment`, `src/experiments.jl`). -/
def jointExperiment (e₁ : Θ → Z₁ → K) (e₂ : Θ → Z₂ → K) : Θ → Z₁ × Z₂ → K :=
  fun θ z => e₁ θ z.1 * e₂ θ z.2

omit [Fintype A] [Nonempty A] [Fintype Θ] in
theorem jointExperiment_normalised {e₁ : Θ → Z₁ → K} {e₂ : Θ → Z₂ → K}
    (h₁ : NormalisedKernel e₁) (h₂ : NormalisedKernel e₂) :
    NormalisedKernel (jointExperiment e₁ e₂) := by
  intro θ
  unfold jointExperiment
  rw [Fintype.sum_prod_type]
  calc ∑ z₁ : Z₁, ∑ z₂ : Z₂, e₁ θ z₁ * e₂ θ z₂
      = ∑ z₁ : Z₁, e₁ θ z₁ * ∑ z₂ : Z₂, e₂ θ z₂ :=
        Finset.sum_congr rfl fun z₁ _ => (Finset.mul_sum _ _ _).symm
    _ = ∑ z₁ : Z₁, e₁ θ z₁ := by simp_rw [h₂ θ, mul_one]
    _ = 1 := h₁ θ

omit [Fintype A] [Nonempty A] [Fintype Θ] in
/-- The joint (Kronecker) product of two stochastic experiments is stochastic. -/
theorem jointExperiment_stochastic {e₁ : Θ → Z₁ → K} {e₂ : Θ → Z₂ → K}
    (h₁ : StochasticKernel e₁) (h₂ : StochasticKernel e₂) :
    StochasticKernel (jointExperiment e₁ e₂) :=
  ⟨fun θ z => mul_nonneg (h₁.1 θ z.1) (h₂.1 θ z.2),
   jointExperiment_normalised h₁.2 h₂.2⟩

omit [Fintype A] [Nonempty A] [Fintype Θ] in
/-- Marginalising out the second signal shows `e₁` is a Blackwell garbling of
`jointExperiment e₁ e₂`. -/
theorem jointExperiment_garbles_to_left [DecidableEq Z₁]
    {e₁ : Θ → Z₁ → K} {e₂ : Θ → Z₂ → K} (h₂ : NormalisedKernel e₂) :
    IsGarblingOf e₁ (jointExperiment e₁ e₂) := by
  refine ⟨deterministic Prod.fst, stochasticKernel_deterministic Prod.fst, ?_⟩
  funext θ z₁
  unfold garble jointExperiment deterministic
  rw [Fintype.sum_prod_type]
  calc e₁ θ z₁
      = e₁ θ z₁ * ∑ z₂ : Z₂, e₂ θ z₂ := by rw [h₂ θ, mul_one]
    _ = ∑ z₂ : Z₂, e₁ θ z₁ * e₂ θ z₂ := Finset.mul_sum _ _ _
    _ = ∑ x : Z₁, ∑ z₂ : Z₂, e₁ θ x * e₂ θ z₂ * if z₁ = x then 1 else 0 := by
        rw [Finset.sum_eq_single z₁]
        · exact Finset.sum_congr rfl fun z₂ _ => by simp
        · intro x _ hx
          exact Finset.sum_eq_zero fun z₂ _ => by simp [Ne.symm hx]
        · simp

omit [Fintype A] [Nonempty A] [Fintype Θ] in
/-- Marginalising out the first signal shows `e₂` is a Blackwell garbling of
`jointExperiment e₁ e₂`. -/
theorem jointExperiment_garbles_to_right [DecidableEq Z₂]
    {e₁ : Θ → Z₁ → K} {e₂ : Θ → Z₂ → K} (h₁ : NormalisedKernel e₁) :
    IsGarblingOf e₂ (jointExperiment e₁ e₂) := by
  refine ⟨deterministic Prod.snd, stochasticKernel_deterministic Prod.snd, ?_⟩
  funext θ z₂
  unfold garble jointExperiment deterministic
  rw [Fintype.sum_prod_type]
  calc e₂ θ z₂
      = (∑ z₁ : Z₁, e₁ θ z₁) * e₂ θ z₂ := by rw [h₁ θ, one_mul]
    _ = ∑ z₁ : Z₁, e₁ θ z₁ * e₂ θ z₂ := Finset.sum_mul _ _ _
    _ = ∑ z₁ : Z₁, ∑ y : Z₂, e₁ θ z₁ * e₂ θ y * if z₂ = y then 1 else 0 := by
        refine Finset.sum_congr rfl fun z₁ _ => ?_
        rw [Finset.sum_eq_single z₂]
        · simp
        · intro y _ hy; simp [Ne.symm hy]
        · simp

/-- Joint EVSI weakly dominates the left experiment's EVSI. -/
theorem jointExperiment_evsi_ge_left (u : A → Θ → K) (p : Θ → K)
    {e₁ : Θ → Z₁ → K} {e₂ : Θ → Z₂ → K} (h₂ : NormalisedKernel e₂) :
    evsi u p e₁ ≤ evsi u p (jointExperiment e₁ e₂) := by
  classical
  exact (jointExperiment_garbles_to_left (e₁ := e₁) h₂).evsi_le u p

/-- Joint EVSI weakly dominates the right experiment's EVSI. -/
theorem jointExperiment_evsi_ge_right (u : A → Θ → K) (p : Θ → K)
    {e₁ : Θ → Z₁ → K} {e₂ : Θ → Z₂ → K} (h₁ : NormalisedKernel e₁) :
    evsi u p e₂ ≤ evsi u p (jointExperiment e₁ e₂) := by
  classical
  exact (jointExperiment_garbles_to_right (e₂ := e₂) h₁).evsi_le u p

/-- Joint EVSI is bounded above by EVPI. -/
theorem jointExperiment_evsi_le_evpi [DecidableEq Θ] (u : A → Θ → K) {p : Θ → K}
    (hp : NonnegPrior p) {e₁ : Θ → Z₁ → K} {e₂ : Θ → Z₂ → K}
    (h₁ : StochasticKernel e₁) (h₂ : StochasticKernel e₂) :
    evsi u p (jointExperiment e₁ e₂) ≤ evpi u p :=
  evsi_le_evpi u hp (jointExperiment_stochastic h₁ h₂)

/-! ### Constructive XOR superadditivity witness -/

/-- Parity-guessing payoff over 4 bit-pair states `(0,0), (0,1), (1,0), (1,1)`:
action `0` rewards even parity, action `1` rewards odd parity. -/
def xorPayoff : Fin 2 → Fin 4 → ℚ
  | 0, 0 => 1 | 0, 1 => 0 | 0, 2 => 0 | 0, 3 => 1
  | 1, 0 => 0 | 1, 1 => 1 | 1, 2 => 1 | 1, 3 => 0

/-- Uniform prior over the 4 states. -/
def xorPrior : Fin 4 → ℚ := fun _ => 1 / 4

/-- First bit experiment: reveals whether state is in `{0, 1}` vs `{2, 3}`. -/
def xorExpLeft : Fin 4 → Fin 2 → ℚ
  | 0, 0 => 1 | 0, 1 => 0
  | 1, 0 => 1 | 1, 1 => 0
  | 2, 0 => 0 | 2, 1 => 1
  | 3, 0 => 0 | 3, 1 => 1

/-- Second bit experiment: reveals whether state is in `{0, 2}` vs `{1, 3}`. -/
def xorExpRight : Fin 4 → Fin 2 → ℚ
  | 0, 0 => 1 | 0, 1 => 0
  | 1, 0 => 0 | 1, 1 => 1
  | 2, 0 => 1 | 2, 1 => 0
  | 3, 0 => 0 | 3, 1 => 1

theorem xorPrior_nonneg : NonnegPrior xorPrior := fun _ => by norm_num [xorPrior]

theorem xorPrior_normalised : NormalisedPrior xorPrior := by
  unfold NormalisedPrior xorPrior
  norm_num [Fin.sum_univ_four]

theorem xorExpLeft_stochastic : StochasticKernel xorExpLeft := by
  refine ⟨fun θ z => ?_, fun θ => ?_⟩
  · fin_cases θ <;> fin_cases z <;> norm_num [xorExpLeft]
  · fin_cases θ <;> norm_num [xorExpLeft, Fin.sum_univ_two]

theorem xorExpRight_stochastic : StochasticKernel xorExpRight := by
  refine ⟨fun θ z => ?_, fun θ => ?_⟩
  · fin_cases θ <;> fin_cases z <;> norm_num [xorExpRight]
  · fin_cases θ <;> norm_num [xorExpRight, Fin.sum_univ_two]

theorem xor_evsi_left : evsi xorPayoff xorPrior xorExpLeft = 0 := by
  norm_num [evsi, valueWithInformation, actNowValue, signalValue, expectedUtility,
    maxOver_fin_two, Fin.sum_univ_two, Fin.sum_univ_four, xorPayoff, xorPrior, xorExpLeft]

theorem xor_evsi_right : evsi xorPayoff xorPrior xorExpRight = 0 := by
  norm_num [evsi, valueWithInformation, actNowValue, signalValue, expectedUtility,
    maxOver_fin_two, Fin.sum_univ_two, Fin.sum_univ_four, xorPayoff, xorPrior, xorExpRight]

theorem xor_evsi_joint :
    evsi xorPayoff xorPrior (jointExperiment xorExpLeft xorExpRight) = 1 / 2 := by
  unfold evsi valueWithInformation actNowValue
  rw [Fintype.sum_prod_type]
  norm_num [signalValue, expectedUtility, jointExperiment, maxOver_fin_two,
    Fin.sum_univ_two, Fin.sum_univ_four, xorPayoff, xorPrior, xorExpLeft, xorExpRight]

/-- **Constructive conjunctive superadditivity witness.** There exists a finite decision
problem and two stochastic experiments whose individual EVSIs are both `0`, yet whose joint
experiment has strictly positive EVSI (`1/2 > 0`). -/
theorem conjunctive_superadditivity_exists :
    ∃ (u : Fin 2 → Fin 4 → ℚ) (p : Fin 4 → ℚ) (e₁ e₂ : Fin 4 → Fin 2 → ℚ),
      NonnegPrior p ∧ NormalisedPrior p ∧
      StochasticKernel e₁ ∧ StochasticKernel e₂ ∧
      evsi u p e₁ = 0 ∧ evsi u p e₂ = 0 ∧
      0 < evsi u p (jointExperiment e₁ e₂) :=
  ⟨xorPayoff, xorPrior, xorExpLeft, xorExpRight,
   xorPrior_nonneg, xorPrior_normalised,
   xorExpLeft_stochastic, xorExpRight_stochastic,
   xor_evsi_left, xor_evsi_right, by rw [xor_evsi_joint]; norm_num⟩

end DecisionAnalysisProofs
