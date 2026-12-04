import DecisionAnalysisProofs.Finite.Guardrails
import DecisionAnalysisProofs.Finite.Posterior
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.NormNum

/-!
# DecisionAnalysisProofs.Finite.GuardrailedVOI

Value of information under chance-constrained Safe Minimum Standard (SMS) guardrails
(`src/guardrails.jl`: `guardrailed_value`, `guardrailed_evpi`, `guardrailed_evppi`,
`guardrailed_evsi`, `guardrailed_enbs`).

## Main theorems

* **`guardrailed_evpi_nonneg`**, **`guardrailed_evsi_nonneg`**,
  **`guardrailed_evsi_le_evpi`**: under sure (probability-1) guardrails on a state-wise
  feasible problem, posterior-chance-constrained VOI obeys the full ordering
  `0 ≤ guardrailed_evsi ≤ guardrailed_evpi`.
* **`guardrailed_evpi_nonneg_of_statewise_feasible`**,
  **`guardrailed_evsi_le_evpi_of_statewise_feasible`**: the same inequalities at arbitrary
  confidence levels `c : Fin m → K` whenever the baseline or posterior policies remain
  feasible under every point posterior in their support.
* **`exAnte_guardrailed_evpi_nonneg`**, **`exAnte_guardrailed_evsi_le_evpi`**: when
  contingent policies satisfy the chance guardrails ex ante (in expectation over signals or
  states), `0 ≤ EVSI ≤ EVPI` holds unconditionally for every confidence vector `c`.
* **`expost_guardrailed_evpi_neg_witness`**: constructive 2-action, 2-state witness over `ℚ`
  at `c = 1/2` showing that for interior posterior-wise chance constraints (`0 < c < 1`),
  losing cross-state risk pooling can make `guardrailed_evpi = -5/2 < 0` even when every
  state is individually feasible (so the state-wise / `c = 1` condition is sharp).
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace DecisionAnalysisProofs

open Finset

variable {A Θ Z : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
  {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- Point-mass prior `δ_{θ₀}` assigning probability `1` to state `θ₀`. -/
def diracPrior [DecidableEq Θ] (θ₀ : Θ) : Θ → K :=
  fun θ => if θ = θ₀ then 1 else 0

/-- Guardrail satisfaction matrix `s k a = P_q(r k a θ ≥ τ k)` under belief `q`. -/
def guardrailSatMatrix {m : ℕ} (r : Fin m → A → Θ → K) (τ : Fin m → K) (q : Θ → K) :
    Fin m → A → K :=
  fun k a => guardrailSatProb (r k) q (τ k) a

omit [Fintype A] [Nonempty A] in
theorem diracPrior_nonneg [DecidableEq Θ] (θ₀ : Θ) :
    NonnegPrior (diracPrior θ₀ : Θ → K) := by
  intro θ
  unfold diracPrior
  split_ifs <;> norm_num

omit [Fintype A] [Nonempty A] in
theorem diracPrior_normalised [DecidableEq Θ] (θ₀ : Θ) :
    NormalisedPrior (diracPrior θ₀ : Θ → K) := by
  unfold NormalisedPrior diracPrior
  simp

omit [Fintype A] [Nonempty A] in
theorem expectedUtility_diracPrior [DecidableEq Θ] (u : A → Θ → K) (θ₀ : Θ) (a : A) :
    expectedUtility u (diracPrior θ₀) a = u a θ₀ := by
  unfold expectedUtility diracPrior
  simp

theorem mixedExpectedUtility_diracPrior [DecidableEq Θ] (u : A → Θ → K) (θ₀ : Θ) (μ : A → K) :
    mixedExpectedUtility u (diracPrior θ₀) μ = ∑ a, μ a * u a θ₀ := by
  unfold mixedExpectedUtility
  exact Finset.sum_congr rfl fun a _ => by rw [expectedUtility_diracPrior]

theorem sum_mul_mixedExpectedUtility_diracPrior [DecidableEq Θ]
    (u : A → Θ → K) (p : Θ → K) (μ : A → K) :
    ∑ θ, p θ * mixedExpectedUtility u (diracPrior θ) μ = mixedExpectedUtility u p μ := by
  simp_rw [mixedExpectedUtility_diracPrior, Finset.mul_sum]
  rw [Finset.sum_comm]
  unfold mixedExpectedUtility expectedUtility
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun θ _ => by ring

omit [Fintype A] [Nonempty A] in
theorem guardrailSatProb_diracPrior [DecidableEq Θ]
    (r : A → Θ → K) (τ : K) (θ₀ : Θ) (a : A) :
    guardrailSatProb r (diracPrior θ₀) τ a = if τ ≤ r a θ₀ then 1 else 0 := by
  unfold guardrailSatProb diracPrior
  rw [Finset.sum_eq_single θ₀]
  · simp
  · intro θ _ hθ
    split_ifs <;> simp
  · simp

/-- Under a probability-1 guardrail on belief `q`, every action in the support of a feasible
mixed policy satisfies every guardrail in every state of positive `q`-probability. -/
theorem guardrailFeasible_ones_support [DecidableEq Θ] {m : ℕ}
    {r : Fin m → A → Θ → K} {τ : Fin m → K} {q : Θ → K}
    (hq0 : NonnegPrior q) (hq1 : NormalisedPrior q)
    {μ : A → K} (hμ : GuardrailFeasible (guardrailSatMatrix r τ q) (fun _ => 1) μ) :
    ∀ (a : A), 0 < μ a → ∀ (θ : Θ), 0 < q θ → ∀ (k : Fin m), τ k ≤ r k a θ := by
  intro a ha θ hθ k
  have hle : ∀ b, guardrailSatProb (r k) q (τ k) b ≤ 1 :=
    fun b => guardrailSatProb_le_one (r k) hq0 hq1 (τ k) b
  have hsum0 : ∑ b, μ b * (1 - guardrailSatProb (r k) q (τ k) b) = 0 := by
    have hnonneg : 0 ≤ ∑ b, μ b * (1 - guardrailSatProb (r k) q (τ k) b) :=
      Finset.sum_nonneg fun b _ => mul_nonneg (hμ.1 b) (sub_nonneg.mpr (hle b))
    have hrewrite : ∑ b, μ b * (1 - guardrailSatProb (r k) q (τ k) b) =
        ∑ b, μ b - ∑ b, μ b * guardrailSatProb (r k) q (τ k) b := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun b _ => by ring
    have hbind := hμ.2.2 k
    unfold guardrailSatMatrix at hbind
    linarith [hμ.2.1]
  have hterm := (Finset.sum_eq_zero_iff_of_nonneg fun b _ =>
      mul_nonneg (hμ.1 b) (sub_nonneg.mpr (hle b))).mp hsum0 a (Finset.mem_univ a)
  have hsat1 : guardrailSatProb (r k) q (τ k) a = 1 := by
    have hsub0 : 1 - guardrailSatProb (r k) q (τ k) a = 0 :=
      (mul_eq_zero.mp hterm).resolve_left (ne_of_gt ha)
    linarith
  have hmiss0 : ∑ θ', (if τ k ≤ r k a θ' then (0 : K) else q θ') = 0 := by
    have hsplit : ∑ θ', (if τ k ≤ r k a θ' then q θ' else 0) +
        ∑ θ', (if τ k ≤ r k a θ' then (0 : K) else q θ') = ∑ θ', q θ' := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun θ' _ => ?_
      split_ifs <;> ring
    unfold guardrailSatProb at hsat1
    unfold NormalisedPrior at hq1
    linarith
  have hmissθ := (Finset.sum_eq_zero_iff_of_nonneg fun θ' _ => by
      split_ifs
      · exact le_rfl
      · exact hq0 θ').mp hmiss0 θ (Finset.mem_univ θ)
  by_contra hnot
  simp [hnot] at hmissθ
  linarith

/-- A mixed policy feasible for probability-1 guardrails under `q` is also feasible under
every point posterior `δ_θ` with `q θ > 0`. -/
theorem guardrailFeasible_ones_to_dirac [DecidableEq Θ] {m : ℕ}
    {r : Fin m → A → Θ → K} {τ : Fin m → K} {q : Θ → K}
    (hq0 : NonnegPrior q) (hq1 : NormalisedPrior q)
    {μ : A → K} (hμ : GuardrailFeasible (guardrailSatMatrix r τ q) (fun _ => 1) μ)
    {θ : Θ} (hθ : 0 < q θ) :
    GuardrailFeasible (guardrailSatMatrix r τ (diracPrior θ)) (fun _ => 1) μ := by
  refine ⟨hμ.1, hμ.2.1, fun k => ?_⟩
  unfold guardrailSatMatrix
  have hsat : ∑ a, μ a * guardrailSatProb (r k) (diracPrior θ) (τ k) a = ∑ a, μ a := by
    refine Finset.sum_congr rfl fun a _ => ?_
    by_cases hμa : μ a = 0
    · simp [hμa]
    · have hpos : 0 < μ a := lt_of_le_of_ne (hμ.1 a) (Ne.symm hμa)
      have hok := guardrailFeasible_ones_support hq0 hq1 hμ a hpos θ hθ k
      rw [guardrailSatProb_diracPrior, if_pos hok, mul_one]
  rw [hsat, hμ.2.1]

/-- A mixed policy feasible for probability-1 guardrails under prior `p` remains feasible under
every positive-probability Bayesian posterior `posterior p e z`. -/
theorem guardrailFeasible_ones_to_posterior [DecidableEq Θ] {m : ℕ}
    {r : Fin m → A → Θ → K} {τ : Fin m → K} {p : Θ → K}
    (hp0 : NonnegPrior p) (hp1 : NormalisedPrior p)
    {e : Θ → Z → K} {z : Z} (hz : 0 < signalProbability p e z)
    {μ : A → K} (hμ : GuardrailFeasible (guardrailSatMatrix r τ p) (fun _ => 1) μ) :
    GuardrailFeasible (guardrailSatMatrix r τ (posterior p e z)) (fun _ => 1) μ := by
  refine ⟨hμ.1, hμ.2.1, fun k => ?_⟩
  unfold guardrailSatMatrix
  have hpost1 : ∑ θ, posterior p e z θ = 1 :=
    posterior_normalised p e (ne_of_gt hz)
  have hsat : ∑ a, μ a * guardrailSatProb (r k) (posterior p e z) (τ k) a = ∑ a, μ a := by
    refine Finset.sum_congr rfl fun a _ => ?_
    by_cases hμa : μ a = 0
    · simp [hμa]
    · have hpos : 0 < μ a := lt_of_le_of_ne (hμ.1 a) (Ne.symm hμa)
      have hprob1 : guardrailSatProb (r k) (posterior p e z) (τ k) a = 1 := by
        unfold guardrailSatProb
        calc ∑ θ, (if τ k ≤ r k a θ then posterior p e z θ else 0)
            = ∑ θ, posterior p e z θ := by
              refine Finset.sum_congr rfl fun θ _ => ?_
              by_cases hpθ : p θ = 0
              · unfold posterior; simp [hpθ]
              · have hppos : 0 < p θ := lt_of_le_of_ne (hp0 θ) (Ne.symm hpθ)
                rw [if_pos (guardrailFeasible_ones_support hp0 hp1 hμ a hpos θ hppos k)]
          _ = 1 := hpost1
      rw [hprob1, mul_one]
  rw [hsat, hμ.2.1]

/-! ### Posterior-chance-constrained guardrailed EVPI and EVSI theorems -/

/-- General `guardrailed_evpi ≥ 0` at arbitrary confidence `c` whenever the prior policy `μ₀`
is state-wise feasible on the support of `p`. -/
theorem guardrailed_evpi_nonneg_of_statewise_feasible [DecidableEq Θ] {m : ℕ}
    (u : A → Θ → K) {p : Θ → K} (hp0 : NonnegPrior p)
    {r : Fin m → A → Θ → K} {τ : Fin m → K} {c : Fin m → K}
    {μ₀ : A → K} {μ_pi : Θ → A → K}
    (hsw : ∀ θ, 0 < p θ → GuardrailFeasible (guardrailSatMatrix r τ (diracPrior θ)) c μ₀)
    (hpi : ∀ θ, 0 < p θ →
      IsGuardrailOptimal u (diracPrior θ) (guardrailSatMatrix r τ (diracPrior θ)) c (μ_pi θ)) :
    0 ≤ (∑ θ, p θ * mixedExpectedUtility u (diracPrior θ) (μ_pi θ)) -
      mixedExpectedUtility u p μ₀ := by
  rw [sub_nonneg, ← sum_mul_mixedExpectedUtility_diracPrior u p μ₀]
  refine Finset.sum_le_sum fun θ _ => ?_
  by_cases hpθ : p θ = 0
  · simp [hpθ]
  · have hpos : 0 < p θ := lt_of_le_of_ne (hp0 θ) (Ne.symm hpθ)
    exact mul_le_mul_of_nonneg_left ((hpi θ hpos).2 μ₀ (hsw θ hpos)) (hp0 θ)

/-- **`guardrailed_evpi_nonneg`** on state-wise feasible problems with sure (`c = 1`)
guardrails: perfect information cannot reduce expected guardrailed observable utility. -/
theorem guardrailed_evpi_nonneg [DecidableEq Θ] {m : ℕ}
    (u : A → Θ → K) {p : Θ → K} (hp0 : NonnegPrior p) (hp1 : NormalisedPrior p)
    {r : Fin m → A → Θ → K} {τ : Fin m → K}
    {μ₀ : A → K} {μ_pi : Θ → A → K}
    (hμ₀ : GuardrailFeasible (guardrailSatMatrix r τ p) (fun _ => 1) μ₀)
    (hpi : ∀ θ, 0 < p θ →
      IsGuardrailOptimal u (diracPrior θ) (guardrailSatMatrix r τ (diracPrior θ))
        (fun _ => 1) (μ_pi θ)) :
    0 ≤ (∑ θ, p θ * mixedExpectedUtility u (diracPrior θ) (μ_pi θ)) -
      mixedExpectedUtility u p μ₀ :=
  guardrailed_evpi_nonneg_of_statewise_feasible u hp0
    (fun _ hθ => guardrailFeasible_ones_to_dirac hp0 hp1 hμ₀ hθ) hpi

/-- **`guardrailed_evsi_nonneg`** for sure (`c = 1`) guardrails: sample information cannot
reduce expected guardrailed observable utility. -/
theorem guardrailed_evsi_nonneg [DecidableEq Θ] {m : ℕ}
    (u : A → Θ → K) {p : Θ → K} (hp0 : NonnegPrior p) (hp1 : NormalisedPrior p)
    {e : Θ → Z → K} (he : StochasticKernel e)
    {r : Fin m → A → Θ → K} {τ : Fin m → K}
    {μ₀ : A → K} {μ_z : Z → A → K}
    (hμ₀ : GuardrailFeasible (guardrailSatMatrix r τ p) (fun _ => 1) μ₀)
    (hz_opt : ∀ z, 0 < signalProbability p e z →
      IsGuardrailOptimal u (posterior p e z) (guardrailSatMatrix r τ (posterior p e z))
        (fun _ => 1) (μ_z z)) :
    0 ≤ (∑ z, signalProbability p e z * mixedExpectedUtility u (posterior p e z) (μ_z z)) -
      mixedExpectedUtility u p μ₀ := by
  have hprior_decomp :
      mixedExpectedUtility u p μ₀ =
        ∑ z, signalProbability p e z * mixedExpectedUtility u (posterior p e z) μ₀ := by
    calc mixedExpectedUtility u p μ₀
        = ∑ a, ∑ θ, μ₀ a * (p θ * u a θ) := by
          unfold mixedExpectedUtility expectedUtility
          exact Finset.sum_congr rfl fun a _ => Finset.mul_sum _ _ _
      _ = ∑ a, ∑ θ, ∑ z, signalProbability p e z * (μ₀ a * (posterior p e z θ * u a θ)) := by
          refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun θ _ => ?_
          have havg := sum_signalProbability_mul_posterior hp0 he θ
          calc μ₀ a * (p θ * u a θ)
              = (∑ z, signalProbability p e z * posterior p e z θ) * (μ₀ a * u a θ) := by
                rw [havg]; ring
            _ = ∑ z, signalProbability p e z * posterior p e z θ * (μ₀ a * u a θ) :=
                Finset.sum_mul _ _ _
            _ = ∑ z, signalProbability p e z * (μ₀ a * (posterior p e z θ * u a θ)) :=
                Finset.sum_congr rfl fun z _ => by ring
      _ = ∑ a, ∑ z, ∑ θ, signalProbability p e z * (μ₀ a * (posterior p e z θ * u a θ)) :=
          Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ z, ∑ a, ∑ θ, signalProbability p e z * (μ₀ a * (posterior p e z θ * u a θ)) :=
          Finset.sum_comm
      _ = ∑ z, signalProbability p e z * mixedExpectedUtility u (posterior p e z) μ₀ := by
          unfold mixedExpectedUtility expectedUtility
          refine Finset.sum_congr rfl fun z _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.mul_sum, Finset.mul_sum]
  rw [sub_nonneg, hprior_decomp]
  refine Finset.sum_le_sum fun z _ => ?_
  by_cases hz : signalProbability p e z = 0
  · simp [hz]
  · have hzpos : 0 < signalProbability p e z :=
      lt_of_le_of_ne (signalProbability_nonneg hp0 he.1 z) (Ne.symm hz)
    have hfeas := guardrailFeasible_ones_to_posterior hp0 hp1 hzpos hμ₀
    exact mul_le_mul_of_nonneg_left ((hz_opt z hzpos).2 μ₀ hfeas) (le_of_lt hzpos)

/-- General `guardrailed_evsi ≤ guardrailed_evpi` at arbitrary confidence `c` whenever each
posterior policy `μ_z z` is feasible at every point posterior in its support. -/
theorem guardrailed_evsi_le_evpi_of_statewise_feasible [DecidableEq Θ] {m : ℕ}
    (u : A → Θ → K) {p : Θ → K} (hp0 : NonnegPrior p)
    {e : Θ → Z → K} (he : StochasticKernel e)
    {r : Fin m → A → Θ → K} {τ : Fin m → K} {c : Fin m → K}
    (v₀ : K) {μ_z : Z → A → K} {μ_pi : Θ → A → K}
    (hsw : ∀ z θ, 0 < signalProbability p e z → 0 < posterior p e z θ →
      GuardrailFeasible (guardrailSatMatrix r τ (diracPrior θ)) c (μ_z z))
    (hpi : ∀ θ, 0 < p θ →
      IsGuardrailOptimal u (diracPrior θ) (guardrailSatMatrix r τ (diracPrior θ)) c (μ_pi θ)) :
    (∑ z, signalProbability p e z * mixedExpectedUtility u (posterior p e z) (μ_z z)) - v₀ ≤
      (∑ θ, p θ * mixedExpectedUtility u (diracPrior θ) (μ_pi θ)) - v₀ := by
  have hmain :
      ∑ z, signalProbability p e z * mixedExpectedUtility u (posterior p e z) (μ_z z) ≤
        ∑ θ, p θ * mixedExpectedUtility u (diracPrior θ) (μ_pi θ) := by
    have hstep : ∀ z,
        signalProbability p e z * mixedExpectedUtility u (posterior p e z) (μ_z z) ≤
          ∑ θ, signalProbability p e z * posterior p e z θ *
            mixedExpectedUtility u (diracPrior θ) (μ_pi θ) := by
      intro z
      by_cases hz : signalProbability p e z = 0
      · simp [hz]
      · have hzpos : 0 < signalProbability p e z :=
          lt_of_le_of_ne (signalProbability_nonneg hp0 he.1 z) (Ne.symm hz)
        rw [← sum_mul_mixedExpectedUtility_diracPrior u (posterior p e z) (μ_z z),
          Finset.mul_sum]
        refine Finset.sum_le_sum fun θ _ => ?_
        rw [← mul_assoc]
        by_cases hpost : posterior p e z θ = 0
        · simp [hpost]
        · have hpost_pos : 0 < posterior p e z θ :=
            lt_of_le_of_ne (posterior_nonneg hp0 he.1 z θ) (Ne.symm hpost)
          have hpθ_pos : 0 < p θ := by
            by_contra hle
            have hpθ0 : p θ = 0 := le_antisymm (not_lt.mp hle) (hp0 θ)
            unfold posterior at hpost_pos
            simp [hpθ0] at hpost_pos
          have hle := (hpi θ hpθ_pos).2 (μ_z z) (hsw z θ hzpos hpost_pos)
          exact mul_le_mul_of_nonneg_left hle (mul_nonneg (le_of_lt hzpos) (le_of_lt hpost_pos))
    calc ∑ z, signalProbability p e z * mixedExpectedUtility u (posterior p e z) (μ_z z)
        ≤ ∑ z, ∑ θ, signalProbability p e z * posterior p e z θ *
            mixedExpectedUtility u (diracPrior θ) (μ_pi θ) :=
          Finset.sum_le_sum fun z _ => hstep z
      _ = ∑ θ, ∑ z, signalProbability p e z * posterior p e z θ *
            mixedExpectedUtility u (diracPrior θ) (μ_pi θ) := Finset.sum_comm
      _ = ∑ θ, (∑ z, signalProbability p e z * posterior p e z θ) *
            mixedExpectedUtility u (diracPrior θ) (μ_pi θ) :=
          Finset.sum_congr rfl fun θ _ => (Finset.sum_mul _ _ _).symm
      _ = ∑ θ, p θ * mixedExpectedUtility u (diracPrior θ) (μ_pi θ) :=
          Finset.sum_congr rfl fun θ _ => by rw [sum_signalProbability_mul_posterior hp0 he θ]
  linarith

/-- **`guardrailed_evsi_le_evpi`** on state-wise feasible problems with sure (`c = 1`)
guardrails: sample information under guardrails is worth at most perfect information under
guardrails. -/
theorem guardrailed_evsi_le_evpi [DecidableEq Θ] {m : ℕ}
    (u : A → Θ → K) {p : Θ → K} (hp0 : NonnegPrior p)
    {e : Θ → Z → K} (he : StochasticKernel e)
    {r : Fin m → A → Θ → K} {τ : Fin m → K}
    (v₀ : K) {μ_z : Z → A → K} {μ_pi : Θ → A → K}
    (hz_feas : ∀ z, 0 < signalProbability p e z →
      GuardrailFeasible (guardrailSatMatrix r τ (posterior p e z)) (fun _ => 1) (μ_z z))
    (hpi : ∀ θ, 0 < p θ →
      IsGuardrailOptimal u (diracPrior θ) (guardrailSatMatrix r τ (diracPrior θ))
        (fun _ => 1) (μ_pi θ)) :
    (∑ z, signalProbability p e z * mixedExpectedUtility u (posterior p e z) (μ_z z)) - v₀ ≤
      (∑ θ, p θ * mixedExpectedUtility u (diracPrior θ) (μ_pi θ)) - v₀ := by
  refine guardrailed_evsi_le_evpi_of_statewise_feasible u hp0 he v₀ ?_ hpi
  intro z θ hzpos hpost_pos
  exact guardrailFeasible_ones_to_dirac
    (posterior_nonneg hp0 he.1 z)
    (posterior_normalised p e (ne_of_gt hzpos))
    (hz_feas z hzpos) hpost_pos

/-! ### Ex-ante (committed) chance-constrained contingent policies for arbitrary `c` -/

/-- A state-contingent mixed policy `ν : Θ → A → K` is ex-ante feasible for guardrails
`(r, τ, c)` when each `ν θ` lies on the simplex and overall prior satisfaction is at least
`c k`. -/
def ExAnteStateFeasible {m : ℕ} (r : Fin m → A → Θ → K) (τ : Fin m → K) (c : Fin m → K)
    (p : Θ → K) (ν : Θ → A → K) : Prop :=
  (∀ θ a, 0 ≤ ν θ a) ∧ (∀ θ, ∑ a, ν θ a = 1) ∧
    (∀ k : Fin m, c k ≤ ∑ θ, p θ * ∑ a, ν θ a * if τ k ≤ r k a θ then 1 else 0)

/-- A signal-contingent mixed policy `σ : Z → A → K` is ex-ante feasible for guardrails
`(r, τ, c)` under experiment `e`. -/
def ExAnteSignalFeasible {m : ℕ} (r : Fin m → A → Θ → K) (τ : Fin m → K) (c : Fin m → K)
    (p : Θ → K) (e : Θ → Z → K) (σ : Z → A → K) : Prop :=
  (∀ z a, 0 ≤ σ z a) ∧ (∀ z, ∑ a, σ z a = 1) ∧
    (∀ k : Fin m,
      c k ≤ ∑ θ, p θ * ∑ z, e θ z * ∑ a, σ z a * if τ k ≤ r k a θ then 1 else 0)

/-- Expected observable utility of a state-contingent policy `ν`. -/
def exAnteStateValue (u : A → Θ → K) (p : Θ → K) (ν : Θ → A → K) : K :=
  ∑ θ, p θ * ∑ a, ν θ a * u a θ

/-- Expected observable utility of a signal-contingent policy `σ` under experiment `e`. -/
def exAnteSignalValue (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (σ : Z → A → K) : K :=
  ∑ θ, p θ * ∑ z, e θ z * ∑ a, σ z a * u a θ

/-- Under ex-ante chance constraints at ANY confidence vector `c`, every prior-feasible
policy embeds as a constant state-contingent policy, so `exAnte_guardrailed_evpi ≥ 0`. -/
theorem exAnte_guardrailed_evpi_nonneg {m : ℕ}
    (u : A → Θ → K) (p : Θ → K) {r : Fin m → A → Θ → K} {τ c : Fin m → K}
    {μ₀ : A → K} {ν_opt : Θ → A → K}
    (hμ₀ : GuardrailFeasible (guardrailSatMatrix r τ p) c μ₀)
    (hopt : ∀ ν, ExAnteStateFeasible r τ c p ν →
      exAnteStateValue u p ν ≤ exAnteStateValue u p ν_opt) :
    0 ≤ exAnteStateValue u p ν_opt - mixedExpectedUtility u p μ₀ := by
  have hconst_feas : ExAnteStateFeasible r τ c p (fun _ => μ₀) := by
    refine ⟨fun _ a => hμ₀.1 a, fun _ => hμ₀.2.1, fun k => ?_⟩
    have hrew : ∑ θ, p θ * ∑ a, μ₀ a * (if τ k ≤ r k a θ then (1 : K) else 0) =
        ∑ a, μ₀ a * guardrailSatProb (r k) p (τ k) a := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      unfold guardrailSatProb
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun θ _ => ?_
      split_ifs <;> ring
    rw [hrew]
    exact hμ₀.2.2 k
  have hconst_val : exAnteStateValue u p (fun _ => μ₀) = mixedExpectedUtility u p μ₀ := by
    unfold exAnteStateValue mixedExpectedUtility expectedUtility
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun a _ => ?_
    exact Finset.sum_congr rfl fun θ _ => by ring
  linarith [hopt (fun _ => μ₀) hconst_feas]

/-- Under ex-ante chance constraints at ANY confidence vector `c` and ANY stochastic
experiment `e`, every signal-contingent policy induces an equivalent state-contingent
policy, so `exAnte_guardrailed_evsi ≤ exAnte_guardrailed_evpi`. -/
theorem exAnte_guardrailed_evsi_le_evpi {m : ℕ}
    (u : A → Θ → K) (p : Θ → K) {e : Θ → Z → K} (he : StochasticKernel e)
    {r : Fin m → A → Θ → K} {τ c : Fin m → K} (v₀ : K)
    {σ : Z → A → K} {ν_opt : Θ → A → K}
    (hσ : ExAnteSignalFeasible r τ c p e σ)
    (hopt : ∀ ν, ExAnteStateFeasible r τ c p ν →
      exAnteStateValue u p ν ≤ exAnteStateValue u p ν_opt) :
    exAnteSignalValue u p e σ - v₀ ≤ exAnteStateValue u p ν_opt - v₀ := by
  let ν : Θ → A → K := fun θ a => ∑ z, e θ z * σ z a
  have hν_feas : ExAnteStateFeasible r τ c p ν := by
    refine ⟨fun θ a => Finset.sum_nonneg fun z _ => mul_nonneg (he.1 θ z) (hσ.1 z a),
      fun θ => ?_, fun k => ?_⟩
    · calc ∑ a, ∑ z, e θ z * σ z a
          = ∑ z, ∑ a, e θ z * σ z a := Finset.sum_comm
        _ = ∑ z, e θ z * ∑ a, σ z a :=
            Finset.sum_congr rfl fun z _ => (Finset.mul_sum _ _ _).symm
        _ = ∑ z, e θ z := by simp_rw [hσ.2.1, mul_one]
        _ = 1 := he.2 θ
    · have hrew : ∀ θ,
          ∑ a, (∑ z, e θ z * σ z a) * (if τ k ≤ r k a θ then (1 : K) else 0) =
            ∑ z, e θ z * ∑ a, σ z a * (if τ k ≤ r k a θ then (1 : K) else 0) := by
        intro θ
        calc ∑ a, (∑ z, e θ z * σ z a) * (if τ k ≤ r k a θ then (1 : K) else 0)
            = ∑ a, ∑ z, e θ z * σ z a * (if τ k ≤ r k a θ then (1 : K) else 0) :=
              Finset.sum_congr rfl fun a _ => Finset.sum_mul _ _ _
          _ = ∑ z, ∑ a, e θ z * σ z a * (if τ k ≤ r k a θ then (1 : K) else 0) := Finset.sum_comm
          _ = ∑ z, ∑ a, e θ z * (σ z a * (if τ k ≤ r k a θ then (1 : K) else 0)) :=
              Finset.sum_congr rfl fun z _ => Finset.sum_congr rfl fun a _ => by ring
          _ = ∑ z, e θ z * ∑ a, σ z a * (if τ k ≤ r k a θ then (1 : K) else 0) :=
              Finset.sum_congr rfl fun z _ => (Finset.mul_sum _ _ _).symm
      have hsum :
          ∑ θ, p θ * ∑ a, ν θ a * (if τ k ≤ r k a θ then (1 : K) else 0) =
            ∑ θ, p θ * ∑ z, e θ z * ∑ a, σ z a * (if τ k ≤ r k a θ then (1 : K) else 0) :=
        Finset.sum_congr rfl fun θ _ => congrArg (p θ * ·) (hrew θ)
      rw [hsum]
      exact hσ.2.2 k
  have hν_val : exAnteStateValue u p ν = exAnteSignalValue u p e σ := by
    unfold exAnteStateValue exAnteSignalValue
    refine Finset.sum_congr rfl fun θ _ => ?_
    congr 1
    calc ∑ a, (∑ z, e θ z * σ z a) * u a θ
        = ∑ a, ∑ z, e θ z * σ z a * u a θ := Finset.sum_congr rfl fun a _ => Finset.sum_mul _ _ _
      _ = ∑ z, ∑ a, e θ z * σ z a * u a θ := Finset.sum_comm
      _ = ∑ z, ∑ a, e θ z * (σ z a * u a θ) :=
          Finset.sum_congr rfl fun z _ => Finset.sum_congr rfl fun a _ => by ring
      _ = ∑ z, e θ z * ∑ a, σ z a * u a θ :=
          Finset.sum_congr rfl fun z _ => (Finset.mul_sum _ _ _).symm
  linarith [hopt ν hν_feas]

/-! ### Sharpness witness: interior (`c < 1`) posterior-wise guardrailed EVPI can be negative -/

/-- Primary payoff for the pooling-loss witness: action `0` yields `10`, action `1` yields `0`. -/
def poolU : Fin 2 → Fin 2 → ℚ
  | 0, _ => 10
  | 1, _ => 0

/-- Guardrail metric: action `0` passes in state `0` only; action `1` passes in both states. -/
def poolR : Fin 1 → Fin 2 → Fin 2 → ℚ
  | 0, 0, 0 => 1 | 0, 0, 1 => 0
  | 0, 1, 0 => 1 | 0, 1, 1 => 1

/-- Uniform prior `(1/2, 1/2)`. -/
def poolP : Fin 2 → ℚ := fun _ => 1 / 2

/-- Guardrail threshold `τ = 1`, confidence floor `c = 1/2`. -/
def poolTau : Fin 1 → ℚ := fun _ => 1
def poolConf : Fin 1 → ℚ := fun _ => 1 / 2

/-- Prior-optimal policy: pure action `0` (prior satisfaction `1/2 ≥ 1/2`, payoff `10`). -/
def poolPriorMu : Fin 2 → ℚ
  | 0 => 1 | 1 => 0

/-- State-contingent posterior-optimal policies: pure action `0` in state `0`,
half-and-half mixture `(1/2, 1/2)` in state `1` (payoff `5`). -/
def poolStateMu : Fin 2 → Fin 2 → ℚ
  | 0, 0 => 1 | 0, 1 => 0
  | 1, 0 => 1 / 2 | 1, 1 => 1 / 2

/-- **Sharpness of the `c = 1` / state-wise hypothesis.** At interior confidence `c = 1/2`,
every state is individually feasible and `poolPriorMu` / `poolStateMu` are exact LP optima
under the prior and both point posteriors, yet posterior-wise `guardrailed_evpi = -5/2 < 0`
because learning the state destroys cross-state chance-constraint pooling. -/
theorem expost_guardrailed_evpi_neg_witness :
    IsGuardrailOptimal poolU poolP (guardrailSatMatrix poolR poolTau poolP) poolConf poolPriorMu ∧
    (∀ θ, IsGuardrailOptimal poolU (diracPrior θ)
      (guardrailSatMatrix poolR poolTau (diracPrior θ)) poolConf (poolStateMu θ)) ∧
    (∑ θ, poolP θ * mixedExpectedUtility poolU (diracPrior θ) (poolStateMu θ)) -
      mixedExpectedUtility poolU poolP poolPriorMu = -(5 / 2) := by
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨⟨fun a => by fin_cases a <;> norm_num [poolPriorMu],
      by norm_num [Fin.sum_univ_two, poolPriorMu],
      fun k => by
        fin_cases k
        norm_num [guardrailSatMatrix, guardrailSatProb, Fin.sum_univ_two,
          poolR, poolTau, poolConf, poolP, poolPriorMu]⟩,
      fun ν hν => ?_⟩
    have h1 := hν.1 0
    have h2 := hν.1 1
    have hsum : ν 0 + ν 1 = 1 := by simpa [Fin.sum_univ_two] using hν.2.1
    unfold mixedExpectedUtility expectedUtility
    norm_num [Fin.sum_univ_two, poolU, poolP, poolPriorMu]
    linarith
  · intro θ
    fin_cases θ
    · refine ⟨⟨fun a => by fin_cases a <;> norm_num [poolStateMu],
        by norm_num [Fin.sum_univ_two, poolStateMu],
        fun k => by
          fin_cases k
          norm_num [guardrailSatMatrix, guardrailSatProb, diracPrior, Fin.sum_univ_two,
            poolR, poolTau, poolConf, poolStateMu]⟩,
        fun ν hν => ?_⟩
      have h1 := hν.1 0
      have h2 := hν.1 1
      have hsum : ν 0 + ν 1 = 1 := by simpa [Fin.sum_univ_two] using hν.2.1
      unfold mixedExpectedUtility expectedUtility
      norm_num [Fin.sum_univ_two, diracPrior, poolU, poolStateMu]
      linarith
    · refine ⟨⟨fun a => by fin_cases a <;> norm_num [poolStateMu],
        by norm_num [Fin.sum_univ_two, poolStateMu],
        fun k => by
          fin_cases k
          norm_num [guardrailSatMatrix, guardrailSatProb, diracPrior, Fin.sum_univ_two,
            poolR, poolTau, poolConf, poolStateMu]⟩,
        fun ν hν => ?_⟩
      have hsum : ν 0 + ν 1 = 1 := by simpa [Fin.sum_univ_two] using hν.2.1
      have hguard : (1 / 2 : ℚ) ≤ ν 1 := by
        have hg := hν.2.2 0
        norm_num [guardrailSatMatrix, guardrailSatProb, diracPrior, Fin.sum_univ_two,
          poolR, poolTau, poolConf] at hg
        exact hg
      unfold mixedExpectedUtility expectedUtility
      norm_num [Fin.sum_univ_two, diracPrior, poolU, poolStateMu]
      linarith
  · norm_num [mixedExpectedUtility, expectedUtility, diracPrior, Fin.sum_univ_two,
      poolU, poolP, poolPriorMu, poolStateMu]

end DecisionAnalysisProofs
