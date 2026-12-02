import DecisionAnalysisProofs.Finite.Problem
import DecisionAnalysisProofs.Finite.Deficiency

/-!
# DecisionAnalysisProofs.Finite.Guardrails

Chance-constrained Safe Minimum Standard (SMS) guardrails, the shadow cost of latent
constraints, LP strong-duality optimality & marginal shadow-price sensitivity, and
Blackwell proxy-monitor bounds (`src/guardrails.jl`, `src/programs.jl`, `src/certificates.jl`).

## Conventions

* A primary measurable objective has payoff table `u : A → Θ → K` and prior `p : Θ → K`.
* Each secondary/latent guardrail `k : Fin m` has satisfaction probabilities `s k a : K`
  (computed from a latent metric `r : A → Θ → K` and threshold `τ` via `guardrailSatProb`)
  and confidence floor `c k : K`.
* A mixed policy `μ : A → K` is `GuardrailFeasible s c μ` when `μ` lies on the probability
  simplex over `A` and `c k ≤ ∑ a, μ a * s k a` for every `k`.
* Its **shadow cost** in measurable outcome units is
  `shadowCost u p μ = actNowValue u p - mixedExpectedUtility u p μ`, requiring no scalar
  exchange rate between measurable outcomes and unobservable resilience.

## Main theorems

* **`guardrailSatProb_nonneg`**, **`guardrailSatProb_le_one`**,
  **`guardrailSatProb_antitone_threshold`**: probabilistic guardrail satisfaction bounds and
  threshold antitonicity.
* **`guardrailFeasible_antitone_confidence`**, **`pureGuardrailFeasible_antitone_confidence`**,
  **`pure_embed_feasible`**: tightening confidence shrinks feasible mixed and pure sets.
* **`shadowCost_nonneg`**, **`shadowCost_zero_of_bayes_feasible`**,
  **`shadowCost_pos_of_coerced`**: the shadow cost is nonnegative, vanishes when a Bayes
  action is guardrail-feasible, and is **strictly positive** whenever every unconstrained
  Bayes-optimal action breaches a shared guardrail (*coerced resilience*).
* **`guardrail_weak_duality`**, **`guardrail_strong_duality_optimal`**,
  **`shadowCost_monotone_in_confidence`**, **`pure_shadowCost_ge_mixed_shadowCost`**,
  **`dual_sensitivity_lower_bound`**: exact LP duality, global optimality certification,
  monotonicity of the shadow-cost curve in confidence `c`, pure-vs-mixed dominance, and
  marginal shadow-price sensitivity `y_k ≥ 0`.
* **`proxy_monitor_garbling_evsi_le`**, **`proxy_monitor_deficiency_gap_bound`**:
  Blackwell garbling and Le Cam deficiency value-gap bounds for noisy proxy monitors on a
  latent metric `r`.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace DecisionAnalysisProofs

open Finset

variable {A Θ Z Z' : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z] [Fintype Z']
  {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-! ### Guardrail satisfaction probabilities -/

/-- Probability under `p` that action `a` meets or exceeds threshold `τ` on metric `r`
(`guardrail_satisfaction`, `src/guardrails.jl`). -/
def guardrailSatProb (r : A → Θ → K) (p : Θ → K) (τ : K) (a : A) : K :=
  ∑ θ, if τ ≤ r a θ then p θ else 0

omit [Fintype A] [Nonempty A] in
theorem guardrailSatProb_nonneg (r : A → Θ → K) {p : Θ → K} (hp : NonnegPrior p)
    (τ : K) (a : A) :
    0 ≤ guardrailSatProb r p τ a := by
  unfold guardrailSatProb
  refine Finset.sum_nonneg fun θ _ => ?_
  split_ifs
  · exact hp θ
  · exact le_rfl

omit [Fintype A] [Nonempty A] in
theorem guardrailSatProb_le_one (r : A → Θ → K) {p : Θ → K} (hp0 : NonnegPrior p)
    (hp1 : NormalisedPrior p) (τ : K) (a : A) :
    guardrailSatProb r p τ a ≤ 1 := by
  unfold guardrailSatProb
  calc ∑ θ, (if τ ≤ r a θ then p θ else 0)
      ≤ ∑ θ, p θ := Finset.sum_le_sum fun θ _ => by
        split_ifs
        · exact le_rfl
        · exact hp0 θ
    _ = 1 := hp1

omit [Fintype A] [Nonempty A] in
/-- Raising the safety threshold `τ ≤ τ'` weakly decreases guardrail satisfaction. -/
theorem guardrailSatProb_antitone_threshold (r : A → Θ → K) {p : Θ → K} (hp : NonnegPrior p)
    {τ τ' : K} (hτ : τ ≤ τ') (a : A) :
    guardrailSatProb r p τ' a ≤ guardrailSatProb r p τ a := by
  unfold guardrailSatProb
  refine Finset.sum_le_sum fun θ _ => ?_
  split_ifs with h1 h2 h2
  · exact le_rfl
  · exfalso; exact h2 (hτ.trans h1)
  · exact hp θ
  · exact le_rfl

/-! ### Guardrail feasibility, mixed expected utility, and shadow cost -/

/-- Mixed policy `μ` is feasible for chance guardrails `(s, c)`. -/
def GuardrailFeasible {m : ℕ} (s : Fin m → A → K) (c : Fin m → K) (μ : A → K) : Prop :=
  (∀ a, 0 ≤ μ a) ∧ (∑ a, μ a = 1) ∧ (∀ k : Fin m, c k ≤ ∑ a, μ a * s k a)

/-- Pure action `a` satisfies every chance guardrail `(s, c)`. -/
def PureGuardrailFeasible {m : ℕ} (s : Fin m → A → K) (c : Fin m → K) (a : A) : Prop :=
  ∀ k : Fin m, c k ≤ s k a

/-- Expected primary payoff of mixed policy `μ`. -/
def mixedExpectedUtility (u : A → Θ → K) (p : Θ → K) (μ : A → K) : K :=
  ∑ a, μ a * expectedUtility u p a

/-- Foregone expected primary payoff relative to unconstrained optimisation. -/
def shadowCost (u : A → Θ → K) (p : Θ → K) (μ : A → K) : K :=
  actNowValue u p - mixedExpectedUtility u p μ

/-- `μ` is globally optimal for `u` among all policies feasible for guardrails `(s, c)`. -/
def IsGuardrailOptimal {m : ℕ} (u : A → Θ → K) (p : Θ → K) (s : Fin m → A → K)
    (c : Fin m → K) (μ : A → K) : Prop :=
  GuardrailFeasible s c μ ∧
    ∀ ν, GuardrailFeasible s c ν → mixedExpectedUtility u p ν ≤ mixedExpectedUtility u p μ

/-- Dual feasibility for the guardrail shadow-price LP (`guardrail_dual_model`). -/
def GuardrailDualFeasible {m : ℕ} (u : A → Θ → K) (p : Θ → K) (s : Fin m → A → K)
    (y₀ : K) (y : Fin m → K) : Prop :=
  (∀ k : Fin m, 0 ≤ y k) ∧
    (∀ a : A, expectedUtility u p a ≤ y₀ - ∑ k : Fin m, y k * s k a)

/-- Dirac mixed policy placing weight 1 on action `a`. -/
def diracPolicy [DecidableEq A] (a : A) : A → K := fun b => if b = a then 1 else 0

theorem mixedExpectedUtility_dirac [DecidableEq A] (u : A → Θ → K) (p : Θ → K) (a : A) :
    mixedExpectedUtility u p (diracPolicy a) = expectedUtility u p a := by
  unfold mixedExpectedUtility diracPolicy
  simp

theorem pure_embed_feasible [DecidableEq A] {m : ℕ} {s : Fin m → A → K} {c : Fin m → K}
    {a : A} (h : PureGuardrailFeasible s c a) :
    GuardrailFeasible s c (diracPolicy a) := by
  refine ⟨fun b => ?_, ?_, fun k => ?_⟩
  · unfold diracPolicy; split_ifs <;> norm_num
  · unfold diracPolicy; simp
  · unfold diracPolicy; simpa using h k

/-- Tightening guardrail confidence `c ≤ c'` shrinks the feasible mixed-policy set. -/
theorem guardrailFeasible_antitone_confidence {m : ℕ} {s : Fin m → A → K}
    {c c' : Fin m → K} (hc : ∀ k, c k ≤ c' k) {μ : A → K}
    (h : GuardrailFeasible s c' μ) :
    GuardrailFeasible s c μ :=
  ⟨h.1, h.2.1, fun k => (hc k).trans (h.2.2 k)⟩

/-- Tightening guardrail confidence `c ≤ c'` shrinks the pure compliant action set. -/
theorem pureGuardrailFeasible_antitone_confidence {m : ℕ} {s : Fin m → A → K}
    {c c' : Fin m → K} (hc : ∀ k, c k ≤ c' k) {a : A}
    (h : PureGuardrailFeasible s c' a) :
    PureGuardrailFeasible s c a :=
  fun k => (hc k).trans (h k)

theorem mixedExpectedUtility_le_actNowValue (u : A → Θ → K) (p : Θ → K) {μ : A → K}
    (hμ0 : ∀ a, 0 ≤ μ a) (hμ1 : ∑ a, μ a = 1) :
    mixedExpectedUtility u p μ ≤ actNowValue u p := by
  unfold mixedExpectedUtility
  calc ∑ a, μ a * expectedUtility u p a
      ≤ ∑ a, μ a * actNowValue u p := Finset.sum_le_sum fun a _ =>
        mul_le_mul_of_nonneg_left (expectedUtility_le_actNowValue u p a) (hμ0 a)
    _ = (∑ a, μ a) * actNowValue u p := (Finset.sum_mul _ _ _).symm
    _ = actNowValue u p := by rw [hμ1, one_mul]

/-- The shadow cost of any simplex-feasible guardrail policy is nonnegative. -/
theorem shadowCost_nonneg {m : ℕ} (u : A → Θ → K) (p : Θ → K) {s : Fin m → A → K}
    {c : Fin m → K} {μ : A → K} (hμ : GuardrailFeasible s c μ) :
    0 ≤ shadowCost u p μ := by
  unfold shadowCost
  linarith [mixedExpectedUtility_le_actNowValue u p hμ.1 hμ.2.1]

/-- If an unconstrained Bayes-optimal action satisfies all guardrails, shadow cost is zero. -/
theorem shadowCost_zero_of_bayes_feasible [DecidableEq A] {m : ℕ} (u : A → Θ → K) (p : Θ → K)
    {s : Fin m → A → K} {c : Fin m → K} {a : A}
    (hb : IsBayes u p a) (hf : PureGuardrailFeasible s c a) :
    GuardrailFeasible s c (diracPolicy a) ∧ shadowCost u p (diracPolicy a) = 0 := by
  refine ⟨pure_embed_feasible hf, ?_⟩
  unfold shadowCost
  rw [mixedExpectedUtility_dirac, (isBayes_iff u p a).mp hb, sub_self]

/-- **Coerced-resilience positive shadow-cost theorem.** If every unconstrained Bayes-optimal
action strictly breaches a shared guardrail `k`, then **every** guardrail-feasible mixed
policy incurs a strictly positive shadow cost `0 < shadowCost u p μ`. -/
theorem shadowCost_pos_of_coerced {m : ℕ} (u : A → Θ → K) (p : Θ → K)
    {s : Fin m → A → K} {c : Fin m → K} (k : Fin m)
    (hcoerced : ∀ a, IsBayes u p a → s k a < c k)
    {μ : A → K} (hμ : GuardrailFeasible s c μ) :
    0 < shadowCost u p μ := by
  by_contra hle
  have hle' : shadowCost u p μ ≤ 0 := not_lt.mp hle
  have hnn := shadowCost_nonneg u p hμ
  have hzero : shadowCost u p μ = 0 := le_antisymm hle' hnn
  have heq : ∑ a, μ a * expectedUtility u p a = ∑ a, μ a * actNowValue u p := by
    unfold shadowCost mixedExpectedUtility at hzero
    rw [← Finset.sum_mul, hμ.2.1, one_mul]
    linarith
  have hdiff0 : ∑ a, μ a * (actNowValue u p - expectedUtility u p a) = 0 := by
    have : ∑ a, μ a * (actNowValue u p - expectedUtility u p a) =
        ∑ a, μ a * actNowValue u p - ∑ a, μ a * expectedUtility u p a := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun a _ => by ring
    linarith
  have hterm0 : ∀ a ∈ (Finset.univ : Finset A),
      μ a * (actNowValue u p - expectedUtility u p a) = 0 :=
    (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
      mul_nonneg (hμ.1 a) (sub_nonneg.mpr (expectedUtility_le_actNowValue u p a))).mp hdiff0
  -- Every action in the support of `μ` must be Bayes-optimal, hence strictly below `c k`.
  have hpos_exists : ∃ a : A, 0 < μ a := by
    by_contra hnone
    have hle0 : ∀ a : A, μ a ≤ 0 := fun a => not_lt.mp fun h => hnone ⟨a, h⟩
    have hsum0 : ∑ a, μ a = 0 :=
      Finset.sum_eq_zero fun a _ => le_antisymm (hle0 a) (hμ.1 a)
    linarith [hμ.2.1]
  have hstrict : ∑ a, μ a * s k a < ∑ a, μ a * c k := by
    refine Finset.sum_lt_sum ?_ ?_
    · intro a _
      by_cases hμa : μ a = 0
      · simp [hμa]
      · have hpos : 0 < μ a := lt_of_le_of_ne (hμ.1 a) (Ne.symm hμa)
        have hgap := hterm0 a (Finset.mem_univ a)
        have hbay : IsBayes u p a := by
          rw [isBayes_iff]
          have : actNowValue u p - expectedUtility u p a = 0 :=
            (mul_eq_zero.mp hgap).resolve_left (ne_of_gt hpos)
          linarith
        exact le_of_lt (mul_lt_mul_of_pos_left (hcoerced a hbay) hpos)
    · obtain ⟨a₀, ha₀⟩ := hpos_exists
      refine ⟨a₀, Finset.mem_univ a₀, ?_⟩
      have hgap := hterm0 a₀ (Finset.mem_univ a₀)
      have hbay : IsBayes u p a₀ := by
        rw [isBayes_iff]
        have : actNowValue u p - expectedUtility u p a₀ = 0 :=
          (mul_eq_zero.mp hgap).resolve_left (ne_of_gt ha₀)
        linarith
      exact mul_lt_mul_of_pos_left (hcoerced a₀ hbay) ha₀
  rw [← Finset.sum_mul, hμ.2.1, one_mul] at hstrict
  linarith [hμ.2.2 k]

/-! ### LP weak duality, strong-duality optimality & shadow-cost monotonicity -/

/-- **Weak LP duality** for the chance-constrained Safe Minimum Standard programme. -/
theorem guardrail_weak_duality {m : ℕ} (u : A → Θ → K) (p : Θ → K)
    {s : Fin m → A → K} {c : Fin m → K} {μ : A → K} {y₀ : K} {y : Fin m → K}
    (hprimal : GuardrailFeasible s c μ)
    (hdual : GuardrailDualFeasible u p s y₀ y) :
    mixedExpectedUtility u p μ ≤ y₀ - ∑ k : Fin m, y k * c k := by
  unfold mixedExpectedUtility
  have h1 : ∑ a, μ a * expectedUtility u p a ≤
      ∑ a, μ a * (y₀ - ∑ k, y k * s k a) :=
    Finset.sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (hdual.2 a) (hprimal.1 a)
  have h2 : ∑ a, μ a * (y₀ - ∑ k, y k * s k a) =
      y₀ - ∑ k, y k * ∑ a, μ a * s k a := by
    have hsplit : ∑ a, μ a * (y₀ - ∑ k, y k * s k a) =
        ∑ a, μ a * y₀ - ∑ a, μ a * ∑ k, y k * s k a := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun a _ => by ring
    rw [hsplit, ← Finset.sum_mul, hprimal.2.1, one_mul]
    congr 1
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k _ => ?_
    exact Finset.sum_congr rfl fun a _ => by ring
  have h3 : ∑ k, y k * c k ≤ ∑ k, y k * ∑ a, μ a * s k a :=
    Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hprimal.2.2 k) (hdual.1 k)
  linarith

/-- **Strong-duality optimality certificate.** A primal-feasible policy `μ` and dual-feasible
shadow prices `(y₀, y)` with zero duality gap prove global optimality of `μ` over all
guardrail-feasible mixed policies. -/
theorem guardrail_strong_duality_optimal {m : ℕ} (u : A → Θ → K) (p : Θ → K)
    {s : Fin m → A → K} {c : Fin m → K} {μ : A → K} {y₀ : K} {y : Fin m → K}
    (hprimal : GuardrailFeasible s c μ)
    (hdual : GuardrailDualFeasible u p s y₀ y)
    (hgap : mixedExpectedUtility u p μ = y₀ - ∑ k : Fin m, y k * c k) :
    IsGuardrailOptimal u p s c μ :=
  ⟨hprimal, fun _ hν => (guardrail_weak_duality u p hν hdual).trans_eq hgap.symm⟩

/-- **Shadow-cost monotonicity in confidence.** Tightening guardrail confidence levels
`c₁ ≤ c₂` weakly increases the optimal shadow cost of resilience. -/
theorem shadowCost_monotone_in_confidence {m : ℕ} (u : A → Θ → K) (p : Θ → K)
    {s : Fin m → A → K} {c₁ c₂ : Fin m → K} (hc : ∀ k, c₁ k ≤ c₂ k)
    {μ₁ μ₂ : A → K}
    (hopt₁ : IsGuardrailOptimal u p s c₁ μ₁)
    (hfeas₂ : GuardrailFeasible s c₂ μ₂) :
    shadowCost u p μ₁ ≤ shadowCost u p μ₂ := by
  have hfeas₁ : GuardrailFeasible s c₁ μ₂ := guardrailFeasible_antitone_confidence hc hfeas₂
  have hle : mixedExpectedUtility u p μ₂ ≤ mixedExpectedUtility u p μ₁ := hopt₁.2 μ₂ hfeas₁
  unfold shadowCost
  linarith

/-- **Mixed-vs-pure shadow cost.** For every pure guardrail-compliant action `a`, the
pure shadow cost is at least the optimal mixed chance-constrained shadow cost. -/
theorem pure_shadowCost_ge_mixed_shadowCost [DecidableEq A] {m : ℕ}
    (u : A → Θ → K) (p : Θ → K) {s : Fin m → A → K} {c : Fin m → K}
    {μ : A → K} (hopt : IsGuardrailOptimal u p s c μ)
    {a : A} (ha : PureGuardrailFeasible s c a) :
    shadowCost u p μ ≤ actNowValue u p - expectedUtility u p a := by
  have hle := hopt.2 (diracPolicy a) (pure_embed_feasible ha)
  rw [mixedExpectedUtility_dirac] at hle
  unfold shadowCost
  linarith

/-- **Marginal shadow-price sensitivity lower bound.** If `(μ₁, y₀, y)` is an exact
primal-dual optimum at confidence vector `c₁`, then for ANY tighter confidence vector `c₂`
and ANY policy `μ₂` feasible at `c₂`, the shadow cost rises by at least
`∑ k, y k * (c₂ k - c₁ k)`. -/
theorem dual_sensitivity_lower_bound {m : ℕ} (u : A → Θ → K) (p : Θ → K)
    {s : Fin m → A → K} {c₁ c₂ : Fin m → K}
    {μ₁ μ₂ : A → K} {y₀ : K} {y : Fin m → K}
    (hdual : GuardrailDualFeasible u p s y₀ y)
    (hgap₁ : mixedExpectedUtility u p μ₁ = y₀ - ∑ k, y k * c₁ k)
    (hfeas₂ : GuardrailFeasible s c₂ μ₂) :
    shadowCost u p μ₁ + ∑ k : Fin m, y k * (c₂ k - c₁ k) ≤ shadowCost u p μ₂ := by
  have hwd := guardrail_weak_duality u p hfeas₂ hdual
  have hsub : ∑ k : Fin m, y k * (c₂ k - c₁ k) =
      ∑ k : Fin m, y k * c₂ k - ∑ k : Fin m, y k * c₁ k := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  unfold shadowCost
  linarith

/-! ### Blackwell proxy-monitor bounds on latent metrics -/

/-- If a passive `proxy` monitoring channel is a Blackwell garbling of a `reference` stress
test, then on any latent metric `r` its EVSI cannot exceed that of `reference`. -/
theorem proxy_monitor_garbling_evsi_le {proxy : Θ → Z' → K} {ref : Θ → Z → K}
    (hgarb : IsGarblingOf proxy ref) (r : A → Θ → K) (p : Θ → K) :
    evsi r p proxy ≤ evsi r p ref := by
  obtain ⟨g, hg, rfl⟩ := hgarb
  unfold evsi
  linarith [valueWithInformation_garble_le r p ref hg]

/-- If `proxy` has Le Cam deficiency at most `δ` relative to `reference`, then the EVSI loss
from using `proxy` instead of `reference` on latent metric `r` is bounded by `B · δ`
(`proxy_monitor_bound`, `src/guardrails.jl`). -/
theorem proxy_monitor_deficiency_gap_bound {proxy : Θ → Z → K} {ref : Θ → Z' → K} {δ : K}
    (hdef : IsDeficientWithin proxy ref δ) (hproxy : NormalisedKernel proxy)
    (href : NormalisedKernel ref) (r : A → Θ → K) {p : Θ → K}
    (hp : NonnegPrior p) (hp1 : NormalisedPrior p) {B : K}
    (hB : ∀ θ a a', r a θ - r a' θ ≤ B) :
    evsi r p ref - evsi r p proxy ≤ B * δ := by
  linarith [hdef.evsi_le hproxy href r hp hp1 hB]

end DecisionAnalysisProofs
