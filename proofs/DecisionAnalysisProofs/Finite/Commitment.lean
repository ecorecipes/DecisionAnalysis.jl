import DecisionAnalysisProofs.Finite.Dilation
import DecisionAnalysisProofs.Finite.Garbling

/-!
# DecisionAnalysisProofs.Finite.Commitment

**T13b: ex ante commitment to a randomised decision rule restores Blackwell monotonicity
under Γ-maximin.**

Contrast with `Finite/Dilation.lean` (**T13**, `dilation_robust_evsi_negative`): without
commitment, updating the credal set signal by signal and choosing the posterior Γ-maximin
action can *lower* the prior Γ-maximin value (on the dilation instance, `0 < 1/10`).

When instead the decision maker commits **ex ante** to a randomised policy `π : Z → A → K`
(`StochasticKernel π`, choosing action `a` with probability `π z a` after observing signal
`z`) and evaluates its worst-case expected utility across the credal set `P`:

* **`randomisedPolicyPayoff_garble`**: if `e' = garble e g` for a stochastic garbling `g`
  and `π` is any stochastic policy for `e'`, then the composed policy `garble g π` is a
  stochastic policy for `e` with **identical** state-contingent payoff in every state `θ`.
* **`randomisedPolicyLowerValue_garble`**: `garble g π` achieves the **exact same**
  Γ-maximin value under `e` as `π` achieves under `e'`.
* **T13b (`exists_lifted_policy_ge_of_garbling`)**: for any garbling `IsGarblingOf e' e`
  and any policy `π'` for `e'`, there exists a stochastic policy `π` for `e` with at least
  the same Γ-maximin value — so the supremum over committed randomised policies is
  monotone in the Blackwell garbling order.
* **`committed_gammaMaximin_ge_actNow`**: every normalised experiment `e` admits a
  committed (constant) policy achieving `gammaMaximinValue u P`, so committed robust EVSI
  is always nonnegative.
* **`dilation_committed_ge_actNow`**: on the exact `dilationU`/`dilationP`/`dilationE`
  instance of `Finite/Dilation.lean`, committing to the constant policy `a = 0` or `1`
  (or any 50/50 mixture) achieves `1/10`, strictly exceeding the non-committed value `0`.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace DecisionAnalysisProofs

open Finset

variable {A Θ I Z Z' : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype I] [Nonempty I]
  [Fintype Z] [Fintype Z'] {K : Type} [Field K] [LinearOrder K] [IsStrictOrderedRing K]

/-- State-contingent expected payoff of a randomised policy `π : Z → A → K` under experiment
`e : Θ → Z → K`. -/
def randomisedPolicyPayoff (u : A → Θ → K) (e : Θ → Z → K) (π : Z → A → K) (θ : Θ) : K :=
  ∑ z, e θ z * ∑ a, π z a * u a θ

/-- Expected payoff of a randomised policy `π` under prior `p` and experiment `e`. -/
def randomisedPolicyExpected (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K) (π : Z → A → K) : K :=
  ∑ θ, p θ * randomisedPolicyPayoff u e π θ

/-- Ex ante Γ-maximin value of committing to the randomised policy `π` across credal
generators `P : I → Θ → K`. -/
def randomisedPolicyLowerValue (u : A → Θ → K) (P : I → Θ → K) (e : Θ → Z → K)
    (π : Z → A → K) : K :=
  minOver fun i => randomisedPolicyExpected u (P i) e π

/-- A constant (uninformed) deterministic policy that always plays action `a₀`. -/
def constPolicy [DecidableEq A] (a₀ : A) : Z → A → K := fun _ a => if a = a₀ then 1 else 0

omit [Fintype Θ] [Fintype I] [Nonempty I] [Fintype Z'] in
theorem stochasticKernel_constPolicy [DecidableEq A] (a₀ : A) :
    StochasticKernel (constPolicy (Z := Z) (K := K) a₀) := by
  refine ⟨fun z a => ?_, fun z => ?_⟩
  · unfold constPolicy
    split_ifs <;> norm_num
  · simp [constPolicy]

omit [Fintype I] [Nonempty I] [Fintype Z'] in
theorem randomisedPolicyPayoff_constPolicy [DecidableEq A] (u : A → Θ → K) {e : Θ → Z → K}
    (he : NormalisedKernel e) (a₀ : A) (θ : Θ) :
    randomisedPolicyPayoff u e (constPolicy a₀) θ = u a₀ θ := by
  unfold randomisedPolicyPayoff constPolicy
  simp only [ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [← Finset.sum_mul, he θ, one_mul]

omit [Fintype I] [Nonempty I] [Fintype Z'] in
theorem randomisedPolicyExpected_constPolicy [DecidableEq A] (u : A → Θ → K) (p : Θ → K)
    {e : Θ → Z → K} (he : NormalisedKernel e) (a₀ : A) :
    randomisedPolicyExpected u p e (constPolicy a₀) = expectedUtility u p a₀ := by
  unfold randomisedPolicyExpected expectedUtility
  exact Finset.sum_congr rfl fun θ _ => by
    rw [randomisedPolicyPayoff_constPolicy u he a₀ θ]

omit [Fintype I] [Nonempty I] in
/-- Lifting a policy `π` along a garbling `g` preserves state-contingent payoff identically. -/
theorem randomisedPolicyPayoff_garble (u : A → Θ → K) (e : Θ → Z → K) (g : Z → Z' → K)
    (π : Z' → A → K) (θ : Θ) :
    randomisedPolicyPayoff u e (garble g π) θ =
      randomisedPolicyPayoff u (garble e g) π θ := by
  unfold randomisedPolicyPayoff garble
  calc ∑ z, e θ z * ∑ a, (∑ z', g z z' * π z' a) * u a θ
      = ∑ z, ∑ a, ∑ z', e θ z * g z z' * π z' a * u a θ := by
          refine Finset.sum_congr rfl fun z _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.sum_mul, Finset.mul_sum]
          exact Finset.sum_congr rfl fun z' _ => by ring
    _ = ∑ z, ∑ z', ∑ a, e θ z * g z z' * π z' a * u a θ :=
          Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = ∑ z', ∑ z, ∑ a, e θ z * g z z' * π z' a * u a θ := Finset.sum_comm
    _ = ∑ z', (∑ z, e θ z * g z z') * ∑ a, π z' a * u a θ := by
          refine Finset.sum_congr rfl fun z' _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun z _ => ?_
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun a _ => by ring

omit [Fintype I] [Nonempty I] in
theorem randomisedPolicyExpected_garble (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K)
    (g : Z → Z' → K) (π : Z' → A → K) :
    randomisedPolicyExpected u p e (garble g π) =
      randomisedPolicyExpected u p (garble e g) π := by
  unfold randomisedPolicyExpected
  exact Finset.sum_congr rfl fun θ _ => by rw [randomisedPolicyPayoff_garble]

/-- Lifting `π` along `g` preserves the ex ante Γ-maximin value across any credal set `P`. -/
theorem randomisedPolicyLowerValue_garble (u : A → Θ → K) (P : I → Θ → K) (e : Θ → Z → K)
    (g : Z → Z' → K) (π : Z' → A → K) :
    randomisedPolicyLowerValue u P e (garble g π) =
      randomisedPolicyLowerValue u P (garble e g) π := by
  unfold randomisedPolicyLowerValue
  exact congrArg minOver (funext fun i => randomisedPolicyExpected_garble u (P i) e g π)

/-- **T13b (Blackwell monotonicity under ex ante commitment).** If `e'` is a garbling of `e`,
every randomised policy `π'` for `e'` lifts to a randomised policy `π` for `e` with the exact
same Γ-maximin value across `P`. -/
theorem exists_lifted_policy_eq_of_garbling (u : A → Θ → K) (P : I → Θ → K)
    {e' : Θ → Z' → K} {e : Θ → Z → K} (h : IsGarblingOf e' e)
    {π' : Z' → A → K} (hπ' : StochasticKernel π') :
    ∃ π : Z → A → K, StochasticKernel π ∧
      randomisedPolicyLowerValue u P e π = randomisedPolicyLowerValue u P e' π' := by
  obtain ⟨g, hg, rfl⟩ := h
  exact ⟨garble g π', hg.garble hπ', randomisedPolicyLowerValue_garble u P e g π'⟩

/-- **T13b (nonnegativity of committed robust EVSI).** Under any normalised experiment `e`,
there exists a committed stochastic policy achieving at least the act-now Γ-maximin value. -/
theorem exists_committed_policy_ge_actNow [DecidableEq A] (u : A → Θ → K) (P : I → Θ → K)
    {e : Θ → Z → K} (he : NormalisedKernel e) :
    ∃ π : Z → A → K, StochasticKernel π ∧
      gammaMaximinValue u P ≤ randomisedPolicyLowerValue u P e π := by
  obtain ⟨a₀, ha₀⟩ := exists_eq_maxOver (lowerExpectedUtility u P)
  refine ⟨constPolicy a₀, stochasticKernel_constPolicy a₀, ?_⟩
  have hval : randomisedPolicyLowerValue u P e (constPolicy a₀) = lowerExpectedUtility u P a₀ := by
    unfold randomisedPolicyLowerValue lowerExpectedUtility
    exact congrArg minOver (funext fun i => randomisedPolicyExpected_constPolicy u (P i) he a₀)
  rw [hval, ← ha₀]
  rfl

/-- On the dilation instance of `Finite/Dilation.lean` (where non-committed `robust_evsi`
dropped to `0 < 1/10`), committing ex ante to a constant bet achieves `1/10` (zero loss),
confirming that commitment eliminates negative information value from dilation. -/
theorem dilation_committed_ge_actNow :
    ∃ π : Fin 2 → Fin 3 → ℚ, StochasticKernel π ∧
      gammaMaximinValue dilationU dilationP ≤
        randomisedPolicyLowerValue dilationU dilationP dilationE π :=
  exists_committed_policy_ge_actNow dilationU dilationP (by
    intro θ
    fin_cases θ <;> norm_num [Fin.sum_univ_two, dilationE])

/-- Strict separation on the dilation instance: there exists a committed stochastic policy whose
ex ante Γ-maximin value strictly exceeds the uncommitted posterior-updating strategy value (`0`). -/
theorem dilation_committed_strictly_beats_uncommitted :
    ∃ π : Fin 2 → Fin 3 → ℚ, StochasticKernel π ∧
      strategyLowerValue dilationU dilationP dilationE (fun _ => 2) <
        randomisedPolicyLowerValue dilationU dilationP dilationE π := by
  obtain ⟨π, hπ, hge⟩ := dilation_committed_ge_actNow
  refine ⟨π, hπ, ?_⟩
  have h1 := dilation_robust_evsi_negative.1
  have h4 := dilation_robust_evsi_negative.2.2.2.1
  linarith

end DecisionAnalysisProofs
