import DecisionAnalysisProofs.Finite.Dilation
import DecisionAnalysisProofs.Finite.Commitment

/-!
# SA-PASS shadow module: Dilation (negative robust EVSI) vs. ex ante commitment

Claim `da.dilation-and-commitment`, from `Dilation.lean` and `Commitment.lean`.
Decomposes T13 and T13b into three independent shadows: negative robust EVSI under
uncommitted Γ-maximin updating, restoration of Blackwell monotonicity and nonnegative value
under ex ante commitment to randomised policies, and strict separation on the dilation instance.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.DilationAndCommitment

open DecisionAnalysisProofs

abbrev Candidate : Prop :=
  (gammaMaximinValue dilationU dilationP = 1/10 ∧
    (∀ i z, 0 < signalProbability (dilationP i) dilationE z) ∧
    (∀ z, updatedLowerUtility dilationU dilationP dilationE z 0 = -1 ∧
      updatedLowerUtility dilationU dilationP dilationE z 1 = -1 ∧
      updatedLowerUtility dilationU dilationP dilationE z 2 = 0) ∧
    strategyLowerValue dilationU dilationP dilationE (fun _ => 2) = 0 ∧
    (∀ i, evsi dilationU (dilationP i) dilationE = 11/10)) ∧
  (∀ {A Θ I Z Z' K : Type} [Fintype A] [Nonempty A] [DecidableEq A] [Fintype Θ]
      [Fintype I] [Nonempty I] [Fintype Z] [Fintype Z']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (P : I → Θ → K) (e : Θ → Z → K) (e' : Θ → Z' → K),
      (IsGarblingOf e' e → ∀ π' : Z' → A → K, StochasticKernel π' →
        ∃ π : Z → A → K, StochasticKernel π ∧
          randomisedPolicyLowerValue u P e π = randomisedPolicyLowerValue u P e' π') ∧
      (NormalisedKernel e →
        ∃ π : Z → A → K, StochasticKernel π ∧
          gammaMaximinValue u P ≤ randomisedPolicyLowerValue u P e π)) ∧
  (∃ π : Fin 2 → Fin 3 → ℚ, StochasticKernel π ∧
    gammaMaximinValue dilationU dilationP ≤
      randomisedPolicyLowerValue dilationU dilationP dilationE π ∧
    strategyLowerValue dilationU dilationP dilationE (fun _ => 2) <
      randomisedPolicyLowerValue dilationU dilationP dilationE π)

/-- T13: Uncommitted posterior Γ-maximin yields value `0 < 1/10` on the dilation instance despite positive per-prior EVSI (`11/10`). -/
abbrev Shadow1 : Prop :=
  gammaMaximinValue dilationU dilationP = 1/10 ∧
  (∀ i z, 0 < signalProbability (dilationP i) dilationE z) ∧
  (∀ z, updatedLowerUtility dilationU dilationP dilationE z 0 = -1 ∧
    updatedLowerUtility dilationU dilationP dilationE z 1 = -1 ∧
    updatedLowerUtility dilationU dilationP dilationE z 2 = 0) ∧
  strategyLowerValue dilationU dilationP dilationE (fun _ => 2) = 0 ∧
  (∀ i, evsi dilationU (dilationP i) dilationE = 11/10)

/-- T13b: Ex ante commitment to randomised policies restores Blackwell lifting and nonnegativity relative to `gammaMaximinValue`. -/
abbrev Shadow2 : Prop :=
  ∀ {A Θ I Z Z' K : Type} [Fintype A] [Nonempty A] [DecidableEq A] [Fintype Θ]
    [Fintype I] [Nonempty I] [Fintype Z] [Fintype Z']
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (P : I → Θ → K) (e : Θ → Z → K) (e' : Θ → Z' → K),
    (IsGarblingOf e' e → ∀ π' : Z' → A → K, StochasticKernel π' →
      ∃ π : Z → A → K, StochasticKernel π ∧
        randomisedPolicyLowerValue u P e π = randomisedPolicyLowerValue u P e' π') ∧
    (NormalisedKernel e →
      ∃ π : Z → A → K, StochasticKernel π ∧
        gammaMaximinValue u P ≤ randomisedPolicyLowerValue u P e π)

/-- Strict separation on the dilation instance: a committed policy beats both `gammaMaximinValue` and uncommitted updating (`0`). -/
abbrev Shadow3 : Prop :=
  ∃ π : Fin 2 → Fin 3 → ℚ, StochasticKernel π ∧
    gammaMaximinValue dilationU dilationP ≤
      randomisedPolicyLowerValue dilationU dilationP dilationE π ∧
    strategyLowerValue dilationU dilationP dilationE (fun _ => 2) <
      randomisedPolicyLowerValue dilationU dilationP dilationE π

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Candidate :=
  fun s1 s2 s3 => ⟨s1, s2, s3⟩

/-- SA-PASS anchor: `Dilation.lean` and `Commitment.lean`. -/
theorem anchor : Candidate := by
  refine ⟨dilation_robust_evsi_negative, ?_, ?_⟩
  · intro A Θ I Z Z' K _ _ _ _ _ _ _ _ _ _ _ u P e e'
    exact ⟨fun hg _ hπ' => exists_lifted_policy_eq_of_garbling u P hg hπ',
      fun he => exists_committed_policy_ge_actNow u P he⟩
  · obtain ⟨π, hπ, hge⟩ := dilation_committed_ge_actNow
    have hact := dilation_robust_evsi_negative.1
    have hunc := dilation_robust_evsi_negative.2.2.2.1
    exact ⟨π, hπ, hge, by linarith⟩

end DecisionAnalysisProofs.Shadows.DilationAndCommitment
