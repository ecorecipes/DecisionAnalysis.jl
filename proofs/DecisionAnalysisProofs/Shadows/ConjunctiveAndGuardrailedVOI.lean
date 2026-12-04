import DecisionAnalysisProofs.Finite.ConjunctiveVOI
import DecisionAnalysisProofs.Finite.GuardrailedVOI
import DecisionAnalysisProofs.Certificate.Track3

/-!
# SA-PASS shadow module: Conjunctive multi-experiment VOI, guardrailed VOI, and VOI certificates

Claim `da.conjunctive-guardrailed-voi`, from `Finite/ConjunctiveVOI.lean`,
`Finite/GuardrailedVOI.lean`, and `Certificate/Track3.lean`. Separates conjunctive product
experiments & XOR superadditivity, posterior-wise & ex-ante guardrailed VOI bounds
(plus sharpness of the `c = 1` condition), soundness of `"voi-certificate/1"`, and
soundness of `"robust-voi-certificate/1"`.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.ConjunctiveAndGuardrailedVOI

open Finset DecisionAnalysisProofs DecisionAnalysisProofs.Certificate

/-- Joint product experiments are stochastic, dominate both marginals, are bounded by EVPI,
and admit a constructive superadditive witness with zero individual EVSIs and positive joint EVSI. -/
abbrev Shadow1 : Prop :=
  (∀ {A Θ Z₁ Z₂ K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [DecidableEq Θ]
      [Fintype Z₁] [Fintype Z₂] [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (p : Θ → K) (e₁ : Θ → Z₁ → K) (e₂ : Θ → Z₂ → K),
      StochasticKernel e₁ → StochasticKernel e₂ →
      StochasticKernel (jointExperiment e₁ e₂) ∧
      evsi u p e₁ ≤ evsi u p (jointExperiment e₁ e₂) ∧
      evsi u p e₂ ≤ evsi u p (jointExperiment e₁ e₂) ∧
      (NonnegPrior p → evsi u p (jointExperiment e₁ e₂) ≤ evpi u p)) ∧
  (∃ (u : Fin 2 → Fin 4 → ℚ) (p : Fin 4 → ℚ) (e₁ e₂ : Fin 4 → Fin 2 → ℚ),
      NonnegPrior p ∧ NormalisedPrior p ∧
      StochasticKernel e₁ ∧ StochasticKernel e₂ ∧
      evsi u p e₁ = 0 ∧ evsi u p e₂ = 0 ∧
      0 < evsi u p (jointExperiment e₁ e₂))

/-- Guardrailed VOI satisfies `0 ≤ guardrailed_evsi ≤ guardrailed_evpi` on state-wise feasible
sure-guardrail problems, satisfies ex-ante `0 ≤ EVSI ≤ EVPI` at arbitrary confidence `c`, and
exhibits negative posterior-wise `guardrailed_evpi` at interior confidence `c = 1/2`. -/
abbrev Shadow2 : Prop :=
  (∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [DecidableEq Θ] [Fintype Z]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K] {m : ℕ}
      (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K)
      (r : Fin m → A → Θ → K) (τ : Fin m → K) (v₀ : K)
      (μ₀ : A → K) (μ_z : Z → A → K) (μ_pi : Θ → A → K),
      NonnegPrior p → NormalisedPrior p → StochasticKernel e →
      (GuardrailFeasible (guardrailSatMatrix r τ p) (fun _ => 1) μ₀ →
        (∀ θ, 0 < p θ →
          IsGuardrailOptimal u (diracPrior θ) (guardrailSatMatrix r τ (diracPrior θ))
            (fun _ => 1) (μ_pi θ)) →
        0 ≤ (∑ θ, p θ * mixedExpectedUtility u (diracPrior θ) (μ_pi θ)) -
          mixedExpectedUtility u p μ₀) ∧
      ((∀ z, 0 < signalProbability p e z →
          GuardrailFeasible (guardrailSatMatrix r τ (posterior p e z)) (fun _ => 1) (μ_z z)) →
        (∀ θ, 0 < p θ →
          IsGuardrailOptimal u (diracPrior θ) (guardrailSatMatrix r τ (diracPrior θ))
            (fun _ => 1) (μ_pi θ)) →
        (∑ z, signalProbability p e z * mixedExpectedUtility u (posterior p e z) (μ_z z)) - v₀ ≤
          (∑ θ, p θ * mixedExpectedUtility u (diracPrior θ) (μ_pi θ)) - v₀)) ∧
  (∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K] {m : ℕ}
      (u : A → Θ → K) (p : Θ → K) (e : Θ → Z → K)
      (r : Fin m → A → Θ → K) (τ c : Fin m → K) (v₀ : K)
      (μ₀ : A → K) (σ : Z → A → K) (ν_opt : Θ → A → K),
      StochasticKernel e →
      (∀ ν, ExAnteStateFeasible r τ c p ν →
        exAnteStateValue u p ν ≤ exAnteStateValue u p ν_opt) →
      (GuardrailFeasible (guardrailSatMatrix r τ p) c μ₀ →
        0 ≤ exAnteStateValue u p ν_opt - mixedExpectedUtility u p μ₀) ∧
      (ExAnteSignalFeasible r τ c p e σ →
        exAnteSignalValue u p e σ - v₀ ≤ exAnteStateValue u p ν_opt - v₀)) ∧
  (IsGuardrailOptimal poolU poolP (guardrailSatMatrix poolR poolTau poolP) poolConf poolPriorMu ∧
    (∀ θ, IsGuardrailOptimal poolU (diracPrior θ)
      (guardrailSatMatrix poolR poolTau (diracPrior θ)) poolConf (poolStateMu θ)) ∧
    (∑ θ, poolP θ * mixedExpectedUtility poolU (diracPrior θ) (poolStateMu θ)) -
      mixedExpectedUtility poolU poolP poolPriorMu = -(5 / 2))

/-- Soundness of `"voi-certificate/1"` for exact rational EVPI, optional EVPPI, EVSI/ENBS,
and optional conjunctive superadditivity witnesses. -/
abbrev Shadow3 : Prop :=
  ∀ (raw : RawVOI), checkVOI raw = true →
    NonnegPrior raw.p ∧ NormalisedPrior raw.p ∧
    raw.actNowValue = DecisionAnalysisProofs.actNowValue raw.u raw.p ∧
    raw.evpi = DecisionAnalysisProofs.evpi raw.u raw.p ∧
    0 ≤ raw.evpi ∧
    (∀ L1 L2 e1v e2v ejv syn sup,
      raw.jointLikelihood1 = some L1 → raw.jointLikelihood2 = some L2 →
      raw.jointEvsi1 = some e1v → raw.jointEvsi2 = some e2v →
      raw.jointEvsi = some ejv → raw.jointSynergy = some syn → raw.superadditive = some sup →
      e1v ≤ ejv ∧ e2v ≤ ejv ∧ ejv ≤ raw.evpi ∧ (sup = true → 0 < syn))

/-- Soundness of `"robust-voi-certificate/1"` certifying both endpoints of the credal EVPI
envelope over the entire convex hull via concavity and minimax-regret LP duality. -/
abbrev Shadow4 : Prop :=
  ∀ (raw : RawRobustVOI), checkRobustVOI raw = true →
    (∀ k, NonnegPrior (raw.P k) ∧ NormalisedPrior (raw.P k)) ∧
    0 ≤ raw.lower ∧ raw.lower ≤ raw.upper ∧
    DecisionAnalysisProofs.evpi raw.u (mixture raw.lam raw.P) = raw.upper ∧
    (∀ w : Fin (raw.priors.tail.length + 1) → ℚ,
      (∀ k, 0 ≤ w k) → ∑ k, w k = 1 →
      raw.lower ≤ DecisionAnalysisProofs.evpi raw.u (mixture w raw.P) ∧
      DecisionAnalysisProofs.evpi raw.u (mixture w raw.P) ≤ raw.upper)

abbrev Candidate : Prop := Shadow1 ∧ Shadow2 ∧ Shadow3 ∧ Shadow4

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `ConjunctiveVOI.lean`, `GuardrailedVOI.lean`, and `Certificate/Track3.lean`
prove `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · refine ⟨?_, conjunctive_superadditivity_exists⟩
    intro A Θ Z₁ Z₂ K _ _ _ _ _ _ _ _ _ u p e₁ e₂ h₁ h₂
    exact ⟨jointExperiment_stochastic h₁ h₂,
      jointExperiment_evsi_ge_left u p h₂.2,
      jointExperiment_evsi_ge_right u p h₁.2,
      fun hp => jointExperiment_evsi_le_evpi u hp h₁ h₂⟩
  · refine ⟨?_, ?_, expost_guardrailed_evpi_neg_witness⟩
    · intro A Θ Z K _ _ _ _ _ _ _ _ m u p e r τ v₀ μ₀ μ_z μ_pi hp0 hp1 he
      exact ⟨fun hμ₀ hpi => guardrailed_evpi_nonneg u hp0 hp1 hμ₀ hpi,
        fun hz hpi => guardrailed_evsi_le_evpi u hp0 he v₀ hz hpi⟩
    · intro A Θ Z K _ _ _ _ _ _ _ m u p e r τ c v₀ μ₀ σ ν_opt he hopt
      exact ⟨fun hμ₀ => exAnte_guardrailed_evpi_nonneg u p hμ₀ hopt,
        fun hσ => exAnte_guardrailed_evsi_le_evpi u p he v₀ hσ hopt⟩
  · intro raw hok
    obtain ⟨hp0, hp1, hv0, hevpi, hnn, -, -, hjoint⟩ := RawVOI.accepts_sound hok
    refine ⟨hp0, hp1, hv0, hevpi, hnn, ?_⟩
    intro L1 L2 e1v e2v ejv syn sup hL1 hL2 he1 he2 hej hsyn hsup
    obtain ⟨-, -, -, -, -, hle1, hle2, hlepi, -, hsup'⟩ :=
      hjoint L1 L2 e1v e2v ejv syn sup hL1 hL2 he1 he2 hej hsyn hsup
    exact ⟨hle1, hle2, hlepi, hsup'⟩
  · intro raw hok
    obtain ⟨hP, hlow, hlu, -, -, hup, hbound⟩ := RawRobustVOI.accepts_sound hok
    exact ⟨hP, hlow, hlu, hup, hbound⟩

end DecisionAnalysisProofs.Shadows.ConjunctiveAndGuardrailedVOI
