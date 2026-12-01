import DecisionAnalysisProofs.Finite.Adaptive
import DecisionAnalysisProofs.Finite.AdaptiveDynamic
import DecisionAnalysisProofs.Finite.AdaptiveTimeVarying
import DecisionAnalysisProofs.Finite.ValueVectors

/-!
# SA-PASS shadow module: Sequential adaptive management, belief homogeneity, and alpha-vectors

Claim `da.adaptive-pomdp-vectors`, from `Adaptive.lean`, `AdaptiveDynamic.lean`,
`AdaptiveTimeVarying.lean`, and `ValueVectors.lean`.
Decomposes finite-horizon POMDP adaptive management into four independent shadows: fixed-state
no-learning/passive/active/perfect hierarchy, moving-state time-varying hierarchy and stationary
reduction, degree-1 positive homogeneity of unnormalised beliefs, and exact piecewise-linear
alpha-vector representation with point-based lower and upper bounds.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.AdaptiveManagementAndVectors

open Finset DecisionAnalysisProofs

abbrev Candidate : Prop :=
  (∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (e : A → Θ → Z → K) (δ : K) (n : ℕ) (w : Θ → K),
      0 ≤ δ → (∀ a, NormalisedKernel (e a)) → (∀ a, NonnegKernel (e a)) →
      (∃ π, ∀ m v, policyValue u e δ π m v = adaptiveValue u e δ m v) ∧
      (∀ π, policyValue u e δ π n w ≤ adaptiveValue u e δ n w) ∧
      (∀ π, (∀ m v, IsBayes u v (π m v)) →
        horizonWeight δ n * actNowValue u w ≤ policyValue u e δ π n w) ∧
      horizonWeight δ n * actNowValue u w ≤ adaptiveValue u e δ n w ∧
      (NonnegPrior w → adaptiveValue u e δ n w ≤ horizonWeight δ n * perfectValue u w)) ∧
  (∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : ℕ → A → Θ → K) (k : ℕ → A → Z → Θ → Θ → K) (δ : K) (n : ℕ) (w : Θ → K),
      0 ≤ δ →
      (∃ π, ∀ m v, tvDynamicPolicyValue u k δ π m v = tvDynamicValue u k δ m v) ∧
      (∀ π, tvDynamicPolicyValue u k δ π n w ≤ tvDynamicValue u k δ n w) ∧
      tvOpenLoopValue u k δ n w ≤ tvDynamicValue u k δ n w ∧
      ((∀ m a z θ θ', 0 ≤ k m a z θ θ') → NonnegPrior w →
        tvDynamicValue u k δ n w ≤ ∑ θ, w θ * tvObservedValue u k δ n θ) ∧
      (∀ (u₀ : A → Θ → K) (k₀ : A → Z → Θ → Θ → K),
        tvDynamicValue (fun _ => u₀) (fun _ => k₀) δ n w = dynamicValue u₀ k₀ δ n w ∧
        tvOpenLoopValue (fun _ => u₀) (fun _ => k₀) δ n w = openLoopValue u₀ k₀ δ n w)) ∧
  (∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : ℕ → A → Θ → K) (k : ℕ → A → Z → Θ → Θ → K) (δ : K) (n : ℕ) (w : Θ → K) (c total : K),
      (0 ≤ c →
        tvDynamicValue u k δ n (fun θ => c * w θ) = c * tvDynamicValue u k δ n w ∧
        tvOpenLoopValue u k δ n (fun θ => c * w θ) = c * tvOpenLoopValue u k δ n w) ∧
      (0 < total →
        tvDynamicValue u k δ n w = total * tvDynamicValue u k δ n (fun θ => w θ / total)) ∧
      tvDynamicValue u k δ n (fun _ => 0) = 0) ∧
  (∀ {A Θ Z J K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z] [Fintype J]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (k : A → Z → Θ → Θ → K) (δ : K) (n : ℕ),
      0 ≤ δ →
      (∃ (ι : Type) (_ : Fintype ι) (_ : Nonempty ι) (α : ι → Θ → K),
        ∀ w, dynamicValue u k δ n w = maxOver fun i => ∑ θ, w θ * α i θ) ∧
      (∀ (c : J → K) (v : J → Θ → K), (∀ j, 0 ≤ c j) →
        dynamicValue u k δ n (fun θ => ∑ j, c j * v j θ) ≤
          ∑ j, c j * dynamicValue u k δ n (v j)) ∧
      (∀ (U : (Θ → K) → K) (w : Θ → K), (∀ v, dynamicValue u k δ n v ≤ U v) →
        dynamicValue u k δ (n + 1) w ≤
          maxOver fun a => expectedUtility u w a + δ * ∑ z, U (stepWeights k w a z)))

/-- Fixed-state adaptive management: optimal policy attainment and `no_learning ≤ passive ≤ active ≤ perfect`. -/
abbrev Shadow1 : Prop :=
  ∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (e : A → Θ → Z → K) (δ : K) (n : ℕ) (w : Θ → K),
    0 ≤ δ → (∀ a, NormalisedKernel (e a)) → (∀ a, NonnegKernel (e a)) →
    (∃ π, ∀ m v, policyValue u e δ π m v = adaptiveValue u e δ m v) ∧
    (∀ π, policyValue u e δ π n w ≤ adaptiveValue u e δ n w) ∧
    (∀ π, (∀ m v, IsBayes u v (π m v)) →
      horizonWeight δ n * actNowValue u w ≤ policyValue u e δ π n w) ∧
    horizonWeight δ n * actNowValue u w ≤ adaptiveValue u e δ n w ∧
    (NonnegPrior w → adaptiveValue u e δ n w ≤ horizonWeight δ n * perfectValue u w)

/-- Time-varying moving-state POMDP hierarchy (`openLoop ≤ policy ≤ active ≤ observed`) and reduction to stationary dynamics. -/
abbrev Shadow2 : Prop :=
  ∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : ℕ → A → Θ → K) (k : ℕ → A → Z → Θ → Θ → K) (δ : K) (n : ℕ) (w : Θ → K),
    0 ≤ δ →
    (∃ π, ∀ m v, tvDynamicPolicyValue u k δ π m v = tvDynamicValue u k δ m v) ∧
    (∀ π, tvDynamicPolicyValue u k δ π n w ≤ tvDynamicValue u k δ n w) ∧
    tvOpenLoopValue u k δ n w ≤ tvDynamicValue u k δ n w ∧
    ((∀ m a z θ θ', 0 ≤ k m a z θ θ') → NonnegPrior w →
      tvDynamicValue u k δ n w ≤ ∑ θ, w θ * tvObservedValue u k δ n θ) ∧
    (∀ (u₀ : A → Θ → K) (k₀ : A → Z → Θ → Θ → K),
      tvDynamicValue (fun _ => u₀) (fun _ => k₀) δ n w = dynamicValue u₀ k₀ δ n w ∧
      tvOpenLoopValue (fun _ => u₀) (fun _ => k₀) δ n w = openLoopValue u₀ k₀ δ n w)

/-- Positive homogeneity of degree 1 in belief weights, justifying exact memoised belief normalisation. -/
abbrev Shadow3 : Prop :=
  ∀ {A Θ Z K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : ℕ → A → Θ → K) (k : ℕ → A → Z → Θ → Θ → K) (δ : K) (n : ℕ) (w : Θ → K) (c total : K),
    (0 ≤ c →
      tvDynamicValue u k δ n (fun θ => c * w θ) = c * tvDynamicValue u k δ n w ∧
      tvOpenLoopValue u k δ n (fun θ => c * w θ) = c * tvOpenLoopValue u k δ n w) ∧
    (0 < total →
      tvDynamicValue u k δ n w = total * tvDynamicValue u k δ n (fun θ => w θ / total)) ∧
    tvDynamicValue u k δ n (fun _ => 0) = 0

/-- Exact finite alpha-vector upper-envelope representation, sublinearity in weights, and upper-bound Bellman backup. -/
abbrev Shadow4 : Prop :=
  ∀ {A Θ Z J K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z] [Fintype J]
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (k : A → Z → Θ → Θ → K) (δ : K) (n : ℕ),
    0 ≤ δ →
    (∃ (ι : Type) (_ : Fintype ι) (_ : Nonempty ι) (α : ι → Θ → K),
      ∀ w, dynamicValue u k δ n w = maxOver fun i => ∑ θ, w θ * α i θ) ∧
    (∀ (c : J → K) (v : J → Θ → K), (∀ j, 0 ≤ c j) →
      dynamicValue u k δ n (fun θ => ∑ j, c j * v j θ) ≤
        ∑ j, c j * dynamicValue u k δ n (v j)) ∧
    (∀ (U : (Θ → K) → K) (w : Θ → K), (∀ v, dynamicValue u k δ n v ≤ U v) →
      dynamicValue u k δ (n + 1) w ≤
        maxOver fun a => expectedUtility u w a + δ * ∑ z, U (stepWeights k w a z))

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `Adaptive.lean`, `AdaptiveDynamic.lean`, `AdaptiveTimeVarying.lean`, and `ValueVectors.lean`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro A Θ Z K _ _ _ _ _ _ _ u e δ n w hδ he hn
    exact ⟨exists_policyValue_eq_adaptiveValue u e δ,
      fun π => policyValue_le_adaptiveValue u e hδ π n w,
      fun _ hπ => horizonWeight_mul_actNowValue_le_policyValue u he hδ hπ n w,
      horizonWeight_mul_actNowValue_le_adaptiveValue u he hδ n w,
      fun hw => adaptiveValue_le_horizonWeight_mul_perfectValue u he hn hδ n hw⟩
  · intro A Θ Z K _ _ _ _ _ _ _ u k δ n w hδ
    exact ⟨exists_tvDynamicPolicyValue_eq_tvDynamicValue u k δ,
      fun π => tvDynamicPolicyValue_le_tvDynamicValue u k hδ π n w,
      tvOpenLoopValue_le_tvDynamicValue u k hδ n w,
      fun hk hw => tvDynamicValue_le_sum_tvObservedValue u hk hδ n hw,
      fun u₀ k₀ => ⟨tvDynamicValue_const_eq_dynamicValue u₀ k₀ δ n w,
        tvOpenLoopValue_const_eq_openLoopValue u₀ k₀ δ n w⟩⟩
  · intro A Θ Z K _ _ _ _ _ _ _ u k δ n w c total
    exact ⟨fun hc => ⟨tvDynamicValue_smul u k δ n hc w, tvOpenLoopValue_smul u k δ n hc w⟩,
      fun ht => tvDynamicValue_eq_total_mul_normalised u k δ n w ht,
      tvDynamicValue_zero u k δ n⟩
  · intro A Θ Z J K _ _ _ _ _ _ _ _ u k δ n hδ
    exact ⟨exists_vectors_dynamicValue u k hδ n,
      fun _ v hc => dynamicValue_weighted_sum_le u k hδ n hc v,
      fun U w hU => dynamicValue_succ_le_of_upper u k hδ n U hU w⟩

end DecisionAnalysisProofs.Shadows.AdaptiveManagementAndVectors
