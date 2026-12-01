import DecisionAnalysisProofs.Finite.Garbling
import DecisionAnalysisProofs.Finite.Alternative
import DecisionAnalysisProofs.Finite.Farkas
import DecisionAnalysisProofs.Theory.FiniteKernels

/-!
# SA-PASS shadow module: Blackwell's theorem, garbling preorder, and Farkas/Ville duality

Claim `da.blackwell-garbling`, from `Garbling.lean`, `Alternative.lean`, `Farkas.lean`, and
`Theory/FiniteKernels.lean`. Splits Blackwell's equivalence into four atomic shadows:
the garbling preorder and `FiniteKernels` alignment, the easy direction, the converse
separating-witness characterisation, and the two-sided Blackwell theorem with its Ville/Farkas
foundation.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.BlackwellGarbling

open Finset DecisionAnalysisProofs FiniteKernelsProofs.Finite

abbrev Candidate : Prop :=
  ((∀ {Θ Z Z' Z'' K : Type} [Fintype Θ] [Fintype Z] [DecidableEq Z] [Fintype Z'] [Fintype Z'']
        [Field K] [LinearOrder K] [IsStrictOrderedRing K]
        (e : Θ → Z → K) (e' : Θ → Z' → K) (e'' : Θ → Z'' → K),
        IsGarblingOf e e ∧
        (IsGarblingOf e'' e' → IsGarblingOf e' e → IsGarblingOf e'' e)) ∧
   (∀ {Θ Z Z' : Type} [Fintype Θ] [Fintype Z] [Fintype Z']
        (e' : Kernel Θ Z') (e : Kernel Θ Z),
        IsGarblingOf e' e ↔ ∃ g : Kernel Z Z', Kernel.Stochastic g ∧ e' = Kernel.comp e g)) ∧
  (∀ {A Θ Z Z' K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z] [Fintype Z']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (u : A → Θ → K) (p : Θ → K) (e' : Θ → Z' → K) (e : Θ → Z → K),
      IsGarblingOf e' e →
      valueWithInformation u p e' ≤ valueWithInformation u p e ∧ evsi u p e' ≤ evsi u p e) ∧
  (∀ {Θ Z Z' K : Type} [Fintype Θ] [Fintype Z] [Fintype Z'] [Nonempty Z']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (e : Θ → Z → K) (e' : Θ → Z' → K) (p : Θ → K),
      (∀ θ, 0 < p θ) →
      ((∀ u : Z' → Θ → K, valueWithInformation u p e' ≤ valueWithInformation u p e) →
        IsGarblingOf e' e) ∧
      (¬ IsGarblingOf e' e ↔
        ∃ u : Z' → Θ → K, valueWithInformation u p e < valueWithInformation u p e')) ∧
  ((∀ {Θ Z Z' K : Type} [Fintype Θ] [Nonempty Θ] [Fintype Z] [Fintype Z'] [Nonempty Z']
        [Field K] [LinearOrder K] [IsStrictOrderedRing K]
        (e : Θ → Z → K) (e' : Θ → Z' → K),
        IsGarblingOf e' e ↔
          ∀ (B : Type) [Fintype B] [Nonempty B] (u : B → Θ → K) (p : Θ → K),
            NonnegPrior p → NormalisedPrior p →
              valueWithInformation u p e' ≤ valueWithInformation u p e) ∧
   (∀ {R C K : Type} [Fintype R] [Fintype C] [Nonempty C]
        [Field K] [LinearOrder K] [IsStrictOrderedRing K]
        (M : R → C → K),
        (∃ x : R → K, (∀ i, 0 ≤ x i) ∧ ∑ i, x i = 1 ∧ ∀ j, 0 < ∑ i, x i * M i j) ∨
        (∃ y : C → K, (∀ j, 0 ≤ y j) ∧ ∑ j, y j = 1 ∧ ∀ i, ∑ j, M i j * y j ≤ 0)))

/-- Garbling is a preorder and matches `FiniteKernelsProofs.Finite.Kernel.comp` over `ℝ`. -/
abbrev Shadow1 : Prop :=
  (∀ {Θ Z Z' Z'' K : Type} [Fintype Θ] [Fintype Z] [DecidableEq Z] [Fintype Z'] [Fintype Z'']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (e : Θ → Z → K) (e' : Θ → Z' → K) (e'' : Θ → Z'' → K),
      IsGarblingOf e e ∧
      (IsGarblingOf e'' e' → IsGarblingOf e' e → IsGarblingOf e'' e)) ∧
  (∀ {Θ Z Z' : Type} [Fintype Θ] [Fintype Z] [Fintype Z']
      (e' : Kernel Θ Z') (e : Kernel Θ Z),
      IsGarblingOf e' e ↔ ∃ g : Kernel Z Z', Kernel.Stochastic g ∧ e' = Kernel.comp e g)

/-- Blackwell easy direction: garbling never raises `valueWithInformation` or `evsi`. -/
abbrev Shadow2 : Prop :=
  ∀ {A Θ Z Z' K : Type} [Fintype A] [Nonempty A] [Fintype Θ] [Fintype Z] [Fintype Z']
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (u : A → Θ → K) (p : Θ → K) (e' : Θ → Z' → K) (e : Θ → Z → K),
    IsGarblingOf e' e →
    valueWithInformation u p e' ≤ valueWithInformation u p e ∧ evsi u p e' ≤ evsi u p e

/-- Blackwell converse and separating-witness completeness under any full-support prior. -/
abbrev Shadow3 : Prop :=
  ∀ {Θ Z Z' K : Type} [Fintype Θ] [Fintype Z] [Fintype Z'] [Nonempty Z']
    [Field K] [LinearOrder K] [IsStrictOrderedRing K]
    (e : Θ → Z → K) (e' : Θ → Z' → K) (p : Θ → K),
    (∀ θ, 0 < p θ) →
    ((∀ u : Z' → Θ → K, valueWithInformation u p e' ≤ valueWithInformation u p e) →
      IsGarblingOf e' e) ∧
    (¬ IsGarblingOf e' e ↔
      ∃ u : Z' → Θ → K, valueWithInformation u p e < valueWithInformation u p e')

/-- Full two-sided Blackwell theorem over probability priors and its Ville matrix-game foundation. -/
abbrev Shadow4 : Prop :=
  (∀ {Θ Z Z' K : Type} [Fintype Θ] [Nonempty Θ] [Fintype Z] [Fintype Z'] [Nonempty Z']
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (e : Θ → Z → K) (e' : Θ → Z' → K),
      IsGarblingOf e' e ↔
        ∀ (B : Type) [Fintype B] [Nonempty B] (u : B → Θ → K) (p : Θ → K),
          NonnegPrior p → NormalisedPrior p →
            valueWithInformation u p e' ≤ valueWithInformation u p e) ∧
  (∀ {R C K : Type} [Fintype R] [Fintype C] [Nonempty C]
      [Field K] [LinearOrder K] [IsStrictOrderedRing K]
      (M : R → C → K),
      (∃ x : R → K, (∀ i, 0 ≤ x i) ∧ ∑ i, x i = 1 ∧ ∀ j, 0 < ∑ i, x i * M i j) ∨
      (∃ y : C → K, (∀ j, 0 ≤ y j) ∧ ∑ j, y j = 1 ∧ ∀ i, ∑ j, M i j * y j ≤ 0))

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `Garbling.lean`, `Alternative.lean`, `Farkas.lean`, and `FiniteKernels.lean`. -/
theorem anchor : Candidate := by
  refine ⟨⟨?_, ?_⟩, ?_, ?_, ⟨?_, ?_⟩⟩
  · intro Θ Z Z' Z'' K _ _ _ _ _ _ _ _ e e' e''
    exact ⟨IsGarblingOf.refl e, fun h2 h1 => IsGarblingOf.trans h2 h1⟩
  · intro Θ Z Z' _ _ _ e' e
    exact isGarblingOf_iff_exists_comp e' e
  · intro A Θ Z Z' K _ _ _ _ _ _ _ _ u p e' e hg
    exact ⟨hg.valueWithInformation_le u p, hg.evsi_le u p⟩
  · intro Θ Z Z' K _ _ _ _ _ _ _ e e' p hp
    exact ⟨fun h => isGarblingOf_of_forall_valueWithInformation_le hp h,
      not_isGarblingOf_iff_exists_separating e e' hp⟩
  · intro Θ Z Z' K _ _ _ _ _ _ _ _ e e'
    exact isGarblingOf_iff_forall_valueWithInformation_le e e'
  · intro R C K _ _ _ _ _ _ M
    exact exists_mixed_pos_or_exists_mixed_nonpos M

end DecisionAnalysisProofs.Shadows.BlackwellGarbling
