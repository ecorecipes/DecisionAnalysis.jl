import DecisionAnalysisProofs.Certificate.Check
import DecisionAnalysisProofs.Certificate.Witness
import DecisionAnalysisProofs.Certificate.Refutation
import DecisionAnalysisProofs.Certificate.Track3
import DecisionAnalysisProofs.Finite.Examples

/-!
# SA-PASS shadow module: Soundness of all 8 certificate checkers and worked-example ground truth

Claim `da.certificate-soundness`, from `Certificate/Check.lean`, `Certificate/Witness.lean`,
`Certificate/Refutation.lean`, `Certificate/Track3.lean`, and `Finite/Examples.lean`.
Splits verification into four atomic shadows: core decision certificate soundness, positive and
negative LP witness soundness (garbling and E-admissibility), Track 3 certificate soundness
(redundant generator, stochastic dominance, info-gap), and exact rational worked examples.
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Shadows.CertificateSoundness

open Finset DecisionAnalysisProofs DecisionAnalysisProofs.Certificate DecisionAnalysisProofs.Examples

abbrev Candidate : Prop :=
  (∀ r : Raw, check r = true →
    ∃ I : Instance, r.instance? = some I ∧ Certified I r.likelihood r.claims) ∧
  ((∀ r : RawGarbling, checkGarbling r = true →
      IsGarblingOf r.e' r.e ∧ StochasticKernel r.e' ∧
        ∀ (n : ℕ) (u : Fin (n + 1) → Fin r.nStates → ℚ) (p : Fin r.nStates → ℚ),
          valueWithInformation u p r.e' ≤ valueWithInformation u p r.e) ∧
   (∀ r : RawEAdmissible, checkEAdmissible r = true →
      ∃ ha : r.action < r.payoff.length,
        IsEAdmissible r.u r.P ⟨r.action, ha⟩ ∧ IsMaximal r.u r.P ⟨r.action, ha⟩) ∧
   (∀ r : RawNotEAdmissible, checkNotEAdmissible r = true →
      ∃ ha : r.action < r.mixedAction.length, ¬ IsEAdmissible r.u r.P ⟨r.action, ha⟩) ∧
   (∀ r : RawNotGarbling, checkNotGarbling r = true →
      ¬ IsGarblingOf r.e' r.e ∧ StochasticKernel r.e ∧ StochasticKernel r.e' ∧
        NonnegPrior r.p ∧ NormalisedPrior r.p ∧
        valueWithInformation r.u r.p r.e < valueWithInformation r.u r.p r.e')) ∧
  ((∀ r : RawRedundantGenerator, checkRedundantGenerator r = true →
      ∃ hk : r.generator < r.priors.length,
        IsRedundantGenerator r.P ⟨r.generator, hk⟩ ∧
        Nonempty { i : Fin r.priors.length // i ≠ ⟨r.generator, hk⟩ }) ∧
   (∀ r : RawStochasticDominance, checkStochasticDominance r = true →
      (r.order = 1 ∨ r.order = 2) ∧ NonnegPrior r.p ∧ NormalisedPrior r.p ∧
        (r.order = 1 →
          (∀ a : Fin r.payoff.length, a.1 ∈ r.undominated ↔ IsFSDUndominated r.u r.p a) ∧
          (∀ a : Fin r.payoff.length, ¬ IsFSDUndominated r.u r.p a →
            ∃ p ∈ r.dominatedBy, p.1 = a.1 ∧
              ∃ hb : p.2 < r.payoff.length, StrictFSD (r.u ⟨p.2, hb⟩) r.p (r.u a) r.p)) ∧
        (r.order = 2 →
          (∀ a : Fin r.payoff.length, a.1 ∈ r.undominated ↔ IsSSDUndominated r.u r.p a) ∧
          (∀ a : Fin r.payoff.length, ¬ IsSSDUndominated r.u r.p a →
            ∃ p ∈ r.dominatedBy, p.1 = a.1 ∧
              ∃ hb : p.2 < r.payoff.length, StrictSSD (r.u ⟨p.2, hb⟩) r.p (r.u a) r.p))) ∧
   (∀ r : RawInfoGap, checkInfoGap r = true →
      0 ≤ r.horizon ∧ r.horizon ≤ 1 ∧ NonnegPrior r.p₀ ∧ NormalisedPrior r.p₀ ∧
        GuaranteedAt r.q r.p₀ r.requirement r.horizon ∧
        (∑ θ, r.p₀ θ * r.q θ - ∑ θ, r.δ θ * (r.q θ - minOver r.q) = r.requirement →
          ∃ p, InTVBall r.p₀ r.horizon p ∧ ∑ θ, p θ * r.q θ = r.requirement))) ∧
  (evpi floodU floodPrior = 207/20 ∧
   evsi floodU floodPrior gauge = 97/20 ∧
   evsi floodU floodPrior (garble gauge flipKernel) = 49/25 ∧
   (IsEAdmissible floodU floodEnsemble 0 ∧ IsEAdmissible floodU floodEnsemble 1 ∧
     ¬ IsEAdmissible floodU floodEnsemble 2) ∧
   evpi epidemicU epidemicPrior = 18 ∧
   evsi epidemicU epidemicPrior epidemicTest = 44/5 ∧
   evpi equipmentU equipmentPrior = 140 ∧
   evsi equipmentU equipmentPrior equipmentTest = 78)

/-- Accepted `"decision-certificate/1"` documents yield a well-formed `Instance` and full `Certified` guarantees. -/
abbrev Shadow1 : Prop :=
  ∀ r : Raw, check r = true →
    ∃ I : Instance, r.instance? = some I ∧ Certified I r.likelihood r.claims

/-- Accepted garbling, E-admissibility, not-E-admissible, and not-garbling witnesses establish exact positive/negative facts. -/
abbrev Shadow2 : Prop :=
  (∀ r : RawGarbling, checkGarbling r = true →
    IsGarblingOf r.e' r.e ∧ StochasticKernel r.e' ∧
      ∀ (n : ℕ) (u : Fin (n + 1) → Fin r.nStates → ℚ) (p : Fin r.nStates → ℚ),
        valueWithInformation u p r.e' ≤ valueWithInformation u p r.e) ∧
  (∀ r : RawEAdmissible, checkEAdmissible r = true →
    ∃ ha : r.action < r.payoff.length,
      IsEAdmissible r.u r.P ⟨r.action, ha⟩ ∧ IsMaximal r.u r.P ⟨r.action, ha⟩) ∧
  (∀ r : RawNotEAdmissible, checkNotEAdmissible r = true →
    ∃ ha : r.action < r.mixedAction.length, ¬ IsEAdmissible r.u r.P ⟨r.action, ha⟩) ∧
  (∀ r : RawNotGarbling, checkNotGarbling r = true →
    ¬ IsGarblingOf r.e' r.e ∧ StochasticKernel r.e ∧ StochasticKernel r.e' ∧
      NonnegPrior r.p ∧ NormalisedPrior r.p ∧
      valueWithInformation r.u r.p r.e < valueWithInformation r.u r.p r.e')

/-- Accepted Track 3 certificates certify redundant generators, exact FSD/SSD sets with valid order `1 ∨ 2`, and TV-ball info-gap horizons. -/
abbrev Shadow3 : Prop :=
  (∀ r : RawRedundantGenerator, checkRedundantGenerator r = true →
    ∃ hk : r.generator < r.priors.length,
      IsRedundantGenerator r.P ⟨r.generator, hk⟩ ∧
      Nonempty { i : Fin r.priors.length // i ≠ ⟨r.generator, hk⟩ }) ∧
  (∀ r : RawStochasticDominance, checkStochasticDominance r = true →
    (r.order = 1 ∨ r.order = 2) ∧ NonnegPrior r.p ∧ NormalisedPrior r.p ∧
      (r.order = 1 →
        (∀ a : Fin r.payoff.length, a.1 ∈ r.undominated ↔ IsFSDUndominated r.u r.p a) ∧
        (∀ a : Fin r.payoff.length, ¬ IsFSDUndominated r.u r.p a →
          ∃ p ∈ r.dominatedBy, p.1 = a.1 ∧
            ∃ hb : p.2 < r.payoff.length, StrictFSD (r.u ⟨p.2, hb⟩) r.p (r.u a) r.p)) ∧
      (r.order = 2 →
        (∀ a : Fin r.payoff.length, a.1 ∈ r.undominated ↔ IsSSDUndominated r.u r.p a) ∧
        (∀ a : Fin r.payoff.length, ¬ IsSSDUndominated r.u r.p a →
          ∃ p ∈ r.dominatedBy, p.1 = a.1 ∧
            ∃ hb : p.2 < r.payoff.length, StrictSSD (r.u ⟨p.2, hb⟩) r.p (r.u a) r.p))) ∧
  (∀ r : RawInfoGap, checkInfoGap r = true →
    0 ≤ r.horizon ∧ r.horizon ≤ 1 ∧ NonnegPrior r.p₀ ∧ NormalisedPrior r.p₀ ∧
      GuaranteedAt r.q r.p₀ r.requirement r.horizon ∧
      (∑ θ, r.p₀ θ * r.q θ - ∑ θ, r.δ θ * (r.q θ - minOver r.q) = r.requirement →
        ∃ p, InTVBall r.p₀ r.horizon p ∧ ∑ θ, p θ * r.q θ = r.requirement))

/-- Exact rational ground-truth figures for the flood, epidemic, and equipment reference fixtures. -/
abbrev Shadow4 : Prop :=
  evpi floodU floodPrior = 207/20 ∧
  evsi floodU floodPrior gauge = 97/20 ∧
  evsi floodU floodPrior (garble gauge flipKernel) = 49/25 ∧
  (IsEAdmissible floodU floodEnsemble 0 ∧ IsEAdmissible floodU floodEnsemble 1 ∧
    ¬ IsEAdmissible floodU floodEnsemble 2) ∧
  evpi epidemicU epidemicPrior = 18 ∧
  evsi epidemicU epidemicPrior epidemicTest = 44/5 ∧
  evpi equipmentU equipmentPrior = 140 ∧
  evsi equipmentU equipmentPrior equipmentTest = 78

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-PASS anchor: `Check.lean`, `Witness.lean`, `Refutation.lean`, `Track3.lean`, and `Examples.lean`. -/
theorem anchor : Candidate :=
  ⟨fun _ h => certificate_spec h,
   ⟨fun _ h => RawGarbling.accepts_sound h,
    fun _ h => RawEAdmissible.accepts_sound h,
    fun _ h => RawNotEAdmissible.accepts_sound h,
    fun _ h => RawNotGarbling.accepts_sound h⟩,
   ⟨fun _ h => RawRedundantGenerator.accepts_sound h,
    fun _ h => RawStochasticDominance.accepts_sound h,
    fun _ h => RawInfoGap.accepts_sound h⟩,
   ⟨flood_evpi, flood_evsi_gauge, flood_evsi_garbled, flood_isEAdmissible,
    epidemic_evpi, epidemic_evsi, equipment_evpi, equipment_evsi⟩⟩

end DecisionAnalysisProofs.Shadows.CertificateSoundness
