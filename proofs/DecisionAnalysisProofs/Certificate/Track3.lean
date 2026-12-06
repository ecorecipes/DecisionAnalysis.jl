import DecisionAnalysisProofs.Certificate.Refutation
import DecisionAnalysisProofs.Finite.StochasticDominance
import DecisionAnalysisProofs.Finite.InfoGap
import DecisionAnalysisProofs.Finite.ImplementationAndModel
import DecisionAnalysisProofs.Finite.Guardrails
import DecisionAnalysisProofs.Finite.ConjunctiveVOI
import DecisionAnalysisProofs.Finite.Envelope
import DecisionAnalysisProofs.Finite.ConceptionRobustness

/-!
# DecisionAnalysisProofs.Certificate.Track3

Proved checkers for the three Track 3 exact rational certificate schemas written by
`DecisionAnalysis.jl` (`src/certificates.jl`, documented in `docs/src/certificates.md`):

* **`"redundant-generator-witness/1"`** (`export_redundant_generator_witness`): certifies that
  generator `k` of a credal set is a convex combination of the remaining generators
  (`IsRedundantGenerator`), so dropping it preserves the hull, lower/upper expectations,
  E-admissibility, and maximality (**`RawRedundantGenerator.accepts_sound`**).
* **`"stochastic-dominance-certificate/1"`** (`export_stochastic_dominance_certificate`):
  certifies the exact FSD (`order = 1`) or SSD (`order = 2`) undominated action set and a
  dominating witness for every omitted action, using the finite-support characterisations
  `strictFSD_iff_on_support` and `strictSSD_iff_on_support`
  (**`RawStochasticDominance.accepts_sound`**).
* **`"info-gap-certificate/1"`** (`export_info_gap_certificate`): certifies that an action
  guarantees expected payoff at least `requirement` across the total-variation ball of radius
  `horizon` around `prior` (`GuaranteedAt`), via a greedy threshold-saturating mass shift
  (`guaranteedAt_of_greedy_drop`), and proves attainment when tight
  (**`RawInfoGap.accepts_sound`**).

Not claimed: correctness of JSON parsing or decoding in `CheckCertificate.lean` (trusted).
-/

set_option autoImplicit false

namespace DecisionAnalysisProofs.Certificate

open DecisionAnalysisProofs Finset

/-! ### `"redundant-generator-witness/1"` -/

/-- A decoded `"redundant-generator-witness/1"` document. -/
structure RawRedundantGenerator where
  /-- Number of states (columns of `priors`). -/
  nStates : ℕ
  /-- The generating priors of the credal set: one prior per row. -/
  priors : List (List ℚ)
  /-- Zero-based index of the generator claimed redundant. -/
  generator : ℕ
  /-- Convex weights over all generators, with zero weight on `generator`. -/
  weights : List ℚ

/-- The generating priors as a family `Fin k → Fin s → ℚ`. -/
def RawRedundantGenerator.P (r : RawRedundantGenerator) :
    Fin r.priors.length → Fin r.nStates → ℚ :=
  table r.priors r.priors.length r.nStates

/-- The weight vector over all generators. -/
def RawRedundantGenerator.w (r : RawRedundantGenerator) : Fin r.priors.length → ℚ :=
  vec r.weights r.priors.length

/-- What the redundant-generator checker decides. -/
def RawRedundantGenerator.Accepts (r : RawRedundantGenerator) : Prop :=
  2 ≤ r.priors.length ∧
  rect r.priors r.priors.length r.nStates = true ∧
  r.weights.length = r.priors.length ∧
  (∀ i, NonnegPrior (r.P i) ∧ NormalisedPrior (r.P i)) ∧
  ∃ hk : r.generator < r.priors.length,
    r.w ⟨r.generator, hk⟩ = 0 ∧
    (∀ i, 0 ≤ r.w i) ∧
    ∑ i, r.w i = 1 ∧
    ∀ θ, ∑ i, r.w i * r.P i θ = r.P ⟨r.generator, hk⟩ θ

instance (r : RawRedundantGenerator) : Decidable r.Accepts := by
  unfold RawRedundantGenerator.Accepts; infer_instance

/-- The redundant-generator checker run by `lake exe check_certificate`. -/
def checkRedundantGenerator (r : RawRedundantGenerator) : Bool := decide r.Accepts

/-- **Soundness of `"redundant-generator-witness/1"`.** If accepted, the named generator is
genuinely redundant (`IsRedundantGenerator`), so pruning it preserves the convex hull,
lower/upper expectations, E-admissibility and maximality. -/
theorem RawRedundantGenerator.accepts_sound {r : RawRedundantGenerator}
    (h : checkRedundantGenerator r = true) :
    ∃ hk : r.generator < r.priors.length,
      IsRedundantGenerator r.P ⟨r.generator, hk⟩ ∧
      Nonempty { i : Fin r.priors.length // i ≠ ⟨r.generator, hk⟩ } := by
  have h' : r.Accepts := of_decide_eq_true h
  obtain ⟨h2, -, -, -, hk, hwk0, hw0, hw1, hweq⟩ := h'
  let k : Fin r.priors.length := ⟨r.generator, hk⟩
  let μ : { i : Fin r.priors.length // i ≠ k } → ℚ := fun i => r.w i.1
  have hsum_eq : ∀ f : Fin r.priors.length → ℚ, f k = 0 →
      ∑ i : { i : Fin r.priors.length // i ≠ k }, f i.1 = ∑ i : Fin r.priors.length, f i := by
    intro f hfk
    rw [← Finset.add_sum_erase Finset.univ f (Finset.mem_univ k), hfk, zero_add]
    refine Finset.sum_nbij (fun i : { i : Fin r.priors.length // i ≠ k } => i.1) ?_ ?_ ?_ ?_
    · intro i _; exact Finset.mem_erase.mpr ⟨i.2, Finset.mem_univ i.1⟩
    · intro a _ b _ hab; exact Subtype.ext hab
    · intro i hi; exact ⟨⟨i, (Finset.mem_erase.mp hi).1⟩, Finset.mem_univ _, rfl⟩
    · intro _ _; rfl
  have hne : Nonempty { i : Fin r.priors.length // i ≠ k } := by
    by_cases h0 : r.generator = 0
    · refine ⟨⟨⟨1, by omega⟩, ?_⟩⟩
      intro heq
      have := congrArg Fin.val heq
      simp [k, h0] at this
    · refine ⟨⟨⟨0, by omega⟩, ?_⟩⟩
      intro heq
      have := congrArg Fin.val heq
      exact h0 this.symm
  refine ⟨hk, ⟨μ, fun i => hw0 i.1, ?_, ?_⟩, hne⟩
  · exact (hsum_eq r.w hwk0).trans hw1
  · intro θ
    have hfk : r.w k * r.P k θ = 0 := by rw [hwk0, zero_mul]
    exact (hsum_eq (fun i => r.w i * r.P i θ) hfk).trans (hweq θ)

/-! ### `"stochastic-dominance-certificate/1"` -/

/-- Decidable finite-support form of `StrictFSD`. -/
def strictFSDDec {s : ℕ} (x y p : Fin s → ℚ) : Prop :=
  let S : Finset ℚ := Finset.univ.image x ∪ Finset.univ.image y
  (∀ t ∈ S, cdf x p t ≤ cdf y p t) ∧ (∃ t ∈ S, cdf x p t < cdf y p t)

instance {s : ℕ} (x y p : Fin s → ℚ) : Decidable (strictFSDDec x y p) := by
  unfold strictFSDDec; infer_instance

/-- Decidable finite-support form of `StrictSSD`. -/
def strictSSDDec {s : ℕ} (x y p : Fin s → ℚ) : Prop :=
  let S : Finset ℚ := Finset.univ.image x ∪ Finset.univ.image y
  (∀ z ∈ S, integratedCdf x p z ≤ integratedCdf y p z) ∧
  (∃ z ∈ S, integratedCdf x p z < integratedCdf y p z)

instance {s : ℕ} (x y p : Fin s → ℚ) : Decidable (strictSSDDec x y p) := by
  unfold strictSSDDec; infer_instance

/-- A decoded `"stochastic-dominance-certificate/1"` document. -/
structure RawStochasticDominance where
  /-- Payoff table: rows are actions, columns are states. -/
  payoff : List (List ℚ)
  /-- Prior over states. -/
  prior : List ℚ
  /-- Dominance order: `1` for FSD, `2` for SSD. -/
  order : ℕ
  /-- Claimed undominated action indices (zero-based, sorted). -/
  undominated : List ℕ
  /-- Witness pairs `(a, b)` where action `b` strictly dominates action `a`. -/
  dominatedBy : List (ℕ × ℕ)

/-- Number of actions minus 1 (valid when `payoff` is nonempty). -/
def RawStochasticDominance.u (r : RawStochasticDominance) :
    Fin r.payoff.length → Fin r.prior.length → ℚ :=
  table r.payoff r.payoff.length r.prior.length

/-- The prior over states. -/
def RawStochasticDominance.p (r : RawStochasticDominance) : Fin r.prior.length → ℚ :=
  vec r.prior r.prior.length

/-- Strict dominance predicate selected by `r.order`. -/
def RawStochasticDominance.domDec (r : RawStochasticDominance)
    (b a : Fin r.payoff.length) : Prop :=
  if r.order = 1 then strictFSDDec (r.u b) (r.u a) r.p
  else strictSSDDec (r.u b) (r.u a) r.p

instance (r : RawStochasticDominance) (b a : Fin r.payoff.length) :
    Decidable (r.domDec b a) := by
  unfold RawStochasticDominance.domDec; infer_instance

/-- What the stochastic-dominance checker decides. -/
def RawStochasticDominance.Accepts (r : RawStochasticDominance) : Prop :=
  0 < r.payoff.length ∧
  0 < r.prior.length ∧
  rect r.payoff r.payoff.length r.prior.length = true ∧
  (r.order = 1 ∨ r.order = 2) ∧
  NonnegPrior r.p ∧ NormalisedPrior r.p ∧
  r.undominated = indicesWhere (fun a : Fin r.payoff.length => ¬ ∃ b, r.domDec b a) ∧
  ∀ a : Fin r.payoff.length,
    (∃ b, r.domDec b a) →
      ∃ p ∈ r.dominatedBy, p.1 = a.1 ∧ ∃ hb : p.2 < r.payoff.length, r.domDec ⟨p.2, hb⟩ a

instance (r : RawStochasticDominance) : Decidable r.Accepts := by
  unfold RawStochasticDominance.Accepts; infer_instance

/-- The stochastic-dominance checker run by `lake exe check_certificate`. -/
def checkStochasticDominance (r : RawStochasticDominance) : Bool := decide r.Accepts

/-- **Soundness of `"stochastic-dominance-certificate/1"`.** If accepted, `order` is `1` or `2`,
the prior is a probability vector, `undominated` lists exactly the FSD-undominated (`order = 1`)
or SSD-undominated (`order = 2`) actions over all thresholds `t : ℚ`, and every omitted action
has a verified strictly dominating witness in `dominatedBy`. -/
theorem RawStochasticDominance.accepts_sound {r : RawStochasticDominance}
    (h : checkStochasticDominance r = true) :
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
            ∃ hb : p.2 < r.payoff.length, StrictSSD (r.u ⟨p.2, hb⟩) r.p (r.u a) r.p)) := by
  have h' : r.Accepts := of_decide_eq_true h
  obtain ⟨-, -, -, hord, hp0, hp1, hund, hdom⟩ := h'
  refine ⟨hord, hp0, hp1, ?_, ?_⟩
  · intro ho1
    have hiff : ∀ b a, r.domDec b a ↔ StrictFSD (r.u b) r.p (r.u a) r.p := fun b a => by
      simp [RawStochasticDominance.domDec, ho1, strictFSDDec, strictFSD_iff_on_support]
    refine ⟨fun a => ?_, fun a hna => ?_⟩
    · rw [hund, mem_indicesWhere]
      unfold IsFSDUndominated
      simp_rw [hiff]
    · have hex : ∃ b, r.domDec b a := by
        obtain ⟨b, hb⟩ := not_not.mp hna
        exact ⟨b, (hiff b a).mpr hb⟩
      obtain ⟨p, hpMem, hpa, hb, hdb⟩ := hdom a hex
      exact ⟨p, hpMem, hpa, hb, (hiff ⟨p.2, hb⟩ a).mp hdb⟩
  · intro ho2
    have hiff : ∀ b a, r.domDec b a ↔ StrictSSD (r.u b) r.p (r.u a) r.p := fun b a => by
      simp [RawStochasticDominance.domDec, ho2, strictSSDDec, strictSSD_iff_on_support hp1 hp1]
    refine ⟨fun a => ?_, fun a hna => ?_⟩
    · rw [hund, mem_indicesWhere]
      unfold IsSSDUndominated
      simp_rw [hiff]
    · have hex : ∃ b, r.domDec b a := by
        obtain ⟨b, hb⟩ := not_not.mp hna
        exact ⟨b, (hiff b a).mpr hb⟩
      obtain ⟨p, hpMem, hpa, hb, hdb⟩ := hdom a hex
      exact ⟨p, hpMem, hpa, hb, (hiff ⟨p.2, hb⟩ a).mp hdb⟩

/-! ### `"info-gap-certificate/1"` -/

/-- A decoded `"info-gap-certificate/1"` document. -/
structure RawInfoGap where
  /-- Payoff row `q[θ]` of the certified action. -/
  payoffRow : List ℚ
  /-- Nominal prior `p₀[θ]`. -/
  prior : List ℚ
  /-- Critical performance requirement `r`. -/
  requirement : ℚ
  /-- Certified robustness horizon `α ∈ [0, 1]`. -/
  horizon : ℚ
  /-- Threshold payoff `t ≥ minOver q` separating saturated and untouched states. -/
  threshold : ℚ
  /-- Feasible greedy mass shift `δ*[θ]`. -/
  shift : List ℚ

/-- Number of states minus 1 (valid when `payoffRow` is nonempty). -/
def RawInfoGap.q (r : RawInfoGap) : Fin (r.payoffRow.tail.length + 1) → ℚ :=
  vec r.payoffRow (r.payoffRow.tail.length + 1)

/-- Nominal prior over states. -/
def RawInfoGap.p₀ (r : RawInfoGap) : Fin (r.payoffRow.tail.length + 1) → ℚ :=
  vec r.prior (r.payoffRow.tail.length + 1)

/-- Greedy mass shift over states. -/
def RawInfoGap.δ (r : RawInfoGap) : Fin (r.payoffRow.tail.length + 1) → ℚ :=
  vec r.shift (r.payoffRow.tail.length + 1)

/-- What the info-gap checker decides. -/
def RawInfoGap.Accepts (r : RawInfoGap) : Prop :=
  0 < r.payoffRow.length ∧
  r.prior.length = r.payoffRow.length ∧
  r.shift.length = r.payoffRow.length ∧
  0 ≤ r.horizon ∧ r.horizon ≤ 1 ∧
  NonnegPrior r.p₀ ∧ NormalisedPrior r.p₀ ∧
  ShiftFeasible r.p₀ r.horizon r.δ ∧
  minOver r.q ≤ r.threshold ∧
  (∀ θ, r.threshold < r.q θ → r.δ θ = r.p₀ θ) ∧
  (∀ θ, r.q θ < r.threshold → r.δ θ = 0) ∧
  (r.threshold - minOver r.q) * (r.horizon - ∑ θ, r.δ θ) = 0 ∧
  r.requirement ≤ ∑ θ, r.p₀ θ * r.q θ - ∑ θ, r.δ θ * (r.q θ - minOver r.q)

instance (r : RawInfoGap) : Decidable r.Accepts := by
  unfold RawInfoGap.Accepts ShiftFeasible; infer_instance

/-- The info-gap checker run by `lake exe check_certificate`. -/
def checkInfoGap (r : RawInfoGap) : Bool := decide r.Accepts

/-- **Soundness of `"info-gap-certificate/1"`.** If accepted, the horizon lies in `[0, 1]`, the
nominal prior is a probability vector, every belief in the total-variation ball of radius
`horizon` around `prior` achieves expected payoff at least `requirement` (`GuaranteedAt`), and
whenever the greedy drop hits `requirement` with equality, there exists a belief in the ball
attaining `requirement` (the horizon is tight). -/
theorem RawInfoGap.accepts_sound {r : RawInfoGap} (h : checkInfoGap r = true) :
    0 ≤ r.horizon ∧ r.horizon ≤ 1 ∧ NonnegPrior r.p₀ ∧ NormalisedPrior r.p₀ ∧
      GuaranteedAt r.q r.p₀ r.requirement r.horizon ∧
      (∑ θ, r.p₀ θ * r.q θ - ∑ θ, r.δ θ * (r.q θ - minOver r.q) = r.requirement →
        ∃ p, InTVBall r.p₀ r.horizon p ∧ ∑ θ, p θ * r.q θ = r.requirement) := by
  have h' : r.Accepts := of_decide_eq_true h
  obtain ⟨-, -, -, hh0, hh1, hp0, hp1, hδ, ht, hhigh, hlow, hslack, hreq⟩ := h'
  refine ⟨hh0, hh1, hp0, hp1, guaranteedAt_of_greedy_drop r.q hp0 hp1 ht hhigh hlow hslack hreq, ?_⟩
  intro htight
  obtain ⟨p, hp, hdrop⟩ := exists_tvBall_attaining_shift r.q hp1 hδ
  refine ⟨p, hp, ?_⟩
  linarith

/-! ### `"guardrail-certificate/1"` -/

/-- A decoded `"guardrail-certificate/1"` document. -/
structure RawGuardrail where
  /-- Primary measurable payoff table: rows are actions, columns are states. -/
  payoff : List (List ℚ)
  /-- Prior over states. -/
  prior : List ℚ
  /-- List of `m` guardrail payoff tables, each of the same shape as `payoff`. -/
  guardrailPayoffs : List (List (List ℚ))
  /-- Safety thresholds `τ_k` for each guardrail. -/
  thresholds : List ℚ
  /-- Required minimum satisfaction probabilities `c_k ∈ [0, 1]`. -/
  confidences : List ℚ
  /-- Claimed unconstrained Bayes value `actNowValue`. -/
  naiveValue : ℚ
  /-- Claimed optimal mixed policy `μ*` over actions. -/
  mixedPolicy : List ℚ
  /-- Claimed optimal constrained mixed value. -/
  mixedValue : ℚ
  /-- Claimed shadow cost `naiveValue - mixedValue`. -/
  shadowCostMixed : ℚ
  /-- Dual intercept `y₀`. -/
  dualY0 : ℚ
  /-- Dual shadow prices `y_k ≥ 0`. -/
  dualY : List ℚ

/-- Primary payoff table indexed on nonempty action/state types. -/
def RawGuardrail.u (r : RawGuardrail) :
    Fin (r.payoff.tail.length + 1) → Fin (r.prior.tail.length + 1) → ℚ :=
  table r.payoff (r.payoff.tail.length + 1) (r.prior.tail.length + 1)

/-- Prior over states. -/
def RawGuardrail.p (r : RawGuardrail) : Fin (r.prior.tail.length + 1) → ℚ :=
  vec r.prior (r.prior.tail.length + 1)

/-- Guardrail payoff table `k`. -/
def RawGuardrail.gPayoff (r : RawGuardrail) (k : Fin r.guardrailPayoffs.length) :
    Fin (r.payoff.tail.length + 1) → Fin (r.prior.tail.length + 1) → ℚ :=
  table (r.guardrailPayoffs.get k) (r.payoff.tail.length + 1) (r.prior.tail.length + 1)

/-- Guardrail threshold vector. -/
def RawGuardrail.τ (r : RawGuardrail) : Fin r.guardrailPayoffs.length → ℚ :=
  vec r.thresholds r.guardrailPayoffs.length

/-- Guardrail confidence vector. -/
def RawGuardrail.c (r : RawGuardrail) : Fin r.guardrailPayoffs.length → ℚ :=
  vec r.confidences r.guardrailPayoffs.length

/-- Satisfaction probability matrix `s k a = guardrailSatProb (gPayoff k) p (τ k) a`. -/
def RawGuardrail.s (r : RawGuardrail) (k : Fin r.guardrailPayoffs.length)
    (a : Fin (r.payoff.tail.length + 1)) : ℚ :=
  guardrailSatProb (r.gPayoff k) r.p (r.τ k) a

/-- Claimed mixed policy `μ`. -/
def RawGuardrail.μ (r : RawGuardrail) : Fin (r.payoff.tail.length + 1) → ℚ :=
  vec r.mixedPolicy (r.payoff.tail.length + 1)

/-- Claimed dual shadow prices `y`. -/
def RawGuardrail.y (r : RawGuardrail) : Fin r.guardrailPayoffs.length → ℚ :=
  vec r.dualY r.guardrailPayoffs.length

/-- What the guardrail certificate checker decides. -/
def RawGuardrail.Accepts (r : RawGuardrail) : Prop :=
  0 < r.payoff.length ∧
  0 < r.prior.length ∧
  0 < r.guardrailPayoffs.length ∧
  rect r.payoff (r.payoff.tail.length + 1) (r.prior.tail.length + 1) = true ∧
  (∀ k : Fin r.guardrailPayoffs.length,
    rect (r.guardrailPayoffs.get k) (r.payoff.tail.length + 1) (r.prior.tail.length + 1) = true) ∧
  r.thresholds.length = r.guardrailPayoffs.length ∧
  r.confidences.length = r.guardrailPayoffs.length ∧
  r.mixedPolicy.length = r.payoff.length ∧
  r.dualY.length = r.guardrailPayoffs.length ∧
  NonnegPrior r.p ∧ NormalisedPrior r.p ∧
  (∀ k : Fin r.guardrailPayoffs.length, 0 ≤ r.c k ∧ r.c k ≤ 1) ∧
  GuardrailFeasible r.s r.c r.μ ∧
  GuardrailDualFeasible r.u r.p r.s r.dualY0 r.y ∧
  r.naiveValue = actNowValue r.u r.p ∧
  r.mixedValue = mixedExpectedUtility r.u r.p r.μ ∧
  r.mixedValue = r.dualY0 - ∑ k : Fin r.guardrailPayoffs.length, r.y k * r.c k ∧
  r.shadowCostMixed = r.naiveValue - r.mixedValue

instance (r : RawGuardrail) : Decidable r.Accepts := by
  unfold RawGuardrail.Accepts GuardrailFeasible GuardrailDualFeasible; infer_instance

/-- The guardrail certificate checker run by `lake exe check_certificate`. -/
def checkGuardrail (r : RawGuardrail) : Bool := decide r.Accepts

/-- **Soundness of `"guardrail-certificate/1"`.** If accepted, `r.μ` is globally optimal
over all chance-constrained feasible mixed policies (`IsGuardrailOptimal`), `r.shadowCostMixed`
equals the exact nonnegative shadow cost `shadowCost r.u r.p r.μ`, every pure compliant
action pays at least `r.shadowCostMixed`, and tightening confidence to any `c' ≥ c` incurs
at least the marginal dual shadow-price increment `∑ k, r.y k * (c' k - r.c k)`. -/
theorem RawGuardrail.accepts_sound {r : RawGuardrail} (h : checkGuardrail r = true) :
    NonnegPrior r.p ∧ NormalisedPrior r.p ∧
      IsGuardrailOptimal r.u r.p r.s r.c r.μ ∧
      r.shadowCostMixed = shadowCost r.u r.p r.μ ∧
      0 ≤ r.shadowCostMixed ∧
      (∀ a, PureGuardrailFeasible r.s r.c a →
        r.shadowCostMixed ≤ actNowValue r.u r.p - expectedUtility r.u r.p a) ∧
      (∀ c' ν, GuardrailFeasible r.s c' ν →
        r.shadowCostMixed + ∑ k : Fin r.guardrailPayoffs.length, r.y k * (c' k - r.c k) ≤
          shadowCost r.u r.p ν) := by
  have h' : r.Accepts := of_decide_eq_true h
  obtain ⟨-, -, -, -, -, -, -, -, -, hp0, hp1, -, hprimal, hdual, hnaive, hmv, hgap, hsc⟩ := h'
  have hgap' : mixedExpectedUtility r.u r.p r.μ =
      r.dualY0 - ∑ k : Fin r.guardrailPayoffs.length, r.y k * r.c k := hmv.symm.trans hgap
  have hopt : IsGuardrailOptimal r.u r.p r.s r.c r.μ :=
    guardrail_strong_duality_optimal r.u r.p hprimal hdual hgap'
  have hsc_eq : r.shadowCostMixed = shadowCost r.u r.p r.μ := by
    unfold shadowCost; rw [hsc, hnaive, hmv]
  refine ⟨hp0, hp1, hopt, hsc_eq, ?_, ?_, ?_⟩
  · rw [hsc_eq]; exact shadowCost_nonneg r.u r.p hprimal
  · intro a ha
    rw [hsc_eq]
    exact pure_shadowCost_ge_mixed_shadowCost r.u r.p hopt ha
  · intro c' ν hν
    rw [hsc_eq]
    exact dual_sensitivity_lower_bound r.u r.p hdual hgap' hν

/-! ### `"voi-certificate/1"` -/

/-- Turn a zero-based partition list `part` into a finite-codomain cell map `Fin nS → Fin B`. -/
def partFun (part : List ℕ) (nS : ℕ) : Fin nS → Fin (part.foldl max 0 + 1) :=
  fun θ =>
    let v := part.getD θ.1 0
    if h : v < part.foldl max 0 + 1 then ⟨v, h⟩ else ⟨0, Nat.zero_lt_succ _⟩

/-- A decoded `"voi-certificate/1"` document. -/
structure RawVOI where
  /-- Payoff table: rows are actions, columns are states. -/
  payoff : List (List ℚ)
  /-- Single prior over states. -/
  prior : List ℚ
  /-- Claimed `act_now_value`. -/
  actNowValue : ℚ
  /-- Claimed `evpi`. -/
  evpi : ℚ
  /-- Optional zero-based state partition indices for `evppi`. -/
  partition : Option (List ℕ)
  /-- Optional claimed `evppi`. -/
  evppi : Option ℚ
  /-- Optional single-experiment likelihood matrix (rows = signals, columns = states). -/
  likelihood : Option (List (List ℚ))
  /-- Optional experiment cost. -/
  cost : Option ℚ
  /-- Optional claimed `value_with_information`. -/
  valueWithInformation : Option ℚ
  /-- Optional claimed `evsi`. -/
  evsi : Option ℚ
  /-- Optional claimed `enbs = evsi - cost`. -/
  enbs : Option ℚ
  /-- Optional first joint-experiment likelihood matrix. -/
  jointLikelihood1 : Option (List (List ℚ))
  /-- Optional second joint-experiment likelihood matrix. -/
  jointLikelihood2 : Option (List (List ℚ))
  /-- Optional claimed EVSI of the first joint experiment. -/
  jointEvsi1 : Option ℚ
  /-- Optional claimed EVSI of the second joint experiment. -/
  jointEvsi2 : Option ℚ
  /-- Optional claimed joint EVSI `evsi(e₁ ⊗ e₂)`. -/
  jointEvsi : Option ℚ
  /-- Optional claimed exact synergy `jointEvsi - jointEvsi1 - jointEvsi2`. -/
  jointSynergy : Option ℚ
  /-- Optional superadditivity flag (`true` iff `0 < jointSynergy`). -/
  superadditive : Option Bool

/-- Primary payoff table on nonempty finite types. -/
def RawVOI.u (r : RawVOI) :
    Fin (r.payoff.tail.length + 1) → Fin (r.prior.tail.length + 1) → ℚ :=
  table r.payoff (r.payoff.tail.length + 1) (r.prior.tail.length + 1)

/-- Prior over states. -/
def RawVOI.p (r : RawVOI) : Fin (r.prior.tail.length + 1) → ℚ :=
  vec r.prior (r.prior.tail.length + 1)

/-- Optional EVPPI claim predicate. -/
def RawVOI.PartitionMatches (r : RawVOI) : Prop :=
  match r.partition, r.evppi with
  | none, none => True
  | some part, some ev =>
    part.length = r.prior.length ∧
    ev = DecisionAnalysisProofs.evppi r.u r.p (partFun part (r.prior.tail.length + 1))
  | _, _ => False

instance (r : RawVOI) : Decidable r.PartitionMatches := by
  unfold RawVOI.PartitionMatches
  cases r.partition <;> cases r.evppi <;> infer_instance

/-- Optional single-experiment EVSI/ENBS claim predicate. -/
def RawVOI.ExperimentMatches (r : RawVOI) : Prop :=
  match r.likelihood, r.cost, r.valueWithInformation, r.evsi, r.enbs with
  | none, none, none, none, none => True
  | some L, some c, some vwi, some es, some en =>
    0 < L.length ∧
    rect L L.length (r.prior.tail.length + 1) = true ∧
    let e := kernelOf L (r.prior.tail.length + 1) L.length
    StochasticKernel e ∧
    vwi = DecisionAnalysisProofs.valueWithInformation r.u r.p e ∧
    es = DecisionAnalysisProofs.evsi r.u r.p e ∧
    en = es - c
  | _, _, _, _, _ => False

instance (r : RawVOI) : Decidable r.ExperimentMatches := by
  unfold RawVOI.ExperimentMatches
  cases r.likelihood <;> cases r.cost <;> cases r.valueWithInformation <;>
    cases r.evsi <;> cases r.enbs <;> infer_instance

/-- Optional conjunctive joint-experiment superadditivity witness predicate. -/
def RawVOI.JointMatches (r : RawVOI) : Prop :=
  match r.jointLikelihood1, r.jointLikelihood2, r.jointEvsi1, r.jointEvsi2,
      r.jointEvsi, r.jointSynergy, r.superadditive with
  | none, none, none, none, none, none, none => True
  | some L1, some L2, some e1v, some e2v, some ejv, some syn, some sup =>
    0 < L1.length ∧
    0 < L2.length ∧
    rect L1 L1.length (r.prior.tail.length + 1) = true ∧
    rect L2 L2.length (r.prior.tail.length + 1) = true ∧
    let e1 := kernelOf L1 (r.prior.tail.length + 1) L1.length
    let e2 := kernelOf L2 (r.prior.tail.length + 1) L2.length
    StochasticKernel e1 ∧
    StochasticKernel e2 ∧
    e1v = DecisionAnalysisProofs.evsi r.u r.p e1 ∧
    e2v = DecisionAnalysisProofs.evsi r.u r.p e2 ∧
    ejv = DecisionAnalysisProofs.evsi r.u r.p (jointExperiment e1 e2) ∧
    syn = ejv - e1v - e2v ∧
    sup = decide (0 < syn)
  | _, _, _, _, _, _, _ => False

instance (r : RawVOI) : Decidable r.JointMatches := by
  unfold RawVOI.JointMatches
  cases r.jointLikelihood1 <;> cases r.jointLikelihood2 <;> cases r.jointEvsi1 <;>
    cases r.jointEvsi2 <;> cases r.jointEvsi <;> cases r.jointSynergy <;>
    cases r.superadditive <;> infer_instance

/-- What the `"voi-certificate/1"` checker decides. -/
def RawVOI.Accepts (r : RawVOI) : Prop :=
  0 < r.payoff.length ∧
  0 < r.prior.length ∧
  rect r.payoff (r.payoff.tail.length + 1) (r.prior.tail.length + 1) = true ∧
  NonnegPrior r.p ∧ NormalisedPrior r.p ∧
  r.actNowValue = DecisionAnalysisProofs.actNowValue r.u r.p ∧
  r.evpi = DecisionAnalysisProofs.evpi r.u r.p ∧
  r.PartitionMatches ∧
  r.ExperimentMatches ∧
  r.JointMatches

instance (r : RawVOI) : Decidable r.Accepts := by
  unfold RawVOI.Accepts; infer_instance

/-- The `"voi-certificate/1"` checker run by `lake exe check_certificate`. -/
def checkVOI (r : RawVOI) : Bool := decide r.Accepts

/-- **Soundness of `"voi-certificate/1"`.** If accepted, `actNowValue` and `evpi` equal the
verified definitions with `0 ≤ evpi`, any optional `evppi` satisfies `0 ≤ evppi ≤ evpi`,
any optional `evsi` satisfies `0 ≤ evsi ≤ evpi` with `enbs = evsi - cost`, and any optional
joint-experiment pair satisfies `evsi₁, evsi₂ ≤ joint_evsi ≤ evpi` with verified
superadditivity whenever `superadditive = some true`. -/
theorem RawVOI.accepts_sound {r : RawVOI} (h : checkVOI r = true) :
    NonnegPrior r.p ∧ NormalisedPrior r.p ∧
      r.actNowValue = DecisionAnalysisProofs.actNowValue r.u r.p ∧
      r.evpi = DecisionAnalysisProofs.evpi r.u r.p ∧
      0 ≤ r.evpi ∧
      (∀ part ev, r.partition = some part → r.evppi = some ev →
        ev = DecisionAnalysisProofs.evppi r.u r.p (partFun part (r.prior.tail.length + 1)) ∧
        0 ≤ ev ∧ ev ≤ r.evpi) ∧
      (∀ L c vwi es en,
        r.likelihood = some L → r.cost = some c →
        r.valueWithInformation = some vwi → r.evsi = some es → r.enbs = some en →
        let e := kernelOf L (r.prior.tail.length + 1) L.length
        StochasticKernel e ∧
        vwi = DecisionAnalysisProofs.valueWithInformation r.u r.p e ∧
        es = DecisionAnalysisProofs.evsi r.u r.p e ∧
        en = es - c ∧ 0 ≤ es ∧ es ≤ r.evpi) ∧
      (∀ L1 L2 e1v e2v ejv syn sup,
        r.jointLikelihood1 = some L1 → r.jointLikelihood2 = some L2 →
        r.jointEvsi1 = some e1v → r.jointEvsi2 = some e2v →
        r.jointEvsi = some ejv → r.jointSynergy = some syn → r.superadditive = some sup →
        let e1 := kernelOf L1 (r.prior.tail.length + 1) L1.length
        let e2 := kernelOf L2 (r.prior.tail.length + 1) L2.length
        StochasticKernel e1 ∧ StochasticKernel e2 ∧
        e1v = DecisionAnalysisProofs.evsi r.u r.p e1 ∧
        e2v = DecisionAnalysisProofs.evsi r.u r.p e2 ∧
        ejv = DecisionAnalysisProofs.evsi r.u r.p (jointExperiment e1 e2) ∧
        e1v ≤ ejv ∧ e2v ≤ ejv ∧ ejv ≤ r.evpi ∧
        syn = ejv - e1v - e2v ∧ (sup = true → 0 < syn)) := by
  have h' : r.Accepts := of_decide_eq_true h
  obtain ⟨-, -, -, hp0, hp1, hv0, hevpi, hpart, hexp, hjoint⟩ := h'
  refine ⟨hp0, hp1, hv0, hevpi, hevpi ▸ evpi_nonneg r.u hp0, ?_, ?_, ?_⟩
  · intro part ev hp he
    rw [RawVOI.PartitionMatches, hp, he] at hpart
    obtain ⟨-, heq⟩ := hpart
    refine ⟨heq, heq ▸ evppi_nonneg r.u r.p _, ?_⟩
    rw [heq, hevpi]
    exact evppi_le_evpi r.u hp0 _
  · intro L c vwi es en hL hc hvwi hes hen
    rw [RawVOI.ExperimentMatches, hL, hc, hvwi, hes, hen] at hexp
    obtain ⟨-, -, hst, hvwi_eq, hes_eq, hen_eq⟩ := hexp
    refine ⟨hst, hvwi_eq, hes_eq, hen_eq, hes_eq ▸ evsi_nonneg r.u r.p hst.2, ?_⟩
    rw [hes_eq, hevpi]
    exact evsi_le_evpi r.u hp0 hst
  · intro L1 L2 e1v e2v ejv syn sup hL1 hL2 he1 he2 hej hsyn hsup
    rw [RawVOI.JointMatches, hL1, hL2, he1, he2, hej, hsyn, hsup] at hjoint
    obtain ⟨-, -, -, -, hst1, hst2, he1_eq, he2_eq, hej_eq, hsyn_eq, hsup_eq⟩ := hjoint
    refine ⟨hst1, hst2, he1_eq, he2_eq, hej_eq, ?_, ?_, ?_, hsyn_eq, ?_⟩
    · rw [he1_eq, hej_eq]
      exact jointExperiment_evsi_ge_left r.u r.p hst2.2
    · rw [he2_eq, hej_eq]
      exact jointExperiment_evsi_ge_right r.u r.p hst1.2
    · rw [hej_eq, hevpi]
      exact jointExperiment_evsi_le_evpi r.u hp0 hst1 hst2
    · intro htrue
      have hdec : decide (0 < syn) = true := hsup_eq.symm.trans htrue
      exact of_decide_eq_true hdec

/-! ### `"robust-voi-certificate/1"` -/

/-- A decoded `"robust-voi-certificate/1"` document. -/
structure RawRobustVOI where
  /-- Payoff table: rows are actions, columns are states. -/
  payoff : List (List ℚ)
  /-- Generating priors of the credal set: one prior per row. -/
  priors : List (List ℚ)
  /-- Single-prior EVPI at each generating prior. -/
  members : List ℚ
  /-- Claimed lower EVPI envelope over the credal hull. -/
  lower : ℚ
  /-- Zero-based generator index attaining `lower`. -/
  lowerGenerator : ℕ
  /-- Claimed upper EVPI envelope over the credal hull. -/
  upper : ℚ
  /-- Primal convex weights `λ*` over generators attaining `upper`. -/
  upperWeights : List ℚ
  /-- Mixture prior `∑ k, λ* k * P k` attaining `upper`. -/
  upperPrior : List ℚ
  /-- Dual minimax-expected-regret mixed action `μ* ∈ Δ(A)` certifying `upper`. -/
  dualActionWeights : List ℚ

/-- Payoff table on nonempty action/state types. -/
def RawRobustVOI.u (r : RawRobustVOI) :
    Fin (r.payoff.tail.length + 1) → Fin (r.upperPrior.tail.length + 1) → ℚ :=
  table r.payoff (r.payoff.tail.length + 1) (r.upperPrior.tail.length + 1)

/-- Generating priors of the credal set. -/
def RawRobustVOI.P (r : RawRobustVOI) :
    Fin (r.priors.tail.length + 1) → Fin (r.upperPrior.tail.length + 1) → ℚ :=
  table r.priors (r.priors.tail.length + 1) (r.upperPrior.tail.length + 1)

/-- Primal mixture weights over generators. -/
def RawRobustVOI.lam (r : RawRobustVOI) : Fin (r.priors.tail.length + 1) → ℚ :=
  vec r.upperWeights (r.priors.tail.length + 1)

/-- Claimed upper-attaining mixture prior. -/
def RawRobustVOI.upperP (r : RawRobustVOI) : Fin (r.upperPrior.tail.length + 1) → ℚ :=
  vec r.upperPrior (r.upperPrior.tail.length + 1)

/-- Dual minimax-expected-regret mixed action over actions. -/
def RawRobustVOI.μ (r : RawRobustVOI) : Fin (r.payoff.tail.length + 1) → ℚ :=
  vec r.dualActionWeights (r.payoff.tail.length + 1)

/-- What the `"robust-voi-certificate/1"` checker decides. -/
def RawRobustVOI.Accepts (r : RawRobustVOI) : Prop :=
  0 < r.payoff.length ∧
  0 < r.priors.length ∧
  0 < r.upperPrior.length ∧
  rect r.payoff (r.payoff.tail.length + 1) (r.upperPrior.tail.length + 1) = true ∧
  rect r.priors (r.priors.tail.length + 1) (r.upperPrior.tail.length + 1) = true ∧
  r.members.length = r.priors.length ∧
  r.upperWeights.length = r.priors.length ∧
  r.dualActionWeights.length = r.payoff.length ∧
  (∀ k, NonnegPrior (r.P k) ∧ NormalisedPrior (r.P k)) ∧
  r.members = List.ofFn (fun k => DecisionAnalysisProofs.evpi r.u (r.P k)) ∧
  (∃ hk : r.lowerGenerator < r.priors.tail.length + 1,
    r.lower = DecisionAnalysisProofs.evpi r.u (r.P ⟨r.lowerGenerator, hk⟩) ∧
    ∀ k, r.lower ≤ DecisionAnalysisProofs.evpi r.u (r.P k)) ∧
  (∀ k, 0 ≤ r.lam k) ∧ ∑ k, r.lam k = 1 ∧
  (∀ θ, r.upperP θ = mixture r.lam r.P θ) ∧
  r.upper = DecisionAnalysisProofs.evpi r.u (mixture r.lam r.P) ∧
  (∀ a, 0 ≤ r.μ a) ∧ ∑ a, r.μ a = 1 ∧
  (∀ k, perfectValue r.u (r.P k) - ∑ a, r.μ a * expectedUtility r.u (r.P k) a ≤ r.upper)

instance (r : RawRobustVOI) : Decidable r.Accepts := by
  unfold RawRobustVOI.Accepts; infer_instance

/-- The `"robust-voi-certificate/1"` checker run by `lake exe check_certificate`. -/
def checkRobustVOI (r : RawRobustVOI) : Bool := decide r.Accepts

/-- **Soundness of `"robust-voi-certificate/1"`.** If accepted, every generating prior is a
valid probability vector, `lower` is attained at `lowerGenerator`, `upper` is attained at
`mixture lam P = upperP`, and **every** prior `mixture w P` in the convex hull of the credal
set satisfies `0 ≤ lower ≤ evpi u (mixture w P) ≤ upper`. -/
theorem RawRobustVOI.accepts_sound {r : RawRobustVOI} (h : checkRobustVOI r = true) :
    (∀ k, NonnegPrior (r.P k) ∧ NormalisedPrior (r.P k)) ∧
      0 ≤ r.lower ∧ r.lower ≤ r.upper ∧
      (∃ hk : r.lowerGenerator < r.priors.tail.length + 1,
        DecisionAnalysisProofs.evpi r.u (r.P ⟨r.lowerGenerator, hk⟩) = r.lower) ∧
      (∀ θ, r.upperP θ = mixture r.lam r.P θ) ∧
      DecisionAnalysisProofs.evpi r.u (mixture r.lam r.P) = r.upper ∧
      (∀ w : Fin (r.priors.tail.length + 1) → ℚ,
        (∀ k, 0 ≤ w k) → ∑ k, w k = 1 →
        r.lower ≤ DecisionAnalysisProofs.evpi r.u (mixture w r.P) ∧
        DecisionAnalysisProofs.evpi r.u (mixture w r.P) ≤ r.upper) := by
  have h' : r.Accepts := of_decide_eq_true h
  obtain ⟨-, -, -, -, -, -, -, -, hP, -, ⟨hk, hlow_eq, hlow_le⟩,
    hlam0, hlam1, hup_eq, hup_evpi, hμ0, hμ1, hdual⟩ := h'
  have hbound : ∀ w : Fin (r.priors.tail.length + 1) → ℚ,
      (∀ k, 0 ≤ w k) → ∑ k, w k = 1 →
      r.lower ≤ DecisionAnalysisProofs.evpi r.u (mixture w r.P) ∧
      DecisionAnalysisProofs.evpi r.u (mixture w r.P) ≤ r.upper := by
    intro w hw0 hw1
    constructor
    · have hmin : r.lower ≤ minOver (fun k => DecisionAnalysisProofs.evpi r.u (r.P k)) :=
        le_minOver hlow_le
      exact hmin.trans (minOver_evpi_le_evpi_mixture r.u hw0 hw1 r.P)
    · have hmix_le : mixedExpectedUtility r.u (mixture w r.P) r.μ ≤
          actNowValue r.u (mixture w r.P) :=
        mixedExpectedUtility_le_actNowValue r.u (mixture w r.P) hμ0 hμ1
      have hmix_eq : mixedExpectedUtility r.u (mixture w r.P) r.μ =
          ∑ k, w k * ∑ a, r.μ a * expectedUtility r.u (r.P k) a := by
        unfold mixedExpectedUtility
        calc ∑ a, r.μ a * expectedUtility r.u (mixture w r.P) a
            = ∑ a, r.μ a * ∑ k, w k * expectedUtility r.u (r.P k) a :=
              Finset.sum_congr rfl fun a _ => by rw [expectedUtility_mixture]
          _ = ∑ a, ∑ k, r.μ a * (w k * expectedUtility r.u (r.P k) a) :=
              Finset.sum_congr rfl fun a _ => Finset.mul_sum _ _ _
          _ = ∑ k, ∑ a, r.μ a * (w k * expectedUtility r.u (r.P k) a) := Finset.sum_comm
          _ = ∑ k, w k * ∑ a, r.μ a * expectedUtility r.u (r.P k) a :=
              Finset.sum_congr rfl fun k _ => by
                rw [Finset.mul_sum]
                exact Finset.sum_congr rfl fun a _ => by ring
      have hperf : perfectValue r.u (mixture w r.P) = ∑ k, w k * perfectValue r.u (r.P k) :=
        perfectValue_mixture r.u w r.P
      have hupper_sum :
          ∑ k, w k * (perfectValue r.u (r.P k) - ∑ a, r.μ a * expectedUtility r.u (r.P k) a) ≤
            r.upper := by
        calc ∑ k, w k * (perfectValue r.u (r.P k) - ∑ a, r.μ a * expectedUtility r.u (r.P k) a)
            ≤ ∑ k, w k * r.upper :=
              Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hdual k) (hw0 k)
          _ = (∑ k, w k) * r.upper := (Finset.sum_mul _ _ _).symm
          _ = r.upper := by rw [hw1, one_mul]
      have hsplit :
          ∑ k, w k * (perfectValue r.u (r.P k) - ∑ a, r.μ a * expectedUtility r.u (r.P k) a) =
            ∑ k, w k * perfectValue r.u (r.P k) -
              ∑ k, w k * ∑ a, r.μ a * expectedUtility r.u (r.P k) a := by
        rw [← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun k _ => by ring
      unfold DecisionAnalysisProofs.evpi
      linarith
  have hlow_nn : 0 ≤ r.lower := by
    rw [hlow_eq]
    exact evpi_nonneg r.u (hP ⟨r.lowerGenerator, hk⟩).1
  have hlow_le_up : r.lower ≤ r.upper := by
    have hlam := hbound r.lam hlam0 hlam1
    linarith [hup_evpi]
  exact ⟨hP, hlow_nn, hlow_le_up, ⟨hk, hlow_eq.symm⟩, hup_eq, hup_evpi.symm, hbound⟩

/-! ### `"conception-robustness/1"` -/

/-- One contested-state separating witness in `"conception-robustness/1"`
(`contested_post_info` mode). -/
structure RawContestedWitness where
  /-- Zero-based state index. -/
  state : ℕ
  /-- Zero-based first conception index. -/
  c1 : ℕ
  /-- Zero-based second conception index. -/
  c2 : ℕ
  /-- Zero-based action index maximal in `c1` on `state`. -/
  a1 : ℕ
  /-- Zero-based action index maximal in `c2` on `state`. -/
  a2 : ℕ

/-- A decoded `"conception-robustness/1"` document. -/
structure RawConceptionRobustness where
  /-- Mode string: `"unanimous"` or `"contested_post_info"`. -/
  mode : String
  /-- Single prior over states. -/
  prior : List ℚ
  /-- Payoff tables per conception: `K` matrices of shape `nActions × nStates`. -/
  payoffs : List (List (List ℚ))
  /-- Zero-based unanimous action index (`mode = "unanimous"`). -/
  unanimousAction : Option ℕ
  /-- Separating witnesses for contested states (`mode = "contested_post_info"`). -/
  contestedWitnesses : Option (List RawContestedWitness)
  /-- Claimed upper bound on `postInfoConsensusProb` (`mode = "contested_post_info"`). -/
  consensusUpperBound : Option ℚ
  /-- Claimed lower bound on `residualNormativeConflict` (`mode = "contested_post_info"`). -/
  residualConflictLowerBound : Option ℚ

/-- Number of actions on nonempty conception tables. -/
def RawConceptionRobustness.nA (r : RawConceptionRobustness) : ℕ :=
  (r.payoffs.headD []).tail.length + 1

/-- Number of states on nonempty priors. -/
def RawConceptionRobustness.nS (r : RawConceptionRobustness) : ℕ :=
  r.prior.tail.length + 1

/-- Number of conceptions on nonempty conception families. -/
def RawConceptionRobustness.nC (r : RawConceptionRobustness) : ℕ :=
  r.payoffs.tail.length + 1

/-- Family of payoff tables indexed over nonempty `Fin nC`, `Fin nA`, `Fin nS`. -/
def RawConceptionRobustness.U (r : RawConceptionRobustness)
    (c : Fin r.nC) : Fin r.nA → Fin r.nS → ℚ :=
  table (r.payoffs.getD c.1 []) r.nA r.nS

/-- Prior over states. -/
def RawConceptionRobustness.p (r : RawConceptionRobustness) : Fin r.nS → ℚ :=
  vec r.prior r.nS

/-- Exact check for one pairwise-contested state witness. -/
def RawConceptionRobustness.witnessOk (r : RawConceptionRobustness)
    (w : RawContestedWitness) : Prop :=
  ∃ (hs : w.state < r.nS) (hc1 : w.c1 < r.nC) (hc2 : w.c2 < r.nC)
    (ha1 : w.a1 < r.nA) (ha2 : w.a2 < r.nA),
    let s : Fin r.nS := ⟨w.state, hs⟩
    let c1 : Fin r.nC := ⟨w.c1, hc1⟩
    let c2 : Fin r.nC := ⟨w.c2, hc2⟩
    let a1 : Fin r.nA := ⟨w.a1, ha1⟩
    let a2 : Fin r.nA := ⟨w.a2, ha2⟩
    IsStateOptimal (r.U c1) s a1 ∧
    IsStateOptimal (r.U c2) s a2 ∧
    r.U c1 a2 s < r.U c1 a1 s ∧
    r.U c2 a1 s < r.U c2 a2 s ∧
    ∀ a : Fin r.nA, r.U c1 a s < r.U c1 a1 s ∨ r.U c2 a s < r.U c2 a2 s

instance (r : RawConceptionRobustness) (w : RawContestedWitness) :
    Decidable (r.witnessOk w) := by
  unfold RawConceptionRobustness.witnessOk; infer_instance

/-- Sum of prior probabilities on the witness states. -/
def RawConceptionRobustness.witnessMass (r : RawConceptionRobustness)
    (ws : List RawContestedWitness) : ℚ :=
  (ws.map fun w => r.prior.getD w.state 0).sum

/-- Mode-specific acceptance predicate for `"conception-robustness/1"`. -/
def RawConceptionRobustness.ModeMatches (r : RawConceptionRobustness) : Prop :=
  if r.mode = "unanimous" then
    match r.unanimousAction, r.contestedWitnesses, r.consensusUpperBound,
        r.residualConflictLowerBound with
    | some a, none, none, none =>
      ∃ ha : a < r.nA, IsUnanimousOptimal r.U r.p ⟨a, ha⟩
    | _, _, _, _ => False
  else if r.mode = "contested_post_info" then
    match r.unanimousAction, r.contestedWitnesses, r.consensusUpperBound,
        r.residualConflictLowerBound with
    | none, some ws, some ub, some lb =>
      0 < ws.length ∧
      (ws.map (·.state)).Nodup ∧
      (∀ w ∈ ws, r.witnessOk w) ∧
      lb = r.witnessMass ws ∧
      ub = 1 - lb ∧
      0 < lb
    | _, _, _, _ => False
  else False

instance (r : RawConceptionRobustness) : Decidable r.ModeMatches := by
  unfold RawConceptionRobustness.ModeMatches IsUnanimousOptimal
  by_cases h1 : r.mode = "unanimous"
  · simp only [h1, ↓reduceIte]
    cases r.unanimousAction <;> cases r.contestedWitnesses <;>
      cases r.consensusUpperBound <;> cases r.residualConflictLowerBound <;>
      infer_instance
  · by_cases h2 : r.mode = "contested_post_info"
    · simp only [h2, ↓reduceIte]
      cases r.unanimousAction <;> cases r.contestedWitnesses <;>
        cases r.consensusUpperBound <;> cases r.residualConflictLowerBound <;>
        infer_instance
    · simp only [h1, h2, ↓reduceIte]; infer_instance

/-- What the `"conception-robustness/1"` checker decides. -/
def RawConceptionRobustness.Accepts (r : RawConceptionRobustness) : Prop :=
  0 < r.payoffs.length ∧
  0 < (r.payoffs.headD []).length ∧
  0 < r.prior.length ∧
  (∀ c : Fin r.payoffs.length, rect (r.payoffs.get c) r.nA r.nS = true) ∧
  NonnegPrior r.p ∧ NormalisedPrior r.p ∧
  r.ModeMatches

instance (r : RawConceptionRobustness) : Decidable r.Accepts := by
  unfold RawConceptionRobustness.Accepts; infer_instance

/-- The `"conception-robustness/1"` checker run by `lake exe check_certificate`. -/
def checkConceptionRobustness (r : RawConceptionRobustness) : Bool := decide r.Accepts

/-- **Soundness of `"conception-robustness/1"`.** If accepted:
* the prior is a valid probability vector;
* in `"unanimous"` mode, `unanimousAction` is Bayes-optimal under every generator conception
  and under every nonnegative convex combination in `conv(C)` (`unanimous_optimal_convex_hull`);
* in `"contested_post_info"` mode, `postInfoConsensusProb r.U r.p ≤ ub < 1` and
  `0 < lb ≤ residualNormativeConflict r.U r.p` (`separating_pair_bounds_consensus`). -/
theorem RawConceptionRobustness.accepts_sound {r : RawConceptionRobustness}
    (h : checkConceptionRobustness r = true) :
    NonnegPrior r.p ∧ NormalisedPrior r.p ∧
      (r.mode = "unanimous" ∨ r.mode = "contested_post_info") ∧
      (r.mode = "unanimous" →
        ∃ (a : ℕ) (ha : a < r.nA),
          r.unanimousAction = some a ∧
          IsUnanimousOptimal r.U r.p ⟨a, ha⟩ ∧
          ∀ w : Fin r.nC → ℚ, (∀ c, 0 ≤ w c) →
            IsBayes (weightedPayoff w r.U) r.p ⟨a, ha⟩) ∧
      (r.mode = "contested_post_info" →
        ∃ (ub lb : ℚ),
          r.consensusUpperBound = some ub ∧
          r.residualConflictLowerBound = some lb ∧
          0 < lb ∧
          ub = 1 - lb ∧
          postInfoConsensusProb r.U r.p ≤ ub ∧
          lb ≤ residualNormativeConflict r.U r.p ∧
          postInfoConsensusProb r.U r.p < 1) := by
  have h' : r.Accepts := of_decide_eq_true h
  obtain ⟨-, -, -, -, hp0, hp1, hmode⟩ := h'
  have hdisj : r.mode = "unanimous" ∨ r.mode = "contested_post_info" := by
    unfold RawConceptionRobustness.ModeMatches at hmode
    by_cases h1 : r.mode = "unanimous"
    · exact Or.inl h1
    · by_cases h2 : r.mode = "contested_post_info"
      · exact Or.inr h2
      · simp [h1, h2] at hmode
  refine ⟨hp0, hp1, hdisj, ?_, ?_⟩
  · intro hm1
    unfold RawConceptionRobustness.ModeMatches at hmode
    simp only [hm1, ↓reduceIte] at hmode
    cases hua : r.unanimousAction <;> cases hcw : r.contestedWitnesses <;>
      cases hub : r.consensusUpperBound <;> cases hlb : r.residualConflictLowerBound
    all_goals simp [hua, hcw, hub, hlb] at hmode
    obtain ⟨ha, hunan⟩ := hmode
    exact ⟨_, ha, rfl, hunan, fun w hw => unanimous_optimal_convex_hull r.U r.p hunan hw⟩
  · intro hm2
    unfold RawConceptionRobustness.ModeMatches at hmode
    simp only [hm2, ↓reduceIte] at hmode
    cases hua : r.unanimousAction <;> cases hcw : r.contestedWitnesses <;>
      cases hub : r.consensusUpperBound <;> cases hlb : r.residualConflictLowerBound
    all_goals simp [hua, hcw, hub, hlb] at hmode
    rename_i ws ub lb
    obtain ⟨-, hnodup, hwok, hlb_eq, hub_eq, hlb_pos⟩ := hmode
    have hlt : ∀ w ∈ ws, w.state < r.nS := fun w hw => (hwok w hw).1
    let L : List (Fin r.nS) :=
      ws.attach.map fun x => ⟨x.1.state, hlt x.1 x.2⟩
    have hL_val : L.map Fin.val = ws.map (·.state) := by
      simp [L, List.map_map, Function.comp_def]
    have hL_nodup : L.Nodup := by
      have hnd : (L.map Fin.val).Nodup := hL_val ▸ hnodup
      exact hnd.of_map Fin.val
    have hS_sep : ∀ s ∈ L.toFinset, HasSeparatingPair r.U s := by
      intro s hs
      rw [List.mem_toFinset] at hs
      simp only [L, List.mem_map, List.mem_attach, true_and, Subtype.exists] at hs
      obtain ⟨w, hw, rfl⟩ := hs
      obtain ⟨hs', hc1, hc2, ha1, ha2, -, -, -, -, hdisj_a⟩ := hwok w hw
      exact hasSeparatingPair_of_witness (c₁ := ⟨w.c1, hc1⟩) (c₂ := ⟨w.c2, hc2⟩)
        (a₁ := ⟨w.a1, ha1⟩) (a₂ := ⟨w.a2, ha2⟩) hdisj_a
    have hsum_eq : ∑ s ∈ L.toFinset, r.p s = r.witnessMass ws := by
      rw [List.sum_toFinset _ hL_nodup]
      unfold RawConceptionRobustness.witnessMass RawConceptionRobustness.p vec
      have hmap : L.map (fun s : Fin r.nS => r.prior.getD s.1 0) =
          ws.map (fun w => r.prior.getD w.state 0) := by
        simp [L, List.map_map, Function.comp_def]
      rw [hmap]
    obtain ⟨hcons_le, hres_ge⟩ :=
      separating_pair_bounds_consensus r.U hp0 hp1 L.toFinset hS_sep
    rw [hsum_eq, ← hlb_eq] at hcons_le hres_ge
    refine ⟨ub, lb, rfl, rfl, hlb_pos, hub_eq, ?_, hres_ge, ?_⟩
    · rw [hub_eq]; exact hcons_le
    · linarith

end DecisionAnalysisProofs.Certificate
