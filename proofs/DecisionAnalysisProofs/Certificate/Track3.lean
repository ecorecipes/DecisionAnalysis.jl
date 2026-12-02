import DecisionAnalysisProofs.Certificate.Refutation
import DecisionAnalysisProofs.Finite.StochasticDominance
import DecisionAnalysisProofs.Finite.InfoGap
import DecisionAnalysisProofs.Finite.ImplementationAndModel
import DecisionAnalysisProofs.Finite.Guardrails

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

end DecisionAnalysisProofs.Certificate
