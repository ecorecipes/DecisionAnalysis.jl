/-
`lake exe check_certificate FILE.json`

Reads one JSON document, parses it with `Lean.Json.parse`, and dispatches on its `"schema"`:

* `"decision-certificate/1"` (written by DecisionAnalysis.jl's `export_decision_certificate`,
  `src/certificates.jl`): decoded to `Certificate.Raw` and decided by `Certificate.check`
  (`DecisionAnalysisProofs/Certificate/Check.lean`). Theorem `Certificate.certificate_spec`
  applies to every accepted document: each claim equals the verified definition over ℚ.
* `"garbling-witness/1"`: `{"experiment", "garbled", "garbling"}`, the two likelihoods (rows
  are signals, columns are states) and the matrix `G[z'][z] = P(z' | z)` returned by
  `is_garbling_of`; decided by `Certificate.checkGarbling`
  (`DecisionAnalysisProofs/Certificate/Witness.lean`, theorem `RawGarbling.accepts_sound`).
* `"e-admissible-witness/1"`: `{"payoff", "priors", "weights", "prior", "action"}`, the payoff
  table (rows are actions), the extreme points of the credal set (one per row), the convex
  weights, the witness prior and the zero-based action index; decided by
  `Certificate.checkEAdmissible` (theorem `RawEAdmissible.accepts_sound`).
* `"not-e-admissible-witness/1"`: `{"payoff", "priors", "action", "mixed_action"}`, the payoff
  table, the extreme points, the zero-based action index and a probability vector over actions
  whose expected utility is strictly larger than the action's at every extreme point; decided
  by `Certificate.checkNotEAdmissible`
  (`DecisionAnalysisProofs/Certificate/Refutation.lean`, theorem
  `RawNotEAdmissible.accepts_sound`: the action is not E-admissible).
* `"not-garbling-witness/1"`: `{"experiment", "garbled", "payoff", "prior"}`, the two
  likelihoods and a decision problem (payoff table, rows are actions; prior) in which deciding
  after `garbled` is worth strictly more than after `experiment`; decided by
  `Certificate.checkNotGarbling` (theorem `RawNotGarbling.accepts_sound`: `garbled` is not a
  garbling of `experiment`).

Every number is a JSON string `"n/d"` or `"n"` (a JSON integer is also accepted); indices are
JSON integers counted from zero. The exit code is 0 exactly when the document is well formed
and the proved checker accepts it; 1 when it is rejected; 2 when the file cannot be read or
decoded (wrong schema, ragged matrix, label counts that do not match, a number that is not a
rational).

The parse, the decoding into `Raw*` structures and the printing below are trusted, not proved.
The verdict is the value of the proved checker, and the per-claim lines are `decide`s of the
conjuncts of `Certificate.CoreMatches` and `Certificate.InfoMatches`.
-/
import DecisionAnalysisProofs.Certificate.Track3
import Lean.Data.Json.Parser

set_option autoImplicit false

open Lean DecisionAnalysisProofs DecisionAnalysisProofs.Certificate

def verdict (b : Bool) : String := if b then "ok" else "FAIL"

/-- `"n/d"` or `"n"` as a rational. -/
def parseRat (s : String) : Except String ℚ :=
  match s.splitOn "/" with
  | [n] =>
    match n.toInt? with
    | some i => pure (i : ℚ)
    | none => throw s!"not a rational: {s.quote}"
  | [n, d] =>
    match n.toInt?, d.toNat? with
    | some i, some k =>
      if k = 0 then throw s!"zero denominator: {s.quote}" else pure ((i : ℚ) / (k : ℚ))
    | _, _ => throw s!"not a rational: {s.quote}"
  | _ => throw s!"not a rational: {s.quote}"

def ratOfJson : Json → Except String ℚ
  | .str s => parseRat s
  | .num n => if n.exponent = 0 then pure (n.mantissa : ℚ) else throw "numbers must be exact"
  | _ => throw "expected a rational as a string"

def ratList (j : Json) : Except String (List ℚ) := do
  let arr ← j.getArr?
  arr.toList.mapM ratOfJson

def ratMatrix (j : Json) : Except String (List (List ℚ)) := do
  let arr ← j.getArr?
  arr.toList.mapM ratList

def natList (j : Json) : Except String (List ℕ) := do
  let arr ← j.getArr?
  arr.toList.mapM fun x => x.getNat?

def field (j : Json) (k : String) : Except String Json :=
  match j.getObjVal? k with
  | .ok v => pure v
  | .error _ => throw s!"missing field {k.quote}"

def optField (j : Json) (k : String) : Option Json :=
  match j.getObjVal? k with
  | .ok v => some v
  | .error _ => none

def labelCount (j : Json) (k : String) : Except String ℕ := do
  let arr ← (← field j k).getArr?
  for x in arr do
    let _ ← x.getStr?
  pure arr.size

def requireRect (what : String) (rows : List (List ℚ)) (n m : ℕ) : Except String Unit :=
  if rect rows n m then pure () else throw s!"{what} is not a {n} by {m} matrix"

def decodeCertificate (j : Json) : Except String Raw := do
  let nA ← labelCount j "actions"
  let nS ← labelCount j "states"
  let payoff ← ratMatrix (← field j "payoff")
  let prior ← ratList (← field j "prior")
  if nA = 0 ∨ nS = 0 then throw "a certificate needs at least one action and one state"
  requireRect "payoff" payoff nA nS
  if prior.length ≠ nS then throw s!"prior has {prior.length} entries for {nS} states"
  let likelihood ← match optField j "likelihood" with
    | none =>
      if (optField j "signals").isSome then throw "signals without likelihood" else pure none
    | some l => do
      let nZ ← labelCount j "signals"
      let rows ← ratMatrix l
      requireRect "likelihood" rows nZ nS
      pure (some rows)
  let c ← field j "claims"
  let optRat (k : String) : Except String (Option ℚ) :=
    match optField c k with
    | none => pure none
    | some v => do pure (some (← ratOfJson v))
  pure
    { payoff, prior, likelihood,
      claims :=
        { expectedUtility := ← ratList (← field c "expected_utility")
          actNowValue := ← ratOfJson (← field c "act_now_value")
          bayesActions := ← natList (← field c "bayes_actions")
          regret := ← ratMatrix (← field c "regret")
          expectedRegret := ← ratList (← field c "expected_regret")
          maxRegret := ← ratList (← field c "max_regret")
          minimaxRegretActions := ← natList (← field c "minimax_regret_actions")
          evpi := ← ratOfJson (← field c "evpi")
          valueWithInformation := ← optRat "value_with_information"
          evsi := ← optRat "evsi" } }

def decodeGarbling (j : Json) : Except String RawGarbling := do
  let experiment ← ratMatrix (← field j "experiment")
  let garbled ← ratMatrix (← field j "garbled")
  let garbling ← ratMatrix (← field j "garbling")
  pure { nStates := (experiment.headD []).length, experiment, garbled, garbling }

def decodeEAdmissible (j : Json) : Except String RawEAdmissible := do
  pure
    { payoff := ← ratMatrix (← field j "payoff")
      priors := ← ratMatrix (← field j "priors")
      weights := ← ratList (← field j "weights")
      prior := ← ratList (← field j "prior")
      action := ← (← field j "action").getNat? }

def decodeNotEAdmissible (j : Json) : Except String RawNotEAdmissible := do
  let payoff ← ratMatrix (← field j "payoff")
  pure
    { nStates := (payoff.headD []).length
      payoff
      priors := ← ratMatrix (← field j "priors")
      mixedAction := ← ratList (← field j "mixed_action")
      action := ← (← field j "action").getNat? }

def decodeNotGarbling (j : Json) : Except String RawNotGarbling := do
  let experiment ← ratMatrix (← field j "experiment")
  pure
    { nStates := (experiment.headD []).length
      experiment
      garbled := ← ratMatrix (← field j "garbled")
      payoff := ← ratMatrix (← field j "payoff")
      prior := ← ratList (← field j "prior") }

def decodeRedundantGenerator (j : Json) : Except String RawRedundantGenerator := do
  let priors ← ratMatrix (← field j "priors")
  pure
    { nStates := (priors.headD []).length
      priors
      generator := ← (← field j "generator").getNat?
      weights := ← ratList (← field j "weights") }

def decodeDominatedBy (j : Json) : Except String (List (ℕ × ℕ)) := do
  let arr ← j.getArr?
  arr.toList.mapM fun item => do
    let pair ← item.getArr?
    if pair.size ≠ 2 then throw "each dominated_by entry must be a [action, dominator] pair"
    let a ← pair[0]!.getNat?
    let b ← pair[1]!.getNat?
    pure (a, b)

def decodeStochasticDominance (j : Json) : Except String RawStochasticDominance := do
  let nA ← labelCount j "actions"
  let nS ← labelCount j "states"
  let payoff ← ratMatrix (← field j "payoff")
  let prior ← ratList (← field j "prior")
  if nA = 0 ∨ nS = 0 then throw "needs at least one action and one state"
  requireRect "payoff" payoff nA nS
  if prior.length ≠ nS then throw s!"prior has {prior.length} entries for {nS} states"
  let order ← (← field j "order").getNat?
  let c ← field j "claims"
  pure
    { payoff
      prior
      order
      undominated := ← natList (← field c "undominated")
      dominatedBy := ← decodeDominatedBy (← field c "dominated_by") }

def decodeInfoGap (j : Json) : Except String RawInfoGap := do
  let nS ← labelCount j "states"
  let payoffRow ← ratList (← field j "payoff_row")
  let prior ← ratList (← field j "prior")
  let shift ← ratList (← field j "shift")
  if nS = 0 then throw "needs at least one state"
  if payoffRow.length ≠ nS then throw s!"payoff_row has {payoffRow.length} entries for {nS} states"
  if prior.length ≠ nS then throw s!"prior has {prior.length} entries for {nS} states"
  if shift.length ≠ nS then throw s!"shift has {shift.length} entries for {nS} states"
  pure
    { payoffRow
      prior
      requirement := ← ratOfJson (← field j "requirement")
      horizon := ← ratOfJson (← field j "horizon")
      threshold := ← ratOfJson (← field j "threshold")
      shift }

def decodeGuardrail (j : Json) : Except String RawGuardrail := do
  let nA ← labelCount j "actions"
  let nS ← labelCount j "states"
  let nG ← labelCount j "guardrail_names"
  if nA = 0 ∨ nS = 0 ∨ nG = 0 then
    throw "needs at least one action, state, and guardrail"
  let payoff ← ratMatrix (← field j "payoff")
  requireRect "payoff" payoff nA nS
  let prior ← ratList (← field j "prior")
  if prior.length ≠ nS then throw s!"prior has {prior.length} entries for {nS} states"
  let gArr ← (← field j "guardrail_payoffs").getArr?
  let guardrailPayoffs ← gArr.toList.mapM ratMatrix
  if guardrailPayoffs.length ≠ nG then
    throw s!"guardrail_payoffs has {guardrailPayoffs.length} matrices for {nG} guardrails"
  for gm in guardrailPayoffs do
    requireRect "guardrail_payoff" gm nA nS
  let thresholds ← ratList (← field j "thresholds")
  let confidences ← ratList (← field j "confidences")
  let mixedPolicy ← ratList (← field j "mixed_policy")
  let dualY ← ratList (← field j "dual_y")
  pure
    { payoff
      prior
      guardrailPayoffs
      thresholds
      confidences
      naiveValue := ← ratOfJson (← field j "naive_value")
      mixedPolicy
      mixedValue := ← ratOfJson (← field j "mixed_value")
      shadowCostMixed := ← ratOfJson (← field j "shadow_cost_mixed")
      dualY0 := ← ratOfJson (← field j "dual_y0")
      dualY }

def decodeVOI (j : Json) : Except String RawVOI := do
  let nA ← labelCount j "actions"
  let nS ← labelCount j "states"
  if nA = 0 ∨ nS = 0 then throw "needs at least one action and one state"
  let payoff ← ratMatrix (← field j "payoff")
  requireRect "payoff" payoff nA nS
  let prior ← ratList (← field j "prior")
  if prior.length ≠ nS then throw s!"prior has {prior.length} entries for {nS} states"
  let optRat (k : String) : Except String (Option ℚ) :=
    match optField j k with
    | none => pure none
    | some v => do pure (some (← ratOfJson v))
  let optBool (k : String) : Except String (Option Bool) :=
    match optField j k with
    | none => pure none
    | some v => do pure (some (← v.getBool?))
  let partition ← match optField j "partition" with
    | none => pure none
    | some v => do pure (some (← natList v))
  let evppi ← optRat "evppi"
  let likelihood ← match optField j "likelihood" with
    | none =>
      if (optField j "signals").isSome then throw "signals without likelihood" else pure none
    | some l => do
      let nZ ← labelCount j "signals"
      let rows ← ratMatrix l
      requireRect "likelihood" rows nZ nS
      pure (some rows)
  let cost ← optRat "cost"
  let valueWithInformation ← optRat "value_with_information"
  let evsi ← optRat "evsi"
  let enbs ← optRat "enbs"
  let jointLikelihood1 ← match optField j "joint_likelihood_1" with
    | none =>
      if (optField j "joint_signals_1").isSome then throw "joint_signals_1 without joint_likelihood_1"
      else pure none
    | some l => do
      let nZ1 ← labelCount j "joint_signals_1"
      let rows ← ratMatrix l
      requireRect "joint_likelihood_1" rows nZ1 nS
      pure (some rows)
  let jointLikelihood2 ← match optField j "joint_likelihood_2" with
    | none =>
      if (optField j "joint_signals_2").isSome then throw "joint_signals_2 without joint_likelihood_2"
      else pure none
    | some l => do
      let nZ2 ← labelCount j "joint_signals_2"
      let rows ← ratMatrix l
      requireRect "joint_likelihood_2" rows nZ2 nS
      pure (some rows)
  pure
    { payoff
      prior
      actNowValue := ← ratOfJson (← field j "act_now_value")
      evpi := ← ratOfJson (← field j "evpi")
      partition
      evppi
      likelihood
      cost
      valueWithInformation
      evsi
      enbs
      jointLikelihood1
      jointLikelihood2
      jointEvsi1 := ← optRat "joint_evsi_1"
      jointEvsi2 := ← optRat "joint_evsi_2"
      jointEvsi := ← optRat "joint_evsi"
      jointSynergy := ← optRat "joint_synergy"
      superadditive := ← optBool "superadditive" }

def decodeRobustVOI (j : Json) : Except String RawRobustVOI := do
  let nA ← labelCount j "actions"
  let nS ← labelCount j "states"
  if nA = 0 ∨ nS = 0 then throw "needs at least one action and one state"
  let payoff ← ratMatrix (← field j "payoff")
  requireRect "payoff" payoff nA nS
  let priors ← ratMatrix (← field j "priors")
  if priors.length = 0 then throw "priors cannot be empty"
  requireRect "priors" priors priors.length nS
  let members ← ratList (← field j "members")
  let lowerGenerator ← (← field j "lower_generator").getNat?
  let upperWeights ← ratList (← field j "upper_weights")
  let upperPrior ← ratList (← field j "upper_prior")
  if upperPrior.length ≠ nS then
    throw s!"upper_prior has {upperPrior.length} entries for {nS} states"
  let dualActionWeights ← ratList (← field j "dual_action_weights")
  pure
    { payoff
      priors
      members
      lower := ← ratOfJson (← field j "lower")
      lowerGenerator
      upper := ← ratOfJson (← field j "upper")
      upperWeights
      upperPrior
      dualActionWeights }

def decodeContestedWitness (j : Json) : Except String RawContestedWitness := do
  pure
    { state := ← (← field j "state").getNat?
      c1 := ← (← field j "c1").getNat?
      c2 := ← (← field j "c2").getNat?
      a1 := ← (← field j "a1").getNat?
      a2 := ← (← field j "a2").getNat? }

def decodeConceptionRobustness (j : Json) : Except String RawConceptionRobustness := do
  let mode ← (← field j "mode").getStr?
  let nC ← labelCount j "conceptions"
  let nA ← labelCount j "actions"
  let nS ← labelCount j "states"
  if nC = 0 ∨ nA = 0 ∨ nS = 0 then
    throw "needs at least one conception, action, and state"
  let prior ← ratList (← field j "prior")
  if prior.length ≠ nS then throw s!"prior has {prior.length} entries for {nS} states"
  let pArr ← (← field j "payoffs").getArr?
  let payoffs ← pArr.toList.mapM ratMatrix
  if payoffs.length ≠ nC then
    throw s!"payoffs has {payoffs.length} matrices for {nC} conceptions"
  for pm in payoffs do
    requireRect "payoff" pm nA nS
  let unanimousAction ← match optField j "unanimous_action" with
    | none => pure none
    | some v => do pure (some (← v.getNat?))
  let contestedWitnesses ← match optField j "contested_witnesses" with
    | none => pure none
    | some v => do
      let arr ← v.getArr?
      pure (some (← arr.toList.mapM decodeContestedWitness))
  let optRat (k : String) : Except String (Option ℚ) :=
    match optField j k with
    | none => pure none
    | some v => do pure (some (← ratOfJson v))
  pure
    { mode
      prior
      payoffs
      unanimousAction
      contestedWitnesses
      consensusUpperBound := ← optRat "consensus_upper_bound"
      residualConflictLowerBound := ← optRat "residual_conflict_lower_bound" }

/-- The conjuncts of `CoreMatches` and `InfoMatches`, decided one by one (printing only). -/
def components (I : Instance) (r : Raw) : List (String × Bool) :=
  let c := r.claims
  [("prior nonnegative", decide (NonnegPrior I.p)),
    ("prior sums to one", decide (NormalisedPrior I.p)),
    ("expected_utility", decide (c.expectedUtility = List.ofFn (expectedUtility I.u I.p))),
    ("act_now_value", decide (c.actNowValue = actNowValue I.u I.p)),
    ("bayes_actions", decide (c.bayesActions =
      indicesWhere (fun i => expectedUtility I.u I.p i = actNowValue I.u I.p))),
    ("regret", decide (c.regret = List.ofFn (fun i => List.ofFn (regret I.u i)))),
    ("expected_regret", decide (c.expectedRegret = List.ofFn (expectedRegret I.u I.p))),
    ("max_regret", decide (c.maxRegret = List.ofFn (maxRegret I.u))),
    ("minimax_regret_actions", decide (c.minimaxRegretActions =
      indicesWhere (fun i => maxRegret I.u i = minimaxRegretValue I.u))),
    ("evpi", decide (c.evpi = evpi I.u I.p))] ++
  match r.likelihood with
  | none =>
    [("no information claims without an experiment",
      decide (c.valueWithInformation = none ∧ c.evsi = none))]
  | some rows =>
    let e := kernelOf rows (I.s + 1) rows.length
    [("likelihood column-stochastic", decide (StochasticKernel e)),
      ("value_with_information",
        decide (c.valueWithInformation = some (valueWithInformation I.u I.p e))),
      ("evsi", decide (c.evsi = some (evsi I.u I.p e)))]

def runCertificate (j : Json) : IO UInt32 := do
  match decodeCertificate j with
  | .error e => IO.eprintln s!"malformed certificate: {e}"; return 2
  | .ok r =>
    match r.instance? with
    | none => IO.eprintln "malformed certificate: empty or ragged payoff table"; return 2
    | some I =>
      IO.println s!"schema: decision-certificate/1"
      IO.println s!"actions: {I.a + 1}, states: {I.s + 1}"
      for (name, ok) in components I r do
        IO.println s!"{name}: {verdict ok}"
      let ok := check r
      IO.println s!"accepted: {if ok then "yes" else "no"}"
      if ok then
        IO.println "theorem Certificate.certificate_spec: applies"
        return 0
      else
        return 1

def runGarbling (j : Json) : IO UInt32 := do
  match decodeGarbling j with
  | .error e => IO.eprintln s!"malformed garbling witness: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: garbling-witness/1"
    IO.println s!"states: {r.nStates}, signals: {r.experiment.length}, garbled signals: {r.garbled.length}"
    let shapes := rect r.experiment r.experiment.length r.nStates &&
      rect r.garbled r.garbled.length r.nStates &&
      rect r.garbling r.garbled.length r.experiment.length
    IO.println s!"shapes: {verdict shapes}"
    IO.println s!"experiment column-stochastic: {verdict (decide (StochasticKernel r.e))}"
    IO.println s!"garbling column-stochastic: {verdict (decide (StochasticKernel r.g))}"
    IO.println s!"garbled = garbling * experiment: {verdict (decide (r.e' = garble r.e r.g))}"
    let ok := checkGarbling r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawGarbling.accepts_sound: applies"
      return 0
    else
      return 1

def runEAdmissible (j : Json) : IO UInt32 := do
  match decodeEAdmissible j with
  | .error e => IO.eprintln s!"malformed E-admissibility witness: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: e-admissible-witness/1"
    IO.println s!"actions: {r.payoff.length}, states: {r.prior.length}, extreme points: {r.weights.length}, action: {r.action}"
    let ok := checkEAdmissible r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawEAdmissible.accepts_sound: applies"
      return 0
    else
      return 1

def runNotEAdmissible (j : Json) : IO UInt32 := do
  match decodeNotEAdmissible j with
  | .error e => IO.eprintln s!"malformed not-E-admissible witness: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: not-e-admissible-witness/1"
    IO.println s!"actions: {r.mixedAction.length}, states: {r.nStates}, extreme points: {r.priors.length}, action: {r.action}"
    let shapes := rect r.payoff r.mixedAction.length r.nStates &&
      rect r.priors r.priors.length r.nStates
    IO.println s!"shapes: {verdict shapes}"
    IO.println s!"extreme points are probability vectors: {verdict (decide (∀ i, NonnegPrior (r.P i) ∧ NormalisedPrior (r.P i)))}"
    let m := vec r.mixedAction r.mixedAction.length
    IO.println s!"mixed action is a probability vector: {verdict (decide ((∀ b, 0 ≤ m b) ∧ ∑ b, m b = 1))}"
    let ok := checkNotEAdmissible r
    IO.println s!"mixed action strictly better at every extreme point: {verdict ok}"
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawNotEAdmissible.accepts_sound: applies"
      return 0
    else
      return 1

def runNotGarbling (j : Json) : IO UInt32 := do
  match decodeNotGarbling j with
  | .error e => IO.eprintln s!"malformed not-a-garbling witness: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: not-garbling-witness/1"
    IO.println s!"states: {r.nStates}, signals: {r.experiment.length}, garbled signals: {r.garbled.length}, actions: {r.payoff.length}"
    let shapes := rect r.payoff (r.payoff.tail.length + 1) r.nStates &&
      rect r.experiment r.experiment.length r.nStates &&
      rect r.garbled r.garbled.length r.nStates && r.prior.length == r.nStates
    IO.println s!"shapes: {verdict shapes}"
    IO.println s!"experiment column-stochastic: {verdict (decide (StochasticKernel r.e))}"
    IO.println s!"garbled column-stochastic: {verdict (decide (StochasticKernel r.e'))}"
    IO.println s!"prior is a probability vector: {verdict (decide (NonnegPrior r.p ∧ NormalisedPrior r.p))}"
    IO.println s!"value(garbled) > value(experiment): {verdict (decide (valueWithInformation r.u r.p r.e < valueWithInformation r.u r.p r.e'))}"
    let ok := checkNotGarbling r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawNotGarbling.accepts_sound: applies"
      return 0
    else
      return 1

def runRedundantGenerator (j : Json) : IO UInt32 := do
  match decodeRedundantGenerator j with
  | .error e => IO.eprintln s!"malformed redundant-generator witness: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: redundant-generator-witness/1"
    IO.println s!"generators: {r.priors.length}, states: {r.nStates}, generator: {r.generator}"
    let ok := checkRedundantGenerator r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawRedundantGenerator.accepts_sound: applies"
      return 0
    else
      return 1

def runStochasticDominance (j : Json) : IO UInt32 := do
  match decodeStochasticDominance j with
  | .error e => IO.eprintln s!"malformed stochastic-dominance certificate: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: stochastic-dominance-certificate/1"
    IO.println s!"actions: {r.payoff.length}, states: {r.prior.length}, order: {r.order}"
    let ok := checkStochasticDominance r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawStochasticDominance.accepts_sound: applies"
      return 0
    else
      return 1

def runInfoGap (j : Json) : IO UInt32 := do
  match decodeInfoGap j with
  | .error e => IO.eprintln s!"malformed info-gap certificate: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: info-gap-certificate/1"
    IO.println s!"states: {r.payoffRow.length}, horizon: {r.horizon}, requirement: {r.requirement}"
    let ok := checkInfoGap r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawInfoGap.accepts_sound: applies"
      return 0
    else
      return 1

def runGuardrail (j : Json) : IO UInt32 := do
  match decodeGuardrail j with
  | .error e => IO.eprintln s!"malformed guardrail certificate: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: guardrail-certificate/1"
    IO.println s!"actions: {r.payoff.length}, states: {r.prior.length}, guardrails: {r.guardrailPayoffs.length}, shadow_cost_mixed: {r.shadowCostMixed}"
    let ok := checkGuardrail r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawGuardrail.accepts_sound: applies"
      return 0
    else
      return 1

def runVOI (j : Json) : IO UInt32 := do
  match decodeVOI j with
  | .error e => IO.eprintln s!"malformed VOI certificate: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: voi-certificate/1"
    IO.println s!"actions: {r.payoff.length}, states: {r.prior.length}, evpi: {r.evpi}"
    let ok := checkVOI r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawVOI.accepts_sound: applies"
      return 0
    else
      return 1

def runRobustVOI (j : Json) : IO UInt32 := do
  match decodeRobustVOI j with
  | .error e => IO.eprintln s!"malformed robust VOI certificate: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: robust-voi-certificate/1"
    IO.println s!"actions: {r.payoff.length}, states: {r.upperPrior.length}, generators: {r.priors.length}, envelope: [{r.lower}, {r.upper}]"
    let ok := checkRobustVOI r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawRobustVOI.accepts_sound: applies"
      return 0
    else
      return 1

def runConceptionRobustness (j : Json) : IO UInt32 := do
  match decodeConceptionRobustness j with
  | .error e => IO.eprintln s!"malformed conception-robustness certificate: {e}"; return 2
  | .ok r =>
    IO.println s!"schema: conception-robustness/1"
    IO.println s!"mode: {r.mode}, conceptions: {r.payoffs.length}, actions: {(r.payoffs.headD []).length}, states: {r.prior.length}"
    let ok := checkConceptionRobustness r
    IO.println s!"accepted: {if ok then "yes" else "no"}"
    if ok then
      IO.println "theorem Certificate.RawConceptionRobustness.accepts_sound: applies"
      return 0
    else
      return 1

def main (args : List String) : IO UInt32 := do
  match args with
  | [path] =>
    match ← (IO.FS.readFile path).toBaseIO with
    | .error e => IO.eprintln s!"cannot read {path}: {e}"; return 2
    | .ok text =>
      match Json.parse text with
      | .error e => IO.eprintln s!"not JSON: {e}"; return 2
      | .ok j =>
        match (field j "schema").bind fun s => s.getStr? with
        | .ok "decision-certificate/1" => runCertificate j
        | .ok "garbling-witness/1" => runGarbling j
        | .ok "e-admissible-witness/1" => runEAdmissible j
        | .ok "not-e-admissible-witness/1" => runNotEAdmissible j
        | .ok "not-garbling-witness/1" => runNotGarbling j
        | .ok "redundant-generator-witness/1" => runRedundantGenerator j
        | .ok "stochastic-dominance-certificate/1" => runStochasticDominance j
        | .ok "info-gap-certificate/1" => runInfoGap j
        | .ok "guardrail-certificate/1" => runGuardrail j
        | .ok "voi-certificate/1" => runVOI j
        | .ok "robust-voi-certificate/1" => runRobustVOI j
        | .ok "conception-robustness/1" => runConceptionRobustness j
        | .ok s => IO.eprintln s!"unknown schema {s.quote}"; return 2
        | .error e => IO.eprintln s!"malformed document: {e}"; return 2
  | _ =>
    IO.eprintln "usage: check_certificate FILE.json"
    return 2
