import SafeTensors.AWQMatrix
import SafeTensors.AWQGeneration
import Lean.Data.Json

/-! A bounded local recheck of AWQ observations. All offsets are into a
single in-memory snapshot, including the header used to validate them. -/

open Lean SafeTensors SafeTensors.AWQ

private def usage :=
  "Usage: awq-check [--] observations.safetensors\n" ++
  "       awq-check --matrix [--] conversion.safetensors\n" ++
  "       awq-check --trace [--] generation.safetensors\n" ++
  "Check one AWQ group, a complete matrix or two full greedy score traces."

private def maxFile := 5_000_000
private def maxHeader := 64_000
private def maxMatrix := 75_000_000

private def find (r : Inspection) (name : String) : Except String Tensor := do
  let some t := r.tensors.find? (·.name == name) | throw s!"missing tensor {name}"
  return t

private def loadField {a b w : Nat} (r : Inspection) (file : ByteArray)
    (name : String) (dtype : DType) (shape : List Nat) : Except String (Field a b w) := do
  let t ← find r name
  if t.dtype != dtype || t.shape != shape then
    throw s!"{name} must have dtype {dtype.tag} and shape {shape}"
  let (lo, hi) := t.fileOffsets r.headerBytes
  let data := file.extract lo hi
  if ok : data.size = a * b * w then return ⟨data, ok⟩
  else throw s!"invalid byte length for {name}"

private def observations (r : Inspection) (file : ByteArray) (packs : Nat)
    (name : String) : Except String (Observations packs) := do
  let n := 8 * packs
  return {
    packed := ← loadField r file (name ++ ".B") .U8 [n,1,64]
    zeros := ← loadField r file (name ++ ".zeros") .U8 [n,1]
    basis := ← loadField r file (name ++ ".basis") .F32 [128,n]
    ones := ← loadField r file (name ++ ".ones") .F32 [1,n] }

private def header (file : ByteArray) : Except String Inspection := do
  let pre := (file.extract 0 8).toList
  let .ok ⟨size, _⟩ := headerLength pre file.size | throw "invalid Safetensors prefix"
  if size > maxHeader then throw "observation header exceeds 64000 bytes"
  let .ok r := inspectHeader pre (file.extract 8 (8 + size)) file.size
    | throw "invalid Safetensors header or layout"
  return r

private def decode (file : ByteArray) : Except String (Σ n, Group n) := do
  let r ← header file
  if r.tensors.length != 13 then throw "expected exactly 13 observation tensors"
  let [1, packs] := (← find r "raw.qzeros").shape | throw "expected raw.qzeros shape [1,packs]"
  if packs == 0 || packs > 448 then throw "expected 1 to 448 complete output packs"
  let n := 8 * packs
  let a : Field n 1 4 ← loadField r file "correct.scales" .F32 [n,1]
  let b : Field n 1 4 ← loadField r file "naive.scales" .F32 [n,1]
  if a.data != b.data then throw "the two graphs must use identical scale bits"
  return ⟨packs, {
    qweight := ← loadField r file "raw.qweight" .I32 [128,packs]
    qzeros := ← loadField r file "raw.qzeros" .I32 [1,packs]
    scales := ← loadField r file "raw.scales" .F16 [1,n]
    widened := a
    correct := ← observations r file packs "correct"
    naive := ← observations r file packs "naive" }⟩

private def diagnose {n : Nat} (g : Group n) (p : Fin n) : String := Id.run do
  let start := 8 * p.val
  let a := g.params p
  if !a.check then
    return s!"invalid scale or zero point in outputs [{start},{start + 8})"
  for i in List.finRange 64 do
    for j in List.finRange 8 do
      for bad in [false, true] do
        if !(g.packetAt p i).checkAt a bad j then
          let graph := if bad then "naive" else "correct"
          return s!"{graph} packed byte or basis output mismatch at rows {2*i.val} and {2*i.val+1}, column {start+j.val}"
  return s!"all-ones output mismatch in columns [{start},{start + 8})"

private def summarize {n : Nat} (g : Group n) : Except String Json := do
  if let some p := g.failure then throw (diagnose g p)
  let dense := (List.finRange (8*n)).countP fun j =>
    (g.correct.ones.word 0 j).bits != (g.naive.ones.word 0 j).bits
  return Json.mkObj [("ok", toJson true), ("shape", toJson [128,8*n]),
    ("packs", toJson n), ("checked_coefficients", toJson (128 * 8 * n)),
    ("naive_mismatches", toJson g.errorCount), ("ones_naive_mismatches", toJson dense)]

private def matrixFailure {h n : Nat} (a : Matrix h n) : String := Id.run do
  for g in List.finRange (2*h) do
    for p in List.finRange n do
      for j in List.finRange 8 do
        if !(a.checkColumn g p j) then
          let col := 8 * p.val + j.val
          for i in List.finRange 64 do
            if !(a.checkByte g p j i) then
              let k := 128 * g.val + 2 * i.val
              return s!"B mismatch at inputs {k} and {k+1}, output {col}"
          return s!"scale or zero-point mismatch at group {g.val}, output {col}"
  return "conversion mismatch"

private def matrix (file : ByteArray) : Except String Json := do
  let r ← header file
  if r.tensors.length != 6 then throw "expected six matrix tensors"
  let [groups, packs] := (← find r "raw.qzeros").shape | throw "expected a matrix of zero points"
  if groups == 0 || groups % 2 != 0 || groups > 148 || packs == 0 || packs > 2368 then
    throw "expected 2 to 148 groups in pairs and 1 to 2368 output packs"
  let pairs := groups / 2
  let n := 8 * packs
  let k := 128 * groups
  let a : Matrix pairs packs := {
    qweight := ← loadField r file "raw.qweight" .I32 [k,packs]
    qzeros := ← loadField r file "raw.qzeros" .I32 [groups,packs]
    scales := ← loadField r file "raw.scales" .F16 [groups,n]
    packed := ← loadField r file "B" .U8 [n,groups,64]
    zeros := ← loadField r file "zeros" .U8 [n,pairs]
    widened := ← loadField r file "scales" .F32 [n,groups] }
  if !a.check then throw (matrixFailure a)
  return Json.mkObj [("ok", toJson true), ("shape", toJson [k,n]),
    ("groups", toJson groups), ("checked_coefficients", toJson (k*n))]

private def recordJson (r : Greedy.Record) : Json :=
  Json.mkObj [("token", toJson r.token), ("runner", toJson r.second),
    ("runtime_bits", toJson r.winnerBits), ("runner_bits", toJson r.secondBits),
    ("reference_bits", toJson r.referenceBits), ("margin_units", toJson r.margin),
    ("max_error_units", toJson r.error), ("stable", toJson r.stable)]

private def traceFile (file : ByteArray) : Except String Json := do
  let r ← header file
  if r.tensors.length != 4 then throw "expected four generation tensors"
  let [steps, vocab] := (← find r "runtime").shape | throw "expected rank-two scores"
  if steps == 0 || steps > 48 || vocab < 2 || vocab > 152064 then
    throw "expected 1..48 steps and a vocabulary of 2..152064 tokens"
  let t : Greedy.Trace steps vocab := {
    runtime := ← loadField r file "runtime" .F32 [steps,vocab]
    reference := ← loadField r file "reference" .F32 [steps,vocab]
    tokens := ← loadField r file "tokens" .U32 [steps,1]
    runners := ← loadField r file "runners" .U32 [steps,1] }
  let some records := t.check | do
    for i in List.finRange steps do
      if (t.checkRow i).isNone then
        throw s!"step {i.val}: invalid scores, winner, runner-up or stop position"
    throw "trace rejected"
  let some last := records.getLast? | throw "missing generation steps"
  return Json.mkObj [("ok", toJson true), ("shape", toJson [steps,vocab]),
    ("checked_pairs", toJson (steps * vocab)), ("complete", toJson (Greedy.stop last.token)),
    ("stable_steps", toJson (records.countP Greedy.Record.stable)),
    ("records", toJson (records.map recordJson))]

private inductive Mode where
  | group
  | matrix
  | trace

private def inspect (path : System.FilePath) (mode : Mode) : IO (Except String Json) := do
  let stat ← path.metadata
  if stat.type != .file then return .error "expected a regular file"
  let n := stat.byteSize.toNat
  let limit := match mode with
    | .group => maxFile
    | .matrix => maxMatrix
    | .trace => 64_000_000
  if n > limit then return .error s!"file exceeds {limit} bytes"
  IO.FS.withFile path .read fun f => do
    let data ← readBytes f (n + 1)
    if data.size != n then return .error "observation size changed while reading"
    match mode with
    | .group => return (decode data).bind fun ⟨_,g⟩ => summarize g
    | .matrix => return matrix data
    | .trace => return traceFile data

def main (args : List String) : IO UInt32 := do
  if args == ["--help"] || args == ["-h"] then
    IO.println usage
    return 0
  let (mode, args) := match args with
    | "--matrix" :: args => (Mode.matrix, args)
    | "--trace" :: args => (Mode.trace, args)
    | args => (Mode.group, args)
  let some path := (match args with
    | ["--", path] => some path
    | [path] => if path.startsWith "-" then none else some path
    | _ => none) | IO.eprintln usage; return 2
  let result ← try inspect path mode catch e => pure (.error e.toString)
  match result with
  | .ok report => IO.println report.compress; return 0
  | .error message =>
    IO.println (Json.mkObj [("ok", toJson false), ("message", toJson message)]).compress
    return 1
