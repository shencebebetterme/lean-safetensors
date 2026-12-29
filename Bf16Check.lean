import SafeTensors.BF16Order
import SafeTensors.BF16Policies
import Lean.Data.Json

/-! Check a BF16 checkpoint against the initializer bytes extracted from
a graph. The optional second representation has a row permutation per
projection and must be safe for every activation byte pair. -/

open Lean SafeTensors SafeTensors.BF16

private def usage :=
  "Usage: bf16-check [--repair] [--] source.safetensors observations.safetensors\n" ++
  "       bf16-check --policies PEAK SCALE [PEAK SCALE ...]\n" ++
  "Use --policies for exhaustive precision checks on decimal BF16 and F32 word pairs."

private structure Snapshot where
  bytes : ByteArray
  info : Inspection

private def read (path : System.FilePath) (limit : Nat) : IO Snapshot := do
  let stat ← path.metadata
  let n := stat.byteSize.toNat
  if stat.type != .file || n > limit then
    throw (IO.userError s!"expected a regular file no larger than {limit} bytes")
  IO.FS.withFile path .read fun f => do
    let data ← readBytes f n
    if data.size != n || !(← f.read 1).isEmpty then
      throw (IO.userError "file size changed during read")
    let pre := (data.extract 0 8).toList
    let .ok ⟨size,_⟩ := headerLength pre data.size | throw (IO.userError "invalid prefix")
    if size > 2_000_000 then throw (IO.userError "header exceeds two million bytes")
    let .ok r := inspectHeader pre (data.extract 8 (8+size)) data.size
      | throw (IO.userError "invalid Safetensors header or layout")
    return ⟨data,r⟩

private def find (s : Snapshot) (name : String) : Except String Tensor := do
  let some t := s.info.tensors.find? (·.name == name) | throw s!"missing {name}"
  return t

private def load {a b w : Nat} (s : Snapshot) (name : String) (kind : DType)
    (shape : List Nat) : Except String (AWQ.Field a b w) := do
  let t ← find s name
  if t.dtype != kind || t.shape != shape then
    throw s!"expected {name} to have dtype {kind.tag} and shape {shape}"
  let (start,stop) := t.fileOffsets s.info.headerBytes
  let bytes := s.bytes.extract start stop
  if h : bytes.size = a * b * w then return ⟨bytes,h⟩
  else throw s!"invalid length for {name}"

private def prepare {n k : Nat} (name : String) (src : AWQ.Field n k 2)
    (obs : Snapshot) (readByte : Fin n → Fin k → UInt8) (kind : Kind) :
    Except String (Matrix n k) := do
  let scale : AWQ.Field 1 1 4 ← load obs (name ++ ".scale") .F32 []
  let ztype := if kind == .i8 then DType.I8 else DType.U8
  let zero : AWQ.Field 1 1 1 ← load obs (name ++ ".zero") ztype []
  let location : AWQ.Field 1 2 4 ← load obs (name ++ ".peak") .U32 [2]
  let o := (location.word 0 0).bits
  let i := (location.word 0 1).bits
  if ho : o < n then
    if hi : i < k then
      let peak := absolute (bitsAt src ⟨o,ho⟩ ⟨i,hi⟩).val
      let p : Params := ⟨kind, peak, (scale.word 0 0).bits, (zero.byte 0 0 0).toNat⟩
      if !p.valid then throw s!"{name}: invalid scale, peak or zero point"
      return Matrix.prepare src readByte ⟨o,ho⟩ ⟨i,hi⟩ p
  throw s!"{name}: peak coordinate out of range"

private def diagnose {n k : Nat} (name : String) (m : Matrix n k) : String := Id.run do
  for o in List.finRange n do
    for i in List.finRange k do
      let e := m.entry o i
      if e.byte != (m.observed o i).toNat then
        if e.byte == 256 then return s!"{name}: invalid BF16 value or understated peak at [{o.val},{i.val}]"
        return s!"{name}: input {i.val}, output {o.val}, expected byte {e.byte}, got {(m.observed o i).toNat}"
  return s!"{name}: invalid quantization"

private def checkMatrix {n k : Nat} (name : String) (m : Matrix n k) : Except String Json := do
  let result := m.result
  if !result.valid then throw (diagnose name m)
  let kind := if m.params.kind == .i8 then "I8" else "U8"
  return Json.mkObj [("name",toJson name), ("kind",toJson kind), ("values",toJson (n*k)),
    ("peak",toJson m.params.peak), ("scale",toJson m.params.scale), ("zero",toJson m.params.zero),
    ("ideal_differences",toJson result.differences), ("half_peaks",toJson result.halves)]

private def signedMatrix (name : String) (source obs : Snapshot)
    (n h : Nat) (repair : Bool) : Except String Json := do
  let k := 2*h
  let src : AWQ.Field n k 2 ← load source name .BF16 [n,k]
  let b : AWQ.Field k n 1 ← load obs (name ++ ".B") .I8 [k,n]
  let m ← prepare name src obs (fun o i => b.byte i o 0) .i8
  let report ← checkMatrix name m
  if repair then
    let r : Repair n k := {
      base := m
      order := ⟨← load obs (name ++ ".order") .I64 [k]⟩
      packed := ← load obs (name ++ ".reordered") .I8 [k,n] }
    if !r.check then throw s!"{name}: invalid Gather permutation or reordered weight"
    if !pairSafe r.packed then throw s!"{name}: reordered adjacent pair can saturate"
  return report

private def inspect (source obs : Snapshot) (repair : Bool) : Except String Json := do
  if source.info.tensors.isEmpty || source.info.tensors.length > 512 then
    throw "expected 1..512 source tensors"
  let mut rows := #[]
  let mut fields := 0
  let mut signedCount := 0
  for t in source.info.tensors do
    let name := t.name
    if t.dtype != .BF16 then throw s!"{name}: expected BF16"
    match t.shape with
    | [n] =>
      if n == 0 || n > 200000 then throw s!"{name}: vector length outside 1..200000"
      let src : AWQ.Field 1 n 2 ← load source name .BF16 [n]
      let dst : AWQ.Field 1 n 4 ← load obs (name ++ ".F32") .F32 [n]
      if !dense src dst then throw s!"{name}: invalid BF16 to F32 widening"
      rows := rows.push (Json.mkObj [("name",toJson name), ("kind",toJson "F32"), ("values",toJson n)])
      fields := fields + 1
    | [n,k] =>
      if n == 0 || n > 200000 || k == 0 || k > 8192 || n*k > 150000000 then
        throw s!"{name}: unsupported matrix size"
      if (← find obs (name ++ ".B")).dtype == .U8 then
        let src : AWQ.Field n k 2 ← load source name .BF16 [n,k]
        let b : AWQ.Field n k 1 ← load obs (name ++ ".B") .U8 [n,k]
        let m ← prepare name src obs (fun o i => b.byte o i 0) .u8
        rows := rows.push (← checkMatrix name m)
        fields := fields + 4
      else
        if k % 2 != 0 then throw s!"{name}: expected an even input width"
        rows := rows.push (← signedMatrix name source obs n (k/2) repair)
        fields := fields + (if repair then 6 else 4)
        signedCount := signedCount + 1
    | _ => throw s!"{name}: expected a vector or matrix"
  if repair && signedCount == 0 then throw "--repair requires at least one signed matrix"
  if fields != obs.info.tensors.length then throw "unexpected extra observations"
  return Json.mkObj [("ok",toJson true), ("repair",toJson repair),
    ("projections",toJson signedCount), ("rows",toJson rows)]

private def policyCoverage (args : List String) : Except String Json := do
  let fields := args.toArray
  let pairs := fields.size / 2
  let mut magnitudes := 0
  let mut seen : List (Nat × Nat) := []
  for i in [:pairs] do
    let some peak := fields[2 * i]!.toNat? | throw "expected a decimal BF16 peak"
    let some scale := fields[2 * i + 1]!.toNat? | throw "expected a decimal F32 scale"
    if seen.contains (peak, scale) then throw s!"duplicate policy pair {i}"
    seen := (peak, scale) :: seen
    let s : Summary := ⟨peak, scale, 0, 0, 0, 0, 0⟩
    unless peak < 32640 && scale < SafeTensors.BF16.limit && s.check &&
        decide (s.denominator64 s.v = unit64) do throw s!"unsupported policy pair {i}"
    unless Summary.covers peak scale do throw s!"precision check failed for pair {i}, peak {peak}"
    magnitudes := magnitudes + peak + 1
  return Json.mkObj [("ok", toJson true), ("pairs", toJson pairs),
    ("magnitudes", toJson magnitudes), ("signed_words", toJson (2 * magnitudes))]

def main (args : List String) : IO UInt32 := do
  if args == ["--help"] || args == ["-h"] then
    IO.println usage
    return 0
  if let "--policies" :: fields := args then
    if fields.isEmpty || fields.length > 336 || fields.length % 2 != 0 ||
        fields.any (fun f => f.length > 10 || f.toNat?.isNone) then
      IO.eprintln usage
      return 2
    match policyCoverage fields with
    | .ok report => IO.println report.compress; return 0
    | .error message =>
      IO.println (Json.mkObj [("ok",toJson false), ("message",toJson message)]).compress
      return 1
  let (repair,args) := match args with
    | "--repair" :: rest => (true,rest)
    | rest => (false,rest)
  let some (src,obs) := (match args with
    | ["--",s,o] => some (s,o)
    | [s,o] => if s.startsWith "-" || o.startsWith "-" then none else some (s,o)
    | _ => none) | IO.eprintln usage; return 2
  let result ← try
      let source ← read src 1_100_000_000
      let observed ← read obs 1_100_000_000
      pure (inspect source observed repair)
    catch e => pure (.error e.toString)
  match result with
  | .ok report => IO.println report.compress; return 0
  | .error message =>
    IO.println (Json.mkObj [("ok",toJson false), ("message",toJson message)]).compress
    return 1
