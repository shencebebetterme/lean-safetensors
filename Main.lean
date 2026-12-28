import SafeTensors.File
import Lean.Data.Json

open Lean SafeTensors

private def usage :=
  "Usage: safetensors-check [--json] [--list | --tensor NAME] [--remote-size BYTES] [--] FILE...\n\n" ++
  "Read the 8-byte prefix and JSON header, then check tensor extents against the file size.\n" ++
  "  --json               Print one JSON object per file, including errors.\n" ++
  "  --list               Include tensors in physical order and inclusive HTTP ranges.\n" ++
  "  --tensor NAME        Report one named tensor after checking the full layout.\n" ++
  "  --remote-size BYTES  Validate one prefix+header capture against the full object size.\n" ++
  "  --                   Treat all remaining arguments as paths.\n" ++
  "Exit status: 0 all valid, 1 file or lookup error, 2 usage error."

private structure CliOptions where
  json : Bool := false
  list : Bool := false
  tensor : Option String := none
  remoteSize : Option Nat := none
  paths : Array String := #[]

private def parseArgs (opts : CliOptions) : List String → Except String CliOptions
  | [] => .ok opts
  | "--" :: rest => .ok { opts with paths := opts.paths ++ rest.toArray }
  | "--json" :: rest => parseArgs { opts with json := true } rest
  | "--list" :: rest => parseArgs { opts with list := true } rest
  | "--tensor" :: name :: rest =>
    if opts.tensor.isSome then .error "only one --tensor may be specified"
    else parseArgs { opts with tensor := some name } rest
  | "--remote-size" :: value :: rest => do
    if opts.remoteSize.isSome then throw "only one --remote-size may be specified"
    let some n := value.toNat? | throw "--remote-size expects a nonnegative byte count"
    if n ≥ u64Limit then throw "--remote-size exceeds the unsigned 64-bit limit"
    parseArgs { opts with remoteSize := some n } rest
  | path :: rest =>
    if path.startsWith "-" then .error s!"unknown or incomplete option {Json.renderString path}"
    else parseArgs { opts with paths := opts.paths.push path } rest

private def options (args : List String) : Except String CliOptions := do
  let opts ← parseArgs {} args
  if opts.paths.isEmpty then throw "missing file"
  if opts.list && opts.tensor.isSome then throw "choose --list or --tensor NAME"
  if opts.remoteSize.isSome && opts.paths.size != 1 then
    throw "--remote-size expects one prefix+header capture"
  return opts

private structure Diagnostic where
  code : String
  message : String
  fields : List (String × Json) := []

private def named (name : String) := [("tensor", toJson name)]
private def counts (expected actual : Nat) :=
  [("expected", toJson expected), ("actual", toJson actual)]

private def issueDiagnostic : Issue → Diagnostic
  | .gap name x y =>
    ⟨"gap", s!"{Json.renderString name} starts at {y}, leaving payload bytes [{x}, {y}) unused",
      named name ++ counts x y⟩
  | .overlap name x y =>
    ⟨"overlap", s!"{Json.renderString name} starts at {y}, before the preceding end {x}",
      named name ++ counts x y⟩
  | .reversed name lo hi =>
    ⟨"reversed", s!"{Json.renderString name} has reversed offsets [{lo}, {hi})",
      named name ++ [("data_offsets", toJson (lo, hi))]⟩
  | .shapeOverflow name =>
    ⟨"shape_overflow", s!"{Json.renderString name} overflows a 64-bit shape product", named name⟩
  | .bitOverflow name =>
    ⟨"bit_overflow", s!"{Json.renderString name} overflows a 64-bit bit count", named name⟩
  | .unaligned name bits =>
    ⟨"unaligned", s!"{Json.renderString name} requires {bits} bits, not a whole number of bytes",
      named name ++ [("bits", toJson bits)]⟩
  | .wrongSize name x y =>
    ⟨"wrong_size", s!"{Json.renderString name} requires {x} bytes but its offsets span {y}",
      named name ++ counts x y⟩
  | .truncated x y =>
    ⟨"truncated", s!"payload requires {x} bytes but only {y} are present", counts x y⟩
  | .trailing x y =>
    ⟨"trailing", s!"payload has {y} bytes but tensors end at {x}", counts x y⟩

private def diagnostic : Failure → Diagnostic
  | .io detail => { code := "io", message := Json.renderString detail }
  | .notRegular => { code := "not_regular", message := "expected a regular file" }
  | .changed => { code := "changed", message := "file size or modification time changed during read" }
  | .shortPrefix => { code := "short_prefix", message := "expected an 8-byte length prefix" }
  | .oversized n =>
    ⟨"oversized", s!"header length {n} exceeds {maxHeaderBytes}", [("header_bytes", toJson n)]⟩
  | .shortHeader x y =>
    ⟨"short_header", s!"prefix and header require {x} bytes but file has {y}", counts x y⟩
  | .captureLength x y =>
    ⟨"capture_length", s!"expected {x} bytes of prefix and header, got {y}", counts x y⟩
  | .invalidUTF8 => { code := "invalid_utf8", message := "header is invalid UTF-8" }
  | .header detail => { code := "header", message := detail }
  | .layout issue => issueDiagnostic issue
  | .missing name =>
    ⟨"missing_tensor", s!"no tensor named {Json.renderString name}", named name⟩

private def rangeValue (t : Tensor) (n : Nat) : Option String :=
  (t.httpRange? n).map fun (lo, hi) => s!"bytes={lo}-{hi}"

private def tensorJson (n : Nat) (t : Tensor) : Json := Json.mkObj [
  ("name", toJson t.name), ("dtype", toJson t.dtype.tag), ("shape", toJson t.shape),
  ("data_offsets", toJson (t.lo, t.hi)), ("file_offsets", toJson (t.fileOffsets n)),
  ("byte_count", toJson t.byteCount), ("http_range", toJson (rangeValue t n))]

private def common (opts : CliOptions) (path : String) (ok : Bool) := [
  ("schema", toJson "lean-safetensors/v1"), ("path", toJson path), ("ok", toJson ok),
  ("source", toJson (if opts.remoteSize.isSome then "capture" else "file"))]

private def reject (opts : CliOptions) (path : String) (failure : Failure) : IO Bool := do
  let e := diagnostic failure
  if opts.json then
    let fields := [("code", toJson e.code), ("message", toJson e.message)]
    IO.println (Json.mkObj (common opts path false ++ fields ++ e.fields)).compress
  else
    IO.eprintln s!"ERROR {Json.renderString path} [{e.code}] {e.message}"
  return false

private def report (opts : CliOptions) (path : String) (r : Inspection) : IO Bool := do
  let mut selected : List Tensor := []
  if opts.list then selected := byOffset r.tensors
  if let some name := opts.tensor then
    let some t := r.tensors.find? (fun t => t.name == name) | return ← reject opts path (.missing name)
    selected := [t]
  let empty := r.tensors.countP (fun t => t.lo == t.hi)
  let scalar := r.tensors.countP (fun t => t.shape.isEmpty)
  if opts.json then
    let summary := [
      ("file_bytes", toJson r.fileBytes), ("header_bytes", toJson r.headerBytes),
      ("requested_bytes", toJson (8 + r.headerBytes)), ("data_bytes", toJson r.dataBytes),
      ("tensor_count", toJson r.tensors.length), ("empty_count", toJson empty),
      ("scalar_count", toJson scalar)]
    let extra := if opts.list || opts.tensor.isSome then
        [("tensors", toJson (selected.map (tensorJson r.headerBytes)))]
      else []
    IO.println (Json.mkObj (common opts path true ++ summary ++ extra)).compress
  else
    let mode := if opts.remoteSize.isSome then "capture" else "file"
    IO.println s!"OK {Json.renderString path}  {mode}  tensors={r.tensors.length}  empty={empty}  scalar={scalar}  header={r.headerBytes} B  payload={r.dataBytes} B"
    for t in selected do
      let range := (rangeValue t r.headerBytes).getD "empty"
      let (lo, hi) := t.fileOffsets r.headerBytes
      IO.println s!"  {Json.renderString t.name}  {t.dtype.tag} {t.shape}  payload=[{t.lo}, {t.hi})  file=[{lo}, {hi})  {range}"
  return true

def main (args : List String) : IO UInt32 := do
  if args == ["--help"] || args == ["-h"] then
    IO.println usage
    return 0
  if args == ["--version"] then
    IO.println "safetensors-check 0.1.0"
    return 0
  match options args with
  | .error msg =>
    IO.eprintln s!"{msg}\n\n{usage}"
    return 2
  | .ok opts =>
    let mut exitCode := 0
    for path in opts.paths do
      let ok ← match ← inspectFile path opts.remoteSize with
        | .ok r => report opts path r
        | .error issue => reject opts path issue
      if !ok then exitCode := 1
    return exitCode
