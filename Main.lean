import SafeTensors.IndexReader
import SafeTensors.Rows
import Lean.Data.Json

open Lean SafeTensors

private def usage :=
  "Usage: safetensors-check [--json] [--list | --tensor NAME [--rows START COUNT] | --byte OFFSET] [--remote-size BYTES | --index [--shard-size FILE BYTES]...] [--] FILE...\n\n" ++
  "Read the 8-byte prefix and JSON header, then check tensor extents against the file size.\n" ++
  "  --json               Print one JSON object per file, including errors.\n" ++
  "  --list               Include tensors in physical order and inclusive HTTP ranges.\n" ++
  "  --tensor NAME        Report one named tensor after checking the full layout.\n" ++
  "  --rows START COUNT   Plan the smallest byte range for consecutive first-axis rows.\n" ++
  "  --byte OFFSET        Resolve one absolute file byte to row-major coordinates.\n" ++
  "  --remote-size BYTES  Validate one prefix+header capture against the full object size.\n" ++
  "  --index              Check a local weight_map and every referenced sibling shard.\n" ++
  "  --shard-size FILE N  In index mode, use prefix+header captures. Give all shard sizes.\n" ++
  "  --                   Treat all remaining arguments as paths.\n" ++
  "Exit status: 0 all valid, 1 file or lookup error, 2 usage error."

private structure CliOptions where
  json : Bool := false
  list : Bool := false
  index : Bool := false
  tensor : Option String := none
  rows : Option (Nat × Nat) := none
  byte : Option Nat := none
  remoteSize : Option Nat := none
  shardSizes : Std.TreeMap String Nat := ∅
  paths : Array String := #[]

-- Bound the literal before constructing a natural, including for a zero-width tensor.
private def rowNumber (s : String) : Except String Nat := do
  if s.utf8ByteSize > 20 || !s.all Char.isDigit then
    throw "--rows expects 1 to 20 decimal digits per argument"
  let some n := s.toNat? | throw "--rows expects a nonnegative start and count"
  if n ≥ u64Limit then throw "--rows exceeds the unsigned 64-bit limit"
  return n

private def parseArgs (opts : CliOptions) : List String → Except String CliOptions
  | [] => .ok opts
  | "--" :: rest => .ok { opts with paths := opts.paths ++ rest.toArray }
  | "--json" :: rest => parseArgs { opts with json := true } rest
  | "--index" :: rest => parseArgs { opts with index := true } rest
  | "--list" :: rest => parseArgs { opts with list := true } rest
  | "--tensor" :: name :: rest =>
    if opts.tensor.isSome then .error "only one --tensor may be specified"
    else parseArgs { opts with tensor := some name } rest
  | "--rows" :: start :: count :: rest => do
    if opts.rows.isSome then throw "only one --rows may be specified"
    parseArgs { opts with rows := some (← rowNumber start, ← rowNumber count) } rest
  | "--byte" :: value :: rest => do
    if opts.byte.isSome then throw "only one --byte may be specified"
    let some n := value.toNat? | throw "--byte expects a nonnegative absolute offset"
    if n ≥ u64Limit then throw "--byte exceeds the unsigned 64-bit limit"
    parseArgs { opts with byte := some n } rest
  | "--remote-size" :: value :: rest => do
    if opts.remoteSize.isSome then throw "only one --remote-size may be specified"
    let some n := value.toNat? | throw "--remote-size expects a nonnegative byte count"
    if n ≥ u64Limit then throw "--remote-size exceeds the unsigned 64-bit limit"
    parseArgs { opts with remoteSize := some n } rest
  | "--shard-size" :: name :: value :: rest => do
    if !Shards.flatFilename name then throw "--shard-size expects a flat shard filename"
    if opts.shardSizes.contains name then throw "duplicate --shard-size for the same shard"
    let some n := value.toNat? | throw "--shard-size expects a nonnegative byte count"
    if n ≥ u64Limit then throw "--shard-size exceeds the unsigned 64-bit limit"
    parseArgs { opts with shardSizes := opts.shardSizes.insert name n } rest
  | path :: rest =>
    if path.startsWith "-" then .error s!"unknown or incomplete option {Json.renderString path}"
    else parseArgs { opts with paths := opts.paths.push path } rest

private def options (args : List String) : Except String CliOptions := do
  let opts ← parseArgs {} args
  if opts.paths.isEmpty then throw "missing file"
  if opts.list.toNat + opts.tensor.isSome.toNat + opts.byte.isSome.toNat > 1 then
    throw "choose --list, --tensor NAME or --byte OFFSET"
  if opts.rows.isSome && opts.tensor.isNone then throw "--rows requires --tensor NAME"
  if opts.index && opts.byte.isSome then throw "--byte expects a single-file address space"
  if opts.index && opts.remoteSize.isSome then throw "use --shard-size for index captures"
  if !opts.shardSizes.isEmpty && (!opts.index || opts.paths.size != 1) then
    throw "--shard-size requires --index and one index file"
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

private def shardField (name : String) := [("shard", toJson name)]

private def mapDiagnostic : Shards.Issue → Diagnostic
  | .empty => { code := "empty_index", message := "the weight_map names no tensors" }
  | .duplicateKey name =>
    ⟨"duplicate_key", s!"duplicate index key {Json.renderString name}", named name⟩
  | .duplicateTensor name first second =>
    ⟨"duplicate_tensor",
      s!"{Json.renderString name} occurs in {Json.renderString first} and {Json.renderString second}",
      named name ++ [("shards", toJson [first, second])]⟩
  | .missing name file =>
    ⟨"missing_weight", s!"{Json.renderString name} is missing from {Json.renderString file}",
      named name ++ shardField file⟩
  | .unexpected name file =>
    ⟨"unexpected_weight", s!"{Json.renderString name} in {Json.renderString file} is absent from the index",
      named name ++ shardField file⟩
  | .misplaced name expected actual =>
    ⟨"wrong_shard",
      s!"{Json.renderString name} belongs in {Json.renderString expected} but is in {Json.renderString actual}",
      named name ++ [("expected", toJson expected), ("actual", toJson actual)]⟩
  | .total x y =>
    ⟨"total_size", s!"index declares {x} payload bytes but the files contain {y}", counts x y⟩

private def indexDiagnostic : Shards.ReadProblem → Diagnostic
  | .indexFile e => diagnostic e
  | .indexJSON detail => { code := "index_json", message := detail }
  | .captureSet =>
    { code := "capture_set", message := "shard sizes must name exactly the files in weight_map" }
  | .invalidFilename name =>
    ⟨"invalid_filename", s!"expected a sibling .safetensors filename, got {Json.renderString name}",
      shardField name⟩
  | .missingShard name =>
    ⟨"missing_shard", s!"missing shard {Json.renderString name}", shardField name⟩
  | .symlinkShard name =>
    ⟨"symlink_shard", s!"symbolic link in shard set {Json.renderString name}", shardField name⟩
  | .shard name err =>
    let e := diagnostic err
    ⟨e.code, s!"{Json.renderString name}  {e.message}", shardField name ++ e.fields⟩
  | .mapping e => mapDiagnostic e

private def rangeValue (t : Tensor) (n : Nat) : Option String :=
  (t.httpRange? n).map fun (lo, hi) => s!"bytes={lo}-{hi}"

private structure RowView where
  start : Nat
  count : Nat
  span : BitSpan
  range : Option (Nat × Nat)

private def rowView (opts : CliOptions) (n : Nat) (t : Tensor) :
    Except Diagnostic (Option RowView) := do
  let some (start, count) := opts.rows | return none
  let fields := named t.name ++ [("start", toJson start), ("count", toJson count)]
  match t.selectRows start count with
  | .error .scalar =>
    throw ⟨"scalar_rows", s!"{Json.renderString t.name} is a scalar and has no first axis", fields⟩
  | .error (.outOfBounds rows) =>
    throw ⟨"rows_out_of_bounds",
      s!"requested rows [{start}, {start+count}) exceed the {rows} rows of {Json.renderString t.name}",
      ("axis_size", toJson rows) :: fields⟩
  | .ok span => return some ⟨start, count, span, span.httpRange? (t.fileOffsets n).1⟩

private def encodeRows (v : RowView) : Json :=
  let offsets := v.range.map fun (lo, hi) => (lo, hi + 1)
  let bytes := (offsets.map fun (lo, stop) => stop - lo).getD 0
  let http := v.range.map fun (lo, hi) => s!"bytes={lo}-{hi}"
  Json.mkObj [
    ("start", toJson v.start), ("count", toJson v.count),
    ("bit_offsets", toJson (v.span.first, v.span.stop)), ("bit_count", toJson v.span.bitCount),
    ("file_offsets", toJson offsets), ("byte_count", toJson bytes), ("http_range", toJson http),
    ("leading_bits", toJson v.span.leadingBits), ("trailing_bits", toJson v.span.trailingBits)]

private def tensorFields (n : Nat) (t : Tensor) (rows : Option RowView) := [
  ("name", toJson t.name), ("dtype", toJson t.dtype.tag), ("shape", toJson t.shape),
  ("data_offsets", toJson (t.lo, t.hi)), ("file_offsets", toJson (t.fileOffsets n)),
  ("byte_count", toJson t.byteCount), ("http_range", toJson (rangeValue t n))] ++
  rows.toList.map fun v => ("rows", encodeRows v)

private def source (opts : CliOptions) : String :=
  if !opts.shardSizes.isEmpty then "index_capture"
  else if opts.index then "index"
  else if opts.remoteSize.isSome then "capture"
  else "file"

private def common (opts : CliOptions) (path : String) (ok : Bool) := [
  ("schema", toJson (if opts.index then "lean-safetensors/index-v1" else "lean-safetensors/v1")),
  ("path", toJson path), ("ok", toJson ok),
  ("source", toJson (source opts))]

private def reject (opts : CliOptions) (path : String) (e : Diagnostic) : IO Bool := do
  if opts.json then
    let fields := [("code", toJson e.code), ("message", toJson e.message)]
    IO.println (Json.mkObj (common opts path false ++ fields ++ e.fields)).compress
  else
    IO.eprintln s!"ERROR {Json.renderString path} [{e.code}] {e.message}"
  return false

private def renderTensor (n : Nat) (t : Tensor) (rows : Option RowView) : String := Id.run do
  let label := s!"{Json.renderString t.name}  {t.dtype.tag} {t.shape}"
  if let some v := rows then
    let plan := s!"{label}  rows=[{v.start}, {v.start+v.count})  bits=[{v.span.first}, {v.span.stop})"
    let some (lo, hi) := v.range | return s!"{plan}  empty, no HTTP range"
    let result := s!"{plan}  file=[{lo}, {hi+1})  {hi+1-lo} B  bytes={lo}-{hi}"
    if v.span.leadingBits + v.span.trailingBits > 0 then
      return result ++ s!"\n  packed neighbors: skip {v.span.leadingBits} leading and {v.span.trailingBits} trailing bits"
    return result
  let range := (rangeValue t n).getD "empty"
  let (lo, hi) := t.fileOffsets n
  return s!"{label}  payload=[{t.lo}, {t.hi})  file=[{lo}, {hi})  {range}"

private structure ByteView where
  pos : Nat
  relative : Nat
  first : Location
  last : Location

private def byteView (headerBytes pos : Nat) (t : Tensor) : ByteView :=
  let relative := pos - (t.fileOffsets headerBytes).1
  ⟨pos, relative, t.locateBit (relative * 8), t.locateBit (relative * 8 + 7)⟩

private def encodeLocation (loc : Location) : Json := Json.mkObj [
  ("linear", toJson loc.linear), ("indices", toJson loc.indices), ("bit", toJson loc.within)]

private def encodeView (v : ByteView) : Json := Json.mkObj [
  ("file_offset", toJson v.pos), ("tensor_byte", toJson v.relative),
  ("first", encodeLocation v.first), ("last", encodeLocation v.last)]

private def fileSummary (r : Inspection) := [
  ("file_bytes", toJson r.fileBytes), ("header_bytes", toJson r.headerBytes),
  ("requested_bytes", toJson (8 + r.headerBytes)), ("data_bytes", toJson r.dataBytes),
  ("tensor_count", toJson r.tensors.length),
  ("empty_count", toJson (r.tensors.countP (fun t => t.lo == t.hi))),
  ("scalar_count", toJson (r.tensors.countP (fun t => t.shape.isEmpty)))]

private def report (opts : CliOptions) (path : String) (r : Inspection) : IO Bool := do
  let mut selected : List Tensor := []
  let mut view : Option ByteView := none
  let mut rows : Option RowView := none
  if let some pos := opts.byte then
    let outside : Diagnostic :=
      ⟨"outside_payload", s!"file byte {pos} lies outside [{8 + r.headerBytes}, {r.fileBytes})",
        [("file_offset", toJson pos), ("payload_start", toJson (8 + r.headerBytes)),
         ("file_bytes", toJson r.fileBytes)]⟩
    let some t := r.owner? pos | return ← reject opts path outside
    selected := [t]
    view := some (byteView r.headerBytes pos t)
  if opts.list then selected := byOffset r.tensors
  if let some name := opts.tensor then
    let some t := r.tensors.find? (fun t => t.name == name) | return ← reject opts path (diagnostic (.missing name))
    selected := [t]
    match rowView opts r.headerBytes t with
    | .ok v => rows := v
    | .error e => return ← reject opts path e
  if opts.json then
    let summary := fileSummary r
    let detail := match view with
      | some point => [("byte_lookup", encodeView point)]
      | none => []
    let extra := if opts.list || opts.tensor.isSome || opts.byte.isSome then
        [("tensors", toJson (selected.map (fun t => Json.mkObj (tensorFields r.headerBytes t rows))))] ++ detail
      else []
    IO.println (Json.mkObj (common opts path true ++ summary ++ extra)).compress
  else
    let empty := r.tensors.countP (fun t => t.lo == t.hi)
    let scalar := r.tensors.countP (fun t => t.shape.isEmpty)
    let mode := source opts
    IO.println s!"OK {Json.renderString path}  {mode}  tensors={r.tensors.length}  empty={empty}  scalar={scalar}  header={r.headerBytes} B  payload={r.dataBytes} B"
    for t in selected do
      IO.println s!"  {renderTensor r.headerBytes t rows}"
    if let some point := view then
      IO.println s!"  file byte {point.pos}  tensor byte {point.relative}"
      IO.println s!"  first bit  element {point.first.indices} + {point.first.within} bits"
      IO.println s!"  last bit   element {point.last.indices} + {point.last.within} bits"
  return true

private def reportIndex (opts : CliOptions) (path : String) (r : Shards.Bundle) : IO Bool := do
  let mut selected : Array (Shards.Shard × Tensor) := #[]
  let mut rows : Option RowView := none
  let mut requested := r.indexBytes
  for s in r.shards do
    requested := requested + 8 + s.file.headerBytes
    if opts.list then
      for t in byOffset s.file.tensors do selected := selected.push (s, t)
    if let some name := opts.tensor then
      if let some t := s.file.tensors.find? (fun t => t.name == name) then
        selected := selected.push (s, t)
        match rowView opts s.file.headerBytes t with
        | .ok v => rows := v
        | .error e => return ← reject opts path { e with fields := shardField s.filename ++ e.fields }
  if let some name := opts.tensor then
    if selected.isEmpty then return ← reject opts path (diagnostic (.missing name))
  let data := Shards.dataBytes r.shards
  if opts.json then
    let summary := [
      ("index_bytes", toJson r.indexBytes), ("shard_count", toJson r.shards.length),
      ("tensor_count", toJson r.index.weights.length), ("data_bytes", toJson data),
      ("requested_bytes", toJson requested), ("declared_size", toJson r.index.totalSize)]
    let extra := if opts.list || opts.tensor.isSome then
        [("tensors", toJson (selected.map fun (s, t) =>
          Json.mkObj (shardField s.filename ++ tensorFields s.file.headerBytes t rows)))]
      else []
    -- Keep the declared bindings separate from the observed rows. A consumer
    -- can replay both as a certificate without reopening any of the files.
    let inventory := if opts.list then [("bindings", toJson r.index.weights)] else []
    let files := if !opts.list && opts.shardSizes.isEmpty then [] else
      [("shards", toJson (r.shards.map fun s =>
        Json.mkObj (shardField s.filename ++ fileSummary s.file ++
          [("length_bytes", toJson (s.file.lengthBytes.map UInt8.toNat))])))]
    IO.println (Json.mkObj (common opts path true ++ summary ++ extra ++ inventory ++ files)).compress
  else
    IO.println s!"OK {Json.renderString path}  {source opts}  shards={r.shards.length}  tensors={r.index.weights.length}  payload={data} B"
    for (s, t) in selected do
      IO.println s!"  {Json.renderString s.filename}  {renderTensor s.file.headerBytes t rows}"
  return true

private def runOne (opts : CliOptions) (path : String) : IO Bool := do
  if opts.index then
    match ← Shards.inspectIndex path opts.shardSizes with
    | .ok r => reportIndex opts path r
    | .error e => reject opts path (indexDiagnostic e)
  else
    match ← inspectFile path opts.remoteSize with
    | .ok r => report opts path r
    | .error e => reject opts path (diagnostic e)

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
      if !(← runOne opts path) then exitCode := 1
    return exitCode
