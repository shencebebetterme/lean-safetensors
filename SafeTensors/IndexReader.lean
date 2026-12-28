import SafeTensors.Index

/-!
Reader for the flat-directory Hugging Face shard-index profile. Shard names
are checked before constructing any input path. Only referenced, regular,
non-symlink shard files are inspected.
-/

namespace SafeTensors.Shards

open Std.Internal.Parsec Std.Internal.Parsec.String

private structure Fields where
  weights : Option (List Binding) := none
  metadataSeen : Bool := false
  totalSize : Option Nat := none

private def metadata : Parser (Option Nat) := do
  let (_, size) ← Header.collection '{' '}' ((∅ : Std.TreeSet String), (none : Option Nat))
    fun (names, total) => do
      let key ← Header.key
      if names.contains key then fail "duplicate index metadata key"
      let names := names.insert key
      if key == "total_size" then return (names, some (← Header.natural))
      if (← peek!) == '"' then
        let _ ← Header.quoted
      else
        let _ ← Header.natural
      return (names, total)
  return size

private def field (acc : Fields) : Parser Fields := do
  match ← Header.key with
  | "metadata" =>
    if acc.metadataSeen then fail "duplicate metadata"
    return { acc with metadataSeen := true, totalSize := ← metadata }
  | "weight_map" =>
    if acc.weights.isSome then fail "duplicate weight_map"
    -- Preserve every entry. This allows duplicate-name detection before file I/O.
    let entries ← Header.collection '{' '}' ([] : List Binding) fun rows => do
      let name ← Header.key
      let shard ← Header.quoted
      return (name, shard) :: rows
    return { acc with weights := some entries.reverse }
  | _ => fail "unknown index field"

private def manifest : Parser Manifest := do
  ws
  let fields ← Header.collection '{' '}' {} field
  ws
  eof
  let some weights := fields.weights | fail "missing weight_map"
  return ⟨weights, fields.totalSize⟩

def parseManifest (json : String) : Except String Manifest := Parser.run manifest json

/-- The index names sibling files. Reject absolute paths, separators, Windows
drive prefixes, embedded controls, dotfiles and unrelated file extensions. -/
def flatFilename (s : String) : Bool :=
  !s.startsWith "." && s.endsWith ".safetensors" &&
  s.all (fun c => c.isAlphanum || c == '_' || c == '-' || c == '.')

inductive ReadProblem where
  | indexFile (e : Failure)
  | indexJSON (detail : String)
  | invalidFilename (name : String)
  | captureSet
  | missingShard (name : String)
  | symlinkShard (name : String)
  | shard (name : String) (e : Failure)
  | mapping (e : Issue)
  deriving Repr

private def plan (m : Manifest) : Except ReadProblem (List String) := do
  if m.weights.isEmpty then throw (.mapping .empty)
  let mut keys : Std.TreeSet String := ∅
  let mut names : Std.TreeSet String := ∅
  for (name, shard) in m.weights do
    if keys.contains name then throw (.mapping (.duplicateKey name))
    if !flatFilename shard then throw (.invalidFilename shard)
    keys := keys.insert name
    names := names.insert shard
  return names.toList

structure Bundle where
  index : Manifest
  indexBytes : Nat
  shards : List Shard
  checked : validateIndex index shards = none

private def readManifest (path : System.FilePath) :
    IO (Except ReadProblem (Nat × Manifest)) := do
  try
    let before ← path.metadata
    if before.type != .file then return .error (.indexFile .notRegular)
    let n := before.byteSize.toNat
    if n > maxHeaderBytes then return .error (.indexJSON "index exceeds 100,000,000 bytes")
    let raw ← IO.FS.withFile path .read fun h => readBytes h n
    let after ← path.metadata
    if raw.size != n || after.byteSize != before.byteSize || after.modified != before.modified then
      return .error (.indexFile .changed)
    let some json := String.fromUTF8? raw | return .error (.indexJSON "invalid UTF-8")
    return ((parseManifest json).map (fun m => (n, m))).mapError ReadProblem.indexJSON
  catch e => return .error (.indexFile (.io e.toString))

private def readShard (folder : System.FilePath) (name : String) (size : Option Nat) :
    IO (Except ReadProblem Shard) := do
  let path := folder / name
  try
    let stat ← path.symlinkMetadata
    if stat.type == .symlink then return .error (.symlinkShard name)
    if stat.type != .file then return .error (.shard name .notRegular)
    match ← inspectFile path size with
    | .ok file => return .ok ⟨name, file⟩
    | .error e => return .error (.shard name e)
  catch e =>
    match e with
    | .noFileOrDirectory .. => return .error (.missingShard name)
    | _ => return .error (.shard name (.io e.toString))

/-- A nonempty size map selects captures of the prefix and header only.
An exact match is required before opening any shard so a missing size cannot
silently switch to local-file mode. The source of the sizes is trusted as in
`inspectFile`. -/
def inspectIndex (path : System.FilePath) (sizes : Std.TreeMap String Nat := ∅) :
    IO (Except ReadProblem Bundle) := do
  match ← readManifest path with
  | .error e => return .error e
  | .ok (n, index) =>
    match plan index with
    | .error e => return .error e
    | .ok filenames =>
      if !sizes.isEmpty && sizes.keys != filenames then return .error .captureSet
      let folder := path.parent.getD "."
      let mut files := []
      for name in filenames do
        match ← readShard folder name sizes[name]? with
        | .error e => return .error e
        | .ok file => files := file :: files
      let shards := files.reverse
      match h : validateIndex index shards with
      | some e => return .error (.mapping e)
      | none => return .ok ⟨index, n, shards, h⟩

end SafeTensors.Shards
