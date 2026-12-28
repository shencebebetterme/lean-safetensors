import SafeTensors.Model
import Lean.Data.Json.Parser

/-!
A schema-directed UTF-8 JSON adapter. The generic Lean JSON object parser
would silently coalesce duplicate keys. Parse this shallow schema directly
so duplicates, non-integer dimensions and overlarge numbers are caught
before dictionary insertion or big-number conversion.

This adapter is tested separately from the layout proofs.
-/

namespace SafeTensors.Header

open Std.Internal.Parsec Std.Internal.Parsec.String

-- Each recursive parser consumes at least one byte per iteration.
private def remaining : Parser Nat := fun it =>
  .success it (it.1.utf8ByteSize - it.2.offset.byteIdx)

private def escape : Parser Char := do
  if (← peek!) != 'u' then return ← Lean.Json.Parser.escapedChar
  skip
  let a ← Lean.Json.Parser.hexChar
  let b ← Lean.Json.Parser.hexChar
  let c ← Lean.Json.Parser.hexChar
  let d ← Lean.Json.Parser.hexChar
  let code := (a <<< 12) ||| (b <<< 8) ||| (c <<< 4) ||| d
  if code ≥ 0xd800 && code < 0xdc00 then
    return ← Lean.Json.Parser.finishSurrogatePair code
  if code ≥ 0xdc00 && code < 0xe000 then fail "unpaired low surrogate"
  return Char.ofNat code.toNat

private def stringBody (s : String) : Nat → Parser String
  | 0 => fail "unterminated string"
  | fuel+1 => do
    let c ← any
    if c == '"' then return s
    if c < ' ' then fail "control character in string"
    let next ← if c == '\\' then escape else pure c
    stringBody (s.push next) fuel

private def quoted : Parser String := do
  skipChar '"'
  stringBody "" (← remaining)

private def naturalTail (n : Nat) : Nat → Parser Nat
  | 0 => fail "integer exceeds unsigned 64-bit limit"
  | fuel+1 => do
    let some c ← peek? | return n
    if !c.isDigit then return n
    skip
    let next := n * 10 + (c.toNat - '0'.toNat)
    if next ≥ u64Limit then fail "integer exceeds unsigned 64-bit limit"
    naturalTail next fuel

private def natural : Parser Nat := do
  let c ← digit
  if c == '0' then return 0
  naturalTail (c.toNat - '0'.toNat) 20

private def items (stop : Char) (step : α → Parser α) (acc : α) : Nat → Parser α
  | 0 => fail "unterminated object or array"
  | fuel+1 => do
    let acc ← step acc
    ws
    let sep ← any
    if sep == stop then return acc
    if sep != ',' then fail s!"expected ',' or '{stop}'"
    ws
    items stop step acc fuel

/-- No trailing separator. Only the caller of a nested value consumes
subsequent whitespace, so outermost padding can follow stricter rules. -/
private def collection (start stop : Char) (initial : α) (step : α → Parser α) :
    Parser α := do
  skipChar start
  ws
  if (← peek!) == stop then
    skip
    return initial
  items stop step initial (← remaining)

private def key : Parser String := do
  let k ← quoted
  ws
  skipChar ':'
  ws
  return k

private def offsets : Parser (Nat × Nat) := do
  skipChar '['
  ws
  let lo ← natural
  ws
  skipChar ','
  ws
  let hi ← natural
  ws
  skipChar ']'
  return (lo, hi)

private structure Fields where
  dtype : Option DType := none
  shape : Option (List Nat) := none
  bounds : Option (Nat × Nat) := none

private def tensorField (acc : Fields) : Parser Fields := do
  match ← key with
  | "dtype" =>
    if acc.dtype.isSome then fail "duplicate dtype"
    let tag ← quoted
    let some dtype := DType.ofTag? tag | fail s!"unsupported dtype {repr (tag.take 80 |>.toString)}"
    return { acc with dtype := some dtype }
  | "shape" =>
    if acc.shape.isSome then fail "duplicate shape"
    let dims ← collection '[' ']' ([] : List Nat) fun ds => do
      return (← natural) :: ds
    return { acc with shape := some dims.reverse }
  | "data_offsets" =>
    if acc.bounds.isSome then fail "duplicate data_offsets"
    return { acc with bounds := some (← offsets) }
  | _ => fail "unknown tensor field"

private def tensor (name : String) : Parser Tensor := do
  let fields ← collection '{' '}' {} tensorField
  let some dtype := fields.dtype | fail "missing dtype"
  let some shape := fields.shape | fail "missing shape"
  let some (lo, hi) := fields.bounds | fail "missing data_offsets"
  return { name, dtype, shape, lo, hi }

private def metadata : Parser Unit := do
  let _ ← collection '{' '}' (∅ : Std.TreeSet String) fun names => do
    let k ← key
    if names.contains k then fail "duplicate metadata key"
    let _ ← quoted
    return names.insert k
  pure ()

private def entry (acc : Std.TreeSet String × List Tensor) :
    Parser (Std.TreeSet String × List Tensor) := do
  let k ← key
  if acc.1.contains k then fail s!"duplicate header key {repr (k.take 80 |>.toString)}"
  let names := acc.1.insert k
  if k == "__metadata__" then
    metadata
    return (names, acc.2)
  return (names, (← tensor k) :: acc.2)

private def padding : Nat → Parser Unit
  | 0 => eof
  | fuel+1 => do
    if ← isEof then return ()
    if (← any) != ' ' then fail "only ASCII spaces may follow the header"
    padding fuel

private def header : Parser (List Tensor) := do
  let (_, rev) ← collection '{' '}' (∅, []) entry
  padding (← remaining)
  return rev.reverse

def parse (json : String) : Except String (List Tensor) :=
  Parser.run header json

end SafeTensors.Header
