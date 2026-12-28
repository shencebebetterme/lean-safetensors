import SafeTensors.Access
import SafeTensors.Frame
import SafeTensors.Header

/-!
Bridge to files. An `Inspection` carries a validated layout for the observed
or supplied file length. The reported length, bytes read from the OS,
UTF-8 decoder and JSON adapter remain external inputs to the proof.
-/

namespace SafeTensors

def maxHeaderBytes : Nat := 100000000

inductive Failure where
  | io (detail : String)
  | notRegular
  | changed
  | shortPrefix
  | oversized (declared : Nat)
  | shortHeader (needed available : Nat)
  | captureLength (expected actual : Nat)
  | invalidUTF8
  | header (detail : String)
  | layout (issue : Issue)
  | missing (name : String)
  deriving Repr

/-- Constructing this value requires evidence for both the file boundary
and the same decoded descriptors used to answer range queries. -/
structure Inspection where
  fileBytes : Nat
  headerBytes : Nat
  tensors : List Tensor
  lengthBytes : List UInt8
  decoded : readLength lengthBytes = some headerBytes
  framed : 8 + headerBytes ≤ fileBytes
  capped : headerBytes ≤ maxHeaderBytes
  checked : validate tensors (fileBytes - (8 + headerBytes)) = none

namespace Inspection

def dataBytes (r : Inspection) : Nat := r.fileBytes - (8 + r.headerBytes)

theorem prefix_eq (r : Inspection) : encodeLE 8 r.headerBytes = r.lengthBytes :=
  (readLength_sound r.decoded).2

theorem size_eq (r : Inspection) : 8 + r.headerBytes + r.dataBytes = r.fileBytes :=
  Nat.add_sub_of_le r.framed

theorem layout (r : Inspection) : Layout 0 r.dataBytes r.tensors :=
  (validate_iff ..).mp r.checked

theorem absolute_range (r : Inspection) {t : Tensor} (ht : t ∈ r.tensors)
    {lo hi : Nat} (found : t.httpRange? r.headerBytes = some (lo, hi)) :
    8 + r.headerBytes ≤ lo ∧ lo ≤ hi ∧ hi < r.fileBytes ∧
      (hi + 1 - lo) * 8 = t.bitCount := by
  have := range_safe r.checked ht found
  rwa [Nat.add_sub_of_le r.framed] at this

theorem absolute_element (r : Inspection) {t : Tensor} (ht : t ∈ r.tensors)
    {indices : List Nat} (ix : Index indices t.shape)
    {bit : Nat} (hb : bit < t.dtype.bits) :
    let pos := (t.fileOffsets r.headerBytes).1 +
      (rowMajor indices t.shape * t.dtype.bits + bit) / 8
    8 + r.headerBytes ≤ pos ∧ pos < r.fileBytes := by
  obtain ⟨lo, _, hi⟩ := element_access r.checked ht ix hb r.headerBytes
  rw [Nat.add_sub_of_le r.framed] at hi
  exact ⟨lo, hi⟩

end Inspection

/-- Check the length before allocating or decoding a header. -/
def headerLength (pre : List UInt8) (fileBytes : Nat) :
    Except Failure {n : Nat // readLength pre = some n ∧
      n ≤ maxHeaderBytes ∧ 8 + n ≤ fileBytes} := do
  match h : readLength pre with
  | none => throw .shortPrefix
  | some n =>
    if cap : n ≤ maxHeaderBytes then
      if fits : 8+n ≤ fileBytes then return ⟨n, h, cap, fits⟩
      else throw (.shortHeader (8+n) fileBytes)
    else throw (.oversized n)

/-- `pre` is exactly the length field and `header` is exactly the JSON region.
A separate file size permits remote use with a range capture. -/
def inspectHeader (pre : List UInt8) (header : ByteArray) (fileBytes : Nat) :
    Except Failure Inspection := do
  let ⟨n, decoded, cap, fits⟩ ← headerLength pre fileBytes
  if header.size != n then throw (.captureLength (8+n) (8+header.size))
  let some json := String.fromUTF8? header | throw .invalidUTF8
  let xs ← (Header.parse json).mapError Failure.header
  match h : validate xs (fileBytes - (8+n)) with
  | some err => throw (.layout err)
  | none => return ⟨fileBytes, n, xs, pre, decoded, fits, cap, h⟩

-- Handle.read may return fewer bytes than requested. Every nonempty
-- chunk consumes at least one byte of the remaining request.
private def readLoop (h : IO.FS.Handle) (want : Nat) (acc : ByteArray) :
    Nat → IO ByteArray
  | 0 => return acc
  | fuel+1 => do
    if acc.size ≥ want then return acc
    let chunk ← h.read (want - acc.size).toUSize
    if chunk.isEmpty then return acc
    if chunk.size == want then return chunk
    readLoop h want (acc ++ chunk) fuel

private def readBytes (h : IO.FS.Handle) (size : Nat) : IO ByteArray :=
  readLoop h size .empty size

/-- Without a supplied size, read only the prefix and header of a regular
file. With a supplied size, the local file must be exactly that capture. -/
def inspectFile (path : System.FilePath) (remoteSize : Option Nat := none) :
    IO (Except Failure Inspection) := do
  try
    let stat ← path.metadata
    if stat.type != .file then return .error .notRegular
    let localBytes := stat.byteSize.toNat
    let fileBytes := remoteSize.getD localBytes
    IO.FS.withFile path .read fun h => do
      let pre := (← readBytes h 8).toList
      match headerLength pre fileBytes with
      | .error e => return .error e
      | .ok ⟨n, _⟩ =>
        if remoteSize.isSome && localBytes != 8+n then
          return .error (.captureLength (8+n) localBytes)
        let bytes ← readBytes h n
        let after ← path.metadata
        if after.byteSize != stat.byteSize || after.modified != stat.modified then
          return .error .changed
        return inspectHeader pre bytes fileBytes
  catch e => return .error (.io e.toString)

end SafeTensors
