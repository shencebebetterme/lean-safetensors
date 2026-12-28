import SafeTensors.Model

/-!
Byte-level framing. JSON bytes are opaque here. The CLI calls `readLength`
on eight actual bytes and reads only the declared header. The list-based
whole-frame codec below specifies the split without prescribing file I/O.
-/

namespace SafeTensors

def encodeLE : Nat → Nat → List UInt8
  | 0, _ => []
  | k+1, n => UInt8.ofNat n :: encodeLE k (n / 256)

def decodeLE : List UInt8 → Nat
  | [] => 0
  | b :: bs => b.toNat + 256 * decodeLE bs

@[simp] theorem length_encodeLE (k n : Nat) : (encodeLE k n).length = k := by
  induction k generalizing n <;> simp_all [encodeLE]

theorem decode_encodeLE (k n : Nat) (fits : n < 256 ^ k) :
    decodeLE (encodeLE k n) = n := by
  induction k generalizing n with
  | zero => simp at fits; simp [encodeLE, decodeLE, fits]
  | succ k ih =>
    rw [Nat.pow_succ] at fits
    rw [encodeLE, decodeLE, ih _ ((Nat.div_lt_iff_lt_mul (by decide)).mpr fits)]
    exact Nat.mod_add_div _ 256

@[simp] theorem encode_decodeLE (bs : List UInt8) :
    encodeLE bs.length (decodeLE bs) = bs := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    have lt : b.toNat < 256 := b.toNat_lt
    have low : UInt8.ofNat (b.toNat + 256 * decodeLE bs) = b := by
      apply UInt8.toNat_inj.mp
      rw [UInt8.toNat_ofNat']
      change (b.toNat + 256 * decodeLE bs) % 256 = _
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt]
    rw [List.length_cons, decodeLE, encodeLE, low, Nat.add_mul_div_left _ _ (by decide),
      Nat.div_eq_of_lt lt, Nat.zero_add, ih]

theorem decodeLE_lt (bs : List UInt8) : decodeLE bs < 256 ^ bs.length := by
  induction bs with
  | nil => decide
  | cons b bs ih =>
    have lt : b.toNat < 256 := b.toNat_lt
    rw [List.length_cons, Nat.pow_succ, decodeLE]
    omega

/-- A short or overlong prefix is an error, never an implicitly padded integer. -/
def readLength (bs : List UInt8) : Option Nat :=
  if bs.length = 8 then some (decodeLE bs) else none

theorem readLength_encode (n : Nat) (h : n < u64Limit) :
    readLength (encodeLE 8 n) = some n := by
  simp [readLength, decode_encodeLE _ _ (show n < 256 ^ 8 from h)]

theorem readLength_sound {bs : List UInt8} {n : Nat} (h : readLength bs = some n) :
    n < u64Limit ∧ encodeLE 8 n = bs := by
  unfold readLength at h
  split at h
  · rename_i size
    cases h
    have lt := decodeLE_lt bs
    rw [size] at lt
    exact ⟨lt, by rw [← size, encode_decodeLE]⟩
  · contradiction

def frame (header body : List UInt8) : List UInt8 :=
  encodeLE 8 header.length ++ (header ++ body)

def splitFrame (file : List UInt8) : Option (List UInt8 × List UInt8) :=
  let n := decodeLE (file.take 8)
  if 8 + n ≤ file.length then some ((file.drop 8).take n, (file.drop 8).drop n)
  else none

theorem split_frame (header body : List UInt8) (h : header.length < u64Limit) :
    splitFrame (frame header body) = some (header, body) := by
  have lt : header.length < 256 ^ 8 := h
  unfold splitFrame frame
  rw [List.take_left' (length_encodeLE ..), List.drop_left' (length_encodeLE ..),
      decode_encodeLE _ _ lt]
  simp only [List.length_append, length_encodeLE, List.take_left, List.drop_left]
  split <;> first | rfl | omega

theorem frame_split {file header body : List UInt8}
    (h : splitFrame file = some (header, body)) :
    frame header body = file := by
  unfold splitFrame at h
  dsimp only at h
  split at h
  · rename_i fits
    have pre : (file.take 8).length = 8 := List.length_take_of_le (by omega)
    have head : ((file.drop 8).take (decodeLE (file.take 8))).length =
        decodeLE (file.take 8) := List.length_take_of_le (by rw [List.length_drop]; omega)
    cases h
    have round := encode_decodeLE (file.take 8)
    rw [pre] at round
    rw [frame, head, List.take_append_drop, round, List.take_append_drop]
  · contradiction

end SafeTensors
