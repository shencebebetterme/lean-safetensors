import SafeTensors.BF16Quant
import SafeTensors.AWQGroup

/-!
A checked lookup table amortizes exact rounding over all occurrences of a
BF16 word. The matrix scan checks each observation and counts positions
where removing both binary32 roundings would change the exported byte.
-/

namespace SafeTensors.BF16
open AWQ

abbrev Bits := Fin 65536

def bitsAt {n k : Nat} (src : Field n k 2) (o : Fin n) (i : Fin k) : Bits :=
  let a := src.byte o i 0
  let b := src.byte o i 1
  ⟨a.toNat + 256 * b.toNat, by have := a.toNat_lt; have := b.toNat_lt; omega⟩

theorem bitsAt_le {n k : Nat} (src : Field n k 2) (o : Fin n) (i : Fin k) :
    (bitsAt src o i).val = decodeLE [src.byte o i 0, src.byte o i 1] := by
  simp [bitsAt, decodeLE]

structure Slot where
  byte : Nat
  changed : Nat
  half : Nat

/-- Materialize an array once per matrix. No unverified host lookup table
enters the fast inner loop. -/
structure Cache {n : Nat} (f : Fin n → Slot) where
  values : Array Slot
  size : values.size = n
  exact : ∀ i : Fin n, values[i.val]'(by rw [size]; exact i.isLt) = f i

namespace Cache
variable {n : Nat} {f : Fin n → Slot}

def build (g : Fin n → Slot) : Cache g :=
  ⟨Array.ofFn g, by simp, by intro i; simp⟩

def get (c : Cache f) (i : Fin n) := c.values[i.val]'(by rw [c.size]; exact i.isLt)

theorem get_eq (c : Cache f) (i : Fin n) : c.get i = f i := by
  exact c.exact i

end Cache

namespace Params
variable (p : Params)

def half (w : Nat) : Nat := if 2 * magnitude w = p.peakUnits then 1 else 0

/-- Invalid slots cannot compare equal to a byte. -/
def slot (w : Bits) : Slot :=
  if p.accepts w.val then ⟨p.byte w.val, p.change w.val, p.half w.val⟩ else ⟨256, 0, 0⟩

theorem read (lookup : Bits → Slot) (eq : lookup = p.slot) (w : Bits) (v : UInt8) (valid : p.valid = true)
    (ok : (lookup w).byte = v.toNat) :
    p.Correct w.val ∧ p.byte w.val = v.toNat ∧ (lookup w).changed = p.change w.val ∧
    (lookup w).half = p.half w.val := by
  rw [eq, slot] at ok ⊢
  split at ok
  · rename_i pass
    rw [ite_eq_left pass]
    exact ⟨p.correct _ (p.scale_spec valid).2.1 pass, ok, rfl, rfl⟩
  · have : (256 : Nat) = v.toNat := ok
    have := v.toNat_lt
    omega

end Params

structure Acc where
  valid : Bool
  differences : Nat
  halves : Nat
  deriving Repr

/-- One common traversal for [N,K] → [K,N] signed projections and
[N,K] → [N,K] unsigned embeddings. -/
structure Matrix (n k : Nat) where
  source : Field n k 2
  observed : Fin n → Fin k → UInt8
  peakOut : Fin n
  peakIn : Fin k
  params : Params
  lookup : Bits → Slot
  exact : lookup = params.slot

namespace Matrix
variable {n k : Nat} (m : Matrix n k)

def prepare (source : Field n k 2) (observed : Fin n → Fin k → UInt8)
    (peakOut : Fin n) (peakIn : Fin k) (p : Params) : Matrix n k :=
  let c := Cache.build p.slot
  ⟨source, observed, peakOut, peakIn, p, c.get, funext c.get_eq⟩

def word (o : Fin n) (i : Fin k) := (bitsAt m.source o i).val

def entry (o : Fin n) (i : Fin k) := m.lookup (bitsAt m.source o i)

def advance (o : Fin n) (a : Acc) (i : Fin k) : Acc :=
  let e := m.entry o i
  ⟨a.valid && decide (e.byte = (m.observed o i).toNat),
    a.differences + e.changed, a.halves + e.half⟩

def scan (a : Acc) (o : Fin n) := (List.finRange k).foldl (m.advance o) a

def initial : Acc :=
  ⟨m.params.valid && decide (m.params.peak = absolute (m.word m.peakOut m.peakIn)), 0, 0⟩

def result := (List.finRange n).foldl m.scan m.initial

def differences (o : Fin n) : Nat :=
  ((List.finRange k).map fun i => m.params.change (m.word o i)).sum

def halves (o : Fin n) : Nat :=
  ((List.finRange k).map fun i => m.params.half (m.word o i)).sum

theorem row_valid (o : Fin n) (xs : List (Fin k)) (a : Acc)
    (ok : (xs.foldl (m.advance o) a).valid = true) :
    a.valid = true ∧ ∀ i ∈ xs, (m.entry o i).byte = (m.observed o i).toNat := by
  induction xs generalizing a with
  | nil => exact ⟨ok, by simp⟩
  | cons i is ih =>
    obtain ⟨head,tail⟩ := ih (m.advance o a i) ok
    simp only [advance, Bool.and_eq_true, decide_eq_true_eq] at head
    exact ⟨head.1, fun _ mem => (List.mem_cons.mp mem).elim (by rintro rfl; exact head.2) (tail _)⟩

theorem rows_valid (xs : List (Fin n)) (a : Acc) (ok : (xs.foldl m.scan a).valid = true) :
    a.valid = true ∧ ∀ o ∈ xs, ∀ i, (m.entry o i).byte = (m.observed o i).toNat := by
  induction xs generalizing a with
  | nil => exact ⟨ok, by simp⟩
  | cons o os ih =>
    obtain ⟨row,tail⟩ := ih (m.scan a o) ok
    obtain ⟨init,head⟩ := m.row_valid o (List.finRange k) a row
    exact ⟨init, fun _ mem => (List.mem_cons.mp mem).elim
      (by rintro rfl; exact fun i => head i (List.mem_finRange i)) (tail _)⟩

theorem checked (ok : m.result.valid = true) : m.params.valid = true ∧
    m.params.peak = absolute (m.word m.peakOut m.peakIn) ∧ ∀ o i,
    m.params.Correct (m.word o i) ∧ m.params.byte (m.word o i) = (m.observed o i).toNat ∧
    (m.entry o i).changed = m.params.change (m.word o i) ∧
    (m.entry o i).half = m.params.half (m.word o i) := by
  obtain ⟨init,pass⟩ := m.rows_valid (List.finRange n) m.initial ok
  simp only [initial, Bool.and_eq_true, decide_eq_true_eq] at init
  exact ⟨init.1, init.2, fun o i => m.params.read m.lookup m.exact _ _ init.1 (pass o (List.mem_finRange o) i)⟩

theorem maximum (ok : m.result.valid = true) :
    m.params.Scale ∧ m.params.peakUnits = magnitude (m.word m.peakOut m.peakIn) ∧
    ∀ o i, magnitude (m.word o i) ≤ m.params.peakUnits := by
  obtain ⟨valid,peak,pass⟩ := m.checked ok
  refine ⟨m.params.scale_spec valid, ?_, fun o i => (pass o i).1.2.1⟩
  simp only [Params.peakUnits, magnitude, peak, absolute, Nat.mod_mod]
  rfl

theorem cell (ok : m.result.valid = true) (o : Fin n) (i : Fin k) :
    m.params.Correct (m.word o i) ∧ m.params.byte (m.word o i) = (m.observed o i).toNat :=
  ⟨((m.checked ok).2.2 o i).1, ((m.checked ok).2.2 o i).2.1⟩

theorem row_count (ok : m.result.valid = true) (o : Fin n) (xs : List (Fin k)) (a : Acc) :
    (xs.foldl (m.advance o) a).differences =
      a.differences + (xs.map fun i => m.params.change (m.word o i)).sum := by
  induction xs generalizing a with
  | nil => simp
  | cons i is ih =>
    rw [List.foldl_cons, ih]
    simp only [advance, ((m.checked ok).2.2 o i).2.2.1, List.map_cons, List.sum_cons, Nat.add_assoc]

theorem rows_count (ok : m.result.valid = true) (xs : List (Fin n)) (a : Acc) :
    (xs.foldl m.scan a).differences = a.differences + (xs.map m.differences).sum := by
  induction xs generalizing a with
  | nil => simp
  | cons o os ih =>
    rw [List.foldl_cons, ih]
    simp only [scan, m.row_count ok, differences, List.map_cons, List.sum_cons, Nat.add_assoc]

theorem count (ok : m.result.valid = true) :
    m.result.differences = ((List.finRange n).map m.differences).sum := by
  rw [result, m.rows_count ok]; exact Nat.zero_add _

theorem row_halves (ok : m.result.valid = true) (o : Fin n) (xs : List (Fin k)) (a : Acc) :
    (xs.foldl (m.advance o) a).halves =
      a.halves + (xs.map fun i => m.params.half (m.word o i)).sum := by
  induction xs generalizing a with
  | nil => simp
  | cons i is ih =>
    rw [List.foldl_cons, ih]
    simp only [advance, ((m.checked ok).2.2 o i).2.2.2, List.map_cons, List.sum_cons, Nat.add_assoc]

theorem rows_halves (ok : m.result.valid = true) (xs : List (Fin n)) (a : Acc) :
    (xs.foldl m.scan a).halves = a.halves + (xs.map m.halves).sum := by
  induction xs generalizing a with
  | nil => simp
  | cons o os ih =>
    rw [List.foldl_cons, ih]
    simp only [scan, m.row_halves ok, halves, List.map_cons, List.sum_cons, Nat.add_assoc]

theorem half_count (ok : m.result.valid = true) :
    m.result.halves = ((List.finRange n).map m.halves).sum := by
  rw [result, m.rows_halves ok]; exact Nat.zero_add _

theorem signed_cell (ok : m.result.valid = true) (kind : m.params.kind = .i8)
    (o : Fin n) (i : Fin k) :
    decode (m.observed o i).toNat = signed (m.word o i) (m.params.deployed (m.word o i)) ∧
    -127 ≤ decode (m.observed o i).toNat ∧ decode (m.observed o i).toNat ≤ 127 := by
  obtain ⟨pass,byte⟩ := m.cell ok o i
  have bound := (pass.2.2.2.2.2.2 kind).1
  rw [← byte, Params.byte, kind]
  obtain ⟨eq,lo,hi⟩ := i8_exact (w := m.word o i) bound
  rw [eq]; exact ⟨rfl,lo,hi⟩

theorem changed (ok : m.result.valid = true) (kind : m.params.kind = .i8)
    (o : Fin n) (i : Fin k)
    (diff : (m.observed o i).toNat ≠ m.params.idealByte (m.word o i)) :
    2 * magnitude (m.word o i) = m.params.peakUnits ∧
    decode (m.observed o i).toNat = signed (m.word o i) 63 ∧
    decode (m.params.idealByte (m.word o i)) = signed (m.word o i) 64 := by
  obtain ⟨pass,byte⟩ := m.cell ok o i
  rw [← byte] at diff
  obtain ⟨half,d,h⟩ := (pass.2.2.2.2.2.2 kind).2.2 diff
  rw [(m.signed_cell ok kind o i).1, d, Params.idealByte, kind, h, (i8_exact (by decide : 64 ≤ 127)).1]
  exact ⟨half, rfl, rfl⟩

end Matrix

/-- Non-quantized biases and normalization vectors are widened, including
the distinction between the two signed zeros. -/
def dense {n : Nat} (src : Field 1 n 2) (dst : Field 1 n 4) : Bool :=
  (List.finRange n).all fun i =>
    let w := (bitsAt src 0 i).val
    finite w && decide ((dst.word 0 i).bits = w * 65536)

theorem dense_spec {n : Nat} {src : Field 1 n 2} {dst : Field 1 n 4}
    (ok : dense src dst = true) (i : Fin n) :
    let w := (bitsAt src 0 i).val
    (dst.word 0 i).bits = w * 65536 ∧ finite32 (dst.word 0 i).bits = true ∧
      units32 (dst.word 0 i).bits = signed w (magnitude w) := by
  have pass := List.all_eq_true.mp ok i (List.mem_finRange i)
  simp only [Bool.and_eq_true, decide_eq_true_eq] at pass
  rw [pass.2]
  exact ⟨rfl,widen pass.1⟩

end SafeTensors.BF16
