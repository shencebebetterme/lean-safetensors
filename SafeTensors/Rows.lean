import SafeTensors.Locate
import SafeTensors.Index

/-!
Plan a single inclusive range for consecutive first-axis rows, using only
an inspected tensor. For packed rows the enclosing bytes can contain bits
from adjacent rows. The offsets count physical stream positions and make
no assertion about the numerical significance of a bit.
-/

namespace SafeTensors

/-- Half-open bit offsets measured from the start of one tensor. -/
structure BitSpan where
  first : Nat
  stop : Nat
  deriving Repr, DecidableEq

namespace BitSpan

def bitCount (s : BitSpan) := s.stop - s.first

/-- `base` is the absolute file byte at which this tensor starts. -/
def httpRange? (s : BitSpan) (base : Nat) : Option (Nat × Nat) :=
  if s.first < s.stop then some (base + s.first / 8, base + (s.stop - 1) / 8)
  else none

def leadingBits (s : BitSpan) := if s.first < s.stop then s.first % 8 else 0

def trailingBits (s : BitSpan) := if s.first < s.stop then 7 - (s.stop - 1) % 8 else 0

/-- The two residuals account for every extra bit in the enclosing bytes. -/
theorem trim_spec {s : BitSpan} {base lo hi : Nat}
    (found : s.httpRange? base = some (lo, hi)) :
    s.leadingBits < 8 ∧ s.trailingBits < 8 ∧
    lo * 8 + s.leadingBits = base * 8 + s.first ∧
    base * 8 + s.stop + s.trailingBits = (hi + 1) * 8 ∧
    (hi + 1 - lo) * 8 = s.leadingBits + s.bitCount + s.trailingBits := by
  unfold httpRange? at found
  split at found
  · rename_i h
    simp only [Option.some.injEq, Prod.mk.injEq] at found
    simp only [leadingBits, trailingBits, bitCount, ite_eq_left h]
    omega
  · contradiction

/-- Necessary and sufficient conditions for any inclusive byte range to
cover the bit span. In particular the returned interval is the smallest. -/
theorem minimal {s : BitSpan} {base lo hi : Nat}
    (found : s.httpRange? base = some (lo, hi)) (a b : Nat) :
    (∀ i, s.first ≤ i → i < s.stop → a ≤ base + i / 8 ∧ base + i / 8 ≤ b) ↔
      a ≤ lo ∧ hi ≤ b := by
  unfold httpRange? at found
  split at found
  · simp only [Option.some.injEq, Prod.mk.injEq] at found
    constructor
    · intro covers
      have left := covers s.first (Nat.le_refl _) (by omega)
      have right := covers (s.stop - 1) (by omega) (by omega)
      omega
    · intro covers i start stop
      omega
  · contradiction

end BitSpan

inductive RowIssue where
  | scalar
  | outOfBounds (rows : Nat)
  deriving Repr, DecidableEq

namespace Tensor

/-- Strict first-axis selection. Calculate the stride from the checked
extent in constant work. For a zero first axis the only legal query is
`(0, 0)`. Avoid multiplying a potentially enormous suffix of the shape. -/
def selectRows (t : Tensor) (start count : Nat) : Except RowIssue BitSpan :=
  match t.shape with
  | [] => .error .scalar
  | rows :: _ =>
    if start + count ≤ rows then
      let stride := if rows = 0 then 0 else t.byteCount * 8 / rows
      .ok ⟨start * stride, (start + count) * stride⟩
    else .error (.outOfBounds rows)

/-- The executable accepts exactly the in-bounds requests and returns the
bit interval implied by the product of every dimension after the first. -/
theorem selectRows_iff {t : Tensor} (h : t.Exact) {start count : Nat} {s : BitSpan} :
    t.selectRows start count = .ok s ↔
      ∃ rows ds, t.shape = rows :: ds ∧ start + count ≤ rows ∧
        s = ⟨start * ds.prod * t.dtype.bits, (start + count) * ds.prod * t.dtype.bits⟩ := by
  unfold selectRows
  cases shape : t.shape with
  | nil => simp
  | cons rows ds =>
    simp only [List.cons.injEq, and_assoc]
    split
    · rename_i bound
      by_cases zero : rows = 0
      · have empty : start = 0 ∧ count = 0 := by omega
        simp [empty.1, empty.2, eq_comm]
      · rw [ite_eq_right zero, h.size, bitCount, shape, List.prod_cons,
            Nat.mul_assoc, Nat.mul_div_cancel_left _ (Nat.pos_of_ne_zero zero)]
        simp [bound, Nat.mul_assoc, eq_comm]
    · rename_i bad
      simp [bad]

theorem selectRows_bounds {t : Tensor} (h : t.Exact) {start count : Nat} {s : BitSpan}
    (ok : t.selectRows start count = .ok s) :
    s.first ≤ s.stop ∧ s.stop ≤ t.byteCount * 8 := by
  obtain ⟨rows, ds, shape, bound, rfl⟩ := (selectRows_iff h).mp ok
  rw [h.size, bitCount, shape, List.prod_cons]
  exact ⟨Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.le_add_right _ _)),
    Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ bound)⟩

/-- An empty interval at any valid position, or a nonempty selection of
zero-width rows, requests no bytes. -/
theorem selectRows_empty_iff {t : Tensor} (h : t.Exact) {start count : Nat} {s : BitSpan}
    (ok : t.selectRows start count = .ok s) (base : Nat) :
    s.httpRange? base = none ↔ count = 0 ∨ 0 ∈ t.shape := by
  have no : s.httpRange? base = none ↔ s.first = s.stop := by
    have := selectRows_bounds h ok
    unfold BitSpan.httpRange?
    split <;> simp <;> omega
  rw [no]
  obtain ⟨rows, ds, shape, bound, rfl⟩ := (selectRows_iff h).mp ok
  by_cases empty : 0 ∈ ds <;>
    simp [Nat.add_mul, Nat.mul_eq_zero, prod_zero_iff, Nat.ne_of_gt t.dtype.bits_pos,
      shape, empty] <;> omega

/-- Compare a bit within a legal row-major element to a row boundary. -/
private theorem before_row {is ds : List Nat} {bit width : Nat}
    (ix : Index is ds) (hb : bit < width) (row bound : Nat) :
    (row * ds.prod + rowMajor is ds) * width + bit < bound * ds.prod * width ↔
      row < bound := by
  constructor
  · intro lt
    by_cases ge : bound ≤ row
    · have := Nat.mul_le_mul_right width
        (Nat.le_trans (Nat.mul_le_mul_right ds.prod ge) (Nat.le_add_right _ (rowMajor is ds)))
      omega
    · omega
  · intro lt
    have next := Nat.mul_le_mul_right ds.prod lt
    rw [Nat.succ_mul] at next
    have elem := ix.lt_elements
    have upper := Nat.mul_le_mul_right width
      (show row * ds.prod + rowMajor is ds + 1 ≤ bound * ds.prod by omega)
    rw [Nat.succ_mul] at upper
    omega

/-- A bit of a legal element belongs to the selected interval exactly when
the element's leading coordinate belongs to the requested rows. -/
theorem selectRows_index_iff {t : Tensor} (h : t.Exact) {start count : Nat} {s : BitSpan}
    (ok : t.selectRows start count = .ok s) {row bit : Nat} {is : List Nat}
    (ix : Index (row :: is) t.shape) (hb : bit < t.dtype.bits) :
    let i := rowMajor (row :: is) t.shape * t.dtype.bits + bit
    s.first ≤ i ∧ i < s.stop ↔ start ≤ row ∧ row < start + count := by
  obtain ⟨rows, ds, shape, _, rfl⟩ := (selectRows_iff h).mp ok
  rw [shape] at ix ⊢
  cases ix with
  | axis _ tail =>
    simp only [rowMajor]
    have := before_row tail hb row start
    have := before_row tail hb row (start + count)
    omega

/-- A tensor-relative bit position has a witness in the requested rows. -/
def InRows (t : Tensor) (start count i : Nat) : Prop :=
  ∃ row is bit, Index (row :: is) t.shape ∧ start ≤ row ∧ row < start + count ∧
    bit < t.dtype.bits ∧ i = rowMajor (row :: is) t.shape * t.dtype.bits + bit

/-- No missing elements and no holes. The selected bit interval is exactly
the set of bits reachable by legal coordinates in the requested rows. -/
theorem selectRows_bits {t : Tensor} (h : t.Exact) {start count : Nat} {s : BitSpan}
    (ok : t.selectRows start count = .ok s) (i : Nat) :
    t.InRows start count i ↔ s.first ≤ i ∧ i < s.stop := by
  constructor
  · rintro ⟨row, is, bit, ix, lo, hi, hb, rfl⟩
    exact (selectRows_index_iff h ok ix hb).mpr ⟨lo, hi⟩
  · intro inside
    have lt := Nat.lt_of_lt_of_le inside.2 (selectRows_bounds h ok).2
    obtain ⟨ix, hb, lin, back⟩ := locateBit_spec h lt
    rw [← lin] at back
    cases coords : (t.locateBit i).indices with
    | nil =>
      rw [coords] at ix
      obtain ⟨_, _, shape, _⟩ := (selectRows_iff h).mp ok
      rw [shape] at ix
      cases ix
    | cons row is =>
      rw [coords] at ix back
      have inRows := (selectRows_index_iff h ok ix hb).mp (by rw [back]; exact inside)
      exact ⟨row, is, _, ix, inRows.1, inRows.2, hb, back.symm⟩

end Tensor

/-- The planned HTTP range lies inside the selected tensor and its file.
An alternative inclusive range covers every bit of every requested element
if and only if it contains the planned range. -/
theorem Inspection.row_range {r : Inspection} {t : Tensor} (ht : t ∈ r.tensors)
    {start count lo hi : Nat} {s : BitSpan}
    (ok : t.selectRows start count = .ok s)
    (found : s.httpRange? (t.fileOffsets r.headerBytes).1 = some (lo, hi)) :
    let base := (t.fileOffsets r.headerBytes).1
    base ≤ lo ∧ lo ≤ hi ∧ hi < (t.fileOffsets r.headerBytes).2 ∧ hi < r.fileBytes ∧
    ∀ a b, (∀ i, t.InRows start count i → a ≤ base + i / 8 ∧ base + i / 8 ≤ b) ↔
      a ≤ lo ∧ hi ≤ b := by
  have h := r.layout.sized t ht
  have minimal : ∀ a b, (∀ i, t.InRows start count i →
      a ≤ (t.fileOffsets r.headerBytes).1 + i / 8 ∧
      (t.fileOffsets r.headerBytes).1 + i / 8 ≤ b) ↔ a ≤ lo ∧ hi ≤ b := by
    intro a b
    simp only [Tensor.selectRows_bits h ok, and_imp]
    exact BitSpan.minimal found a b
  unfold BitSpan.httpRange? at found
  split at found
  case isFalse => contradiction
  simp only [Option.some.injEq, Prod.mk.injEq] at found
  have lt := Tensor.selectRows_bounds h ok
  have ord := h.ordered
  have cap := (r.layout.bounds t ht).2
  have size := r.size_eq
  refine ⟨?_, ?_, ?_, ?_, minimal⟩ <;>
    simp only [Tensor.fileOffsets, Tensor.byteCount] at * <;> omega

/-- Every requested byte, including each rounded edge, contains a bit in
the selected rows. This characterization also rules out internal gaps. -/
theorem Inspection.row_byte_iff {r : Inspection} {t : Tensor} (ht : t ∈ r.tensors)
    {start count lo hi : Nat} {s : BitSpan}
    (ok : t.selectRows start count = .ok s)
    (found : s.httpRange? (t.fileOffsets r.headerBytes).1 = some (lo, hi)) (pos : Nat) :
    lo ≤ pos ∧ pos ≤ hi ↔
      ∃ i, t.InRows start count i ∧ pos = (t.fileOffsets r.headerBytes).1 + i / 8 := by
  simp only [Tensor.selectRows_bits (r.layout.sized t ht) ok]
  unfold BitSpan.httpRange? at found
  split at found
  case isFalse => contradiction
  simp only [Option.some.injEq, Prod.mk.injEq] at found
  constructor
  · intro inside
    -- The first byte can also contain a suffix of the preceding row.
    by_cases first : pos = lo
    · exact ⟨s.first, by omega⟩
    · exact ⟨(pos - (t.fileOffsets r.headerBytes).1) * 8, by omega⟩
  · rintro ⟨i, inside, posEq⟩
    omega

/-- In a checked shard set, the name and filename match the index and
every byte of the plan resolves back to that same tensor. -/
theorem Shards.row_owners {index : Shards.Manifest} {shards : List Shards.Shard}
    (checked : Shards.validateIndex index shards = none)
    {shard : Shards.Shard} (hs : shard ∈ shards) {t : Tensor} (ht : t ∈ shard.file.tensors)
    {start count lo hi : Nat} {s : BitSpan}
    (ok : t.selectRows start count = .ok s)
    (found : s.httpRange? (t.fileOffsets shard.file.headerBytes).1 = some (lo, hi)) :
    (t.name, shard.filename) ∈ index.weights ∧
      ∀ pos, lo ≤ pos → pos ≤ hi → shard.file.owner? pos = some t := by
  refine ⟨(Shards.declared_iff_present checked _ _).mpr ⟨shard, hs, rfl, t, ht, rfl⟩, ?_⟩
  intro pos lower upper
  obtain ⟨left, _, right, _⟩ := Inspection.row_range ht ok found
  exact Inspection.owner_iff.mpr
    ⟨ht, Nat.le_trans left lower, Nat.lt_of_le_of_lt upper right⟩

end SafeTensors
