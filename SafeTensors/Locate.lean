import SafeTensors.File

/-!
Invert an absolute file-byte location into tensor coordinates. The element
bit offset counts positions in a contiguous packed stream. This model makes
no choice about numeric bit significance or the interpretation of the bits.
-/

namespace SafeTensors

/-- Linear-time, tail-recursive row-major coordinate recovery. -/
private def coordsAux (n size : Nat) (rev : List Nat) : List Nat → List Nat
  | [] => rev.reverse
  | d :: ds =>
    let stride := size / d
    coordsAux (n % stride) stride (n / stride :: rev) ds

private theorem coordsAux_acc (n size : Nat) (rev ds : List Nat) :
    coordsAux n size rev ds = rev.reverse ++ coordsAux n size [] ds := by
  induction ds generalizing rev n size with
  | nil => simp [coordsAux]
  | cons d ds ih =>
    rw [coordsAux, coordsAux]
    rw [ih _ _ (_ :: rev), ih _ _ [_]]
    simp

def coordinates (n : Nat) (ds : List Nat) : List Nat :=
  coordsAux n (ds.foldl (· * ·) 1) [] ds

private theorem coordinates_cons (n d : Nat) (ds : List Nat) (hd : 0 < d) :
    coordinates n (d :: ds) = n / ds.prod :: coordinates (n % ds.prod) ds := by
  unfold coordinates
  rw [← List.prod_eq_foldl_nat, ← List.prod_eq_foldl_nat, List.prod_cons,
      coordsAux, Nat.mul_div_cancel_left _ hd, coordsAux_acc _ _ [_]]
  simp

theorem coordinates_spec {n : Nat} {ds : List Nat} (h : n < ds.prod) :
    Index (coordinates n ds) ds ∧ rowMajor (coordinates n ds) ds = n := by
  induction ds generalizing n with
  | nil =>
    simp at h
    subst n
    exact ⟨.scalar, rfl⟩
  | cons d ds ih =>
    rw [List.prod_cons] at h
    have positive := Nat.lt_of_le_of_lt (Nat.zero_le _) h
    have hd := Nat.pos_of_mul_pos_right positive
    have hs := Nat.pos_of_mul_pos_left positive
    obtain ⟨ix, value⟩ := ih (Nat.mod_lt n hs)
    rw [coordinates_cons n d ds hd]
    refine ⟨.axis ((Nat.div_lt_iff_lt_mul hs).mpr h) ix, ?_⟩
    rw [rowMajor, value, Nat.mul_comm, Nat.div_add_mod]

theorem Index.coordinates_rowMajor {is ds : List Nat} (ix : Index is ds) :
    coordinates (rowMajor is ds) ds = is := by
  induction ix with
  | scalar => rfl
  | @axis i d is ds lt tail ih =>
    have h := tail.lt_elements
    have hs := Nat.lt_of_le_of_lt (Nat.zero_le _) h
    rw [rowMajor, coordinates_cons _ _ _ (by omega), Nat.add_comm,
      Nat.add_mul_div_right _ _ hs, Nat.div_eq_of_lt h,
      Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h, Nat.zero_add, ih]

theorem rowMajor_injective {a b ds : List Nat} (ha : Index a ds) (hb : Index b ds)
    (same : rowMajor a ds = rowMajor b ds) : a = b := by
  rw [← ha.coordinates_rowMajor, ← hb.coordinates_rowMajor, same]

structure Location where
  linear : Nat
  indices : List Nat
  within : Nat
  deriving Repr, DecidableEq

def Tensor.locateBit (t : Tensor) (offset : Nat) : Location :=
  let linear := offset / t.dtype.bits
  ⟨linear, coordinates linear t.shape, offset % t.dtype.bits⟩

/-- Every valid packed-stream bit decodes to a legal index and in-element
position which reconstruct its original location exactly. -/
theorem Tensor.locateBit_spec {t : Tensor} (h : t.Exact) {offset : Nat}
    (inside : offset < t.byteCount * 8) :
    let loc := t.locateBit offset
    Index loc.indices t.shape ∧ loc.within < t.dtype.bits ∧
      rowMajor loc.indices t.shape = loc.linear ∧
      loc.linear * t.dtype.bits + loc.within = offset := by
  rw [h.size, bitCount] at inside
  have p := t.dtype.bits_pos
  obtain ⟨ix, linear⟩ := coordinates_spec ((Nat.div_lt_iff_lt_mul p).mpr inside)
  exact ⟨ix, Nat.mod_lt _ p, linear, by
    simp only [locateBit]; rw [Nat.mul_comm, Nat.div_add_mod]⟩

theorem Tensor.locateBit_inverse {t : Tensor} {is : List Nat} {bit : Nat}
    (ix : Index is t.shape) (hb : bit < t.dtype.bits) :
    t.locateBit (rowMajor is t.shape * t.dtype.bits + bit) =
      ⟨rowMajor is t.shape, is, bit⟩ := by
  simp only [locateBit, Nat.add_comm _ bit,
    Nat.add_mul_div_right _ _ t.dtype.bits_pos, Nat.div_eq_of_lt hb,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hb, Nat.zero_add, ix.coordinates_rowMajor]

namespace Inspection

/-- Resolve an absolute byte, excluding the prefix and header. -/
def owner? (r : Inspection) (pos : Nat) : Option Tensor :=
  if pos < 8 + r.headerBytes then none
  else r.tensors.find? (fun t => decide (t.owns (pos - (8 + r.headerBytes))))

theorem owner_iff {r : Inspection} {pos : Nat} {t : Tensor} :
    r.owner? pos = some t ↔ t ∈ r.tensors ∧ (t.fileOffsets r.headerBytes).1 ≤ pos ∧
      pos < (t.fileOffsets r.headerBytes).2 := by
  simp only [owner?, Tensor.fileOffsets]
  split
  · simp; omega
  · constructor
    · intro h
      have own : t.owns (pos - (8 + r.headerBytes)) := of_decide_eq_true
        (List.find?_some (p := fun u : Tensor => decide (u.owns (pos - (8 + r.headerBytes)))) h)
      unfold Tensor.owns at own
      exact ⟨List.mem_of_find?_eq_some h, by omega, by omega⟩
    · rintro ⟨ht, lo, hi⟩
      let off := pos - (8 + r.headerBytes)
      have bound := (r.layout.bounds t ht).2
      have inside : off < r.dataBytes := by unfold off; omega
      obtain ⟨u, only⟩ := List.length_eq_one_iff.mp (unique_owner r.checked inside)
      have mem : t ∈ r.tensors.filter (fun a => decide (a.owns off)) :=
        List.mem_filter.mpr ⟨ht, decide_eq_true (by unfold Tensor.owns off; omega)⟩
      rw [only, List.mem_singleton] at mem
      rw [← List.head?_filter, only, mem]
      rfl

theorem owner_exists_iff (r : Inspection) (pos : Nat) :
    (∃ t, r.owner? pos = some t) ↔ 8 + r.headerBytes ≤ pos ∧ pos < r.fileBytes := by
  have := r.size_eq
  constructor
  · rintro ⟨t, h⟩
    obtain ⟨ht, lo, hi⟩ := owner_iff.mp h
    have bound := (r.layout.bounds t ht).2
    simp only [Tensor.fileOffsets] at lo hi
    omega
  · rintro ⟨lo, hi⟩
    obtain ⟨t, ht, own⟩ := r.layout.covers (pos - (8 + r.headerBytes))
      (Nat.zero_le _) (by omega)
    unfold Tensor.owns at own
    exact ⟨t, owner_iff.mpr ⟨ht, by simp only [Tensor.fileOffsets]; omega,
      by simp only [Tensor.fileOffsets]; omega⟩⟩

/-- A query about an absolute byte returns coordinates that map back to
that file position and bit. This includes both sides of a packed boundary. -/
theorem locate_file_bit {r : Inspection} {pos bit : Nat} {t : Tensor}
    (found : r.owner? pos = some t) (hb : bit < 8) :
    let start := (t.fileOffsets r.headerBytes).1
    let loc := t.locateBit ((pos - start) * 8 + bit)
    Index loc.indices t.shape ∧ loc.within < t.dtype.bits ∧
      start * 8 + rowMajor loc.indices t.shape * t.dtype.bits + loc.within =
        pos * 8 + bit := by
  obtain ⟨ht, lo, hi⟩ := owner_iff.mp found
  have h := r.layout.sized t ht
  let start := (t.fileOffsets r.headerBytes).1
  have inside : (pos - start) * 8 + bit < t.byteCount * 8 := by
    simp only [start, Tensor.fileOffsets, Tensor.byteCount] at *
    omega
  obtain ⟨ix, within, lin, back⟩ := Tensor.locateBit_spec h inside
  refine ⟨ix, within, ?_⟩
  change start * 8 + rowMajor (t.locateBit ((pos - start) * 8 + bit)).indices t.shape *
    t.dtype.bits + _ = _
  rw [lin]
  unfold start at *
  omega

end Inspection
end SafeTensors
