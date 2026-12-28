import SafeTensors.BF16Matrix

/-!
An input-axis Gather and a matching weight-row permutation preserve the
integer projection. A separate check decides universal signed 16-bit
safety of every adjacent pair before activation zero-point correction.
-/

namespace SafeTensors.BF16
open AWQ

structure Order (k : Nat) where
  indices : Field 1 k 8

namespace Order
variable {k : Nat} (p : Order k)

def raw (r : Fin k) :=
  let atIndex := p.indices.byte 0 r
  decodeLE [atIndex 0, atIndex 1, atIndex 2, atIndex 3,
            atIndex 4, atIndex 5, atIndex 6, atIndex 7]

def index (r : Fin k) : Fin k :=
  if ok : p.raw r < k then ⟨p.raw r, ok⟩ else r

def rows := (List.finRange k).map p.index

def check : Bool :=
  (List.finRange k).all (fun r => decide (p.raw r < k)) &&
  decide (p.rows.mergeSort (fun a b => decide (a.val ≤ b.val)) = List.finRange k)

theorem permutation (ok : p.check = true) :
    (∀ r, p.raw r = (p.index r).val) ∧ p.rows.Perm (List.finRange k) := by
  simp only [check, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at ok
  refine ⟨fun r => ?_, ?_⟩
  · simp [index, ok.1 r (List.mem_finRange r)]
  · have rule := (List.mergeSort_perm p.rows (fun a b => decide (a.val ≤ b.val))).symm
    rw [ok.2] at rule
    exact rule

theorem same_sum {u v : List Int} (eq : u.Perm v) : u.sum = v.sum := by
  induction eq with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap x y l => simp only [List.sum_cons]; omega
  | trans _ _ ih jh => exact ih.trans jh

theorem sum (ok : p.check = true) (f : Fin k → Int) :
    ((List.finRange k).map fun r => f (p.index r)).sum =
      ((List.finRange k).map f).sum := by
  have eq := same_sum (((p.permutation ok).2).map f)
  simpa only [rows, List.map_map, Function.comp_def] using eq

end Order

structure Repair (n k : Nat) where
  base : Matrix n k
  order : Order k
  packed : Field k n 1

namespace Repair
variable {n k : Nat} (r : Repair n k)

def check : Bool :=
  r.order.check && (List.finRange k).all fun row =>
    let original := r.order.index row
    (List.finRange n).all fun o => decide (r.packed.byte row o 0 = r.base.observed o original)

theorem rows (ok : r.check = true) :
    r.order.check = true ∧ ∀ row o,
      r.packed.byte row o 0 = r.base.observed o (r.order.index row) := by
  simp only [check, Bool.and_eq_true, List.all_eq_true, List.mem_finRange, forall_const,
    decide_eq_true_eq] at ok
  exact ok

/-- Recover the BF16 source coordinate even after both the transpose
and a Gather that moves the input row. -/
theorem origin (ok : r.check = true) (valid : r.base.result.valid = true)
    (row : Fin k) (o : Fin n) :
    let i := r.order.index row
    r.order.raw row = i.val ∧
    r.base.params.Correct (r.base.word o i) ∧
    r.base.params.byte (r.base.word o i) = (r.packed.byte row o 0).toNat := by
  obtain ⟨order,eq⟩ := r.rows ok
  rw [eq]
  exact ⟨(r.order.permutation order).1 row, r.base.cell valid o _⟩

/-- Integer dot products with an arbitrary common activation zero point.
The common weight zero point in the I8 profile is zero. -/
theorem projection (ok : r.check = true) (x : Fin k → Int) (z : Int) (o : Fin n) :
    ((List.finRange k).map fun row =>
      (x (r.order.index row) - z) * decode (r.packed.byte row o 0).toNat).sum =
    ((List.finRange k).map fun i =>
      (x i - z) * decode (r.base.observed o i).toNat).sum := by
  obtain ⟨order,eq⟩ := r.rows ok
  simp only [eq]
  exact r.order.sum order (fun i => (x i - z) * decode (r.base.observed o i).toNat)

theorem source_dot (ok : r.check = true) (valid : r.base.result.valid = true)
    (kind : r.base.params.kind = .i8) (x : Fin k → Int) (z : Int) (o : Fin n) :
    ((List.finRange k).map fun row =>
      (x (r.order.index row) - z) * decode (r.packed.byte row o 0).toNat).sum =
    ((List.finRange k).map fun i =>
      let w := r.base.word o i
      (x i - z) * signed w (r.base.params.deployed w)).sum := by
  rw [r.projection ok]
  simp only [(r.base.signed_cell valid kind o _).1]

end Repair

def fits (a b : UInt8) : Bool :=
  decide (-128 ≤ decode a.toNat + decode b.toNat ∧ decode a.toNat + decode b.toNat ≤ 128)

private theorem bound (v : UInt8) : -128 ≤ decode v.toNat ∧ decode v.toNat ≤ 127 := by
  have := v.toNat_lt
  unfold decode
  split <;> omega

private theorem ordered_pair (x y a b : Int) (hx : 0 ≤ x) (hy : y ≤ 255)
    (le : x ≤ y) (sum : -128 ≤ a + b ∧ a + b ≤ 128) (single : -128 ≤ b ∧ b ≤ 127) :
    -32640 ≤ x * a + y * b ∧ x * a + y * b ≤ 32640 := by
  have l := Int.mul_le_mul_of_nonneg_left sum.1 hx
  have u := Int.mul_le_mul_of_nonneg_left sum.2 hx
  have l' := Int.mul_le_mul_of_nonneg_left single.1 (show 0 ≤ y - x by omega)
  have u' := Int.mul_le_mul_of_nonneg_left single.2 (show 0 ≤ y - x by omega)
  rw [Int.mul_add] at l u
  rw [Int.sub_mul _ _ b] at l' u'
  omega

theorem fits_iff (a b : UInt8) :
    fits a b = true ↔ ∀ x y : UInt8,
      let t := (x.toNat : Int) * decode a.toNat + (y.toNat : Int) * decode b.toNat
      (-32768 ≤ t ∧ t ≤ 32767) := by
  rw [fits, decide_eq_true_eq]
  constructor
  · intro sum x y
    have := x.toNat_lt
    have := y.toNat_lt
    by_cases le : x.toNat ≤ y.toNat
    · have h := ordered_pair x.toNat y.toNat _ _ (by omega) (by omega) (by omega) sum (bound b)
      dsimp only
      omega
    · have h := ordered_pair y.toNat x.toNat (decode b.toNat) (decode a.toNat)
        (by omega) (by omega) (by omega) (by omega) (bound a)
      dsimp only
      omega
  · intro never
    have := never 255 255
    change -32768 ≤ 255 * decode a.toNat + 255 * decode b.toNat ∧
      255 * decode a.toNat + 255 * decode b.toNat ≤ 32767 at this
    omega

def pairSafe {h n : Nat} (b : Field (2*h) n 1) : Bool :=
  (List.finRange h).all fun pair =>
    (List.finRange n).all fun o =>
      fits (b.byte ⟨2*pair.val, by omega⟩ o 0) (b.byte ⟨2*pair.val+1, by omega⟩ o 0)

theorem pairSafe_spec {h n : Nat} {b : Field (2*h) n 1} (ok : pairSafe b = true)
    (pair : Fin h) (o : Fin n) (x y : UInt8) :
    let t := (x.toNat : Int) * decode (b.byte ⟨2*pair.val, by omega⟩ o 0).toNat +
      (y.toNat : Int) * decode (b.byte ⟨2*pair.val+1, by omega⟩ o 0).toNat
    (-32768 ≤ t ∧ t ≤ 32767) := by
  have row := List.all_eq_true.mp ok pair (List.mem_finRange pair)
  exact (fits_iff _ _).mp (List.all_eq_true.mp row o (List.mem_finRange o)) x y

end SafeTensors.BF16
