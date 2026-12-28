import SafeTensors.Check

/-!
An in-memory reference codec for payloads and their descriptors.
The CLI deliberately does not materialize these payloads.
-/

namespace SafeTensors

structure Chunk where
  name : String
  dtype : DType
  shape : List Nat
  bytes : List UInt8
  deriving Repr, DecidableEq

def Chunk.descriptor (c : Chunk) (base : Nat) : Tensor :=
  ⟨c.name, c.dtype, c.shape, base, base + c.bytes.length⟩

def descriptors (base : Nat) : List Chunk → List Tensor
  | [] => []
  | c :: cs => c.descriptor base :: descriptors (base + c.bytes.length) cs

def payload (cs : List Chunk) : List UInt8 := cs.flatMap Chunk.bytes

/-- Use validated descriptors in physical order. -/
def unpack : List Tensor → List UInt8 → List Chunk
  | [], _ => []
  | t :: ts, bs => ⟨t.name, t.dtype, t.shape, bs.take t.byteCount⟩ ::
      unpack ts (bs.drop t.byteCount)

theorem unpack_pack (cs : List Chunk) (base : Nat) :
    unpack (descriptors base cs) (payload cs) = cs := by
  induction cs generalizing base with
  | nil => rfl
  | cons c cs ih =>
    have width : (c.descriptor base).byteCount = c.bytes.length := by
      simp [Chunk.descriptor, Tensor.byteCount]
    rw [descriptors, unpack, width, show payload (c :: cs) =
      c.bytes ++ payload cs from rfl, List.take_left, List.drop_left, ih]
    rfl

private theorem descriptors_after (base : Nat) (cs : List Chunk) :
    ∀ t ∈ descriptors base cs, base ≤ t.lo ∧ t.lo ≤ t.hi := by
  induction cs generalizing base with
  | nil => simp [descriptors]
  | cons c cs ih =>
    intro t ht
    rw [descriptors] at ht
    rcases List.mem_cons.mp ht with rfl | ht
    · simp [Chunk.descriptor]
    · have := ih _ t ht
      omega

theorem descriptors_sorted (base : Nat) (cs : List Chunk) :
    (descriptors base cs).Pairwise (fun x y => before x y = true) := by
  induction cs generalizing base with
  | nil => exact .nil
  | cons c cs ih =>
    rw [descriptors, List.pairwise_cons]
    refine ⟨?_, ih _⟩
    intro t ht
    have := descriptors_after _ _ t ht
    apply decide_eq_true
    simp only [Chunk.descriptor]
    omega

def Chunk.WellSized (c : Chunk) : Prop :=
  PrefixesFit 1 c.shape ∧ c.shape.prod * c.dtype.bits < u64Limit ∧
  c.bytes.length * 8 = c.shape.prod * c.dtype.bits

private theorem scan_descriptors (base : Nat) (cs : List Chunk)
    (ok : ∀ c ∈ cs, c.WellSized) :
    scan base (base + (payload cs).length) (descriptors base cs) = none := by
  induction cs generalizing base with
  | nil => simp [payload, descriptors, scan]
  | cons c cs ih =>
    obtain ⟨checked, fits, exactSize⟩ := ok c (by simp)
    rw [descriptors, scan_cons]
    refine ⟨rfl, ⟨Nat.le_add_right _ _, checked, fits, ?_⟩, ?_⟩
    · simpa [Chunk.descriptor, Tensor.byteCount, Tensor.bitCount] using exactSize
    · rw [show payload (c :: cs) = c.bytes ++ payload cs from rfl, List.length_append,
        ← Nat.add_assoc]
      exact ih _ (fun x hx => ok x (by simp [hx]))

/-- A packer can compute all offsets by cumulative byte lengths. -/
theorem validate_pack (cs : List Chunk) (ok : ∀ c ∈ cs, c.WellSized) :
    validate (descriptors 0 cs) (payload cs).length = none := by
  unfold validate byOffset
  rw [List.mergeSort_of_pairwise (descriptors_sorted ..)]
  simpa using scan_descriptors 0 cs ok

private theorem scan_le {cursor limit : Nat} {xs : List Tensor}
    (h : scan cursor limit xs = none) : cursor ≤ limit := by
  induction xs generalizing cursor with
  | nil =>
    rw [scan] at h
    split at h
    · contradiction
    · omega
  | cons t ts ih =>
    obtain ⟨eq, ex, rest⟩ := (scan_cons ..).mp h
    have := ih rest
    have := ex.ordered
    omega

private theorem pack_unpack_scan (base : Nat) (xs : List Tensor) (bs : List UInt8)
    (ok : scan base (base + bs.length) xs = none) :
    descriptors base (unpack xs bs) = xs ∧ payload (unpack xs bs) = bs := by
  induction xs generalizing base bs with
  | nil =>
    have len : bs.length = 0 := by
      rw [scan] at ok
      split at ok
      · contradiction
      · split at ok
        · contradiction
        · omega
    simp [unpack, descriptors, payload, List.eq_nil_of_length_eq_zero len]
  | cons t ts ih =>
    obtain ⟨lo, ex, tail⟩ := (scan_cons ..).mp ok
    have bound := scan_le tail
    have ord := ex.ordered
    have enough : t.byteCount ≤ bs.length := by unfold Tensor.byteCount; omega
    have pos : base + t.byteCount = t.hi := by unfold Tensor.byteCount; omega
    have tailEq : t.hi + (bs.drop t.byteCount).length = base + bs.length := by
      rw [List.length_drop]
      omega
    obtain ⟨sameTs, sameBs⟩ := ih t.hi (bs.drop t.byteCount) (by rw [tailEq]; exact tail)
    rw [unpack, descriptors]
    constructor
    · simp only [Chunk.descriptor, List.length_take_of_le enough, pos, sameTs]
      rw [← lo]
    · change bs.take t.byteCount ++ payload (unpack ts (bs.drop t.byteCount)) = bs
      rw [sameBs, List.take_append_drop]

/-- The reverse round trip preserves payload bytes and returns the physical
order of descriptors, including shared boundaries of empty tensors. -/
theorem pack_unpack (xs : List Tensor) (bs : List UInt8)
    (h : validate xs bs.length = none) :
    let cs := unpack (byOffset xs) bs
    descriptors 0 cs = byOffset xs ∧ payload cs = bs := by
  apply pack_unpack_scan
  simpa [validate] using h

end SafeTensors
