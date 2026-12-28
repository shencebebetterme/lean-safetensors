import SafeTensors.AWQBitChange

/-!
An arbitrary output column includes every input to the reduction. A one-bit
patch leaves the exact dot product unchanged away from the chosen column.
At that column a misplaced weight uses one activation. A misplaced zero uses
all activations in its ordered 128-input group. All unaffected terms cancel.
-/

namespace SafeTensors.AWQ.Single.Digit
variable (d : Digit)

/-- Index into the packed weight or packed zero-point array for input k. -/
def index (k : Nat) : Nat := if d.zero then k / 128 else k
def first (r : Nat) : Nat := if d.zero then 128 * r else r
def width : Nat := if d.zero then 128 else 1
def inputs (stride : Nat) : Nat := if d.zero then 256 * stride else 2 * stride

theorem index_bounds (stride k : Nat) (h : k < d.inputs stride) :
    d.index k < 2 * stride := by
  cases hz : d.zero <;>
    simp only [inputs, index, hz, ite_true, Bool.false_eq_true, ite_false] at h ⊢ <;> omega

theorem index_eq (k r : Nat) :
    d.index k = r ↔ d.first r ≤ k ∧ k < d.first r + d.width := by
  unfold index first width
  split <;> omega

/-- Filtering the full reduction axis leaves an ordered singleton or one ordered group. -/
theorem selected (stride r : Nat) (hr : r < 2 * stride) :
    (List.range (d.inputs stride)).filter (fun k => decide (d.index k = r)) =
      List.range' (d.first r) d.width := by
  let start := d.first r
  let stop := start + d.width
  let length := d.inputs stride
  let p := fun k => decide (d.index k = r)
  have h : stop ≤ length := by
    unfold stop start length first width inputs
    split <;> omega
  have splitRange : List.range length =
      List.range' 0 start ++ List.range' start d.width ++ List.range' stop (length - stop) := by
    have join (a b : Nat) : List.range' 0 a ++ List.range' a b = List.range' 0 (a + b) := by
      simpa only [Nat.one_mul, Nat.zero_add] using
        (List.range'_append (s := 0) (step := 1) (m := a) (n := b))
    rw [join, show start + d.width = stop from rfl, join, Nat.add_sub_of_le h, List.range_eq_range']
  have left : (List.range' 0 start).filter p = [] := by
    rw [List.filter_eq_nil_iff]
    intro k mem
    obtain ⟨i,hi,rfl⟩ := List.mem_range'.mp mem
    simp only [p, decide_eq_true_eq, index_eq, Nat.one_mul, Nat.zero_add]
    unfold start at hi
    omega
  have mid : (List.range' start d.width).filter p = List.range' start d.width := by
    rw [List.filter_eq_self]
    intro k mem
    obtain ⟨i,hi,rfl⟩ := List.mem_range'.mp mem
    simp only [p, decide_eq_true_eq, index_eq, Nat.one_mul, start]
    omega
  have right : (List.range' stop (length - stop)).filter p = [] := by
    rw [List.filter_eq_nil_iff]
    intro k mem
    obtain ⟨i,_,rfl⟩ := List.mem_range'.mp mem
    simp only [p, decide_eq_true_eq, index_eq, Nat.one_mul, stop, start]
    omega
  change (List.range length).filter p = _
  rw [splitRange, List.filter_append, List.filter_append, left, mid, right,
      List.nil_append, List.append_nil]

/-- The full exact dot product for column j. The other digit (zero or weight)
and every group scale may be arbitrary functions of their input index. -/
def dot (buf : Nat → UInt8) (stride j : Nat) (x : Nat → Int)
    (other : Nat → U4) (scales : Nat → Int) (rows : List Nat) : Int :=
  (rows.map fun k => x k * coefficient d.zero buf stride j k (other k) (scales (k / 128))).sum

theorem dot_delta (ok : d.check = true) (buf : Nat → UInt8) (stride c r : Nat)
    (hr : r < 2 * stride) (atByte : buf (c * stride + r / 2) = d.before)
    (side : d.upperSlot = decide (r % 2 = 1)) (j : Nat) (x : Nat → Int)
    (other : Nat → U4) (scales : Nat → Int)
    (scale : j = c → scales (if d.zero then r else r / 128) = d.scale.scaleUnits)
    (rows : List Nat) (bound : ∀ k ∈ rows, k < d.inputs stride) :
    d.dot (patch buf (c * stride + r / 2) d.after) stride j x other scales rows -
      d.dot buf stride j x other scales rows =
      if j = c then d.adjustment ((rows.filter fun k => decide (d.index k = r)).map x) else 0 := by
  induction rows with
  | nil => simp [dot, adjustment]
  | cons k ks ih =>
    have bound_k := d.index_bounds stride k (bound k (by simp))
    specialize ih (fun i h => bound i (List.mem_cons_of_mem _ h))
    have altered := d.locality ok buf stride c r hr atByte side j (d.index k) bound_k
    rw [dot, dot, List.map_cons, List.map_cons, List.sum_cons, List.sum_cons]
    unfold dot at ih
    by_cases hit : j = c ∧ d.index k = r
    · obtain ⟨rfl,hk⟩ := hit
      have sg : scales (k / 128) = d.scale.scaleUnits := by
        have group : (if d.zero then r else r / 128) = k / 128 := by
          rw [← hk]
          unfold index
          split <;> rfl
        rw [← group]
        exact scale rfl
      have head :
          coefficient d.zero (patch buf (j * stride + r / 2) d.after) stride j k (other k)
                (scales (k / 128)) -
            coefficient d.zero buf stride j k (other k) (scales (k / 128)) =
              d.change * d.scale.scaleUnits := by
        have prev : flat buf stride j (d.index k) = d.read d.before := by
          simp [flat, hk, atByte, read, side]
        have next : flat (patch buf (j * stride + r / 2) d.after) stride j (d.index k) =
            d.read d.after := by
          simp [flat, hk, read, side, patch]
        unfold coefficient
        unfold index at prev next
        rw [prev, next, sg, ←Int.sub_mul]
        apply congrArg (· * (d.scale.scaleUnits : Int))
        simp [change, code]
        split <;> omega
      have term := congrArg (x k * ·) head
      rw [Int.mul_sub, ←Int.mul_assoc] at term
      simp only [ite_true, adjustment, List.filter_cons, hk, decide_true, List.map_cons,
                 List.sum_cons, Int.add_mul] at ih ⊢
      omega
    · have eq := Classical.byContradiction fun h => hit (altered.mp h)
      unfold index at eq
      simp only [coefficient, eq]
      unfold coefficient at ih
      by_cases col : j = c
      · have skip : d.index k ≠ r := fun h => hit ⟨col, h⟩
        simp only [col, ite_true, List.filter_cons, skip, decide_false, Bool.false_eq_true, ite_false] at ih ⊢
        omega
      · simp only [ite_eq_right col] at ih ⊢
        omega

/-- The full exact difference for every column and arbitrary input activations.
The selected scale is the only numeric hypothesis needed for the affected column. -/
theorem full_delta (ok : d.check = true) (buf : Nat → UInt8) (stride c r : Nat)
    (hr : r < 2 * stride) (atByte : buf (c * stride + r / 2) = d.before)
    (side : d.upperSlot = decide (r % 2 = 1)) (j : Nat) (x : Nat → Int)
    (other : Nat → U4) (scales : Nat → Int)
    (scale : j = c → scales (if d.zero then r else r / 128) = d.scale.scaleUnits) :
    d.dot (patch buf (c * stride + r / 2) d.after) stride j x other scales (List.range (d.inputs stride)) -
      d.dot buf stride j x other scales (List.range (d.inputs stride)) =
      if j = c then d.adjustment ((List.range' (d.first r) d.width).map x) else 0 := by
  rw [dot_delta d ok buf stride c r hr atByte side j x other scales scale _
        (fun _ h => List.mem_range.mp h), selected d stride r hr]

end SafeTensors.AWQ.Single.Digit

namespace SafeTensors.AWQ.Single.Readout
variable (r : Readout)

/-- With the observed readout factors fixed, every admitted hidden value
still ranks the alternative above the original candidate. -/
theorem stable_order (p : Probe)
    (room : 1000 * (r.margin false * 2^149 + p.predicted * r.focus.slope) +
      2^298 * (r.focus.slope.natAbs : Int) < 0)
    (candidate : Nat) (near : p.close r.focus.hidden candidate = true) :
    ((({r with replacement := candidate} : Readout).data true).map Feature.lhs).sum <
      ((({r with replacement := candidate} : Readout).data true).map Feature.rhs).sum := by
  let alt := {r with replacement := candidate}
  have comparison := alt.margin_bound p near
  change 1000 * (alt.margin false * 2^149 + p.predicted * alt.focus.slope) +
      2^298 * (alt.focus.slope.natAbs : Int) < 0 at room
  rw [Int.sub_mul] at comparison
  have neg : alt.margin true < 0 := by omega
  rw [difference] at neg
  change ((alt.data true).map Feature.lhs).sum < ((alt.data true).map Feature.rhs).sum
  omega

end SafeTensors.AWQ.Single.Readout
