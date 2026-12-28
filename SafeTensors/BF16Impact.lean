import SafeTensors.BF16Order

/-!
One rounded weight changes a whole output column. One changed
activation changes an entire output row. These are exact integer
identities for the respective matrix calls, independent of the
nonlinear operators between them.
-/

namespace SafeTensors.BF16

def dot {k : Nat} (x w : Fin k → Int) (z : Int) :=
  ((List.finRange k).map fun i => (x i - z) * w i).sum

private theorem focus {k : Nat} (f g : Fin k → Int) (i : Fin k)
    (same : ∀ j, j ≠ i → f j = g j) :
    ((List.finRange k).map f).sum - ((List.finRange k).map g).sum = f i - g i := by
  have perm := List.perm_cons_erase (List.mem_finRange i)
  have rest : ((List.finRange k).erase i).map f = ((List.finRange k).erase i).map g :=
    List.map_congr_left fun j mem => same j (by
      intro eq
      subst j
      exact (List.nodup_finRange k).not_mem_erase mem)
  rw [Order.same_sum (perm.map f), Order.same_sum (perm.map g),
    List.map_cons, List.map_cons, rest, List.sum_cons, List.sum_cons]
  omega

theorem change_weight {k : Nat} (x w w' : Fin k → Int) (z : Int) (i : Fin k)
    (same : ∀ j, j ≠ i → w' j = w j) :
    dot x w' z - dot x w z = (x i - z) * (w' i - w i) := by
  rw [dot, dot, focus _ _ i (fun j h => by rw [same j h]), Int.mul_sub]

theorem change_activation {k : Nat} (x x' w : Fin k → Int) (z : Int) (i : Fin k)
    (same : ∀ j, j ≠ i → x' j = x j) :
    dot x' w z - dot x w z = (x' i - x i) * w i := by
  rw [dot, dot, focus _ _ i (fun j h => by rw [same j h]), ← Int.sub_mul]
  congr 1
  omega

namespace Train

/-- A finite counterexample from Qwen2.5-0.5B-Instruct, layer 0 up_proj.
File and graph offsets denote the recorded release and the specific repair. -/
def p : Params := ⟨.i8, 0x3e8f, 0x3b102041, 0⟩
def w : Nat := 0xbe0f

theorem rounding :
    p.Scale ∧ p.Correct w ∧ p.halfCase w ∧ p.quotient w = 0x427dffff ∧
    grid32 (p.quotient w + 1) * 2 = 127 * unit ∧
    p.byte w = 0xc1 ∧ p.idealByte w = 0xc0 ∧
    decode (p.byte w) = -63 ∧ decode (p.idealByte w) = -64 ∧
    p.byte w ^^^ p.idealByte w = 1 := by
  refine ⟨p.scale_spec (by decide +kernel),
    p.correct w (by decide +kernel) (by decide +kernel), ?_⟩
  decide +kernel

theorem positions :
    32288 + 289703680 + 2 * (4679 * 896 + 485) = (298121706 : Nat) ∧
    160208989 + 485 * 4864 + 4679 = (162572708 : Nat) ∧
    160235514 + 517 * 4864 + 4679 = (162754881 : Nat) := by
  decide +kernel

/-- Any passing recovered matrix with these source and scale bits
contains the recorded byte at the moved coordinate. -/
theorem repaired (r : Repair 4864 896) (packed : r.check = true)
    (valid : r.base.result.valid = true) (params : r.base.params = p)
    (source : r.base.word 4679 485 = w) (index : r.order.raw 517 = 485) :
    (r.packed.byte 517 4679 0).toNat = 0xc1 := by
  obtain ⟨placed,_,byte⟩ := r.origin packed valid 517 4679
  have row : r.order.index 517 = 485 := Fin.ext (placed.symm.trans index)
  rw [← byte, row, source, params]
  decide +kernel

theorem up_delta (x base alternate : Fin 896 → Int)
    (atByte : base 485 = decode (p.byte w))
    (change : alternate 485 = decode (p.idealByte w))
    (same : ∀ j, j ≠ 485 → alternate j = base j) :
    dot x alternate 154 - dot x base 154 = 154 - x 485 := by
  rw [change_weight _ _ _ _ 485 same, atByte, change,
    show decode (p.byte w) = -63 by decide +kernel,
    show decode (p.idealByte w) = -64 by decide +kernel]
  omega

theorem down_delta (x alternate col : Fin 4864 → Int) (z : Int)
    (old : x 4679 = 110) (new : alternate 4679 = 109)
    (same : ∀ j, j ≠ 4679 → alternate j = x j) :
    dot alternate col z - dot x col z = -col 4679 := by
  rw [change_activation _ _ _ _ 4679 same, old, new]
  omega

end Train
end SafeTensors.BF16
