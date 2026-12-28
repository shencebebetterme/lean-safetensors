import SafeTensors.Index

/-!
Compact witnesses for replaying a decoded shard inventory in the kernel.
A physical scan suffices for layout. For names, check strict lexical order
once and a permutation of runs between manifest and physical order.
No sorting function needs to be evaluated by the kernel.
-/

namespace SafeTensors.Certificate

/-- Even when no ordering is assumed, a successful cursor scan forces it. -/
theorem ordered {a b : Nat} {xs : List Tensor} (h : scan a b xs = none) :
    (∀ t ∈ xs, a ≤ t.lo) ∧ xs.Pairwise (fun t u => before t u = true) := by
  induction xs generalizing a with
  | nil => simp
  | cons t xs ih =>
    obtain ⟨rfl, ex, tail⟩ := (scan_cons ..).mp h
    obtain ⟨lower, pairs⟩ := ih tail
    refine ⟨List.forall_mem_cons.mpr ⟨Nat.le_refl _, ?_⟩, List.pairwise_cons.mpr ⟨?_, pairs⟩⟩
    · exact fun s hs => Nat.le_trans ex.ordered (lower s hs)
    · intro s hs
      have start := lower s hs
      have finish := (((scan_iff _ _ _ pairs).mp tail).sized s hs).ordered
      have bounds := ex.ordered
      simp only [before, decide_eq_true_eq]
      omega

theorem validate_of_scan {n : Nat} {xs : List Tensor} (h : scan 0 n xs = none) :
    validate xs n = none :=
  (validate_iff ..).mpr ((scan_iff _ _ _ (ordered h).2).mp h)

/-- Use literal character lists so reduction does not repeatedly decode UTF-8. -/
def increasing : List (List Char) → Bool
  | a :: b :: xs => decide (a < b) && increasing (b :: xs)
  | _ => true

theorem increasing_spec {xs : List (List Char)} (h : increasing xs = true) :
    xs.Pairwise (· < ·) := by
  induction xs with
  | nil => exact .nil
  | cons a xs ih =>
    cases xs with
    | nil => simp
    | cons b ys =>
      rw [increasing, Bool.and_eq_true, decide_eq_true_eq] at h
      have tail := ih h.2
      refine List.pairwise_cons.mpr ⟨?_, tail⟩
      intro c hc
      rcases List.mem_cons.mp hc with rfl | mem
      · exact h.1
      · exact List.lt_trans h.1 ((List.pairwise_cons.mp tail).1 c mem)

/-- The permutation preserves every pair and multiplicity. Comparing only
adjacent names suffices to exclude duplicates on both sides. -/
theorem validateIndex (index : Shards.Manifest) (shards : List Shards.Shard)
    (block : Nat → List Shards.Binding) (byName byFile : List Nat) (names : List (List Char))
    (order : byName.Perm byFile)
    (declared : index.weights = (byName.map block).flatten)
    (observed : Shards.contents shards = (byFile.map block).flatten)
    (named : index.weights.map Prod.fst = names.map String.ofList)
    (sorted : increasing names = true)
    (nonempty : index.weights ≠ [])
    (size : index.totalSize = none ∨ index.totalSize = some (Shards.dataBytes shards)) :
    Shards.validateIndex index shards = none := by
  have aligned : index.weights.Perm (Shards.contents shards) := by
    rw [declared, observed]
    exact (order.map block).flatten
  have unique : (index.weights.map Prod.fst).Nodup := by
    rw [named, List.nodup_iff_pairwise_ne, List.pairwise_map]
    exact (increasing_spec sorted).imp (fun hab eq => Std.ne_of_lt hab (String.ofList_inj.mp eq))
  apply (Shards.validateIndex_iff ..).mpr
  refine ⟨⟨nonempty, unique, (aligned.map Prod.fst).nodup_iff.mp unique,
    fun _ _ => aligned.mem_iff⟩, ?_⟩
  rcases size with absent | total
  · simp [absent]
  · simp [total]

end SafeTensors.Certificate
