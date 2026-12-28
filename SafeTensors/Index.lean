import SafeTensors.File

/-!
A certificate for sharded checkpoints. The index and the collection of
actual shard headers are independent inputs. Both must be functions of
the tensor name, with exactly the same graph. Empty manifests fail this
operational profile because they name no shards to inspect.
-/

namespace SafeTensors.Shards

abbrev Binding := String × String

/-- A manifest and the contents of all referenced files agree on *every*
name and shard, with no repeated tensor names on either side. -/
structure Exact (declared observed : List Binding) : Prop where
  nonempty : declared ≠ []
  uniqueIndex : (declared.map Prod.fst).Nodup
  uniqueFiles : (observed.map Prod.fst).Nodup
  graph : ∀ name file, (name, file) ∈ declared ↔ (name, file) ∈ observed

inductive Issue where
  | empty
  | duplicateKey (name : String)
  | duplicateTensor (name first second : String)
  | missing (name file : String)
  | unexpected (name file : String)
  | misplaced (name expected actual : String)
  | total (expected actual : Nat)
  deriving Repr, DecidableEq

private def leName (a b : Binding) : Bool := decide (a.1 ≤ b.1)

private def sorted (xs : List Binding) := xs.mergeSort leName

private theorem sorted_perm (xs : List Binding) : (sorted xs).Perm xs :=
  List.mergeSort_perm ..

private theorem sorted_pairs (xs : List Binding) :
    (sorted xs).Pairwise (fun a b => a.1 ≤ b.1) := by
  have h := List.pairwise_mergeSort (le := leName)
    (fun a b c => by simpa [leName] using @String.le_trans a.1 b.1 c.1)
    (fun a b => by simpa [leName] using String.le_total a.1 b.1) xs
  simpa [leName, sorted] using h

private def duplicate : List Binding → Option (Binding × Binding)
  | a :: b :: xs => if a.1 = b.1 then some (a, b) else duplicate (b :: xs)
  | _ => none

private theorem duplicate_iff (xs : List Binding)
    (h : xs.Pairwise (fun a b => a.1 ≤ b.1)) :
    duplicate xs = none ↔ (xs.map Prod.fst).Nodup := by
  induction xs with
  | nil => simp [duplicate]
  | cons a xs ih =>
    cases xs with
    | nil => simp [duplicate]
    | cons b ys =>
      obtain ⟨ha, hb⟩ := List.pairwise_cons.mp h
      have hab := ha b (by simp)
      have adj : a.1 ∈ (b :: ys).map Prod.fst ↔ a.1 = b.1 := by
        constructor
        · intro hmem
          obtain ⟨c, hc, eq⟩ := List.mem_map.mp hmem
          rcases List.mem_cons.mp hc with rfl | hc
          · exact eq.symm
          · exact String.le_antisymm hab (eq ▸ (List.pairwise_cons.mp hb).1 c hc)
        · intro eq
          exact List.mem_map.mpr ⟨b, by simp, eq.symm⟩
      rw [duplicate, List.map_cons, List.nodup_cons, adj]
      split <;> simp_all only [not_true_eq_false, false_and, not_false_eq_true, true_and,
        Option.some_ne_none, iff_self, ih hb]

private theorem duplicate_sorted (xs : List Binding) :
    duplicate (sorted xs) = none ↔ (xs.map Prod.fst).Nodup :=
  (duplicate_iff _ (sorted_pairs xs)).trans ((sorted_perm xs).map Prod.fst).nodup_iff

private def compareRows : List Binding → List Binding → Option Issue
  | [], [] => none
  | [], b :: _ => some (.unexpected b.1 b.2)
  | a :: _, [] => some (.missing a.1 a.2)
  | a :: xs, b :: ys =>
    if a.1 = b.1 then
      if a.2 = b.2 then compareRows xs ys else some (.misplaced a.1 a.2 b.2)
    else if a.1 < b.1 then some (.missing a.1 a.2)
    else some (.unexpected b.1 b.2)

private theorem compareRows_iff (xs ys : List Binding) :
    compareRows xs ys = none ↔ xs = ys := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [compareRows]
  | cons a xs ih =>
    cases ys with
    | nil => simp [compareRows]
    | cons b ys =>
      rw [compareRows, List.cons.injEq, Prod.ext_iff]
      (repeat' split) <;> simp_all

private theorem pair_nodup {xs : List Binding} (h : (xs.map Prod.fst).Nodup) :
    xs.Nodup := by
  unfold List.Nodup at *
  exact (List.pairwise_map.mp h).imp (fun hne eq => hne (congrArg Prod.fst eq))

private theorem strict_sorted {xs : List Binding} (h : (xs.map Prod.fst).Nodup) :
    (sorted xs).Pairwise (fun a b => a.1 ≤ b.1 ∧ a.1 ≠ b.1) := by
  have uniq := ((sorted_perm xs).map Prod.fst).nodup_iff.mpr h
  exact (sorted_pairs xs).and (List.pairwise_map.mp uniq)

private theorem sorted_eq_iff (xs ys : List Binding)
    (hx : (xs.map Prod.fst).Nodup) (hy : (ys.map Prod.fst).Nodup) :
    sorted xs = sorted ys ↔ ∀ name file, (name, file) ∈ xs ↔ (name, file) ∈ ys := by
  constructor
  · intro eq name file
    rw [← (sorted_perm xs).mem_iff, ← (sorted_perm ys).mem_iff, eq]
  · intro h
    have perm := (List.perm_ext_iff_of_nodup (pair_nodup hx) (pair_nodup hy)).mpr
      (fun a => h a.1 a.2)
    exact List.Perm.eq_of_pairwise
      (fun _ _ _ _ hab hba => (hab.2 (String.le_antisymm hab.1 hba.1)).elim)
      (strict_sorted hx) (strict_sorted hy)
      ((sorted_perm xs).trans (perm.trans (sorted_perm ys).symm))

/-- Sort and compare adjacent names. Each original order is irrelevant. -/
def checkMap (declared observed : List Binding) : Option Issue :=
  if declared.isEmpty then some .empty
  else
    let xs := sorted declared
    let ys := sorted observed
    match duplicate xs with
    | some (a, _) => some (.duplicateKey a.1)
    | none =>
      match duplicate ys with
      | some (a, b) => some (.duplicateTensor a.1 a.2 b.2)
      | none => compareRows xs ys

theorem checkMap_iff (declared observed : List Binding) :
    checkMap declared observed = none ↔ Exact declared observed := by
  have spec : Exact declared observed ↔ declared ≠ [] ∧
      (declared.map Prod.fst).Nodup ∧ (observed.map Prod.fst).Nodup ∧
      ∀ name file, (name, file) ∈ declared ↔ (name, file) ∈ observed :=
    ⟨fun h => ⟨h.nonempty, h.uniqueIndex, h.uniqueFiles, h.graph⟩,
      fun ⟨a, b, c, d⟩ => ⟨a, b, c, d⟩⟩
  rw [spec, checkMap]
  split
  · rename_i empty
    simp at empty
    simp [empty]
  · rename_i nonempty
    simp at nonempty
    dsimp only
    cases hx : duplicate (sorted declared) with
    | some _ =>
      have bad := (not_congr (duplicate_sorted declared)).mp (by simp [hx])
      simp [bad]
    | none =>
      have dx := (duplicate_sorted declared).mp hx
      cases hy : duplicate (sorted observed) with
      | some _ =>
        have bad := (not_congr (duplicate_sorted observed)).mp (by simp [hy])
        simp [bad]
      | none =>
        have dy := (duplicate_sorted observed).mp hy
        simp [nonempty, dx, dy, compareRows_iff, sorted_eq_iff _ _ dx dy]

structure Manifest where
  weights : List Binding
  totalSize : Option Nat
  deriving Repr

structure Shard where
  filename : String
  file : Inspection

def contents (shards : List Shard) : List Binding :=
  shards.flatMap fun s => s.file.tensors.map (fun t => (t.name, s.filename))

def dataBytes (shards : List Shard) : Nat :=
  (shards.map (fun s => s.file.dataBytes)).sum

def validateIndex (index : Manifest) (shards : List Shard) : Option Issue :=
  match checkMap index.weights (contents shards) with
  | some e => some e
  | none =>
    match index.totalSize with
    | none => none
    | some expected =>
      let actual := dataBytes shards
      if expected = actual then none else some (.total expected actual)

theorem validateIndex_iff (index : Manifest) (shards : List Shard) :
    validateIndex index shards = none ↔
      Exact index.weights (contents shards) ∧ ∀ n ∈ index.totalSize, n = dataBytes shards := by
  rw [validateIndex, ← checkMap_iff]
  cases checkMap index.weights (contents shards) with
  | some _ => simp
  | none =>
    cases index.totalSize with
    | none => simp
    | some n => simp

theorem declared_iff_present {index : Manifest} {shards : List Shard}
    (ok : validateIndex index shards = none) (name filename : String) :
    (name, filename) ∈ index.weights ↔
      ∃ shard ∈ shards, shard.filename = filename ∧
        ∃ t ∈ shard.file.tensors, t.name = name := by
  rw [((validateIndex_iff ..).mp ok).1.graph, contents, List.mem_flatMap]
  constructor
  · rintro ⟨s, hs, hm⟩
    obtain ⟨t, ht, eq⟩ := List.mem_map.mp hm
    exact ⟨s, hs, (Prod.mk.inj eq).2, t, ht, (Prod.mk.inj eq).1⟩
  · rintro ⟨s, hs, rfl, t, ht, rfl⟩
    exact ⟨s, hs, List.mem_map.mpr ⟨t, ht, rfl⟩⟩

private theorem aggregate_size (shards : List Shard) :
    dataBytes shards =
      ((shards.flatMap fun s => s.file.tensors).map Tensor.byteCount).sum := by
  induction shards with
  | nil => rfl
  | cons s shards ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, sum_bytes s.file.checked, ← ih]
    simp [dataBytes, Inspection.dataBytes]

/-- An asserted total reflects actual tensor extents, excluding all framing. -/
theorem total_size {index : Manifest} {shards : List Shard} {n : Nat}
    (ok : validateIndex index shards = none) (size : index.totalSize = some n) :
    n = ((shards.flatMap fun s => s.file.tensors).map Tensor.byteCount).sum := by
  rw [← aggregate_size]
  exact ((validateIndex_iff ..).mp ok).2 n size

end SafeTensors.Shards
