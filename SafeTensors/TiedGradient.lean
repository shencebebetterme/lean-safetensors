import SafeTensors.TiedStep

/-!
A gradient check independent of optimizer behavior. Perturb a leaf in the
linear loss before writing to storage. Two occurrences of one Parameter
move together. Distinct leaves have independent cotangents even if their
eventual optimizer writes overlap.
-/
namespace SafeTensors.Ties

def Named.select (w : Named) (head : Bool) := if head then w.2 else w.1

def Plan.perturb (p : Plan) (w : Named) (head : Bool) (i : Nat) (delta : Int) : Named :=
  (if p.tied || !head then w.1.modify i (· + delta) else w.1,
   if p.tied || head then w.2.modify i (· + delta) else w.2)

/-- The coefficient is allowed to be absent. Missing coordinates contribute
zero, as in the optimizer semantics. -/
theorem dot_change (c w : Memory) (i : Nat) (valid : i < w.length) (d : Int) :
    (List.zipWith (· * ·) c (w.modify i (· + d))).sum =
    (List.zipWith (· * ·) c w).sum + c[i]?.getD 0 * d := by
  induction w generalizing i c with
  | nil => simp at valid
  | cons v vs ih =>
    cases c with
    | nil => simp
    | cons x xs =>
      cases i with
      | zero =>
        simp only [List.modify_zero_cons, List.zipWith, List.sum_cons, List.getElem?_cons_zero,
          Option.getD_some, Int.mul_add]
        omega
      | succ j =>
        simp only [List.modify_succ_cons, List.zipWith, List.sum_cons, List.getElem?_cons_succ]
        rw [ih xs j (by simpa using valid), Int.add_assoc]

theorem map_scale (xs : Memory) (i : Nat) :
    (xs.map (· * 2^149))[i]?.getD 0 = xs[i]?.getD 0 * 2^149 := by
  rw [List.getElem?_map]
  cases xs[i]? <;> simp

/-- Exact finite difference of the linear probe for every single-leaf
perturbation. The integer scale converts the unit coefficient to F32 units. -/
theorem Probe.difference (b : Probe) (rows cols : Nat) (p : Plan) (w : Named)
    (valid : p.Valid w.1.length) (len : w.2.length = p.count)
    (head : Bool) (i : Nat) (hi : i < (w.select head).length) (d : Int) :
    (b.loss rows cols (p.perturb w head i d) - b.loss rows cols w) * 2^149 =
      ((p.accumulate (b.gradients rows cols)).select head)[i]?.getD 0 * d := by
  have swap (x : Int) : x * d * 2^149 = x * 2^149 * d := Int.mul_right_comm ..
  cases tied : p.tied with
  | false =>
    cases head <;>
      simp only [Named.select, Bool.false_eq_true, ite_false, ite_true] at hi <;>
      simp only [Plan.perturb, Plan.accumulate, tied, Bool.false_or, Bool.not_true,
        Bool.not_false, Bool.false_eq_true, ite_true, ite_false, loss, gradients,
        Named.select, dot_change _ _ i hi, map_scale, ← swap] <;> omega
  | true =>
    have same := (valid.2.2 tied).2
    have small : i < p.count := by
      cases head <;> simp [Named.select] at hi <;> omega
    have lo : i < w.1.length := by omega
    have hi' : i < w.2.length := by omega
    simp only [Plan.perturb, Plan.accumulate, tied, Bool.true_or, ite_true, Named.select,
      ite_self, loss, gradients, dot_change _ _ i lo, dot_change _ _ i hi',
      List.getElem?_map, List.getElem?_range small, Option.map_some, Option.getD_some]
    simp only [← List.getElem?_map, map_scale, Int.add_mul, ← swap]
    omega

end SafeTensors.Ties
