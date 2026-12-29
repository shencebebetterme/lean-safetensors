import SafeTensors.BF16Evidence
import SafeTensors.BF16Policies
import SafeTensors.BF16Block
import SafeTensors.BF16Compiler

open SafeTensors SafeTensors.BF16

-- Exact binary32 midpoints. The even choice can be below or above.
example :
    valid32 1 2 0 = true ∧ valid32 1 2 1 = false ∧
    valid32 3 2 1 = false ∧ valid32 3 2 2 = true ∧
    valid32 16777215 2 8388608 = true ∧ valid32 16777215 2 8388607 = false ∧
    valid32 16777217 1 16777216 = true ∧ valid32 16777217 1 16777217 = false ∧
    valid32 0 0 0 = false ∧ valid32 0 1 0x7f800000 = false := by decide +kernel

example : finite 0x8000 = true ∧ finite 0x7f7f = true ∧ finite 0xff80 = false ∧
    finite 0x7fc0 = false ∧ finite 0x10000 = false ∧ magnitude 1 = 65536 ∧
    magnitude 0x0080 = 8388608 ∧ magnitude 0x8001 = 65536 := by decide +kernel

example : (Params.mk .i8 0 0 0).valid = false ∧
    (Params.mk .i8 0x3e8f 0x3b102040 0).valid = false ∧
    (Params.mk .i8 0x3e8f 0x3b102042 0).valid = false ∧
    (Params.mk .i8 0x3e8f 0x3b102041 1).valid = false ∧
    Train.p.accepts 0xbe90 = false ∧ Train.p.accepts 0x7f80 = false := by decide +kernel

example : Kind.u8.encode 0x3f80 128 = 255 ∧ Kind.u8.encode 0xbf80 128 = 0 ∧
    Kind.u8.encode 0x8000 0 = 128 ∧ Kind.i8.encode 0x8000 0 = 0 := by decide +kernel

example : fits 127 1 = true ∧ fits 127 2 = false ∧
    fits 128 0 = true ∧ fits 128 255 = false ∧ fits 127 128 = true := by decide +kernel

-- Evaluate the same concrete matrix semantics as the native cached scan.
private def matrix : Matrix 2 2 where
  source := ⟨⟨#[143,62,15,190,143,190,0,0]⟩, rfl⟩
  observed o i := if i.val = 0 then (if o.val = 0 then 127 else 129)
                  else if o.val = 0 then 193 else 0
  peakOut := 0
  peakIn := 0
  params := Train.p
  lookup := Train.p.slot
  exact := rfl

private def moved : Repair 2 2 where
  base := matrix
  order := ⟨⟨⟨#[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]⟩, rfl⟩⟩
  packed := ⟨⟨#[193,0,127,129]⟩, rfl⟩

example : matrix.result.valid = true ∧ matrix.result.differences = 1 ∧ matrix.result.halves = 1 ∧
    pairSafe (h := 1) moved.packed = true := by
  decide +kernel

example : moved.order.raw 0 = 1 ∧ moved.order.raw 1 = 0 := by
  decide +kernel

private def firstUp : Summary :=
  ⟨0x3e8f, 0x3b102041, 2, 0, 2, 0, 0⟩

example : firstUp.check = true ∧ { firstUp with ideal := 1 }.check = false ∧
    { firstUp with scale := 0x3b102040 }.check = false := by decide +kernel

-- The coprimality hypothesis matters. At peak = 254 and weight = 1,
-- two close approximations disagree at 0.5, far from half the peak.
example : let v := magnitude 0x3f80
          let p := magnitude 0x437e
          ¬ Nat.Coprime 127 p ∧ 2 * v ≠ p ∧
          Boundary.Close v p 1 2 ∧ Boundary.Close v p 65537 131072 ∧
          inside id 1 2 0 = true ∧ inside id 65537 131072 1 = true := by
  decide +kernel

-- The precision conditions hold for concrete words of both signs. The
-- change counts are conclusions of the list theorem, never premises.
private def casesUp : List Nat := [0, 0x8000, 0x3e8f, 0xbe8f, 0x3e0f, 0xbe0f, 0x3e0e]

example :
    firstUp.division32.differences firstUp.direct casesUp = 2 ∧
    firstUp.division32.differences firstUp.wide casesUp = 0 ∧
    firstUp.division32.differences firstUp.reciprocal32 casesUp = 0 := by
  have valid : casesUp.all (fun w => decide (firstUp.Accurate w)) = true := by decide +kernel
  exact firstUp.changes (by decide +kernel) (by decide +kernel) casesUp (by decide +kernel)
    (fun w hw => of_decide_eq_true (List.all_eq_true.mp valid w hw))


example : firstUp.denominator64 0 = 2^1074 ∧
    firstUp.denominator64 (magnitude 0x3e8f) = 2^46 ∧
    firstUp.denominator64 (magnitude 0x3e0f) = 2^47 ∧
    firstUp.denominator64 (magnitude 0x3d8f) = 2^48 ∧
    firstUp.Accurate 0x0001 := by decide +kernel

-- No summary counts enter this byte-level check. The row must include
-- its own peak, and every exported byte is recomputed from both octets.
private def block : Block :=
  ⟨0x3e8f, ⟨0x41,0x20,0x10,0x3b⟩, 0,
    [⟨143,62,127⟩, ⟨15,190,193⟩, ⟨15,62,63⟩, ⟨0,128,0⟩]⟩

example : block.frequency = 2 ∧ block.changes block.model.direct = 2 ∧
    block.changes block.model.wide = 0 ∧ block.changes block.model.reciprocal32 = 0 := by
  obtain ⟨d,w,r⟩ := block.count (block.valid (by decide +kernel))
  rw [d,w,r]
  decide +kernel

example :
    { block with zero := 1 }.check = false ∧
    { block with scale := ⟨0x42,0x20,0x10,0x3b⟩ }.check = false ∧
    { block with cells := block.cells.tail }.check = false ∧
    { block with cells := ⟨15,190,192⟩ :: block.cells }.check = false ∧
    { block with cells := ⟨15,62,193⟩ :: block.cells }.check = false ∧
    { block with cells := ⟨271,189,193⟩ :: block.cells }.check = false ∧
    { block with cells := ⟨144,62,127⟩ :: block.cells }.check = false ∧
    { block with cells := [] }.check = false := by decide +kernel
