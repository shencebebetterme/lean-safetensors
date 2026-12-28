import SafeTensors

open SafeTensors SafeTensors.AWQ

-- Logical column j holds j. A sequential read would return 0,2,4,6,1,3,5,7.
private def ordered : Word := ⟨0x20,0x64,0x31,0x75⟩

example : (List.finRange 8).map (fun j => (ordered.read j).val) = [0,1,2,3,4,5,6,7] := by
  decide +kernel

example : (List.finRange 8).map (fun j => (ordered.nibble j).val) = [0,2,4,6,1,3,5,7] := by
  decide +kernel

example : ordered.bits = 0x75316420 ∧
    (Word.mk 0 0 0 128).signed = -2147483648 ∧
    (Word.mk 255 255 255 255).signed = -1 ∧
    (Word.mk 0 0 0 128).read 7 = 8 := by
  decide +kernel

example : (Half.mk 0 4).widen = 0x38800000 ∧
    (Half.mk 255 123).widen = 0x477fe000 ∧
    (Half.mk 0 60).widen = 0x3f800000 := by
  decide +kernel

-- The matrix checker also accepts positive subnormals. No flush-to-zero.
example : (Half.mk 1 0).scaleBits = 0x33800000 ∧
    (Half.mk 255 3).scaleBits = 0x387fc000 ∧
    (Half.mk 0 4).scaleBits = 0x38800000 ∧
    (Half.mk 255 123).scaleBits = 0x477fe000 := by
  decide +kernel

example : [(Half.mk 0 0), ⟨0,128⟩, ⟨0,124⟩, ⟨1,124⟩, ⟨1,128⟩].all
    (fun h => !h.positive) = true := by decide +kernel

-- The single-group profile continues to require positive normals.
example : [(Half.mk 0 0), ⟨255,3⟩, ⟨0,124⟩, ⟨1,124⟩, ⟨0,188⟩].all
    (fun h => !h.normal) = true := by decide +kernel

example : represents 0 0 = true ∧ represents 0x80000000 0 = false ∧
    represents 0x80000001 (-1) = true ∧
    represents 0xbf800000 (-(2^149)) = true ∧ finite32 0x7f800000 = false ∧
    finite32 0xff800000 = false ∧ finite32 0x7fc00000 = false ∧
    finite32 0x100000000 = false := by decide +kernel

private def sample : Source where
  qweight k := if k.val % 2 = 0 then ordered else ⟨255,255,255,255⟩
  qzeros := ⟨0x88,0x88,0x88,0x88⟩
  scales _ := ⟨0,60⟩

example : (repackWith slot sample).weights 5 63 = 0xf5 ∧
    (repackWith id sample).weights 5 63 = 0xf3 ∧
    sample.code 126 5 = -3 ∧ sample.code 127 5 = 7 ∧
    represents 0xc0400000 (sample.coeff 126 5) = true := by decide +kernel

example : input 27 127 = 3583 ∧ output 447 7 = 3583 ∧
    rowMajor [3583,0,63] [3584,1,64] = 229375 := by decide +kernel

-- The even word has eight distinct codes and the odd word has eight
-- equal codes. Only the latter survives omission of the permutation.
example : errors sample 0 = 6 ∧ errors sample 1 = 0 := by decide +kernel

example : channel 5 = 3 ∧ channel 3 = 6 ∧ channel 6 = 5 := by decide +kernel

-- A dense probe with a 64-pair group. Every even input is 1, every odd
-- input is 0, and omission of the lane permutation flips each even code.
private def probeRow : Activation.RowPair :=
  ⟨0x3f800000, 0, ⟨0,0,240,0⟩, ⟨0,0,0,0⟩, 0, 15⟩

private def probeBatch : Activation.Batch :=
  ⟨⟨0,0,0,15⟩, ⟨0,60⟩, 0x3f800000, 15, 0, List.replicate 64 probeRow⟩

private def demoProbe : Activation.Probe :=
  ⟨5, 0, [probeBatch], 0xc4700000, 0x44700000⟩

example : demoProbe.check = true ∧ demoProbe.source false = -960 * 2^298 ∧
    demoProbe.source true = 960 * 2^298 := by decide +kernel

example : Activation.close demoProbe.actual (demoProbe.converted false) := by
  rw [Activation.Probe.preserved (by decide +kernel)]
  decide +kernel

example : ({probeBatch with terms := List.replicate 64 {probeRow with naive := 14}}).check 0 5 =
    false := by decide +kernel

-- Both group records refer to the same zero byte. Changing the unused
-- half in just one record cannot change a dot product but invalidates
-- the physical trace, so the shared-byte check must fail.
private def pairProbe : Activation.Probe :=
  { demoProbe with batches := List.replicate 2 {probeBatch with zeros := 255} }
private def inconsistent : Activation.Probe :=
  { pairProbe with batches := [probeBatch, {probeBatch with zeros := 255}] }

example : pairProbe.check = true ∧ inconsistent.check = false ∧
    inconsistent.converted false = pairProbe.converted false := by decide +kernel

-- The bound of six differences per eight outputs is tight. This uses
-- the first coordinate of one group with eight distinct centered codes.
example : dense_errors (groups := 1) (packs := 1) (fun _ _ => sample)
    (fun _ => basis 0) (fun _ _ => 42) = 6 := by decide +kernel

private def logits : Greedy.Row 3 where
  runtime i := if i.val = 0 then 0x40000000 else if i.val = 1 then 0x3f800000 else 0xbf800000
  reference i := if i.val = 0 then 0x3ff00000 else if i.val = 1 then 0x3f800000 else 0xbf800000
  chosen := 0
  runner := 1

example : logits.result.ok = true ∧ logits.result.error = 2^146 ∧
    (logits.record logits.result.error).stable = true := by decide +kernel

example : Greedy.Winner logits.y 0 := (logits.winners (by decide +kernel)).2

example : ({logits with runner := 2}).result.ok = false ∧
    ({logits with chosen := 1, runner := 0}).result.ok = false := by decide +kernel

section PackedLogits
open Greedy.Packed

-- Low word first. Before the winner come +minSubnormal, -zero, -maxFinite.
private def packedGood : Scores :=
  ⟨[⟨3,0xff7fffff8000000000000001⟩], 0x3f800000, [⟨1,0x3f7fffff⟩]⟩

example : packedGood.check 5 3 = true ∧
    packedGood.data = [1,0x80000000,0xff7fffff,0x3f800000,0x3f7fffff] := by decide +kernel

example : packedGood.check 4 3 = false ∧ packedGood.check 5 2 = false ∧
    ({packedGood with before := [⟨3,0xff8000008000000000000001⟩]}).check 5 3 = false ∧
    ({packedGood with before := [⟨3,0xff7fffff7fc0000000000001⟩]}).check 5 3 = false ∧
    ({packedGood with before := [⟨3,0xff7fffff3f80000000000001⟩]}).check 5 3 = false ∧
    ({packedGood with after := [⟨1,0x100000000⟩]}).check 5 3 = false := by decide +kernel

end PackedLogits

-- Signed F16 readout inputs include negative zero and subnormals.
example : (Half.mk 0 128).signedBits = 0x80000000 ∧
    (Half.mk 1 128).signedBits = 0xb3800000 ∧
    (Half.mk 255 251).signedBits = 0xc77fe000 ∧
    (Half.mk 0 188).signedUnits = -16777216 ∧
    (Half.mk 1 252).finite = false := by decide +kernel

section OneDigit
open Single

-- Logical lane 2 reads slot 1, where the code is 14. Sequential order reads 6.
private def single : Digit := ⟨⟨0xe0,0x06,0,0⟩, 2, false, true, 0xed, 0x6d, 7, ⟨0,60⟩⟩
example : single.check = true ∧ single.change = -8 ∧
    single.adjustment [1] = -(8 * 2^149) := by decide +kernel
example : ({single with bit := 6}).check = false ∧
    ({single with after := 0x6c}).check = false ∧
    ({single with zero := true}).adjustment [2,3] = 40 * 2^149 := by decide +kernel

-- The same upper nibble can encode one weight or one complete 128-input group.
private def fixed (i : Nat) : UInt8 := if i = 0 then 0xed else 0
private def zeroPoint : Digit := {single with zero := true}
private def shortDot (d : Digit) (buf : Nat → UInt8) :=
  d.dot buf 1 0 (fun k => if k = 0 then 2 else 3) (fun _ => 8) (fun _ => 1) (List.range 2)
private def groupDot (buf : Nat → UInt8) (j : Nat) :=
  zeroPoint.dot buf 1 j (fun k => if k < 128 then 2 else 1) (fun _ => 15)
    (fun _ => 1) (List.range 256)
private def changed := patch fixed 0 0x6d

example : shortDot single fixed = 28 ∧ shortDot single changed = 4 ∧
    groupDot fixed 0 = 640 ∧ groupDot changed 0 = 1664 ∧
    groupDot fixed 1 = groupDot changed 1 := by decide +kernel

-- Instantiate the complete matrix theorem at the last input on one two-group projection.
example (a : Matrix 1 1) (ok : a.check = true) (x : Nat → Int)
    (before : a.field single.zero 383 = single.before)
    (factor : (a.source 1 0).scales 2 = single.scale) :
    a.patched 0 2 single 383 x - a.original 0 2 x = single.adjustment [x 255] := by
  have scale : a.scalesAt (Group.col 0 2) (1 : Fin 2).val = single.scale.scaleUnits := by
    rw [a.checked_scale 1 0 2 ok, factor]
  exact a.patch_delta 0 2 single ok (by decide +kernel) 2 255 (by decide +kernel)
    before (by decide +kernel) x (fun _ => scale)

private def dualReadout : Readout :=
  ⟨[], ⟨0x3f800000, ⟨0,60⟩, ⟨0,60⟩, ⟨0,188⟩⟩, 0xbf800000, []⟩
example : dualReadout.check = true ∧ dualReadout.margin false = 2^198 ∧ dualReadout.margin true = -(2^198) := by
  decide +kernel

private def shiftProbe : Probe := ⟨single, [0x3e800000], 0x3f800000, 0xbf800000⟩

example (candidate : Nat) (near : shiftProbe.close dualReadout.focus.hidden candidate = true) :
    ((({dualReadout with replacement := candidate} : Readout).data true).map Feature.lhs).sum <
      ((({dualReadout with replacement := candidate} : Readout).data true).map Feature.rhs).sum :=
  dualReadout.stable_order shiftProbe (by decide +kernel) candidate near

-- The exact clean gap is 2/sqrt(1+0.000001). Consecutive binary32
-- words straddle the strict 0.0001 tolerance on this normalized gap.
private def closePair : RMS.Pair := ⟨0x3f80033e, 0xbf800000⟩
example : (dualReadout.rms false).check closePair = true ∧
    (dualReadout.rms false).check ⟨0x3f80033f, 0xbf800000⟩ = false ∧
    (dualReadout.rms false).check ⟨0x7fc00000, 0xbf800000⟩ = false ∧
    (dualReadout.rms true).check closePair = false ∧
    (dualReadout.rms true).check ⟨0xbf800000, 0x3f800000⟩ = true ∧
    (RMS.mk 0 0 1).check closePair = false := by decide +kernel

example : (dualReadout.rms false).Enclosed closePair (RMS.epsLo + RMS.epsHi) 2 :=
  RMS.enclosed _ _ (by decide +kernel) (by unfold RMS.Epsilon; decide +kernel)

example (a b : Nat) (eps : RMS.Epsilon a b) :
    (dualReadout.rms true).Enclosed ⟨0xbf800000,0x3f800000⟩ a b :=
  RMS.enclosed _ _ (by decide +kernel) eps

-- Each epsilon endpoint is essential. Norm factor 128 and classifier difference
-- 10,000 leave the two adjacent epsilon representations distinguishable here.
private def boundary (h : Nat) : RMS :=
  (Readout.mk [] ⟨h, ⟨0,88⟩, ⟨226,112⟩, ⟨0,0⟩⟩ 0 []).rms false

example : (boundary 0x38d1b734).Enclosed ⟨0x47f8c283,0⟩ RMS.epsLo 1 ∧
    ¬ (boundary 0x38d1b734).Enclosed ⟨0x47f8c283,0⟩ RMS.epsHi 1 ∧
    (boundary 0x38d1b734).check ⟨0x47f8c283,0⟩ = false := by
  unfold RMS.Enclosed
  decide +kernel

example : (boundary 0x38d1b723).Enclosed ⟨0x47f8c26f,0⟩ RMS.epsHi 1 ∧
    ¬ (boundary 0x38d1b723).Enclosed ⟨0x47f8c26f,0⟩ RMS.epsLo 1 ∧
    (boundary 0x38d1b723).check ⟨0x47f8c26f,0⟩ = false := by
  unfold RMS.Enclosed
  decide +kernel
end OneDigit
