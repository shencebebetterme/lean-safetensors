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

-- Unsupported scales fail even in a lane whose centered code is zero.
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
