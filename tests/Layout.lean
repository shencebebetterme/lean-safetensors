import SafeTensors

open SafeTensors

private def scalar : Tensor := ⟨"bias", .F32, [], 0, 4⟩
private def empty : Tensor := ⟨"empty", .F64, [5, 0], 4, 4⟩
private def packed : Tensor := ⟨"packed", .F6_E3M2, [2, 2], 4, 7⟩

example : validate [] 0 = none := by decide +kernel
example : validate [packed, scalar, empty] 7 = none := by
  simp [validate, byOffset, List.mergeSort, before, packed, scalar, empty]
  decide +kernel
example : validate [scalar, empty, packed] 6 = some (.truncated 7 6) := by
  simp [validate, byOffset, List.mergeSort, before, packed, scalar, empty]
  decide +kernel
example : validate [scalar, packed, empty] 8 = some (.trailing 7 8) := by
  simp [validate, byOffset, List.mergeSort, before, packed, scalar, empty]
  decide +kernel
example : validate [scalar, { empty with lo := 3, hi := 3 }] 4 =
    some (.overlap "empty" 4 3) := by
  rw [validate, byOffset, List.mergeSort_pair]
  decide +kernel
example : validate [scalar, { empty with lo := 5, hi := 5 }] 5 =
    some (.gap "empty" 4 5) := by
  rw [validate, byOffset, List.mergeSort_pair]
  decide +kernel
example : validate [scalar, { packed with hi := 3 }] 7 =
    some (.reversed "packed" 4 3) := by
  rw [validate, byOffset, List.mergeSort_pair]
  decide +kernel
example : validate [{ scalar with hi := 2 }] 2 =
    some (.wrongSize "bias" 4 2) := by decide +kernel
example : validate [{ scalar with dtype := .F4 }] 1 =
    some (.unaligned "bias" 4) := by decide +kernel
example : validate [{ scalar with shape := [2^63, 2, 0], hi := 0 }] 0 =
    some (.shapeOverflow "bias") := by decide +kernel
example : validate [{ scalar with shape := [0, 2^63, 2], hi := 0 }] 0 = none := by decide +kernel
example : validate [{ scalar with shape := [0, 2^64], hi := 0 }] 0 =
    some (.shapeOverflow "bias") := by decide +kernel
example : validate [{ scalar with shape := [2^60] }] 4 =
    some (.bitOverflow "bias") := by decide +kernel
example : packed.httpRange? 120 = some (132, 134) := by decide +kernel
example : empty.httpRange? 120 = none := by decide +kernel
example : rowMajor [1, 0] packed.shape = 2 := by decide +kernel
example : coordinates 17 [2, 3, 4] = [1, 1, 1] := by decide +kernel
example : packed.locateBit 8 = ⟨1, [0, 1], 2⟩ := by decide +kernel
example : packed.locateBit 15 = ⟨2, [1, 0], 3⟩ := by decide +kernel
example : readLength [0, 1, 0, 0, 0, 0, 0, 0] = some 256 := by decide +kernel
example : readLength [0, 1] = none := by decide +kernel
example : encodeLE 8 (2^64 - 1) = List.replicate 8 255 := by decide +kernel
example : splitFrame [2, 0, 0, 0, 0, 0, 0, 0, 123, 125, 42] =
    some ([123, 125], [42]) := by decide +kernel

-- One 12-bit row shares one byte with its predecessor.
example : packed.selectRows 1 1 = .ok ⟨12, 24⟩ := by rfl
example : (BitSpan.mk 12 24).httpRange? 132 = some (133, 134) := by decide +kernel
example : (BitSpan.mk 12 24).leadingBits = 4 := by decide +kernel
example : (BitSpan.mk 12 24).trailingBits = 0 := by decide +kernel
example : (BitSpan.mk 12 12).httpRange? 132 = none := by decide +kernel
example : empty.selectRows 3 2 = .ok ⟨0, 0⟩ := by rfl
example : packed.selectRows 2 0 = .ok ⟨24, 24⟩ := by rfl
example : packed.selectRows 2 1 = .error (.outOfBounds 2) := by rfl
example : scalar.selectRows 0 0 = .error .scalar := by rfl
