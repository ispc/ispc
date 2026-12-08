; The lanes of an emulated gather compute their addresses and alignment as
; the builtin of the target that the gather replaces. The builtins of
; builtins/generic.ispc (the factored gathers of the generic targets, the
; base+offsets gathers of the targets without gathers) compute
; offset * scale + delta at the width of the offsets, add it to the base as
; integers, and load with byte alignment (INT). The factored gathers of
; util.m4 (M4) sign extend each operand to 64 bits and load with the
; alignment of the element, and its base+offsets gathers of the x86 targets
; with gathers (M4-BASE) scale at the width of the offsets and zero extend
; the scale.
; gather-emulated-neon.ll runs this file for NEON.
;
; RUN: %{ispc-opt} --target=generic-i32x4 --passes=replace-pseudo-memory-ops %s -o - | FileCheck %s --check-prefixes=INT,INT-FACTORED
; RUN: %{ispc-opt} --target=sse4-i32x4 --passes=replace-pseudo-memory-ops %s -o - | FileCheck %s --check-prefixes=INT,M4
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=replace-pseudo-memory-ops %s -o - | FileCheck %s --check-prefixes=M4,M4-BASE
; REQUIRES: X86_ENABLED

declare <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>)
declare <4 x i16> @__pseudo_gather_base_offsets32_i16(ptr, i32, <4 x i32>, <4 x i32>)
declare <4 x i16> @__pseudo_gather_base_offsets64_i16(ptr, i32, <4 x i64>, <4 x i32>)

; INT-FACTORED-LABEL: define <4 x i32> @factored32(
; INT-FACTORED: [[O:%.*]] = extractelement <4 x i32> %off, i64 0
; INT-FACTORED: [[D:%.*]] = extractelement <4 x i32> %delta, i64 0
; INT-FACTORED: [[M:%.*]] = mul i32 [[O]], 16
; INT-FACTORED: [[A:%.*]] = add i32 [[M]], [[D]]
; INT-FACTORED: [[S:%.*]] = sext i32 [[A]] to i64
; INT-FACTORED: [[B:%.*]] = ptrtoint ptr %p to i64
; INT-FACTORED: [[I:%.*]] = add i64 [[B]], [[S]]
; INT-FACTORED: [[P:%.*]] = inttoptr i64 [[I]] to ptr
; INT-FACTORED: load i32, ptr [[P]], align 1
; M4-LABEL: define <4 x i32> @factored32(
; M4: [[O:%.*]] = extractelement <4 x i32> %off, i64 0
; M4: [[D:%.*]] = extractelement <4 x i32> %delta, i64 0
; M4: [[S:%.*]] = sext i32 [[O]] to i64
; M4: [[M:%.*]] = mul i64 [[S]], 16
; M4: [[P:%.*]] = getelementptr i8, ptr %p, i64 [[M]]
; M4: [[DS:%.*]] = sext i32 [[D]] to i64
; M4: [[Q:%.*]] = getelementptr i8, ptr [[P]], i64 [[DS]]
; M4: load i32, ptr [[Q]], align 4
define <4 x i32> @factored32(ptr %p, <4 x i32> %off, <4 x i32> %delta) {
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %off, i32 16, <4 x i32> %delta, <4 x i32> splat (i32 -1))
  ret <4 x i32> %g
}

; INT-LABEL: define <4 x i16> @base32(
; INT: [[O:%.*]] = extractelement <4 x i32> %off, i64 0
; INT: [[M:%.*]] = mul i32 [[O]], 2
; INT: [[S:%.*]] = sext i32 [[M]] to i64
; INT: [[B:%.*]] = ptrtoint ptr %p to i64
; INT: [[I:%.*]] = add i64 [[B]], [[S]]
; INT: [[P:%.*]] = inttoptr i64 [[I]] to ptr
; INT: load i16, ptr [[P]], align 1
; M4-BASE-LABEL: define <4 x i16> @base32(
; M4-BASE: [[O:%.*]] = extractelement <4 x i32> %off, i64 0
; M4-BASE: [[M:%.*]] = mul i32 [[O]], 2
; M4-BASE: [[S:%.*]] = sext i32 [[M]] to i64
; M4-BASE: [[P:%.*]] = getelementptr i8, ptr %p, i64 [[S]]
; M4-BASE: load i16, ptr [[P]], align 2
define <4 x i16> @base32(ptr %p, <4 x i32> %off) {
  %g = call <4 x i16> @__pseudo_gather_base_offsets32_i16(ptr %p, i32 2, <4 x i32> %off, <4 x i32> splat (i32 -1))
  ret <4 x i16> %g
}

; With 64-bit offsets, generic.ispc sign extends the scale and util.m4 zero
; extends it: offset 1 and scale -1 address base - 1 and base + 2^32 - 1.
; INT-LABEL: define <4 x i16> @base64_negative_scale(
; INT: [[O:%.*]] = extractelement <4 x i64> %off, i64 0
; INT: [[M:%.*]] = mul i64 [[O]], -1
; INT: [[B:%.*]] = ptrtoint ptr %p to i64
; INT: [[I:%.*]] = add i64 [[B]], [[M]]
; INT: [[P:%.*]] = inttoptr i64 [[I]] to ptr
; INT: load i16, ptr [[P]], align 1
; M4-BASE-LABEL: define <4 x i16> @base64_negative_scale(
; M4-BASE: [[O:%.*]] = extractelement <4 x i64> %off, i64 0
; M4-BASE: [[M:%.*]] = mul i64 [[O]], 4294967295
; M4-BASE: [[P:%.*]] = getelementptr i8, ptr %p, i64 [[M]]
; M4-BASE: load i16, ptr [[P]], align 2
define <4 x i16> @base64_negative_scale(ptr %p, <4 x i64> %off) {
  %g = call <4 x i16> @__pseudo_gather_base_offsets64_i16(ptr %p, i32 -1, <4 x i64> %off, <4 x i32> splat (i32 -1))
  ret <4 x i16> %g
}

; Every lane of a mask is 0 or ~0, as the compiler builds them, and a lane is
; on when its sign bit is set: no lane of mask 1 is on.
; INT-LABEL: define <4 x i16> @sign_bit_mask(
; INT-NOT: load
; INT: ret <4 x i16> poison
; M4-BASE-LABEL: define <4 x i16> @sign_bit_mask(
; M4-BASE-NOT: load
; M4-BASE: ret <4 x i16> poison
define <4 x i16> @sign_bit_mask(ptr %p, <4 x i32> %off) {
  %g = call <4 x i16> @__pseudo_gather_base_offsets32_i16(ptr %p, i32 2, <4 x i32> %off, <4 x i32> splat (i32 1))
  ret <4 x i16> %g
}
