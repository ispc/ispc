; The pointer of a load, store or broadcast made of a based gather with 32-bit
; offsets is computed as the lowering of the based form computes the address:
; sext(offsets) * sext(scale) + sext(delta) at 64 bits, not at 32 bits, where
; the product may wrap.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr, i32, <8 x i32>, <8 x i32>)
declare <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>)
declare <8 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr, <8 x i32>, i32, <8 x i32>, <8 x i32>)
declare <8 x i32> @__masked_load_i32(ptr, <8 x i32>)

; CHECK-LABEL: define <8 x i32> @broadcast(
; CHECK: [[O:%.*]] = sext i32 %u to i64
; CHECK: [[S:%.*]] = mul i64 [[O]], 4
; CHECK: [[P:%.*]] = getelementptr i8, ptr %b, i64 [[S]]
; CHECK: load i32, ptr [[P]]
define <8 x i32> @broadcast(ptr %b, i32 %u) {
  %s = insertelement <8 x i32> poison, i32 %u, i32 0
  %o = shufflevector <8 x i32> %s, <8 x i32> poison, <8 x i32> zeroinitializer
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 4, <8 x i32> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; CHECK-LABEL: define <8 x i32> @load(
; CHECK: [[O:%.*]] = sext i32 %u to i64
; CHECK: [[S:%.*]] = mul i64 [[O]], 4
; CHECK: [[D:%.*]] = sext i32 {{%.*}} to i64
; CHECK: [[F:%.*]] = add i64 [[S]], [[D]]
; CHECK: [[P:%.*]] = getelementptr i8, ptr %b, i64 [[F]]
; CHECK: load <8 x i32>, ptr [[P]]
define <8 x i32> @load(ptr %b, i32 %u) {
  %s = insertelement <8 x i32> poison, i32 %u, i32 0
  %o0 = shufflevector <8 x i32> %s, <8 x i32> poison, <8 x i32> zeroinitializer
  %o = add <8 x i32> %o0, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %v = call <8 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %b, <8 x i32> %o, i32 4, <8 x i32> splat (i32 8), <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; The scale of a base-offset form is signed too: offset 1 and scale -1
; address b - 1, not b + 2^32 - 1.
; CHECK-LABEL: define <8 x i32> @negative_scale(
; CHECK: [[P:%.*]] = getelementptr i8, ptr %b, i64 -1
; CHECK: load i32, ptr [[P]]
define <8 x i32> @negative_scale(ptr %b) {
  %v = call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 -1, <8 x i32> splat (i32 1), <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; Also with 64-bit offsets, which are already as wide as the pointer.
; CHECK-LABEL: define <8 x i32> @negative_scale64(
; CHECK-NOT: 4294967295
; CHECK: [[O:%.*]] = mul i64 -1, 1
; CHECK: [[P:%.*]] = getelementptr i8, ptr %b, i64 [[O]]
; CHECK: load i32, ptr [[P]]
define <8 x i32> @negative_scale64(ptr %b) {
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 -1, <8 x i64> splat (i64 1), <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}
