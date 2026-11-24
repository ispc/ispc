; The based forms of integer and GEP addresses split a constant off only where
; the parts give the same value in every lane.
; - A disjoint or is split as an add is: a constant is not split off one of
;   two variable operands, since regrouping them may wrap. For x = -1 and
;   y = INT32_MIN, (x + 1) | y is INT32_MIN, but x + y wraps to INT32_MAX, so
;   sext(x + y) + 1 is 2^31 instead of -2^31.
; - A constant computed by an instruction, like zext(true), is a constant
;   addend too: the int8 product (x + 1) * 2 is not distributed, as x * 2
;   wraps for x = -65 where the product doesn't.
; - Casts of one pointer to integers of different widths are different lane
;   values: the gather is not made one load.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=64 --passes=improve-memory-ops %s -o - | FileCheck %s
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=32 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <4 x i8> @__pseudo_gather_i8(<4 x ptr>, <4 x i32>)
declare <4 x i8> @__pseudo_gather_factored_base_offsets32_i8(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>)
declare <4 x i8> @__pseudo_gather_factored_base_offsets64_i8(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_i32(<4 x ptr>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)

; CHECK-LABEL: define <4 x i8> @disjoint_or(
; CHECK-NOT: add <4 x i32> %x, %y
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets32_i8(ptr %p, <4 x i32> %i, i32 1, <4 x i32> zeroinitializer, <4 x i32> %m)
define <4 x i8> @disjoint_or(ptr %p, <4 x i32> %x, <4 x i32> %y, <4 x i32> %m) {
  %a = add nsw <4 x i32> %x, splat (i32 1)
  %i = or disjoint <4 x i32> %a, %y
  %q = getelementptr i8, ptr %p, <4 x i32> %i
  %r = call <4 x i8> @__pseudo_gather_i8(<4 x ptr> %q, <4 x i32> %m)
  ret <4 x i8> %r
}

; A constant operand is still split off.
; CHECK-LABEL: define <4 x i8> @disjoint_or_constant(
; CHECK: call <4 x i8> @__pseudo_gather_factored_base_offsets32_i8(ptr %p, <4 x i32> %s, i32 1, <4 x i32> %{{.*}}, <4 x i32> %m)
define <4 x i8> @disjoint_or_constant(ptr %p, <4 x i32> %x, <4 x i32> %m) {
  %s = shl nsw <4 x i32> %x, splat (i32 1)
  %i = or disjoint <4 x i32> %s, splat (i32 1)
  %q = getelementptr i8, ptr %p, <4 x i32> %i
  %r = call <4 x i8> @__pseudo_gather_i8(<4 x ptr> %q, <4 x i32> %m)
  ret <4 x i8> %r
}

; CHECK-LABEL: define <4 x i32> @computed_constant(
; CHECK-NOT: mul <4 x i8> %x
; CHECK: ret
define <4 x i32> @computed_constant(ptr %b, <4 x i8> %x) {
  %one = zext <4 x i1> splat (i1 true) to <4 x i8>
  %sum = add nsw <4 x i8> %x, %one
  %prod = mul nsw <4 x i8> %sum, splat (i8 2)
  %off = sext <4 x i8> %prod to <4 x i64>
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr %b, <4 x i64> %off, i32 1, <4 x i64> zeroinitializer, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}

; CHECK-LABEL: define <4 x i32> @cast_widths(
; CHECK-NOT: load i32
; CHECK: call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %pv, <4 x i32> %m)
define <4 x i32> @cast_widths(ptr %p, <4 x i32> %m) {
  %lo = ptrtoint ptr %p to i32
  %hi = ptrtoint ptr %p to i33
  %a = zext i32 %lo to i64
  %b = zext i33 %hi to i64
  %v0 = insertelement <4 x i64> poison, i64 %a, i32 0
  %v1 = insertelement <4 x i64> %v0, i64 %b, i32 1
  %v2 = insertelement <4 x i64> %v1, i64 %b, i32 2
  %v3 = insertelement <4 x i64> %v2, i64 %b, i32 3
  %pv = inttoptr <4 x i64> %v3 to <4 x ptr>
  %r = call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %pv, <4 x i32> %m)
  ret <4 x i32> %r
}
