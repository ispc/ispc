; A right shift of a uniform value plus constants is uniform if the lanes have
; the same quotient by 2^shift: the constants do, and the uniform value is a
; multiple of an alignment greater than their remainders. The quotients are
; unsigned, and in these cases they differ, so the gathers stay.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>)

; 4 + <0, 4> is <4, 8>, and >> 3 is <0, 1>: a multiple of 4 isn't enough for
; the remainder 4.
; CHECK-LABEL: define <8 x i32> @remainder_power_of_two(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @remainder_power_of_two(ptr %b) {
  %i = insertelement <8 x i32> poison, i32 4, i32 0
  %s = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %a = add <8 x i32> %s, <i32 0, i32 4, i32 0, i32 4, i32 0, i32 4, i32 0, i32 4>
  %q = lshr <8 x i32> %a, splat (i32 3)
  %o = zext <8 x i32> %q to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; -1 >> 3 is -1 and 0 >> 3 is 0: -1 / 8 is 0 only when it truncates.
; CHECK-LABEL: define <8 x i32> @negative_i64(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @negative_i64(ptr %b, i1 %c) {
entry:
  br i1 %c, label %t, label %m
t:
  br label %m
m:
  %p = phi <8 x i64> [ <i64 -1, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0>, %entry ], [ <i64 -1, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0>, %t ]
  %q = ashr <8 x i64> %p, splat (i64 3)
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %q, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}

; 8 + <0, 1, ..., 7> >> 3 is 1 in every lane: a scalar load.
; CHECK-LABEL: define <8 x i32> @same_quotient(
; CHECK-NOT: @__pseudo_gather
; CHECK: load i32, ptr
; CHECK: ret <8 x i32>
define <8 x i32> @same_quotient(ptr %b) {
  %i = insertelement <8 x i32> poison, i32 8, i32 0
  %s = shufflevector <8 x i32> %i, <8 x i32> poison, <8 x i32> zeroinitializer
  %a = add <8 x i32> %s, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %q = lshr <8 x i32> %a, splat (i32 3)
  %o = zext <8 x i32> %q to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}
