; A loop phi is linear if the values that flow into it are, assuming the phi
; itself is linear with the same stride. The assumption holds for that stride
; only and doesn't make the phi uniform: 7 - p, p + p, 2 * p and p + 0..7 of a
; linear p aren't linear with the stride of p, and the gathers stay.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>)
declare <8 x i32> @__masked_load_i32(ptr, <8 x i32>)

; 0..7, then 7..0.
; CHECK-LABEL: define <8 x i32> @flip(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @flip(ptr %b, i32 %n) {
entry:
  br label %loop
loop:
  %o = phi <8 x i64> [<i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>, %entry], [%next, %loop]
  %k = phi i32 [0, %entry], [%knext, %loop]
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  %next = sub <8 x i64> splat (i64 7), %o
  %knext = add i32 %k, 1
  %again = icmp ult i32 %knext, %n
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}

; 0..7, then 0, 2, ..., 14.
; CHECK-LABEL: define <8 x i32> @double(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @double(ptr %b, i32 %n) {
entry:
  br label %loop
loop:
  %o = phi <8 x i64> [<i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>, %entry], [%next, %loop]
  %k = phi i32 [0, %entry], [%knext, %loop]
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  %next = add <8 x i64> %o, %o
  %knext = add i32 %k, 1
  %again = icmp ult i32 %knext, %n
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}

; 0..7, then 0, 2, ..., 14: adding the lane numbers is linear only if p is
; uniform, and the assumption that p has stride 1 doesn't make it so.
; CHECK-LABEL: define <8 x i32> @plus_lanes(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @plus_lanes(ptr %b, i32 %n) {
entry:
  br label %loop
loop:
  %o = phi <8 x i64> [<i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>, %entry], [%next, %loop]
  %k = phi i32 [0, %entry], [%knext, %loop]
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  %next = add <8 x i64> %o, <i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>
  %knext = add i32 %k, 1
  %again = icmp ult i32 %knext, %n
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}

; Byte offsets 0, 4, ..., 28, then 0, 8, ..., 56.
; CHECK-LABEL: define <8 x i32> @mul(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @mul(ptr %b, i32 %n) {
entry:
  br label %loop
loop:
  %o = phi <8 x i64> [<i64 0, i64 4, i64 8, i64 12, i64 16, i64 20, i64 24, i64 28>, %entry], [%next, %loop]
  %k = phi i32 [0, %entry], [%knext, %loop]
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 1, <8 x i64> %o, <8 x i32> splat (i32 -1))
  %next = mul <8 x i64> splat (i64 2), %o
  %knext = add i32 %k, 1
  %again = icmp ult i32 %knext, %n
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}

; p + 8 stays linear: a vector load.
; CHECK-LABEL: define <8 x i32> @step(
; CHECK-NOT: @__pseudo_gather_base_offsets64_i32
; CHECK: load <8 x i32>
; CHECK: ret <8 x i32>
define <8 x i32> @step(ptr %b, i32 %n) {
entry:
  br label %loop
loop:
  %o = phi <8 x i64> [<i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>, %entry], [%next, %loop]
  %k = phi i32 [0, %entry], [%knext, %loop]
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  %next = add <8 x i64> %o, splat (i64 8)
  %knext = add i32 %k, 1
  %again = icmp ult i32 %knext, %n
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}

; The phi that lAllDivBaseEqual() assumes has equal quotients isn't uniform
; either: x & 7 is 0..7, then 1..7, 0.
; CHECK-LABEL: define <8 x i32> @and_in_loop(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets64_i32
; CHECK: ret <8 x i32>
define <8 x i32> @and_in_loop(ptr %b, i32 %n) {
entry:
  br label %loop
loop:
  %x = phi <8 x i64> [<i64 0, i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7>, %entry], [%next, %loop]
  %k = phi i32 [0, %entry], [%knext, %loop]
  %o = and <8 x i64> %x, splat (i64 7)
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  %next = add <8 x i64> %x, splat (i64 1)
  %knext = add i32 %k, 1
  %again = icmp ult i32 %knext, %n
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}

; The uniformity of a shift checks the quotients of its operand, which check
; its uniformity again: the analyses share the assumptions about the phi, so
; the check ends. <0, 1, ...> >> 1 is 0 in every lane, and so is 0 >> 1.
; CHECK-LABEL: define <8 x i32> @shift_in_loop(
; CHECK-NOT: @__pseudo_gather
; CHECK: load i32, ptr
; CHECK: ret <8 x i32>
define <8 x i32> @shift_in_loop(ptr %b) {
entry:
  br label %loop
loop:
  %x = phi <8 x i8> [<i8 0, i8 1, i8 0, i8 1, i8 0, i8 1, i8 0, i8 1>, %entry], [%next, %loop]
  %again = phi i1 [true, %entry], [false, %loop]
  %next = lshr <8 x i8> %x, splat (i8 1)
  %o = zext <8 x i8> %next to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %b, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  br i1 %again, label %loop, label %exit
exit:
  ret <8 x i32> %v
}
