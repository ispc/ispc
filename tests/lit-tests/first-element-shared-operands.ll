; The offsets of a broadcast are rebuilt as scalars for lane 0. A value used
; more than once, here both operands of each multiplication, is rebuilt once:
; one scalar multiplication per vector one, not 2^12 - 1.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr, i32, <8 x i64>, <8 x i32>)

; CHECK-LABEL: define <8 x i32> @shared_operands(
; CHECK-COUNT-12: = mul i32
; CHECK-NOT: = mul i32
; CHECK: load i32, ptr
; CHECK-NOT: @__pseudo_gather
; CHECK: ret <8 x i32>
define <8 x i32> @shared_operands(ptr %p, i32 %b) {
  %bv = insertelement <8 x i32> poison, i32 %b, i64 0
  %s0 = shufflevector <8 x i32> %bv, <8 x i32> poison, <8 x i32> zeroinitializer
  %s1 = mul <8 x i32> %s0, %s0
  %s2 = mul <8 x i32> %s1, %s1
  %s3 = mul <8 x i32> %s2, %s2
  %s4 = mul <8 x i32> %s3, %s3
  %s5 = mul <8 x i32> %s4, %s4
  %s6 = mul <8 x i32> %s5, %s5
  %s7 = mul <8 x i32> %s6, %s6
  %s8 = mul <8 x i32> %s7, %s7
  %s9 = mul <8 x i32> %s8, %s8
  %s10 = mul <8 x i32> %s9, %s9
  %s11 = mul <8 x i32> %s10, %s10
  %s12 = mul <8 x i32> %s11, %s11
  %m = and <8 x i32> %s12, splat (i32 255)
  %o = zext <8 x i32> %m to <8 x i64>
  %v = call <8 x i32> @__pseudo_gather_base_offsets64_i32(ptr %p, i32 4, <8 x i64> %o, <8 x i32> splat (i32 -1))
  ret <8 x i32> %v
}
