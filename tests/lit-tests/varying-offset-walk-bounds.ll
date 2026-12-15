; The analyses of varying offsets and their splitter stay within bounds:
; - Each xor of an xorshift uses its input twice, directly and through a shift.
;   The input is the same in all lanes, so each operand is checked to the
;   bottom. Whether a value is the same in all lanes is decided once per
;   query, not once for each path that reaches it.
; - Each product (x - 1) * (x - 1) uses its operand twice, and both of its
;   sides vary, so the constant split off the offset leaves it whole: moving
;   the constant out would take three products instead of one, at each step.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=64 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <4 x i32> @__pseudo_gather_i32(<4 x ptr>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)

; CHECK-LABEL: define <4 x i32> @shared_xor_operands(
; CHECK: call <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr %base, <4 x i64> %o, i32 4,
define <4 x i32> @shared_xor_operands(ptr %p, ptr %q, i1 %c, i32 %b) {
  %bv = insertelement <4 x i32> poison, i32 %b, i64 0
  %x = shufflevector <4 x i32> %bv, <4 x i32> poison, <4 x i32> zeroinitializer
  %s0 = shl <4 x i32> %x, splat (i32 13)
  %x0 = xor <4 x i32> %s0, %x
  %s1 = lshr <4 x i32> %x0, splat (i32 17)
  %x1 = xor <4 x i32> %s1, %x0
  %s2 = shl <4 x i32> %x1, splat (i32 5)
  %x2 = xor <4 x i32> %s2, %x1
  %s3 = shl <4 x i32> %x2, splat (i32 13)
  %x3 = xor <4 x i32> %s3, %x2
  %s4 = lshr <4 x i32> %x3, splat (i32 17)
  %x4 = xor <4 x i32> %s4, %x3
  %s5 = shl <4 x i32> %x4, splat (i32 5)
  %x5 = xor <4 x i32> %s5, %x4
  %s6 = shl <4 x i32> %x5, splat (i32 13)
  %x6 = xor <4 x i32> %s6, %x5
  %s7 = lshr <4 x i32> %x6, splat (i32 17)
  %x7 = xor <4 x i32> %s7, %x6
  %s8 = shl <4 x i32> %x7, splat (i32 5)
  %x8 = xor <4 x i32> %s8, %x7
  %s9 = shl <4 x i32> %x8, splat (i32 13)
  %x9 = xor <4 x i32> %s9, %x8
  %s10 = lshr <4 x i32> %x9, splat (i32 17)
  %x10 = xor <4 x i32> %s10, %x9
  %s11 = shl <4 x i32> %x10, splat (i32 5)
  %x11 = xor <4 x i32> %s11, %x10
  %s12 = shl <4 x i32> %x11, splat (i32 13)
  %x12 = xor <4 x i32> %s12, %x11
  %s13 = lshr <4 x i32> %x12, splat (i32 17)
  %x13 = xor <4 x i32> %s13, %x12
  %s14 = shl <4 x i32> %x13, splat (i32 5)
  %x14 = xor <4 x i32> %s14, %x13
  %s15 = shl <4 x i32> %x14, splat (i32 13)
  %x15 = xor <4 x i32> %s15, %x14
  %s16 = lshr <4 x i32> %x15, splat (i32 17)
  %x16 = xor <4 x i32> %s16, %x15
  %s17 = shl <4 x i32> %x16, splat (i32 5)
  %x17 = xor <4 x i32> %s17, %x16
  %s18 = shl <4 x i32> %x17, splat (i32 13)
  %x18 = xor <4 x i32> %s18, %x17
  %s19 = lshr <4 x i32> %x18, splat (i32 17)
  %x19 = xor <4 x i32> %s19, %x18
  %s20 = shl <4 x i32> %x19, splat (i32 5)
  %x20 = xor <4 x i32> %s20, %x19
  %s21 = shl <4 x i32> %x20, splat (i32 13)
  %x21 = xor <4 x i32> %s21, %x20
  %s22 = lshr <4 x i32> %x21, splat (i32 17)
  %x22 = xor <4 x i32> %s22, %x21
  %s23 = shl <4 x i32> %x22, splat (i32 5)
  %x23 = xor <4 x i32> %s23, %x22
  %s24 = shl <4 x i32> %x23, splat (i32 13)
  %x24 = xor <4 x i32> %s24, %x23
  %s25 = lshr <4 x i32> %x24, splat (i32 17)
  %x25 = xor <4 x i32> %s25, %x24
  %s26 = shl <4 x i32> %x25, splat (i32 5)
  %x26 = xor <4 x i32> %s26, %x25
  %s27 = shl <4 x i32> %x26, splat (i32 13)
  %x27 = xor <4 x i32> %s27, %x26
  %s28 = lshr <4 x i32> %x27, splat (i32 17)
  %x28 = xor <4 x i32> %s28, %x27
  %s29 = shl <4 x i32> %x28, splat (i32 5)
  %x29 = xor <4 x i32> %s29, %x28
  %m = and <4 x i32> %x29, splat (i32 255)
  %i = xor <4 x i32> %m, <i32 0, i32 1, i32 2, i32 3>
  %o = zext nneg <4 x i32> %i to <4 x i64>
  %base = select i1 %c, ptr %p, ptr %q
  %a = getelementptr [4 x i8], ptr %base, <4 x i64> %o
  %r = call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %a, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}

; CHECK-LABEL: define <4 x i32> @shared_mul_operands(
; CHECK-COUNT-16: = mul <4 x i64>
; CHECK-NOT: = mul <4 x i64>
; CHECK: call <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr %b, <4 x i64> %m15, i32 4, <4 x i64> zeroinitializer,
define <4 x i32> @shared_mul_operands(ptr %p, ptr %q, i1 %c, <4 x i64> %x) {
  %d0 = add <4 x i64> %x, splat (i64 -1)
  %m0 = mul <4 x i64> %d0, %d0
  %d1 = add <4 x i64> %m0, splat (i64 -1)
  %m1 = mul <4 x i64> %d1, %d1
  %d2 = add <4 x i64> %m1, splat (i64 -1)
  %m2 = mul <4 x i64> %d2, %d2
  %d3 = add <4 x i64> %m2, splat (i64 -1)
  %m3 = mul <4 x i64> %d3, %d3
  %d4 = add <4 x i64> %m3, splat (i64 -1)
  %m4 = mul <4 x i64> %d4, %d4
  %d5 = add <4 x i64> %m4, splat (i64 -1)
  %m5 = mul <4 x i64> %d5, %d5
  %d6 = add <4 x i64> %m5, splat (i64 -1)
  %m6 = mul <4 x i64> %d6, %d6
  %d7 = add <4 x i64> %m6, splat (i64 -1)
  %m7 = mul <4 x i64> %d7, %d7
  %d8 = add <4 x i64> %m7, splat (i64 -1)
  %m8 = mul <4 x i64> %d8, %d8
  %d9 = add <4 x i64> %m8, splat (i64 -1)
  %m9 = mul <4 x i64> %d9, %d9
  %d10 = add <4 x i64> %m9, splat (i64 -1)
  %m10 = mul <4 x i64> %d10, %d10
  %d11 = add <4 x i64> %m10, splat (i64 -1)
  %m11 = mul <4 x i64> %d11, %d11
  %d12 = add <4 x i64> %m11, splat (i64 -1)
  %m12 = mul <4 x i64> %d12, %d12
  %d13 = add <4 x i64> %m12, splat (i64 -1)
  %m13 = mul <4 x i64> %d13, %d13
  %d14 = add <4 x i64> %m13, splat (i64 -1)
  %m14 = mul <4 x i64> %d14, %d14
  %d15 = add <4 x i64> %m14, splat (i64 -1)
  %m15 = mul <4 x i64> %d15, %d15
  %b = select i1 %c, ptr %p, ptr %q
  %a = getelementptr [4 x i8], ptr %b, <4 x i64> %m15
  %r = call <4 x i32> @__pseudo_gather_i32(<4 x ptr> %a, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}
