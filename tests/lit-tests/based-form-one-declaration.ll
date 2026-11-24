; A late run of ImproveMemoryOps may find only one width of the based form
; declared: GlobalDCE removes a declaration that no call uses any more. A
; plan that takes the declared width is made; the other width isn't needed.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=improve-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare <8 x i32> @__pseudo_gather_i32(<8 x ptr>, <8 x i32>)
declare <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr, i32, <8 x i32>, <8 x i32>)

; Every other element: the constant offsets of the lanes fit in 32 bits.
; CHECK-LABEL: define <8 x i32> @strided(
; CHECK: call <8 x i32> @__pseudo_gather_base_offsets32_i32(ptr %b, i32 {{[0-9]+}}, <8 x i32> <i32 0, {{.*}}>, <8 x i32> %m)
; CHECK-NOT: @__pseudo_gather_i32(
define <8 x i32> @strided(ptr %b, <8 x i32> %m) {
  %p = getelementptr [4 x i8], ptr %b, <8 x i64> <i64 0, i64 2, i64 4, i64 6, i64 8, i64 10, i64 12, i64 14>
  %v = call <8 x i32> @__pseudo_gather_i32(<8 x ptr> %p, <8 x i32> %m)
  ret <8 x i32> %v
}

; 64-bit indices of 12-byte elements need the 64-bit form, which isn't
; declared: the gather stays, and the IR is left as it was, without the base
; or offsets of the rejected plan.
; CHECK-LABEL: define <8 x i32> @undeclared(
; CHECK-NEXT: %q = getelementptr [4 x i8], ptr %b, i64 %u
; CHECK-NEXT: %p = getelementptr [12 x i8], ptr %q, <8 x i64> %i
; CHECK-NEXT: %v = call <8 x i32> @__pseudo_gather_i32(<8 x ptr> %p, <8 x i32> %m)
; CHECK-NEXT: ret <8 x i32> %v
define <8 x i32> @undeclared(ptr %b, i64 %u, <8 x i64> %i, <8 x i32> %m) {
  %q = getelementptr [4 x i8], ptr %b, i64 %u
  %p = getelementptr [12 x i8], ptr %q, <8 x i64> %i
  %v = call <8 x i32> @__pseudo_gather_i32(<8 x ptr> %p, <8 x i32> %m)
  ret <8 x i32> %v
}

; The same with the uniform base inttoptr(u) of inttoptr(splat(u)): the
; scalar inttoptr made for the plan is erased with it.
; CHECK-LABEL: define <8 x i32> @undeclared_int(
; CHECK-NOT: _to_ptr
; CHECK: %v = call <8 x i32> @__pseudo_gather_i32(<8 x ptr> %p, <8 x i32> %m)
; CHECK-NEXT: ret <8 x i32> %v
define <8 x i32> @undeclared_int(i64 %u, <8 x i64> %i, <8 x i32> %m) {
  %ins = insertelement <8 x i64> poison, i64 %u, i64 0
  %spl = shufflevector <8 x i64> %ins, <8 x i64> poison, <8 x i32> zeroinitializer
  %q = inttoptr <8 x i64> %spl to <8 x ptr>
  %p = getelementptr [12 x i8], <8 x ptr> %q, <8 x i64> %i
  %v = call <8 x i32> @__pseudo_gather_i32(<8 x ptr> %p, <8 x i32> %m)
  ret <8 x i32> %v
}
