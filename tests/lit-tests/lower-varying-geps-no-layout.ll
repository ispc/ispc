; Without a data layout, the pointer width isn't known: the default layout has
; 64-bit pointers also for this 32-bit triple. LowerVaryingGEPs leaves such a
; module as it is.
;
; RUN: %{ispc-opt} --target=neon-i32x4 --passes=lower-varying-geps %s -o - | FileCheck %s
; REQUIRES: ARM_ENABLED

target triple = "armv7-unknown-linux-gnueabihf"

; CHECK-LABEL: define void @copy(
; CHECK-NEXT: %p = load volatile <4 x ptr>, ptr %src, align 4
; CHECK-NEXT: store volatile <4 x ptr> %p, ptr %dst, align 4
define void @copy(ptr %dst, ptr %src) {
  %p = load volatile <4 x ptr>, ptr %src, align 4
  store volatile <4 x ptr> %p, ptr %dst, align 4
  ret void
}
