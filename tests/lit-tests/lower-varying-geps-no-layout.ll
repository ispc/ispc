; Without --arch, ispc-opt takes the architecture from the module triple, also
; when neon-i32x4 alone would select aarch64, and a module without a data layout
; gets the 32-bit layout of armv7 or thumbv7. LowerVaryingGEPs then turns the
; vectors of pointers into vectors of 32-bit integers of the same size.
;
; RUN: %{ispc-opt} --target=neon-i32x4 --passes=lower-varying-geps %s -o - | FileCheck %s
; RUN: sed 's/armv7-/thumbv7-/' %s | %{ispc-opt} --target=neon-i32x4 --passes=lower-varying-geps - -o - | FileCheck %s
; REQUIRES: ARM_ENABLED
; ispc-opt targets the host OS, and ISPC has no 32-bit ARM on macOS and Windows.
; UNSUPPORTED: MACOS_HOST, WINDOWS_HOST

target triple = "armv7-unknown-linux-gnueabihf"

; CHECK: target datalayout = "e-m:e-p:32:32
; CHECK-LABEL: define void @copy(
; CHECK-NEXT: %p = load volatile <4 x i32>, ptr %src, align 4
; CHECK-NEXT: store volatile <4 x i32> %p, ptr %dst, align 4
define void @copy(ptr %dst, ptr %src) {
  %p = load volatile <4 x ptr>, ptr %src, align 4
  store volatile <4 x ptr> %p, ptr %dst, align 4
  ret void
}
