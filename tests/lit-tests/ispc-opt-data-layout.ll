; ispc-opt gives a module without a data layout the layout of its triple while
; it parses the module, as opt does, so the layout follows the OS and ABI of the
; triple too: i64 is 8-byte aligned on Windows, and x32 has 32-bit pointers.
; The ISPC target is the one of --target, --arch and --cpu. Without --arch, the
; architecture is the one of the module triple, and --cpu without --target
; selects the target from the CPU. With 32-bit
; pointers a varying GEP from p is p plus 32-bit offsets, so LowerVaryingGEPs
; lowers it to the arithmetic of 32-bit addresses, and the alignments that the
; IR omits are those of the 32-bit layout.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --arch=x86 --passes=lower-varying-geps %s -o - | FileCheck %s
; RUN: %{ispc-opt} --target=sse4-i32x4 --passes=lower-varying-geps %s -o - | FileCheck %s
; RUN: %{ispc-opt} --cpu=haswell --passes=lower-varying-geps %s -o - 2>/dev/null | FileCheck %s
; RUN: sed 's/i386-unknown-linux-gnu/i686-pc-windows-msvc/' %s | %{ispc-opt} --target=sse4-i32x4 --passes=lower-varying-geps - -o - | FileCheck %s --check-prefixes=CHECK,WIN
; RUN: sed 's/i386-unknown-linux-gnu/x86_64-unknown-linux-gnux32/' %s | %{ispc-opt} --target=sse4-i32x4 --passes=lower-varying-geps - -o - | FileCheck %s
; RUN: not %{ispc-opt} --target=sse4-i32x4 --arch=none32 --passes=lower-varying-geps %s -o - 2>&1 | FileCheck %s --check-prefix=ERR
; REQUIRES: X86_ENABLED
; ispc-opt targets the host OS, and macOS has no 32-bit x86.
; UNSUPPORTED: MACOS_HOST

target triple = "i386-unknown-linux-gnu"

; CHECK: target datalayout = "e-m:{{[a-z]}}-p:32:32
; WIN-SAME: -i64:64-
; CHECK-LABEL: define <4 x i32> @varying_offsets(
; CHECK-NEXT: [[B:%.*]] = ptrtoint ptr %a to i32
; CHECK-NEXT: [[I:%.*]] = insertelement <4 x i32> poison, i32 [[B]], i32 0
; CHECK-NEXT: [[S:%.*]] = shufflevector <4 x i32> [[I]], <4 x i32> poison, <4 x i32> zeroinitializer
; CHECK-NEXT: %p = add <4 x i32> [[S]], %o
; CHECK-NEXT: ret <4 x i32> %p
; ERR: Error: Unsupported architecture: none32
define <4 x i32> @varying_offsets(ptr %a, <4 x i32> %o) {
  %p = getelementptr i8, ptr %a, <4 x i32> %o
  %r = ptrtoint <4 x ptr> %p to <4 x i32>
  ret <4 x i32> %r
}

; CHECK-LABEL: define <4 x i32> @implicit_alignment(
; CHECK-NEXT: %p = load ptr, ptr %a, align 4
; CHECK-NEXT: %v = load <4 x i32>, ptr %q, align 16
define <4 x i32> @implicit_alignment(ptr %a, ptr %q) {
  %p = load ptr, ptr %a
  %v = load <4 x ptr>, ptr %q
  %r = ptrtoint <4 x ptr> %v to <4 x i32>
  ret <4 x i32> %r
}
