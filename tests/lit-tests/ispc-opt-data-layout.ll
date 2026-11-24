; ispc-opt gives a module without a data layout the layout of its triple while
; it parses the module, as opt does, so the layout follows the OS and ABI of the
; triple too: i64 is 8-byte aligned on Windows, and x32 has 32-bit pointers.
; The ISPC target is the one of --target, --arch and --cpu. Without --arch, the
; architecture is the one of the module triple, and --cpu without --target
; selects the target from the CPU. With 32-bit
; pointers a GEP of 2^32 bytes from p is p, so InstructionSimplify folds its
; comparison with the splat of p to true, as LLVM folds the scalar one, and the
; alignments that the IR omits are those of the 32-bit layout.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --arch=x86 --passes=instruction-simplify %s -o - | FileCheck %s
; RUN: %{ispc-opt} --target=sse4-i32x4 --passes=instruction-simplify %s -o - | FileCheck %s
; RUN: %{ispc-opt} --cpu=haswell --passes=instruction-simplify %s -o - 2>/dev/null | FileCheck %s
; RUN: sed 's/i386-unknown-linux-gnu/i686-pc-windows-msvc/' %s | %{ispc-opt} --target=sse4-i32x4 --passes=instruction-simplify - -o - | FileCheck %s --check-prefixes=CHECK,WIN
; RUN: sed 's/i386-unknown-linux-gnu/x86_64-unknown-linux-gnux32/' %s | %{ispc-opt} --target=sse4-i32x4 --passes=instruction-simplify - -o - | FileCheck %s
; RUN: not %{ispc-opt} --target=sse4-i32x4 --arch=none32 --passes=instruction-simplify %s -o - 2>&1 | FileCheck %s --check-prefix=ERR
; REQUIRES: X86_ENABLED
; ispc-opt targets the host OS, and macOS has no 32-bit x86.
; UNSUPPORTED: MACOS_HOST

target triple = "i386-unknown-linux-gnu"

; CHECK: target datalayout = "e-m:{{[a-z]}}-p:32:32
; WIN-SAME: -i64:64-
; CHECK-LABEL: define <4 x i1> @wrap(
; CHECK: ret <4 x i1> splat (i1 true)
; ERR: Error: Unsupported architecture: none32
define <4 x i1> @wrap(ptr %p) {
  %g = getelementptr i8, ptr %p, <4 x i64> splat (i64 4294967296)
  %pi = insertelement <4 x ptr> poison, ptr %p, i64 0
  %ps = shufflevector <4 x ptr> %pi, <4 x ptr> poison, <4 x i32> zeroinitializer
  %c = icmp eq <4 x ptr> %g, %ps
  ret <4 x i1> %c
}

; CHECK-LABEL: define <4 x i32> @implicit_alignment(
; CHECK-NEXT: %p = load ptr, ptr %a, align 4
; CHECK-NEXT: %v = load <4 x ptr>, ptr %q, align 16
define <4 x i32> @implicit_alignment(ptr %a, ptr %q) {
  %p = load ptr, ptr %a
  %v = load <4 x ptr>, ptr %q
  %r = ptrtoint <4 x ptr> %v to <4 x i32>
  ret <4 x i32> %r
}
