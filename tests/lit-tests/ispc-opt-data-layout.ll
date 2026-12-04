; ispc-opt gives a module without a data layout the layout of the ISPC target
; of --target, --arch and --cpu, as ispc does for its modules. With 32-bit
; pointers a GEP of 2^32 bytes from p is p, so InstructionSimplify folds its
; comparison with the splat of p to true, as LLVM folds the scalar one.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --arch=x86 --passes=instruction-simplify %s -o - | FileCheck %s
; RUN: not %{ispc-opt} --target=sse4-i32x4 --arch=none32 --passes=instruction-simplify %s -o - 2>&1 | FileCheck %s --check-prefix=ERR
; REQUIRES: X86_ENABLED
; ispc-opt targets the host OS, and macOS has no 32-bit x86.
; UNSUPPORTED: MACOS_HOST

target triple = "i386-unknown-linux-gnu"

; CHECK: target datalayout = "e-m:{{[a-z]}}-p:32:32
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
