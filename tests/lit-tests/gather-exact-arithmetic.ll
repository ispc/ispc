; The same factored i32 operands have different meanings in the x86 and
; generic builtins. A replacement must use the selected builtin's arithmetic.
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=64 --passes=improve-memory-ops %s -o - | opt -passes=instcombine,dce -S | FileCheck %s --check-prefix=X86
; RUN: %{ispc-opt} --target=generic-i32x4 --addressing=64 --passes=improve-memory-ops %s -o - | opt -passes=instcombine,dce -S | FileCheck %s --check-prefix=GENERIC
; RUN: %{ispc-opt} --target=sse4-i32x4 --addressing=64 --passes=gather-coalesce %s -o - | opt -passes=instcombine,dce -S | FileCheck %s --check-prefix=COALESCE
; REQUIRES: X86_ENABLED

declare <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>)

; The x86 builtin has a defined address even when the product exceeds i32.
; On generic, use an input for which the i32 product and sum both fit.
; X86-LABEL: @scaled_broadcast(
; X86: getelementptr i8, ptr %base, i64 2147483648
; X86: load i32
; GENERIC-LABEL: @generic_scaled_broadcast(
; GENERIC: getelementptr i8, ptr %base, i64 28
; GENERIC: load i32
define <4 x i32> @scaled_broadcast(ptr %base) {
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %base, <4 x i32> <i32 536870912, i32 536870912, i32 536870912, i32 536870912>, i32 4, <4 x i32> zeroinitializer, <4 x i32> <i32 -1, i32 -1, i32 -1, i32 -1>)
  ret <4 x i32> %r
}

define <4 x i32> @generic_scaled_broadcast(ptr %base) {
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %base, <4 x i32> <i32 8, i32 8, i32 8, i32 8>, i32 4, <4 x i32> <i32 -4, i32 -4, i32 -4, i32 -4>, <4 x i32> <i32 -1, i32 -1, i32 -1, i32 -1>)
  ret <4 x i32> %r
}

; COALESCE-LABEL: @scaled_contiguous(
; COALESCE: getelementptr i8, ptr %base, i64 2147483648
; COALESCE: load <4 x i32>
define <4 x i32> @scaled_contiguous(ptr %base) {
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %base, <4 x i32> <i32 536870912, i32 536870912, i32 536870912, i32 536870912>, i32 4, <4 x i32> <i32 0, i32 4, i32 8, i32 12>, <4 x i32> <i32 -1, i32 -1, i32 -1, i32 -1>)
  ret <4 x i32> %r
}

; An inactive gather must not become an unconditional scalar load.
; X86-LABEL: @all_off(
; X86-NOT: load
; X86: ret <4 x i32> poison
define <4 x i32> @all_off(ptr %base) {
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %base, <4 x i32> zeroinitializer, i32 1, <4 x i32> zeroinitializer, <4 x i32> zeroinitializer)
  ret <4 x i32> %r
}

; All lanes are active, but a load spanning the first three offsets would
; also read the unrequested element between them.
; COALESCE-LABEL: @holes(
; COALESCE-NOT: load <4 x i32>
; COALESCE: load i64, ptr %base
; COALESCE: [[LAST:%.*]] = getelementptr i8, ptr %base, i64 12
; COALESCE: load i32, ptr [[LAST]]
; COALESCE-NOT: {{\bload\b}}
; COALESCE: ret
define <4 x i32> @holes(ptr %base) {
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %base, <4 x i32> zeroinitializer, i32 1, <4 x i32> <i32 0, i32 4, i32 12, i32 12>, <4 x i32> splat (i32 -1))
  ret <4 x i32> %r
}

; A dynamic mask is also a memory footprint, not just a result mask.
; X86-LABEL: @masked_holes(
; X86-NOT: load <4 x i32>
; X86: call <4 x i32> @llvm.masked.load.v4i32.p0(ptr {{.*}}<4 x i1> %on,
; X86: ret
define <4 x i32> @masked_holes(ptr %base, <4 x i1> %on) {
  %mask = sext <4 x i1> %on to <4 x i32>
  %r = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %base, <4 x i32> zeroinitializer, i32 1, <4 x i32> <i32 0, i32 4, i32 8, i32 12>, <4 x i32> %mask)
  ret <4 x i32> %r
}
