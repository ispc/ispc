; The emulated gathers of NEON compute their addresses and alignment as its
; builtins did: the factored gathers of util.m4 in 64 bits with the
; alignment of the element (an offset and a delta whose 32-bit sum wraps
; still address base + 2^31), and the base+offsets gathers of
; builtins/generic.ispc as an integer sum with byte alignment.
;
; RUN: %{ispc-opt} --arch=aarch64 --target=neon-i32x4 --passes=replace-pseudo-memory-ops %S/gather-emulated-generic.ll -o - | FileCheck %S/gather-emulated-generic.ll --check-prefixes=INT,M4
; REQUIRES: ARM_ENABLED
