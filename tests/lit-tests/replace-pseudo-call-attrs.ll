; The operands that the lowering of a pseudo gather or scatter replaces lose
; the attributes of the call on them that constrain their values, which
; describe the old values, and the pointer attributes, which don't apply to
; the integers of the addresses. ABI attributes and the other operands keep
; theirs.
;
; RUN: %{ispc-opt} --target=generic-i32x4 --passes=replace-pseudo-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

declare void @__pseudo_scatter_factored_base_offsets32_i32(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>, <4 x i32>)
declare void @__pseudo_scatter_i32(<4 x ptr>, <4 x i32>, <4 x i32>)

declare void @__scatter_factored_base_offsets32_i32(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>, <4 x i32>)
declare void @__scatter64_i32(<4 x i64>, <4 x i32>, <4 x i32>)

; The offsets become offset * 4 + delta, the scale 1 and the delta zero.
; CHECK-LABEL: define void @summed(
; CHECK: [[SUM:%.*]] = add nsw <4 x i32>
; CHECK: call void @__scatter_factored_base_offsets32_i32(ptr nonnull %p, <4 x i32> [[SUM]], i32 1, <4 x i32> zeroinitializer, <4 x i32> noundef %v, <4 x i32> %m)
define void @summed(ptr %p, <4 x i32> %o, <4 x i32> %v, <4 x i32> %m) {
  %ob = and <4 x i32> %o, splat (i32 127)
  call void @__pseudo_scatter_factored_base_offsets32_i32(ptr nonnull %p, <4 x i32> noundef range(i32 0, 128) %ob, i32 noundef range(i32 4, 5) 4, <4 x i32> noundef range(i32 8, 9) splat (i32 8), <4 x i32> noundef %v, <4 x i32> %m)
  ret void
}

; CHECK-LABEL: define void @general(
; CHECK: [[INTS:%.*]] = ptrtoint <4 x ptr> %ps to <4 x i64>
; CHECK: call void @__scatter64_i32(<4 x i64> [[INTS]], <4 x i32> noundef %v, <4 x i32> %m)
define void @general(<4 x ptr> %ps, <4 x i32> %v, <4 x i32> %m) {
  call void @__pseudo_scatter_i32(<4 x ptr> align 4 %ps, <4 x i32> noundef %v, <4 x i32> %m)
  ret void
}

; A musttail call keeps the inreg of its scale, which must match the caller.
; CHECK-LABEL: define void @tail(
; CHECK: musttail call void @__scatter_factored_base_offsets32_i32(ptr %p, <4 x i32> {{%.*}}, i32 inreg 1, <4 x i32> zeroinitializer, <4 x i32> %v, <4 x i32> %m)
define void @tail(ptr %p, <4 x i32> %o, i32 inreg %s, <4 x i32> %d, <4 x i32> %v, <4 x i32> %m) {
  %ob = and <4 x i32> %o, splat (i32 127)
  musttail call void @__pseudo_scatter_factored_base_offsets32_i32(ptr %p, <4 x i32> %ob, i32 inreg noundef 4, <4 x i32> splat (i32 8), <4 x i32> %v, <4 x i32> %m)
  ret void
}
