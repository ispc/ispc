; Corner cases of the lowering of the emulated gathers in
; ReplacePseudoMemoryOps: a lane that is off must not load an address that no
; lane that is on loads, unless the address is known to be readable.
;
; RUN: %{ispc-opt} --target=sse4-i32x4 --passes=replace-pseudo-memory-ops %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

@flag = global i32 0, align 4
@buf = global [16 x i8] zeroinitializer, align 4

declare <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr, <4 x i32>, i32, <4 x i32>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr, <4 x i64>, i32, <4 x i64>, <4 x i32>)
declare <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr, i32, <4 x i32>, <4 x i32>)
declare void @__pseudo_scatter_base_offsets32_i32(ptr nocapture, i32, <4 x i32>, <4 x i32>, <4 x i32>)
declare void @__pseudo_scatter_factored_base_offsets32_i32(ptr nocapture, <4 x i32>, i32, <4 x i32>, <4 x i32>, <4 x i32>)
declare void @__pseudo_masked_store_i32(ptr nocapture, <4 x i32>, <4 x i32>)
declare void @__masked_store_i32(ptr nocapture, <4 x i32>, <4 x i32>)
declare void @__scatter_base_offsets32_i32(ptr nocapture, i32, <4 x i32>, <4 x i32>, <4 x i32>)
declare <4 x i32> @__gather_base_offsets32_i32(ptr, i32, <4 x i32>, <4 x i32>)

; The loads may not move behind an ordered store: no fusion.
; CHECK-LABEL: define void @no_fusion_past_atomic(
; CHECK-COUNT-4: load i32
; CHECK: store atomic i32 1, ptr @flag release
; CHECK-NEXT: call void @__masked_store_i32(ptr %dst,
define void @no_fusion_past_atomic(ptr noalias %src, ptr noalias %dst, <4 x i32> %off, <4 x i32> %mask) {
  %v = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %src, i32 4, <4 x i32> %off, <4 x i32> %mask)
  store atomic i32 1, ptr @flag release, align 4
  call void @__pseudo_masked_store_i32(ptr %dst, <4 x i32> %v, <4 x i32> %mask)
  ret void
}

; The fused store addresses the lanes with a plain GEP, as the builtin does:
; the pointer may be before the object when the first lanes are off. LLVM 24
; IRBuilder canonicalizes the GEP of lane 1 to getelementptr i8, ptr %dst, i64 4.
; CHECK-LABEL: define void @fused_store_not_inbounds(
; CHECK-NOT: getelementptr inbounds {{.*}}ptr %dst
; CHECK: getelementptr {{i32, ptr %dst, i32 1|i8, ptr %dst, i64 4}}
; CHECK-NOT: getelementptr inbounds {{.*}}ptr %dst
; CHECK: ret void
define void @fused_store_not_inbounds(ptr noalias %src, ptr noalias %dst, <4 x i32> %off, <4 x i32> %mask) {
  %v = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %src, i32 4, <4 x i32> %off, <4 x i32> %mask)
  call void @__pseudo_masked_store_i32(ptr %dst, <4 x i32> %v, <4 x i32> %mask)
  ret void
}

; A base+offsets scatter is not fused: a target without scatters is given one
; only by a direct call, and its builtin comes from builtins/generic.ispc on
; some targets and from the target on others (avx2-i8x32, avx2-i16x16). The
; gather is lowered alone and the scatter calls its builtin.
; CHECK-LABEL: define void @no_fusion_base_offsets_scatter(
; CHECK-COUNT-4: load i32
; CHECK: call void @__scatter_base_offsets32_i32(ptr %dst, i32 4,
; CHECK: ret void
define void @no_fusion_base_offsets_scatter(ptr noalias %src, ptr noalias %dst, <4 x i32> %off, <4 x i32> %mask) {
  %v = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %src, i32 4, <4 x i32> %off, <4 x i32> %mask)
  call void @__pseudo_scatter_base_offsets32_i32(ptr %dst, i32 4, <4 x i32> splat (i32 1073741824), <4 x i32> %v, <4 x i32> %mask)
  ret void
}

; A gather fused into a factored scatter: each side computes its addresses
; and alignment as its own builtin did. The base+offsets gather of SSE4 came
; from builtins/generic.ispc (byte alignment); the factored scatter came from
; util.m4, which scales after the sign extension: 2^30 * 4 is 2^32.
; CHECK-LABEL: define void @fused_factored_scatter_scale_64(
; CHECK: [[V:%.*]] = load i32, ptr %{{[0-9]+}}, align 1
; CHECK: getelementptr i8, ptr %dst, i64 4294967296
; CHECK: store i32 [[V]], ptr {{.*}}, align 4
; CHECK-NOT: getelementptr i8, ptr %dst, i64 0
; CHECK: ret void
define void @fused_factored_scatter_scale_64(ptr noalias %src, ptr noalias %dst, <4 x i32> %off, <4 x i32> %mask) {
  %v = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %src, i32 4, <4 x i32> %off, <4 x i32> %mask)
  call void @__pseudo_scatter_factored_base_offsets32_i32(ptr %dst, <4 x i32> splat (i32 1073741824), i32 4, <4 x i32> zeroinitializer, <4 x i32> %v, <4 x i32> %mask)
  ret void
}

; Lanes 1..3 of the offsets are poison, so they are not "equal to lane 0":
; the lanes that are off take the offset of a lane that is on.
; CHECK-LABEL: define <4 x i32> @poison_lanes(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @poison_lanes(ptr %p, i32 %x, <4 x i32> %m) {
  %off = insertelement <4 x i32> poison, i32 %x, i64 0
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %off, i32 1, <4 x i32> zeroinitializer, <4 x i32> %m)
  ret <4 x i32> %g
}

; A splat of <2 x i64> is not a splat as <4 x i32>.
; CHECK-LABEL: define <4 x i32> @bitcast_splat(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @bitcast_splat(ptr %p, i64 %x, <4 x i32> %m) {
  %a = insertelement <2 x i64> poison, i64 %x, i64 0
  %s = shufflevector <2 x i64> %a, <2 x i64> poison, <2 x i32> zeroinitializer
  %off = bitcast <2 x i64> %s to <4 x i32>
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %off, i32 1, <4 x i32> zeroinitializer, <4 x i32> %m)
  ret <4 x i32> %g
}

; An insert into zeroinitializer.
; CHECK-LABEL: define <4 x i32> @insert_into_zero(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @insert_into_zero(ptr %p, i32 %j, <4 x i32> %m) {
  %off = insertelement <4 x i32> zeroinitializer, i32 %j, i32 1
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %off, i32 1, <4 x i32> zeroinitializer, <4 x i32> %m)
  ret <4 x i32> %g
}

; A constant mask: a lane is on when its sign bit is set, as for a mask that
; is not constant. Only lane 1 loads.
; CHECK-LABEL: define <4 x i32> @constant_mask_sign_bit(
; CHECK: extractelement <4 x i32> %o, i64 1
; CHECK: load i32
; CHECK-NOT: load
; CHECK: ret
define <4 x i32> @constant_mask_sign_bit(ptr %p, <4 x i32> %o) {
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %o, i32 1, <4 x i32> zeroinitializer, <4 x i32> <i32 1, i32 -1, i32 0, i32 0>)
  ret <4 x i32> %g
}

; The base is readable but not aligned for an i32 load: the lanes that are
; off may not load it.
; CHECK-LABEL: define <4 x i32> @misaligned_readable_base(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @misaligned_readable_base(<4 x i32> %o, <4 x i32> %m) {
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr getelementptr (i8, ptr @buf, i64 1), <4 x i32> %o, i32 1, <4 x i32> zeroinitializer, <4 x i32> %m)
  ret <4 x i32> %g
}

; An aligned readable base: the lanes that are off load it, as on main.
; CHECK-LABEL: define <4 x i32> @aligned_readable_base(
; CHECK-NOT: pshuf
; CHECK: select <4 x i1> %lanes_on, <4 x i32> %o, <4 x i32> zeroinitializer
define <4 x i32> @aligned_readable_base(<4 x i32> %o, <4 x i32> %m) {
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr @buf, <4 x i32> %o, i32 1, <4 x i32> zeroinitializer, <4 x i32> %m)
  ret <4 x i32> %g
}

; ashr by 2 of <1,-1,1,-1> is <0,-1,0,-1>: not equal in every lane.
; CHECK-LABEL: define <4 x i32> @ashr_negative_lanes(
; CHECK: extractelement <4 x i64> %off, i32 %
define <4 x i32> @ashr_negative_lanes(ptr %p, i1 %c, <4 x i32> %m) {
entry:
  br i1 %c, label %a, label %b
a:
  br label %join
b:
  br label %join
join:
  %v = phi <4 x i64> [ <i64 1, i64 -1, i64 1, i64 -1>, %a ], [ <i64 5, i64 6, i64 7, i64 4>, %b ]
  %off = ashr <4 x i64> %v, splat (i64 2)
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr %p, <4 x i64> %off, i32 4, <4 x i64> zeroinitializer, <4 x i32> %m)
  ret <4 x i32> %g
}

; (i + <0,1,0,1>) >> 2 is not equal in every lane for i = 3.
; CHECK-LABEL: define void @shift_of_add_carry(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define void @shift_of_add_carry(ptr %p, ptr %q, i32 %n, <4 x i32> %m) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %i.next, %loop ]
  %ins = insertelement <4 x i32> poison, i32 %i, i64 0
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %a = add <4 x i32> %s, <i32 0, i32 1, i32 0, i32 1>
  %off = ashr <4 x i32> %a, splat (i32 2)
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %off, i32 4, <4 x i32> zeroinitializer, <4 x i32> %m)
  store <4 x i32> %g, ptr %q
  %i.next = add i32 %i, 1
  %done = icmp sge i32 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; An operation on broadcasts is equal in every lane: no redirect.
; CHECK-LABEL: define <4 x i32> @broadcast_op_uniform(
; CHECK-NOT: pshuf
; CHECK: ret
define <4 x i32> @broadcast_op_uniform(ptr %p, i32 %x, <4 x i32> %m) {
  %i = insertelement <4 x i32> poison, i32 %x, i64 0
  %s = shufflevector <4 x i32> %i, <4 x i32> poison, <4 x i32> zeroinitializer
  %off = add nsw <4 x i32> %s, splat (i32 4)
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %off, i32 4, <4 x i32> zeroinitializer, <4 x i32> %m)
  ret <4 x i32> %g
}

; lshr exact of <0,1,2,3> by 2 is poison in lanes 1..3.
; CHECK-LABEL: define <4 x i32> @lshr_exact_poison(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @lshr_exact_poison(ptr %p, i1 %c, <4 x i32> %m) {
entry:
  br i1 %c, label %a, label %b
a:
  br label %join
b:
  br label %join
join:
  %v = phi <4 x i32> [ <i32 0, i32 1, i32 2, i32 3>, %a ], [ <i32 4, i32 5, i32 6, i32 7>, %b ]
  %off = lshr exact <4 x i32> %v, splat (i32 2)
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets32_i32(ptr %p, <4 x i32> %off, i32 4, <4 x i32> zeroinitializer, <4 x i32> %m)
  ret <4 x i32> %g
}

; <0,1,0,1> + k, then >> 2: the lanes differ for k = 3.
; CHECK-LABEL: define <4 x i32> @shift_of_phi_cycle(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @shift_of_phi_cycle(ptr %p, i32 %n, <4 x i32> %m) {
entry:
  br label %loop
loop:
  %v = phi <4 x i32> [ <i32 0, i32 1, i32 0, i32 1>, %entry ], [ %next, %loop ]
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %off = lshr <4 x i32> %v, splat (i32 2)
  %g = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %p, i32 4, <4 x i32> %off, <4 x i32> %m)
  %next = add <4 x i32> %v, splat (i32 1)
  %inc = add i32 %i, 1
  %done = icmp eq i32 %inc, %n
  br i1 %done, label %exit, label %loop
exit:
  ret <4 x i32> %g
}

; Offsets built by inserts the uniformity test must not trip on: an index out
; of range, a variable index, PHIs whose incoming blocks are in a different
; order. Each is redirected.
; CHECK-LABEL: define <4 x i32> @insert_out_of_range(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @insert_out_of_range(ptr %p, i32 %i, <4 x i32> %m) {
  %a = insertelement <4 x i32> poison, i32 %i, i32 4
  %b = insertelement <4 x i32> %a, i32 0, i32 0
  %g = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %p, i32 4, <4 x i32> %b, <4 x i32> %m)
  ret <4 x i32> %g
}

; CHECK-LABEL: define <4 x i32> @insert_variable_index(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @insert_variable_index(ptr %p, i32 %i, <4 x i32> %m) {
  %ins = insertelement <4 x i32> poison, i32 4, i32 %i
  %s = shufflevector <4 x i32> %ins, <4 x i32> poison, <4 x i32> zeroinitializer
  %a = add <4 x i32> %s, <i32 0, i32 1, i32 2, i32 3>
  %off = lshr <4 x i32> %a, splat (i32 2)
  %g = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %p, i32 4, <4 x i32> %off, <4 x i32> %m)
  ret <4 x i32> %g
}

; CHECK-LABEL: define <4 x i32> @insert_phis_other_order(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @insert_phis_other_order(ptr %p, i1 %c, <4 x i32> %m) {
entry:
  br i1 %c, label %a, label %b
a:
  br label %join
b:
  br label %join
join:
  %x = phi i32 [ 0, %a ], [ 1, %b ]
  %y = phi i32 [ 0, %b ], [ 1, %a ]
  %t = insertelement <4 x i32> poison, i32 %x, i32 0
  %off = insertelement <4 x i32> %t, i32 %y, i32 1
  %g = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %p, i32 4, <4 x i32> %off, <4 x i32> %m)
  ret <4 x i32> %g
}

; A shift of a PHI that depends on itself.
; CHECK-LABEL: define <4 x i32> @shift_of_self_phi(
; CHECK: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128
define <4 x i32> @shift_of_self_phi(ptr %p, <4 x i32> %m, i1 %stop) {
entry:
  br label %loop
loop:
  %v = phi <4 x i32> [ zeroinitializer, %entry ], [ %off, %loop ]
  %q = add <4 x i32> %v, <i32 0, i32 1, i32 2, i32 3>
  %off = lshr <4 x i32> %q, splat (i32 2)
  %g = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %p, i32 4, <4 x i32> %off, <4 x i32> %m)
  br i1 %stop, label %exit, label %loop
exit:
  ret <4 x i32> %g
}

; The address of the store's object is taken as an integer, so a gather
; address built from integers may reach it: no fusion.
; CHECK-LABEL: define i64 @no_fusion_captured_dst(
; CHECK-COUNT-4: load i32
; CHECK: call void @__masked_store_i32(ptr %dst,
define i64 @no_fusion_captured_dst(ptr noalias %src, ptr noalias %dst, <4 x i32> %off, <4 x i32> %mask) {
  %a = ptrtoint ptr %dst to i64
  %v = call <4 x i32> @__pseudo_gather_base_offsets32_i32(ptr %src, i32 4, <4 x i32> %off, <4 x i32> %mask)
  call void @__pseudo_masked_store_i32(ptr %dst, <4 x i32> %v, <4 x i32> %mask)
  ret i64 %a
}

; A direct call of a gather builtin that the target only declares is lowered
; as the pseudo gather is.
; CHECK-LABEL: define <4 x i32> @direct_call_of_declared_builtin(
; CHECK-NOT: call {{.*}}@__gather_base_offsets32_i32
; CHECK: load i32
; CHECK-NOT: call {{.*}}@__gather_base_offsets32_i32
; CHECK: ret <4 x i32>
define <4 x i32> @direct_call_of_declared_builtin(ptr %p, <4 x i32> %off, <4 x i32> %mask) {
  %g = call <4 x i32> @__gather_base_offsets32_i32(ptr %p, i32 4, <4 x i32> %off, <4 x i32> %mask)
  ret <4 x i32> %g
}

; The offsets are redirected before their sign extension, so that the 32-bit
; lanes are shuffled.
; CHECK-LABEL: define <4 x i32> @sext_offsets(
; CHECK: [[SHUF:%.*]] = call <16 x i8> @llvm.x86.ssse3.pshuf.b.128(
; CHECK-NEXT: [[OFF32:%.*]] = bitcast <16 x i8> [[SHUF]] to <4 x i32>
; CHECK-NEXT: sext <4 x i32> [[OFF32]] to <4 x i64>
define <4 x i32> @sext_offsets(ptr %p, <4 x i32> %i, <4 x i32> %m) {
  %o = sext <4 x i32> %i to <4 x i64>
  %g = call <4 x i32> @__pseudo_gather_factored_base_offsets64_i32(ptr %p, <4 x i64> %o, i32 4, <4 x i64> zeroinitializer, <4 x i32> %m)
  ret <4 x i32> %g
}
