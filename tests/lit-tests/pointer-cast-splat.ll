; InstructionSimplify moves ptrtoint and inttoptr across a splat or an insert
; into a poison vector, so that LLVM folds the scalars. Not across an insert
; into an undef vector or a shuffle that takes lanes of an undef vector: the
; rewrite would make those lanes poison. It also compares a vector GEP with
; the splat of its base by the offsets of the GEP.
;
; RUN: %{ispc-opt} --target=avx2-i32x8 --passes=instruction-simplify %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

; CHECK-LABEL: define <4 x i64> @splat(
; CHECK: [[E:%.*]] = ptrtoint ptr %p to i64
; CHECK: [[I:%.*]] = insertelement <4 x i64> poison, i64 [[E]], i64 0
; CHECK: shufflevector <4 x i64> [[I]], <4 x i64> poison, <4 x i32> zeroinitializer
define <4 x i64> @splat(ptr %p) {
  %i = insertelement <4 x ptr> poison, ptr %p, i64 0
  %s = shufflevector <4 x ptr> %i, <4 x ptr> poison, <4 x i32> zeroinitializer
  %c = ptrtoint <4 x ptr> %s to <4 x i64>
  ret <4 x i64> %c
}

; CHECK-LABEL: define i64 @undef_insert(
; CHECK: ptrtoint <2 x ptr> %v to <2 x i64>
define i64 @undef_insert(ptr %p) {
  %v = insertelement <2 x ptr> undef, ptr %p, i32 0
  %i = ptrtoint <2 x ptr> %v to <2 x i64>
  %x = extractelement <2 x i64> %i, i32 1
  ret i64 %x
}

; CHECK-LABEL: define <4 x i64> @undef_shuffle(
; CHECK: ptrtoint <4 x ptr> %s to <4 x i64>
define <4 x i64> @undef_shuffle(<4 x ptr> %v) {
  %s = shufflevector <4 x ptr> %v, <4 x ptr> undef, <4 x i32> <i32 0, i32 4, i32 1, i32 5>
  %c = ptrtoint <4 x ptr> %s to <4 x i64>
  ret <4 x i64> %c
}

; The difference of two splatted pointers is computed on the scalars.
; CHECK-LABEL: define <4 x i64> @diff(
; CHECK: [[D:%.*]] = sub i64 %{{.*}}, %{{.*}}
; CHECK: insertelement <4 x i64> poison, i64 [[D]], i64 0
define <4 x i64> @diff(ptr %p, ptr %q) {
  %ip = insertelement <4 x ptr> poison, ptr %p, i64 0
  %iq = insertelement <4 x ptr> poison, ptr %q, i64 0
  %cp = ptrtoint <4 x ptr> %ip to <4 x i64>
  %cq = ptrtoint <4 x ptr> %iq to <4 x i64>
  %d = sub <4 x i64> %cp, %cq
  ret <4 x i64> %d
}

; Inserts of integers that are not the integers of pointers are left as they
; are.
; CHECK-LABEL: define <4 x i64> @int_inserts(
; CHECK: sub <4 x i64> %ia, %ib
define <4 x i64> @int_inserts(i64 %a, i64 %b) {
  %ia = insertelement <4 x i64> poison, i64 %a, i64 0
  %ib = insertelement <4 x i64> poison, i64 %b, i64 0
  %d = sub <4 x i64> %ia, %ib
  ret <4 x i64> %d
}

; &a[i] == a is the comparison of the offsets of the lanes with zero, in
; either operand order; the order of addresses is not changed.
; CHECK-LABEL: define <4 x i1> @gep_equals_base(
; CHECK: [[X:%.*]] = sext <4 x i32> %i to <4 x i64>
; CHECK: [[O:%.*]] = mul <4 x i64> [[X]], splat (i64 4)
; CHECK: icmp eq <4 x i64> [[O]], zeroinitializer
; CHECK: icmp ne <4 x i64> %{{.*}}, zeroinitializer
; CHECK: icmp slt <4 x ptr> %p, %s
define <4 x i1> @gep_equals_base(ptr %a, <4 x i32> %i) {
  %p = getelementptr [4 x i8], ptr %a, <4 x i32> %i
  %ins = insertelement <4 x ptr> poison, ptr %a, i64 0
  %s = shufflevector <4 x ptr> %ins, <4 x ptr> poison, <4 x i32> zeroinitializer
  %eq = icmp eq <4 x ptr> %p, %s
  %ne = icmp ne <4 x ptr> %s, %p
  %lt = icmp slt <4 x ptr> %p, %s
  %r0 = and <4 x i1> %eq, %ne
  %r = and <4 x i1> %r0, %lt
  ret <4 x i1> %r
}

; A GEP from another pointer is left as it is.
; With a constant offset too.
; CHECK-LABEL: define <4 x i1> @gep_constant(
; CHECK: [[O:%.*]] = mul <4 x i64> %{{.*}}, splat (i64 4)
; CHECK: [[S:%.*]] = add <4 x i64> [[O]], splat (i64 8)
; CHECK: icmp eq <4 x i64> [[S]], zeroinitializer
define <4 x i1> @gep_constant(ptr %a, <4 x i32> %i) {
  %p = getelementptr { i64, [0 x i32] }, ptr %a, i64 0, i32 1, <4 x i32> %i
  %ins = insertelement <4 x ptr> poison, ptr %a, i64 0
  %s = shufflevector <4 x ptr> %ins, <4 x ptr> poison, <4 x i32> zeroinitializer
  %eq = icmp eq <4 x ptr> %p, %s
  ret <4 x i1> %eq
}

; CHECK-LABEL: define <4 x i1> @gep_other_base(
; CHECK: icmp eq <4 x ptr> %p, %s
define <4 x i1> @gep_other_base(ptr %a, ptr %b, <4 x i32> %i) {
  %p = getelementptr [4 x i8], ptr %a, <4 x i32> %i
  %ins = insertelement <4 x ptr> poison, ptr %b, i64 0
  %s = shufflevector <4 x ptr> %ins, <4 x ptr> poison, <4 x i32> zeroinitializer
  %eq = icmp eq <4 x ptr> %p, %s
  ret <4 x i1> %eq
}
