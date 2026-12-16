; LowerPointerVectors turns the operations on vectors of pointers into the
; same operations on pointer-sized integers, as Xe needs before SPIR-V: a GEP
; becomes the integer of its base plus its byte offsets, an address space
; cast is done lane by lane, and loads, stores, selects, phis, comparisons
; and shuffles work on the integers. A select of vectors of pointer-sized
; integers gets a condition with a lane per value, as SPIR-V needs.
;
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=lower-pointer-vectors %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"

%S = type { i32, [8 x float] }

@g = global [4 x float] zeroinitializer

; A GEP over a struct member and an array: base + 4 + sext(i) * 4.
; CHECK-LABEL: define <4 x i64> @gep(
; CHECK:      [[X:%.*]] = sext <4 x i32> %i to <4 x i64>
; CHECK-NEXT: [[M:%.*]] = mul <4 x i64> [[X]], splat (i64 4)
; CHECK-NEXT: [[O:%.*]] = add <4 x i64> [[M]], splat (i64 4)
; CHECK-NEXT: [[B:%.*]] = ptrtoint ptr %p to i64
; CHECK:      [[S:%.*]] = shufflevector <4 x i64> {{.*}}, <4 x i64> poison, <4 x i32> zeroinitializer
; CHECK-NEXT: [[A:%.*]] = add <4 x i64> [[S]], [[O]]
; CHECK-NEXT: ret <4 x i64> [[A]]
define <4 x i64> @gep(ptr %p, <4 x i32> %i) {
  %q = getelementptr %S, ptr %p, i64 0, i32 1, <4 x i32> %i
  %r = ptrtoint <4 x ptr> %q to <4 x i64>
  ret <4 x i64> %r
}

; A GEP of a vector of pointers loaded from memory, stored back.
; CHECK-LABEL: define void @load_store(
; CHECK:      [[L:%.*]] = load <4 x i64>, ptr %a, align 32
; CHECK-NEXT: [[A:%.*]] = add <4 x i64> [[L]], splat (i64 8)
; CHECK-NEXT: store <4 x i64> [[A]], ptr %a, align 32
; CHECK-NEXT: ret void
define void @load_store(ptr %a) {
  %v = load <4 x ptr>, ptr %a, align 32
  %w = getelementptr i8, <4 x ptr> %v, i64 8
  store <4 x ptr> %w, ptr %a, align 32
  ret void
}

; A phi whose value comes back from the loop: no ptrtoint of an inttoptr is
; left.
; CHECK-LABEL: define <4 x i1> @loop(
; CHECK:      %v = phi <4 x i64>
; CHECK-NOT:  inttoptr
; CHECK:      icmp eq <4 x i64>
; CHECK-NOT:  inttoptr
; CHECK:      {{^}}}
define <4 x i1> @loop(<4 x ptr> %start, <4 x ptr> %end, i32 %n) {
entry:
  br label %body

body:
  %v = phi <4 x ptr> [ %start, %entry ], [ %next, %body ]
  %k = phi i32 [ 0, %entry ], [ %k1, %body ]
  %next = getelementptr float, <4 x ptr> %v, i64 1
  %k1 = add i32 %k, 1
  %done = icmp eq i32 %k1, %n
  br i1 %done, label %exit, label %body

exit:
  %eq = icmp eq <4 x ptr> %next, %end
  ret <4 x i1> %eq
}

; A select of vectors of pointers.
; CHECK-LABEL: define <4 x i64> @choose(
; CHECK:      select <4 x i1> %c, <4 x i64> %{{.*}}, <4 x i64> %{{.*}}
; CHECK-NOT:  <4 x ptr>
; CHECK:      ret <4 x i64>
define <4 x i64> @choose(<4 x i1> %c, ptr %a, ptr %b, <4 x i64> %i) {
  %p = getelementptr i8, ptr %a, <4 x i64> %i
  %q = getelementptr i8, ptr %b, <4 x i64> %i
  %s = select <4 x i1> %c, <4 x ptr> %p, <4 x ptr> %q
  %r = ptrtoint <4 x ptr> %s to <4 x i64>
  ret <4 x i64> %r
}

; A scalar condition is splat to the lanes, as SPIR-V needs.
; CHECK-LABEL: define <4 x i64> @choose_scalar(
; CHECK:      [[I:%.*]] = insertelement <4 x i1> poison, i1 %c, i64 0
; CHECK-NEXT: [[C:%.*]] = shufflevector <4 x i1> [[I]], <4 x i1> poison, <4 x i32> zeroinitializer
; CHECK:      select <4 x i1> [[C]], <4 x i64> %{{.*}}, <4 x i64> %{{.*}}
; CHECK-NOT:  <4 x ptr>
; CHECK:      ret <4 x i64>
define <4 x i64> @choose_scalar(i1 %c, ptr %a, ptr %b, <4 x i64> %i) {
  %p = getelementptr i8, ptr %a, <4 x i64> %i
  %q = getelementptr i8, ptr %b, <4 x i64> %i
  %s = select i1 %c, <4 x ptr> %p, <4 x ptr> %q
  %r = ptrtoint <4 x ptr> %s to <4 x i64>
  ret <4 x i64> %r
}

; A select of pointer-sized integers that InstCombine made of a select of
; pointers gets its scalar condition splat too; other selects keep theirs.
; CHECK-LABEL: define <4 x i64> @choose_scalar_int(
; CHECK:      [[I:%.*]] = insertelement <4 x i1> poison, i1 %c, i64 0
; CHECK-NEXT: [[C:%.*]] = shufflevector <4 x i1> [[I]], <4 x i1> poison, <4 x i32> zeroinitializer
; CHECK-NEXT: %s = select <4 x i1> [[C]], <4 x i64> %p, <4 x i64> %q
; CHECK-NEXT: ret <4 x i64> %s
define <4 x i64> @choose_scalar_int(i1 %c, <4 x i64> %p, <4 x i64> %q) {
  %s = select i1 %c, <4 x i64> %p, <4 x i64> %q
  ret <4 x i64> %s
}

; CHECK-LABEL: define <4 x i32> @choose_scalar_narrow(
; CHECK-NEXT: %s = select i1 %c, <4 x i32> %p, <4 x i32> %q
define <4 x i32> @choose_scalar_narrow(i1 %c, <4 x i32> %p, <4 x i32> %q) {
  %s = select i1 %c, <4 x i32> %p, <4 x i32> %q
  ret <4 x i32> %s
}

; An address space cast is done lane by lane: the address may change between
; the spaces.
; CHECK-LABEL: define <4 x i64> @cast(
; CHECK-COUNT-4: addrspacecast ptr addrspace(1) %{{.*}} to ptr
; CHECK-NOT:  addrspacecast <4 x
; CHECK:      ret <4 x i64>
define <4 x i64> @cast(<4 x ptr addrspace(1)> %p) {
  %q = addrspacecast <4 x ptr addrspace(1)> %p to <4 x ptr>
  %r = ptrtoint <4 x ptr> %q to <4 x i64>
  ret <4 x i64> %r
}

; A constant vector GEP becomes the integers of its lanes.
; CHECK-LABEL: define void @constant(
; CHECK:      store <4 x i64> <i64 ptrtoint (ptr @g to i64), i64 ptrtoint (ptr getelementptr (float, ptr @g, i64 1) to i64),
; CHECK-NOT:  <4 x ptr>
; CHECK:      ret void
define void @constant(ptr %a) {
  store <4 x ptr> getelementptr (float, ptr @g, <4 x i64> <i64 0, i64 1, i64 2, i64 3>), ptr %a, align 32
  ret void
}

; An inttoptr to a vector of pointers that nothing uses, as an earlier pass
; leaves the address of a gather it replaced at -O0, is erased with the
; integers it converts.
; CHECK-LABEL: define void @dead(
; CHECK-NEXT: ret void
define void @dead(i64 %p) {
  %s = insertelement <4 x i64> poison, i64 %p, i64 0
  %b = shufflevector <4 x i64> %s, <4 x i64> poison, <4 x i32> zeroinitializer
  %o = add <4 x i64> %b, <i64 0, i64 4, i64 8, i64 12>
  %q = inttoptr <4 x i64> %o to <4 x ptr>
  ret void
}
