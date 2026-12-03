; LowerVaryingGEPs turns each byte GEP of a vector of pointers that the frontend
; makes into the integer arithmetic of the address: the base as an integer,
; broadcast if it is uniform, plus the byte offsets, then back to pointers.
; Loads, stores, selects, phis, element inserts and extracts, shuffles and
; comparisons of vectors of pointers become the same operations on integers.
; The casts left without uses are deleted. Other GEPs are left alone.
;
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=lower-varying-geps %s -o - | FileCheck %s
; REQUIRES: X86_ENABLED

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"

; A uniform base is broadcast; the GEP that indexes the result further and the
; ptrtoint of the result use the integer sum directly.
; CHECK-LABEL: define <4 x i64> @uniform_base(
; CHECK-NEXT: [[B:%.*]] = ptrtoint ptr %a to i64
; CHECK-NEXT: [[I:%.*]] = insertelement <4 x i64> poison, i64 [[B]], i32 0
; CHECK-NEXT: [[S:%.*]] = shufflevector <4 x i64> [[I]], <4 x i64> poison, <4 x i32> zeroinitializer
; CHECK-NEXT: %p = add <4 x i64> [[S]], %o
; CHECK-NEXT: %q = add <4 x i64> %p, splat (i64 8)
; CHECK-NEXT: ret <4 x i64> %q
define <4 x i64> @uniform_base(ptr %a, <4 x i64> %o) {
  %p = getelementptr i8, ptr %a, <4 x i64> %o
  %q = getelementptr i8, <4 x ptr> %p, <4 x i64> splat (i64 8)
  %r = ptrtoint <4 x ptr> %q to <4 x i64>
  ret <4 x i64> %r
}

; A vector base is converted as a whole.
; CHECK-LABEL: define <4 x ptr> @vector_base(
; CHECK-NEXT: [[B:%.*]] = ptrtoint <4 x ptr> %v to <4 x i64>
; CHECK-NEXT: %p = add <4 x i64> [[B]], %o
; CHECK-NEXT: [[PP:%.*]] = inttoptr <4 x i64> %p to <4 x ptr>
; CHECK-NEXT: ret <4 x ptr> [[PP]]
define <4 x ptr> @vector_base(<4 x ptr> %v, <4 x i64> %o) {
  %p = getelementptr i8, <4 x ptr> %v, <4 x i64> %o
  ret <4 x ptr> %p
}

; Typed GEPs, scalar GEPs and byte GEPs with an index narrower than a pointer
; aren't the frontend's and are kept.
; CHECK-LABEL: define <4 x ptr> @kept(
; CHECK-NEXT: %p = getelementptr float, ptr %a, <4 x i64> %o
; CHECK-NEXT: %s = getelementptr i8, ptr %a, i64 4
; CHECK-NEXT: %q = getelementptr i8, ptr %s, <4 x i32> %n
; CHECK-NEXT: ret <4 x ptr> %q
define <4 x ptr> @kept(ptr %a, <4 x i64> %o, <4 x i32> %n) {
  %p = getelementptr float, ptr %a, <4 x i64> %o
  %s = getelementptr i8, ptr %a, i64 4
  %q = getelementptr i8, ptr %s, <4 x i32> %n
  ret <4 x ptr> %q
}

; The broadcast of a uniform pointer becomes the broadcast of its integer, in
; place, as main makes it.
; CHECK-LABEL: define <4 x i64> @broadcast(
; CHECK-NEXT: [[B:%.*]] = ptrtoint ptr %a to i64
; CHECK-NEXT: %i = insertelement <4 x i64> poison, i64 [[B]], i32 0
; CHECK-NEXT: %s = shufflevector <4 x i64> %i, <4 x i64> poison, <4 x i32> zeroinitializer
; CHECK-NEXT: %p = add <4 x i64> %s, %o
; CHECK-NEXT: ret <4 x i64> %p
define <4 x i64> @broadcast(ptr %a, <4 x i64> %o) {
  %i = insertelement <4 x ptr> poison, ptr %a, i32 0
  %s = shufflevector <4 x ptr> %i, <4 x ptr> poison, <4 x i32> zeroinitializer
  %p = getelementptr i8, <4 x ptr> %s, <4 x i64> %o
  %r = ptrtoint <4 x ptr> %p to <4 x i64>
  ret <4 x i64> %r
}

; An extracted lane is the inttoptr of the extracted integer.
; CHECK-LABEL: define ptr @extract(
; CHECK-NEXT: [[V:%.*]] = ptrtoint <4 x ptr> %v to <4 x i64>
; CHECK-NEXT: %p = add <4 x i64> [[V]], %o
; CHECK-NEXT: %e = extractelement <4 x i64> %p, i32 %l
; CHECK-NEXT: [[E:%.*]] = inttoptr i64 %e to ptr
; CHECK-NEXT: ret ptr [[E]]
define ptr @extract(<4 x ptr> %v, <4 x i64> %o, i32 %l) {
  %p = getelementptr i8, <4 x ptr> %v, <4 x i64> %o
  %e = extractelement <4 x ptr> %p, i32 %l
  ret ptr %e
}

; Loads and stores keep their alignment, volatility and metadata.
; CHECK-LABEL: define void @load_store(
; CHECK-NEXT: %v = load <4 x i64>, ptr %m, align 8, !noundef !0
; CHECK-NEXT: store volatile <4 x i64> %v, ptr %n, align 16
; CHECK-NEXT: ret void
define void @load_store(ptr %m, ptr %n) {
  %v = load <4 x ptr>, ptr %m, align 8, !noundef !0
  store volatile <4 x ptr> %v, ptr %n, align 16
  ret void
}

; CHECK-LABEL: define <4 x i1> @compare(
; CHECK:      %p = add <4 x i64> {{.*}}, %o
; CHECK:      %s = shufflevector <4 x i64>
; CHECK-NEXT: %c = icmp eq <4 x i64> %p, %s
; CHECK-NEXT: ret <4 x i1> %c
define <4 x i1> @compare(ptr %a, <4 x i64> %o) {
  %p = getelementptr i8, ptr %a, <4 x i64> %o
  %i = insertelement <4 x ptr> poison, ptr %a, i32 0
  %s = shufflevector <4 x ptr> %i, <4 x ptr> poison, <4 x i32> zeroinitializer
  %c = icmp eq <4 x ptr> %p, %s
  ret <4 x i1> %c
}

; CHECK-LABEL: define <4 x ptr> @select(
; CHECK:      %p = add <4 x i64> {{.*}}, %o1
; CHECK:      %q = add <4 x i64> {{.*}}, %o2
; CHECK-NEXT: %s = select <4 x i1> %c, <4 x i64> %p, <4 x i64> %q
; CHECK-NEXT: [[R:%.*]] = inttoptr <4 x i64> %s to <4 x ptr>
; CHECK-NEXT: ret <4 x ptr> [[R]]
define <4 x ptr> @select(<4 x i1> %c, ptr %a, <4 x i64> %o1, <4 x i64> %o2) {
  %p = getelementptr i8, ptr %a, <4 x i64> %o1
  %q = getelementptr i8, ptr %a, <4 x i64> %o2
  %s = select <4 x i1> %c, <4 x ptr> %p, <4 x ptr> %q
  ret <4 x ptr> %s
}

; The integer of an incoming value is made at the end of its block, once for
; a block that comes in twice.
; CHECK-LABEL: define <4 x ptr> @phi(
; CHECK:      entry:
; CHECK-NEXT: [[V:%.*]] = ptrtoint <4 x ptr> %v to <4 x i64>
; CHECK:      then:
; CHECK:      %p = add <4 x i64> {{.*}}, %o
; CHECK:      done:
; CHECK-NEXT: %r = phi <4 x i64> [ %p, %then ], [ %p, %then ], [ [[V]], %entry ]
; CHECK-NEXT: [[RP:%.*]] = inttoptr <4 x i64> %r to <4 x ptr>
; CHECK-NEXT: ret <4 x ptr> [[RP]]
define <4 x ptr> @phi(i1 %c, ptr %a, <4 x i64> %o, <4 x ptr> %v) {
entry:
  br i1 %c, label %then, label %done
then:
  %p = getelementptr i8, ptr %a, <4 x i64> %o
  br i1 %c, label %done, label %done
done:
  %r = phi <4 x ptr> [ %p, %then ], [ %p, %then ], [ %v, %entry ]
  ret <4 x ptr> %r
}

; A ptrtoint of an inttoptr is folded only between pointer-width integers; the
; casts of a wider integer truncate it and extend it again.
; CHECK-LABEL: define <4 x i128> @wide_cast(
; CHECK-NEXT: [[P:%.*]] = inttoptr <4 x i128> %x to <4 x ptr>
; CHECK-NEXT: [[I:%.*]] = ptrtoint <4 x ptr> [[P]] to <4 x i128>
; CHECK-NEXT: ret <4 x i128> [[I]]
define <4 x i128> @wide_cast(<4 x i128> %x) {
  %p = inttoptr <4 x i128> %x to <4 x ptr>
  %i = ptrtoint <4 x ptr> %p to <4 x i128>
  ret <4 x i128> %i
}

; A phi with the result of an invoke coming in is kept: the integer can't be
; made before the invoke that defines it.
; CHECK-LABEL: define <4 x ptr> @invoke_phi(
; CHECK: %p = phi <4 x ptr> [ %r, %call ], [ %v, %entry ]
declare <4 x ptr> @g()
declare i32 @__gxx_personality_v0(...)
define <4 x ptr> @invoke_phi(i1 %c, <4 x ptr> %v) personality ptr @__gxx_personality_v0 {
entry:
  br i1 %c, label %call, label %done
call:
  %r = invoke <4 x ptr> @g() to label %done unwind label %lp
lp:
  %l = landingpad { ptr, i32 } cleanup
  resume { ptr, i32 } %l
done:
  %p = phi <4 x ptr> [ %r, %call ], [ %v, %entry ]
  ret <4 x ptr> %p
}

; A phi in a block that holds only a catchswitch is kept: there is no place
; for the inttoptr after it.
; CHECK-LABEL: define void @catchswitch_phi(
; CHECK: %p = phi <4 x ptr> [ %v, %entry ]
declare i32 @__CxxFrameHandler3(...)
declare void @h()
declare void @use(<4 x ptr>)
define void @catchswitch_phi(<4 x ptr> %v) personality ptr @__CxxFrameHandler3 {
entry:
  invoke void @h() to label %done unwind label %dispatch
dispatch:
  %p = phi <4 x ptr> [ %v, %entry ]
  %cs = catchswitch within none [label %handler] unwind to caller
handler:
  %cp = catchpad within %cs [ptr null, i32 64, ptr null]
  call void @use(<4 x ptr> %p) [ "funclet"(token %cp) ]
  catchret from %cp to label %done
done:
  ret void
}

; A phi with a catchswitch block coming in is kept: the integer can't be made
; before the catchswitch, which must be the first instruction of its block.
; CHECK-LABEL: define void @catchswitch_incoming(
; CHECK:      dispatch:
; CHECK-NEXT: %cs = catchswitch
; CHECK:      %p = phi <4 x ptr> [ %v, %dispatch ]
define void @catchswitch_incoming(<4 x ptr> %v) personality ptr @__CxxFrameHandler3 {
entry:
  invoke void @h() to label %done unwind label %dispatch
dispatch:
  %cs = catchswitch within none [label %handler] unwind to caller
handler:
  %p = phi <4 x ptr> [ %v, %dispatch ]
  %cp = catchpad within %cs [ptr null, i32 64, ptr null]
  call void @use(<4 x ptr> %p) [ "funclet"(token %cp) ]
  catchret from %cp to label %done
done:
  ret void
}

; A phi that an EH pad uses, like cleanuppad, is kept: the pad comes before
; the place of the inttoptr.
; CHECK-LABEL: define void @cleanuppad_phi(
; CHECK:      %p = phi <4 x ptr> [ %v, %entry ]
; CHECK-NEXT: %c = cleanuppad within none [<4 x ptr> %p]
define void @cleanuppad_phi(<4 x ptr> %v) personality ptr @__CxxFrameHandler3 {
entry:
  invoke void @h() to label %exit unwind label %cleanup
cleanup:
  %p = phi <4 x ptr> [ %v, %entry ]
  %c = cleanuppad within none [ <4 x ptr> %p ]
  cleanupret from %c unwind to caller
exit:
  ret void
}

!0 = !{}
