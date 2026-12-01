; The decoder of varying addresses (AddressDecoder.h) on hand-written pointer
; IR: the base, the object, the origin, one term per variable GEP index and
; the constant byte offsets of the lanes, for every element type spelling and
; GEP shape that LLVM 20 to trunk produce.
;
; RUN: %{ispc-opt} --target=avx2-i32x4 --passes=print-memory-access %s -o /dev/null 2>&1 | FileCheck %s
; REQUIRES: X86_ENABLED

; The data layout of the x86 targets: address space 271 has 32-bit pointers.
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"

%S = type { float, i32, float }

@g = global [64 x float] zeroinitializer
@h = global [64 x float] zeroinitializer
@g1 = addrspace(1) global [64 x float] zeroinitializer
@g271 = addrspace(271) global [64 x float] zeroinitializer
@g272 = addrspace(272) global [64 x float] zeroinitializer
@ext = external global [64 x float]
@gf271 = addrspace(271) global float 1.0
$gany = comdat any
@gany = global [2 x float] zeroinitializer, comdat
$gsame = comdat samesize
@gsame = global [2 x float] zeroinitializer, comdat
@gmember = global [2 x float] zeroinitializer, comdat($gsame)
$gnodedup = comdat nodeduplicate
@gnodedup = internal global [4 x i32] zeroinitializer, comdat
@gnodedupmember = global [2 x float] zeroinitializer, comdat($gnodedup)

declare <4 x float> @__pseudo_gather64_float(<4 x i64>, <4 x i32>)
declare <4 x float> @__pseudo_gather32_float(<4 x i32>, <4 x i32>)
declare <4 x ptr> @make_ptrs()
declare ptr @id(ptr returned)

; The index under its extension, with the element size as the coefficient.
; CHECK-LABEL: memory accesses of @typed_float:
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root
; CHECK-NEXT:   term: sext <4 x i32> %i * 4
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
define <4 x float> @typed_float(ptr %a, <4 x i32> %x, <4 x i32> %m) {
  %i = add nsw <4 x i32> %x, splat (i32 1)
  %e = sext <4 x i32> %i to <4 x i64>
  %p = getelementptr float, ptr %a, <4 x i64> %e
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  ret <4 x float> %v
}

; LLVM 23 and later spell the element type as bytes.
; CHECK-LABEL: memory accesses of @typed_bytes:
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root
; CHECK-NEXT:   term: zext nneg <4 x i32> %x * 4
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
define <4 x float> @typed_bytes(ptr %a, <4 x i32> %x, <4 x i32> %m) {
  %e = zext nneg <4 x i32> %x to <4 x i64>
  %p = getelementptr [4 x i8], ptr %a, <4 x i64> %e
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  ret <4 x float> %v
}

; LLVM 20 and 21 keep a member access in a multi-index GEP; later versions
; split it into a byte GEP. Both give the struct size and the member offset.
; CHECK-LABEL: memory accesses of @struct_member:
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root
; CHECK-NEXT:   term: zext <4 x i32> %x * 12
; CHECK-NEXT:   lanes: 8 8 8 8 (i64)
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root
; CHECK-NEXT:   term: zext <4 x i32> %x * 12
; CHECK-NEXT:   lanes: 8 8 8 8 (i64)
define <4 x float> @struct_member(ptr %a, <4 x i32> %x, <4 x i32> %m) {
  %e = zext <4 x i32> %x to <4 x i64>
  %p = getelementptr %S, ptr %a, <4 x i64> %e, i32 2
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %q0 = getelementptr [12 x i8], ptr %a, <4 x i64> %e
  %q = getelementptr i8, <4 x ptr> %q0, i64 8
  %bd = ptrtoint <4 x ptr> %q to <4 x i64>
  %w = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %r = fadd <4 x float> %v, %w
  ret <4 x float> %r
}

; A scalar GEP by a uniform index, then lane constants: the frontend's split
; of u + C. The uniform part is the scalar base.
; CHECK-LABEL: memory accesses of @uniform_then_lanes:
; CHECK:      address: uniform base ptr %p0 (scalar, gep), based on root
; CHECK-NEXT:   lanes: 0 4 8 12 (i64)
define <4 x float> @uniform_then_lanes(ptr %a, i64 %u, <4 x i32> %m) {
  %p0 = getelementptr float, ptr %a, i64 %u
  %p = getelementptr float, ptr %p0, <4 x i64> <i64 0, i64 1, i64 2, i64 3>
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  ret <4 x float> %v
}

; A splat index vector is uniform too, and a splat of a scalar pointer is the
; uniform base.
; CHECK-LABEL: memory accesses of @splats:
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root
; CHECK-NEXT:   term: uniform sext i32 %u * 4
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
define <4 x float> @splats(ptr %a, i32 %u, <4 x i32> %m) {
  %s = insertelement <4 x ptr> poison, ptr %a, i32 0
  %as = shufflevector <4 x ptr> %s, <4 x ptr> poison, <4 x i32> zeroinitializer
  %ue = sext i32 %u to i64
  %t = insertelement <4 x i64> poison, i64 %ue, i32 0
  %us = shufflevector <4 x i64> %t, <4 x i64> poison, <4 x i32> zeroinitializer
  %p = getelementptr float, <4 x ptr> %as, <4 x i64> %us
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  ret <4 x float> %v
}

; In a byte GEP, a multiply or shift by a constant at the index width is the
; coefficient, and adds and subtracts at the index width are split exactly.
; Nothing is looked through an extension.
; CHECK-LABEL: memory accesses of @byte_arithmetic:
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root
; CHECK-NEXT:   term: sext <4 x i32> %x * 12
; CHECK-NEXT:   term: zext nneg <4 x i32> %y * -4
; CHECK-NEXT:   lanes: 36 36 36 36 (i64)
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root
; CHECK-NEXT:   term: sext <4 x i32> %xs * 4
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
define <4 x float> @byte_arithmetic(ptr %a, <4 x i32> %x, <4 x i32> %y, <4 x i32> %m) {
  %xe = sext <4 x i32> %x to <4 x i64>
  %ye = zext nneg <4 x i32> %y to <4 x i64>
  %o0 = mul <4 x i64> %xe, splat (i64 12)
  %o1 = shl <4 x i64> %ye, splat (i64 2)
  %o2 = add <4 x i64> %o0, splat (i64 36)
  %o = sub <4 x i64> %o2, %o1
  %p = getelementptr i8, ptr %a, <4 x i64> %o
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %xs = add <4 x i32> %x, splat (i32 1)
  %xse = sext <4 x i32> %xs to <4 x i64>
  %q = getelementptr float, ptr %a, <4 x i64> %xse
  %bd = ptrtoint <4 x ptr> %q to <4 x i64>
  %w = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %r = fadd <4 x float> %v, %w
  ret <4 x float> %r
}

; A GEP sign extends an index narrower than the index width.
; CHECK-LABEL: memory accesses of @narrow_index:
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root
; CHECK-NEXT:   term: sext <4 x i32> %x * 4
define <4 x float> @narrow_index(ptr %a, <4 x i32> %x, <4 x i32> %m) {
  %p = getelementptr float, ptr %a, <4 x i32> %x
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  ret <4 x float> %v
}

; Per-lane pointers have no common base, whatever they are indexed with.
; CHECK-LABEL: memory accesses of @per_lane:
; CHECK:      address: per-lane base <4 x ptr> %q (argument, gep)
; CHECK-NEXT:   term: sext <4 x i32> %x * 4
; CHECK:      address: per-lane base <4 x ptr> %l (load)
; CHECK:      address: per-lane base <4 x ptr> %s (phi/select)
; CHECK:      address: per-lane base <4 x ptr> %c (call)
define <4 x float> @per_lane(<4 x ptr> %q, ptr %pp, <4 x i1> %b, <4 x i32> %x, <4 x i32> %m) {
  %e = sext <4 x i32> %x to <4 x i64>
  %p = getelementptr float, <4 x ptr> %q, <4 x i64> %e
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %l = load <4 x ptr>, ptr %pp
  %ld = ptrtoint <4 x ptr> %l to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ld, <4 x i32> %m)
  %s = select <4 x i1> %b, <4 x ptr> %q, <4 x ptr> %l
  %sd = ptrtoint <4 x ptr> %s to <4 x i64>
  %v2 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %sd, <4 x i32> %m)
  %c = call <4 x ptr> @make_ptrs()
  %cd = ptrtoint <4 x ptr> %c to <4 x i64>
  %v3 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %cd, <4 x i32> %m)
  %r0 = fadd <4 x float> %v0, %v1
  %r1 = fadd <4 x float> %v2, %v3
  %r = fadd <4 x float> %r0, %r1
  ret <4 x float> %r
}

; A pointer built from an integer is left to the integer recovery.
; CHECK-LABEL: memory accesses of @from_integer:
; CHECK:      address: integer base <4 x ptr> %q (inttoptr, gep)
; CHECK-NEXT:   term: sext <4 x i32> %x * 4
define <4 x float> @from_integer(<4 x i64> %n, <4 x i32> %x, <4 x i32> %m) {
  %q = inttoptr <4 x i64> %n to <4 x ptr>
  %e = sext <4 x i32> %x to <4 x i64>
  %p = getelementptr float, <4 x ptr> %q, <4 x i64> %e
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  ret <4 x float> %v
}

; Constant addresses into one global, as a constant vector of GEPs or as a
; vector GEP constant expression, and into a stack object; constants into two
; globals have no common base.
; CHECK-LABEL: memory accesses of @objects:
; CHECK:      address: uniform base ptr @g (scalar, gep), based on root, object of 256 bytes
; CHECK-NEXT:   lanes: 4 8 12 16 (i64)
; CHECK:      address: uniform base ptr @g (scalar, gep), based on root, object of 256 bytes
; CHECK-NEXT:   lanes: 0 4 8 12 (i64)
; CHECK:      address: uniform base ptr %buf (scalar, gep), based on root, object of 64 bytes
; CHECK-NEXT:   term: sext <4 x i32> %x * 4
; CHECK:      address: per-lane base <4 x ptr> <ptr @g, ptr @h, ptr @g, ptr @h> (other)
; CHECK:      address: uniform base ptr getelementptr (i8, ptr @g, i64 12) (scalar, gep), based on root, object of 256 bytes at offset 12
; CHECK-NEXT:   lanes: 0 4 8 12 (i64)
define <4 x float> @objects(<4 x i32> %x, <4 x i32> %m) {
  %ad = ptrtoint <4 x ptr> <ptr getelementptr (i8, ptr @g, i64 4), ptr getelementptr (i8, ptr @g, i64 8), ptr getelementptr (i8, ptr @g, i64 12), ptr getelementptr (i8, ptr @g, i64 16)> to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %bd = ptrtoint <4 x ptr> getelementptr (float, ptr @g, <4 x i64> <i64 0, i64 1, i64 2, i64 3>) to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %buf = alloca [16 x i32]
  %p = getelementptr i32, ptr %buf, <4 x i32> %x
  %cd = ptrtoint <4 x ptr> %p to <4 x i64>
  %v2 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %cd, <4 x i32> %m)
  %dd = ptrtoint <4 x ptr> <ptr @g, ptr @h, ptr @g, ptr @h> to <4 x i64>
  %v3 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %dd, <4 x i32> %m)
  %q = getelementptr i8, ptr getelementptr (i8, ptr @g, i64 12), <4 x i64> <i64 0, i64 4, i64 8, i64 12>
  %ed = ptrtoint <4 x ptr> %q to <4 x i64>
  %v4 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ed, <4 x i32> %m)
  %r0 = fadd <4 x float> %v0, %v1
  %r1 = fadd <4 x float> %v2, %v3
  %r2 = fadd <4 x float> %r0, %r1
  %r = fadd <4 x float> %r2, %v4
  ret <4 x float> %r
}

; An address space cast is looked through. A poison index lane, or integer
; addresses truncated from the pointers, are not decoded.
; CHECK-LABEL: memory accesses of @not_decoded:
; CHECK:      address: uniform base ptr addrspace(1) %a (scalar, gep), based on root
; CHECK-NEXT:   term: sext <4 x i32> %x * 4
; CHECK:      address: unknown
; CHECK-NOT:  address:
; CHECK-LABEL: memory accesses of @constant_cast:
define <4 x float> @not_decoded(ptr addrspace(1) %a, ptr %b, <4 x i32> %x, <4 x i32> %m) {
  %p1 = getelementptr float, ptr addrspace(1) %a, <4 x i32> %x
  %p = addrspacecast <4 x ptr addrspace(1)> %p1 to <4 x ptr>
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %q = getelementptr float, ptr %b, <4 x i64> <i64 0, i64 poison, i64 2, i64 3>
  %bd = ptrtoint <4 x ptr> %q to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %cd = ptrtoint <4 x ptr> %q to <4 x i32>
  %v2 = call <4 x float> @__pseudo_gather32_float(<4 x i32> %cd, <4 x i32> %m)
  %r0 = fadd <4 x float> %v0, %v1
  %r = fadd <4 x float> %r0, %v2
  ret <4 x float> %r
}

; The constant offsets of a lane are taken only through casts that keep the
; bits of the pointer. A cast from the 32-bit address space 271 zero extends
; it, so null - 4 becomes 0xFFFFFFFC, not -4: each lane stops at its cast and
; is its own base, also when the cast ends a chain of casts that starts in a
; 64-bit space. A cast from addrspace(1) is a no-op on x86 and is looked
; through.
; CHECK:      address: per-lane base <4 x ptr> <ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) null, i32 -4) to ptr),
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
; CHECK:      address: per-lane base <4 x ptr> <ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) addrspacecast (ptr getelementptr (i8, ptr null, i64 1) to ptr addrspace(271)), i32 -5) to ptr),
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
; CHECK:      address: uniform base ptr addrspace(1) @g1 (scalar, gep), based on root, object of 256 bytes
; CHECK-NEXT:   lanes: 4 8 12 16 (i64)
define <4 x float> @constant_cast(<4 x i32> %m) {
  %ad = ptrtoint <4 x ptr> <
    ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) null, i32 -4) to ptr),
    ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) null, i32 -8) to ptr),
    ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) null, i32 1) to ptr),
    ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) null, i32 2) to ptr)
  > to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %cd = ptrtoint <4 x ptr> <
    ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) addrspacecast (ptr getelementptr (i8, ptr null, i64 1) to ptr addrspace(271)), i32 -5) to ptr),
    ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) addrspacecast (ptr getelementptr (i8, ptr null, i64 1) to ptr addrspace(271)), i32 -9) to ptr),
    ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) addrspacecast (ptr getelementptr (i8, ptr null, i64 1) to ptr addrspace(271)), i32 0) to ptr),
    ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) addrspacecast (ptr getelementptr (i8, ptr null, i64 1) to ptr addrspace(271)), i32 1) to ptr)
  > to <4 x i64>
  %v2 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %cd, <4 x i32> %m)
  %bd = ptrtoint <4 x ptr> <
    ptr addrspacecast (ptr addrspace(1) getelementptr (i8, ptr addrspace(1) @g1, i64 4) to ptr),
    ptr addrspacecast (ptr addrspace(1) getelementptr (i8, ptr addrspace(1) @g1, i64 8) to ptr),
    ptr addrspacecast (ptr addrspace(1) getelementptr (i8, ptr addrspace(1) @g1, i64 12) to ptr),
    ptr addrspacecast (ptr addrspace(1) getelementptr (i8, ptr addrspace(1) @g1, i64 16) to ptr)
  > to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %r0 = fadd <4 x float> %v0, %v2
  %r = fadd <4 x float> %r0, %v1
  ret <4 x float> %r
}

; The object facts. A uniform root cast from address space 271 gets no size:
; two steps of -2^31 there wrap to the start of @g271, which the 64-bit strip
; would take for -2^32. The cast from 272 to the default space has the same
; widths but is not a no-op on x86 (272 is above 255), so it isn't looked
; through. An external declaration only bounds the size from below.
; CHECK-LABEL: memory accesses of @object_facts:
; CHECK:      address: uniform base ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) getelementptr (i8, ptr addrspace(271) @g271, i32 -2147483648), i32 -2147483648) to ptr) (scalar, gep), based on root{{$}}
; CHECK:      address: per-lane base
; CHECK:      address: uniform base ptr @ext (scalar, gep), based on root{{$}}
define <4 x float> @object_facts(<4 x i32> %x, <4 x i32> %m) {
  %p = getelementptr float, ptr addrspacecast (ptr addrspace(271) getelementptr (i8, ptr addrspace(271) getelementptr (i8, ptr addrspace(271) @g271, i32 -2147483648), i32 -2147483648) to ptr), <4 x i32> %x
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %q1 = getelementptr float, ptr addrspace(272) @g272, <4 x i32> %x
  %q = addrspacecast <4 x ptr addrspace(272)> %q1 to <4 x ptr>
  %bd = ptrtoint <4 x ptr> %q to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %r1 = getelementptr float, ptr @ext, <4 x i32> %x
  %cd = ptrtoint <4 x ptr> %r1 to <4 x i64>
  %v2 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %cd, <4 x i32> %m)
  %r0 = fadd <4 x float> %v0, %v1
  %r = fadd <4 x float> %r0, %v2
  ret <4 x float> %r
}

; The walk of constant offsets stops at a call, also one with a returned
; argument: under it, two steps of -2^31 in address space 271 wrap to @gf271,
; but would be -2^32 at 64 bits. A definition in a COMDAT that the linker may
; take from another module has no exact size, unless the COMDAT requires the
; same size; constant GEP lanes are computed by GEPs from their base.
; CHECK-LABEL: memory accesses of @strip_limits:
; CHECK:      address: uniform base ptr %r (scalar, gep), based on root{{$}}
; CHECK:      address: uniform base ptr @gany (scalar, gep), based on root{{$}}
; CHECK-NEXT:   lanes: 0 4 0 4 (i64)
; CHECK:      address: uniform base ptr @gsame (scalar, gep), based on root, object of 8 bytes
; CHECK-NEXT:   lanes: 0 4 0 4 (i64)
define <4 x float> @strip_limits(<4 x i32> %m) {
  %x = getelementptr i8, ptr addrspace(271) @gf271, i32 -2147483648
  %y = getelementptr i8, ptr addrspace(271) %x, i32 -2147483648
  %c = addrspacecast ptr addrspace(271) %y to ptr
  %r = call ptr @id(ptr %c)
  %p = getelementptr i8, ptr %r, <4 x i64> zeroinitializer
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %bd = ptrtoint <4 x ptr> <ptr @gany, ptr getelementptr (i8, ptr @gany, i64 4), ptr @gany, ptr getelementptr (i8, ptr @gany, i64 4)> to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %cd = ptrtoint <4 x ptr> <ptr @gsame, ptr getelementptr (i8, ptr @gsame, i64 4), ptr @gsame, ptr getelementptr (i8, ptr @gsame, i64 4)> to <4 x i64>
  %v2 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %cd, <4 x i32> %m)
  %r0 = fadd <4 x float> %v0, %v1
  %r1 = fadd <4 x float> %r0, %v2
  ret <4 x float> %r1
}

; A GEP of itself in an unreachable block ends the walk within its budget.
; CHECK-LABEL: memory accesses of @gep_cycle:
; CHECK:      address: uniform base ptr %r (scalar, gep), based on root{{$}}
define <4 x float> @gep_cycle(<4 x i32> %m) {
  ret <4 x float> zeroinitializer
dead:
  %r = getelementptr i8, ptr %r, i64 0
  %p = getelementptr i8, ptr %r, <4 x i64> zeroinitializer
  %a = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %a, <4 x i32> %m)
  ret <4 x float> %v
}

; A member of a samesize COMDAT that isn't its leader comes with whatever
; leader the linker takes, so its size isn't exact either.
; CHECK-LABEL: memory accesses of @comdat_member:
; CHECK:      address: uniform base ptr @gmember (scalar, gep), based on root{{$}}
; CHECK-NEXT:   lanes: 0 4 0 4 (i64)
define <4 x float> @comdat_member(<4 x i32> %m) {
  %a = ptrtoint <4 x ptr> <ptr @gmember, ptr getelementptr (i8, ptr @gmember, i64 4), ptr @gmember, ptr getelementptr (i8, ptr @gmember, i64 4)> to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %a, <4 x i32> %m)
  ret <4 x float> %v
}

; A nodeduplicate COMDAT keeps every member as it is: the leader, here an
; internal global, and another member both have an exact size.
; CHECK-LABEL: memory accesses of @comdat_nodeduplicate:
; CHECK:      address: uniform base ptr @gnodedup (scalar, gep), based on root, object of 16 bytes{{$}}
; CHECK-NEXT:   lanes: 0 4 0 4 (i64)
; CHECK:      address: uniform base ptr @gnodedupmember (scalar, gep), based on root, object of 8 bytes{{$}}
; CHECK-NEXT:   lanes: 0 4 0 4 (i64)
define <4 x float> @comdat_nodeduplicate(<4 x i32> %m) {
  %a = ptrtoint <4 x ptr> <ptr @gnodedup, ptr getelementptr (i8, ptr @gnodedup, i64 4), ptr @gnodedup, ptr getelementptr (i8, ptr @gnodedup, i64 4)> to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %a, <4 x i32> %m)
  %b = ptrtoint <4 x ptr> <ptr @gnodedupmember, ptr getelementptr (i8, ptr @gnodedupmember, i64 4), ptr @gnodedupmember, ptr getelementptr (i8, ptr @gnodedupmember, i64 4)> to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %b, <4 x i32> %m)
  %r = fadd <4 x float> %v0, %v1
  ret <4 x float> %r
}

; A shuffle with a poison lane in its mask states that lane as poison, as a
; constant with a poison lane does: neither as a GEP index nor as a base is
; it decoded. The full broadcast is a uniform index.
; CHECK-LABEL: memory accesses of @poison_shuffles:
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root{{$}}
; CHECK-NEXT:   term: uniform i64 %u * 1
define <4 x float> @poison_shuffles(ptr %a, i64 %u, <4 x i32> %m) {
  %ins = insertelement <4 x i64> poison, i64 %u, i64 0
  %pidx = shufflevector <4 x i64> %ins, <4 x i64> poison, <4 x i32> <i32 0, i32 poison, i32 0, i32 0>
  %p = getelementptr i8, ptr %a, <4 x i64> %pidx
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %pins = insertelement <4 x ptr> poison, ptr %a, i64 0
  %pbase = shufflevector <4 x ptr> %pins, <4 x ptr> poison, <4 x i32> <i32 0, i32 0, i32 poison, i32 0>
  %bd = ptrtoint <4 x ptr> %pbase to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %fidx = shufflevector <4 x i64> %ins, <4 x i64> poison, <4 x i32> zeroinitializer
  %q = getelementptr i8, ptr %a, <4 x i64> %fidx
  %cd = ptrtoint <4 x ptr> %q to <4 x i64>
  %v2 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %cd, <4 x i32> %m)
  %r0 = fadd <4 x float> %v0, %v1
  %r = fadd <4 x float> %r0, %v2
  ret <4 x float> %r
}

; Undefined lanes: a broadcast of undef is no uniform index, and an index
; with an undefined lane is not decoded even where a zero stride ([0 x i8])
; would make it add nothing: a constant with a poison lane, a broadcast of
; poison, a shuffle with a poison lane in its mask, an add of a constant with
; a poison lane (read as with any other stride), a broadcast of a lane that
; was never inserted, an insert at a poison position (every lane poison) and
; an explicit sext of a constant with a poison lane, as the GEP's own
; extension of it is, at any stride, also to an index narrower than the index
; width (i8 to i32, which the GEP then extends to i64), and a zext of one.
; CHECK-LABEL: memory accesses of @undefined_lanes:
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: unknown
define <4 x float> @undefined_lanes(ptr %a, i64 %u, <4 x i32> %m) {
  %ins = insertelement <4 x i64> poison, i64 undef, i64 0
  %uidx = shufflevector <4 x i64> %ins, <4 x i64> poison, <4 x i32> zeroinitializer
  %p = getelementptr i8, ptr %a, <4 x i64> %uidx
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %q = getelementptr [0 x i8], ptr %a, <4 x i64> <i64 0, i64 poison, i64 2, i64 3>
  %bd = ptrtoint <4 x ptr> %q to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %pins = insertelement <4 x i64> poison, i64 poison, i64 0
  %pidx = shufflevector <4 x i64> %pins, <4 x i64> poison, <4 x i32> zeroinitializer
  %r = getelementptr [0 x i8], ptr %a, <4 x i64> %pidx
  %cd = ptrtoint <4 x ptr> %r to <4 x i64>
  %v2 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %cd, <4 x i32> %m)
  %uins = insertelement <4 x i64> poison, i64 %u, i64 0
  %sidx = shufflevector <4 x i64> %uins, <4 x i64> poison, <4 x i32> <i32 0, i32 poison, i32 0, i32 0>
  %t = getelementptr [0 x i8], ptr %a, <4 x i64> %sidx
  %dd = ptrtoint <4 x ptr> %t to <4 x i64>
  %v3 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %dd, <4 x i32> %m)
  %okidx = shufflevector <4 x i64> %uins, <4 x i64> poison, <4 x i32> zeroinitializer
  %aidx = add <4 x i64> %okidx, <i64 1, i64 poison, i64 1, i64 1>
  %w = getelementptr [0 x i8], ptr %a, <4 x i64> %aidx
  %ed = ptrtoint <4 x ptr> %w to <4 x i64>
  %v4 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ed, <4 x i32> %m)
  %lins = insertelement <4 x i64> poison, i64 %u, i64 1
  %lidx = shufflevector <4 x i64> %lins, <4 x i64> poison, <4 x i32> zeroinitializer
  %y = getelementptr i8, ptr %a, <4 x i64> %lidx
  %fd = ptrtoint <4 x ptr> %y to <4 x i64>
  %v5 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %fd, <4 x i32> %m)
  %x0 = fadd <4 x float> %v0, %v1
  %x1 = fadd <4 x float> %x0, %v2
  %x2 = fadd <4 x float> %x1, %v3
  %pos = insertelement <4 x i64> zeroinitializer, i64 1, i32 poison
  %z = getelementptr [0 x i8], ptr %a, <4 x i64> %pos
  %gd = ptrtoint <4 x ptr> %z to <4 x i64>
  %v6 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %gd, <4 x i32> %m)
  %e = sext <4 x i32> <i32 0, i32 poison, i32 2, i32 3> to <4 x i64>
  %ei = getelementptr i8, ptr %a, <4 x i64> %e
  %hd = ptrtoint <4 x ptr> %ei to <4 x i64>
  %v7 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %hd, <4 x i32> %m)
  %ez = getelementptr [0 x i8], ptr %a, <4 x i64> %e
  %id = ptrtoint <4 x ptr> %ez to <4 x i64>
  %v8 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %id, <4 x i32> %m)
  %x3 = fadd <4 x float> %x2, %v4
  %x4 = fadd <4 x float> %x3, %v5
  %x5 = fadd <4 x float> %x4, %v6
  %n = sext <4 x i8> <i8 0, i8 poison, i8 2, i8 3> to <4 x i32>
  %nz = getelementptr [0 x i8], ptr %a, <4 x i32> %n
  %jd = ptrtoint <4 x ptr> %nz to <4 x i64>
  %v9 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %jd, <4 x i32> %m)
  %zx = zext <4 x i8> <i8 0, i8 poison, i8 2, i8 3> to <4 x i32>
  %zi = getelementptr i8, ptr %a, <4 x i32> %zx
  %kd = ptrtoint <4 x ptr> %zi to <4 x i64>
  %v10 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %kd, <4 x i32> %m)
  %x6 = fadd <4 x float> %x5, %v7
  %x7 = fadd <4 x float> %x6, %v8
  %x8 = fadd <4 x float> %x7, %v9
  %x = fadd <4 x float> %x8, %v10
  ret <4 x float> %x
}

; A lane the walk can't read within its 64 steps counts as undefined, also
; under a zero stride: here lane 0, never inserted, is 65 steps away (the
; shuffle and the 63 inserts of lanes 1 to 63).
; CHECK-LABEL: memory accesses of @lane_budget:
; CHECK:      address: unknown
define <4 x float> @lane_budget(ptr %base, i64 %u, <4 x i32> %m) {
  %c0 = insertelement <64 x i64> poison, i64 %u, i64 1
  %c1 = insertelement <64 x i64> %c0, i64 %u, i64 2
  %c2 = insertelement <64 x i64> %c1, i64 %u, i64 3
  %c3 = insertelement <64 x i64> %c2, i64 %u, i64 4
  %c4 = insertelement <64 x i64> %c3, i64 %u, i64 5
  %c5 = insertelement <64 x i64> %c4, i64 %u, i64 6
  %c6 = insertelement <64 x i64> %c5, i64 %u, i64 7
  %c7 = insertelement <64 x i64> %c6, i64 %u, i64 8
  %c8 = insertelement <64 x i64> %c7, i64 %u, i64 9
  %c9 = insertelement <64 x i64> %c8, i64 %u, i64 10
  %c10 = insertelement <64 x i64> %c9, i64 %u, i64 11
  %c11 = insertelement <64 x i64> %c10, i64 %u, i64 12
  %c12 = insertelement <64 x i64> %c11, i64 %u, i64 13
  %c13 = insertelement <64 x i64> %c12, i64 %u, i64 14
  %c14 = insertelement <64 x i64> %c13, i64 %u, i64 15
  %c15 = insertelement <64 x i64> %c14, i64 %u, i64 16
  %c16 = insertelement <64 x i64> %c15, i64 %u, i64 17
  %c17 = insertelement <64 x i64> %c16, i64 %u, i64 18
  %c18 = insertelement <64 x i64> %c17, i64 %u, i64 19
  %c19 = insertelement <64 x i64> %c18, i64 %u, i64 20
  %c20 = insertelement <64 x i64> %c19, i64 %u, i64 21
  %c21 = insertelement <64 x i64> %c20, i64 %u, i64 22
  %c22 = insertelement <64 x i64> %c21, i64 %u, i64 23
  %c23 = insertelement <64 x i64> %c22, i64 %u, i64 24
  %c24 = insertelement <64 x i64> %c23, i64 %u, i64 25
  %c25 = insertelement <64 x i64> %c24, i64 %u, i64 26
  %c26 = insertelement <64 x i64> %c25, i64 %u, i64 27
  %c27 = insertelement <64 x i64> %c26, i64 %u, i64 28
  %c28 = insertelement <64 x i64> %c27, i64 %u, i64 29
  %c29 = insertelement <64 x i64> %c28, i64 %u, i64 30
  %c30 = insertelement <64 x i64> %c29, i64 %u, i64 31
  %c31 = insertelement <64 x i64> %c30, i64 %u, i64 32
  %c32 = insertelement <64 x i64> %c31, i64 %u, i64 33
  %c33 = insertelement <64 x i64> %c32, i64 %u, i64 34
  %c34 = insertelement <64 x i64> %c33, i64 %u, i64 35
  %c35 = insertelement <64 x i64> %c34, i64 %u, i64 36
  %c36 = insertelement <64 x i64> %c35, i64 %u, i64 37
  %c37 = insertelement <64 x i64> %c36, i64 %u, i64 38
  %c38 = insertelement <64 x i64> %c37, i64 %u, i64 39
  %c39 = insertelement <64 x i64> %c38, i64 %u, i64 40
  %c40 = insertelement <64 x i64> %c39, i64 %u, i64 41
  %c41 = insertelement <64 x i64> %c40, i64 %u, i64 42
  %c42 = insertelement <64 x i64> %c41, i64 %u, i64 43
  %c43 = insertelement <64 x i64> %c42, i64 %u, i64 44
  %c44 = insertelement <64 x i64> %c43, i64 %u, i64 45
  %c45 = insertelement <64 x i64> %c44, i64 %u, i64 46
  %c46 = insertelement <64 x i64> %c45, i64 %u, i64 47
  %c47 = insertelement <64 x i64> %c46, i64 %u, i64 48
  %c48 = insertelement <64 x i64> %c47, i64 %u, i64 49
  %c49 = insertelement <64 x i64> %c48, i64 %u, i64 50
  %c50 = insertelement <64 x i64> %c49, i64 %u, i64 51
  %c51 = insertelement <64 x i64> %c50, i64 %u, i64 52
  %c52 = insertelement <64 x i64> %c51, i64 %u, i64 53
  %c53 = insertelement <64 x i64> %c52, i64 %u, i64 54
  %c54 = insertelement <64 x i64> %c53, i64 %u, i64 55
  %c55 = insertelement <64 x i64> %c54, i64 %u, i64 56
  %c56 = insertelement <64 x i64> %c55, i64 %u, i64 57
  %c57 = insertelement <64 x i64> %c56, i64 %u, i64 58
  %c58 = insertelement <64 x i64> %c57, i64 %u, i64 59
  %c59 = insertelement <64 x i64> %c58, i64 %u, i64 60
  %c60 = insertelement <64 x i64> %c59, i64 %u, i64 61
  %c61 = insertelement <64 x i64> %c60, i64 %u, i64 62
  %c62 = insertelement <64 x i64> %c61, i64 %u, i64 63
  %s = shufflevector <64 x i64> %c62, <64 x i64> poison, <4 x i32> zeroinitializer
  %p = getelementptr [0 x i8], ptr %base, <4 x i64> %s
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  ret <4 x float> %v
}

; A vector whose every lane is one scalar is that scalar however it is
; spelled: a broadcast of lane 2, as of lane 0, and an insertelement chain
; that fills every lane with it; a chain with another value in one lane is a
; varying term.
; CHECK-LABEL: memory accesses of @lane_broadcasts:
; CHECK:      address: uniform base ptr %base (scalar), based on root{{$}}
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
; CHECK:      address: uniform base ptr %base (scalar, gep), based on root{{$}}
; CHECK-NEXT:   term: uniform i64 %u * 4
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
; CHECK:      address: uniform base ptr %base (scalar, gep), based on root{{$}}
; CHECK-NEXT:   term: uniform i64 %u * 4
; CHECK-NEXT:   lanes: 0 0 0 0 (i64)
; CHECK:      address: uniform base ptr %base (scalar, gep), based on root{{$}}
; CHECK-NEXT:   term: <4 x i64> %d3 * 4
define <4 x float> @lane_broadcasts(ptr %base, i64 %u, i64 %w, <4 x i32> %m) {
  %pins = insertelement <4 x ptr> poison, ptr %base, i64 2
  %b = shufflevector <4 x ptr> %pins, <4 x ptr> poison, <4 x i32> <i32 2, i32 2, i32 2, i32 2>
  %ad = ptrtoint <4 x ptr> %b to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %iins = insertelement <4 x i64> poison, i64 %u, i64 2
  %i = shufflevector <4 x i64> %iins, <4 x i64> poison, <4 x i32> <i32 2, i32 2, i32 2, i32 2>
  %p = getelementptr float, ptr %base, <4 x i64> %i
  %bd = ptrtoint <4 x ptr> %p to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %c0 = insertelement <4 x i64> poison, i64 %u, i64 3
  %c1 = insertelement <4 x i64> %c0, i64 %u, i64 1
  %c2 = insertelement <4 x i64> %c1, i64 %u, i64 0
  %c3 = insertelement <4 x i64> %c2, i64 %u, i64 2
  %q = getelementptr float, ptr %base, <4 x i64> %c3
  %cd = ptrtoint <4 x ptr> %q to <4 x i64>
  %v2 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %cd, <4 x i32> %m)
  %d3 = insertelement <4 x i64> %c2, i64 %w, i64 2
  %r = getelementptr float, ptr %base, <4 x i64> %d3
  %dd = ptrtoint <4 x ptr> %r to <4 x i64>
  %v3 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %dd, <4 x i32> %m)
  %x0 = fadd <4 x float> %v0, %v1
  %x1 = fadd <4 x float> %x0, %v2
  %x = fadd <4 x float> %x1, %v3
  ret <4 x float> %x
}

; Flags are dropped: the decode is the address of an unflagged GEP, as LLVM's
; own decomposition reads it. The or is an add only by its disjoint flag; a
; lane that breaks a flag is poison, and the wrapped value is a refinement of
; it (LLVM folds the add nsw of constants that overflow to the wrapped value
; too): ((%v + 4) * 8 + 64) and <MAX + 1, 1, 1, 1>.
; CHECK-LABEL: memory accesses of @flagged_arithmetic:
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root{{$}}
; CHECK-NEXT:   term: <4 x i64> %v * 8
; CHECK-NEXT:   lanes: 96 96 96 96 (i64)
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root{{$}}
; CHECK-NEXT:   lanes: -9223372036854775808 1 1 1 (i64)
define <4 x float> @flagged_arithmetic(ptr %a, <4 x i64> %v, <4 x i32> %m) {
  %o = or disjoint <4 x i64> %v, splat (i64 4)
  %s = shl nuw <4 x i64> %o, splat (i64 3)
  %i = add nsw <4 x i64> %s, splat (i64 64)
  %p = getelementptr i8, ptr %a, <4 x i64> %i
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %c = add nsw <4 x i64> <i64 9223372036854775807, i64 0, i64 0, i64 0>, splat (i64 1)
  %q = getelementptr i8, ptr %a, <4 x i64> %c
  %bd = ptrtoint <4 x ptr> %q to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %r = fadd <4 x float> %v0, %v1
  ret <4 x float> %r
}

; A scalar poison index or base makes every lane undefined, also with a zero
; stride. A broadcast constant index is a constant, as the vector of it would
; be, at any width: four offsets of 28 bytes, not a term.
; CHECK-LABEL: memory accesses of @scalar_undefined:
; CHECK:      address: unknown
; CHECK:      address: unknown
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root{{$}}
; CHECK-NEXT:   lanes: 28 28 28 28 (i64)
; CHECK:      address: uniform base ptr %a (scalar, gep), based on root{{$}}
; CHECK-NEXT:   lanes: 28 28 28 28 (i64)
define <4 x float> @scalar_undefined(<4 x ptr> %base, ptr %a, <4 x i32> %m) {
  %p = getelementptr [0 x i8], <4 x ptr> %base, i64 poison
  %ad = ptrtoint <4 x ptr> %p to <4 x i64>
  %v0 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  %q = getelementptr i8, ptr poison, <4 x i64> <i64 0, i64 1, i64 2, i64 3>
  %bd = ptrtoint <4 x ptr> %q to <4 x i64>
  %v1 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %bd, <4 x i32> %m)
  %ins = insertelement <4 x i64> poison, i64 7, i64 0
  %s = shufflevector <4 x i64> %ins, <4 x i64> poison, <4 x i32> zeroinitializer
  %r = getelementptr i32, ptr %a, <4 x i64> %s
  %cd = ptrtoint <4 x ptr> %r to <4 x i64>
  %v2 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %cd, <4 x i32> %m)
  %ins2 = insertelement <4 x i128> poison, i128 7, i64 0
  %s2 = shufflevector <4 x i128> %ins2, <4 x i128> poison, <4 x i32> zeroinitializer
  %t = getelementptr i32, ptr %a, <4 x i128> %s2
  %dd = ptrtoint <4 x ptr> %t to <4 x i64>
  %v3 = call <4 x float> @__pseudo_gather64_float(<4 x i64> %dd, <4 x i32> %m)
  %x0 = fadd <4 x float> %v0, %v1
  %x1 = fadd <4 x float> %v2, %v3
  %x = fadd <4 x float> %x0, %x1
  ret <4 x float> %x
}

; The integer addresses of a gather are flat: pointers of the FS-relative
; address space 257 behind a ptrtoint don't describe the memory accessed, so
; nothing is decoded.
; CHECK-LABEL: memory accesses of @fs_relative:
; CHECK-NOT:  address:
; CHECK-LABEL: memory accesses of @end:
define <4 x float> @fs_relative(ptr addrspace(257) %a, <4 x i32> %x, <4 x i32> %m) {
  %p = getelementptr float, ptr addrspace(257) %a, <4 x i32> %x
  %ad = ptrtoint <4 x ptr addrspace(257)> %p to <4 x i64>
  %v = call <4 x float> @__pseudo_gather64_float(<4 x i64> %ad, <4 x i32> %m)
  ret <4 x float> %v
}

define void @end() {
  ret void
}
