// The gathers that a target has no instruction for (here of int8, which no
// x86 target gathers in hardware) are lowered lane by lane by the compiler.
// A lane that is off must not load memory that the program may not read: it
// loads nothing, or the address of a lane that is on, or a base that is known
// to be readable. When no lane is on, nothing is loaded.

// RUN: %{ispc} %s --target=sse4-i32x4 --nostdlib --nowrap -O2 --woff --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK,SSE4
// RUN: %{ispc} %s --target=avx2-i32x8 --nostdlib --nowrap -O2 --woff --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK,AVX2
// RUN: %{ispc} %s --target=avx2-i8x32 --nostdlib --nowrap -O2 --woff --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK,INDEX
// RUN: %{ispc} %s --target=sse4-i32x4 --addressing=64 --nostdlib --nowrap -O2 --woff --emit-llvm-text -o - | FileCheck %s --check-prefixes=CHECK,A64

// REQUIRES: X86_ENABLED

// The vpermd controls of the masks 0 to 3: a lane that is off reads the last
// lane that is on, as the other forms of the redirect do, so that the offsets
// and the deltas of a lane come from the same lane.
// AVX2: @__gather_on_lane.permd8 = {{.*}} [<8 x i8> <i8 0, i8 1, i8 2, i8 3, i8 4, i8 5, i8 6, i8 7>, <8 x i8> zeroinitializer, <8 x i8> {{splat \(i8 1\)|<i8 1, i8 1, i8 1, i8 1, i8 1, i8 1, i8 1, i8 1>}}, <8 x i8> <i8 0, i8 1, i8 1, i8 1, i8 1, i8 1, i8 1, i8 1>,

// The only use of the gather is a store with the same mask that stores lane
// by lane (SSE has no masked store, AVX2 none of bytes): each lane that is on
// loads and stores its element, the lanes that are off load nothing.
// SSE4-LABEL: @fused___
// SSE4: [[BITS:%.*]] = zext i4 {{.*}} to i64
// SSE4-NEXT: [[B0:%.*]] = and i64 [[BITS]], 1
// SSE4-NEXT: [[OFF0:%.*]] = icmp eq i64 [[B0]], 0
// SSE4-NEXT: br i1 [[OFF0]], label %[[NEXT:[0-9]+]], label %[[LANE0:[0-9]+]]
// SSE4: [[LANE0]]:
// SSE4-NEXT: extractelement <4 x i32> %idx, i64 0
// SSE4-NEXT: sext
// SSE4-NEXT: getelementptr i8, ptr %src
// SSE4-NEXT: [[V0:%.*]] = load i8
// SSE4-NEXT: store i8 [[V0]], ptr %dst
// SSE4: [[NEXT]]:
// SSE4-NEXT: and i64 [[BITS]], 2
// AVX2-LABEL: @fused___
// AVX2: [[BITS:%.*]] = zext i8 {{.*}} to i64
// AVX2-NEXT: and i64 [[BITS]], 1
// AVX2-NOT: permd
// AVX2: load i8
// AVX2-NEXT: store i8
unmasked void fused(uniform int8 dst[], uniform int8 src[], int idx, bool on) {
    if (on)
        dst[programIndex] = src[idx];
}

// A constant mask: only the lanes that are on load.
// CHECK-LABEL: @constmask___
// CHECK-NOT: br
// CHECK-COUNT-2: load i8
// CHECK-NOT: load
// CHECK: ret
unmasked int8 constmask(uniform int8 p[], int i) {
    int8 v = 0;
    if (programIndex < 2)
        v = p[i];
    return v;
}

// The base is a global, so it is readable: the lanes that are off load it,
// with no shuffle.
// CHECK-LABEL: @readable___
// CHECK-NOT: pshuf
// CHECK-NOT: permd
// CHECK-NOT: cttz
// CHECK: getelementptr i8, ptr @table
uniform int8 table[256];
unmasked int8 readable(int i) {
    int8 v = 0;
    if (i > 0)
        v = table[i];
    return v;
}

// Any other gather: the lanes that are off take the offset of a lane that is
// on. The frontend has already tested that a lane is on, so there is no
// second test.
// CHECK-LABEL: @general___
// CHECK: [[ON:%.*]] = icmp sgt <[[W:[0-9]+]] x i32> %i, zeroinitializer
// CHECK: br i1 {{.*}}, label %safe_if_after_true, label %safe_if_run_true
// CHECK: safe_if_run_true:
// CHECK-NOT: br i1
// SSE4: [[CANDIDATES:%.*]] = select <4 x i1> [[ON]], <4 x i32> <i32 50462976, i32 117835012, i32 185207048, i32 252579084>, <4 x i32> splat (i32 -1)
// SSE4-COUNT-2: call <4 x i32> @llvm.smax.v4i32
// SSE4-NEXT: [[CONTROL:%.*]] = select <4 x i1> [[ON]], <4 x i32> <i32 50462976, i32 117835012, i32 185207048, i32 252579084>, <4 x i32> %{{[0-9]+}}
// SSE4: [[BYTES:%.*]] = bitcast <4 x i32> [[CONTROL]] to <16 x i8>
// SSE4: call <16 x i8> @llvm.x86.ssse3.pshuf.b.128(<16 x i8> {{.*}}, <16 x i8> [[BYTES]])
// AVX2: getelementptr inbounds {{.*}}ptr @__gather_on_lane.permd8
// AVX2: call <8 x i32> @llvm.x86.avx2.permd(<8 x i32> %i,
// INDEX-NOT: @llvm.smax
// INDEX: [[ZEROS:%.*]] = call {{.*}}i32 @llvm.ctlz.i32(
// INDEX-NEXT: [[LANE:%.*]] = {{xor|sub}} i32 {{.*}}[[ZEROS]]
// INDEX-NEXT: [[OFF:%.*]] = extractelement <32 x i32> %i, i32 [[LANE]]
// INDEX-NEXT: [[OFF1:%.*]] = insertelement <32 x i32> poison, i32 [[OFF]], i64 0
// INDEX-NEXT: [[SPLAT:%.*]] = shufflevector <32 x i32> [[OFF1]], <32 x i32> poison, <32 x i32> zeroinitializer
// INDEX-NEXT: select <32 x i1> [[ON]], <32 x i32> %i, <32 x i32> [[SPLAT]]
// A64: [[SHUF:%.*]] = call <16 x i8> @llvm.x86.ssse3.pshuf.b.128(
// A64-NEXT: [[OFF32:%.*]] = bitcast <16 x i8> [[SHUF]] to <4 x i32>
// A64-NEXT: [[OFF0:%.*]] = extractelement <4 x i32> [[OFF32]], i64 0
// A64-NEXT: sext i32 [[OFF0]] to i64
// CHECK: load i8
unmasked int8 general(uniform int8 p[], int i) {
    int8 v = 0;
    if (i > 0)
        v = p[i];
    return v;
}

// Nothing has tested the mask of the function: when no lane is on, nothing
// is loaded.
// CHECK-LABEL: @masked___
// CHECK: [[ON:%.*]] = icmp slt <[[W:[0-9]+]] x i{{8|32}}> %__mask, zeroinitializer
// CHECK-NEXT: [[BITS:%.*]] = bitcast <[[W]] x i1> [[ON]] to [[MT:i[0-9]+]]
// CHECK-NEXT: [[NONE:%.*]] = icmp eq [[MT]] [[BITS]], 0
// CHECK-NEXT: br i1 [[NONE]], label %[[AFTER:[0-9]+]], label %[[GATHER:[0-9]+]]
// CHECK: [[GATHER]]:
// CHECK: load i8
// CHECK: [[AFTER]]:
// CHECK-NEXT: phi <[[W]] x i8> [ poison, %allocas ]
int8 masked(uniform int8 p[], int i) { return p[i]; }
