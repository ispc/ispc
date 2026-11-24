// An element of 2^31 bytes or more doesn't fit the 32-bit scale of 32-bit
// addressing. The frontend used to truncate the size to an int32 and
// multiply at 32 bits with nsw: p - 1 multiplied -2^31 by -1, which is
// poison, although its offset -2^31 fits in 32 bits. The index is now
// extended to 64 bits and scaled by a GEP over [2^31 x i8]. On a 32-bit
// target, where the address wraps at 2^32 anyway, the GEP takes the 32-bit
// index and has no flags, so its product may wrap.

// RUN: %{ispc} %s --target=avx2-i32x8 --arch=x86-64 --nostdlib --nowrap -O2 --emit-llvm-text --debug-phase=10:10 -o - | FileCheck %s --check-prefixes=CHECK,X64
// RUN: %{ispc} %s --target=avx2-i32x8 --arch=x86 --nostdlib --nowrap -O2 --emit-llvm-text --debug-phase=10:10 -o - | FileCheck %s --check-prefixes=CHECK,X86

// The 32-bit x86 run needs a host OS that supports it, as in 3985-4.ispc.
// REQUIRES: X86_ENABLED && !MACOS_HOST

struct Big {
    int8 a[0x40000000];
    int8 b[0x40000000];
};

// CHECK-LABEL: define {{.*}}@big_offset
// X64: [[T:%[^ ]+]] = trunc <8 x i64> %{{[^ ]+}} to <8 x i32>
// X64-NEXT: [[I:%[^ ]+]] = sext <8 x i32> [[T]] to <8 x i64>
// X64-NEXT: getelementptr [2147483648 x i8], <8 x ptr> %{{[^ ]+}}, <8 x i64> [[I]]{{$}}
// X86: getelementptr [2147483648 x i8], <8 x ptr> %{{[^ ]+}}, <8 x i32> %{{[^ ]+}}{{$}}
// CHECK-NOT: mul nsw <8 x i32> splat (i32 -2147483648)
varying int64 big_offset(uniform Big *uniform p, uniform int k) {
    varying int idx = k;
    uniform Big *varying q = p + idx;
    return (varying int64)q - (uniform int64)p;
}

// A varying member of such an element: the offsets of the lanes are added
// to the address of the element at full width, not folded into a 32-bit
// product of the index and the size, which would wrap.
struct BigVarying {
    varying int8 x;
    int8 a[0x40000000];
    int8 b[0x40000000];
};

// CHECK-LABEL: define {{.*}}@big_lanes
// X64: [[E:%[^ ]+]] = getelementptr [2147483656 x i8], ptr %{{[^ ]+}}, <8 x i64> %{{[^ ]+}}
// X64-NEXT: [[X:%[^ ]+]] = getelementptr i8, <8 x ptr> [[E]], i64 0
// X64-NEXT: [[L:%[^ ]+]] = sext <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7> to <8 x i64>
// X64-NEXT: getelementptr i8, <8 x ptr> [[X]], <8 x i64> [[L]]{{$}}
// X64-NOT: mul {{.*}}<8 x i32> {{.*}}-2147483640
varying int64 big_lanes(uniform BigVarying *uniform p, uniform int k) {
    return (varying int64)&p[k + (programIndex & 1)].x - (uniform int64)p;
}
