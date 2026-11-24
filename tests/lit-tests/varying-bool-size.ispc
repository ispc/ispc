// A varying bool takes one byte per lane in memory. new allocates it, sizeof
// reports it, and pointer arithmetic steps by it, with the same size on targets
// whose mask is i1 or wider.

// RUN: %{ispc} %s --target=avx2-i32x8 -O2 --target-os=linux --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=X8
// RUN: %{ispc} %s --arch=aarch64 --target=generic-i1x8 -O2 --target-os=linux --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=X8
// RUN: %{ispc} %s --target=neon-i32x4 -O2 --target-os=linux --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=X4
// RUN: %{ispc} %s --arch=aarch64 --target=generic-i1x8 --addressing=64 -O2 --target-os=linux --nowrap --emit-llvm-text -o - | FileCheck %s --check-prefix=BIG

// REQUIRES: X86_ENABLED && ARM_ENABLED && LINUX_ENABLED

// X8-LABEL: define void @layout(
// X8: @posix_memalign(ptr {{.*}}, i{{32|64}} {{[0-9]+}}, i{{32|64}} 16)
// X8: getelementptr [8 x i8]
// X8: store i64 8,
// X4-LABEL: define void @layout(
// X4: @posix_memalign(ptr {{.*}}, i{{32|64}} {{[0-9]+}}, i{{32|64}} 8)
// X4: getelementptr [4 x i8]
// X4: store i64 4,
export void layout(uniform int64 out[]) {
    varying bool *uniform p = uniform new varying bool[2];
    varying bool *varying q = p + (programIndex & 1);
    out[programIndex] = (int64)q;
    out[programCount] = sizeof(varying bool);
    delete p;
}

// The allocators take a size_t: 2^29 + 1 varying bools of 8 bytes are more
// than 4 GiB.
// BIG-LABEL: define {{.*}}i64 @big(
// BIG: @posix_memalign(ptr {{.*}}, i64 {{[0-9]+}}, i64 4294967304)
export uniform int64 big() {
    varying bool *uniform p = uniform new varying bool[0x20000001u];
    return (uniform int64)p;
}

// The count is unsigned: 2^28 + 1 varying bools of 8 bytes are 2^31 + 8 bytes,
// also with 32-bit addressing, which multiplies at 64 bits.
// X8-LABEL: define {{.*}}i64 @half(
// X8: @posix_memalign(ptr {{.*}}, i64 {{[0-9]+}}, i64 2147483656)
export uniform int64 half() {
    varying bool *uniform p = uniform new varying bool[0x10000001u];
    return (uniform int64)p;
}

// A varying new multiplies at 64 bits as well: 2^29 varying bools of 8 bytes
// are 4 GiB, which a 32-bit size wraps to 0.
// X8-LABEL: define void @one_lane(
// X8: @posix_memalign(ptr {{.*}}, i64 {{[0-9]+}}, i64 4294967296)
export void one_lane(uniform int64 out[]) {
    if (programIndex == 0) {
        varying bool *varying p = new varying bool[0x20000000u];
        out[programIndex] = (int64)p;
    }
}
