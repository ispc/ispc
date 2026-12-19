// Slice pointers as values: a pointer and an offset. A gather of a struct
// whose uniform member is a slice pointer takes both parts of the first lane
// that is on, and a comparison of slice pointers compares both parts.

// RUN: %{ispc} %s --target=sse4-i32x4 --nowrap -O2 --woff --emit-llvm-text -o - | FileCheck %s --check-prefix=O2
// RUN: %{ispc} %s --target=sse4-i32x4 --nowrap -O0 --woff --emit-llvm-text -o - | FileCheck %s

// REQUIRES: X86_ENABLED

struct S {
    int x;
};
struct B {
    soa<8> S *uniform p;
};

// The pointers and the offsets are gathered apart, the offset of each lane
// 8 bytes after its pointer, then both parts of the first lane that is on are
// taken.
// CHECK-LABEL: @load_bound___
// CHECK: %slice_offset_slots = getelementptr i8, <4 x ptr> %{{.*}}, <4 x i64> splat (i64 8)
// CHECK: %_slice_ptr = insertvalue { <4 x ptr>, <4 x i32> } poison, <4 x ptr> %{{.*}}, 0
// CHECK: insertvalue { <4 x ptr>, <4 x i32> } %_slice_ptr, <4 x i32> %{{.*}}, 1
// CHECK: [[LANE:%.*]] = call i64 @llvm.cttz.i64
// CHECK: %umasked_slice_elem = extractelement <4 x ptr> %{{.*}}, i64 [[LANE]]
// CHECK: %umasked_slice_elem{{[0-9]+}} = extractelement <4 x i32> %{{.*}}, i64 [[LANE]]
// CHECK: ret
uniform int load_bound(uniform B *varying q) {
    varying B b = *q;
    return b.p->x;
}

soa<8> S *uniform t[8];
// CHECK-LABEL: @null_cmp___
// CHECK: %slice_ptr_cmp = icmp eq <4 x {{ptr|i64}}>
// CHECK: %slice_offset_cmp = icmp eq <4 x i32>
// CHECK: and <4 x i1> %slice_ptr_cmp, %slice_offset_cmp
bool null_cmp() { return t[programIndex] == NULL; }

// A gather of two entries of a table indexed by lane & 1 isn't a broadcast:
// the lanes differ although a bitcast makes it look so.
// Both entries are read, by one 8-byte load.
// CHECK-LABEL: @two_entries___
// CHECK: ret <4 x i32>
// O2-LABEL: @two_entries___
// O2: load i64, ptr %{{.*}}
// O2: bitcast <2 x i64> %{{.*}} to <4 x i32>
// O2-COUNT-4: extractelement <4 x i32>
// O2: ret <4 x i32>
unmasked int two_entries(uniform int p[], uniform uintptr_t a) { return p[((uniform int *uniform)a)[programIndex & 1]]; }
