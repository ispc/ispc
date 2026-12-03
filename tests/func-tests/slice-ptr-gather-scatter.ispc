#include "test_static.isph"
// Varying slice pointers gathered from and scattered to memory, stored as
// uniform slice pointers or as varying ones: each lane's pointer and slice
// offset travel together.
struct S {
    float x;
};
struct B {
    soa<8> S *uniform p;
    int k;
};

task void f_f(uniform float RET[], uniform float aFOO[]) {
    soa<8> S data[3 * programCount + 1];
    for (uniform int i = 0; i < 3 * programCount + 1; ++i)
        data[i].x = 100 + i;
    soa<8> S *uniform table[programCount];
    for (uniform int i = 0; i < programCount; ++i)
        table[i] = &data[3 * i + 1];
    // Gather: each lane reads its own slice pointer.
    soa<8> S *varying q = table[programIndex];
    float v = q->x;
    // Scatter: the slice pointers are stored in reverse lane order.
    soa<8> S *uniform out[programCount];
    out[programCount - 1 - programIndex] = q;
    float w = out[programCount - 1 - programIndex]->x;
    // A table of varying slice pointers: lane i of t[k] points to data[k + i].
    soa<8> S *varying t[2];
    t[0] = &data[programIndex];
    t[1] = &data[1 + programIndex];
    soa<8> S *varying r = t[programIndex & 1];
    float y = r->x - (100 + programIndex + (programIndex & 1));
    // Scatter into the table: each lane writes its own part of t[0] or t[1].
    t[programIndex & 1] = q;
    float z = t[programIndex & 1]->x - v;
    // A whole struct with a uniform slice pointer member scattered: every
    // destination gets the pointer and its slice offset.
    uniform B dst[programCount];
    varying B b;
    b.p = &data[5];
    b.k = programIndex;
    dst[programIndex] = b;
    float u = dst[programIndex].p->x - 105 + (dst[programIndex].k - programIndex);
    RET[programIndex] = v + w + y + z + u;
}

task void result(uniform float RET[]) { RET[programIndex] = 2 * (100 + 3 * programIndex + 1); }
