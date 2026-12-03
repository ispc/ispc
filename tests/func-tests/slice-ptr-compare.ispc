#include "test_static.isph"
// Comparisons of slice pointers to a member of an soa<> struct compare the
// addresses of the elements: a pointer cast to an integer and back equals the
// original, and the order follows the addresses across soa<8> blocks.
struct S {
    int x;
    float y;
};
// An soa<8> block of P stores eight pointers and then eight offsets: element 6
// isn't at the address where the next block starts.
struct P {
    soa<8> S *p;
};

// The type of a slice pointer to a member can't be written, so it is deduced.
template <typename T> float same(T p, T q) {
    return (p == q ? 1 : 0) + (p != q ? 10 : 0) + (p <= q ? 2 : 0) + (p < q ? 20 : 0);
}
template <typename T> float same_uniform(T p) { return same(p, (T)(uniform uintptr_t)p); }
template <typename T> float same_varying(T p) { return same(p, (T)(varying uintptr_t)p); }

task void f_f(uniform float RET[], uniform float aFOO[]) {
    soa<8> S a[2 * programCount + 16];
    uniform int i = (uniform int)aFOO[2];
    // 3: equal (1) and <= (2), not != or <.
    float u = same_uniform(&a[i].x);
    float v = same_varying(&a[programIndex + 5].y);
    // Across a block boundary: lane 7 of the first block is below lane 0 of
    // the next, although its slice offset is larger.
    float w = (&a[7].x < &a[8].x ? 1 : 0) + (&a[programIndex + 7].x < &a[programIndex + 8].x ? 1 : 0);
    // Slices of whole structs still compare as a pointer and an offset.
    float s = (&a[i] == &a[i] ? 1 : 0) + (&a[programIndex] < &a[programIndex + 1] ? 1 : 0);
    // Slice pointers to slice pointers compare as a pointer and an offset.
    soa<8> P t[2 * programCount + 16];
    float m = (&t[6].p == &t[8].p ? 100 : 0) + (&t[programIndex + 6].p == &t[programIndex + 8].p ? 100 : 0) +
              (&t[i].p == &t[i].p ? 0 : 100);
    RET[programIndex] = u + v + w + s + m;
}

task void result(uniform float RET[]) { RET[programIndex] = 10; }
