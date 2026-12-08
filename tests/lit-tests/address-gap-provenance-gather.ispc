// #3983 through a gather: ImproveMemoryOps recovers origin as the base of a
// pointer that integer arithmetic moved to destination, and on SSE4 the
// emulated gather loads each lane through a GEP from origin, as the
// factored gather of util.m4 did. LLVM then reuses the first gather across
// the store to destination.
//
// address-provenance.inc has the kernels and the runtime oracle; the
// passing configurations are in address-provenance.ispc. Each failing case
// has its own file, so that a fix of one is not hidden by another.
// Remove XFAIL when the reload survives the store.

// RUN: %{ispc} --pic --target=sse4-i32x4 -O2 --woff -h %t.h %S/address-provenance.inc -o %t.o
// RUN: %{cc} -O2 -x c -c %S/address-provenance.inc --include %t.h -o %t.c.o
// RUN: %{cc} %t.o %t.c.o -o %t.bin
// RUN: %t.bin gather_reload
// Like 3985-1.ispc, the execution assumes an x86-64 host.
// REQUIRES: LINUX_HOST && X86_ENABLED && X86_64_HOST
// XFAIL: *
