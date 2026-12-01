;;  Copyright (c) 2016-2026, Intel Corporation
;;
;;  SPDX-License-Identifier: BSD-3-Clause

define(`WIDTH',`8')
define(`ISA',`AVX512SKX')
define(`MASK',`i1')
define(`HAVE_GATHER',`1')
define(`HAVE_SCATTER',`1')

include(`util.m4')

;; avx512skx-x8 inherits all of its builtins from avx512skx-x8-nozmm (target-avx512skx-x8-nozmm.ll),
;; which is also used on its own unless --opt=enable-zmm is passed.
