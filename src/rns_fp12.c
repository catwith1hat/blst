/*
 * Copyright Supranational LLC
 * Licensed under the Apache License, Version 2.0, see LICENSE for details.
 * SPDX-License-Identifier: Apache-2.0
 *
 * FP12 operations using RNS Montgomery multiplication.
 * Ported from VROOM's flattened_code.hpp and fp12.hpp.
 *
 * FP12 elements are represented as 12 base-field elements in
 * the flat polynomial basis, avoiding Karatsuba (which doesn't
 * work well with RNS bounds tracking).
 */
#include "rns.h"

#if defined(__AVX512IFMA__) && defined(__x86_64__)

/*
 * Helper: accumulate a multiply into wide accumulators.
 * acc += a * b (across both moduli sets)
 */
#define MULACC(acc_h1, acc_l1, acc_h2, acc_l2, a, b) do { \
    rns_fp_mulacc(&(acc_h1), &(acc_l1), &(acc_h2), &(acc_l2), (a), (b)); \
} while(0)

/*
 * Helper: start a new wide accumulation with a * b.
 */
#define MULSTART(h1, l1, h2, l2, a, b) do { \
    rns_fp_mul_wide(&(h1), &(l1), &(h2), &(l2), (a), (b)); \
} while(0)

/*
 * Helper: double a wide accumulator (shift left by 1).
 */
#define WIDE_DBL(h1, l1, h2, l2) do { \
    (l1) = rns_slli((l1), 1); \
    (h1) = rns_slli((h1), 1); \
    (l2) = rns_slli((l2), 1); \
    (h2) = rns_slli((h2), 1); \
} while(0)

/*
 * FP12 flat multiply: out = a * b
 *
 * Ported from VROOM's fp12_flat_mul in flattened_code.hpp.
 * Each of the 12 output coefficients is computed as a direct
 * multiply-accumulate chain following the flattened polynomial
 * definitions. Negations are precomputed for all b[] elements.
 *
 * Polynomial definitions from VROOM's flattener.py output:
 *   Poly 0(22): +x0y0 -x1y1 +x2y4 -x2y5 -x3y4 -x3y5 +x4y2 -x4y3
 *               -x5y2 -x5y3 +x6y10 -x6y11 -x7y10 -x7y11 +x8y8
 *               -x8y9 -x9y8 -x9y9 +x10y6 -x10y7 -x11y6 -x11y7
 *   Poly 1(22): +x0y1 +x1y0 +x2y4 +x2y5 +x3y4 -x3y5 +x4y2 +x4y3
 *               +x5y2 -x5y3 +x6y10 +x6y11 +x7y10 -x7y11 +x8y8
 *               +x8y9 +x9y8 -x9y9 +x10y6 +x10y7 +x11y6 -x11y7
 *   ... (see flattened_code.hpp for all 12)
 */
void rns_fp12_mul(rns_fp12_elem out, const rns_fp12_elem a,
                  const rns_fp12_elem b)
{
    int i;
    rns_fp nb[12]; /* negated elements */
    rns_elem hi1[12], lo1[12], hi2[12], lo2[12];

    for (i = 0; i < 12; i++)
        nb[i] = rns_fp_neg(b[i]);

    /* Poly 0 (22 terms):
     * +x0y0 -x1y1 +x2y4 -x2y5 -x3y4 -x3y5 +x4y2 -x4y3
     * -x5y2 -x5y3 +x6y10 -x6y11 -x7y10 -x7y11 +x8y8
     * -x8y9 -x9y8 -x9y9 +x10y6 -x10y7 -x11y6 -x11y7 */
    MULSTART(hi1[0], lo1[0], hi2[0], lo2[0], a[0], b[0]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[1], nb[1]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[2], b[4]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[2], nb[5]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[3], nb[4]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[3], nb[5]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[4], b[2]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[4], nb[3]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[5], nb[2]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[5], nb[3]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[6], b[10]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[6], nb[11]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[7], nb[10]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[7], nb[11]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[8], b[8]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[8], nb[9]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[9], nb[8]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[9], nb[9]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[10], b[6]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[10], nb[7]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[11], nb[6]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[11], nb[7]);

    /* Poly 1 (22 terms):
     * +x0y1 +x1y0 +x2y4 +x2y5 +x3y4 -x3y5 +x4y2 +x4y3
     * +x5y2 -x5y3 +x6y10 +x6y11 +x7y10 -x7y11 +x8y8
     * +x8y9 +x9y8 -x9y9 +x10y6 +x10y7 +x11y6 -x11y7 */
    MULSTART(hi1[1], lo1[1], hi2[1], lo2[1], a[0], b[1]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[1], b[0]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[2], b[4]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[2], b[5]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[3], b[4]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[3], nb[5]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[4], b[2]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[4], b[3]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[5], b[2]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[5], nb[3]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[6], b[10]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[6], b[11]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[7], b[10]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[7], nb[11]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[8], b[8]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[8], b[9]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[9], b[8]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[9], nb[9]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[10], b[6]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[10], b[7]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[11], b[6]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[11], nb[7]);

    /* Poly 2 (18 terms):
     * +x0y2 -x1y3 +x2y0 -x3y1 +x4y4 -x4y5 -x5y4 -x5y5
     * +x6y6 -x7y7 +x8y10 -x8y11 -x9y10 -x9y11
     * +x10y8 -x10y9 -x11y8 -x11y9 */
    MULSTART(hi1[2], lo1[2], hi2[2], lo2[2], a[0], b[2]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[1], nb[3]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[2], b[0]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[3], nb[1]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[4], b[4]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[4], nb[5]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[5], nb[4]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[5], nb[5]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[6], b[6]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[7], nb[7]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[8], b[10]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[8], nb[11]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[9], nb[10]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[9], nb[11]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[10], b[8]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[10], nb[9]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[11], nb[8]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[11], nb[9]);

    /* Poly 3 (18 terms):
     * +x0y3 +x1y2 +x2y1 +x3y0 +x4y4 +x4y5 +x5y4 -x5y5
     * +x6y7 +x7y6 +x8y10 +x8y11 +x9y10 -x9y11
     * +x10y8 +x10y9 +x11y8 -x11y9 */
    MULSTART(hi1[3], lo1[3], hi2[3], lo2[3], a[0], b[3]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[1], b[2]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[2], b[1]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[3], b[0]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[4], b[4]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[4], b[5]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[5], b[4]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[5], nb[5]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[6], b[7]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[7], b[6]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[8], b[10]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[8], b[11]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[9], b[10]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[9], nb[11]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[10], b[8]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[10], b[9]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[11], b[8]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[11], nb[9]);

    /* Poly 4 (14 terms):
     * +x0y4 -x1y5 +x2y2 -x3y3 +x4y0 -x5y1 +x6y8 -x7y9
     * +x8y6 -x9y7 +x10y10 -x10y11 -x11y10 -x11y11 */
    MULSTART(hi1[4], lo1[4], hi2[4], lo2[4], a[0], b[4]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[1], nb[5]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[2], b[2]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[3], nb[3]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[4], b[0]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[5], nb[1]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[6], b[8]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[7], nb[9]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[8], b[6]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[9], nb[7]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[10], b[10]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[10], nb[11]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[11], nb[10]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[11], nb[11]);

    /* Poly 5 (14 terms):
     * +x0y5 +x1y4 +x2y3 +x3y2 +x4y1 +x5y0 +x6y9 +x7y8
     * +x8y7 +x9y6 +x10y10 +x10y11 +x11y10 -x11y11 */
    MULSTART(hi1[5], lo1[5], hi2[5], lo2[5], a[0], b[5]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[1], b[4]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[2], b[3]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[3], b[2]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[4], b[1]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[5], b[0]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[6], b[9]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[7], b[8]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[8], b[7]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[9], b[6]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[10], b[10]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[10], b[11]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[11], b[10]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[11], nb[11]);

    /* Poly 6 (20 terms):
     * +x0y6 -x1y7 +x2y10 -x2y11 -x3y10 -x3y11 +x4y8 -x4y9
     * -x5y8 -x5y9 +x6y0 -x7y1 +x8y4 -x8y5 -x9y4 -x9y5
     * +x10y2 -x10y3 -x11y2 -x11y3 */
    MULSTART(hi1[6], lo1[6], hi2[6], lo2[6], a[0], b[6]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[1], nb[7]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[2], b[10]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[2], nb[11]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[3], nb[10]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[3], nb[11]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[4], b[8]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[4], nb[9]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[5], nb[8]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[5], nb[9]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[6], b[0]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[7], nb[1]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[8], b[4]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[8], nb[5]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[9], nb[4]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[9], nb[5]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[10], b[2]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[10], nb[3]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[11], nb[2]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[11], nb[3]);

    /* Poly 7 (20 terms):
     * +x0y7 +x1y6 +x2y10 +x2y11 +x3y10 -x3y11 +x4y8 +x4y9
     * +x5y8 -x5y9 +x6y1 +x7y0 +x8y4 +x8y5 +x9y4 -x9y5
     * +x10y2 +x10y3 +x11y2 -x11y3 */
    MULSTART(hi1[7], lo1[7], hi2[7], lo2[7], a[0], b[7]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[1], b[6]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[2], b[10]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[2], b[11]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[3], b[10]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[3], nb[11]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[4], b[8]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[4], b[9]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[5], b[8]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[5], nb[9]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[6], b[1]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[7], b[0]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[8], b[4]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[8], b[5]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[9], b[4]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[9], nb[5]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[10], b[2]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[10], b[3]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[11], b[2]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[11], nb[3]);

    /* Poly 8 (16 terms):
     * +x0y8 -x1y9 +x2y6 -x3y7 +x4y10 -x4y11 -x5y10 -x5y11
     * +x6y2 -x7y3 +x8y0 -x9y1 +x10y4 -x10y5 -x11y4 -x11y5 */
    MULSTART(hi1[8], lo1[8], hi2[8], lo2[8], a[0], b[8]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[1], nb[9]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[2], b[6]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[3], nb[7]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[4], b[10]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[4], nb[11]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[5], nb[10]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[5], nb[11]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[6], b[2]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[7], nb[3]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[8], b[0]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[9], nb[1]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[10], b[4]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[10], nb[5]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[11], nb[4]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[11], nb[5]);

    /* Poly 9 (16 terms):
     * +x0y9 +x1y8 +x2y7 +x3y6 +x4y10 +x4y11 +x5y10 -x5y11
     * +x6y3 +x7y2 +x8y1 +x9y0 +x10y4 +x10y5 +x11y4 -x11y5 */
    MULSTART(hi1[9], lo1[9], hi2[9], lo2[9], a[0], b[9]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[1], b[8]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[2], b[7]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[3], b[6]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[4], b[10]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[4], b[11]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[5], b[10]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[5], nb[11]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[6], b[3]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[7], b[2]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[8], b[1]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[9], b[0]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[10], b[4]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[10], b[5]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[11], b[4]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[11], nb[5]);

    /* Poly 10 (12 terms):
     * +x0y10 -x1y11 +x2y8 -x3y9 +x4y6 -x5y7
     * +x6y4 -x7y5 +x8y2 -x9y3 +x10y0 -x11y1 */
    MULSTART(hi1[10], lo1[10], hi2[10], lo2[10], a[0], b[10]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[1], nb[11]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[2], b[8]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[3], nb[9]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[4], b[6]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[5], nb[7]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[6], b[4]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[7], nb[5]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[8], b[2]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[9], nb[3]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[10], b[0]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[11], nb[1]);

    /* Poly 11 (12 terms, all positive):
     * +x0y11 +x1y10 +x2y9 +x3y8 +x4y7 +x5y6
     * +x6y5 +x7y4 +x8y3 +x9y2 +x10y1 +x11y0 */
    MULSTART(hi1[11], lo1[11], hi2[11], lo2[11], a[0], b[11]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[1], b[10]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[2], b[9]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[3], b[8]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[4], b[7]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[5], b[6]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[6], b[5]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[7], b[4]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[8], b[3]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[9], b[2]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[10], b[1]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[11], b[0]);

    /* Batch reduce all 12 results */
    rns_batch_reduce_expand(out, 12, hi1, lo1, hi2, lo2);
}

/*
 * FP12 flat squaring: out = a^2
 *
 * Ported from VROOM's fp12_flat_sqr in flattened_code.hpp.
 * Uses the fact that x_i * x_j = x_j * x_i to halve the
 * number of products (doubling instead of repeating).
 *
 * Polynomial definitions (coefficients indicate multiplicity):
 *   Poly 0:  1 x0x0 -1 x1x1 +1 x8x8 -1 x9x9
 *            +2(x2x4 -x2x5 -x3x4 -x3x5 +x6x10 -x6x11
 *               -x7x10 -x7x11 -x8x9)
 *   ... (see flattened_code.hpp for all 12)
 */
void rns_fp12_sqr(rns_fp12_elem out, const rns_fp12_elem a)
{
    rns_fp na[12]; /* negated elements */
    rns_elem hi1[12], lo1[12], hi2[12], lo2[12];
    int i;

    for (i = 0; i < 12; i++)
        na[i] = rns_fp_neg(a[i]);

    /* Poly 0: *2 group (9 terms) then *1 group (4 terms)
     * 2*(x2x4 + x2*nx5 + x3*nx4 + x3*nx5 + x6x10
     *    + x6*nx11 + x7*nx10 + x7*nx11 + x8*nx9)
     * + x0x0 + x1*nx1 + x8x8 + x9*nx9 */
    MULSTART(hi1[0], lo1[0], hi2[0], lo2[0], a[2], a[4]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[2], na[5]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[3], na[4]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[3], na[5]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[6], a[10]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[6], na[11]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[7], na[10]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[7], na[11]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[8], na[9]);
    WIDE_DBL(hi1[0], lo1[0], hi2[0], lo2[0]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[0], a[0]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[1], na[1]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[8], a[8]);
    MULACC(hi1[0], lo1[0], hi2[0], lo2[0], a[9], na[9]);

    /* Poly 1: *2 group (10 terms) then *1 group (2 terms)
     * 2*(x0x1 + x2x4 + x2x5 + x3x4 + x3*nx5 + x6x10
     *    + x6x11 + x7x10 + x7*nx11 + x8x9)
     * + x8x8 + x9*nx9 */
    MULSTART(hi1[1], lo1[1], hi2[1], lo2[1], a[0], a[1]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[2], a[4]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[2], a[5]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[3], a[4]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[3], na[5]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[6], a[10]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[6], a[11]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[7], a[10]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[7], na[11]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[8], a[9]);
    WIDE_DBL(hi1[1], lo1[1], hi2[1], lo2[1]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[8], a[8]);
    MULACC(hi1[1], lo1[1], hi2[1], lo2[1], a[9], na[9]);

    /* Poly 2: *2 group (7 terms) then *1 group (4 terms)
     * 2*(x0x2 + x1*nx3 + x4*nx5 + x8x10 + x8*nx11
     *    + x9*nx10 + x9*nx11)
     * + x4x4 + x5*nx5 + x6x6 + x7*nx7 */
    MULSTART(hi1[2], lo1[2], hi2[2], lo2[2], a[0], a[2]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[1], na[3]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[4], na[5]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[8], a[10]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[8], na[11]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[9], na[10]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[9], na[11]);
    WIDE_DBL(hi1[2], lo1[2], hi2[2], lo2[2]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[4], a[4]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[5], na[5]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[6], a[6]);
    MULACC(hi1[2], lo1[2], hi2[2], lo2[2], a[7], na[7]);

    /* Poly 3: *2 group (8 terms) then *1 group (2 terms)
     * 2*(x0x3 + x1x2 + x4x5 + x6x7 + x8x10
     *    + x8x11 + x9x10 + x9*nx11)
     * + x4x4 + x5*nx5 */
    MULSTART(hi1[3], lo1[3], hi2[3], lo2[3], a[0], a[3]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[1], a[2]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[4], a[5]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[6], a[7]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[8], a[10]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[8], a[11]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[9], a[10]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[9], na[11]);
    WIDE_DBL(hi1[3], lo1[3], hi2[3], lo2[3]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[4], a[4]);
    MULACC(hi1[3], lo1[3], hi2[3], lo2[3], a[5], na[5]);

    /* Poly 4: *2 group (5 terms) then *1 group (4 terms)
     * 2*(x0x4 + x1*nx5 + x6x8 + x7*nx9 + x10*nx11)
     * + x2x2 + x3*nx3 + x10x10 + x11*nx11 */
    MULSTART(hi1[4], lo1[4], hi2[4], lo2[4], a[0], a[4]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[1], na[5]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[6], a[8]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[7], na[9]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[10], na[11]);
    WIDE_DBL(hi1[4], lo1[4], hi2[4], lo2[4]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[2], a[2]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[3], na[3]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[10], a[10]);
    MULACC(hi1[4], lo1[4], hi2[4], lo2[4], a[11], na[11]);

    /* Poly 5: *2 group (6 terms) then *1 group (2 terms)
     * 2*(x0x5 + x1x4 + x2x3 + x6x9 + x7x8 + x10x11)
     * + x10x10 + x11*nx11 */
    MULSTART(hi1[5], lo1[5], hi2[5], lo2[5], a[0], a[5]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[1], a[4]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[2], a[3]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[6], a[9]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[7], a[8]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[10], a[11]);
    WIDE_DBL(hi1[5], lo1[5], hi2[5], lo2[5]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[10], a[10]);
    MULACC(hi1[5], lo1[5], hi2[5], lo2[5], a[11], na[11]);

    /* Poly 6: all *2 (10 terms)
     * 2*(x0x6 + x1*nx7 + x2x10 + x2*nx11 + x3*nx10 + x3*nx11
     *    + x4x8 + x4*nx9 + x5*nx8 + x5*nx9) */
    MULSTART(hi1[6], lo1[6], hi2[6], lo2[6], a[0], a[6]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[1], na[7]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[2], a[10]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[2], na[11]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[3], na[10]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[3], na[11]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[4], a[8]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[4], na[9]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[5], na[8]);
    MULACC(hi1[6], lo1[6], hi2[6], lo2[6], a[5], na[9]);
    WIDE_DBL(hi1[6], lo1[6], hi2[6], lo2[6]);

    /* Poly 7: all *2 (10 terms)
     * 2*(x0x7 + x1x6 + x2x10 + x2x11 + x3x10 + x3*nx11
     *    + x4x8 + x4x9 + x5x8 + x5*nx9) */
    MULSTART(hi1[7], lo1[7], hi2[7], lo2[7], a[0], a[7]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[1], a[6]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[2], a[10]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[2], a[11]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[3], a[10]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[3], na[11]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[4], a[8]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[4], a[9]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[5], a[8]);
    MULACC(hi1[7], lo1[7], hi2[7], lo2[7], a[5], na[9]);
    WIDE_DBL(hi1[7], lo1[7], hi2[7], lo2[7]);

    /* Poly 8: all *2 (8 terms)
     * 2*(x0x8 + x1*nx9 + x2x6 + x3*nx7
     *    + x4x10 + x4*nx11 + x5*nx10 + x5*nx11) */
    MULSTART(hi1[8], lo1[8], hi2[8], lo2[8], a[0], a[8]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[1], na[9]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[2], a[6]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[3], na[7]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[4], a[10]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[4], na[11]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[5], na[10]);
    MULACC(hi1[8], lo1[8], hi2[8], lo2[8], a[5], na[11]);
    WIDE_DBL(hi1[8], lo1[8], hi2[8], lo2[8]);

    /* Poly 9: all *2 (8 terms)
     * 2*(x0x9 + x1x8 + x2x7 + x3x6
     *    + x4x10 + x4x11 + x5x10 + x5*nx11) */
    MULSTART(hi1[9], lo1[9], hi2[9], lo2[9], a[0], a[9]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[1], a[8]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[2], a[7]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[3], a[6]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[4], a[10]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[4], a[11]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[5], a[10]);
    MULACC(hi1[9], lo1[9], hi2[9], lo2[9], a[5], na[11]);
    WIDE_DBL(hi1[9], lo1[9], hi2[9], lo2[9]);

    /* Poly 10: all *2 (6 terms)
     * 2*(x0x10 + x1*nx11 + x2x8 + x3*nx9 + x4x6 + x5*nx7) */
    MULSTART(hi1[10], lo1[10], hi2[10], lo2[10], a[0], a[10]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[1], na[11]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[2], a[8]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[3], na[9]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[4], a[6]);
    MULACC(hi1[10], lo1[10], hi2[10], lo2[10], a[5], na[7]);
    WIDE_DBL(hi1[10], lo1[10], hi2[10], lo2[10]);

    /* Poly 11: all *2 (6 terms)
     * 2*(x0x11 + x1x10 + x2x9 + x3x8 + x4x7 + x5x6) */
    MULSTART(hi1[11], lo1[11], hi2[11], lo2[11], a[0], a[11]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[1], a[10]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[2], a[9]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[3], a[8]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[4], a[7]);
    MULACC(hi1[11], lo1[11], hi2[11], lo2[11], a[5], a[6]);
    WIDE_DBL(hi1[11], lo1[11], hi2[11], lo2[11]);

    /* Batch reduce all 12 results */
    rns_batch_reduce_expand(out, 12, hi1, lo1, hi2, lo2);
}

/*
 * FP12 conjugate: negate elements [6..11].
 * In the tower decomposition, this corresponds to negating
 * the "upper half" (the w-coefficient of the FP6 pair).
 */
void rns_fp12_conjugate(rns_fp12_elem out, const rns_fp12_elem a)
{
    int i;
    for (i = 0; i < 6; i++)
        out[i] = a[i];
    for (i = 6; i < 12; i++)
        out[i] = rns_fp_std_neg(a[i]);
}

/*
 * FP12 cyclotomic squaring: specialized squaring for elements
 * on the cyclotomic subgroup (norm = 1).
 *
 * Ported from VROOM's fp12_flat_cyclotomic_sqr.
 * Uses the relation a * conjugate(a) = 1 to reduce the computation.
 * Requires precomputed two_thirds and neg_two_thirds constants.
 *
 * Each polynomial involves:
 *   - Products with coefficient 3 or 6
 *   - Linear terms with coefficient 2 (scaled by two_thirds or neg_two_thirds)
 *
 * TODO: Needs RNS.two_thirds and RNS.neg_two_thirds constants to produce
 * correct results. Currently uses general squaring as fallback.
 */
void rns_fp12_cyclotomic_sqr(rns_fp12_elem out, const rns_fp12_elem a)
{
    /* Fall back to general squaring until cyclotomic constants are generated */
    rns_fp12_sqr(out, a);
}

/*
 * FP12 Frobenius map: out = frobenius(a, n) where n = 1, 2, or 3.
 *
 * Each Frobenius map multiplies specific coefficients by precomputed
 * constants, with some coefficients being negated or swapped.
 *
 * TODO: Needs RNS.frob1/frob2/frob3 constants to produce correct results.
 * Currently delegates to blst's native implementation via conversion.
 */
void rns_fp12_frobenius_map(rns_fp12_elem out, const rns_fp12_elem a,
                             size_t n)
{
    int i;
    vec384fp12 blst_a, blst_out;

    for (i = 0; i < 12; i++)
        rns_to_vec384(blst_a[i/6][(i%6)/2][i%2], &a[i]);

    frobenius_map_fp12(blst_out, blst_a, n);

    for (i = 0; i < 12; i++)
        rns_from_vec384(&out[i], blst_out[i/6][(i%6)/2][i%2]);
}

/*
 * FP12 inverse using tower decomposition.
 *
 * Decomposes FP12 -> FP6 -> FP2 -> FP, delegates base-field FP
 * inversion to blst's ct_inverse_mod_384, then reconstructs.
 *
 * This is the hybrid approach: RNS for tower arithmetic,
 * blst assembly for the single expensive FP inversion.
 *
 * TODO: Port VROOM's tower decomposition (flattened_code.hpp:
 * fp12_flat_inverse_to_fp6, fp6_flat_inverse_to_fp2_c0_c1_c2,
 * fp6_flat_inverse_to_fp2_ret, fp2_flat_inverse_to_fp,
 * fp_flat_inverse_to_fp2, fp2_flat_inverse_to_fp6,
 * fp6_flat_inverse_to_fp12) for ~2.2x speedup on inversion.
 */
void rns_fp12_inverse(rns_fp12_elem out, const rns_fp12_elem a)
{
    int i;
    vec384fp12 blst_a, blst_inv;

    for (i = 0; i < 12; i++)
        rns_to_vec384(blst_a[i/6][(i%6)/2][i%2], &a[i]);

    inverse_fp12(blst_inv, blst_a);

    for (i = 0; i < 12; i++)
        rns_from_vec384(&out[i], blst_inv[i/6][(i%6)/2][i%2]);
}

#endif /* __AVX512IFMA__ && __x86_64__ */
