/*
 * Copyright Supranational LLC
 * Licensed under the Apache License, Version 2.0, see LICENSE for details.
 * SPDX-License-Identifier: Apache-2.0
 *
 * RNS operations: batch reduce-expand pipeline and vec384 conversion.
 * Ported from VROOM's bounded_ring.hpp, changebase.hpp, conversion.hpp.
 */
#include "rns.h"

#if defined(__AVX512IFMA__) && defined(__x86_64__)

#include "fields.h"
#include "consts.h"

/*
 * Batch reduce-expand: the core CRNS pipeline.
 *
 * For each of the n elements:
 *   1. Elementwise reduce m1 (wide -> narrow via Montgomery)
 *   2. CRNS base change: m1_narrow -> m2 accumulator (using r1 matrix)
 *      combined with the m2 wide product
 *   3. Elementwise reduce the result to get m2 narrow
 *   4. CRNS base change: m2_narrow -> m1 (using r2 matrix)
 *      to recover the full expanded representation
 *
 * This implements VROOM's batch_reduce followed by batch_expand.
 */
void rns_batch_reduce_expand(rns_fp out[], int n,
                              const rns_elem hi1[], const rns_elem lo1[],
                              const rns_elem hi2[], const rns_elem lo2[])
{
    int i;

    for (i = 0; i < n; i++) {
        /*
         * Step 1: Elementwise reduce m1 wide product
         * This gets the m1 residues into a small range for base change.
         */
        rns_elem m1_reduced = rns_reduce1(hi1[i], lo1[i]);

        /*
         * Step 2: CRNS base change m1 -> m2
         * We pass the m2 wide product as the accumulator, so the
         * base change adds to it (fused multiply-accumulate).
         */
        rns_elem cb_hi, cb_lo;
        rns_change_base(&cb_hi, &cb_lo, m1_reduced,
                        hi2[i], lo2[i],
                        RNS.r1_mat,
                        RNS.r1_correction,
                        RNS.r1_quotient_est,
                        RNS.moduli2,
                        RNS.neg_mod2,
                        RNS.mont2);

        /*
         * Step 3: Elementwise reduce the combined result to get m2
         */
        rns_elem m2_reduced = rns_reduce2(cb_hi, cb_lo);

        /*
         * Step 4: CRNS base change m2 -> m1 to recover full form
         * No accumulator input here (start from zero).
         */
        rns_elem r2_hi, r2_lo;
        rns_change_base(&r2_hi, &r2_lo, m2_reduced,
                        rns_zero(), rns_zero(),
                        RNS.r2_mat,
                        RNS.r2_correction,
                        RNS.r2_quotient_est,
                        RNS.moduli1,
                        RNS.neg_mod1,
                        RNS.mont1);

        rns_elem m1_final = rns_reduce1(r2_hi, r2_lo);

        out[i].m1 = m1_final;
        out[i].m2 = m2_reduced;
    }
}

/*
 * Convert a vec384 element (6x64-bit limbs, Montgomery form)
 * to RNS representation.
 *
 * Steps:
 *   1. Convert out of Montgomery form: from_fp(temp, a)
 *   2. Re-chunk 384 bits from 6x64-bit to 8x52-bit limbs
 *   3. Map into RNS moduli via CRNS conversion matrix (-> m2)
 *   4. Recover m1 via base change
 */
void rns_from_vec384(rns_fp *out, const vec384 a)
{
    vec384 normal;
    uint64_t digits[8];
    const uint64_t *limbs = (const uint64_t *)a;

    /* Step 1: Convert from Montgomery form */
    from_fp(normal, a);
    limbs = (const uint64_t *)normal;

    /* Step 2: Re-chunk 6x64-bit -> 8x52-bit */
    const uint64_t MASK52 = (1ULL << 52) - 1;

    digits[0] = limbs[0] & MASK52;
    digits[1] = ((limbs[0] >> 52) | (limbs[1] << 12)) & MASK52;
    digits[2] = ((limbs[1] >> 40) | (limbs[2] << 24)) & MASK52;
    digits[3] = ((limbs[2] >> 28) | (limbs[3] << 36)) & MASK52;
    digits[4] = ((limbs[3] >> 16) | (limbs[4] << 48)) & MASK52;
    digits[5] = (limbs[4] >> 4) & MASK52;
    digits[6] = ((limbs[4] >> 56) | (limbs[5] << 8)) & MASK52;
    digits[7] = (limbs[5] >> 44) & MASK52;

    rns_elem input = rns_load(digits);

    /* Step 3: Map into RNS m2 via conversion matrix */
    rns_elem cb_hi, cb_lo;
    rns_change_base(&cb_hi, &cb_lo, input,
                    rns_zero(), rns_zero(),
                    RNS.to_rns_mat,
                    RNS.to_rns_correction,
                    RNS.to_rns_quotient_est,
                    RNS.moduli2,
                    RNS.neg_mod2,
                    RNS.mont2);

    out->m2 = rns_reduce2(cb_hi, cb_lo);

    /* Step 4: Recover m1 via base change m2 -> m1 */
    rns_elem r2_hi, r2_lo;
    rns_change_base(&r2_hi, &r2_lo, out->m2,
                    rns_zero(), rns_zero(),
                    RNS.r2_mat,
                    RNS.r2_correction,
                    RNS.r2_quotient_est,
                    RNS.moduli1,
                    RNS.neg_mod1,
                    RNS.mont1);

    out->m1 = rns_reduce1(r2_hi, r2_lo);
}

/*
 * Convert an RNS element back to vec384 (Montgomery form).
 *
 * Steps:
 *   1. CRNS base change from m2 to radix representation (8x52-bit)
 *   2. Elementwise reduce the result
 *   3. Re-pack 8x52-bit -> 6x64-bit with carry propagation
 *   4. Reduce mod p and convert back to Montgomery form
 */
void rns_to_vec384(vec384 out, const rns_fp *a)
{
    rns_elem cb_hi, cb_lo;
    uint64_t d_hi[8], d_lo[8], digits[9];
    int i;

    /* Step 1: CRNS from m2 to radix */
    rns_change_base(&cb_hi, &cb_lo, a->m2,
                    rns_zero(), rns_zero(),
                    RNS.from_rns_mat,
                    RNS.from_rns_correction,
                    RNS.from_rns_quotient_est,
                    /* from_rns doesn't do modular reduction, target is radix */
                    rns_zero(),  /* not used for radix output */
                    rns_zero(),
                    rns_zero());

    /* Step 2: Extract digits */
    rns_store(d_lo, cb_lo);
    rns_store(d_hi, cb_hi);

    /* Combine hi and lo parts */
    digits[0] = d_lo[0];
    for (i = 1; i < 8; i++)
        digits[i] = d_hi[i - 1] + d_lo[i];
    digits[8] = d_hi[7];

    /*
     * Step 3: Reconstruct sum = Σ digits[i] * 2^(52*i) into a vec768.
     * Following VROOM's from_vec(): interleave even/odd digits at
     * byte offsets to build a ~468-bit value, then use carry-propagated
     * addition to form the final vec768.
     */
    {
        vec768 n_even, n_odd, sum;
        uint8_t *even_bytes = (uint8_t *)n_even;
        uint8_t *odd_bytes  = (uint8_t *)n_odd;
        vec_zero(n_even, sizeof(vec768));
        vec_zero(n_odd,  sizeof(vec768));

        /* Even digits (0,2,4,6,8) at 104-bit = 13-byte stride */
        for (i = 0; i < 9; i += 2)
            *(uint64_t *)(even_bytes + (i / 2) * 13) = digits[i];

        /* Odd digits (1,3,5,7) at 52-bit offset from even positions.
         * 52 bits = 6 bytes + 4 bits, so shift left by 4 bits and
         * write at byte offset 6 within each 13-byte group. */
        for (i = 1; i < 8; i += 2)
            *(uint64_t *)(odd_bytes + (i / 2) * 13 + 6) = digits[i] << 4;

        /* Add with carry propagation */
        {
            limb_t *ep = (limb_t *)n_even;
            limb_t *op = (limb_t *)n_odd;
            limb_t *sp = (limb_t *)sum;
            limb_t carry = 0;
            for (i = 0; i < (int)(sizeof(vec768)/sizeof(limb_t)); i++) {
                limb_t a = ep[i], b = op[i];
                limb_t s = a + b + carry;
                carry = (s < a) || (carry && s == a) ? 1 : 0;
                sp[i] = s;
            }
        }

        /*
         * Step 4: Reduce to blst Montgomery form.
         * Following VROOM's from_vec(montgomery=true):
         *   temp = redc_fp(sum)          → sum * R^{-1} mod p
         *   prod = temp * RR
         *   ret  = redc_fp(prod)         → sum mod p  (normal form)
         *   prod2 = ret * RR
         *   out  = redc_fp(prod2)        → sum * R mod p  (Montgomery)
         */
        vec384 temp, normal;
        vec768 prod;

        redc_fp(temp, sum);              /* temp = sum * R^{-1} mod p */
        mul_384(prod, temp, BLS12_381_RR);
        redc_fp(normal, prod);           /* normal = sum mod p */
        mul_384(prod, normal, BLS12_381_RR);
        redc_fp(out, prod);              /* out = sum * R mod p (Montgomery) */
    }
}

#endif /* __AVX512IFMA__ && __x86_64__ */
