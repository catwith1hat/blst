/*
 * Copyright Supranational LLC
 * Licensed under the Apache License, Version 2.0, see LICENSE for details.
 * SPDX-License-Identifier: Apache-2.0
 *
 * RNS Montgomery multiplication with AVX512-IFMA for BLS12-381.
 * Ported from the VROOM research implementation.
 */
#ifndef __BLS12_381_RNS_H__
#define __BLS12_381_RNS_H__

#if defined(__AVX512IFMA__) && defined(__x86_64__)

#include <immintrin.h>
#include <stdint.h>
#include "vect.h"

/*
 * RNS element: 8 residues packed into one __m512i register.
 * Each lane holds a value mod one of 8 coprime ~52-bit moduli.
 */
typedef __m512i rns_elem;

/*
 * Expanded element: residues in two independent moduli sets (m1, m2).
 * This dual representation enables CRNS base conversion.
 */
typedef struct { rns_elem m1, m2; } rns_fp;

/*
 * Wide element: 104-bit intermediate from multiplication,
 * split into high and low 52-bit halves.
 */
typedef struct { rns_elem hi, lo; } rns_wide;

/* FP2 = x + y*omega where omega^2 = -1 */
typedef struct { rns_fp x, y; } rns_fp2;

/* FP12 as 12 base-field elements in flat representation */
typedef rns_fp rns_fp12_elem[12];

/*
 * Precomputed constants for the RNS system.
 * These are fixed for BLS12-381 (p, 8 limbs, 52-bit moduli).
 */
typedef struct {
    /* Two sets of 8 coprime moduli, each close to 2^52 */
    rns_elem moduli1;
    rns_elem moduli2;

    /* t = 2^52 - modulus (per lane), used for mask reduction */
    rns_elem t1;                /* for moduli1 */
    rns_elem t2;                /* for moduli2 */

    /* Montgomery inverse: mont = modulus^(-1) mod 2^52 (per lane) */
    rns_elem mont1;
    rns_elem mont2;

    /* Negated moduli: -modulus mod 2^64 (per lane) */
    rns_elem neg_mod1;
    rns_elem neg_mod2;

    /* t_squared = (2^104) mod modulus = t^2 where t = 2^52 - mod (per lane) */
    rns_elem t_squared1;
    rns_elem t_squared2;

    /* Moduli multiples for min-sub reduction: moduli << k, k=0..3 */
    rns_elem mod1_x1, mod1_x2, mod1_x4, mod1_x8;
    rns_elem mod2_x1, mod2_x2, mod2_x4, mod2_x8;

    /* CRNS base change matrices (8x8), stored as rows */
    rns_elem r1_mat[8];        /* m2 -> m1 conversion */
    rns_elem r2_mat[8];        /* m1 -> m2 conversion */
    rns_elem r1_correction;    /* correction term for r1 */
    rns_elem r2_correction;    /* correction term for r2 */
    rns_elem r1_quotient_est;  /* quotient estimation for r1 */
    rns_elem r2_quotient_est;  /* quotient estimation for r2 */

    /* Radix <-> RNS conversion matrices */
    rns_elem to_rns_mat[8];    /* radix -> RNS (m2) */
    rns_elem to_rns_correction;
    rns_elem to_rns_quotient_est;
    rns_elem from_rns_mat[8];  /* RNS (m2) -> radix */
    rns_elem from_rns_correction;
    rns_elem from_rns_quotient_est;

    /* Precomputed RNS representations of constants */
    rns_fp one;                /* 1 in Montgomery RNS form */
    rns_fp modulus_x3;         /* 3p (used as "1 RNS bound unit") */
    rns_fp modulus_x18;        /* 18p = 6*3p */

    /* Frobenius map constants (17 values) */
    rns_fp frob1[9];           /* frob1_2..frob1_10 */
    rns_fp frob2[4];           /* frob2_1, frob2_2, frob2_3, frob2_5 */
    rns_fp frob3[3];           /* frob3_2, frob3_3, frob3_4 */

    /* FP12 fractional constants */
    rns_fp one_third;
    rns_fp neg_one_third;
    rns_fp two_thirds;
    rns_fp neg_two_thirds;
} rns_consts;

extern const rns_consts RNS;

/* ---- Scalar helpers ---- */

static inline rns_elem rns_set1(uint64_t v)
{
    return _mm512_set1_epi64((long long)v);
}

static inline rns_elem rns_zero(void)
{
    return _mm512_setzero_si512();
}

static inline rns_elem rns_load(const uint64_t a[8])
{
    return _mm512_loadu_si512((const void *)a);
}

static inline void rns_store(uint64_t out[8], rns_elem a)
{
    _mm512_storeu_si512((void *)out, a);
}

/* ---- Arithmetic on rns_elem (per-lane, mod individual moduli) ---- */

static inline rns_elem rns_add(rns_elem a, rns_elem b)
{
    return _mm512_add_epi64(a, b);
}

static inline rns_elem rns_sub(rns_elem a, rns_elem b)
{
    return _mm512_sub_epi64(a, b);
}

static inline rns_elem rns_and(rns_elem a, rns_elem b)
{
    return _mm512_and_si512(a, b);
}

static inline rns_elem rns_srli(rns_elem a, int bits)
{
    return _mm512_srli_epi64(a, bits);
}

static inline rns_elem rns_slli(rns_elem a, int bits)
{
    return _mm512_slli_epi64(a, bits);
}

/* Unsigned min per lane */
static inline rns_elem rns_min(rns_elem a, rns_elem b)
{
    return _mm512_min_epu64(a, b);
}

/* 52-bit low multiply-add: acc + (a * b)[51:0] */
static inline rns_elem rns_madd52lo(rns_elem acc, rns_elem a, rns_elem b)
{
    return _mm512_madd52lo_epu64(acc, a, b);
}

/* 52-bit high multiply-add: acc + (a * b)[103:52] */
static inline rns_elem rns_madd52hi(rns_elem acc, rns_elem a, rns_elem b)
{
    return _mm512_madd52hi_epu64(acc, a, b);
}

/* mullo: returns low 52 bits of a*b */
static inline rns_elem rns_mullo(rns_elem a, rns_elem b)
{
    return rns_madd52lo(rns_zero(), a, b);
}

/* mulhi: returns bits [103:52] of a*b */
static inline rns_elem rns_mulhi(rns_elem a, rns_elem b)
{
    return rns_madd52hi(rns_zero(), a, b);
}

/* Constant-time select: returns a if sel, else b */
static inline rns_elem rns_select(rns_elem a, rns_elem b, int sel)
{
    __mmask8 mask = sel ? 0xFF : 0x00;
    return _mm512_mask_blend_epi64(mask, b, a);
}

/* ---- Elementwise Montgomery reduction ---- */

/*
 * "Small" Montgomery reduction: assumes hi, lo are both < 2^52.
 * Computes: result = (hi * 2^52 + lo) * 2^{-52} mod modulus
 *
 * Algorithm (from VROOM):
 *   q = lo * mont_inv mod 2^52
 *   h = (q * modulus) >> 52
 *   c = hi - h
 *   result = min(c, c + modulus)  // conditional add if underflow
 */
static inline rns_elem rns_reduce_small(rns_elem hi, rns_elem lo,
                                         rns_elem mont_inv,
                                         rns_elem moduli)
{
    rns_elem q = rns_mullo(lo, mont_inv);
    rns_elem h = rns_mulhi(q, moduli);
    rns_elem c = rns_sub(hi, h);
    /* If hi < h, c wraps to ~2^64; c + moduli wraps back to small value */
    return rns_min(c, rns_add(c, moduli));
}

/*
 * "Full" Montgomery reduction: handles hi values beyond 52 bits
 * (accumulated from multiple multiply-adds).
 *
 * Algorithm (from VROOM):
 *   1. Split hi into hi[63:52] and hi[51:0]
 *   2. Fold hi[63:52] back using t_squared = 2^104 mod modulus
 *   3. Apply reduce_small on the folded result
 */
static inline rns_elem rns_reduce_full(rns_elem hi, rns_elem lo,
                                        rns_elem mont_inv,
                                        rns_elem moduli,
                                        rns_elem t_squared)
{
    rns_elem mask52 = rns_set1((1ULL << 52) - 1);

    /* Split hi: overflow part and 52-bit remainder */
    rns_elem hi_hi = rns_srli(hi, 52);
    rns_elem hi_rem = rns_and(hi, mask52);

    /* Fold overflow into lo: lo_acc = lo + (hi_hi * t_squared) mod 2^52 */
    rns_elem lo_acc = rns_madd52lo(lo, hi_hi, t_squared);

    /* Split lo_acc into carry and remainder */
    rns_elem lo_hi = rns_srli(lo_acc, 52);
    rns_elem lo_rem = rns_and(lo_acc, mask52);

    /* New hi = hi_rem + carry, then conditional subtract moduli */
    rns_elem hi_acc = rns_add(hi_rem, lo_hi);
    rns_elem hi_cor = rns_min(hi_acc, rns_sub(hi_acc, moduli));

    /* Final Montgomery step */
    return rns_reduce_small(hi_cor, lo_rem, mont_inv, moduli);
}

/* Reduce with moduli set 1 */
static inline rns_elem rns_reduce1(rns_elem hi, rns_elem lo)
{
    return rns_reduce_full(hi, lo, RNS.mont1, RNS.moduli1, RNS.t_squared1);
}

/* Reduce with moduli set 2 */
static inline rns_elem rns_reduce2(rns_elem hi, rns_elem lo)
{
    return rns_reduce_full(hi, lo, RNS.mont2, RNS.moduli2, RNS.t_squared2);
}

/* Mask-reduce: for values up to ~4*modulus, reduce via mask+mullo */
static inline rns_elem rns_mask_reduce(rns_elem a, rns_elem t,
                                        rns_elem mod_x1)
{
    rns_elem mask52 = rns_set1((1ULL << 52) - 1);
    rns_elem lo = rns_and(a, mask52);
    rns_elem hi = rns_srli(a, 52);
    rns_elem result = rns_madd52lo(lo, hi, t);
    /* min-sub to get into [0, modulus) */
    result = rns_min(result, rns_sub(result, mod_x1));
    return result;
}

/* Min-sub chain: subtract modulus multiples until in range */
static inline rns_elem rns_minsub(rns_elem a, rns_elem mod_x1,
                                   rns_elem mod_x2, rns_elem mod_x4,
                                   rns_elem mod_x8, int upper_bound)
{
    if (upper_bound > 8)
        a = rns_min(a, rns_sub(a, mod_x8));
    if (upper_bound > 4)
        a = rns_min(a, rns_sub(a, mod_x4));
    if (upper_bound > 2)
        a = rns_min(a, rns_sub(a, mod_x2));
    if (upper_bound > 1)
        a = rns_min(a, rns_sub(a, mod_x1));
    return a;
}

/* Full reduce to [0, modulus): mask reduce + min-sub */
static inline rns_elem rns_full_reduce1(rns_elem a)
{
    rns_elem r = rns_mask_reduce(a, RNS.t1, RNS.mod1_x1);
    return rns_min(r, rns_sub(r, RNS.mod1_x1));
}

static inline rns_elem rns_full_reduce2(rns_elem a)
{
    rns_elem r = rns_mask_reduce(a, RNS.t2, RNS.mod2_x1);
    return rns_min(r, rns_sub(r, RNS.mod2_x1));
}

/* ---- CRNS base change ---- */

/*
 * Change base: given an element in one moduli set, compute
 * its representation in the other moduli set.
 *
 * This is a matrix-vector multiply mod the target moduli,
 * using the precomputed CRNS conversion matrix.
 *
 * Input:  src = element in source moduli set (8 residues)
 *         prev_acc = accumulator from previous multiplication (wide)
 * Output: element in target moduli set
 *
 * The operation is: result = sum_i(mat[i] * src_lane_i) + correction
 * where each mat[i] row is broadcast-multiplied by the i-th lane of src.
 */
static inline void rns_change_base(rns_elem *out_hi, rns_elem *out_lo,
                                    rns_elem src,
                                    rns_elem prev_hi, rns_elem prev_lo,
                                    const rns_elem mat[8],
                                    rns_elem correction,
                                    rns_elem quotient_est,
                                    rns_elem target_mod,
                                    rns_elem target_neg_mod,
                                    rns_elem target_mont)
{
    rns_elem acc_lo = prev_lo;
    rns_elem acc_hi = prev_hi;

    /* Extract scalar lanes from src for quotient estimation */
    uint64_t scalars[8];
    rns_store(scalars, src);

    /* Extract quotient estimation values */
    uint64_t qe[8];
    rns_store(qe, quotient_est);

    /* Accumulate matrix-vector product and quotient estimation */
    unsigned __int128 k_raw = 0;
    __m512i idx;
    int i;

    for (i = 0; i < 8; i++) {
        idx = _mm512_set1_epi64(i);
        rns_elem si = _mm512_permutexvar_epi64(idx, src);
        acc_lo = rns_madd52lo(acc_lo, si, mat[i]);
        acc_hi = rns_madd52hi(acc_hi, si, mat[i]);
        k_raw += (unsigned __int128)scalars[i] * (unsigned __int128)qe[i];
    }

    /* Quotient correction: k = k_raw >> 64, then acc += k * correction */
    uint64_t k = (uint64_t)(k_raw >> 64);

    /* Split k into 52-bit low and remaining high parts for IFMA */
    rns_elem k_lo = rns_set1(k & ((1ULL << 52) - 1));
    rns_elem k_hi = rns_set1(k >> 52);

    /* acc += correction * k_lo (uses both low and high 52-bit products) */
    acc_lo = rns_madd52lo(acc_lo, correction, k_lo);
    acc_hi = rns_madd52hi(acc_hi, correction, k_lo);

    /* acc_hi += correction * k_hi (k_hi contributes at 52-bit offset) */
    acc_hi = rns_madd52lo(acc_hi, correction, k_hi);

    /* Handle mulhi(correction, k_hi) which lands at bit 104+ */
    {
        rns_elem overflow = rns_mulhi(correction, k_hi);
        acc_hi = rns_add(acc_hi, rns_slli(overflow, 52));
    }

    *out_hi = acc_hi;
    *out_lo = acc_lo;
}

/* ---- rns_fp operations (dual moduli) ---- */

static inline rns_fp rns_fp_zero(void)
{
    rns_fp r;
    r.m1 = rns_zero();
    r.m2 = rns_zero();
    return r;
}

static inline rns_fp rns_fp_add(rns_fp a, rns_fp b)
{
    rns_fp r;
    r.m1 = rns_add(a.m1, b.m1);
    r.m2 = rns_add(a.m2, b.m2);
    return r;
}

static inline rns_fp rns_fp_sub(rns_fp a, rns_fp b)
{
    rns_fp r;
    r.m1 = rns_sub(a.m1, b.m1);
    r.m2 = rns_sub(a.m2, b.m2);
    return r;
}

/* Double: a + a */
static inline rns_fp rns_fp_dbl(rns_fp a)
{
    return rns_fp_add(a, a);
}

/* Triple: a + a + a */
static inline rns_fp rns_fp_tpl(rns_fp a)
{
    return rns_fp_add(rns_fp_dbl(a), a);
}

/* Shift left by k bits (multiply by 2^k) */
static inline rns_fp rns_fp_shl(rns_fp a, int k)
{
    rns_fp r;
    r.m1 = rns_slli(a.m1, k);
    r.m2 = rns_slli(a.m2, k);
    return r;
}

/* Multiply by 12: (a * 3) << 2 */
static inline rns_fp rns_fp_mul12(rns_fp a)
{
    return rns_fp_shl(rns_fp_tpl(a), 2);
}

/* Negate: moduli - a (elementwise) */
static inline rns_fp rns_fp_neg(rns_fp a)
{
    rns_fp r;
    r.m1 = rns_sub(RNS.mod1_x1, a.m1);
    r.m2 = rns_sub(RNS.mod2_x1, a.m2);
    return r;
}

/* Standard negate: negate then add 3p to ensure positive, then reduce */
static inline rns_fp rns_fp_std_neg(rns_fp a)
{
    rns_fp neg = rns_fp_neg(a);
    rns_fp r = rns_fp_add(neg, RNS.modulus_x3);
    r.m1 = rns_full_reduce1(r.m1);
    r.m2 = rns_full_reduce2(r.m2);
    return r;
}

/* Elementwise reduce both moduli sets to [0, modulus) */
static inline rns_fp rns_fp_reduce(rns_fp a)
{
    rns_fp r;
    r.m1 = rns_full_reduce1(a.m1);
    r.m2 = rns_full_reduce2(a.m2);
    return r;
}

/*
 * Multiply two rns_fp elements, producing wide results.
 * Returns (hi1, lo1, hi2, lo2) for the two moduli sets.
 */
static inline void rns_fp_mul_wide(rns_elem *hi1, rns_elem *lo1,
                                    rns_elem *hi2, rns_elem *lo2,
                                    rns_fp a, rns_fp b)
{
    *lo1 = rns_mullo(a.m1, b.m1);
    *hi1 = rns_mulhi(a.m1, b.m1);
    *lo2 = rns_mullo(a.m2, b.m2);
    *hi2 = rns_mulhi(a.m2, b.m2);
}

/* Multiply-accumulate: acc += a * b (wide) */
static inline void rns_fp_mulacc(rns_elem *hi1, rns_elem *lo1,
                                  rns_elem *hi2, rns_elem *lo2,
                                  rns_fp a, rns_fp b)
{
    *lo1 = rns_madd52lo(*lo1, a.m1, b.m1);
    *hi1 = rns_madd52hi(*hi1, a.m1, b.m1);
    *lo2 = rns_madd52lo(*lo2, a.m2, b.m2);
    *hi2 = rns_madd52hi(*hi2, a.m2, b.m2);
}

/*
 * Batch reduce-expand: the core CRNS pipeline.
 * Takes N wide products (hi, lo per moduli set) and produces N
 * fully reduced rns_fp elements.
 *
 * For each element:
 *   1. Elementwise reduce m1 wide -> m1 narrow
 *   2. CRNS base change m1 -> m2 (using accumulated m2 wide as input)
 *   3. Elementwise reduce the base-changed m2
 *   4. CRNS base change m2 -> m1 to recover full expanded form
 */
void rns_batch_reduce_expand(rns_fp out[], int n,
                              const rns_elem hi1[], const rns_elem lo1[],
                              const rns_elem hi2[], const rns_elem lo2[]);

/*
 * Modular multiply: full pipeline for a single multiply.
 * out = a * b mod p (in RNS Montgomery form).
 */
static inline rns_fp rns_fp_modmul(rns_fp a, rns_fp b)
{
    rns_elem hi1, lo1, hi2, lo2;
    rns_fp_mul_wide(&hi1, &lo1, &hi2, &lo2, a, b);

    rns_fp out;
    rns_batch_reduce_expand(&out, 1, &hi1, &lo1, &hi2, &lo2);
    return out;
}

/* Constant-time select: returns a if sel!=0, else b */
static inline rns_fp rns_fp_cselect(rns_fp a, rns_fp b, int sel)
{
    rns_fp r;
    r.m1 = rns_select(a.m1, b.m1, sel);
    r.m2 = rns_select(a.m2, b.m2, sel);
    return r;
}

/* ---- Conversion: vec384 <-> RNS ---- */

/*
 * Convert a blst vec384 (6x64-bit Montgomery form) to RNS representation.
 * The input is first converted out of Montgomery form, then re-chunked
 * into 8x52-bit limbs, then mapped into the RNS moduli sets.
 */
void rns_from_vec384(rns_fp *out, const vec384 a);

/*
 * Convert an RNS element back to blst vec384 (Montgomery form).
 */
void rns_to_vec384(vec384 out, const rns_fp *a);

/* ---- FP12 RNS operations ---- */

void rns_fp12_mul(rns_fp12_elem out, const rns_fp12_elem a,
                  const rns_fp12_elem b);
void rns_fp12_sqr(rns_fp12_elem out, const rns_fp12_elem a);
void rns_fp12_cyclotomic_sqr(rns_fp12_elem out, const rns_fp12_elem a);
void rns_fp12_conjugate(rns_fp12_elem out, const rns_fp12_elem a);
void rns_fp12_frobenius_map(rns_fp12_elem out, const rns_fp12_elem a,
                             size_t n);
void rns_fp12_inverse(rns_fp12_elem out, const rns_fp12_elem a);

/* ---- Miller loop and pairing ---- */

void rns_miller_loop(rns_fp12_elem out,
                     const vec384 Px, const vec384 Py,
                     const vec384x Q_x, const vec384x Q_y);

void rns_final_exp(rns_fp12_elem out, const rns_fp12_elem f);

void rns_pairing(vec384fp12 out,
                 const POINTonE1_affine *P,
                 const POINTonE2_affine *Q);

#endif /* __AVX512IFMA__ && __x86_64__ */
#endif /* __BLS12_381_RNS_H__ */
