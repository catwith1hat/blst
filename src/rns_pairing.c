/*
 * Copyright Supranational LLC
 * Licensed under the Apache License, Version 2.0, see LICENSE for details.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Miller loop, final exponentiation, and top-level pairing
 * using RNS Montgomery multiplication with AVX512-IFMA.
 *
 * Ported from VROOM's miller.hpp, final_exponentiation.hpp, pairing.hpp.
 */
#include "rns.h"

#if defined(__AVX512IFMA__) && defined(__x86_64__)

#include "point.h"
#include "fields.h"
#include "consts.h"

/* ---- FP2 helpers for Miller loop ---- */

typedef struct {
    rns_fp x, y, minus_y;   /* precomputed negation for products */
} rns_fp2n;

/* FP2 multiply: (a.x + a.y*w) * (b.x + b.y*w) where w^2 = -1
 * result.x = a.x*b.x - a.y*b.y = a.x*b.x + a.minus_y*b.y
 * result.y = a.x*b.y + a.y*b.x
 *
 * Returns 4 wide accumulators for the x and y parts.
 */
static void rns_fp2n_mul(rns_elem *xh1, rns_elem *xl1,
                          rns_elem *xh2, rns_elem *xl2,
                          rns_elem *yh1, rns_elem *yl1,
                          rns_elem *yh2, rns_elem *yl2,
                          const rns_fp2n *a, const rns_fp2 *b)
{
    /* x = a.x * b.x + a.minus_y * b.y */
    rns_fp_mul_wide(xh1, xl1, xh2, xl2, a->x, b->x);
    rns_fp_mulacc(xh1, xl1, xh2, xl2, a->minus_y, b->y);

    /* y = a.x * b.y + a.y * b.x */
    rns_fp_mul_wide(yh1, yl1, yh2, yl2, a->x, b->y);
    rns_fp_mulacc(yh1, yl1, yh2, yl2, a->y, b->x);
}

/* FP2 square using precomputed negation */
static void rns_fp2n_sqr(rns_elem *xh1, rns_elem *xl1,
                          rns_elem *xh2, rns_elem *xl2,
                          rns_elem *yh1, rns_elem *yl1,
                          rns_elem *yh2, rns_elem *yl2,
                          const rns_fp2n *a)
{
    /* x = a.x^2 - a.y^2 = a.x * a.x + a.minus_y * a.y */
    rns_fp_mul_wide(xh1, xl1, xh2, xl2, a->x, a->x);
    rns_fp_mulacc(xh1, xl1, xh2, xl2, a->minus_y, a->y);

    /* y = 2 * a.x * a.y */
    rns_fp_mul_wide(yh1, yl1, yh2, yl2, a->x, a->y);
    /* Double: shift left by 1 */
    *yl1 = rns_slli(*yl1, 1);
    *yh1 = rns_slli(*yh1, 1);
    *yl2 = rns_slli(*yl2, 1);
    *yh2 = rns_slli(*yh2, 1);
}

/* ---- Projective point in FP2 (for E2/G2) ---- */

typedef struct {
    rns_fp2 x, y, z;
} rns_proj_fp2;

/* ---- Miller loop double step ---- */

/*
 * Combined point doubling and line evaluation.
 * Ported from VROOM's Miller::double_step().
 *
 * Input:  P = (X:Y:Z) on E2 in projective coordinates
 *         E1X, E1Y = affine G1 point coordinates
 *         three_E1X = 3 * E1X (precomputed)
 *         minus2_E1Y = -2 * E1Y (precomputed)
 * Output: 2P (updated projective point)
 *         line coefficients folded into f (the FP12 accumulator)
 *
 * TODO: Full implementation following VROOM's double_step.
 */

/* ---- Miller loop add step ---- */

/*
 * Combined point addition and line evaluation.
 * Ported from VROOM's Miller::add_step().
 *
 * TODO: Full implementation following VROOM's add_step.
 */

/* ---- Miller loop ---- */

/*
 * Compute the Miller loop for the optimal ate pairing on BLS12-381.
 *
 * The BLS12-381 parameter is x = -0xd201000000010000
 * Binary: groups of [2, 3, 9, 32, 16] doublings + single additions.
 *
 * TODO: Full implementation following VROOM's miller_loop().
 * For now, this is a placeholder that delegates to blst's Miller loop.
 */
void rns_miller_loop(rns_fp12_elem out,
                     const vec384 Px, const vec384 Py,
                     const vec384x Q_x, const vec384x Q_y)
{
    int i;

    /* Placeholder: use blst's native Miller loop then convert */
    POINTonE1_affine P;
    POINTonE2_affine Q;

    vec_copy(P.X, Px, sizeof(vec384));
    vec_copy(P.Y, Py, sizeof(vec384));
    vec_copy(Q.X, Q_x, sizeof(vec384x));
    vec_copy(Q.Y, Q_y, sizeof(vec384x));

    vec384fp12 f;
    miller_loop_n(f, &Q, &P, 1);

    for (i = 0; i < 12; i++)
        rns_from_vec384(&out[i], f[i/6][(i%6)/2][i%2]);
}

/* ---- Final exponentiation ---- */

/*
 * mul_n_sqr: multiply two FP12 elements, then square n times.
 * Used as a building block for raise_to_z().
 */
static void rns_mul_n_sqr(rns_fp12_elem out,
                           const rns_fp12_elem a,
                           const rns_fp12_elem b,
                           int n)
{
    int i;
    rns_fp12_mul(out, a, b);
    for (i = 0; i < n; i++)
        rns_fp12_cyclotomic_sqr(out, out);
}

/*
 * raise_to_z_div_by_2: raise to (z/2) where z = -0xd201000000010000.
 * Uses addition chain: [1, 2, 3, 9, 32, 16-1] doublings + multiplies.
 * Final conjugate (since z is negative).
 *
 * Ported from VROOM's final_exponentiation.hpp.
 */
static void rns_raise_to_z_div2(rns_fp12_elem out,
                                 const rns_fp12_elem a)
{
    rns_fp12_elem ret;

    rns_fp12_cyclotomic_sqr(ret, a);        /* a^2 */
    rns_mul_n_sqr(ret, ret, a, 2);          /* a^(2+1) then ^4 */
    rns_mul_n_sqr(ret, ret, a, 3);          /* ... */
    rns_mul_n_sqr(ret, ret, a, 9);
    rns_mul_n_sqr(ret, ret, a, 32);
    rns_mul_n_sqr(ret, ret, a, 16 - 1);
    rns_fp12_conjugate(out, ret);           /* negate (z < 0) */
}

/*
 * raise_to_z: raise to z = -0xd201000000010000.
 * = raise_to_z_div2 then square once more.
 */
static void rns_raise_to_z(rns_fp12_elem out, const rns_fp12_elem a)
{
    rns_raise_to_z_div2(out, a);
    rns_fp12_cyclotomic_sqr(out, out);
}

/*
 * Final exponentiation: hard part.
 *
 * Ported from VROOM's final_exp_after_inverse().
 * Input: f and f_inverse (the FP12 element and its inverse).
 * Output: f^((p^12 - 1) / r) = the final pairing value.
 */
static void rns_final_exp_hard(rns_fp12_elem out,
                                const rns_fp12_elem f,
                                const rns_fp12_elem f_inv)
{
    rns_fp12_elem f_conj, ret1, frob2_ret1, ret2, ret2_sqr;
    rns_fp12_elem y0_to_z, y0_to_z_div2, ret2_conj;
    rns_fp12_elem y1_mul_y3, y1_mul_y3_conj, y1_final;
    rns_fp12_elem y1_to_z, y2_to_z, y1_final_conj;
    rns_fp12_elem y3_mul_y1, y1_frob3, y1_to_z_frob2, y1_mul_y2;
    rns_fp12_elem y3_to_z, y2_mul_y0, y2_mul_ret;
    rns_fp12_elem y1_mul_y2_final, y3_frob1;

    /* Easy part: conjugate * inverse * frobenius_2 */
    rns_fp12_conjugate(f_conj, f);
    rns_fp12_mul(ret1, f_conj, f_inv);
    rns_fp12_frobenius_map(frob2_ret1, ret1, 2);
    rns_fp12_mul(ret2, frob2_ret1, ret1);

    /* Hard part */
    rns_fp12_cyclotomic_sqr(ret2_sqr, ret2);

    rns_raise_to_z(y0_to_z, ret2_sqr);
    rns_raise_to_z_div2(y0_to_z_div2, y0_to_z);

    rns_fp12_conjugate(ret2_conj, ret2);
    rns_fp12_mul(y1_mul_y3, ret2_conj, y0_to_z);
    rns_fp12_conjugate(y1_mul_y3_conj, y1_mul_y3);
    rns_fp12_mul(y1_final, y1_mul_y3_conj, y0_to_z_div2);

    rns_raise_to_z(y1_to_z, y1_final);
    rns_raise_to_z(y2_to_z, y1_to_z);

    rns_fp12_conjugate(y1_final_conj, y1_final);
    rns_fp12_mul(y3_mul_y1, y2_to_z, y1_final_conj);

    rns_fp12_frobenius_map(y1_frob3, y1_final, 3);
    rns_fp12_frobenius_map(y1_to_z_frob2, y1_to_z, 2);
    rns_fp12_mul(y1_mul_y2, y1_frob3, y1_to_z_frob2);

    rns_raise_to_z(y3_to_z, y3_mul_y1);
    rns_fp12_mul(y2_mul_y0, y3_to_z, ret2_sqr);
    rns_fp12_mul(y2_mul_ret, y2_mul_y0, ret2);
    rns_fp12_mul(y1_mul_y2_final, y1_mul_y2, y2_mul_ret);
    rns_fp12_frobenius_map(y3_frob1, y3_mul_y1, 1);
    rns_fp12_mul(out, y1_mul_y2_final, y3_frob1);
}

/*
 * Full final exponentiation: easy part + hard part.
 */
void rns_final_exp(rns_fp12_elem out, const rns_fp12_elem f)
{
    rns_fp12_elem f_inv;
    rns_fp12_inverse(f_inv, f);
    rns_final_exp_hard(out, f, f_inv);
}

/*
 * Top-level pairing: Miller loop + final exponentiation.
 *
 * Inputs: P in G1 (affine), Q in G2 (affine), both in blst format.
 * Output: pairing result in blst vec384fp12 format.
 */
void rns_pairing(vec384fp12 out,
                 const POINTonE1_affine *P,
                 const POINTonE2_affine *Q)
{
    rns_fp12_elem f, result;
    int i;

    /* Miller loop */
    rns_miller_loop(f, P->X, P->Y, Q->X, Q->Y);

    /* Final exponentiation */
    rns_final_exp(result, f);

    /* Convert back to blst format */
    for (i = 0; i < 12; i++)
        rns_to_vec384(out[i/6][(i%6)/2][i%2], &result[i]);
}

#endif /* __AVX512IFMA__ && __x86_64__ */
