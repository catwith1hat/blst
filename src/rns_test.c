/*
 * Test program for RNS pairing port.
 * Compares RNS implementations against blst's native operations.
 *
 * Build:
 *   cc -O2 -mavx512ifma -mavx512f -o rns_test src/rns_test.c \
 *      src/server.c build/assembly.S -I src/
 */

#include <stdio.h>
#include <string.h>
#include "point.h"
#include "fields.h"

#if defined(__AVX512IFMA__) && defined(__x86_64__)

#include "rns.h"

/* Exported blst functions */
extern const POINTonE1 BLS12_381_G1;
extern const POINTonE2 BLS12_381_G2;
void blst_p1_to_affine(POINTonE1_affine *out, const POINTonE1 *a);
void blst_p2_to_affine(POINTonE2_affine *out, const POINTonE2 *a);
void blst_fp12_mul(vec384fp12 ret, const vec384fp12 a, const vec384fp12 b);
void blst_fp12_sqr(vec384fp12 ret, const vec384fp12 a);
void blst_fp12_inverse(vec384fp12 ret, const vec384fp12 a);
void blst_miller_loop(vec384fp12 ret, const POINTonE2_affine *Q,
                      const POINTonE1_affine *P);
void blst_final_exp(vec384fp12 ret, const vec384fp12 f);

static int errors = 0;
static int tests = 0;

static int vec384_cmp(const vec384 a, const vec384 b)
{
    return memcmp(a, b, sizeof(vec384));
}

static int vec384fp12_cmp(const vec384fp12 a, const vec384fp12 b)
{
    return memcmp(a, b, sizeof(vec384fp12));
}

static void print_vec384(const char *label, const vec384 v)
{
    const uint64_t *limbs = (const uint64_t *)v;
    int i;
    printf("  %s: 0x", label);
    for (i = 5; i >= 0; i--)
        printf("%016lx", limbs[i]);
    printf("\n");
}

static void print_fp12_diff(const char *name, const vec384fp12 expected,
                            const vec384fp12 actual)
{
    int i;
    for (i = 0; i < 12; i++) {
        if (vec384_cmp(expected[i/6][(i%6)/2][i%2],
                      actual[i/6][(i%6)/2][i%2]) != 0) {
            char label[32];
            sprintf(label, "%s expected[%d]", name, i);
            print_vec384(label, expected[i/6][(i%6)/2][i%2]);
            sprintf(label, "%s actual[%d]  ", name, i);
            print_vec384(label, actual[i/6][(i%6)/2][i%2]);
        }
    }
}

/*
 * Test vec384 <-> RNS round-trip conversion.
 */
static void test_conversion_roundtrip(void)
{
    POINTonE1_affine p1;
    vec384 original, recovered;
    rns_fp rns_val;

    printf("=== vec384 <-> RNS round-trip ===\n");

    blst_p1_to_affine(&p1, &BLS12_381_G1);

    /* Test with G1.X */
    vec_copy(original, p1.X, sizeof(vec384));
    rns_from_vec384(&rns_val, original);
    rns_to_vec384(recovered, &rns_val);

    tests++;
    if (vec384_cmp(original, recovered) == 0) {
        printf("  PASS: G1.X round-trip\n");
    } else {
        printf("  FAIL: G1.X round-trip\n");
        print_vec384("original ", original);
        print_vec384("recovered", recovered);
        errors++;
    }

    /* Test with G1.Y */
    vec_copy(original, p1.Y, sizeof(vec384));
    rns_from_vec384(&rns_val, original);
    rns_to_vec384(recovered, &rns_val);

    tests++;
    if (vec384_cmp(original, recovered) == 0) {
        printf("  PASS: G1.Y round-trip\n");
    } else {
        printf("  FAIL: G1.Y round-trip\n");
        print_vec384("original ", original);
        print_vec384("recovered", recovered);
        errors++;
    }

    printf("\n");
}

/*
 * Test FP12 multiply: RNS vs blst.
 */
static void test_fp12_mul_vs_blst(void)
{
    POINTonE1_affine p1;
    POINTonE2_affine p2;
    vec384fp12 miller_a, miller_b;
    vec384fp12 blst_result, rns_result_blst;
    rns_fp12_elem rns_a, rns_b, rns_result;
    int i;

    printf("=== FP12 multiply: RNS vs blst ===\n");

    blst_p1_to_affine(&p1, &BLS12_381_G1);
    blst_p2_to_affine(&p2, &BLS12_381_G2);

    blst_miller_loop(miller_a, &p2, &p1);
    blst_fp12_sqr(miller_b, miller_a);

    blst_fp12_mul(blst_result, miller_a, miller_b);

    for (i = 0; i < 12; i++) {
        rns_from_vec384(&rns_a[i], miller_a[i/6][(i%6)/2][i%2]);
        rns_from_vec384(&rns_b[i], miller_b[i/6][(i%6)/2][i%2]);
    }

    rns_fp12_mul(rns_result, rns_a, rns_b);

    for (i = 0; i < 12; i++)
        rns_to_vec384(rns_result_blst[i/6][(i%6)/2][i%2], &rns_result[i]);

    tests++;
    if (vec384fp12_cmp(blst_result, rns_result_blst) == 0) {
        printf("  PASS: FP12 mul matches blst\n");
    } else {
        printf("  FAIL: FP12 mul mismatch\n");
        print_fp12_diff("mul", blst_result, rns_result_blst);
        errors++;
    }

    printf("\n");
}

/*
 * Test FP12 squaring: RNS vs blst.
 */
static void test_fp12_sqr_vs_blst(void)
{
    POINTonE1_affine p1;
    POINTonE2_affine p2;
    vec384fp12 miller;
    vec384fp12 blst_result, rns_result_blst;
    rns_fp12_elem rns_a, rns_result;
    int i;

    printf("=== FP12 square: RNS vs blst ===\n");

    blst_p1_to_affine(&p1, &BLS12_381_G1);
    blst_p2_to_affine(&p2, &BLS12_381_G2);
    blst_miller_loop(miller, &p2, &p1);

    blst_fp12_sqr(blst_result, miller);

    for (i = 0; i < 12; i++)
        rns_from_vec384(&rns_a[i], miller[i/6][(i%6)/2][i%2]);

    rns_fp12_sqr(rns_result, rns_a);

    for (i = 0; i < 12; i++)
        rns_to_vec384(rns_result_blst[i/6][(i%6)/2][i%2], &rns_result[i]);

    tests++;
    if (vec384fp12_cmp(blst_result, rns_result_blst) == 0) {
        printf("  PASS: FP12 sqr matches blst\n");
    } else {
        printf("  FAIL: FP12 sqr mismatch\n");
        print_fp12_diff("sqr", blst_result, rns_result_blst);
        errors++;
    }

    printf("\n");
}

/*
 * Test full pairing: RNS vs blst.
 * Note: the RNS pairing currently delegates Miller loop to blst and
 * uses blst for FP12 inverse/frobenius, so this mainly tests the
 * final exponentiation structure and conversions.
 */
static void test_pairing_vs_blst(void)
{
    POINTonE1_affine p1;
    POINTonE2_affine p2;
    vec384fp12 blst_result, rns_result;
    int i;

    printf("=== Full pairing: RNS vs blst ===\n");

    blst_p1_to_affine(&p1, &BLS12_381_G1);
    blst_p2_to_affine(&p2, &BLS12_381_G2);

    blst_miller_loop(blst_result, &p2, &p1);
    blst_final_exp(blst_result, blst_result);

    rns_pairing(rns_result, &p1, &p2);

    tests++;
    if (vec384fp12_cmp(blst_result, rns_result) == 0) {
        printf("  PASS: full pairing matches blst\n");
    } else {
        printf("  FAIL: full pairing mismatch\n");
        print_fp12_diff("pairing", blst_result, rns_result);
        errors++;
    }

    printf("\n");
}

int main(void)
{
    printf("RNS Pairing Port Tests\n");
    printf("======================\n\n");

    test_conversion_roundtrip();
    test_fp12_mul_vs_blst();
    test_fp12_sqr_vs_blst();
    test_pairing_vs_blst();

    printf("======================\n");
    printf("Results: %d/%d tests passed\n", tests - errors, tests);
    if (errors)
        printf("*** %d FAILURES ***\n", errors);

    return errors ? 1 : 0;
}

#else /* no AVX512-IFMA */

int main(void)
{
    printf("RNS tests require AVX512-IFMA support.\n");
    printf("Compile with -mavx512ifma or run on Ice Lake+ hardware.\n");
    return 0;
}

#endif
