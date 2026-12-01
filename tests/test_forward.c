#include "forward.h"
#include "network.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

static int failures = 0;

static float sigmoid_ref(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static void check(const char *what, float got, float want) {
    float diff = fabsf(got - want);
    if (diff > 1e-5f) {
        printf("  FAIL %-28s got %10.6f  want %10.6f\n", what, got, want);
        failures++;
    } else {
        printf("  ok   %-28s %10.6f\n", what, got);
    }
}

/*
 * Test 1 — deterministic hand-check.
 *
 * We overwrite the random weights with values chosen so the arithmetic is
 * verifiable by hand. This is the test that actually proves the matrix
 * plumbing is right; the XOR sweep below only shows it doesn't crash.
 *
 * Layer 0 (2 -> 3):        Layer 1 (3 -> 1):
 *   W = [ 1  0 ]             W = [ 1  -1   1 ]
 *       [ 0  1 ]             b = [ 0.5 ]
 *       [ 1  1 ]
 *   b = [0, 0, 0]
 *
 * With input = [1, 0]^T:
 *   z0 = [1*1 + 0*0,  0*1 + 1*0,  1*1 + 1*0] = [1, 0, 1]
 *   a0 = [sig(1), sig(0), sig(1)]
 *   z1 = a0[0] - a0[1] + a0[2] + 0.5
 *   a1 = sig(z1)
 */
static void test_hand_checked(void) {
    printf("Test 1: deterministic hand-check\n");

    int sizes[] = {2, 3, 1};
    Network net = net_create(sizes, 3);
    Layer *l0 = &net.layers[0];
    Layer *l1 = &net.layers[1];

    /* Layer 0 weights, row-major [3 x 2] */
    float w0[] = { 1, 0,
                   0, 1,
                   1, 1 };
    for (int i = 0; i < 6; i++) l0->w.data[i] = w0[i];
    mat_zero(&l0->b);

    /* Layer 1 weights, row-major [1 x 3] */
    float w1[] = { 1, -1, 1 };
    for (int i = 0; i < 3; i++) l1->w.data[i] = w1[i];
    l1->b.data[0] = 0.5f;

    Matrix input = mat_alloc(2, 1);
    input.data[0] = 1.0f;
    input.data[1] = 0.0f;

    const Matrix *out = net_forward(&net, &input);

    /* Pre-activations of the hidden layer — pure matrix math, no sigmoid. */
    check("z0[0]", l0->z.data[0], 1.0f);
    check("z0[1]", l0->z.data[1], 0.0f);
    check("z0[2]", l0->z.data[2], 1.0f);

    /* Activations. */
    check("a0[0]", l0->a.data[0], sigmoid_ref(1.0f));
    check("a0[1]", l0->a.data[1], sigmoid_ref(0.0f));
    check("a0[2]", l0->a.data[2], sigmoid_ref(1.0f));

    /* Output layer, derived from whatever layer 0 actually produced. */
    float z1_expect = l0->a.data[0] - l0->a.data[1] + l0->a.data[2] + 0.5f;
    check("z1[0]", l1->z.data[0], z1_expect);
    check("a1[0]", l1->a.data[0], sigmoid_ref(z1_expect));

    /* net_forward must return the last layer's activation, not a copy. */
    check("returned value", out->data[0], l1->a.data[0]);
    if (out != &l1->a) {
        printf("  FAIL return pointer is not &last_layer.a\n");
        failures++;
    } else {
        printf("  ok   return points at last layer's a\n");
    }

    /* The backprop trail: each layer must remember its input. */
    if (l0->input != &input) {
        printf("  FAIL layer 0 input pointer not wired to caller input\n");
        failures++;
    } else {
        printf("  ok   layer 0 input -> caller input\n");
    }
    if (l1->input != &l0->a) {
        printf("  FAIL layer 1 input pointer not wired to layer 0 output\n");
        failures++;
    } else {
        printf("  ok   layer 1 input -> layer 0 activation\n");
    }

    mat_free(&input);
    net_free(&net);
}

/*
 * Test 2 — all four XOR inputs through a randomly initialized net.
 *
 * Nothing is trained yet, so don't expect XOR. What we DO expect: four
 * finite outputs in (0, 1), clustered near 0.5. That clustering is Xavier
 * init doing its job — small weights keep z near zero, which is sigmoid's
 * responsive region. If these came back as 0.001 or 0.999 the net would
 * start out saturated and gradients would barely flow in step 7.
 */
static void test_xor_sweep(void) {
    printf("\nTest 2: XOR inputs through an untrained net\n");

    int sizes[] = {2, 3, 1};
    Network net = net_create(sizes, 3);

    float pairs[4][2] = { {0,0}, {0,1}, {1,0}, {1,1} };
    Matrix input = mat_alloc(2, 1);

    for (int i = 0; i < 4; i++) {
        input.data[0] = pairs[i][0];
        input.data[1] = pairs[i][1];

        const Matrix *out = net_forward(&net, &input);
        float y = out->data[0];

        printf("  [%.0f, %.0f] -> %.6f", pairs[i][0], pairs[i][1], y);
        if (!isfinite(y) || y <= 0.0f || y >= 1.0f) {
            printf("   FAIL (outside (0,1) or not finite)\n");
            failures++;
        } else {
            printf("\n");
        }
    }

    mat_free(&input);
    net_free(&net);
}

int main(void) {
    srand((unsigned)time(NULL));

    test_hand_checked();
    test_xor_sweep();

    printf("\n%s (%d failure%s)\n",
           failures == 0 ? "Forward pass tests PASSED" : "Forward pass tests FAILED",
           failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
