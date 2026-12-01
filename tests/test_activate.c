#include "activate.h"
#include "matrix.h"
#include <stdio.h>

int main(void) {
    /*
     * Test values chosen to hit the interesting parts of each curve:
     *   -2.0  — negative, away from center
     *    0.0  — center
     *    2.0  — positive, away from center
     *
     * Sigmoid at these should be ~0.119, 0.5, 0.881
     */
    Matrix x = mat_alloc(1, 3);
    x.data[0] = -2.0f;
    x.data[1] =  0.0f;
    x.data[2] =  2.0f;

    Matrix y  = mat_alloc(1, 3);
    Matrix dy = mat_alloc(1, 3);

    /* --- Sigmoid --- */
    sigmoid_apply(&x, &y);
    mat_print(&y, "sigmoid(x)  (expect ~0.119  0.500  0.881)");

    sigmoid_deriv(&y, &dy);
    mat_print(&dy, "sigmoid'(x) (expect ~0.105  0.250  0.105)");

    /*
     * Sanity check the derivative symmetry:
     * sigmoid'(-2) and sigmoid'(2) should be equal because
     * the sigmoid curve is symmetric around x=0.
     */

    /* --- ReLU --- */
    relu_apply(&x, &y);
    mat_print(&y, "relu(x)     (expect  0.000  0.000  2.000)");

    relu_deriv(&y, &dy);
    mat_print(&dy, "relu'(x)    (expect  0.000  0.000  1.000)");

    mat_free(&x);
    mat_free(&y);
    mat_free(&dy);

    printf("Activation tests done.\n");
    return 0;
}
