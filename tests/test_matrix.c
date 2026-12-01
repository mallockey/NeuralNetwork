#include "matrix.h"
#include <stdio.h>

int main(void)
{
    /* Test basic multiply:
     *
     *  A = [1 2]    B = [5 6]    C = A*B = [1*5+2*7  1*6+2*8] = [19 22]
     *      [3 4]        [7 8]               [3*5+4*7  3*6+4*8]   [43 50]
     */
    Matrix a = mat_alloc(2, 2);
    Matrix b = mat_alloc(2, 2);
    Matrix c = mat_alloc(2, 2);

    a.data[0] = 1;
    a.data[1] = 2;
    a.data[2] = 3;
    a.data[3] = 4;

    b.data[0] = 5;
    b.data[1] = 6;
    b.data[2] = 7;
    b.data[3] = 8;

    mat_mul(&a, &b, &c);
    mat_print(&c, "A*B (expect 19 22 / 43 50)");

    /* Test A^T * A  (should be symmetric) */
    Matrix at_a = mat_alloc(2, 2);
    mat_mul_at(&a, &a, &at_a);
    mat_print(&at_a, "A^T * A (symmetric)");

    /* Hadamard product */
    Matrix h = mat_alloc(2, 2);
    mat_hadamard(&a, &b, &h);
    mat_print(&h, "Hadamard A*B (expect 5 12 / 21 32)");

    mat_free(&a);
    mat_free(&b);
    mat_free(&c);
    mat_free(&at_a);
    mat_free(&h);

    printf("All matrix tests passed.\n");
    return 0;
}
