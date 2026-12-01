#include <stdio.h>
#include <math.h>
#include "loss.h"

static int failures = 0;

static void check(const char *what, float got, float want)
{
    float diff = fabsf(got - want);
    if (diff > 1e-5f)
    {
        printf("  FAIL %-28s got %10.6f  want %10.6f\n", what, got, want);
        failures++;
    }
    else
    {
        printf("  ok   %-28s %10.6f\n", what, got);
    }
}

int main()
{

    // Test 1
    Matrix pred1 = mat_alloc(1, 1);
    Matrix label1 = mat_alloc(1, 1);
    Matrix out1 = mat_alloc(1, 1);

    pred1.data[0] = 0.58f;
    label1.data[0] = 1;

    float mse_loss_result = mse_loss(&pred1, &label1);
    mse_loss_deriv(&pred1, &label1, &out1);

    // Assert Test 1
    check("MSE Loss Test 1 Result #1:", mse_loss_result, 0.1764f);
    check("MSE Loss Deriv Test 1 Result #2:", out1.data[0], -0.84f);

    Matrix pred2 = mat_alloc(2, 1);
    Matrix label2 = mat_alloc(2, 1);
    Matrix out2 = mat_alloc(2, 1);

    pred2.data[0] = 0.3f;
    pred2.data[1] = 0.7f;

    label2.data[0] = 0;
    label2.data[1] = 1;

    float mse_loss_result2 = mse_loss(&pred2, &label2);
    mse_loss_deriv(&pred2, &label2, &out2);

    // Assert Test 2
    check("MSE Loss Test 2 Result #1:", mse_loss_result2, 0.18f);
    check("MSE Loss Deriv Test 2 Result #2:", out2.data[0], 0.6f);
    check("MSE Loss Deriv Test 2 Result #3:", out2.data[1], -0.6f);

    printf("\nLoss tests %s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);

    mat_free(&pred1);
    mat_free(&label1);
    mat_free(&out1);

    mat_free(&pred2);
    mat_free(&label2);
    mat_free(&out2);
    return failures ? 1 : 0;
}