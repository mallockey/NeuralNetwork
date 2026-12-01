#include "activate.h"
#include <math.h>

/*
 * sigmoid(x) = 1 / (1 + e^-x)
 *
 * Output is always in (0, 1), which is why it's used for binary outputs.
 */
void sigmoid_apply(const Matrix *src, Matrix *out)
{
    int n = src->rows * src->cols;
    for (int i = 0; i < n; i++)
    {
        out->data[i] = 1.0f / (1.0f + expf(-src->data[i]));
    }
}

/*
 * sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
 *
 * The trick: if you already have y = sigmoid(x), you don't need x anymore.
 * The derivative is just y * (1 - y). That's why the argument is `activated`
 * (the output of sigmoid_apply), not the raw pre-activation input.
 *
 * This saves us from having to store the pre-activation values.
 */
void sigmoid_deriv(const Matrix *activated, Matrix *out)
{
    int n = activated->rows * activated->cols;
    for (int i = 0; i < n; i++)
    {
        float y = activated->data[i];
        out->data[i] = y * (1.0f - y);
    }
}

/*
 * relu(x) = max(0, x)
 *
 * Dead simple, but avoids the vanishing gradient problem sigmoid has
 * for large or small x values (sigmoid saturates near 0 or 1,
 * making gradients near zero and learning grind to a halt).
 */
void relu_apply(const Matrix *src, Matrix *out)
{
    int n = src->rows * src->cols;
    for (int i = 0; i < n; i++)
    {
        float x = src->data[i];
        out->data[i] = x > 0.0f ? x : 0.0f;
    }
}

/*
 * relu'(x) = 1 if x > 0, else 0
 *
 * Again, from the activated output: if y > 0, the input was positive.
 */
void relu_deriv(const Matrix *activated, Matrix *out)
{
    int n = activated->rows * activated->cols;
    for (int i = 0; i < n; i++)
    {
        out->data[i] = activated->data[i] > 0.0f ? 1.0f : 0.0f;
    }
}
