#include "loss.h"

float mse_loss(const Matrix *pred, const Matrix *label)
{
    float total = 0.0f;

    for (int i = 0; i < pred->cols * pred->rows; i++)
    {
        float diff = pred->data[i] - label->data[i];
        total += diff * diff;
    }

    return total;
}

void mse_loss_deriv(const Matrix *pred, const Matrix *label, Matrix *out)
{
    for (int i = 0; i < pred->cols * pred->rows; i++)
    {
        float diff = pred->data[i] - label->data[i];
        out->data[i] = 2 * diff;
    }
}