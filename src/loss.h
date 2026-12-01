#ifndef LOSS_H
#define LOSS_H

#include "matrix.h"

float mse_loss(const Matrix *pred, const Matrix *label);

void mse_loss_deriv(const Matrix *pred, const Matrix *label, Matrix *out);

#endif
