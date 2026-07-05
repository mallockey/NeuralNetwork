#ifndef ACTIVATE_H
#define ACTIVATE_H

#include "matrix.h"

/*
 * Each activation comes in two flavors:
 *   _apply  — forward pass: transform the values
 *   _deriv  — backward pass: given the *output* of the activation,
 *             compute the local derivative at each element
 *
 * Both operate element-wise and write results into `out` in-place
 * (caller passes the same matrix for src and out if desired).
 */

void sigmoid_apply(const Matrix *src, Matrix *out);
void sigmoid_deriv(const Matrix *activated, Matrix *out);

void relu_apply(const Matrix *src, Matrix *out);
void relu_deriv(const Matrix *activated, Matrix *out);

#endif
