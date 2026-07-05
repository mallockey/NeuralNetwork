#include "matrix.h"
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <string.h>

Matrix mat_alloc(int rows, int cols) {
    Matrix m;
    m.rows = rows;
    m.cols = cols;
    m.data = malloc(sizeof(float) * rows * cols);
    assert(m.data && "mat_alloc: out of memory");
    return m;
}

void mat_free(Matrix *m) {
    free(m->data);
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
}

void mat_zero(Matrix *m) {
    memset(m->data, 0, sizeof(float) * m->rows * m->cols);
}

void mat_print(const Matrix *m, const char *label) {
    printf("%s [%d x %d]:\n", label, m->rows, m->cols);
    for (int r = 0; r < m->rows; r++) {
        printf("  ");
        for (int c = 0; c < m->cols; c++) {
            printf("%8.4f ", m->data[r * m->cols + c]);
        }
        printf("\n");
    }
}

/* C = A * B  — requires A.cols == B.rows, C is (A.rows x B.cols) */
void mat_mul(const Matrix *a, const Matrix *b, Matrix *c) {
    assert(a->cols == b->rows);
    assert(c->rows == a->rows && c->cols == b->cols);

    mat_zero(c);
    for (int r = 0; r < a->rows; r++) {
        for (int k = 0; k < a->cols; k++) {
            float aval = a->data[r * a->cols + k];
            for (int col = 0; col < b->cols; col++) {
                c->data[r * c->cols + col] += aval * b->data[k * b->cols + col];
            }
        }
    }
}

/* C = A^T * B  — A is (m x n), C is (n x B.cols) */
void mat_mul_at(const Matrix *a, const Matrix *b, Matrix *c) {
    assert(a->rows == b->rows);
    assert(c->rows == a->cols && c->cols == b->cols);

    mat_zero(c);
    for (int k = 0; k < a->rows; k++) {
        for (int r = 0; r < a->cols; r++) {
            float aval = a->data[k * a->cols + r]; /* A^T[r][k] = A[k][r] */
            for (int col = 0; col < b->cols; col++) {
                c->data[r * c->cols + col] += aval * b->data[k * b->cols + col];
            }
        }
    }
}

/* C = A * B^T  — B is (m x n), C is (A.rows x m) */
void mat_mul_bt(const Matrix *a, const Matrix *b, Matrix *c) {
    assert(a->cols == b->cols);
    assert(c->rows == a->rows && c->cols == b->rows);

    mat_zero(c);
    for (int r = 0; r < a->rows; r++) {
        for (int col = 0; col < b->rows; col++) {
            float sum = 0.0f;
            for (int k = 0; k < a->cols; k++) {
                sum += a->data[r * a->cols + k] * b->data[col * b->cols + k];
            }
            c->data[r * c->cols + col] = sum;
        }
    }
}

void mat_add(const Matrix *a, const Matrix *b, Matrix *c) {
    assert(a->rows == b->rows && a->cols == b->cols);
    assert(c->rows == a->rows && c->cols == a->cols);
    int n = a->rows * a->cols;
    for (int i = 0; i < n; i++) c->data[i] = a->data[i] + b->data[i];
}

void mat_sub(const Matrix *a, const Matrix *b, Matrix *c) {
    assert(a->rows == b->rows && a->cols == b->cols);
    assert(c->rows == a->rows && c->cols == a->cols);
    int n = a->rows * a->cols;
    for (int i = 0; i < n; i++) c->data[i] = a->data[i] - b->data[i];
}

void mat_hadamard(const Matrix *a, const Matrix *b, Matrix *c) {
    assert(a->rows == b->rows && a->cols == b->cols);
    assert(c->rows == a->rows && c->cols == a->cols);
    int n = a->rows * a->cols;
    for (int i = 0; i < n; i++) c->data[i] = a->data[i] * b->data[i];
}

void mat_scale(Matrix *m, float s) {
    int n = m->rows * m->cols;
    for (int i = 0; i < n; i++) m->data[i] *= s;
}

void mat_copy(const Matrix *src, Matrix *dst) {
    assert(src->rows == dst->rows && src->cols == dst->cols);
    memcpy(dst->data, src->data, sizeof(float) * src->rows * src->cols);
}
