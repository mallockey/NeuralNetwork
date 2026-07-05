#ifndef MATRIX_H
#define MATRIX_H

typedef struct {
    int rows;
    int cols;
    float *data;  /* row-major: data[r * cols + c] */
} Matrix;

Matrix mat_alloc(int rows, int cols);
void   mat_free(Matrix *m);
void   mat_zero(Matrix *m);
void   mat_print(const Matrix *m, const char *label);

/* C = A * B  (standard matrix multiply) */
void mat_mul(const Matrix *a, const Matrix *b, Matrix *c);

/* C = A^T * B */
void mat_mul_at(const Matrix *a, const Matrix *b, Matrix *c);

/* C = A * B^T */
void mat_mul_bt(const Matrix *a, const Matrix *b, Matrix *c);

/* element-wise: C[i] = A[i] + B[i] */
void mat_add(const Matrix *a, const Matrix *b, Matrix *c);

/* element-wise: C[i] = A[i] - B[i] */
void mat_sub(const Matrix *a, const Matrix *b, Matrix *c);

/* element-wise: C[i] = A[i] * B[i]  (Hadamard product) */
void mat_hadamard(const Matrix *a, const Matrix *b, Matrix *c);

/* scale every element by scalar s */
void mat_scale(Matrix *m, float s);

/* copy A into B (must be same shape) */
void mat_copy(const Matrix *src, Matrix *dst);

#endif
