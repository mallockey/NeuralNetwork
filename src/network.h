#ifndef NETWORK_H
#define NETWORK_H

#include "matrix.h"

/*
 * A single fully-connected layer.
 *
 * For a layer mapping `in` inputs to `out` neurons:
 *   w : [out x in]   weight matrix
 *   b : [out x 1]    bias vector
 *
 * The remaining fields are scratch space, filled during the forward
 * pass and consumed during the backward pass. We store them per-layer
 * so backprop can reference exactly what each layer computed.
 */
typedef struct {
    int in;
    int out;

    Matrix w;   /* [out x in]  weights                       */
    Matrix b;   /* [out x 1]   biases                        */

    /* forward-pass cache */
    Matrix z;   /* [out x 1]   pre-activation:  w*input + b  */
    Matrix a;   /* [out x 1]   post-activation: sigmoid(z)   */

    /* backward-pass scratch (allocated now, used in step 6) */
    Matrix dw;  /* [out x in]  gradient wrt weights          */
    Matrix db;  /* [out x 1]   gradient wrt biases           */
    Matrix delta; /* [out x 1] error term for this layer     */

    const Matrix *input; /* what fed into this layer (not owned) */
} Layer;

/*
 * A network is just an ordered array of layers.
 */
typedef struct {
    Layer *layers;
    int num_layers;
} Network;

/*
 * Build a network from a topology array.
 *
 *   sizes = {2, 3, 1}, count = 3
 *
 * creates 2 layers: (2->3) and (3->1).
 * Weights are randomly initialized; biases start at zero.
 */
Network net_create(const int *sizes, int count);
void    net_free(Network *net);

/* Print all weights and biases — handy for inspecting what it learned. */
void net_print(const Network *net);

#endif
