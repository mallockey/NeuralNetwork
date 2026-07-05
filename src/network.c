#include "network.h"
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <assert.h>

/*
 * Return a uniform random float in [-limit, limit].
 */
static float rand_uniform(float limit) {
    float r = (float)rand() / (float)RAND_MAX; /* [0, 1] */
    return (r * 2.0f - 1.0f) * limit;          /* [-limit, limit] */
}

/*
 * Initialize one layer's weights and allocate all its matrices.
 *
 * Weight init matters: if all weights start at zero, every neuron in a
 * layer computes the same thing and receives the same gradient — they can
 * never differentiate. This is the "symmetry breaking" problem.
 *
 * We use a Xavier-style scale of 1/sqrt(in). Keeping initial weights small
 * and scaled to the fan-in keeps the pre-activation z values in a sane range
 * (not so large that sigmoid saturates immediately).
 */
static void layer_init(Layer *L, int in, int out) {
    L->in  = in;
    L->out = out;

    L->w = mat_alloc(out, in);
    L->b = mat_alloc(out, 1);
    L->z = mat_alloc(out, 1);
    L->a = mat_alloc(out, 1);
    L->dw = mat_alloc(out, in);
    L->db = mat_alloc(out, 1);
    L->delta = mat_alloc(out, 1);
    L->input = NULL;

    float limit = 1.0f / sqrtf((float)in);
    for (int i = 0; i < out * in; i++) {
        L->w.data[i] = rand_uniform(limit);
    }
    /* Biases start at zero — that's fine, symmetry is already broken
     * by the random weights. */
    mat_zero(&L->b);
}

static void layer_free(Layer *L) {
    mat_free(&L->w);
    mat_free(&L->b);
    mat_free(&L->z);
    mat_free(&L->a);
    mat_free(&L->dw);
    mat_free(&L->db);
    mat_free(&L->delta);
}

Network net_create(const int *sizes, int count) {
    assert(count >= 2 && "need at least an input and output size");

    Network net;
    net.num_layers = count - 1;   /* N sizes => N-1 layers */
    net.layers = malloc(sizeof(Layer) * net.num_layers);
    assert(net.layers);

    for (int i = 0; i < net.num_layers; i++) {
        layer_init(&net.layers[i], sizes[i], sizes[i + 1]);
    }
    return net;
}

void net_free(Network *net) {
    for (int i = 0; i < net->num_layers; i++) {
        layer_free(&net->layers[i]);
    }
    free(net->layers);
    net->layers = NULL;
    net->num_layers = 0;
}

void net_print(const Network *net) {
    for (int i = 0; i < net->num_layers; i++) {
        Layer *L = &net->layers[i];
        printf("=== Layer %d  (%d -> %d) ===\n", i, L->in, L->out);
        mat_print(&L->w, "  weights");
        mat_print(&L->b, "  biases");
    }
}
