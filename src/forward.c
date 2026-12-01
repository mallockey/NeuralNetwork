#include "forward.h"
#include "activate.h"
#include <assert.h>

static void layer_forward(Layer *L, const Matrix *input)
{
    L->input = input;

    mat_mul(&L->w, L->input, &L->z);
    mat_add(&L->z, &L->b, &L->z);

    sigmoid_apply(&L->z, &L->a);
}

const Matrix *net_forward(Network *net, const Matrix *input)
{
    const Matrix *cur = input;

    for (int i = 0; i < net->num_layers; i++)
    {
        layer_forward(&net->layers[i], cur);
        cur = &net->layers[i].a;
    }

    return cur;
}
