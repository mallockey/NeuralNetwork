#ifndef FORWARD_H
#define FORWARD_H

#include "network.h"

/*
 * Push an input vector through the whole network.
 *
 *   input : [in x 1] column vector, where `in` matches the first layer's
 *           input size (2 for our XOR net).
 *
 * Returns a pointer to the final layer's activation `a` — the network's
 * prediction. The returned matrix is owned by the network, not the caller.
 *
 * Side effect (and the whole point): every layer's z and a caches are
 * filled in, and every layer's `input` pointer is wired to whatever fed
 * it. Backprop in step 6 walks backward over exactly this trail.
 *
 * IMPORTANT: `input` is stored by pointer, not copied. It must stay alive
 * and unmodified until you're done with the backward pass.
 */
const Matrix *net_forward(Network *net, const Matrix *input);

#endif
