#include "network.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int main(void) {
    srand((unsigned)time(NULL));

    /* Our XOR topology: 2 inputs -> 3 hidden -> 1 output */
    int sizes[] = {2, 3, 1};
    Network net = net_create(sizes, 3);

    printf("Built network with %d layers.\n\n", net.num_layers);
    net_print(&net);

    /* Sanity-check the shapes match what we expect. */
    Layer *l0 = &net.layers[0];
    Layer *l1 = &net.layers[1];
    printf("\nShape check:\n");
    printf("  layer 0 weights: %dx%d (expect 3x2)\n", l0->w.rows, l0->w.cols);
    printf("  layer 0 bias:    %dx%d (expect 3x1)\n", l0->b.rows, l0->b.cols);
    printf("  layer 1 weights: %dx%d (expect 1x3)\n", l1->w.rows, l1->w.cols);
    printf("  layer 1 bias:    %dx%d (expect 1x1)\n", l1->b.rows, l1->b.cols);

    net_free(&net);
    printf("\nNetwork tests done.\n");
    return 0;
}
