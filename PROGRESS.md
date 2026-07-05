# Neural Net from Scratch in C — Progress Log

**Goal:** Build a feedforward neural network from scratch in C (no ML libraries, only
`<math.h>`/`<stdlib.h>`) to train on XOR. Built step by step to understand every piece.

**Environment:** macOS, clang. Compile pattern:
`clang -Wall -Wextra -o test_X src/*.c src/test_X.c -lm`

**Topology target:** 2 inputs → 3 hidden → 1 output, sigmoid activation.

---

## Steps

- [x] **Step 1 — Matrix math** (`matrix.h/.c`)
      Row-major flat arrays. mul, mul_at (A^T*B), mul_bt (A*B^T), add, sub,
      hadamard, scale, copy. Caller allocates outputs. Test: `test_matrix.c`.

- [x] **Step 2 — Activation functions** (`activate.h/.c`)
      sigmoid + relu, each with `_apply` (forward) and `_deriv` (backward).
      Derivatives take the *activated* output, not raw input. Test: `test_activate.c`.

- [x] **Step 3 — Network structure** (`network.h/.c`)
      Layer struct: w[out×in], b[out×1], forward cache (z, a), backward scratch
      (dw, db, delta), input ptr. Network = array of layers. Xavier init
      (1/sqrt(in)) + symmetry breaking. Test: `test_network.c`.

- [ ] **Step 4 — Forward pass** — push input through, fill z and a caches.
- [ ] **Step 5 — Loss function** — mean squared error.
- [ ] **Step 6 — Backward pass** — backprop, compute dw/db/delta gradients.
- [ ] **Step 7 — Training loop** — gradient descent, weight updates.
- [ ] **Step 8 — Train on XOR** — watch it learn, inspect weights.

---

## Key concepts covered so far
- Implicit transpose via index swap (`k*cols+r` instead of `r*cols+k`).
- Sigmoid saturation → vanishing gradients; ReLU avoids it but risks dead neurons.
- Weight symmetry breaking (why not init to zero).
- Xavier init (1/sqrt(fan_in)) keeps pre-activations in sigmoid's responsive range.

## How to resume
Read this file, then continue at the first unchecked step. Each step is a
standalone `.c`/`.h` pair with its own `test_*.c` that must compile and run clean.
