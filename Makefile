# Build and run the step-by-step tests.
#
#   make test-forward   build + run one test (also: test-matrix, test-activate,
#                       test-network, test-loss)
#   make test           build + run every test, stopping at the first failure
#   make                build every test without running
#   make clean          delete build/
#
# Layout: src/ = the network's modules, tests/ = one test_*.c per step,
# build/ = compiled test binaries (gitignored).

CC      = clang
CFLAGS  = -Wall -Wextra -Isrc
LDLIBS  = -lm
HEADERS = $(wildcard src/*.h)

TESTS = test_matrix test_activate test_network test_forward test_loss

# Which modules each test links against. A new step = one new line here
# (and add its name to TESTS above).
test_matrix_SRCS   = src/matrix.c
test_activate_SRCS = src/matrix.c src/activate.c
test_network_SRCS  = src/matrix.c src/network.c
test_forward_SRCS  = src/matrix.c src/activate.c src/network.c src/forward.c
test_loss_SRCS     = src/matrix.c src/loss.c

BINS = $(addprefix build/,$(TESTS))

.PHONY: all test clean $(subst _,-,$(TESTS))

all: $(BINS)

# Build build/test_X from its modules + tests/test_X.c.
# Rebuilds whenever any of those sources or any header changes.
.SECONDEXPANSION:
$(BINS): build/%: $$(%_SRCS) tests/%.c $(HEADERS) | build
	$(CC) $(CFLAGS) -o $@ $($*_SRCS) tests/$*.c $(LDLIBS)

build:
	mkdir -p build

# make test-forward -> build build/test_forward, then run it.
$(subst _,-,$(TESTS)): test-%: build/test_%
	./$<

test: $(BINS)
	@for t in $(BINS); do echo "== $$t"; ./$$t || exit 1; done

clean:
	rm -rf build
