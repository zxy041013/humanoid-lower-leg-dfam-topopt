UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  LIB_EXT := dylib
else
  LIB_EXT := so
endif

CC ?= cc
CFLAGS := -O3 -shared -fPIC -pthread

.PHONY: all verify clean

all: topopt/libmg_elasticity.$(LIB_EXT)

topopt/libmg_elasticity.$(LIB_EXT): topopt/mg_elasticity.c
	$(CC) $(CFLAGS) $< -o $@ -lm

verify: all
	python topopt/mg_solver.py

clean:
	rm -f topopt/libmg_elasticity.dylib topopt/libmg_elasticity.so
