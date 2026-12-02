# Generative Logic — native build (Linux / macOS).
#
# Use this Makefile to build `gl_quick` from sources under `src/` with
# parallel compilation of translation units. Run from this directory:
#
#   make           # parallel build (one .cpp per core, default -j 1)
#   make -j        # parallel build using ALL available cores (auto-detect)
#   make -j$(nproc)  # explicit core count on Linux
#   make -j$(sysctl -n hw.ncpu)  # explicit core count on macOS
#
# The build is `mimalloc`-optional. To enable mimalloc allocator override:
#   make USE_MIMALLOC=1     # (also pass -DUSE_MIMALLOC and -lmimalloc)
#
# A header change recompiles the units that include it, and a changed build
# configuration (USE_MIMALLOC, the compilers or their flags)
# recompiles every unit, so `make clean` is never needed for a correct build.
#
# The Windows build uses MSBuild via the Visual Studio solution and
# does NOT use this Makefile -- see `GL_Quick_VS/GL_Quick.sln`.

CXX       ?= c++
CXXSTD    ?= -std=c++17
OPT       ?= -O3
INCLUDES  := -Isrc
WARN      := -Wno-builtin-declaration-mismatch
CXXFLAGS  := $(CXXSTD) $(OPT) $(INCLUDES) $(WARN)
# -rdynamic puts the executable's own symbols into its dynamic symbol table:
# the heap profile names allocation sites through dladdr, which sees nothing
# else (its unit test resolves a probe function by name).
LDFLAGS   := -rdynamic

# Default ON. Linux users without libmimalloc-dev installed will hit a
# linker error -- this is intentional: mimalloc is required for cross-
# platform proof-graph determinism with the Windows MSVC build (which
# also defines USE_MIMALLOC). To opt out (single-host runs where
# determinism doesn't matter), build with `make USE_MIMALLOC=0 -j...`.
USE_MIMALLOC ?= 1

ifeq ($(USE_MIMALLOC),1)
  CXXFLAGS += -DUSE_MIMALLOC
  LDFLAGS  += -lmimalloc
endif

# Opt-in NVTX ranges for Nsight Systems profiling (GL_PHASE2_RT=1): set
# NVTX_INCLUDE to the directory holding nvtx3/ (Nsight Systems ships it under
# target-linux-x64/nvtx/include) to compile them in (GL_NVTX).
NVTX_INCLUDE ?=
ifneq ($(NVTX_INCLUDE),)
  CXXFLAGS += -DGL_NVTX -I$(NVTX_INCLUDE)
endif
LDFLAGS += -ldl

# Header dependencies: every compile also writes `build/<unit>.d`, the
# project headers the unit includes (`-MP` adds an empty rule per header, so
# a deleted header does not stop the build). The `-include` at the end makes
# a header change recompile exactly the units that include it.
DEPFLAGS := -MMD -MP

# Build configuration: the compiler and its flags, which USE_MIMALLOC
# changes, are recorded in `build/config.stamp`. The stamp is rewritten only
# when they differ from the previous build, and every object and the link
# depend on it: turning mimalloc on or off recompiles everything instead of
# linking objects compiled for another configuration, while an unchanged
# configuration leaves every object current.
CONFIG_STAMP := build/config.stamp
BUILD_CONFIG := $(CXX) $(CXXFLAGS) | $(LDFLAGS)
$(shell mkdir -p build; [ "$$(cat $(CONFIG_STAMP) 2>/dev/null)" = '$(BUILD_CONFIG)' ] || printf '%s\n' '$(BUILD_CONFIG)' > $(CONFIG_STAMP))

# `src/*.cpp` is the production set; `src/infra/*.cpp` is the diagnostic
# / instrumentation set (hashburst dump, runtime measurement tracker —
# code the prover calls into but that is operationally independent of
# the algorithm); `src/memory_infra/*.cpp` is the statification set
# (static memory hierarchy, paged containers, deload, steward — one
# component per file); `src/hardware/*.cpp` is the hardware compiler
# (`--compile-hardware`);
# `src/tests/*.cpp` is the unit-test harness
# (test_harness.cpp + test_<module>.cpp), linked into the same
# `gl_quick` binary so the `--unit-tests` flag in main.cpp can dispatch
# to the registered tests. All nine globs feed the same OBJS expansion;
# the patsubst rewrites `src/...` to `build/...` preserving the relative
# subdirectory, and the `build/%.o` recipe handles arbitrary depth via
# the `mkdir -p $(@D)` order-only step inside the recipe.
SRCS := $(wildcard src/*.cpp) $(wildcard src/compiler/*.cpp) $(wildcard src/proof/*.cpp) $(wildcard src/inference/*.cpp) $(wildcard src/logical_block/*.cpp) $(wildcard src/infra/*.cpp) $(wildcard src/memory_infra/*.cpp) $(wildcard src/hardware/*.cpp) $(wildcard src/tests/*.cpp)
OBJS := $(patsubst src/%.cpp,build/%.o,$(SRCS))
TARGET := gl_quick

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS) $(CONFIG_STAMP)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

build/%.o: src/%.cpp $(CONFIG_STAMP) | build
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -c $< -o $@

build:
	@mkdir -p build

clean:
	@rm -rf build $(TARGET)

# Header dependencies written by the compiles (none before the first build).
-include $(OBJS:.o=.d)
