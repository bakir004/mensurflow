# Shortcuts over CMake. CMake stays the real build; this only saves typing.
#
#   make                                  build everything (configures on first use)
#   make run devices                      build and run client/devices.cpp
#   make run client/devices.cpp           the same: any path or extension of a client .cpp file works
#   make run attention.py                 run the Python twin: uv run client/attention.py
#   make run devices ARGS="--device cpu"  ... with arguments (make itself would read a bare --device)
#   make test                             build and run the tests
#   make clean                            delete the build folder

BUILD ?= build
JOBS ?= 8

# `make run <program>`: the word after `run` is the program, not a target of its own.
ifeq (run,$(firstword $(MAKECMDGOALS)))
RUN_FILE := $(word 2,$(MAKECMDGOALS))
$(eval .PHONY: $(RUN_FILE))
$(eval $(RUN_FILE):;@:)
PROGRAM := $(basename $(notdir $(RUN_FILE)))
endif

.PHONY: all build configure run test clean

all: build

$(BUILD)/CMakeCache.txt:
	cmake -S . -B $(BUILD)

configure:
	cmake -S . -B $(BUILD)

build: $(BUILD)/CMakeCache.txt
	cmake --build $(BUILD) -j $(JOBS)

run: $(BUILD)/CMakeCache.txt
	@test -n "$(PROGRAM)" || { echo "usage: make run <client file> [ARGS=\"...\"], e.g. make run devices.cpp"; exit 1; }
ifeq (.py,$(suffix $(RUN_FILE)))
	@uv run client/$(PROGRAM).py $(ARGS)
else
	@test -f client/$(PROGRAM).cpp || { echo "no client/$(PROGRAM).cpp"; exit 1; }
	@cmake $(BUILD) >/dev/null # picks up programs added to client/CMakeLists.txt
	@grep -qw "$(PROGRAM)" client/CMakeLists.txt || { echo "client/$(PROGRAM).cpp is not in the build yet: it calls library functions that don't exist (see client/CMakeLists.txt)"; exit 1; }
	@cmake --build $(BUILD) -j $(JOBS) --target client_$(PROGRAM)
	@./$(BUILD)/client/$(PROGRAM) $(ARGS)
endif

test: build
	ctest --test-dir $(BUILD) --output-on-failure

clean:
	rm -rf $(BUILD)
