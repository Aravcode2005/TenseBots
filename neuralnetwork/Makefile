# Run from this directory. `make` builds the CLI; see the targets below.
CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
# The shipped checkpoint reproduces bit for bit with Eigen 5.0.1, not with older releases.
EIGEN    ?= $(firstword $(wildcard /usr/include/eigen3 third_party/eigen))
PYTHON   ?= $(firstword $(abspath $(wildcard ../.venv/bin/python)) python3)
EMCC     ?= em++
CPPFLAGS += -isystem $(EIGEN)
HEADERS  := $(wildcard src/*.h)
WEB      := ../web/src/engine

all: build/tensebots

build/tensebots: src/main.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -o $@ -lcrypto

# Python module, used by the API server.
python: src/bindings.cpp $(HEADERS)
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -shared -fPIC $$($(PYTHON) -m pybind11 --includes) $< \
	  -o build/tensebots$$($(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))") -lcrypto

# Browser engine for web/. Needs Emscripten; the output is committed.
wasm: src/wasm.cpp $(HEADERS)
	@mkdir -p $(WEB)
	$(EMCC) $(CPPFLAGS) -std=c++17 -O3 -fexceptions $< -o $(WEB)/tensebots.mjs \
	  -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=web -sALLOW_MEMORY_GROWTH -sFORCE_FILESYSTEM -sINCOMING_MODULE_JS_API=locateFile,wasmBinary \
	  -sEXPORTED_RUNTIME_METHODS=ccall,FS,HEAPF64
	cp models/model.bin ../web/public/model.bin

train: build/tensebots
	./build/tensebots --train

test: build/tensebots
	../scripts/evaluate.py

clean:
	rm -rf build

.PHONY: all python wasm train test clean
