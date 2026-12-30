CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2
CPPFLAGS += -isystem third_party/eigen

build/train: src/main.cpp src/tokenizer.cpp src/tokenizer.h
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/main.cpp src/tokenizer.cpp -o $@

# Run from this directory: the dataset path is relative to it.
run: build/train
	./build/train

clean:
	rm -f build/train

.PHONY: run clean
