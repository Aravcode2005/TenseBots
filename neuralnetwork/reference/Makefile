CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra

CORE = data.cpp embedding.cpp gru.cpp probabilities.cpp

all: tensebots

tensebots: $(CORE) classifier.cpp nn.h
	$(CXX) $(CXXFLAGS) $(CORE) classifier.cpp -o $@

gradcheck: data.cpp gru.cpp gradcheck.cpp nn.h
	$(CXX) $(CXXFLAGS) data.cpp gru.cpp gradcheck.cpp -o $@

clean:
	rm -f tensebots gradcheck

.PHONY: all clean
