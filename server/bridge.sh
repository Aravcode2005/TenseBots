#!/bin/bash
# Passes one request on stdin to the C++ classifier.
set -e
cd "$(dirname "$0")/../neuralnetwork"
exec ./build/tensebots --predict
