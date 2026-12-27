# TenseBots
TenseBots@Startup

## Layout

| Path | Contents |
| --- | --- |
| `app/orion/` | Orion agent, its prompts and saved responses |
| `app/intent/` | Python drafts of the input parser and intent classifier |
| `app/agent-registry.json` | Agent list |
| `docs/` | Notes: task routing, BiGRU equations |
| `neuralnetwork/src/` | BiGRU intent classifier (C++ and Eigen) and tokenizer |
| `neuralnetwork/data/` | Intent dataset |
| `neuralnetwork/results/` | Training logs |
| `neuralnetwork/experiments/` | Earlier work in progress; `embedding.cpp` does not compile |
| `neuralnetwork/reference/` | Reference implementation with its own Makefile |
| `neuralnetwork/build/` | Compiled binaries (git-ignored) |
| `neuralnetwork/third_party/eigen/` | Eigen checkout (git-ignored) |

## Running

Train the classifier (needs Eigen in `neuralnetwork/third_party/eigen`,
from https://gitlab.com/libeigen/eigen.git):

    cd neuralnetwork
    make run

Run Orion (needs Ollama serving `qwen3:1.7b`). Run it from its own folder,
since it opens its prompt files by relative path:

    cd app/orion
    python Orion.py
