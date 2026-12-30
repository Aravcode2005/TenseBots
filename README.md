<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" alt="TenseBots — building an autonomous AI workforce" width="860">
</picture>

**A C++ intent classifier and a local monitoring agent for DevSecOps**

![C++17](https://img.shields.io/badge/C%2B%2B-17-2563eb?style=flat-square&logo=cplusplus&logoColor=white)
![Eigen](https://img.shields.io/badge/Eigen-FP64-2563eb?style=flat-square)
![Checkpoint](https://img.shields.io/badge/TSNB-v1-0d9488?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-Qwen3%201.7B-0d9488?style=flat-square&logo=ollama&logoColor=white)
[![MIT](https://img.shields.io/badge/license-MIT-64748b?style=flat-square)](LICENSE)

[Quick start](#quick-start) · [Architecture](#architecture) · [Training results](#training-results) · [Checkpoint format](#checkpoint-format) · [Orion](#orion)

</div>

> “Why did checkout latency spike after the last deployment?”

That request mentions a deployment, but the immediate task is to investigate latency. TenseBots aims to identify the task first, then hand it to a specialist. In this example, the intended route is **`MONITORING` → Orion**.

Today the two components run independently. The C++ executable trains a six-class bidirectional GRU and verifies saved checkpoints. Orion runs as a Python agent with local prompts and a model served by Ollama. Prediction on new requests and automatic dispatch are the next integration steps.

## Quick start

### Build the classifier

Use Linux with GCC, C++17, Eigen 3 and the OpenSSL development headers. The build below uses the built-in tokenizer and links against `libcrypto`.

```bash
git clone --branch NeuralNet https://github.com/Aravcode2005/TenseBots.git
cd TenseBots/neuralnetwork/src

# Debian / Ubuntu
sudo apt-get install g++ libeigen3-dev libssl-dev

g++ -std=c++17 -O2 -I/usr/include/eigen3 \
  tensebots.cpp -lcrypto -o tensebots
```

### Train and inspect

```bash
./tensebots --train ../data/tensebots_intent_500.csv 1000 model.bin
./tensebots --load model.bin
```

The trainer replaces the output checkpoint every 100 updates and at the final epoch. It then reopens the file and prints a summary. Run `--load` in a fresh process to verify the file independently.

<details>
<summary><b>Example output from a 1,000-update checkpoint</b></summary>

```text
Architecture: BiGRU
Epoch: 1000
Training Loss: 0.186261
Training Accuracy: 98.25
Tensor Count: 21
Vocabulary Size: 881
First Weight: -0.34633845571915445
```

`Vocabulary Size` counts observed tokens. The embedding table has two additional rows for `PAD` and `UNK`. `First Weight` prints `fwd.Wr(0,0)` as a diagnostic.

</details>

> [!IMPORTANT]
> Bare `--train` writes `trained.bin`. Bare `--load` and `./tensebots` both read `model.bin`. Pass the same filename explicitly to inspect the run you just trained. Loading validates and prints the checkpoint. It does not resume training or classify text.

## Architecture

The classifier uses Eigen for matrix operations. The recurrent cells, forward passes, gradient propagation, clipping and weight updates are implemented directly in C++.

```mermaid
flowchart TD
    T["Token IDs"] --> X["Fixed embeddings · L × 16"]
    X --> F["Forward GRU · 32"]
    X --> B["Backward GRU · 32"]
    F --> H["Concatenate final states · 64"]
    B --> H
    H --> D["Affine projection · 6 logits"]
    D --> P["Stable softmax · 6 probabilities"]
    P --> C["Cross-entropy"]
    Y["Training label"] --> C
```

The built-in tokenizer lowercases ASCII and splits on characters outside `[a-z0-9_]`. For example, `API_v2: 503s!` becomes `["api_v2", "503s"]`. Token IDs start at 2. ID 0 holds the zero padding vector and ID 1 represents unknown tokens.

| Component | Parameter shapes | Tensors | Trainable scalars |
| :-- | :-- | --: | --: |
| Fixed embedding table | V × 16 | 1 | 0 |
| Forward GRU | 3 × (32 × 16 + 32 × 32 + 32) | 9 | 4,704 |
| Backward GRU | 3 × (32 × 16 + 32 × 32 + 32) | 9 | 4,704 |
| Dense projection | 6 × 64 + 6 | 2 | 390 |
| **Total** | | **21** | **9,798** |

**Output order** follows the label IDs stored in the checkpoint.

| 0 | 1 | 2 | 3 | 4 | 5 |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `CI_CD` | `IAM_SECURITY` | `OTHER` | `MONITORING` | `NETWORK_SECURITY` | `VULNERABILITY` |

<details>
<summary><b>GRU equations and backward pass</b></summary>

Each direction has independent weights. The reset gate acts on the previous state before the recurrent projection. The update gate controls how much of that state survives.

$$
\begin{aligned}
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) \\
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) \\
\tilde h_t &= \tanh(W_h x_t + U_h(r_t \odot h_{t-1}) + b_h) \\
h_t &= z_t \odot h_{t-1} + (1-z_t) \odot \tilde h_t
\end{aligned}
$$

For one example, the logit gradient is $p-y$. Multiplying by $W_{\mathrm{dense}}^\top$ gives a 64-element gradient. The forward GRU receives indices `[0,32)` and the backward GRU receives `[32,64)`. Each direction backpropagates through its own cached states.

The trainer computes one global L2 norm across the dense layer and both GRUs. For a nonzero gradient $g$, the update is

$$
\theta \leftarrow \theta - 0.1 \cdot \min(1, 1/\lVert g\rVert_2)\,g
$$

The embedding table stays fixed. The trainer stops if the loss or gradient norm becomes nonfinite.

</details>

## Training results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/training-dark.svg">
  <img src="docs/assets/training-light.svg" alt="Training curves over 5,000 epochs. Accuracy first reaches 100% at epoch 1,160." width="860">
</picture>

| Recorded run | Updates | Training loss | Training accuracy |
| :-- | --: | --: | --: |
| Saved checkpoint | 1,000 | 0.186261 | 98.25% |
| Extended training run | 5,000 | 0.001906 | 100.00% |

The loader takes the **first 400 rows** of the 500-row dataset in file order. The remaining 100 rows have no reported evaluation. These measurements describe fit on the training set. Accuracy on unseen requests is still unknown.

[Training log](neuralnetwork/results/results.txt) · [Dataset](neuralnetwork/data/tensebots_intent_500.csv)

<details>
<summary><b>Reproduce the training setup</b></summary>

The input requires a `text,label` header, one example per line and a known label after the final comma. The trainer uses seed `42`, full-batch gradient descent, mean cross-entropy, a learning rate of `0.1` and a global clipping threshold of `1.0`. Epoch 0 is the initial evaluation. Epoch N measures the weights after N updates.

```bash
# From neuralnetwork/src
./tensebots --train ../data/tensebots_intent_500.csv 5000 run-5000.bin
```

Set `TENSEBOTS_DUMP_PROBS=1` during training to print the final six probabilities for each training row. The rows follow CSV order.

</details>

## Checkpoint format

**TSNB v1** stores the model, the vocabulary needed to interpret it and the training state at the recorded epoch.

| Write order | Contents |
| :-- | :-- |
| 01 · Header | `TSNB` magic, format and model versions, tensor count, scalar type and storage order |
| 02 · Architecture | Embedding and hidden widths, direction and layer counts, output dimensions, vocabulary size and maximum sequence length |
| 03 · Training | Epoch, optimizer, learning rate, batch size, clipping threshold, metrics, seed, dataset fingerprint and optional Git commit |
| 04 · Tensors | Nine `fwd.*`, nine `bwd.*`, `dense.W`, `dense.b` and `embedding.weight` |
| 05 · Preprocessing | Token and label maps, reserved IDs, padding direction, truncation policy, normalization and tokenizer version |
| 06 · Integrity | 32-byte SHA-256 digest of the preceding bytes |

The writer builds a temporary file, appends the digest and renames the completed file into place. The reader verifies the checksum before parsing, rejects files over 256 MiB and checks the architecture, tensor dimensions, finite values and vocabulary counts.

<details>
<summary><b>Test corruption detection without touching the original</b></summary>

```bash
copy=$(mktemp)
cp model.bin "$copy"
printf 'X' | dd of="$copy" conv=notrunc status=none
./tensebots --load "$copy"
rm -f "$copy"
```

The altered copy should fail with `TenseBots failed: Checkpoint checksum mismatch`.

</details>

## Orion

[Orion](app/orion/) is the monitoring specialist. It loads its role and company context from local files and sends prompts to `qwen3:1.7b` through [Ollama](https://ollama.com).

With Ollama running, start from the repository root.

```bash
ollama pull qwen3:1.7b
python3 -m venv .venv
source .venv/bin/activate
python -m pip install httpx pypdf
cd app/orion
python Orion.py
```

Keep `app/orion/` as the working directory so Orion can resolve its prompt files.

## Roadmap

- [x] Train the BiGRU and dense layer with hand-written backpropagation.
- [x] Save and verify all 21 tensors and preprocessing metadata.
- [ ] Add single-request prediction using the saved vocabulary and weights.
- [ ] Evaluate the remaining 100 requests and publish per-class precision, recall, macro F1 and a confusion matrix.
- [ ] Connect `MONITORING` predictions to Orion through the [agent registry](app/agent-registry.json).

[Classifier source](neuralnetwork/src/) · [Gradient checker](neuralnetwork/reference/) · [Python prototypes](app/intent/) · [Documentation](docs/) · [MIT license](LICENSE)

