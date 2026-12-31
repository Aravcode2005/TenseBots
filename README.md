<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" alt="TenseBots — building an autonomous AI workforce" width="860">
</picture>

<br>

**Building an autonomous AI workforce for DevSecOps.**

*Specialized intelligence. Collaborative execution. Local-first architecture.*

<br>

![C++17](https://img.shields.io/badge/C%2B%2B-17-2563eb?style=flat-square&logo=cplusplus&logoColor=white)
![Eigen](https://img.shields.io/badge/Eigen-FP64-2563eb?style=flat-square)
![Python](https://img.shields.io/badge/Python-3-2563eb?style=flat-square&logo=python&logoColor=white)
![Checkpoint](https://img.shields.io/badge/TSNB-v1-0d9488?style=flat-square)
![Ollama](https://img.shields.io/badge/Ollama-Qwen3%201.7B-0d9488?style=flat-square&logo=ollama&logoColor=white)
[![MIT](https://img.shields.io/badge/license-MIT-64748b?style=flat-square)](LICENSE)

<br>

**[Live demo](https://tensebots.vercel.app)** · **[Overview](#overview)** · **[System design](#system-design)** · **[Architecture](#architecture)** · **[Mathematical formulation](#mathematical-formulation)** · **[Results](#training-results)** · **[Checkpoints](#checkpoint-format)** · **[Quick start](#quick-start)** · **[Roadmap](#roadmap)**

</div>

---

## Overview

TenseBots is an experimental autonomous AI workforce platform exploring how specialized AI agents can understand requests, collaborate across domains and execute engineering workflows.

The initial domain is **DevSecOps**, where infrastructure monitoring, deployment automation, identity management and security operations require distinct technical expertise.

At the foundation of TenseBots is a custom neural intent classifier implemented from scratch in C++17, responsible for learning the relationship between natural-language requests and engineering domains.

> "Why did checkout latency spike after the last deployment?"

The intended routing decision is `MONITORING → Orion`, identifying the underlying operational task despite the presence of deployment-related terminology.

The classifier and Orion work today, each on its own. Sending a classified request to Orion is the next integration step.

| Component | Responsibility | Status |
| :-- | :-- | :-- |
| Neural Network | Six-class intent classification | Implemented |
| Training Engine | Forward propagation, BPTT and optimization | Implemented |
| Checkpoint Engine | Binary serialization and deserialization | Implemented |
| Integrity Engine | SHA-256 checkpoint verification | Implemented |
| Orion | Local monitoring specialist | Prototype |
| Inference Engine | Classification of new requests from the CLI, the API and the browser | Implemented |
| Website | The C++ engine compiled to WebAssembly, with live hidden states | Implemented |
| Agent Router | Intent-driven agent dispatch | Planned |

---

## System design

How a request travels through the system as it runs today.

<img src="docs/assets/system-design.svg" alt="System design. The website runs the C++ engine as WebAssembly. The API passes requests from FastAPI through bridge.sh to the native C++ program. Both use the same network and the same model.bin. Training runs offline. Orion is not connected yet." width="100%">

| Path | Steps |
| :-- | :-- |
| Website | The page calls `tensebots.wasm` in the visitor's browser. No server is involved and nothing typed is sent anywhere. |
| API | `tenseserver.py` rejects requests without words, `bridge.sh` passes the text on stdin to `tensebots --predict`, and the label comes back on stdout. |
| Training | `tensebots --train` fits the first 400 dataset rows and writes a checkpoint. |

Every engine loads `model.bin` only if its SHA-256 digest matches. `npm test` in `web/` checks that the browser and native engines agree on all 506 dataset rows.

---

## Architecture

### Neural intent classifier

The classification engine implements a **Bidirectional Gated Recurrent Unit (BiGRU)** architecture followed by a fully connected projection and numerically stable softmax.

The recurrent cells, computational caches, backpropagation through time, gradient clipping, parameter updates and checkpoint serialization are implemented directly in C++.

Eigen provides the underlying linear algebra operations.

```mermaid
flowchart TD
    A["Natural Language Request"] --> B["Tokenizer"]
    B --> C["Vocabulary Mapping"]
    C --> D["Embedding Lookup · L × 16"]

    D --> E["Forward GRU · 32"]
    D --> F["Backward GRU · 32"]

    E --> G["Hidden State Concatenation · 64"]
    F --> G

    G --> H["Dense Projection · 6"]
    H --> I["Numerically Stable Softmax"]
    I --> J["Intent Probabilities"]

    J --> K["Cross-Entropy Loss"]
    L["Ground Truth"] --> K
    K -.-> M["Backpropagation Through Time"]
    M -.-> N["Global Gradient Clipping"]
    N -.-> O["Parameter Update"]
```

### Model specifications

<div align="center">

| Specification | Value |
| :-- | --: |
| Architecture | BiGRU |
| Numeric precision | FP64 |
| Embedding dimension | 16 |
| Hidden dimension | 32 |
| Recurrent directions | 2 |
| Recurrent layers | 1 |
| Concatenated hidden dimension | 64 |
| Output classes | 6 |
| Trainable parameters | **9,798** |
| Serialized tensors | **21** |

</div>

### Parameter distribution

| Component | Parameter shapes | Tensors | Trainable parameters |
| :-- | :-- | --: | --: |
| Embedding table | V × 16 | 1 | 0 |
| Forward GRU | 3 × (32 × 16 + 32 × 32 + 32) | 9 | 4,704 |
| Backward GRU | 3 × (32 × 16 + 32 × 32 + 32) | 9 | 4,704 |
| Dense projection | 6 × 64 + 6 | 2 | 390 |
| **Total** | | **21** | **9,798** |

The embedding matrix is randomly initialized and remains frozen during training.

### Intent taxonomy

| Class ID | Intent | Domain |
| :--: | :-- | :-- |
| `0` | `CI_CD` | Build pipelines, deployment and release automation |
| `1` | `IAM_SECURITY` | Identity, authentication and access management |
| `2` | `OTHER` | Requests outside supported domains |
| `3` | `MONITORING` | Observability, metrics and incident investigation |
| `4` | `NETWORK_SECURITY` | Network policies, firewalls and traffic security |
| `5` | `VULNERABILITY` | Vulnerability assessment and remediation |

---

## Mathematical formulation

<details>
<summary><b>01 · Tokenization and embedding lookup</b></summary>

<br>

The built-in tokenizer normalizes ASCII characters to lowercase and splits input on characters outside `[a-z0-9_]`.

```text
Input     : "API_v2: 503s!"
Tokens    : ["api_v2", "503s"]
```

Each token is mapped to an integer vocabulary index.

| Token ID | Representation |
| :--: | :-- |
| `0` | PAD |
| `1` | UNK |
| `2...V-1` | Vocabulary tokens |

Given an embedding matrix

$$
E \in \mathbb{R}^{V \times 16}
$$

the embedding representation of token $w_t$ is

$$
x_t = E[w_t]
$$

The resulting sequence representation is

$$
X \in \mathbb{R}^{L \times 16}
$$

where $L$ denotes sequence length and $V$ denotes vocabulary size including reserved tokens.

</details>

<details>
<summary><b>02 · Gated recurrent unit</b></summary>

<br>

Each GRU direction maintains an independent set of weights and biases.

#### Reset gate

$$
r_t = \sigma(W_r x_t + U_r h_{t-1} + b_r)
$$

#### Update gate

$$
z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z)
$$

#### Candidate hidden state

$$
\tilde{h}_t = \tanh(W_h x_t + U_h(r_t \odot h_{t-1}) + b_h)
$$

#### Hidden state update

$$
h_t = z_t \odot h_{t-1} + (1-z_t)\odot\tilde{h}_t
$$

For each gate,

$$
W \in \mathbb{R}^{32 \times 16}
$$

$$
U \in \mathbb{R}^{32 \times 32}
$$

$$
b \in \mathbb{R}^{32}
$$

The parameter count per direction is

$$
3(32 \times 16 + 32 \times 32 + 32) = 4704
$$

</details>

<details>
<summary><b>03 · Bidirectional sequence encoding</b></summary>

<br>

The forward GRU processes the sequence in its original order.

$$
\overrightarrow{h_t} = GRU_f(x_t,\overrightarrow{h_{t-1}})
$$

The backward GRU processes the sequence in reverse order.

$$
\overleftarrow{h_t} = GRU_b(x_t,\overleftarrow{h_{t+1}})
$$

The final directional representations are concatenated.

$$
H = [\overrightarrow{h_L};\overleftarrow{h_1}]
$$

$$
H \in \mathbb{R}^{64}
$$

This representation captures contextual information from both sequence directions.

</details>

<details>
<summary><b>04 · Dense projection and stable softmax</b></summary>

<br>

The concatenated hidden representation is projected into the six-dimensional output space.

$$
a = W_dH + b_d
$$

where

$$
W_d \in \mathbb{R}^{6 \times 64}
$$

$$
b_d \in \mathbb{R}^{6}
$$

Numerical stability is achieved by subtracting the maximum logit before exponentiation.

$$
p_i = \frac{\exp(a_i-\max(a))}{\sum_{j=1}^{6}\exp(a_j-\max(a))}
$$

The predicted class is

$$
\hat{y} = \arg\max_i p_i
$$

</details>

<details>
<summary><b>05 · Cross-entropy loss</b></summary>

<br>

The training objective minimizes mean categorical cross-entropy across the training batch.

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{C}y_{ic}\log(p_{ic})
$$

where

- $N$ is the number of training examples.
- $C$ is the number of intent classes.
- $y_{ic}$ is the one-hot encoded target.
- $p_{ic}$ is the predicted class probability.

</details>

<details>
<summary><b>06 · Backpropagation through time</b></summary>

<br>

The combined softmax and cross-entropy derivative for an individual example is

$$
\frac{\partial \mathcal{L}_i}{\partial a_i} = p_i-y_i
$$

The dense layer gradients propagate into the concatenated hidden representation.

$$
\frac{\partial \mathcal{L}_i}{\partial H_i}
=
W_d^\top(p_i-y_i)
$$

The 64-dimensional gradient is partitioned between the two recurrent directions.

| Direction | Gradient range | Dimension |
| :-- | :-- | --: |
| Forward GRU | `[0, 32)` | 32 |
| Backward GRU | `[32, 64)` | 32 |

Each direction independently backpropagates through its cached recurrent states.

The computational cache stores:

- Input embedding $x_t$
- Previous hidden state $h_{t-1}$
- Reset gate $r_t$
- Update gate $z_t$
- Candidate hidden state $\tilde{h}_t$
- Current hidden state $h_t$

Gradients are accumulated for all recurrent weight matrices and biases.

$$
\{dW_r,dU_r,db_r,dW_z,dU_z,db_z,dW_h,dU_h,db_h\}
$$

</details>

<details>
<summary><b>07 · Global gradient clipping and optimization</b></summary>

<br>

A single global L2 gradient norm is computed across the dense layer and both GRU directions.

$$
\lVert g\rVert_2 = \sqrt{\sum_i \lVert g_i\rVert_F^2}
$$

For a nonzero gradient, clipping is applied using

$$
g_{\text{clipped}} = g \cdot \min\left(1,\frac{\tau}{\lVert g\rVert_2}\right)
$$

The parameter update follows full-batch gradient descent.

$$
\theta_{t+1} = \theta_t-\eta g_{\text{clipped}}
$$

| Hyperparameter | Value |
| :-- | --: |
| Learning rate $\eta$ | 0.1 |
| Clipping threshold $\tau$ | 1.0 |
| Random seed | 42 |

The training engine terminates if the loss or gradient norm becomes nonfinite.

</details>

---

## Training results

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/training-dark.svg">
  <img src="docs/assets/training-light.svg" alt="Training loss and accuracy over 5,000 epochs" width="860">
</picture>

</div>

### Recorded experiments

| Metric | Checkpoint run | Extended training |
| :-- | --: | --: |
| Epochs | 1,000 | 5,000 |
| Training examples | 400 | 400 |
| Training accuracy | **98.25%** | **100.00%** |
| Cross-entropy loss | 0.186261 | 0.001906 |

> [!NOTE]
> The two runs above report training performance. The released checkpoint was then scored on the 106 rows it never trained on.

### Held-out evaluation

| Split | Rows | Correct | Accuracy | Macro F1 |
| :-- | --: | --: | --: | --: |
| Training | 400 | 393 | 98.25% | 0.983 |
| **Held out** | **106** | **57** | **53.8%** | **0.537** |

Six classes make random guessing worth about 16.7%, so the network has learned something real, but it is clearly overfitted. Closing this gap is the next milestone. Per-class scores and the confusion matrix are in [evaluation.json](neuralnetwork/results/evaluation.json). Run `make test` to reproduce them.

### Training configuration

| Hyperparameter | Configuration |
| :-- | :-- |
| Dataset size | 506 |
| Training samples | First 400 rows |
| Held-out samples | 106 |
| Optimizer | Full-batch gradient descent |
| Objective function | Categorical cross-entropy |
| Learning rate | 0.1 |
| Gradient clipping | Global L2 norm |
| Clipping threshold | 1.0 |
| Embeddings | Randomly initialized, frozen |
| Random seed | 42 |
| Precision | Double precision |
| Checkpoint interval | 100 updates and final epoch |

[View training logs](neuralnetwork/results/results.txt) · [View dataset](neuralnetwork/data/tensebots_intent_500.csv)

---

## Checkpoint format

TenseBots implements a custom binary model serialization format, **TSNB v1**, designed to preserve neural network parameters, architecture metadata, training statistics and preprocessing configuration within a single binary artifact.

The checkpoint contains all 21 tensors required to reconstruct the trained network.

### Binary layout

```mermaid
flowchart TD
    A["File Header · TSNB"] --> B["Architecture Metadata"]
    B --> C["Training Metadata"]
    C --> D["Tensor Storage · 21 Tensors"]
    D --> E["Tokenizer and Vocabulary"]
    E --> F["Integrity Digest · SHA-256"]
```

### Serialization schema

| Section | Stored information |
| :-- | :-- |
| File header | Magic number, format version, model version, tensor count, data type, storage order |
| Architecture metadata | Embedding dimension, hidden dimension, recurrent directions, layers, dense input dimension, classes, vocabulary size, maximum sequence length |
| Training metadata | Epoch, learning rate, loss, accuracy, validation fields, optimizer, batch size, clipping threshold, random seed |
| Provenance | Dataset fingerprint and optional Git commit |
| Tensor storage | Tensor names, dimensions and numerical values |
| Token preprocessing | Vocabulary, label mapping, reserved token IDs, padding direction, truncation policy, normalization rules, tokenizer version |
| Integrity | 32-byte SHA-256 digest |

<details>
<summary><b>Serialized tensor inventory</b></summary>

<br>

| Tensor | Shape |
| :-- | :-- |
| `fwd.Wr` | 32 × 16 |
| `fwd.Ur` | 32 × 32 |
| `fwd.br` | 32 × 1 |
| `fwd.Wz` | 32 × 16 |
| `fwd.Uz` | 32 × 32 |
| `fwd.bz` | 32 × 1 |
| `fwd.Wh` | 32 × 16 |
| `fwd.Uh` | 32 × 32 |
| `fwd.bh` | 32 × 1 |
| `bwd.Wr` | 32 × 16 |
| `bwd.Ur` | 32 × 32 |
| `bwd.br` | 32 × 1 |
| `bwd.Wz` | 32 × 16 |
| `bwd.Uz` | 32 × 32 |
| `bwd.bz` | 32 × 1 |
| `bwd.Wh` | 32 × 16 |
| `bwd.Uh` | 32 × 32 |
| `bwd.bh` | 32 × 1 |
| `dense.W` | 6 × 64 |
| `dense.b` | 6 × 1 |
| `embedding.weight` | V × 16 |

**Total serialized tensors: 21**

</details>

### Checkpoint lifecycle

```mermaid
flowchart TD
    A["Training State"] --> B["Create Temporary File"]
    B --> C["Serialize Metadata and Tensors"]
    C --> D["Compute SHA-256"]
    D --> E["Append Integrity Digest"]
    E --> F["Atomic File Replacement"]

    F --> G["Load Checkpoint"]
    G --> H{"Checksum Valid?"}

    H -- No --> I["Reject Checkpoint"]
    H -- Yes --> J["Validate Architecture and Tensors"]

    J --> K{"Valid Structure?"}
    K -- No --> I
    K -- Yes --> L["Deserialize and Inspect"]
```

### Integrity and validation

The checkpoint engine implements multiple layers of validation.

- SHA-256 integrity verification before deserialization.
- Magic number and format version validation.
- Tensor count and storage format validation.
- Tensor dimension verification.
- Nonfinite numerical value detection.
- Vocabulary and label consistency checks.
- Bounded metadata lengths.
- Maximum checkpoint size of 256 MiB.
- Temporary file creation and atomic replacement.
- Dataset fingerprinting for experiment provenance.

The integrity digest provides corruption detection. Checkpoint authenticity requires a separate trusted signing or verification mechanism.

---

## Quick start

You need Linux with GCC (C++17), Eigen 3, OpenSSL and Python 3. The website also needs Node.js 22 or newer.

```bash
# Arch Linux
sudo pacman -S --needed gcc make eigen openssl python nodejs npm

# Ubuntu / Debian
sudo apt install g++ make libeigen3-dev libssl-dev python3-dev python3-venv nodejs npm
```

```bash
git clone https://github.com/Aravcode2005/TenseBots.git
cd TenseBots
make setup    # creates .venv and builds the C++ program and Python module
```

### Classify a request

```bash
cd neuralnetwork
echo "scan the image for cve vulnerabilities" | ./build/tensebots
```

```text
Confidence:95.1681%
The final class label is : VULNERABILITY
```

### Run the API

```bash
make serve    # from the repository root, http://127.0.0.1:9000

curl -G -X POST http://127.0.0.1:9000/api/tensebots/v0/query \
  --data-urlencode "userinput=find iam users allowed to create new access keys"
```

The response holds `status`, `tokens` and `intent`. A request without any words returns 400, and an engine failure returns 500 with the reason.

### Run the website

```bash
make web
```

The compiled browser engine is committed, so this needs no C++ tools. After changing the C++ code, rebuild it with [Emscripten](https://emscripten.org) and check it against the native program:

```bash
make -C neuralnetwork wasm
cd web && npm test
```

### CLI reference

Run these from `neuralnetwork/`.

| Command | Description |
| :-- | :-- |
| `./build/tensebots` | Classify one request from stdin with `models/model.bin` |
| `./build/tensebots --predict <path>` | Classify with a specified checkpoint |
| `./build/tensebots --load [path]` | Validate and inspect a checkpoint |
| `./build/tensebots --train` | Train for 1,000 updates and write `models/trained.bin` |
| `./build/tensebots --train <csv> <epochs> <output>` | Train with explicit settings |

Training is deterministic for a given Eigen version. With Eigen 5.0.1 it reproduces every weight in the released `model.bin`. Older versions follow a slightly different path.

<details>
<summary><b>Diagnostic mode</b></summary>

<br>

Print the final probability distribution for every training example, in the stored class order.

```bash
TENSEBOTS_DUMP_PROBS=1 ./build/tensebots --train data/tensebots_intent_500.csv 1000 models/trained.bin
```

</details>

<details>
<summary><b>Checkpoint corruption test</b></summary>

<br>

```bash
copy=$(mktemp)
cp models/model.bin "$copy"
printf 'X' | dd of="$copy" conv=notrunc status=none
./build/tensebots --load "$copy"
rm -f "$copy"
```

Expected output:

```text
TenseBots failed: Checkpoint checksum mismatch
```

</details>

---

## Orion

**Orion** is the first specialized AI employee within the TenseBots ecosystem.

Its intended domain is infrastructure monitoring, observability and incident investigation.

| Property | Configuration |
| :-- | :-- |
| Agent | Orion |
| Role | Monitoring Engineer |
| Domain | DevSecOps |
| Runtime | Python |
| Language model | Qwen3 1.7B |
| Model serving | Ollama |
| Context | Local role and company documents |
| Execution environment | Local |

### Launch Orion

With Ollama running, start from the repository root after `make setup`.

```bash
ollama pull qwen3:1.7b
.venv/bin/python agents/orion/orion.py
```

---

## Target system architecture

The long-term architecture separates lightweight intent classification from specialized agent reasoning and execution.

```mermaid
flowchart TD
    A["User Request"] --> B["Neural Intent Classifier"]
    B --> C["Intent and Confidence"]
    C --> D["Routing Engine"]

    D --> E["Agent Registry"]
    E --> F["Task Queue"]

    F --> G["Orion · Monitoring"]
    F --> H["CI/CD Agent"]
    F --> I["Security Agent"]
    F --> J["Network Agent"]

    G --> K["Execution and Observation"]
    H --> K
    I --> K
    J --> K

    K --> L["Response Aggregation"]
    L --> M["User Response"]
```

> [!NOTE]
> This diagram represents the intended system architecture. The classifier and Orion currently operate independently. See [System design](#system-design) for what runs today. Routing, queues and additional specialist agents are under development or planned.

---

## Project layout

```text
TenseBots/
├── neuralnetwork/
│   ├── src/                    C++ engine, one header per part
│   │   ├── main.cpp            Command line: predict, train, inspect
│   │   ├── bindings.cpp        Python module
│   │   └── wasm.cpp            Browser build
│   ├── models/                 Released checkpoint
│   ├── data/                   Labelled requests
│   ├── results/                Training log and evaluation
│   └── reference/              Earlier implementation and gradient checker
├── server/                     FastAPI server and the bridge to C++
├── web/                        Website (React, TypeScript, Vite)
├── agents/
│   ├── orion/                  Monitoring agent
│   └── registry.json           Planned agents
├── scripts/                    Evaluation and git helper
├── docs/                       System design, notes and images
├── archive/                    Early Python sketches, kept for history
└── Makefile                    setup, serve, web, test
```

---

## Roadmap

### Phase I — Neural intelligence

- [x] Dataset preparation and intent taxonomy
- [x] Tokenization and vocabulary generation
- [x] Embedding initialization and lookup
- [x] Forward GRU implementation
- [x] Backward GRU implementation
- [x] Bidirectional hidden state concatenation
- [x] Dense projection
- [x] Numerically stable softmax
- [x] Cross-entropy loss
- [x] Backpropagation through time
- [x] Global gradient clipping
- [x] End-to-end neural network training

### Phase II — Model persistence

- [x] Custom binary checkpoint format
- [x] Architecture metadata serialization
- [x] Training metadata serialization
- [x] Tensor serialization and deserialization
- [x] Vocabulary persistence
- [x] Dataset fingerprinting
- [x] SHA-256 integrity verification
- [x] Checkpoint validation
- [x] Atomic checkpoint replacement
- [x] CLI-based checkpoint inspection

### Phase III — Inference and evaluation

- [x] Standalone inference engine
- [x] Single-request prediction
- [ ] Confidence-based classification
- [x] Held-out dataset evaluation
- [x] Per-class precision and recall
- [x] Macro F1 score
- [x] Confusion matrix
- [ ] Training resumption
- [ ] Inference latency benchmarking

### Phase IV — Agent orchestration

- [ ] Neural intent routing
- [ ] Agent registry integration
- [ ] Asynchronous task queues
- [ ] Agent communication protocols
- [ ] Execution state management
- [ ] Retry and failure handling
- [ ] Human approval boundaries

### Phase V — Autonomous workforce

- [ ] Multi-agent collaboration
- [ ] Infrastructure observability integration
- [ ] Autonomous incident investigation
- [ ] Experience-based learning
- [ ] Persistent agent memory
- [ ] Weight-space specialization

---

## Engineering philosophy

TenseBots explores the intersection of machine learning, systems programming, distributed systems and infrastructure automation.

The neural classification engine is implemented from first principles to maintain direct control over numerical computation, gradient propagation, model representation and persistence.

The broader objective is to investigate how specialized AI systems can operate as a coordinated engineering workforce while maintaining explicit execution boundaries, observability and reproducibility.

---

## License

Released under the [MIT License](LICENSE).

---

<div align="center">

**TenseBots**

*Building the infrastructure for an autonomous AI workforce.*

<br>

[Back to top](#overview)

</div>
