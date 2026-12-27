<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner-light.svg" alt="TenseBots: building an autonomous AI workforce" width="860">
</picture>

<br>

![C++17](https://img.shields.io/badge/C%2B%2B-17-257de0?style=flat-square&logo=cplusplus&logoColor=white)
![Eigen](https://img.shields.io/badge/linear_algebra-Eigen-257de0?style=flat-square)
![Python](https://img.shields.io/badge/Python-3-257de0?style=flat-square&logo=python&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-qwen3:1.7b-257de0?style=flat-square&logo=ollama&logoColor=white)
[![MIT License](https://img.shields.io/badge/license-MIT-257de0?style=flat-square)](LICENSE)

**[The network](#the-network)** · **[Results](#results)** · **[Quick start](#quick-start)** · **[Project layout](#project-layout)**

</div>

TenseBots explores AI employees that specialize, work as a team and learn from experience, starting with **DevSecOps**.

There are two working pieces today:

- **An intent classifier written from scratch in C++.** It reads a request and decides which kind of work it is. The GRU cells, backpropagation through time and gradient clipping are all hand-written, with Eigen for the matrix math.
- **Orion, a monitoring engineer.** An agent with its own role and company context, running on a local model through Ollama.

## The network

A bidirectional GRU reads each sentence in both directions, then a dense layer picks one of six intents.

```mermaid
flowchart LR
    A["Request"] --> B["Tokenizer"]
    B --> C["Embedding<br/>16"]
    C --> D["Forward GRU<br/>32"]
    C --> E["Backward GRU<br/>32"]
    D --> F["Concatenate<br/>64"]
    E --> F
    F --> G["Dense + softmax<br/>6"]
    G --> H["Intent"]
```

Each GRU cell computes:

$$
\begin{aligned}
r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r) \\
z_t &= \sigma(W_z x_t + U_z h_{t-1} + b_z) \\
\tilde{h}_t &= \tanh(W_h x_t + U_h (r_t \odot h_{t-1}) + b_h) \\
h_t &= z_t \odot h_{t-1} + (1 - z_t) \odot \tilde{h}_t
\end{aligned}
$$

**The six intents:** `CI_CD` · `IAM_SECURITY` · `MONITORING` · `NETWORK_SECURITY` · `VULNERABILITY` · `OTHER`

<details>
<summary><b>Training setup</b></summary>
<br>

| Setting | Value |
| :-- | :-- |
| Trainable parameters | 9,798 (9,408 BiGRU + 390 dense) |
| Embeddings | Random, fixed during training |
| Loss | Cross-entropy |
| Optimizer | Full-batch gradient descent |
| Learning rate | 0.1 |
| Gradient clipping | Global norm, capped at 1 |
| Epochs | 5,000 |
| Training examples | 400 |

</details>

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/training-dark.svg">
  <img src="docs/assets/training-light.svg" alt="Training loss falls from 1.80 to 0.0018 over 5,000 epochs while training accuracy rises from 17% to 100%, reached at epoch 1,160" width="860">
</picture>

These are **training** figures: the network has learned the 400 examples it was shown. It hasn't been measured on unseen requests yet. The full log is in [`results.txt`](neuralnetwork/results/results.txt).

## Quick start

### Train the classifier

You need a C++17 compiler, `make` and Eigen.

```bash
git clone -b NeuralNet https://github.com/Aravcode2005/TenseBots.git
cd TenseBots/neuralnetwork
git clone --depth 1 https://gitlab.com/libeigen/eigen.git third_party/eigen
make run
```

### Talk to Orion

You need [Ollama](https://ollama.com) running locally. From the repository root:

```bash
ollama pull qwen3:1.7b
pip install httpx pypdf
cd app/orion
python Orion.py
```

> [!NOTE]
> Run Orion from `app/orion/`, because it opens its prompt files by relative path.

## Project layout

```text
TenseBots/
├── app/
│   ├── orion/           Orion, its prompts and saved responses
│   ├── intent/          Python drafts of the parser and classifier
│   └── agent-registry.json
├── docs/                Notes and README images
└── neuralnetwork/
    ├── src/             BiGRU classifier and tokenizer
    ├── data/            Intent dataset
    ├── results/         Training logs
    ├── reference/       Reference skeleton with a gradient checker
    └── experiments/     Earlier work in progress
```

## What's next

- [ ] Save trained weights to disk
- [ ] Measure accuracy on held-out requests
- [ ] Route classified requests to the right agent

## License

Released under the [MIT License](LICENSE).
