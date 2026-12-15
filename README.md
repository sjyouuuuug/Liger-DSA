<h1 align="center">LIGER</h1>

<p align="center">
  <strong>Accelerating Learned Sparse Attention<br>
  via Low-bit Indexing with Grouped Execution and Refinement</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.17562">arXiv</a> ·
  <a href="https://arxiv.org/pdf/2612.17562">PDF</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#citation">BibTeX</a>
</p>

In DeepSeek-V3.2, each query attends to at most 2,048 tokens. Finding those tokens still requires the DeepSeek Sparse Attention (DSA) indexer to score every visible key. **LIGER** accelerates that search and passes the selected token IDs to the existing sparse attention kernel.

On DeepSeek-V3.2 at 128K context, LIGER speeds up the **prefill selector by 6.74×** at **98.34% retrieval recall**. With both prefill and decode enabled, end-to-end inference is **1.67× faster** for 128 output tokens on NVIDIA H200 GPUs.

![During prefill, representative queries build a shared candidate pool for per-query refinement. During decode, a histogram over FP8 scores determines which tokens to collect.](assets/liger-overview.png)

## How it works

**Prefill shares the search across queries.** Eight representative queries scan the prefix for each tile of 512 queries. They use 3-bit keys (RB3), INT4 queries and eight learned head groups. Each representative contributes up to 8,192 candidates to a shared pool. After deduplication, each query applies its own causal mask, rescores the visible candidates with all 64 original heads in FP8 and selects its own top 2,048 tokens.

**Decode speeds up selection.** At 128K on DeepSeek-V3.2, top-*k* selection accounts for 84% of the native decode selector's GPU work. LIGER builds a 2,048-bin histogram while computing native FP8 scores. It collects tokens above the cutoff bin and fills the remaining slots from that bin.

## Results

The following measurements compare LIGER with each model's native indexer on NVIDIA H200 GPUs. **Retrieval recall** is the fraction of the native indexer's top 2,048 token IDs that LIGER recovers for a query.

### Selector speedup and recall

These are the CUDA Graph results for the selector alone from [Figures 5 and 6](https://arxiv.org/pdf/2612.17562#page=6).

| Model | Context | Prefill speedup | Prefill recall | Decode speedup | Decode recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-V3.2 | 128K | 6.74× | 98.34% | 3.92× | 97.97% |
| DeepSeek-V3.2 | 256K¹ | 10.46× | 95.64% | 5.90× | 97.96% |
| GLM-5.2 | 128K | 4.85× | 93.16% | 4.23× | 97.42% |
| GLM-5.2 | 256K | 8.28× | 92.64% | 6.27× | 97.35% |

### End-to-end speedup

[Figure 7](https://arxiv.org/pdf/2612.17562#page=7) measures the full request with LIGER active in both phases, using piecewise CUDA Graphs for prefill and CUDA Graphs for decode.

| Model | Input length | 128 output tokens | 1,024 output tokens |
| --- | ---: | ---: | ---: |
| DeepSeek-V3.2 | ≈128K | 1.67× | 1.55× |
| DeepSeek-V3.2 | ≈256K¹ | 2.49× | 2.28× |
| GLM-5.2 | ≈128K | 1.21× | 1.17× |
| GLM-5.2 | ≈256K | 1.48× | 1.40× |

¹ The DeepSeek-V3.2 experiments at 256K use context extrapolation.

**Downstream quality.** Across RULER, LongBench v2 and HELMET, nine of the ten scores in [Table 1](https://arxiv.org/pdf/2612.17562#page=7) fall by less than one percentage point. DeepSeek-V3.2's RULER score falls from 90.82 to 89.45.

## Quick start

This release includes CUDA kernels, learned head groups, calibration data and an opt-in SGLang plugin for **DeepSeek-V3.2 on H200 or GB200**. It excludes model weights and the paper's benchmark scripts.

> The plugin serves **one request at a time** with a maximum context of **131,072 tokens**. The GLM-5.2 and 256K results above come from separate research configurations.

### Install

Use Linux, Python 3.11, a C++ compiler and the CUDA 13.0 development toolkit with `nvcc`. The [installer](install.sh) creates `.venv`, installs PyTorch 2.11.0 and SGLang 0.5.13.post1 with the [pinned dependencies](requirements.txt), and checks the compiler and DeepGEMM headers.

```bash
git clone https://github.com/sjyouuuuug/Liger-DSA.git
cd Liger-DSA

GPU=h200  # Use gb200 on GB200
bash install.sh "$GPU"
source .venv/bin/activate
python scripts/check_environment.py --hardware "$GPU" --gpu
```

### Serve DeepSeek-V3.2

The following example uses eight GPUs with tensor parallelism. Set `MODEL_PATH` to your local [DeepSeek-V3.2 checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) and adjust `--tp-size` for your hardware.

```bash
MODEL_PATH=/path/to/DeepSeek-V3.2
LIGER_ENABLE=1 SGLANG_DSA_FUSE_TOPK=1 \
python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --tp-size 8 \
  --context-length 131072 \
  --max-running-requests 1 \
  --page-size 64 \
  --chunked-prefill-size 8192
```

Look for `LIGER Prefill+Decode hooks installed` in the worker logs. The first optimized decode call logs `LIGER Decode active`. For a native baseline, restart with `LIGER_ENABLE=0` and keep the other settings fixed.

- **Startup checks.** The [plugin](indexer_method/sglang_plugin.py) requires a context limit divisible by 64 between 57,344 and 131,072. Keep pipeline and data parallelism at 1 and disable context parallelism and speculative decoding. With FP8 KV cache, avoid `flashmla_sparse` prefill because it returns ragged IDs.
- **Per-call dispatch.** The [prefill adapter](indexer_method/runtime.py) uses native selection until the visible prefix reaches 57,344 tokens. To exercise LIGER prefill, try a fresh 65,536-token prompt. Chunks that fail the [layout and length checks](indexer_method/contract.py) use SGLang's native selector.

## Citation

```bibtex
@misc{shi2026acceleratinglearnedsparseattention,
  title         = {Accelerating Learned Sparse Attention via Low-bit Indexing with Grouped Execution and Refinement},
  author        = {Jiayang Shi and Zhichao Sun and Tao Ji and Tao Gui and Qi Zhang and Xuanjing Huang},
  year          = {2026},
  eprint        = {2612.17562},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.17562}
}
```
