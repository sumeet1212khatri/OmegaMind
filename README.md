# OmegaMind 152.8M

A 152.8M-parameter Transformer language model trained from scratch and served directly on CPU via a custom C++17 AVX2/FMA3 inference runtime, memory-mapped FP32 weights, and a 2-worker sticky FastAPI pool.

## Live Deployments

| Surface | URL | Role |
| --- | --- | --- |
| Web App (Render) | https://omegamind.qd.je | Editorial frontend, interactive 6-stage canvas walkthrough, and live chat client (`render/`) |
| Inference Backend & Console (HF Spaces) | https://huggingface.co/spaces/NOT-OMEGA/OmegaMind | Dockerized C++17 AVX2 worker pool, FastAPI SSE server, and telemetry console |
| Direct API Endpoint | https://not-omega-omegamind.hf.space | Public `/api/chat`, `/api/reset`, and `/api/metrics` endpoints |
| Model Weights (C++ FP32) | https://huggingface.co/NOT-OMEGA/OmegaMind | `model.bin` (~611 MB) and `tokenizer.bin` |
| Model Weights (GPU / SafeTensors) | https://huggingface.co/NOT-OMEGA/OmegaMind-GPU | PyTorch state dict, training checkpoint, and HF/vLLM format |

---

## System Architecture

```mermaid
flowchart LR
    U[Browser Client] -->|HTTPS / SSE| R[Render Node Proxy<br/>omegamind.qd.je]
    U -->|CORS + SSE| F[FastAPI Server<br/>app.py]
    R -->|/api/*| F
    F -->|Sticky Session Route<br/>stdin/stdout pipe| W0[EngineWorker 0<br/>OMP_NUM_THREADS=1]
    F -->|Least-Loaded Route<br/>stdin/stdout pipe| W1[EngineWorker 1<br/>OMP_NUM_THREADS=1]
    W0 -->|MAP_SHARED mmap| M[(model.bin<br/>OS Page Cache)]
    W1 -->|MAP_SHARED mmap| M
```

### Design Choices
- **Zero Python math runtime:** Tokenization (`tiktoken` GPT-2 BPE) and SSE framing run in FastAPI (`app.py`), while all Transformer forward passes, KV cache updates, and sampling run in compiled C++17 (`inference.cpp`).
- **OS page-cache sharing:** Both worker processes call `mmap(NULL, size, PROT_READ, MAP_SHARED, fd, 0)` on `model.bin`. Linux backs both processes with the same physical pages (~611 MB once, not duplicated per worker).
- **2-worker sticky pool for 2 vCPUs:** Running 2 independent workers with `OMP_NUM_THREADS=1` avoids OpenMP thread oversubscription while allowing concurrent generation and preserving per-session KV cache affinity via `session_id`.
- **Mid-stream pipe safety:** If a client closes an SSE connection early (`GeneratorExit`), the worker lock is only released after `drain_until_done()` flushes stdout through `DONE` or `ERROR`, preventing stale tokens from leaking into subsequent requests.

---

## Model & Binary Specification

Trained from scratch in `omegamind.ipynb` on Dual Tesla T4 GPUs (`DataParallel`) over 400,001,249 tokens streamed from NVIDIA Nemotron SFT datasets (`Cascade2-Chat`, `Cascade2-Instruct`, `Cascade2-Science`, `Cascade2-Math`, `Nemotron-Math-v3`).

| Parameter | Value |
| --- | --- |
| Parameters | 152.83M (tied `wte` and `lm_head.weight`) |
| Layers (`n_layer`) | 16 |
| Attention Heads (`n_head`) | 12 (head dim 64) |
| Hidden Size (`n_embd`) | 768 |
| FFN Inner Size | 3072 (`4 * n_embd`, GELU) |
| Context Window (`block_size`) | 1024 tokens |
| Vocabulary (`vocab_size`) | 50,304 (GPT-2 BPE, EOT `50256`) |
| Weight Precision | IEEE-754 FP32 |

### `model.bin` Binary Layout
1. **Header (20 bytes):** 5 consecutive `int32` values `[n_layer, n_head, n_embd, block_size, vocab_size]`.
2. **Embeddings:** `wte` (`vocab_size * C`), `wpe` (`block_size * C`).
3. **Transformer Blocks (`0..15`):** `ln1_w`, `ln1_b`, `c_attn_w`, `c_attn_b`, `c_proj_w`, `c_proj_b`, `ln2_w`, `ln2_b`, `fc_w`, `fc_b`, `mlp_proj_w`, `mlp_proj_b`.
4. **Output Head:** `ln_f_w`, `ln_f_b`, `lm_head_w` (`vocab_size * C`).

---

## Engine & Concurrency Internals

### C++17 Inference (`inference.cpp`)
- **SIMD Kernels:** Hand-written AVX2 + FMA3 intrinsics (`_mm256_fmadd_ps`) in `layer_norm`, `matmul_vec`, `matmul_vec_serial`, `dot_avx2_safe`, and `weighted_acc_avx2`.
- **Prefill vs. Decode:** Prompt tokens are projected in batch via `forward_prefill_batch()` with `thread_local std::vector<float>` scratch buffers; subsequent tokens step via `forward()`.
- **Bounded KV Cache:** Each session allocates `k_cache` and `v_cache` (`16 * 1024 * 768 * 4 * 2` = `100,663,296` bytes, ~96 MiB). Active sessions are capped at `MAX_SESSIONS = 16` per worker with LRU eviction (`evict_lru_session_if_needed()`).
- **IPC Protocol:** Line-delimited commands over `stdin`/`stdout`:
  - `REQUEST|<sess_id>|<csv_tokens>|<max_new>|<temp>|<top_k>|<stop_csv>|<top_p>|<rep_penalty>`
  - `RESET|<sess_id>` -> `RESET_OK`
  - `QUIT` -> releases all sessions, global buffers, weight pointer tables, and `munmap`s `model.bin`.

### Memory Budget (2 vCPU / 16 GB Container)

| Component | Footprint | Notes |
| --- | --- | --- |
| `model.bin` (`MAP_SHARED`) | ~611 MB | Shared once in OS page cache across both workers |
| KV Cache (`2 workers * 16 sessions`) | Up to ~3.00 GiB | Worst-case bound (~96 MiB per active session) |
| Scratch Buffers + Python / Uvicorn | ~250-300 MB | Global FP32 buffers + FastAPI + `tiktoken` |
| **Peak Bounded Footprint** | **~4.0 GB** | Leaves >11 GB headroom inside 16 GB container |

### Security & Container Hardening
- **Validation & Rate Limiting:** Pydantic `Field` regex (`^[a-zA-Z0-9_-]{1,64}$`) blocks pipe injection in `session_id`; input prompts are bounded to `4000` chars and `< 1000` tokens; per-IP sliding-window limiter (`20` requests / `60s`, bounded `2000` IP table) protects `/api/chat` and `/api/reset`.
- **Accurate Container Telemetry:** Reads Linux cgroup v2 (`memory.current` minus `inactive_file`) and cgroup v1 fallbacks rather than host `psutil.virtual_memory().total`, cached for `1.5s`.
- **Browser & Header Security:** OpenAPI/Swagger endpoints are disabled unless `ENABLE_DOCS=1`; CORS restricts origins to `omegamind.qd.je`, `localhost:7860`, and `*.hf.space`; responses include `X-Content-Type-Options: nosniff`, `Referrer-Policy`, and `Permissions-Policy` (without `X-Frame-Options: DENY` so HF Spaces iframe embedding works); streamed markdown is sanitized with `DOMPurify@3.1.6` after `marked@14.1.2`.

---

## API Reference

### `GET /api/metrics`
Returns container CPU/RAM telemetry and worker pool capacity:
```json
{
  "cpu_pct": 8.5,
  "ram_pct": 0.6,
  "ram_used_gb": 0.09,
  "ram_total_gb": 14.9,
  "status": "ok",
  "workers": 2,
  "in_flight": 0,
  "max_in_flight": 12
}
```

### `POST /api/chat`
Streams `text/event-stream` JSON events. Returns HTTP `400` on blank/oversized prompts, `429` on rate limit, and `503` when `in_flight >= MAX_IN_FLIGHT` (`12`).

Request body:
```json
{
  "session_id": "web_abc123",
  "message": "Explain how AVX2 speeds up dot products.",
  "max_tokens": 256,
  "temperature": 0.25,
  "top_k": 8,
  "top_p": 0.85,
  "repetition_penalty": 1.18,
  "is_first_turn": true
}
```

SSE event payloads:
- Queued (only if waiting behind an active request on the pinned worker): `{"status": "queued", "queue_pos": 1, "worker_id": 0}`
- Token chunk: `{"token": "...", "ttft_ms": 84.2, "total_ms": 112.5, "tok_s": 17.8, "ms_per_tok": 56.2, "kv_pos": 42, "tokens": 2, "cpu_pct": ..., "ram_pct": ..., "ram_used_gb": ..., "ram_total_gb": ...}`
- Completion: `{"done": true, "tokens": ..., "ttft_ms": ..., "total_ms": ..., "tok_s": ..., "ms_per_tok": ..., "kv_pos": ..., ...}`

### `POST /api/reset`
Evicts the session from `_session_worker_map` and frees only that session's KV cache inside its pinned C++ worker:
```json
{ "session_id": "web_abc123" }
```

---

## Local Development

### 1. Run Backend with Docker (Recommended)
Requires `x86_64` CPU with AVX2/FMA support. On first boot, `app.py` downloads `model.bin` and `tokenizer.bin` from `NOT-OMEGA/OmegaMind`.
```bash
docker build -t omegamind .
docker run --rm -p 7860:7860 omegamind
```
Open `http://127.0.0.1:7860/` for the inference console.

### 2. Run Backend Directly on Linux
```bash
g++ -O3 -Wall -Wextra -mavx2 -mfma -fopenmp -std=c++17 inference.cpp -o inference
pip install -r requirements.txt psutil==6.0.0
OMP_NUM_THREADS=1 WORKER_OMP_THREADS=1 NUM_WORKERS=2 CONTAINER_VCPUS=2 uvicorn app:app --host 0.0.0.0 --port 7860
```

### 3. Run Render Web Frontend (`render/`)
```bash
cd render
npm install
npm start
```
Or serve static files on port `7860` (whitelisted in Space CORS) while pointing API calls to the HF Space:
```bash
python -m http.server 7860 --bind 127.0.0.1 --directory render
```

---

## Repository Structure

```text
Omegamind/
├── inference.cpp              # C++17 AVX2/FMA3 inference engine (mmap + LRU KV cache)
├── app.py                     # FastAPI 2-worker pool, sticky routing, rate limiting, SSE
├── Dockerfile                 # HF Spaces container image (Python 3.11 + g++ + OpenMP)
├── requirements.txt           # Pinned Python dependencies
├── index.html                 # HF Space telemetry & streaming chat console
├── omegamind.ipynb            # Pre-training, FP32 binary export, and HF Hub upload notebook
├── changes.md                 # Security, memory-hardening, and concurrency audit log
├── OmegaMind-walkthrough.gif  # Walkthrough asset
├── render/
│   ├── index.html             # Production Cream & Black web UI (omegamind.qd.je)
│   ├── token-journey.html     # 60fps interactive 6-stage canvas explainer
│   ├── server.js              # Express static server + /api reverse proxy to HF Space
│   ├── package.json           # Node.js dependencies
│   └── render.yaml            # Render Web Service deployment manifest
└── study-guide/               # Local source atlas viewer
```

---

## Author

Built by **Sumeet Khatri** ([GitHub](https://github.com/sumeet1212khatri/OmegaMind) · [LinkedIn](https://www.linkedin.com/in/khatri-sumeet/) · [NanoMind](https://nanomind.qd.je) · `sumeetkhatri1771@gmail.com`).
