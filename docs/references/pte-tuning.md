# PTE-Tuning: Harness-Level Behavior Routing via the Linux MMU

> **Key Qualification:** Despite the "fine-tuning" headline, PTE-Tuning (*alesha-pro/weird-silicon*, Dec 2026) is **not** a replacement for model training (**CPT $\rightarrow$ MT $\rightarrow$ SFT $\rightarrow$ RL**). You cannot inject new domain knowledge or run policy optimization by permuting frozen pages. It is a **systems hack for harness-level behavior steering**—closer in spirit to **PyReFT / steering vectors**—implemented via Linux virtual memory.

The backing weight file stays strictly read-only (`0444`, identical SHA-256). An adapter is just a sparse list of **$4\text{-KiB}$ virtual-to-physical page-table swaps** applied via `mmap(..., PROT_READ, MAP_FIXED | MAP_SHARED, ...)`.

---

### 1. Where It Fits in the Stack (Training vs. Harness)

* **Model Training (`CPT` $\rightarrow$ `MT` $\rightarrow$ `SFT` $\rightarrow$ `RL`):** Builds the actual brain using continuous gradient updates (or QLoRA/Unsloth on GPU-poor setups). **Do not use PTE-Tuning here.**
* **Agent Harness Augmentation (Post-Deployment):** Sits *right before CPU inference* as a **$38\text{ ms}$ mode switch** for narrow, deterministic behaviors (strict JSON, SQL schemas, tool-call syntax, math formatting).
* **PTE-Tuning vs. PyReFT:**
  * **PyReFT / Steering Vectors:** Nudges *activations* at inference time. Works cleanly on **GPUs** without hitting CUDA's page-granularity wall.
  * **PTE-Tuning:** Permutes *weight page pointers* via the Linux MMU. Wins on **CPU swarms** where you want **zero extra inference FLOPs** and kernel-level RAM sharing.

---

### 2. The Business Use Case: Zero-FLOP Multi-Tenant Agent Harnesses

The real business value is **high-density, multi-skill CPU serving** where RAM and compute are tight:
1. **Multi-Tenant CPU Swarms:** Run **16+ specialized worker roles** (or customer/department schemas) sharing **one $768\text{ MiB}$ read-only base model** in physical RAM (`Shared_Clean`), with only **$24\text{ KB}$** private overhead per process—instead of $12\text{ GiB}$ duplicated in memory.
2. **Instant Mode Switching ($38\text{ ms}$):** Flip a single worker between *strict JSON emitter*, *SQL builder*, *math verifier*, and *base model* in **$38.24\text{ ms}$** ($1.895\text{ ms}$ single-layer) without reloading weights or restarting processes.
3. **Cryptographic Integrity / Regulated Environments:** Ship and enforce custom task behaviors while keeping the backing model file `0444` read-only with an **unchanged SHA-256 hash**.
4. **Over-the-Wire Skill Distribution:** Sync specialized harness modes as **$18\text{–}23\text{ KiB}$ swap lists** instead of megabytes of LoRA weights.

---

### 3. The Receipts (Qwen3-8B BF16, 8 `gate_proj` Layers)

| Metric | Base Qwen3-8B | LoRA ($r=8$) | PTE-Tuning (SQL / Math) |
| :--- | :--- | :--- | :--- |
| **Adapter Size** | $0\text{ KiB}$ | $2,048\text{ KiB}$ | **$22.84\text{ KiB}$ / $18.02\text{ KiB}$** ($90\times\text{–}114\times$ smaller) |
| **Extra Compute** | $0\text{ FLOPs}$ | $+A \cdot B$ matmul | **$0\text{ FLOPs}$** ($-0.22\%$ to $+0.40\%$ GEMV delta) |
| **SQL-in-JSON NLL** | $1.717$ ($0\%$ exact) | $0.0183$ ($91.7\%$ exact) | **$0.0308$ ($100\%$ valid / $83.3\%$ exact)** |
| **Style-Math NLL** | $1.235$ ($0\%$ exact) | $0.00004$ ($100\%$ exact) | **$0.00427$ ($95.8\%$ exact)** |
| **Hot-Switch Time** | — | Reload/merge | **$38.24\text{ ms}$** (all 8 layers) / **$1.895\text{ ms}$** (1 layer) |
| **RAM Sharing** | $1\times$ base | Per-adapter overhead | **$98.5\text{ MB}$ `Shared_Clean`**, only **$24\text{ KB}$ `Private_Dirty`** |

*Control check:* Random page swaps score $0.0\%$ on both tasks, proving the sparse swap indices carry real routing signal rather than noise. Note that finding those swaps *still* requires an upfront optimization pass (using gradients/loss as a compass to pick discrete swaps)—it only eliminates extra FLOPs at **inference**.

---

### 4. Why This Fits Your Orchestration Thesis

Your `agy`/Codex setup and PTE-Tuning solve the exact same bottleneck from two directions: **using a dumb, deterministic OS/systems primitive instead of paying an AI tax.**

* **Watchdog Script $\leftrightarrow$ Linux MMU:** You refused to pay an LLM to babysit itself and wrapped it in zero-token shell rules. PTE-Tuning refuses to pay extra FLOPs/VRAM for LoRA adapters and wraps the weights in zero-compute `mmap` page tables.
* **$2.94\%$ Quota $\leftrightarrow$ $18\text{-KiB}$ Adapter:** When you treat the underlying engine as fixed and immutable, the *harness/orchestration layer* (a tiny swap list or a $\phi$-timed radio check) becomes absurdly small and cheap to switch.

---

### 5. The Hardware Catch & Scope Limits

* **CPU vs. GPU Page Granularity:** Linux CPU virtual memory operates at **$4\text{-KiB}$** pages ($2$ pages per BF16 row in Qwen3-8B's $12{,}288 \times 4{,}096$ `gate_proj`). On an RTX 3090, `cuMemGetAllocationGranularity` returns **$2.0\text{ MiB}$** ($256$ BF16 rows per granule). You can't do fine-grained $4\text{-KiB}$ page swaps natively in CUDA VRAM—this is strictly a **CPU-inference / EPYC trick**.
* **Narrow Scope:** Only proven on structured-format tasks (SQL-in-JSON, Style-Math) across 8 upper-mid `gate_proj` layers.

---

### 6. Bonus Synergy: Harness Adapters as NEAT / AlphaEvolve Genomes

Because a PTE adapter is literally just a **sparse list of integer swap pairs** (`(src_page, dst_page)`):
* **Trivial Genotype:** An adapter is an $18\text{-KiB}$ permutation genome—no gradient buffers, no dense matrices to mutate.
* **Zero-Cost Eval & Crossover:** You can evolve, speciate, and cross over harness routing modes in **$38\text{ ms}$ hot-swaps** inside a single shared-RAM worker pool, with a deterministic watchdog killing bad permutations before they ever finish a generation.