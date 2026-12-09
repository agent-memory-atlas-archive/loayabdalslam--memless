<img width="128" height="128" alt="memless-logo" src="https://github.com/user-attachments/assets/8e3f2308-32db-4150-862c-1716b2590f43" /><p align="center">
  ![Up<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128" fill="none">
  <!-- Subtle cyan dashed temporal arc connecting top nodes -->
  <path d="M34 46 Q64 26 94 46" stroke="#38BDF8" stroke-opacity="0.55" stroke-width="3.5" stroke-dasharray="6 6" stroke-linecap="round"/>
  <!-- Top-left indigo node -->
  <circle cx="34" cy="46" r="10" fill="#818CF8"/>
  <!-- Top-right violet node -->
  <circle cx="94" cy="46" r="10" fill="#C084FC"/>
  <!-- Center luminous ring node -->
  <circle cx="64" cy="68" r="12" fill="#FFFFFF" stroke="#818CF8" stroke-width="5"/>
  <!-- Bottom-left cyan node -->
  <circle cx="34" cy="92" r="9" fill="#38BDF8"/>
  <!-- Bottom-right cyan node -->
  <circle cx="94" cy="92" r="9" fill="#38BDF8"/>
</svg>
loading memless-logo.svg…]()

</p>

<h1 align="center">Memless</h1>
<p align="center">
  <strong>Hyper-Compressed, Rust-Powered Agentic Graph Database with Natural Language Querying</strong>
</p><img width="2880" height="2040" alt="screenshot-hero" src="https://github.com/user-attachments/assets/eacef855-7ef0-4dd6-a8a3-d0745cc1f248" />


<p align="center">
  <a href="https://pypi.org/project/memless/"><img src="https://img.shields.io/badge/PyPI-pip_install_memless-3776AB?style=for-the-badge&logo=pypi&logoColor=white" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/Core-Rust_1.98_abi3-DEA584?style=for-the-badge&logo=rust&logoColor=white" alt="Rust Core" />
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/API-FastAPI_+_MCP-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI & MCP" />
  <img src="https://img.shields.io/badge/Benchmarks-Hugging_Face_Verified-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face Verified" />
  <img src="https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge" alt="MIT License" />
</p>

<p align="center">
  <a href="https://memless.racore.xyz/"><strong>Live Website (memless.racore.xyz)</strong></a> ·
  <a href="https://memless.racore.xyz/docs"><strong>/docs (Architecture &amp; Pros/Cons)</strong></a> ·
  <a href="#one-command-quickstart"><strong>1-Command Quickstart</strong></a> ·
  <a href="#benchmarks"><strong>Benchmarks</strong></a> ·
  <a href="#mini-projects"><strong>Mini-Projects (Memory &amp; RAG)</strong></a>
</p>

<p align="center">
  <a href="https://memless.racore.xyz/">
<img width="2880" height="2040" alt="screenshot-hero" src="https://github.com/user-attachments/assets/507f2622-2ae0-4c9b-8c6e-97fc75cd8cca" />

  </a>
</p>

---

## Why Memless?

**Memless** is an embedded-first, distributed-ready **Graph Database built specifically for AI Agents** — combining a **hyper-compressed Rust core (`8.08 bytes/edge`)** with a **Natural Language Query Engine (Arabic & English)**.

- **1-Command Launch (`pip install memless` / `uvx memless demo`)**: Pre-compiled Rust binary wheels via `maturin` (`abi3-py311`) — zero Rust compiler, zero Docker, zero JVM required for end users.
- **`RustMemoryPalace` (`0.017 ms` Retrieval)**: Combines morphological root-skeleton BM25+, bigram entity phrases, rare-entity bridge graphs, and session-diverse spreading activation.
- **Bi-Temporal Time-Travel (`as_of`)**: Tracks World Time (`valid_from`, `valid_to`) and Transaction Time (`recorded_at`, `invalidated_at`, `superseded_by`) — facts evolve without erasing history.
- **Git-Like Memory Branching**: `fork_branch()`, `merge_branch()`, `discard_branch()` let agents simulate plans safely without polluting `main`.
- **Execution & Provenance Graph**: First-class `Agent -> Run -> Step -> ToolCall -> Decision` lineage with `INFLUENCED_BY` links.
- **Planet-Scale Hyper-Compression**: **`8.08 bytes/edge`** on real Freebase KG data (`FB15k-237`) + **1-Bit `POPCNT` vectors** (**25.6×–32× smaller**) + **Zero-State Trillion-Agent TCP Cluster (`RF=2`)**.

---

<h2 id="one-command-quickstart">1-Command Quickstart (PyPI + CLI)</h2>

```bash
# End-user install (pre-compiled Rust binary wheel — no Rust toolchain needed!)
pip install memless

# Or run immediately with uvx:
uvx memless demo      # Live bilingual (AR/EN) + time-travel + provenance demo
uvx memless serve     # Start FastAPI REST server at http://127.0.0.1:8080
uvx memless mcp       # Start native MCP stdio server for Claude / Cursor / Antigravity
```

### Build From Source (Contributors)
```bash
uv sync --extra dev --extra bench
uv run maturin develop --release
uv run pytest -v
```

---

<h2 id="benchmarks">Verified Hugging Face Benchmarks</h2>

<p align="center">
  <a href="https://memless.racore.xyz/#benchmarks">
    <img width="2880" height="2040" alt="screenshot-benchmarks" src="https://github.com/user-attachments/assets/c190986e-0da8-4e32-9552-cd560676837f" />

  </a>
</p>

> All Memless, DuckDB, NetworkX, and Pure Vector RAG numbers below are **measured live** on 3 official Hugging Face datasets (`xiaowu0162/longmemeval`, `hotpotqa/hotpot_qa`, `KGraph/FB15k-237`). Competitor literature numbers are marked *(Published)*.

### 1. Agent Memory — `xiaowu0162/longmemeval` (479 Conversations / 10,960 Turns)

| Rank | System | Accuracy / Metric | Retrieval Latency (p50) | Write-Time LLM Cost |
| :---: | :--- | :---: | :---: | :---: |
| 🥇 | <img src="assets/memless-logo.svg" width="18" valign="middle" /> **Memless** + <img src="https://cdn.simpleicons.org/googlegemini/8E75B2" width="16" valign="middle" /> **Gemini 4 Hydrogen** | **`92.1%` E2E** (`479/479`, `2,886` toks) · `98.6%` updates · `93.2%` temporal | **`0.0201 ms`** | **`$0`** |
| 🥈 | **Mem0** *(Published)* | `~94.4%` LongMemEval / `~92.5%` LoCoMo | `1,000–1,400 ms` | High (LLM per turn) |
| 🥉 | **Zep / Graphiti** *(Published)* | `~90.2%` LongMemEval / `~94.7%` LoCoMo | `87–155 ms` | High (LLM per turn) |
| — | **Pure Vector RAG** | `93.3%` Hit@10 · `82.7%` Hit@5 · `69.4%` R@5 | `0.1018 ms` | `$0` |

### 2. Multi-Hop GraphRAG — `hotpotqa/hotpot_qa` (1,000 Validation Questions)

| Rank | System | Recall / E2E Accuracy | Full Bridge Hit@5 | Retrieval Latency (p50) | Indexing Cost |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 🥇 | <img src="assets/memless-logo.svg" width="18" valign="middle" /> **Memless RustMemoryPalace** | **`91.3%` Recall@5** *(Offline Rust)* | **`83.8%`** *(2.12× Vector!)* | **`0.0169 ms`** | **`$0`** |
| 🥈 | **Microsoft GraphRAG** *(Published)* | `82–84%` Recall@10 *(F1 ~80%)* | High | Seconds | Very High |
| 🥉 | **HippoRAG 2** *(Published)* | `80–85%` Recall@10 | High | Tens of ms | Medium |
| — | **Pure Vector RAG** | `64.0%` Recall@5 (`41.2%` R@2) | `39.5%` | `0.049 ms` | `$0` |

### 3. Graph Database & Compression — `KGraph/FB15k-237` (310,116 Real Triples)

| Rank | Engine | Ingestion Speed | Disk Size (`B/edge`) | 2-Hop BFS (p50) | Time-Travel `as_of` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 🥇 | <img src="assets/memless-logo.svg" width="18" valign="middle" /> **Memless Compressed CSR (Rust)** | **`7.43M edges/s`** (`41.7 ms`) | **`2.39 MB` (`8.08 B`)** | **`0.007 ms`** | **`0.029 ms`** *(Disk Seek)* |
| 🥈 | <img src="assets/memless-logo.svg" width="18" valign="middle" /> **Memless 16-Shard (Rust)** | **`6.79M edges/s`** (`45.7 ms`) | `11.94 MB` (`40.38 B`) | **`0.006 ms`** | **`0.0005 ms`** *(RAM CSR)* |
| 🥉 | <img src="https://cdn.simpleicons.org/duckdb/FFF000" width="16" valign="middle" /> **DuckDB (On-Disk SQL)** | `2.68M edges/s` (`115.5 ms`) | `8.01 MB` (`27.09 B`) | `7.213 ms` | `1.222 ms` |
| — | <img src="https://cdn.simpleicons.org/python/3776AB" width="16" valign="middle" /> **NetworkX (RAM-Only)** | `470K edges/s` (`659.5 ms`) | `0 MB` *(Volatile)* | `0.195 ms` | `0.0124 ms` |

---

<h2 id="mini-projects">Tiered Mini-Projects (Memory &amp; RAG)</h2>

<p align="center">
  <a href="https://memless.racore.xyz/#examples">
    <img src="assets/screenshot-examples.png" alt="Memless Mini-Projects Code Examples" width="100%" />
  </a>
</p>

| Level | Project | Focus | Run Command |
| :--- | :--- | :--- | :--- |
| **Level 1** | [01_memory_bilingual_timetravel.py](examples/01_memory_bilingual_timetravel.py) | Arabic &amp; English Memory + Contradictions + `as_of` Time-Travel | `uv run python examples/01_memory_bilingual_timetravel.py` |
| **Level 2** | [02_multihop_graphrag.py](examples/02_multihop_graphrag.py) | `RustMemoryPalace` Multi-Hop GraphRAG in `0.017 ms` | `uv run python examples/02_multihop_graphrag.py` |
| **Level 3** | [03_multiagent_branching_provenance.py](examples/03_multiagent_branching_provenance.py) | Multi-Agent ACL Scopes + `fork_branch()` + `Run→Step→Tool→Decision` | `uv run python examples/03_multiagent_branching_provenance.py` |

---

## Architecture

```mermaid
flowchart TD
    Agent["AI Agent / App / MCP Client"] --> SDK["1-Command CLI | Python SDK | FastAPI REST | MCP stdio"]
    SDK --> Ingest["Ingestion & Bi-Temporal Conflict Resolution"]
    SDK --> Router["Natural Language Query Router (AR & EN)"]
    Router --> Palace["RustMemoryPalace (Root-Skeleton BM25+ & Spreading Activation)"]
    Router --> DSL["NL-to-GraphDSL Compiler"]
    Router --> MultiHop["Agentic Multi-Hop Planner"]
    Ingest --> Core["Compiled Rust Core (PyO3 abi3 — Pre-Built PyPI Wheels)"]
    Palace --> Core
    DSL --> Core
    MultiHop --> Core
    Core --> CSR["Compressed CSR (8.08 B/edge) + O(1) Disk Seek"]
    Core --> Vec["1-Bit POPCNT + int8 Quantized Vectors"]
    Core --> Cluster["Consistent Hash Ring + RF=2/3 TCP Cluster"]
```

---

---

## Author & Labs

Built by **Loaii abdalslam** at **Racore.xyz Labs**.

- Email: `hi@racore.xyz` · `loaiabdalslam@gmail.com`
- Website: [memless.racore.xyz](https://memless.racore.xyz/)
- Repository: [github.com/loayabdalslam/memless](https://github.com/loayabdalslam/memless)

## License

MIT License — see [LICENSE](LICENSE).
