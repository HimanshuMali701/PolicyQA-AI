# PolicyQA-AI

Local, CPU-compatible RAG assistant for health insurance policy Q&A with deterministic policy-edition/regulatory resolution and exact physical PDF page citations.

## Architecture & Key Decisions
- **Ingestion & Tables (`src/ingestion.py`, `src/chunking.py`)**: Parses `corpus/text/` (`--- page N ---`) validated against PyMuPDF page counts (`432` physical pages, `431` indexed, `1,269` chunks) into `1,599` windows (`1,476` text `<= 440` tokens + `123` `find_tables()` windows), plus lazy `get_text("words")` borderless table reconstruction and `Header: Value` serialization with dynamic sum-insured matching.
- **Hybrid Retrieval (`src/retriever.py`)**: `BAAI/bge-small-en-v1.5` (384-dim `float32` cosine) + `BM25Okapi` (preserving UINs, `Excl01`, `%`, `₹`) fused via RRF (`k=60`, `dense_top_k=30`, `sparse_top_k=30`). Cached locally in `.cache/` (`~6.4 MB`).
- **Policy & Regulatory Resolver (`src/resolver.py`, `src/metadata.py`)**: Extracts insurer/product/UIN/dates, maps filing-FY edition intervals (`v1` vs. `v2`), and applies IRDAI effective dates (`2024-04-01`, `2024-05-29`, `2024-07-31`) relative to customer renewal dates as of `2026-12-01`. Absent products abstain deterministically (`0` LLM calls).
- **Single-Stage Generation & Validation (`src/prompts.py`, `src/llm.py`, `src/validator.py`, `src/pipeline.py`)**: Single-stage generation is the default (`ENABLE_TWO_STAGE` is disabled by default after 2-stage doubled latency to `34 min` without accuracy gains). Adaptive evidence budgets (`3,600–7,200` chars) trim noise while preserving every required group. `enum`-constrained JSON schema, `E1..En` citation mapping, and max `1` repair call enforce grounding.

## Setup & Execution (Windows, Python 3.12)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:LLM_BASE_URL = "http://localhost:11434"
$env:LLM_MODEL = "gemma3:4b"
python run.py --corpus ./corpus --questions ./questions.jsonl --out ./answers.jsonl --trace ./trace.jsonl
```
Optional: `LLM_TIMEOUT_SECONDS` (default `240`; `300` used for `gemma3:4b` on CPU).

## Measured Results, Model Calls & Performance
- **Tested Models (7.24 GB RAM CPU-only laptop)**: Primary final evaluation with **`gemma3:4b`**; earlier baselines tested `gemma3:1b` (`374.66s`, faster but weaker reasoning) and `phi3:mini` (`3/6` timeouts at `240s`).
- **Index**: Cold build `670.14s` (CPU) | Warm cache load `0.08–0.10s`. Retrieval: `Hit@3=1.00`, `SourceCov=1.00` (`149.1 ms/q`).
- **Final Practice Set (`gemma3:4b`, 6 questions)**: **`663.68s` (11.06 min)**, **`6` calls (`1` call/question)**, `0` failures, `1,223–2,867` prompt tokens (`63.7–185.0s/q`). **4/6 fully correct** (`p02`, `p03`, `p04`, and `p06` abstention); `p01` and `p05` incorrect.
- **Synthetic Unseen (`gemma3:4b`, 3 questions)**: `197.06s`, `2` calls (`u02` `0` calls/`0.35ms`), `0` failures (`u02`, `u08` correct; `u06` partial).
- **Tests**: `127 passed` (`python -m pytest -v`); `pip check` clean; fresh-venv install verified.

## Limitations, Future Improvements & Time Spent
- **Limitations**: Prototype (not production-ready). Small 4B local models on CPU still occasionally conflate adjacent table columns (`p01`, `u06`) or multi-edition exclusivity (`p05`).
- **With More Time**: Use a 7B+ local model or cross-encoder reranker on GPU, and add full-page layout-aware table indexing during cold build.
- **Time Spent**: Approximately 6 hours, including implementation, testing, evaluation, and documentation.
