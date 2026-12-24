# ClaimGuard AI — Master Architecture & Build Blueprint

> **Role of this document:** High-level system overview, domain context, and engineering contract for **Claude Code**.
> **Workflow:** Build strictly **one stage at a time**. Do not skip ahead, invent unrequested infrastructure, or bypass audit/approval gates. Detailed stage-by-stage implementation specs and `pytest` acceptance criteria will be provided in separate prompts.

---

## 1. Product Goal & Domain Scope
**ClaimGuard AI** is an auditable, privacy-first claims and document-triage backend + reviewer UI designed for enterprise insurance, banking, and fintech workflows (adaptable to multi-domain document compliance).

- **Core problem:** Manual claim adjudication is slow; ungrounded LLMs hallucinate policy clauses, leak PII, and cannot safely execute financial mutations.
- **Core promise:** Every claim produces a **cited, redacted, replayable decision packet** with deterministic fraud checks, read-only MCP evidence tools, and a mandatory human/SIU approval gate before any payout or final denial.
- **Target environment:** Local Windows/WSL2/Docker Desktop bring-up (`docker compose up --build`), clean Python 3.11+ services, and a demo-ready reviewer UI + seed fixtures.

---

## 2. Non-Negotiable Engineering Invariants
1. **No raw PII in LLM prompts or vector indexes:** Mask/tokenize PII before embedding or generation; store token-to-PII mappings in an isolated, access-controlled table.
2. **Idempotency & backpressure at the edge:** `POST /claims` requires an `Idempotency-Key` header, enforces Redis rate limits (`429` on bursts), persists a `PENDING` record, and enqueues async work (`202 Accepted`).
3. **Citations or refusal:** Policy decisions must reference retrieved clause IDs; missing policy support returns an explicit refusal/escalation state (`INSUFFICIENT_POLICY_EVIDENCE`) rather than guessing.
4. **MCP boundary:** MCP tools exposed to triage agents are **read-only / evidence-gathering** by default. State transitions (`ESCALATE_TO_SIU`, `PROPOSE_SETTLEMENT`) write to explicit approval queues—never autonomous disbursement.
5. **Immutable auditability:** Every processing stage appends structured telemetry (`request_id`, redaction counts, retrieved chunk IDs, triggered fraud rules, model/prompt version, latency, and token/cost estimates).

---

## 3. Target Repository Layout
```text
claimguard-ai/
├── PROJECT_BLUEPRINT.md
├── README.md
├── docker-compose.yml
├── .env.example
├── pyproject.toml
├── infra/
│   └── init.sql
├── fixtures/
│   ├── policies/           # Standard Health, Auto, and Life policy wordings with clause IDs
│   ├── bills/              # Synthetic PDF/PNG bills, receipts, and repair estimates
│   └── eval/
│       └── claims.jsonl    # Golden evaluation set (clean, denial, PII, injection, fraud)
├── src/
│   └── claimguard/
│       ├── config.py       # Pydantic Settings
│       ├── db/             # Async SQLAlchemy / psycopg pool & models
│       ├── api/            # FastAPI routes, schemas, idempotency & rate-limit middleware
│       ├── workers/        # Async queue consumers
│       ├── ingestion/      # PDF parsing, OpenCV cleanup, OCR, PII redaction vault
│       ├── rag/            # Chunking, embeddings, pgvector + FTS + RRF, LLM adjudicator
│       ├── triage/         # Deterministic SIU rules, cross-doc checks, risk band routing
│       ├── mcp_server/     # MCP Python SDK server (stdio / Streamable HTTP)
│       ├── audit/          # Immutable audit writer & request_id replay helpers
│       └── ui/             # Lightweight 3-panel reviewer UI (Streamlit or web client)
├── scripts/
│   ├── generate_bills.py   # Synthetic PDF/PNG bill generator
│   └── seed_demo.py        # One-command policy & demo claim seeder
└── tests/
    ├── test_stage1_intake.py
    ├── test_stage2_redaction.py
    ├── test_stage3_rag.py
    ├── test_stage4_triage_mcp.py
    └── test_stage5_evals.py
```

---

## 4. Technology Stack — Where & How to Use Each Tool

| Technology | Where It Lives | How to Use It |
| :--- | :--- | :--- |
| **Docker Compose** | Root orchestration (`docker-compose.yml`) | Pin service images, define healthchecks, and set `shm_size` large enough for PostgreSQL `pgvector` HNSW index builds. |
| **FastAPI + Pydantic v2** | `src/claimguard/api/` | Validate incoming claim payloads, enforce `Idempotency-Key`, return `202 Accepted` and `429 Too Many Requests` cleanly. |
| **Redis** | Edge + Worker guard | Store idempotency fingerprints/TTLs, run token-bucket rate limiting, and back async task queuing/caching. |
| **PostgreSQL + `pgvector`** | Primary datastore (`infra/init.sql`) | Store claims, isolated PII token maps, policy chunks (`vector` + HNSW index), `tsvector` FTS columns, SIU approval queues, and audit logs. |
| **PDF Parser + OpenCV + OCR** | `src/claimguard/ingestion/` | Extract text from digital PDFs; deskew, denoise, and threshold scanned/noisy bill images before OCR. |
| **Regex + NER Redactor** | `src/claimguard/ingestion/` | Replace names, national IDs, phones, and accounts with typed surrogate tokens (`CLAIMANT#104`) before any AI call. |
| **Embeddings + RRF + Gemini** | `src/claimguard/rag/` | Combine dense HNSW similarity and lexical `tsvector` search via Reciprocal Rank Fusion (RRF); enforce structured JSON output with mandatory clause IDs. |
| **Deterministic Rules + SQL** | `src/claimguard/triage/` | Catch early-loss windows (<30 days), duplicate invoices, threshold-proximity amounts, and cross-document date/diagnosis mismatches. |
| **MCP Python SDK** | `src/claimguard/mcp_server/` | Expose typed read-only evidence tools (`get_policy_status`, `fetch_prior_claim_count`); route logs to `stderr` so `stdio` JSON-RPC framing stays intact. |
| **Audit & `pytest`** | `audit/`, `tests/` | Persist replayable `request_id` traces and run automated contract, prompt-injection, and golden-set evaluations. |
| **Reviewer UI** | `src/claimguard/ui/` | Render a 3-panel demo dashboard: masked claim text, cited policy clauses, and SIU/human approval controls. |

---

## 5. Stage-by-Stage Build Roadmap (Overview Only)

### Stage 1 — Front Door, Storage & Async Intake
- **Goal:** Boot the local container stack and accept idempotent, rate-limited claims asynchronously.
- **Steps:**
  1. Configure `docker-compose.yml` (FastAPI app, worker, PostgreSQL with `pgvector`, Redis) and `.env.example`.
  2. Write `infra/init.sql` with core tables (`claims`, `pii_vault`, `policy_chunks`, `siu_reviews`, `audit_events`).
  3. Implement FastAPI `POST /claims` and `GET /claims/{claim_id}` with Pydantic v2 validation.
  4. Wire Redis idempotency (duplicate keys return the original `claim_id`) and token-bucket rate limiting (`429`).
  5. Enqueue `PENDING` claims to the async worker and verify with `tests/test_stage1_intake.py`.
- **Exit signal:** `POST /claims` returns `202`, retries return the same `claim_id`, traffic bursts return `429`, and container healthchecks pass.

### Stage 2 — Document Parsing & PII Redaction Vault
- **Goal:** Turn raw PDFs and scanned bills into sanitized text with zero PII leakage into downstream AI layers.
- **Steps:**
  1. Build synthetic bill/form generator (`scripts/generate_bills.py`) for realistic PDF/PNG test fixtures.
  2. Implement PDF text extraction plus OpenCV image cleanup + OCR fallback for scanned documents.
  3. Implement deterministic regex + NER redaction swapping sensitive entities for typed surrogate tokens (`CLAIMANT#104`, `ID#209`, `PHONE#881`).
  4. Store restricted token-to-PII mappings in `pii_vault` and ensure logs/prompts never receive raw PII.
- **Exit signal:** `tests/test_stage2_redaction.py` confirms clean OCR extraction and verified PII masking with zero raw PII in logs or downstream payloads.

### Stage 3 — Hybrid Policy RAG & Grounded Adjudication
- **Goal:** Retrieve exact policy clauses and produce citation-backed eligibility assessments or explicit refusals.
- **Steps:**
  1. Create sample Health, Auto, and Life policy documents in `fixtures/policies/` with explicit clause IDs (`CLAUSE-4.2`, `EXCL-09`).
  2. Chunk policies by clause boundary, generate embeddings, and index both `pgvector` (HNSW) and PostgreSQL `tsvector`.
  3. Implement hybrid retrieval combining vector and lexical rankings via Reciprocal Rank Fusion (RRF).
  4. Build the Gemini structured adjudicator requiring exact clause citations, prompt-injection hardening, and `INSUFFICIENT_POLICY_EVIDENCE` refusals when unsupported.
- **Exit signal:** `tests/test_stage3_rag.py` verifies exact clause citations on waiting-period/exclusion cases and safe refusals on injected or out-of-scope claims.

### Stage 4 — Fraud Triage, MCP Tools & Approval Gates
- **Goal:** Combine hard SIU rules, cross-document checks, and bounded MCP evidence lookups while keeping payouts locked behind human review.
- **Steps:**
  1. Implement deterministic SIU red-flag checks (early-loss window, duplicate invoice IDs, threshold proximity, policy date violations).
  2. Implement cross-document consistency validation between intake metadata and extracted bill text.
  3. Build the MCP Python SDK server (`src/claimguard/mcp_server/`) exposing read-only evidence tools (`get_policy_status`, `fetch_prior_claim_count`, `check_provider_frequency`).
  4. Route `LOW`, `MEDIUM`, and `HIGH` risk bands cleanly, writing `MEDIUM`/`HIGH` claims to `siu_reviews` with human approve/reject endpoints.
- **Exit signal:** `tests/test_stage4_triage_mcp.py` validates fraud-rule triggers, MCP tool contracts, and blocked autonomous payouts.

### Stage 5 — Audit Replay, Eval Harness & Demo UI
- **Goal:** Make every decision inspectable, regression-tested, and ready for live or recorded company demos.
- **Steps:**
  1. Finalize immutable `audit_events` persistence and a `GET /claims/{claim_id}/audit` replay endpoint.
  2. Build `fixtures/eval/claims.jsonl` and `tests/test_stage5_evals.py` scoring citation accuracy, PII redaction recall, injection resistance, and fraud flag recall.
  3. Create `scripts/seed_demo.py` to populate policies and representative demo claims in one command.
  4. Build the 3-panel reviewer UI (`src/claimguard/ui/`) showing masked claim input, retrieved policy clauses, and SIU approval controls, and document the 5-minute demo flow in `README.md`.
- **Exit signal:** Full `pytest` suite passes on a clean Docker volume, and the seeded 3-panel UI demo runs end-to-end without manual DB edits.

---

## 6. Collaboration Protocol (User + Research Agent + Claude Code)
- **Before each stage:** Obtain the detailed stage prompt/spec from the research agent, then pass it to Claude Code scoped strictly to that stage's files.
- **During each stage:** Claude Code implements the files, runs `pytest` for that stage, and fixes any local environment or test issues until green.
- **After each stage:** Inspect `git diff` and bring any edge cases, schema tweaks, or tricky failures back to the research agent for review before advancing to the next stage.

---

## 7. Decisions Made During Implementation
- **Human approval (Stage 4):** Every risk band, including `LOW`, stops at `PENDING_HUMAN_APPROVAL`. This replaces the `MEDIUM`/`HIGH`-only queue in Section 5 and the planned `siu_reviews` table; decisions are stored in `human_decisions`. Nothing is paid, approved or closed automatically.
- **Who may decide:** `adjuster` decides `LOW` and `MEDIUM` claims. `HIGH` claims, escalation to SIU and escalated claims need `siu_reviewer` or `admin`. Only `admin` can reopen a decided claim.
- **Order of checks:** Fraud triage runs before Gemini and its result is never part of the prompt, so recorded demo answers stay valid.
- **Accepted risk, undeclared names:** Automated redaction misses about 8% of capitalised names that have no label and were not declared (measured by `tests/test_stage2_name_recall.py`), mostly witnesses whose names are ordinary words. The residual scan uses the same detector and does not catch them, so with live Gemini such a name can leave the system. There is deliberately no mandatory human review before Gemini. The declared `claimant_name` is always removed, and is cleared from `claims` once vaulted.
- **Free demos:** `GEMINI_PROVIDER=replay` must keep working offline. Changing the prompt, policies, redaction or model means recording again with `scripts/record_demo.py`.
- **Workbench (Stage 5):** A web page served by the API at `/`, with no framework, CDN or extra service. Reviewer data comes from `GET /claims/{claim_id}/packet`; callers without a reviewer role see only status and redacted text.
- **Fraud advice wording:** `LOW` risk recommends `NO_FRAUD_FLAGS`, not `APPROVE`, because the rules say nothing about cover.
- **Resetting the demo:** `scripts/reset_demo.py` is the only way to erase audit history. It is a command, works only in demo mode, and has no button in the workbench.
