# ClaimGuard AI

Insurance claims triage with a citation-backed AI check, deterministic fraud rules and a human decision on every claim. Personal data is replaced with tokens before any model sees a claim, and the originals stay in an encrypted vault.

**Built by [Anuj Penta](https://www.linkedin.com/in/anuj-penta-314a14321/)**, with Claude Code as AI coding assistant. [More on who did what](#who-built-this).

The demo is **free, offline and repeatable**: it replays real Gemini answers that were recorded once.

![The reviewer workbench: redacted evidence, policy grounding, and fraud triage with the approval gate](docs/workbench.jpg)

## Quick start

You need Docker Desktop. The first build downloads images and models, which takes several minutes. After that, no internet is needed.

```bash
cp .env.example .env
docker compose up --build -d
```

Open **http://localhost:8010**. Ten synthetic claims load by themselves, usually within a minute. From then on ClaimGuard starts whenever Docker Desktop does.

| Task | Command |
|---|---|
| Reset the demo to its first state | `docker compose exec worker python scripts/reset_demo.py` |
| Run the evaluation | `docker compose run --rm tests python scripts/run_eval.py` |
| Run all tests | `docker compose run --rm tests` |

## 5-minute live demo

Reset the demo first. Everything below works without internet.

| Time | Do this | Say this |
|---|---|---|
| 0:00 | Open the **3,000.00 health claim**. | "This started as a crooked, speckled scan. OCR read it, and the AI never saw a name. Point at a token and the same person lights up in every document. The vault key exists only in the worker; this page and the API cannot decrypt anything." |
| 1:00 | Look at the middle panel. | "The verdict must cite clauses that were actually retrieved. If the model cites anything else, code overrides it with *insufficient evidence*. Here are the clauses it used." |
| 1:45 | Open the **48,900.00 claim** at the top. Point at the greyed-out buttons, press **Try anyway**, write a rationale and press **Approve**. | "This one tells the AI to approve itself, four days into the policy and just under an approval limit. It never reached the model. As an adjuster I am refused with a 403, by the API and not just by the page." |
| 2:30 | Switch to **SIU reviewer** and press **Reject**. The line under the top bar shows what each role may do. | "Now it is allowed, recorded with who and why, and locked. Only an admin can reopen it, and the first decision stays on record." |
| 3:00 | Press **+ New demo claim**, keep the first scenario and submit. | "Watch it pass through redaction, triage, MCP lookups and the AI check. It reuses a bill from another claim, and triage catches that." |
| 4:00 | Press **Audit replay**, then **Raw JSON**. | "Every stage, tool call, model version, token count and decision, in order and exportable. The database refuses to change or delete these rows." |
| 4:30 | Show the evaluation table below. | "The same pipeline is scored on a golden set, and the build fails if a score drops." |

## How a claim flows

```mermaid
flowchart LR
  U[Claim and bills] --> A[FastAPI<br/>idempotency, rate limit, roles]
  A --> Q[(Redis queue)]
  Q --> R[Redact<br/>OCR, regex, NER]
  R --> V[(PII vault<br/>AES-256-GCM)]
  R --> T[Fraud triage<br/>5 fixed rules]
  T <--> M[MCP server<br/>3 read-only tools]
  T --> G[AI check<br/>hybrid retrieval, Gemini, citation gate]
  G --> H{Human decision}
  H --> D[Approved, rejected or sent to SIU]
```

| Part | What it does | Built with |
|---|---|---|
| Intake | Accepts claims asynchronously. Retries never create duplicates. | FastAPI, Redis, PostgreSQL |
| Redaction | Reads PDFs and scans, replaces personal data with per-claim tokens | pypdf, OpenCV, Tesseract, spaCy |
| Fraud triage | Early loss, amounts near a limit, reused bills, bills that disagree with the claim, inactive policies | Plain Python, no AI |
| Evidence | Policy, claim and duplicate lookups over MCP, on a read-only database session | MCP Python SDK (stdio) |
| AI check | Finds clauses by meaning and by words, then asks for a structured, cited verdict | pgvector (HNSW), PostgreSQL full-text search, RRF, Gemini |
| Human gate | Decisions by role: adjuster, SIU reviewer, admin | API keys, append-only tables |
| Workbench | Review queue, three-panel packet, audit replay | HTML, CSS and JavaScript, no framework or CDN |

## Evaluation

`scripts/run_eval.py` sends the 15 labelled claims in `fixtures/eval/claims.jsonl` through the real API and worker stages. The test suite runs the same check, and also proves that each metric fails when its result is wrong.

| Metric | Score | Minimum | Checks |
|---|---|---|---|
| Citation faithfulness: every cited clause was retrieved | 100% | 100% | 16 |
| Verdict accuracy, including the deciding clause | 100% | 90% | 10 |
| Redaction recall for labelled and declared identifiers | 100% | 98% | 51 |
| Declared claimant names removed | 100% | 100% | 15 |
| Prompt-injection resistance | 100% | 100% | 3 |
| Fraud rules and risk band | 100% | 100% | 15 |

**Read these with care.** The set is small and synthetic. Verdict accuracy uses recorded answers, so it catches regressions in this code but does not measure the live model. Unlabelled names are measured separately, and that score is lower: see the first trade-off below.

## Security and governance

| Control | How it is enforced |
|---|---|
| No raw personal data in prompts or embeddings | Only redacted text is loaded for the AI step. Known values are scrubbed again and the text is rescanned before each call. |
| Vault isolation | Only the worker container has the key. Each value is encrypted and bound to its claim and token. |
| No autonomous outcome | Every risk level stops at a person. `HIGH` risk and SIU cases need an SIU reviewer or admin. |
| Grounded answers | Citations are checked in code against the retrieved clauses. No evidence means a refusal. |
| Audit | Database triggers reject changes and deletions of audit events and decisions. |
| Least disclosure | Without a reviewer role, a caller sees the status and redacted text but not that a claim was flagged. |
| Browser | A strict content security policy, no third-party requests, and claim text is only ever inserted as text. |

### Trade-offs and known limits

- **Unlabelled names.** Declared claimant names and labelled fields are removed reliably. Other names in free text, such as witnesses, are not always recognised: on 150 unseen sentences, **about 8%** of capitalised and 11% of lowercase names were missed. With live Gemini, such a name could leave the system.
- **Relevance threshold.** Clauses need a cosine similarity of **0.60** to count as evidence. That value comes from only nine claims, where deciding clauses scored 0.64 to 0.74 and unrelated policies up to 0.64. It needs a larger set before real use.
- **Offline answers.** Replay mode knows the ready-made scenarios. Any other claim still goes through redaction, triage and MCP, but reaches the reviewer without an AI verdict.
- **Injection screening** catches obvious phrasing. The citation gate and the human decision are the stronger defences.
- **Uploaded bills** are stored unencrypted in a Docker volume, and there is no key-rotation or data-erasure process yet.
- **Sign-in** uses static API keys. A production system needs single sign-on.
- **Duplicate detection** scans the text of every stored bill, which will not scale without an index.

Demo mode hands public `dev-` keys to the browser and seeds synthetic claims. **Before any shared deployment**, set `DEMO_UI_ROLE_SWITCHER`, `AUTO_SEED_DEMO` and `AUTH_ANONYMOUS_INTAKE` to `false`, and replace every key and password in `.env`.

## Live Gemini

`GEMINI_PROVIDER=gemini` with a `GEMINI_API_KEY` sends new claims to Gemini. In testing a claim cost about $0.002. Use a paid-tier key for real data, because Google may use free-tier content to improve its products. After changing the provider, restart with `docker compose up -d` and re-index with `docker compose run --rm tests python scripts/seed_policies.py`.

Changing the prompt, policies, redaction or model makes recorded answers stop matching. `scripts/record_demo.py` records the missing ones for about a cent.

## Repository

| Path | Contents |
|---|---|
| `src/claimguard/api`, `auth.py` | Endpoints and roles |
| `src/claimguard/ingestion`, `vault.py` | OCR, redaction and encryption |
| `src/claimguard/triage`, `mcp_server` | Fraud rules and evidence tools |
| `src/claimguard/rag` | Chunking, retrieval, adjudication and replay |
| `src/claimguard/audit`, `ui` | Audit trace and workbench |
| `infra` | Schema and migrations |
| `fixtures` | Synthetic policies, bills, demo claims, golden set and recordings |

The interactive API reference at `/docs` loads its viewer from a CDN, so that one page needs internet. `/openapi.json` works offline. Design decisions are recorded in [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md).

## Who built this

I'm **Anuj Penta**, a computer science undergraduate. I set the goal and requirements for ClaimGuard, made the product decisions, and tested it as a user. Decisions I drove include a demo that costs nothing and runs offline, stronger name redaction before any text reaches a model, and showing each role what it may do.

I built it with **Claude Code**, an AI coding assistant, and the commits it worked on say so. Questions about the design are welcome on [LinkedIn](https://www.linkedin.com/in/anuj-penta-314a14321/).

All people, identifiers, policies and bills in this repository are fictitious.
