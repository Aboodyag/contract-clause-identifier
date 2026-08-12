# Project Proposal: Contract Clause Identifier

**An AI system that reads a legal contract and identifies which standard clause types it contains (indemnification, termination, governing law, confidentiality, etc.), fine-tuned on a real legal dataset and served through a self-built API.**

---

## 1. Problem & Goal

Reviewing contracts manually to find specific clause types (limitation of liability, IP assignment, non-compete, etc.) is slow and error-prone. This project builds a system that takes a contract (PDF or text) and returns, per clause type: whether it's present, where it appears, and the relevant excerpt.

**Goal:** fine-tune a small open-source LLM to perform structured clause extraction, evaluate it rigorously against a baseline, and serve it through a production-style FastAPI backend.

**Non-goals (explicitly out of scope, to keep this to a month):** no fine-tuning from scratch (pretraining), no legal advice generation, no multi-language support, no fancy frontend, **no drafting/generating new contracts** (see Section 1.7 — this is a deliberately excluded, much larger project) — a minimal frontend is enough.

**Success criteria:**
- Fine-tuned model outperforms a documented baseline on held-out contracts (measured, not assumed)
- Fine-tuned model's robustness under adversarial paraphrasing is measured, and adversarial training demonstrably improves it (or the honest negative result is documented)
- A working API that accepts a contract and returns structured clause data
- Clean, documented, tested codebase you'd be comfortable walking an interviewer through

---

## 1.5 Competitive Landscape & Differentiation

Be aware going in: "AI that reads contracts" is a real, funded product category — **Ironclad, Spellbook, Robin AI, Evisort, Kira Systems, Luminance, LawGeex** all do versions of this commercially, and a general-purpose model like Claude or GPT-4, prompted well, already does *decent* clause extraction out of the box. If the whole pitch is "I built something that finds clauses in a contract," the honest interview reaction is "couldn't you just ask an LLM to do that?" That's a real weakness if left unaddressed.

**Core differentiator: adversarial robustness (Days 20–23 below).** Prompting a general LLM doesn't give you a *measured, reproducible robustness score* against adversarial text — that requires a real evaluation harness and, ideally, fine-tuning on adversarial examples. Build the clause classifier as planned, then deliberately attack it: paraphrase clauses to preserve legal meaning while trying to fool the classifier, bury clauses in confusing boilerplate, use synonym substitution. Measure how much accuracy degrades under each attack type, then apply adversarial training and measure how much robustness recovers.

This also gives you a second reason it's defensible: it's not just "AI reads contracts," it's a continuation of a specific research thread you already started — you tested YOLOv8's robustness against physical adversarial attacks (tape, patches, graffiti) on traffic signs; this does the equivalent for text classification. Two projects sharing one throughline ("adversarial robustness of AI systems, across vision and text") reads as a deliberate specialization, not five unrelated projects — that's genuinely rare for a junior portfolio and worth pointing to explicitly in interviews.

**Optional stretch goal — playbook deviation detection (see Section 9):** comparing extracted clause language against reference "standard" clauses via embedding similarity. Good if you finish the core path early; not required for the project to be complete.

---

## 1.6 Cost Estimate

| Item | Options | Est. cost |
|---|---|---|
| GPU (fine-tuning) | Colab Pro ($12/mo flat) or RunPod RTX 4090 on-demand (~$0.40/hr, ~35-55 hrs total incl. adversarial training round) | $15–$45 total |
| Experiment tracking | Weights & Biases free tier | $0 |
| Model hosting (inference) | Modal ($30/mo free credit) or RunPod Serverless (pay-per-second) | $0–$10/mo |
| API + DB hosting | Render or Fly.io free/low tiers | $0–$7/mo |
| **Total for the month** | | **$20–$55**, likely toward the low end if you stop idle GPU instances promptly |

---

## 1.7 On "draft a contract of any nature" — why this isn't in scope

You asked whether adding contract *drafting* (generate a full contract from scratch, for any contract type) would change the plan much. Honestly: yes, substantially — enough that it's really a separate project, not an extension. Worth understanding why:

- **Different task entirely.** Clause identification is classification/extraction — bounded, verifiable, easy to score against ground truth. Drafting is open-ended generation — there's no single "correct" contract, which makes rigorous evaluation much harder (you can't just compute F1 against a reference).
- **"Every nature" is enormous scope.** NDAs, leases, employment contracts, M&A agreements, licensing deals — each has different structure, required clauses, and jurisdictional quirks. Covering this properly needs a much broader and more diverse training corpus than CUAD alone provides.
- **Higher stakes.** A classifier that mislabels a clause is a minor annoyance. A generator that produces a legally incomplete or unenforceable contract that someone actually uses is a real liability question, and "AI drafts your legal documents" invites a lot more scrutiny than "AI flags clauses in a document you already have."

**If you want a taste of generation without the scope blowup:** a much smaller, well-contained addition is *clause-level* generation tied to the playbook-deviation stretch goal — e.g. "this contract is missing an indemnification clause, here's a standard one to consider" or "this clause deviates unfavorably, here's a suggested revision." That reuses your existing extraction pipeline and dataset, adds a genuinely interesting generative component, and stays bounded. This is included as an optional extension in Section 9 if you want it — full contract drafting is not, and I'd recommend keeping it that way for a one-month solo project.

---

## 2. Dataset: CUAD

Use the **Contract Understanding Atticus Dataset (CUAD)** — a real, public, widely-used legal NLP dataset: 510 commercial contracts, manually labeled across **41 clause categories** by legal experts. This is the standard benchmark for this exact task, so your results are comparable to published work, and you won't burn a week hand-labeling data.

- Available via Hugging Face: `datasets.load_dataset("cuad")` (or the original release: `theatticusproject/cuad` on GitHub)
- Originally formatted as extractive QA (question = clause type, context = contract, answer = span). You'll reformat it into an **instruction-following format**: given a contract excerpt, ask the model to identify which clause types are present and extract the relevant span as structured JSON.

---

## 3. Architecture

```
Contract (PDF/text)
      │
      ▼
[Preprocessing] — PDF→text, chunking into clause-sized segments
      │
      ▼
[Baseline model] ──────┐
      │                │
[Fine-tuned LLM        │
 (LoRA/QLoRA)]         │
      │                │
      ▼                │
[Adversarial attack    │
 generator] — paraphrase,│
 synonym-sub, boilerplate│
      │                │
      ▼                │
[Adversarial training  │
 round]                │
      │                │
      ▼                ▼
        [Evaluation harness] — clean + robustness metrics
      │
      ▼
[FastAPI backend] — /analyze endpoint, stores results in Postgres
      │
      ▼
[Minimal frontend] — upload a contract, see clause breakdown
```

## 4. Tech Stack (and why)

| Layer | Choice | Why |
|---|---|---|
| Model | Qwen2.5-3B-Instruct or Llama 3.2 3B-Instruct | Small enough to fine-tune and run inference affordably; strong instruction-following baseline |
| Fine-tuning | Hugging Face `transformers` + `peft` (LoRA/QLoRA) + `bitsandbytes` | Standard, well-documented, industry-normal toolchain |
| Adversarial text generation | `TextAttack` or `nlpaug`, plus LLM-based paraphrasing for meaning-preserving attacks | Standard NLP-robustness tooling; combining library-based perturbation with LLM paraphrasing covers both surface-level and semantic-level attacks |
| Experiment tracking | Weights & Biases (free tier) | Lets you actually compare runs instead of trusting memory |
| Backend | Python, FastAPI | Async-native, auto-generates OpenAPI docs, the modern default for ML-serving APIs |
| Database | PostgreSQL | You already know it; stores analysis history/results |
| PDF parsing | `pdfplumber` or `PyMuPDF` | Extracts text + layout from real-world contract PDFs |
| Containerization | Docker | Reproducible builds, matches how this would actually be deployed |
| Testing | `pytest` | Standard Python testing |
| Deployment (model) | Modal or RunPod Serverless | Pay-per-use GPU inference, no idle server cost |
| Deployment (API) | Render or Fly.io | Free/cheap tier, easy Postgres add-on |

---

## 4.5 Dev Workflow: Local vs. Rented GPU (decided, not Colab)

Deliberately not using Colab notebooks for this project — the goal is the workflow you'd actually use on a team, not the fastest on-ramp.

**Local machine (free) — everything except training:**
- Writing all code, in a real editor, with a real terminal
- Downloading/processing CUAD (no GPU needed — it's ~20MB of text)
- Writing and *verifying* the training script logic (tokenizer loads, LoRA config builds, a fake `max_steps=2` run completes) before ever touching a paid GPU
- Backend development, testing, everything in Weeks 5

**Rented GPU pod (paid, hourly) — training only:**
- SSH access (not a hosted notebook UI) — RunPod/Lambda/Vast.ai all support this
- `git pull` the code you already pushed from your laptop
- Run training inside `tmux`/`nohup` so it survives an SSH disconnect
- Monitor via the W&B dashboard in a browser — don't babysit the SSH session
- Push the checkpoint out (Hugging Face Hub or `scp`), **then immediately terminate the pod**

**The actual cost lever isn't which provider you pick — it's minimizing hours spent with a GPU running.** Debugging, thinking, and writing code should happen off the paid clock.

---

## 5. Repo Structure (good practice from day one)

```
contract-clause-identifier/
├── data/                  # raw + processed data (gitignored except small samples)
├── notebooks/             # exploration ONLY — nothing here is load-bearing
├── src/
│   ├── data/               # dataset loading, cleaning, formatting
│   ├── training/            # LoRA fine-tuning scripts
│   ├── evaluation/          # metrics, eval harness
│   ├── inference/           # model loading + prediction logic
│   └── api/                 # FastAPI app: routes, schemas, db models
├── tests/                  # pytest — mirrors src/ structure
├── configs/                # YAML/JSON configs for training runs (never hardcode hyperparams)
├── scripts/                # CLI entry points (train.py, evaluate.py, etc.)
├── Dockerfile
├── docker-compose.yml       # API + Postgres for local dev
├── pyproject.toml           # dependencies (use `uv` or `poetry`, not bare pip)
├── .env.example
└── README.md
```

**Practices to hold yourself to throughout:**
- Commit daily, even small progress — meaningful messages, not "wip" (this also keeps your GitHub contribution graph honest, which matters for your job search)
- Type hints on every function signature
- Docstrings explaining *why*, not just what
- No secrets in code — `.env` + `.env.example`, `.gitignore` from day one
- Config-driven, not hardcoded (learning rate, model name, batch size all live in a config file)
- `black`/`ruff` for formatting + linting, run before every commit
- Write the test *while* you write the function, not after

---

## 6. Day-by-Day Plan

Each day lists: what to build, what to review/learn first, target commits for the day, and what "done" looks like. I've kept this at roughly a month — fine-tuning projects reliably eat more time than expected in the training/eval stretch (Days 9–19), and that bottleneck is GPU runs and debugging, not typing speed, so more commits/day doesn't really compress it. What I *have* done: spread rest days throughout instead of clustering them at week-ends, and given each day 2-3 concrete commit checkpoints so "meaningful commits" has actual shape.

Review items are a 15–30 minute refresher, not a deep dive — you solidify the concept by using it right after.

### Week 1 — Data foundation

**Day 1 — Environment + repo setup**
- Review: nothing yet — just get organized
- Do: set up the repo structure, Python environment, `.gitignore`
- Commits: (1) initial repo scaffold + `pyproject.toml` (2) `.gitignore` + `.env.example` (3) skeleton README with project goal
- Done when: environment activates cleanly, 3 commits in

**Day 2 — Explore CUAD**
- Review: what extractive QA datasets look like (context/question/answer triples); skim 2–3 example contracts manually
- Do: load CUAD, explore structure in a notebook
- Commits: (1) data-loading notebook (2) dataset stats + label distribution write-up (3) notes on 2-3 example contracts you read manually
- Done when: you understand what a raw CUAD example looks like well enough to explain it out loud

**Day 3 — Design the instruction format**
- Review: instruction-tuning dataset formats (Alpaca, ShareGPT) to see input/output structuring conventions
- Do: design your target format for this project
- Commits: (1) format design doc in README (2) 2–3 hand-written example pairs (3) a small JSON schema for the expected output
- Done when: format is documented with examples

**Day 4 — Build the data conversion pipeline**
- Review: nothing new — apply Day 3's design
- Do: write `src/data/prepare_dataset.py`, converting CUAD into your format
- Commits: (1) core conversion function + test (2) contract chunking logic (context-length aware) (3) CLI entry point to run the full conversion
- Done when: script runs end-to-end, outputs a JSONL file

**Day 5 — Train/val/test split + data quality pass**
- Review: why splitting by *contract* (not by excerpt) matters to avoid leakage
- Do: split the data, validate label distribution, basic sanity checks
- Commits: (1) split-by-contract logic + test (2) data validation checks (3) logged split statistics
- Done when: three clean JSONL files exist, with no contract's clauses split across sets

**Day 6 — Baseline model**
- Review: simple non-LLM baselines for text classification (TF-IDF + logistic regression, keyword matching)
- Do: implement a baseline classifier
- Commits: (1) feature extraction (2) train + save baseline model (3) baseline predictions saved on test set
- Done when: baseline predictions exist for later comparison

**Day 7 — Rest day**
- No coding. Skim your week's commits if you feel like it, otherwise fully off.

### Week 2 — Fine-tuning

**Day 8 — Fine-tuning environment**
- Review: what LoRA does (freezes base weights, injects small trainable low-rank matrices) and what QLoRA adds (4-bit quantization of the frozen base to cut memory)
- Do: set up your GPU environment, confirm base model loads
- Commits: (1) environment/requirements for training (2) config loader for training runs (3) smoke-test script confirming the base model generates text
- Done when: base model runs successfully in your rented environment

**Day 9 — Baseline (zero-shot) LLM performance**
- Review: zero-shot vs few-shot prompting, why explicit output-format instructions matter for structured extraction
- Do: run the unmodified base model on your test set with a well-designed prompt
- Commits: (1) prompt template (2) zero-shot inference script (3) saved zero-shot predictions
- Done when: you have a second baseline (on top of Day 6's) to compare against

**Day 10 — First fine-tuning run**
- Review: key LoRA hyperparameters — rank, alpha, target modules, learning rate — at a conceptual level
- Do: write the training script, run a small smoke-test fine-tune
- Commits: (1) `src/training/train.py` core loop (2) LoRA config wiring (3) a completed smoke-test run with decreasing loss
- Done when: training loop works end-to-end on a small subset

**Day 11 — Full training run + tracking**
- Review: what a healthy vs. unhealthy loss curve looks like
- Do: set up W&B, run a full training pass
- Commits: (1) W&B integration (2) full training run launched (3) saved LoRA checkpoint + run notes
- Done when: a full run completes and is logged

**Day 12 — Rest day**
- Let the previous night's/day's training runs breathe. Off.

**Day 13 — Hyperparameter iteration**
- Review: nothing new — apply Day 10's concepts practically
- Do: run 2–3 variations, compare
- Commits: (1) run variant A (2) run variant B (3) comparison write-up picking a "best so far" checkpoint
- Done when: you have a documented reason for your current best checkpoint

**Day 14 — Structured output reliability**
- Review: techniques for reliable JSON from LLMs (constrained decoding, parsing with retries, few-shot examples in-prompt)
- Do: harden inference so malformed outputs are caught, not silently broken
- Commits: (1) JSON parsing + validation wrapper (2) retry/fallback logic (3) tests covering malformed-output cases
- Done when: inference never crashes on a bad model output

### Week 3 — Evaluation & optimization

**Day 15 — Define your metrics**
- Review: precision/recall/F1 for multi-label classification and for span extraction (exact match vs. overlap)
- Do: implement metric functions
- Commits: (1) metric functions (2) unit tests against a hand-checked example (3) small CLI to run metrics on a predictions file
- Done when: metrics are verified correct on an example where you know the right answer

**Day 16 — Full evaluation run**
- Review: nothing new — apply Day 15
- Do: run baseline, zero-shot LLM, and fine-tuned LLM through the same harness
- Commits: (1) evaluation runner script (2) results for all three approaches (3) a results table in the README
- Done when: you have one table comparing all three — this is your core result

**Day 17 — Error analysis**
- Review: what real error analysis means — specific wrong predictions, not just aggregate numbers
- Do: manually review 15–20 mistakes, categorize them
- Commits: (1) error-review notebook (2) categorized failure modes (3) written summary of findings
- Done when: a short write-up of failure patterns exists — genuinely good interview material

**Day 18 — Rest day**
- Off. Error analysis is mentally tiring; don't chain it into more work.

**Day 19 — Quantization**
- Review: post-training quantization (GGUF, AWQ) and what precision reduction trades off
- Do: quantize the fine-tuned model, re-check quality on a subset
- Commits: (1) quantization script (2) quantized model artifact + size comparison (3) quality re-check results
- Done when: quantized model holds up on a spot-check

### Week 4 — Adversarial robustness (the differentiator)

**Day 20 — Build the attack generator**
- Review: common NLP adversarial attack types — synonym substitution, paraphrasing that preserves meaning, boilerplate injection/distraction text — and why text attacks differ from image attacks (discrete tokens vs. continuous pixels, so you can't just nudge gradients the way you did with YOLOv8)
- Do: build a pipeline generating attacked versions of test-set clauses using `TextAttack`/`nlpaug` for surface-level perturbation plus LLM-based paraphrasing for meaning-preserving rewrites
- Commits: (1) synonym-substitution attack function (2) LLM-paraphrase attack function (3) sample attacked examples with manual spot-check that legal meaning is preserved
- Done when: you have a set of attacked versions of your test clauses, and you've manually confirmed a handful still mean the same thing legally

**Day 21 — Measure baseline robustness**
- Review: what a robustness evaluation actually reports — clean accuracy vs. accuracy-under-attack, broken down per attack type, not just one aggregate number
- Do: run both the baseline and your (pre-adversarial) fine-tuned model on the attacked test set
- Commits: (1) adversarial eval runner (2) results table: clean vs. per-attack-type accuracy (3) short notes on which attack type hurts most
- Done when: you have a real, possibly uncomfortable number showing how much accuracy drops under attack — this is the finding that makes the project interesting, don't be discouraged if it's a big drop

**Day 22 — Adversarial training round**
- Review: adversarial training as a defense — mixing attacked examples into the fine-tuning data so the model sees them during training, not just at test time
- Do: build an augmented training set (original + attacked examples), run a new LoRA fine-tuning pass on it
- Commits: (1) augmented dataset construction (2) adversarial-training config (3) new checkpoint from the augmented run
- Done when: a second fine-tuned checkpoint exists, trained partly on adversarial examples

**Day 23 — Re-evaluate + write findings**
- Review: nothing new — apply Day 21's harness to the new checkpoint
- Do: re-run the robustness evaluation on the adversarially-trained model, compare before/after
- Commits: (1) re-evaluation results (2) before/after comparison table (3) written summary — did robustness improve, by how much, and which attack types are still hard
- Done when: you have a genuine before/after robustness comparison, written up honestly whether it improved a lot, a little, or not much

**Day 24 — Rest day**
- Off. This week was mentally dense — data augmentation, a second training run, and honest results.

### Week 5 — Backend, deployment, write-up

**Day 25 — FastAPI fundamentals** *(Python-backend learning day)*
- Review: path/query params, request bodies, Pydantic models, auto OpenAPI docs, sync vs. async handlers
- Do: scaffold the app
- Commits: (1) FastAPI app skeleton (2) `/health` endpoint (3) `/analyze` stub endpoint returning dummy data
- Done when: `uvicorn` runs locally, `/docs` renders

**Day 26 — Wire the model into the API**
- Review: loading a model once at startup (lifespan events/dependency injection), not per-request
- Do: connect the quantized, adversarially-trained model to `/analyze`
- Commits: (1) model-loading lifespan hook (2) real inference wired into `/analyze` (3) request/response Pydantic schemas
- Done when: a real contract excerpt returns real predictions

**Day 27 — PDF upload + database**
- Review: `UploadFile` in FastAPI, basic SQLAlchemy models, Postgres connection setup
- Do: add PDF upload + persistence
- Commits: (1) PDF text extraction (2) SQLAlchemy models + migration (3) persistence wired into `/analyze`
- Done when: uploading a PDF results in a saved DB row with results

**Day 28 — Rest day**
- Off.

**Day 29 — Testing + error handling**
- Review: `pytest` fixtures, mocking (so tests don't need a live GPU), FastAPI's `TestClient`
- Do: test the endpoints, add real error handling
- Commits: (1) happy-path endpoint tests (2) bad-input tests + proper 400 responses (3) mocked-model fixture for fast tests
- Done when: `pytest` passes and covers your core endpoints

**Day 30 — Dockerize**
- Review: Dockerfile basics, multi-stage builds
- Do: containerize the API + local Postgres
- Commits: (1) Dockerfile (2) docker-compose.yml (3) verified `docker-compose up` works end-to-end
- Done when: the full stack runs from a clean `docker-compose up`

**Day 31 — Deploy**
- Review: env var management in production, basics of your chosen hosts (Render/Fly.io, Modal/RunPod)
- Do: deploy model inference + API
- Commits: (1) model deployed + endpoint confirmed (2) API deployed with real env vars (3) end-to-end live test from your own machine
- Done when: you can hit the live API and get a real response

**Day 32 — Minimal frontend**
- Review: nothing new — your existing React skills
- Do: a single upload form + results table
- Commits: (1) upload form (2) results display (3) wired to the live API
- Done when: you can upload a contract in-browser and see results

**Day 33 — Write-up**
- Review: nothing new — you've done this once already for YOLOv8, and this project's robustness section is a natural extension of that same write-up style
- Do: write the real README — problem, approach, dataset, architecture, clean results table, **robustness results table (before/after adversarial training)**, limitations
- Commits: (1) README draft (2) results tables + charts if useful (3) final polish pass
- Done when: it's something you'd send a recruiter cold

**Day 34 — Polish + resume integration**
- Do: linter pass, dead-code cleanup, pin dependencies, write resume bullets, add to portfolio site
- Commits: (1) lint/cleanup pass (2) pinned dependencies + final test run (3) resume bullets + portfolio update
- Done when: repo is something you're proud to link

**Honest note on timeline:** this is now ~34 days (~5 weeks), not a clean 30. Adding real adversarial-robustness work — a second attack-generation pipeline, a second training run, a second evaluation pass — is genuinely more work, not just relabeling. I'd rather tell you that upfront than pretend it still fits in exactly a month. If you want to hold the line at ~30 days, the cleanest cut is dropping Day 22–23 (the adversarial *training* round) and keeping only Days 20–21 (generate attacks, measure robustness) — you'd still have a real, measured robustness finding, just without the "and here's how we improved it" half.


---

## 7. Draft Resume Bullets (write these properly once real numbers exist)

- Fine-tuned a [Qwen2.5-3B/Llama 3.2-3B] model using QLoRA on the CUAD legal dataset (510 contracts, 41 clause types), improving [metric] by [X]% over zero-shot baseline.
- Built an adversarial evaluation harness measuring clause-classification robustness under paraphrase and synonym-substitution attacks; adversarial training improved robust accuracy from [X]% to [Y]%, extending prior adversarial-robustness research from computer vision (YOLOv8/traffic signs) into NLP.
- Built and deployed a FastAPI backend serving the fine-tuned model, with PDF ingestion, PostgreSQL-backed analysis history, and Docker-based deployment.
- Designed an evaluation harness comparing baseline, zero-shot, and fine-tuned model performance across [N] held-out contracts, with detailed error analysis informing [specific improvement].

*(Fill in real numbers once you have them — don't estimate in advance.)*

---

## 8. Contingency Notes

- **GPU cost creeping up:** cap your fine-tuning experiments — if you're past ~$50 in rental costs without a working checkpoint, stop and debug on a smaller data subset before spending more.
- **CUAD too messy/large to finish Week 1 on time:** it's fine to subsample to a smaller number of clause categories (e.g. the 10–15 most common) rather than all 41 — note this as a scoping decision in your README, not a failure.
- **Fine-tuning not clearly beating baseline:** that's a legitimate, honest result — document it as such in your error analysis. A well-reasoned negative result is still worth more in an interview than a suspiciously perfect one.
- **Adversarial training doesn't clearly improve robustness:** same as above — document it honestly. "We found adversarial training gave only marginal improvement, likely because X" is a genuinely interesting finding, not a failure of the project.

---

## 9. Optional Extensions (only if you finish the core path early)

These are explicitly *not* part of the core month — don't start them until Day 34 is actually done.

**Playbook deviation detection** (~3-4 days): compare extracted clause language against a small set of reference "standard" clauses via embedding similarity (cosine similarity between sentence embeddings), flagging how much and in which direction a clause deviates from the norm. Adds real judgment on top of extraction, closer to what makes legal AI tools valuable in practice.

**Clause-level generation** (~2-3 days, requires playbook deviation first): when a clause is missing or flagged as an unfavorable deviation, generate a suggested standard clause or revision. This is a small, bounded taste of generation — reusing your existing pipeline and dataset — without the scope of full contract drafting (see Section 1.7 for why full drafting is intentionally out of scope).
