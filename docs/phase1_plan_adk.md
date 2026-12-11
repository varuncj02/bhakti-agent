# Bhakti profile embeddings: Phase 1 plan (Google ADK 2.0)

*Dec 10, 2026 · @Varun · Adapted for Google ADK 2.0 + Gemini*

## Goal

Phase 1 turns about 7,500 verses from four Hanuman texts into searchable verse profiles. Each verse gets about 50 plain questions answered by Gemini, with no human labels. Search then matches a user's question against those answers, next to keyword search, inside a **Google ADK 2.0** multi-step workflow.

### The task this serves

- Answer questions about Hanuman from scripture, with exact verse citations.
- Keep readings from different traditions (*sampradāyas*) apart instead of blending them.
- Refuse when scripture doesn't support a claim, for example popular stories that aren't in these texts.

### What a verse profile is

- A fixed list of questions, answered for every verse. Examples: *"Who is speaking?"*, *"Does the verse show Hanuman's humility?"*, *"What benefit does it promise?"*
- Each answer is stored as a probability for every option, not a single yes/no. A verse can be `0.9` *"Hanuman is speaking"* and `0.1` *"narrator"*.
- Every non-default answer points at the part of the verse that supports it.

### Why this beats a normal embedding for this task

- The corpus is small and closed, so labeling every verse is affordable.
- Generic embedding models handle Sanskrit and Awadhi poorly.
- Users ask about roles, teachings, qualities, and practices. A normal embedding mostly measures topic, which blurs these.
- The answers are readable, so every search result can say why it matched.
- The answers don't depend on language. An Awadhi *Cālīsā* line and a Sanskrit *Sundara Kāṇḍa* verse about the same event share the same labels.

### How it works without labels, in two lines

- **Reliability:** several different "annotators" (different Gemini tiers, different wordings, different inputs) answer the same questions. A standard statistical model (Dawid–Skene) estimates each annotator's error rate from how they disagree, with no answer key.
- **Task signal:** a stronger Gemini model writes realistic questions from verses, so every question has a known source verse. Those questions train and test the search.

```mermaid
flowchart LR
    C["Corpus (~7,500 verses)"] --> L["Multi-view Gemini labeling (Batch API)"]
    L --> CAL["Calibration & 6 checks (Dawid-Skene)"]
    CAL -- "Fail" --> REP["ADK Repair Workflow (max 2 loops)"]
    REP --> L
    CAL -- "Pass" --> POST["Calibrated verse posteriors"]
    POST --> IDX["Qdrant sparse index (profile + BM25)"]
    C --> SYN["Synthetic questions (Gemini 3.1 Pro)"]
    SYN --> EVAL["Pooled judging + weight learning"]
    IDX --> EVAL
    EVAL -- "Search mistakes" --> BOOST["Question boosting (Phase 1b)"]
    BOOST --> L
    IDX --> ADK["Google ADK 2.0 Query Workflow"]
```

Labels reach the corpus only after the calibration checks pass. Failed questions are repaired, and search mistakes on synthetic queries become new questions.

### What stays from the original plan

- BM25 keyword search, which catches exact Sanskrit terms.
- Postgres as the verse store and the source of verbatim text.
- Google ADK as the agent runtime—now upgraded to **ADK 2.0 graph-based `Workflow`** (resolving all ADK 1.x workarounds listed in *"Google ADK 2.0 architecture and changes"*).

### What changes

- `custom_llm_embedder.py` becomes `ProfileEmbedder`. For verses it serves the stored answer probabilities. For queries it runs parallel single-turn ADK `Agent` nodes (with Pydantic `output_schema`) to predict what a matching verse would look like.
- Offline high-volume labeling uses the **Google GenAI SDK (`google-genai`) Batch API** (50% off) with Gemini context caching; interactive queries, repair loops, boosting orchestration, and golden-set evaluation run on **Google ADK 2.0 (`google-adk`)**.
- A dense embedding model (e.g., `gemini-embedding-001` / `gemini-embedding-2`) becomes an optional third search channel, not the main one.

---

## Phases

| Phase | Scope | Verses |
|---|---|---|
| **1a** | Sundara Kāṇḍa, Adhyātma Rāmāyaṇa, Hanumān Cālīsā, Vāyu Stuti | about 7,470 (estimate; the parser reports exact counts) |
| **1b** | Grow the question bank from search mistakes (question boosting) | same verses |
| **1c** | Parāśara Saṃhitā from OCR scans, only after the text is verified | about 5,500 more (estimate) |

---

## Where things stand

| Item | Status |
|---|---|
| `bhakti-agent` repository | Empty (`main` has no commits yet); ready to scaffold `profile_embed` (Gemini Batch + calibration + Qdrant) and `bhakti_agent` (ADK 2.0 `Workflow`) |
| Seed question bank | 47 questions, 201 answer options (see *"Question bank v0"*) |
| Corpus download | Ready to run once outbound access to the 4 scripture domains is confirmed in your execution environment |
| LLM labeling & ADK runtime | Needs `GOOGLE_API_KEY` (Google AI Studio) or Google Cloud Agent Platform / Vertex AI credentials |
| Episode titles | Not started. Needs your approval (~140 titles) |

### What you need to do to unblock it

1. **Provide Gemini credentials**: create a `GOOGLE_API_KEY` in Google AI Studio (or enable the Gemini / Agent Platform API on a Google Cloud project with `GOOGLE_GENAI_USE_ENTERPRISE=TRUE`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`) with a billing alert / spend cap of **\$150–\$200** (Phase 1a + 1b is estimated at **\$85–\$145** on Gemini Batch pricing). Store it in `.env` or an environment secret—never commit it to git or paste it into a doc.
2. **Confirm outbound access** (if running in a restricted sandbox) to: `gretil.sub.uni-goettingen.de`, `sanskritdocuments.org`, `www.valmikiramayan.net`, `archive.org` (Phase 1c only), and `heritage.iitk.ac.in` (optional cross-check).
3. **Approve about 140 episode titles** in one sheet (~30 minutes).
4. **Pick who writes and checks 50 real questions** at the end (~1 hour, stored in `evals/hanuman_golden.evalset.json` for `adk eval`).

### What can run before the API key arrives

- Scaffold `profile_embed` and the ADK 2.0 `bhakti_agent` workflow package with unit tests and mocked Gemini responses.
- Download, parse, align, validate, and load all four Phase 1a texts into `data/01_raw/` and `data/03_enriched_jsonl/`.
- Dry-run the seed question bank on a small pilot (Hanumān Cālīsā and Vāyu Stuti, 84 units) to tighten definitions before spending batch credits.

---

## Data acquisition

All four Phase 1a texts already exist as clean digital text, so Phase 1a needs downloads and parsers, not OCR. Every raw file is saved untouched in `data/01_raw/` with its URL, fetch time, size, and SHA-256 hash in `manifest.json`.

| Text | Expected units | Source | Format | How it is parsed | Checks that must pass |
|---|---|---|---|---|---|
| Sundara Kāṇḍa, critical edition (BORI) | 68 sargas, ~2,885 ślokas | [GRETIL plain text](https://gretil.sub.uni-goettingen.de/gretil/corpustei/transformations/plaintext/sa_rAmAyaNa.txt), lines starting `R_5,` | One half-verse per line: `R_5,001.001a`, `R_5,001.001c` | Group lines by `(kāṇḍa, sarga, śloka)`; join the halves | 68 sargas; every śloka has both halves; no gaps in numbering |
| Sundara Kāṇḍa, Southern recension | 68 sargas | [valmikiramayan.net](https://www.valmikiramayan.net/) pages `sundara_{1..68}_frame.htm` | HTML with verse, word-by-word gloss, and English | One page per sarga; split into verse blocks | Every page parses; verse count per sarga logged |
| Adhyātma Rāmāyaṇa | 7 kāṇḍas, ~4,500 ślokas | [sanskritdocuments.org](https://sanskritdocuments.org/doc_raama/) ITX files | ITRANS | `indic-transliteration` to Devanagari, IAST, and SLP1 | Verse numbers continuous within each sarga; header fields parsed |
| Adhyātma Rāmāyaṇa, English | Same | Lala Baij Nath translation (1913), Internet Archive | Scanned book text | Split by sarga and verse number | Translation found for at least 95% of verses |
| Hanumān Cālīsā | 43 units: 2 opening dohās, 40 caupāīs, 1 closing dohā | [sanskritdocuments.org](https://sanskritdocuments.org/doc_z_otherlang_hindi/hanumanchalisa.itx) | ITRANS (Awadhi) | Same transliteration; language tag `awa` | Exactly 43 units |
| Vāyu Stuti | 41 ślokas plus Nakha Stuti framing verses | [sanskritdocuments.org](https://sanskritdocuments.org/doc_vishhnu/vAyu_stuti.html) | ITRANS | Same; framing verses become their own tagged units | 41 main ślokas found; framing verses tagged |
| Parāśara Saṃhitā (Phase 1c) | Two volumes, ~5,500 ślokas | Digital Library of India scans on `archive.org` | PDF scans | 300 DPI pages, two OCR engines, line-by-line diff | Lines the two engines disagree on are marked; no verse is labeled until verified |

The unit counts above come from the original plan. The parsers report the real counts, and any mismatch over 1% stops the run.

### Aligning the two Sundara Kāṇḍa editions

The critical edition leaves out many verses that the Southern edition has, so verse numbers don't line up one-to-one.

1. Convert both editions to SLP1 and strip punctuation and numbers.
2. Within each sarga, align verses in order using similarity of character 4-grams (dynamic programming, no reordering).
3. Accept a pair when similarity is at least `0.6`. Otherwise mark the verse as Southern-only or critical-only.
4. Store the critical-edition UID as the main ID and the Southern UID in `alt_uids`. Southern-only verses get their own UID in the Southern namespace and are still labeled.
5. Report the alignment rate per sarga. Any sarga under 80% aligned gets a manual look.

### Language handling

- **Sanskrit texts:** sandhi splitting and lemmas with ByT5-Sanskrit.
- **Hanumān Cālīsā:** no sandhi splitter. Tokens come straight from the transliteration.

### Rights

- Check each site's reuse terms before anything is shared publicly, especially the `valmikiramayan.net` translations.
- The Baij Nath translation (1913) is public domain by age.

---

## Canonical verse record

Every verse becomes one JSON line in `data/03_enriched_jsonl/`, in the format from the original plan, plus three fields the labeling needs: `episode_id`, `episode_title`, and `language`.

| Field | Example | Made by | Shown to the labeling model? |
|---|---|---|---|
| `uid` | `iti:valmiki_ramayana:bori:05:001:001` | Parser | No (used only as a key) |
| `alt_uids` | Southern UID | Aligner | No |
| `scripture`, `kanda`, `sarga`, `verse_num` | Valmiki Ramayana, Sundara Kanda, 1, 1 | Parser | Yes |
| `language` | `sa` or `awa` | Parser | Yes |
| `raw_devanagari`, `raw_iast`, `raw_slp1` | the verse | Parser + transliteration | IAST, split into numbered segments |
| `lemmas` | `tatas rāvaṇa nīta …` | ByT5-Sanskrit | Yes (Sanskrit only) |
| `translations[0].text` | English | Source site | Yes |
| `episode_id`, `episode_title` | `sundara-01`, `"Leap over the ocean"` | Drafted by Gemini, approved by you | Yes, after approval |
| `canon_layer`, `sampradaya` | Text-level tags | You | **Never** |
| Themes, entities, any other LLM-made field | — | — | **Never** |

### Why some fields are hidden from the labeler

- A tag like *"Sampradāya: Dvaita"* or *"Themes: Prāṇa-tattva"* would push the model's answers toward the tag instead of the verse. The original plan's contextual header did this.
- *Sampradāya* stays a text-level fact for filtering and for keeping readings apart in answers. It is never guessed per verse.

### Segments

- The source text is split on daṇḍas (`|`, `||`, `।`, `॥`). Verse numbers are dropped.
- Segments are numbered from `0`. For a śloka this usually gives two half-verses. Evidence pointers refer to these numbers.

### Episodes

- One episode per sarga for the Rāmāyaṇas. The Cālīsā and Vāyu Stuti get a few episodes each (opening, praise, phalaśruti, closing).
- An ADK drafting node (`gemini-3-flash-preview`) drafts titles from each sarga's verses and exports a single review sheet (or pauses via ADK 2.0's `RequestInput`). Until approved, labelers don't see titles.
- Episodes also decide the train/dev/test split, so verses next to each other never land in different splits.

### Validation before anything is labeled

- UIDs are unique, text is Unicode NFC-normalized, and every verse has at least one segment.
- Translation coverage is reported per text.
- Counts per text are compared against the table in *"Data acquisition"*.

---

## Question bank v0

The seed bank has **47 questions in 9 groups**, with **201 answer options**. They are built from categories the tradition already uses: the Rāmāyaṇa's cast and places, the nine forms of bhakti (*navadhā bhakti*), the nine rasas, and the identity claims that separate the schools these texts are read in. Question boosting adds task-specific questions on top.

### Rules every question follows

1. It can be answered from one verse. `"context"` questions may also use the 2 verses before and after.
2. It asks what the text says, never how a school interprets it.
3. It has a default option meaning *"nothing here"* (`no`, `none`, `absent`, `no_claim`).
4. `unclear` is always allowed and counts as no answer, not as a wrong one.
5. Any answer other than the default must point to the segments that support it.
6. Doctrine questions are strict: they need an explicit statement in the verse. Epithets used as names (*"son of the Wind"*) don't count.

| Group | Question ID | Asks | Answer options | Scope | Asked only when |
|---|---|---|---|---|---|
| Who | `speaker` | Who is speaking the verse? | `narrator`, `poet_devotee`, `hanuman`, `rama`, `sita`, `lakshmana`, `ravana`, `sugriva`, `jambavan`, `angada`, `vibhishana`, `shiva`, `parvati`, `other_deity`, `other_character` | context | always |
| Who | `addressee` | Who is it spoken to? | `none`, `listeners_or_reader`, `hanuman`, `rama`, `sita`, `lakshmana`, `ravana`, `sugriva`, `vanara_group`, `rakshasa_group`, `shiva`, `parvati`, `other_deity`, `other_character` | context | always |
| Who | `hanuman_role`, `rama_role`, `sita_role` | That figure's main role in the verse | `absent`, `mentioned`, `acting`, `speaking`, `addressed`, `praised_or_described` | verse | always |
| Who | `vayu_form` | Which form of Vāyu the verse is about | `not_applicable`, `hanuman`, `bhima`, `madhva`, `vayu_general` | verse | Vāyu Stuti only |
| Form | `verse_function` | Main function of the verse | `narrative_action`, `dialogue`, `description`, `praise_stuti`, `doctrinal_teaching`, `phalashruti`, `prayer_petition`, `invocation_mangala`, `colophon_meta`, `other` | verse | always |
| Form | `epithet_dense` | Is it mostly names or epithets? | `yes`, `no` | verse | always |
| Story | `event` | Which Hanuman-related event | `none`, `hanuman_birth_childhood`, `first_meeting_rama`, `search_party_setout`, `jambavan_reminds_power`, `leap_departure`, `ocean_obstacles`, `entering_lanka`, `searching_lanka`, `finding_sita`, `conversation_with_sita`, `giving_ring_or_token`, `destroying_grove`, `combat_in_lanka`, `captured_bound`, `ravana_court`, `burning_lanka`, `return_and_report`, `bridge_or_war`, `herb_mountain`, `after_war_coronation`, `other_episode` | context | verse is narrative, dialogue, or description |
| Story | `location` | Where the scene is | `no_scene`, `kishkindha`, `mahendra_mountain`, `ocean_or_sky`, `lanka_city`, `ashoka_grove`, `ravana_palace_or_court`, `battlefield`, `ayodhya`, `forest_other`, `heavenly_or_cosmic`, `other` | context | always |
| Qualities | `q_strength`, `q_speed_leap`, `q_service`, `q_wisdom_speech`, `q_self_control`, `q_humility`, `q_strategy`, `q_siddhi`, `q_fearless`, `q_protector`, `q_grief_doubt` | Does the verse show this quality of Hanuman? | `yes`, `no` (11 questions) | verse | Hanuman is present |
| Devotion | `b_shravana`, `b_kirtana`, `b_smarana`, `b_padasevana`, `b_archana`, `b_vandana`, `b_dasya`, `b_sakhya`, `b_atmanivedana` | Does it depict or recommend this form of bhakti? | `yes`, `no` (9 questions) | verse | always |
| Devotion | `b_name_power`, `b_grace` | Power of God's name; divine grace to a devotee | `yes`, `no` | verse | always |
| Doctrine | `d_hanuman_nature` | Explicit claim about what Hanuman is | `no_claim`, `servant_distinct_from_god`, `one_with_rama_or_brahman`, `form_of_shiva_rudra`, `form_of_vayu_mukhyaprana`, `several_claims` | verse, strict | always |
| Doctrine | `d_rama_nature` | Explicit claim about Rāma's divine nature | `no_claim`, `supreme_brahman`, `vishnu_or_avatara`, `both` | verse, strict | always |
| Doctrine | `d_self_god_relation` | How the self relates to God | `no_claim`, `distinct`, `identical`, `part_whole`, `graded_by_viewpoint` | verse, strict | always |
| Doctrine | `d_liberation_means` | Named means to liberation | `no_claim`, `devotion`, `knowledge`, `grace`, `name_recitation`, `action_duty`, `several` | verse, strict | always |
| Doctrine | `d_maya` | World described as māyā | `yes`, `no` | verse, strict | always |
| Mood | `rasa` | Dominant mood | `none_clear`, `vira`, `adbhuta`, `karuna`, `raudra`, `bhayanaka`, `shanta`, `shringara`, `hasya`, `bibhatsa`, `bhakti` | verse | always |
| Practice | `p_recitation`, `p_ritual`, `p_mantra` | Recitation, ritual steps, a named mantra | `yes`, `no` | verse | always |
| Practice | `p_benefit` | Benefit promised | `none`, `protection_fearlessness`, `health`, `obstacle_removal`, `success_victory`, `wisdom_strength`, `liberation`, `several` | verse | always |
| Content | `c_battle`, `c_nature`, `c_ethics`, `c_boon_curse`, `c_cosmology` | Fighting, nature description, a dharma rule, a boon or curse, cosmic realms | `yes`, `no` | verse | always |

Each question carries a written definition with what counts and what doesn't. The definitions live in `profile_embed/seed.py` and are sent to the model word for word.

Answer IDs never change. Every `"question = option"` pair gets a permanent integer ID for the search index. Adding questions later never renumbers old ones, so verses already indexed stay valid.

---

## Labeling protocol (Gemini + Google ADK)

A unit of work is one verse, answered by one "view", in about 3 API calls (questions are packed up to 20 per call). A view is a fixed combination of model, question wording, and input. Each view acts as one annotator.

### Views

| View | Model (`google-genai` / ADK model ID) | Question wording | Input | Role |
|---|---|---|---|---|
| `flash_p0_full` | Gemini 3 Flash (`gemini-3-flash-preview`) | Original | Full | **Votes.** Default production view for the whole corpus |
| `flash_p1_full` | Gemini 3 Flash (`gemini-3-flash-preview`) | Paraphrase 1 | Full | **Votes.** Tests whether wording changes the answer |
| `pro_p0_full` | Gemini 3.1 Pro (`gemini-3.1-pro-preview`) | Original | Full | **Votes.** Strongest reader |
| `lite_p0_full` | Gemini 3.1 Flash-Lite (`gemini-3.1-flash-lite`) | Original | Full | **Votes.** Cheap production candidate if it passes calibration |
| `flash_p0_sa` | Gemini 3 Flash (`gemini-3-flash-preview`) | Original | Sanskrit only | **Probe:** is Sanskrit alone enough? |
| `flash_p0_tr` | Gemini 3 Flash (`gemini-3-flash-preview`) | Original | Translation only | **Probe:** does the translation add meaning the Sanskrit lacks? |
| `flash_p0_ablated` | Gemini 3 Flash (`gemini-3-flash-preview`) | Original | Verse hidden, context kept | **Probe:** is the answer coming from the verse or from guessing? Never votes |

All seven views run on the 600-verse calibration sample. Only the production view runs on the rest of the corpus.

> [!TIP]
> **Optional cross-family guard via ADK:** Because Google ADK supports third-party models through its model registry (`LiteLlm`, Claude, OpenAI, or self-hosted Gemma/Ollama), you can optionally add one non-Gemini voting view on the 600-verse calibration sample only to test whether all Gemini tiers share a family-wide blind spot.

### Inputs

- **Full:** deterministic metadata, 2 verses before and after (IAST + English), the target verse as numbered segments, its lemmas, and its translation.
- **Sanskrit only:** the same with every translation removed.
- **Translation only:** the translation split into numbered sentences, with context translations only.
- **Verse hidden:** metadata and context only. The model is told to give its best guess for the hidden verse.

### Rules sent to the model (word for word in `system_instruction` / `static_instruction`)

1. Answer each listed question for the target verse only.
2. "Verse" questions must be decided from the target verse. "Context" questions may use nearby verses to settle who speaks, who is addressed, which event, and where.
3. Record what the text says. Don't import later commentaries. Epithets used as names are not doctrinal claims.
4. Answer `"unclear"` only when the text really doesn't let you decide.
5. For any answer other than the default, list the segment numbers that support it. Give an empty list for the default or `"unclear"`.
6. Strict questions need an explicit statement. When in doubt, choose the default.

### Output format (Pydantic structured outputs)

- Each question group compiles to a flat Pydantic `BaseModel` schema where every question returns `{answer: Literal[...options, "unclear"], evidence: list[int]}`—all fields required, no `anyOf` unions, keeping schemas well inside Gemini's structured-output complexity limits.
- **Offline Batch API (`google-genai`):** pass `response_mime_type="application/json"` and `response_schema=GroupSchema`.
- **Interactive / agentic ADK nodes (`google-adk`):** pass `output_schema=GroupSchema` directly on `Agent`.
- Answers are normalized case-insensitively on ingest as defensive parsing.
- **Thinking budget:** set `thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)` on Gemini 3 / 3.1 labeling and query-profile calls. Extra reasoning adds latency and cost without improving structured classification accuracy.

### Cost controls (Batch API, Context Caching, and ADK Deferred Scheduling)

- **Gemini Batch API for offline labeling:** bulk corpus passes (calibration, full corpus, synthetic generation, pooled judging) run through `client.batches.create(...)` in `google-genai` at **50% off** standard input/output prices. Job manifests and JSONL shards are persisted on disk so crashes or partial batches never lose paid work, and reruns skip completed rows.
- **Context caching:** the system instruction (rules + question definitions) is identical for every verse in a group and wording, and volatile verse content stays in the user message.
  - On **Gemini Batch jobs**, use explicit cached content (1-hour TTL) or implicit prefix caching (automatic on Gemini 3/3.1 models, up to 90% off cached input tokens). Run a 20-verse dry run first to verify cache-hit accounting on your exact model/tier before submitting full batches.
  - Inside **ADK agents** (runtime query profiling, repair loops, pilot runs), set `static_instruction` on each `Agent` and attach `ContextCacheConfig(min_tokens=..., ttl_seconds=1800)` on the ADK `App`.
- **Why Batch API instead of ADK `ServiceTier.DEFERRED` for bulk labeling:** ADK 2.0 offers `RunConfig(service_tier=ServiceTier.DEFERRED)` (off-peak discounted capacity via the Interactions API), which is great for short offline ADK workflow runs, but ADK does not persist in-flight interaction IDs across process restarts. Keeping multi-hour corpus labeling on the resumable **Gemini Batch API** guarantees crash safety while ADK orchestrates the pipeline, repair loop, and live serving.

### Two passes, because some questions depend on others

1. **Pass 1** asks every ungated question.
2. Answers are aggregated via Dawid–Skene.
3. **Pass 2** asks gated questions only where the gate is open: Hanuman's qualities only where Hanuman is present with $p \ge 0.5$; `event` only for narrative, dialogue, or description verses; `vayu_form` only in *Vāyu Stuti*.
4. Where a gate is closed, the answer is set to the default without an API call.

### What gets stored

One row per `verse × question × view` in `annotations.jsonl`, with `answer`, `raw_answer`, `evidence`, `evidence_valid`, and `status` (`ok`, `unclear`, `invalid`, `missing`).

---

## Reliability without labels

Every question must pass six checks on the calibration sample before its answers are used. All six need only the views' answers, no answer key.

### Step 1: estimate each view's error rate (Dawid–Skene)

- Treat the true answer to a question as hidden. Each view is an annotator with its own confusion matrix: how often it says option $l$ when the truth is $k$.
- Expectation-maximization alternates two steps until convergence: estimate each verse's true answer from the votes weighted by view quality, then re-estimate each view's confusion matrix from those posteriors.
- Questions with up to 4 options get a full confusion matrix per view. Questions with more options get one accuracy scalar per view, because 600 verses cannot fill a $15 \times 15$ matrix.

$$P(y_i = k \mid \text{votes}) \propto \pi_k \prod_{j} \theta_j[k, l_{ij}]$$

Here $\pi_k$ is the option prior, $\theta_j$ is view $j$'s confusion matrix, and $l_{ij}$ is view $j$'s answer for verse $i$. Missing answers and `"unclear"` are skipped.

### Step 2: calibrate once, apply everywhere

- The confusion matrices are fit on the 600-verse calibration sample, where all views ran.
- The other ~6,900 verses get only the production view (`flash_p0_full`, or `lite_p0_full` if Flash-Lite passes). Their probabilities come from that view's answer passed through the calibrated matrix—so if Flash over-predicts `"yes"` on a question, a `"yes"` automatically yields a softer probability.

### The six checks

| Check | What it measures | How | Pass mark | If it fails |
|---|---|---|---|---|
| Production accuracy | How often the corpus will get the right answer | Expected accuracy of the production view's label under the fitted model | `0.85`; `0.92` for doctrine | Repair; below `0.70`, drop |
| Agreement | Whether voting views agree beyond chance | Krippendorff's $\alpha$ across the 4 voting views | `0.60` | Repair |
| Wording stability | Whether rewording the question changes answers | Cohen's $\kappa$ between `flash_p0_full` and `flash_p1_full` | `0.60` | Repair |
| Evidence dependence | Whether the answer actually comes from the verse | EDS (see below) | `0.40`, verse-scope questions only | Repair: answered from context or guesswork |
| Pointer validity | Whether non-default answers point at real segments | Share with non-empty, in-range evidence | `0.85` | Repair |
| Support | Whether there's enough signal to judge | At least 5 calibration verses whose answer isn't the majority option | `5` | Hold, then run an enriched sample |

Cross-lingual agreement (`flash_p0_sa` vs `flash_p0_tr`) is reported for every question with no pass mark at first. It shows whether a cheaper Sanskrit-only view is viable later and which questions lean heavily on English translation wording.

### Evidence dependence, the check that catches confident nonsense

The verse-hidden view (`flash_p0_ablated`) sees everything except the verse. If it agrees with consensus as well as normal views do, the models are guessing from context (*"this is Sundara Kāṇḍa, so Hanuman must be serving Rāma"*) rather than reading the verse.

$$\text{EDS} = \operatorname{clip}\!\left(1 - \frac{\kappa(\text{hidden view}, \text{consensus})}{\operatorname{mean}_j\, \kappa(\text{view}_j, \text{consensus without } j)},\ 0,\ 1\right)$$

Kappa prevents rare-class inflation. Context-scope questions (`speaker`, `addressee`, `event`, `location`) are exempt because using context is the point.

### Calibration sample

- 600 verses, stratified by text, with at least 45 from each text (covering every unit of *Hanumān Cālīsā* and *Vāyu Stuti*).
- Rare questions (e.g., `p_mantra`, `d_maya`) that fail the support check get an enriched sample after the production run: 50 verses predicted non-default plus 50 predicted default, labeled by all views and re-checked.

### Repair loop (ADK 2.0 `Workflow` with conditional back-edge)

1. A deterministic `FunctionNode` gathers the failing question, its definition, failed check metrics, and up to 8 disagreement verses.
2. A repair `Agent` (`gemini-3.1-pro-preview`, Pydantic `output_schema`) rewrites the question and definition with explicit include/exclude rules for those borderline cases.
3. Old answers for that question are cleared, new paraphrases are generated, and the calibration sample is relabeled for that question only.
4. A router node checks calibration results and either routes to `"ACCEPT"`, loops back to repair (at most 2 repairs per question), or routes to `"DROP"`.

### Known blind spot

If every Gemini tier makes the same mistake for the same reason, Dawid–Skene cannot see it. Three guards cover this: the evidence-dependence check, the 50-question human check at the end, and (optional) one non-Gemini voting view via ADK's `LiteLlm` / Claude integration during calibration.

---

## Synthetic task and evaluation

With no labeled questions, the retrieval task is defined by ~4,500 questions (3 per verse across 1,500 verses) written by a model, each with a known source verse, plus pooled judging to find other valid hits.

### Writing the questions

- **Writer:** `gemini-3.1-pro-preview` writes 3 questions for each of 1,500 verses, sampled evenly across episodes (at most 6 per episode).
- The writer is a stronger model tier than the Flash production labeler and **never sees the question bank**, so it cannot phrase questions in the bank's terms.
- Each question gets one style:

| Style | Example shape |
|---|---|
| `devotee_plain` | *"What does Hanuman ask for when he prays?"* |
| `conceptual_no_names` | *"Where does a servant say he and his master are one?"* |
| `narrative_why` | *"Why did Hanuman shrink before entering the city?"* |
| `scholar_precise` | *"Which verse calls Hanuman learned in grammar?"* |
| `practice_benefit` | *"What does reciting the hymn protect against?"* |
| `scoped` | *"What does the Vāyu Stuti say about Bhīma?"* |
| `comparative` | *"How is Hanuman's devotion described differently from Lakṣmaṇa's?"* |

### Filters & Splits

- No 3-word phrases copied from the translation. No Sanskrit quotes, verse numbers, or scripture names (except in `scoped` questions, which may name the scripture).
- **Lexical-overlap filter:** drop any question where more than 60% of content words appear in the verse's translation, so BM25 cannot win by trivial string match.
- Exact duplicates are removed.
- **Episode-level 60/20/20 split** into `train` / `dev` / `test` by hash of `episode_id`. No episode appears in two splits. `train` learns weights and proposes boosting questions; `dev` drives every decision; `test` runs once at the very end.

### Pooled judging & Metrics

- For each question, take the top 10 from BM25, top 10 from profile search, and the 2 verses on each side of the source.
- Judge (`gemini-3-flash-preview`, or optionally a cross-family judge via ADK `LiteLlm`) marks each candidate `full`, `partial`, or `no`. Relevant = source verse + every `full`.
- **Metrics:** Recall@1, Recall@5, **Recall@8** (primary, since the ADK agent reads the top 8), Recall@20, MRR, nDCG@10.
- Every comparison against BM25 gets a paired bootstrap 95% confidence interval (2,000 resamples over questions), broken down by question style.

### Systems compared on every run

| System | What it is |
|---|---|
| `bm25` | Keyword search over translation + lemmas + IAST |
| `profile_prior` | Profile search with rarity-based starting weights |
| `profile_hard_labels` | Profile search using only each verse's top answer, to show what probabilities add |
| `profile_learned` | Profile search with learned weights |
| `rrf_bm25+profile` | Weighted rank fusion of keyword and profile search |

### The one human check (~1 hour) + `adk eval`

- Write 50 real user questions (including ~10 folklore questions that scripture does not support) and store them in `evals/hanuman_golden.evalset.json` using ADK's Pydantic `EvalSet` schema.
- Judge the pooled top 10 for retrieval metrics, and run **`adk eval bhakti_agent evals/hanuman_golden.evalset.json`** (and inspect traces in `adk web`) to verify end-to-end retrieval trajectory, citation faithfulness, sampradāya separation, and abstention on folklore questions.
- If synthetic gains do not transfer to these 50 real questions, fix the synthetic question writer's styles before tuning anything else.

---

## Retrieval

A user question is converted into a target profile—the few answers a matching verse would have—matched against every verse's stored probabilities, and fused with BM25 in Qdrant.

### Step 1: question to target profile (parallel ADK 2.0 `Agent` nodes)

- Inside the ADK 2.0 query `Workflow`, 3 parallel single-turn `Agent` nodes (`gemini-3-flash-preview`, `thinking_level=LOW`, `static_instruction` cached via ADK `ContextCacheConfig`, Pydantic `output_schema`) read only the user question and, for each question in their slice of the bank, pick either an option or `"unspecified"`.
- Each pick is marked `"required"` (strength `1.0`) or `"preferred"` (strength `0.5`). The nodes are instructed to be conservative (typically pinning 1 to 4 dimensions total).
- A `JoinNode` merges the 3 typed outputs into a single `TargetProfile` object.
- Example: *"What does Hanuman teach about devotion?"* $\rightarrow$ `speaker = hanuman` (required), `verse_function = doctrinal_teaching` (required), `b_dasya = yes` (preferred).
- At runtime this is 3 parallel Gemini 3 Flash calls (~**\$0.001–\$0.002 per question**).

### Step 2: score every verse

For each pinned dimension $d$ with option $o$ and strength $s$, a verse scores:

$$\text{score}(q, v) = \sum_{(d, o, s) \in q} s \cdot \big( w_{d,o}\, p_v(d{=}o) - \lambda_d\, (1 - p_v(d{=}o)) \big)$$

- $p_v(d=o)$ is the verse's stored probability for that answer.
- $w_{d,o}$ rewards a match (rare answers earn larger rewards).
- $\lambda_d$ penalizes a clear mismatch (e.g., a verse that is `0.99` Rāma speaking drops for a question about Hanuman's words).
- Unpinned dimensions contribute `0`.

**Mapping to Qdrant sparse vectors:**

- **Verse vector:** raw calibrated probabilities (one index per `"question = option"`, omitting values `< 0.02` for sparsity). Never weighted at index time, so updating learned weights never requires re-indexing.
- **Query vector:** $+s \cdot w_{d,o}$ on the asked option and $-s \cdot \lambda_d$ on every other option of that question. Since probabilities sum to 1 per dimension, the dot product equals $\text{score}(q, v)$ exactly.

### Step 3: learn the weights from synthetic questions

- Initialize $w_{d,o} = \log(1 / \text{frequency}(d,o))$ and $\lambda_d$ at half the median $w$ for dimension $d$.
- For each training question, candidate pool = top 50 profile hits + top 50 BM25 hits + 20 random verses + relevant verses.
- Loss: softmax over the pool maximizing probability mass on relevant verses, plus L2 regularization toward starting weights, with all weights constrained $\ge 0$. Early stop on dev MRR.
- ~250 parameters for the seed bank (201 option weights + 47 mismatch penalties), so ~2,700 training questions are plenty.

### Step 4: fuse with keyword search

- Qdrant collection `bhakti_verses_v1` holds named sparse vectors `profile` and `bm25` (with IDF), plus an optional dense vector (`gemini-embedding-001` / `gemini-embedding-2`).
- Each channel prefetches top 100; weighted RRF (Qdrant 1.17+) merges them with channel weights tuned on dev.
- Payload filters (`scripture`, `kanda`, `sampradaya`) apply before scoring.

### Step 5: explain every hit

Each hit returns the pinned dimensions that contributed most—e.g., `speaker = hanuman (p = 0.97)` and `b_dasya = yes (p = 0.81)`—passed downstream into the ADK answering node and logged in ADK traces for debugging.

---

## Question boosting (Phase 1b)

Each round adds at most 15 questions, and only questions that pass all 6 reliability checks and fix real search mistakes survive.

1. **Two sources of candidates** (proposed by `gemini-3.1-pro-preview`):
   - **Cluster contrast:** cluster all verses by TF-IDF over translation + lemmas (40 clusters). Show 8 member verses and 8 verses from the 3 nearest clusters; ask for up to 4 yes/no questions true for members and false for neighbors that a reader might search for.
   - **Search mistakes:** take `train` questions where rank 1 isn't relevant. Show 6 `(question, relevant verse A, higher-ranked wrong verse B)` triples at a time; ask for up to 4 yes/no questions separating A-like from B-like verses.
2. **Filtering & pilot calibration:** drop candidates whose wording overlaps an existing question by >50% of content words. Run all 7 Gemini views on the pilot sample (every A and B verse + 200 calibration verses) and apply the same 6 reliability checks.
3. **Pair-flip scoring:** compute target profiles on mistake cases for candidate dimensions. $\text{pair-flip} = \text{mean}\big(s \cdot (p_A - p_B)\big)$ over cases pinning the candidate. Accept only if pinned in $\ge 5$ cases, pair-flip $\ge 0.15$, and all 6 reliability checks pass. Keep top 15.
4. **Full-corpus acceptance:** label accepted candidates on the full corpus with the production view, rebuild posteriors, relearn weights, and re-run dev. Keep the round only if dev MRR improves and the 95% bootstrap CI excludes zero; otherwise revert.
5. **Rounds:** plan for 2 rounds in Phase 1b; stop early if a round yields no statistically significant dev MRR gain.

---

## Google ADK 2.0 architecture and changes to the original plan

> [!IMPORTANT]
> **ADK 2.0 confirmation:** Confirmed against the official Google ADK 2.0 documentation (`adk.dev`). In ADK Python 2.0+, template workflows (`SequentialAgent`, `ParallelAgent`, `LoopAgent`) and custom `BaseAgent` orchestrators have been **superseded by Graph-based `Workflow` and Dynamic workflows**. Building directly on ADK 2.0 `Workflow` cleanly resolves every ADK 1.x bug noted in the original plan.

### Query-time ADK 2.0 `Workflow` graph

```mermaid
flowchart TD
    S["START (User Question)"] --> P1["profile_group_1 (Agent: Gemini 3 Flash)"]
    S --> P2["profile_group_2 (Agent: Gemini 3 Flash)"]
    S --> P3["profile_group_3 (Agent: Gemini 3 Flash)"]
    S --> BM25["bm25_retrieve (FunctionNode)"]
    P1 --> J1["join_profile (JoinNode)"]
    P2 --> J1
    P3 --> J1
    J1 --> PROF["profile_retrieve (FunctionNode)"]
    PROF --> J2["join_hits (JoinNode)"]
    BM25 --> J2
    J2 --> FUSE["fuse_and_hydrate (FunctionNode: RRF + Postgres)"]
    FUSE --> ANS["answer_agent (Agent: Gemini 3.1 Pro, output_schema)"]
    ANS --> GATE["citation_gate (FunctionNode: UID + verbatim Sanskrit + NLI)"]
    GATE -- "PASS" --> OUT["emit_answer (FunctionNode)"]
    GATE -- "RETRY (attempts < 2)" --> ANS
    GATE -- "ABSTAIN (attempts >= 2)" --> ABS["abstain_or_prune (FunctionNode)"]
```

### How ADK 2.0 solves each fix from the original plan

1. **Deterministic retrieval workers (no `output_key` prose):**
   In ADK 2.0, `bm25_retrieve`, `profile_retrieve`, and `fuse_and_hydrate` are plain Python **FunctionNodes** returning typed Pydantic objects via `Event(output=...)`, joined by a **`JoinNode`**. Zero LLM tokens are spent routing retrieval, and structured hits never get flattened into prose.
2. **Citation retry loop without `LoopAgent` or private `callback_context._event_actions`:**
   `citation_gate` is a deterministic FunctionNode that emits `Event(route="PASS" | "RETRY" | "ABSTAIN", output=..., state={"temp:attempts": attempts + 1})`. The ADK 2.0 graph handles the retry via an explicit conditional back-edge (`"RETRY": answer_agent`), re-activating `answer_agent` cleanly with the exact failure diagnostics—no private attributes, no `LoopAgent`, no `escalate=True` hacks.
3. **Second failure handling:**
   When `temp:attempts >= 2`, `citation_gate` routes to `"ABSTAIN"` (`abstain_or_prune`), which deterministically strips uncited claims or emits a scripture-grounded abstention. Bad citations can never leak past the loop.
4. **NLI entailment check + verbatim Sanskrit guard inside `citation_gate`:**
   - Rejects any Devanagari or IAST substring in `statement` or `direct_answer` that does not appear verbatim in the Postgres-hydrated verses.
   - Verifies per-claim entailment against the cited verse text via a lightweight single-turn **Gemini 3.1 Flash-Lite** (`gemini-3.1-flash-lite`, `ThinkingLevel.LOW`) verifier call (~**\$0.0002/query**) instead of loading local NLI model weights—keeping the Cloud Run container tiny (≤512 MiB RAM, fast cold starts, zero GPU at serving time).
   - Verifies that readings from distinct `sampradaya` tags are presented separately rather than merged.
5. **Typed edges vs lightweight session state:**
   Large payloads (retrieval hits, hydrated verses, draft answers) travel strictly along edges via `Event(output=...)` and Pydantic `input_schema`/`output_schema`, keeping `ctx.state` minimal (`temp:attempts`, active filters) per ADK 2.0 best practices.

### Minimal ADK 2.0 Python wiring (`bhakti_agent/agent.py`)

```python
from google.adk import Agent, Context, Event, Workflow
from google.adk.apps import App
from google.adk.apps.app import ContextCacheConfig
from google.adk.workflow import JoinNode
from google.genai import types

# Single-turn target-profile extractors (3 parallel nodes, static_instruction cached)
profile_group_1 = Agent(
    name="profile_group_1",
    model="gemini-3-flash-preview",
    mode="single_turn",
    static_instruction=GROUP_1_RULES_AND_DEFS,
    instruction="Return the target profile for this user question.",
    output_schema=Group1TargetProfile,
    generate_content_config=types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    ),
)
# ... profile_group_2, profile_group_3 defined the same way ...

join_profile = JoinNode(name="join_profile")
join_hits = JoinNode(name="join_hits")

answer_agent = Agent(
    name="answer_agent",
    model="gemini-3.1-pro-preview",
    mode="single_turn",
    input_schema=HydratedContextOrRetry,
    output_schema=GroundedAnswer,
    instruction=ANSWER_WITH_CITATIONS_PROMPT,
)

def citation_gate(ctx: Context, draft: GroundedAnswer):
    attempts = ctx.state.get("temp:attempts", 0) + 1
    errors = verify_uids_verbatim_sanskrit_and_nli(draft, ctx.state["temp:hydrated_uids"])
    if not errors:
        return Event(route="PASS", output=draft)
    if attempts < 2:
        return Event(
            route="RETRY",
            output=draft.with_feedback(errors),
            state={"temp:attempts": attempts},
        )
    return Event(route="ABSTAIN", output=draft.with_feedback(errors))

root_agent = Workflow(
    name="bhakti_agent",
    edges=[
        ("START", profile_group_1, join_profile),
        ("START", profile_group_2, join_profile),
        ("START", profile_group_3, join_profile),
        ("START", bm25_retrieve, join_hits),
        (join_profile, profile_retrieve, join_hits),
        (join_hits, fuse_and_hydrate, answer_agent, citation_gate),
        (
            citation_gate,
            {
                "PASS": emit_answer,
                "RETRY": answer_agent,
                "ABSTAIN": abstain_or_prune,
            },
        ),
    ],
)

app = App(
    name="bhakti_agent",
    root_agent=root_agent,
    context_cache_config=ContextCacheConfig(min_tokens=1024, ttl_seconds=1800),
)
```

### Repo changes

| Original | Change (Google ADK 2.0 + Gemini) |
|---|---|
| `embeddings/custom_llm_embedder.py` | Replaced by `profile_embed/embedder.py` (`ProfileEmbedder`: stored posteriors for verses; ADK/Gemini target-profile extraction for queries) |
| Anthropic client / Message Batches | Replaced by `profile_embed/llm_gemini.py` using `google-genai` (`client.batches` for offline jobs, sync/async client with `ThinkingLevel.LOW` and Pydantic `response_schema`) |
| `05_morph_enrich.py` contextual header with Themes and Entities | Header limited to deterministic fields. LLM-made fields never reach the labeler |
| *(new)* `05b_profile_label.py` | Runs `profile-embed` stages: label (Gemini Batch), calibrate (Dawid–Skene), posteriors |
| `06_index_qdrant.py` | Adds named sparse vector `profile`. Dense vector (`gemini-embedding-001` / `gemini-embedding-2`) becomes optional |
| `07_build_graph.py` triple extraction | Kept separate in Phase 1 for clean costs |
| *(updated)* `bhakti_agent/agent.py` | ADK 2.0 `Workflow` exporting `root_agent` and `app`, deployed directly to Cloud Run via `adk deploy cloud_run` |
| `evals/hanuman_golden.evalset.json` | Kept as the 50-question human check, formatted to ADK's Pydantic `EvalSet` schema; synthetic set (~4,500) does retrieval tuning |
| *(new)* `Dockerfile` + `cloudbuild.yaml` | Builds & deploys both the Cloud Run Service (ADK agent) and Cloud Run Jobs (pipeline + L4 GPU enrichment) directly from GitHub—zero local Docker/Python required |

### Data fixes from the plan review (unchanged — still required)

- Real verse total is about 13,000 across all five texts (including Phase 1c), not 8,200.
- *Hanumān Cālīsā* is Awadhi: skip the Sanskrit sandhi splitter for it.
- Most of *Adhyātma Rāmāyaṇa* is about Rāma, and *Vāyu Stuti* also praises Bhīma and Madhva; `hanuman_role` and `vayu_form` handle this.
- Personalized PageRank: clarify `0.85` damping factor vs `0.15` restart probability and test both values.
- Verify the example triple citing Adhyātma 6.15 for the *dehabuddhi / jīvabuddhi / ātmabuddhi* verse before it enters `evals/hanuman_golden.evalset.json` (widely attributed to Hanuman, exact citation unconfirmed).

---

## Cloud-only deployment & cost validation (zero laptop footprint)

> [!TIP]
> **Validated:** Nothing in this architecture—neither the live ADK agent, web UI, vector index, Postgres database, ByT5-Sanskrit GPU step, nor the offline `profile-embed` batch pipeline—runs on your laptop. Every serving component scales to zero (or fits inside always-free cloud tiers), and every offline step runs as a serverless **Cloud Run Job** triggered from GitHub Actions or Cloud Shell.

### Cloud component map

| Component | Cloud service | Why it works & stays cheap | Est. Monthly Cost |
|---|---|---|---|
| **ADK 2.0 Agent + Web UI / API** | **Google Cloud Run Service** (`adk deploy cloud_run --with_ui`, `min-instances=0`, 512 MiB RAM, 1 vCPU) | Native ADK deployment; **scales to zero** when idle. Free tier covers 2M requests/mo + 180k vCPU-sec + 360k GiB-sec. No local NLI or embedding models in the container. | **\$0/mo** idle & low traffic (~\$0.40/M extra reqs) |
| **Vector search (Profile + BM25 RRF)** | **Qdrant Cloud Free Tier** (1 GB RAM, 4 GB disk, 0.5 vCPU) + 1 free **Cloud Scheduler** keep-alive ping every 3 days | 7,500–13,000 sparse verse vectors take <50 MB RAM. Free tier auto-suspends after 7 days idle, so a 3-day Cloud Scheduler `/health` ping keeps it alive for free. *(Upgrade to paid Qdrant Cloud ~\$15–\$25/mo only if public traffic grows.)* | **\$0/mo** |
| **Postgres (verbatim verses + ADK sessions)** | **Neon Serverless Postgres Free Tier** (0.5 GB storage, auto-suspends on idle) *—or—* **Cloud SQL `db-f1-micro`** for 100% single-bill GCP | 13,000 verses + metadata + ADK sessions take ~20 MB. Neon scales to zero for free; Cloud SQL is the single-vendor GCP option if you prefer zero external providers. | **\$0/mo** (Neon) or **~\$9–\$10/mo** (Cloud SQL) |
| **Raw corpus, JSONL, run state & batch manifests** | **Google Cloud Storage (GCS)** (`gs://bhakti-agent-data/`, mounted to Cloud Run Jobs via GCS FUSE) | Entire corpus + calibration runs + `annotations.jsonl` fit in <1 GB (inside GCP's 5 GB Always Free tier in `us-central1`/`us-east1`/`us-west1`). | **\$0/mo** (or ~\$0.02/GB/mo) |
| **Offline CPU pipeline** (download, parse, align, Dawid–Skene, weight learning, batch submit/poll, indexing, `adk eval`) | **Google Cloud Run Jobs** (CPU, 2 vCPU / 4 GiB RAM) | Runs on demand, reads/writes GCS, exits and stops billing immediately. Never needs your laptop awake during multi-hour batches. | **< \$1** one-time (mostly free tier) |
| **ByT5-Sanskrit sandhi + lemmatization (`05_morph_enrich.py`)** | **Google Cloud Run Job with 1× NVIDIA L4 GPU** (\$0.0001867/sec = ~\$0.67/hr) | Runs once on ~7,500 Sanskrit verses (~10–20 min total), then terminates automatically—no persistent GPU VM to forget and pay for. | **< \$0.25** one-time |
| **CI/CD & Secrets** | **Cloud Build** (2,500 free build-min/mo) + **Secret Manager** (6 free secret versions/mo) | Containers build directly from GitHub (`varuncj02/bhakti-agent`); `GOOGLE_API_KEY`, `DATABASE_URL`, and `QDRANT_API_KEY` are injected securely at runtime—no local Docker needed. | **\$0/mo** |

### Deploy command (one-liner from Cloud Build or Cloud Shell)

```bash
adk deploy cloud_run \
  --project=$GOOGLE_CLOUD_PROJECT \
  --region=us-central1 \
  --service_name=bhakti-agent \
  --app_name=bhakti_agent \
  --with_ui \
  bhakti_agent/ \
  -- --min-instances=0 --max-instances=3 --memory=512Mi \
     --set-secrets=GOOGLE_API_KEY=google-api-key:latest,DATABASE_URL=bhakti-db-url:latest,QDRANT_API_KEY=qdrant-api-key:latest
```

---

## Run book (100% cloud execution)

Phase 1a and 1b take 26 steps. Every step runs in the cloud as a **Cloud Run Job**, **Gemini Batch API** job, or **Cloud Run Service** reading/writing `gs://bhakti-agent-data/` (mounted at `/mnt/data` in jobs)—nothing runs on your laptop. Costs are estimated at **December 2026 Gemini Batch rates** (50% off standard); the first number assumes high cache hits on static prompts and the second assumes none.

| # | Step | Cloud Execution (`--run /mnt/data/runs/p1a` inside Cloud Run Jobs) | Est. Cost | Time |
|---|---|---|---|---|
| 0 | Cloud bootstrap | Enable Cloud Run, Cloud Build, Secret Manager, GCS; store `GOOGLE_API_KEY`, `DATABASE_URL`, `QDRANT_API_KEY` in Secret Manager; build container via Cloud Build | \$0 | 10 min |
| 1 | Download, parse, align, enrich, validate | CPU Cloud Run Job for scripts `01`–`04`; L4 GPU Cloud Run Job for `05_morph_enrich.py` (ByT5-Sanskrit) | < \$0.25 | 30–60 min |
| 2 | Approve episode titles | Cloud Run Job drafts ~140 titles with Gemini 3 Flash to GCS / Google Sheet; you review in browser | under \$0.05 | 30 min (you) |
| 3 | Start the run | Job: `profile-embed init --corpus '/mnt/data/03_enriched_jsonl/*.jsonl'` | \$0 | 1 min |
| 4 | Write paraphrases | Job: `profile-embed paraphrase` | under \$0.05 | 2 min |
| 5 | Draw calibration sample | Job: `profile-embed sample --name calib --n 600 --min-per-text 45` | \$0 | 1 min |
| 6 | Pass 1 on calibration, all 7 views | Job submits Gemini Batch: `profile-embed label --sample calib` | part of \$14–\$22 | 1–2 h |
| 7 | Check reliability | Job: `profile-embed calibrate --apply`, inspect `reliability.md` in GCS | \$0 | 15 min (you + agent) |
| 8 | Repair failing questions (at most 2 loops) | Job runs ADK repair workflow (`repair`, `paraphrase`, `label --sample calib --dims …`, `calibrate --apply`) | \$2–\$5 | 1–2 h per loop |
| 9 | Choose production view | `lite_p0_full` (Gemini 3.1 Flash-Lite) if it passes for most questions, otherwise `flash_p0_full` (Gemini 3 Flash) | — | — |
| 10 | Pass 1 on whole corpus | Job submits Gemini Batch: `profile-embed label --sample all --views flash_p0_full` | part of \$18–\$27 (Flash) or \$9–\$13 (Flash-Lite) | 1–3 h |
| 11 | First probabilities | Job: `profile-embed posteriors` | \$0 | 1 min |
| 12 | Pass 2 (gated questions), calibration then corpus | Job submits Gemini Batch: `label --sample calib`, then `label --sample all --views flash_p0_full` | included in steps 6 & 10 | 2–4 h |
| 13 | Re-check and rebuild | Job: `profile-embed calibrate --apply && profile-embed posteriors` | \$0 | 15 min |
| 14 | Rare questions | Job: `sample --name enrich_<id> --enrich-dim <id> --n 100`, add to calib, label, calibrate | \$3–\$6 | 1–2 h |
| 15 | Write synthetic questions (Gemini 3.1 Pro) | Job submits Gemini Batch: `profile-embed synth --n 1500 --per 3` | \$7–\$10 | under 1 h |
| 16 | Target profiles for all questions (Gemini 3 Flash) | Job submits Gemini Batch: `profile-embed target` | \$8–\$14 | under 1 h |
| 17 | Pooled judging (Gemini 3 Flash) | Job submits Gemini Batch: `profile-embed pool` | \$8–\$15 | under 1 h |
| 18 | Learn weights | CPU Cloud Run Job: `profile-embed learn` | \$0 | minutes |
| 19 | First dev results | CPU Cloud Run Job: `profile-embed eval --split dev` | \$0 | 1 min |
| 20 | Boosting round 1 | Cloud Run Job + Gemini Batch: `propose` (`clusters` + `residual`) → `pilot-sample` → `label --sample pilot --statuses candidate` → `calibrate` → `posteriors` → `target` → `score-candidates --accept` → `label --sample all --dims …` → `posteriors` → `learn` → `eval --split dev` | \$15–\$25 | half a day |
| 21 | Boosting round 2 | Same as step 20; revert if dev MRR doesn't improve | \$15–\$25 | half a day |
| 22 | Human check + ADK eval | 50 real questions judged on pooled top 10 + Cloud Run Job running `adk eval bhakti_agent evals/hanuman_golden.evalset.json` + inspect traces in hosted Cloud Run `--with_ui` | under \$1 | 1 h (you) |
| 23 | Final test, once | Cloud Run Job: `profile-embed eval --split test` | \$0 | 1 min |
| 24 | Index into Qdrant Cloud + load Postgres | Cloud Run Job: `profile-embed index --url $QDRANT_URL --collection bhakti_verses_v1` + seed Postgres verses | \$0 | minutes |
| 25 | Spend report | Cloud Run Job: `profile-embed cost` | \$0 | 1 min |
| 26 | Deploy ADK 2.0 agent to Cloud Run | `adk deploy cloud_run --with_ui bhakti_agent/` (via Cloud Build) + create 3-day Cloud Scheduler keep-alive for Qdrant Free Tier | **\$0/mo** idle | 5 min |

### Stop points where you decide

- **After step 7:** which questions are repaired or dropped.
- **After step 9:** Gemini 3.1 Flash-Lite or Gemini 3 Flash for the full corpus.
- **After step 19:** whether profiles beat BM25 on dev at all. If fusion isn't clearly better, stop and inspect failures before boosting.
- **After step 22:** whether synthetic gains hold on real questions and pass `adk eval` citation/abstention gates.

---

## Budget and timeline

### 1. One-time Phase 1a + 1b build cost (cloud compute + Gemini Batch)

- **Cloud compute (Cloud Run Jobs CPU + ~20 min NVIDIA L4 GPU for ByT5-Sanskrit):** **< \$1 total**.
- **Gemini 3 Flash as production labeler:** about **\$85** with strong cache hits up to **\$145** without, at Gemini Batch rates (vs \$240–\$460 in the Claude plan).
- **Gemini 3.1 Flash-Lite if it passes calibration:** drops to about **\$70–\$120**.
- **Recommended GCP / AI Studio billing alert & cap:** **\$150–\$200** (covers Phase 1a + 1b plus margin for retries or an optional cross-family calibration view).

### 2. Ongoing monthly cloud hosting cost (zero laptop footprint)

- **Fixed infrastructure (idle / low-beta traffic):** **\$0/month** on Cloud Run (scale-to-zero) + Qdrant Cloud Free Tier (with 3-day Cloud Scheduler ping) + Neon Serverless Postgres Free Tier + GCS Always Free + Secret Manager Free Tier — or **~\$9–\$10/month** if you choose Google Cloud SQL (`db-f1-micro`) for a single GCP bill.
- **Variable runtime query cost (pay-per-question only):** ~**\$0.006–\$0.012 per user question** (3× Gemini 3 Flash profile calls ~\$0.001–\$0.002 + 1× Gemini 3.1 Pro grounded-answer call ~\$0.005–\$0.01 + 1× Gemini 3.1 Flash-Lite NLI claim check ~\$0.0002). At 1,000 questions/month that is **~\$6–\$12/month**.

### Timeline (from the day GCP project, corpus access, and `GOOGLE_API_KEY` are ready)

- **Day 1:** Cloud bootstrap + download, parse, align, L4 GPU ByT5 enrich, validate; you approve episode titles; paraphrases; calibration Pass 1.
- **Day 2:** reliability review and ADK repairs; production Pass 1; Pass 2; rare-question samples.
- **Day 3:** synthetic questions, target profiles, judging, weight learning, first dev results *(stop point)*.
- **Days 4–5:** two boosting rounds.
- **Day 6:** your 1-hour human check + `adk eval`, final test run, Qdrant Cloud + Postgres indexing, Cloud Run production deploy.

Batch jobs usually complete within an hour, but can take up to 24 hours, so any day can slip.

---

## Risks

The biggest risk is that every check passes on synthetic questions while real questions don't improve. The 50-question human check (`adk eval`) is there to catch that.

| Risk | How it shows up | What we do |
|---|---|---|
| All Gemini views share one mistake | High agreement, but answers ignore the verse | Evidence-dependence check (EDS); human check; optional cross-family view via ADK `LiteLlm` / Claude during calibration |
| Models read Sanskrit poorly | `flash_p0_sa` and `flash_p0_tr` disagree; answers track English wording | Cross-lingual $\kappa$ per question; keep translation in production view |
| Questions written so BM25 wins by string match | Keyword search looks artificially high on dev | 60% lexical-overlap filter; per-style breakdown |
| Synthetic questions don't look like real ones | Dev gains disappear on the 50-question human check | Fix the writer's styles before tuning anything else |
| Leakage between splits | Dev scores far above test | Episode-level splits; test run once |
| Rare questions can't be judged | Support check fails | Enriched sample of predicted positives |
| Doctrine labels overreach | Epithets counted as claims; school readings imported | Strict questions, evidence required, `0.92` accuracy bar, default `no_claim` |
| Tradition tags leak into labels | Labels track `sampradaya`, not the verse | Tags are never shown to the labeler |
| Translation disputes | Different translations change answers | Answers point at source segments; translation is context only |
| OCR errors in *Parāśara Saṃhitā* | Two OCR engines disagree | Flagged lines aren't labeled until verified (Phase 1c) |
| Batch cache misses or discount non-stacking | Cache-read share or effective unit cost in ledger exceeds estimate | 20-verse dry run before full batch submission; verify explicit vs implicit caching on Gemini 3 Batch tier |
| ADK `ServiceTier.DEFERRED` process restarts | Lost in-flight jobs if client exits | Use resumable Gemini Batch API (`google-genai`) triggered from Cloud Run Jobs for all bulk jobs; reserve ADK `Workflow` for interactive queries, repair loops, and evals |
| Qdrant Cloud Free Tier 7-day inactivity pause | Search fails after a quiet week | Free Cloud Scheduler job sends a read-only `/health` ping every 3 days; snapshot backed up to GCS |
| Cloud Run cold starts or bloated container | High latency or RAM bills | Zero local ML weights in the serving container (NLI uses Gemini 3.1 Flash-Lite API); stays under 512 MiB RAM and scales to zero |
| Schema complexity limits | Structured-output schema rejection | Flat Pydantic models, all fields required, no `anyOf`, max 20 questions per call |

---

## What is new here

The core idea—a vector of LLM answers to structured questions—is published work. What this plan adds is a way to make those answers reliable and task-specific with no labels at all, wired natively into a deterministic Google ADK 2.0 workflow.

| Piece | Prior work | What this plan adds |
|---|---|---|
| Questions as dimensions | [QA-Emb](https://arxiv.org/abs/2405.16714) picks questions with an LLM and fits them to labeled targets | Task signal from synthetic questions with pooled judging, so no labels are needed |
| Where questions come from | [CQG-MBQA](https://arxiv.org/abs/2410.03435) contrasts clusters; [QIME](https://arxiv.org/abs/2603.01690) grounds questions in an ontology; [hierarchical questions](https://arxiv.org/abs/2611.06402) nest them | Seed from the tradition's own categories, then add questions from the system's own search mistakes, accepted only if they flip those mistakes (pair-flip) |
| Trusting the answers | Usually one model, or agreement with human labels | Several views per question; Dawid–Skene estimates each view's error rate and gives calibrated probabilities without an answer key |
| Catching answers made up from context | Not addressed in the work above | Evidence dependence: re-ask with the verse hidden and drop questions the model answers the same way without it |
| Matching a query | Same questions asked of query and document, compared by cosine | Parallel ADK `Agent` nodes predict *"what would a matching verse have"*; weights live only in the query vector, so verses never need re-indexing |
| Cost | LLM embeddings can cost far more than embedding models ([COLM 2026 comparison](https://arxiv.org/abs/2608.12875)) | Calibrate on 600 verses, run one cheap Gemini Flash / Flash-Lite view via Batch API on the rest; ~\$0.001–\$0.002 per query at search time |

### What to expect honestly

In the hierarchical-questions paper, question-based embeddings came close to OpenAI's embedder on sentence similarity (79.3 vs 82.3) but far behind on general search (nDCG@10 of 31.6 vs 58.0, BM25 43.2). Question profiles alone won't beat keyword search on open-ended lookup.

The bet here is narrower: on a closed corpus, fused with BM25, for questions about roles, teachings, and qualities. Step 19 of the run book tests this bet early and cheaply.
