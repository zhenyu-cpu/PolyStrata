# Qwen4-35B-A3B — local reasoning / tool / vision tuning (PolyStrata 0.2.20, engine 0.1.66)

**Evidence convention used throughout.** **Measured** = a result a primary source reports from an actual run, with the
run conditions cited. **Static** = read from this checkout's code, config, template or docs; not executed here.
**Unconfirmed** = a static reading whose effect on *this* machine has not been measured. I ran no benchmark and changed
no code or config while preparing this note. Every claim below carries a path + line range or a model-card URL.

## 0. Baseline actually in use (static, from the run config)

- `terminal/strata-qwen4-qwen4-35b-a3b-ud-q4_k_xl.json:2-21`: `strata-poly.exe` on shard 1, `--max-context 262144`,
  `--conversation-cache-mib auto`, `--threads 9`, `--defer-rank 4`, `--prompt-batch 2048`, `--stage-ahead 2048`,
  `--stage-ring 1`; `"arch": "qwen4exp"` (`:27`), `"tokenizer"` pack path (`:24`).
- `terminal/strata-qwen4-qwen4-35b-a3b-ud-q4_k_xl.json:56-63`: vision reader is `strata-vision.exe` with local
  `mmproj-BF16.gguf`, `"gpu": false`, `"max_tokens": 300`, `"threads": 7`.
- `terminal/strata-qwen4-qwen4-35b-a3b-ud-q4_k_xl.json:33`: `"drafting": "dflash2"`, but the `args` list (`:3-21`)
  has no `--draft-model`. Server logic: `dflash2` is selected **only** when `--draft-model` is present in `args`,
  otherwise `mtp` is chosen (`terminal/serve/server.py:4292-4323`, especially `:4320`). **Unconfirmed static reading:**
  despite the config label, this config runs embedded MTP (`blk.40`), not DFlash2. Embedded MTP is on by default and
  DFlash2 is opt-in (`docs/models/qwen4.md:37-41`).
- `UD-Q4_K_XL` is the doc's recommendation for 32+ GB RAM; estimated RAM floor 32 GB (`docs/models/qwen4.md:56-67`).

## 1. `reasoning_effort` levels and `preserve_thinking`

**Official semantics (model card URL, "Thinking Control"):** default `reasoning_effort="high"` with
`preserve_thinking` enabled; levels `xhigh` (complex tasks, quality first), `high` (common tasks, default), `low`
(fast, minimal thinking), `off` (no thinking); `enable_thinking=False` ≡ `off`; the model may still answer directly
without thinking even at a non-`off` level; and in multi-turn agentic work a lower effort can **increase** total
latency/tokens through failures and retries (`https://huggingface.co/Qwen/Qwen4-35B-A3B`, "Thinking Control").

**Repo-confirmed behavior (static):**
- Qwen4 supports these levels across Chat Completions, Responses and Anthropic Messages; `"high"` is the default;
  `"xhigh"`/`"low"` are native, `"medium"` is rewritten to `"high"`; `"off"`/`"none"` or
  `enable_thinking: false` produces `<think></think>` (`docs/models/qwen4.md:88-92`). The `medium → high` rewrite is
  implemented at `terminal/serve/server.py:6729-6730` and `:7121-7122`. Thinking-off detection (either spelling) is
  at `terminal/serve/server.py:6721-6728`, `:6937-6938`, `:7108-7120`.
- Compact thinking: `<think>…</think>` with no newline padding, `<think></think>` when off; an empty block can
  precede the direct answer even at non-`off` effort and is parsed into `content` without stray reasoning
  (`docs/models/qwen4.md:84-87`). The server detects this dialect by probing that a thinking-off render ends in
  `<think></think>` (`terminal/serve/frontend.py:120-137`) and passes `compact_think` into the parser
  (`terminal/serve/server.py:7508-7513`).
- Config-level default: `"reasoning_effort"` in the run config sets the level for requests that name none; the
  engine has no such flag, so `--reasoning-effort` inside `args` is lifted into that key
  (`docs/DETAILS.md:563`; `terminal/serve/server_parts/http_api.py:454-479`). Request and shared settings win
  (`terminal/serve/server.py:6279-6309`, `:11444-11446`). Qwen4 validation accepts `none/off/low/medium/high/xhigh`
  (`terminal/serve/server_parts/http_api.py:379-381`).
- `preserve_thinking`: the **template** defaults it to true, so turns before the last user keep prior reasoning;
  a request can override with `chat_template_kwargs: {"preserve_thinking": false}` to strip reasoning before the
  last user turn (`docs/models/qwen4.md:93-95`; fixture template `terminal/serve/fixtures/qwen4_template.jinja:115-119,175-189`).
  Separately, the **server** flag is opt-in (`"preserve_thinking": true` in config, `terminal/serve/server.py:4845,10804`)
  and restores reasoning for clients that send an assistant answer back *without* its reasoning
  (`terminal/serve/server.py:6931-6932`; `terminal/serve/test_preserve_thinking.py:65-75`). These are two distinct
  mechanisms; the template default is what applies to a client that echoes `reasoning_content`.

## 2. Official sampling parameters (thinking vs non-thinking)

| Mode | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thinking (`low`/`high`/`xhigh`) | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| Non-thinking (`off` / `enable_thinking:false`) | 0.7 | 0.80 | 20 | 0.0 | 1.5 | 1.0 |

Source: `https://huggingface.co/Qwen/Qwen4-35B-A3B` ("API Usage" tip and "Best Practices" item 1); mirrored at
`docs/models/qwen4.md:96-102`. The card adds that `presence_penalty` may be tuned in `[0, 2]` to curb endless
repetition, but higher values can occasionally mix languages and slightly reduce performance (model card,
"Best Practices" item 1).

- PolyStrata maps this to the Qwen4 architecture key: `MODEL_CARD_SAMPLING["qwen4exp"]` holds exactly
  `{temperature 1.0, top_p 0.95, top_k 20}` (thinking) and `{0.7, 0.8, 20, presence_penalty 1.5}` (instruct);
  `min_p=0`, `repetition_penalty=1`, `presence_penalty=0` are the engine's "off" defaults
  (`terminal/serve/server_parts/http_api.py:633-646`; `docs/models/qwen4.md:103-104`). The `arch` key is taken from
  the config (`terminal/serve/server.py:10827-10831`); static tests pin both tables
  (`terminal/serve/test_model_card_sampling.py:71-92`).
- Precedence: request → shared settings (`POST /settings`) → config `sampling` block → model card
  (`docs/DETAILS.md:646-652`; `terminal/serve/test_model_card_sampling.py:1-5`). The config key is documented at
  `docs/DETAILS.md:577`.
- **MTP caveat (`#3354`):** with MTP active and a request that omits *all* sampling fields, the server keeps greedy
  decoding so drafts stay active; send explicit parameters (or a config `sampling` block) to get the card's sampled
  values (`docs/models/qwen4.md:104-106`; `docs/DETAILS.md:649-652`). Penalties make the answer non-greedy and stop
  MTP drafts (`terminal/serve/server_parts/http_api.py:667-671`). **Consequence for this baseline:** because MTP
  appears active (§0 adding explicit `"sampling"` with the card values will switch away from greedy/drafts.
  Output length: the card recommends 262,144 tokens for reasoning and 131,072 for the final response *within its
  1M context* (model card, "Best Practices" item 2); this machine is configured for 262,144 total
  (`terminal/...xl.json:6-7`), so both budgets cannot be allocated simultaneously — keep `fit_max_tokens` on and
  leave headroom rather than imposing a small reasoning budget (`docs/DETAILS.md:564-565,579`).

## 3. Tool-call parsing path and config knobs

- Qwen4 emits XML `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` and the repo states
  these parse cleanly in streaming and non-streaming responses across all three APIs
  (`docs/models/qwen4.md:107-108`); control tokens are protected from plain-text injection (`:79-83`).
- Path (static): the model template from the config's tokenizer pack is loaded by `ChatTemplate`
  (`terminal/serve/server.py:5326,11385`; `terminal/serve/frontend.py:87-118`); the parser class is selected from
  that template's tool-call form (`terminal/serve/server.py:4992`) and instantiated per request with
  `thinking`, declared `tools`, `stream_tools`, `recover`, `declared_only`, `deferred`, `call_format`,
  `opened`, `compact_think` (`terminal/serve/server.py:7508-7513`). The default `OutputParser` is an incremental
  feed-deltas/get-events parser that never leaks a split tag; its default dialect uses `<tool_call>`/`</tool_call>`
  (`terminal/serve/frontend.py:2239-2247,1138-1140`), and `parse_tool_call` reads the body
  (`terminal/serve/frontend.py:1905`). Tool-call events become OpenAI tool deltas and Anthropic `tool_use`
  (`terminal/serve/server.py:8417-8435,8533-8537`).
- Knobs (all static unless noted):
  - `tool_call_recovery` (default **on** since 0.2.8): also reads `<parameter=NAME>`, JSON inside `<tool_call>`,
    `<function=NAME>` without the wrapper, and a second call inside one wrapper; only declared names are recovered
    (`docs/DETAILS.md:571`; `terminal/serve/server_parts/http_api.py:859-865`). **Measured** on 1,462 agent turns:
    98.3% read as intended with it vs 92.9% without; 49 corpus specimens identical either way
    (`docs/DETAILS.md:571`, `:1939`).
  - `undeclared_tool_calls`: default `"text"` returns an undeclared name's well-formed call as text with
    `strata_rejected_tool_calls`; `"call"` returns it as a call for clients with their own unknown-name policy
    (`docs/DETAILS.md:572`; `terminal/serve/server_parts/http_api.py:847-856`). It also feeds the parser's
    `deferred` flag (`terminal/serve/server.py:7509-7510`).
  - `tool_markup_retry` (default on): rewrites a reply ending in unrun tool markup once, naming the declared tools;
    `/metrics` counts retries (`docs/DETAILS.md:573`; `terminal/serve/server.py:11497-11500`).
  - `aliases` / history tools affect which names are accepted; unambiguous namespaces aliases and MCP flattened
    names are recognized (`terminal/serve/frontend.py:2280-2320`; `docs/DETAILS.md:578`).

## 4. Vision `max_tokens` and CPU/GPU encoder tradeoffs

- Defaults: `Vision.DEFAULT_MAX_TOKENS = {"gpu": 1024, "cpu": 300}`; 0 means no limit
  (`terminal/serve/server.py:3500-3522`). A missing cap once let one picture become 93,700 image tokens (`#3690`,
  `terminal/serve/server.py:3500-3502`); the server warns when a picture exceeds 4× the cap (`:4116-4123`).
  Setup writes the same numbers (`terminal/setup.py:1516-1517`) and warns that 1,024 tokens on CPU take several
  seconds more than 300 (`terminal/setup.py:9675-9696`). This config keeps the CPU default (§0) — the right
  static choice for a 16 GB card (below).
- **Measured** (docs, not this machine): on NVIDIA cards below 24 GB the CPU encoder is the default because the GPU
  encoder occupies ~850 expert slots (~5% of decode; P100/A4000), with GPU-vs-CPU decode 31.1 vs 32.6 tok/s
  (P100) and 46.0 vs 48.4 tok/s (A4000), and a CPU picture at 300 tokens taking 4–6 s vs 2.7 s / 1.7 s on GPU
  (`docs/DETAILS.md:1291-1292`, `:1830`). A 640×480 picture at 300 tokens is the common case
  (`docs/DETAILS.md:1278-1279`). Qwen4's doc puts the GPU-encoder threshold at 15.5 GB+ VRAM
  (`docs/models/qwen4.md:35-36`); setup's rule is `< 23.5 GB ⇒ CPU` (`terminal/setup.py:4872-4888`) and records
  1.6 GB of Qwen4 encoder VRAM (`terminal/setup.py:1457-1460`). These thresholds disagree on paper; neither was
  measured on an RTX 5060 Ti 16 GB.
- Static knobs to keep multimodal quality without touching weights: `--vision-tokens N` (or `"vision"."max_tokens"`)
  keeps more small-text/chart detail at higher CPU encode time (`docs/DETAILS.md:1285`); `"max_size"` downscales a
  large picture before encoding, needing `max_tokens ≥ W×H/1024` to avoid a second downscale (`docs/DETAILS.md:1261-1271`);
  a Q8_0 mmproj is **recommended for `--vision cpu`** (590 MiB vs 865 MiB, possible faster CPU encode, embedding
  cosine 0.997–0.999 vs BF16) (`docs/DETAILS.md:1287`) — but this config pins the BF16 mmproj
  (`terminal/...xl.json:58`; checksum `terminal/setup.py:1434-1435`). Switching encoder/mmproj is an unconfirmed
  change here and would need visual-answer checks.

## 5. Source-level switches relevant to reasoning / agent capability (no weight edits)

All are static readings; "measured" tags cite an actual run in a primary doc.

| Switch / config | What it changes | Evidence / caution |
| --- | --- | --- |
| `"reasoning_effort": "xhigh"` | Highest native effort for requests that name none | `docs/models/qwen4.md:88-92`; model card "Thinking Control". Multi-turn caveat in §1. |
| `"sampling"` card block | Applies the card's params even with MTP active | `docs/DETAILS.md:577,646-652`; `docs/models/qwen4.md:103-106`. |
| `"preserve_thinking": true` (config) | Restores reasoning for clients that strip it from history | `terminal/serve/server.py:4845,10804,6931-6932`; `terminal/serve/test_preserve_thinking.py:65-75`. |
| `tool_call_recovery` on, `tool_markup_retry` on | More tool calls read as intended; one repair pass | `docs/DETAILS.md:571,573` (98.3% vs 92.9% **measured**). |
| `"undeclared_tool_calls": "call"` | Lets an agent client answer an unknown tool name and retry | `docs/DETAILS.md:572`; only for clients with a policy. |
| `"effort_position": "end"` | Reuses conversation cache when only the effort changes | `docs/DETAILS.md:569` explicitly says level-following quality is **not measured**; needs `--tail-role-token` (`terminal/serve/server.py:4174-4195,11506`). |
| `--conversation-cache-mib auto` (already set) | Parks alternating agent histories in host RAM | `docs/DETAILS.md:942-948`; **measured** 8-agent fork build: 196,234 → 105,080 prompt tokens, 792 → 454 s with larger cache (`docs/DETAILS.md:1934`). |
| Embedded MTP (already effectively on) | Bit-exact speedup | **Measured** 2.05× on RTX PRO 6000 and +32% on RTX 5060 Laptop 8 GB (`docs/models/qwen4.md:125-127,165-167`); do not treat RTX 5060 Ti 16 GB as measured. |
| DFlash2 `--drafter dflash2` + `--draft-model` | Optional drafter, bit-exact in measured runs | `docs/models/qwen4.md:37-41,125-127`; adds ~542 MiB `Q8_0` (`:40`). Needs a `--draft-model` arg (§0). |
| `--basinkv` | Fixed 2,048-token FP16 hot slab + host cold KV for long context | `docs/BASINKV.md:4-20,61-67`; **measured** 100% NIAH 8K–256K and 7/7 bit-exact short outputs on RTX 4090 D (`docs/BASINKV.md:80-102`), off by default. Single-sequence only, not with `--kv`/`--kv-resident` (`docs/BASINKV.md:13`). |
| `--kv q8_0` | Halves KV VRAM | **Measured** on Qwen4: 8K→256K NIAH 100% pass on RTX 4090 D (`docs/models/qwen4.md:135-137,164`); `docs/Q8_KV.md:1-10` describes the format and says non-move is *not* universal, so do not assume general bit-exactness. |

## 6. Evidence ledger — what is measured vs what is only static reading

**Measured, reported by primary sources (not reproduced here):**
- Card sampling sets and effort semantics (`https://huggingface.co/Qwen/Qwen4-35B-A3B`, "API Usage" / "Best Practices").
- Tool-call recovery corpus result 98.3% vs 92.9% (`docs/DETAILS.md:571,1939`).
- Vision CPU/GPU encode and decode comparisons (`docs/DETAILS.md:1827-1831`), Qwen4 encoder threshold note
  (`docs/models/qwen4.md:35-36`).
- Qwen4 speed/NIAH numbers across the four listed platforms, all with greedy decoding unless stated
  (`docs/models/qwen4.md:121-187`); BasinKV NIAH/bit-exact runs (`docs/BASINKV.md:80-102`); 8-agent conversation-cache
  run (`docs/DETAILS.md:1934`).

**Unconfirmed static analysis (read, not executed, on this machine):**
- The active drafter is embedded MTP despite `"drafting": "dflash2"` (§0; `terminal/serve/server.py:4320`).
- Adding a `sampling` block or `reasoning_effort`/`preserve_thinking` keys changes the prompt/sampling as described
  (`terminal/serve/server.py:6721-6732,6931-6938,10804,10827-10831`) — no local quality measurement exists.
- `effort_position: "end"` cache benefit vs level-following quality tradeoff is explicitly unmeasured
  (`docs/DETAILS.md:569`).
- Vision threshold disagreement (15.5 GB vs 23.5 GB) and whether raising `vision.max_tokens` or changing mmproj
  helps on an RTX 5060 Ti 16 GB (`docs/models/qwen4.md:36`; `terminal/setup.py:4872-4888`; `docs/DETAILS.md:1285-1287`).
- No claim here extrapolates RTX 5060 **Laptop 8 GB** or RTX 4090 D results to the **RTX 5060 Ti 16 GB**; that would
  require a local run.
