# MiniCPM5-15B-A2.5B

Back to [README.md](../../README.md)

**MiniCPM5-15B-A2.5B** is OpenBMB's mixture-of-experts model: 28 layers, hidden size 2,048, 32 query heads and
2 key/value heads of 128 values, 160 routed experts with 16 used a token, one shared expert, and a dense first
layer. Its GGUF architecture name is `minicpm5_moe`. The text GGUF here has no vision tensors.

PolyStrata runs it on **`strata-poly`** (CUDA and HIP). The layer math is the gated-attention MoE path Laguna
uses, with MiniCPM5's own details: a sigmoid attention gate, no query/key RMS norm, and ggml's NeoX RoPE
pairing. `strata-poly` reads the GGUF directly, without a repack step.

## Run it

```powershell
strata-poly --model E:\models\llm\MiniCPM5-15B-A2.5B\MiniCPM5-15B-A2.5B-Q4_K_M.gguf --serve --max-context 262144
```

A server config is in `terminal/strata-minicpm5-15b-a2.5b.json`; its tokenizer was extracted from the GGUF with
`terminal/tools/strata_tokenizer.py`.

The attention cache defaults to **q8_0** for this architecture. On the RTX 5060 Ti the fp16 cache's greedy
tokens parted from llama.cpp's graph at the third token, while q8_0's matched llama.cpp token for token on the
prompts checked; q8_0 also halves the cache at 256K. `--kv fp16` still asks for fp16 explicitly.

## Measured

On an RTX 5060 Ti 16 GB, 64 GB RAM, Windows, UD-Q4_K_M, q8_0 KV, `--max-context 262144`:

| Prompt | Prompt read | Generation |
| --- | --- | --- |
| about 7K tokens | 2,904 tokens/s | about 150 tokens/s |
| 30K tokens | 1,268 tokens/s | 61 tokens/s |
| 117.5K tokens | 370 tokens/s | 17 tokens/s |

The short-context generation rate is 140 to 158 tokens/s through the server. For comparison, llama.cpp's own
CUDA build of the same model wrote 76 tokens/s on this card.

The 300-token/s target was not reached. The model has about 2.1B active parameters; at Q4_K_M that is about
1.2 GB read for every token, and the card's memory bandwidth puts the ceiling near 370 tokens/s (estimate).
Long context is limited by the attention read: the tensor-core decode kernel is written for heads of 256
values, and this model has 128, so it uses the scalar attention path.

## Quality

Greedy output matches llama.cpp (commit `e18d1b215`, the MiniCPM5 support) token for token on the prompts
checked: `Hello`, `The capital of France is`, and `2 + 2 =`. A prompt starting `In 1969, Neil Armstrong` parted
at one near tie and came back to the same tokens after it. The chat answer to a Chinese introduction prompt was
the same text as llama.cpp's.
