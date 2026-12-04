---
base_model: google/gemma-4-26B-A4B-it
library_name: transformers
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
pipeline_tag: text-generation
tags:
  - halo
  - grpo
  - reinforcement-learning
  - tool-use
  - telecommunications
---

# Gemma 4 26B-A4B for mast planning, merged

Made for the White Circle Halo Competition, track `ft-gemma`. Team lead: @RaulMalik.

This is `google/gemma-4-26B-A4B-it` with my mast-planning adapter merged in, as one model a server loads with
no LoRA flags. The adapter alone is
[zerocopyeng/gemma-4-26b-a4b-mast-planning](https://huggingface.co/zerocopyeng/gemma-4-26b-a4b-mast-planning),
and its card says how it was trained. Every score I report for the trained model is from an eval of these
weights.

The model plans 5G masts on a ray-traced university campus. It reads a planning brief, tests layouts with a
`simulate` tool (six runs) and submits one with a `submit` tool.

## Result

RESULT_TABLE

## Use

Serve it in Halo's vLLM image (`halo:vllm-0.32.0-1.3.0`), from a checkout of the competition repository,
[RaulMalik/halo](https://github.com/RaulMalik/halo), branch `work`:

```bash
vllm serve zerocopyeng/gemma-4-26b-a4b-mast-planning-merged --port 8000 --dtype auto --moe-backend triton \
    --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --served-model-name mast-planning
```

Then score it, in Halo's image, from the same checkout:

```bash
VLLM_SERVER_URL=http://localhost:8000 python ranplan/evaluate.py --model mast-planning --seed 0 \
    --data zerocopyeng/mast-planning-scenarios \
    --training_config ranplan/configs/gemma4-26b-a4b-mast-planning-lora.yaml --out <output folder>
```

Run it with reasoning off, as it was trained. The eval command does that through the recipe it reads.

## Limits

LIMITS
