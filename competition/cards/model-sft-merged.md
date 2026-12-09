---
base_model: google/gemma-4-26B-A4B-it
library_name: transformers
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
pipeline_tag: text-generation
tags:
  - halo
  - tool-use
  - telecommunications
---

# Gemma 4 26B-A4B for mast planning, after the supervised stage

Made for the White Circle Halo Competition, track `ft-gemma`. Team lead: @RaulMalik.

This is `google/gemma-4-26B-A4B-it` with the adapter of my supervised stage merged in. It is an intermediate
model: the GRPO stage starts from it. The model I report is
[zerocopyeng/gemma-4-26b-a4b-mast-planning](https://huggingface.co/zerocopyeng/gemma-4-26b-a4b-mast-planning).

The task is planning 5G masts on a ray-traced university campus. The model reads a planning brief, tests
layouts with a `simulate` tool (six runs) and submits one with a `submit` tool.

## How it was made

Halo's SFT trained a LoRA adapter of rank 64 on the attention projections, for one epoch (733 steps) over the
16,000 rows of
[mast-planning-teacher-episodes](https://huggingface.co/datasets/zerocopyeng/mast-planning-teacher-episodes),
with reasoning off. Halo's `scripts/after_training/merge_peft_adapters.py --streaming` then merged it into the
base at Hugging Face revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The adapter alone is `route1/1-sft` in
[zerocopyeng/gemma-4-26b-a4b-mast-planning-stages](https://huggingface.co/zerocopyeng/gemma-4-26b-a4b-mast-planning-stages).

## Result

Normalised plan score, where 0 is a random plan and 1 is my reference search. Each number is one eval of 600
episodes: 200 scenarios, 3 episodes each, reasoning off, temperature 1.0, six simulator runs, restrictions
enforced.

| Model | Held-out | Novel sites | Breaks a restriction |
|---|---|---|---|
| `google/gemma-4-26B-A4B-it` | 0.582 ± 0.014 | 0.576 ± 0.014 | 2.5% / 2.2% |
| This model | 0.755 ± 0.009 | 0.743 ± 0.010 | 5.0% / 5.2% |

It breaks a client restriction twice as often as the base model. The teacher never breaks one, so nothing in
the supervised rows shows the cost. The GRPO stage removes most of these.

## Use

Serve it with vLLM, the `gemma4` tool-call and reasoning parsers and the chat template
`jinja-templates/gemma4/gemma4-reasoning-effort.jinja` from the Halo checkout, and
run it with reasoning off. The tools, the system prompt and the eval command are in the competition repository,
[RaulMalik/halo](https://github.com/RaulMalik/halo), under `ranplan/`.
