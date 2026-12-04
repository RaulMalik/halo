---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
pipeline_tag: text-generation
tags:
  - base_model:adapter:google/gemma-4-26B-A4B-it
  - lora
  - halo
  - grpo
  - reinforcement-learning
  - tool-use
  - telecommunications
datasets:
  - zerocopyeng/mast-planning-teacher-episodes
  - zerocopyeng/mast-planning-scenarios
---

# Gemma 4 26B-A4B for mast planning (LoRA adapter)

Made for the White Circle Halo Competition, track `ft-gemma`. Team lead: @RaulMalik.

This adapter teaches `google/gemma-4-26B-A4B-it` to plan 5G masts on a ray-traced university campus. The
model reads a planning brief, tests layouts with a `simulate` tool (six runs) and submits one with a `submit`
tool. The writeup is at
[zerocopyeng/mast-planning](https://huggingface.co/spaces/zerocopyeng/mast-planning), and the code is in
[RaulMalik/halo](https://github.com/RaulMalik/halo), branch `work`, under `ranplan/`.

## Result

RESULT_TABLE

## How it was trained

Three LoRA adapters of rank 64 on the attention projections of the language model were trained one after
another with Halo 1.3.0, each on the merged result of the ones before, all with reasoning off:

1. Supervised, on the 16,000 rows of
   [mast-planning-teacher-episodes](https://huggingface.co/datasets/zerocopyeng/mast-planning-teacher-episodes),
   one epoch. The rows are episodes of a search teacher. No language model wrote them.
2. Async GRPO on the environment's reward, 24 steps of 48 episodes, on the `train` split of
   [mast-planning-scenarios](https://huggingface.co/datasets/zerocopyeng/mast-planning-scenarios).
3. Async GRPO again, 36 more steps.

Merging a LoRA adds its update to the weights, so the three updates add up, and their sum is this one adapter
of rank 192 with a scale of 1 (`ranplan/combine_adapters.py`). The three adapters are in
[zerocopyeng/gemma-4-26b-a4b-mast-planning-stages](https://huggingface.co/zerocopyeng/gemma-4-26b-a4b-mast-planning-stages).

## Use

USE_SECTION

## Limits

LIMITS
