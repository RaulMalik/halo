# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, white-circle, openrouter
- Team lead: @RaulMalik
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

A new Halo environment, `mast_planning` (`ranplan/halo_env.py`), teaches a model to plan 5G masts on a ray-traced
university campus. The model reads a planning brief, tests layouts with a `simulate` tool (six runs) and hands one
in with `submit`. The reward is the demand satisfied under a validated link budget, placed between a random plan
(0) and a reference optimiser (1), and a plan that breaks a client restriction scores 0. Gemma 4 26B-A4B is trained
on it with LoRA and reasoning off, in two stages: Halo's SFT on episodes of a search teacher that tries six strong
plans on six different sets of sites and hands in the best (`ranplan/expert.py`), then Halo's async GRPO on the
environment's reward, started from the merged supervised model. The supervised stage alone and a GRPO run from
the base model are kept as further points. Scenario generation, classical baselines, the eval command, a general
check for regressions and the launchers are in `ranplan/`.

## Result

Normalised plan score on 200 held-out scenarios: 0.5823 for the base model, 0.8134 after both stages (supervised
run `gemma4-sft-v2`, step 733, then GRPO run `gemma4-sft2-grpo-v1`, step 24; trained on H200). Each number is 600
episodes: 200 scenarios, 3 episodes each, reasoning off, temperature 1.0, top_p 1.0, at most 1024 tokens a turn,
6 simulator runs, restrictions enforced.

- heldout, supervised then GRPO: 0.5823 to 0.8134
- novel sites, supervised then GRPO: 0.5756 to 0.7922
- heldout, supervised only: 0.5823 to 0.7550
- novel sites, supervised only: 0.5756 to 0.7427
- heldout, GRPO from base, step 200: 0.5823 to 0.6996
- novel sites, GRPO from base, step 200: 0.5756 to 0.7173
- heldout, GRPO from base, step 150: 0.5823 to 0.7054
- novel sites, GRPO from base, step 150: 0.5756 to 0.7121

The summaries behind these numbers are in `competition/artifacts/`.

## How to reproduce

```bash
VLLM_SERVER_URL=http://localhost:8000 python ranplan/evaluate.py --model <served model name> --seed <seed> --data data/scenarios --training_config ranplan/configs/gemma4-26b-a4b-mast-planning-lora.yaml --out <output folder>
```

It scores the model a vLLM server is serving, so it runs once for the base model and once for the trained one. It
needs one GPU for the server, was measured on an H200, and takes 15 minutes for both eval splits.

## What it builds on

- `google/gemma-4-26B-A4B-it`, the base model.
- NVIDIA Aerial Omniverse Digital Twin, used once to trace the ray paths of the campus model.
- `openai/gsm8k` and `cais/mmlu`, the questions of the general check.
- vLLM, through Halo's vLLM image.

## Limits

One training seed for each run. The GRPO stage is 24 steps, and its reward was still rising when it ended. About
1% of episodes still hand in a plan that breaks a restriction, which scores 0. The adapters, the merged model
(`zerocopyeng/gemma-4-26b-a4b-mast-planning-sft-grpo-lora` is the reported one) and the two datasets on Hugging
Face are private until the final submission. On the general check (`ranplan/general_check.py`) the reported model
matches base with thinking off. With thinking on and a 2,048-token cap both models often reason to the cap and
return no answer, the reported model more often (the counts are in the manifest's `limitations`).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RaulMalik, 2026-12-01
