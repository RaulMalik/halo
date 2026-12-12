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
- Branch of the public fork that holds the final code: work
- Writeup: https://huggingface.co/spaces/zerocopyeng/mast-planning, with a short film of the project at its top
  ([pitch.mp4](https://huggingface.co/spaces/zerocopyeng/mast-planning/resolve/main/pitch.mp4))
- Post on X: https://x.com/zerocopyeng/status/2131890460268388589

## What changed and why

A new Halo environment, `mast_planning` (`ranplan/halo_env.py`), teaches a model to plan 5G masts on a ray-traced
university campus. The model reads a planning brief, tests layouts with a `simulate` tool (six runs) and submits
one with `submit`. The reward is the demand satisfied under a link budget over ray-traced paths, placed between a random plan
(0) and a reference optimiser (1), and a plan that breaks a client restriction scores 0. Gemma 4 26B-A4B is trained
on it with LoRA and reasoning off, in two stages. The first is Halo's SFT on episodes of a search teacher
(`ranplan/expert.py`), which simulates the best plan of each of six sets of sites and submits the best one. The
second is Halo's async GRPO on the environment's reward, started from the merged supervised model. The stages'
adapters are folded into one LoRA adapter on the original model (`ranplan/combine_adapters.py`); the checkpoint is
that adapter merged into the base. A second route with more supervised data reaches the same held-out score. In a
three-arm experiment White Circle's policies replace the scenario's own record as the reward's check of the
client's restrictions (`ranplan/whitecircle_check.py`), and the model that arm trains lies between two runs
that use the record.
Scenario generation, classical baselines, a search that starts from the model's plans (`ranplan/warm_start.py`),
the eval command, a general check for regressions and the launchers are in `ranplan/`.

## Result

Normalised plan score on 200 held-out scenarios: 0.5863 for the base model, 0.8378 for the reported adapter. Each
is the mean of three evals with seeds 0, 1 and 2, and one eval runs both splits, 600 episodes each: 200 scenarios, 3 episodes each,
reasoning off, temperature 1.0, top_p 1.0, at most 1024 tokens a turn, 6 simulator runs, restrictions enforced.
The adapter is the sum of supervised run `gemma4-sft-v2`, step 733, and GRPO runs `gemma4-sft2-grpo-v1`, step
24, and `gemma4-sft2-grpo-v2`, step 36, trained on H200.

- heldout, mean of the three seeds: 0.5863 to 0.8378. Seeds 0, 1 and 2: 0.5968 to 0.8370, 0.5879 to 0.8402 and
  0.5742 to 0.8362.
- novel sites, mean of the three seeds: 0.5787 to 0.8276. Seeds 0, 1 and 2: 0.5782 to 0.8313, 0.5844 to 0.8265
  and 0.5735 to 0.8250.
- fresh scenarios, 200 from an unused random stream made after the model was fixed, seed 0: 0.5778 to 0.8404.

The manifest also holds the adapter served beside the base by vLLM with eval seed 0 (0.8382 held-out), and
27 points from evals without a seed: the reported adapter (0.8344 held-out, 0.8253 novel sites), each training
stage, a repeat of the 24-step GRPO stage with another training seed, all three arms of the restriction
experiment, the second route, the first teacher, GRPO from the base model and two sampling temperatures.

The summaries behind these numbers are in `competition/artifacts/`.

## How to reproduce

The fine-tuning run, `run.command`, is the first GRPO run: 24 steps from the published supervised model, with
Halo's vLLM server serving that model on the second GPU (the manifest's `notes` hold its launch line). It took
92 minutes on two H200.

```bash
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('zerocopyeng/mast-planning-scenarios', 'train.jsonl', repo_type='dataset', local_dir='data/scenarios')" && CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 ranplan/train.py ranplan/configs/gemma4-26b-a4b-mast-planning-lora.yaml --model_name_or_path=zerocopyeng/gemma-4-26b-a4b-mast-planning-sft --rollout_server_url=http://localhost:8000 --output_dir=/tmp/mast-planning-grpo --max_steps=24 --learning_rate=1e-5 --lr_scheduler_type=constant_with_warmup --warmup_steps=3 --save_steps=4 --eval_steps=12 --save_total_limit=10
```

The supervised stage, the 36-step continuation and the fold into one adapter are in `notes` and in the writeup.
The eval, `finetune.eval_command`, scores the model a vLLM server is serving, once for the base model and once
for the trained one, `zerocopyeng/gemma-4-26b-a4b-mast-planning-merged`:

```bash
VLLM_SERVER_URL=http://localhost:8000 python ranplan/evaluate.py --model mast-planning --seed 0 --data zerocopyeng/mast-planning-scenarios --training_config ranplan/configs/gemma4-26b-a4b-mast-planning-lora.yaml --out /tmp/mast-planning-eval
```

Both run in Halo's image with the checkout at `/workspace` and need no token: the scenarios, the ray paths and
the supervised model are public. The eval takes 15 minutes for both eval splits on one H200.

## What it builds on

- `google/gemma-4-26B-A4B-it`, the base model.
- NVIDIA Aerial Omniverse Digital Twin, used once to trace the ray paths of the campus model.
- `openai/gsm8k` and `cais/mmlu`, the questions of the general check.
- vLLM, through Halo's vLLM image.

## Limits

One training seed for each run, except the 24-step GRPO stage, which ran twice: 0.8134 and 0.7966 on held-out.
Over 1,200 eval episodes each, 13 and 31 plans break a restriction in those two runs, which check with the
scenario's record, 22 with White Circle and 31 with no check, from 61 before. So at 24 steps the restriction
experiment does not separate its arms in the evals. Continued to 48 steps with one run per arm, the unchecked arm
breaks a restriction in 21 of 600 held-out episodes, against 5 of 600 for the record arm at 60 steps. The
reported model still breaks a restriction in 5 of the
3,600 episodes of its three seeded evals. A greedy search with 60 simulator runs scores 0.908, above the model.
On the general check (`ranplan/general_check.py`) the reported model matches base with
thinking off. With thinking on, both often reason to the 2,048-token cap and return no answer; the counts are in
the manifest's `limitations`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @RaulMalik, 2026-12-01
- I work alone. The commits authored as `volluto` are mine too: Claude Code made them on my laptop, under its
  local account name.
