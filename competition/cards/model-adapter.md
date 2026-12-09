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

Normalised plan score, where 0 is a random plan and 1 is my reference search. One eval runs both splits, 600
episodes each: 200 scenarios, 3 episodes each, reasoning off, temperature 1.0, six simulator runs, restrictions enforced. The
eval ran three times on each model, with seeds 0, 1 and 2.

| Split | Model | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|---|
| Held-out | `google/gemma-4-26B-A4B-it` | 0.597 | 0.588 | 0.574 | 0.586 |
| Held-out | This adapter, merged into the base | 0.837 | 0.840 | 0.836 | 0.838 |
| Novel sites | `google/gemma-4-26B-A4B-it` | 0.578 | 0.584 | 0.573 | 0.579 |
| Novel sites | This adapter, merged into the base | 0.831 | 0.826 | 0.825 | 0.828 |

The novel-site split offers only sites the model never saw in training. Over the 3,600 episodes of its three
evals the trained model breaks a client restriction 5 times, and the base model 72 times.

On 200 fresh scenarios, made from an unused random stream after the model was fixed, it scores 0.840 ± 0.005
with seed 0 and breaks no restriction. The base model scores 0.578 ± 0.014.

A classical search that starts from the model's six runs scores 0.918 after 30 simulator runs on the held-out
split, against 0.846 for the same search started by greedy.

On a general check outside mast planning, with reasoning off, the trained model answers 97 of 100 GSM8K
problems, 162 of 200 MMLU questions, 20 of 20 instructions and 22 of 22 tool-use prompts. The base model
answers 98, 160, 20 and 22.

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

The simplest way to run the model is
[zerocopyeng/gemma-4-26b-a4b-mast-planning-merged](https://huggingface.co/zerocopyeng/gemma-4-26b-a4b-mast-planning-merged),
this adapter merged into the base, which a server loads with no LoRA flags. Every score in the table above is
from those merged weights.

vLLM also serves the adapter beside the base. In Halo's vLLM image (`halo:vllm-0.32.0-1.3.0`), from a checkout
of the competition repository:

```bash
vllm serve google/gemma-4-26B-A4B-it --port 8000 --dtype auto --moe-backend triton \
    --enable-lora --max-lora-rank 256 \
    --lora-modules mast-planning=zerocopyeng/gemma-4-26b-a4b-mast-planning \
    --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja
```

A request for the model `mast-planning` then runs the adapter. Served this way on an H200, the adapter scores
0.838 on the held-out split and 0.834 on novel sites with seed 0, against 0.837 and 0.831 for the merged
weights. On an 80 GB H100 the server stops at startup: the base and the LoRA buffers leave 0.4 GiB for the
cache.

The eval command, in Halo's image with the checkout at `/workspace`:

```bash
VLLM_SERVER_URL=http://localhost:8000 python ranplan/evaluate.py --model mast-planning --seed 0 \
    --data zerocopyeng/mast-planning-scenarios \
    --training_config ranplan/configs/gemma4-26b-a4b-mast-planning-lora.yaml --out <output folder>
```

Run the model with reasoning off, as it was trained. The eval command does that through the recipe it reads.
To merge the adapter yourself, use Halo's `scripts/after_training/merge_peft_adapters.py --streaming` on the base
model at its Hugging Face revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`.

## Limits

- One campus and one brief format. The novel split changes the sites, not the buildings.
- A greedy search with 60 simulator runs scores 0.908, above the model. The model's plan is where a search
  should start.
- The reward is a simulator's score. No plan was built or measured in the field.
- With thinking on and a cap of 2,048 tokens, the model and the base often reason to the cap and return no
  answer.
