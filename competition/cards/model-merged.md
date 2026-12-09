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

Normalised plan score, where 0 is a random plan and 1 is my reference search. One eval runs both splits, 600
episodes each: 200 scenarios, 3 episodes each, reasoning off, temperature 1.0, six simulator runs, restrictions enforced. The
eval ran three times on each model, with seeds 0, 1 and 2.

| Split | Model | Seed 0 | Seed 1 | Seed 2 | Mean |
|---|---|---|---|---|---|
| Held-out | `google/gemma-4-26B-A4B-it` | 0.597 | 0.588 | 0.574 | 0.586 |
| Held-out | This model | 0.837 | 0.840 | 0.836 | 0.838 |
| Novel sites | `google/gemma-4-26B-A4B-it` | 0.578 | 0.584 | 0.573 | 0.579 |
| Novel sites | This model | 0.831 | 0.826 | 0.825 | 0.828 |

The novel-site split offers only sites the model never saw in training. Over the 3,600 episodes of its three
evals the trained model breaks a client restriction 5 times, and the base model 72 times.

On 200 fresh scenarios, made from an unused random stream after the model was fixed, it scores 0.840 ± 0.005
with seed 0 and breaks no restriction. The base model scores 0.578 ± 0.014.

A classical search that starts from the model's six runs scores 0.918 after 30 simulator runs on the held-out
split, against 0.846 for the same search started by greedy.

On a general check outside mast planning, with reasoning off, the trained model answers 97 of 100 GSM8K
problems, 162 of 200 MMLU questions, 20 of 20 instructions and 22 of 22 tool-use prompts. The base model
answers 98, 160, 20 and 22.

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

- One campus and one brief format. The novel split changes the sites, not the buildings.
- A greedy search with 60 simulator runs scores 0.908, above the model. The model's plan is where a search
  should start.
- The reward is a simulator's score. No plan was built or measured in the field.
- With thinking on and a cap of 2,048 tokens, the model and the base often reason to the cap and return no
  answer.
