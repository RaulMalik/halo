---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
tags:
  - lora
  - halo
  - grpo
  - tool-use
  - telecommunications
---

# Gemma 4 26B-A4B for mast planning, the adapter of every training run

Made for the White Circle Halo Competition, track `ft-gemma`. Team lead: @RaulMalik.

The model I report is
[zerocopyeng/gemma-4-26b-a4b-mast-planning](https://huggingface.co/zerocopyeng/gemma-4-26b-a4b-mast-planning).
This repository holds the LoRA adapter that each of my training runs saved, so every row of my results can be
rebuilt. Each adapter has rank 64 on the attention projections of the language model and was trained with Halo
1.3.0, with reasoning off.

| Folder | Run | Trained on top of | Held-out | Novel sites |
|---|---|---|---|---|
| `route1/1-sft` | Supervised, 16,000 teacher rows, 733 steps | the base model | 0.755 | 0.743 |
| `route1/2-grpo-24` | GRPO, 24 steps | the base with `route1/1-sft` merged | 0.813 | 0.792 |
| `route1/3-grpo-36` | GRPO, 36 steps | the base with both adapters above merged | 0.831 | 0.819 |
| `route1/2-grpo-24-seed1` | GRPO, 24 steps, a repeat of `route1/2-grpo-24` with training seed 1 | the base with `route1/1-sft` merged | 0.797 | 0.781 |
| `route2/1-sft` | Supervised, 40,000 teacher rows, 1,292 steps | the base model | 0.806 | 0.777 |
| `route2/2-grpo-36` | GRPO, 36 steps | the base with `route2/1-sft` merged | 0.831 | 0.810 |
| `restrictions/whitecircle-24` | GRPO, 24 steps, White Circle checks the client's rules | the base with `route1/1-sft` merged | 0.803 | 0.784 |
| `restrictions/unchecked-24` | GRPO, 24 steps, nothing checks the rules | the base with `route1/1-sft` merged | 0.793 | 0.788 |
| `restrictions/unchecked-24-then-24` | GRPO, 24 more steps, nothing checks the rules | the base with `route1/1-sft` and `restrictions/unchecked-24` merged | 0.805 | not run |
| `from-base/grpo-200` | GRPO, 200 steps | the base model | 0.700 | 0.717 |

The base model is `google/gemma-4-26B-A4B-it` at Hugging Face revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. A score
is
the normalised plan score of the merged result, where 0 is a random plan and 1 is my reference search, from
one eval of 600 episodes per split: 200 scenarios, 3 episodes each, temperature 1.0, six simulator runs, restrictions
enforced. The base model scores 0.582 and 0.576.

## Use

An adapter trained on top of a merged model applies to that merged model, and not to the base alone. Merge the
adapters of a route in order with Halo's `scripts/after_training/merge_peft_adapters.py --streaming`. Or fold
them into one adapter on the base, which is how the reported adapter was made from the three of `route1`:

```bash
python -m ranplan.combine_adapters --adapters route1/1-sft route1/2-grpo-24 route1/3-grpo-36 --out <folder>
```

Each `adapter_config.json` names the model its run loaded. For an adapter trained on a merged model, that is the
path the merged model had on my Modal Volume, or the repository it was copied to.

The code, the recipes and the eval command are in the competition repository,
[RaulMalik/halo](https://github.com/RaulMalik/halo), under `ranplan/`. `route1/2-grpo-24` is the arm of the
restriction experiment in which the scenario's own record checks the rules, and `route1/2-grpo-24-seed1` repeats
it. The repeat is not part of the reported adapter.
