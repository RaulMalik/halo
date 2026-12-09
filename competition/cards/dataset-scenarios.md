---
license: apache-2.0
language:
- en
pretty_name: Mast planning scenarios (DTU Ballerup campus)
tags:
- reinforcement-learning
- tool-use
- telecommunications
- halo
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: heldout
    path: heldout.jsonl
  - split: novel
    path: novel.jsonl
  - split: fresh
    path: fresh.jsonl
---

# Mast planning scenarios

Made for the White Circle Halo Competition, track `ft-gemma`. Team lead: @RaulMalik.

These are the tasks I train and evaluate a planning agent on with Halo's multi-turn GRPO. Each row is a
radio-planning brief for the DTU Ballerup campus, and the agent has to decide which candidate masts to build and
how to aim and power each one. The model trained on them is
[zerocopyeng/gemma-4-26b-a4b-mast-planning](https://huggingface.co/zerocopyeng/gemma-4-26b-a4b-mast-planning),
and the code is in [RaulMalik/halo](https://github.com/RaulMalik/halo) under `ranplan/`.

## Rows

| Column | What it holds |
|---|---|
| `prompt` | The brief the agent reads: scoring rule, limits, client restrictions, demand zones, candidate sites |
| `scenario` | The same task as JSON, which the environment uses to simulate and grade plans |
| `split` | `train`, `heldout`, `novel` or `fresh` |
| `seed` | The generator seed of the row |

## Splits

| Split | Rows | Sites on offer |
|---|---|---|
| `train` | 2,000 | Drawn from 79 of the 99 candidate sites |
| `heldout` | 200 | The same 79 sites, from a separate random stream |
| `novel` | 200 | Only the 20 sites that `train` and `heldout` never offer |
| `fresh` | 200 | The same 79 sites, from a random stream nothing else uses |

No prompt appears in more than one split.

`supervised/train-0-7999.jsonl` holds 8,000 training scenarios: the 2,000 of `train` and 6,000 more from the
same random stream (seeds 2000 to 7999). The teacher episodes in
[mast-planning-teacher-episodes](https://huggingface.co/datasets/zerocopyeng/mast-planning-teacher-episodes)
were built from them. None of their prompts is in `heldout` or `novel`.

`supervised/train-8000-31999.jsonl` holds 24,000 more training scenarios from the same stream (seeds 8000 to
31999). Only the second training route uses them, for rows that hold a first call alone. None of their prompts
is in `heldout` or `novel` either.

The eval command reads `heldout` and `novel`. GRPO trains on `train`, and never on the other two.

I made `fresh` on December 5, after the model and every number from `heldout` and `novel` were fixed, and ran one
eval on it. It holds seeds 0 to 199 of the `fresh` stream. More scenarios nobody has seen come from
`python -m ranplan.generate --split fresh --count 200 --first-seed 200 --out <file>`, with any first seed from
200 up.

## How it was made

Every row comes from `python -m ranplan.generate --split <split> --count <n>`. No language model wrote
any of it. The generator draws the candidate sites, the mast limit, the target rate, the demand weights,
a mirrored or rotated coordinate frame and the client restrictions, then runs my classical optimiser to
store two anchors per task: the mean score of random plans and the best score the optimiser reaches.
An agent's plan is graded between those two.

The physics behind the grades is a link budget over ray paths that I traced once in NVIDIA Aerial
Omniverse Digital Twin for a 3D model of the campus that I built.
