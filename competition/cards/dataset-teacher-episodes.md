---
license: apache-2.0
language:
- en
pretty_name: Mast planning teacher episodes (DTU Ballerup campus)
tags:
- tool-use
- telecommunications
- halo
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
- config_name: route2
  data_files:
  - split: train
    path: route2/train.jsonl
---

# Mast planning teacher episodes

Made for the White Circle Halo Competition, track `ft-gemma`. Team lead: @RaulMalik.

These are the rows I train Gemma 4 26B-A4B on with Halo's SFT, before any reinforcement learning: episodes of a
search teacher on the mast-planning task of
[mast-planning-scenarios](https://huggingface.co/datasets/zerocopyeng/mast-planning-scenarios). The model
trained on them is
[zerocopyeng/gemma-4-26b-a4b-mast-planning](https://huggingface.co/zerocopyeng/gemma-4-26b-a4b-mast-planning),
and the code is in [RaulMalik/halo](https://github.com/RaulMalik/halo) under `ranplan/`.

## Rows

The `default` config is what the reported model was trained on: 16,000 rows from 8,000 training scenarios, two
per scenario:

- the whole episode: system prompt, brief, six `simulate` calls with the simulator's own reports, and a
  `submit` call that hands in the best of the six;
- the same episode cut after its first call.

| Column | What it holds |
|---|---|
| `prompt` | The conversation, as chat messages with tool calls |
| `tools` | The schemas of the two tools |
| `reasoning_effort` | The level the rollouts are rendered at |
| `seed`, `split` | The scenario the row comes from |
| `teacher_score` | The episode's grade: 0 is a random plan, 1 the reference optimiser |

## How it was made

Every row comes from `python -m ranplan.expert --scenarios <scenarios> --out <file>`. No language model wrote
any of it. For each scenario my reference search scores plans under the client's restrictions, and the teacher
takes the best plan of each of six different sets of sites, in random order, with angles and powers rounded
the way a planner writes them. No teacher plan breaks a restriction. The mean teacher score is 0.959.

No scenario of these rows is in the `heldout` or `novel` split that models are evaluated on.

## The second route

The `route2` config holds the 40,000 rows of my second training route, which reaches the same held-out score
with fewer GRPO steps. It has the same 8,000 whole episodes and 32,000 first-call rows, one for each of 32,000
training scenarios. Each of these opens with the teacher's best plan, where a first-call row of the `default`
config opens with whichever of the six plans the random order put first. They come from
`python -m ranplan.expert --rows first_call`.
