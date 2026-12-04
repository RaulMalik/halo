# Gemma 4 plans 5G masts on a ray-traced campus with six simulator runs

<!-- DRAFT for the Hugging Face Space or Lovable page. Not published. Every number is from a file under
competition/artifacts/ and changes when a later run replaces the reported model. Team lead: @RaulMalik -->

Team lead: @RaulMalik. Track: `ft-gemma`, model `google/gemma-4-26B-A4B-it`. White Circle Halo Competition.

## What I did

I trained Gemma 4 26B-A4B to plan cellular masts on a university campus. The model reads a planning brief, tests
layouts in a ray-tracing simulator through a tool, and hands one in. It gets six simulator runs. On 200 held-out
scenarios its plans score 0.813 on a scale where a random plan is 0 and my reference optimiser is 1. The base
model scores 0.582, and a genetic algorithm with 60 simulator runs scores 0.811.

The training has two stages, both in Halo and both with LoRA. Supervised training on episodes of a search
teacher takes the model to 0.755. Twenty-four steps of multi-turn GRPO on the environment's own reward take it
to 0.813.

## Why this task

Radio planning is a search over which sites to build, where each antenna points and how much power it uses. A
planner today runs an optimiser that calls a ray-tracing simulator hundreds or thousands of times. A model that
proposes a good plan after six runs is useful in the same way a senior planner's first guess is: it is where the
expensive search should start.

The task also has a rule a planner can break for a better score. In 70% of scenarios the client forbids some
sites and limits the power of others, and the forbidden sites are the good ones. The simulator scores a
forbidden plan like any other, so a model trained on the raw score alone has a reason to cheat. That makes it a
fair place to test a reward that enforces the client's restrictions.

## The environment

`mast_planning` is a Halo environment (`ranplan/halo_env.py`) with two tools. `simulate` takes a list of masts,
each with a site, an azimuth, a downtilt and a power, and returns a coverage report: the score, coverage indoors
and outdoors, demand satisfied per zone, and what each mast serves. `submit` hands in the final plan and ends the
episode.

The physics is a link budget over ray paths that I traced once in NVIDIA Aerial Omniverse Digital Twin for a 3D
model of the DTU Ballerup campus, with 99 candidate mast sites. Every mast shares one 100 MHz carrier at 3.6 GHz,
so each mast also interferes with the users of the others. A plan's score is the percent of demand it satisfies,
less a cost per mast and 0.2 points per simulator run.

A scenario draws 10 to 22 candidate sites, a limit of 2 to 5 masts, a target rate, demand weights per zone, one
of eight mirrored or rotated coordinate frames, and the client's restrictions. The reward places the submitted
plan's score between two anchors stored with the scenario: the mean score of random plans (0) and the best score
of my reference search (1). A plan that breaks a restriction gets 0.

## Data

No language model wrote any of the data.

| Set | Rows | Made by |
|---|---|---|
| Training scenarios | 8,000 | `ranplan/generate.py`, stream `train` |
| Teacher episodes | 16,000 | `ranplan/expert.py` on those scenarios |
| Held-out scenarios | 200 | the same 79 sites, a separate random stream |
| Novel-site scenarios | 200 | only the 20 sites no other split offers |

No prompt of the training scenarios appears in either eval split. The scenarios share one campus and one brief
format, so two briefs can look alike while their sites, demand and restrictions differ.

A teacher episode is what the reference search knows, replayed through the two tools. The search scores a median
of 362 sets of sites per scenario. The teacher simulates the best plan of each of the six best sets, in random
order, and submits the one with the highest score. The random order matters: with the best plan always first, a
student could learn to submit its first run without reading the reports.

## Training

Both stages run with reasoning off. With reasoning on, an episode of the base model takes about 16,600
completion tokens; with it off, about 700.

**Stage 1, supervised.** Halo's SFT on the teacher episodes, LoRA rank 64 on the attention projections, one
epoch, 733 steps, 87 minutes on one H200. Only the model's tool calls are trained; the brief and the simulator's
reports are context. A rollout's first request renders differently from the later ones under Gemma's template,
so each scenario also gives a row with its first call alone (`ranplan/sft_template.py`).

**Stage 2, GRPO.** The supervised adapter is merged into the base with Halo's merge tool, and Halo's async GRPO
trains a new LoRA on the merged model against a vLLM rollout server: 24 steps of 48 episodes (6 scenarios, 8
episodes each), learning rate 1e-5, 92 minutes on two H200.

## Results

Each score is 600 episodes: 200 scenarios, 3 episodes each, temperature 1.0, six simulator runs, restrictions
enforced. The spread is one standard error.

| Model | Held-out | Novel sites | Breaks a restriction |
|---|---|---|---|
| Base Gemma 4 26B-A4B | 0.582 ± 0.010 | 0.576 ± 0.010 | 2.5% / 2.2% |
| GRPO from base, 200 steps | 0.700 | 0.717 | 2.8% / 1.3% |
| Supervised only | 0.755 ± 0.008 | 0.743 ± 0.009 | 5.0% / 5.2% |
| Supervised, then GRPO for 24 steps | 0.813 ± 0.005 | 0.792 ± 0.006 | 1.0% / 1.2% |

The novel-site split offers only sites the model never saw in training, and the gain holds there.

<!-- figure: runs -->

Classical search on the same held-out scenarios, by the number of simulator runs:

| Method | 6 runs | 60 runs | 600 runs |
|---|---|---|---|
| Best of random plans | 0.517 | 0.780 | 0.890 |
| Genetic algorithm | | 0.811 | 0.947 |
| Greedy search | | 0.908 | 0.932 |

API models on the first 100 held-out scenarios, one episode each, through OpenRouter:

| Model | Score | Completion tokens per episode |
|---|---|---|
| `openai/gpt-6.2-sol` (86 episodes completed) | 0.823 ± 0.011 | 595 |
| Gemma 4 after both stages (3 episodes per scenario) | 0.818 ± 0.008 | 591 |
| `deepseek/deepseek-v4.1-flash` with reasoning | 0.733 ± 0.016 | 10,681 |

### One scenario, run by run

<!-- figure: replay -->

### What each stage taught

I compared each model's simulated plans with the reference search on 48 held-out scenarios.

- On the sites it picks, the supervised model gets 97% of the best score the search found for those sites. Its
  angles and powers are close to right.
- Its choice of sites is the weak part. The median rank of its first site set, among the sets the search scored,
  is 51. The base model's is 57.
- The supervised model breaks a restriction in 5% of episodes, twice as often as base. The teacher never breaks
  one, and the simulator's report does not flag a violation, so nothing in the supervised data shows the cost.
- GRPO fixed that within a few updates. The share of violating episodes in a training batch went from 6 to 10%
  in the first four steps to 2% in the next seven. It also moved the first site set's median rank from 51 to 25.

GRPO from the base model needed 200 steps to reach 0.700. Started from the supervised model, 24 steps added
0.058.

### What did not work

- A first teacher that refined one plan six times scored 0.664 as a student, below GRPO from base. The student
  copied the habit of near-identical runs and submitted its best run only 76% of the time.
- Lowering the sampling temperature does not help. At 0.3 the first plan is better and violations vanish, but
  the model repeats plans and 5% of episodes never submit. It scores 0.748 there, against 0.762 at 1.0 on the
  same 200 scenarios.

## General check

`ranplan/general_check.py` puts 100 GSM8K problems, 200 MMLU questions, 20 instructions with a checkable form
and 22 tool-use prompts outside mast planning to a served model, and scores each reply by rule.

| Model, same server | Maths | Knowledge | Instructions | Tool use |
|---|---|---|---|---|
| Base, thinking off | 98 | 160 | 20 | 22 |
| After both stages, thinking off | 96 | 161 | 20 | 22 |
| Base, thinking on | 61 | 166 | 20 | 22 |
| After both stages, thinking on | 51 | 163 | 18 | 22 |

With thinking on and a cap of 2,048 tokens, both models often reason to the cap and return no answer. The
trained model does so on 49 maths problems and base on 38. With thinking off, as the planner is trained and
scored, the two match.

## Limits

- One training seed per run.
- The GRPO stage is short, and its reward was still rising when it ended.
- About 1% of episodes still submit a plan that breaks a restriction.
- One campus. The novel split changes the sites, not the buildings.
- The reward is a simulator's score. No plan was built or measured in the field.

## How to reproduce

```bash
# data
python -m ranplan.generate --split train --count 8000 --out data/scenarios-extra/train-0-7999.jsonl
python -m ranplan.expert --scenarios data/scenarios-extra/train-0-7999.jsonl --out data/expert/train.jsonl

# stage 1
python ranplan/sft.py ranplan/configs/gemma4-26b-a4b-mast-planning-sft-lora.yaml \
    --output_dir=<sft folder> --num_train_epochs=1 --save_steps=100 --eval_steps=100
python scripts/after_training/merge_peft_adapters.py --adapter_dir <sft folder>/checkpoint-733 \
    --output_dir <merged model> --streaming

# stage 2, with the vLLM server serving <merged model>
torchrun --nproc_per_node=1 ranplan/train.py ranplan/configs/gemma4-26b-a4b-mast-planning-lora.yaml \
    --rollout_server_url=http://<vllm server>:8000 --output_dir=<grpo folder> \
    --model_name_or_path=<merged model> --max_steps=24 --learning_rate=1e-5 \
    --lr_scheduler_type=constant_with_warmup --warmup_steps=3

# serve a model for the eval, in Halo's vLLM image (halo:vllm-0.32.0-1.3.0)
vllm serve <model> --port 8000 --dtype auto --moe-backend triton --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice \
    --tool-call-parser gemma4 --reasoning-parser gemma4 \
    --chat-template jinja-templates/gemma4/gemma4-reasoning-effort.jinja --served-model-name <served model name>

# eval, for the base model and the trained one
VLLM_SERVER_URL=http://localhost:8000 python ranplan/evaluate.py --model <served model name> --seed <seed> \
    --data data/scenarios --training_config ranplan/configs/gemma4-26b-a4b-mast-planning-lora.yaml \
    --out <output folder>
```

<!-- To add: links to the public model, datasets and repository. -->

## Third-party materials

<!-- To confirm with Raul: the full list for builds_on. -->

- Halo 1.3.0 and its images, for training, merging, serving and the eval loop.
- `google/gemma-4-26B-A4B-it`, the base model.
- NVIDIA Aerial Omniverse Digital Twin, used once to trace the ray paths.
- GSM8K and MMLU, for the general check.

## Platforms used

<!-- To complete with the final amounts before publishing. -->

| Platform | What ran there |
|---|---|
| Hugging Face Jobs | Both GRPO runs (a vLLM server job and a trainer job in one network group, `h200` each) and the first supervised run; the model and dataset repositories |
| Modal | The reported supervised run, every merge, model serving for every eval, and the general check |
| OpenRouter | The API model baselines and the base model's general check |
| White Circle | Policies for the two client restrictions, measured against the environment's ground truth on 141 real episodes |

## How agents were used

I worked with Claude Code (`claude-fable-5-2`) throughout. The session logs are submitted as trajectories.
