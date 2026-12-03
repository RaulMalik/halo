#!/bin/bash
# One GRPO run on Hugging Face Jobs: a vLLM rollout server and a trainer as two jobs in one network group.
#
#   bash ranplan/jobs/hf_grpo.sh <qwen|gemma> <run name> <server flavor> <trainer flavor> <timeout> "<trainer flags>"
#   bash ranplan/jobs/hf_grpo.sh gemma gemma4-main-v1 h200 h200 12h "--save_total_limit=10"
#
# Run it from the repository root, logged in to Hugging Face (`hf auth login`) with a token that may run Jobs.
# It packs ranplan/ and the scenario and ray-path data of this checkout into the bucket, since a job runs the
# Halo 1.3.0 inside the image and not this checkout. Outputs land in the bucket under runs/<run name>/.
# BUCKET names the private bucket (<user>/halo-runs by default) and HF the `hf` command.
# The server stops itself once it has served requests and then seen none for 25 minutes, so the command
# returns as soon as the trainer job is started. WAIT=1 follows the trainer to its end instead.
# BASE_MODEL starts the run from another checkpoint of the same family than the recipe's, for example the
# merged model of the supervised stage in a private repository: both jobs then read HF_TOKEN.
set -u
cd "$(dirname "$0")/../.." || exit 1
HF="${HF:-hf}"
MODEL_KEY="$1"; RUN="$2"; SFLAVOR="$3"; TFLAVOR="$4"; TIMEOUT="$5"; EXTRA="${6:-}"
USER_NAME="$($HF auth whoami 2>/dev/null | sed -n 's/^user=//p' | head -1)"
[ -n "$USER_NAME" ] || [ -n "${BUCKET:-}" ] || { echo "not logged in to Hugging Face: run hf auth login, or set HF_TOKEN"; exit 1; }
BUCKET="${BUCKET:-$USER_NAME/halo-runs}"
OWNER="${BUCKET%%/*}"
GROUP="ranplan-$RUN"
VLLM_IMAGE=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
ARCHIVE="$(mktemp -d)/ranplan-src.tgz"

halo_image() { case "$1" in rtx-pro-6000*) echo public.ecr.aws/whitecircle/halo:blackwell-1.3.0;; *) echo public.ecr.aws/whitecircle/halo:hopper-1.3.0;; esac; }
job_status() { $HF jobs ps -a 2>&1 | grep "$1" | cut -f6; }

# The flags docker-compose.vllm.yml passes, with each recipe's parsers and chat template.
COMMON="--port 8000 --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype auto --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice"
case "$MODEL_KEY" in
  qwen)  MODEL=Qwen/Qwen3-4B-Instruct-2507; RECIPE=ranplan/configs/qwen3-4b-mast-planning-lora.yaml; SERVE="--tool-call-parser hermes";;
  gemma) MODEL=google/gemma-4-26B-A4B-it; RECIPE=ranplan/configs/gemma4-26b-a4b-mast-planning-lora.yaml
         SERVE="--tool-call-parser gemma4 --reasoning-parser gemma4 --chat-template /outputs/src/gemma4-reasoning-effort.jinja";;
  *) echo "the first argument is qwen or gemma, got $MODEL_KEY"; exit 1;;
esac
SECRETS=""
if [ -n "${BASE_MODEL:-}" ]; then
  MODEL="$BASE_MODEL"; EXTRA="--model_name_or_path=$BASE_MODEL $EXTRA"; SECRETS="--secrets HF_TOKEN"
fi

COPYFILE_DISABLE=1 tar czf "$ARCHIVE" --exclude='__pycache__' --exclude='tests' --exclude='.DS_Store' ranplan data/scenarios data/ballerup-free
for file in "$ARCHIVE" jinja-templates/gemma4/gemma4-reasoning-effort.jinja ranplan/jobs/serve_with_watchdog.sh; do
  $HF buckets cp "$file" "hf://buckets/$BUCKET/src/$(basename "$file")" >/dev/null 2>&1 || { echo "could not upload $file to $BUCKET"; exit 1; }
done
echo "uploaded the package at commit $(git rev-parse --short HEAD)$(git status --short | grep -q . && echo ' plus uncommitted changes')"

# shellcheck disable=SC2086
SERVER=$($HF jobs run --detach --quiet --name "$RUN-vllm" --flavor "$SFLAVOR" --timeout "$TIMEOUT" --network-group "$GROUP" --network-alias vllm $SECRETS \
  -e VLLM_SERVER_DEV_MODE=1 -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -v "hf://buckets/$BUCKET:/outputs" \
  "$VLLM_IMAGE" -- bash /outputs/src/serve_with_watchdog.sh "$MODEL" $COMMON --weight-transfer-config '{"backend":"nccl"}' $SERVE 2>&1 | tail -1)
SERVER="${SERVER##*/}"
echo "server job $SERVER ($SFLAVOR)"

ready=""
for _ in $(seq 1 160); do
  if $HF jobs logs "$OWNER/$SERVER" 2>&1 | tail -300 | grep -q "Application startup complete"; then ready=yes; break; fi
  case "$(job_status "$SERVER")" in ERROR|COMPLETED|CANCELED|DELETED) echo "the server job ended early"; $HF jobs logs "$OWNER/$SERVER" 2>&1 | tail -30; exit 1;; esac
  sleep 15
done
[ -n "$ready" ] || { echo "the server did not come up; cancelling it"; $HF jobs cancel "$OWNER/$SERVER" >/dev/null 2>&1; exit 1; }

TRAIN='set -e; tar xzf /outputs/src/ranplan-src.tgz -C /workspace; cd /workspace; torchrun --nproc_per_node=1 ranplan/train.py '"$RECIPE"' --rollout_server_url="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000" --output_dir=/outputs/runs/'"$RUN"' '"$EXTRA"
# shellcheck disable=SC2086
TRAINER=$($HF jobs run --detach --quiet --name "$RUN-trainer" --flavor "$TFLAVOR" --timeout "$TIMEOUT" --network-group "$GROUP" $SECRETS \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket \
  -v "hf://buckets/$BUCKET:/outputs" "$(halo_image "$TFLAVOR")" -- bash -lc "$TRAIN" 2>&1 | tail -1)
TRAINER="${TRAINER##*/}"
echo "trainer job $TRAINER ($TFLAVOR); follow it with: $HF jobs logs -f $OWNER/$TRAINER"
[ "${WAIT:-}" = "1" ] || exit 0

while case "$(job_status "$TRAINER")" in RUNNING|SCHEDULING|QUEUED|PENDING|"") true;; *) false;; esac; do sleep 30; done
echo "the trainer job ended: $(job_status "$TRAINER")"
$HF jobs cancel "$OWNER/$SERVER" >/dev/null 2>&1
