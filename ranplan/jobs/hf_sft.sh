#!/bin/bash
# One supervised run on Hugging Face Jobs: Halo's SFT on the teacher episodes, as a single job.
#
#   bash ranplan/jobs/hf_sft.sh <run name> <flavor> <timeout> "<trainer flags>"
#   bash ranplan/jobs/hf_sft.sh gemma4-sft-v1 h200 3h "--num_train_epochs=1"
#
# Run it from the repository root, logged in to Hugging Face (`hf auth login`) with a token that may run Jobs.
# It packs ranplan/, the teacher episodes and the chat templates of this checkout into the bucket, since a job
# runs the Halo 1.3.0 inside the image and not this checkout. Outputs land in the bucket under runs/<run name>/. BUCKET names the private bucket (<user>/halo-runs
# by default) and HF the `hf` command. WAIT=1 follows the job to its end.
set -u
cd "$(dirname "$0")/../.." || exit 1
HF="${HF:-hf}"
RUN="$1"; FLAVOR="$2"; TIMEOUT="$3"; EXTRA="${4:-}"
RECIPE=ranplan/configs/gemma4-26b-a4b-mast-planning-sft-lora.yaml
USER_NAME="$($HF auth whoami 2>/dev/null | sed -n 's/^user=//p' | head -1)"
[ -n "$USER_NAME" ] || [ -n "${BUCKET:-}" ] || { echo "not logged in to Hugging Face: run hf auth login, or set HF_TOKEN"; exit 1; }
BUCKET="${BUCKET:-$USER_NAME/halo-runs}"
OWNER="${BUCKET%%/*}"
ARCHIVE="$(mktemp -d)/ranplan-sft-src.tgz"

halo_image() { case "$1" in rtx-pro-6000*) echo public.ecr.aws/whitecircle/halo:blackwell-1.3.0;; *) echo public.ecr.aws/whitecircle/halo:hopper-1.3.0;; esac; }
job_status() { $HF jobs ps -a 2>&1 | grep "$1" | cut -f6; }

[ -s data/expert/train.jsonl ] || { echo "no teacher episodes: run python -m ranplan.expert first"; exit 1; }
COPYFILE_DISABLE=1 tar czf "$ARCHIVE" --exclude='__pycache__' --exclude='tests' --exclude='.DS_Store' ranplan data/expert jinja-templates/gemma4
$HF buckets cp "$ARCHIVE" "hf://buckets/$BUCKET/src/$(basename "$ARCHIVE")" >/dev/null 2>&1 || { echo "could not upload the package to $BUCKET"; exit 1; }
echo "uploaded the package at commit $(git rev-parse --short HEAD)$(git status --short | grep -q . && echo ' plus uncommitted changes')"

TRAIN='set -e; tar xzf /outputs/src/ranplan-sft-src.tgz -C /workspace; cd /workspace; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; python ranplan/sft.py '"$RECIPE"' --output_dir=/outputs/runs/'"$RUN"' '"$EXTRA"
JOB=$($HF jobs run --detach --quiet --name "$RUN" --flavor "$FLAVOR" --timeout "$TIMEOUT" \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v "hf://buckets/$BUCKET:/outputs" \
  "$(halo_image "$FLAVOR")" -- bash -lc "$TRAIN" 2>&1 | tail -1)
JOB="${JOB##*/}"
echo "job $JOB ($FLAVOR); follow it with: $HF jobs logs -f $OWNER/$JOB"
[ "${WAIT:-}" = "1" ] || exit 0

while case "$(job_status "$JOB")" in RUNNING|SCHEDULING|QUEUED|PENDING|"") true;; *) false;; esac; do sleep 30; done
echo "the job ended: $(job_status "$JOB")"
