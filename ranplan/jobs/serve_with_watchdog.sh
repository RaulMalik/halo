#!/bin/bash
# Runs `vllm serve "$@"` and stops it once it has answered requests and then seen none for IDLE_MINUTES,
# so a rollout server does not bill on after its trainer has finished.
IDLE_MINUTES="${IDLE_MINUTES:-25}"
vllm serve "$@" &
pid=$!
last=""; idle=0
while kill -0 "$pid" 2>/dev/null; do
  sleep 60
  count=$(python3 -c "
import urllib.request
text = urllib.request.urlopen('http://localhost:8000/metrics', timeout=10).read().decode()
print(int(sum(float(line.rsplit(' ', 1)[1]) for line in text.splitlines() if line.startswith('vllm:request_success_total'))))
" 2>/dev/null)
  if [ -n "$count" ] && [ "$count" != "0" ] && [ "$count" = "$last" ]; then idle=$((idle + 1)); else idle=0; fi
  last="$count"
  if [ "$idle" -ge "$IDLE_MINUTES" ]; then
    echo "watchdog: no request for $IDLE_MINUTES minutes after $count served; stopping the server"
    kill "$pid"
    break
  fi
done
wait "$pid"
