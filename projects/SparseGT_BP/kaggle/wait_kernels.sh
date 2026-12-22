#!/bin/bash
# Poll Kaggle kernels every 5 min until none is queued or running.
# usage: kaggle/wait_kernels.sh <token file in ~/.kaggle>:<owner/slug> ...
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
export PYTHONNOUSERSITE=1 PYTHONPATH=$ROOT/.venv/lib/python3.12/site-packages
PY=$HOME/miniconda3/envs/face-liveness-active/bin/python
while true; do
  busy=0
  for kv in "$@"; do
    tok=${kv%%:*}; ref=${kv#*:}
    st=$(KAGGLE_API_TOKEN=$HOME/.kaggle/$tok $PY -m kaggle.cli kernels status "$ref" 2>&1 | grep -v outdated | tail -1)
    echo "$(date +%H:%M) $st"
    case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) ;; *) busy=1;; esac
  done
  [ $busy -eq 0 ] && break
  sleep 300
done
