#!/usr/bin/env bash
# One-shot setup + launch on a RunPod GPU pod (PyTorch template). Run from the project root:
#
#   cd /workspace/alphafold && bash scripts/runpod_setup.sh
#
# Then: `tmux attach -t train` to watch training (Ctrl-b d to detach), `tmux attach -t msa` for MSAs.
# Re-running the script is safe: data/MSAs are cached and training resumes from runs/<name>/checkpoint.pt.
#
# Knobs (environment variables):
#   CONFIG=medium   N_CHAINS=3000   MAX_LEN=400   STEPS=100000   RUN=medium   FETCH_MSAS=1
#   EXTRA_ARGS="--grad_ckpt --accum 4"   (passed through to train.py)
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-medium}
N_CHAINS=${N_CHAINS:-3000}
MAX_LEN=${MAX_LEN:-400}
STEPS=${STEPS:-100000}
RUN=${RUN:-$CONFIG}
FETCH_MSAS=${FETCH_MSAS:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}
WORKERS=${WORKERS:-$(( $(nproc) > 10 ? 8 : $(nproc) - 2 ))}

echo "== checking GPU"
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA GPU visible'; \
print('torch', torch.__version__, '|', torch.cuda.get_device_name(0), '|', \
round(torch.cuda.get_device_properties(0).total_memory / 2**30), 'GB')"

echo "== python packages"
python -c "import numpy" 2>/dev/null || pip install -q numpy
pip install -q certifi pytest
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux >/dev/null)

echo "== training data (PDB chains)"
if [ ! -f data/split.json ]; then
  python scripts/fetch_pdb.py --n "$N_CHAINS" --max_len "$MAX_LEN"
else
  echo "data/split.json exists, skipping download"
fi

echo "== tests"
python -m pytest -q

mkdir -p runs
if [ "$FETCH_MSAS" = "1" ] && ! tmux has-session -t msa 2>/dev/null; then
  echo "== MSAs: ColabFold MMseqs2 server, in tmux session 'msa' (sends sequences to api.colabfold.com)"
  tmux new-session -d -s msa \
    "python -u scripts/fetch_msa.py --max 1000000 --batch 16 2>&1 | tee -a runs/fetch_msa.log"
fi

if tmux has-session -t train 2>/dev/null; then
  echo "tmux session 'train' already running"
else
  echo "== training: config=$CONFIG workers=$WORKERS -> runs/$RUN (tmux session 'train')"
  tmux new-session -d -s train \
    "python -u train.py --config $CONFIG --msa_dir data/msas --bf16 --workers $WORKERS --steps $STEPS \
     --eval_every 1000 --n_eval 30 --resume auto --out runs/$RUN $EXTRA_ARGS 2>&1 | tee -a runs/$RUN.log"
fi
echo "done. watch with: tmux attach -t train"
