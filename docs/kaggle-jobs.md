# Kaggle jobs (Phase 7b.5 -> Phase 7)

The laptop only writes code and reads results. Everything that streams
data or trains runs on free Kaggle sessions, in the order below. Each job
is one notebook session: paste the bootstrap cell, then the job's cells.

Timings use the throughput measured in decision 002: 17,850 tokens/s on a
T4 at sequence length 2,048 with micro-batch 4.

## One-time setup

1. **HF token** (https://huggingface.co/settings/tokens): Create new token,
   type *Write* (fine-grained with *Write access to repositories* is
   enough). Copy it.
2. **Private dataset repo**: on huggingface.co -> New dataset -> name
   `corpus` -> **Private**. Your username makes it `<you>/corpus`.
3. **Kaggle secrets** (notebook -> Add-ons -> Secrets): you already have
   `GITHUB_TOKEN`. Add `HF_TOKEN` with the token from step 1, and attach
   both secrets to every notebook.

Use *Save & Run All* (Commit) so the session keeps running after you
close the tab and the last cell still commits the results.

## Bootstrap cell (top of every notebook)

```python
!git clone https://github.com/sirajcj7-eng/vibe-Ai.git
%cd vibe-Ai
!pip install -q -e . -r requirements.txt datasets huggingface_hub
import os
from kaggle_secrets import UserSecretsClient
secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
os.environ["GITHUB_TOKEN"] = secrets.get_secret("GITHUB_TOKEN")
```

## Job 1 - wikimedia diagnostic (CPU, about 1 h)

```python
!python scripts/diag_wikimedia.py --shards 2
!python scripts/kaggle_commit.py results -m "wikimedia diagnostic (7b.5)"
```

Writes `results/wikimedia-diag.json`: how much usable text each shard
holds and where, and an estimate of the total. If the estimate is below
the 0.70B tokens the mix asks for, the mix needs adjusting before Job 5.

## Job 2 - real tokenizer (CPU, about 1 h)

```python
!python scripts/build_tokenizer_sample.py --sample-mb 300
!python scripts/train_real_tokenizer.py --vocab-sizes 8192,16384,32768
!python scripts/kaggle_commit.py data/tokenizer results -m "real tokenizer candidates (7b.5)"
```

Prints a compression table per source and names a winner. The build uses
`data/tokenizer/commonpile-16384.json`; if another size wins, rename it
to that name (or pass `--tokenizer`). Re-do this job if the token files
are not in the repo.

## Job 3 - contamination blocklist (CPU, a few minutes)

```python
!python scripts/build_blocklist.py
!python scripts/kaggle_commit.py data/blocklist results -m "13-gram eval blocklist (7b.5)"
```

Blocks the splits we score: HellaSwag, ARC-Easy and SciQ validation and
test, the LAMBADA test set, all 67 BLiMP subsets and our prompts (about
20 MB). The cell ends with an error if any set failed to load - all six
must be covered. The report prints how many 13-grams each set
contributes: BLiMP and other short items give none, because they are
shorter than 13 words (a known limit of the method).

## Job 4 - pilot build (CPU, 1-3 h, never uploaded)

```python
!python scripts/build_corpus.py --pilot
!python scripts/verify_corpus.py --root data/corpus_pilot --scale 0.01
!python scripts/kaggle_commit.py results -m "pilot build report (7b.5)"
```

Builds 1% of every source (about 47.5M tokens) into `data/corpus_pilot`
and verifies it. `results/pilot-build-report.json` holds per-source
tokens, drop reasons and seconds per million tokens, which is how the
full build is planned. Look for: a source that fails, a source under
95% of its target, or any FAIL in the verify output.

## Jobs 5a-5c - full build (CPU only, several sessions)

Run the same notebook until it prints `Nothing to do`. Each session
uploads every source it finishes and skips uploaded sources next time; a
source that was mid-flight when the session ended simply restarts.

The driver builds the slowest sources first (from the pilot
measurements) and stops before starting a source that would not finish
in the session, so a session ends cleanly with everything it completed
already uploaded.

```python
!python scripts/build_corpus.py --pull --upload --hf-repo <you>/corpus
!python scripts/kaggle_commit.py results -m "corpus build progress (7b.5)"
```

A bad token or a missing repo stops the job in seconds, before any
streaming. The shards go to the private `<you>/corpus` dataset; nothing
large enters GitHub. Expected total: about 10-14 hours, roughly 2
sessions at the fixed driver rates (the pilot's raw rates were inflated
by the over-read that has since been removed).

## Job 6 - verify (CPU, downloads the corpus once)

```python
!python scripts/verify_corpus.py --pull --hf-repo <you>/corpus
!python scripts/kaggle_commit.py results -m "corpus verification (7b.5)"
```

Every check must PASS before training starts. The group shares should be
close to mix v1; if a group is short, a source ran out of data.

## Job 7 - 50M learning-rate sweep (GPU, about 1.5 h)

77 steps x 262,144 tokens = 20M tokens per learning rate, as decided in
doc 007. One seed: at 50M the learning-rate differences are far larger
than the tiny-model noise floor.

```python
!python scripts/pull_corpus.py --hf-repo <you>/corpus
!python scripts/run_ablation.py --name lr50m \
    --model-config configs/50m.yaml --data-dir data/corpus \
    --sweep lr=1e-3,2e-3,4e-3 --seeds 0 \
    --steps 77 --batch-size 4 --grad-accum 32 --seq-len 2048 \
    --warmup-steps 15 --precision fp16 --device cuda
!python scripts/kaggle_commit.py results -m "50M LR sweep (phase 7)"
```

Micro-batch 4 is the measured setting (5.6 GiB); a larger one may not fit
the T4's 14.6 GiB. The winner sets `--lr` in Job 8.

## Job 8 - 1B-token milestone run (GPU, 2 sessions of about 8 h)

3,815 steps x 262,144 tokens = 1.0B tokens, about 15.6 GPU-hours. The
schedule decays over the last 20%, so this is a complete, evaluable
run. Each session stops on purpose at a round step and uploads its
checkpoint.

First session:

```python
!python scripts/pull_corpus.py --hf-repo <you>/corpus
!python scripts/train.py --model-config configs/50m.yaml --data-dir data/corpus \
    --out runs/50m-1b --steps 3815 --stop-at 1908 \
    --batch-size 4 --grad-accum 32 --seq-len 2048 \
    --lr 2e-3 --warmup-steps 150 --decay-frac 0.2 \
    --precision fp16 --device cuda --eval-every 150 --eval-batches 20 --ckpt-every 150
!python - <<'PY'
from vibe import hfup
for name in ("last.pt", "metrics.jsonl"):
    hfup.upload_file(f"runs/50m-1b/{name}", "<you>/corpus", f"runs/50m-1b/{name}")
PY
!python scripts/kaggle_commit.py results -m "50m-1b progress (phase 7)"
```

Second session (restore, finish, evaluate, sample):

```python
!python scripts/pull_corpus.py --hf-repo <you>/corpus
!python - <<'PY'
from vibe import hfup
for name in ("last.pt", "metrics.jsonl"):
    hfup.download_file("<you>/corpus", f"runs/50m-1b/{name}", "runs/50m-1b")
PY
!python scripts/train.py --model-config configs/50m.yaml --data-dir data/corpus \
    --out runs/50m-1b --steps 3815 --resume \
    --batch-size 4 --grad-accum 32 --seq-len 2048 \
    --lr 2e-3 --warmup-steps 150 --decay-frac 0.2 \
    --precision fp16 --device cuda --eval-every 150 --eval-batches 20 --ckpt-every 150
!python scripts/evaluate.py --checkpoint runs/50m-1b/model_final.pt --data-dir data/corpus \
    --seq-len 2048 --batch-size 4 --device cuda --skip-baselines
!python scripts/generate.py --checkpoint runs/50m-1b/model_final.pt \
    --tokenizer data/tokenizer/commonpile-16384.json
!python scripts/kaggle_commit.py results -m "50m-1b milestone results (phase 7)"
```

`--skip-baselines` because fitting unigram/bigram counts on a 4.75B-token
training set needs tens of GB and hours; compare against baselines
fitted on a sample instead (to be decided when the run finishes).

## Job 9 - the 5B run

About 78 GPU-hours at the measured throughput. With Kaggle's usual
30 GPU-hours a week that is roughly three weeks, in sessions of about
1,900 steps. Decide before starting whether the 1B checkpoint continues
(a warmup-stable-decay schedule that has already decayed is not the right
starting point) or the 5B run starts fresh; the learning rate and the
session layout follow from the 1B results.

## Notes

- A session that ends mid-job leaves nothing broken: uploaded sources are
  skipped, a half-built source restarts, training resumes from the last
  uploaded checkpoint.
- `runs/`, `*.bin`, `data/corpus/` and `data/corpus_pilot/` are
  gitignored. GitHub gets the tokenizer, the blocklist, the reports and
  the metrics.
- Jobs 1-6 use no GPU quota.
