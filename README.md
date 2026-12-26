# EVY AI

A 50M-parameter conversational LLM trained completely from scratch —
random initialization, no pretrained weights, no LLM APIs, openly
licensed data only (the Common Pile), CPU-first inference.
See `docs/SPEC.md` for the frozen design and `docs/road map revised.md`
for the phased plan.

## Status

- **Design (phases 0-5)**: done. Decision docs 001-008.
- **Proof of concept (phase 6)**: done. A 1.26M model trained 1500 steps
  beats the bigram baseline (1.73 vs 2.03 bits/byte); GQA and the LR
  plateau are confirmed; fp16 GPU training reproduces CPU. See
  `docs/decision/007-poc-ablations.md` and `results/`.
- **Real corpus (phase 7b)**: in progress. Sources registered, audited
  and pinned (`data/commonpile_plan.yaml`); filters, decontamination,
  corpus builder and verifier are implemented. The build runs on Kaggle:
  **`docs/kaggle-jobs.md`** is the step-by-step runbook (tokenizer ->
  blocklist -> pilot -> full build -> verify -> 50M LR sweep -> 1B run).

## Repository layout

- `src/vibe/` — model, tokenizer, data pipeline, training, corpus
  builder, decontamination, ablations, benchmarks
- `scripts/` — CLI entry points for every job
- `configs/` — frozen model configs (`tiny.yaml`, `50m.yaml`)
- `docs/decision/` — numbered design decisions with measured results
- `results/` — benchmark, ablation and eval outputs
- `tests/` — pytest suite for every module

## Development

```bash
pip install -e .
pytest            # the whole suite runs on CPU and needs no network
```

Training jobs run on free Kaggle GPUs; the laptop is used for coding,
data prep debugging and (later, phase 8) quantized inference only.
`scripts/kaggle_commit.py` pushes results from a Kaggle session back to
this repo without ever printing the token.

## Hard rules

From scratch (random init). No LLM APIs. No pretrained weights. 500M
parameter ceiling. CPU-first inference. Only legally usable data
(openly licensed, decontaminated against every eval set). Build in
public: the corpus recipe (manifest, pinned revisions, filters,
scripts) is public; the tokenized corpus itself stays private.

## License

See `LICENSE`.
