# Project structure

```text
ICUFM/
├── configs/                 Experiment matrix and statistical input registry
├── data/
│   ├── eICU/                eICU builder
│   └── renmin/              Hospital event, outcome, and ventilation builders
├── dataset/                 Downstream loaders and tokenizers
├── ehrfm_pretrain/          Main partition-bound pretraining implementation
├── models/                  ICUFM, Transformer, GRU, MLP, and logistic regression
├── scripts/
│   ├── review/              Experiment runner, preparation, matching export, statistics
│   └── v3.0_public_split67736/  Shared public-cohort workflow
├── source_components/
│   └── mimic336/            Cross-release MIMIC patient matching and overlap filtering
├── tests/                   Main-workflow synthetic regression tests
├── utils/                   Embedding, prediction, bootstrap, and permutation utilities
├── docs/                    Input schemas, cohort definitions, and workflow guides
├── environment.yml
├── requirements.txt
├── requirements-lock.txt
├── main_finetune_renmin.py   Neural downstream entrypoint
├── main_classicml_renmin.py  Hospital MLP/LR entrypoint
├── renmin_more_time.py      Hospital patient partitions and nested label folds
└── verify_release.py        Source-inventory and syntax check
```

Begin with the [root README](../README.md), then use `scripts/review/run_experiment.py --list` to inspect valid experiment units. Configuration defaults are in `configs/experiment_plan.json`.

See [the matching handoff](MIMIC336_INTEGRATION.md) for cross-release patient matching and exclusion export. Hospital protocol identifiers and original Chinese clinical schema tokens remain stable interfaces, not names to translate. See [INPUT_FORMAT.md](INPUT_FORMAT.md), [CURRENT_COHORTS.md](CURRENT_COHORTS.md), and [CHINESE_SCHEMA.md](CHINESE_SCHEMA.md).
