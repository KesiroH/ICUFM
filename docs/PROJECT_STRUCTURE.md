# Project structure

```text
EHRFM/
├── configs/                 Experiment matrix and statistical input registry
├── data/
│   ├── eICU/                eICU builder
│   └── renmin/              Hospital event, outcome, and ventilation builders
├── dataset/                 Downstream loaders and tokenizers
├── ehrfm_pretrain/          Main partition-bound pretraining implementation
├── models/                  EHRFM, Transformer, GRU, MLP, and logistic regression
├── scripts/
│   ├── review/              Experiment runner, preparation, matching export, statistics
│   └── v3.0_public_split67736/  Shared public-cohort workflow
├── source_components/
│   └── mimic336/            Separate matching/filter/cache/pretraining implementation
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

The two pretraining implementations have different partition/cache contracts; see [the matching handoff](MIMIC336_INTEGRATION.md). Hospital protocol identifiers and original Chinese clinical schema tokens remain stable interfaces, not names to translate. See [INPUT_FORMAT.md](INPUT_FORMAT.md), [CURRENT_COHORTS.md](CURRENT_COHORTS.md), and [CHINESE_SCHEMA.md](CHINESE_SCHEMA.md).
