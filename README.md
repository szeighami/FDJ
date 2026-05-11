# Featurized-Decomposition Join

This repository contains the code for the Featurized-Decomposition Join (FDJ)
algorithm. FDJ joins two tables under a natural-language join condition by
(1) discovering cheap features from a small training sample and
(2) creating a logical combination of the features to peform the join.
See the [paper](https://arxiv.org/abs/2512.05399) for details.


## Installation

Create a virtualenv and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your Azure OpenAI credentials as environment variables before running:

```bash
export AZURE_API_KEY="..."
export AZURE_API_BASE="https://<your-resource>.openai.azure.com/"
export AZURE_API_VERSION="2024-12-01-preview"
```


## How to Run

To run first load `base_conf.json`, which carries every non-dataset-specific
parameters (prompts, sampling sizes, thresholds, model names, etc.). For each new
experiment load that file, fill in the dataset-specific fields, and call
`join()` from `main.py`.

The dataset-specific fields you must set are:

| field                | meaning                                              |
|----------------------|------------------------------------------------------|
| `left_table_path`    | path to the left table CSV                           |
| `right_table_path`   | path to the right table CSV                          |
| `left_col_name`      | name of the column in left CSV with the join content |
| `right_col_name`     | name of the column in right CSV with the join content|
| `left_col_id`        | name of the id column in left CSV                    |
| `right_col_id`       | name of the id column in right CSV                   |
| `join_prompt`        | natural-language join question (see below)           |

`join_prompt` is the actual task. It can reference the column names via
`{left_column_name}` and `{right_column_name}` placeholders, e.g.:

```
"Is the person mentioned in {right_column_name} a cast or crew member "
"in the movie in the {left_column_name}?"
```

A typical experiment script then looks like:

```python
import json
from fdj import JoinConfing
from main import join, save_run_output

with open("base_conf.json") as f:
    cfg = json.load(f)

# dataset-specific
cfg["left_table_path"]  = "data/my_left.csv"
cfg["right_table_path"] = "data/my_right.csv"
cfg["left_col_name"]    = "left_text"
cfg["right_col_name"]   = "right_text"
cfg["left_col_id"]      = "left_id"
cfg["right_col_id"]     = "right_id"
cfg["join_prompt"]      = "Does {left_column_name} match {right_column_name}?"
cfg["exp_name"]         = "my_experiment"

join_config = JoinConfing.model_validate(cfg)
df_joined, df_pre_llm, *_ , models = join(join_config)
save_run_output("conf.json", join_config, df_joined, df_pre_llm, *_ , models)
```

`save_run_output` writes four artifacts next to the config:

- `<exp>_<ts>.json` — run statistics (token usage, cost, thresholds, CNF, rules)
- `<exp>_<ts>_config.json` — snapshot of the input config
- `<exp>_<ts>_joined.csv` — verified `(left_id, right_id)` matches (the final join)
- `<exp>_<ts>_pre_llm.csv` — pairs that passed the threshold filter and were sent to the LLM verifier

For a working end-to-end example on a small movie / actor dataset, see
`run_quickstart.py` in the repo root:

```bash
source .venv/bin/activate
python run_quickstart.py
```

That script loads `base_conf.json`, fills in the movie/actor fields, applies a
few quickstart-friendly overrides, and writes results to `quickstart/`. 


## Configurable Parameters in `base_conf.json`

Everything in `base_conf.json` is non-dataset-specific. To change defaults
for all your experiments, edit the values directly in `base_conf.json`. To
change them for a single experiment, override the field in your runner script
(as `run_quickstart.py` does). All LLM prompts are also in the config files but you don't need to change them.

### Top-level

| field                 | type    | default                | meaning                                                                       |
|-----------------------|---------|------------------------|-------------------------------------------------------------------------------|
| `model`               | string  | `azure/gpt-5.4-nano`   | extraction / join LLM (Yes/No verification + per-column feature extraction)  |
| `reasoning_model`     | string  | `azure/gpt-5.4`        | reasoning LLM (feature ideation, distance choice, rule refinement)            |
| `no_train_neg`        | int     | `1500`                 | size of negative training sample drawn from the cross product                 |
| `min_train_pos`       | int     | `250`                  | how many positives to find before sampling stops                              |
| `max_iter`            | int     | `4`                    | feature-discovery iterations                                                  |
| `max_cost`            | int     | `10`                   | early-stop cost threshold for the iteration loop                              |
| `random_seed`         | int     | `0`                    | seeds all sampling and LLM `seed=` parameters                                 |
| `verbose`             | bool    | `true`                 | when `true`, every method emits `[ClassName.method] stage` progress lines     |
| `delta`               | float   | `0.1`                  | failure probability for the threshold-selection bound                         |
| `target_recall`       | float   | `0.9`                  | recall guarantee the threshold selector targets                               |
| `use_percentile_conf` | bool    | `true`                 | rank confidences against the negative distribution before thresholding        |
| `use_cache`           | bool    | `true`                 | use `.llm_cache/` for previously seen LLM and embedding requests              |
| `save_to_cache`       | bool    | `true`                 | write fresh LLM responses into `.llm_cache/`                                  |
| `exp_name`            | string  | `null`                 | optional experiment name; if unset, derived from the config filename          |
| `max_budget`          | float   | `null`                 | spend cap in USD for the whole run; `null` = unlimited                        |
| `reset_cache`         | bool    | `false`                | when `true`, wipe `.llm_cache/*.json` (LLM responses) at the start of the run |

### `feature_extract_config`

The numeric knobs are:

| field                 | type | default | meaning                                                                |
|-----------------------|------|---------|------------------------------------------------------------------------|
| `no_pos_examples`     | int  | `2`     | positives passed as in-context examples in the *outer* feature ideation|
| `no_neg_examples`     | int  | `2`     | negatives in the outer ideation                                        |
| `no_pos_examples_l2`  | int  | `10`    | positives used in the *inner* iterative-refinement loop                |
| `no_neg_examples_l2`  | int  | `30`    | negatives in the inner loop                                            |

### Cost & cache controls

- `model` / `reasoning_model`: bigger model → better recall but higher cost. The
  extraction model is hit *per pair survivor*, so it dominates cost.
- `max_budget`: set this to the dollar cap you're willing to spend. `Budget`
  charges live as the API responds and raises `BudgetExceededError` when
  exceeded.
- `use_cache` / `save_to_cache` / `reset_cache`: caching lives in
  `.llm_cache/` (LLM responses as `<sha256>.json`, embeddings as
  `emb_<sha256>.npy`). Toggle these to control which calls are read from /
  written to disk.


## Citation

```bibtex
@article{zeighami2025fdj,
  title={Featurized-Decomposition Join: Low-Cost Semantic Joins with Guarantees},
  author={Zeighami, Sepanta and Shankar, Shreya and Parameswaran, Aditya},
  journal={arXiv preprint arXiv:2512.05399},
  year={2025}
}
```
