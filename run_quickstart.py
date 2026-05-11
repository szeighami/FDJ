"""Quickstart: run a Featurized-Decomposition Join on a small movie/actor sample.

Loads `base_conf.json`, fills in dataset-specific parameters, runs the join
end-to-end, and writes outputs next to the config. Expected runtime: a few
minutes, mostly waiting on Azure embedding/LLM calls.

Run from the project root:
    python run_quickstart.py
"""
import json
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)

import api_keys  # noqa: F401  -- sets Azure env vars

from fdj import JoinConfing
from main import join, save_run_output


def build_config():
    with open(os.path.join(PROJECT_ROOT, "base_conf.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Dataset-specific parameters.
    cfg["join_prompt"] = (
        "Is the person mentioned in {right_column_name} a cast or crew member "
        "in the movie in the {left_column_name}?"
    )
    cfg["left_table_path"] = "quickstart/data/movies.csv"
    cfg["right_table_path"] = "quickstart/data/actors.csv"
    cfg["left_col_name"] = "movie_wiki_content"
    cfg["right_col_name"] = "actor_wiki_content"
    cfg["left_col_id"] = "movie_id"
    cfg["right_col_id"] = "actor_id"

    # Optional overrides for this experiment.
    cfg["max_iter"] = 2
    cfg["min_train_pos"] = 25
    cfg["no_train_neg"] = 200
    cfg["target_recall"] = 0.75
    cfg["delta"] = 0.1
    cfg["verbose"] = True
    cfg["exp_name"] = "Movie_quickstart"
    cfg["max_budget"] = 15.0
    cfg["reset_cache"] = False

    cfg["feature_extract_config"]["no_pos_examples"] = 5
    cfg["feature_extract_config"]["no_neg_examples"] = 5
    cfg["feature_extract_config"]["no_pos_examples_l2"] = 10
    cfg["feature_extract_config"]["no_neg_examples_l2"] = 100

    return cfg


def main():
    cfg = build_config()
    conf_path = os.path.join("quickstart", "conf.json")
    with open(conf_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    print(f"Wrote config to {conf_path}")

    join_config = JoinConfing.model_validate(cfg)
    df_joined, df_pre_llm, all_featurizations, threshs, final_cnf, fd_stats, neg_perc_data, models = join(join_config)

    save_run_output(conf_path, join_config, df_joined, df_pre_llm,
                    all_featurizations, threshs, final_cnf, fd_stats, models)


if __name__ == "__main__":
    main()
