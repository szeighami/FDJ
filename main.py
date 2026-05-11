import sys
import os
import json
import shutil
from datetime import datetime
import pandas as pd
import api_keys
from fdj.utils.llm_utils import LLMModel, EmbeddingModel, Models, Budget, reset_llm_cache

from fdj import get_featurized_decomposition, infer_with_featurized_decomposition
from fdj import JoinConfing

def join(join_config):
    if join_config.reset_cache:
        if join_config.verbose:
            print("[join] resetting LLM cache", flush=True)
        reset_llm_cache()
    if join_config.verbose:
        print("[join] starting featurized-decomposition join", flush=True)
    budget = Budget(join_config.max_budget)
    models = Models(
        reasoning=LLMModel(join_config.reasoning_model, budget=budget, verbose=join_config.verbose),
        extraction=LLMModel(join_config.model, budget=budget, verbose=join_config.verbose),
        embedding=EmbeddingModel("azure", budget=budget, verbose=join_config.verbose),
        budget=budget,
    )
    all_featurizations, threshs, final_cnf, fd_stats, neg_perc_data = get_featurized_decomposition(join_config, models)
    df_joined, df_pre_llm = infer_with_featurized_decomposition(all_featurizations, final_cnf, threshs, join_config, models, neg_perc_data=neg_perc_data)

    return df_joined, df_pre_llm, all_featurizations, threshs, final_cnf, fd_stats, neg_perc_data, models

def save_run_output(conf_file, join_config, df_joined, df_pre_llm, all_featurizations, threshs, final_cnf, fd_stats, models):
    exp_name = join_config.exp_name if join_config.exp_name else os.path.splitext(os.path.basename(conf_file))[0]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{exp_name}_{timestamp}"

    output_dir = os.path.dirname(os.path.abspath(conf_file))
    os.makedirs(output_dir, exist_ok=True)

    usage = models.usage()
    reasoning = usage['reasoning']
    extraction = usage['extraction']
    embedding = usage['embedding']
    budget = usage['budget']

    stats = {
        "experiment": exp_name,
        "timestamp": timestamp,
        "config_file": conf_file,
        "llm_usage": {
            "reasoning": reasoning,
            "extraction": extraction,
            "embedding": embedding,
            "total_tokens": reasoning['total_tokens'] + extraction['total_tokens'] + embedding['total_tokens'],
            "total_cost": reasoning['total_cost'] + extraction['total_cost'] + embedding['total_cost'],
            "budget": budget,
        },
        "thresholds": {k: float(v) for k, v in threshs.items()},
        "cnf": final_cnf,
        "all_rules_dict": fd_stats["all_rules_dict"],
    }

    stats_path = os.path.join(output_dir, f"{base_name}.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2, default=str)

    config_copy_path = os.path.join(output_dir, f"{base_name}_config.json")
    shutil.copy2(conf_file, config_copy_path)

    joined_path = os.path.join(output_dir, f"{base_name}_joined.csv")
    df_joined[[join_config.left_col_id, join_config.right_col_id]].to_csv(joined_path, index=False)

    pre_llm_path = os.path.join(output_dir, f"{base_name}_pre_llm.csv")
    df_pre_llm[[join_config.left_col_id, join_config.right_col_id]].to_csv(pre_llm_path, index=False)

    if join_config.verbose:
        print(f"[save_run_output] stats -> {stats_path}", flush=True)
        print(f"[save_run_output] config -> {config_copy_path}", flush=True)
        print(f"[save_run_output] join -> {joined_path} ({len(df_joined)} rows)", flush=True)
        print(f"[save_run_output] pre-llm -> {pre_llm_path} ({len(df_pre_llm)} rows)", flush=True)

if __name__ == "__main__":

    if len(sys.argv) < 2:
        raise ValueError("Please provide the path to the config file as a command line argument.")
    conf_file = sys.argv[1]


    with open(conf_file, 'r') as f:
        join_config = JoinConfing.model_validate_json(f.read())
    df_joined, df_pre_llm, all_featurizations, threshs, final_cnf, fd_stats, neg_perc_data, models = join(join_config)
    save_run_output(conf_file, join_config, df_joined, df_pre_llm, all_featurizations, threshs, final_cnf, fd_stats, models)
