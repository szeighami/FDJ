import pandas as pd
from fdj.utils.llm_utils import get_bool_log_probs_batch

from pydantic import BaseModel


class FeatureExtractionConfing(BaseModel):
    feature_extract_sys_prompt: str
    feature_extract_prompt_discuss_join_condition: str
    feature_extract_prompt_get_all_logical_features: str
    feature_extract_prompt_get_detailed_logical_feature: str
    feature_extract_prompt_get_extract_operation: str
    feature_extract_prompt_get_extract_operation_col2: str
    positive_example_template: str
    negative_example_template: str
    extract_prompt: str
    extract_sys_prompt: str
    no_pos_examples: int
    no_neg_examples: int
    no_pos_examples_l2: int
    no_neg_examples_l2: int

class JoinConfing(BaseModel):
    delta: float
    target_recall: float
    left_col_name: str
    right_col_name: str
    left_col_id: str
    right_col_id: str
    model: str
    reasoning_model: str
    join_prompt: str
    join_prompt_with_val: str
    no_train_neg: int
    min_train_pos: int
    random_seed: int
    left_table_path: str
    right_table_path: str
    feature_extract_config: FeatureExtractionConfing
    verbose: bool
    max_iter: int = 8
    max_cost: int = 10
    use_percentile_conf: bool = False
    use_cache: bool = True
    save_to_cache: bool = True
    exp_name: str | None = None
    max_budget: float | None = None
    reset_cache: bool = False

def llm_join(df_left, df_right, join_conf, extraction_model, batch_size=50, pair_indexes_to_join=None):
    if pair_indexes_to_join is None:
        pair_indexes_to_join = [
            (i, j)
            for i in df_left.index
            for j in df_right.index
        ]

    messages = []
    for i, j in pair_indexes_to_join:
        right_col = df_right.loc[j, join_conf.right_col_name]
        left_col = df_left.loc[i, join_conf.left_col_name]
        prompt = join_conf.join_prompt.format(left_column_name=join_conf.left_col_name, right_column_name=join_conf.right_col_name)
        prompt_with_val = join_conf.join_prompt_with_val.format(join_prompt=prompt, left_column_name=join_conf.left_col_name, left_column_val=left_col, right_column_name=join_conf.right_col_name, right_column_val=right_col)
        messages.append(
                            [{"role": "system", "content": "You are a helpful assistant."},
                            {"role": "user", "content": prompt_with_val}]
                        )

    responses = extraction_model.forward(messages=messages, logprobs=True, top_logprobs=5, batch_size=batch_size)
    ress, probs = get_bool_log_probs_batch(responses)
    anss = []
    for i in range(len(pair_indexes_to_join)):
        indx_i, indx_j = pair_indexes_to_join[i]
        res = ress[i]
        prob = probs[i]
        anss.append({join_conf.left_col_id:indx_i, join_conf.right_col_id:indx_j, 'res':res, 'prob':prob})

    return pd.DataFrame(anss)
