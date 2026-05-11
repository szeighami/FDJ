from tqdm import tqdm
import json
import numpy as np
import re
import pandas as pd

def get_example_str(df_example_pos, df_example_neg, join_config):
    left_column_name =  join_config.left_col_name
    right_column_name =  join_config.right_col_name

    example_str = ""
    example_number = 1
    for _, r in df_example_pos.iterrows():
        example_str += join_config.feature_extract_config.positive_example_template.format(left_column_name = left_column_name, 
                                                                                            right_column_name=right_column_name, 
                                                                                            left_column_val=r[left_column_name],
                                                                                            right_column_val=r[right_column_name],
                                                                                            ex_number=example_number
                                                                                            )
        example_number += 1

    for _, r in df_example_neg.iterrows():
        example_str += join_config.feature_extract_config.negative_example_template.format(left_column_name = left_column_name, 
                                                                                            right_column_name=right_column_name, 
                                                                                            left_column_val=r[left_column_name],
                                                                                            right_column_val=r[right_column_name],
                                                                                            ex_number=example_number
                                                                                            )
        example_number += 1

    return example_str



def apply_llm_operation_to_get_feature(operation, column_name, values, join_config, extraction_model):
    messages = []
    for col_val in values:
        prompt = join_config.feature_extract_config.extract_prompt.format(column_name=column_name,
                                                                            col_val=col_val,
                                                                            operation=operation['instruction'],
                                                                            output_type=operation['output_format']
                                                                        )

        sys_prompt = join_config.feature_extract_config.extract_sys_prompt.format(column_name=column_name)
        messages.append(
                            [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": prompt}
                            ]

                        )

    all_responses = extraction_model.forward(messages=messages, batch_size=50, seed=join_config.random_seed, timeout=15, response_format={"type": "json_object"})
    disable_progress_bar = len(values) == 1 or not join_config.verbose
    outputs = []
    nan_count = 0
    for col_val, response in tqdm(zip(values, all_responses), disable=disable_progress_bar):
        if not hasattr(response, 'choices'):
            outputs.append('NAN')
            nan_count += 1
            continue

        answer= response.choices[0].message.content
        try:
            answer_dict = json.loads(answer)
        except Exception:
            outputs.append('NAN')
            nan_count += 1
            continue

        outputs.append(answer_dict['output'])
    if join_config.verbose and nan_count:
        print(f"[apply_llm_operation_to_get_feature] {nan_count}/{len(values)} responses unparseable, treated as NAN", flush=True)
    return outputs


def walkthrough_examples(join_config, extract_message, reasoning_model):
    if join_config.verbose:
        print("[walkthrough_examples] discussing join condition", flush=True)
    prompt = join_config.feature_extract_config.feature_extract_prompt_discuss_join_condition
    extract_message.append({"role": "user", "content": prompt})
    try:
        responses = reasoning_model.forward(messages=[extract_message], batch_size=1, seed=0)
    except Exception as e:
        if join_config.verbose:
            print(f"[walkthrough_examples] error: {type(e).__name__}", flush=True)
        return None

    extract_message.append(responses[0].choices[0].message)
    return extract_message


def get_featurization_descriptions(join_config, extract_message, reasoning_model, prev_rules=None, max_rules=None):
    if join_config.verbose:
        print("[get_featurization_descriptions] generating feature descriptions", flush=True)
    additional_instructions = ""
    if prev_rules:
        additional_instructions += prev_rules
    if max_rules is not None:
        additional_instructions += f"\nGenerate at most {max_rules} new features."
    prompt = join_config.feature_extract_config.feature_extract_prompt_get_all_logical_features.replace("{additional_instructions}", additional_instructions)
    extract_message.append({"role": "user", "content": prompt})
    max_tries = 3
    success = False
    for _ in range(max_tries):
        try:
            responses = reasoning_model.forward(messages=[extract_message], batch_size=1, seed=0, response_format={"type": "json_object"})
            ordered_rules = responses[0].choices[0].message.content
        except Exception as e:
            if join_config.verbose:
                print(f"[get_featurization_descriptions] error: {type(e).__name__}", flush=True)
        try:
            ordered_rules = json.loads(ordered_rules)
        except json.JSONDecodeError:
            if join_config.verbose:
                print("[get_featurization_descriptions] JSON parse failed, retrying", flush=True)
        success = True
    if not success:
        return None

    extract_message.append(responses[0].choices[0].message)
    messages = [{"role": "user", "content": prompt}, responses[0].choices[0].message]
    return ordered_rules, messages

def get_feature_instructions(join_config, curr_rule_messages, feature_type_messages, col_name, reasoning_model, prev_feature=None, other_col=None):
    if join_config.verbose:
        print(f"[get_feature_instructions] designing extract op for {col_name}", flush=True)
    if prev_feature is not None:
        prompt = join_config.feature_extract_config.feature_extract_prompt_get_extract_operation_col2.format(column_name1=col_name, column_name2=other_col,other_col_ops=f"task description: {prev_feature['task_description']}, output format:{prev_feature['task_description']}" )
        curr_rule_messages = curr_rule_messages+feature_type_messages
    else:
        prompt = join_config.feature_extract_config.feature_extract_prompt_get_extract_operation.format(column_name=col_name)
        curr_rule_messages = curr_rule_messages+feature_type_messages


    curr_rule_messages.append({"role": "user", "content": prompt})
    max_try = 3
    failed = True
    for _ in range(max_try):
        try:
            responses = reasoning_model.forward(messages=[curr_rule_messages], batch_size=1, seed=0, response_format={"type": "json_object"})
            features_overview = responses[0].choices[0].message.content
        except Exception as e:
            if join_config.verbose:
                print(f"[get_feature_instructions] error: {type(e).__name__}", flush=True)
            continue

        try:
            features_overview = features_overview.replace('True', 'true').replace('False', 'false')
            features_overview = json.loads(features_overview)
            failed=False
            break
        except json.JSONDecodeError:
            if join_config.verbose:
                print("[get_feature_instructions] JSON parse failed, retrying", flush=True)
    if failed:
        return None

    messages = [{"role": "user", "content": prompt}, responses[0].choices[0].message]

    return features_overview, messages



def get_detailed_logical_feature(join_config, extract_message, info, reasoning_model):
    if join_config.verbose:
        print("[get_detailed_logical_feature] designing per-column features", flush=True)
    prompt = join_config.feature_extract_config.feature_extract_prompt_get_detailed_logical_feature.format(rule=info, left_column_name=join_config.left_col_name, right_column_name=join_config.right_col_name)
    extract_message.append({"role": "user", "content": prompt})
    try:
        responses = reasoning_model.forward(messages=[extract_message], batch_size=1, seed=0, response_format={"type": "json_object"})
        features_overview = responses[0].choices[0].message.content
    except Exception as e:
        if join_config.verbose:
            print(f"[get_detailed_logical_feature] error: {type(e).__name__}", flush=True)
        return None

    try:
        features_overview = json.loads(features_overview)
    except json.JSONDecodeError:
        if join_config.verbose:
            print("[get_detailed_logical_feature] JSON parse failed", flush=True)
        return None

    extract_message.append(responses[0].choices[0].message)
    messages = [{"role": "user", "content": prompt}, responses[0].choices[0].message]
    return features_overview, messages

        

def get_feature_extractors(join_config, curr_rule_messages, df_train, features_overview, features_overview_messages, models, cols_to_consider = None, description=None, feature_id=None):
    if cols_to_consider is None:
        cols_to_consider = [join_config.left_col_name, join_config.right_col_name]

    ops = {}
    prev_col=None
    prev_feature=None
    for col in cols_to_consider:
        feature_instructions, feature_instruct_messages = get_feature_instructions(join_config, curr_rule_messages, [], col, models.reasoning, prev_feature, prev_col)
        ops[f"operation_for_{col}"] = {}
        ops[f"operation_for_{col}"]['instruction'] = feature_instructions['task_description']
        ops[f"operation_for_{col}"]['output_format'] = feature_instructions['output_format']
        prev_col=col
        prev_feature=feature_instructions


    if description is not None:
        ops['description'] = description
        ops['dist_function_name'] = 'semantic_similarity' #defaulting to semantic similarity for simplicity---can replace this with cade-based distance functions generated by LLMs
        if feature_id is not None:
            ops['name'] = f'feature_{feature_id}_{ops["dist_function_name"]}'
    return ops

def design_ops_for_feature(join_config, curr_rule_messages, rule, df_train, models, cols_to_consider = None, feature_id=None):
    out = get_detailed_logical_feature(join_config, curr_rule_messages, rule, models.reasoning)
    if out is None:
        return None
    features_overview, features_overview_messages = out[0], out[1]

    return get_feature_extractors(join_config, curr_rule_messages, df_train, features_overview, features_overview_messages, models, cols_to_consider, description=rule, feature_id=feature_id)# Defaulting to LLM-based extractors for simplicity---can be replaced with code-based extractors with code generated with LLM

def infer_features_with_commands(df, rule_dict, join_config, models):
    left_col_name =  join_config.left_col_name
    right_col_name =  join_config.right_col_name
    right_col_vals = df[right_col_name].values

    test_right_col_features = apply_llm_operation_to_get_feature(rule_dict[f'operation_for_{right_col_name}'], right_col_name, right_col_vals, join_config, models.extraction)
    right_col_features_df = pd.DataFrame.from_dict({right_col_name:right_col_vals, f'{rule_dict["name"]}_right':test_right_col_features})

    aug_df = df.merge(right_col_features_df, how='left', left_on=right_col_name, right_on=right_col_name)
    aug_df = aug_df.drop_duplicates(subset=[right_col_name, left_col_name])

    left_col_vals = df[left_col_name].values
    test_left_col_features = apply_llm_operation_to_get_feature(rule_dict[f'operation_for_{left_col_name}'], left_col_name, left_col_vals, join_config, models.extraction)
    left_col_features_df = pd.DataFrame.from_dict({left_col_name:left_col_vals, f'{rule_dict["name"]}_left':test_left_col_features}).set_index(left_col_name)
    aug_df = aug_df.join(left_col_features_df, on=left_col_name)
    aug_df = aug_df.drop_duplicates(subset=[right_col_name, left_col_name])

    sims, row_left_embs, row_right_embs = get_feature_sims(aug_df, rule_dict, models.embedding)
    aug_df[f'conf_{rule_dict["name"]}'] = sims
    aug_df = aug_df.sort_values(by=f'conf_{rule_dict["name"]}', ascending=False).reset_index(drop=True)
    return aug_df, row_left_embs, row_right_embs

def get_featurization_from_examples(df_example_pos, df_example_neg, join_config, df_train, models, prev_rules, combined_df=None, max_rules=None, feature_id_offset=0):
    left_col_name =  join_config.left_col_name
    right_col_name =  join_config.right_col_name

    if join_config.feature_extract_config.no_pos_examples > 0 or join_config.feature_extract_config.no_neg_examples > 0:
        example_str = get_example_str(df_example_pos, df_example_neg, join_config)
    else:
        example_str = ''
    join_prompt = join_config.join_prompt.format(left_column_name=left_col_name, right_column_name=right_col_name)
    sys_prompt = join_config.feature_extract_config.feature_extract_sys_prompt.format(
                                                                                                    left_column_name=left_col_name,
                                                                                                    right_column_name=right_col_name,
                                                                                                    example_str=example_str,
                                                                                                    join_prompt=join_prompt
                                                                                                )
    extract_message = [{"role": "system", "content": sys_prompt}]
    extract_message = walkthrough_examples(join_config, extract_message, models.reasoning)

    features_overview, features_overview_messages = get_featurization_descriptions(join_config, extract_message, models.reasoning, prev_rules=prev_rules, max_rules=max_rules)
    if join_config.verbose:
        print(f"[get_featurization_from_examples] {len(features_overview.get('features', {}))} feature description(s) generated", flush=True)
    all_ops = []
    for feature_id, (feature, discussion) in enumerate(features_overview['features'].items()):
        if join_config.verbose:
            print(f"[get_featurization_from_examples] designing op for feature {feature_id_offset + feature_id}", flush=True)
        ops = design_ops_for_feature(join_config, extract_message+features_overview_messages, f"{feature}: {discussion}", df_train, models, feature_id=feature_id_offset + feature_id)
        if ops is None:
            continue
        all_ops.append(ops)
        if max_rules is not None and len(all_ops) >= max_rules:
            break

    rule_name_cols = []
    all_left_embs = []
    all_right_embs = []
    if combined_df is not None:
        for rule_dict in all_ops:
            if join_config.verbose:
                print(f"[get_featurization_from_examples] applying feature {rule_dict.get('name')}", flush=True)
            combined_df, row_left_embs, row_right_embs = infer_features_with_commands(combined_df, rule_dict, join_config, models)
            all_left_embs.append(row_left_embs)
            all_right_embs.append(row_right_embs)
            name = rule_dict['name']
            conf_col = f'conf_{name}'
            combined_df = combined_df.sort_values(by=conf_col, ascending=False).reset_index(drop=True)
            rule_name_cols.append(conf_col)

    return all_ops, extract_message, combined_df, rule_name_cols, all_left_embs, all_right_embs
        

def _normalize_pair_values(left_val, right_val):

    intersection_left_val = []
    intersection_right_val = []
    if isinstance(left_val, dict) and isinstance(right_val, dict):
        for k, v in right_val.items():
            if True or v != '':
                if k not in left_val:
                    continue
                if isinstance(left_val[k], str):
                    left_val_split = [v.strip() for v in re.split(r'[;,]', left_val[k])]
                    if len(left_val_split)>3:
                        left_val[k] = left_val_split
                intersection_left_val.append(left_val[k])
                intersection_right_val.append(right_val[k])
        if len(intersection_left_val)==0 and len(intersection_left_val)==0:
            return None, None, 1
        left_val = intersection_left_val
        right_val = intersection_right_val
        if isinstance(left_val, (list, tuple)):
            flat_left_val = []
            for item in left_val:
                if isinstance(item, (list, tuple)):
                    flat_left_val.extend(item)
                else:
                    flat_left_val.append(item)
            left_val = flat_left_val
    else:
        if isinstance(left_val, dict):
            left_val_list = []
            for v in left_val.values():
                if isinstance(v, str):
                    split_vals = [s.strip() for s in re.split(r'[;,]', v) if s.strip()]
                    left_val_list.extend(split_vals)
                elif isinstance(v, (list, tuple)):
                    for item in v:
                        if isinstance(item, str):
                            split_vals = [s.strip() for s in re.split(r'[;,]', item) if s.strip()]
                            left_val_list.extend(split_vals)
                        else:
                            left_val_list.append(item)
                else:
                    left_val_list.append(v)
            left_val = left_val_list
    if isinstance(left_val, list) and not isinstance(right_val, list):
        right_val = [right_val]
    elif isinstance(right_val, list) and not isinstance(left_val, list):
        left_val = [left_val]
    
    return left_val, right_val, None


def _filter_and_validate_pair_values(left_val, right_val):
    if isinstance(left_val, (list, tuple)):
        left_val = [v for v in left_val if len(v) > 1]
    if isinstance(right_val, (list, tuple)):
        right_val = [v for v in right_val if len(v) > 1]

    default_val = 1
    if len(left_val) <= 0:
        return left_val, right_val, default_val
    if len(right_val) == 0:
        return left_val, right_val, default_val

    if len(left_val)==1:
        if left_val[0].lower() == 'nan':
            return left_val, right_val, default_val
    if isinstance(left_val, str) and left_val.lower() == 'nan':
            return left_val, right_val, default_val
    if len(right_val)==1 or isinstance(right_val, str):
        if right_val[0].lower() == 'nan':
            return left_val, right_val, default_val
    if isinstance(right_val, str) and right_val.lower() == 'nan':
        return left_val, right_val, default_val
    
    return left_val, right_val, None


def _get_pairwise_sim_semantic(left_feature_vals, right_feature_vals, embedding_model):
    # Step 1: normalize all pairs and record early returns
    normalized = []
    for lv, rv in zip(left_feature_vals, right_feature_vals):
        lv, rv, early = _normalize_pair_values(lv, rv)
        if early is not None:
            normalized.append(early)
            continue
        try:
            lv, rv, early = _filter_and_validate_pair_values(lv, rv)
            if early is not None:
                normalized.append(early)
            else:
                normalized.append((lv, rv))
        except Exception:
            normalized.append(0.0)

    # Step 2: collect unique strings and map pairs to embedding indices
    string_to_idx = {}
    all_strings = []
    pair_string_indices = []

    for item in normalized:
        if not isinstance(item, tuple):
            pair_string_indices.append(None)
            continue
        lv, rv = item
        left_idxs = []
        for s in lv:
            key = str(s)
            if key not in string_to_idx:
                string_to_idx[key] = len(all_strings)
                all_strings.append(key)
            left_idxs.append(string_to_idx[key])
        right_idxs = []
        for s in rv:
            key = str(s)
            if key not in string_to_idx:
                string_to_idx[key] = len(all_strings)
                all_strings.append(key)
            right_idxs.append(string_to_idx[key])
        pair_string_indices.append((left_idxs, right_idxs))

    # Step 3: get embeddings in batches, then normalize
    if all_strings:
        all_embeddings = embedding_model.embed(all_strings)
        norms = np.linalg.norm(all_embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        all_embeddings = all_embeddings / norms
    else:
        all_embeddings = np.empty((0, 0))

    # Step 4: compute per-pair cosine similarity and collect per-row embeddings
    emb_dim = all_embeddings.shape[1] if len(all_embeddings) > 0 else 0
    sims = []
    row_left_embs = []
    row_right_embs = []
    for item, pair_idxs in zip(normalized, pair_string_indices):
        if pair_idxs is None:
            sims.append(item)
            row_left_embs.append(np.zeros(emb_dim))
            row_right_embs.append(np.zeros(emb_dim))
            continue
        left_idxs, right_idxs = pair_idxs
        left_embs = all_embeddings[left_idxs]    # (1, d)
        right_embs = all_embeddings[right_idxs]  # (1, d)
        sim_matrix = np.dot(left_embs, right_embs.T)
        sims.append(float(sim_matrix.max()))
        row_left_embs.append(left_embs.mean(axis=0))
        row_right_embs.append(right_embs.mean(axis=0))

    row_left_embs = np.stack(row_left_embs)
    row_right_embs = np.stack(row_right_embs)
    return sims, row_left_embs, row_right_embs


def get_pairwise_sim(left_feature_vals, right_feature_vals, dist_function_name, embedding_model):
    if dist_function_name == 'semantic_similarity':
        sims, row_left_embs, row_right_embs = _get_pairwise_sim_semantic(left_feature_vals, right_feature_vals, embedding_model)
        return sims, row_left_embs, row_right_embs

    raise NotImplementedError(f"distance function {dist_function_name!r} is not supported; only 'semantic_similarity' is implemented")

def get_feature_sims(test_df, rule_dict, embedding_model):
    name = rule_dict['name']
    left_feature_vals = test_df[f'{name}_left'].values
    right_feature_vals = test_df[f'{name}_right'].values
    sims, row_left_embs, row_right_embs = get_pairwise_sim(left_feature_vals, right_feature_vals, rule_dict['dist_function_name'], embedding_model)
    return sims, row_left_embs, row_right_embs
