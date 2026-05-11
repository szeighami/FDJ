from itertools import chain, product
import pandas as pd
import numpy as np
from fdj.create_fd.select_thresholds import get_thresholds
from fdj.create_fd.generate_featurization_from_examples import get_featurization_from_examples, infer_features_with_commands
from fdj.utils.prep_data import get_train_test_data
from fdj.utils.join_utils import llm_join
import fdj.utils.llm_utils as llm_utils
from tqdm import tqdm

def apply_neg_percentile(values, neg_sorted_conf, neg_sorted_pct):
    """Map conf values to percentile space using the negative distribution.
    For values between two neg values, returns the average of their percentile ranks.
    """
    values = np.asarray(values)
    result = np.empty(len(values))
    for i, v in enumerate(values):
        if v <= neg_sorted_conf[0]:
            result[i] = 0.0
        elif v >= neg_sorted_conf[-1]:
            result[i] = 1.0
        else:
            idx = np.searchsorted(neg_sorted_conf, v, side='right') - 1
            if neg_sorted_conf[idx] == v:
                result[i] = neg_sorted_pct[idx]
            else:
                result[i] = (neg_sorted_pct[idx] + neg_sorted_pct[idx + 1]) / 2
    return result

def check_if_val_at_i(df_positives, no_removed, max_miss_allowed, dim_idx, curr_thresh,  curr_min_cost, df_samples, col_names, dims_to_try, best_thresh):
    if no_removed > max_miss_allowed:
        return curr_min_cost, best_thresh

    curr_dim_indx = dims_to_try[dim_idx]
    curr_dim_vals = np.sort(df_positives[col_names[curr_dim_indx]].to_numpy())[:max_miss_allowed]

    if dim_idx == len(dims_to_try)-1:
        max_can_remove  =  min(max_miss_allowed - no_removed, len(curr_dim_vals)-1)
        curr_dim_val = curr_dim_vals[max_can_remove]
        thresh_with_curr_d = curr_thresh + [curr_dim_val]

        filtered = df_samples.copy()
        for dims_to_try_indx, dim_val in enumerate(dims_to_try):
            filtered = filtered[filtered[col_names[dim_val]] >= thresh_with_curr_d[dims_to_try_indx]]
        cost = filtered.shape[0]
        if cost < curr_min_cost:
            return cost, thresh_with_curr_d
        return curr_min_cost, best_thresh

    for i in range(len(curr_dim_vals)):
        thresh_with_curr_d = curr_thresh + [curr_dim_vals[i]]
        new_df_positives = df_positives[df_positives[col_names[curr_dim_indx]]>=curr_dim_vals[i]]
        curr_min_cost, best_thresh = check_if_val_at_i(new_df_positives, no_removed+i, max_miss_allowed, dim_idx+1, thresh_with_curr_d,  curr_min_cost, df_samples, col_names, dims_to_try, best_thresh)
    return curr_min_cost, best_thresh


def get_best_thresh_conj(df_positives, max_miss_allowed, df_samples, conf_cols):
    candidate_vals = np.column_stack([np.sort(df_positives[col].to_numpy())[:max_miss_allowed+1] for col in conf_cols])
    cross_product_thresholds = list(product(*[vals for vals in candidate_vals.T]))

    best_threshs=None
    min_cost = float('inf')
    for threshs in tqdm(cross_product_thresholds):
        pos_left = df_positives.copy()
        for i, col in enumerate(conf_cols):
            pos_left = pos_left[pos_left[col]>=threshs[i]]
        true_pos = pos_left['res'].sum()
        if df_positives.shape[0]-pos_left['res'].sum() > max_miss_allowed:
            continue

        left = df_samples.copy()
        for i, col in enumerate(conf_cols):
            left = left[left[col]>=threshs[i]]
        true_pos = left['res'].sum()
        cost = left.shape[0]
        if cost< min_cost:
            best_threshs = threshs
            min_cost = cost 
    return min_cost, best_threshs

def get_best_thresholds_high_dim(df_samples_neg, df_positives, no_miss_allowed, curr_cols_used, rule_name_cols):
    curr_cols_used_indx = []
    curr_cols_not_used_indx = []
    for i, col in enumerate(rule_name_cols):
        if col in curr_cols_used:
            curr_cols_used_indx.append(i)
        else:
            curr_cols_not_used_indx.append(i)


    min_cost = float('inf')
    best_new_col = None
    best_threshs = []
    for i in curr_cols_not_used_indx:
        curr_cols_trying = [rule_name_cols[j] for j in curr_cols_used_indx + [i]]
        curr_min_cost, curr_best_thresh = get_best_thresh_conj(df_positives, no_miss_allowed, df_samples_neg, curr_cols_trying)

        if curr_min_cost < min_cost:
            min_cost = curr_min_cost
            best_new_col = i
            best_threshs = curr_best_thresh
    return min_cost, rule_name_cols[best_new_col], best_threshs

def get_cols_to_use_disjunctive(df_samples,rule_name_cols, join_conf, cols_used_in_conj, curr_cost):
    use_pct = getattr(join_conf, 'use_percentile_conf', False)
    if use_pct:
        effective_cols = [f'pct_{col}' for col in rule_name_cols]
    else:
        effective_cols = rule_name_cols

    cols_left = [col for col in effective_cols if col not in cols_used_in_conj]
    clauses = [col for col in cols_used_in_conj]
    clauses_list = [[col] for col in cols_used_in_conj]

    
    df_samples_pos = df_samples[df_samples['res']==1].copy()
    df_samples_neg = df_samples[df_samples['res']==0].copy()

    total_positives = df_samples_pos.shape[0]
    no_miss_allowed = int((1 - join_conf.target_recall) * total_positives)
    if join_conf.verbose:
        print(f"[get_cols_to_use_disjunctive] no_miss_allowed={no_miss_allowed}", flush=True)

    min_diff = 0.2*df_samples_neg.shape[0]
    all_col_names = effective_cols
    added=True
    while added:
        added=False
        for col_left_id in range(len(cols_left)):
            for j,clause in enumerate(clauses):
                new_col_name = clause+"+"+cols_left[col_left_id]
                curr_col_names = [clause, cols_left[col_left_id]]
                df_samples_neg[new_col_name] = df_samples_neg[curr_col_names].max(axis=1)
                df_samples_pos[new_col_name] = df_samples_pos[curr_col_names].max(axis=1)
                all_col_names = all_col_names + [new_col_name]
                curr_cols_trying = clauses[:j] + [new_col_name] + clauses[j+1:]

                curr_cols_trying_indx = []
                for i, col in enumerate(all_col_names):
                    if col in curr_cols_trying:
                        curr_cols_trying_indx.append(i)

                curr_min_cost, curr_best_thresh = get_best_thresh_conj(df_samples_pos, no_miss_allowed, df_samples_neg, curr_cols_trying)
            
                if curr_min_cost <= curr_cost-min_diff:
                    curr_cost = curr_min_cost
                    clauses[j] = new_col_name
                    clauses_list[j].append(cols_left[col_left_id])
                    added=True
                    break

    return clauses_list, curr_cost


def get_cols_to_use_conjunctive(df_samples,rule_name_cols, join_conf):
    use_pct = getattr(join_conf, 'use_percentile_conf', False)
    if join_conf.verbose:
        print(f"[get_cols_to_use_conjunctive] starting (use_percentile_conf={use_pct})", flush=True)
    if use_pct:
        effective_cols = [f'pct_{col}' for col in rule_name_cols]
    else:
        effective_cols = rule_name_cols

    df_samples_pos = df_samples[df_samples['res']==1].copy()
    df_samples_neg = df_samples[df_samples['res']==0].copy()

    total_positives = df_samples_pos.shape[0]
    no_miss_allowed = int((1 - join_conf.target_recall) * total_positives)

    df_samples_neg = df_samples[df_samples['res'] == 0]
    df_samples_pos = df_samples[df_samples['res'] == 1]

    prev_cost = df_samples_neg.shape[0]
    curr_cols_used = []
    min_diff = 0.2*df_samples_neg.shape[0]
    for i in range(len(effective_cols)):
        new_cost, best_new_col, best_threshs = get_best_thresholds_high_dim(df_samples_neg, df_samples_pos, no_miss_allowed, curr_cols_used, effective_cols)

        if prev_cost-new_cost > min_diff:
            prev_cost = new_cost
            curr_cols_used.append(best_new_col)

    return curr_cols_used, best_threshs, prev_cost



def find_costliest_positives_with_rules(all_rules_dict, combined_df, join_config, rule_messages, models):
    positives = combined_df[combined_df['res']==1].copy()
    costs = []
    for i, r in positives.iterrows():
        best_cost  = combined_df[combined_df['res']==0].shape[0]
        for feature_id in range(len(all_rules_dict)):
            name = all_rules_dict[feature_id]['name']
            curr_conf  = r[f'conf_{name}']
            neg_taken =  combined_df[(combined_df['res']==0)&(combined_df[f'conf_{name}']>=curr_conf)].shape[0]
            if neg_taken <=best_cost:
                best_cost = neg_taken
        costs.append(best_cost)

    positives['cost'] = costs
    positives = positives.sort_values(by='cost', ascending=False)

    max_cost = join_config.max_cost
    top_cost = float(positives.iloc[0]['cost']) if len(positives) else 0.0
    if join_config.verbose:
        print(f"[find_costliest_positives_with_rules] top positive cost={top_cost:.0f}, max_cost threshold={max_cost}", flush=True)
    if top_cost < max_cost:
        return None
    positives_to_fix = positives.iloc[:3].copy()

    return positives_to_fix

def get_new_featurizations(all_rules_dict, combined_df, join_config, rule_messages, models):
    if join_config.verbose:
        print("[get_new_featurizations] looking for costly positives to fix", flush=True)
    positives_to_fix = find_costliest_positives_with_rules(all_rules_dict, combined_df, join_config, rule_messages, models)
    if positives_to_fix is None:
        return None

    negatives = combined_df[combined_df['res']==0].sample(n=join_config.feature_extract_config.no_neg_examples, random_state=join_config.random_seed)
    prev_rules = "Do not consider the following rules, they are already considered:\n"+"\n".join([f"Rule Number {i+1}: {rule['description']}" for i, rule in enumerate(all_rules_dict)])
    new_ops, rule_messages, combined_df, new_rule_name_cols, _, _ = get_featurization_from_examples(positives_to_fix, negatives, join_config, combined_df, models, prev_rules, combined_df=combined_df, max_rules=1, feature_id_offset=len(all_rules_dict))
    all_rules_dict.extend(new_ops)
    names_added = list(new_rule_name_cols)

    return all_rules_dict, combined_df, names_added





def create_sim_feature_command(join_config):
    left_col_name =  join_config.left_col_name
    right_col_name =  join_config.right_col_name

    rule_dict = {}
    rule_dict[f'operation_for_{right_col_name}'] = {'output_format':'List[str]', 'requires_semantic_knowledge':False, 'instruction':'', 'type': 'str'}
    rule_dict[f'operation_for_{left_col_name}'] = {'output_format':'List[str]', 'requires_semantic_knowledge':False, 'instruction':'', 'type': 'str'}
    rule_dict['dist_function_name'] = 'semantic_similarity'
    rule_dict['name'] = 'sem_sim'
    rule_dict['description'] = f"semantic similarity between {left_col_name} and {right_col_name}"

    return rule_dict

def get_fd(df_train_pos, df_train_neg, join_config, models):
    df_example_pos_l2 = df_train_pos[:join_config.feature_extract_config.no_pos_examples_l2]
    df_example_neg_l2 = df_train_neg[:join_config.feature_extract_config.no_neg_examples_l2]


    all_rules_dict = []
    feature_commands = create_sim_feature_command(join_config)
    all_rules_dict.append(feature_commands)
    combined_df = pd.concat([df_example_neg_l2, df_example_pos_l2])

    combined_df, _, _ = infer_features_with_commands(combined_df, feature_commands, join_config, models)
    rule_name_cols = [f'conf_{feature_commands["name"]}']

    df_example_pos = df_example_pos_l2.sample(n=join_config.feature_extract_config.no_pos_examples, random_state=join_config.random_seed)
    df_example_neg = df_example_neg_l2.sample(n=join_config.feature_extract_config.no_neg_examples, random_state=join_config.random_seed)

    rule_dicts, rule_messages, combined_df, new_rule_name_cols, _, _ = get_featurization_from_examples(df_example_pos, df_example_neg, join_config, df_example_pos_l2, models, '', combined_df=combined_df, max_rules=1, feature_id_offset=len(all_rules_dict))
    all_rules_dict.extend(rule_dicts)
    rule_name_cols.extend(new_rule_name_cols)

    max_iter = join_config.max_iter
    for i in range(max_iter+1):
        if join_config.verbose:
            print(f"[get_fd] iteration {i}/{max_iter}, {len(all_rules_dict)} rule(s)", flush=True)
        positives = combined_df[combined_df['res']==1]
        costs = []
        for _, r in positives.iterrows():
            best_cost = combined_df[combined_df['res']==0].shape[0]
            for feature_id in range(len(all_rules_dict)):
                name = all_rules_dict[feature_id]['name']
                curr_conf = r[f'conf_{name}']
                neg_taken = combined_df[(combined_df['res']==0)&(combined_df[f'conf_{name}']>=curr_conf)].shape[0]
                if neg_taken <= best_cost:
                    best_cost = neg_taken
            costs.append(best_cost)
        positives = positives.copy()
        positives['cost'] = costs
        positives = positives.sort_values(by='cost', ascending=False)
        if i == max_iter:
            break

        out = get_new_featurizations(all_rules_dict, combined_df, join_config, rule_messages, models)
        if out is not None:
            all_rules_dict, combined_df, new_rule_names = out
        else:
            break
        rule_name_cols.extend(new_rule_names)

    conf_cols = [c for c in combined_df.columns if c.startswith('conf_')]
    neg_perc_data = {}
    df_neg_combined = combined_df[combined_df['res'] == 0]
    for col in conf_cols:
        neg_vals = np.sort(df_neg_combined[col].to_numpy())
        n = len(neg_vals)
        neg_pcts = np.arange(n) / max(n - 1, 1)
        neg_perc_data[col] = (neg_vals, neg_pcts)
        if join_config.use_percentile_conf:
            combined_df[f'pct_{col}'] = apply_neg_percentile(combined_df[col].to_numpy(), neg_vals, neg_pcts)

    pos_df = combined_df[combined_df['res'] == True]
    combined_df = pd.concat([
                combined_df[combined_df['res'] == False],
                pos_df.sample(n=min(50, len(pos_df)), random_state=join_config.random_seed)
                ])
    if join_config.verbose:
        print("[get_fd] selecting conjunctive cols + thresholds", flush=True)
    cols_to_use, _, prev_cost = get_cols_to_use_conjunctive(combined_df, rule_name_cols, join_config)
    if join_config.verbose:
        print("[get_fd] selecting disjunctive CNF", flush=True)
    cols_to_use_cnf, _ = get_cols_to_use_disjunctive(combined_df, rule_name_cols, join_config, cols_to_use, prev_cost)
    if join_config.verbose:
        print(f"[get_fd] final CNF: {cols_to_use_cnf}", flush=True)

    flattened_cols_to_use_cnf = list(chain.from_iterable(cols_to_use_cnf))
    selected_rules = []
    for col in flattened_cols_to_use_cnf:
        for rule in all_rules_dict:
            conf_col = f"conf_{rule['name']}"
            if col == conf_col or col == f"pct_{conf_col}":
                selected_rules.append(rule)
                break

    fd_stats = {
        "all_rules_dict": all_rules_dict,
        "cols_to_use": cols_to_use,
        "cols_to_use_cnf": cols_to_use_cnf,
    }

    return selected_rules, cols_to_use_cnf, fd_stats, neg_perc_data

def get_featurized_decomposition(join_config, models):
    llm_utils.set_verbose(join_config.verbose)
    llm_utils.set_use_cache(join_config.use_cache)
    llm_utils.set_save_to_cache(join_config.save_to_cache)
    df_train, no_positives_sampled, no_total_sampled, total_data_size = get_train_test_data(join_config, models.extraction)

    left_col = join_config.left_col_name
    right_col = join_config.right_col_name

    df_train = df_train[df_train[left_col] != df_train[right_col]]
    df_pos_shuffle = df_train[df_train['res']==1].sample(frac=1, random_state=join_config.random_seed)
    df_neg_shuffle = df_train[df_train['res']!=1].sample(frac=1, random_state=join_config.random_seed)
    df_pos_feature_discovery = df_pos_shuffle[:join_config.feature_extract_config.no_pos_examples_l2]
    df_neg_feature_discovery = df_neg_shuffle[:join_config.feature_extract_config.no_neg_examples_l2]
    all_features, cols_to_use_cnf, fd_stats, neg_perc_data = get_fd(df_pos_feature_discovery, df_neg_feature_discovery, join_config, models)
    if not isinstance(all_features, list):
        all_features = [all_features]

    df_train_left = pd.concat([df_pos_shuffle[join_config.feature_extract_config.no_pos_examples_l2:], df_neg_shuffle[join_config.feature_extract_config.no_neg_examples_l2:join_config.no_train_neg]])
    if join_config.verbose:
        print(f"[get_featurized_decomposition] applying {len(all_features)} feature(s) to {len(df_train_left)} train rows", flush=True)
    for command in all_features:
        df_train_left, _, _ = infer_features_with_commands(df_train_left, command, join_config, models)
        if join_config.use_percentile_conf:
            col = f'conf_{command["name"]}'
            neg_sorted_conf, neg_sorted_pct = neg_perc_data[col]
            df_train_left[f'pct_{col}'] = apply_neg_percentile(df_train_left[col].to_numpy(), neg_sorted_conf, neg_sorted_pct)

    cols = []
    for clause in cols_to_use_cnf:
        if len(clause) == 1:
            cols.append(clause[0])
            continue
        else:
            new_col_name = "+".join(clause)
            df_train_left[new_col_name] = df_train_left[clause].max(axis=1)
            cols.append(new_col_name)

    if join_config.verbose:
        print(f"[get_featurized_decomposition] selecting thresholds for cols={cols}", flush=True)
    threshs = get_thresholds(df_train_left, cols, no_total_sampled, total_data_size, join_config)
    if join_config.verbose:
        print(f"[get_featurized_decomposition] thresholds: {threshs}", flush=True)

    fd_stats["no_total_sampled"] = no_total_sampled
    fd_stats["total_data_size"] = total_data_size
    return all_features, threshs, cols_to_use_cnf, fd_stats, neg_perc_data

def infer_with_featurized_decomposition(all_features, cols_to_use_cnf, threshs, join_config, models, neg_perc_data=None):
    left_df = pd.read_csv(join_config.left_table_path)[[join_config.left_col_id, join_config.left_col_name]]
    left_df = left_df.groupby(join_config.left_col_id).first().reset_index()
    right_df = pd.read_csv(join_config.right_table_path)[[join_config.right_col_id, join_config.right_col_name]]
    right_df = right_df.groupby(join_config.right_col_id).first().reset_index()

    df_pairs = left_df.merge(right_df, how='cross')
    if join_config.verbose:
        print(f"[infer_with_featurized_decomposition] cross product = {len(df_pairs)} pairs; applying {len(all_features)} feature(s)", flush=True)

    for command in all_features:
        df_pairs, _, _ = infer_features_with_commands(df_pairs, command, join_config, models)
        if join_config.use_percentile_conf and neg_perc_data:
            col = f'conf_{command["name"]}'
            neg_sorted_conf, neg_sorted_pct = neg_perc_data[col]
            df_pairs[f'pct_{col}'] = apply_neg_percentile(df_pairs[col].to_numpy(), neg_sorted_conf, neg_sorted_pct)

    cols = []
    for clause in cols_to_use_cnf:
        if len(clause) == 1:
            cols.append(clause[0])
            continue
        else:
            new_col_name = "+".join(clause)
            df_pairs[new_col_name] = df_pairs[clause].max(axis=1)
            cols.append(new_col_name)

    df_filtered = df_pairs.copy()
    for k, v in threshs.items():
        df_filtered = df_filtered[df_filtered[k] >= v]

    if join_config.verbose:
        print(f"[infer_with_featurized_decomposition] {len(df_filtered)}/{len(df_pairs)} pairs survived threshold filter", flush=True)

    pairs_to_verify = list(zip(df_filtered[join_config.left_col_id], df_filtered[join_config.right_col_id]))
    if pairs_to_verify:
        if join_config.verbose:
            print(f"[infer_with_featurized_decomposition] verifying {len(pairs_to_verify)} pairs with extraction LLM", flush=True)
        left_indexed = left_df.set_index(join_config.left_col_id, drop=True)
        right_indexed = right_df.set_index(join_config.right_col_id, drop=True)
        llm_results = llm_join(left_indexed, right_indexed, join_config, models.extraction, pair_indexes_to_join=pairs_to_verify)
        df_filtered = df_filtered.merge(
            llm_results[[join_config.left_col_id, join_config.right_col_id, 'res', 'prob']],
            on=[join_config.left_col_id, join_config.right_col_id],
            how='left',
        )
        df_joined = df_filtered[df_filtered['res'] == True].reset_index(drop=True)
    else:
        df_joined = df_filtered.iloc[0:0].copy()

    if join_config.verbose:
        print(f"[infer_with_featurized_decomposition] final join: {len(df_joined)} verified pair(s)", flush=True)
    return df_joined, df_filtered

