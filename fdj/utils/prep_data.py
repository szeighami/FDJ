import numpy as np
import pandas as pd
from tqdm import tqdm

from fdj.utils.join_utils import llm_join

def get_train_with_negatives(df_with_positives, left_df, right_df, join_config):
    df_all_positives = df_with_positives[df_with_positives['res']==1]
    df_negatives = df_with_positives[df_with_positives['res']!=1]
    df_all_positives = df_all_positives.sample(frac=1, random_state=join_config.random_seed)
    df_train_positives = df_all_positives[:join_config.min_train_pos]

    left_col_vals = list(left_df.index)
    right_col_vals = list(right_df.index)
    positives_set = set(df_train_positives.index)
    negatives_set = set(df_negatives.index)
    rng = np.random.default_rng(join_config.random_seed)
    max_attempts = join_config.no_train_neg * 10
    attempts = 0
    batch_size = max(1000, join_config.no_train_neg)
    while len(negatives_set) < join_config.no_train_neg and attempts < max_attempts:
        l_batch = rng.choice(left_col_vals, size=batch_size)
        r_batch = rng.choice(right_col_vals, size=batch_size)
        pairs = set(zip(l_batch, r_batch))
        pairs = pairs - positives_set - negatives_set
        needed = join_config.no_train_neg - len(negatives_set)
        for pair in sorted(pairs)[:needed]:
            negatives_set.add(pair)
        attempts += 1
    df_train_negatives = pd.DataFrame(sorted(negatives_set), columns=[join_config.left_col_id, join_config.right_col_id])
    df_train_negatives = df_train_negatives.merge(left_df, left_on=join_config.left_col_id, right_index=True, how='left', suffixes=('', '_left'), validate='m:1')
    df_train_negatives = df_train_negatives.merge(right_df, left_on=join_config.right_col_id, right_index=True, how='left', suffixes=('', '_right'), validate='m:1')
    df_train_negatives['res'] = False
    df_train_positives['res'] = True
    df_train_negatives = df_train_negatives.sample(n=join_config.no_train_neg, random_state=join_config.random_seed)

    df_train = pd.concat([df_train_positives.reset_index(), df_train_negatives])
    return df_train


def get_suffiecient_positives(left_df, right_df, join_conf, extraction_model):
    all_train_labels = []
    curr_no_positives = 0
    no_samples = 100
    sampled_pairs = set()
    rng = np.random.default_rng(join_conf.random_seed)
    while curr_no_positives < join_conf.min_train_pos:
        n2_sampels = rng.choice(len(left_df)*len(right_df), size=no_samples, replace=False)
        train_indx_pairs_to_label = []
        for x in n2_sampels:
            left_idx = x // len(right_df)
            right_idx = x % len(right_df)
            pair = (left_df.index[left_idx], right_df.index[right_idx])
            if x not in sampled_pairs:
                train_indx_pairs_to_label.append(pair)
                sampled_pairs.add(x)

        train_labels_df = llm_join(left_df, right_df, join_conf, extraction_model, pair_indexes_to_join=train_indx_pairs_to_label)

        all_train_labels.append(train_labels_df)
        curr_no_positives += train_labels_df[train_labels_df['res']==1].shape[0]
    all_train_labels_df = pd.concat(all_train_labels, axis=0)
    train_labels_df = all_train_labels_df.merge(left_df, left_on=join_conf.left_col_id, right_index=True, how='left')
    train_labels_df = train_labels_df.merge(right_df, left_on=join_conf.right_col_id, right_index=True, how='left')

    return train_labels_df, curr_no_positives, len(sampled_pairs)

def sample_train(left_df, right_df, join_conf, extraction_model):
    df_with_positives, no_positives, no_total = get_suffiecient_positives(left_df, right_df, join_conf, extraction_model)
    df_with_positives = df_with_positives.set_index([join_conf.left_col_id, join_conf.right_col_id])

    train_df = get_train_with_negatives(df_with_positives, left_df, right_df, join_conf)
    return train_df, no_positives, no_total


def get_join_split(left_df, right_df, join_conf, extraction_model):
    left_df = left_df.set_index(join_conf.left_col_id, drop=True)
    right_df = right_df.set_index(join_conf.right_col_id, drop=True)

    train_labels_df, no_positives, no_total = sample_train(left_df, right_df, join_conf, extraction_model)

    if join_conf.verbose:
        print(f"[get_join_split] sampled {no_total} pairs ({no_positives} positives)", flush=True)

    return train_labels_df, no_positives, no_total



def get_train_test_data(join_conf, extraction_model):
    if join_conf.verbose:
        print("[get_train_test_data] loading tables and sampling train pairs", flush=True)
    left_df = pd.read_csv(join_conf.left_table_path)[[join_conf.left_col_id, join_conf.left_col_name]]
    left_df = left_df.groupby(join_conf.left_col_id).first().reset_index()
    right_df = pd.read_csv(join_conf.right_table_path)[[join_conf.right_col_id, join_conf.right_col_name]]
    right_df = right_df.groupby(join_conf.right_col_id).first().reset_index()

    train_labels_df, no_positives, no_total = get_join_split(left_df, right_df, join_conf, extraction_model)

    if join_conf.verbose:
        print(f"[get_train_test_data] {no_positives} positives / {no_total} total sampled", flush=True)
    return train_labels_df, no_positives, no_total, len(left_df)*len(right_df)
