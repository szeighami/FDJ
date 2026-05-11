from tqdm import tqdm
import numpy as np
import multiprocessing as mp
import os
import pickle
import hashlib


def check_if_val_at_i(dim_vals, no_removed, max_miss_allowed, dim_idx, curr_thresh, u):
    if no_removed > max_miss_allowed:
        return True
    if dim_idx == len(dim_vals)-1:
        max_can_remove  =  min(max_miss_allowed - no_removed, len(dim_vals[dim_idx])-1)
        curr_dim_val = dim_vals[dim_idx][max_can_remove]
        thresh_with_curr_d = curr_thresh + [curr_dim_val]

        if np.sum(thresh_with_curr_d) <= (len(dim_vals)-1)*u:
            return False
        return True

    for i in range(len(dim_vals[dim_idx])):
        thresh_with_curr_d = curr_thresh + [dim_vals[dim_idx][i]]
        if not check_if_val_at_i(dim_vals, no_removed+i, max_miss_allowed, dim_idx+1, thresh_with_curr_d, u):
            return False

    return True

def single_trial_prob_worstcase(args):
    """Single trial function for parallel processing of prob_worstcase_success_without_replacement."""
    k, t, D, no_threshold = args
    d = D.shape[1]
    indices = np.random.choice(len(D), k, replace=False)
    points = D[indices]
    zeros_mask = (points==0).all(axis=1)
    #no_zeros = np.sum(zeros_mask)
    non_zeros =points[~zeros_mask] 
    dim_vals = [np.sort(np.unique(non_zeros[:, i]))[::-1] for i in range(d)]
    max_miss_allowed = int(np.ceil(k - k*t))#no_zeros - no_threshold
    
    return check_if_val_at_i(dim_vals, 0, max_miss_allowed, 0, [], no_threshold)

def prob_worstcase_success_without_replacement_high_dim(k, t, n, d, T, trials=10000):
    neg_thresh_no_pos = int(n * T) - 1 if n * T == int(n * T) else int(np.floor(n * T))
    neg_thresh_left = n-neg_thresh_no_pos

    D = []
    for j in range(d):
        D.extend([ [i if idx==j else 0 for idx in range(d)] for i in range(1, neg_thresh_left+1) ])
    no_threshold = neg_thresh_left
    D  = np.concatenate([np.zeros((n-(len(D)), d)), np.array(D)], axis=0)
    
    args_list = [(k, t, D, no_threshold)] * trials
    
    num_processes = min(mp.cpu_count(), 6)
    chunk_size = max(1, trials // (num_processes * 4))
    
    with mp.Pool(processes=num_processes) as pool:
        results = list(tqdm(
            pool.imap(single_trial_prob_worstcase, args_list, chunksize=chunk_size),
            total=trials,
            desc="Running Monte Carlo trials"
        ))
    count = sum(results)
    return count / trials

def prob_worstcase_success_without_replacement(k, t, n, T, trials=10000):
    neg_thresh_no_pos = int(n * T) - 1 if n * T == int(n * T) else int(np.floor(n * T))
    neg_thresh_left = n-neg_thresh_no_pos

    D = [[0, i] for i in range(1, neg_thresh_left+1)]+[[i, 0] for i in range(1, neg_thresh_left+1)]
    no_threshold = neg_thresh_left
    D  = np.concatenate([np.zeros((n-(len(D)), 2)), D], axis=0)
    
    args_list = [(k, t, D, no_threshold)] * trials
    
    num_processes = min(mp.cpu_count(), 6)
    chunk_size = max(1, trials // (num_processes * 4))
    
    with mp.Pool(processes=num_processes) as pool:
        results = list(tqdm(
            pool.imap(single_trial_prob_worstcase, args_list, chunksize=chunk_size),
            total=trials,
            desc="Running Monte Carlo trials"
        ))
    count = sum(results)
    return count / trials


def get_adjusted_thresh_high_dim(k, n_min, n_max, T, d, delta, eps, trials=10000, verbose=False):
    cache_dir = os.path.dirname(__file__)
    cache_file = os.path.join(cache_dir, 'get_adjusted_thresh_high_dim_cache.pkl')
    key_tuple = (k, n_max, float(T), float(d), float(delta), int(trials))
    key_bytes = repr(key_tuple).encode('utf-8')
    key_hash = hashlib.md5(key_bytes).hexdigest()
    cache = {}
    if os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                cache = pickle.load(f)
        except Exception:
            cache = {}
    if key_hash in cache:
        return cache[key_hash]
    max_thresh = 0
    res = 1/k
    for thresh in np.arange(T+res, 1, res):
        min_success_prob = 1
        for n in range(n_max, n_max+1):
            success_prob_n = prob_worstcase_success_without_replacement_high_dim(k, thresh, n, d, T, int(trials))-eps
            if success_prob_n < min_success_prob:
                min_success_prob = success_prob_n
        if min_success_prob >= 1 - (delta):
            max_thresh = thresh
            break
    cache[key_hash] = max_thresh
    try:
        with open(cache_file, 'wb') as f:
            pickle.dump(cache, f)
    except Exception as e:
        print(f"Warning: Could not write cache file: {e}")
    return max_thresh


