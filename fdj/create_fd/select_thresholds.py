from tqdm import tqdm
from itertools import product
import numpy as np
from scipy.special import binom
from fdj.create_fd.get_adj_target_bound import get_adjusted_thresh_high_dim


def prob_at_least_r_in_k_given_true_prob(r, k, true_prob ):
    total = 0
    for i in range(r, k+1):
        total += binom(k, i)*np.power(true_prob, i)*np.power(1-true_prob, k-i)
    return total

def get_single_thresh_target(k, T, delta):
    for r in range(int(np.ceil((T)*k)), k+1):
        p = prob_at_least_r_in_k_given_true_prob(r, k, T )
        if p < delta:
            return r/k
    return 1



def get_thresholds(df_samples, conf_cols, no_total_sampled, total_data_size, join_conf):
    one_d = len(conf_cols) == 1
    delta = join_conf.delta
    target_recall = join_conf.target_recall

    df_samples_pos = df_samples[df_samples['res'] == True]
    total_positives = df_samples_pos.shape[0]

    if one_d:
        adj_target_recall = get_single_thresh_target(len(df_samples_pos), target_recall, delta)
        candidate_vals = np.column_stack([np.sort(df_samples_pos[col].to_numpy()) for col in conf_cols])
        cross_product_thresholds = list(product(*[vals for vals in candidate_vals.T]))
    else:
        eps = 0.01
        delta_3 = delta*8/10
        delta_2 = delta/10
        delta_1 = (delta)/(10*total_positives*total_data_size*np.sqrt((np.log(1/delta_2)/(2*no_total_sampled))))
        N = np.log(1/delta_1)/(2*eps**2)
        min_pos_est = int(total_data_size*(total_positives/no_total_sampled-np.sqrt(np.log(1/delta_2)/(2*no_total_sampled))))
        max_pos_est = int(total_data_size*(total_positives/no_total_sampled+np.sqrt(np.log(1/delta_2)/(2*no_total_sampled))))
        adj_target_recall = get_adjusted_thresh_high_dim(len(df_samples_pos), min_pos_est, max_pos_est, target_recall, len(conf_cols), delta_3, eps, trials=N, verbose=join_conf.verbose)

        max_miss_allowed = int(np.ceil((1-adj_target_recall)*len(df_samples_pos)))
        candidate_vals = np.column_stack([np.sort(df_samples_pos[col].to_numpy())[:max_miss_allowed+1] for col in conf_cols])
        cross_product_thresholds = list(product(*[vals for vals in candidate_vals.T]))

    best_threshs=None
    min_cost = float('inf')
    for threshs in tqdm(cross_product_thresholds):
        left = df_samples.copy()
        for i, col in enumerate(conf_cols):
            left = left[left[col]>=threshs[i]]
        true_pos = left['res'].sum()
        cost = left[left['res']==0].shape[0]
        if cost< min_cost and (true_pos)/total_positives>=adj_target_recall:
            best_threshs = threshs
            min_cost = cost

    best_threshs_dict = {}
    for i, col in enumerate(conf_cols):
        best_threshs_dict[col] = best_threshs[i]
    return best_threshs_dict
