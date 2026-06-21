import numpy as np
import pandas as pd
import tqdm
import json
import argparse
from pathlib import Path
from einops import rearrange


def normalize_feature_keys(keys):
    if isinstance(keys, str):
        keys = [key.strip() for key in keys.split(",") if key.strip()]
    elif isinstance(keys, (list, tuple)):
        keys = [str(key).strip() for key in keys if str(key).strip()]
    else:
        raise TypeError(f"Unsupported feature key type: {type(keys)}")

    if not keys:
        raise ValueError("Feature keys are empty")

    return keys


def load_data(data_path, key="action"):
    data = pd.read_parquet(data_path)
    keys = normalize_feature_keys(key)
    features = [np.stack([data[single_key][i] for i in range(data[single_key].shape[0])]) for single_key in keys]
    if len(features) == 1:
        return features[0]
    return np.concatenate(features, axis=1)


def cal_statistic(data, _filter=True):
    q99 = np.percentile(data, 99, axis=0)
    q01 = np.percentile(data,  1, axis=0)
    if _filter:
        data_mask = (data>=q01) & (data <= q99)
        data_mask = data_mask.min(axis=1)
        data = data[data_mask, :]
    means = np.mean(data, axis=0)
    stds = np.std(data, axis=0)
    return means, stds, q99, q01


def get_statistics(
    data_root,
    data_name,
    data_type,
    save_path,
    action_key="action",
    state_key="observation.state",
    ft_state_key=None,
    nrnd=50000,
    _filter=True,
):
    
    assert(data_type in ["joint", "eef"])
    state_key = normalize_feature_keys(state_key)

    data_path_list = sorted(Path(data_root).rglob("episode_*.parquet"))
    if not data_path_list:
        raise FileNotFoundError(f"No Parquet files found in {data_root}")
    if nrnd <= len(data_path_list):
        data_path_list = np.random.choice(data_path_list, nrnd)

    data_list = []
    state_list = []
    delta_data_list = []
    ee_ft_list = []
    for data_path in tqdm.tqdm(data_path_list):
        data = load_data(data_path, action_key)
        data_list.append(data)
        delta_data = data[1:] - data[:-1]
        delta_data_list.append(delta_data)
        state = load_data(data_path, state_key)
        state_list.append(state)
        if ft_state_key:
            ee_ft = load_data(data_path, ft_state_key)
            ee_ft_list.append(ee_ft)

    data_list = np.concatenate(data_list, axis=0)
    assert(len(data_list.shape)==2)
    means, stds, q99, q01 = cal_statistic(data_list, _filter=_filter)

    delta_data_list = np.concatenate(delta_data_list, axis=0)
    assert(len(delta_data_list.shape)==2)
    delta_means, delta_stds, delta_q99, delta_q01 = cal_statistic(delta_data_list, _filter=_filter)

    state_list = np.concatenate(state_list, axis=0)
    assert(len(state_list.shape)==2)
    state_means, state_stds, state_q99, state_q01 = cal_statistic(state_list, _filter=_filter)

    statistics_info = dict({
        data_name+"_"+data_type:dict({
            "mean": means.tolist(),
            "std": stds.tolist(),
            "q99": q99.tolist(),
            "q01": q01.tolist(),
        }),
        data_name+"_delta_"+data_type:dict({
            "mean": delta_means.tolist(),
            "std": delta_stds.tolist(),
            "q99": delta_q99.tolist(),
            "q01": delta_q01.tolist(),
        }),
        data_name+"_state_"+data_type:dict({
            "mean": state_means.tolist(),
            "std": state_stds.tolist(),
            "q99": state_q99.tolist(),
            "q01": state_q01.tolist(),
        }),
    })

    if ft_state_key:
        ee_ft_list = np.concatenate(ee_ft_list, axis=0)
        if len(ee_ft_list.shape) != 2 or ee_ft_list.shape[1] % 6 != 0:
            raise ValueError("The flattened F/T feature must have shape [N, T * 6].")
        ee_ft_list = rearrange(ee_ft_list, "n (t c) -> (n t) c", c=6)
        ee_ft_means, ee_ft_stds, ee_ft_q99, ee_ft_q01 = cal_statistic(ee_ft_list, _filter=_filter)
        statistics_info[data_name + "_ee_ft"] = {
            "mean": ee_ft_means.tolist(),
            "std": ee_ft_stds.tolist(),
            "q99": ee_ft_q99.tolist(),
            "q01": ee_ft_q01.tolist(),
        }

    with open(save_path, "w") as f:
        json.dump(statistics_info, f, indent=4)




if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--data_name', required=True)
    parser.add_argument('--data_type', choices=("joint", "eef"), default="joint")
    parser.add_argument('--action_key', default="action")
    parser.add_argument('--state_key', default="observation.state", help="Single state key, comma-separated keys, or repeated list when called programmatically")
    parser.add_argument('--save_path', required=True)
    parser.add_argument('--ft_state_key', default=None, help="Optional flattened F/T history column")

    args = parser.parse_args()

    get_statistics(
        args.data_root,
        args.data_name,
        args.data_type,
        args.save_path,
        action_key=args.action_key,
        state_key=args.state_key,
        ft_state_key=args.ft_state_key,
    )
