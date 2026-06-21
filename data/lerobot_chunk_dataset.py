import sys
import os
import io
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import traceback
import json
import random
import math
import numpy as np
import pandas as pd

import torch
from torch.utils.data.dataset import Dataset
from einops import rearrange
import glob
from moviepy.editor import VideoFileClip
import torchvision.transforms as transforms
from tqdm import tqdm
import torch.nn.functional as F
import cv2
from PIL import Image

from data.utils.statistics import StatisticInfo
from utils import zero_rank_print
from data.utils.utils import intrinsic_transform, gen_crop_config, intrin_crop_transform


def _normalize_tasks(tasks_value):
    if isinstance(tasks_value, np.ndarray):
        tasks = tasks_value.tolist()
    elif isinstance(tasks_value, (list, tuple)):
        tasks = list(tasks_value)
    else:
        tasks = [str(tasks_value)]
    return [str(t) for t in tasks]


def _split_dataset_items(dataset, split_ratio, split_seed, train_dataset, split_by_episode):
    if split_ratio is None:
        return dataset
    if split_ratio <= 0 or split_ratio >= 1:
        return dataset
    if len(dataset) < 2:
        return dataset

    rng = random.Random(split_seed)

    if split_by_episode:
        episode_keys = []
        for item in dataset:
            domain_name = item[3]
            episode_index = item[8] if len(item) > 8 else None
            if episode_index is None:
                episode_index = len(episode_keys)
            episode_keys.append((domain_name, int(episode_index)))

        unique_keys = sorted(set(episode_keys))
        if len(unique_keys) < 2:
            return dataset

        rng.shuffle(unique_keys)
        n_train = int(len(unique_keys) * split_ratio)
        n_train = max(1, min(len(unique_keys) - 1, n_train))
        train_keys = set(unique_keys[:n_train])

        if train_dataset:
            return [item for item, key in zip(dataset, episode_keys) if key in train_keys]
        return [item for item, key in zip(dataset, episode_keys) if key not in train_keys]

    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    n_train = int(len(indices) * split_ratio)
    n_train = max(1, min(len(indices) - 1, n_train))
    train_indices = set(indices[:n_train])
    if train_dataset:
        return [dataset[i] for i in range(len(dataset)) if i in train_indices]
    return [dataset[i] for i in range(len(dataset)) if i not in train_indices]


class CustomLeRobotChunkDataset(Dataset):
    def __init__(
        self,
        data_roots,
        domains,
        task_recap_file=None,
        step_recap_file=None,
        sample_size=(192, 256),
        sample_n_frames=64,
        preprocess='resize',
        valid_cam=('observation.images.top_head', 'observation.images.hand_left', 'observation.images.hand_right'),
        chunk=1,
        action_chunk=None,
        n_previous=-1,
        previous_pick_mode='uniform',
        random_crop=True,
        dataset_info_cache_path=None,
        action_type='absolute',
        action_space='joint',
        ignore_seek=False,
        train_dataset=True,
        action_key='action',
        state_key='observation.state',
        use_unified_prompt=False,
        unified_prompt='best quality, consistent and smooth motion, realistic, clear and distinct.',
        fix_epiidx=None,
        fix_sidx=None,
        fix_mem_idx=None,
        stat_file=None,
        split_ratio=None,
        split_seed=0,
        split_by_episode=True,
    ):
        """
        LeRobot chunked dataset reader.

        Expected layout:
          <data_root>/<domain>/meta/episodes/chunk-*/file-*.parquet
          <data_root>/<domain>/data/chunk-*/file-*.parquet
          <data_root>/<domain>/videos/<cam>/chunk-*/file-*.mp4

        split_ratio: train split ratio (0-1); when set, val uses the complement
        split_seed: random seed for split
        split_by_episode: split by episode_index if True, else by dataset index
        """
        zero_rank_print("loading annotations...")

        assert action_type in ["delta", "absolute", "relative"]
        self.action_type = action_type
        assert action_space in ["eef", "joint"]
        self.action_space = action_space

        self.action_key = action_key
        self.state_key = state_key

        self.random_crop = random_crop

        if not isinstance(valid_cam, (list, tuple)):
            valid_cam = [valid_cam]
        self.valid_cam = list(valid_cam)

        if len(data_roots) == 1 and len(domains) > 1:
            data_roots = data_roots * len(domains)
        self.data_roots = data_roots
        self.dataset = []

        if dataset_info_cache_path is not None and os.path.exists(dataset_info_cache_path):
            zero_rank_print(f"Load Cache Dataset Information from {dataset_info_cache_path}")
            with open(dataset_info_cache_path, "r") as f:
                self.dataset = json.load(f)
        else:
            for _data_root, _domain_name in zip(self.data_roots, domains):
                print(f"Loading {_domain_name} data from {_data_root}")

                domain_root = os.path.join(_data_root, _domain_name)
                meta_folder = os.path.join(domain_root, "meta")
                data_folder = os.path.join(domain_root, "data")
                video_folder = os.path.join(domain_root, "videos")

                episodes_root = os.path.join(meta_folder, "episodes")
                episode_files = sorted(glob.glob(os.path.join(episodes_root, "**", "file-*.parquet"), recursive=True))
                if not episode_files:
                    raise FileNotFoundError(f"No episode parquet found under {episodes_root}")

                episodes_df = pd.concat([pd.read_parquet(p) for p in episode_files], ignore_index=True)

                for _, row in tqdm(episodes_df.iterrows(), total=len(episodes_df)):
                    episode_index = int(row["episode_index"])
                    length = int(row["length"])

                    tasks = _normalize_tasks(row.get("tasks", "task_0"))
                    if len(tasks) > 1:
                        task_caption = random.choice(tasks)
                    else:
                        task_caption = tasks[0]

                    data_chunk = int(row["data/chunk_index"])
                    data_file = int(row["data/file_index"])
                    data_path = os.path.join(data_folder, f"chunk-{data_chunk:03d}", f"file-{data_file:03d}.parquet")

                    cam_segments = {}
                    for cam in self.valid_cam:
                        chunk_key = f"videos/{cam}/chunk_index"
                        file_key = f"videos/{cam}/file_index"
                        from_key = f"videos/{cam}/from_timestamp"
                        if chunk_key not in row or file_key not in row or from_key not in row:
                            raise KeyError(f"Missing video metadata for camera {cam} in episodes parquet")
                        cam_chunk = int(row[chunk_key])
                        cam_file = int(row[file_key])
                        cam_from = float(row[from_key])
                        video_path = os.path.join(video_folder, cam, f"chunk-{cam_chunk:03d}", f"file-{cam_file:03d}.mp4")
                        cam_segments[cam] = {
                            "video_path": video_path,
                            "offset": cam_from,
                        }

                    info = [
                        video_folder,
                        None,
                        data_path,
                        _domain_name,
                        "",
                        None,
                        task_caption,
                        length,
                        episode_index,
                        cam_segments,
                    ]
                    self.dataset.append(info)

        self.dataset = _split_dataset_items(
            self.dataset,
            split_ratio,
            split_seed,
            train_dataset,
            split_by_episode,
        )

        if dataset_info_cache_path is not None and not os.path.exists(dataset_info_cache_path):
            os.makedirs(os.path.dirname(dataset_info_cache_path), exist_ok=True)
            zero_rank_print(f"Save Cache Dataset Information to {dataset_info_cache_path}")
            with open(dataset_info_cache_path, "w") as f:
                json.dump(self.dataset, f)

        self.length = len(self.dataset)
        zero_rank_print(f"data scale: {self.length}")

        self.chunk = chunk
        if action_chunk is None:
            action_chunk = chunk
        self.action_chunk = action_chunk
        self.video_temporal_stride = self.action_chunk // self.chunk
        assert self.chunk * self.video_temporal_stride == self.action_chunk
        self.n_previous = n_previous
        self.previous_pick_mode = previous_pick_mode

        self.sample_n_frames = sample_n_frames
        self.sample_size = sample_size

        self.preprocess = preprocess
        if preprocess == 'center_crop_resize':
            self.pixel_transforms_resize = transforms.Compose([
                transforms.Resize(min(sample_size)),
                transforms.CenterCrop(sample_size),
            ])
        elif preprocess == 'resize':
            self.pixel_transforms_resize = transforms.Compose([
                transforms.Resize(sample_size),
            ])
        else:
            raise NotImplementedError(f"unsupported preprocess: {preprocess}")

        if random_crop:
            self.pixel_transforms_crop = transforms.RandomCrop(sample_size)
        else:
            self.pixel_transforms_crop = None

        self.pixel_transforms_norm = transforms.Normalize([0.5] * 3, [0.5] * 3)

        self.task_recap_map = None
        if task_recap_file is not None:
            with open(task_recap_file, 'r', encoding='UTF-8') as f:
                self.task_recap_map = json.load(f)

        self.step_recap_map = None
        if step_recap_file is not None:
            with open(step_recap_file, 'r', encoding='UTF-8') as f:
                self.step_recap_map = json.load(f)

        self.use_unified_prompt = use_unified_prompt

        self.fix_epiidx = fix_epiidx
        self.fix_sidx = fix_sidx
        self.fix_mem_idx = fix_mem_idx

        self.StatisticInfo = StatisticInfo
        if stat_file is not None:
            with open(stat_file, "r") as f:
                self.StatisticInfo = json.load(f)

        self.ignore_seek = ignore_seek
        self._data_cache_path = None
        self._data_cache_df = None

    def get_frame_indexes(self, total_frames):
        if self.fix_sidx is not None and self.fix_mem_idx is not None:
            action_indexes = list(range(self.fix_sidx, self.fix_sidx + self.action_chunk))
            frame_indexes = action_indexes[::self.video_temporal_stride]
            action_indexes = np.clip(action_indexes, a_min=0, a_max=total_frames - 1)
            frame_indexes = np.clip(frame_indexes, a_min=0, a_max=total_frames - 1)
            return self.fix_mem_idx + frame_indexes, self.fix_mem_idx + action_indexes

        chunk_end = random.randint(self.action_chunk, total_frames + self.action_chunk)

        indexes_start = max(-self.n_previous, chunk_end - self.sample_n_frames)
        indexes = np.array(list(range(indexes_start, chunk_end)))
        indexes = np.clip(indexes, a_min=1, a_max=total_frames - 1).tolist()
        video_end = indexes[-self.action_chunk:]
        mem_candidates = indexes[:-self.action_chunk]
        if len(mem_candidates) < self.n_previous - 1:
            mem_candidates = [1] * (self.n_previous - 1) + mem_candidates

        if self.previous_pick_mode == 'uniform':
            mem_indexes = [mem_candidates[int(i)] for i in np.linspace(0, len(mem_candidates) - 1, self.n_previous).tolist()]
        elif self.previous_pick_mode == 'random':
            mem_indexes = [mem_candidates[i] for i in sorted(np.random.choice(list(range(0, len(mem_candidates) - 1)), size=self.n_previous - 1, replace=False).tolist())] + [mem_candidates[-1]]
        else:
            raise NotImplementedError(f"unsupported previous_pick_mode: {self.previous_pick_mode}")

        if not self.ignore_seek:
            frame_indexes = mem_indexes + video_end[self.video_temporal_stride - 1::self.video_temporal_stride]
        else:
            frame_indexes = mem_indexes + mem_indexes[-1:]

        action_indexes = mem_indexes + video_end
        return frame_indexes, action_indexes

    def get_action_bias_std(self, domain_name):
        mean = torch.tensor(self.StatisticInfo[domain_name + "_" + self.action_space]['mean']).unsqueeze(0)
        std = torch.tensor(self.StatisticInfo[domain_name + "_" + self.action_space]['std']).unsqueeze(0) + 1e-6
        return mean, std

    def _load_data(self, parquet_path):
        if parquet_path == self._data_cache_path and self._data_cache_df is not None:
            return self._data_cache_df
        df = pd.read_parquet(parquet_path)
        self._data_cache_path = parquet_path
        self._data_cache_df = df
        return df

    def seek_mp4(self, cam_segments, cam_name_list, slices):
        video_list = []
        for cam_name in cam_name_list:
            segment = cam_segments[cam_name]
            video_reader = VideoFileClip(segment["video_path"])
            fps = video_reader.fps
            offset = segment["offset"]
            video = []
            for idx in slices:
                video.append(video_reader.get_frame(offset + float(idx) / fps))
            video = torch.from_numpy(np.stack(video)).permute(3, 0, 1, 2).contiguous()
            video = video.float() / 255.
            video_reader.close()
            video_list.append(video)
        return video_list

    def get_transform(self):
        return self.sample_size, self.pixel_transforms_resize, self.pixel_transforms_norm

    def transform_video(self, videos, specific_transforms_resize, intrinsics, sample_size):
        """
        Crop (optional) and resize the videos; mirrors lerobot_like_dataset behavior.
        """
        v = len(videos)
        new_videos = []
        new_intrinsics = []
        for iv in range(v):
            video = videos[iv]
            c, t, h, w = video.shape
            if self.random_crop:
                h_start, w_start, h_crop, w_crop = gen_crop_config(video)
                video = video[:, :, h_start:h_start + h_crop, w_start:w_start + w_crop]
                if intrinsics is not None:
                    intrinsic = intrin_crop_transform(intrinsics[iv], h_start, w_start)
                h, w = h_crop, w_crop
            if intrinsics is not None:
                intrinsic = intrinsic_transform(intrinsic, (h, w), sample_size, self.preprocess)
                new_intrinsics.append(intrinsic)
            video = specific_transforms_resize(video)
            new_videos.append(video)
        new_videos = torch.stack(new_videos, dim=1)
        if len(new_intrinsics) > 0:
            new_intrinsics = torch.stack(new_intrinsics, dim=0)
        else:
            new_intrinsics = None
        return new_videos, new_intrinsics

    def normalize_video(self, video, specific_transforms_norm):
        """
        Input video should have shape (c, v, t, h, w).
        """
        c, v, t, h, w = video.shape
        video = specific_transforms_norm(video.permute(1, 2, 0, 3, 4).reshape(-1, c, h, w))
        video = video.reshape(v, t, c, h, w).permute(2, 0, 1, 3, 4)
        return video

    def get_batch(self, idx):
        parquet_path = self.dataset[idx][2]
        domain_name = self.dataset[idx][3]
        caption = self.dataset[idx][6]
        total_frames = self.dataset[idx][7]
        episode_index = self.dataset[idx][8]
        cam_segments = self.dataset[idx][9]

        sample_size, specific_transforms_resize, specific_transforms_norm = self.get_transform()
        vid_indexes, indexes = self.get_frame_indexes(total_frames)

        data = self._load_data(parquet_path)
        data = data[data["episode_index"] == episode_index]

        action_mean, action_std = self.get_action_bias_std(domain_name)
        state_mean, state_std = self.get_action_bias_std(domain_name + "_state")

        try:
            action_series = data[self.action_key]
            state_series = data[self.state_key]
            action = np.stack([action_series.iloc[i] for i in range(action_series.shape[0])])
            state = np.stack([state_series.iloc[i] for i in range(state_series.shape[0])])
        except Exception as exc:
            raise ValueError("We currently only support action and state data with the shape of T*C!") from exc

        action = action.astype(np.float32)
        state = state.astype(np.float32)
        state = torch.FloatTensor(state)[indexes][self.n_previous - 1:self.n_previous]
        state = (state - state_mean) / state_std

        if self.action_type == "absolute":
            action = action[indexes].astype(np.float32)
            action = torch.FloatTensor(action)
            action = (action - action_mean) / action_std
        elif self.action_type == "delta":
            delta_act_meanv, delta_act_stdv = self.get_action_bias_std(domain_name + "_delta")
            action_curr = torch.FloatTensor(action[indexes].astype(np.float32))
            action_last = torch.FloatTensor(action[[_ - 1 for _ in indexes]].astype(np.float32))
            delta_action = action_curr - action_last
            for eff_idx in (6, 13):
                if delta_action.shape[1] > eff_idx:
                    delta_action[:, eff_idx] = action_last[:, eff_idx]
            delta_action = (delta_action - delta_act_meanv) / delta_act_stdv
            action = delta_action
        elif self.action_type == "relative":
            action_curr = action[indexes].astype(np.float32)
            action = torch.FloatTensor(action_curr)
            action = (action - action_mean) / action_std
            action = action - state
        else:
            raise NotImplementedError

        videos = self.seek_mp4(cam_segments, self.valid_cam, vid_indexes)
        videos, _ = self.transform_video(videos, specific_transforms_resize, None, sample_size)
        videos = self.normalize_video(videos, specific_transforms_norm)

        return videos, action, caption, state

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.fix_epiidx is not None:
            video, actions, caption, state = self.get_batch(self.fix_epiidx)
        else:
            while True:
                try:
                    video, actions, caption, state = self.get_batch(idx)
                    break
                except Exception:
                    traceback.print_exc()
                    idx = random.randint(0, self.length - 1)

        sample = dict(
            video=video,
            actions=actions,
            caption=caption,
            state=state,
        )
        return sample
