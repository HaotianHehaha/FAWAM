import random
import traceback

import numpy as np
import pandas as pd
import torch
from einops import rearrange

from data.lerobot_like_dataset import CustomLeRobotDataset
from utils import zero_rank_print


class CustomLeRobotTraverseDataset(CustomLeRobotDataset):
    def __init__(self, *args, window_stride=1, samples_per_episode=None, **kwargs):
        # Traverse mode enumerates temporal windows directly, so samples_per_episode is ignored.
        super().__init__(*args, samples_per_episode=1, **kwargs)

        if samples_per_episode not in (None, 1):
            zero_rank_print(
                f"[CustomLeRobotTraverseDataset] ignore samples_per_episode={samples_per_episode}; "
                "traverse dataset expands all valid windows instead."
            )

        self.window_stride = max(1, int(window_stride))
        self.traverse_index = []
        self.short_episode_count = 0
        self._build_traverse_index()

    def _enumerate_chunk_ends(self, total_frames):
        total_frames = int(total_frames)
        max_start = total_frames - self.action_chunk

        if max_start >= 1:
            starts = list(range(1, max_start + 1, self.window_stride))
            if starts[-1] != max_start:
                starts.append(max_start)
            return [start + self.action_chunk for start in starts]

        # Keep a single fallback sample for very short episodes instead of dropping them.
        self.short_episode_count += 1
        return [max(self.action_chunk + 1, total_frames)]

    def _build_traverse_index(self):
        self.traverse_index = []
        self.short_episode_count = 0

        for episode_idx, item in enumerate(self.dataset):
            total_frames = int(item[7])
            for chunk_end in self._enumerate_chunk_ends(total_frames):
                self.traverse_index.append((episode_idx, int(chunk_end)))

        self.length = len(self.traverse_index)
        zero_rank_print(
            f"traverse data scale: base_episodes={self.base_length}, "
            f"window_stride={self.window_stride}, effective_windows={self.length}, "
            f"short_episodes={self.short_episode_count}"
        )

    def _get_frame_indexes_from_chunk_end(self, total_frames, chunk_end):
        if self.fix_sidx is not None and self.fix_mem_idx is not None:
            action_indexes = list(range(self.fix_sidx, self.fix_sidx + self.action_chunk))
            frame_indexes = action_indexes[:: self.video_temporal_stride]
            action_indexes = np.clip(action_indexes, a_min=0, a_max=total_frames - 1).tolist()
            frame_indexes = np.clip(frame_indexes, a_min=0, a_max=total_frames - 1).tolist()
            mem_indexes = np.clip(self.fix_mem_idx, a_min=0, a_max=total_frames - 1).tolist()
            return mem_indexes + frame_indexes, mem_indexes + action_indexes

        min_chunk_end = self.action_chunk + 1
        max_chunk_end = max(min_chunk_end, int(total_frames))
        chunk_end = max(min_chunk_end, min(int(chunk_end), max_chunk_end))

        indexes_start = max(-self.n_previous, chunk_end - self.sample_n_frames)
        indexes = np.array(list(range(indexes_start, chunk_end)))
        indexes = np.clip(indexes, a_min=1, a_max=max(1, total_frames - 1)).tolist()
        video_end = indexes[-self.action_chunk :]
        mem_candidates = indexes[: -self.action_chunk]

        if len(mem_candidates) < self.n_previous - 1:
            mem_candidates = [1] * (self.n_previous - 1) + mem_candidates

        if self.previous_pick_mode == "uniform":
            mem_indexes = [
                mem_candidates[int(i)] for i in np.linspace(0, len(mem_candidates) - 1, self.n_previous).tolist()
            ]
        elif self.previous_pick_mode == "random":
            mem_indexes = [
                mem_candidates[i]
                for i in sorted(
                    np.random.choice(
                        list(range(0, len(mem_candidates) - 1)),
                        size=self.n_previous - 1,
                        replace=False,
                    ).tolist()
                )
            ] + [mem_candidates[-1]]
        else:
            raise NotImplementedError(f"unsupported previous_pick_mode: {self.previous_pick_mode}")

        if not self.ignore_seek:
            frame_indexes = mem_indexes + video_end[self.video_temporal_stride - 1 :: self.video_temporal_stride]
        else:
            frame_indexes = mem_indexes + mem_indexes[-1:]

        action_indexes = mem_indexes + video_end
        return frame_indexes, action_indexes

    def _resolve_episode_and_chunk_end(self, idx):
        if self.fix_epiidx is not None:
            episode_idx = int(self.fix_epiidx)
            if episode_idx < 0 or episode_idx >= self.base_length:
                raise IndexError(f"fix_epiidx={episode_idx} out of range for dataset size {self.base_length}")

            total_frames = int(self.dataset[episode_idx][7])
            if self.fix_sidx is not None:
                chunk_end = int(self.fix_sidx) + self.action_chunk
            else:
                chunk_end = self._enumerate_chunk_ends(total_frames)[0]
            return episode_idx, chunk_end

        if idx < 0 or idx >= self.length:
            raise IndexError(f"idx={idx} out of range for traverse dataset size {self.length}")
        return self.traverse_index[idx]

    def get_batch(self, idx):
        episode_idx, chunk_end = self._resolve_episode_and_chunk_end(idx)

        video_path = self.dataset[episode_idx][0]
        parquet_path = self.dataset[episode_idx][2]
        domain_name = self.dataset[episode_idx][3]
        caption = self.dataset[episode_idx][6]
        total_frames = self.dataset[episode_idx][7]

        sample_size, specific_transforms_resize, specific_transforms_norm = self.get_transform()
        vid_indexes, indexes = self._get_frame_indexes_from_chunk_end(total_frames, chunk_end)

        data = pd.read_parquet(parquet_path)

        action_mean, action_std = self.get_action_bias_std(domain_name)
        state_mean, state_std = self.get_action_bias_std(domain_name + "_state")

        try:
            action = np.stack([data[self.action_key][i] for i in range(data[self.action_key].shape[0])])
            state = self.load_state_array(data)
            if self.ft_state_key is not None:
                ft_state = np.stack([data[self.ft_state_key][i] for i in range(data[self.ft_state_key].shape[0])])
            if self.force_target_keys is not None:
                if self.ft_state_key is not None and self.force_target_key == self.ft_state_key:
                    force_source = ft_state
                else:
                    force_source = self._load_feature_array(data, self.force_target_keys)
        except Exception as exc:
            raise ValueError(
                "We currently only support action and state data with the shape of T*C!"
            ) from exc

        if self.action_dim is not None:
            action = action[:, : self.action_dim]

        action = action.astype(np.float32)
        state = state.astype(np.float32)
        state = torch.FloatTensor(state)[indexes][self.n_previous - 1 : self.n_previous]
        state = (state - state_mean) / state_std

        if self.ft_state_key is not None:
            ft_state = ft_state.astype(np.float32)
            ft_state = torch.FloatTensor(ft_state)[indexes][self.n_previous - 1 : self.n_previous]
            batch, length = ft_state.shape
            length = length // 6
            ft_state_mean, ft_state_std = (
                torch.tensor(self.StatisticInfo[domain_name + "_" + "ee_ft"]["mean"]).unsqueeze(0),
                torch.tensor(self.StatisticInfo[domain_name + "_" + "ee_ft"]["std"]).unsqueeze(0) + 1e-6,
            )
            ft_state = rearrange(ft_state, "b (l c) -> (b l) c", c=6)
            ft_state = (ft_state - ft_state_mean) / ft_state_std
            ft_state = rearrange(ft_state, "(b l) c -> b (l c)", l=length, c=6)

        if self.force_target_keys is not None:
            force_targets = self.extract_force_targets(force_source, indexes, domain_name)

        if self.action_type == "absolute":
            action = action[indexes].astype(np.float32)
            action = torch.FloatTensor(action)
            if self.action_dim is not None:
                action_mean = action_mean[:, : self.action_dim]
                action_std = action_std[:, : self.action_dim]
            action = (action - action_mean) / action_std

        elif self.action_type == "delta":
            delta_act_meanv, delta_act_stdv = self.get_action_bias_std(domain_name + "_delta")
            if self.action_dim is not None:
                delta_act_meanv = delta_act_meanv[:, : self.action_dim]
                delta_act_stdv = delta_act_stdv[:, : self.action_dim]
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
            if self.action_dim is not None:
                action_mean = action_mean[:, : self.action_dim]
                action_std = action_std[:, : self.action_dim]
            action = (action - action_mean) / action_std
            if self.action_dim is not None:
                state = state[..., : self.action_dim]
            action = action - state

        else:
            raise NotImplementedError

        videos = self.seek_mp4(video_path, self.valid_cam, vid_indexes)
        videos, _ = self.transform_video(videos, specific_transforms_resize, None, sample_size)
        videos = self.normalize_video(videos, specific_transforms_norm)

        outputs = [videos, action, caption, state]
        if self.ft_state_key is not None:
            outputs.append(ft_state)
        if self.force_target_keys is not None:
            outputs.append(force_targets)
        return tuple(outputs)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.length == 0:
            raise IndexError("Empty traverse dataset")

        has_ft = self.ft_state_key is not None
        has_force_targets = self.force_target_keys is not None

        while True:
            try:
                batch_data = self.get_batch(idx)
                break
            except Exception:
                traceback.print_exc()
                idx = random.randint(0, self.length - 1)

        cursor = 0
        video, actions, caption, state = batch_data[cursor : cursor + 4]
        cursor += 4
        sample = dict(video=video, actions=actions, caption=caption, state=state)
        if has_ft:
            sample["ft_state"] = batch_data[cursor]
            cursor += 1
        if has_force_targets:
            sample["force_targets"] = batch_data[cursor]
        return sample
