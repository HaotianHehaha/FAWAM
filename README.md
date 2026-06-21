# FAWAM: Force-Aware World Action Models for Closed-Loop Contact-Rich Manipulation

<div id="top" align="center">

<a href="https://arxiv.org/pdf/2606.08555"><img src="https://img.shields.io/badge/arXiv-2606.08555-b31b1b.svg" alt="arXiv"></a>&nbsp;
<a href="https://fawam.github.io/"><img src="https://img.shields.io/badge/Project-FAWAM-blue" alt="Project Page"></a>

</div>

This repository provides the official implementation of **FAWAM: Force-Aware World Action Models for Closed-Loop Contact-Rich Manipulation**. FAWAM is built upon [Genie Envisioner](https://github.com/AgibotTech/Genie-Envisioner) and learns action generation from multi-view visual observations, robot states, and force/torque (F/T) signals.

## Release scope

This release currently contains the training and inference code for the **Force-Envisioned Action Model**, including task-specific video adaptation, force-aware action post-training, and online policy serving.
The **Force-Guided Residual Correction** code is still being organized and will be released in a future update.

## Getting started

### Environment

Please first configure the `genie_envisioner` environment following [Genie Envisioner](https://github.com/AgibotTech/Genie-Envisioner):

```bash
git clone https://github.com/AgibotTech/Genie-Envisioner.git
cd Genie-Envisioner

conda create -n genie_envisioner python=3.10.4
conda activate genie_envisioner
pip install -r requirements.txt
```

Then install the additional dependencies required by FAWAM:

```bash
cd /path/to/FAWAM
pip install -r requirements.txt
```

All subsequent commands should be executed from the FAWAM repository root with the `genie_envisioner` environment activated.

### Pretrained weights

Download the tokenizer, text encoder, and VAE from [LTX-Video](https://huggingface.co/Lightricks/LTX-Video), together with the GE-Base checkpoint from [Genie Envisioner](https://huggingface.co/agibot-world/Genie-Envisioner):

```text
weights/
├── ltx_video/
│   ├── model_index.json
│   ├── tokenizer/
│   ├── text_encoder/
│   └── vae/
└── ge_base/
    └── GE_base_fast_v0.1.safetensors
```

Update the corresponding paths in the experiment configuration:

```yaml
pretrained_model_name_or_path: /path/to/weights/ltx_video
diffusion_model:
  model_path: /path/to/weights/ge_base/GE_base_fast_v0.1.safetensors
```

## Data preparation

### Dataset format

FAWAM uses an episode-based LeRobot-style dataset. `data_roots` should point to the directory containing the domain folder specified by `domains`.

```text
DATA_ROOT/
└── DATASET_NAME/
    ├── meta/
    │   ├── info.json
    │   ├── tasks.jsonl
    │   └── episodes.jsonl
    ├── data/
    │   └── chunk-000/
    │       ├── episode_000000.parquet
    │       └── episode_000001.parquet
    └── videos/
        ├── wrist/
        │   └── chunk-000/episode_000000.mp4
        ├── side_1/
        │   └── chunk-000/episode_000000.mp4
        └── side_2/
            └── chunk-000/episode_000000.mp4
```

Each row in an episode Parquet file corresponds to one control step. The model uses the following fields:

| Field | Shape | Description |
| --- | --- | --- |
| `action` | `[action_dim]` | Robot action target |
| configured state field(s) | `[state_dim]` | Robot state used for conditioning |
| configured F/T field | `[history_steps × 6]` | Flattened force/torque history |

Field names are configured through `action_key`, `state_key`, `ft_state_key`, and `force_target_key`. Multiple state fields can be provided as a YAML list and are concatenated in the listed order. The camera names in `valid_cam` must match the directories under `videos/`.

For F/T input, `diffusion_model.config.ft_input_dim` must equal `history_steps × 6`. For example, a 60-step F/T history requires `ft_input_dim: 360`.

### Dataset statistics

Compute normalization statistics from the training data and use the same file for training, validation, and inference:

```bash
python scripts/get_statistics.py \
  --data_root /path/to/DATA_ROOT/DATASET_NAME/data \
  --data_name DATASET_NAME \
  --data_type eef \
  --action_key action \
  --state_key observation.state.ee_pose,observation.state.q \
  --ft_state_key observation.state.wrench_filtered_chunk \
  --save_path /path/to/DATA_ROOT/DATASET_NAME/meta/statistics.json
```

The generated file contains the following entries:

```text
DATASET_NAME_eef
DATASET_NAME_delta_eef
DATASET_NAME_state_eef
DATASET_NAME_ee_ft
```

Set the statistics file in both dataset splits:

```yaml
data:
  train:
    stat_file: /path/to/statistics.json
  val:
    stat_file: /path/to/statistics.json
```

## Training

FAWAM training consists of two stages. Before launching a job, copy the closest configuration under `configs/ltx_model/` and update the weight paths, output directory, dataset root, domain name, camera names, state/action fields, statistics file, and model dimensions.

### Stage 1: task-specific video adaptation

The video model is adapted to the target robot and task before action post-training. Use the following settings:

```yaml
return_action: false
return_video: true
train_mode: video_only
diffusion_model:
  config:
    action_expert: false
```

Launch training with:

```bash
bash scripts/train.sh \
  main.py \
  configs/wipe_vase/video_model_wipe_vase.yaml \
  runner/ge_trainer.py
```

### Stage 2: force-aware action post-training

Set `diffusion_model.model_path` to the video-adapted checkpoint and enable the action expert, F/T encoder, and optional force prediction according to the selected configuration:

```yaml
return_action: true
return_force: true
return_video: false
train_mode: action_only
diffusion_model:
  config:
    action_expert: true
    use_ft_encoder: true
    joint_action_force: true
```

Launch training with:

```bash
bash scripts/train.sh \
  main.py \
  configs/wipe_vase/policy_model_wipe_vase_ft.yaml \
  runner/ge_trainer_ft.py
```

Checkpoints are saved under `output_dir/<timestamp>/step_<step>/`.

## Inference

Start the Force-Envisioned Action Model server by specifying the configuration, checkpoint, and domain:

```bash
bash web_infer_scripts/run_server.sh
```

Test the server with the included synthetic client:

```bash
bash web_infer_scripts/run_simple_client.sh
```

The client request contains multi-view RGB observations, the current robot state, task instruction, execution step, and optional F/T history. Robot-specific action limits and safety checks must be applied before deploying the predicted actions on real hardware.

## License

This project is released under the [MIT License](LICENSE). Third-party models, datasets, and code are subject to their respective licenses.

## Acknowledgements

This work builds upon [Genie Envisioner](https://github.com/AgibotTech/Genie-Envisioner), [LTX-Video](https://github.com/Lightricks/LTX-Video), Hugging Face Diffusers, Accelerate, and the LeRobot data format.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{he2026fawam,
  title         = {FAWAM: Force-Aware World Action Models for Closed-Loop Contact-Rich Manipulation},
  author        = {Haotian He and Zeyu Yan and Qipeng Liu and Ning Guo and Wenzhao Lian},
  year          = {2026},
  eprint        = {2606.08555},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2606.08555}
}
```

