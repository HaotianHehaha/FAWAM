import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="FAWAM training and inference entry point.")
    parser.add_argument("--config_file", type=str, required=True, help="Path to a YAML config file.")
    parser.add_argument("--runner_class_path", type=str, default="runner/ge_trainer.py")
    parser.add_argument("--runner_class", type=str, default="Trainer")
    parser.add_argument("--mode", choices=("train", "infer"), default="train")
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--n_validation", type=int, default=1)
    parser.add_argument("--n_chunk_action", type=int, default=1)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--domain_name", type=str, default="agibotworld")
    return parser.parse_args()


def main():
    args = parse_args()
    from utils import import_custom_class

    runner_cls = import_custom_class(args.runner_class, args.runner_class_path)

    if args.mode == "train":
        runner = runner_cls(args.config_file)
        runner.prepare_dataset()
        runner.prepare_models()
        runner.prepare_trainable_parameters()
        runner.prepare_optimizer()
        runner.prepare_for_training()
        runner.prepare_trackers()
        runner.train()
        return

    runner = runner_cls(args.config_file, output_dir=args.output_path)
    if args.checkpoint_path is not None:
        runner.args.load_weights = True
        runner.args.load_diffusion_model_weights = True
        runner.args.diffusion_model["model_path"] = args.checkpoint_path
    if hasattr(runner, "save_config_snapshot"):
        runner.save_config_snapshot()
    runner.prepare_val_dataset()
    runner.prepare_models()
    runner.infer(
        n_chunk_action=args.n_chunk_action,
        n_validation=args.n_validation,
        domain_name=args.domain_name,
    )


if __name__ == "__main__":
    main()
