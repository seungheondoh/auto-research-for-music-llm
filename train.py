"""
Training script for music LLM using PyTorch Lightning.

This script loads a configuration file, sets up the data module and model,
and trains the model using PyTorch Lightning's Trainer with DDP strategy.
"""
import argparse, os
import torch
import pytorch_lightning as pl
from omegaconf import OmegaConf
from pytorch_lightning.strategies import DDPStrategy
from mllm.common_utils.config_utils import instantiate_from_config
from mllm.callbacks import SlackNotificationCallback, ObsidianLogCallback

torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = True
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def main(args: argparse.Namespace) -> None:
    config = OmegaConf.load(args.config)
    expdir = f"{config.lightning.logdir}/{config.project}/{config.lightning.version_name}"
    os.makedirs(expdir, exist_ok=True)
    os.system(f"cp {args.config} {expdir}/config.yaml")
    pl.seed_everything(42)

    data_module = instantiate_from_config(config.data)
    data_module.prepare_data()
    model = instantiate_from_config(config.model)

    trainer_config = config.lightning.trainer
    if trainer_config.strategy == "ddp":
        strategy = DDPStrategy(find_unused_parameters=True)
    else:
        raise ValueError(f"Invalid strategy: {trainer_config.strategy}")
    del trainer_config["strategy"]
    trainer_kwargs = vars(argparse.Namespace(**trainer_config))

    logger = pl.loggers.TensorBoardLogger(
        save_dir=config.lightning.logdir,
        name=config.project,
        version=config.lightning.version_name,
    )

    callbacks = []
    for cb_name, cb_conf in config.lightning.callbacks.items():
        if cb_name in ["save_checkpoint", "learning_rate"]:
            callback = instantiate_from_config(cb_conf)
            callbacks.append(callback)

    # Slack and Obsidian callbacks — activated via env vars
    slack_url = os.environ.get("SLACK_WEBHOOK_URL", "")
    obsidian_path = os.environ.get("OBSIDIAN_VAULT_PATH", "")
    experiment_name = config.lightning.version_name

    if slack_url:
        callbacks.append(SlackNotificationCallback(
            webhook_url=slack_url,
            experiment_name=experiment_name,
            notify_every_n_epochs=config.lightning.get("slack_notify_every_n_epochs", 1),
        ))
        print(f"[train] Slack notifications enabled → {slack_url[:40]}...")

    obsidian_target = obsidian_path or "./obsidian_vault"
    callbacks.append(ObsidianLogCallback(
        vault_path=obsidian_target,
        experiment_name=experiment_name,
        log_every_n_epochs=config.lightning.get("obsidian_log_every_n_epochs", 1),
    ))
    print(f"[train] Obsidian logging → {os.path.join(obsidian_target, 'experiments', experiment_name + '.md')}")

    trainer = pl.Trainer(
        callbacks=callbacks,
        strategy=strategy,
        devices="auto",
        logger=logger,
        **trainer_kwargs
    )
    trainer.fit(
        model,
        data_module,
        ckpt_path=args.resume if args.resume else None
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--gpu", default=None, type=str)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["NCCL_P2P_DISABLE"] = "1"
    main(args)
