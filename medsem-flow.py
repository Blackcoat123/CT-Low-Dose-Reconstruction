import argparse
import os

from src.da_backbone import ConditionedUnetRes
from src.da_conditioning import build_conditioner
from src.daflow import RectifiedFlowPipeline
from src.pipeline_trainer import PipelineTrainer, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train or evaluate the MedSEM-conditioned rectified-flow pipeline.")
    parser.add_argument("--name", type=str, required=True, help="Checkpoint/output folder name under checkpoints/.")
    parser.add_argument("--is_train", action="store_true", help="Run training mode.")
    parser.add_argument("--epoch", type=int, default=100, help="Checkpoint step to load for evaluation mode.")
    parser.add_argument("--dataset", type=str, default="mayo_local", help="Dataset label used for logging/output naming.")
    parser.add_argument(
        "--data_root",
        type=str,
        default=os.path.abspath(os.path.join(os.path.dirname(__file__), "mayo_dataset")),
        help="Root directory for the local Mayo dataset wrapper.",
    )
    parser.add_argument("--train_num_steps", type=int, default=200000, help="Total optimization steps.")
    parser.add_argument("--train_batch_size", type=int, default=2, help="Training batch size.")
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader worker count.")
    parser.add_argument("--resume_epoch", type=int, default=160000, help="Resume training from model-{resume_epoch}.pt.")
    parser.add_argument("--save_and_sample_every", type=int, default=10000, help="Steps between checkpoint+preview saves.")
    parser.add_argument("--test_every", type=int, default=10000, help="Steps between evaluation runs.")
    parser.add_argument("--test_after_step", type=int, default=40000, help="First step after which evaluation can run.")
    parser.add_argument("--test_max_items", type=int, default=128, help="Optional cap on test samples processed per evaluation run.")
    parser.add_argument("--test_plot_limit", type=int, default=8, help="Number of test plots saved per evaluation run.")
    parser.add_argument("--test_log_every", type=int, default=16, help="Progress logging interval during evaluation.")
    parser.add_argument("--pretrain_ckpt", type=str, default='/DATA/grp9/models/model1/FoundDiff/pretrain_output/pretrain_best_ep025.pth', help="Path to pretrain_output/pretrain_best_ep007.pth.")
    parser.add_argument("--medsam_ckpt", type=str, default='/DATA/grp9/models/FoundDiff/medsam_vit_b.pth', help="Path to the MedSAM ViT-B checkpoint.")
    parser.add_argument("--flow_sampling_steps", type=int, default=32, help="Fixed Euler steps for rectified-flow sampling.")
    parser.add_argument("--image_size", type=int, default=512, help="Target image size.")
    parser.add_argument("--sum_scale", type=float, default=0.01, help="Noise scale for residual flow initialization.")
    parser.add_argument("--train_lr", type=float, default=2e-3, help="Adam learning rate.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping norm. Set <=0 to disable.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--log_every", type=int, default=1000, help="Logging interval in optimization steps.")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    conditioner = build_conditioner(
        "medsem",
        pretrain_ckpt=args.pretrain_ckpt,
        medsam_ckpt=args.medsam_ckpt,
    )
    model = ConditionedUnetRes(
        conditioner=conditioner,
        dim=64,
        dim_mults=(1, 2, 4, 8),
        num_unet=1,
    )
    pipeline = RectifiedFlowPipeline(
        model,
        image_size=args.image_size,
        sampling_steps=args.flow_sampling_steps,
        sum_scale=args.sum_scale,
    )
    trainer = PipelineTrainer(args, pipeline, pipeline_name="medsem_flow")
    if args.is_train:
        trainer.train()
    else:
        trainer.test()


if __name__ == "__main__":
    main()
