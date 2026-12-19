import argparse
import os

from data.dose_trajectory_dataset import parse_available_doses
from src.da_conditioning import build_conditioner
from src.dose_trajectory_backbone import DoseConditionedUNet
from src.dose_flow_pipeline import DoseFlowLossWeights, DoseFlowPipeline
from src.dose_trajectory_trainer import DoseTrajectoryTrainer
from src.pipeline_trainer import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train/evaluate the MedSEM dose-flow velocity model.")
    parser.add_argument("--name", type=str, required=True, help="Checkpoint/output folder name under checkpoints/.")
    parser.add_argument("--is_train", action="store_true", help="Run training mode.")
    parser.add_argument("--epoch", type=int, default="70000", help="Checkpoint step to load for evaluation mode.")
    parser.add_argument("--dataset", type=str, default="mayo_dataset_2020_Simulated", help="Dataset label retained for logging compatibility.")
    parser.add_argument(
        "--data_root",
        type=str,
        default="/bio/Denoising_Flow/mayo_dataset_2020_Simulated",
        help="Root directory for the aligned multi-dose .npy dataset.",
    )  
    parser.add_argument(
        "--available_doses",
        type=str,
        default="5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100",
        help="Comma-separated normalized doses or percent values, e.g. 5,10,20,25,50,75,100.",
    )
    parser.add_argument(
        "--eval_pairs",
        type=str,
        default="5-20,10-25,20-50,25-75,5-100,20-100",
        help="Comma-separated fixed evaluation pairs, e.g. 5-20,20-50,5-100.",
    )
    parser.add_argument("--disable_midpoint", action="store_true", help="Disable midpoint consistency sampling.")
    parser.add_argument("--slice_stride", type=int, default=1, help="Use every Nth slice while indexing the dataset.")
    parser.add_argument("--train_max_items", type=int, default=1000000000000, help="Optional cap on train aligned slice groups.")
    parser.add_argument("--test_dataset_max_items", type=int, default=2000, help="Optional cap before fixed-pair expansion.")

    parser.add_argument("--train_num_steps", type=int, default=200000, help="Total optimization steps.")
    parser.add_argument("--train_batch_size", type=int, default=1, help="Training batch size.")
    parser.add_argument("--num_workers", type=int, default=0, help="Dataloader worker count.")
    parser.add_argument("--resume_epoch", type=int, default=30000, help="Resume from sample/model-{resume_epoch}.pt.")
    parser.add_argument("--save_and_sample_every", type=int, default=10000, help="Steps between checkpoint+preview saves.")
    parser.add_argument("--test_every", type=int, default=20000, help="Steps between evaluation runs.")
    parser.add_argument("--test_after_step", type=int, default=50000, help="First step after which evaluation can run.")
    parser.add_argument("--test_max_items", type=int, default=1000, help="Optional cap on fixed-pair evaluation items.")
    parser.add_argument("--test_plot_limit", type=int, default=10000, help="Number of validation plots to save.")
    parser.add_argument("--test_log_every", type=int, default=100, help="Progress logging interval during evaluation.")

    parser.add_argument(
        "--pretrain_ckpt",
        type=str,
        default="/DATA/grp9/models/model1/FoundDiff/pretrain_output_mayo_dataset_2020_new/pretrain_best_ep011.pth",
        help="Path to the MedSEM pretraining checkpoint.",
    )
    parser.add_argument(
        "--medsam_ckpt",
        type=str,
        default="/DATA/grp9/models/FoundDiff/medsam_vit_b.pth",
        help="Path to the MedSAM ViT-B checkpoint.",
    )
    parser.add_argument("--image_size", type=int, default=512, help="Target image size.")
    parser.add_argument("--model_dim", type=int, default=32, help="Base U-Net channel width.")
    parser.add_argument("--train_lr", type=float, default=2e-4, help="Adam learning rate.")
    parser.add_argument("--ema_decay", type=float, default=0.999,
                        help="Decay for the exponential moving average of the "
                             "trainable weights. 0 disables it. Saved alongside "
                             "the raw weights so both can be evaluated.")
    parser.add_argument("--lr_warmup_steps", type=int, default=500,
                        help="Linear warmup before cosine decay begins.")
    parser.add_argument("--lr_min_factor", type=float, default=0.05,
                        help="Floor of the cosine decay, as a fraction of --train_lr. "
                             "The v4 run held the rate constant and lost ground on "
                             "BOTH the held-out set and the training probe between "
                             "step 10k and 40k, which is an optimiser that cannot "
                             "settle rather than overfitting.")
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping norm. Set <=0 to disable.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--log_every", type=int, default=1000, help="Logging interval in optimization steps.")
    parser.add_argument("--no_residual_prediction", action="store_true", help="Compatibility flag; dose-flow always predicts velocity directly.")
    parser.add_argument("--amp_dtype", type=str, default="bf16", choices=("bf16", "fp16"),
                        help="Autocast dtype. bf16 keeps fp32's exponent range, which "
                             "matters for losses whose gradient carries a 1/MSE factor.")
    parser.add_argument("--disable_amp", action="store_true", help="Disable mixed-precision training and inference.")
    parser.add_argument("--disable_checkpointing", action="store_true", help="Disable activation checkpointing in the trajectory U-Net.")
    parser.add_argument("--manifold_momentum", type=float, default=0.05,
                        help="Retired: the online dose manifold bank has been removed. "
                             "Accepted so existing launchers keep working; it has no effect.")
    parser.add_argument("--downward_probability", type=float, default=0.25,
                        help="Share of training pairs that run from a higher to a lower "
                             "dose. 0 together with --target_full_probability 1 gives the "
                             "boundary-only (restoration-only) sampler used as a control.")
    parser.add_argument("--low_dose_probability", type=float, default=0.5,
                        help="Share of training items whose SOURCE dose falls below "
                             "--low_dose_threshold. 0.5 reproduces the old uniform "
                             "sampler exactly. Raise it to concentrate training below "
                             "the threshold, where the model actually earns its keep: "
                             "measured held-out gain is +7.5 dB at 7%% dose but only "
                             "+0.09 dB at 88%% and negative at 95%%, so half of a "
                             "uniform batch is spent where the identity baseline is "
                             "already near-optimal.")
    parser.add_argument("--low_dose_threshold", type=float, default=0.5,
                        help="Dose that divides the low and high source bands, as a "
                             "fraction. Clamped into [--min_dose, 1.0].")
    parser.add_argument("--dose_field_frequencies", type=int, default=6,
                        help="Fourier bands lifting the scalar dose for the dose field. "
                             "Band k has period 2^(1-k) in dose, so 6 resolves 0.0625 -- "
                             "just finer than the 5pp grid the data carries. The previous "
                             "16 put 60.7%% of the first layer's Fourier weight energy into "
                             "bands that alias, leaving the field 22.5x rougher than the "
                             "manifold it fits.")

    parser.add_argument(
        "--dataset_mode",
        type=str,
        default="archive",
        choices=("archive", "continuous"),
        help="'archive' reads the stored 20-dose grid. 'continuous' reads only "
             "HDCT_npy and the real 25%% column and resynthesises every other "
             "dose at load time, which makes dose continuous and stops the "
             "noise realization being shared across the doses of a slice.",
    )
    parser.add_argument("--render_mode", type=str, default="synthesize",
                        choices=("synthesize", "interpolate"),
                        help="How an image at a sampled dose is formed. "
                             "'synthesize' adds calibrated noise to the clean scan, "
                             "using a population-mean amplitude curve. "
                             "'interpolate' blends the two stored levels bracketing "
                             "the dose, which is patient-exact in amplitude "
                             "(measured 0.9-2.9%% against the archive's own trend, "
                             "versus 10-88%% per-patient deviation for the curve) "
                             "but inherits the archive's shared noise realisation.")
    parser.add_argument("--exclude_patients", type=str, default="",
                        help="Comma-separated patient IDs to hold out of training.")
    parser.add_argument("--min_dose", type=float, default=0.05)
    parser.add_argument("--target_full_probability", type=float, default=0.6,
                        help="Share of training pairs whose target is 100%%. Uniform "
                             "pair sampling over the stored grid puts only ~19%% "
                             "there, while inference is almost always X->100%%.")
    parser.add_argument(
        "--matched_probability", type=float, default=0.5,
        help="Share of training items whose doses reuse one noise realization, "
             "as the stored archive does. 1.0 reproduces the archive exactly and "
             "makes pointwise source->target scoring at intermediate doses "
             "well-posed; 0.0 forces genuine denoising. Only affects targets "
             "below 100%%, since the 100%% target is the noiseless HDCT either way.")
    parser.add_argument("--velocity_loss_mode", type=str, default="velocity",
                        choices=("velocity", "displacement"),
                        help="'displacement' weights the velocity error by the dose "
                             "gap, making it scale-free in that gap and equal to the "
                             "predicted-endpoint error. 'velocity' is the v1 form.")
    parser.add_argument("--no_condition_norm", action="store_true",
                        help="Disable standardisation of e_a/e_d before the U-Net's "
                             "conditioning projections. Standardisation is on by "
                             "default: it strips the large shared component that "
                             "makes every embedding sit at cosine ~0.99 of every "
                             "other, raising anatomy separation in e_a from +0.004 "
                             "to +0.527.")
    parser.add_argument("--base_d_state", type=int, default=4,
                        help="Mamba SSM state width. Must match the checkpoint.")

    parser.add_argument("--lambda_velocity", type=float, default=1.0)
    parser.add_argument("--lambda_l1", type=float, default=1.0)
    parser.add_argument("--lambda_mse", type=float, default=1.0)
    parser.add_argument("--lambda_relmse", type=float, default=0.0,
                        help="Weight on mean(per-slice MSE / identity MSE). Same "
                             "difficulty-equalising effect as --lambda_psnr but with "
                             "bounded gradients, so it trains stably under AMP.")
    parser.add_argument("--lambda_psnr", type=float, default=0.0,
                        help="Weight on mean log10(per-slice MSE), which is the "
                             "reported mean-PSNR metric up to a constant factor. "
                             "Unlike --lambda_mse it weights easy and hard slices "
                             "equally, so the model stops trading already-clean "
                             "inputs away for gains on noisy ones.")
    parser.add_argument("--lambda_ssim", type=float, default=1.0)
    parser.add_argument("--lambda_dose", type=float, default=0.0)
    parser.add_argument("--lambda_consistency", type=float, default=0.3)
    parser.add_argument("--lambda_anatomy", type=float, default=0.0)
    parser.add_argument("--lambda_manifold", type=float, default=0.0)
    parser.add_argument("--lambda_order", type=float, default=0.0)
    parser.add_argument("--lambda_smooth", type=float, default=0.0)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    conditioner = build_conditioner(
        "medsem",
        pretrain_ckpt=args.pretrain_ckpt,
        medsam_ckpt=args.medsam_ckpt,
    )
    model = DoseConditionedUNet(
        dim=args.model_dim,
        dim_mults=(1, 2, 4, 8),
        ea_dim=conditioner.expected_ea_dim,
        ed_dim=conditioner.expected_ed_dim,
        predict_residual=False,
        use_checkpoint=not args.disable_checkpointing,
        base_d_state=args.base_d_state,
        normalize_conditioning=not args.no_condition_norm,
    )
    weights = DoseFlowLossWeights(
        velocity=args.lambda_velocity,
        l1=args.lambda_l1,
        mse=args.lambda_mse,
        psnr=args.lambda_psnr,
        relmse=args.lambda_relmse,
        ssim=args.lambda_ssim,
        dose=args.lambda_dose,
        consistency=args.lambda_consistency,
        anatomy=args.lambda_anatomy,
        manifold=args.lambda_manifold,
        order=args.lambda_order,
        smooth=args.lambda_smooth,
    )
    pipeline = DoseFlowPipeline(
        model,
        conditioner,
        available_doses=parse_available_doses(args.available_doses),
        loss_weights=weights,
        velocity_loss_mode=args.velocity_loss_mode,
        dose_field_frequencies=args.dose_field_frequencies,
    )
    trainer = DoseTrajectoryTrainer(args, pipeline, pipeline_name="dose_flow")
    if args.is_train:
        trainer.train()
    else:
        trainer.test()


if __name__ == "__main__":
    main()
