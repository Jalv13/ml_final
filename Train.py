# ProGAN Training Script
# Progressive growing from 4x4 to target resolution
# WGAN-GP loss, anti-domination, FID scoring, checkpointing

import os
import argparse
import torch
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from datetime import datetime
from tqdm import tqdm

from model import Generator, Discriminator, get_resolution, count_parameters
from losses import (
    wgan_generator_loss,
    wgan_discriminator_loss,
    gradient_penalty,
    DominationMonitor,
    EMAGenerator,
)
from metrics import TrainingStats, FIDCalculator, save_image_grid
from dataset import ProgressiveDataLoader


def parse_args():
    parser = argparse.ArgumentParser(description="Train ProGAN on CelebA-HQ")

    # Data
    parser.add_argument(
        "--data_dir",
        type=str,
        default="./data/celebahq",
        help="Path to CelebA-HQ dataset",
    )

    # Model
    parser.add_argument(
        "--latent_dim", type=int, default=512, help="Latent vector dimension"
    )
    parser.add_argument(
        "--max_depth", type=int, default=6, help="Maximum depth (6=256x256, 7=512x512)"
    )

    # Training
    parser.add_argument(
        "--epochs_per_depth",
        type=int,
        default=100,
        help="Epochs to train at each resolution",
    )
    parser.add_argument(
        "--fade_epochs",
        type=int,
        default=50,
        help="Epochs for fade-in at each new resolution",
    )
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument(
        "--lambda_gp", type=float, default=10.0, help="Gradient penalty coefficient"
    )

    # Logging
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./output",
        help="Output directory for checkpoints and logs",
    )
    parser.add_argument(
        "--checkpoint_every",
        type=int,
        default=100,
        help="Save checkpoint every N epochs",
    )
    parser.add_argument(
        "--generate_every",
        type=int,
        default=50,
        help="Generate sample images every N epochs",
    )
    parser.add_argument(
        "--fid_every", type=int, default=100, help="Compute FID every N epochs"
    )
    parser.add_argument(
        "--fid_samples",
        type=int,
        default=5000,
        help="Number of samples for FID calculation",
    )

    # Hardware
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device to use (cuda/cpu)"
    )
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument(
        "--use_amp", action="store_true", help="Use automatic mixed precision"
    )

    # Resume
    parser.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume from"
    )

    return parser.parse_args()


# train one epoch at given depth and alpha
def train_one_epoch(
    generator,
    discriminator,
    optimizer_g,
    optimizer_d,
    dataloader,
    depth,
    alpha,
    device,
    stats,
    domination_monitor,
    ema_g,
    lambda_gp=10.0,
    scaler=None,
):
    generator.train()
    discriminator.train()

    latent_dim = generator.latent_dim

    epoch_g_loss = 0
    epoch_d_loss = 0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Training depth={depth}, alpha={alpha:.2f}")

    for real_images in pbar:
        real_images = real_images.to(device)
        batch_size = real_images.size(0)

        d_steps = domination_monitor.d_steps
        g_steps = domination_monitor.g_steps

        # train discriminator
        for _ in range(d_steps):
            optimizer_d.zero_grad()

            z = torch.randn(batch_size, latent_dim, device=device)

            if scaler:
                with autocast():
                    fake_images = generator(z, depth, alpha)
                    real_scores = discriminator(real_images, depth, alpha)
                    fake_scores = discriminator(fake_images.detach(), depth, alpha)
                    d_loss = wgan_discriminator_loss(real_scores, fake_scores)

                scaler.scale(d_loss).backward()

                # GP needs full precision
                gp = gradient_penalty(
                    discriminator,
                    real_images,
                    fake_images.detach(),
                    depth,
                    alpha,
                    device,
                    lambda_gp,
                )
                scaler.scale(gp).backward()

                scaler.step(optimizer_d)
                scaler.update()
            else:
                fake_images = generator(z, depth, alpha)

                real_scores = discriminator(real_images, depth, alpha)
                fake_scores = discriminator(fake_images.detach(), depth, alpha)

                d_loss = wgan_discriminator_loss(real_scores, fake_scores)
                gp = gradient_penalty(
                    discriminator,
                    real_images,
                    fake_images.detach(),
                    depth,
                    alpha,
                    device,
                    lambda_gp,
                )

                total_d_loss = d_loss + gp
                total_d_loss.backward()
                optimizer_d.step()

        # train generator
        for _ in range(g_steps):
            optimizer_g.zero_grad()

            z = torch.randn(batch_size, latent_dim, device=device)

            if scaler:
                with autocast():
                    fake_images = generator(z, depth, alpha)
                    fake_scores = discriminator(fake_images, depth, alpha)
                    g_loss = wgan_generator_loss(fake_scores)

                scaler.scale(g_loss).backward()
                scaler.step(optimizer_g)
                scaler.update()
            else:
                fake_images = generator(z, depth, alpha)
                fake_scores = discriminator(fake_images, depth, alpha)
                g_loss = wgan_generator_loss(fake_scores)

                g_loss.backward()
                optimizer_g.step()

        # update EMA
        ema_g.update()

        # log stats
        d_real_mean = real_scores.mean().item()
        d_fake_mean = fake_scores.mean().item()

        stats.log_iteration(
            g_loss=g_loss.item(),
            d_loss=d_loss.item(),
            gradient_penalty=gp.item(),
            d_real=d_real_mean,
            d_fake=d_fake_mean,
        )

        domination_monitor.update(d_real_mean, d_fake_mean)

        epoch_g_loss += g_loss.item()
        epoch_d_loss += d_loss.item()
        num_batches += 1

        pbar.set_postfix(
            {
                "G": f"{g_loss.item():.3f}",
                "D": f"{d_loss.item():.3f}",
                "D_steps": d_steps,
                "G_steps": g_steps,
            }
        )

    return {"g_loss": epoch_g_loss / num_batches, "d_loss": epoch_d_loss / num_batches}


def save_checkpoint(
    generator,
    discriminator,
    optimizer_g,
    optimizer_d,
    ema_g,
    epoch,
    depth,
    alpha,
    stats,
    output_dir,
    name="checkpoint",
):
    checkpoint = {
        "epoch": epoch,
        "depth": depth,
        "alpha": alpha,
        "generator_state": generator.state_dict(),
        "discriminator_state": discriminator.state_dict(),
        "optimizer_g_state": optimizer_g.state_dict(),
        "optimizer_d_state": optimizer_d.state_dict(),
        "ema_shadow": ema_g.shadow,
        "stats": {
            "iteration_stats": dict(stats.stats),
            "epoch_stats": dict(stats.epoch_stats),
            "fid_scores": stats.fid_scores,
            "fid_epochs": stats.fid_epochs,
        },
    }

    path = os.path.join(
        output_dir, "checkpoints", f"{name}_epoch{epoch}_depth{depth}.pt"
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(checkpoint, path)
    print(f"Saved checkpoint: {path}")

    # also save as latest
    latest_path = os.path.join(output_dir, "checkpoints", "latest.pt")
    torch.save(checkpoint, latest_path)


def load_checkpoint(
    path, generator, discriminator, optimizer_g, optimizer_d, ema_g, stats, device
):
    print(f"Loading checkpoint: {path}")
    checkpoint = torch.load(path, map_location=device)

    generator.load_state_dict(checkpoint["generator_state"])
    discriminator.load_state_dict(checkpoint["discriminator_state"])
    optimizer_g.load_state_dict(checkpoint["optimizer_g_state"])
    optimizer_d.load_state_dict(checkpoint["optimizer_d_state"])
    ema_g.shadow = checkpoint["ema_shadow"]

    stats.stats = checkpoint["stats"]["iteration_stats"]
    stats.epoch_stats = checkpoint["stats"]["epoch_stats"]
    stats.fid_scores = checkpoint["stats"]["fid_scores"]
    stats.fid_epochs = checkpoint["stats"]["fid_epochs"]

    return checkpoint["epoch"], checkpoint["depth"], checkpoint["alpha"]


def main():
    args = parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "samples"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "plots"), exist_ok=True)

    # create models
    print("Creating models...")
    generator = Generator(latent_dim=args.latent_dim, max_depth=args.max_depth + 1).to(
        device
    )
    discriminator = Discriminator(max_depth=args.max_depth + 1).to(device)

    print(f"Generator parameters: {count_parameters(generator):,}")
    print(f"Discriminator parameters: {count_parameters(discriminator):,}")

    # Adam with betas from ProGAN paper
    optimizer_g = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.0, 0.99))
    optimizer_d = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.0, 0.99))

    ema_g = EMAGenerator(generator, decay=0.999)

    scaler = GradScaler() if args.use_amp else None

    stats = TrainingStats(save_dir=os.path.join(args.output_dir, "stats"))

    domination_monitor = DominationMonitor(
        window_size=100,
        d_dom_threshold=0.85,
        g_dom_threshold=0.15,
        d_steps_range=(1, 5),
        g_steps_range=(1, 3),
    )

    fid_calculator = FIDCalculator(device=device)

    print(f"Loading data from {args.data_dir}...")
    data_loader = ProgressiveDataLoader(args.data_dir, num_workers=args.num_workers)

    # resume from checkpoint
    start_epoch = 0
    start_depth = 0
    start_alpha = 1.0

    if args.resume:
        start_epoch, start_depth, start_alpha = load_checkpoint(
            args.resume,
            generator,
            discriminator,
            optimizer_g,
            optimizer_d,
            ema_g,
            stats,
            device,
        )
        print(
            f"Resumed from epoch {start_epoch}, depth {start_depth}, alpha {start_alpha}"
        )

    fid_real_computed = False

    # training loop
    global_epoch = start_epoch

    for depth in range(start_depth, args.max_depth + 1):
        resolution = get_resolution(depth)
        print(f"\n{'='*60}")
        print(f"Training at depth {depth} (resolution {resolution}x{resolution})")
        print(f"{'='*60}")

        dataloader = data_loader.get_loader(depth)

        # compute real stats for FID
        if not fid_real_computed:
            fid_calculator.compute_real_statistics(
                dataloader, num_samples=args.fid_samples
            )
            fid_real_computed = True

        # epoch range for this depth
        if depth == 0:
            epochs_this_depth = args.epochs_per_depth
            fade_in = False
        else:
            epochs_this_depth = args.fade_epochs + args.epochs_per_depth
            fade_in = True

        for epoch_in_depth in range(epochs_this_depth):
            # compute fade-in alpha
            if fade_in and epoch_in_depth < args.fade_epochs:
                alpha = epoch_in_depth / args.fade_epochs
            else:
                alpha = 1.0

            # skip if resuming
            if global_epoch < start_epoch:
                global_epoch += 1
                continue

            epoch_losses = train_one_epoch(
                generator,
                discriminator,
                optimizer_g,
                optimizer_d,
                dataloader,
                depth,
                alpha,
                device,
                stats,
                domination_monitor,
                ema_g,
                args.lambda_gp,
                scaler,
            )

            stats.log_epoch(
                global_epoch,
                g_loss=epoch_losses["g_loss"],
                d_loss=epoch_losses["d_loss"],
                depth=depth,
                alpha=alpha,
            )

            dom_status = domination_monitor.check_domination()

            extra_info = {
                "Domination": dom_status["domination"] or "None",
                "D/G steps": f"{dom_status['d_steps']}/{dom_status['g_steps']}",
            }
            stats.print_epoch_summary(global_epoch, depth, alpha, extra_info)

            # generate samples
            if global_epoch % args.generate_every == 0 or global_epoch == 0:
                sample_path = os.path.join(
                    args.output_dir,
                    "samples",
                    f"samples_epoch{global_epoch:04d}_depth{depth}.png",
                )

                ema_g.apply_shadow()
                save_image_grid(
                    generator,
                    depth,
                    alpha,
                    args.latent_dim,
                    device,
                    sample_path,
                    nrow=8,
                    ncol=8,
                    seed=42,
                )
                ema_g.restore()

            # compute FID
            if global_epoch % args.fid_every == 0 and global_epoch > 0:
                print("Computing FID score...")
                ema_g.apply_shadow()
                fid = fid_calculator.calculate_fid(
                    generator,
                    depth,
                    alpha,
                    args.latent_dim,
                    num_samples=args.fid_samples,
                )
                ema_g.restore()

                stats.log_fid(global_epoch, fid)
                print(f"FID Score: {fid:.2f}")

            # save checkpoint
            if global_epoch % args.checkpoint_every == 0 and global_epoch > 0:
                save_checkpoint(
                    generator,
                    discriminator,
                    optimizer_g,
                    optimizer_d,
                    ema_g,
                    global_epoch,
                    depth,
                    alpha,
                    stats,
                    args.output_dir,
                )

                stats.plot_losses(os.path.join(args.output_dir, "plots", "losses.png"))
                stats.plot_advanced_metrics(
                    os.path.join(args.output_dir, "plots", "advanced_metrics.png")
                )
                stats.save_stats()

            global_epoch += 1

    # final save
    print("\nTraining complete!")
    save_checkpoint(
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        ema_g,
        global_epoch,
        args.max_depth,
        1.0,
        stats,
        args.output_dir,
        name="final",
    )

    stats.plot_losses(os.path.join(args.output_dir, "plots", "losses_final.png"))
    stats.plot_advanced_metrics(
        os.path.join(args.output_dir, "plots", "advanced_metrics_final.png")
    )
    stats.save_stats()

    # final samples
    ema_g.apply_shadow()
    save_image_grid(
        generator,
        args.max_depth,
        1.0,
        args.latent_dim,
        device,
        os.path.join(args.output_dir, "samples", "final_samples.png"),
        nrow=8,
        ncol=8,
        seed=42,
    )
    ema_g.restore()

    print(f"\nAll outputs saved to: {args.output_dir}")
    print(f"Final FID scores: {stats.fid_scores}")


if __name__ == "__main__":
    main()
