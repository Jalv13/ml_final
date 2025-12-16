# Metrics for ProGAN - FID score, training stats, visualization

import torch
import torch.nn as nn
import numpy as np
from scipy import linalg
import matplotlib.pyplot as plt
from collections import defaultdict
import os
from datetime import datetime


# Wrapper for InceptionV3 to extract features for FID
class InceptionV3Features(nn.Module):

    def __init__(self, device="cuda"):
        super().__init__()
        self.device = device
        self.model = None  # lazy load

    def _load_model(self):
        if self.model is not None:
            return

        from torchvision.models import inception_v3, Inception_V3_Weights

        self.model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        self.model.fc = nn.Identity()  # remove final FC
        self.model.eval()
        self.model.to(self.device)

        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, images):
        self._load_model()

        # InceptionV3 wants 299x299 with ImageNet normalization
        if images.shape[2] != 299 or images.shape[3] != 299:
            images = nn.functional.interpolate(
                images, size=(299, 299), mode="bilinear", align_corners=False
            )

        # convert [-1, 1] to ImageNet normalized
        images = (images + 1) / 2
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(images.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(images.device)
        images = (images - mean) / std

        with torch.no_grad():
            features = self.model(images)

        return features


# compute mean and covariance for FID
def compute_statistics(features):
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


# FID = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2))
def calculate_fid(mu1, sigma1, mu2, sigma2, eps=1e-6):
    diff = mu1 - mu2

    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff @ diff + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)

    return float(fid)


# FID calculator that caches real image stats
class FIDCalculator:

    def __init__(self, device="cuda"):
        self.device = device
        self.inception = InceptionV3Features(device)
        self.real_mu = None
        self.real_sigma = None
        self.features_computed = 0

    # compute and cache stats for real images
    def compute_real_statistics(self, dataloader, num_samples=10000):
        print(f"Computing real image statistics ({num_samples} samples)...")
        features_list = []
        num_computed = 0

        for batch in dataloader:
            if isinstance(batch, (list, tuple)):
                images = batch[0]
            else:
                images = batch

            images = images.to(self.device)
            features = self.inception(images)
            features_list.append(features.cpu().numpy())

            num_computed += images.shape[0]
            if num_computed >= num_samples:
                break

        features = np.concatenate(features_list, axis=0)[:num_samples]
        self.real_mu, self.real_sigma = compute_statistics(features)
        self.features_computed = num_samples
        print(f"Real statistics computed from {num_samples} samples")

    # calculate FID between real and generated
    def calculate_fid(
        self, generator, depth, alpha, latent_dim, num_samples=5000, batch_size=32
    ):
        if self.real_mu is None:
            raise ValueError("Must call compute_real_statistics first!")

        generator.eval()
        features_list = []

        with torch.no_grad():
            for i in range(0, num_samples, batch_size):
                current_batch = min(batch_size, num_samples - i)
                z = torch.randn(current_batch, latent_dim, device=self.device)
                fake_images = generator(z, depth, alpha)
                fake_images = torch.clamp(fake_images, -1, 1)

                features = self.inception(fake_images)
                features_list.append(features.cpu().numpy())

        generator.train()

        features = np.concatenate(features_list, axis=0)
        fake_mu, fake_sigma = compute_statistics(features)

        fid = calculate_fid(self.real_mu, self.real_sigma, fake_mu, fake_sigma)
        return fid


# Tracks and visualizes training stats
class TrainingStats:

    def __init__(self, save_dir="./stats"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.stats = defaultdict(list)
        self.epoch_stats = defaultdict(list)
        self.fid_scores = []
        self.fid_epochs = []
        self.start_time = datetime.now()

    def log_iteration(self, **kwargs):
        for key, value in kwargs.items():
            if torch.is_tensor(value):
                value = value.item()
            self.stats[key].append(value)

    def log_epoch(self, epoch, **kwargs):
        self.epoch_stats["epoch"].append(epoch)
        for key, value in kwargs.items():
            if torch.is_tensor(value):
                value = value.item()
            self.epoch_stats[key].append(value)

    def log_fid(self, epoch, fid_score):
        self.fid_epochs.append(epoch)
        self.fid_scores.append(fid_score)

    def get_recent_average(self, key, window=100):
        if key not in self.stats or len(self.stats[key]) == 0:
            return 0
        values = self.stats[key][-window:]
        return sum(values) / len(values)

    def print_epoch_summary(self, epoch, depth, alpha, extra_info=None):
        g_loss = self.get_recent_average("g_loss")
        d_loss = self.get_recent_average("d_loss")
        gp = self.get_recent_average("gradient_penalty")
        d_real = self.get_recent_average("d_real")
        d_fake = self.get_recent_average("d_fake")

        resolution = 4 * (2**depth)

        print(f"\n{'='*60}")
        print(
            f"Epoch {epoch} | Resolution: {resolution}x{resolution} | Alpha: {alpha:.3f}"
        )
        print(f"{'='*60}")
        print(f"  G Loss: {g_loss:.4f}")
        print(f"  D Loss: {d_loss:.4f}")
        print(f"  GP:     {gp:.4f}")
        print(f"  D(real): {d_real:.4f} | D(fake): {d_fake:.4f}")

        if self.fid_scores:
            print(f"  Latest FID: {self.fid_scores[-1]:.2f}")

        if extra_info:
            for key, value in extra_info.items():
                print(f"  {key}: {value}")

        elapsed = datetime.now() - self.start_time
        print(f"  Elapsed: {elapsed}")
        print(f"{'='*60}")

    def plot_losses(self, save_path=None):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        def smooth(values, window=50):
            if len(values) < window:
                return values
            smoothed = []
            for i in range(len(values)):
                start = max(0, i - window // 2)
                end = min(len(values), i + window // 2)
                smoothed.append(sum(values[start:end]) / (end - start))
            return smoothed

        # G and D losses
        ax = axes[0, 0]
        if "g_loss" in self.stats:
            ax.plot(smooth(self.stats["g_loss"]), label="G Loss", alpha=0.8)
        if "d_loss" in self.stats:
            ax.plot(smooth(self.stats["d_loss"]), label="D Loss", alpha=0.8)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.set_title("Generator and Discriminator Losses")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Gradient Penalty
        ax = axes[0, 1]
        if "gradient_penalty" in self.stats:
            ax.plot(smooth(self.stats["gradient_penalty"]), color="green", alpha=0.8)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Gradient Penalty")
        ax.set_title("Gradient Penalty (WGAN-GP)")
        ax.grid(True, alpha=0.3)

        # D(real) and D(fake)
        ax = axes[1, 0]
        if "d_real" in self.stats:
            ax.plot(smooth(self.stats["d_real"]), label="D(real)", alpha=0.8)
        if "d_fake" in self.stats:
            ax.plot(smooth(self.stats["d_fake"]), label="D(fake)", alpha=0.8)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Discriminator Score")
        ax.set_title("Discriminator Scores (Real vs Fake)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

        # FID over epochs
        ax = axes[1, 1]
        if self.fid_scores:
            ax.plot(
                self.fid_epochs, self.fid_scores, "o-", color="purple", markersize=4
            )
            ax.set_xlabel("Epoch")
            ax.set_ylabel("FID Score")
            ax.set_title("FID Score Over Training (Lower is Better)")
            ax.grid(True, alpha=0.3)

            best_idx = np.argmin(self.fid_scores)
            ax.scatter(
                [self.fid_epochs[best_idx]],
                [self.fid_scores[best_idx]],
                color="red",
                s=100,
                zorder=5,
                label=f"Best: {self.fid_scores[best_idx]:.2f}",
            )
            ax.legend()
        else:
            ax.text(
                0.5,
                0.5,
                "FID not yet computed",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved loss plot to {save_path}")

        plt.close()
        return fig

    def plot_advanced_metrics(self, save_path=None):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        def smooth(values, window=50):
            if len(values) < window:
                return values
            return [
                sum(values[max(0, i - window // 2) : min(len(values), i + window // 2)])
                / (min(len(values), i + window // 2) - max(0, i - window // 2))
                for i in range(len(values))
            ]

        # Loss ratio
        ax = axes[0, 0]
        if "g_loss" in self.stats and "d_loss" in self.stats:
            g_losses = np.array(self.stats["g_loss"])
            d_losses = np.array(self.stats["d_loss"])
            ratio = np.abs(g_losses) / (np.abs(d_losses) + 1e-8)
            ax.plot(smooth(list(ratio)), alpha=0.8)
            ax.axhline(
                y=1, color="red", linestyle="--", label="Balanced (1:1)", alpha=0.7
            )
            ax.set_xlabel("Iteration")
            ax.set_ylabel("|G Loss| / |D Loss|")
            ax.set_title("Generator/Discriminator Loss Ratio")
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 5)

        # Wasserstein distance estimate
        ax = axes[0, 1]
        if "d_real" in self.stats and "d_fake" in self.stats:
            w_dist = [r - f for r, f in zip(self.stats["d_real"], self.stats["d_fake"])]
            ax.plot(smooth(w_dist), color="orange", alpha=0.8)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("D(real) - D(fake)")
            ax.set_title("Wasserstein Distance Estimate")
            ax.grid(True, alpha=0.3)
            ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

        # Training stability
        ax = axes[1, 0]
        if "g_loss" in self.stats:
            window = 100
            g_losses = self.stats["g_loss"]
            if len(g_losses) > window:
                rolling_std = []
                for i in range(window, len(g_losses)):
                    rolling_std.append(np.std(g_losses[i - window : i]))
                ax.plot(rolling_std, color="red", alpha=0.8)
            ax.set_xlabel("Iteration")
            ax.set_ylabel("Rolling Std Dev")
            ax.set_title(f"G Loss Stability (Rolling {window}-iteration Std)")
            ax.grid(True, alpha=0.3)

        # FID improvement rate
        ax = axes[1, 1]
        if len(self.fid_scores) > 1:
            fid_changes = [
                self.fid_scores[i] - self.fid_scores[i - 1]
                for i in range(1, len(self.fid_scores))
            ]
            colors = ["green" if x < 0 else "red" for x in fid_changes]
            ax.bar(self.fid_epochs[1:], fid_changes, color=colors, alpha=0.7)
            ax.axhline(y=0, color="black", linestyle="-", alpha=0.5)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("FID Change")
            ax.set_title("FID Improvement (Green = Better)")
            ax.grid(True, alpha=0.3)
        else:
            ax.text(
                0.5,
                0.5,
                "Need more FID measurements",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved advanced metrics to {save_path}")

        plt.close()
        return fig

    def save_stats(self, path=None):
        if path is None:
            path = os.path.join(self.save_dir, "training_stats.npz")

        np.savez(
            path,
            **{f"iter_{k}": np.array(v) for k, v in self.stats.items()},
            **{f"epoch_{k}": np.array(v) for k, v in self.epoch_stats.items()},
            fid_scores=np.array(self.fid_scores),
            fid_epochs=np.array(self.fid_epochs),
        )
        print(f"Saved training stats to {path}")

    def load_stats(self, path):
        data = np.load(path)

        for key in data.files:
            if key.startswith("iter_"):
                self.stats[key[5:]] = list(data[key])
            elif key.startswith("epoch_"):
                self.epoch_stats[key[6:]] = list(data[key])
            elif key == "fid_scores":
                self.fid_scores = list(data[key])
            elif key == "fid_epochs":
                self.fid_epochs = list(data[key])


# Generate a grid of images for visualization
def generate_image_grid(
    generator, depth, alpha, latent_dim, device, nrow=8, ncol=8, seed=None
):
    if seed is not None:
        torch.manual_seed(seed)

    n_images = nrow * ncol
    z = torch.randn(n_images, latent_dim, device=device)

    generator.eval()
    with torch.no_grad():
        images = generator(z, depth, alpha)
        images = torch.clamp(images, -1, 1)
    generator.train()

    # convert to numpy and denormalize
    images = images.cpu().numpy()
    images = (images + 1) / 2
    images = np.transpose(images, (0, 2, 3, 1))

    # create grid
    h, w = images.shape[1], images.shape[2]
    grid = np.zeros((nrow * h, ncol * w, 3))

    for i in range(nrow):
        for j in range(ncol):
            idx = i * ncol + j
            grid[i * h : (i + 1) * h, j * w : (j + 1) * w] = images[idx]

    return grid


def save_image_grid(
    generator, depth, alpha, latent_dim, device, save_path, nrow=8, ncol=8, seed=42
):
    grid = generate_image_grid(
        generator, depth, alpha, latent_dim, device, nrow, ncol, seed
    )

    plt.figure(figsize=(ncol * 1.5, nrow * 1.5))
    plt.imshow(grid)
    plt.axis("off")
    plt.title(f"Depth {depth} (Resolution {4 * 2**depth}), Alpha {alpha:.2f}")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0.1)
    plt.close()
    print(f"Saved image grid to {save_path}")
