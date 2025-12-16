# Loss functions for ProGAN - WGAN-GP and anti-domination measures

import torch
import torch.nn as nn
import torch.autograd as autograd


# Generator loss: maximize D(G(z)) by minimizing -D(G(z))
def wgan_generator_loss(fake_scores):
    return -torch.mean(fake_scores)


# Discriminator loss: maximize D(real) - D(fake)
def wgan_discriminator_loss(real_scores, fake_scores):
    return torch.mean(fake_scores) - torch.mean(real_scores)


# Gradient penalty to enforce Lipschitz constraint
# Penalizes gradients that deviate from norm 1 on interpolated images
def gradient_penalty(
    discriminator, real_images, fake_images, depth, alpha, device, lambda_gp=10.0
):
    batch_size = real_images.size(0)

    # random blend between real and fake
    epsilon = torch.rand(batch_size, 1, 1, 1, device=device)
    interpolated = epsilon * real_images + (1 - epsilon) * fake_images
    interpolated.requires_grad_(True)

    # get D scores and compute gradients
    scores = discriminator(interpolated, depth, alpha)
    gradients = autograd.grad(
        outputs=scores,
        inputs=interpolated,
        grad_outputs=torch.ones_like(scores),
        create_graph=True,
        retain_graph=True,
    )[0]

    # penalize if gradient norm deviates from 1
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    penalty = lambda_gp * torch.mean((gradient_norm - 1.0) ** 2)

    return penalty


# Monitors D/G balance and adjusts training steps to prevent one from dominating
class DominationMonitor:
    def __init__(
        self,
        window_size=100,
        d_dom_threshold=0.9,
        g_dom_threshold=0.1,
        d_steps_range=(1, 5),
        g_steps_range=(1, 3),
    ):
        self.window_size = window_size
        self.d_dom_threshold = d_dom_threshold
        self.g_dom_threshold = g_dom_threshold
        self.d_steps_range = d_steps_range
        self.g_steps_range = g_steps_range

        self.real_scores = []
        self.fake_scores = []
        self.d_steps = 1
        self.g_steps = 1
        self.domination_events = {"D": 0, "G": 0}

    # add new batch scores to the tracking window
    def update(self, real_score, fake_score):
        self.real_scores.append(real_score)
        self.fake_scores.append(fake_score)

        if len(self.real_scores) > self.window_size:
            self.real_scores.pop(0)
            self.fake_scores.pop(0)

    # estimate how well D is doing (0.5 = balanced, >0.9 = D winning, <0.1 = G winning)
    def get_d_accuracy(self):
        if len(self.real_scores) < 10:
            return 0.5

        real_mean = sum(self.real_scores[-50:]) / len(self.real_scores[-50:])
        fake_mean = sum(self.fake_scores[-50:]) / len(self.fake_scores[-50:])

        margin = real_mean - fake_mean
        accuracy = 1.0 / (
            1.0 + torch.exp(torch.tensor(-margin)).item()
            if isinstance(margin, float)
            else 1.0 / (1.0 + (-margin).exp().item())
        )
        return accuracy

    # check if one network is dominating and adjust D/G training steps
    def check_domination(self):
        d_acc = self.get_d_accuracy()
        status = {
            "d_accuracy": d_acc,
            "d_steps": self.d_steps,
            "g_steps": self.g_steps,
            "domination": None,
        }

        if d_acc > self.d_dom_threshold:
            # D too strong - train it less, G more
            self.d_steps = max(self.d_steps_range[0], self.d_steps - 1)
            self.g_steps = min(self.g_steps_range[1], self.g_steps + 1)
            status["domination"] = "D"
            self.domination_events["D"] += 1

        elif d_acc < self.g_dom_threshold:
            # G too strong - train D more
            self.d_steps = min(self.d_steps_range[1], self.d_steps + 1)
            self.g_steps = max(self.g_steps_range[0], self.g_steps - 1)
            status["domination"] = "G"
            self.domination_events["G"] += 1

        else:
            # balanced - move toward 1:1
            if self.d_steps > 1:
                self.d_steps -= 1
            if self.g_steps > 1:
                self.g_steps -= 1

        return status


# Keeps a smoothed copy of generator weights for better quality inference
class EMAGenerator:
    def __init__(self, generator, decay=0.999):
        self.generator = generator
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, param in generator.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    # update EMA weights after each training step
    def update(self):
        for name, param in self.generator.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name] = (
                    self.decay * self.shadow[name] + (1 - self.decay) * param.data
                )

    # swap in EMA weights for inference
    def apply_shadow(self):
        self.backup = {}
        for name, param in self.generator.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    # restore original weights after inference
    def restore(self):
        for name, param in self.generator.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}
