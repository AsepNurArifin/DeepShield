import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable, Optional
from config import settings


class FGSMAttack:
    def __init__(self, epsilon: float = None):
        self.epsilon = epsilon or settings.ADVERSARIAL_EPSILON / 255.0

    def generate(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor, criterion: Callable = None) -> torch.Tensor:
        if criterion is None:
            criterion = nn.BCEWithLogitsLoss()

        x.requires_grad = True
        outputs = model(x)
        loss = criterion(outputs["logits"], y)
        model.zero_grad()
        loss.backward()

        grad_sign = x.grad.sign()
        x_adv = x + self.epsilon * grad_sign
        x_adv = torch.clamp(x_adv, 0, 1)
        return x_adv.detach()


class PGDAttack:
    def __init__(
        self,
        epsilon: float = None,
        alpha: float = None,
        steps: int = None,
        random_start: bool = True
    ):
        self.epsilon = epsilon or settings.ADVERSARIAL_EPSILON / 255.0
        self.alpha = alpha or settings.ADVERSARIAL_ALPHA / 255.0
        self.steps = steps or settings.ADVERSARIAL_STEPS
        self.random_start = random_start

    def generate(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor, criterion: Callable = None) -> torch.Tensor:
        if criterion is None:
            criterion = nn.BCEWithLogitsLoss()

        x_adv = x.clone().detach()
        if self.random_start:
            x_adv = x_adv + torch.empty_like(x_adv).uniform_(-self.epsilon, self.epsilon)
            x_adv = torch.clamp(x_adv, 0, 1)

        for _ in range(self.steps):
            x_adv.requires_grad = True
            outputs = model(x_adv)
            loss = criterion(outputs["logits"], y)
            model.zero_grad()
            loss.backward()

            grad_sign = x_adv.grad.sign()
            x_adv = x_adv.detach() + self.alpha * grad_sign
            perturbation = torch.clamp(x_adv - x, -self.epsilon, self.epsilon)
            x_adv = torch.clamp(x + perturbation, 0, 1)

        return x_adv.detach()


class CWL2Attack:
    def __init__(self, c: float = 1.0, steps: int = 100, lr: float = 0.01):
        self.c = c
        self.steps = steps
        self.lr = lr

    def generate(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        w = torch.zeros_like(x).requires_grad_(True)
        optimizer = torch.optim.Adam([w], lr=self.lr)

        for _ in range(self.steps):
            delta = torch.tanh(w) * 0.5
            x_adv = torch.clamp(x + delta, 0, 1)
            outputs = model(x_adv)

            l2_dist = torch.sum((x_adv - x) ** 2, dim=[1, 2, 3])
            logits = outputs["logits"]
            target_logits = (1 - 2 * y) * logits.squeeze()
            f_loss = torch.clamp(target_logits + 1, min=0)

            loss = l2_dist + self.c * f_loss
            optimizer.zero_grad()
            loss.mean().backward()
            optimizer.step()

        delta = torch.tanh(w) * 0.5
        x_adv = torch.clamp(x + delta, 0, 1)
        return x_adv.detach()


class AdversarialTrainer:
    def __init__(
        self,
        model: nn.Module,
        attack_fn: Callable = None,
        attack_prob: float = 0.5
    ):
        self.model = model
        self.attack = attack_fn or PGDAttack()
        self.attack_prob = attack_prob

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() < self.attack_prob:
            x_adv = self.attack.generate(self.model, x, y)
            outputs = self.model(x_adv)
        else:
            outputs = self.model(x)
        return outputs["logits"]
