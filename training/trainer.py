import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import Dict, Optional, Callable
from pathlib import Path
from config import settings
from utils.logger import logger


class DeepShieldTrainer:
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        criterion: nn.Module = None,
        optimizer: torch.optim.Optimizer = None,
        scheduler: torch.optim.lr_scheduler._LRScheduler = None,
        device: str = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion or nn.BCEWithLogitsLoss()
        self.optimizer = optimizer or torch.optim.AdamW(
            model.parameters(),
            lr=settings.LEARNING_RATE,
            weight_decay=settings.WEIGHT_DECAY,
        )
        self.scheduler = scheduler
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.current_epoch = 0
        self.best_metric = 0.0

    def train_epoch(self) -> Dict:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, batch in enumerate(self.train_loader):
            inputs, targets = batch
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs["logits"], targets)
            loss.backward()

            if settings.GRADIENT_CLIP_VAL > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), settings.GRADIENT_CLIP_VAL)

            self.optimizer.step()

            total_loss += loss.item()
            probs = torch.sigmoid(outputs["logits"])
            predicted = (probs > 0.5).float()
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

        avg_loss = total_loss / len(self.train_loader)
        accuracy = correct / total

        return {"loss": avg_loss, "accuracy": accuracy}

    @torch.no_grad()
    def validate(self) -> Dict:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in self.val_loader:
            inputs, targets = batch
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            outputs = self.model(inputs)
            loss = self.criterion(outputs["logits"], targets)

            total_loss += loss.item()
            probs = torch.sigmoid(outputs["logits"])
            predicted = (probs > 0.5).float()
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

        avg_loss = total_loss / len(self.val_loader)
        accuracy = correct / total

        return {"loss": avg_loss, "accuracy": accuracy}

    def fit(self, num_epochs: int = None) -> Dict:
        num_epochs = num_epochs or settings.NUM_EPOCHS
        history = {"train": [], "val": []}

        for epoch in range(num_epochs):
            self.current_epoch = epoch
            train_metrics = self.train_epoch()
            history["train"].append(train_metrics)

            if self.val_loader:
                val_metrics = self.validate()
                history["val"].append(val_metrics)

                if val_metrics["accuracy"] > self.best_metric:
                    self.best_metric = val_metrics["accuracy"]
                    self._save_checkpoint("best_model.pth")

            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            logger.info(
                f"Epoch {epoch+1}/{num_epochs} - "
                f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.4f}"
                + (f", Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}" if self.val_loader else "")
            )

        return history

    def _save_checkpoint(self, filename: str):
        path = Path(settings.MODELS_DIR) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_metric": self.best_metric,
        }
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.best_metric = checkpoint.get("best_metric", 0.0)
        logger.info(f"Checkpoint loaded from {path}")
