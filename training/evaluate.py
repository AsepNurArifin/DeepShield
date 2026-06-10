import torch
import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from config import settings


class Evaluator:
    def __init__(self, model: torch.nn.Module, device: str = None):
        self.model = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.no_grad()
    def evaluate(self, test_loader) -> Dict:
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []

        for inputs, labels in test_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)

            outputs = self.model(inputs)
            probs = torch.sigmoid(outputs["logits"])
            preds = (probs > 0.5).float()

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        all_probs = np.array(all_probs).flatten()
        all_preds = np.array(all_preds).flatten()
        all_labels = np.array(all_labels).flatten()

        metrics = {
            "accuracy": accuracy_score(all_labels, all_preds),
            "auc_roc": roc_auc_score(all_labels, all_probs),
            "f1_score": f1_score(all_labels, all_preds, average="binary"),
            "true_positive_rate": np.mean(all_preds[all_labels == 1]) if (all_labels == 1).sum() > 0 else 0,
            "true_negative_rate": np.mean(1 - all_preds[all_labels == 0]) if (all_labels == 0).sum() > 0 else 0,
        }

        # Success criteria evaluation
        metrics["success_criteria"] = {
            "auc_closed_set": metrics["auc_roc"] >= settings.TARGET_AUC_CLOSED,
            "fact_check_f1": metrics["f1_score"] >= settings.TARGET_FACTCHECK_F1,
        }

        return metrics

    def cross_dataset_evaluate(self, train_dataset: str, test_dataset: str, test_loader) -> Dict:
        metrics = self.evaluate(test_loader)
        metrics["cross_dataset"] = True
        metrics["train_dataset"] = train_dataset
        metrics["test_dataset"] = test_dataset
        metrics["generalization_ok"] = metrics["auc_roc"] >= settings.TARGET_AUC_CROSS
        return metrics

    def compression_robustness_evaluate(self, original_loader, compressed_loader) -> Dict:
        original_metrics = self.evaluate(original_loader)
        compressed_metrics = self.evaluate(compressed_loader)
        return {
            "original_accuracy": original_metrics["accuracy"],
            "compressed_accuracy": compressed_metrics["accuracy"],
            "compression_robustness_ok": compressed_metrics["accuracy"] >= settings.TARGET_COMPRESSION_ACC,
            "accuracy_drop": original_metrics["accuracy"] - compressed_metrics["accuracy"],
        }

    def adversarial_robustness_evaluate(self, clean_loader, attack_fn) -> Dict:
        clean_metrics = self.evaluate(clean_loader)
        from training.adversarial_trainer import FGSMAttack, PGDAttack

        self.model.eval()
        all_correct = []
        for inputs, labels in clean_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            x_adv = attack_fn.generate(self.model, inputs, labels)
            outputs = self.model(x_adv)
            probs = torch.sigmoid(outputs["logits"])
            preds = (probs > 0.5).float()
            all_correct.extend((preds == labels).cpu().numpy())

        adv_accuracy = np.mean(all_correct)
        return {
            "clean_accuracy": clean_metrics["accuracy"],
            "adversarial_accuracy": adv_accuracy,
            "adversarial_robustness_ok": adv_accuracy >= settings.TARGET_ADVERSARIAL_ACC,
        }
