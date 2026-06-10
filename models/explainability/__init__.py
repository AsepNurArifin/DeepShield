import torch
import numpy as np
import cv2
from typing import List, Optional
import matplotlib.pyplot as plt


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_backward_hook(backward_hook)

    def generate(self, x: torch.Tensor, class_idx: Optional[int] = None) -> np.ndarray:
        self.model.zero_grad()
        output = self.model(x)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        target = output[0, class_idx]
        target.backward()

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    @staticmethod
    def overlay_heatmap(cam: np.ndarray, image: np.ndarray, alpha: float = 0.5) -> np.ndarray:
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = (alpha * heatmap + (1 - alpha) * image).astype(np.uint8)
        return overlay


class LIMEExplainer:
    def __init__(self, model: torch.nn.Module, *args, **kwargs):
        self.model = model

    def explain(self, x: torch.Tensor, num_samples: int = 1000) -> dict:
        try:
            from lime import lime_image
            explainer = lime_image.LimeImageExplainer()
            explanation = explainer.explain_instance(
                x[0].permute(1, 2, 0).cpu().numpy(),
                self._predict_batch,
                top_labels=2,
                hide_color=0,
                num_samples=num_samples
            )
            return {"explanation": explanation}
        except ImportError:
            return {"error": "LIME not available"}

    def _predict_batch(self, images: np.ndarray) -> np.ndarray:
        batch = torch.from_numpy(images).permute(0, 3, 1, 2).float()
        with torch.no_grad():
            outputs = self.model(batch)
        return torch.sigmoid(outputs).cpu().numpy()


class AttentionRollout:
    def __init__(self, model: torch.nn.Module, head_fusion: str = "max"):
        self.model = model
        self.head_fusion = head_fusion
        self.attention_maps = []

    def _register_hooks(self):
        self.attention_maps = []
        def hook(module, input, output):
            if isinstance(output, tuple):
                attn = output[1]
            else:
                attn = output
            self.attention_maps.append(attn.detach())

    def generate(self, x: torch.Tensor) -> np.ndarray:
        self._register_hooks()
        _ = self.model(x)

        if not self.attention_maps:
            return np.zeros((x.shape[2], x.shape[3]))

        joint_attention = None
        for attn in self.attention_maps:
            if self.head_fusion == "mean":
                attn = attn.mean(dim=1)
            elif self.head_fusion == "max":
                attn = attn.max(dim=1)[0]

            if joint_attention is None:
                joint_attention = attn
            else:
                joint_attention = torch.matmul(attn, joint_attention)

        rollout = joint_attention[0, 0, 1:].reshape(int(np.sqrt(joint_attention.shape[-1] - 1)), -1)
        rollout = (rollout - rollout.min()) / (rollout.max() - rollout.min() + 1e-8)
        return rollout.cpu().numpy()


class ExplainabilityEngine:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module = None):
        self.model = model
        self.gradcam = GradCAM(model, target_layer) if target_layer else None
        self.lime = LIMEExplainer(model)
        self.attention_rollout = AttentionRollout(model)

    def explain(self, x: torch.Tensor, method: str = "gradcam") -> dict:
        result = {"method": method}
        if method == "gradcam" and self.gradcam:
            cam = self.gradcam.generate(x)
            result["heatmap"] = cam
            result["overlay"] = GradCAM.overlay_heatmap(cam, x[0].permute(1, 2, 0).cpu().numpy())
        elif method == "lime":
            result.update(self.lime.explain(x))
        elif method == "attention_rollout":
            rollout = self.attention_rollout.generate(x)
            result["attention_map"] = rollout
        return result

import torch.nn.functional as F
