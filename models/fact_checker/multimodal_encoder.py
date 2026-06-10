import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor, RobertaModel, RobertaTokenizer


class VisualEncoder(nn.Module):
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", freeze: bool = True):
        super().__init__()
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        self.output_dim = self.model.config.projection_dim

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        vision_outputs = self.model.get_image_features(pixel_values)
        return F.normalize(vision_outputs, dim=-1)


class TextEncoder(nn.Module):
    def __init__(self, model_name: str = "roberta-base", freeze: bool = True):
        super().__init__()
        self.model = RobertaModel.from_pretrained(model_name)
        self.tokenizer = RobertaTokenizer.from_pretrained(model_name)
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        self.output_dim = self.model.config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state[:, 0, :]


class MultimodalFusion(nn.Module):
    def __init__(self, visual_dim: int, text_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.fusion_layer = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
        )

    def forward(self, visual_feats: torch.Tensor, text_feats: torch.Tensor) -> torch.Tensor:
        v = self.visual_proj(visual_feats).unsqueeze(1)
        t = self.text_proj(text_feats).unsqueeze(1)
        attn_out, _ = self.cross_attention(v, t, t)
        fused = self.fusion_layer(attn_out.squeeze(1))
        return fused


class MultimodalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual_encoder = VisualEncoder()
        self.text_encoder = TextEncoder()
        self.fusion = MultimodalFusion(
            visual_dim=self.visual_encoder.output_dim,
            text_dim=self.text_encoder.output_dim
        )

    def forward(
        self,
        pixel_values: torch.Tensor = None,
        input_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None
    ) -> dict:
        visual_feats = None
        text_feats = None
        if pixel_values is not None:
            visual_feats = self.visual_encoder(pixel_values)
        if input_ids is not None:
            text_feats = self.text_encoder(input_ids, attention_mask)

        fused = None
        if visual_feats is not None and text_feats is not None:
            fused = self.fusion(visual_feats, text_feats)

        return {
            "visual_features": visual_feats,
            "text_features": text_feats,
            "fused_features": fused,
        }
