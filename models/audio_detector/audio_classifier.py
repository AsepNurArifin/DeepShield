import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2Model, HubertModel


class Wav2Vec2Encoder(nn.Module):
    def __init__(self, pretrained: bool = True, freeze: bool = True):
        super().__init__()
        if pretrained:
            self.model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
        else:
            self.model = Wav2Vec2Model(Wav2Vec2Model.config_class())
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        self.output_dim = 768

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        outputs = self.model(waveform)
        return outputs.last_hidden_state.mean(dim=1)


class HuBERTEncoder(nn.Module):
    def __init__(self, pretrained: bool = True, freeze: bool = True):
        super().__init__()
        if pretrained:
            self.model = HubertModel.from_pretrained("facebook/hubert-base-ls960")
        else:
            self.model = HubertModel(HubertModel.config_class())
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
        self.output_dim = 768

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        outputs = self.model(waveform)
        return outputs.last_hidden_state.mean(dim=1)


class MelSpecResNet(nn.Module):
    def __init__(self, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        from torchvision.models import resnet18
        self.resnet = resnet18(weights="IMAGENET1K_V1")
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, mel_spec: torch.Tensor) -> torch.Tensor:
        if mel_spec.dim() == 3:
            mel_spec = mel_spec.unsqueeze(1)
        return self.resnet(mel_spec)


class AudioDeepfakeDetector(nn.Module):
    def __init__(self, encoder_type: str = "wav2vec2", dropout: float = 0.3):
        super().__init__()
        self.encoder_type = encoder_type
        if encoder_type == "wav2vec2":
            self.encoder = Wav2Vec2Encoder(pretrained=True, freeze=True)
            input_dim = 768
        elif encoder_type == "hubert":
            self.encoder = HuBERTEncoder(pretrained=True, freeze=True)
            input_dim = 768
        else:
            self.encoder = MelSpecResNet()
            input_dim = 2

        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, waveform: torch.Tensor) -> dict:
        features = self.encoder(waveform)
        logits = self.classifier(features)
        return {"logits": logits, "features": features}

    def predict(self, waveform: torch.Tensor) -> dict:
        self.eval()
        with torch.no_grad():
            output = self.forward(waveform)
            probs = torch.sigmoid(output["logits"])
            return {
                "prediction": (probs > 0.5).float(),
                "confidence": probs,
                "is_fake": (probs > 0.5).bool(),
            }
