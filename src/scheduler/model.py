"""CPU latency regressor for log median latency."""

from torch import Tensor, nn
import torch

FEATURES = (
    "batch", "sequence", "hidden", "expansion", "cpu_fraction",
    "weight_split", "cpu_flops", "gpu_flops", "mlp_transfer_bytes_est", "gpu_only"
)


class LatencyPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(len(FEATURES), 16)
        self.layer2 = nn.Linear(16, 8)
        self.layer3 = nn.Linear(8, 1)

    def forward(self, candidates: Tensor) -> Tensor:
        """Predict one log latency per normalized candidate."""
        x = torch.relu(self.layer1(candidates))
        x = torch.relu(self.layer2(x))
        return self.layer3(x)


@torch.inference_mode()
def predict_ms(checkpoint: dict, x: Tensor) -> Tensor:
    """Convert log predictions to median milliseconds."""
    features = tuple(checkpoint["features"])
    transform = checkpoint.get("target_transform")
    if features != FEATURES or transform != "log_p50_ms":
        raise ValueError("Unsupported checkpoint feature order or target transform")
    model = LatencyPredictor()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    normalized = (x - checkpoint["mean"]) / checkpoint["scale"]
    scores = model(normalized).squeeze(1)
    result = scores.exp()
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite latency prediction")
    return result
