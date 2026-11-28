from research.models.hkr_net.blocks import Conv2d
from research.models.hkr_net.core import Module, sigmoid


class SpatialAttention(Module):
    def __init__(self, channels, *, rng):
        if channels <= 0:
            raise ValueError("channels phai lon hon 0")
        self.score = Conv2d(channels, 1, kernel_size=1, padding=0, rng=rng)

    def forward(self, tensor):
        weights = sigmoid(self.score.forward(tensor))
        return tensor * weights
