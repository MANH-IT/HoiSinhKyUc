from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class HKRNetConfig:
    base_channels: int = 16
    levels: int = 2
    encoder_blocks: tuple = (1, 1)
    decoder_blocks: tuple = (1, 1)
    bottleneck_blocks: int = 2
    use_attention: bool = True
    mask_aware: bool = False
    kernel_size: int = 3
    residual_scale: float = 1.0
    seed: int = 20261125
    output_channels: int = 3

    def __post_init__(self):
        encoder_blocks = tuple(int(value) for value in self.encoder_blocks)
        decoder_blocks = tuple(int(value) for value in self.decoder_blocks)
        object.__setattr__(self, "encoder_blocks", encoder_blocks)
        object.__setattr__(self, "decoder_blocks", decoder_blocks)
        if int(self.base_channels) <= 0:
            raise ValueError("base_channels phai lon hon 0")
        if int(self.levels) < 0 or int(self.levels) > 3:
            raise ValueError("levels phai nam trong [0, 3]")
        if len(encoder_blocks) != self.levels or len(decoder_blocks) != self.levels:
            raise ValueError("encoder_blocks va decoder_blocks phai co do dai bang levels")
        if any(value < 0 for value in encoder_blocks + decoder_blocks):
            raise ValueError("so block khong duoc am")
        if int(self.bottleneck_blocks) < 0:
            raise ValueError("bottleneck_blocks khong duoc am")
        if int(self.kernel_size) < 1 or int(self.kernel_size) % 2 == 0:
            raise ValueError("kernel_size phai le va lon hon 0")
        if not isfinite(float(self.residual_scale)) or float(self.residual_scale) <= 0.0:
            raise ValueError("residual_scale phai huu han va lon hon 0")
        if int(self.seed) < 0:
            raise ValueError("seed khong duoc am")
        if int(self.output_channels) <= 0:
            raise ValueError("output_channels phai lon hon 0")

    @property
    def input_channels(self):
        return 4 if self.mask_aware else 3

    @property
    def channels_per_level(self):
        return tuple(self.base_channels * (2 ** level) for level in range(self.levels + 1))

    def to_dict(self):
        return {
            "base_channels": self.base_channels,
            "levels": self.levels,
            "encoder_blocks": list(self.encoder_blocks),
            "decoder_blocks": list(self.decoder_blocks),
            "bottleneck_blocks": self.bottleneck_blocks,
            "use_attention": self.use_attention,
            "mask_aware": self.mask_aware,
            "kernel_size": self.kernel_size,
            "residual_scale": self.residual_scale,
            "seed": self.seed,
            "output_channels": self.output_channels,
            "input_channels": self.input_channels,
        }
