import numpy as np

from research.models.hkr_net.attention import SpatialAttention
from research.models.hkr_net.blocks import Conv2d, ConvReLU, ResidualBlock
from research.models.hkr_net.config import HKRNetConfig
from research.models.hkr_net.core import Module, Tensor, clip, concatenate, count_parameters, interpolate_nearest


class HKRNet(Module):
    def __init__(self, config=None):
        self.config = config if config is not None else HKRNetConfig()
        rng = np.random.default_rng(self.config.seed)
        channels = self.config.channels_per_level
        kernel = self.config.kernel_size
        padding = kernel // 2

        self.shallow = ConvReLU(self.config.input_channels, channels[0], kernel, rng=rng)
        self.encoders = []
        for level in range(self.config.levels):
            layers = [Conv2d(channels[level], channels[level + 1], kernel, rng=rng, stride=2, padding=padding)]
            for _ in range(self.config.encoder_blocks[level]):
                layers.append(ResidualBlock(channels[level + 1], kernel, rng=rng))
            self.encoders.append(layers)

        self.bottleneck = [
            ResidualBlock(channels[-1], kernel, rng=rng)
            for _ in range(self.config.bottleneck_blocks)
        ]
        self.attention = SpatialAttention(channels[-1], rng=rng) if self.config.use_attention else None

        self.decoders = []
        for level in reversed(range(self.config.levels)):
            layers = [Conv2d(channels[level + 1] + channels[level], channels[level], kernel, rng=rng, padding=padding)]
            for _ in range(self.config.decoder_blocks[level]):
                layers.append(ResidualBlock(channels[level], kernel, rng=rng))
            self.decoders.append(layers)

        self.head = Conv2d(channels[0], self.config.output_channels, kernel, rng=rng, padding=padding)

    def forward(self, inputs, *, mask=None):
        image = inputs if isinstance(inputs, Tensor) else Tensor(inputs)
        if image.data.ndim != 4 or image.shape[1] != 3:
            raise ValueError("input phai co dang NCHW voi 3 kenh RGB")
        if image.shape[2] <= 0 or image.shape[3] <= 0:
            raise ValueError("chieu cao va chieu rong phai lon hon 0")
        if not np.isfinite(image.data).all():
            raise ValueError("input chua NaN hoac Inf")

        if self.config.mask_aware:
            mask_tensor = mask if isinstance(mask, Tensor) else Tensor(mask) if mask is not None else None
            if mask_tensor is None:
                raise ValueError("mask_aware yeu cau mask")
            if mask_tensor.shape != (image.shape[0], 1, image.shape[2], image.shape[3]):
                raise ValueError("mask phai co dang NCHW voi 1 kenh")
            source = concatenate((image, mask_tensor), axis=1)
        else:
            if mask is not None:
                raise ValueError("model khong bat mask; dat mask_aware=True")
            source = image

        features = self.shallow.forward(source)
        skips = [features]
        for layers in self.encoders:
            for layer in layers:
                features = layer.forward(features)
            skips.append(features)

        for block in self.bottleneck:
            features = block.forward(features)
        if self.attention is not None:
            features = self.attention.forward(features)

        for index, layers in enumerate(self.decoders):
            level = self.config.levels - index - 1
            skip = skips[level]
            features = interpolate_nearest(features, skip.shape[2:])
            features = concatenate((features, skip), axis=1)
            for layer in layers:
                features = layer.forward(features)

        residual = self.head.forward(features) * self.config.residual_scale
        return clip(image + residual, 0.0, 1.0)


def _conv_layers(module):
    found = []

    def collect(value):
        if isinstance(value, Conv2d):
            found.append(value)
        elif isinstance(value, Module):
            for item in value.__dict__.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)

    for value in module.__dict__.values():
        collect(value)
    return found


def model_summary(model, input_shape=(1, 3, 64, 64)):
    dummy = Tensor(np.zeros(input_shape, dtype=np.float32))
    output = model.forward(dummy)
    conv_layers = _conv_layers(model)
    parameter_bytes = sum(parameter.data.nbytes for parameter in model.parameters())
    activation_bytes = sum(layer.activation_bytes() for layer in conv_layers)
    return {
        "input_shape": tuple(input_shape),
        "output_shape": output.shape,
        "parameters": count_parameters(model),
        "trainable_parameters": count_parameters(model),
        "parameter_bytes": parameter_bytes,
        "activation_bytes": activation_bytes,
        "estimated_memory_bytes": parameter_bytes + activation_bytes,
        "estimated_flops": sum(layer.flops() for layer in conv_layers),
        "conv_layers": len(conv_layers),
        "engine": "numpy-from-scratch",
    }
