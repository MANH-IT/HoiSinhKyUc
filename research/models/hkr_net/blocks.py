import numpy as np

from research.models.hkr_net.core import Module, Parameter, conv2d, relu


class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, *, rng, stride=1, padding=None, use_bias=True):
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("so kenh phai lon hon 0")
        if kernel_size < 1:
            raise ValueError("kernel_size phai lon hon 0")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = self.kernel_size // 2 if padding is None else int(padding)
        scale = np.sqrt(2.0 / (self.in_channels * self.kernel_size * self.kernel_size))
        values = rng.normal(0.0, scale, size=(self.out_channels, self.in_channels, self.kernel_size, self.kernel_size))
        self.weight = Parameter(values.astype(np.float32))
        self.bias = Parameter(np.zeros(self.out_channels, dtype=np.float32)) if use_bias else None
        self.last_output_shape = None

    def forward(self, tensor):
        result = conv2d(
            tensor,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
        )
        self.last_output_shape = result.shape
        return result

    def flops(self):
        if self.last_output_shape is None:
            return 0
        batch, _, height, width = self.last_output_shape
        return 2 * batch * self.out_channels * self.in_channels * self.kernel_size * self.kernel_size * height * width

    def activation_bytes(self):
        if self.last_output_shape is None:
            return 0
        return int(np.prod(self.last_output_shape)) * np.dtype(np.float32).itemsize


class ConvReLU(Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, *, rng):
        self.conv = Conv2d(in_channels, out_channels, kernel_size, rng=rng)

    def forward(self, tensor):
        return relu(self.conv.forward(tensor))


class ResidualBlock(Module):
    def __init__(self, channels, kernel_size=3, *, rng):
        self.conv1 = Conv2d(channels, channels, kernel_size, rng=rng)
        self.conv2 = Conv2d(channels, channels, kernel_size, rng=rng)

    def forward(self, tensor):
        residual = tensor
        result = relu(self.conv1.forward(tensor))
        result = self.conv2.forward(result)
        return relu(result + residual)
