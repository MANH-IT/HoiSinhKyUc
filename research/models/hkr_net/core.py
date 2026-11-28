import numpy as np


def _as_tensor(value):
    return value if isinstance(value, Tensor) else Tensor(value)


def _unbroadcast(gradient, shape):
    gradient = np.asarray(gradient, dtype=np.float32)
    if gradient.shape == shape:
        return gradient
    if len(gradient.shape) < len(shape):
        raise ValueError("gradient khong khop de gop nguoc")
    axes = list(range(len(gradient.shape) - len(shape)))
    for axis, size in enumerate(shape):
        grad_axis = axis + len(gradient.shape) - len(shape)
        if size == 1 and gradient.shape[grad_axis] != 1:
            axes.append(grad_axis)
    if axes:
        gradient = np.sum(gradient, axis=tuple(axes), keepdims=True)
    return gradient.reshape(shape)


class Tensor:
    def __init__(self, data, *, requires_grad=False, parents=(), backward_fn=None):
        self.data = np.asarray(data, dtype=np.float32)
        self.requires_grad = bool(requires_grad)
        self.grad = np.zeros_like(self.data, dtype=np.float32) if self.requires_grad else None
        self._parents = tuple(parents)
        self._backward_fn = backward_fn

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def zero_grad(self):
        if self.grad is not None:
            self.grad.fill(0.0)

    def backward(self, gradient=None):
        if not self.requires_grad:
            raise ValueError("tensor khong yeu cau gradient")
        if gradient is None:
            gradient = np.ones_like(self.data, dtype=np.float32)
        gradient = np.asarray(gradient, dtype=np.float32)
        if gradient.shape != self.shape:
            raise ValueError("gradient phai co cung shape voi tensor")
        order = []
        seen = set()

        def visit(tensor):
            if id(tensor) in seen:
                return
            seen.add(id(tensor))
            for parent in tensor._parents:
                if parent.requires_grad:
                    visit(parent)
            order.append(tensor)

        visit(self)
        self.grad = self.grad + gradient
        for tensor in reversed(order):
            if tensor._backward_fn is None:
                continue
            parent_grads = tensor._backward_fn(tensor.grad)
            for parent, parent_grad in zip(tensor._parents, parent_grads):
                if not parent.requires_grad or parent_grad is None:
                    continue
                parent.grad = parent.grad + _unbroadcast(parent_grad, parent.shape)

    def __add__(self, other):
        other = _as_tensor(other)
        result = Tensor(
            self.data + other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            parents=(self, other),
            backward_fn=lambda grad: (grad, grad),
        )
        return result

    def __radd__(self, other):
        return _as_tensor(other) + self

    def __sub__(self, other):
        return self + (-_as_tensor(other))

    def __rsub__(self, other):
        return _as_tensor(other) + (-self)

    def __neg__(self):
        return Tensor(
            -self.data,
            requires_grad=self.requires_grad,
            parents=(self,),
            backward_fn=lambda grad: (-grad,),
        )

    def __mul__(self, other):
        other = _as_tensor(other)
        result = Tensor(
            self.data * other.data,
            requires_grad=self.requires_grad or other.requires_grad,
            parents=(self, other),
            backward_fn=lambda grad: (grad * other.data, grad * self.data),
        )
        return result

    def __rmul__(self, other):
        return _as_tensor(other) * self

    def relu(self):
        return relu(self)

    def sigmoid(self):
        return sigmoid(self)

    def clip(self, low, high):
        return clip(self, low, high)

    def sum(self):
        return reduce_sum(self)

    def mean(self):
        return reduce_mean(self)


class Parameter(Tensor):
    def __init__(self, data):
        super().__init__(data, requires_grad=True)


class Module:
    def parameters(self):
        found = []

        def collect(value):
            if isinstance(value, Parameter):
                found.append(value)
            elif isinstance(value, Module):
                found.extend(value.parameters())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    collect(item)
            elif isinstance(value, dict):
                for item in value.values():
                    collect(item)

        for value in self.__dict__.values():
            collect(value)
        return found

    def zero_grad(self):
        for parameter in self.parameters():
            parameter.zero_grad()


def count_parameters(module):
    return sum(parameter.data.size for parameter in module.parameters())


def relu(tensor):
    return Tensor(
        np.maximum(tensor.data, 0.0),
        requires_grad=tensor.requires_grad,
        parents=(tensor,),
        backward_fn=lambda grad: (grad * (tensor.data > 0.0),),
    )


def sigmoid(tensor):
    values = 1.0 / (1.0 + np.exp(-tensor.data))
    return Tensor(
        values,
        requires_grad=tensor.requires_grad,
        parents=(tensor,),
        backward_fn=lambda grad: (grad * values * (1.0 - values),),
    )


def clip(tensor, low, high):
    if float(low) >= float(high):
        raise ValueError("low phai nho hon high")
    return Tensor(
        np.clip(tensor.data, low, high),
        requires_grad=tensor.requires_grad,
        parents=(tensor,),
        backward_fn=lambda grad: (grad * ((tensor.data > low) & (tensor.data < high)),),
    )


def concatenate(tensors, axis=1):
    tensors = tuple(tensors)
    if not tensors:
        raise ValueError("danh sach tensor khong duoc rong")
    data = np.concatenate([tensor.data for tensor in tensors], axis=axis)
    parents = tuple(tensor for tensor in tensors if tensor.requires_grad)
    parent_sizes = [tensor.shape[axis] for tensor in parents]

    def split_grad(grad):
        slices = []
        offset = 0
        for size in parent_sizes:
            index = [slice(None)] * len(grad.shape)
            index[axis] = slice(offset, offset + size)
            slices.append(grad[tuple(index)])
            offset += size
        return tuple(slices)

    return Tensor(
        data,
        requires_grad=any(tensor.requires_grad for tensor in tensors),
        parents=parents,
        backward_fn=split_grad,
    )


def reduce_sum(tensor):
    return Tensor(
        np.array(np.sum(tensor.data), dtype=np.float32),
        requires_grad=tensor.requires_grad,
        parents=(tensor,),
        backward_fn=lambda grad: (np.full(tensor.shape, float(grad), dtype=np.float32),),
    )


def reduce_mean(tensor):
    return Tensor(
        np.array(np.mean(tensor.data), dtype=np.float32),
        requires_grad=tensor.requires_grad,
        parents=(tensor,),
        backward_fn=lambda grad: (np.full(tensor.shape, float(grad) / tensor.data.size, dtype=np.float32),),
    )


def _conv_output_dim(size, kernel, stride, padding):
    result = (size + 2 * padding - kernel) // stride + 1
    if result <= 0:
        raise ValueError("input qua nho cho kernel/stride/padding da cho")
    return result


def _im2col(data, kernel_h, kernel_w, stride, padding):
    batch, channels, height, width = data.shape
    out_h = _conv_output_dim(height, kernel_h, stride, padding)
    out_w = _conv_output_dim(width, kernel_w, stride, padding)
    padded = np.pad(
        data,
        ((0, 0), (0, 0), (padding, padding), (padding, padding)),
        mode="constant",
    )
    columns = np.empty((batch, channels, kernel_h, kernel_w, out_h, out_w), dtype=data.dtype)
    for row in range(kernel_h):
        for col in range(kernel_w):
            columns[:, :, row, col, :, :] = padded[
                :,
                :,
                row : row + stride * out_h : stride,
                col : col + stride * out_w : stride,
            ]
    return columns, padded


def _col2im(columns, padded, stride):
    batch, channels, kernel_h, kernel_w, out_h, out_w = columns.shape
    result = np.zeros_like(padded)
    for row in range(kernel_h):
        for col in range(kernel_w):
            for out_row in range(out_h):
                for out_col in range(out_w):
                    result[
                        :,
                        :,
                        out_row * stride + row,
                        out_col * stride + col,
                    ] += columns[:, :, row, col, out_row, out_col]
    return result


def conv2d(input_tensor, weight, bias=None, *, stride=1, padding=1):
    if input_tensor.data.ndim != 4:
        raise ValueError("conv2d can input NCHW")
    if weight.data.ndim != 4:
        raise ValueError("weight phai co dang OIHW")
    batch, channels, height, width = input_tensor.shape
    out_channels, in_channels, kernel_h, kernel_w = weight.shape
    if channels != in_channels:
        raise ValueError("so kenh input khong khop weight")
    out_h = _conv_output_dim(height, kernel_h, stride, padding)
    out_w = _conv_output_dim(width, kernel_w, stride, padding)
    columns, padded = _im2col(input_tensor.data, kernel_h, kernel_w, stride, padding)
    flat_columns = columns.reshape(batch, channels * kernel_h * kernel_w, out_h * out_w)
    flat_weight = weight.data.reshape(out_channels, channels * kernel_h * kernel_w)
    output = np.einsum("ci,nim->ncm", flat_weight, flat_columns).reshape(batch, out_channels, out_h, out_w)
    if bias is not None:
        output = output + bias.data.reshape(1, out_channels, 1, 1)
    parents = [input_tensor, weight] if bias is None else [input_tensor, weight, bias]

    def backward(grad):
        grad_columns_flat = None
        flat_grad = grad.reshape(batch, out_channels, out_h * out_w)
        if weight.requires_grad:
            flat_weight_grad = np.einsum("ncm,nim->ci", flat_grad, flat_columns)
            weight_grad = flat_weight_grad.reshape(weight.shape)
        else:
            weight_grad = None
        if input_tensor.requires_grad:
            grad_columns_flat = np.einsum("ncm,ci->nim", flat_grad, flat_weight)
            grad_columns = grad_columns_flat.reshape(columns.shape)
            grad_padded = _col2im(grad_columns, padded, stride)
            pad_y = slice(padding, padding + height)
            pad_x = slice(padding, padding + width)
            input_grad = grad_padded[:, :, pad_y, pad_x]
        else:
            input_grad = None
        if bias is not None and bias.requires_grad:
            bias_grad = np.sum(grad, axis=(0, 2, 3))
        else:
            bias_grad = None
        return input_grad, weight_grad, bias_grad

    return Tensor(
        output,
        requires_grad=any(parent.requires_grad for parent in parents),
        parents=tuple(parents),
        backward_fn=backward,
    )


def interpolate_nearest(input_tensor, size):
    if input_tensor.data.ndim != 4:
        raise ValueError("interpolate can input NCHW")
    target_h, target_w = int(size[0]), int(size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError("size phai lon hon 0")
    source_h, source_w = input_tensor.shape[2], input_tensor.shape[3]
    row_index = np.clip(np.floor((np.arange(target_h) + 0.5) * source_h / target_h).astype(int), 0, source_h - 1)
    col_index = np.clip(np.floor((np.arange(target_w) + 0.5) * source_w / target_w).astype(int), 0, source_w - 1)
    output = np.take(np.take(input_tensor.data, row_index, axis=2), col_index, axis=3)

    def backward(grad):
        input_grad = np.zeros_like(input_tensor.data)
        for target_row, source_row in enumerate(row_index):
            for target_col, source_col in enumerate(col_index):
                input_grad[:, :, source_row, source_col] += grad[:, :, target_row, target_col]
        return (input_grad,)

    return Tensor(
        output,
        requires_grad=input_tensor.requires_grad,
        parents=(input_tensor,),
        backward_fn=backward,
    )
