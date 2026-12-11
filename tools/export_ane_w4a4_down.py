"""Export Tokyo block 0's group-128 INT4 down weights for ANE replay."""
import argparse
import json
import struct
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def palette(signed, scales):
    indices = (signed + 8).astype(types.nptype_from_builtin(types.uint4))
    lut = scales[:, :, None, None, None, None] * np.arange(-8, 8, dtype=np.float16)[None, None, None, None, :, None]
    return mb.constexpr_lut_to_dense(indices=indices[:, :, None, None], lut=lut)


def export(checkpoint, destination, tile, expanded, group_palette, split_groups, target):
    n, k, group = 4096, 12288, 128
    prefix = "transformer_blocks.0.img_mlp.out."
    with checkpoint.open("rb") as reader:
        header_size, = struct.unpack("<Q", reader.read(8))
        tensors = json.loads(reader.read(header_size))
    if prefix + "smooth_scale" in tensors:
        raise ValueError("Expected group-128 INT4 down weights without SVDQuant")

    def tensor(suffix, dtype, checkpoint_dtype, shape):
        info = tensors[prefix + suffix]
        if info["dtype"] != checkpoint_dtype or tuple(info["shape"]) != shape:
            raise ValueError(f"Unexpected dtype or shape for {prefix + suffix}")
        return np.memmap(checkpoint, mode="r", dtype=dtype, shape=shape,
                         offset=8 + header_size + info["data_offsets"][0])

    packed = tensor("weight_i4", np.uint8, "U8", (n, k // 2))
    scales = tensor("weight_gscale", np.float32, "F32", (n, k // group))
    signed = np.empty((n, k), dtype=np.int8)
    signed[:, 0::2] = ((packed & 15) ^ 8).astype(np.int8) - 8
    signed[:, 1::2] = ((packed >> 4) ^ 8).astype(np.int8) - 8
    scales = scales.astype(np.float16)
    if not np.isfinite(scales).all():
        raise ValueError("The checkpoint scales must be finite in FP16")
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, tile), dtype=types.fp16)],
                opset_version=target)
    def program(x):
        if split_groups:
            activations = mb.split(x=x, axis=1, num_splits=k // group)
            partials = [
                mb.conv(x=a, weight=palette(signed[:, i * group:(i + 1) * group], scales[:, i:i + 1]))
                for i, a in enumerate(activations)
            ]
            while len(partials) > 1:
                reduced = [mb.add(x=a, y=b) for a, b in zip(partials[::2], partials[1::2])]
                if len(partials) % 2:
                    reduced.append(partials[-1])
                partials = reduced
            return partials[0]
        if expanded:
            w = (signed.reshape(n, k // group, group) * scales[:, :, None]).reshape(n, k, 1, 1)
        elif group_palette:
            w = palette(signed, scales)
        else:
            weights = signed[:, :, None, None].astype(types.nptype_from_builtin(types.int4))
            w = mb.constexpr_blockwise_shift_scale(data=weights, scale=scales[:, :, None, None])
        return mb.conv(x=x, weight=w, name="y0")

    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=target,
                       skip_model_load=True)
    destination.mkdir(parents=True, exist_ok=True)
    model.save(str(destination / "mlp_down.mlpackage"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--tile", type=int, default=2176)
    parser.add_argument("--target", choices=("macOS15", "macOS26"), default="macOS15")
    formats = parser.add_mutually_exclusive_group()
    formats.add_argument("--expanded", action="store_true", help="Store the same dequantized FP16 weights")
    formats.add_argument("--group-palette", action="store_true", help="Use one 4-bit palette per g128 weight block")
    formats.add_argument("--split-groups", action="store_true", help="Convolve each g128 group separately and sum")
    args = parser.parse_args()
    if args.tile < 32 or args.tile % 32:
        parser.error("--tile must be a positive multiple of 32")
    export(args.checkpoint, args.destination, args.tile, args.expanded, args.group_palette,
           args.split_groups, getattr(ct.target, args.target))
