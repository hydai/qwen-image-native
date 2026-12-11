"""Export Tokyo block 0's group-128 INT4 down weights for ANE replay."""
import argparse
import json
import struct
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def export(checkpoint, destination, tile, expanded):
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
    if expanded:
        weights = (signed.reshape(n, k // group, group) * scales[:, :, None]).reshape(n, k, 1, 1)
    else:
        weights = signed[:, :, None, None].astype(types.nptype_from_builtin(types.int4))

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, k, 1, tile), dtype=types.fp16)],
                opset_version=ct.target.macOS15)
    def program(x):
        w = weights
        if not expanded:
            w = mb.constexpr_blockwise_shift_scale(data=weights, scale=scales[:, :, None, None])
        return mb.conv(x=x, weight=w, name="y0")

    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                       skip_model_load=True)
    destination.mkdir(parents=True, exist_ok=True)
    model.save(str(destination / "mlp_down.mlpackage"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--tile", type=int, default=2176)
    parser.add_argument("--expanded", action="store_true", help="Store the same dequantized FP16 weights")
    args = parser.parse_args()
    if args.tile < 32 or args.tile % 32:
        parser.error("--tile must be a positive multiple of 32")
    export(args.checkpoint, args.destination, args.tile, args.expanded)
