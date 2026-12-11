"""Export block 0's W8 ConvRot matrices as fixed-width Core ML projections."""
import argparse
import json
import struct
import time
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types


def export(checkpoint, dest, tile, quantized):
    with checkpoint.open("rb") as reader:
        size, = struct.unpack("<Q", reader.read(8))
        tensors = json.loads(reader.read(size))

    def weights(key):
        entry = tensors["transformer_blocks.0." + key + ".weight"]
        if entry["dtype"] != "I8":
            raise ValueError(f"{key} requires an INT8 ConvRot checkpoint")
        return np.memmap(checkpoint, mode="r", dtype=np.int8, shape=tuple(entry["shape"]),
                         offset=8 + size + entry["data_offsets"][0])

    dest.mkdir(parents=True, exist_ok=True)
    for name in ("qkv", "attention_out", "gate_up", "mlp_down"):
        if name == "qkv":
            banks = [np.concatenate([weights("attn.to_" + k) for k in "qkv"])]
        elif name == "gate_up":
            if "transformer_blocks.0.img_mlp.gate_up.weight" in tensors:
                banks = np.split(weights("img_mlp.gate_up"), 2)
            else:
                banks = [weights(k) for k in ("img_mlp.gate_layer", "img_mlp.proj")]
        else:
            banks = [weights("attn.to_out.0" if name == "attention_out" else "img_mlp.out")]
        width = banks[0].shape[1]
        scale = np.float16(1 / 128)
        start = time.perf_counter()

        @mb.program(input_specs=[mb.TensorSpec(shape=(1, width, 1, tile), dtype=types.fp16)],
                    opset_version=ct.target.macOS14)
        def program(x):
            if quantized:
                q = mb.quantize(input=x, scale=scale, output_dtype="int8")
                x = mb.dequantize(input=q, scale=scale)
            outputs = []
            for i, bank in enumerate(banks):
                w = bank[:, :, None, None]
                if quantized:
                    w = mb.constexpr_affine_dequantize(quantized_data=w, zero_point=np.int8(0),
                                                       scale=scale, axis=np.int32(0))
                else:
                    w = w.astype(np.float16) * scale
                outputs.append(mb.conv(x=x, weight=w, name="y" + str(i)))
            return tuple(outputs)

        model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS14,
                           skip_model_load=True)
        model.save(str(dest / (name + ".mlpackage")))
        print(f"{name}: {time.perf_counter()-start:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--tile", type=int, default=1024)
    parser.add_argument("--quantized", action="store_true", help="Export W8A8 Q/DQ around convolution")
    args = parser.parse_args()
    if args.tile < 32 or args.tile % 32:
        parser.error("--tile must be a positive multiple of 32")
    export(args.checkpoint, args.dest, args.tile, args.quantized)
