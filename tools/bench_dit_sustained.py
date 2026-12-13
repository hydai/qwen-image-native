"""Measure fresh M5 Max launches with a continuous, system-wide macmon trace."""
import argparse
from contextlib import contextmanager
import ctypes
import datetime
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import pty
import subprocess
import tempfile
import threading
import time

from analyze_sdpa import TOKYO

# Same Tokyo fixture and launch flags as the head-scheduling experiment.
FILES = {
    "noise.bin": "dd641c1cd125c6c46a84bc256b6443859887337cf031cb4ad39b5b4eb8386c89",
    "sigmas.bin": "fe5385494537d4b785034e9728ce82a163e0123ffba1f2d4b476688321a6e098",
    "tok_ids.bin": "0010f2a15fdf5bc4dd760140962b0ae1b3abbf1b04607a76d73df7db0bd6979b",
}
TE_CASES = {"L": "normal", "R": "ahead", "S": "ordered", "T": "ordered-ahead", "A": "adaptive"}
PIPELINES = {"D": "base", "I": "simd", "C": "cap", "X": "fixed", "P": "all"}
LAYOUTS = {"Q": "qkv-fused", "H": "attn-combo", "V": "i8-tuned", "J": "joint-layout"}
STORES = {"O": "base", "G": "gate4", "W": "down4", "Y": "both4", "K": "down1"}
STRIDES = {"0": "base", "1": "view", "2": "qkvpad", "3": "gatepad", "4": "bothpad"}
KEYS = {"5": "base", "6": "mask", "7": "keys32", "8": "keys64", "9": "keys128"}
COMBOS = {"a": "base", "h": "heads", "d": "down4", "c": "combined", "f": "full4"}
TOKENS = {"b": "base", "o": "out4", "w": "down4", "r": "resid4", "v": "stores4"}
GRAPHS = {"t": "base", "m": "tokenall", "n": "headall", "i": "head1", "j": "head4"}
# u and e are the same invocation with separate output files.
COMPILED = {"u": "base", "k": "head1", "e": "base"}
TILES = {"l": "base", "q": "row8", "s": "mortonN", "p": "panel8", "z": "mortonM"}
STRASSEN = {"E": "base", "Z": "full", "x": "local32", "y": "local64"}
ZERO = {"_": "base", "g": "skip"}
CASES = {
    **{k: ("bench_dit_zero", "--dit-fused", "--zero-experiment", v) for k, v in ZERO.items()},
    **{k: ("bench_dit_strassen", "--dit-fused", "--strassen-experiment", v) for k, v in STRASSEN.items()},
    **{k: ("bench_dit_combo_metallib", "--dit-fused", "--pipeline-experiment", "tile-" + v)
       for k, v in TILES.items()},
    **{k: ("bench_dit_combo_metallib", "--dit-fused", "--pipeline-experiment", "layout-" + v)
       for k, v in COMPILED.items()},
    **{k: ("bench_dit_combo", "--dit-fused", "--pipeline-experiment", "layout-" + v) for k, v in GRAPHS.items()},
    **{k: ("bench_dit_combo", "--dit-fused", "--pipeline-experiment", "token-" + v) for k, v in TOKENS.items()},
    **{k: ("bench_dit_combo", "--dit-fused", "--pipeline-experiment", v) for k, v in COMBOS.items()},
    **{k: ("bench_dit_keys", "--dit-fused", "--pipeline-experiment", v) for k, v in KEYS.items()},
    **{k: ("bench_dit_stride", "--dit-fused", "--pipeline-experiment", v) for k, v in STRIDES.items()},
    **{k: ("bench_dit_stores", "--dit-fused", "--pipeline-experiment", v) for k, v in STORES.items()},
    **{k: ("bench_dit_pipeline", "--dit-fused", "--pipeline-experiment", v) for k, v in PIPELINES.items()},
    **{k: ("bench_te_load", "--dit-fused", "--te-experiment", v) for k, v in TE_CASES.items()},
    **{k: ("bench_dit_throughput", "--dit-experiment", v) for k, v in LAYOUTS.items()},
    "N": ("bench_dit_throughput", "--dit-experiment", "qkv-normal"),
    "U": ("bench_dit_throughput", "--dit-experiment", "qkv-user"),
    "F": ("qwen_image_native", "--dit-fused"),
    "M": ("qwen_image_native_metallib", "--dit-fused"),
    "B": ("qwen_image_native",),
}
PREFIXES = {
    "load": "[MEM] after_dit_load",
    "dit": "[TIME] Native DiT 8 steps total:",
    "vae_load": "[MEM] after_vae_load",
    "vae": "[TIME] Native VAE decode",
    "png": "[INFO] Saved native PNG",
}
FIELDS = ("gpu_freq_mhz", "gpu_active_ratio", "gpu_power", "cpu_power", "ram_power")


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


class Monitor:
    """Use receipt times on the same monotonic clock as the CLI stage markers."""

    def __init__(self, out, interval):
        self.out = out
        self.interval = interval
        self.ready = threading.Event()
        self.error = None
        self.worker = threading.Thread(target=self.read)

    def read(self):
        try:
            with (self.out / "samples.jsonl").open("x", buffering=1) as f:
                for raw in self.proc.stdout:
                    received = time.monotonic()
                    wall = time.time()
                    data = json.loads(raw)
                    stamp = datetime.datetime.fromisoformat(data["timestamp"]).timestamp()
                    row = {k: data[k] for k in FIELDS}
                    row.update(
                        t=received,
                        delay=wall - stamp,
                        gpu_c=data["temp"]["gpu_temp_avg"],
                        fans=[item["rpm"] for item in data["fans"]],
                        ac=data["battery_plugged"],
                        pressure=data["memory"]["pressure_level"],
                    )
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                    self.ready.set()
        except Exception as e:
            self.error = e
        finally:
            self.ready.set()

    def check(self):
        if self.error or self.proc.poll() is not None:
            raise RuntimeError("macmon stopped or produced invalid samples") from self.error

    def __enter__(self):
        self.proc = subprocess.Popen(["macmon", "pipe", "-i", str(self.interval)], stdout=subprocess.PIPE)
        self.worker.start()
        try:
            if not self.ready.wait(10):
                raise RuntimeError("No samples from macmon")
            self.check()
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
        self.proc.wait()
        self.worker.join()
        self.proc.stdout.close()

    def __exit__(self, kind, value, tb):
        self.close()
        if kind is None and self.error:
            raise self.error


def timed(args, log):
    # A terminal makes libc flush every line without editing the measured binary.
    # Time the actual process with /usr/bin/time. Never count the monitor's start.
    events = {}
    env = dict(os.environ)
    env.pop("MTL_DEBUG_LAYER", None)
    master, slave = pty.openpty()
    try:
        with log.open("xb") as f:
            events["start"] = time.monotonic()
            proc = subprocess.Popen(["/usr/bin/time", "-p", *args], stdout=slave, stderr=slave, env=env)
            os.close(slave)
            slave = None
            with proc, os.fdopen(master, "rb") as stream:
                master = None
                while True:
                    try:
                        raw = stream.readline()
                    except OSError as e:
                        if e.errno != errno.EIO:
                            raise
                        break
                    if not raw:
                        break
                    stamp = time.monotonic()
                    f.write(raw.replace(b"\r\n", b"\n"))
                    for name, prefix in PREFIXES.items():
                        if raw.startswith(prefix.encode()):
                            if name in events:
                                raise RuntimeError("Duplicate stage marker")
                            events[name] = stamp
            events["end"] = time.monotonic()
    finally:
        for fd in master, slave:
            if fd is not None:
                os.close(fd)
    if proc.returncode:
        raise RuntimeError(f"Generation failed. See {log}")
    if list(events) != ["start", *PREFIXES, "end"]:
        raise RuntimeError(f"Missing or reordered markers in {log}")
    return events


@contextmanager
def te_checkpoint(out, fresh):
    """Give each launch a distinct APFS file mapping without purging the system cache."""
    if not fresh:
        yield []
        return
    source = Path("models/text_encoders/qwen3vl_8b_int8_convrot.safetensors")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        target = Path(tmp) / source.name
        clone = ctypes.CDLL(None, use_errno=True).clonefile
        clone.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        clone.restype = ctypes.c_int
        if clone(os.fsencode(source), os.fsencode(target), 0):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(target))
        if target.samefile(source) or target.stat().st_size != source.stat().st_size:
            raise RuntimeError("Unexpected TE clone")
        yield ["--te-path", target]


def launch(out, bins, hashes, name, tag, fixture, fresh_te=False):
    stem = out / name
    binary, *options = CASES[tag]
    exe = bins / binary
    if digest(exe) != hashes[binary]:
        raise RuntimeError(f"Binary changed during measurement: {exe}")
    args = [
        exe,
        "--mode",
        "generate",
        "--ref-dir",
        fixture,
        "--width",
        "1824",
        "--height",
        "1216",
        "--steps",
        "8",
        "--metal-latency-trial",
        *options,
        "--out-png",
        stem.with_suffix(".png"),
        "--json-out",
        stem.with_suffix(".json"),
    ]
    with te_checkpoint(out, fresh_te) as extra:
        events = timed([*args, *extra], stem.with_suffix(".log"))
    if digest(stem.with_suffix(".png")) != TOKYO:
        raise RuntimeError(f"Tokyo PNG mismatch in {name}")
    meta = json.loads(stem.with_suffix(".json").read_text())
    print(
        f"{name} wall ~{events['end']-events['start']:.2f} s, DiT {meta['dit_total_s']:.3f} s, PNG exact",
        flush=True,
    )
    return dict(name=name, case=tag, events=events, binary=hashes[binary])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory")
    parser.add_argument("--bin-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--order",
        default="QQQQQ",
        help="Q qkv-fused, H head-major SDPA, V vector stores, J both layouts, "
        "N instrumented default QoS, U instrumented user-initiated QoS, "
        "B latency trial, F fused, M precompiled fused, "
        "L normal TE, R read ahead, S file order, T file order with read-ahead, A adaptive, "
        "D default pipelines, I SIMD multiple, C cap 128, X fixed 128, P all three, "
        "O original MLP stores, G gate4, W down4, Y both4, K down1, "
        "0 dense weights, 1 dense views, 2 QKV padding, 3 gate/up padding, 4 both padded, "
        "5 dense SDPA, 6 zero mask, 7/8/9 masked K/V aligned to 32/64/128 rows, "
        "a fused control, h head-major, d down4, c head-major with down4, f head-major with all vector stores, "
        "b token-major control, o out4, w down4, r both residuals, v all three stores, "
        "t two residuals at token-major 1x32, i head-major 1x32, j head-major 4x8, "
        "m and n add four-channel gate/up to t and j, "
        "u and e duplicate token-major controls with metallib, k head-major 1x32 with metallib, "
        "l original MLP panels, q row8, s mortonN, p fixed panel8, z mortonM (all with metallib), "
        "E paired gate control, Z seven stored products, x/y local Strassen with 32/64 rows (metallib), "
        "_ dense down, g skip exact zero strips (metallib)",
    )
    parser.add_argument("--fresh-te", action="store_true", help="Use a fresh APFS TE clone per launch")
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument(
        "--pause", type=float, default=60, help="Seconds between blocks, included in throughput"
    )
    parser.add_argument("--interval", type=int, default=250, help="macmon sampling interval in ms")
    config = parser.parse_args()
    order, out = config.order, config.output
    if config.fresh_te and set(order) - TE_CASES.keys():
        parser.error("--fresh-te requires TE benchmark cases")
    if out.exists():
        parser.error(f"Output path already exists: {out}")
    if not order or set(order) - CASES.keys() or config.blocks < 1 or not 0 <= config.pause < math.inf:
        parser.error("Use a nonempty order, positive block count and nonnegative finite pause")
    if not 100 <= config.interval <= 500:
        parser.error("Choose a sample interval between 100 and 500 ms")
    fixture = Path("build/tokyo-1824")
    if any(digest(fixture / k) != sha for k, sha in FILES.items()):
        raise RuntimeError("Expected the Tokyo fixture from experiment 26")
    binaries = sorted({CASES[c][0] for c in order})
    hashes = {binary: digest(config.bin_dir / binary) for binary in binaries}
    version = subprocess.check_output(["macmon", "--version"], text=True).strip()
    out.mkdir(parents=True, exist_ok=False)
    info = dict(
        order=order,
        blocks=config.blocks,
        pause=config.pause,
        interval=config.interval,
        inputs=FILES,
        binaries=hashes,
        monitor=version,
        fresh_te=config.fresh_te,
        runs=[],
    )
    with Monitor(out, config.interval) as monitor:
        time.sleep(5)
        for i in range(config.blocks):
            if i:
                print(f"Waiting {config.pause} s between blocks", flush=True)
                time.sleep(config.pause)
            for j, tag in enumerate(order):
                monitor.check()
                name = f"{i+1:02d}-{j+1:02d}-{tag}"
                info["runs"].append(launch(out, config.bin_dir, hashes, name, tag, fixture, config.fresh_te))
                write(out / "runs.json", info)
        time.sleep(5)
        monitor.check()
    print(f"Complete: {len(info['runs'])} images", flush=True)


if __name__ == "__main__":
    main()
