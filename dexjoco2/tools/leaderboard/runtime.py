"""Resolve policy assets and host GPUs before starting any worker."""

from functools import lru_cache
from importlib.metadata import distributions
from pathlib import Path
import platform
import re
import subprocess
import sys
from xml.etree import ElementTree

from dexjoco2_common import leaderboard
from dexjoco2_common.leaderboard.bundle import digest
from dexjoco2_common.leaderboard.freeze import file_hash


def identity(script, checkpoint):
    if script and script.is_file():
        return "script-" + file_hash(script)
    root = checkpoint or script
    if not root:
        return "hold"
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError(f"Only regular files and directories are allowed in policy assets: {path}")
        if path.is_file():
            files[path.relative_to(root).as_posix()] = file_hash(path)
    entry = "config.json" if checkpoint else "policy.py"
    if entry not in files:
        raise ValueError(f"Missing {entry} in {root}")
    return ("lerobot-" if checkpoint else "project-") + digest(files)


def policy_devices(value, slots):
    devices = [item.strip() for item in value.split(",")]
    if len(devices) not in (1, slots) or any(not re.fullmatch(r"cpu|cuda:(0|[1-9][0-9]*)", d) for d in devices):
        raise ValueError("Use cpu or cuda:N, one policy device or one per simulator slot")
    return devices * slots if len(devices) == 1 else devices


@lru_cache(maxsize=1)
def inventory():
    try:
        data = subprocess.check_output(["nvidia-smi", "-q", "-x"], timeout=10)
        root = ElementTree.fromstring(data)
        devices = {}
        for i, node in enumerate(root.findall("gpu")):
            uuid = node.findtext("uuid", "")
            minor = node.findtext("minor_number", "")
            if not re.fullmatch("GPU-[0-9a-fA-F-]+", uuid) or not minor.isdigit():
                raise ValueError("Cannot identify GPU device")
            devices[f"cuda:{i}"] = dict(uuid=uuid, node="/dev/nvidia" + minor,
                                        name=node.findtext("product_name"), driver=root.findtext("driver_version"))
        return devices
    except (OSError, subprocess.SubprocessError, ElementTree.ParseError) as exc:
        raise ValueError("Cannot query NVIDIA devices with nvidia-smi") from exc


def gpu(device):
    if device not in inventory():
        raise ValueError(f"Unavailable NVIDIA device {device}")
    return inventory()[device]


def configure_device(device, memory_mib, env, cmd, trusted_local):
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["DEXJOCO_POLICY_DEVICE"] = "cpu"
    if device == "cpu":
        if memory_mib is not None:
            raise ValueError("A PyTorch memory limit requires a CUDA policy device")
        return
    info = gpu(device)
    env.update(CUDA_VISIBLE_DEVICES=info["uuid"], DEXJOCO_POLICY_DEVICE="cuda:0")
    if memory_mib is not None:
        if memory_mib <= 0:
            raise ValueError("Expected a positive PyTorch memory limit in MiB")
        env["DEXJOCO_TORCH_MEMORY_MIB"] = str(memory_mib)
    if not trusted_local:
        for path in ("/dev/nvidiactl", "/dev/nvidia-uvm", info["node"]):
            cmd.extend(["--dev-bind", path, path])


def environment(args, devices):
    """Pin a public description without exposing usernames, paths, device UUIDs or seed files."""
    code = {}
    for folder in (Path(leaderboard.__file__).parent, Path(__file__).parent):
        for file in sorted(folder.glob("*.py")):
            code[folder.parent.name + "/" + file.name] = file_hash(file)

    def python_version(executable):
        if Path(executable).absolute() == Path(sys.executable):
            return platform.python_version()
        return subprocess.check_output([str(executable), "-I", "-S", "-c",
                                        "import platform;print(platform.python_version())"],
                                       text=True, timeout=10).strip()

    def describe(device):
        return "cpu" if device == "cpu" else gpu(device)["name"]

    slots = [dict(sim=describe(sim), policy=describe(policy), shared=sim == policy)
             for sim, policy in zip(args.sim_devices, devices, strict=True)]
    prefix = args.policy_python.absolute().parent.parent
    sites = [str(p) for p in prefix.glob("lib/python*/site-packages")]
    packages = sorted((d.name, d.version) for d in distributions(path=sites) if d.name)
    cpu = platform.machine()
    with Path("/proc/cpuinfo").open() as stream:
        for line in stream:
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return dict(evaluator_sha256=digest(code), policy_packages_sha256=digest(packages),
                cpu=cpu, evaluator_python=platform.python_version(),
                policy_python=python_version(args.policy_python), sim_python=python_version(args.sim_python),
                architecture=platform.machine(), driver=gpu(args.sim_devices[0])["driver"], slots=slots,
                torch_memory_mib=args.policy_memory_mib)
