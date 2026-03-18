"""
EviGuard — 工具函数: 日志、种子、配置、检查点、中间状态保存
"""
import os, sys, json, random, logging, hashlib, datetime, re
from pathlib import Path
from typing import Any, Dict, Optional
import yaml, numpy as np, torch

def load_config(path: str = "configs/default.yaml") -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)

def flatten_config(cfg, prefix=""):
    flat = {}
    for k, v in cfg.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict): flat.update(flatten_config(v, key))
        else: flat[key] = v
    return flat

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

def setup_logger(name="eviguard", log_dir="./logs", level=logging.INFO, console=True):
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"{name}_{ts}.log"
    logger = logging.getLogger(name)
    logger.setLevel(level); logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s][%(name)s][%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_file, encoding="utf-8"); fh.setLevel(level); fh.setFormatter(fmt); logger.addHandler(fh)
    if console:
        ch = logging.StreamHandler(sys.stdout); ch.setLevel(level); ch.setFormatter(fmt); logger.addHandler(ch)
    logger.info(f"日志文件: {log_file}")
    return logger


def save_checkpoint(model, optimizer, scheduler, step, metrics, path, extra=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state = {
        "step": step,
        "metrics": metrics,
        "timestamp": datetime.datetime.now().isoformat(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
    }
    if extra:
        state.update(extra)
    try:
        trainable_names = {n for n, p in model.named_parameters() if getattr(p, "requires_grad", False)}
        full_state = model.state_dict()
        state["trainable_state_dict"] = {
            k: v.detach().cpu() for k, v in full_state.items() if k in trainable_names
        }
    except Exception:
        state["trainable_state_dict"] = None
    if hasattr(model, "save_pretrained"):
        model_dir = Path(path).parent / f"model_step{step}"
        model.save_pretrained(str(model_dir))
        state["model_dir"] = str(model_dir)
    else:
        state["model_state_dict"] = model.state_dict()
    torch.save(state, path)
    (Path(path).parent / "latest_checkpoint.txt").write_text(Path(path).name, encoding="utf-8")
    return path


class MetricTracker:
    def __init__(self, log_dir="./logs"):
        self.log_dir = Path(log_dir); self.log_dir.mkdir(parents=True, exist_ok=True)
        self.history = []; self._current = {}
    def update(self, step, **kw):
        rec = {"step": step, **kw}; self.history.append(rec); self._current.update(kw)
    @property
    def current(self): return dict(self._current)
    def save(self, fn="metrics.json"):
        p = self.log_dir / fn
        with open(p, "w") as f: json.dump(self.history, f, indent=2, default=str)
        return str(p)
    def get_best(self, metric, mode="min"):
        valid = [r for r in self.history if metric in r]
        if not valid: return {}
        return (min if mode == "min" else max)(valid, key=lambda r: r[metric])

class StateSaver:
    def __init__(self, save_dir="./outputs/intermediates"):
        self.save_dir = Path(save_dir); self.save_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = []
    def save_tensor(self, name, tensor, step=0):
        p = self.save_dir / f"{name}_step{step}.pt"
        torch.save(tensor.detach().cpu(), p)
        self.manifest.append({"name": name, "step": step, "path": str(p), "shape": list(tensor.shape)})
        return str(p)
    def save_numpy(self, name, arr, step=0):
        p = self.save_dir / f"{name}_step{step}.npy"; np.save(p, arr)
        self.manifest.append({"name": name, "step": step, "path": str(p)}); return str(p)
    def save_json(self, name, data, step=0):
        p = self.save_dir / f"{name}_step{step}.json"
        with open(p, "w") as f: json.dump(data, f, indent=2, default=str)
        self.manifest.append({"name": name, "step": step, "path": str(p)}); return str(p)
    def save_manifest(self):
        p = self.save_dir / "manifest.json"
        with open(p, "w") as f: json.dump(self.manifest, f, indent=2); return str(p)

def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def print_gpu_info():
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {p.name} — {p.total_memory/1024**3:.1f} GB")
    else:
        print("  无GPU可用")


def _checkpoint_sort_key(name):
    nums = re.findall(r"(\d+)", name)
    return tuple(int(n) for n in nums) if nums else (-1,)


def find_latest_checkpoint(checkpoint_dir):
    ck = Path(checkpoint_dir)
    hint = ck / "latest_checkpoint.txt"
    if hint.exists():
        target = ck / hint.read_text(encoding="utf-8").strip()
        if target.exists():
            return str(target)
    cands = sorted(ck.glob("*.pt"), key=lambda p: _checkpoint_sort_key(p.name))
    if not cands:
        return None
    return str(cands[-1])
