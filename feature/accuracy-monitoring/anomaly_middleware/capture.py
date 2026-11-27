"""Phase-1/2 数据下沉捕获（design_logprobs_perf.md §4 v2）。

零拷贝捕获 vLLM 内部 logprobs 数据，跳过 OpenAI 层 pydantic 组装与响应大 JSON：
- Phase-1：patch OpenAI 组装（命中请求 return None）+ LogprobsProcessor numpy 直通
  （逐步捕获 LogprobsLists 原始数组，跳过 dict/Logprob 物化）+ 检测输入 numpy 向量化组装；
- Phase-2：patch from_new_request 对命中请求传 tokenizer=None（跳过逐 token 反解码）。

防护（design §7.3 四层）：
- feature-detection + inspect.signature 校验（patch 点缺失/签名不匹配 → 降级）；
- 启动语义探针：合成 LogprobsLists 对拍 dict 路径与 numpy 直通路径的检测输入（逐位）；
- 运行时活性自检：注册请求响应无 logprobs 但 sink 无数据（调用链断裂）→ 自动降级；
- kill-switch + 版本允许清单：VLLM_ANOMALY_CAPTURE=auto/on/off；清单外版本 auto 下关闭。

模块导入零副作用：不 import vllm、模块级不 patch；patch 仅在 install() 显式执行。
"""
from __future__ import annotations

import inspect
import json
import os
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .logging import get_logger

logger = get_logger()

# --------------------------------------------------------------------------- #
# 常量与环境变量
# --------------------------------------------------------------------------- #
ENV_CAPTURE = "VLLM_ANOMALY_CAPTURE"
ENV_SKIP_DETOKENIZE = "VLLM_ANOMALY_CAPTURE_SKIP_DETOKENIZE"

# sink 条目过期时间（秒）：注册后未在 TTL 内消费（异常/断连）则惰性清理
SINK_TTL_SECONDS = 600.0
# 运行时活性自检：连续 miss 次数达到阈值 → 自动降级
ACTIVITY_MISS_LIMIT = 32

_CAPTURE_MODES = {"auto", "on", "off"}
_ON = {"1", "true", "yes", "on"}
_OFF = {"0", "false", "no", "off"}

# middleware 拦截请求时 set（engine request_id，如 "chatcmpl-<hex>"）；
# OpenAI 层 patch 在同一请求 task 内 get（同 task 传播，无跨 task 依赖）。
# 注意：跨进程的 LogprobsProcessor 关联不走 contextvar，走 X-Request-Id 请求头
# （engine request_id = f"chatcmpl-{header值}"），见 _match_request_key。
_capture_request_ctx: ContextVar[str] = ContextVar(
    "anomaly_capture_request_id", default=""
)

# --------------------------------------------------------------------------- #
# 状态
# --------------------------------------------------------------------------- #
DISABLED = "disabled"
ENABLED = "enabled"


@dataclass
class CaptureState:
    """capture 全局状态（单例，进程内）。"""

    status: str = DISABLED
    reason: str = "not installed"
    mode: str = "auto"
    skip_detokenize: bool = True
    degraded: bool = False


state = CaptureState()


class CapturedChoice:
    """per-choice 捕获结果（检测输入，语义与 _truncate_topk 路径逐位对齐）。"""

    __slots__ = ("logprobs", "token_ids", "sampled_ids")

    def __init__(
        self,
        logprobs: np.ndarray,
        token_ids: np.ndarray,
        sampled_ids: List[int],
    ) -> None:
        self.logprobs = logprobs          # (T, n_detect) float32，按值降序
        self.token_ids = token_ids        # (T, n_detect) int32
        self.sampled_ids = sampled_ids    # (T,) 实际采样 token_id 序列


@dataclass
class _RequestCapture:
    """单请求捕获条目。"""

    request_key: str                      # engine request_id（chatcmpl-/cmpl-<hex>）
    client_logprobs: bool                 # 客户端是否自带 logprobs（Class B 不捕获）
    n: int                                # 客户端候选数
    n_detect: int                         # 检测 top-k（注入值）
    skip_detokenize: bool
    created_ts: float = field(default_factory=time.time)
    # per child request（n>1 时 child_id = f"{index}_{parent}"；n=1 时 = parent key）
    steps: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = field(default_factory=dict)
    sampled: Dict[str, List[int]] = field(default_factory=dict)

    def empty(self) -> bool:
        return not self.steps


class _Sink:
    """进程内捕获 sink。单线程 asyncio 访问（P0 事件循环），无需加锁。"""

    def __init__(self) -> None:
        self._entries: Dict[str, _RequestCapture] = {}
        self.miss_total: int = 0
        self.miss_streak: int = 0
        self.registered_total: int = 0
        self.delivered_total: int = 0

    # ---- 注册 / 查询 ---- #
    def register(
        self,
        request_key: str,
        *,
        client_logprobs: bool,
        n: int,
        n_detect: int,
        skip_detokenize: bool,
    ) -> None:
        self._gc()
        self._entries[request_key] = _RequestCapture(
            request_key=request_key,
            client_logprobs=client_logprobs,
            n=max(1, n),
            n_detect=n_detect,
            skip_detokenize=skip_detokenize,
        )
        self.registered_total += 1

    def get(self, request_key: Optional[str]) -> Optional[_RequestCapture]:
        if not request_key:
            return None
        return self._entries.get(request_key)

    def mark_processor(self, processor: Any, request_key: str, child_id: str) -> None:
        # dataclass 实例可挂属性；processor 与请求同生命周期，随请求回收
        processor._anomaly_capture_key = request_key
        processor._anomaly_capture_child = child_id

    def unmark_processor(self, processor: Any) -> None:
        for attr in ("_anomaly_capture_key", "_anomaly_capture_child"):
            if hasattr(processor, attr):
                try:
                    delattr(processor, attr)
                except AttributeError:
                    pass

    def add_step(
        self,
        request_key: str,
        child_id: str,
        token_ids_np: np.ndarray,
        logprobs_np: np.ndarray,
        sampled_id: int,
    ) -> None:
        info = self._entries.get(request_key)
        if info is None:
            return
        # 小拷贝（每步 K 个元素，C 级），防上游数组复用/突变
        tid = np.array(token_ids_np, dtype=np.int64, copy=True)
        lp = np.array(logprobs_np, dtype=np.float32, copy=True)
        info.steps.setdefault(child_id, []).append((tid, lp))
        info.sampled.setdefault(child_id, []).append(int(sampled_id))

    def _match_child(self, request_id: str) -> Optional[Tuple[str, str]]:
        """engine request_id → (parent_key, child_id)。

        vLLM 0.18+ `assign_request_id`（input_processor.py:168）会把外部 id 移入
        `external_req_id`，并将内部 request_id 改写为 `f"{外部id}-{8位随机串}"`；
        n>1 时 child 的外部 id = f"{index}_{parent 外部id}"（parallel_sampling.py:92），
        内部 id = f"{index}_{parent 内部id}"。匹配顺序：
        1. 外部 id 精确命中（n=1 主通道：external_req_id == 注册键）；
        2. 剥 child index 前缀后（外部/内部 id）精确或前缀命中（n>1）；
        3. 内部 request_id 前缀匹配兜底（external_req_id 缺失时；uuid hex 定长
           无前缀碰撞）。
        """
        candidates = [request_id]
        if "_" in request_id:
            idx, _, rest = request_id.partition("_")
            if idx.isdigit():
                candidates.append(rest)
        for rid in candidates:
            if rid in self._entries:
                return rid, request_id
        for rid in candidates:
            for key in self._entries:
                if rid.startswith(key + "-"):
                    return key, request_id
        return None

    # ---- 消费 ---- #
    def pop(self, request_key: str, *, count_delivery: bool = True) -> Optional[List[CapturedChoice]]:
        info = self._entries.pop(request_key, None)
        if info is None or info.empty():
            return None
        choices: List[CapturedChoice] = []
        for child_id in sorted(info.steps.keys(), key=_child_index):
            steps = info.steps[child_id]
            sampled_ids = info.sampled.get(child_id, [])
            lp, tid = assemble_detection_inputs(steps, info.n_detect)
            choices.append(CapturedChoice(lp, tid, sampled_ids))
        if count_delivery:
            # 仅真实请求交付计数（启动探针的 pop 不计入，避免污染观测指标）
            self.delivered_total += 1
            self.miss_streak = 0
        return choices

    # ---- 观测 / 清理 ---- #
    def record_miss(self) -> None:
        self.miss_total += 1
        self.miss_streak += 1

    def _gc(self) -> None:
        now = time.time()
        expired = [
            k for k, v in self._entries.items() if now - v.created_ts > SINK_TTL_SECONDS
        ]
        for k in expired:
            del self._entries[k]

    def clear(self) -> None:
        self._entries.clear()


def _child_index(child_id: str) -> int:
    try:
        return int(child_id.rsplit("_", 1)[0])
    except (ValueError, AttributeError):
        return 0


_SINK = _Sink()


def get_sink() -> _Sink:
    return _SINK


# --------------------------------------------------------------------------- #
# 检测输入向量化组装（design Phase-1 第 4 条：与 _truncate_topk 语义逐位对齐）
# --------------------------------------------------------------------------- #
def assemble_detection_inputs(
    steps: List[Tuple[np.ndarray, np.ndarray]],
    n_detect: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """逐步捕获数组 → (logprobs (T, n_detect) fp32, token_ids (T, n_detect) int32)。

    每步行内容为 [rank1..N]（sampled∈top-k 已在捕获侧去重）或 [sampled, rank1..N]
    （sampled∉top-k）。语义论证（design Phase-1 §4）：检测输入按值降序截 n_detect，
    dict 路径（[sampled, rank1..N] 建字典后按值排序）与 raw 路径数学等价——
    sampled∈top-k 时两路径同为 rank1..N 集合；∉top-k 时 sampled 值必低于 rank-N
    被截除。平值（float32 相等）时 stable 排序按原索引序，与 Python sorted
    (reverse=True) 稳定性一致。行宽可能混合 K∈{N, N+1}，以 -inf 补齐参与排序但
    永不进入前 n_detect（每行有效条目数 ≥ n_detect）。
    """
    if not steps:
        return (
            np.empty((0, 0), dtype=np.float32),
            np.empty((0, 0), dtype=np.int32),
        )
    widths = [len(s[0]) for s in steps]
    width = max(widths)
    t = len(steps)
    tid = np.full((t, width), 0, dtype=np.int64)
    lp = np.full((t, width), -np.inf, dtype=np.float32)
    for i, ((s_tid, s_lp), w) in enumerate(zip(steps, widths)):
        tid[i, :w] = s_tid
        lp[i, :w] = s_lp
    # 按值降序稳定排序；-inf 行内垫底，截 n_detect 不受影响
    order = np.argsort(-lp, axis=1, kind="stable")
    lp_sorted = np.take_along_axis(lp, order, axis=1)
    tid_sorted = np.take_along_axis(tid, order, axis=1)
    k = min(n_detect, width)
    out_lp = lp_sorted[:, :k].astype(np.float32, copy=True)
    out_tid = tid_sorted[:, :k].astype(np.int32, copy=True)
    # 不足 n_detect 的位置与 _truncate_topk 的 pad 语义对齐：(-100.0, 0)
    inf_mask = out_lp == -np.inf
    if inf_mask.any():
        out_lp[inf_mask] = -100.0
        out_tid[inf_mask] = 0
    if k < n_detect:
        # n_detect > 行宽（不发生：n_detect ≤ 注入 M ≤ 行宽），防御性 pad
        pad_lp = np.full((t, n_detect - k), -100.0, dtype=np.float32)
        pad_tid = np.zeros((t, n_detect - k), dtype=np.int32)
        out_lp = np.concatenate([out_lp, pad_lp], axis=1)
        out_tid = np.concatenate([out_tid, pad_tid], axis=1)
    return out_lp, out_tid


def dict_path_topk(
    container: List[Dict[int, Any]],
    n_detect: int,
) -> Tuple[List[List[float]], List[List[int]]]:
    """旧 dict 路径的 top-k 抽取（探针对拍基准，与 extractor._truncate_topk 同语义）。"""
    lp_rows: List[List[float]] = []
    tid_rows: List[List[int]] = []
    for d in container:
        items = sorted(d.items(), key=lambda kv: kv[1].logprob, reverse=True)[:n_detect]
        lps = [float(v.logprob) for _, v in items]
        tids = [int(k) for k, _ in items]
        while len(lps) < n_detect:
            lps.append(-100.0)
            tids.append(0)
        lp_rows.append(lps)
        tid_rows.append(tids)
    return lp_rows, tid_rows


# --------------------------------------------------------------------------- #
# 版本清单与模式解析
# --------------------------------------------------------------------------- #
def normalize_version(version: str) -> str:
    """'0.18.0+empty' / '0.18.0rc1' → '0.18.0'（取首个数字段）。"""
    v = str(version).strip()
    for sep in ("+", "-", " ", "rc", "a", "b", ".dev"):
        idx = v.find(sep)
        if idx > 0:
            v = v[:idx]
    return v


def load_verified_versions() -> List[str]:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "capture_versions.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        versions = data.get("verified_versions", []) if isinstance(data, dict) else data
        return [str(v) for v in versions]
    except Exception as exc:
        logger.warning("capture 版本清单读取失败 (%s): %s", path, exc)
        return []


def _resolve_mode() -> Tuple[str, bool]:
    """(mode, skip_detokenize)。mode ∈ auto/on/off；非法值回退 auto。"""
    raw = (os.environ.get(ENV_CAPTURE) or "auto").strip().lower()
    mode = raw if raw in _CAPTURE_MODES else "auto"
    skip_raw = (os.environ.get(ENV_SKIP_DETOKENIZE) or "on").strip().lower()
    skip = False if skip_raw in _OFF else True
    return mode, skip


def _version_enabled(version: str, mode: str) -> Tuple[bool, str]:
    if mode == "on":
        return True, "mode=on（强制开启，未验证版本）"
    if mode == "off":
        return False, "mode=off（kill-switch）"
    verified = load_verified_versions()
    if version in verified:
        return True, f"mode=auto, vllm {version} ∈ 已验证清单"
    return False, f"mode=auto, vllm {version} ∉ 已验证清单 {verified}"


# --------------------------------------------------------------------------- #
# patch 实现
# --------------------------------------------------------------------------- #
# install() 时保存的原函数引用（degrade 时还原）
_ORIG: Dict[str, Any] = {}
_PATCHED: List[Tuple[type, str]] = []


def _patched_create_chat_logprobs(self, *args, **kwargs):
    """命中注册表且客户端未请求 logprobs → return None（响应不含 logprobs）。

    该函数仅在 request.logprobs 为真时被 vLLM 调用（调用点有条件判断）：
    - 中间件注入请求：注册表命中（Class A）→ return None；
    - 客户端自带 logprobs（Class B）→ 调原函数（行为与今天完全一致）；
    - 非中间件请求：contextvar 为空或注册表未命中 → 调原函数。
    参数原样透传（chat/completion 两函数签名不同，不在此解构）。
    """
    info = _SINK.get(_capture_request_ctx.get())
    if info is not None and not info.client_logprobs:
        return None
    return _ORIG["chat"](self, *args, **kwargs)


def _patched_create_completion_logprobs(self, *args, **kwargs):
    info = _SINK.get(_capture_request_ctx.get())
    if info is not None and not info.client_logprobs:
        return None
    return _ORIG["completion"](self, *args, **kwargs)


def _patched_from_new_request(cls, tokenizer, request):
    """Phase-1 捕获标记 + Phase-2 tokenizer=None（同一 patch 点，双开关）。

    仅"中间件自有请求"（客户端未自带 logprobs）标记；Class B 行为分毫不变。
    """
    try:
        # external_req_id = assign_request_id 保存的外部原值（"chatcmpl-<hex>" /
        # "0_chatcmpl-<hex>"），与 sink 注册键精确对应；request_id 已被改写为
        # 带随机后缀的内部 id，不可直接匹配。
        rid = getattr(request, "external_req_id", None) or getattr(
            request, "request_id", ""
        )
        matched = _SINK._match_child(rid)
    except Exception:
        matched = None
    if matched is None:
        return _ORIG["from_new_request"](cls, tokenizer, request)
    request_key, child_id = matched
    info = _SINK.get(request_key)
    if info is None or info.client_logprobs:
        return _ORIG["from_new_request"](cls, tokenizer, request)
    try:
        # Phase-2：跳过逐 token 反解码（convert_ids_list_to_tokens + _verify_tokens）。
        # 中间件路径的文本恢复走 TokenTextResolver.decode([tid])，不依赖 decoded_token。
        proc = _ORIG["from_new_request"](
            cls, None if info.skip_detokenize else tokenizer, request
        )
        _SINK.mark_processor(proc, request_key, child_id)
        return proc
    except Exception:
        # 构造失败时未 mark（或已 mark 但请求随后终止，TTL 兜底清理）
        raise


def _patched_update_sample_logprobs(self, logprobs_lists):
    """Phase-1 numpy 直通：逐步捕获原始数组，跳过 tolist/dict/Logprob 物化。

    保留 cumulative_logprob 累加（output_processor 有消费方）。
    捕获侧去重：sampled ∈ top-k 时仅存 rank1..N（dict 路径同 key 覆盖、值相同），
    sampled token id 单独记录（供生成 token_ids 序列）。
    """
    key = getattr(self, "_anomaly_capture_key", None)
    info = _SINK.get(key)
    if info is None or not info.skip_detokenize:
        return _ORIG["update_sample"](self, logprobs_lists)
    child = getattr(self, "_anomaly_capture_child", key)
    token_ids_lst, logprobs_lst = logprobs_lists[0], logprobs_lists[1]
    for logprobs_np, token_ids_np in zip(logprobs_lst, token_ids_lst):
        # 与原函数一致：逐步累加 sampled（首元素）logprob
        self.cumulative_logprob += float(logprobs_np[0])
        tid = np.asarray(token_ids_np).ravel()
        lp = np.asarray(logprobs_np).ravel()
        sampled_id = int(tid[0])
        if tid.shape[0] > 1:
            dup = tid[1:] == tid[0]
            if dup.any():
                # sampled ∈ top-k（可能多处重复）：精确复刻 dict 同键语义——
                # 键位置 = 首次插入（sampled 索引 0），值 = 最后一次赋值
                # （rank 条目覆盖）。真实 sampler 中重复 id 必同值（同一
                # log_softmax gather），此处理使任何输入下两路径逐位一致。
                keep = np.ones(tid.shape[0], dtype=bool)
                keep[1:][dup] = False
                lp = lp.copy()
                lp[0] = lp[1:][dup][-1]
                _SINK.add_step(key, child, tid[keep], lp[keep], sampled_id)
                continue
        # sampled ∉ top-k：dict 语义 N+1 键，按值排序截 N 后 sampled 被截除
        _SINK.add_step(key, child, tid, lp, sampled_id)
    return None


# --------------------------------------------------------------------------- #
# 安装 / 校验 / 探针 / 降级
# --------------------------------------------------------------------------- #
def _load_target_modules():
    """返回 (chat_mod, completion_mod, logprobs_mod)；任一不可用返回 None。

    middleware 在 vLLM api-server app 构建后初始化，目标模块必然已加载；
    以 sys.modules 为主，import 兜底（PD/proxy 进程无这些模块 → 返回 None）。
    """
    import sys

    names = (
        "vllm.entrypoints.openai.chat_completion.serving",
        "vllm.entrypoints.openai.completion.serving",
        "vllm.v1.engine.logprobs",
    )
    mods = []
    for name in names:
        mod = sys.modules.get(name)
        if mod is None:
            try:
                import importlib

                mod = importlib.import_module(name)
            except Exception:
                return None
        mods.append(mod)
    return tuple(mods)


def _check_signature(fn, required: Tuple[str, ...]) -> bool:
    try:
        params = set(inspect.signature(fn).parameters.keys())
    except (TypeError, ValueError):
        return False
    return all(p in params for p in required)


def _install_patches() -> List[str]:
    """打 patch，返回已安装组件名列表。失败抛异常（install 统一降级）。"""
    chat_mod, completion_mod, logprobs_mod = _load_target_modules()

    chat_cls = getattr(chat_mod, "OpenAIServingChat")
    completion_cls = getattr(completion_mod, "OpenAIServingCompletion")
    processor_cls = getattr(logprobs_mod, "LogprobsProcessor")
    lists_cls = getattr(logprobs_mod, "LogprobsLists", None)
    if lists_cls is None:
        from vllm.v1.outputs import LogprobsLists as lists_cls  # noqa: F401

    # ---- 签名校验（feature-detection 第 1 层）---- #
    chat_fn = chat_cls.__dict__.get("_create_chat_logprobs")
    completion_fn = completion_cls.__dict__.get("_create_completion_logprobs")
    if chat_fn is None or completion_fn is None:
        raise RuntimeError("patch 目标缺失: _create_chat_logprobs/_create_completion_logprobs")
    if not _check_signature(chat_fn, ("token_ids", "top_logprobs", "tokenizer")):
        raise RuntimeError("_create_chat_logprobs 签名不匹配")
    if not _check_signature(completion_fn, ("token_ids", "top_logprobs", "tokenizer")):
        raise RuntimeError("_create_completion_logprobs 签名不匹配")
    fnr = processor_cls.__dict__.get("from_new_request")
    if fnr is None:
        raise RuntimeError("patch 目标缺失: LogprobsProcessor.from_new_request")
    if not _check_signature(fnr.__func__, ("tokenizer", "request")):
        raise RuntimeError("from_new_request 签名不匹配")
    fnu = processor_cls.__dict__.get("_update_sample_logprobs")
    if fnu is None:
        raise RuntimeError("patch 目标缺失: _update_sample_logprobs")
    if not _check_signature(fnu, ("logprobs_lists",)):
        raise RuntimeError("_update_sample_logprobs 签名不匹配")

    # ---- LogprobsLists 数据约定校验（NamedTuple 字段序）---- #
    expected_fields = ("logprob_token_ids", "logprobs", "sampled_token_ranks",
                       "cu_num_generated_tokens")
    if list(getattr(lists_cls, "_fields", ())) != list(expected_fields):
        raise RuntimeError(f"LogprobsLists 字段序变化: {getattr(lists_cls, '_fields', None)}")

    # ---- 保存原函数 ---- #
    _ORIG["chat"] = chat_fn
    _ORIG["completion"] = completion_fn
    _ORIG["from_new_request"] = fnr.__func__
    _ORIG["update_sample"] = fnu

    # ---- 打 patch ---- #
    chat_cls._create_chat_logprobs = _patched_create_chat_logprobs
    completion_cls._create_completion_logprobs = _patched_create_completion_logprobs
    processor_cls.from_new_request = classmethod(_patched_from_new_request)
    processor_cls._update_sample_logprobs = _patched_update_sample_logprobs
    _PATCHED.extend([
        (chat_cls, "_create_chat_logprobs"),
        (completion_cls, "_create_completion_logprobs"),
        (processor_cls, "from_new_request"),
        (processor_cls, "_update_sample_logprobs"),
    ])
    return ["openai.chat", "openai.completion", "logprobs.from_new_request",
            "logprobs.update_sample"]


def _restore_patches() -> None:
    """还原全部 patch（degrade / shutdown）。"""
    for cls, attr in _PATCHED:
        orig_name = {
            "_create_chat_logprobs": "chat",
            "_create_completion_logprobs": "completion",
            "from_new_request": "from_new_request",
            "_update_sample_logprobs": "update_sample",
        }[attr]
        orig = _ORIG.get(orig_name)
        if orig is None:
            continue
        if attr == "from_new_request":
            setattr(cls, attr, classmethod(orig))
        else:
            setattr(cls, attr, orig)
    _PATCHED.clear()


def _run_probe() -> None:
    """启动语义探针（第 2 层防护）：dict 路径 vs numpy 直通路径逐位对拍。

    合成 LogprobsLists 覆盖三类截断边界：sampled∈top-k、sampled∉top-k、
    浮点平值（含 sampled 与 rank 条目重复 id）；另含多步（模拟 spec decoding）。
    任一不一致 → RuntimeError（install 统一降级）。
    """
    from vllm.v1.engine.logprobs import LogprobsProcessor
    from vllm.v1.outputs import LogprobsLists

    n = 5  # top-k 大小（小规模）
    n_detect = 5

    def make_lists(tid: List[List[int]], lp: List[List[float]]) -> LogprobsLists:
        return LogprobsLists(
            logprob_token_ids=[np.array(r, dtype=np.int64) for r in tid],
            logprobs=[np.array(r, dtype=np.float32) for r in lp],
            sampled_token_ranks=[np.array(1, dtype=np.int64) for _ in tid],
            cu_num_generated_tokens=np.array([len(tid)], dtype=np.int64),
        )

    # 步 1：sampled∈top-k（id 100 重复）；步 2：sampled∉top-k；步 3：平值（-0.3）
    tid_steps = [
        [100, 10, 100, 30, 40, 50],
        [99, 11, 21, 31, 41, 51],
        [98, 12, 22, 32, 42, 52],
    ]
    lp_steps = [
        [-0.1, -0.01, -0.1, -0.3, -0.4, -0.5],
        [-0.9, -0.02, -0.2, -0.3, -0.4, -0.6],
        [-0.3, -0.03, -0.2, -0.3, -0.5, -0.7],
    ]
    lists = make_lists(tid_steps, lp_steps)

    # dict 路径基准（原 _update_sample_logprobs，tokenizer=None → NONES）
    base = LogprobsProcessor(
        tokenizer=None, logprobs=[], prompt_logprobs=None,
        cumulative_logprob=0.0, num_logprobs=n, num_prompt_logprobs=None,
    )
    _ORIG["update_sample"](base, lists)
    expect_lp, expect_tid = dict_path_topk(base.logprobs, n_detect)

    # numpy 直通路径（临时注册条目 + 标记 processor）
    probe_key = f"probe-{uuid.uuid4().hex}"
    _SINK.register(
        probe_key, client_logprobs=False, n=1, n_detect=n_detect,
        skip_detokenize=True,
    )
    try:
        proc = LogprobsProcessor(
            tokenizer=None, logprobs=[], prompt_logprobs=None,
            cumulative_logprob=0.0, num_logprobs=n, num_prompt_logprobs=None,
        )
        _SINK.mark_processor(proc, probe_key, probe_key)
        _patched_update_sample_logprobs(proc, lists)
        choices = _SINK.pop(probe_key, count_delivery=False)
        if choices is None or len(choices) != 1:
            raise RuntimeError("探针: sink 未产出捕获数据")
        got_lp, got_tid = choices[0].logprobs, choices[0].token_ids
        if list(choices[0].sampled_ids) != [100, 99, 98]:
            raise RuntimeError(
                f"探针: sampled 序列不符: {choices[0].sampled_ids}"
            )
        exp_lp = np.array(expect_lp, dtype=np.float32)
        exp_tid = np.array(expect_tid, dtype=np.int32)
        if got_lp.shape != exp_lp.shape or not np.array_equal(got_lp, exp_lp):
            raise RuntimeError(f"探针: logprobs 不一致\nexpect={exp_lp}\ngot={got_lp}")
        if not np.array_equal(got_tid, exp_tid):
            raise RuntimeError(f"探针: token_ids 不一致\nexpect={exp_tid}\ngot={got_tid}")
        # cumulative_logprob 逐步累加语义：sum(每步首元素)
        expect_cum = sum(l[0] for l in lp_steps)
        if abs(proc.cumulative_logprob - expect_cum) > 1e-6:
            raise RuntimeError(
                f"探针: cumulative_logprob 不一致: {proc.cumulative_logprob} != {expect_cum}"
            )
    finally:
        _SINK._entries.pop(probe_key, None)


def install(metrics: Any = None) -> bool:
    """安装 capture（middleware 启动期调用，幂等保护）。

    返回 True=已启用。任何一步失败 → 自动还原 patch 并保持关闭（fail-safe）。
    """
    if state.status == ENABLED:
        return True
    mode, skip_detok = _resolve_mode()
    state.mode = mode
    state.skip_detokenize = skip_detok
    try:
        import vllm

        version = normalize_version(vllm.__version__)
    except Exception as exc:  # pragma: no cover - vllm 必在（单机形态）
        state.status = DISABLED
        state.reason = f"vllm 不可导入: {exc}"
        logger.info("capture disabled: %s", state.reason)
        return False

    enabled, why = _version_enabled(version, mode)
    if not enabled:
        state.status = DISABLED
        state.reason = why
        logger.info("capture disabled: %s", why)
        return False

    try:
        installed = _install_patches()
        _run_probe()
    except Exception as exc:
        _restore_patches()
        _ORIG.clear()
        state.status = DISABLED
        state.reason = f"install 失败: {exc}"
        logger.warning("capture disabled（自动降级旧 JSON 路径）: %s", exc)
        if metrics is not None:
            metrics.record_capture_degraded()
        return False

    state.status = ENABLED
    state.reason = why
    state.degraded = False
    logger.info("capture enabled: %s; components=%s; skip_detokenize=%s",
                why, installed, skip_detok)
    if metrics is not None:
        metrics.set_capture_active(True)
    return True


def degrade(reason: str, metrics: Any = None) -> None:
    """运行期降级（第 3 层防护）：还原 patch，全部请求回旧 JSON 路径。"""
    if state.status != ENABLED:
        return
    _restore_patches()
    _ORIG.clear()
    _SINK.clear()
    state.status = DISABLED
    state.reason = reason
    state.degraded = True
    logger.warning("capture 运行期降级（自动回退旧 JSON 路径）: %s", reason)
    if metrics is not None:
        metrics.record_capture_degraded()
        metrics.set_capture_active(False)


def check_activity(metrics: Any = None) -> None:
    """活性自检：连续 miss 达阈值 → degrade（调用链断裂/return None 失效）。"""
    if state.status == ENABLED and _SINK.miss_streak >= ACTIVITY_MISS_LIMIT:
        degrade(
            f"连续 {_SINK.miss_streak} 次注册请求未捕获到数据（调用链断裂）",
            metrics=metrics,
        )


def shutdown() -> None:
    if state.status == ENABLED:
        _restore_patches()
        _ORIG.clear()
    _SINK.clear()
    state.status = DISABLED
    state.reason = "shutdown"


def on_request_intercepted(
    request_key: str,
    *,
    client_logprobs: bool,
    n: int,
    n_detect: int,
) -> None:
    """middleware 拦截请求后注册 + 设置 task 上下文（OpenAI patch 关联通道）。"""
    if state.status != ENABLED:
        return
    _SINK.register(
        request_key,
        client_logprobs=client_logprobs,
        n=n,
        n_detect=n_detect,
        skip_detokenize=state.skip_detokenize,
    )
    _capture_request_ctx.set(request_key)


def pop_detection_inputs(
    request_key: str,
    metrics: Any = None,
) -> Optional[List[CapturedChoice]]:
    """终态取数：成功 → 检测输入；失败（无数据）→ miss 计数 + 活性自检。"""
    if state.status != ENABLED:
        return None
    choices = _SINK.pop(request_key)
    if choices is None:
        _SINK.record_miss()
        if metrics is not None:
            metrics.record_capture_miss()
        check_activity(metrics)
        return None
    return choices
