"""capture × middleware 集成测试（Phase-1/2 与 ResponseInterceptor/AnomalyMiddleware）。

覆盖：
- 非流式 Class A：capture 态响应（logprobs=null）→ 检测输入取自 sink、
  text_tokenids 取自 sampled_ids、strip 后响应字节与旧 JSON 路径逐位一致（golden）；
- 非流式 Class B（客户端自带 logprobs）：响应携带 logprobs → 走现有 extract/strip；
- 流式 Class A：SSE 无 logprobs → 检测输入取自 sink；
- 流式 Class B：SSE 携带 logprobs → 现有累积路径（轻量标量累积对拍 deepcopy 语义）；
- 运行期降级竞态：注册后 capture degrade → 响应携带 logprobs → 自动回退现有路径；
- AnomalyMiddleware.__call__：X-Request-Id 注入 + sink 注册键与 engine 一致。
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from anomaly_middleware import capture as cap
from anomaly_middleware.extractor import (
    OriginalParams,
    _truncate_topk,
    extract_chat_response,
    extract_chat_text_tokenids,
    strip_chat_response,
)
from anomaly_middleware.middleware import (
    AnomalyMiddleware,
    RequestContext,
    ResponseInterceptor,
    _patch_scope,
)
from anomaly_middleware.metrics import Metrics
from _helpers import chat_top_entry, build_chat_response


N_DETECT = 5


@pytest.fixture
def capture_installed(monkeypatch):
    monkeypatch.setenv(cap.ENV_CAPTURE, "on")
    monkeypatch.setenv("VLLM_ANOMALY_CAPTURE_SKIP_DETOKENIZE", "on")
    ok = cap.install()
    if not ok:
        pytest.fail(f"install 失败: {cap.state.reason}")
    yield cap
    cap.shutdown()
    cap._SINK.clear()
    cap._SINK.miss_total = 0
    cap._SINK.miss_streak = 0
    cap._SINK.delivered_total = 0
    cap._SINK.registered_total = 0
    assert cap.state.status == cap.DISABLED


class _RecorderRunner:
    """捕获 schedule_detection 入参的假 runner。"""

    def __init__(self):
        self.calls = []

    async def run_async(self, logprobs_list, token_ids_list):
        self.calls.append((logprobs_list, token_ids_list))
        return [[False, 0] for _ in logprobs_list]


def _make_ctx(orig: OriginalParams, capture_key=None):
    return RequestContext(
        orig=orig,
        is_chat=True,
        model="m",
        request_id="testhex",
        will_detect=True,
        top_logprobs=N_DETECT,
        prompt=[{"role": "user", "content": "hi"}],
        capture_key=capture_key,
    )


async def _run_interceptor(ctx, body: bytes):
    """构造 interceptor（带 dummy runner，走完整检测调度链），喂非流式响应。"""
    sent = []

    async def send(msg):
        sent.append(msg)

    interceptor = ResponseInterceptor(
        send, ctx=ctx, runner=_RecorderRunner(), metrics=Metrics(),
        pending_tasks=set(), resolver=None, anomaly_store=None,
    )
    await interceptor({"type": "http.response.start", "status": 200, "headers": []})
    await interceptor({"type": "http.response.body", "body": body, "more_body": False})
    return sent, interceptor


def _register_capture(key="chatcmpl-testhex", client_logprobs=False, steps=None):
    cap._SINK.register(key, client_logprobs=client_logprobs, n=1, n_detect=N_DETECT,
                       skip_detokenize=True)
    if steps is not None:
        info = cap._SINK.get(key)
        info.steps[key] = list(steps)
        info.sampled[key] = [int(s[0][0]) for s in steps]


# --------------------------- 非流式 Class A（capture 生效） --------------------------- #
async def test_nonstream_class_a_detection_from_sink(capture_installed):
    key = "chatcmpl-testhex"
    steps = [
        (np.array([101, 11, 12, 13, 14, 15], dtype=np.int64),
         np.array([-0.1, -0.01, -0.02, -0.03, -0.04, -0.05], dtype=np.float32)),
        (np.array([102, 21, 22, 23, 24, 25], dtype=np.int64),
         np.array([-0.2, -0.11, -0.12, -0.13, -0.14, -0.15], dtype=np.float32)),
    ]
    _register_capture(key, steps=steps)

    orig = OriginalParams(is_chat=True, logprobs=None, top_logprobs=None,
                          return_tokens_as_token_ids=False, n=1, stream=False)
    # capture 态响应：vLLM _create_chat_logprobs patch return None → logprobs=null
    data = build_chat_response("m", [])
    data["choices"][0].pop("logprobs", None)
    data["choices"][0]["logprobs"] = None
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    sent, interceptor = await _run_interceptor(_make_ctx(orig, capture_key=key), body)

    lp_list, tid_list = interceptor._get_detection_inputs()
    assert len(lp_list) == 1
    np.testing.assert_allclose(lp_list[0][0], [-0.01, -0.02, -0.03, -0.04, -0.05], rtol=1e-6)
    assert list(tid_list[0][0]) == [11, 12, 13, 14, 15]  # sampled=101 值低被截除
    assert interceptor.get_choice_text_tokenids() == [[101, 102]]
    assert sink_delivered(capture_installed)


def sink_delivered(cap_module) -> bool:
    return cap_module.get_sink().delivered_total >= 1


async def test_nonstream_class_a_golden_bytes(capture_installed):
    """golden 字节对拍：capture 态 strip 后响应 == 旧 JSON 路径 strip 后响应。

    旧路径：vLLM 组装的完整 logprobs（rtati 形态）→ strip（客户端未请求 → null）
    capture 态：vLLM patch return None → logprobs=null → strip（无操作）
    两者最终字节必须逐位一致。
    """
    key = "chatcmpl-testhex"
    _register_capture(key, steps=[
        (np.array([101, 11, 12, 13, 14, 15], dtype=np.int64),
         np.array([-0.1, -0.01, -0.02, -0.03, -0.04, -0.05], dtype=np.float32)),
    ])

    # capture 态响应（logprobs=null）
    cap_data = build_chat_response("m", [])
    cap_data["choices"][0]["logprobs"] = None
    cap_body = json.dumps(cap_data, ensure_ascii=False).encode("utf-8")

    # 旧路径响应（注入态，带 rtati 形态 logprobs 内容）
    e = chat_top_entry(101, "你", -0.1, n_top=N_DETECT)
    old_data = build_chat_response("m", [e])
    old_body = json.dumps(old_data, ensure_ascii=False).encode("utf-8")

    orig_none = OriginalParams(is_chat=True, logprobs=None, top_logprobs=None,
                               return_tokens_as_token_ids=False, n=1, stream=False)

    sent_cap, _ = await _run_interceptor(_make_ctx(orig_none, capture_key=key), cap_body)
    sent_old, _ = await _run_interceptor(_make_ctx(orig_none), old_body)

    final_cap = sent_cap[-1]["body"]
    final_old = sent_old[-1]["body"]
    assert final_cap == final_old, (
        f"capture 态与旧路径 strip 后字节不一致:\n{final_cap.decode()}\n{final_old.decode()}"
    )


async def test_nonstream_class_b_uses_existing_path(capture_installed):
    """Class B（客户端自带 logprobs）：响应携带 logprobs → 现有 extract/strip 路径。"""
    key = "chatcmpl-testhex"
    _register_capture(key, client_logprobs=True, steps=[
        (np.array([1, 2, 3], dtype=np.int64), np.array([-0.1, -0.2, -0.3], dtype=np.float32)),
    ])
    orig = OriginalParams(is_chat=True, logprobs=True, top_logprobs=2,
                          return_tokens_as_token_ids=False, n=1, stream=False)
    e = chat_top_entry(101, "你", -0.1, n_top=N_DETECT)
    data = build_chat_response("m", [e])
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    sent, interceptor = await _run_interceptor(_make_ctx(orig, capture_key=key), body)

    # 检测数据来自响应 JSON 抽取（非 sink）
    lp_list, tid_list = interceptor._get_detection_inputs()
    assert len(lp_list) == 1
    assert lp_list[0].shape[0] >= 1
    assert cap.get_sink().delivered_total == 0  # 未消费 sink
    assert cap.get_sink().miss_total == 0       # 未误计 miss
    # strip 按客户端参数截断（top_logprobs=2）
    out = json.loads(sent[-1]["body"])
    tps = out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    assert len(tps) == 2


# --------------------------- 运行期降级竞态 --------------------------- #
async def test_degraded_midflight_falls_back(capture_installed):
    """注册后 capture degrade（patch 还原，响应重新携带 logprobs）→ 回退现有路径。"""
    key = "chatcmpl-testhex"
    _register_capture(key, steps=[
        (np.array([101, 11], dtype=np.int64), np.array([-0.1, -0.01], dtype=np.float32)),
    ])
    orig = OriginalParams(is_chat=True, logprobs=None, top_logprobs=None,
                          return_tokens_as_token_ids=False, n=1, stream=False)
    # degrade 后响应：vLLM patch 已还原 → 组装回完整 logprobs
    e = chat_top_entry(101, "你", -0.1, n_top=N_DETECT)
    data = build_chat_response("m", [e])
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    cap.degrade("test degrade")
    assert cap.state.status == cap.DISABLED

    _, interceptor = await _run_interceptor(_make_ctx(orig, capture_key=key), body)
    # pop 不执行（state!=ENABLED）→ 检测数据走现有路径
    assert cap.get_sink().delivered_total == 0
    assert cap.get_sink().miss_total == 0
    lp_list, _ = interceptor._get_detection_inputs()
    assert lp_list and lp_list[0].shape[0] >= 1


# --------------------------- 流式 --------------------------- #
def _sse(chunk_dict) -> bytes:
    return b"data: " + json.dumps(chunk_dict).encode() + b"\n\n"


def _chat_delta(delta, lp_content=None, index=0, finish=None):
    choice = {"index": index, "delta": delta, "finish_reason": finish}
    if lp_content is not None:
        choice["logprobs"] = {"content": lp_content}
    return {"id": "x", "object": "chat.completion.chunk", "model": "m",
            "choices": [choice]}


async def test_streaming_class_a_detection_from_sink(capture_installed):
    key = "chatcmpl-testhex"
    steps = [
        (np.array([101, 11, 12, 13, 14, 15], dtype=np.int64),
         np.array([-0.1, -0.01, -0.02, -0.03, -0.04, -0.05], dtype=np.float32)),
    ]
    _register_capture(key, steps=steps)

    orig = OriginalParams(is_chat=True, logprobs=None, top_logprobs=None,
                          return_tokens_as_token_ids=False, n=1, stream=True)
    # capture 态流式：delta 无 logprobs 字段（vLLM patch return None）
    sent = []

    async def send(msg):
        sent.append(msg)

    interceptor = ResponseInterceptor(
        send, ctx=_make_ctx(orig, capture_key=key), runner=_RecorderRunner(),
        metrics=Metrics(), pending_tasks=set(), resolver=None, anomaly_store=None,
    )
    await interceptor({"type": "http.response.start", "status": 200,
                       "headers": [[b"content-type", b"text/event-stream"]]})
    sse = _sse(_chat_delta({"content": "a"}, None)) + _sse(_chat_delta({}, None, finish="stop"))
    await interceptor({"type": "http.response.body", "body": sse, "more_body": False})

    lp_list, tid_list = interceptor._get_detection_inputs()
    assert len(lp_list) == 1
    np.testing.assert_allclose(lp_list[0][0], [-0.01, -0.02, -0.03, -0.04, -0.05], rtol=1e-6)
    assert interceptor.get_choice_text_tokenids() == [[101]]
    # 转发的 SSE 不含 logprobs 字段（透传保真）
    assert b"logprobs" not in sent[-1]["body"]


async def test_streaming_class_b_lightweight_acc(capture_installed):
    """Class B 流式：轻量标量累积与旧 deepcopy 语义一致（strip 改写不影响检测数据）。"""
    orig = OriginalParams(is_chat=True, logprobs=True, top_logprobs=2,
                          return_tokens_as_token_ids=False, n=1, stream=True)
    sent = []

    async def send(msg):
        sent.append(msg)

    interceptor = ResponseInterceptor(
        send, ctx=_make_ctx(orig), runner=_RecorderRunner(), metrics=Metrics(),
        pending_tasks=set(), resolver=None, anomaly_store=None,
    )
    await interceptor({"type": "http.response.start", "status": 200,
                       "headers": [[b"content-type", b"text/event-stream"]]})
    entry = chat_top_entry(101, "你", -0.1, n_top=N_DETECT)
    sse = _sse(_chat_delta({"content": "a"}, [entry]))
    await interceptor({"type": "http.response.body", "body": sse, "more_body": False})

    # 检测数据：累积于 strip 之前 → token 为 token_id: 前缀形态
    lp_list, tid_list = interceptor._get_detection_inputs()
    assert lp_list and lp_list[0].shape == (1, N_DETECT)
    # chat_top_entry 的 top_logprobs：cid=10000+i，lp=-0.1-i*0.1
    d = {10_000 + i: -0.1 - i * 0.1 for i in range(N_DETECT)}
    exp_lp, exp_tid = _truncate_topk(d, N_DETECT)
    np.testing.assert_allclose(lp_list[0][0], exp_lp, rtol=1e-6)
    assert list(tid_list[0][0]) == exp_tid
    assert interceptor.get_choice_text_tokenids() == [[101]]
    # strip 后转发数据已恢复文本（客户端未设 rtati）
    out_events = sent[-1]["body"].decode()
    assert "token_id:" not in out_events


# --------------------------- middleware __call__ 端到端 --------------------------- #
async def test_middleware_call_registers_and_injects_header(monkeypatch, capture_installed):
    """拦截请求：sink 注册（键=engine request_id）+ scope 注入 x-request-id + 下游透传。"""
    seen = {}

    async def fake_app(scope, receive, send):
        seen["scope"] = scope
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}", "more_body": False})

    mw = AnomalyMiddleware.__new__(AnomalyMiddleware)
    mw.app = fake_app
    mw.config = type("C", (), {})()
    mw.config.enabled = True
    mw.config.metrics_path = "/anomaly/metrics"
    mw.config.config_path = "/anomaly/config"
    mw.config.top_logprobs = N_DETECT
    mw._monitor_rate = 1.0
    mw.metrics = Metrics()
    mw._pending_tasks = set()
    mw._runner = None
    mw._anomaly_store = None
    mw._resolver = None

    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode()

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    sent = []

    async def send(msg):
        sent.append(msg)

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions",
             "headers": [[b"content-length", str(len(body)).encode()]]}
    await mw(scope, receive, send)

    # scope 注入 x-request-id（32 hex）
    headers = dict((k.lower(), v) for k, v in seen["scope"]["headers"])
    xrid = headers[b"x-request-id"].decode()
    assert len(xrid) == 32
    # sink 注册键 = chatcmpl-<hex>
    assert cap._SINK.get(f"chatcmpl-{xrid}") is not None
    # 客户端未带 logprobs → Class A
    assert cap._SINK.get(f"chatcmpl-{xrid}").client_logprobs is False


def test_patch_scope_injects_x_request_id():
    scope = {"headers": [[b"content-type", b"application/json"]]}
    new = _patch_scope(scope, 42, request_id="abc123")
    headers = dict((k.lower(), v) for k, v in new["headers"])
    assert headers[b"x-request-id"] == b"abc123"
    assert headers[b"content-length"] == b"42"
    # 原 scope 未被修改
    assert len(scope["headers"]) == 1


# --------------------------- /anomaly/config 热关闭/重开 --------------------------- #
async def test_config_endpoint_hot_toggle(capture_installed):
    """POST /anomaly/config {"capture_enabled": false/true} 热切换（design §5.3）。"""
    from anomaly_middleware.env import PluginConfig

    mw = AnomalyMiddleware.__new__(AnomalyMiddleware)
    mw.config = PluginConfig()
    mw.config.metrics_path = "/anomaly/metrics"
    mw.config.config_path = "/anomaly/config"
    mw.metrics = Metrics()
    mw._monitor_rate = 1.0
    mw._pending_tasks = set()

    async def drive(body):
        from anomaly_middleware.middleware import _read_all_body

        sent = []

        async def send(msg):
            sent.append(msg)

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        await mw._handle_config_update({}, receive, send)
        return sent

    assert cap.state.status == cap.ENABLED
    sent = await drive(json.dumps({"capture_enabled": False}).encode())
    resp = json.loads(sent[1]["body"])
    assert resp["capture"] == "disabled" and cap.state.status == cap.DISABLED
    assert cap._PATCHED == []  # patch 已还原
    # 热重开
    sent = await drive(json.dumps({"capture_enabled": True}).encode())
    resp = json.loads(sent[1]["body"])
    assert resp["capture"] == "enabled" and cap.state.status == cap.ENABLED
    from vllm.v1.engine.logprobs import LogprobsProcessor

    assert LogprobsProcessor._update_sample_logprobs is cap._patched_update_sample_logprobs
    # 兼容：仅传 monitor_rate 时 capture 不变
    sent = await drive(json.dumps({"monitor_rate": 0.5}).encode())
    resp = json.loads(sent[1]["body"])
    assert resp["capture"] == "unchanged" and resp["monitor_rate"] == 0.5
    # 校验错误
    sent = await drive(json.dumps({}).encode())
    assert sent[0]["status"] == 400
