"""capture（Phase-1/2 数据下沉）单元测试。

覆盖：
- 版本规范化 / 清单判定 / 模式解析；
- 检测输入对拍（golden）：dict 路径（真实 vLLM LogprobsProcessor 原函数）vs
  numpy 直通路径，随机化 + 三类截断边界（sampled∈/∉top-k、浮点平值、多步）；
- 启动语义探针；install 全流程（真实 vLLM 0.18.0）与降级还原；
- patch 行为（OpenAI 旁路 / from_new_request tokenizer=None / numpy 直通）；
- sink（child 匹配 / pop 排序 / TTL / miss 降级阈值）。
"""
from __future__ import annotations

import json
import random

import numpy as np
import pytest

from anomaly_middleware import capture as cap
from anomaly_middleware.extractor import _truncate_topk


# --------------------------- 版本 / 模式 --------------------------- #
def test_normalize_version():
    assert cap.normalize_version("0.18.0") == "0.18.0"
    assert cap.normalize_version("0.18.0+empty") == "0.18.0"
    assert cap.normalize_version("0.19.0rc2") == "0.19.0"
    assert cap.normalize_version("0.20.0.dev123+abc") == "0.20.0"


def test_version_enabled_matrix(monkeypatch):
    monkeypatch.setattr(cap, "load_verified_versions", lambda: ["0.18.0"])
    assert cap._version_enabled("0.18.0", "auto") == (True, cap._version_enabled("0.18.0", "auto")[1])
    assert cap._version_enabled("0.19.0", "auto")[0] is False
    assert cap._version_enabled("0.19.0", "on")[0] is True
    assert cap._version_enabled("0.18.0", "off")[0] is False


def test_resolve_mode(monkeypatch):
    monkeypatch.delenv(cap.ENV_CAPTURE, raising=False)
    monkeypatch.delenv(cap.ENV_SKIP_DETOKENIZE, raising=False)
    assert cap._resolve_mode() == ("auto", True)
    monkeypatch.setenv(cap.ENV_CAPTURE, "off")
    monkeypatch.setenv(cap.ENV_SKIP_DETOKENIZE, "0")
    assert cap._resolve_mode() == ("off", False)
    monkeypatch.setenv(cap.ENV_CAPTURE, "bogus")  # 非法值回退 auto
    assert cap._resolve_mode() == ("auto", False)


# --------------------------- fixtures --------------------------- #
@pytest.fixture
def capture_installed(monkeypatch):
    """真实 vLLM 0.18.0 上安装 capture（强制开启），测试后还原。"""
    monkeypatch.setenv(cap.ENV_CAPTURE, "on")
    ok = cap.install()
    if not ok:
        pytest.fail(f"install 失败: {cap.state.reason}")
    yield cap
    cap.shutdown()
    cap._SINK.clear()
    cap._SINK.miss_total = 0
    cap._SINK.miss_streak = 0
    assert cap.state.status == cap.DISABLED


def _make_lists(tid_steps, lp_steps):
    from vllm.v1.outputs import LogprobsLists

    return LogprobsLists(
        logprob_token_ids=[np.array(r, dtype=np.int64) for r in tid_steps],
        logprobs=[np.array(r, dtype=np.float32) for r in lp_steps],
        sampled_token_ranks=[np.array(1, dtype=np.int64) for _ in tid_steps],
        cu_num_generated_tokens=np.array([len(tid_steps)], dtype=np.int64),
    )


def _make_processor(num_logprobs):
    from vllm.v1.engine.logprobs import LogprobsProcessor

    return LogprobsProcessor(
        tokenizer=None, logprobs=[], prompt_logprobs=None,
        cumulative_logprob=0.0, num_logprobs=num_logprobs, num_prompt_logprobs=None,
    )


def _run_numpy_path(tid_steps, lp_steps, n_detect, request_key="k1"):
    """numpy 直通路径：注册 → mark → patched update → pop → assemble。"""
    cap._SINK.register(
        request_key, client_logprobs=False, n=1, n_detect=n_detect,
        skip_detokenize=True,
    )
    proc = _make_processor(n_detect)
    cap._SINK.mark_processor(proc, request_key, request_key)
    cap._patched_update_sample_logprobs(proc, _make_lists(tid_steps, lp_steps))
    choices = cap._SINK.pop(request_key)
    assert choices is not None and len(choices) == 1
    return choices[0], proc


# --------------------------- golden 对拍（核心） --------------------------- #
def _random_case(rng, top_k):
    """生成一步随机 case：返回 (tid, lp)。

    tid = [sampled] + rank1..top_k；lp[0] 为 sampled logprob，其余递减（rank 序）。
    遵循真实 sampler 数据约定（sampler.py:244 cat 拼接，同一 log_softmax gather）：
    sampled ∈ top-k ⟺ 重复 id 且重复值（sampled_lp = 对应 rank 条目值）；
    sampled ∉ top-k 时 sampled_lp 独立随机。logprob 小步长量化制造平值。
    """
    vocab = 200
    sampled = rng.randrange(vocab)
    ranks = rng.sample(range(vocab), top_k)
    overlap = rng.random() < 0.5
    if overlap:
        # sampled ∈ top-k：某个 rank 位置的 id == sampled（值相同）
        pos = rng.randrange(top_k)
        ranks[pos] = sampled
    # rank1..top_k 递减（量化步长制造平值）
    base = rng.uniform(-5.0, -0.1)
    rank_lps = [round(base - i * rng.choice([0.01, 0.1]), 3) for i in range(top_k)]
    if overlap:
        sampled_lp = rank_lps[pos]
    else:
        sampled_lp = round(base - top_k - rng.random(), 3)
    tid = [sampled] + ranks
    lp = [sampled_lp] + rank_lps
    return tid, lp


@pytest.mark.parametrize("seed", range(20))
def test_golden_dict_vs_numpy_random(capture_installed, seed):
    """随机化对拍：dict 路径（真实原函数）与 numpy 直通路径检测输入逐位一致。"""
    rng = random.Random(seed)
    top_k = 5
    n_detect = 5
    n_steps = rng.choice([1, 1, 2, 3])  # 多步模拟 spec decoding
    tid_steps, lp_steps = [], []
    for _ in range(n_steps):
        tid, lp = _random_case(rng, top_k)
        tid_steps.append(tid)
        lp_steps.append(lp)

    # dict 路径基准：真实原函数 → dict 容器 → _truncate_topk 语义抽取
    base = _make_processor(top_k)
    cap._ORIG["update_sample"](base, _make_lists(tid_steps, lp_steps))
    # 用 extractor._truncate_topk（现网检测语义）逐位置抽取
    exp_lp_rows, exp_tid_rows = [], []
    for d in base.logprobs:
        lps, tids = _truncate_topk({k: v.logprob for k, v in d.items()}, n_detect)
        exp_lp_rows.append(lps)
        exp_tid_rows.append(tids)
    exp_lp = np.array(exp_lp_rows, dtype=np.float32)
    exp_tid = np.array(exp_tid_rows, dtype=np.int32)

    choice, proc = _run_numpy_path(tid_steps, lp_steps, n_detect)
    assert np.array_equal(choice.logprobs, exp_lp), (
        f"lp mismatch\nexpect={exp_lp}\ngot={choice.logprobs}\ncase={tid_steps}|{lp_steps}"
    )
    assert np.array_equal(choice.token_ids, exp_tid), (
        f"tid mismatch\nexpect={exp_tid}\ngot={choice.token_ids}\ncase={tid_steps}|{lp_steps}"
    )
    # sampled 序列 = 每步首元素
    assert choice.sampled_ids == [t[0] for t in tid_steps]
    # cumulative_logprob 与原函数一致
    assert abs(proc.cumulative_logprob - base.cumulative_logprob) < 1e-6


def test_golden_dict_path_topk_matches_extractor(capture_installed):
    """capture.dict_path_topk（探针基准）与 extractor._truncate_topk（现网语义）一致。"""
    rng = random.Random(42)
    for _ in range(50):
        tid, lp = _random_case(rng, 5)
        base = _make_processor(5)
        cap._ORIG["update_sample"](base, _make_lists([tid], [lp]))
        a_lp, a_tid = cap.dict_path_topk(base.logprobs, 5)
        b_lp, b_tid = _truncate_topk({k: v.logprob for k, v in base.logprobs[0].items()}, 5)
        assert a_lp[0] == b_lp and a_tid[0] == b_tid


def test_golden_boundary_flat_values(capture_installed):
    """平值边界：sampled 与 rank 条目同 id 同值、多条目同值 stable 序。"""
    # sampled=7 在 rank3（id 7），且 rank1/rank2 值与 sampled 相同（三重平值）
    tid = [7, 1, 2, 7, 4, 5]
    lp = [-0.3, -0.01, -0.3, -0.3, -0.4, -0.5]
    base = _make_processor(5)
    cap._ORIG["update_sample"](base, _make_lists([tid], [lp]))
    exp_lp, exp_tid = _truncate_topk({k: v.logprob for k, v in base.logprobs[0].items()}, 5)
    choice, _ = _run_numpy_path([tid], [lp], 5)
    assert np.array_equal(choice.logprobs, np.array([exp_lp], dtype=np.float32))
    assert np.array_equal(choice.token_ids, np.array([exp_tid], dtype=np.int32))


def test_golden_all_below_topk(capture_installed):
    """sampled logprob 极低（< rank N）且 ∉ top-k：截断后与 dict 路径一致。"""
    tid = [99, 10, 20, 30, 40, 50]
    lp = [-0.99, -0.01, -0.02, -0.03, -0.04, -0.05]
    choice, _ = _run_numpy_path([tid], [lp], 5)
    assert list(choice.token_ids[0]) == [10, 20, 30, 40, 50]  # sampled 被截除
    assert list(choice.logprobs[0]) == pytest.approx([-0.01, -0.02, -0.03, -0.04, -0.05])


def test_golden_out_of_contract_dup_values(capture_installed):
    """约定外输入（重复 id 但值不同）：numpy 路径精确复刻 dict 同键覆盖语义。

    dict 覆盖取最后赋值（rank 条目值）；键位置保持首次插入（索引 0）。
    真实 sampler 中重复 id 必同值；此测试保证约定漂移时两路径仍逐位一致。
    """
    tid = [189, 91, 176, 189, 189, 135]
    lp = [-6.444, -1.198, -1.208, -1.218, -1.228, -1.598]
    base = _make_processor(5)
    cap._ORIG["update_sample"](base, _make_lists([tid], [lp]))
    exp_lp, exp_tid = _truncate_topk({k: v.logprob for k, v in base.logprobs[0].items()}, 5)
    choice, _ = _run_numpy_path([tid], [lp], 5)
    assert np.array_equal(choice.logprobs, np.array([exp_lp], dtype=np.float32))
    assert np.array_equal(choice.token_ids, np.array([exp_tid], dtype=np.int32))
    # dict 语义下 4 个唯一键 → pad 到 5（-100.0, 0），与 _truncate_topk 一致
    assert exp_lp[-1] == -100.0 and exp_tid[-1] == 0
    assert -100.0 in choice.logprobs[0] and 0 in choice.token_ids[0]


# --------------------------- 探针 --------------------------- #
def test_probe_passes(capture_installed):
    """启动语义探针在真实 vLLM 0.18.0 上通过（install 内已执行）。"""
    cap._run_probe()  # 幂等复跑


def test_probe_detects_corrupted_semantics(monkeypatch, capture_installed):
    """数据约定被破坏（LogprobsLists 字段序重排）→ 探针失败并降级。

    patch 内按索引访问 logprobs_lists[0]/[1]，字段重排（同名换序）只能被
    探针对拍发现（install 时的 _fields 校验只能抓住改名/删字段）。
    """
    from collections import namedtuple
    import vllm.v1.outputs as v1out

    orig_lists = v1out.LogprobsLists
    Reversed = namedtuple(
        "LogprobsLists",
        ["logprobs", "logprob_token_ids", "sampled_token_ranks",
         "cu_num_generated_tokens"],
    )
    monkeypatch.setattr(v1out, "LogprobsLists", Reversed)
    with pytest.raises(Exception):
        cap._run_probe()
    monkeypatch.setattr(v1out, "LogprobsLists", orig_lists)


# --------------------------- install / 降级 --------------------------- #
def test_install_and_restore(capture_installed):
    assert cap.state.status == cap.ENABLED
    from vllm.v1.engine.logprobs import LogprobsProcessor
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    assert OpenAIServingChat._create_chat_logprobs is cap._patched_create_chat_logprobs
    assert LogprobsProcessor._update_sample_logprobs is cap._patched_update_sample_logprobs
    cap.shutdown()
    assert OpenAIServingChat._create_chat_logprobs is cap._ORIG.get("chat") or (
        "chat" not in cap._ORIG
    )
    assert LogprobsProcessor._update_sample_logprobs is not cap._patched_update_sample_logprobs


def test_install_mode_off(monkeypatch):
    monkeypatch.setenv(cap.ENV_CAPTURE, "off")
    assert cap.install() is False
    assert cap.state.status == cap.DISABLED
    assert cap._PATCHED == []


def test_install_version_not_verified(monkeypatch):
    monkeypatch.setenv(cap.ENV_CAPTURE, "auto")
    monkeypatch.setattr(cap, "load_verified_versions", lambda: ["9.9.9"])
    assert cap.install() is False
    assert "∉" in cap.state.reason


def test_install_signature_mismatch_degrades(monkeypatch):
    """签名校验失败 → 降级且 patch 未留存。"""
    monkeypatch.setenv(cap.ENV_CAPTURE, "on")
    monkeypatch.setattr(cap, "_check_signature", lambda fn, req: False)
    assert cap.install() is False
    assert "签名不匹配" in cap.state.reason or "缺失" in cap.state.reason
    assert cap._PATCHED == []


def test_install_probe_failure_degrades(monkeypatch):
    """探针失败 → 还原全部 patch + 关闭。"""
    monkeypatch.setenv(cap.ENV_CAPTURE, "on")

    def bad_probe():
        raise RuntimeError("探针: logprobs 不一致")

    monkeypatch.setattr(cap, "_run_probe", bad_probe)
    assert cap.install() is False
    assert "探针" in cap.state.reason
    assert cap._PATCHED == []
    from vllm.v1.engine.logprobs import LogprobsProcessor

    assert LogprobsProcessor._update_sample_logprobs is not cap._patched_update_sample_logprobs


def test_degrade_restores_patches(capture_installed):
    cap.degrade("test degrade")
    assert cap.state.status == cap.DISABLED
    assert cap.state.degraded is True
    assert cap._PATCHED == []
    from vllm.v1.engine.logprobs import LogprobsProcessor

    assert LogprobsProcessor._update_sample_logprobs is not cap._patched_update_sample_logprobs


def test_activity_miss_triggers_degrade(capture_installed, monkeypatch):
    monkeypatch.setattr(cap, "ACTIVITY_MISS_LIMIT", 3)
    sink = cap._SINK
    sink.miss_streak = 0
    for _ in range(3):
        cap.pop_detection_inputs("nonexistent-key")
    assert cap.state.status == cap.DISABLED
    assert cap.state.degraded is True


# --------------------------- patch 行为 --------------------------- #
async def test_openai_chat_patch_class_a_returns_none(capture_installed, monkeypatch):
    """Class A（客户端未请求 logprobs）：contextvar 命中 → return None。"""
    key = "chatcmpl-test123"
    cap._SINK.register(key, client_logprobs=False, n=1, n_detect=20, skip_detokenize=True)
    monkeypatch.setattr(cap, "_capture_request_ctx", cap.ContextVar("t", default=key))
    called = {"n": 0}

    def fake_orig(self, *a, **k):
        called["n"] += 1
        return "ORIG"

    orig_chat = cap._ORIG["chat"]  # 测试体内 try/finally 恢复（fixture teardown 顺序无关）
    try:
        cap._ORIG["chat"] = fake_orig
        assert cap._patched_create_chat_logprobs(object(), [], None) is None
        assert called["n"] == 0
        # 未命中（contextvar 空）→ 原函数
        cap._capture_request_ctx.set("")
        assert cap._patched_create_chat_logprobs(object(), [], None) == "ORIG"
        assert called["n"] == 1
    finally:
        cap._ORIG["chat"] = orig_chat
        cap._capture_request_ctx.set("")


async def test_openai_chat_patch_class_b_calls_orig(capture_installed, monkeypatch):
    """Class B（客户端自带 logprobs）：注册表命中但 client_logprobs=True → 原函数。"""
    key = "chatcmpl-test456"
    cap._SINK.register(key, client_logprobs=True, n=1, n_detect=20, skip_detokenize=True)
    monkeypatch.setattr(cap, "_capture_request_ctx", cap.ContextVar("t2", default=key))
    orig_chat = cap._ORIG["chat"]
    try:
        cap._ORIG["chat"] = lambda self, *a, **k: "ORIG"
        assert cap._patched_create_chat_logprobs(object(), [], None) == "ORIG"
    finally:
        cap._ORIG["chat"] = orig_chat


async def test_openai_completion_patch_passthrough_args(capture_installed, monkeypatch):
    """completion patch 参数透传（签名与 chat 不同：initial_text_offset 等）。

    注册为 Class B（客户端自带 logprobs）→ patch 调原函数，验证透传。
    """
    key = "cmpl-test789"
    cap._SINK.register(key, client_logprobs=True, n=1, n_detect=20, skip_detokenize=True)
    monkeypatch.setattr(cap, "_capture_request_ctx", cap.ContextVar("t3", default=key))
    captured = {}

    def fake_orig(self, *a, **k):
        captured["args"], captured["kwargs"] = a, k
        return "OK"

    orig_comp = cap._ORIG["completion"]
    try:
        cap._ORIG["completion"] = fake_orig
        out = cap._patched_create_completion_logprobs(
            object(), [1, 2], [{}], 20, None, initial_text_offset=5, return_as_token_id=True
        )
    finally:
        cap._ORIG["completion"] = orig_comp
    assert out == "OK"
    assert captured["kwargs"]["initial_text_offset"] == 5
    assert captured["kwargs"]["return_as_token_id"] is True


def test_from_new_request_phase2_tokenizer_none(capture_installed):
    """Phase-2：Class A → tokenizer=None；Class B / 未注册 → tokenizer 原样。

    无法直接构造 EngineCoreRequest（msgspec 校验），此处验证 patch 的匹配与
    mark 语义（真实请求链路由集成测试覆盖）。
    """
    cap._SINK.register("chatcmpl-p1", client_logprobs=False, n=1, n_detect=5,
                       skip_detokenize=True)
    assert cap._SINK._match_child("chatcmpl-p1") == ("chatcmpl-p1", "chatcmpl-p1")
    assert cap._SINK._match_child("0_chatcmpl-p1") == ("chatcmpl-p1", "0_chatcmpl-p1")
    assert cap._SINK._match_child("chatcmpl-unknown") is None
    # n>1 多 child
    cap._SINK.register("chatcmpl-p2", client_logprobs=False, n=2, n_detect=5,
                       skip_detokenize=True)
    assert cap._SINK._match_child("1_chatcmpl-p2") == ("chatcmpl-p2", "1_chatcmpl-p2")
    assert cap._SINK._match_child("2_chatcmpl-p2") == ("chatcmpl-p2", "2_chatcmpl-p2")


def test_match_child_vllm18_internal_ids(capture_installed):
    """vLLM 0.18 assign_request_id 后的 id 形态匹配。

    external_req_id = 外部原值（注册键）；内部 request_id = f"{外部id}-{8随机}"；
    n>1 child external = f"{index}_{parent}"。
    """
    cap._SINK.register("chatcmpl-abc123", client_logprobs=False, n=1, n_detect=5,
                       skip_detokenize=True)
    # n=1：external_req_id 精确命中（主通道）
    assert cap._SINK._match_child("chatcmpl-abc123") == ("chatcmpl-abc123", "chatcmpl-abc123")
    # n=1：内部 request_id 带随机后缀 → 前缀兜底
    rid = "chatcmpl-abc123-ab12cd34"
    assert cap._SINK._match_child(rid) == ("chatcmpl-abc123", rid)
    # n>1：child external_req_id（index 前缀）
    cap._SINK.register("chatcmpl-def456", client_logprobs=False, n=3, n_detect=5,
                       skip_detokenize=True)
    assert cap._SINK._match_child("1_chatcmpl-def456") == (
        "chatcmpl-def456", "1_chatcmpl-def456"
    )
    # n>1：child 内部 id（index 前缀 + 随机后缀）
    child_rid = "2_chatcmpl-def456-9876fedc"
    assert cap._SINK._match_child(child_rid) == ("chatcmpl-def456", child_rid)
    # 未注册请求（含前缀相似的）不命中
    assert cap._SINK._match_child("chatcmpl-abc124-ab12cd34") is None
    assert cap._SINK._match_child("chatcmpl-zzzzzz-11112222") is None
    # child_id 用于 per-choice 排序：child external 的 index 可提取
    assert cap._child_index("1_chatcmpl-def456") == 1
    assert cap._child_index("2_chatcmpl-def456-9876fedc") == 2
    assert cap._child_index("chatcmpl-abc123") == 0  # n=1 无前缀 → 0


def test_update_patch_dedup_and_sampled_ids(capture_installed):
    """捕获侧去重：sampled∈top-k 只存 rank1..N；sampled id 逐步骤记录。"""
    tid_steps = [[100, 10, 100, 30, 40, 50], [99, 11, 21, 31, 41, 51]]
    lp_steps = [[-0.1, -0.01, -0.1, -0.3, -0.4, -0.5], [-0.9, -0.02, -0.2, -0.3, -0.4, -0.6]]
    choice, proc = _run_numpy_path(tid_steps, lp_steps, 5)
    assert choice.sampled_ids == [100, 99]
    assert proc.cumulative_logprob == pytest.approx(-0.1 + -0.9)
    # 第一步去重后 5 条目（rank1..5），第二步 6 条目
    entries = cap._SINK._entries  # pop 已删，重新注册验证内部
    cap._SINK.register("k2", client_logprobs=False, n=1, n_detect=5, skip_detokenize=True)
    proc2 = _make_processor(5)
    cap._SINK.mark_processor(proc2, "k2", "k2")
    cap._patched_update_sample_logprobs(proc2, _make_lists(tid_steps, lp_steps))
    info = cap._SINK.get("k2")
    assert len(info.steps["k2"][0][0]) == 5   # 去重
    assert len(info.steps["k2"][1][0]) == 6   # 保留 sampled
    assert info.sampled["k2"] == [100, 99]


def test_update_patch_class_b_untouched(capture_installed):
    """Class B / 未标记 processor → 原函数路径（dict 容器正常构建）。"""
    from vllm.v1.engine.logprobs import LogprobsProcessor

    base = _make_processor(5)
    tid, lp = [99, 10, 20, 30, 40, 50], [-0.9, -0.01, -0.02, -0.03, -0.04, -0.05]
    cap._patched_update_sample_logprobs(base, _make_lists([tid], [lp]))  # 未 mark
    assert len(base.logprobs) == 1  # dict 容器已构建
    assert isinstance(base.logprobs[0], dict)


def test_sink_ttl_gc(monkeypatch, capture_installed):
    cap._SINK.register("k-old", client_logprobs=False, n=1, n_detect=5, skip_detokenize=True)
    info = cap._SINK.get("k-old")
    info.created_ts -= cap.SINK_TTL_SECONDS + 10
    cap._SINK.register("k-new", client_logprobs=False, n=1, n_detect=5, skip_detokenize=True)
    assert cap._SINK.get("k-old") is None
    assert cap._SINK.get("k-new") is not None


def test_pop_child_ordering(capture_installed):
    """n>1：child 数据按 index 排序（0_, 1_, 2_ 前缀），与插入顺序无关。"""
    cap._SINK.register("chatcmpl-n", client_logprobs=False, n=3, n_detect=5,
                       skip_detokenize=True)
    # 数据与 child index 对齐（child f"{i}_" 承载第 i 个候选），故意乱序插入
    for child, sample_id in [("2_chatcmpl-n", 21), ("0_chatcmpl-n", 1), ("1_chatcmpl-n", 11)]:
        p = _make_processor(5)
        cap._SINK.mark_processor(p, "chatcmpl-n", child)
        cap._patched_update_sample_logprobs(
            p, _make_lists([[sample_id, 2, 3, 4, 5, 6]],
                           [[-0.1, -0.2, -0.3, -0.4, -0.5, -0.6]])
        )
    choices = cap._SINK.pop("chatcmpl-n")
    assert [c.sampled_ids[0] for c in choices] == [1, 11, 21]  # 按 child index 排序


def test_pop_miss_and_metrics(capture_installed):
    class FakeMetrics:
        def __init__(self):
            self.miss = 0
        def record_capture_miss(self):
            self.miss += 1

    m = FakeMetrics()
    assert cap.pop_detection_inputs("missing", metrics=m) is None
    assert m.miss == 1
    assert cap._SINK.miss_total == 1


def test_pop_disabled_noop():
    """capture 关闭时 pop 直接返回 None 且不计 miss。"""
    assert cap.state.status == cap.DISABLED
    assert cap.pop_detection_inputs("x") is None
    assert cap._SINK.miss_total == 0


# --------------------------- 向量化组装性质 --------------------------- #
def test_assemble_empty():
    lp, tid = cap.assemble_detection_inputs([], 5)
    assert lp.shape == (0, 0) and tid.shape == (0, 0)


def test_assemble_mixed_widths():
    """行宽混合（去重 5 / 未去重 6）：-inf 垫底不进入前 n_detect。"""
    steps = [
        (np.array([10, 20, 30, 40, 50], dtype=np.int64),
         np.array([-0.1, -0.2, -0.3, -0.4, -0.5], dtype=np.float32)),
        (np.array([99, 11, 21, 31, 41, 51], dtype=np.int64),
         np.array([-0.9, -0.11, -0.21, -0.31, -0.41, -0.51], dtype=np.float32)),
    ]
    lp, tid = cap.assemble_detection_inputs(steps, 5)
    assert lp.shape == (2, 5) and tid.shape == (2, 5)
    assert list(tid[0]) == [10, 20, 30, 40, 50]
    assert list(tid[1]) == [11, 21, 31, 41, 51]  # 99(-0.9) 被截除
    assert np.isfinite(lp).all()
