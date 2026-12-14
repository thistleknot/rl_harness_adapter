"""Invalid evaluation results must not change the active adapter."""

import pytest

from rl_harness_proxy import consolidator
from rl_harness_proxy.consolidator import ConsolidationConfig, consolidate_once
from rl_harness_proxy.store import ProxyStore


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1, None, True])
def test_invalid_parity_cannot_update_adapter(tmp_path, monkeypatch, score):
    store = ProxyStore(tmp_path / "proxy.db")
    before = store.get_bucket_route("opencode:coder")
    monkeypatch.setattr(consolidator, "sample_training_batch", lambda *a, **k: ([{"id": 1}], []))
    monkeypatch.setattr(consolidator, "export_batch_jsonl", lambda *a, **k: None)
    events = []
    result = consolidate_once(
        store, ConsolidationConfig(adapter_root=tmp_path / "adapters", idle_minutes=0),
        stop_inference_fn=lambda: events.append("stop"),
        start_inference_fn=lambda: events.append("start"),
        train_fn=lambda _model, _batch, path, _prev, _kl: path,
        convert_gguf_fn=lambda _peft, _model, path: path,
        eval_parity_fn=lambda _bucket, _path: score,
    )
    assert result["opencode:coder"].startswith("failed:Invalid parity score")
    assert store.get_bucket_route("opencode:coder") == before
    assert not (tmp_path / "adapters" / "opencode_coder" / "current.json").exists()
    assert events == ["stop", "start"]
