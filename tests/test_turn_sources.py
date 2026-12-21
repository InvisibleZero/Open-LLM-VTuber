from prompt_stack.prompt_layers import prompt_layer_spec
from prompt_stack.prompt_turn import prompt_turn_build, prompt_turn_snapshot
from scripts import eval_answer_score as eas


def _bundle():
    return {
        "bundle_id": "offline-test-bundle",
        "fingerprint": "0123456789abcdef",
        "layers": prompt_layer_spec(strict_sources=False),
        "static": {"constraints": "Stay.", "persona": "Role."},
        "params": {"model": "fake"},
    }


def test_snapshot_marks_prefetched_sources_present_without_leaking_bodies():
    memory_text = "MEMORY_SENTINEL_7f3a"
    world_text = "WORLD_SENTINEL_9c2b"
    built = prompt_turn_build(
        bundle=_bundle(),
        utterance="hello",
        prefetched_rag={"memory": memory_text, "world": world_text},
    )

    snap = prompt_turn_snapshot(built)
    layers = snap["layers"]
    memory_layers = [
        layer for layer in layers if layer.get("source") == "prefetched_memory"
    ]
    world_layers = [
        layer for layer in layers if layer.get("source") == "prefetched_world"
    ]
    assert len(memory_layers) == 1
    assert len(world_layers) == 1
    assert memory_layers[0].get("present") is True
    assert world_layers[0].get("present") is True

    messages_text = repr(built["messages"])
    assert memory_text in messages_text
    assert world_text in messages_text
    layers_text = repr(layers)
    assert memory_text not in layers_text
    assert world_text not in layers_text
    assert "Stay." not in layers_text
    assert "Role." not in layers_text


def test_live_once_prompt_evidence_uses_built_bundle_and_reports_empty_prefetch():
    bundle = _bundle()
    banned, _ = eas.banned_words()
    rows = eas._live_once(
        [{"id": "demo", "q": "hello"}],
        banned,
        "INJ01",
        bundle=bundle,
        chat_fn=lambda *args: "你好",
    )

    assert len(rows) == 1
    evidence = rows[0]["prompt_evidence"]
    assert evidence["fingerprint"] == "0123456789abcdef"
    assert evidence.get("system_hash")
    layers = evidence["layers"]
    memory_layers = [
        layer for layer in layers if layer.get("source") == "prefetched_memory"
    ]
    world_layers = [
        layer for layer in layers if layer.get("source") == "prefetched_world"
    ]
    assert len(memory_layers) == 1
    assert len(world_layers) == 1
    assert memory_layers[0].get("present") is False
    assert world_layers[0].get("present") is False
