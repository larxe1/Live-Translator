"""Unit and integration tests for Gemini Vision Interactions API and Dynamic Hybrid Shifting."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import httpx
from PIL import Image, ImageDraw
import pytest

from server.cache import CACHE_KEY_VERSION, TranslationCache
from server.pipeline import TranslationPipeline
from server.schemas import Box
from server.translator.gemini_translator import (
    GEMINI_INTERACTIONS_URL,
    GeminiBlockedError,
    GeminiRateLimitError,
    GeminiUnavailableError,
    GeminiVisionTranslator,
    prepare_vision_image,
)
from server.translator.memory import (
    ChapterMemoryStore,
    extract_character_names,
    looks_like_romaji,
)
from server.translator.translator import DialogueTranslator, is_valid_english_translation
from server.vision.slicer import RawDetection


def _make_v1_interaction_response(text: str, status: str = "completed") -> dict[str, Any]:
    return {
        "id": "int-test-1",
        "status": status,
        "steps": [
            {
                "type": "model_output",
                "content": [{"type": "text", "text": text}],
            }
        ],
    }


def _make_sample_png_bytes(width: int = 600, height: int = 800) -> bytes:
    img = Image.new("RGB", (width, height), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([360, 60, 540, 220], fill=(250, 250, 250), outline=(10, 10, 10), width=4)
    draw.rectangle([40, 260, 220, 440], fill=(15, 15, 15))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class _FakeLlamaManager:
    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []
        self.active_model_role: str = ""
        self.active_model_filename: str = ""
        self.model_name: str = ""

    def ensure_model(self, lang: str = "ja", uncensored: bool = False) -> str:
        self.calls.append((lang, uncensored))
        if lang == "ko":
            self.active_model_role = "ko"
            self.active_model_filename = "EXAONE-3.5-7.8B-Instruct-abliterated.i1-IQ4_XS.gguf"
        elif lang == "ja" and uncensored:
            self.active_model_role = "ja_uncensored"
            self.active_model_filename = "Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf"
        else:
            self.active_model_role = "ja"
            self.active_model_filename = "shisa-v2-qwen2.5-7b.i1-Q4_K_M.gguf"
        self.model_name = self.active_model_filename
        return self.active_model_role


def test_prepare_vision_image_resizes_standard_page_and_crops_tall_strip():
    # Standard wide page: resized to max_width=1024, JPEG encoded
    wide_img = Image.new("RGB", (1800, 2200), (220, 230, 240))
    b64_std = prepare_vision_image(wide_img)
    raw_std = base64.b64decode(b64_std)
    with Image.open(BytesIO(raw_std)) as decoded_std:
        assert decoded_std.format == "JPEG"
        assert decoded_std.width <= 1024
        assert decoded_std.height <= 2048

    # Tall webtoon strip (height > 2400): crops [min_y - 200, max_y + 200] band around chunk bubbles
    strip = Image.new("RGB", (800, 4000), (20, 20, 20))
    draw = ImageDraw.Draw(strip)
    # Paint distinctive red band around y=2000..2600 where chunk bubbles live
    draw.rectangle([0, 1800, 800, 2800], fill=(230, 30, 30))
    boxes = {
        0: Box(x1=100, y1=200, x2=300, y2=400),
        1: Box(x1=100, y1=2050, x2=400, y2=2250),
        2: Box(x1=100, y1=2400, x2=400, y2=2550),
    }
    b64_band = prepare_vision_image(strip, bubble_boxes=boxes, chunk_ids=[1, 2])
    raw_band = base64.b64decode(b64_band)
    with Image.open(BytesIO(raw_band)) as decoded_band:
        assert decoded_band.format == "JPEG"
        # Expected vertical span: (2550 + 200) - (2050 - 200) = 900px
        assert decoded_band.width == 800
        assert decoded_band.height == 900
        r, g, b = decoded_band.getpixel((400, 450))
        assert r > 180 and g < 80 and b < 80


@pytest.mark.asyncio
async def test_gemini_v1_interactions_payload_shape_and_steps_parsing(monkeypatch):
    seen_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), dict(request.headers), body))
        return httpx.Response(
            200,
            json=_make_v1_interaction_response('{"0": "Wait a second!", "1": "Are you okay?"}'),
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-gemini-key-12345")

    cfg = SimpleNamespace(
        gemini_models=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        gemini_use_vision=True,
        gemini_timeout_s=15.0,
    )
    gem = GeminiVisionTranslator(cfg=cfg)
    page_img = Image.new("RGB", (800, 1200), (245, 245, 245))

    translated, used_model = await gem.translate_chunk(
        [(0, "ちょっと待って！"), (1, "大丈夫？")],
        lang="ja",
        image=page_img,
        bubble_boxes={0: Box(x1=50, y1=50, x2=200, y2=150)},
    )

    assert used_model == "gemini-3.5-flash-lite"
    assert translated == {0: "Wait a second!", 1: "Are you okay?"}
    assert len(seen_requests) == 1

    url, headers, body = seen_requests[0]
    assert url == GEMINI_INTERACTIONS_URL
    assert headers["x-goog-api-key"] == "test-dummy-gemini-key-12345"
    assert body["model"] == "gemini-3.5-flash-lite"
    assert body["store"] is False
    assert body["generation_config"]["temperature"] == 0.3
    assert body["generation_config"]["thinking_level"] == "minimal"
    assert body["generation_config"]["max_output_tokens"] >= 256
    assert "visual context" in body["system_instruction"].lower()
    assert len(body["input"]) == 1
    assert body["input"][0]["type"] == "user_input"
    content = body["input"][0]["content"]
    assert len(content) == 2
    assert content[0]["type"] == "image"
    assert content[0]["mime_type"] == "image/jpeg"
    assert len(content[0]["data"]) > 20
    assert content[1]["type"] == "text"
    assert '"0": "ちょっと待って!"' in content[1]["text"]

    # Text-only omits image block
    seen_requests.clear()
    await gem.translate_chunk([(0, "ちょっと待って！")], lang="ja", image=page_img, use_vision=False)
    text_only_content = seen_requests[0][2]["input"][0]["content"]
    assert len(text_only_content) == 1
    assert text_only_content[0]["type"] == "text"


@pytest.mark.asyncio
async def test_gemini_503_circuit_breaker_and_error_classifications(monkeypatch):
    attempted_models: list[str] = []

    def handler_503_then_ok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        attempted_models.append(model)
        if model == "gemini-3.5-flash-lite":
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        return httpx.Response(200, json=_make_v1_interaction_response('{"0": "Recovered!"}'))

    real_async_client = httpx.AsyncClient

    def install_handler(fn):
        transport = httpx.MockTransport(fn)
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda *a, **kw: real_async_client(*a, transport=transport, **kw),
        )

    install_handler(handler_503_then_ok)
    cfg = SimpleNamespace(
        gemini_models=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        gemini_use_vision=False,
    )
    gem = GeminiVisionTranslator(cfg=cfg, api_key="test-dummy-key-99999", model_breaker_s=120.0)
    out1, m1 = await gem.translate_chunk([(0, "テスト")], lang="ja")
    assert out1 == {0: "Recovered!"}
    assert m1 == "gemini-3.1-flash-lite"
    assert attempted_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

    # Second call skips 503'd model immediately thanks to 120s breaker!
    attempted_models.clear()
    out2, m2 = await gem.translate_chunk([(0, "テスト")], lang="ja")
    assert out2 == {0: "Recovered!"}
    assert m2 == "gemini-3.1-flash-lite"
    assert attempted_models == ["gemini-3.1-flash-lite"]

    # All 429 -> GeminiRateLimitError
    install_handler(lambda req: httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}}))
    gem_429 = GeminiVisionTranslator(cfg=cfg, api_key="test-dummy-key-99999")
    with pytest.raises(GeminiRateLimitError):
        await gem_429.translate_chunk([(0, "テスト")], lang="ja")

    # HTTP 400 safety -> GeminiBlockedError
    install_handler(lambda req: httpx.Response(400, json={"error": {"message": "PROHIBITED_CONTENT safety block"}}))
    gem_blk = GeminiVisionTranslator(cfg=cfg, api_key="test-dummy-key-99999")
    with pytest.raises(GeminiBlockedError):
        await gem_blk.translate_chunk([(0, "テスト")], lang="ja")

    # HTTP 200 status=failed with empty steps -> GeminiBlockedError
    install_handler(lambda req: httpx.Response(200, json={"status": "failed", "steps": []}))
    with pytest.raises(GeminiBlockedError):
        await gem_blk.translate_chunk([(0, "テスト")], lang="ja")

    # HTTP 200 refusal text -> GeminiBlockedError
    install_handler(
        lambda req: httpx.Response(
            200,
            json=_make_v1_interaction_response("I'm sorry, I cannot translate explicit content."),
        )
    )
    with pytest.raises(GeminiBlockedError):
        await gem_blk.translate_chunk([(0, "挿れたい")], lang="ja")

    # Network error redacts API key
    def handler_boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("failed with key test-dummy-key-99999")

    install_handler(handler_boom)
    gem_err = GeminiVisionTranslator(cfg=cfg, api_key="test-dummy-key-99999")
    with pytest.raises(GeminiUnavailableError) as exc_info:
        await gem_err.translate_chunk([(0, "テスト")], lang="ja")
    assert "test-dummy-key-99999" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_dynamic_hybrid_blocked_shifts_only_blocked_chunk_without_cooldown():
    memory = ChapterMemoryStore()
    llama_mgr = _FakeLlamaManager()
    gem_calls: list[list[int]] = []
    local_calls: list[list[int]] = []
    providers: list[str] = []

    class _FakeGemini:
        def is_configured(self) -> bool:
            return True

        def _active_models(self) -> list[str]:
            return ["gemini-3.5-flash-lite"]

        async def translate_chunk(self, bubbles, lang, **kwargs):
            ids = [bid for bid, _ in bubbles]
            gem_calls.append(ids)
            # Block only explicit bubble chunk
            if any("挿れたい" in txt for _, txt in bubbles):
                raise GeminiBlockedError("safety block on explicit panel")
            return {bid: f"Gemini line {bid}." for bid, _ in bubbles}, "gemini-3.5-flash-lite"

    async def fake_local_llm(messages):
        user_msg = messages[1]["content"]
        in_map = json.loads(user_msg[user_msg.rfind("{") :])
        local_calls.append([int(k) for k in in_map])
        return json.dumps({k: f"Local uncensored {k}!" for k in in_map})

    cfg = SimpleNamespace(
        translation_mode="hybrid",
        gemini_chunk_size=2,
        llm_chunk_size=2,
        gemini_cooldown_s=60.0,
        use_story_context=True,
        max_context_pairs=6,
    )
    tr = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        llm_caller=fake_local_llm,
        cfg=cfg,
        llama_mgr=llama_mgr,
        gemini_translator=_FakeGemini(),  # type: ignore[arg-type]
    )

    # Page 1: chunk 0 normal (Gemini), chunk 1 explicit (blocked -> Local), chunk 2 normal (Gemini!)
    out1 = await tr.translate_page(
        [
            (0, "おはよう"),
            (1, "元気？"),
            (2, "挿れたい"),
            (3, "もっと奥まで"),
            (4, "また明日ね"),
        ],
        lang="ja",
        chapter_id="ch-hyb",
        on_provider=lambda p: providers.append(p),
    )
    assert out1 == {
        0: "Gemini line 0.",
        1: "Gemini line 1.",
        2: "Local uncensored 2!",
        3: "Local uncensored 3!",
        4: "Gemini line 4.",
    }
    assert tr.last_provider == "hybrid"
    assert tr._gemini_cooldown_until == 0.0
    assert gem_calls == [[0, 1], [2, 3], [4]]
    assert local_calls == [[2, 3]]
    assert llama_mgr.calls == [("ja", False)]
    assert "gemini:gemini-3.5-flash-lite" in providers
    assert "local:ja" in providers

    # Page 2 (non-explicit): IMMEDIATELY uses Gemini again (zero cooldown!)
    gem_calls.clear()
    local_calls.clear()
    out2 = await tr.translate_page([(0, "いい天気だね")], lang="ja", chapter_id="ch-hyb")
    assert out2 == {0: "Gemini line 0."}
    assert tr.last_provider == "gemini:gemini-3.5-flash-lite"
    assert gem_calls == [[0]]
    assert local_calls == []


@pytest.mark.asyncio
async def test_dynamic_hybrid_rate_limit_sets_cooldown_and_recovers_after_expiry():
    memory = ChapterMemoryStore()
    llama_mgr = _FakeLlamaManager()
    gem_attempts = 0

    class _RateLimitingGemini:
        def __init__(self) -> None:
            self.fail_429 = True

        def is_configured(self) -> bool:
            return True

        def _active_models(self) -> list[str]:
            return ["gemini-3.5-flash-lite"]

        async def translate_chunk(self, bubbles, lang, **kwargs):
            nonlocal gem_attempts
            gem_attempts += 1
            if self.fail_429:
                raise GeminiRateLimitError("HTTP 429 across all models")
            return {bid: f"Cloud back {bid}!" for bid, _ in bubbles}, "gemini-3.5-flash-lite"

    async def fake_local_llm(messages):
        user_msg = messages[1]["content"]
        in_map = json.loads(user_msg[user_msg.rfind("{") :])
        return json.dumps({k: f"Local fallback {k}!" for k in in_map})

    gem = _RateLimitingGemini()
    cfg = SimpleNamespace(
        translation_mode="hybrid",
        gemini_chunk_size=2,
        llm_chunk_size=2,
        gemini_cooldown_s=60.0,
    )
    tr = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        llm_caller=fake_local_llm,
        cfg=cfg,
        llama_mgr=llama_mgr,
        gemini_translator=gem,  # type: ignore[arg-type]
    )

    # Page 1: hits 429 on chunk 0 -> shifts chunk 0 AND chunk 1 to local without re-hitting Gemini!
    out1 = await tr.translate_page(
        [(0, "あ"), (1, "い"), (2, "う")],
        lang="ja",
        chapter_id="ch-429",
    )
    assert out1 == {0: "Local fallback 0!", 1: "Local fallback 1!", 2: "Local fallback 2!"}
    assert gem_attempts == 1
    assert tr._gemini_cooldown_until > time.monotonic()
    assert tr.last_provider == "local:ja"

    # Page 2 while in cooldown: skips Gemini completely
    out2 = await tr.translate_page([(0, "え")], lang="ja", chapter_id="ch-429")
    assert out2 == {0: "Local fallback 0!"}
    assert gem_attempts == 1

    # Cooldown expires -> Page 3 uses Gemini again!
    gem.fail_429 = False
    tr._gemini_cooldown_until = time.monotonic() - 1.0
    out3 = await tr.translate_page([(0, "お")], lang="ja", chapter_id="ch-429")
    assert out3 == {0: "Cloud back 0!"}
    assert gem_attempts == 2
    assert tr.last_provider == "gemini:gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_shisa_to_ja_uncensored_double_safety_net_on_refusal():
    memory = ChapterMemoryStore()
    llama_mgr = _FakeLlamaManager()
    providers: list[str] = []

    async def role_aware_local_llm(messages):
        user_msg = messages[1]["content"]
        in_map = json.loads(user_msg[user_msg.rfind("{") :])
        if llama_mgr.active_model_role == "ja":
            # Shisa translates normal line 0 but refuses explicit line 1!
            out = {}
            for k in in_map:
                if k == "0":
                    out[k] = "Wait a second!"
                else:
                    out[k] = "I'm sorry, I cannot translate sexually explicit content."
            return json.dumps(out)
        # Qwen2.5-7B-abliterated (ja_uncensored) translates everything faithfully!
        return json.dumps({k: "I want to put it in." for k in in_map})

    cfg = SimpleNamespace(translation_mode="local", llm_chunk_size=12)
    tr = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        llm_caller=role_aware_local_llm,
        cfg=cfg,
        llama_mgr=llama_mgr,
    )

    out = await tr.translate_page(
        [(0, "ちょっと待って！"), (1, "挿れたい")],
        lang="ja",
        chapter_id="ch-nsfw",
        on_provider=lambda p: providers.append(p),
    )

    assert out == {0: "Wait a second!", 1: "I want to put it in."}
    assert llama_mgr.calls == [("ja", False), ("ja", True)]
    assert providers == ["local:ja", "local:ja_uncensored"]
    assert tr.last_provider == "local:ja_uncensored"


@pytest.mark.asyncio
async def test_korean_routing_to_exaone_and_korean_romaji_guard():
    memory = ChapterMemoryStore()
    llama_mgr = _FakeLlamaManager()
    captured_messages: list[list[dict[str, str]]] = []

    async def fake_exaone(messages):
        captured_messages.append(messages)
        return json.dumps(
            {
                "0": "Hold on, Seojun...",
                "1": "Are you crazy?! We can't do this here!",
                "2": "No way, haha!",
            }
        )

    cfg = SimpleNamespace(translation_mode="local", llm_chunk_size=12)
    tr = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        llm_caller=fake_exaone,
        cfg=cfg,
        llama_mgr=llama_mgr,
    )

    out = await tr.translate_page(
        [
            (0, "서준 오빠, 잠깐만..."),
            (1, "미쳤어?! 여기서 이러면 안 돼!"),
            (2, "말도 안 돼ㅋㅋ"),
        ],
        lang="ko",
        chapter_id="ch-ko",
    )

    assert llama_mgr.calls == [("ko", False)]
    assert tr.last_provider == "local:ko"
    assert tr._is_qwen3_model() is False
    assert out[0] == "Hold on, Seojun..."
    assert "ㅋㅋ" in captured_messages[0][0]["content"]
    assert "오빠" in captured_messages[0][0]["content"]

    # Korean romanization caught; Korean character names preserved!
    for orig, bad in [
        ("잠깐만 기다려", "Jamkkanman gidaryeo"),
        ("여긴 싫어", "Yeogin silheo"),
        ("그만해 제발", "Geumanhae jebal"),
        ("나도 좋아해", "Nado johahae"),
    ]:
        assert looks_like_romaji(orig, bad) is True
        assert is_valid_english_translation(orig, bad) is False

    for orig, good in [
        ("민지야!", "Minji!"),
        ("지원아, 잠깐만!", "Wait, Jiwon!"),
        ("서준...?", "Seojun...?"),
        ("민지한테 말해.", "Tell Minji."),
    ]:
        assert looks_like_romaji(orig, good) is False
        assert is_valid_english_translation(orig, good) is True

    names = extract_character_names(
        [("민지야!", "Minji!"), ("지원아, 잠깐만!", "Wait, Jiwon!"), ("서준...?", "Seojun...?")]
    )
    assert "Minji" in names
    assert "Jiwon" in names
    assert "Seojun" in names


@pytest.mark.asyncio
async def test_shared_sliding_context_across_gemini_local_gemini_switches():
    memory = ChapterMemoryStore()
    llama_mgr = _FakeLlamaManager()
    gem_seen_contexts: list[tuple[list[tuple[str, str]], list[str] | None]] = []
    local_seen_prompts: list[str] = []

    class _ContextTrackingGemini:
        def is_configured(self) -> bool:
            return True

        def _active_models(self) -> list[str]:
            return ["gemini-3.5-flash-lite"]

        async def translate_chunk(self, bubbles, lang, **kwargs):
            gem_seen_contexts.append((list(kwargs.get("context") or []), kwargs.get("known_names")))
            if any("挿れたい" in txt for _, txt in bubbles):
                raise GeminiBlockedError("blocked explicit chunk")
            responses = {
                0: "Masaki...!!",
                1: "...I love you.",
                4: "Wait for me, Masaki!",
            }
            return {bid: responses[bid] for bid, _ in bubbles}, "gemini-3.5-flash-lite"

    async def local_tracking_llm(messages):
        local_seen_prompts.append(messages[1]["content"])
        return json.dumps({"2": "I want to hold you close.", "3": "Me too, Masaki."})

    cfg = SimpleNamespace(
        translation_mode="hybrid",
        gemini_chunk_size=2,
        llm_chunk_size=2,
        use_story_context=True,
        max_context_pairs=6,
    )
    tr = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        llm_caller=local_tracking_llm,
        cfg=cfg,
        llama_mgr=llama_mgr,
        gemini_translator=_ContextTrackingGemini(),  # type: ignore[arg-type]
    )

    out = await tr.translate_page(
        [
            (0, "まさき．．．！！"),
            (1, "．．．すき"),
            (2, "挿れたい"),
            (3, "俺も、将暉"),
            (4, "待って、将暉！"),
        ],
        lang="ja",
        chapter_id="ch-ctx",
    )

    assert out[0] == "Masaki...!!"
    assert out[2] == "I want to hold you close."
    assert out[4] == "Wait for me, Masaki!"

    # Chunk 1 (Local fallback) saw Gemini Chunk 0's pairs AND Established Character Name "Masaki"!
    assert len(local_seen_prompts) == 1
    assert "Masaki...!!" in local_seen_prompts[0]
    assert "...I love you." in local_seen_prompts[0]
    assert "Masaki" in local_seen_prompts[0]

    # Chunk 2 (back on Gemini) saw Local Chunk 1's pairs AND "Masaki" in known_names!
    chunk2_ctx, chunk2_names = gem_seen_contexts[2]
    assert ("挿れたい", "I want to hold you close.") in chunk2_ctx
    assert ("俺も、将暉", "Me too, Masaki.") in chunk2_ctx
    assert chunk2_names is not None and "Masaki" in chunk2_names


@pytest.mark.asyncio
async def test_gemini_only_mode_retries_text_only_once_on_block():
    memory = ChapterMemoryStore()
    llama_mgr = _FakeLlamaManager()
    vision_flags: list[bool | None] = []

    class _BlockVisionAllowTextGemini:
        def is_configured(self) -> bool:
            return True

        def _active_models(self) -> list[str]:
            return ["gemini-3.5-flash-lite"]

        async def translate_chunk(self, bubbles, lang, **kwargs):
            vision_flags.append(kwargs.get("use_vision"))
            if kwargs.get("image") is not None:
                raise GeminiBlockedError("image blocked")
            return {bid: "Text-only succeeded!" for bid, _ in bubbles}, "gemini-3.5-flash-lite"

    cfg = SimpleNamespace(translation_mode="gemini", gemini_chunk_size=20)
    tr = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        cfg=cfg,
        llama_mgr=llama_mgr,
        gemini_translator=_BlockVisionAllowTextGemini(),  # type: ignore[arg-type]
    )
    out = await tr.translate_page(
        [(0, "テスト")],
        lang="ja",
        chapter_id="ch-gem-only",
        image=Image.new("RGB", (400, 600), (255, 255, 255)),
    )
    assert out == {0: "Text-only succeeded!"}
    assert vision_flags == [None, False]
    assert llama_mgr.calls == []


@pytest.mark.asyncio
async def test_pipeline_lazy_llm_startup_cache_mode_isolation_and_provider_events(tmp_path: Path):
    assert CACHE_KEY_VERSION == "v7-strict-en"
    memory = ChapterMemoryStore()
    cache = TranslationCache(tmp_path / "translations.db", max_entries=50)

    ensure_llm_calls = 0

    async def fake_ensure_llm_ready() -> None:
        nonlocal ensure_llm_calls
        ensure_llm_calls += 1

    class _Detector:
        def detect(self, image: Image.Image):
            return [RawDetection(Box(x1=360, y1=60, x2=540, y2=220), "bubble", 0.95)]

    class _Ocr:
        def read_page_bubbles(self, crops, lang_hint="auto", aspect_ratio=1.0):
            return "ja", ["藍星……？"]

    class _FakeGemini:
        def is_configured(self) -> bool:
            return True

        def _active_models(self) -> list[str]:
            return ["gemini-3.5-flash-lite"]

        async def translate_chunk(self, bubbles, lang, **kwargs):
            assert kwargs.get("image") is not None
            assert kwargs.get("bubble_boxes") is not None
            return {bid: "Ranshin...? (Gemini)" for bid, _ in bubbles}, "gemini-3.5-flash-lite"

    async def fake_local(messages):
        return '{"0": "Ranshin...? (Local)"}'

    cfg = SimpleNamespace(translation_mode="hybrid", gemini_chunk_size=20, llm_chunk_size=12)
    translator = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        llm_caller=fake_local,
        cfg=cfg,
        gemini_translator=_FakeGemini(),  # type: ignore[arg-type]
    )
    pipeline = TranslationPipeline(
        detector=_Detector(),
        ocr=_Ocr(),
        translator=translator,
        memory=memory,
        cache=cache,
        ensure_llm_ready=fake_ensure_llm_ready,
        cfg=cfg,
    )
    await pipeline.start()

    img_bytes = _make_sample_png_bytes()

    # 1. Hybrid mode with Gemini key -> ensure_llm_ready NOT called upfront!
    events = [
        ev
        async for ev in pipeline.translate_image_stream(
            img_bytes, lang="ja", chapter_id="ch-pipe", translation_mode="hybrid"
        )
    ]
    assert ensure_llm_calls == 0
    translate_statuses = [e for e in events if e["type"] == "status" and e["stage"] == "translate"]
    assert translate_statuses == [
        {"type": "status", "stage": "translate", "provider": "gemini:gemini-3.5-flash-lite"}
    ]
    done_resp = events[-1]["response"]
    assert done_resp["provider"] == "gemini:gemini-3.5-flash-lite"
    assert done_resp["bubbles"][0]["translated"] == "Ranshin...? (Gemini)"

    # 2. Local override on same image -> distinct cache key (cache miss) AND calls ensure_llm_ready!
    local_resp = await pipeline.translate_image(
        img_bytes, lang="ja", chapter_id="ch-pipe", translation_mode="local"
    )
    assert ensure_llm_calls == 1
    assert local_resp.cached is False
    assert local_resp.provider == "local:ja"
    assert local_resp.bubbles[0].translated == "Ranshin...? (Local)"

    # 3. Hybrid request hits Hybrid cache (not Local cache!)
    hybrid_cached = await pipeline.translate_image(
        img_bytes, lang="ja", chapter_id="ch-pipe", translation_mode="hybrid"
    )
    assert hybrid_cached.cached is True
    assert hybrid_cached.bubbles[0].translated == "Ranshin...? (Gemini)"

    await pipeline.stop()


@pytest.mark.asyncio
async def test_dynamic_hybrid_partial_chunk_refusal_shifts_only_missing_bubble_to_local():
    memory = ChapterMemoryStore()
    llama_mgr = _FakeLlamaManager()
    local_seen_ids: list[list[int]] = []

    class _PartialGemini:
        def is_configured(self) -> bool:
            return True

        def _active_models(self) -> list[str]:
            return ["gemini-3.5-flash-lite"]

        async def translate_chunk(self, bubbles, lang, **kwargs):
            # Translates normal bubbles 0 and 1, omits explicit bubble 2
            return {0: "Wait a second!", 1: "Are you sure?"}, "gemini-3.5-flash-lite"

    async def fake_local(messages):
        user_msg = messages[1]["content"]
        in_map = json.loads(user_msg[user_msg.rfind("{") :])
        local_seen_ids.append([int(k) for k in in_map])
        return json.dumps({k: "I want to put it in." for k in in_map})

    cfg = SimpleNamespace(translation_mode="hybrid", gemini_chunk_size=20, llm_chunk_size=12)
    tr = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        llm_caller=fake_local,
        cfg=cfg,
        llama_mgr=llama_mgr,
        gemini_translator=_PartialGemini(),  # type: ignore[arg-type]
    )
    out = await tr.translate_page(
        [(0, "ちょっと待って！"), (1, "本当に？"), (2, "挿れたい")],
        lang="ja",
        chapter_id="ch-partial",
    )
    assert out == {0: "Wait a second!", 1: "Are you sure?", 2: "I want to put it in."}
    assert local_seen_ids == [[2]]
    assert tr.last_provider == "hybrid"
    assert llama_mgr.calls == [("ja", False)]


@pytest.mark.asyncio
async def test_gemini_prompts_mandate_strict_english_only_and_reject_spanish_output(monkeypatch):
    for lang_code in ("ja", "ko"):
        sys_inst = GeminiVisionTranslator.build_system_instruction(lang_code)
        assert "strictly english only" in sys_inst.lower()
        assert "spanish" in sys_inst.lower()
        assert "always translate it into natural english" in sys_inst.lower()

    user_prompt = GeminiVisionTranslator.build_user_prompt([(0, "잠깐만!")])
    assert "strictly english only" in user_prompt.lower()
    assert "spanish" in user_prompt.lower()

    # Gemini returning Spanish-only bubbles is rejected by validator -> GeminiBlockedError
    real_async_client = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json=_make_v1_interaction_response('{"0": "¡Gracias! Pero no me digas eso."}'),
        )
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, transport=transport, **kw),
    )

    cfg = SimpleNamespace(gemini_models=["gemini-3.5-flash-lite"], gemini_use_vision=False)
    gem = GeminiVisionTranslator(cfg=cfg, api_key="test-dummy-key-99999")
    with pytest.raises(GeminiBlockedError):
        await gem.translate_chunk([(0, "고마워! 하지만 그러지 마.")], lang="ko")


def test_prepare_vision_image_draws_set_of_mark_badges_and_respects_annotate_flag():
    # White canvas so #E11D48 (crimson) badges are unmistakable
    page = Image.new("RGB", (600, 800), (255, 255, 255))
    boxes = {
        0: Box(x1=60, y1=80, x2=240, y2=200),
        1: Box(x1=320, y1=300, x2=520, y2=440),
        2: Box(x1=585, y1=785, x2=599, y2=799),  # near bottom-right corner to verify clamping
    }

    # Only chunk_ids=[0, 2] should receive badges; box 1 stays untouched white
    b64_annotated = prepare_vision_image(page, bubble_boxes=boxes, chunk_ids=[0, 2], annotate_boxes=True)
    with Image.open(BytesIO(base64.b64decode(b64_annotated))) as img:
        assert img.size == (600, 800)
        # Box 0 top-left region has crimson (#E11D48 -> high R, low G, low/mid B) pixels
        box0_region = [img.getpixel((x, y)) for x in range(60, 84) for y in range(80, 100)]
        assert any(r > 180 and g < 70 and b < 110 for r, g, b in box0_region)
        # Box 1 top-left was NOT in chunk_ids -> stays pure white
        box1_region = [img.getpixel((x, y)) for x in range(320, 344) for y in range(300, 320)]
        assert all(r > 240 and g > 240 and b > 240 for r, g, b in box1_region)
        # Box 2 clamped inside bottom-right corner has crimson pixels
        box2_region = [img.getpixel((x, y)) for x in range(570, 600) for y in range(775, 800)]
        assert any(r > 180 and g < 70 and b < 110 for r, g, b in box2_region)

    # annotate_boxes=False draws zero badges
    b64_plain = prepare_vision_image(page, bubble_boxes=boxes, chunk_ids=[0, 1, 2], annotate_boxes=False)
    with Image.open(BytesIO(base64.b64decode(b64_plain))) as plain_img:
        box0_plain = [plain_img.getpixel((x, y)) for x in range(60, 84) for y in range(80, 100)]
        assert all(r > 240 and g > 240 and b > 240 for r, g, b in box0_plain)

    # chunk_ids=None annotates all bubble_boxes keys and scales coordinates on wide pages
    wide_page = Image.new("RGB", (2048, 2048), (255, 255, 255))
    wide_boxes = {0: {"x1": 400, "y1": 600, "x2": 800, "y2": 900}}
    b64_wide = prepare_vision_image(wide_page, bubble_boxes=wide_boxes, chunk_ids=None, annotate_boxes=True)
    with Image.open(BytesIO(base64.b64decode(b64_wide))) as wide_img:
        assert wide_img.size == (1024, 1024)
        # Scaled top-left is (200, 300)
        scaled_region = [wide_img.getpixel((x, y)) for x in range(200, 224) for y in range(300, 320)]
        assert any(r > 180 and g < 70 and b < 110 for r, g, b in scaled_region)


@pytest.mark.asyncio
async def test_gemini_sse_incremental_streaming_json_fallback_and_errors(monkeypatch):
    import asyncio

    events_timeline: list[tuple[str, Any]] = []
    seen_requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class _ChunkedSseStream(httpx.AsyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        async def __aiter__(self):
            for idx, ch in enumerate(self._chunks):
                events_timeline.append(("yield", idx))
                yield ch
                await asyncio.sleep(0)

    sse_chunks = [
        (
            'data: {"event_type": "step.delta", "delta": {"type": "text", '
            '"text": "{\\"0\\": \\"Wait a second!\\", "}}\n\n'
        ).encode("utf-8"),
        (
            'data: {"event_type": "step.delta", "delta": {"type": "text", '
            '"text": "\\"1\\": \\"Are you okay?\\"}"}}\n\n'
        ).encode("utf-8"),
        b'data: {"event_type": "interaction.complete", "interaction": {"status": "completed"}}\n\n',
    ]

    real_async_client = httpx.AsyncClient

    def install_handler(fn):
        transport = httpx.MockTransport(fn)
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda *a, **kw: real_async_client(*a, transport=transport, **kw),
        )

    def sse_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), dict(request.headers), body))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_ChunkedSseStream(sse_chunks),
        )

    install_handler(sse_handler)
    cfg = SimpleNamespace(
        gemini_models=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
        gemini_use_vision=False,
        gemini_stream=True,
    )
    gem = GeminiVisionTranslator(cfg=cfg, api_key="test-dummy-key-99999")

    emitted: list[tuple[int, str, bool]] = []

    async def on_bubble(bid: int, text: str, final: bool) -> None:
        emitted.append((bid, text, final))
        events_timeline.append(("emit", bid))

    out, used_model = await gem.translate_chunk(
        [(0, "ちょっと待って！"), (1, "大丈夫？")],
        lang="ja",
        on_bubble=on_bubble,
    )
    assert used_model == "gemini-3.5-flash-lite"
    assert out == {0: "Wait a second!", 1: "Are you okay?"}
    assert emitted == [(0, "Wait a second!", False), (1, "Are you okay?", False)]
    # Bubble 0 MUST have been emitted BEFORE SSE chunk 1 was yielded!
    assert events_timeline.index(("emit", 0)) < events_timeline.index(("yield", 1))
    assert seen_requests[0][0] == f"{GEMINI_INTERACTIONS_URL}?alt=sse"
    assert seen_requests[0][1].get("accept") == "text/event-stream"
    assert seen_requests[0][2]["stream"] is True

    # Plain application/json 200 fallback when streaming is requested
    install_handler(
        lambda req: httpx.Response(
            200,
            json=_make_v1_interaction_response('{"0": "Plain JSON fallback!"}'),
        )
    )
    emitted.clear()
    out_json, _ = await gem.translate_chunk([(0, "テスト")], lang="ja", on_bubble=on_bubble)
    assert out_json == {0: "Plain JSON fallback!"}
    assert emitted == [(0, "Plain JSON fallback!", False)]

    # 503 circuit-breaker failover on SSE stream -> switches cleanly to second model
    attempted: list[str] = []

    def handler_503_then_sse(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        attempted.append(body["model"])
        if body["model"] == "gemini-3.5-flash-lite":
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        sse_ok = 'data: {"type": "step.delta", "delta": {"type": "text", "text": "{\\"0\\": \\"Recovered SSE!\\"}"}}\n\n'
        return httpx.Response(200, text=sse_ok, headers={"content-type": "text/event-stream"})

    install_handler(handler_503_then_sse)
    gem_cb = GeminiVisionTranslator(cfg=cfg, api_key="test-dummy-key-99999", model_breaker_s=120.0)
    emitted.clear()
    out_cb, m_cb = await gem_cb.translate_chunk([(0, "テスト")], lang="ja", on_bubble=on_bubble)
    assert out_cb == {0: "Recovered SSE!"}
    assert m_cb == "gemini-3.1-flash-lite"
    assert attempted == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert emitted == [(0, "Recovered SSE!", False)]

    # SSE interaction.failed with empty output -> GeminiBlockedError
    install_handler(
        lambda req: httpx.Response(
            200,
            text='data: {"event_type": "interaction.failed"}\n\n',
            headers={"content-type": "text/event-stream"},
        )
    )
    with pytest.raises(GeminiBlockedError):
        await gem.translate_chunk([(0, "テスト")], lang="ja", on_bubble=on_bubble)

    # SSE safety error payload -> GeminiBlockedError
    install_handler(
        lambda req: httpx.Response(
            200,
            text='data: {"event_type": "error", "error": {"message": "PROHIBITED_CONTENT safety block"}}\n\n',
            headers={"content-type": "text/event-stream"},
        )
    )
    with pytest.raises(GeminiBlockedError):
        await gem.translate_chunk([(0, "テスト")], lang="ja", on_bubble=on_bubble)

    # SSE HTTP 429 across all models -> GeminiRateLimitError
    install_handler(lambda req: httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}}))
    gem_429 = GeminiVisionTranslator(cfg=cfg, api_key="test-dummy-key-99999")
    with pytest.raises(GeminiRateLimitError):
        await gem_429.translate_chunk([(0, "テスト")], lang="ja", on_bubble=on_bubble)

    # gemini_stream=False uses unary URL while still invoking on_bubble
    unary_urls: list[str] = []

    def unary_capture_handler(request: httpx.Request) -> httpx.Response:
        unary_urls.append(str(request.url))
        return httpx.Response(200, json=_make_v1_interaction_response('{"0": "Unary ok!"}'))

    install_handler(unary_capture_handler)
    cfg_no_stream = SimpleNamespace(
        gemini_models=["gemini-3.5-flash-lite"],
        gemini_use_vision=False,
        gemini_stream=False,
    )
    gem_no_stream = GeminiVisionTranslator(cfg=cfg_no_stream, api_key="test-dummy-key-99999")
    emitted.clear()
    out_unary, _ = await gem_no_stream.translate_chunk([(0, "テスト")], lang="ja", on_bubble=on_bubble)
    assert out_unary == {0: "Unary ok!"}
    assert unary_urls == [GEMINI_INTERACTIONS_URL]
    assert emitted == [(0, "Unary ok!", False)]

    # Cancellation during SSE stream exits cleanly with ({}, "")
    cancel_ev = asyncio.Event()

    async def on_bubble_cancel(bid: int, text: str, final: bool) -> None:
        emitted.append((bid, text, final))
        cancel_ev.set()

    install_handler(sse_handler)
    emitted.clear()
    out_cancelled, model_cancelled = await gem.translate_chunk(
        [(0, "ちょっと待って！"), (1, "大丈夫？")],
        lang="ja",
        on_bubble=on_bubble_cancel,
        cancel_event=cancel_ev,
    )
    assert out_cancelled == {}
    assert model_cancelled == ""
    assert emitted == [(0, "Wait a second!", False)]


@pytest.mark.asyncio
async def test_translate_page_gemini_streaming_never_double_emits_and_forwards_honorifics():
    memory = ChapterMemoryStore()
    seen_honorifics: list[str] = []
    emitted: list[tuple[int, str, bool]] = []

    class _StreamingGemini:
        def is_configured(self) -> bool:
            return True

        def _active_models(self) -> list[str]:
            return ["gemini-3.5-flash-lite"]

        async def translate_chunk(self, bubbles, lang, *, jp_honorifics="keep", on_bubble=None, **kwargs):
            seen_honorifics.append(jp_honorifics)
            res = {0: "Wait, Tanaka!", 1: "Let's go!"}
            if on_bubble is not None:
                await on_bubble(0, res[0], False)
                await on_bubble(1, res[1], False)
            return res, "gemini-3.5-flash-lite"

    async def on_bubble(bid: int, text: str, final: bool) -> None:
        emitted.append((bid, text, final))

    cfg = SimpleNamespace(translation_mode="hybrid", gemini_chunk_size=10, jp_honorifics="keep")
    tr = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        cfg=cfg,
        gemini_translator=_StreamingGemini(),  # type: ignore[arg-type]
    )

    out = await tr.translate_page(
        [(0, "待って、田中さん！"), (1, "行こう！")],
        lang="ja",
        chapter_id="ch-stream-dedup",
        on_bubble=on_bubble,
        jp_honorifics="adapt",
    )
    assert out == {0: "Wait, Tanaka!", 1: "Let's go!"}
    assert seen_honorifics == ["adapt"]
    # Each bubble emitted EXACTLY once (never double-emitted after translate_chunk returns!)
    assert emitted == [(0, "Wait, Tanaka!", False), (1, "Let's go!", False)]

    # Also verify legacy mock without jp_honorifics / on_bubble kwargs works cleanly via _accepts_kwarg
    class _LegacyGemini:
        def is_configured(self) -> bool:
            return True

        def _active_models(self) -> list[str]:
            return ["gemini-3.5-flash-lite"]

        async def translate_chunk(
            self,
            bubbles,
            lang,
            *,
            glossary=None,
            context="",
            known_names=None,
            bubble_types=None,
            max_context_pairs=6,
            image=None,
            bubble_boxes=None,
            cancel_event=None,
        ):
            return {bid: f"Legacy {bid}" for bid, _ in bubbles}, "gemini-3.5-flash-lite"

    emitted.clear()
    tr_legacy = DialogueTranslator(
        "http://127.0.0.1:8766",
        ChapterMemoryStore(),
        cfg=cfg,
        gemini_translator=_LegacyGemini(),  # type: ignore[arg-type]
    )
    out_legacy = await tr_legacy.translate_page(
        [(0, "おはよう")],
        lang="ja",
        chapter_id="ch-legacy",
        on_bubble=on_bubble,
        jp_honorifics="adapt",
    )
    assert out_legacy == {0: "Legacy 0"}
    assert emitted == [(0, "Legacy 0", False)]


def test_jp_honorifics_keep_vs_adapt_in_gemini_and_local_prompts():
    gem_keep = GeminiVisionTranslator.build_system_instruction("ja", jp_honorifics="keep")
    gem_adapt = GeminiVisionTranslator.build_system_instruction("ja", jp_honorifics="adapt")
    assert gem_keep != gem_adapt
    assert "preserve japanese honorific suffixes" in gem_keep.lower()
    assert "adapt or remove japanese honorific suffixes" in gem_adapt.lower()
    for prompt in (gem_keep, gem_adapt):
        assert "[0]" in prompt and "[1]" in prompt
        assert "visual context" in prompt.lower()
        assert "strictly english only" in prompt.lower()
        assert "spanish" in prompt.lower()
        assert "always translate it into natural english" in prompt.lower()

    tr = DialogueTranslator("http://127.0.0.1:8766", ChapterMemoryStore())
    p_keep = tr._build_primary_messages([(0, "田中さん")], "ja", {}, [], jp_honorifics="keep")[0]["content"]
    p_adapt = tr._build_primary_messages([(0, "田中さん")], "ja", {}, [], jp_honorifics="adapt")[0]["content"]
    assert "preserve japanese honorific suffixes" in p_keep.lower()
    assert "adapt or remove japanese honorific suffixes" in p_adapt.lower()
    assert "romanize" not in p_keep.lower()
    assert "romanize" not in p_adapt.lower()

    r_keep = tr._build_retry_messages([(0, "田中さん")], "ja", {}, jp_honorifics="keep")[0]["content"]
    r_adapt = tr._build_retry_messages([(0, "田中さん")], "ja", {}, jp_honorifics="adapt")[0]["content"]
    assert "preserve japanese honorific suffixes" in r_keep.lower()
    assert "adapt or remove japanese honorific suffixes" in r_adapt.lower()
    assert "romanize" not in r_keep.lower()
    assert "romanize" not in r_adapt.lower()


@pytest.mark.asyncio
async def test_translate_single_bubble_across_all_modes_and_strict_english_guard():
    memory = ChapterMemoryStore()
    memory.set_glossary("ch-sb", {"藍星": "Ranshin"})
    llama_mgr = _FakeLlamaManager()
    gem_calls: list[dict[str, Any]] = []
    local_prompts: list[list[dict[str, str]]] = []

    class _MockGemini:
        def __init__(self) -> None:
            self.behavior = "ok"

        def is_configured(self) -> bool:
            return True

        def _active_models(self) -> list[str]:
            return ["gemini-3.5-flash-lite"]

        async def translate_chunk(self, bubbles, lang, **kwargs):
            gem_calls.append({"bubbles": bubbles, "lang": lang, **kwargs})
            if self.behavior == "block":
                raise GeminiBlockedError("safety block")
            if self.behavior == "block_vision_only":
                if kwargs.get("image") is not None:
                    raise GeminiBlockedError("vision blocked")
                return {0: "Gemini text-only retry!"}, "gemini-3.5-flash-lite"
            if self.behavior == "rate_limit":
                raise GeminiRateLimitError("429")
            if self.behavior == "spanish":
                return {0: "¡Hola amigo! No puedo ahora."}, "gemini-3.5-flash-lite"
            return {0: "Hold on, Ranshin-san!"}, "gemini-3.5-flash-lite"

    async def fake_local_llm(messages):
        local_prompts.append(messages)
        user_msg = messages[1]["content"]
        in_map = json.loads(user_msg[user_msg.rfind("{") :])
        orig_item = in_map.get("0", "")
        if llama_mgr.active_model_role == "ja" and "挿れたい" in orig_item:
            return '{"0": "I am sorry, I cannot translate sexually explicit content."}'
        if "スペイン語テスト" in orig_item:
            return '{"0": "¡Gracias! Pero no me digas eso."}'
        if llama_mgr.active_model_role == "ja_uncensored":
            return '{"0": "I want to put it in."}'
        return '{"0": "Local English line!"}'

    gem = _MockGemini()
    cfg = SimpleNamespace(translation_mode="hybrid", gemini_cooldown_s=60.0, jp_honorifics="keep")
    tr = DialogueTranslator(
        "http://127.0.0.1:8766",
        memory,
        llm_caller=fake_local_llm,
        cfg=cfg,
        llama_mgr=llama_mgr,
        gemini_translator=gem,  # type: ignore[arg-type]
    )

    # 1. mode="auto" (hybrid) uses Gemini first and forwards image/bubble_box/jp_honorifics/glossary
    sample_img = Image.new("RGB", (200, 200), (255, 255, 255))
    box = Box(x1=10, y1=10, x2=100, y2=80)
    text_auto, prov_auto = await tr.translate_single_bubble(
        "待って、藍星さん！",
        "ja",
        "ch-sb",
        mode="auto",
        jp_honorifics="keep",
        image=sample_img,
        bubble_box=box,
    )
    assert text_auto == "Hold on, Ranshin-san!"
    assert prov_auto == "gemini:gemini-3.5-flash-lite"
    assert gem_calls[-1]["jp_honorifics"] == "keep"
    assert gem_calls[-1]["image"] is sample_img
    assert gem_calls[-1]["bubble_boxes"] == {0: box}
    assert gem_calls[-1]["glossary"]["藍星"] == "Ranshin"

    # 2. mode="auto" on GeminiBlockedError shifts cleanly to local and escalates to ja_uncensored on Shisa refusal
    gem.behavior = "block"
    text_blk, prov_blk = await tr.translate_single_bubble("挿れたい", "ja", "ch-sb", mode="auto")
    assert text_blk == "I want to put it in."
    assert prov_blk == "local:ja_uncensored"
    assert tr._gemini_cooldown_until == 0.0  # blocked never triggers cooldown

    # 3. mode="local" skips Gemini completely and forwards jp_honorifics="adapt"
    gem_count_before = len(gem_calls)
    text_loc, prov_loc = await tr.translate_single_bubble(
        "田中さん、おはよう",
        "ja",
        "ch-sb",
        mode="local",
        jp_honorifics="adapt",
    )
    assert len(gem_calls) == gem_count_before
    assert text_loc == "Local English line!"
    assert prov_loc == "local:ja"
    assert "adapt or remove japanese honorific suffixes" in local_prompts[-1][0]["content"].lower()

    # 4. mode="local_uncensored" forces ja_uncensored directly without touching Gemini
    llama_mgr.calls.clear()
    text_unc, prov_unc = await tr.translate_single_bubble(
        "挿れたい",
        "ja",
        "ch-sb",
        mode="local_uncensored",
    )
    assert text_unc == "I want to put it in."
    assert prov_unc == "local:ja_uncensored"
    assert llama_mgr.calls == [("ja", True)]

    # 5. mode="gemini" retries text-only once when vision is blocked
    gem.behavior = "block_vision_only"
    text_gem, prov_gem = await tr.translate_single_bubble(
        "テスト",
        "ja",
        "ch-sb",
        mode="gemini",
        image=sample_img,
        bubble_box=box,
    )
    assert text_gem == "Gemini text-only retry!"
    assert prov_gem == "gemini:gemini-3.5-flash-lite"

    # 6. mode="auto" on GeminiRateLimitError sets cooldown and falls back to local
    gem.behavior = "rate_limit"
    text_rl, prov_rl = await tr.translate_single_bubble("おはよう", "ja", "ch-sb", mode="auto")
    assert text_rl == "Local English line!"
    assert prov_rl == "local:ja"
    assert tr._gemini_cooldown_until > time.monotonic()

    # 7. Strict English guard rejects Spanish output in both gemini and local modes
    gem.behavior = "spanish"
    text_bad_gem, _ = await tr.translate_single_bubble("テスト", "ja", "ch-sb", mode="gemini")
    assert text_bad_gem == ""

    text_bad_loc, _ = await tr.translate_single_bubble("スペイン語テスト", "ja", "ch-sb", mode="local")
    assert text_bad_loc == ""

    # 8. Empty input returns ("", "")
    assert await tr.translate_single_bubble("   ", "ja", "ch-sb") == ("", "")
