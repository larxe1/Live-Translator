"""Unit tests for OCR preprocessing, meaningful dialogue filtering, and script routing."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from server import gpu_guard
from server.ocr.engine import (
    OcrEngine,
    _looks_like_ja_ocr_hallucination,
    classify_script,
    is_meaningful_dialogue,
    preprocess_crop_for_ocr,
)


def test_dark_bubble_crop_is_inverted_for_ocr():
    dark = Image.fromarray(np.full((64, 64, 3), 10, dtype=np.uint8))
    inverted = preprocess_crop_for_ocr(dark, is_dark=True)
    assert np.array(inverted).mean() > 235
    normal = preprocess_crop_for_ocr(dark, is_dark=False)
    assert np.array(normal).mean() < 20


def test_dark_bubble_with_white_glyphs_inverts_to_dark_ink_on_light_bg():
    arr = np.full((64, 64, 3), 15, dtype=np.uint8)
    arr[20:44, 24:40] = 240
    inverted = np.asarray(preprocess_crop_for_ocr(Image.fromarray(arr), is_dark=True))
    assert inverted[5, 5].mean() > 230
    assert inverted[32, 32].mean() < 30


def test_meaningful_dialogue_filters_punctuation_and_keeps_short_screams():
    assert is_meaningful_dialogue("ぎ") is True
    assert is_meaningful_dialogue("蟲") is True
    assert is_meaningful_dialogue("뭐?!") is True
    assert is_meaningful_dialogue("42") is True
    assert is_meaningful_dialogue("...") is False
    assert is_meaningful_dialogue("！？") is False
    assert is_meaningful_dialogue("——") is False
    assert is_meaningful_dialogue("   ") is False
    assert is_meaningful_dialogue("") is False


def test_classify_script_distinguishes_japanese_and_korean():
    assert classify_script(["今！助けます！", "蜈蚣が！"], aspect_ratio=0.7) == "ja"
    assert classify_script(["지금 바로 구해줄게!", "지네야!"], aspect_ratio=0.15) == "ko"
    # Tiebreaker on empty/ambiguous text supports both h/w (>2.2) and w/h (<0.45) tall strips
    assert classify_script(["..."], aspect_ratio=4.75) == "ko"
    assert classify_script(["..."], aspect_ratio=0.21) == "ko"
    assert classify_script(["..."], aspect_ratio=1.4) == "ja"


def test_ocr_engine_auto_probing_routes_tall_korean_strip_and_switches_when_needed():
    engine = OcrEngine(device="cpu")

    class FakeKoReader:
        def __init__(self) -> None:
            self.calls = 0

        def readtext(self, arr, detail=1, paragraph=False):
            self.calls += 1
            return [([[0, 0], [50, 0], [50, 20], [0, 20]], "지금 바로 구해줄게!", 0.98)]

    ja_calls = {"count": 0}

    def fake_ja(img: Image.Image) -> str:
        ja_calls["count"] += 1
        return "..."  # No Japanese glyphs when fed non-Japanese test crop

    fake_ko = FakeKoReader()
    engine._ja_ocr = fake_ja
    engine._ko_ocr = fake_ko

    crops = [
        (Image.new("RGB", (200, 120), (255, 255, 255)), False),
        (Image.new("RGB", (80, 60), (20, 20, 20)), True),
        (Image.new("RGB", (180, 100), (255, 255, 255)), False),
    ]

    # Tall aspect ratio (h/w = 4.75) probes Korean first without ever invoking Japanese OCR
    lang, texts = engine.read_page_bubbles(crops, lang_hint="auto", aspect_ratio=4.75)
    assert lang == "ko"
    assert len(texts) == 3
    assert all("구해줄게" in t for t in texts)
    assert ja_calls["count"] == 0

    # Standard page aspect ratio (1.4) probes Japanese first, sees zero Japanese chars, switches to Korean
    lang2, texts2 = engine.read_page_bubbles(crops, lang_hint="auto", aspect_ratio=1.4)
    assert lang2 == "ko"
    assert len(texts2) == 3
    assert ja_calls["count"] == 2  # probed only the 2 largest crops before switching


def test_load_ja_converts_model_to_fp16_on_cuda_and_preserves_offline_fallback(monkeypatch):
    class FakeTensor:
        def __init__(self, dtype: str = "fp32") -> None:
            self.dtype = dtype

        def half(self) -> FakeTensor:
            return FakeTensor("fp16")

    class FakeModel:
        def __init__(self) -> None:
            self.dtype = "fp32"

        def half(self) -> FakeModel:
            self.dtype = "fp16"
            return self

        def float(self) -> FakeModel:
            self.dtype = "fp32"
            return self

    attempts: list[tuple[bool, str | None]] = []

    class FakeMangaOcr:
        def __init__(self, force_cpu: bool = False) -> None:
            attempts.append((force_cpu, os.environ.get("HF_HUB_OFFLINE")))
            if len(attempts) == 1:
                raise OSError("missing offline snapshot")
            self.model = FakeModel()
            self.last_input_dtype: str | None = None

        def _preprocess(self, img: Image.Image) -> FakeTensor:
            return FakeTensor("fp32")

        def __call__(self, img: Image.Image) -> str:
            t = self._preprocess(img)
            self.last_input_dtype = t.dtype
            return "テスト"

    seen_thresholds: list[int] = []

    def fake_headroom(min_free_mb: int) -> bool:
        seen_thresholds.append(min_free_mb)
        return True

    monkeypatch.setitem(sys.modules, "manga_ocr", SimpleNamespace(MangaOcr=FakeMangaOcr))
    monkeypatch.setattr(gpu_guard, "has_safe_vram_headroom", fake_headroom)

    engine = OcrEngine(device="cuda")
    assert engine.min_free_vram_mb == 650
    engine.load_ja()

    assert seen_thresholds == [650]
    assert attempts == [(False, "1"), (False, None)]
    assert engine._ja_fp16 is True
    assert engine._ja_ocr.model.dtype == "fp16"
    assert engine._ja_ocr.last_input_dtype == "fp16"


def test_load_ja_falls_back_to_fp32_when_fp16_fails(monkeypatch):
    class BrokenHalfModel:
        def __init__(self) -> None:
            self.dtype = "fp32"

        def half(self) -> BrokenHalfModel:
            self.dtype = "fp16"
            raise RuntimeError("half unsupported")

        def float(self) -> BrokenHalfModel:
            self.dtype = "fp32"
            return self

    class FakeMangaOcr:
        def __init__(self, force_cpu: bool = False) -> None:
            self.force_cpu = force_cpu
            self.model = BrokenHalfModel()

        def _preprocess(self, img: Image.Image) -> str:
            return "fp32"

        def __call__(self, img: Image.Image) -> str:
            return "ok"

    monkeypatch.setitem(sys.modules, "manga_ocr", SimpleNamespace(MangaOcr=FakeMangaOcr))
    monkeypatch.setattr(gpu_guard, "has_safe_vram_headroom", lambda min_free_mb: True)

    engine = OcrEngine(device="cuda")
    engine.load_ja()

    assert engine._ja_fp16 is False
    assert engine._ja_ocr.model.dtype == "fp32"


def test_load_ja_uses_cpu_when_vram_headroom_insufficient(monkeypatch):
    seen: list[bool] = []
    seen_thresholds: list[int] = []

    def fake_headroom(min_free_mb: int) -> bool:
        seen_thresholds.append(min_free_mb)
        return False

    class FakeMangaOcr:
        def __init__(self, force_cpu: bool = False) -> None:
            seen.append(force_cpu)
            self.model = None

    monkeypatch.setitem(sys.modules, "manga_ocr", SimpleNamespace(MangaOcr=FakeMangaOcr))
    monkeypatch.setattr(gpu_guard, "has_safe_vram_headroom", fake_headroom)

    engine = OcrEngine(device="cuda")
    engine.load_ja()
    assert seen_thresholds == [650]
    assert seen == [True]
    assert engine._ja_fp16 is False


def test_ja_ocr_hallucination_detector_and_auto_switch_to_korean():
    # Classic manga-ocr hallucinations on Korean Hangul / non-Japanese images
    assert _looks_like_ja_ocr_hallucination(["２０１０年１０月１０日"]) is True
    assert _looks_like_ja_ocr_hallucination(["2018年５月"]) is True
    assert _looks_like_ja_ocr_hallucination(["10月10日"]) is True
    assert _looks_like_ja_ocr_hallucination(["Windows 98"]) is True
    assert _looks_like_ja_ocr_hallucination(["http://example.com"]) is True
    assert _looks_like_ja_ocr_hallucination(["ABC123あ"]) is True

    # Normal Japanese manga dialogue must NOT trigger hallucination check
    assert _looks_like_ja_ocr_hallucination(["今！助けます！", "蜈蚣が！"]) is False
    assert _looks_like_ja_ocr_hallucination(["ちょっと待って！"]) is False
    assert _looks_like_ja_ocr_hallucination(["..."]) is False
    assert _looks_like_ja_ocr_hallucination([]) is False

    # Normal-aspect (aspect_ratio <= 2.2) Korean manhwa slice where manga-ocr hallucinates a Japanese date:
    # Auto MUST probe EasyOCR (ko) and switch to ko when Hangul is detected!
    engine = OcrEngine(device="cpu")

    class FakeKoReader:
        def __init__(self, output_text: str) -> None:
            self.output_text = output_text
            self.calls = 0

        def readtext(self, arr, detail=1, paragraph=False):
            self.calls += 1
            return [([[0, 0], [50, 0], [50, 20], [0, 20]], self.output_text, 0.96)]

    ja_calls = {"count": 0}

    def fake_ja_hallucinating(img: Image.Image) -> str:
        ja_calls["count"] += 1
        return "２０１０年１０月１０日"

    ko_reader = FakeKoReader("잠깐만 기다려!")
    engine._ja_ocr = fake_ja_hallucinating
    engine._ko_ocr = ko_reader

    crops = [
        (Image.new("RGB", (200, 120), (255, 255, 255)), False),
        (Image.new("RGB", (180, 100), (255, 255, 255)), False),
        (Image.new("RGB", (90, 70), (255, 255, 255)), False),
    ]

    lang, texts = engine.read_page_bubbles(crops, lang_hint="auto", aspect_ratio=1.4)
    assert lang == "ko"
    assert texts == ["잠깐만 기다려!", "잠깐만 기다려!", "잠깐만 기다려!"]
    assert ja_calls["count"] == 2
    assert ko_reader.calls == 3

    # Genuine Japanese page containing a date (EasyOCR finds 0 Hangul) MUST stay 'ja'
    engine_ja = OcrEngine(device="cpu")
    ko_empty = FakeKoReader("2024")
    engine_ja._ja_ocr = lambda img: "2024年、東京へ行く！"
    engine_ja._ko_ocr = ko_empty

    lang_ja, texts_ja = engine_ja.read_page_bubbles(crops[:2], lang_hint="auto", aspect_ratio=1.4)
    assert lang_ja == "ja"
    assert texts_ja == ["2024年、東京へ行く！", "2024年、東京へ行く！"]
    assert ko_empty.calls == 2


def test_load_ja_emits_progress_callbacks_and_restores_offline_module_flags(monkeypatch):
    hf_const = SimpleNamespace(HF_HUB_OFFLINE=False)
    tf_hub = SimpleNamespace(_is_offline_mode=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", hf_const)
    monkeypatch.setitem(sys.modules, "transformers.utils.hub", tf_hub)
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    observed_flags: list[tuple[str | None, str | None, bool, bool]] = []

    class FakeModel:
        def half(self):
            return self

        def float(self):
            return self

    class FakeMangaOcr:
        def __init__(self, force_cpu: bool = False) -> None:
            observed_flags.append(
                (
                    os.environ.get("HF_HUB_OFFLINE"),
                    os.environ.get("TRANSFORMERS_OFFLINE"),
                    hf_const.HF_HUB_OFFLINE,
                    tf_hub._is_offline_mode,
                )
            )
            if len(observed_flags) == 1:
                raise OSError("not cached locally")
            self.model = FakeModel()

        def _preprocess(self, img: Image.Image):
            return SimpleNamespace(half=lambda: "fp16")

        def __call__(self, img: Image.Image) -> str:
            return "テスト"

    monkeypatch.setitem(sys.modules, "manga_ocr", SimpleNamespace(MangaOcr=FakeMangaOcr))
    monkeypatch.setattr(gpu_guard, "has_safe_vram_headroom", lambda min_free_mb: True)

    progress_events: list[tuple[str, str]] = []
    engine = OcrEngine(device="cuda")
    engine.load_ja(progress_cb=lambda step, detail: progress_events.append((step, detail)))

    assert progress_events == [
        ("loading_ocr_model", "Loading Japanese OCR"),
        ("warming_ocr_gpu", "Warming up OCR on GPU"),
    ]
    assert observed_flags == [
        ("1", "1", True, True),
        (None, None, False, False),
    ]
    assert os.environ.get("HF_HUB_OFFLINE") is None
    assert os.environ.get("TRANSFORMERS_OFFLINE") is None
    assert hf_const.HF_HUB_OFFLINE is False
    assert tf_hub._is_offline_mode is False

    # Unexpected non-OSError must also restore offline flags in finally
    class BrokenMangaOcr:
        def __init__(self, force_cpu: bool = False) -> None:
            assert hf_const.HF_HUB_OFFLINE is True
            assert tf_hub._is_offline_mode is True
            raise RuntimeError("unexpected failure")

    monkeypatch.setitem(sys.modules, "manga_ocr", SimpleNamespace(MangaOcr=BrokenMangaOcr))
    engine2 = OcrEngine(device="cuda")
    try:
        engine2.load_ja()
        raise AssertionError("Expected RuntimeError")
    except RuntimeError:
        pass

    assert os.environ.get("HF_HUB_OFFLINE") is None
    assert os.environ.get("TRANSFORMERS_OFFLINE") is None
    assert hf_const.HF_HUB_OFFLINE is False
    assert tf_hub._is_offline_mode is False


def test_fast_manga_ocr_read_batch_sorts_by_area_minibatches_and_preserves_order():
    from server.ocr.engine import _FastMangaOcr

    recorded_batches: list[list[int]] = []

    class FakePixelTensor:
        def __init__(self, areas: list[int]) -> None:
            self.areas = areas
            self.moved_to: list[tuple[str, str | None]] = []

        def to(self, device=None, dtype=None):
            self.moved_to.append((str(device), str(dtype) if dtype is not None else None))
            return self

    class FakeProcessor:
        def __call__(self, imgs, return_tensors="pt"):
            areas = [img.width * img.height for img in imgs]
            recorded_batches.append(areas)
            return SimpleNamespace(pixel_values=FakePixelTensor(areas))

    class FakeModel:
        device = "cpu"

        def generate(self, pixel_values, max_length=300):
            assert max_length == 300
            return list(pixel_values.areas)

    class FakeTokenizer:
        def batch_decode(self, generated_ids, skip_special_tokens=True):
            assert skip_special_tokens is True
            return [f" テスト {area} … " for area in generated_ids]

    fast_ocr = _FastMangaOcr(
        use_cuda=False,
        use_fp16=False,
        processor=FakeProcessor(),
        tokenizer=FakeTokenizer(),
        model=FakeModel(),
    )

    # Unsorted crop areas: [900, 100, 2500, 400, 1600]
    crops = [
        Image.new("RGB", (30, 30), (255, 255, 255)),  # area 900
        Image.new("RGB", (10, 10), (255, 255, 255)),  # area 100
        Image.new("RGB", (50, 50), (255, 255, 255)),  # area 2500
        Image.new("RGB", (20, 20), (255, 255, 255)),  # area 400
        Image.new("RGB", (40, 40), (255, 255, 255)),  # area 1600
    ]

    results = fast_ocr.read_batch(crops, batch_size=2)
    # Mini-batches must be sorted by ascending pixel area in chunks of 2: [100, 400], [900, 1600], [2500]
    assert recorded_batches == [[100, 400], [900, 1600], [2500]]
    # Original crop order must be preserved, with spaces stripped and ellipsis/digits normalized
    assert results == [
        "テスト９００．．．",
        "テスト１００．．．",
        "テスト２５００．．．",
        "テスト４００．．．",
        "テスト１６００．．．",
    ]


def test_fast_manga_ocr_read_batch_falls_back_to_single_crop_on_oom():
    from server.ocr.engine import _FastMangaOcr

    batch_sizes_seen: list[int] = []

    class FakePixelTensor:
        def __init__(self, areas: list[int]) -> None:
            self.areas = areas

        def to(self, device=None, dtype=None):
            return self

    class FakeProcessor:
        def __call__(self, imgs, return_tensors="pt"):
            return SimpleNamespace(pixel_values=FakePixelTensor([i.width * i.height for i in imgs]))

    class OomOnBatchModel:
        device = "cpu"

        def generate(self, pixel_values, max_length=300):
            batch_sizes_seen.append(len(pixel_values.areas))
            if len(pixel_values.areas) > 1:
                raise RuntimeError("CUDA out of memory. Tried to allocate 256.00 MiB")
            return list(pixel_values.areas)

    class FakeTokenizer:
        def batch_decode(self, generated_ids, skip_special_tokens=True):
            return [f"台詞{area}" for area in generated_ids]

    fast_ocr = _FastMangaOcr(
        use_cuda=False,
        use_fp16=False,
        processor=FakeProcessor(),
        tokenizer=FakeTokenizer(),
        model=OomOnBatchModel(),
    )

    crops = [
        Image.new("RGB", (30, 30), (255, 255, 255)),  # 900
        Image.new("RGB", (10, 10), (255, 255, 255)),  # 100
        Image.new("RGB", (20, 20), (255, 255, 255)),  # 400
    ]

    results = fast_ocr.read_batch(crops, batch_size=3)
    assert batch_sizes_seen == [3, 1, 1, 1]
    assert results == ["台詞９００", "台詞１００", "台詞４００"]


def test_read_page_bubbles_uses_batched_ja_ocr_for_explicit_and_auto_modes():
    class FakeBatchJaOcr:
        def __init__(self) -> None:
            self.single_calls: list[int] = []
            self.batch_calls: list[list[tuple[int, float]]] = []

        def __call__(self, img: Image.Image) -> str:
            self.single_calls.append(img.width * img.height)
            return f"単体{img.width}あ"

        def read_batch(self, imgs: list[Image.Image], batch_size: int = 6) -> list[str]:
            self.batch_calls.append([(im.width * im.height, float(np.asarray(im).mean())) for im in imgs])
            return [f"一括{im.width}あ" for im in imgs]

    crops = [
        (Image.new("RGB", (100, 100), (255, 255, 255)), False),  # 10000 (probe 1)
        (Image.new("RGB", (20, 20), (10, 10, 10)), True),        # 400 (dark -> inverted > 235)
        (Image.new("RGB", (80, 80), (255, 255, 255)), False),    # 6400 (probe 2)
        (Image.new("RGB", (40, 40), (255, 255, 255)), False),    # 1600
    ]

    # 1. Explicit lang_hint="ja" with >1 crops batches all 4 crops in one read_batch call
    ja_explicit = FakeBatchJaOcr()
    engine1 = OcrEngine(device="cpu")
    engine1._ja_ocr = ja_explicit
    lang1, texts1 = engine1.read_page_bubbles(crops, lang_hint="ja", aspect_ratio=0.7)
    assert lang1 == "ja"
    assert texts1 == ["一括100あ", "一括20あ", "一括80あ", "一括40あ"]
    assert ja_explicit.single_calls == []
    assert len(ja_explicit.batch_calls) == 1
    assert ja_explicit.batch_calls[0][1][1] > 235  # dark crop was inverted before batching

    # 2. Auto mode probes top-2 largest crops individually, then batches remaining 2 crops
    ja_auto = FakeBatchJaOcr()
    engine2 = OcrEngine(device="cpu")
    engine2._ja_ocr = ja_auto
    lang2, texts2 = engine2.read_page_bubbles(crops, lang_hint="auto", aspect_ratio=0.7)
    assert lang2 == "ja"
    assert ja_auto.single_calls == [10000, 6400]
    assert len(ja_auto.batch_calls) == 1
    assert [area for area, _mean in ja_auto.batch_calls[0]] == [400, 1600]
    assert texts2 == ["単体100あ", "一括20あ", "単体80あ", "一括40あ"]
