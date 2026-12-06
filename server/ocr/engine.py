"""Specialized Japanese (manga-ocr) & Korean (EasyOCR) OCR engine with auto script routing."""

from __future__ import annotations

from collections.abc import Callable
import logging
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps

from server import gpu_guard

logger = logging.getLogger(__name__)

# Meaningful dialogue character ranges (excludes standalone punctuation, ellipses, dashes, spaces)
_MEANINGFUL_RE = re.compile(
    r"[\u3040-\u309F"       # Hiragana
    r"\u30A1-\u30FA"        # Katakana letters (excludes middle dot & prolonged sound mark alone)
    r"\uFF66-\uFF9D"        # Halfwidth Katakana letters
    r"\u4E00-\u9FFF"        # CJK Unified Ideographs (Kanji/Hanja)
    r"\u3400-\u4DBF"        # CJK Extension A
    r"\uAC00-\uD7A3"        # Hangul Syllables
    r"\u3131-\u318E"        # Hangul Compatibility Jamo
    r"\u1100-\u11FF"        # Hangul Jamo
    r"A-Za-z0-9"            # ASCII Latin & digits
    r"\uFF10-\uFF19\uFF21-\uFF3A\uFF41-\uFF5A]"  # Fullwidth Latin & digits
)

_HANGUL_RE = re.compile(r"[\uAC00-\uD7A3\u3130-\u318F\u1100-\u11FF]")
_JA_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\uFF66-\uFF9F]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF]")
_LATIN_DIGIT_RE = re.compile(r"[A-Za-z0-9\uFF10-\uFF19\uFF21-\uFF3A\uFF41-\uFF5A]")
_JA_DATE_HALLUCINATION_RE = re.compile(r"(?:19|20)\d{2}\s*年|\d{1,2}\s*月\s*\d{1,2}\s*日")
_JA_BOILERPLATE_HALLUCINATION_RE = re.compile(
    r"(?:\bwindows\b|https?|\.com\b|www\.)",
    re.IGNORECASE,
)


def _looks_like_ja_ocr_hallucination(texts: list[str]) -> bool:
    """Return True when manga-ocr output looks like a classic non-Japanese hallucination.

    When manga-ocr is fed Korean Hangul or non-Japanese bubbles, it frequently outputs
    Japanese date stamps (e.g., '２０１０年１０月１０日', '2018年'), Windows/URL boilerplate,
    or strings dominated (>50%) by ASCII/fullwidth Latin letters and digits instead of kana/kanji.
    """
    joined = " ".join(t.strip() for t in texts if t and t.strip())
    if not joined:
        return False

    normalized = unicodedata.normalize("NFKC", joined)
    if _JA_DATE_HALLUCINATION_RE.search(normalized) is not None:
        return True
    if _JA_BOILERPLATE_HALLUCINATION_RE.search(normalized) is not None:
        return True

    meaningful_count = len(_MEANINGFUL_RE.findall(joined))
    if meaningful_count > 0:
        latin_digit_count = len(_LATIN_DIGIT_RE.findall(joined))
        if latin_digit_count / meaningful_count > 0.5:
            return True

    return False


def preprocess_crop_for_ocr(crop: Image.Image, is_dark: bool) -> Image.Image:
    """Prepare a bubble crop for OCR, inverting dark white-on-black bubbles."""
    rgb = crop.convert("RGB") if crop.mode != "RGB" else crop.copy()
    if not is_dark:
        return rgb

    inverted = ImageOps.invert(rgb)
    arr = np.asarray(inverted)
    # Apply gentle autocontrast only when dynamic range exists (keeps uniform crops intact)
    if arr.size > 0 and int(arr.max()) - int(arr.min()) > 25:
        inverted = ImageOps.autocontrast(inverted, cutoff=1)
    return inverted


def is_meaningful_dialogue(text: str) -> bool:
    """Return True if text contains at least one Japanese, Korean, Latin, or numeric character."""
    if not text or not text.strip():
        return False
    return _MEANINGFUL_RE.search(text) is not None


def _is_tall_webtoon_aspect(aspect_ratio: float) -> bool:
    """Detect tall vertical webtoon strip ratios regardless of h/w vs w/h convention."""
    return aspect_ratio > 2.2 or (0.0 < aspect_ratio < 0.45)


def _count_scripts(texts: list[str]) -> tuple[int, int]:
    """Return (hangul_count, japanese_kana_plus_cjk_count)."""
    joined = "".join(texts)
    ko_count = len(_HANGUL_RE.findall(joined))
    ja_count = len(_JA_KANA_RE.findall(joined)) + len(_CJK_RE.findall(joined))
    return ko_count, ja_count


def classify_script(texts: list[str], aspect_ratio: float) -> Literal["ja", "ko"]:
    """Classify OCR output texts as Japanese ('ja') or Korean ('ko').

    Counts Hangul vs Hiragana/Katakana/CJK characters; uses ``aspect_ratio``
    only as a tiebreaker when counts are equal.
    """
    ko_count, ja_count = _count_scripts(texts)
    if ko_count > ja_count:
        return "ko"
    if ja_count > ko_count:
        return "ja"
    return "ko" if _is_tall_webtoon_aspect(aspect_ratio) else "ja"


def _post_process_ja(text: str) -> str:
    """Apply manga-ocr Japanese post-processing (strip whitespace, ellipses, halfwidth ASCII/digits)."""
    cleaned = "".join(text.split())
    cleaned = cleaned.replace("…", "...")
    cleaned = re.sub(r"[・.]{2,}", lambda m: (m.end() - m.start()) * ".", cleaned)
    try:
        import jaconv

        cleaned = jaconv.h2z(cleaned, ascii=True, digit=True)
    except ImportError:
        pass
    return cleaned


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True if an exception indicates a CUDA out-of-memory condition."""
    try:
        import torch

        if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass
    return "out of memory" in str(exc).lower()


class _FastMangaOcr:
    """Direct fp16-first manga-ocr loader and mini-batched GPU inference wrapper."""

    MODEL_ID = "kha-white/manga-ocr-base"

    def __init__(
        self,
        pretrained_model_name_or_path: str = MODEL_ID,
        *,
        use_cuda: bool = True,
        use_fp16: bool | None = None,
        processor: Any = None,
        tokenizer: Any = None,
        model: Any = None,
        progress_cb: Callable[[str, str], None] | None = None,
    ) -> None:
        self.model_id = pretrained_model_name_or_path
        self.use_cuda = bool(use_cuda)
        self.use_fp16 = bool(use_cuda) if use_fp16 is None else bool(use_fp16)

        if processor is not None and tokenizer is not None and model is not None:
            self.processor = processor
            self.tokenizer = tokenizer
            self.model = model
            return

        import torch
        from transformers import AutoTokenizer, VisionEncoderDecoderModel, ViTImageProcessor

        actual_cuda = bool(use_cuda and torch.cuda.is_available())
        self.use_cuda = actual_cuda

        try:
            self.processor = ViTImageProcessor.from_pretrained(self.model_id, local_files_only=True)
        except OSError:
            self.processor = ViTImageProcessor.from_pretrained(self.model_id, local_files_only=False)

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                tokenizer_type="bert-japanese",
                local_files_only=True,
            )
        except OSError:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                tokenizer_type="bert-japanese",
                local_files_only=False,
            )

        def _load_ved(*, local_only: bool, dtype_val: Any) -> Any:
            try:
                return VisionEncoderDecoderModel.from_pretrained(
                    self.model_id,
                    local_files_only=local_only,
                    low_cpu_mem_usage=True,
                    torch_dtype=dtype_val,
                )
            except TypeError:
                try:
                    return VisionEncoderDecoderModel.from_pretrained(
                        self.model_id,
                        local_files_only=local_only,
                        low_cpu_mem_usage=True,
                        dtype=dtype_val,
                    )
                except TypeError:
                    return VisionEncoderDecoderModel.from_pretrained(
                        self.model_id,
                        local_files_only=local_only,
                    )

        def _load_ved_with_offline_fallback(dtype_val: Any) -> Any:
            try:
                return _load_ved(local_only=True, dtype_val=dtype_val)
            except OSError:
                return _load_ved(local_only=False, dtype_val=dtype_val)

        target_dtype = torch.float16 if actual_cuda else torch.float32
        loaded_fp16 = actual_cuda
        try:
            loaded_model = _load_ved_with_offline_fallback(target_dtype)
        except Exception as exc:
            if not actual_cuda:
                raise
            logger.warning("manga-ocr fp16 load failed; falling back to fp32: %s", exc)
            loaded_model = _load_ved_with_offline_fallback(torch.float32)
            loaded_fp16 = False

        loaded_model.eval()
        if actual_cuda:
            loaded_model.to("cuda")
            if loaded_fp16 and getattr(loaded_model, "dtype", None) != torch.float16:
                try:
                    loaded_model.half()
                except Exception as exc:
                    logger.warning("manga-ocr fp16 conversion failed; falling back to fp32: %s", exc)
                    loaded_model.float()
                    loaded_fp16 = False
        else:
            loaded_model.to("cpu")
            loaded_fp16 = False

        self.model = loaded_model
        self.use_fp16 = loaded_fp16

        if actual_cuda:
            if progress_cb is not None:
                try:
                    progress_cb("warming_ocr_gpu", "Warming up OCR on GPU")
                except Exception:
                    pass
            warmup_img = Image.new("RGB", (64, 64), (255, 255, 255))
            try:
                with torch.inference_mode():
                    self(warmup_img, max_new_tokens=2)
            except Exception as exc:
                if not self.use_fp16:
                    raise
                logger.warning("manga-ocr fp16 warmup failed; falling back to fp32: %s", exc)
                torch.cuda.empty_cache()
                self.model.float()
                self.use_fp16 = False
                with torch.inference_mode():
                    self(warmup_img, max_new_tokens=2)

    def _clear_cuda_cache(self) -> None:
        if not self.use_cuda:
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _prepare_pil(self, img_or_path: Any) -> Image.Image:
        if isinstance(img_or_path, (str, Path)):
            with Image.open(img_or_path) as opened:
                return opened.convert("L").convert("RGB")
        if isinstance(img_or_path, Image.Image):
            return img_or_path.convert("L").convert("RGB")
        raise ValueError(
            f"img_or_path must be a path or PIL.Image, instead got: {img_or_path}"
        )

    def _move_pixel_values(self, pixel_values: Any) -> Any:
        target_device = getattr(self.model, "device", "cuda" if self.use_cuda else "cpu")
        if hasattr(pixel_values, "to"):
            if self.use_fp16:
                try:
                    import torch

                    return pixel_values.to(device=target_device, dtype=torch.float16)
                except Exception:
                    return pixel_values.to(target_device)
            return pixel_values.to(target_device)
        return pixel_values

    def _run_batch_chunk(
        self,
        chunk_imgs: list[Image.Image],
        *,
        max_new_tokens: int | None = None,
    ) -> list[str]:
        inputs = self.processor(chunk_imgs, return_tensors="pt")
        raw_pixels = inputs["pixel_values"] if isinstance(inputs, dict) else inputs.pixel_values
        pixel_values = self._move_pixel_values(raw_pixels)
        gen_kwargs: dict[str, Any] = (
            {"max_new_tokens": max_new_tokens}
            if max_new_tokens is not None
            else {"max_length": 300}
        )
        try:
            import torch

            with torch.inference_mode():
                generated_ids = self.model.generate(pixel_values, **gen_kwargs)
        except ImportError:
            generated_ids = self.model.generate(pixel_values, **gen_kwargs)
        if hasattr(generated_ids, "cpu"):
            generated_ids = generated_ids.cpu()
        decoded = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        return [_post_process_ja(str(t)) for t in decoded]

    def __call__(self, img_or_path: Any, *, max_new_tokens: int | None = None) -> str:
        pil_img = self._prepare_pil(img_or_path)
        return self._run_batch_chunk([pil_img], max_new_tokens=max_new_tokens)[0]

    def read_batch(self, imgs: list[Any], batch_size: int = 6) -> list[str]:
        """OCR multiple crops in area-sorted mini-batches, restoring original order."""
        if not imgs:
            return []
        prepared = [self._prepare_pil(img) for img in imgs]
        if len(prepared) == 1:
            return self._run_batch_chunk(prepared)

        effective_batch = max(1, int(batch_size))
        indexed = sorted(
            enumerate(prepared),
            key=lambda item: item[1].width * item[1].height,
        )
        results: list[str] = [""] * len(prepared)

        for start in range(0, len(indexed), effective_batch):
            chunk = indexed[start : start + effective_batch]
            chunk_imgs = [item[1] for item in chunk]
            try:
                chunk_texts = self._run_batch_chunk(chunk_imgs)
            except Exception as exc:
                if not _is_cuda_oom(exc):
                    raise
                self._clear_cuda_cache()
                chunk_texts = [self._run_batch_chunk([single_img])[0] for single_img in chunk_imgs]

            for (orig_idx, _), text in zip(chunk, chunk_texts):
                results[orig_idx] = text

        return results


class OcrEngine:
    """Lazy-loading dual OCR engine for Japanese manga and Korean manhwa."""

    def __init__(
        self,
        device: str = "cuda",
        cache_dir: Path | None = None,
        min_free_vram_mb: int = 650,
    ) -> None:
        self.device = device
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.min_free_vram_mb = int(min_free_vram_mb)
        self._ja_ocr: Any = None
        self._ko_ocr: Any = None
        self._ja_fp16: bool = False

    def load_ja(self, progress_cb: Callable[[str, str], None] | None = None) -> None:
        """Lazy-load manga-ocr onto CUDA (fp16 when VRAM headroom suffices) or CPU."""
        def _notify(step: str, detail: str) -> None:
            if progress_cb is not None:
                try:
                    progress_cb(step, detail)
                except Exception:
                    pass

        _notify("loading_ocr_model", "Loading Japanese OCR")
        from manga_ocr import MangaOcr

        use_cuda = self.device.startswith("cuda") and gpu_guard.has_safe_vram_headroom(
            self.min_free_vram_mb
        )

        if getattr(MangaOcr, "__module__", "").startswith("manga_ocr"):
            self._ja_ocr = _FastMangaOcr(use_cuda=use_cuda, progress_cb=progress_cb)
            self._ja_fp16 = bool(getattr(self._ja_ocr, "use_fp16", False))
            return

        prev_hf = os.environ.get("HF_HUB_OFFLINE")
        prev_tf = os.environ.get("TRANSFORMERS_OFFLINE")

        hf_const = sys.modules.get("huggingface_hub.constants")
        if hf_const is None:
            try:
                import huggingface_hub.constants as hf_const
            except Exception:
                hf_const = None
        tf_hub = sys.modules.get("transformers.utils.hub")

        has_hf_const = hf_const is not None and hasattr(hf_const, "HF_HUB_OFFLINE")
        prev_hf_const = getattr(hf_const, "HF_HUB_OFFLINE", None) if has_hf_const else None
        has_tf_offline = tf_hub is not None and hasattr(tf_hub, "_is_offline_mode")
        prev_tf_offline = getattr(tf_hub, "_is_offline_mode", None) if has_tf_offline else None

        def _restore_offline_state() -> None:
            if prev_hf is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_hf
            if prev_tf is None:
                os.environ.pop("TRANSFORMERS_OFFLINE", None)
            else:
                os.environ["TRANSFORMERS_OFFLINE"] = prev_tf
            if has_hf_const:
                setattr(hf_const, "HF_HUB_OFFLINE", prev_hf_const)
            if has_tf_offline:
                setattr(tf_hub, "_is_offline_mode", prev_tf_offline)

        try:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            if has_hf_const:
                setattr(hf_const, "HF_HUB_OFFLINE", True)
            if has_tf_offline:
                setattr(tf_hub, "_is_offline_mode", True)
            self._ja_ocr = MangaOcr(force_cpu=not use_cuda)
        except OSError:
            _restore_offline_state()
            self._ja_ocr = MangaOcr(force_cpu=not use_cuda)
        finally:
            _restore_offline_state()

        self._ja_fp16 = False
        if use_cuda and self._ja_ocr is not None:
            _notify("warming_ocr_gpu", "Warming up OCR on GPU")
            model = getattr(self._ja_ocr, "model", None)
            if model is not None and hasattr(model, "half"):
                orig_preprocess = getattr(self._ja_ocr, "_preprocess", None)
                try:
                    import torch

                    model.half()
                    if callable(orig_preprocess):
                        def _fp16_preprocess(img: Any, _orig: Any = orig_preprocess) -> Any:
                            tensor = _orig(img)
                            return tensor.half() if hasattr(tensor, "half") else tensor

                        self._ja_ocr._preprocess = _fp16_preprocess
                    if callable(self._ja_ocr):
                        with torch.inference_mode():
                            self._ja_ocr(Image.new("RGB", (64, 64), (255, 255, 255)))
                    self._ja_fp16 = True
                except Exception as exc:
                    logger.warning(
                        "manga-ocr fp16 conversion failed; falling back to fp32: %s",
                        exc,
                    )
                    if orig_preprocess is not None:
                        self._ja_ocr._preprocess = orig_preprocess
                    try:
                        if hasattr(model, "float"):
                            model.float()
                    except Exception:
                        pass
                    self._ja_fp16 = False

    def load_ko(self) -> None:
        """Lazy-load EasyOCR Korean reader onto CUDA (when VRAM headroom suffices) or CPU."""
        import easyocr

        use_cuda = self.device.startswith("cuda") and gpu_guard.has_safe_vram_headroom(
            self.min_free_vram_mb
        )

        storage_dir: Path | None = None
        if self.cache_dir is not None:
            storage_dir = self.cache_dir / "easyocr"
        elif os.environ.get("EASYOCR_MODULE_PATH"):
            storage_dir = Path(os.environ["EASYOCR_MODULE_PATH"])

        kwargs: dict[str, Any] = {"gpu": use_cuda, "verbose": False}
        if storage_dir is not None:
            storage_dir.mkdir(parents=True, exist_ok=True)
            kwargs["model_storage_directory"] = str(storage_dir)

        self._ko_ocr = easyocr.Reader(["ko"], **kwargs)

    def _maybe_empty_cuda_cache(self) -> None:
        """Release cached PyTorch CUDA allocator blocks when CUDA is active."""
        if not self.device.startswith("cuda"):
            return
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _run_with_inference_mode(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute OCR callable inside torch.inference_mode() when PyTorch is installed."""
        try:
            import torch
        except ImportError:
            return fn(*args, **kwargs)

        try:
            with torch.inference_mode():
                return fn(*args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            raise

    def read_bubble(
        self,
        crop: Image.Image,
        lang: Literal["ja", "ko"],
        is_dark: bool = False,
    ) -> str:
        """Read text from a single bubble crop using the selected language engine."""
        prepped = preprocess_crop_for_ocr(crop, is_dark=is_dark)

        if lang == "ja":
            if self._ja_ocr is None:
                self.load_ja()
            try:
                raw = self._run_with_inference_mode(self._ja_ocr, prepped)
            except Exception as exc:
                if "out of memory" in str(exc).lower() and self.device.startswith("cuda"):
                    self.device = "cpu"
                    self.load_ja()
                    raw = self._run_with_inference_mode(self._ja_ocr, prepped)
                else:
                    raise
            finally:
                del prepped
            return str(raw).strip()

        if self._ko_ocr is None:
            self.load_ko()
        arr = np.asarray(prepped)
        try:
            results = self._run_with_inference_mode(
                self._ko_ocr.readtext, arr, detail=1, paragraph=False
            )
        except Exception as exc:
            if "out of memory" in str(exc).lower() and self.device.startswith("cuda"):
                self.device = "cpu"
                self.load_ko()
                results = self._run_with_inference_mode(
                    self._ko_ocr.readtext, arr, detail=1, paragraph=False
                )
            else:
                raise
        finally:
            del arr, prepped
        if not results:
            return ""

        # Support both EasyOCR detail=1 tuples (bbox, text, conf) and simple mocked strings
        if isinstance(results[0], str):
            return " ".join(s.strip() for s in results if s and s.strip()).strip()

        def _sort_key(entry: Any) -> tuple[float, float]:
            box = entry[0]
            try:
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                return (min(ys), min(xs))
            except Exception:
                return (0.0, 0.0)

        ordered = sorted(results, key=_sort_key)
        parts = [str(entry[1]).strip() for entry in ordered if len(entry) >= 2 and str(entry[1]).strip()]
        return " ".join(parts).strip()

    def _read_ja_batch(self, items: list[tuple[Image.Image, bool]]) -> list[str]:
        """Run batched Japanese OCR on multiple (crop, is_dark) pairs with CPU OOM fallback."""
        if self._ja_ocr is None:
            self.load_ja()
        prepped = [preprocess_crop_for_ocr(crop, is_dark=is_dark) for crop, is_dark in items]
        try:
            try:
                raw_texts = self._run_with_inference_mode(self._ja_ocr.read_batch, prepped)
            except Exception as exc:
                if _is_cuda_oom(exc) and self.device.startswith("cuda"):
                    self.device = "cpu"
                    self.load_ja()
                    if callable(getattr(self._ja_ocr, "read_batch", None)):
                        raw_texts = self._run_with_inference_mode(self._ja_ocr.read_batch, prepped)
                    else:
                        raw_texts = [
                            self._run_with_inference_mode(self._ja_ocr, img) for img in prepped
                        ]
                else:
                    raise
            return [str(t).strip() for t in raw_texts]
        finally:
            del prepped

    def read_page_bubbles(
        self,
        crops: list[tuple[Image.Image, bool]],
        lang_hint: Literal["auto", "ja", "ko"],
        aspect_ratio: float,
    ) -> tuple[Literal["ja", "ko"], list[str]]:
        """Read all bubbles on a page, resolving 'auto' script via largest-crop probing."""
        if not crops:
            resolved: Literal["ja", "ko"] = (
                lang_hint if lang_hint in ("ja", "ko") else classify_script([], aspect_ratio)
            )
            return resolved, []

        if lang_hint in ("ja", "ko"):
            if lang_hint == "ja":
                if self._ja_ocr is None:
                    self.load_ja()
                if len(crops) > 1 and callable(getattr(self._ja_ocr, "read_batch", None)):
                    texts = self._read_ja_batch(crops)
                else:
                    texts = [
                        self.read_bubble(crop, lang="ja", is_dark=is_dark)
                        for crop, is_dark in crops
                    ]
            else:
                texts = [
                    self.read_bubble(crop, lang=lang_hint, is_dark=is_dark)
                    for crop, is_dark in crops
                ]
            self._maybe_empty_cuda_cache()
            return lang_hint, texts

        # Auto script routing: probe up to 2 largest crops
        indexed_by_area = sorted(
            range(len(crops)),
            key=lambda i: crops[i][0].width * crops[i][0].height,
            reverse=True,
        )
        probe_indices = indexed_by_area[:2]

        first_lang: Literal["ja", "ko"] = "ko" if _is_tall_webtoon_aspect(aspect_ratio) else "ja"
        other_lang: Literal["ja", "ko"] = "ja" if first_lang == "ko" else "ko"

        first_cache: dict[int, str] = {}
        for idx in probe_indices:
            crop, is_dark = crops[idx]
            first_cache[idx] = self.read_bubble(crop, lang=first_lang, is_dark=is_dark)

        first_texts = [first_cache[idx] for idx in probe_indices]
        ko_count, ja_count = _count_scripts(first_texts)

        chosen_lang: Literal["ja", "ko"] = first_lang
        chosen_cache: dict[int, str] = first_cache

        # Check if first probe produced meaningful target-script glyphs (or suspicious JA hallucination);
        # if not, probe the other OCR engine before committing.
        target_hits = ko_count if first_lang == "ko" else ja_count
        ja_hallucination = first_lang == "ja" and _looks_like_ja_ocr_hallucination(first_texts)
        if target_hits == 0 or ja_hallucination:
            other_cache: dict[int, str] = {}
            for idx in probe_indices:
                crop, is_dark = crops[idx]
                other_cache[idx] = self.read_bubble(crop, lang=other_lang, is_dark=is_dark)
            other_texts = [other_cache[idx] for idx in probe_indices]
            other_ko, other_ja = _count_scripts(other_texts)
            other_hits = other_ko if other_lang == "ko" else other_ja
            if other_hits > 0:
                chosen_lang = other_lang
                chosen_cache = other_cache
            elif ja_hallucination and target_hits > 0:
                chosen_lang = first_lang
                chosen_cache = first_cache
            else:
                chosen_lang = classify_script(first_texts + other_texts, aspect_ratio)
                chosen_cache = first_cache if chosen_lang == first_lang else other_cache
        else:
            # Verify dominant script if mixed (e.g., Hangul appeared despite non-tall aspect)
            detected = classify_script(first_texts, aspect_ratio)
            if detected != first_lang:
                chosen_lang = detected
                chosen_cache = {}

        final_texts: list[str] = [""] * len(crops)
        remaining_indices: list[int] = []
        for idx in range(len(crops)):
            if idx in chosen_cache:
                final_texts[idx] = chosen_cache[idx]
            else:
                remaining_indices.append(idx)

        if remaining_indices:
            if chosen_lang == "ja":
                if self._ja_ocr is None:
                    self.load_ja()
                if len(remaining_indices) > 1 and callable(getattr(self._ja_ocr, "read_batch", None)):
                    rem_texts = self._read_ja_batch([crops[idx] for idx in remaining_indices])
                    for idx, text in zip(remaining_indices, rem_texts):
                        final_texts[idx] = text
                else:
                    for idx in remaining_indices:
                        crop, is_dark = crops[idx]
                        final_texts[idx] = self.read_bubble(crop, lang="ja", is_dark=is_dark)
            else:
                for idx in remaining_indices:
                    crop, is_dark = crops[idx]
                    final_texts[idx] = self.read_bubble(crop, lang=chosen_lang, is_dark=is_dark)

        self._maybe_empty_cuda_cache()
        return chosen_lang, final_texts
