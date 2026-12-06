from __future__ import annotations

import asyncio
import base64
from collections import defaultdict, deque
from dataclasses import dataclass
import gc
import heapq
import inspect
from io import BytesIO
import itertools
import logging
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Literal, TypeVar

import numpy as np
from PIL import Image

from server.cache import TranslationCache
from server.ocr.engine import is_meaningful_dialogue
from server.schemas import Box, BubbleResult, TranslateResponse
from server.translator.memory import (
    ChapterMemoryStore,
    contains_non_english_cjk,
    looks_like_romaji,
)
from server.vision.detector import sort_reading_order
from server.vision.geometry import BubbleStyle, analyze_bubble_appearance
from server.vision.slicer import RawDetection

logger = logging.getLogger(__name__)

T = TypeVar("T")
OCR_SLICE_SIZE = 8


class PayloadTooLargeError(ValueError):
    """Raised when an incoming image exceeds max_image_bytes."""


@dataclass
class _QueueItem:
    priority: int
    seq: int
    fn: Callable[[], Awaitable[Any]]
    future: asyncio.Future[Any]
    request_id: str | None = None
    cancel_event: asyncio.Event | None = None
    cancelled: bool = False


class PriorityGpuQueue:
    """Bounded single-worker priority queue that serializes GPU jobs (max_concurrent=1).

    Lower numeric priority runs first (0 = visible viewport, 1 = look-ahead).
    Ties are broken by a strictly monotonic FIFO counter.
    When full (len >= max_queue_size), evicts the oldest lower-priority look-ahead item.
    """

    def __init__(self, max_queue_size: int = 12) -> None:
        self.max_queue_size = max(1, int(max_queue_size))
        self._heap: list[tuple[int, int, _QueueItem]] = []
        self._wakeup: asyncio.Event | None = None
        self._counter = itertools.count()
        self._worker_task: asyncio.Task[None] | None = None
        self._items_by_id: dict[str, list[_QueueItem]] = defaultdict(list)
        self._active_cancel_events: dict[str, list[asyncio.Event]] = defaultdict(list)
        self._all_active_events: set[asyncio.Event] = set()
        self._stopping = False

    async def start(self) -> None:
        """Start the single GPU consumer coroutine if not already running."""
        if self._wakeup is None:
            self._wakeup = asyncio.Event()
        self._stopping = False
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="gpu-priority-worker")

    async def stop(self) -> None:
        """Stop the worker coroutine and cancel any pending or active GPU jobs."""
        self._stopping = True
        while self._heap:
            _, _, item = heapq.heappop(self._heap)
            item.cancelled = True
            if item.cancel_event is not None:
                item.cancel_event.set()
            if not item.future.done():
                item.future.cancel()
        self._items_by_id.clear()
        for ev in list(self._all_active_events):
            ev.set()
        self._active_cancel_events.clear()
        self._all_active_events.clear()
        if self._wakeup is not None:
            self._wakeup.set()

        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._worker_task = None

    def _prune_inactive(self) -> None:
        if not self._heap:
            return
        active = [
            entry
            for entry in self._heap
            if not entry[2].cancelled and not entry[2].future.cancelled() and not entry[2].future.done()
        ]
        if len(active) != len(self._heap):
            heapq.heapify(active)
            self._heap = active

    def _evict_for_capacity(self, incoming_priority: int) -> bool:
        """Make room when queue is at capacity. Returns False if incoming item should be dropped."""
        self._prune_inactive()
        if len(self._heap) < self.max_queue_size:
            return True

        lookahead = [entry for entry in self._heap if entry[2].priority >= 1]
        if lookahead:
            # Evict the oldest lower-priority look-ahead entry (smallest seq).
            victim = min(lookahead, key=lambda e: e[1])
        elif incoming_priority >= 1:
            return False
        else:
            # Queue is full of priority-0 items and a new priority-0 item arrived; evict oldest.
            victim = min(self._heap, key=lambda e: e[1])

        victim_item = victim[2]
        victim_item.cancelled = True
        if not victim_item.future.done():
            victim_item.future.cancel()
        if victim_item.request_id and victim_item.request_id in self._items_by_id:
            rem = [x for x in self._items_by_id[victim_item.request_id] if x is not victim_item]
            if rem:
                self._items_by_id[victim_item.request_id] = rem
            else:
                del self._items_by_id[victim_item.request_id]
        self._prune_inactive()
        return True

    def pending_count(self) -> int:
        """Return count of active queued items waiting for execution."""
        self._prune_inactive()
        return len(self._heap)

    async def enqueue(
        self,
        priority: int,
        fn: Callable[[], Awaitable[T]],
        request_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> T:
        """Enqueue an async job and await its result in priority + FIFO order."""
        await self.start()
        assert self._wakeup is not None

        if not self._evict_for_capacity(priority):
            raise asyncio.CancelledError("GPU look-ahead queue is full")

        loop = asyncio.get_running_loop()
        future: asyncio.Future[T] = loop.create_future()
        seq = next(self._counter)
        item = _QueueItem(
            priority=priority,
            seq=seq,
            fn=fn,
            future=future,
            request_id=request_id,
            cancel_event=cancel_event,
        )
        if request_id:
            self._items_by_id[request_id].append(item)

        heapq.heappush(self._heap, (priority, seq, item))
        self._wakeup.set()
        try:
            return await future
        except asyncio.CancelledError:
            item.cancelled = True
            if item.cancel_event is not None:
                item.cancel_event.set()
            raise

    def cancel(self, request_id: str) -> None:
        """Cancel all pending queued jobs AND signal any active in-flight job matching request_id."""
        items = self._items_by_id.pop(request_id, [])
        for item in items:
            item.cancelled = True
            if item.cancel_event is not None:
                item.cancel_event.set()
            if not item.future.done():
                item.future.cancel()
        active_events = self._active_cancel_events.get(request_id)
        if active_events:
            for ev in list(active_events):
                ev.set()

    async def _worker_loop(self) -> None:
        assert self._wakeup is not None
        while not self._stopping:
            self._prune_inactive()
            if not self._heap:
                self._wakeup.clear()
                if self._stopping:
                    break
                await self._wakeup.wait()
                continue

            _, _, item = heapq.heappop(self._heap)
            if item.request_id and item.request_id in self._items_by_id:
                remaining = [x for x in self._items_by_id[item.request_id] if x is not item]
                if remaining:
                    self._items_by_id[item.request_id] = remaining
                else:
                    del self._items_by_id[item.request_id]

            if item.cancelled or item.future.cancelled() or item.future.done():
                continue

            if item.cancel_event is not None:
                self._all_active_events.add(item.cancel_event)
                if item.request_id:
                    self._active_cancel_events[item.request_id].append(item.cancel_event)

            try:
                result = await item.fn()
            except asyncio.CancelledError:
                if not item.future.done():
                    item.future.cancel()
                if self._stopping:
                    raise
            except Exception as exc:
                if not item.future.done():
                    item.future.set_exception(exc)
            else:
                if not item.future.done():
                    item.future.set_result(result)
            finally:
                if item.cancel_event is not None:
                    self._all_active_events.discard(item.cancel_event)
                    if item.request_id and item.request_id in self._active_cancel_events:
                        rem_ev = [
                            ev
                            for ev in self._active_cancel_events[item.request_id]
                            if ev is not item.cancel_event
                        ]
                        if rem_ev:
                            self._active_cancel_events[item.request_id] = rem_ev
                        else:
                            del self._active_cancel_events[item.request_id]


async def _call_maybe_async(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke either an async function or a blocking sync function in a worker thread."""
    if inspect.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    res = await asyncio.to_thread(fn, *args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


def _fallback_lang(lang: Literal["auto", "ja", "ko"], img_w: int, img_h: int) -> Literal["ja", "ko"]:
    if lang == "ko":
        return "ko"
    if lang == "ja":
        return "ja"
    return "ko" if (img_h / max(img_w, 1)) > 2.2 else "ja"


def _scale_box(box: Box, inv_scale: float, max_w: int, max_h: int) -> Box:
    if inv_scale == 1.0:
        return box
    x1 = max(0, min(max_w - 1, int(round(box.x1 * inv_scale))))
    y1 = max(0, min(max_h - 1, int(round(box.y1 * inv_scale))))
    x2 = max(x1 + 1, min(max_w, int(round(box.x2 * inv_scale))))
    y2 = max(y1 + 1, min(max_h, int(round(box.y2 * inv_scale))))
    return Box(x1=x1, y1=y1, x2=x2, y2=y2)


def _box_to_list(box: Box) -> list[int]:
    return [box.x1, box.y1, box.x2, box.y2]


def _accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    """Return True if callable accepts keyword argument kwarg_name (directly or via **kwargs)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kwarg_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _response_to_meta_event(resp: TranslateResponse) -> dict[str, Any]:
    return {
        "type": "meta",
        "lang": resp.lang,
        "width": resp.width,
        "height": resp.height,
        "bubbles": [
            {
                "id": b.id,
                "bbox": _box_to_list(b.bbox),
                "safe_box": _box_to_list(b.safe_box),
                "bg_color": b.bg_color,
                "text_color": b.text_color,
                "is_dark": b.is_dark,
                "original": b.original,
                "region_type": b.region_type,
            }
            for b in resp.bubbles
        ],
    }


def _cleanup_gpu_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class TranslationPipeline:
    """Orchestrates cache lookup, priority GPU queueing, detection, OCR, sorting, and translation."""

    def __init__(
        self,
        detector: Any,
        ocr: Any,
        translator: Any,
        memory: ChapterMemoryStore,
        cache: TranslationCache,
        queue: PriorityGpuQueue | None = None,
        max_image_bytes: int = 25_000_000,
        max_image_width: int = 2400,
        max_queue_size: int = 12,
        ensure_llm_ready: Callable[[], Awaitable[None]] | None = None,
        gpu_guard: Any = None,
        cfg: Any = None,
    ) -> None:
        self.detector = detector
        self.ocr = ocr
        self.translator = translator
        self.memory = memory
        self.cache = cache
        self.max_image_bytes = int(max_image_bytes)
        self.max_image_width = int(max_image_width)
        self.ensure_llm_ready = ensure_llm_ready
        self.cfg = cfg
        if gpu_guard is None and cfg is not None:
            try:
                from server.gpu_guard import GpuSafetyGuard

                gpu_guard = GpuSafetyGuard(cfg)
            except Exception:
                gpu_guard = None
        self.gpu_guard = gpu_guard
        self.queue = queue if queue is not None else PriorityGpuQueue(max_queue_size=max_queue_size)

    async def start(self) -> None:
        """Start the underlying priority GPU worker queue."""
        await self.queue.start()

    async def stop(self) -> None:
        """Stop the underlying priority GPU worker queue."""
        await self.queue.stop()

    def cancel_request(self, request_id: str) -> None:
        """Cancel pending queued items and abort any active in-flight request matching request_id."""
        self.queue.cancel(request_id)

    def cancel(self, request_id: str) -> None:
        """Alias for cancel_request(request_id)."""
        self.cancel_request(request_id)

    def _record_cached_context(
        self,
        chapter_id: str,
        cached: TranslateResponse,
        series_id: str | None = None,
    ) -> None:
        pairs = [(b.original, b.translated) for b in cached.bubbles if b.original and b.translated]
        if not pairs:
            return
        if _accepts_kwarg(self.memory.record_page, "series_id"):
            self.memory.record_page(chapter_id, pairs, series_id=series_id)
        else:
            self.memory.record_page(chapter_id, pairs)

    def _resolve_cache_mode(self, translation_mode: str | None) -> str:
        raw = str(translation_mode or getattr(self.cfg, "translation_mode", "") or "").strip().lower()
        if raw in ("hybrid", "local", "gemini"):
            return raw
        return ""

    def _resolve_jp_honorifics(self, jp_honorifics: str | None) -> str:
        raw = str(
            jp_honorifics
            or getattr(self.cfg, "jp_honorifics", None)
            or getattr(getattr(self.translator, "cfg", None), "jp_honorifics", None)
            or "keep"
        ).strip().lower()
        return raw if raw in ("keep", "adapt") else "keep"

    def _should_eager_start_llm(self, translation_mode: str | None) -> bool:
        """Keep llama-server lazy when Gemini Vision can handle the request in hybrid/gemini mode."""
        can_use_gemini = getattr(self.translator, "_can_use_gemini_now", None)
        if callable(can_use_gemini):
            try:
                if can_use_gemini(translation_mode):
                    return False
            except Exception:
                pass
        mode = self._resolve_cache_mode(translation_mode)
        if mode == "gemini":
            return False
        if mode == "hybrid":
            try:
                from server.config import get_gemini_api_key

                project_root = getattr(self.cfg, "project_root", None)
                key = (
                    get_gemini_api_key(env_path=project_root / ".env")
                    if project_root is not None
                    else get_gemini_api_key()
                )
                if key:
                    return False
            except Exception:
                pass
        return True

    def _prepare_request_context(
        self,
        image_bytes: bytes,
        lang: Literal["auto", "ja", "ko"],
        chapter_id: str,
        glossary: dict[str, str] | None,
        *,
        include_floating: bool = True,
        series_id: str | None = None,
        translation_mode: str | None = None,
        jp_honorifics: str | None = None,
    ) -> tuple[dict[str, str], str]:
        if len(image_bytes) > self.max_image_bytes:
            raise PayloadTooLargeError(
                f"Image payload ({len(image_bytes)} bytes) exceeds limit ({self.max_image_bytes} bytes)"
            )
        if _accepts_kwarg(self.memory.get_glossary, "series_id"):
            chapter_glossary = self.memory.get_glossary(chapter_id, series_id=series_id)
        else:
            chapter_glossary = self.memory.get_glossary(chapter_id)
        merged_glossary = {**chapter_glossary, **(glossary or {})}
        cache_mode = self._resolve_cache_mode(translation_mode)
        cache_honorifics = self._resolve_jp_honorifics(jp_honorifics)
        key_kwargs: dict[str, Any] = {}
        if _accepts_kwarg(self.cache.make_key, "include_floating"):
            key_kwargs["include_floating"] = include_floating
        if _accepts_kwarg(self.cache.make_key, "mode"):
            key_kwargs["mode"] = cache_mode
        if _accepts_kwarg(self.cache.make_key, "jp_honorifics"):
            key_kwargs["jp_honorifics"] = cache_honorifics
        cache_key = self.cache.make_key(image_bytes, lang, merged_glossary, **key_kwargs)
        return merged_glossary, cache_key

    async def _wait_gpu_guard(self, cancel_event: asyncio.Event) -> None:
        if cancel_event.is_set():
            raise asyncio.CancelledError("Translation request cancelled")
        if self.gpu_guard is not None:
            state = await self.gpu_guard.wait_if_hot(cancel_event=cancel_event)
            if state == "cancelled" or cancel_event.is_set():
                raise asyncio.CancelledError("Translation request cancelled")

    async def _run_ocr_sliced(
        self,
        crops_with_dark: list[tuple[Image.Image, bool]],
        *,
        lang: Literal["auto", "ja", "ko"],
        aspect_ratio: float,
        emit: Callable[[dict[str, Any]], Awaitable[None]] | None,
        cancel_ev: asyncio.Event,
    ) -> tuple[Literal["ja", "ko"], list[str]]:
        """Run OCR in small cancel-aware slices and emit incremental progress status events."""
        total = len(crops_with_dark)
        if total <= OCR_SLICE_SIZE:
            if cancel_ev.is_set():
                raise asyncio.CancelledError("Translation request cancelled")
            resolved_lang, ocr_texts = await _call_maybe_async(
                self.ocr.read_page_bubbles,
                crops_with_dark,
                lang_hint=lang,
                aspect_ratio=aspect_ratio,
            )
            if cancel_ev.is_set():
                raise asyncio.CancelledError("Translation request cancelled")
            if emit is not None:
                await emit({"type": "status", "stage": "ocr", "done": total, "total": total})
            return resolved_lang, list(ocr_texts)

        ocr_by_idx: dict[int, str] = {}
        resolved_lang: Literal["ja", "ko"]
        if lang == "auto":
            indexed_by_area = sorted(
                range(total),
                key=lambda i: crops_with_dark[i][0].width * crops_with_dark[i][0].height,
                reverse=True,
            )
            probe_indices = indexed_by_area[:2]
            if cancel_ev.is_set():
                raise asyncio.CancelledError("Translation request cancelled")
            resolved_lang, probe_texts = await _call_maybe_async(
                self.ocr.read_page_bubbles,
                [crops_with_dark[i] for i in probe_indices],
                lang_hint="auto",
                aspect_ratio=aspect_ratio,
            )
            for idx, txt in zip(probe_indices, probe_texts):
                ocr_by_idx[idx] = txt
            if cancel_ev.is_set():
                raise asyncio.CancelledError("Translation request cancelled")
            if emit is not None:
                await emit({"type": "status", "stage": "ocr", "done": len(ocr_by_idx), "total": total})
            remaining_indices = [i for i in range(total) if i not in ocr_by_idx]
        else:
            resolved_lang = lang
            remaining_indices = list(range(total))

        for start in range(0, len(remaining_indices), OCR_SLICE_SIZE):
            if cancel_ev.is_set():
                raise asyncio.CancelledError("Translation request cancelled")
            slice_indices = remaining_indices[start : start + OCR_SLICE_SIZE]
            slice_crops = [crops_with_dark[i] for i in slice_indices]
            slice_lang, slice_texts = await _call_maybe_async(
                self.ocr.read_page_bubbles,
                slice_crops,
                lang_hint=resolved_lang,
                aspect_ratio=aspect_ratio,
            )
            if slice_lang in ("ja", "ko"):
                resolved_lang = slice_lang
            for idx, txt in zip(slice_indices, slice_texts):
                ocr_by_idx[idx] = txt
            if cancel_ev.is_set():
                raise asyncio.CancelledError("Translation request cancelled")
            if emit is not None:
                await emit({"type": "status", "stage": "ocr", "done": len(ocr_by_idx), "total": total})

        return resolved_lang, [ocr_by_idx.get(i, "") for i in range(total)]

    async def _run_gpu_job(
        self,
        image_bytes: bytes,
        lang: Literal["auto", "ja", "ko"],
        chapter_id: str,
        glossary: dict[str, str] | None,
        merged_glossary: dict[str, str],
        cache_key: str,
        emit: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
        *,
        include_floating: bool = True,
        series_id: str | None = None,
        translation_mode: str | None = None,
        jp_honorifics: str | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> TranslateResponse:
        cancel_ev = cancel_event if cancel_event is not None else asyncio.Event()
        if cancel_ev.is_set():
            raise asyncio.CancelledError("Translation request cancelled")

        cache_mode = self._resolve_cache_mode(translation_mode)
        cache_honorifics = self._resolve_jp_honorifics(jp_honorifics)

        # Re-check cache in case an identical image finished while we waited in queue.
        cached_inner = self.cache.get(cache_key)
        if cached_inner is not None:
            self._record_cached_context(chapter_id, cached_inner, series_id=series_id)
            if emit is not None:
                await emit(_response_to_meta_event(cached_inner))
                for b in cached_inner.bubbles:
                    await emit(
                        {
                            "type": "bubble",
                            "id": b.id,
                            "translated": b.translated,
                            "final": True,
                        }
                    )
                await emit({"type": "done", "response": cached_inner.model_dump()})
            return cached_inner

        if self.ensure_llm_ready is not None and self._should_eager_start_llm(translation_mode):
            await self.ensure_llm_ready()

        await self._wait_gpu_guard(cancel_ev)

        t0 = time.perf_counter()
        detector_ms = 0
        ocr_ms = 0
        first_bubble_ms: int | None = None
        pil_img: Image.Image | None = None
        infer_img: Image.Image | None = None
        img_rgb: np.ndarray | None = None
        try:
            with Image.open(BytesIO(image_bytes)) as opened:
                pil_img = opened.convert("RGB")
            orig_w, orig_h = pil_img.size

            if orig_w > self.max_image_width:
                scale = self.max_image_width / float(orig_w)
                infer_w = self.max_image_width
                infer_h = max(1, int(round(orig_h * scale)))
                infer_img = pil_img.resize((infer_w, infer_h), Image.Resampling.LANCZOS)
                inv_scale = orig_w / float(infer_w)
            else:
                infer_img = pil_img
                infer_w, infer_h = orig_w, orig_h
                inv_scale = 1.0

            img_rgb = np.asarray(infer_img)

            t_det0 = time.perf_counter()
            if _accepts_kwarg(self.detector.detect, "include_floating"):
                detections: list[RawDetection] = await _call_maybe_async(
                    self.detector.detect,
                    infer_img,
                    include_floating=include_floating,
                )
            else:
                detections = await _call_maybe_async(self.detector.detect, infer_img)
            detector_ms = int((time.perf_counter() - t_det0) * 1000)
            if not detections:
                resolved_empty = _fallback_lang(lang, orig_w, orig_h)
                total_ms = int((time.perf_counter() - t0) * 1000)
                empty_resp = TranslateResponse(
                    lang=resolved_empty,
                    width=orig_w,
                    height=orig_h,
                    elapsed_ms=total_ms,
                    cached=False,
                    bubbles=[],
                )
                logger.info(
                    "Pipeline stage timings: lang=%s bubbles=0 detector_ms=%d ocr_ms=0 first_bubble_ms=None total_ms=%d",
                    resolved_empty,
                    detector_ms,
                    total_ms,
                )
                if emit is not None:
                    await emit(_response_to_meta_event(empty_resp))
                self._store_cache(
                    image_bytes,
                    lang,
                    resolved_empty,
                    merged_glossary,
                    cache_key,
                    empty_resp,
                    include_floating=include_floating,
                    mode=cache_mode,
                    jp_honorifics=cache_honorifics,
                )
                if emit is not None:
                    await emit({"type": "done", "response": empty_resp.model_dump()})
                return empty_resp

            if cancel_ev.is_set():
                raise asyncio.CancelledError("Translation request cancelled")

            if emit is not None:
                await emit({"type": "status", "stage": "ocr", "done": 0, "total": len(detections)})

            det_styles: list[tuple[RawDetection, BubbleStyle]] = []
            crops_with_dark: list[tuple[Image.Image, bool]] = []
            for det in detections:
                style = analyze_bubble_appearance(img_rgb, det.box)
                region_type = getattr(det, "region_type", "bubble")
                tight_box = getattr(det, "ocr_box", None)
                if region_type == "floating":
                    pad = 2
                    x1 = max(0, min(infer_w - 1, det.box.x1 - pad))
                    y1 = max(0, min(infer_h - 1, det.box.y1 - pad))
                    x2 = max(x1 + 1, min(infer_w, det.box.x2 + pad))
                    y2 = max(y1 + 1, min(infer_h, det.box.y2 + pad))
                elif tight_box is not None:
                    pad = 3
                    x1 = max(0, min(infer_w - 1, tight_box.x1 - pad))
                    y1 = max(0, min(infer_h - 1, tight_box.y1 - pad))
                    x2 = max(x1 + 1, min(infer_w, tight_box.x2 + pad))
                    y2 = max(y1 + 1, min(infer_h, tight_box.y2 + pad))
                elif det.label.strip().lower() in ("bubble", "balloon"):
                    sb = style.safe_box
                    x1 = max(0, min(infer_w - 1, sb.x1))
                    y1 = max(0, min(infer_h - 1, sb.y1))
                    x2 = max(x1 + 1, min(infer_w, sb.x2))
                    y2 = max(y1 + 1, min(infer_h, sb.y2))
                else:
                    x1 = max(0, min(infer_w - 1, det.box.x1))
                    y1 = max(0, min(infer_h - 1, det.box.y1))
                    x2 = max(x1 + 1, min(infer_w, det.box.x2))
                    y2 = max(y1 + 1, min(infer_h, det.box.y2))
                crop = infer_img.crop((x1, y1, x2, y2))
                det_styles.append((det, style))
                crops_with_dark.append((crop, style.is_dark))

            await self._wait_gpu_guard(cancel_ev)
            t_ocr0 = time.perf_counter()
            resolved_lang, ocr_texts = await self._run_ocr_sliced(
                crops_with_dark,
                lang=lang,
                aspect_ratio=infer_h / max(infer_w, 1),
                emit=emit,
                cancel_ev=cancel_ev,
            )
            ocr_ms = int((time.perf_counter() - t_ocr0) * 1000)
            if cancel_ev.is_set():
                raise asyncio.CancelledError("Translation request cancelled")

            meaningful: list[tuple[RawDetection, BubbleStyle, str]] = []
            for (det, style), text in zip(det_styles, ocr_texts):
                cleaned = (text or "").strip()
                if is_meaningful_dialogue(cleaned):
                    meaningful.append((det, style, cleaned))

            if not meaningful:
                total_ms = int((time.perf_counter() - t0) * 1000)
                empty_resp = TranslateResponse(
                    lang=resolved_lang,
                    width=orig_w,
                    height=orig_h,
                    elapsed_ms=total_ms,
                    cached=False,
                    bubbles=[],
                )
                logger.info(
                    "Pipeline stage timings: lang=%s bubbles=0 detector_ms=%d ocr_ms=%d first_bubble_ms=None total_ms=%d",
                    resolved_lang,
                    detector_ms,
                    ocr_ms,
                    total_ms,
                )
                if emit is not None:
                    await emit(_response_to_meta_event(empty_resp))
                self._store_cache(
                    image_bytes,
                    lang,
                    resolved_lang,
                    merged_glossary,
                    cache_key,
                    empty_resp,
                    include_floating=include_floating,
                    mode=cache_mode,
                    jp_honorifics=cache_honorifics,
                )
                if emit is not None:
                    await emit({"type": "done", "response": empty_resp.model_dump()})
                return empty_resp

            sorted_dets = sort_reading_order(
                [item[0] for item in meaningful],
                infer_w,
                infer_h,
                resolved_lang,
            )

            by_obj_id = {id(det): (det, style, text) for det, style, text in meaningful}
            by_box: dict[tuple[int, int, int, int], deque[tuple[RawDetection, BubbleStyle, str]]] = defaultdict(deque)
            for det, style, text in meaningful:
                by_box[(det.box.x1, det.box.y1, det.box.x2, det.box.y2)].append((det, style, text))

            ordered_items: list[tuple[RawDetection, BubbleStyle, str]] = []
            for s_det in sorted_dets:
                item = by_obj_id.get(id(s_det))
                if item is None:
                    key_box = (s_det.box.x1, s_det.box.y1, s_det.box.x2, s_det.box.y2)
                    if by_box[key_box]:
                        item = by_box[key_box].popleft()
                if item is not None:
                    ordered_items.append(item)

            scaled_geometries = [
                (
                    idx,
                    _scale_box(det.box, inv_scale, orig_w, orig_h),
                    _scale_box(style.safe_box, inv_scale, orig_w, orig_h),
                    style,
                    text,
                    getattr(det, "region_type", "bubble"),
                )
                for idx, (det, style, text) in enumerate(ordered_items)
            ]

            if emit is not None:
                await emit(
                    {
                        "type": "meta",
                        "lang": resolved_lang,
                        "width": orig_w,
                        "height": orig_h,
                        "bubbles": [
                            {
                                "id": idx,
                                "bbox": _box_to_list(bbox),
                                "safe_box": _box_to_list(safe_box),
                                "bg_color": style.bg_color,
                                "text_color": style.text_color,
                                "is_dark": style.is_dark,
                                "original": text,
                                "region_type": region_type,
                            }
                            for idx, bbox, safe_box, style, text, region_type in scaled_geometries
                        ],
                    }
                )

            prompt_bubbles = [(idx, item[2]) for idx, item in enumerate(ordered_items)]
            bubble_types = {
                idx: region_type
                for idx, _bbox, _safe_box, _style, _text, region_type in scaled_geometries
            }
            bubble_boxes = {
                idx: bbox
                for idx, bbox, _safe_box, _style, _text, _region_type in scaled_geometries
            }
            emitted_ids: set[int] = set()
            active_provider = ""

            async def _on_bubble(bid: int, translated_text: str, final: bool) -> None:
                nonlocal first_bubble_ms
                if first_bubble_ms is None:
                    first_bubble_ms = int((time.perf_counter() - t0) * 1000)
                emitted_ids.add(bid)
                if emit is not None:
                    await emit(
                        {
                            "type": "bubble",
                            "id": bid,
                            "translated": translated_text,
                            "final": final,
                        }
                    )

            async def _on_provider(provider_name: str) -> None:
                nonlocal active_provider
                active_provider = str(provider_name or "")
                if emit is not None and active_provider:
                    await emit(
                        {
                            "type": "status",
                            "stage": "translate",
                            "provider": active_provider,
                        }
                    )

            tr_kwargs: dict[str, Any] = {
                "lang": resolved_lang,
                "chapter_id": chapter_id,
                "extra_glossary": glossary,
            }
            if emit is not None and _accepts_kwarg(self.translator.translate_page, "on_bubble"):
                tr_kwargs["on_bubble"] = _on_bubble
            if _accepts_kwarg(self.translator.translate_page, "series_id"):
                tr_kwargs["series_id"] = series_id
            if _accepts_kwarg(self.translator.translate_page, "bubble_types"):
                tr_kwargs["bubble_types"] = bubble_types
            if _accepts_kwarg(self.translator.translate_page, "cancel_event"):
                tr_kwargs["cancel_event"] = cancel_ev
            if _accepts_kwarg(self.translator.translate_page, "gpu_guard"):
                tr_kwargs["gpu_guard"] = self.gpu_guard
            if _accepts_kwarg(self.translator.translate_page, "image"):
                tr_kwargs["image"] = pil_img
            if _accepts_kwarg(self.translator.translate_page, "bubble_boxes"):
                tr_kwargs["bubble_boxes"] = bubble_boxes
            if _accepts_kwarg(self.translator.translate_page, "translation_mode"):
                tr_kwargs["translation_mode"] = translation_mode
            if _accepts_kwarg(self.translator.translate_page, "jp_honorifics"):
                tr_kwargs["jp_honorifics"] = cache_honorifics
            if _accepts_kwarg(self.translator.translate_page, "on_provider"):
                tr_kwargs["on_provider"] = _on_provider

            await self._wait_gpu_guard(cancel_ev)
            translations: dict[int, str] = await self.translator.translate_page(
                prompt_bubbles,
                **tr_kwargs,
            )
            if cancel_ev.is_set():
                raise asyncio.CancelledError("Translation request cancelled")

            if emit is not None:
                for idx, _ in prompt_bubbles:
                    if idx not in emitted_ids:
                        await _on_bubble(idx, translations.get(idx, ""), True)

            bubbles = [
                BubbleResult(
                    id=idx,
                    bbox=bbox,
                    safe_box=safe_box,
                    bg_color=style.bg_color,
                    text_color=style.text_color,
                    is_dark=style.is_dark,
                    original=text,
                    translated=translations.get(idx, ""),
                    region_type=region_type,
                )
                for idx, bbox, safe_box, style, text, region_type in scaled_geometries
            ]

            final_provider = str(
                getattr(self.translator, "last_provider", "") or active_provider or ""
            )
            total_ms = int((time.perf_counter() - t0) * 1000)
            logger.info(
                "Pipeline stage timings: lang=%s provider=%s bubbles=%d detector_ms=%d ocr_ms=%d first_bubble_ms=%s total_ms=%d",
                resolved_lang,
                final_provider or "default",
                len(bubbles),
                detector_ms,
                ocr_ms,
                first_bubble_ms,
                total_ms,
            )

            resp_kwargs: dict[str, Any] = {
                "lang": resolved_lang,
                "width": orig_w,
                "height": orig_h,
                "elapsed_ms": total_ms,
                "cached": False,
                "bubbles": bubbles,
            }
            if "provider" in TranslateResponse.model_fields:
                resp_kwargs["provider"] = final_provider
            response = TranslateResponse(**resp_kwargs)
            self._store_cache(
                image_bytes,
                lang,
                resolved_lang,
                merged_glossary,
                cache_key,
                response,
                include_floating=include_floating,
                mode=cache_mode,
                jp_honorifics=cache_honorifics,
            )
            if emit is not None:
                await emit({"type": "done", "response": response.model_dump()})
            return response
        finally:
            del img_rgb, infer_img, pil_img
            await asyncio.to_thread(_cleanup_gpu_memory)

    async def translate_image(
        self,
        image_bytes: bytes,
        lang: Literal["auto", "ja", "ko"] = "auto",
        chapter_id: str = "default",
        priority: int = 0,
        glossary: dict[str, str] | None = None,
        request_id: str | None = None,
        include_floating: bool = True,
        series_id: str | None = None,
        translation_mode: str | None = None,
        jp_honorifics: str | None = None,
    ) -> TranslateResponse:
        """Translate all dialogue bubbles in an image, checking cache before GPU queueing."""
        merged_glossary, cache_key = self._prepare_request_context(
            image_bytes,
            lang,
            chapter_id,
            glossary,
            include_floating=include_floating,
            series_id=series_id,
            translation_mode=translation_mode,
            jp_honorifics=jp_honorifics,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            self._record_cached_context(chapter_id, cached, series_id=series_id)
            return cached

        cancel_ev = asyncio.Event()
        return await self.queue.enqueue(
            priority=priority,
            fn=lambda: self._run_gpu_job(
                image_bytes=image_bytes,
                lang=lang,
                chapter_id=chapter_id,
                glossary=glossary,
                merged_glossary=merged_glossary,
                cache_key=cache_key,
                emit=None,
                include_floating=include_floating,
                series_id=series_id,
                translation_mode=translation_mode,
                jp_honorifics=jp_honorifics,
                cancel_event=cancel_ev,
            ),
            request_id=request_id,
            cancel_event=cancel_ev,
        )

    async def translate_image_stream(
        self,
        image_bytes: bytes,
        lang: Literal["auto", "ja", "ko"] = "auto",
        chapter_id: str = "default",
        priority: int = 0,
        glossary: dict[str, str] | None = None,
        request_id: str | None = None,
        include_floating: bool = True,
        series_id: str | None = None,
        translation_mode: str | None = None,
        jp_honorifics: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream translation events (status* -> meta -> bubble* -> done | error) for an image."""
        merged_glossary, cache_key = self._prepare_request_context(
            image_bytes,
            lang,
            chapter_id,
            glossary,
            include_floating=include_floating,
            series_id=series_id,
            translation_mode=translation_mode,
            jp_honorifics=jp_honorifics,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            self._record_cached_context(chapter_id, cached, series_id=series_id)
            yield _response_to_meta_event(cached)
            for b in cached.bubbles:
                yield {
                    "type": "bubble",
                    "id": b.id,
                    "translated": b.translated,
                    "final": True,
                }
            yield {"type": "done", "response": cached.model_dump()}
            return

        event_queue: asyncio.Queue[dict[str, Any] | object] = asyncio.Queue()
        sentinel = object()
        cancel_ev = asyncio.Event()

        async def _emit(event: dict[str, Any]) -> None:
            await event_queue.put(event)

        async def _drive_queue() -> None:
            try:
                await self.queue.enqueue(
                    priority=priority,
                    fn=lambda: self._run_gpu_job(
                        image_bytes=image_bytes,
                        lang=lang,
                        chapter_id=chapter_id,
                        glossary=glossary,
                        merged_glossary=merged_glossary,
                        cache_key=cache_key,
                        emit=_emit,
                        include_floating=include_floating,
                        series_id=series_id,
                        translation_mode=translation_mode,
                        jp_honorifics=jp_honorifics,
                        cancel_event=cancel_ev,
                    ),
                    request_id=request_id,
                    cancel_event=cancel_ev,
                )
            except asyncio.CancelledError:
                await event_queue.put({"type": "error", "detail": "Translation request cancelled"})
            except Exception as exc:
                logger.exception("Streaming translation job failed")
                await event_queue.put({"type": "error", "detail": str(exc)})
            finally:
                await event_queue.put(sentinel)

        driver_task = asyncio.create_task(_drive_queue())
        try:
            while True:
                item = await event_queue.get()
                if item is sentinel:
                    break
                yield item  # type: ignore[misc]
        finally:
            cancel_ev.set()
            if request_id:
                self.cancel_request(request_id)
            if not driver_task.done():
                driver_task.cancel()
                try:
                    await driver_task
                except asyncio.CancelledError:
                    pass

    async def retranslate_bubble(
        self,
        original: str,
        lang: Literal["ja", "ko"] = "ja",
        chapter_id: str = "default",
        series_id: str | None = None,
        glossary: dict[str, str] | None = None,
        mode: Literal["auto", "gemini", "local", "local_uncensored"] = "auto",
        jp_honorifics: str | None = None,
        image_base64: str | None = None,
        bbox: Box | dict[str, int] | None = None,
        request_id: str | None = None,
    ) -> tuple[str, str]:
        """Retranslate a single dialogue bubble with optional cropped visual context."""
        cleaned_original = (original or "").strip()
        if not cleaned_original:
            raise ValueError("Original text must not be empty")

        image_bytes: bytes | None = None
        if image_base64 is not None and image_base64.strip():
            payload = image_base64.strip()
            if payload.startswith("data:") and "," in payload:
                payload = payload.split(",", 1)[1]
            if payload:
                max_b64_chars = int(self.max_image_bytes * 1.4) + 1024
                if len(payload) > max_b64_chars:
                    raise PayloadTooLargeError(
                        f"Base64 image exceeds max_image_bytes ({self.max_image_bytes})"
                    )
                decoded = base64.b64decode(payload, validate=False)
                if len(decoded) > self.max_image_bytes:
                    raise PayloadTooLargeError(
                        f"Decoded image ({len(decoded)} bytes) exceeds max_image_bytes ({self.max_image_bytes})"
                    )
                image_bytes = decoded

        if _accepts_kwarg(self.memory.get_glossary, "series_id"):
            chapter_glossary = self.memory.get_glossary(chapter_id, series_id=series_id)
        else:
            chapter_glossary = self.memory.get_glossary(chapter_id)
        merged_glossary = {**chapter_glossary, **(glossary or {})}
        resolved_honorifics = self._resolve_jp_honorifics(jp_honorifics)
        cancel_ev = asyncio.Event()

        async def _job() -> tuple[str, str]:
            if cancel_ev.is_set():
                raise asyncio.CancelledError("Bubble retranslation cancelled")

            needs_local = mode in ("local", "local_uncensored") or (
                mode == "auto" and self._should_eager_start_llm(None)
            )
            if self.ensure_llm_ready is not None and needs_local:
                await self.ensure_llm_ready()

            await self._wait_gpu_guard(cancel_ev)

            pil_img: Image.Image | None = None
            crop_img: Image.Image | None = None
            rel_box: Box | None = None
            try:
                if image_bytes:
                    with Image.open(BytesIO(image_bytes)) as opened:
                        pil_img = opened.convert("RGB")
                    img_w, img_h = pil_img.size
                    if bbox is not None:
                        bx1 = int(bbox.x1 if hasattr(bbox, "x1") else bbox["x1"])
                        by1 = int(bbox.y1 if hasattr(bbox, "y1") else bbox["y1"])
                        bx2 = int(bbox.x2 if hasattr(bbox, "x2") else bbox["x2"])
                        by2 = int(bbox.y2 if hasattr(bbox, "y2") else bbox["y2"])
                        bx1, bx2 = min(bx1, bx2), max(bx1, bx2)
                        by1, by2 = min(by1, by2), max(by1, by2)
                        margin = 60
                        cx1 = max(0, bx1 - margin)
                        cy1 = max(0, by1 - margin)
                        cx2 = min(img_w, bx2 + margin)
                        cy2 = min(img_h, by2 + margin)
                        if cx2 > cx1 and cy2 > cy1:
                            crop_img = pil_img.crop((cx1, cy1, cx2, cy2))
                            rel_box = Box(
                                x1=max(0, bx1 - cx1),
                                y1=max(0, by1 - cy1),
                                x2=max(1, min(cx2 - cx1, bx2 - cx1)),
                                y2=max(1, min(cy2 - cy1, by2 - cy1)),
                            )
                        else:
                            crop_img = pil_img
                    else:
                        crop_img = pil_img
                elif bbox is not None:
                    if isinstance(bbox, Box):
                        rel_box = bbox
                    else:
                        rel_box = Box(
                            x1=int(bbox["x1"]),
                            y1=int(bbox["y1"]),
                            x2=int(bbox["x2"]),
                            y2=int(bbox["y2"]),
                        )

                if hasattr(self.translator, "translate_single_bubble"):
                    tr_kwargs: dict[str, Any] = {}
                    if _accepts_kwarg(self.translator.translate_single_bubble, "series_id"):
                        tr_kwargs["series_id"] = series_id
                    if _accepts_kwarg(self.translator.translate_single_bubble, "glossary"):
                        tr_kwargs["glossary"] = merged_glossary
                    if _accepts_kwarg(self.translator.translate_single_bubble, "mode"):
                        tr_kwargs["mode"] = mode
                    if _accepts_kwarg(self.translator.translate_single_bubble, "jp_honorifics"):
                        tr_kwargs["jp_honorifics"] = resolved_honorifics
                    if _accepts_kwarg(self.translator.translate_single_bubble, "image"):
                        tr_kwargs["image"] = crop_img
                    if _accepts_kwarg(self.translator.translate_single_bubble, "bubble_box"):
                        tr_kwargs["bubble_box"] = rel_box
                    if _accepts_kwarg(self.translator.translate_single_bubble, "gpu_guard"):
                        tr_kwargs["gpu_guard"] = self.gpu_guard
                    translated, provider = await self.translator.translate_single_bubble(
                        cleaned_original,
                        lang,
                        chapter_id,
                        **tr_kwargs,
                    )
                    return str(translated or ""), str(provider or "")

                # Fallback for simple test-mock translators lacking translate_single_bubble
                tr_map = await self.translator.translate_page(
                    [(0, cleaned_original)],
                    lang=lang,
                    chapter_id=chapter_id,
                    extra_glossary=merged_glossary,
                )
                return str(tr_map.get(0, "") or ""), str(getattr(self.translator, "last_provider", "") or "")
            finally:
                del crop_img, pil_img
                await asyncio.to_thread(_cleanup_gpu_memory)

        return await self.queue.enqueue(
            priority=0,
            fn=_job,
            request_id=request_id,
            cancel_event=cancel_ev,
        )

    submit = translate_image

    def _store_cache(
        self,
        image_bytes: bytes,
        requested_lang: str,
        resolved_lang: str,
        merged_glossary: dict[str, str],
        primary_key: str,
        response: TranslateResponse,
        include_floating: bool = True,
        mode: str = "",
        jp_honorifics: str = "",
    ) -> None:
        bad_bubbles = [
            b.id
            for b in response.bubbles
            if contains_non_english_cjk(b.translated)
            or looks_like_romaji(b.original, b.translated)
        ]
        if bad_bubbles:
            logger.warning(
                "Skipping translation cache write: non-English CJK or Romaji remains in bubble(s) %s",
                bad_bubbles,
            )
            return

        self.cache.put(primary_key, response)
        if requested_lang != resolved_lang:
            key_kwargs: dict[str, Any] = {}
            if _accepts_kwarg(self.cache.make_key, "include_floating"):
                key_kwargs["include_floating"] = include_floating
            if _accepts_kwarg(self.cache.make_key, "mode"):
                key_kwargs["mode"] = mode
            if _accepts_kwarg(self.cache.make_key, "jp_honorifics"):
                key_kwargs["jp_honorifics"] = jp_honorifics
            resolved_key = self.cache.make_key(
                image_bytes,
                resolved_lang,
                merged_glossary,
                **key_kwargs,
            )
            self.cache.put(resolved_key, response)
