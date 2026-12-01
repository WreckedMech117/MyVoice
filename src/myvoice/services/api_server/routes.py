"""HTTP routes for the local TTS API.

OpenAI ``/v1/audio/speech`` (buffered + chunked streaming) plus the metadata
routes ``/v1/voices``, ``/v1/models``, and ``/health``, and two MyVoice
extensions: ``POST /v1/voices/rescan`` and ``POST /v1/models/unload``.

Runtime collaborators are read from ``request.app.state`` (populated by
:func:`app_factory.build_app`):

- ``tts_service``      -> QwenTTSService (awaited directly on the qasync loop)
- ``voice_manager``    -> VoiceProfileManager (voice enumeration/mapping)
- ``app_ref``          -> MyVoiceApp (``_stream_hub`` + ``_api_origin_sessions``)
- ``controller``       -> ApiServerController (``_active_stream_tasks`` registry)
- ``settings_provider``-> callable returning the live AppSettings

All generation is awaited on the same loop that serves HTTP, so the existing
``QwenTTSService`` request-semaphore auto-serializes GUI vs API generations
(tech-spec AC13).
"""

from __future__ import annotations

import asyncio
import logging
import secrets
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from .audio_encode import StreamEncoder, encode_buffered
from .schemas import (
    SpeechRequest,
    build_models_response,
    build_voices_response,
    resolve_voice,
)
from .security import verify_auth, verify_host

logger = logging.getLogger(__name__)

_STREAM_HEADERS = {
    "X-Accel-Buffering": "no",
    "Cache-Control": "no-cache",
}


def build_routers():
    """Build the (v1, meta) routers with their dependency guards attached.

    ``/v1/*`` gets both the Host guard and Bearer auth; ``/health`` gets the
    Host guard only (it is the Settings-UI liveness probe, not a generation
    surface).
    """
    v1 = APIRouter(prefix="/v1", dependencies=[Depends(verify_host), Depends(verify_auth)])
    meta = APIRouter(dependencies=[Depends(verify_host)])

    @v1.post("/audio/speech")
    async def create_speech(req: SpeechRequest, request: Request):
        state = request.app.state
        mapped = resolve_voice(state.voice_manager, req.voice)
        if mapped is None:
            raise HTTPException(status_code=400, detail=f"Unknown voice: {req.voice!r}")
        profile = state.voice_manager.get_valid_profiles()[mapped]
        problem = _unservable_reason(mapped, profile)
        if problem is not None:
            raise HTTPException(status_code=400, detail=problem)

        # v1 honors only speed=1.0; accept-and-ignore otherwise (F5) so stock
        # OpenAI clients that always send speed are not rejected.
        if req.speed != 1.0:
            logger.warning(
                "speed=%.3f requested but unsupported in v1; rendering at 1.0x",
                req.speed,
            )

        if req.stream:
            # Streamed wav can't declare a length up front -> buffered-only (G11).
            if req.response_format == "wav":
                raise HTTPException(
                    status_code=400,
                    detail="response_format 'wav' is not supported with stream=true",
                )
            return _streaming_response(request, req, mapped, profile)

        return await _buffered_response(state, req, mapped, profile)

    @v1.get("/voices")
    async def list_voices(request: Request):
        return build_voices_response(request.app.state.voice_manager)

    @v1.post("/voices/rescan")
    async def rescan_voices(request: Request):
        """Re-read the voice folders, so voices added on disk since launch can
        be used without a click in the app. Returns the refreshed list."""
        state = request.app.state
        try:
            await state.voice_manager.force_rescan()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Voice rescan raised")
            raise HTTPException(status_code=500, detail=f"Rescan failed: {exc}") from exc
        refresh = getattr(state.app_ref, "refresh_voice_lists", None)
        if refresh is not None:
            try:
                refresh()
            except Exception:  # noqa: BLE001 - the rescan itself succeeded
                logger.exception("Voice list refresh after API rescan raised")
        return build_voices_response(state.voice_manager)

    @v1.get("/models")
    async def list_models():
        return build_models_response()

    @v1.post("/models/unload")
    async def unload_models(request: Request):
        """Free the GPU. Waits for a line in flight; the next speech request
        loads the model again (and pays that load time)."""
        try:
            ok, reason = await request.app.state.tts_service.unload_models()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Model unload raised")
            raise HTTPException(status_code=500, detail=f"Unload failed: {exc}") from exc
        if not ok:
            raise HTTPException(status_code=409, detail=reason)
        return {"status": "unloaded", **_gpu_memory_report()}

    @meta.get("/health")
    async def health():
        return {"status": "ok"}

    return v1, meta


def _gpu_memory_report() -> dict:
    """What this process still holds on the GPU through PyTorch, in MB, so a
    client can see what an unload left behind. Empty when there is no CUDA
    device. (The Lightning engine's memory is outside PyTorch and is fully
    released by its unload.)"""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            "torch_allocated_mb": round(torch.cuda.memory_allocated() / 2**20),
            "torch_reserved_mb": round(torch.cuda.memory_reserved() / 2**20),
        }
    except Exception:  # noqa: BLE001 - a read-out must not fail the unload
        return {}


def _voice_type_value(profile) -> str:
    voice_type = getattr(profile, "voice_type", None)
    return str(getattr(voice_type, "value", voice_type) or "").lower()


def _unservable_reason(name: str, profile):
    """Why this profile cannot be spoken, or None. Checked before any
    generation starts so the client gets a 400 naming the problem."""
    kind = _voice_type_value(profile)
    if kind == "optimized" and not (
        getattr(profile, "checkpoint_path", None) and getattr(profile, "speaker_name", None)
    ):
        return f"Voice {name!r} is missing its checkpoint or speaker name"
    if kind == "embedding" and not getattr(profile, "checkpoint_path", None):
        return f"Voice {name!r} is missing its embedding file"
    return None


def _generate_for_profile(
    tts_service, name: str, profile, text: str, streaming: bool, session_id: str,
    seed=None,
):
    """Start the generation that matches the profile's voice type.

    Mirrors the desktop dispatch in ``MyVoiceApp`` (one model per voice type):
    bundled -> CustomVoice, designed -> VoiceDesign (or Base when saved as a
    clone), optimized -> its checkpoint, embedding (Voice Design Studio) and
    cloned -> Base. The API has no emotion control, so every voice is spoken
    neutral. Returns the awaitable; the caller awaits or schedules it.
    """
    kind = _voice_type_value(profile)
    common = dict(text=text, streaming=streaming, session_id=session_id)
    if seed is not None:
        common["seed"] = seed

    if kind == "bundled":
        # The profile's key is the CustomVoice speaker name.
        return tts_service.generate_custom_voice(speaker=name, **common)

    if kind == "designed":
        description = getattr(profile, "transcription", None)
        if description:
            return tts_service.generate_voice_design(voice_description=description, **common)
        return tts_service.generate_voice_clone(
            ref_audio=profile.file_path, ref_text="", x_vector_only_mode=True, **common
        )

    if kind == "optimized":
        return tts_service.generate_optimized_voice(
            checkpoint_path=profile.checkpoint_path,
            speaker_name=profile.speaker_name,
            **common,
        )

    if kind == "embedding":
        return tts_service.generate_with_embedding(
            embedding_path=profile.checkpoint_path, emotion="neutral", **common
        )

    # Cloned: accent-matching mode when the clip has a transcript.
    ref_text = getattr(profile, "transcription", None) or ""
    return tts_service.generate_voice_clone(
        ref_audio=profile.file_path,
        ref_text=ref_text,
        x_vector_only_mode=not ref_text,
        **common,
    )


async def _buffered_response(state, req: SpeechRequest, mapped: str, profile) -> Response:
    """Whole-clip path: generate (BATCH), encode off-loop, return bytes."""
    # Registered as API-origin even though nothing subscribes: an engine that
    # emits progressive chunks whatever ``streaming`` says (Lightning) then has
    # them dropped at the gate instead of played on the desktop audio device.
    sid = secrets.token_hex(8)
    api_sessions = getattr(getattr(state, "app_ref", None), "_api_origin_sessions", None)
    if api_sessions is not None:
        api_sessions.add(sid)
    try:
        resp = await _generate_for_profile(
            state.tts_service, mapped, profile, req.input, streaming=False,
            session_id=sid, seed=req.seed,
        )
    except Exception as exc:  # noqa: BLE001 - surface any engine failure as 500
        logger.exception("Buffered generation raised")
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}") from exc
    finally:
        if api_sessions is not None:
            api_sessions.discard(sid)

    if not getattr(resp, "success", False) or resp.audio_data is None:
        detail = getattr(resp, "error_message", None) or "Generation failed"
        raise HTTPException(status_code=500, detail=detail)

    loop = asyncio.get_running_loop()
    payload, media_type = await loop.run_in_executor(
        None, encode_buffered, resp.audio_data, resp.sample_rate, req.response_format
    )
    return Response(content=payload, media_type=media_type)


def _streaming_response(
    request: Request, req: SpeechRequest, mapped: str, profile
) -> StreamingResponse:
    """Chunked path: subscribe to the StreamHub and fan the API session out.

    Registers an API-origin ``session_id`` so the progressive-chunk handler
    routes those chunks to the HTTP queue and never opens the desktop audio
    device (tech-spec Task 7 / AC12b).
    """
    state = request.app.state
    app_ref = state.app_ref
    controller = state.controller

    sid = secrets.token_hex(8)
    app_ref._api_origin_sessions.add(sid)
    queue = app_ref._stream_hub.subscribe(sid)

    gen_task = asyncio.ensure_future(
        _generate_for_profile(
            state.tts_service, mapped, profile, req.input, streaming=True,
            session_id=sid, seed=req.seed,
        )
    )
    if controller is not None:
        controller._active_stream_tasks.add(gen_task)

    encoder = StreamEncoder(req.response_format)  # mp3 or pcm (wav rejected above)

    async def gen():
        loop = asyncio.get_running_loop()
        # Dedicated single-thread executor (F8): the StreamEncoder holds a
        # stateful lameenc.Encoder C object; pinning every encode_chunk/flush to
        # ONE worker thread guarantees calls never hop threads in the shared
        # default pool. Torn down in the finally below.
        encode_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ltts-enc")
        published = 0
        try:
            while True:
                if await request.is_disconnected():
                    logger.info("Streaming client disconnected (sid=%s)", sid)
                    break

                getter = asyncio.ensure_future(queue.get())
                await asyncio.wait(
                    {getter, gen_task}, return_when=asyncio.FIRST_COMPLETED
                )

                if getter.done() and not getter.cancelled():
                    audio_bytes, is_final = getter.result()
                    published += 1
                    encoded = await loop.run_in_executor(
                        encode_pool, encoder.encode_chunk, audio_bytes
                    )
                    if encoded:
                        yield encoded
                    if is_final:
                        tail = encoder.flush()
                        if tail:
                            yield tail
                        return
                    continue

                # gen_task completed first; getter is still pending -> cancel it
                # (queue was empty, so no item is lost).
                getter.cancel()

                if gen_task.done():
                    # Drain anything the publisher left behind.
                    while not queue.empty():
                        audio_bytes, is_final = queue.get_nowait()
                        published += 1
                        encoded = await loop.run_in_executor(
                            encode_pool, encoder.encode_chunk, audio_bytes
                        )
                        if encoded:
                            yield encoded
                        if is_final:
                            tail = encoder.flush()
                            if tail:
                                yield tail
                            return

                    if published == 0:
                        # Zero progressive chunks (BATCH-resolved or non-
                        # progressive hardware): gracefully degrade to the
                        # buffered result encoded as a single body (G4/G5).
                        async for body in _degrade_to_buffered(
                            gen_task, req, loop, encode_pool
                        ):
                            yield body
                    else:
                        tail = encoder.flush()
                        if tail:
                            yield tail
                    return
        finally:
            app_ref._stream_hub.unsubscribe(queue)
            app_ref._api_origin_sessions.discard(sid)
            if controller is not None:
                controller._active_stream_tasks.discard(gen_task)
            if not gen_task.done():
                gen_task.cancel()
            encode_pool.shutdown(wait=False)

    return StreamingResponse(
        gen(),
        media_type=encoder.media_type,
        headers=dict(_STREAM_HEADERS),
    )


async def _degrade_to_buffered(gen_task, req: SpeechRequest, loop, executor):
    """Yield the buffered audio body when no progressive chunks were produced."""
    if gen_task.cancelled():
        return
    exc = gen_task.exception()
    if exc is not None:
        logger.warning("Streaming generation failed before any chunk: %s", exc)
        return  # client sees a truncated/empty body
    resp = gen_task.result()
    if not getattr(resp, "success", False) or resp.audio_data is None:
        logger.warning("Streaming generation produced no audio; ending stream")
        return
    payload, _media_type = await loop.run_in_executor(
        executor, encode_buffered, resp.audio_data, resp.sample_rate, req.response_format
    )
    if payload:
        yield payload
