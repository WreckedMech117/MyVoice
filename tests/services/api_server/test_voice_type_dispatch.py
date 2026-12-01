"""The API speech route picks the generation call by voice type.

Regression: the route sent every voice to ``generate_custom_voice`` (the
bundled-speaker model), so a cloned voice came back as a 500 "Unsupported
speakers ... Supported: aiden, dylan, ...". The desktop app dispatched
correctly; the API did not.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest

from myvoice.models.voice_profile import VoiceType
from myvoice.services.api_server.app_factory import build_app
from myvoice.services.api_server.stream_hub import StreamHub


def _profile(voice_type, **fields):
    base = dict(
        voice_type=voice_type, description=None, transcription=None,
        file_path=None, checkpoint_path=None, speaker_name=None,
    )
    base.update(fields)
    return SimpleNamespace(**base)


PROFILES = {
    "Ryan": _profile(VoiceType.BUNDLED),
    "Sarira-F": _profile(
        VoiceType.CLONED, file_path=Path("voices/Sarira-F.wav"), transcription="hello there"
    ),
    "NoText-M": _profile(VoiceType.CLONED, file_path=Path("voices/NoText-M.wav")),
    "Wizard": _profile(VoiceType.DESIGNED, transcription="an old gravelly wizard"),
    "DesignClone": _profile(VoiceType.DESIGNED, file_path=Path("voices/DesignClone.wav")),
    "Tuned": _profile(
        VoiceType.OPTIMIZED, checkpoint_path=Path("ckpt/tuned"), speaker_name="tuned"
    ),
    "TunedBroken": _profile(VoiceType.OPTIMIZED),
    "AnnaEmotion": _profile(VoiceType.EMBEDDING, checkpoint_path=Path("voices/AnnaEmotion")),
}


class _RecordingTTS:
    """Records which generation function the route called, and with what."""

    def __init__(self, app_ref, stream=False):
        self._app_ref = app_ref
        self._stream = stream
        self.calls = []
        self.api_sessions_during_call = None

    def __getattr__(self, name):
        if not name.startswith("generate_"):
            raise AttributeError(name)

        async def _call(**kwargs):
            self.calls.append((name, kwargs))
            self.api_sessions_during_call = set(self._app_ref._api_origin_sessions)
            sid = kwargs["session_id"]
            if self._stream and kwargs["streaming"]:
                self._app_ref._stream_hub.publish(sid, b"\x01\x00" * 2400, False)
                await asyncio.sleep(0)
                self._app_ref._stream_hub.publish(sid, b"", True)
                await asyncio.sleep(0)
            return SimpleNamespace(
                success=True, audio_data=np.zeros(2400, dtype=np.float32),
                sample_rate=24000, error_message=None,
            )

        return _call


def _build(stream=False):
    app_ref = SimpleNamespace(_stream_hub=StreamHub(), _api_origin_sessions=set())
    tts = _RecordingTTS(app_ref, stream=stream)
    app = build_app(
        tts_service=tts,
        voice_manager=SimpleNamespace(get_valid_profiles=lambda: PROFILES),
        app_ref=app_ref,
        settings_provider=lambda: SimpleNamespace(http_api_key=""),
        controller=SimpleNamespace(_active_stream_tasks=set()),
    )
    return app, tts, app_ref


async def _speak(app, voice, **extra):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        body = {"input": "hello", "voice": voice, "response_format": "pcm", **extra}
        return await client.post("/v1/audio/speech", json=body)


EXPECTED = [
    ("Ryan", "generate_custom_voice", {"speaker": "Ryan"}),
    (
        "Sarira-F", "generate_voice_clone",
        {"ref_audio": Path("voices/Sarira-F.wav"), "ref_text": "hello there",
         "x_vector_only_mode": False},
    ),
    (
        "NoText-M", "generate_voice_clone",
        {"ref_audio": Path("voices/NoText-M.wav"), "ref_text": "", "x_vector_only_mode": True},
    ),
    ("Wizard", "generate_voice_design", {"voice_description": "an old gravelly wizard"}),
    (
        "DesignClone", "generate_voice_clone",
        {"ref_audio": Path("voices/DesignClone.wav"), "ref_text": "",
         "x_vector_only_mode": True},
    ),
    (
        "Tuned", "generate_optimized_voice",
        {"checkpoint_path": Path("ckpt/tuned"), "speaker_name": "tuned"},
    ),
    (
        "AnnaEmotion", "generate_with_embedding",
        {"embedding_path": Path("voices/AnnaEmotion"), "emotion": "neutral"},
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("voice,function,arguments", EXPECTED)
async def test_route_calls_the_function_for_the_voice_type(voice, function, arguments, stream):
    app, tts, _ = _build(stream=stream)
    resp = await _speak(app, voice, stream=stream)
    assert resp.status_code == 200, resp.text
    assert len(resp.content) > 0
    assert len(tts.calls) == 1
    name, kwargs = tts.calls[0]
    assert name == function
    assert kwargs["text"] == "hello"
    assert kwargs["streaming"] is stream
    for key, value in arguments.items():
        assert kwargs[key] == value


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_generation_runs_under_an_api_origin_session(stream):
    """Buffered too: Lightning emits progressive chunks whatever ``streaming``
    says, and only the API-origin gate keeps them off the desktop speakers."""
    app, tts, app_ref = _build(stream=stream)
    resp = await _speak(app, "Sarira-F", stream=stream)
    assert resp.status_code == 200
    sid = tts.calls[0][1]["session_id"]
    assert sid and sid in tts.api_sessions_during_call
    assert app_ref._api_origin_sessions == set()  # released afterwards


@pytest.mark.asyncio
async def test_misconfigured_voice_is_a_400_and_generates_nothing():
    app, tts, _ = _build()
    resp = await _speak(app, "TunedBroken")
    assert resp.status_code == 400
    assert "TunedBroken" in resp.json()["detail"]
    assert tts.calls == []


# --- the service carries the caller's session id for every voice type ------ #


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def service(qapp):
    from myvoice.models.app_settings import AppSettings
    from myvoice.models.service_enums import ServiceStatus
    from myvoice.services.qwen_tts_service import QwenTTSService

    svc = QwenTTSService(device="cpu", dtype="float32", app_settings=AppSettings())
    svc.status = ServiceStatus.RUNNING
    svc._executor = ThreadPoolExecutor(max_workers=1)
    svc._lightning_enabled = False
    seen = []

    async def _capture(request, mode):
        seen.append(request)
        return SimpleNamespace(success=True, error_message=None)

    svc._dispatch_by_streaming_mode = _capture
    svc.seen = seen
    yield svc
    svc._executor.shutdown(wait=False)


@pytest.mark.asyncio
async def test_voice_clone_request_carries_session_id(service, tmp_path):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")
    await service.generate_voice_clone(
        text="hi", ref_audio=clip, ref_text="hello", streaming=False, session_id="api-1"
    )
    assert service.seen[0].session_id == "api-1"


@pytest.mark.asyncio
async def test_voice_design_request_carries_session_id(service):
    await service.generate_voice_design(
        text="hi", voice_description="old wizard", streaming=False, session_id="api-2"
    )
    assert service.seen[0].session_id == "api-2"


@pytest.mark.asyncio
async def test_optimized_voice_request_carries_session_id(service, tmp_path):
    await service.generate_optimized_voice(
        text="hi", checkpoint_path=tmp_path, speaker_name="x", streaming=False,
        session_id="api-3",
    )
    assert service.seen[0].session_id == "api-3"


@pytest.mark.asyncio
async def test_embedding_voice_request_carries_session_id(service, tmp_path, monkeypatch):
    import torch

    embedding = tmp_path / "embedding.pt"
    torch.save({"placeholder": True}, str(embedding))
    prompt = SimpleNamespace(ref_code=None, ref_spk_embedding=None, ref_text="hello")
    monkeypatch.setattr(service, "_resolve_emotion_embedding_path", lambda path, emotion: embedding)
    monkeypatch.setattr(service, "_normalize_voice_clone_prompt", lambda raw: prompt)
    await service.generate_with_embedding(
        text="hi", embedding_path=embedding, emotion="neutral", streaming=False,
        session_id="api-4",
    )
    assert service.seen[0].session_id == "api-4"


@pytest.mark.asyncio
async def test_lightning_studio_voice_carries_session_id(service, tmp_path, monkeypatch):
    import torch

    embedding = tmp_path / "embedding.pt"
    torch.save({"placeholder": True}, str(embedding))
    (tmp_path / "source_audio.wav").write_bytes(b"RIFF")
    prompt = SimpleNamespace(ref_code=None, ref_spk_embedding=None, ref_text="hello")
    monkeypatch.setattr(service, "_resolve_emotion_embedding_path", lambda path, emotion: embedding)
    monkeypatch.setattr(service, "_normalize_voice_clone_prompt", lambda raw: prompt)
    service._lightning_enabled = True
    service._generate_lightning = AsyncMock(return_value=SimpleNamespace(success=True))
    await service.generate_with_embedding(
        text="hi", embedding_path=embedding, emotion="neutral", session_id="api-5"
    )
    request = service._generate_lightning.await_args.args[0]
    assert request.session_id == "api-5"
