"""MyVoice extensions to the local API: seed, voice rescan, model unload."""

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


class _TTS:
    def __init__(self, unload_result=(True, "")):
        self.calls = []
        self.unload_models = AsyncMock(return_value=unload_result)

    async def _generate(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            success=True, audio_data=np.zeros(2400, dtype=np.float32),
            sample_rate=24000, error_message=None,
        )

    generate_custom_voice = _generate
    generate_voice_clone = _generate


class _VoiceManager:
    def __init__(self):
        self.profiles = {"Ryan": _profile(VoiceType.BUNDLED)}
        self.rescans = 0

    def get_valid_profiles(self):
        return self.profiles

    async def force_rescan(self):
        self.rescans += 1
        self.profiles["NewClone"] = _profile(
            VoiceType.CLONED, file_path=Path("voices/NewClone.wav"), transcription="hi"
        )
        return {"valid_profiles": len(self.profiles)}


def _build(**tts_kwargs):
    refreshed = []
    app_ref = SimpleNamespace(
        _stream_hub=StreamHub(), _api_origin_sessions=set(),
        refresh_voice_lists=lambda: refreshed.append(True),
    )
    tts, voices = _TTS(**tts_kwargs), _VoiceManager()
    app = build_app(
        tts_service=tts, voice_manager=voices, app_ref=app_ref,
        settings_provider=lambda: SimpleNamespace(http_api_key="secret"),
        controller=SimpleNamespace(_active_stream_tasks=set()),
    )
    return app, tts, voices, refreshed


def _client(app, key="secret"):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1", headers=headers
    )


# --- seed ------------------------------------------------------------------ #


@pytest.mark.asyncio
async def test_seed_is_forwarded_to_the_generation():
    app, tts, *_ = _build()
    async with _client(app) as client:
        resp = await client.post(
            "/v1/audio/speech",
            json={"input": "hi", "voice": "Ryan", "response_format": "pcm", "seed": 1234},
        )
    assert resp.status_code == 200
    assert tts.calls[0]["seed"] == 1234


@pytest.mark.asyncio
async def test_no_seed_means_no_seed_argument():
    app, tts, *_ = _build()
    async with _client(app) as client:
        await client.post(
            "/v1/audio/speech", json={"input": "hi", "voice": "Ryan", "response_format": "pcm"}
        )
    assert "seed" not in tts.calls[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [-1, 2**32, "abc"])
async def test_out_of_range_seed_is_422(bad):
    app, tts, *_ = _build()
    async with _client(app) as client:
        resp = await client.post(
            "/v1/audio/speech", json={"input": "hi", "voice": "Ryan", "seed": bad}
        )
    assert resp.status_code == 422
    assert tts.calls == []


# --- rescan ---------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_rescan_makes_a_new_voice_usable():
    app, tts, voices, refreshed = _build()
    async with _client(app) as client:
        before = await client.post(
            "/v1/audio/speech", json={"input": "hi", "voice": "NewClone"}
        )
        rescan = await client.post("/v1/voices/rescan")
        after = await client.post(
            "/v1/audio/speech", json={"input": "hi", "voice": "NewClone", "response_format": "pcm"}
        )
    assert before.status_code == 400
    assert rescan.status_code == 200
    assert {v["name"] for v in rescan.json()["voices"]} == {"Ryan", "NewClone"}
    assert voices.rescans == 1 and refreshed == [True]
    assert after.status_code == 200
    assert tts.calls[-1]["ref_audio"] == Path("voices/NewClone.wav")


@pytest.mark.asyncio
async def test_rescan_and_unload_require_the_key():
    app, tts, voices, _ = _build()
    async with _client(app, key="") as client:
        assert (await client.post("/v1/voices/rescan")).status_code == 401
        assert (await client.post("/v1/models/unload")).status_code == 401
    assert voices.rescans == 0
    tts.unload_models.assert_not_awaited()


# --- unload ---------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_unload_endpoint():
    app, tts, *_ = _build()
    async with _client(app) as client:
        resp = await client.post("/v1/models/unload")
    assert resp.status_code == 200 and resp.json()["status"] == "unloaded"
    tts.unload_models.assert_awaited_once()


@pytest.mark.asyncio
async def test_unload_refused_is_409_with_the_reason():
    app, *_ = _build(unload_result=(False, "engine busy"))
    async with _client(app) as client:
        resp = await client.post("/v1/models/unload")
    assert resp.status_code == 409 and resp.json()["detail"] == "engine busy"


# --- service --------------------------------------------------------------- #


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def service(qapp):
    from myvoice.models.app_settings import AppSettings
    from myvoice.services.core.base_service import ServiceStatus
    from myvoice.services.qwen_tts_service import QwenTTSService

    svc = QwenTTSService(device="cpu", dtype="float32", app_settings=AppSettings())
    svc.status = ServiceStatus.RUNNING
    svc._executor = ThreadPoolExecutor(max_workers=1)
    svc._request_semaphore = asyncio.Semaphore(1)
    svc._lightning_enabled = False
    svc._model_registry.unload_all = AsyncMock(return_value=True)
    yield svc
    svc._executor.shutdown(wait=False)


@pytest.mark.asyncio
async def test_unload_models_unloads_both_engines(service):
    engine = SimpleNamespace(is_loaded=True, unloads=0)

    def _unload():
        engine.unloads += 1
        engine.is_loaded = False

    engine.unload = _unload
    service._lightning_engine = engine
    assert await service.unload_models() == (True, "")
    assert engine.unloads == 1
    service._model_registry.unload_all.assert_awaited_once()


@pytest.mark.asyncio
async def test_unload_models_waits_for_the_line_in_flight(service):
    await service._request_semaphore.acquire()  # a generation holds the engine
    task = asyncio.ensure_future(service.unload_models())
    await asyncio.sleep(0.05)
    assert not task.done()
    service._model_registry.unload_all.assert_not_awaited()
    service._request_semaphore.release()
    assert await task == (True, "")


@pytest.mark.asyncio
async def test_unload_models_refuses_while_the_engine_is_stalled(service, monkeypatch):
    monkeypatch.setattr(service, "_engine_is_stalled", lambda: True)
    ok, reason = await service.unload_models()
    assert not ok and reason
    service._model_registry.unload_all.assert_not_awaited()


def test_seed_sampling_makes_torch_draws_repeat(service):
    import torch
    from myvoice.services.qwen_tts_service import QwenTTSRequest

    seeded = QwenTTSRequest(text="hi", seed=77)
    service._seed_sampling(seeded)
    first = torch.rand(8)
    torch.rand(8)  # another line's draws in between
    service._seed_sampling(seeded)
    assert torch.equal(first, torch.rand(8))

    service._seed_sampling(QwenTTSRequest(text="hi"))  # no seed: sequence untouched
    assert not torch.equal(first, torch.rand(8))


@pytest.mark.asyncio
async def test_public_entry_points_carry_the_seed(service, tmp_path):
    seen = []

    async def _capture(request, mode):
        seen.append(request)
        return SimpleNamespace(success=True, error_message=None)

    service._dispatch_by_streaming_mode = _capture
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF")
    await service.generate_custom_voice(text="hi", streaming=False, seed=5)
    await service.generate_voice_design(text="hi", voice_description="x", streaming=False, seed=6)
    await service.generate_voice_clone(
        text="hi", ref_audio=clip, ref_text="hello", streaming=False, seed=7
    )
    await service.generate_optimized_voice(
        text="hi", checkpoint_path=tmp_path, speaker_name="x", streaming=False, seed=8
    )
    assert [r.seed for r in seen] == [5, 6, 7, 8]


# --- Lightning engine ------------------------------------------------------ #


def test_engine_without_the_seed_export_refuses_a_seed_and_runs_unseeded():
    from myvoice.services.lightning.engine import LightningEngine, LightningError

    engine = LightningEngine(root=Path("unused"))
    engine._apply_seed(None)  # an ordinary line needs nothing from the DLL
    with pytest.raises(LightningError):
        engine._apply_seed(1)


def test_engine_passes_the_seed_to_the_dll():
    from myvoice.services.lightning.engine import LightningEngine

    calls = []
    engine = LightningEngine(root=Path("unused"))
    engine._can_seed = True
    engine._handle = 99
    engine._lib = SimpleNamespace(qwen3_tts_set_seed=lambda handle, seed: calls.append((handle, seed)))
    engine._apply_seed(2**32 + 5)
    assert calls == [(99, 5)]
