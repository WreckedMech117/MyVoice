"""
Voice Design Studio Clone -> Refinement -> Save -> Voice Library round trip.

Bug (2026-12-05, v2.4.1 b67): a single-sample Clone saved with "Extract for
BOTH model tiers" wrote ``{voice}/neutral/1.7/embedding.pt`` and
``{voice}/neutral/0.6/embedding.pt``. The library scanner only treated a
voice as emotion-folder layout when it had >1 emotion or a flat
``{emotion}/embedding.pt``, so this voice fell into the legacy branch, was
pointed at a root ``embedding.pt`` that never exists, and was rejected on
every rescan. Same session: the extraction bar read 100 % before the first
(and only) extraction started, and a successful save gave no clear
completion prompt.

The tests below drive the real save handler into a real directory and then
run the real scanner over it, so the exact bug class (save layout vs scanner
expectation) is what is pinned.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QMessageBox

from myvoice.models.voice_profile import VoiceType
from myvoice.services.voice_profile_service import VoiceProfileManager
from myvoice.ui.dialogs.voice_design_studio import VoiceDesignStudioDialog
from myvoice.ui.dialogs.voice_design_studio.refinement_panel import RefinementPanel


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


class _SessionStub:
    """Minimal stand-in for SessionManager, rooted in tmp_path."""

    def __init__(self, root: Path, session_data: dict):
        self.session_dir = root
        self._data = session_data

    def get_emotion_embedding_path(self, emotion, tier=None):
        d = self.session_dir / "embeddings" / emotion
        if tier:
            d = d / tier
        d.mkdir(parents=True, exist_ok=True)
        return d / "embedding.pt"

    def get_emotion_source_audio_path(self, emotion):
        d = self.session_dir / "embeddings" / emotion
        d.mkdir(parents=True, exist_ok=True)
        return d / "source_audio.wav"

    def load_session_data(self):
        return self._data

    def save_session_data(self, **kwargs):
        pass


@pytest.fixture
def studio(qapp, tmp_path):
    """Dialog wired to a tmp session and a tmp voice_files/embeddings root."""
    tts = MagicMock()
    tts.get_quality_tier.return_value = "quality"
    dialog = VoiceDesignStudioDialog(tts_service=tts)

    session = _SessionStub(tmp_path / "session", {"clone_transcript": "hello there"})
    dialog._session_manager = session

    voice_files = tmp_path / "voice_files"
    (voice_files / "embeddings").mkdir(parents=True)
    dialog._get_embeddings_save_dir = lambda: voice_files / "embeddings"
    # The completion prompt is modal; tests assert it is called, not clicked.
    dialog._show_save_complete_prompt = MagicMock()

    yield dialog, session, voice_files
    dialog.deleteLater()


def _extract(session, emotion, tiers):
    for tier in tiers:
        session.get_emotion_embedding_path(emotion, tier=tier).write_bytes(b"PT")
    session.get_emotion_source_audio_path(emotion).write_bytes(b"RIFF")


def _scan(voice_files: Path) -> VoiceProfileManager:
    manager = VoiceProfileManager(auto_scan=False)
    manager.voice_directory = voice_files
    manager._scan_embeddings_directory()
    return manager


class TestCloneSaveAppearsInLibrary:

    def test_single_emotion_dual_tier_clone_is_loaded_by_scanner(self, studio):
        """The reported case: Neutral only, both tiers, no alternates."""
        dialog, session, voice_files = studio
        _extract(session, "neutral", ["1.7", "0.6"])

        dialog._on_refinement_save_requested("SydneySweeny", ["neutral"])

        voice_dir = voice_files / "embeddings" / "SydneySweeny"
        assert (voice_dir / "neutral" / "1.7" / "embedding.pt").exists()
        assert (voice_dir / "neutral" / "0.6" / "embedding.pt").exists()
        assert not (voice_dir / "embedding.pt").exists()

        profile = _scan(voice_files)._profiles.get("SydneySweeny")
        assert profile is not None, "saved clone must be visible to the library scan"
        assert profile.voice_type == VoiceType.EMBEDDING
        assert profile.checkpoint_path == voice_dir
        assert profile.available_emotions == ["neutral"]
        assert profile.available_tiers == {"neutral": ["1.7", "0.6"]}
        assert profile.transcription == "hello there"
        dialog._show_save_complete_prompt.assert_called_once_with("SydneySweeny")

    def test_single_emotion_single_tier_clone_is_loaded_by_scanner(self, studio):
        dialog, session, voice_files = studio
        _extract(session, "neutral", ["1.7"])

        dialog._on_refinement_save_requested("OneTier", ["neutral"])

        profile = _scan(voice_files)._profiles.get("OneTier")
        assert profile is not None
        assert profile.available_tiers == {"neutral": ["1.7"]}

    def test_replace_drops_stale_emotions_and_tiers(self, studio):
        dialog, session, voice_files = studio
        voice_dir = voice_files / "embeddings" / "Redo"
        (voice_dir / "happy" / "1.7").mkdir(parents=True)
        (voice_dir / "happy" / "1.7" / "embedding.pt").write_bytes(b"OLD")
        (voice_dir / "neutral" / "0.6").mkdir(parents=True)
        (voice_dir / "neutral" / "0.6" / "embedding.pt").write_bytes(b"OLD")
        _extract(session, "neutral", ["1.7"])

        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            dialog._on_refinement_save_requested("Redo", ["neutral"])

        assert not (voice_dir / "happy").exists()
        assert not (voice_dir / "neutral" / "0.6").exists()
        assert (voice_dir / "neutral" / "1.7" / "embedding.pt").read_bytes() == b"PT"
        assert not (voice_files / "embeddings" / ".Redo.saving").exists()

    def test_save_without_any_neutral_embedding_fails_and_keeps_old_voice(self, studio):
        dialog, session, voice_files = studio
        voice_dir = voice_files / "embeddings" / "Keep"
        (voice_dir / "neutral" / "1.7").mkdir(parents=True)
        (voice_dir / "neutral" / "1.7" / "embedding.pt").write_bytes(b"OLD")

        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            dialog._on_refinement_save_requested("Keep", ["neutral"])

        assert (voice_dir / "neutral" / "1.7" / "embedding.pt").read_bytes() == b"OLD"
        assert not (voice_files / "embeddings" / ".Keep.saving").exists()
        assert "Save failed" in dialog.refinement_panel.save_status.text()
        dialog._show_save_complete_prompt.assert_not_called()


    def test_stale_other_tier_from_earlier_run_is_not_saved(self, studio):
        """Session folder persists: an earlier dual-tier run left a 0.6 file.
        A later single-tier (1.7) run must save only 1.7."""
        dialog, session, voice_files = studio
        _extract(session, "neutral", ["1.7", "0.6"])  # earlier run's leftovers

        # Latest run: single tier, driven through the real completion path.
        dialog._batch_extraction_state = {
            'tasks': [("neutral", "quality", "1.7")], 'current_index': 0, 'total': 1,
            'emotions': ["neutral"], 'completed_emotions': set(),
            'succeeded_steps': 0, 'failed_steps': 0, 'extracted_tiers': {},
            'cancelled': False, 'dual_tier': False,
            'current_tier': "quality", 'current_tier_short': "1.7",
        }
        dialog._generate_refinement_preview = MagicMock()
        dialog._on_emotion_extraction_complete({
            'emotion': "neutral", 'tier': "quality", 'tier_short': "1.7",
            'embedding_path': session.get_emotion_embedding_path("neutral", tier="1.7"),
        })

        dialog._on_refinement_save_requested("Fresh", ["neutral"])

        voice_dir = voice_files / "embeddings" / "Fresh"
        assert (voice_dir / "neutral" / "1.7" / "embedding.pt").exists()
        assert not (voice_dir / "neutral" / "0.6").exists()
        assert _scan(voice_files)._profiles["Fresh"].available_tiers == {"neutral": ["1.7"]}


class TestScannerLayouts:

    def test_staging_folder_is_not_a_voice(self, tmp_path):
        voice_files = tmp_path / "voice_files"
        staging = voice_files / "embeddings" / ".Ghost.saving" / "neutral" / "1.7"
        staging.mkdir(parents=True)
        (staging / "embedding.pt").write_bytes(b"PT")

        assert _scan(voice_files)._profiles == {}

    def test_legacy_root_embedding_still_uses_root_file(self, tmp_path):
        voice_files = tmp_path / "voice_files"
        voice_dir = voice_files / "embeddings" / "Legacy"
        voice_dir.mkdir(parents=True)
        (voice_dir / "embedding.pt").write_bytes(b"PT")

        profile = _scan(voice_files)._profiles["Legacy"]
        assert profile.checkpoint_path == voice_dir / "embedding.pt"


class TestExtractionProgress:

    @pytest.fixture
    def panel(self, qapp):
        panel = RefinementPanel()
        yield panel
        panel.deleteLater()

    def test_single_step_starts_at_zero_not_hundred(self, panel):
        """The reported case: one sample, one step -> bar must not open at 100 %."""
        panel.set_extracting(True)
        panel.set_extraction_progress(0, 1, "neutral")
        assert panel.extract_progress.value() == 0
        assert "step 1 of 1" in panel.extract_status.text()

    def test_dual_tier_single_emotion_advances_by_step(self, panel):
        panel.set_extracting(True)
        panel.set_extraction_progress(0, 2, "neutral", tier_label="1.7B")
        assert panel.extract_progress.value() == 0
        panel.set_extraction_progress(1, 2, "neutral", tier_label="0.6B")
        assert panel.extract_progress.value() == 50
        assert "0.6B" in panel.extract_status.text()

    def test_finish_reports_failures_instead_of_success(self, panel):
        panel.finish_extraction(completed=1, failed=1)
        assert "1 failed" in panel.extract_status.text()
        assert "successfully" not in panel.extract_status.text()
