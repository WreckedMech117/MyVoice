"""The Lightning engine's licence notices ship with every build.

2.4.0 build 66 went out without them: the MIT licences of qwen3-tts.cpp and
ggml, and the Apache 2.0 licence of the converted model, require the notice to
travel with the binaries.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _read(relative: str) -> str:
    return (REPO / relative).read_text(encoding="utf-8")


def test_notice_file_names_every_component_with_its_licence_text():
    notices = _read("THIRD-PARTY-NOTICES.txt")
    for needle in (
        "qwen3-tts.cpp", "predict-woo", "ggml", "The ggml authors",
        "Qwen3-TTS-12Hz-0.6B-Base", "Permission is hereby granted, free of charge",
        "Apache License", "Version 2.0, January 2004", "Modified by the MyVoice project",
    ):
        assert needle in notices, needle


def test_installer_puts_the_notice_at_the_install_root():
    assert 'Source: "..\THIRD-PARTY-NOTICES.txt"; DestDir: "{app}"' in _read(
        "build_tools/installer.iss"
    )


def test_bundle_includes_the_lightning_licences_folder():
    assert "('bin', 'models', 'licenses')" in _read("build_tools/myvoice.spec")
    staging = _read("build_tools/stage_lightning.py")
    assert "THIRD-PARTY-NOTICES.txt" in staging and '"ggml-LICENSE.txt"' in staging


def test_portable_build_copies_the_notice_to_the_folder_root():
    assert '"THIRD-PARTY-NOTICES.txt"' in _read("build_tools/build_portable.py")
