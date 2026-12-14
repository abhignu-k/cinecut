import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx
import numpy as np
import pytest

from cinecut.ai.base import AIBackendError
from cinecut.ai.gemini import GeminiBackend
from cinecut.ai.gemma import GemmaBackend
from cinecut.ai.mock import MockBackend
from cinecut.ai.prompts import (
    _build_planning_payload,
    build_contact_sheets,
    build_video_brief_prompt,
    select_representative_shots,
    stitch_keyframe_strip,
)
from cinecut.schemas import (
    AspectPreset,
    AudioAnalysis,
    EditScript,
    EditTimelineDraft,
    GradePreset,
    RationalFPS,
    ScriptBeat,
    SectionLabel,
    ShotCatalog,
    ShotMetadata,
    SongRecommendation,
    SongRecommendationList,
    SongSection,
    TimelineClipDraft,
)


def _sample_inputs() -> tuple[AudioAnalysis, ShotCatalog]:
    audio = AudioAnalysis(
        duration_ms=6000,
        bpm=120.0,
        beats_ms=[0, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000],
        downbeats_ms=[0, 2000, 4000],
        sections=[
            SongSection(
                start_ms=0, end_ms=2000, label=SectionLabel.BUILDUP, energy=0.5
            ),
            SongSection(
                start_ms=2000, end_ms=6000, label=SectionLabel.DROP, energy=0.95
            ),
        ],
        selected_window_start_ms=0,
        selected_window_end_ms=4000,
    )
    catalog = ShotCatalog(
        source_path="proxy.mp4",
        video_fps=RationalFPS(num=30, den=1),
        shots=[
            ShotMetadata(
                shot_id="shot_0001",
                start_ms=0,
                end_ms=3000,
                motion_score=0.3,
                sharpness_score=80.0,
            ),
            ShotMetadata(
                shot_id="shot_0002",
                start_ms=3000,
                end_ms=7000,
                motion_score=0.95,
                sharpness_score=110.0,
            ),
        ],
    )
    return audio, catalog


def test_mock_backend_generates_valid_draft() -> None:
    audio, catalog = _sample_inputs()
    backend = MockBackend()
    draft = backend.generate_draft(audio, catalog, "F1 comeback")
    assert isinstance(draft, EditTimelineDraft)
    assert draft.clips[0].dst_start_ms == 0
    assert draft.clips[-1].dst_end_ms == 4000
    assert draft.recommended_grade == GradePreset.MOODY
    assert all(not c.use_sfx for c in draft.clips)

    sfx_cat = catalog.model_copy(update={"has_audio": True})
    sfx_draft = backend.generate_draft(audio, sfx_cat, "golden sunset triumph")
    assert sfx_draft.recommended_grade == GradePreset.WARM
    assert sfx_draft.clips[0].use_sfx is True
    assert sfx_draft.recommended_sfx_mix > 0.0

    amv_draft = backend.generate_draft(audio, sfx_cat, "bright anime amv")
    assert amv_draft.recommended_grade == GradePreset.CRISP
    assert all(not c.use_sfx for c in amv_draft.clips)
    assert amv_draft.recommended_sfx_mix == 0.0

    recs = backend.recommend_songs(catalog, "F1 comeback", count=5)
    assert len(recs.recommendations) == 5
    assert all(40 <= r.target_bpm <= 240 for r in recs.recommendations)
    assert all(
        r.yt_search_query.startswith("ytsearch1:") for r in recs.recommendations
    )


def test_gemini_response_schema_is_sdk_compatible() -> None:
    from google.genai import Client
    from google.genai import _transformers as t

    client = Client(api_key="dummy-key")
    assert t.t_schema(client._api_client, EditScript) is not None
    schema = t.t_schema(client._api_client, EditTimelineDraft)
    assert schema is not None


def test_gemini_backend_parses_structured_response() -> None:
    audio, catalog = _sample_inputs()
    expected = EditTimelineDraft(
        clips=[
            TimelineClipDraft(
                shot_id="shot_0002",
                src_start_ms=3000,
                src_end_ms=7000,
                dst_start_ms=0,
                dst_end_ms=4000,
            )
        ]
    )

    seen_models: list[object] = []

    class FakeModels:
        def generate_content(self, **kwargs: object) -> object:
            seen_models.append(kwargs.get("model"))
            return SimpleNamespace(text=expected.model_dump_json())

    fake_client = SimpleNamespace(models=FakeModels())
    backend = GeminiBackend(model="gemini-4-hydrogen", client=fake_client)
    draft = backend.generate_draft(audio, catalog, "aggressive overtakes")
    assert seen_models == ["gemini-4-hydrogen"]
    assert draft.clips[0].shot_id == "shot_0002"


def test_gemini_backend_retries_and_falls_back_on_503() -> None:
    audio, catalog = _sample_inputs()
    expected = EditTimelineDraft(
        clips=[
            TimelineClipDraft(
                shot_id="shot_0001",
                src_start_ms=0,
                src_end_ms=2000,
                dst_start_ms=0,
                dst_end_ms=2000,
            )
        ]
    )
    calls: list[str] = []

    class FlakyModels:
        def generate_content(self, **kwargs: object) -> object:
            model = str(kwargs["model"])
            calls.append(model)
            if model == "gemini-4-hydrogen":
                raise RuntimeError("503 UNAVAILABLE")
            return SimpleNamespace(text=expected.model_dump_json())

    backend = GeminiBackend(
        model="gemini-4-hydrogen",
        client=SimpleNamespace(models=FlakyModels()),
        max_retries=1,
        sleep_fn=lambda _: None,
    )
    draft = backend.generate_draft(audio, catalog, "test")
    assert calls == [
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
    ]
    assert draft.clips[0].shot_id == "shot_0001"


def test_gemma_backend_enforces_local_url_and_repairs_json() -> None:
    audio, catalog = _sample_inputs()

    with pytest.raises(AIBackendError, match="local"):
        GemmaBackend(local_url="https://api.openai.com")

    with pytest.raises(AIBackendError, match="https://"):
        GemmaBackend(
            local_url="http://remote-tunnel.trycloudflare.com",
            allow_remote=True,
        )

    valid_json = json.dumps(
        {
            "clips": [
                {
                    "shot_id": "shot_0001",
                    "src_start_ms": 0,
                    "src_end_ms": 2000,
                    "dst_start_ms": 0,
                    "dst_end_ms": 2000,
                }
            ]
        }
    )
    attempts = 0
    seen_num_ctx: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        req_body = json.loads(request.content.decode("utf-8"))
        seen_num_ctx.append(int(req_body["options"]["num_ctx"]))
        content = "{bad json" if attempts == 1 else valid_json
        return httpx.Response(200, json={"message": {"content": content}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    backend = GemmaBackend(
        local_url="https://demo.trycloudflare.com/",
        allow_remote=True,
        client=client,
    )
    assert backend.base_url == "https://demo.trycloudflare.com"
    draft = backend.generate_draft(audio, catalog, "night drive")
    assert attempts == 2
    assert seen_num_ctx == [16384, 16384]
    assert draft.clips[0].shot_id == "shot_0001"


def test_stitch_keyframe_strip(tmp_path: Path) -> None:
    paths: list[str] = []
    for i in range(3):
        img = np.full((60, 80, 3), 50 * (i + 1), dtype=np.uint8)
        p = tmp_path / f"kf_{i}.jpg"
        cv2.imwrite(str(p), img)
        paths.append(str(p))

    stitched = stitch_keyframe_strip(paths)
    assert stitched is not None
    assert len(stitched) > 100
    assert stitch_keyframe_strip([str(tmp_path / "missing.jpg")]) is None


def test_select_representative_shots_covers_late_climax() -> None:
    shots = [
        ShotMetadata(
            shot_id=f"shot_{i:02d}",
            start_ms=i * 1000,
            end_ms=(i + 1) * 1000,
            motion_score=0.95 if i == 18 else 0.1,
            sharpness_score=100.0 if i == 18 else 50.0,
        )
        for i in range(20)
    ]
    selected = select_representative_shots(shots, limit=6)
    ids = [s.shot_id for s in selected]
    assert len(selected) == 6
    assert "shot_00" in ids
    assert "shot_18" in ids
    assert "shot_19" in ids


def test_gemini_and_gemma_recommend_songs() -> None:
    _, catalog = _sample_inputs()
    rec = SongRecommendation(
        title="Outro",
        artist="M83",
        target_bpm=104,
        energy_arc="Ambient swell into soaring stadium crescendo",
        fit_reason="Pairs naturally with triumphant comebacks.",
        yt_search_query="ytsearch1:M83 - Outro audio",
    )
    expected = SongRecommendationList(recommendations=[rec])

    class FakeModels:
        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(text=expected.model_dump_json())

    gem = GeminiBackend(client=SimpleNamespace(models=FakeModels()))
    out_gem = gem.recommend_songs(catalog, "dramatic victory", count=1)
    assert out_gem.recommendations[0].artist == "M83"

    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        content = "{bad" if attempts == 1 else expected.model_dump_json()
        return httpx.Response(200, json={"message": {"content": content}})

    ol = GemmaBackend(
        client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    out_ol = ol.recommend_songs(catalog, "dramatic victory", count=1)
    assert attempts == 2
    assert out_ol.recommendations[0].title == "Outro"


def test_contact_sheets_and_mock_filters_low_quality(
    tmp_path: Path,
) -> None:
    shots: list[ShotMetadata] = []
    for i in range(20):
        kf = tmp_path / f"kf_{i}.jpg"
        cv2.imwrite(str(kf), np.full((60, 100, 3), 80 + i * 5, dtype=np.uint8))
        is_bad = i == 5
        shots.append(
            ShotMetadata(
                shot_id=f"shot_{i:04d}",
                start_ms=i * 1000,
                end_ms=(i + 1) * 1000,
                motion_score=0.9 if is_bad else 0.3 + (i % 5) * 0.1,
                sharpness_score=100.0,
                face_ratio=0.05 if i == 2 else 0.0,
                is_dark_or_flat=is_bad,
                shot_tag="low_quality" if is_bad else "action",
                keyframe_paths=[str(kf)],
            )
        )
    sheets = build_contact_sheets(shots, max_shots=18, cols=4, rows=4)
    assert len(sheets) == 2

    audio, _ = _sample_inputs()
    cat = ShotCatalog(
        source_path="proxy.mp4",
        video_fps=RationalFPS(num=30, den=1),
        shots=shots,
    )
    draft = MockBackend().generate_draft(audio, cat, "moody edit")
    assert all(c.shot_id != "shot_0005" for c in draft.clips)
    assert draft.script is not None
    assert draft.clips[0].script_beat_index is not None

    reel_script = MockBackend().generate_script(audio, cat, "football reel")
    assert reel_script.recommended_aspect == AspectPreset.VERTICAL_9_16
    cinema_script = MockBackend().generate_script(audio, cat, "cinema film")
    assert cinema_script.recommended_aspect == AspectPreset.AUTO

    gem_script = EditScript(
        logline="Build from calm tension into stadium roar.",
        arc_summary="Setup -> drop payoff.",
        recommended_aspect=AspectPreset.VERTICAL_9_16,
        recommended_grade=GradePreset.WARM,
        beats=[
            ScriptBeat(
                beat_index=1,
                section=SectionLabel.BUILDUP,
                dst_start_ms=0,
                dst_end_ms=2000,
                story_goal="Establish athlete",
                visual_direction="Hold closeup",
            ),
            ScriptBeat(
                beat_index=2,
                section=SectionLabel.DROP,
                dst_start_ms=2000,
                dst_end_ms=4000,
                story_goal="Release kinetic action",
                visual_direction="Beat cut montage",
            ),
        ],
    )

    class ScriptModels:
        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(text=gem_script.model_dump_json())

    gem = GeminiBackend(client=SimpleNamespace(models=ScriptModels()))
    out_script = gem.generate_script(audio, cat, "football reel")
    assert out_script.recommended_aspect == AspectPreset.VERTICAL_9_16

    def gemma_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"message": {"content": gem_script.model_dump_json()}},
        )

    ol = GemmaBackend(
        client=httpx.Client(transport=httpx.MockTransport(gemma_handler))
    )
    out_gemma_script = ol.generate_script(audio, cat, "football reel")
    assert len(out_gemma_script.beats) == 2

    two_pass_draft = MockBackend().generate_draft(
        audio, cat, "football reel", script=out_script
    )
    assert two_pass_draft.script == out_script

    # Ensure 1:1 thumbnail-to-candidate shot alignment and VideoBrief calls.
    payload = _build_planning_payload(
        audio, cat, "mbappe edit", candidate_limit=48, subject="Mbappe"
    )
    shots_val = payload["shots"]
    assert isinstance(shots_val, list) and len(shots_val) <= 48
    assert payload["subject_focus"] == "Mbappe"
    assert "Mbappe" in build_video_brief_prompt(
        10000, "football edit", source_title="test", subject="Mbappe"
    )

    mock_brief = MockBackend().summarize_video(
        b"jpeg",
        duration_ms=10000,
        vibe="mbappe edit",
        source_title="Kylian Mbappe Skills",
        subject="Mbappe",
    )
    assert mock_brief.matches_intent is True

    class BriefModels:
        def generate_content(self, **kwargs: object) -> object:
            return SimpleNamespace(text=mock_brief.model_dump_json())

    gem_brief = GeminiBackend(
        client=SimpleNamespace(models=BriefModels())
    ).summarize_video(
        b"jpeg", duration_ms=10000, vibe="mbappe", subject="Mbappe"
    )
    assert gem_brief.matches_intent is True

    gemma_brief = GemmaBackend(
        client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"message": {"content": mock_brief.model_dump_json()}},
                )
            )
        )
    ).summarize_video(
        b"jpeg", duration_ms=10000, vibe="mbappe", subject="Mbappe"
    )
    assert gemma_brief.matches_intent is True
