import json
import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from cinecut.cli import app

runner = CliRunner()


def test_doctor_command_json(monkeypatch: pytest.MonkeyPatch) -> None:
    result = runner.invoke(app, ["doctor", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    names = {item["name"] for item in payload["checks"]}
    assert {"ffmpeg", "ffprobe", "gemini_api_key", "local_gemma"} <= names

    human = runner.invoke(app, ["doctor"])
    assert human.exit_code == 0
    assert "cinecut doctor" in human.output

    blocked = runner.invoke(
        app,
        ["doctor", "--local-url", "https://demo.trycloudflare.com", "--json"],
    )
    assert blocked.exit_code == 0
    blocked_gemma = next(
        c
        for c in json.loads(blocked.output)["checks"]
        if c["name"] == "local_gemma"
    )
    assert blocked_gemma["ok"] is False
    assert "--allow-remote-gemma" in blocked_gemma["detail"]

    monkeypatch.setattr(
        httpx.Client,
        "get",
        lambda self, url: httpx.Response(
            200, json={"models": [{"name": "gemma4:12b"}]}
        ),
    )
    allowed = runner.invoke(
        app,
        [
            "doctor",
            "--local-url",
            "https://demo.trycloudflare.com",
            "--allow-remote-gemma",
            "--json",
        ],
    )
    assert allowed.exit_code == 0
    allowed_gemma = next(
        c
        for c in json.loads(allowed.output)["checks"]
        if c["name"] == "local_gemma"
    )
    assert allowed_gemma["ok"] is True
    assert "models=gemma4:12b" in allowed_gemma["detail"]

    repo_root = Path(__file__).resolve().parents[2]
    nb_path = repo_root / "notebooks" / "cinecut_colab.ipynb"
    assert nb_path.exists()
    nb_raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(nb_raw)
    assert nb["nbformat"] == 4
    assert "OLLAMA_MODELS" in nb_raw
    assert "/content/drive/MyDrive/cinecut/repo" in nb_raw
    assert "GIT_REF" in nb_raw
    assert "SYNC_FROM_GITHUB" in nb_raw
    assert "agy remote-control" in nb_raw
    assert "gemma4:12b" in nb_raw
    assert "gemma4:26b" in nb_raw
    assert "gemma4:31b" in nb_raw
    assert "--allow-remote-gemma" in nb_raw
    assert (
        repo_root / ".agents" / "skills" / "cinecut-colab" / "SKILL.md"
    ).exists()


def test_edit_missing_file_returns_nonzero(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "edit",
            "--video",
            str(tmp_path / "missing.mp4"),
            "--audio",
            str(tmp_path / "missing.wav"),
            "--vibe",
            "test",
            "--engine",
            "mock",
        ],
    )
    assert result.exit_code != 0


def test_composable_analyze_plan_render_dry_run(tmp_path: Path) -> None:
    video = tmp_path / "v.mp4"
    audio = tmp_path / "a.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2",
            "-c:a",
            "pcm_s16le",
            str(audio),
        ],
        check=True,
        capture_output=True,
    )

    out_dir = tmp_path / "stage"
    cache_dir = tmp_path / "cache"
    res_a = runner.invoke(
        app,
        [
            "analyze",
            "--video",
            str(video),
            "--audio",
            str(audio),
            "--duration",
            "2.0",
            "--cache-dir",
            str(cache_dir),
            "--out-dir",
            str(out_dir),
            "--json",
        ],
    )
    assert res_a.exit_code == 0, res_a.output
    a_info = json.loads(res_a.output)

    timeline_json = out_dir / "timeline.json"
    res_p = runner.invoke(
        app,
        [
            "plan",
            "--audio-json",
            a_info["audio_json"],
            "--shots-json",
            a_info["shots_json"],
            "--source-video",
            a_info["source_video"],
            "--render-video",
            a_info["render_video"],
            "--audio-wav",
            a_info["audio_wav"],
            "--vibe",
            "night run",
            "--engine",
            "mock",
            "--out-json",
            str(timeline_json),
            "--json",
        ],
    )
    assert res_p.exit_code == 0, res_p.output

    res_r = runner.invoke(
        app,
        [
            "render",
            "--timeline-json",
            str(timeline_json),
            "--out",
            str(tmp_path / "out.mp4"),
            "--otio",
            str(tmp_path / "out.otio"),
            "--dry-run-ffmpeg",
            "--json",
        ],
    )
    assert res_r.exit_code == 0, res_r.output
    r_info = json.loads(res_r.output)
    assert r_info["dry_run"] is True
    assert Path(r_info["otio"]).exists()

    bad_plan = runner.invoke(
        app,
        [
            "plan",
            "--audio-json",
            str(tmp_path / "missing.json"),
            "--shots-json",
            a_info["shots_json"],
            "--source-video",
            a_info["source_video"],
            "--render-video",
            a_info["render_video"],
            "--audio-wav",
            a_info["audio_wav"],
            "--vibe",
            "test",
        ],
    )
    assert bad_plan.exit_code == 1

    bad_render = runner.invoke(
        app,
        ["render", "--timeline-json", str(tmp_path / "missing_tl.json")],
    )
    assert bad_render.exit_code == 1

    res_v = runner.invoke(
        app,
        [
            "edit",
            "--video",
            str(video),
            "--audio",
            str(audio),
            "--vibe",
            "verbose run",
            "--engine",
            "mock",
            "--duration",
            "2.0",
            "--cache-dir",
            str(cache_dir),
            "--out",
            str(tmp_path / "v_out.mp4"),
            "--otio",
            str(tmp_path / "v_out.otio"),
            "--dry-run-ffmpeg",
            "--verbose",
        ],
    )
    assert res_v.exit_code == 0, res_v.output
    assert (cache_dir / "timeline.json").exists()

    res_rec = runner.invoke(
        app,
        [
            "recommend",
            "--video",
            str(video),
            "--vibe",
            "dramatic comeback",
            "--engine",
            "mock",
            "--count",
            "3",
            "--cache-dir",
            str(cache_dir),
            "--json",
        ],
    )
    assert res_rec.exit_code == 0, res_rec.output
    rec_data = json.loads(res_rec.output)
    assert len(rec_data["recommendations"]) == 3
    assert rec_data["recommendations"][0]["yt_search_query"].startswith(
        "ytsearch1:"
    )

    res_rec_tbl = runner.invoke(
        app,
        [
            "recommend",
            "--video",
            str(video),
            "--vibe",
            "dramatic comeback",
            "--engine",
            "mock",
            "--cache-dir",
            str(cache_dir),
        ],
    )
    assert res_rec_tbl.exit_code == 0, res_rec_tbl.output
    assert "cinecut song recommendations" in res_rec_tbl.output

    bad_sfx = runner.invoke(
        app,
        [
            "edit",
            "--video",
            str(video),
            "--audio",
            str(audio),
            "--vibe",
            "test",
            "--sfx-mix",
            "loud",
        ],
    )
    assert bad_sfx.exit_code != 0

    script_out = out_dir / "story.json"
    res_sc = runner.invoke(
        app,
        [
            "script",
            "--video",
            str(video),
            "--audio",
            str(audio),
            "--vibe",
            "football reel comeback",
            "--engine",
            "mock",
            "--duration",
            "2.0",
            "--cache-dir",
            str(cache_dir),
            "--out",
            str(script_out),
            "--json",
        ],
    )
    assert res_sc.exit_code == 0, res_sc.output
    assert script_out.exists()
    sc_data = json.loads(res_sc.output)
    assert sc_data["recommended_aspect"] == "9:16"

    res_two_pass = runner.invoke(
        app,
        [
            "edit",
            "--video",
            str(video),
            "--audio",
            str(audio),
            "--vibe",
            "football reel comeback",
            "--engine",
            "mock",
            "--two-pass",
            "--duration",
            "2.0",
            "--cache-dir",
            str(cache_dir),
            "--out",
            str(tmp_path / "tp.mp4"),
            "--otio",
            str(tmp_path / "tp.otio"),
            "--dry-run-ffmpeg",
            "--json",
        ],
    )
    assert res_two_pass.exit_code == 0, res_two_pass.output
    tp_data = json.loads(res_two_pass.output)
    assert tp_data["width"] == 1080
    assert tp_data["height"] == 1920
    assert Path(tp_data["script_json"]).exists()

    res_ext_script = runner.invoke(
        app,
        [
            "plan",
            "--audio-json",
            a_info["audio_json"],
            "--shots-json",
            a_info["shots_json"],
            "--source-video",
            a_info["source_video"],
            "--render-video",
            a_info["render_video"],
            "--audio-wav",
            a_info["audio_wav"],
            "--vibe",
            "night run",
            "--engine",
            "mock",
            "--script",
            str(script_out),
            "--out-json",
            str(out_dir / "ext_timeline.json"),
            "--json",
        ],
    )
    assert res_ext_script.exit_code == 0, res_ext_script.output

    # Verify early abort when source metadata conflicts with --subject.
    meta_dir = cache_dir / "meta_test"
    meta_dir.mkdir(parents=True, exist_ok=True)
    mismatch_vid = meta_dir / "video.mp4"
    mismatch_vid.write_bytes(video.read_bytes())
    (meta_dir / "source_meta.json").write_text(
        json.dumps({"title": "Real Madrid vs PSG Full Match Recap"}),
        encoding="utf-8",
    )
    aborted = runner.invoke(
        app,
        [
            "edit",
            "--video",
            str(mismatch_vid),
            "--audio",
            str(audio),
            "--vibe",
            "mbappe highlights",
            "--subject",
            "Mbappe",
            "--engine",
            "mock",
            "--duration",
            "2.0",
            "--cache-dir",
            str(cache_dir),
            "--dry-run-ffmpeg",
        ],
    )
    assert aborted.exit_code == 1
    assert "Video mismatch" in aborted.output

    overridden = runner.invoke(
        app,
        [
            "edit",
            "--video",
            str(mismatch_vid),
            "--audio",
            str(audio),
            "--vibe",
            "mbappe highlights",
            "--subject",
            "Mbappe",
            "--allow-mismatch",
            "--engine",
            "mock",
            "--duration",
            "2.0",
            "--cache-dir",
            str(cache_dir),
            "--out",
            str(tmp_path / "ov.mp4"),
            "--otio",
            str(tmp_path / "ov.otio"),
            "--dry-run-ffmpeg",
            "--json",
        ],
    )
    assert overridden.exit_code == 0, overridden.output
    assert (cache_dir / "video_brief.json").exists()
