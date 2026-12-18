"""Unit tests for Demo 2 RTC Policy C default wiring and A/B configurability."""

from __future__ import annotations

import numpy as np
from PIL import Image
import pytest

from demos.demo2_cosmos_libero import streamed_eval
from skydive.backends import (
    DEFAULT_RTC_POLICY,
    DEFAULT_RTC_PROFILE,
    POLICY_PROFILES,
    PolicyObservation,
    RTCPolicyConfig,
)
from skydive.framestore import StoredFrame


def _base_stream_argv(*extra: str) -> list[str]:
    return [
        "--stats",
        "/tmp/stats.json",
        "--output",
        "/tmp/out",
        "--mode",
        "streamed",
        "--align",
        "elapsed",
        "--backend",
        "policy-stream",
        "--admission",
        "urgent",
        *extra,
    ]


def test_rtc_policy_config_defaults_and_legacy_profile():
    assert DEFAULT_RTC_PROFILE == "rtc"
    assert DEFAULT_RTC_POLICY.denoise_steps == 3
    assert DEFAULT_RTC_POLICY.commit_packet == 2
    assert DEFAULT_RTC_POLICY.warm_start_ratio == 0.0
    assert DEFAULT_RTC_POLICY.reuse_text_kv is True
    assert DEFAULT_RTC_POLICY.prefix_policy is False

    resolved = RTCPolicyConfig.resolve(env={})
    assert resolved == DEFAULT_RTC_POLICY

    legacy = RTCPolicyConfig.resolve(profile="legacy", env={})
    assert legacy == POLICY_PROFILES["legacy"]
    assert legacy.denoise_steps == 8
    assert legacy.commit_packet == 4
    assert legacy.warm_start_ratio == 0.0
    assert legacy.reuse_text_kv is True


def test_rtc_policy_config_env_and_cli_precedence():
    env = {
        "OMNIDIVE_RTC_PROFILE": "legacy",
        "OMNIDIVE_RTC_DENOISE_STEPS": "6",
        "OMNIDIVE_RTC_COMMIT_PACKET": "3",
        "OMNIDIVE_RTC_REUSE_TEXT_KV": "false",
    }
    from_env = RTCPolicyConfig.resolve(env=env)
    assert from_env.profile == "legacy"
    assert from_env.denoise_steps == 6
    assert from_env.commit_packet == 3
    assert from_env.reuse_text_kv is False

    cli_wins = RTCPolicyConfig.resolve(
        profile="rtc",
        denoise_steps=4,
        commit_packet=1,
        reuse_text_kv=True,
        env=env,
    )
    assert cli_wins.profile == "rtc"
    assert cli_wins.denoise_steps == 4
    assert cli_wins.commit_packet == 1
    assert cli_wins.reuse_text_kv is True


def test_rtc_policy_config_validation():
    with pytest.raises(ValueError, match="Unknown RTC policy profile"):
        RTCPolicyConfig.resolve(profile="unknown", env={})
    with pytest.raises(ValueError, match="denoise_steps"):
        RTCPolicyConfig.resolve(denoise_steps=0, env={})
    with pytest.raises(ValueError, match="commit_packet"):
        RTCPolicyConfig.resolve(commit_packet=9, env={})
    with pytest.raises(ValueError, match="OMNIDIVE_RTC_REUSE_TEXT_KV"):
        RTCPolicyConfig.resolve(env={"OMNIDIVE_RTC_REUSE_TEXT_KV": "maybe"})


def test_streamed_eval_defaults_to_policy_c_and_allows_legacy_ab():
    default_opts = streamed_eval.parse_options(_base_stream_argv(), env={})
    assert default_opts.policy_profile == "rtc"
    assert default_opts.steps == 3
    assert default_opts.commit_packet == 2
    assert default_opts.warm_start_ratio == 0.0
    assert default_opts.reuse_text_kv is True
    assert default_opts.prefix_policy is False

    legacy_flag = streamed_eval.parse_options(
        _base_stream_argv("--policy-profile", "legacy"), env={}
    )
    assert legacy_flag.policy_profile == "legacy"
    assert legacy_flag.steps == 8
    assert legacy_flag.commit_packet == 4
    assert legacy_flag.reuse_text_kv is True

    legacy_env = streamed_eval.parse_options(
        _base_stream_argv(), env={"OMNIDIVE_RTC_PROFILE": "legacy"}
    )
    assert legacy_env.policy_profile == "legacy"
    assert legacy_env.steps == 8
    assert legacy_env.commit_packet == 4

    explicit_override = streamed_eval.parse_options(
        _base_stream_argv("--steps", "8", "--commit-packet", "4", "--no-reuse-text-kv"),
        env={},
    )
    assert explicit_override.steps == 8
    assert explicit_override.commit_packet == 4
    assert explicit_override.reuse_text_kv is False


def test_streamed_eval_legacy_backend_stays_backward_compatible():
    opts = streamed_eval.parse_options(
        ["--stats", "/tmp/stats.json", "--output", "/tmp/out", "--mode", "blocking"],
        env={},
    )
    assert opts.backend == "legacy"
    assert opts.steps == 30
    assert opts.commit_packet == 0
    assert opts.policy_profile is None

    with pytest.raises(SystemExit):
        streamed_eval.parse_options(
            [
                "--stats",
                "/tmp/stats.json",
                "--output",
                "/tmp/out",
                "--backend",
                "legacy",
                "--policy-profile",
                "rtc",
            ],
            env={},
        )


def test_backend_request_and_packet_ledger_wire_default_vs_legacy():
    handshake = {
        "image_resolution": [256, 512],
        "action_space": "frame_wise_relative_rot6d",
        "action_horizon": 16,
        "action_dim": 10,
        "domain_id": 5,
        "normalized_actions": True,
        "policy_variant": "official",
    }
    img = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
    frame = StoredFrame(
        frame_id=1,
        t_capture_ms=1000,
        t_recv_ms=1000,
        change_score=1.0,
        image=img,
        jpeg_bytes=b"",
    )
    obs = PolicyObservation(
        images={"agentview": frame, "wrist": frame},
        state=[],
        prompt="pick up the bowl",
        t_capture_ms=1000,
    )

    default_backend = streamed_eval.LiberoPolicyStreamBackend("ws://127.0.0.1:8000")
    default_backend.handshake = handshake
    default_req = default_backend.build_request(obs)
    assert default_req["sampling_params"] == {"num_inference_steps": 3, "reuse_text_kv": True}
    assert "warm_start_ratio" not in default_req["sampling_params"]
    assert "committed_actions" not in default_req["sampling_params"]

    legacy_backend = streamed_eval.LiberoPolicyStreamBackend(
        "ws://127.0.0.1:8000", policy=POLICY_PROFILES["legacy"]
    )
    legacy_backend.handshake = handshake
    legacy_req = legacy_backend.build_request(obs)
    assert legacy_req["sampling_params"] == {"num_inference_steps": 8, "reuse_text_kv": True}

    # Verify packet ledger length: 2 ticks under default Policy C vs 4 ticks under legacy.
    for profile, expected_packet in (("rtc", 2), ("legacy", 4)):
        opts = streamed_eval.parse_options(_base_stream_argv("--policy-profile", profile), env={})
        stream = streamed_eval.PolicyStream(ws=None, stats={}, horizon=8, max_age_ms=1500, align="elapsed")
        stream.packet_size = opts.commit_packet
        stream.capture_steps[1000] = 0
        chunk_event = {
            "obs_t_capture_ms": 1000,
            "normalized_rows": [[0.0] * 10 for _ in range(8)],
        }
        stream.actions.extend(
            (idx, [float(idx)] * 7, 1000, 100.0, chunk_event) for idx in range(8)
        )
        stream.issue_packet(0)
        assert sorted(stream.ledger.keys()) == list(range(expected_packet))
