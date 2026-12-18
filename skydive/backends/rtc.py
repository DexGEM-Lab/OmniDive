"""Default RTC replacement policy configuration for streaming robot policies.

Round-3 and round-4 closed-loop LIBERO-10 measurements (docs/reports/51-*.md)
established that a full-range 3-step denoising replacement (N=3, warm_start_ratio=0,
no prefix guidance, reuse_text_kv=True) paired with a 2-tick committed action packet
cuts post-jump action age by ~200.5 ms (N3 vs N8) + ~57.5 ms (2-tick vs 4-tick) and
reduces stale post-jump commands 3x at half the replacement GPU cost with equal task
success. That policy ("rtc") is now the engine default for the policy-stream path,
while the prior cold N=8 + 4-tick control ("legacy") remains selectable by flag or
environment variable for A/B comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Mapping

ENV_PROFILE = "OMNIDIVE_RTC_PROFILE"
ENV_DENOISE_STEPS = "OMNIDIVE_RTC_DENOISE_STEPS"
ENV_COMMIT_PACKET = "OMNIDIVE_RTC_COMMIT_PACKET"
ENV_REUSE_TEXT_KV = "OMNIDIVE_RTC_REUSE_TEXT_KV"

DEFAULT_RTC_PROFILE = "rtc"


@dataclass(frozen=True)
class RTCPolicyConfig:
    """Resolved denoising and commit-packet settings for policy-stream control."""

    profile: str = DEFAULT_RTC_PROFILE
    denoise_steps: int = 3
    commit_packet: int = 2
    warm_start_ratio: float = 0.0
    reuse_text_kv: bool | None = True
    prefix_policy: bool = False
    rtc_anchors: int = 0

    def __post_init__(self) -> None:
        if not (1 <= int(self.denoise_steps) <= 32):
            raise ValueError(f"denoise_steps must be in 1..32, got {self.denoise_steps!r}")
        if not (0 <= int(self.commit_packet) <= 8):
            raise ValueError(f"commit_packet must be in 0..8, got {self.commit_packet!r}")
        if not (0.0 <= float(self.warm_start_ratio) <= 1.0):
            raise ValueError(f"warm_start_ratio must be in [0, 1], got {self.warm_start_ratio!r}")
        if int(self.rtc_anchors) < 0:
            raise ValueError(f"rtc_anchors must be >= 0, got {self.rtc_anchors!r}")

    def as_dict(self) -> dict[str, object]:
        return {
            "profile": self.profile,
            "denoise_steps": self.denoise_steps,
            "commit_packet": self.commit_packet,
            "warm_start_ratio": self.warm_start_ratio,
            "reuse_text_kv": self.reuse_text_kv,
            "prefix_policy": self.prefix_policy,
            "rtc_anchors": self.rtc_anchors,
        }

    @classmethod
    def resolve(
        cls,
        *,
        profile: str | None = None,
        denoise_steps: int | None = None,
        commit_packet: int | None = None,
        reuse_text_kv: bool | None = None,
        warm_start_ratio: float | None = None,
        prefix_policy: bool = False,
        rtc_anchors: int = 0,
        env: Mapping[str, str] | None = None,
    ) -> RTCPolicyConfig:
        """Resolve CLI overrides > env overrides > named profile defaults."""
        source = os.environ if env is None else env

        raw_profile = profile if profile is not None else source.get(ENV_PROFILE)
        chosen_profile = DEFAULT_RTC_PROFILE if not raw_profile else raw_profile.strip().lower()
        if chosen_profile not in POLICY_PROFILES:
            valid = ", ".join(sorted(POLICY_PROFILES))
            raise ValueError(f"Unknown RTC policy profile {chosen_profile!r}; expected one of: {valid}")
        base = POLICY_PROFILES[chosen_profile]

        resolved_steps = (
            int(denoise_steps)
            if denoise_steps is not None
            else _parse_env_int(source.get(ENV_DENOISE_STEPS), ENV_DENOISE_STEPS, base.denoise_steps)
        )
        resolved_packet = (
            int(commit_packet)
            if commit_packet is not None
            else _parse_env_int(source.get(ENV_COMMIT_PACKET), ENV_COMMIT_PACKET, base.commit_packet)
        )
        resolved_kv = (
            reuse_text_kv
            if reuse_text_kv is not None
            else _parse_env_bool(source.get(ENV_REUSE_TEXT_KV), ENV_REUSE_TEXT_KV, base.reuse_text_kv)
        )
        resolved_warm = base.warm_start_ratio if warm_start_ratio is None else float(warm_start_ratio)

        return cls(
            profile=chosen_profile,
            denoise_steps=resolved_steps,
            commit_packet=resolved_packet,
            warm_start_ratio=resolved_warm,
            reuse_text_kv=resolved_kv,
            prefix_policy=bool(prefix_policy),
            rtc_anchors=int(rtc_anchors),
        )


def _parse_env_int(raw: str | None, name: str, default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _parse_env_bool(raw: str | None, name: str, default: bool | None) -> bool | None:
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes", "on"):
        return True
    if norm in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (true/false/1/0), got {raw!r}")


POLICY_PROFILES: dict[str, RTCPolicyConfig] = {
    "rtc": RTCPolicyConfig(
        profile="rtc",
        denoise_steps=3,
        commit_packet=2,
        warm_start_ratio=0.0,
        reuse_text_kv=True,
        prefix_policy=False,
        rtc_anchors=0,
    ),
    "legacy": RTCPolicyConfig(
        profile="legacy",
        denoise_steps=8,
        commit_packet=4,
        warm_start_ratio=0.0,
        reuse_text_kv=True,
        prefix_policy=False,
        rtc_anchors=0,
    ),
}

DEFAULT_RTC_POLICY = POLICY_PROFILES[DEFAULT_RTC_PROFILE]
