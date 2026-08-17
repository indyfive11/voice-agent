"""Tests for the cold-boot JACK-open guard (config.probe_input_open_ready) + the output warm-up prime
(config.build_output_warmup_frame) — the Deep Code fix for the 2026-08-15 boot-deafness / no-sound-until-
tray-click / ~1s-replay symptoms.

FALSE-GREEN GUARD: the probe's whole point is that a PortAudio C-open can block ~600s and cannot be
interrupted in-loop, so it is run in a thread and abandoned on a join timeout. A test that mocks `open` to
return instantly proves nothing about that path. So the "blocked" fixtures here use a REAL time.sleep in a
REAL thread to exercise the join-timeout → abandon → retry-with-fresh-PyAudio path. (The cold-boot graph
race itself is NOT reproducible on a warm box — that remains unverified-against-live until a real reboot.)
"""

import time

import pyaudio

import config


class _FakeStream:
    def stop_stream(self):
        pass

    def close(self):
        pass


class _FakePyAudio:
    """Stand-in for pyaudio.PyAudio whose open() behavior is scripted per-attempt via a shared counter."""

    def __init__(self, behaviors):
        # behaviors: list consumed one per PyAudio() construction; each is ("ok"|"err"|"block", secs)
        self._behaviors = behaviors

    def get_format_from_width(self, w):
        return 8  # arbitrary paInt16-ish sentinel

    def open(self, **kwargs):
        which = self._behaviors.pop(0) if self._behaviors else ("ok", 0.0)
        kind, secs = which
        if kind == "block":
            time.sleep(secs)  # REAL block in a REAL thread → exercises the join-timeout/abandon path
            return _FakeStream()
        if kind == "err":
            raise OSError("simulated device-not-ready")
        return _FakeStream()

    def terminate(self):
        pass


def _install_fake(monkeypatch, behaviors):
    """Make each pyaudio.PyAudio() construction draw the next scripted behavior."""
    shared = list(behaviors)
    monkeypatch.setattr(pyaudio, "PyAudio", lambda: _FakePyAudio(shared))


def test_disabled_is_a_true_noop(monkeypatch):
    """per_attempt_secs<=0 → return True WITHOUT ever constructing PyAudio (byte-identical to legacy)."""
    called = {"n": 0}

    def _boom():
        called["n"] += 1
        raise AssertionError("PyAudio must not be constructed when the probe is disabled")

    monkeypatch.setattr(pyaudio, "PyAudio", _boom)
    assert config.probe_input_open_ready(
        24, channels=1, rate=16000, per_attempt_secs=0, deadline_secs=5
    ) is True
    assert called["n"] == 0


def test_opens_first_attempt(monkeypatch):
    _install_fake(monkeypatch, [("ok", 0.0)])
    assert config.probe_input_open_ready(
        24, channels=1, rate=16000, per_attempt_secs=1.0, deadline_secs=5
    ) is True


def test_blocks_then_succeeds(monkeypatch):
    """First open BLOCKS past the per-attempt timeout (thread abandoned), retry succeeds → True.
    This is the real cold-boot shape: the loop is never frozen, a later fresh attempt lands."""
    _install_fake(monkeypatch, [("block", 5.0), ("ok", 0.0)])
    t0 = time.monotonic()
    ok = config.probe_input_open_ready(
        24, channels=1, rate=16000, per_attempt_secs=0.2, deadline_secs=5
    )
    elapsed = time.monotonic() - t0
    assert ok is True
    # Proof the caller was NOT frozen for the full 5s block — it abandoned at ~0.2s and retried.
    assert elapsed < 3.0


def test_deadline_exhausts_returns_false(monkeypatch):
    """Every attempt blocks → the probe returns False within ~deadline (caller then exits for restart)."""
    _install_fake(monkeypatch, [("block", 5.0)] * 50)
    t0 = time.monotonic()
    ok = config.probe_input_open_ready(
        24, channels=1, rate=16000, per_attempt_secs=0.1, deadline_secs=0.4
    )
    elapsed = time.monotonic() - t0
    assert ok is False
    assert elapsed < 3.0  # bounded by the deadline, not by the 5s C-block


def test_open_error_retries_then_gives_up(monkeypatch):
    """A fast open ERROR (device transiently unavailable) is retried, then the deadline ends it → False."""
    _install_fake(monkeypatch, [("err", 0.0)] * 50)
    assert config.probe_input_open_ready(
        24, channels=1, rate=16000, per_attempt_secs=0.1, deadline_secs=0.3
    ) is False


# ---- output warm-up prime ----

def test_warmup_disabled_returns_none(monkeypatch):
    monkeypatch.delenv("AUDIO_OUTPUT_WARMUP_MS", raising=False)
    assert config.build_output_warmup_frame() is None
    monkeypatch.setenv("AUDIO_OUTPUT_WARMUP_MS", "0")
    assert config.build_output_warmup_frame() is None


def test_warmup_frame_shape(monkeypatch):
    monkeypatch.setenv("AUDIO_OUTPUT_WARMUP_MS", "300")
    monkeypatch.delenv("AUDIO_OUTPUT_SAMPLE_RATE", raising=False)
    monkeypatch.delenv("AUDIO_OUTPUT_CHANNELS", raising=False)
    f = config.build_output_warmup_frame()
    assert f is not None
    # 300ms @ 24000Hz mono s16 = 7200 samples * 2 bytes = all-zero silence
    assert f.sample_rate == 24000
    assert f.num_channels == 1
    assert len(f.audio) == int(24000 * 300 / 1000) * 1 * 2
    assert set(f.audio) == {0}


def test_warmup_frame_honors_rate_and_channels(monkeypatch):
    monkeypatch.setenv("AUDIO_OUTPUT_WARMUP_MS", "100")
    monkeypatch.setenv("AUDIO_OUTPUT_SAMPLE_RATE", "48000")
    monkeypatch.setenv("AUDIO_OUTPUT_CHANNELS", "2")
    f = config.build_output_warmup_frame()
    assert f.sample_rate == 48000 and f.num_channels == 2
    assert len(f.audio) == int(48000 * 100 / 1000) * 2 * 2
