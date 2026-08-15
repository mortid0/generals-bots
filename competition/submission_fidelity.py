"""Arena-fidelity driver for stdin/stdout competition agents.

Unlike :mod:`competition.matchup`, this module is deliberately strict about
the process boundary.  It is useful both as a library for stress matches and
as a small command-line protocol probe.  Game-action legality remains the
engine's responsibility: this harness validates only the five-integer reply
grammar and the timing/one-reply contract.
"""

from __future__ import annotations

import argparse
import enum
import math
import os
import re
import selectors
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator, Mapping, TextIO, TypeAlias


Action: TypeAlias = tuple[int, int, int, int, int]
CANONICAL_PASS: Action = (1, 0, 0, 0, 0)
_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1
_ACTION_RE = re.compile(
    rb"[ \t\r]*([+-]?[0-9]+)[ \t]+([+-]?[0-9]+)[ \t]+"
    rb"([+-]?[0-9]+)[ \t]+([+-]?[0-9]+)[ \t]+([+-]?[0-9]+)[ \t\r]*"
)
_VMHWM_RE = re.compile(rb"^VmHWM:[ \t]+([0-9]+)[ \t]+kB[ \t]*$", re.MULTILINE)
_MAX_PROC_STATUS_BYTES = 1 << 20


class FaultKind(str, enum.Enum):
    """A recoverable reply fault; each instance consumes one fault credit."""

    TIMEOUT = "late-or-missing-reply"
    MALFORMED = "malformed-reply"
    EXTRA = "extra-reply"
    STALE = "stale-reply"


class ForfeitKind(str, enum.Enum):
    """Terminal session outcomes."""

    CRASH = "crash"
    FAULT_LIMIT = "fault-limit"


@dataclass(frozen=True)
class HarnessConfig:
    """Timing and resource bounds for :class:`SubmissionHarness`."""

    first_deadline_s: float = 10.0
    later_deadline_s: float = 0.150
    fault_limit: int = 50
    extra_reply_grace_s: float = 0.002
    max_reply_bytes: int = 4096
    shutdown_timeout_s: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.first_deadline_s) or self.first_deadline_s <= 0:
            raise ValueError("first_deadline_s must be finite and positive")
        if not math.isfinite(self.later_deadline_s) or self.later_deadline_s <= 0:
            raise ValueError("later_deadline_s must be finite and positive")
        if self.fault_limit <= 0:
            raise ValueError("fault_limit must be positive")
        if not math.isfinite(self.extra_reply_grace_s) or self.extra_reply_grace_s < 0:
            raise ValueError("extra_reply_grace_s must be finite and nonnegative")
        if self.max_reply_bytes <= 0:
            raise ValueError("max_reply_bytes must be positive")
        if not math.isfinite(self.shutdown_timeout_s) or self.shutdown_timeout_s < 0:
            raise ValueError("shutdown_timeout_s must be finite and nonnegative")


@dataclass(frozen=True)
class TurnOutcome:
    """The adjudicated reply for one observation frame."""

    action: Action
    elapsed_s: float
    deadline_s: float
    faults: int
    fault: FaultKind | None = None
    forfeited: bool = False
    forfeit: ForfeitKind | None = None
    detail: str = ""


def parse_action_line(line: bytes | str) -> Action:
    """Parse exactly five signed ASCII int32 tokens from one reply line.

    Values are not checked for game legality here.  For example, an action
    type outside ``0..2`` is still syntactically valid and is left for the
    game engine to turn into a pass without a protocol fault.
    """

    if isinstance(line, str):
        try:
            encoded = line.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("action reply is not ASCII") from exc
    else:
        encoded = line
    if b"\n" in encoded:
        raise ValueError("parse_action_line expects exactly one line without LF")
    match = _ACTION_RE.fullmatch(encoded)
    if match is None:
        raise ValueError("action reply must contain exactly five ASCII integers")
    values = tuple(int(token) for token in match.groups())
    if any(value < _INT32_MIN or value > _INT32_MAX for value in values):
        raise ValueError("action integer is outside int32 range")
    return values  # type: ignore[return-value]


class _ReadKind(enum.Enum):
    LINE = enum.auto()
    OVERSIZE = enum.auto()
    EOF = enum.auto()


class _WriteKind(enum.Enum):
    COMPLETE = enum.auto()
    TIMEOUT = enum.auto()
    CRASH = enum.auto()


@dataclass(frozen=True)
class _ReadEvent:
    kind: _ReadKind
    line: bytes = b""


@dataclass(frozen=True)
class _DrainResult:
    events: tuple[_ReadEvent, ...]
    partial: bool

    @property
    def eof(self) -> bool:
        return any(event.kind is _ReadKind.EOF for event in self.events)

    @property
    def has_reply_data(self) -> bool:
        return self.partial or any(event.kind is not _ReadKind.EOF for event in self.events)


class _NonblockingLineReader:
    """Bounded line reader over a subprocess pipe."""

    def __init__(self, stream: BinaryIO, max_line_bytes: int):
        self._fd = stream.fileno()
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._fd, selectors.EVENT_READ)
        self._max_line_bytes = max_line_bytes
        self._buffer = bytearray()
        self._discard_oversize = False
        self._eof = False
        self._partial_at_eof = False
        os.set_blocking(self._fd, False)

    @property
    def has_partial(self) -> bool:
        return (
            bool(self._buffer)
            or self._discard_oversize
            or self._partial_at_eof
        )

    def close(self) -> None:
        self._selector.close()

    def _pop_event(self) -> _ReadEvent | None:
        if self._discard_oversize:
            newline = self._buffer.find(b"\n")
            if newline < 0:
                if self._eof:
                    self._partial_at_eof = True
                    self._discard_oversize = False
                    self._buffer.clear()
                    return _ReadEvent(_ReadKind.EOF)
                self._buffer.clear()
                return None
            del self._buffer[: newline + 1]
            self._discard_oversize = False

        newline = self._buffer.find(b"\n")
        if newline >= 0:
            line = bytes(self._buffer[:newline])
            del self._buffer[: newline + 1]
            if len(line) > self._max_line_bytes:
                return _ReadEvent(_ReadKind.OVERSIZE)
            return _ReadEvent(_ReadKind.LINE, line)

        if len(self._buffer) > self._max_line_bytes:
            self._buffer.clear()
            self._discard_oversize = True
            return _ReadEvent(_ReadKind.OVERSIZE)

        if self._eof:
            # A partial, unterminated action is not a line.  Process exit is a
            # crash regardless of whether some bytes preceded the EOF.
            self._partial_at_eof = bool(self._buffer)
            self._buffer.clear()
            return _ReadEvent(_ReadKind.EOF)
        return None

    def _read_ready(self) -> None:
        while True:
            try:
                chunk = os.read(self._fd, 65536)
            except BlockingIOError:
                return
            if not chunk:
                self._eof = True
                return
            self._buffer.extend(chunk)
            if len(chunk) < 65536:
                return

    def read_until(self, deadline: float) -> _ReadEvent | None:
        while True:
            event = self._pop_event()
            if event is not None:
                return event
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if not self._selector.select(remaining):
                return None
            self._read_ready()

    def drain(self, wait_s: float = 0.0) -> _DrainResult:
        """Consume all output available now, optionally waiting once for more."""

        cutoff = time.monotonic() + wait_s
        events: list[_ReadEvent] = []
        waited = False
        while True:
            while (event := self._pop_event()) is not None:
                events.append(event)
                if event.kind is _ReadKind.EOF:
                    return _DrainResult(tuple(events), self.has_partial)

            timeout = max(0.0, cutoff - time.monotonic()) if not waited else 0.0
            ready = self._selector.select(timeout)
            waited = True
            if not ready:
                return _DrainResult(tuple(events), self.has_partial)
            self._read_ready()


class SubmissionHarness:
    """Drive one ``run.sh`` process under the documented arena reply rules."""

    def __init__(
        self,
        run_sh: str | Path,
        *,
        player_id: int,
        height: int,
        width: int,
        config: HarnessConfig | None = None,
        stderr: int | TextIO | None = None,
        env: Mapping[str, str] | None = None,
        unset_env: tuple[str, ...] = (),
    ):
        self.run_sh = Path(run_sh).resolve()
        if not self.run_sh.is_file():
            raise FileNotFoundError(self.run_sh)
        if player_id not in (0, 1):
            raise ValueError("player_id must be 0 or 1")
        if height <= 0 or width <= 0:
            raise ValueError("height and width must be positive")

        self.config = config or HarnessConfig()
        self.turns = 0
        self.faults = 0
        self.forfeited = False
        self.forfeit: ForfeitKind | None = None
        self._closed = False
        self.shutdown_forced = False
        self.exit_code: int | None = None
        self.trailing_stdout = False
        # Linux accounts the resident-set high-water mark in the process
        # itself. Retain it before shutdown so callers can bind resource
        # evidence to the exact subprocess that answered the wire protocol.
        # ``None`` is deliberately distinguishable from a measured zero.
        self.peak_rss_bytes: int | None = None
        self.rss_measurement_error: str | None = None
        self._stale_debt = 0
        self._unsolicited_pending = False
        self._pending_input = bytearray()

        if type(unset_env) is not tuple or any(
            type(name) is not str or not name or "\x00" in name or "=" in name
            for name in unset_env
        ):
            raise ValueError("unset_env must contain valid environment names")
        process_env = None
        if env is not None or unset_env:
            process_env = os.environ.copy()
            for name in unset_env:
                process_env.pop(name, None)
        if env is not None:
            process_env.update(env)
        self.process = subprocess.Popen(
            ["bash", str(self.run_sh)],
            cwd=str(self.run_sh.parent),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            bufsize=0,
            env=process_env,
        )
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        self._stdin_fd = self.process.stdin.fileno()
        os.set_blocking(self._stdin_fd, False)
        self._write_selector = selectors.DefaultSelector()
        self._write_selector.register(self._stdin_fd, selectors.EVENT_WRITE)
        self._reader = _NonblockingLineReader(self.process.stdout, self.config.max_reply_bytes)
        self._pending_input.extend(f"{player_id} {height} {width}\n".encode("ascii"))
        handshake_deadline = time.monotonic() + self.config.first_deadline_s
        if self._flush_input(handshake_deadline) is not _WriteKind.COMPLETE:
            self._set_forfeit(ForfeitKind.CRASH)
        self._sample_peak_rss()

    def __enter__(self) -> SubmissionHarness:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _set_forfeit(self, kind: ForfeitKind) -> None:
        self.forfeited = True
        self.forfeit = kind

    def _sample_peak_rss(self) -> None:
        """Sample the kernel-maintained VmHWM counter for this exact child.

        VmHWM is cumulative over the process lifetime, so a successful sample
        immediately before orderly shutdown captures the true peak without a
        lossy polling thread. Failures remain explicit and are never replaced
        by an estimate.
        """

        status = Path(f"/proc/{self.process.pid}/status")
        try:
            payload = status.read_bytes()
            if len(payload) > _MAX_PROC_STATUS_BYTES:
                raise ValueError("/proc status exceeds the bounded read limit")
            matches = _VMHWM_RE.findall(payload)
            if len(matches) != 1:
                raise ValueError("/proc status does not contain exactly one VmHWM")
            kibibytes = int(matches[0], 10)
            measured = kibibytes * 1024
            if measured < 0:
                raise ValueError("VmHWM is negative")
        except (OSError, ValueError) as error:
            if self.peak_rss_bytes is None:
                detail = str(error).strip()
                self.rss_measurement_error = type(error).__name__ + (
                    f": {detail}" if detail else ""
                )
            return
        self.peak_rss_bytes = max(self.peak_rss_bytes or 0, measured)
        self.rss_measurement_error = None

    @property
    def stale_replies_due(self) -> int:
        """Number of timed-out replies that must be discarded before accepting one."""

        return self._stale_debt

    def _flush_input(self, deadline: float) -> _WriteKind:
        """Write queued handshake/frame bytes without exceeding ``deadline``."""

        while self._pending_input:
            if time.monotonic() >= deadline:
                return _WriteKind.TIMEOUT
            if self.process.poll() is not None:
                return _WriteKind.CRASH
            try:
                written = os.write(self._stdin_fd, self._pending_input)
            except BlockingIOError:
                written = 0
            except (BrokenPipeError, OSError):
                return _WriteKind.CRASH
            if written:
                del self._pending_input[:written]
                continue

            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self._write_selector.select(remaining):
                return _WriteKind.TIMEOUT
        return _WriteKind.COMPLETE

    def _discard_expected_stale(self, events: tuple[_ReadEvent, ...]) -> tuple[_ReadEvent, ...]:
        """Pay stale debt with complete lines, returning unsolicited events."""

        unsolicited: list[_ReadEvent] = []
        for event in events:
            if event.kind is _ReadKind.EOF:
                continue
            if self._stale_debt:
                self._stale_debt -= 1
            else:
                unsolicited.append(event)
        return tuple(unsolicited)

    def _timeout_outcome(
        self,
        start: float,
        deadline_s: float,
        late_events: tuple[_ReadEvent, ...] = (),
        detail: str = "",
    ) -> TurnOutcome:
        # A timed-out observation may still produce one line.  Never allow it
        # to become a later turn's action, but do not charge a second fault
        # when that expected stale line is eventually discarded.
        self._stale_debt += 1
        if self._discard_expected_stale(late_events):
            self._unsolicited_pending = True
        return self._fault_outcome(start, deadline_s, FaultKind.TIMEOUT, detail)

    def _crash_outcome(self, start: float, deadline_s: float, detail: str) -> TurnOutcome:
        self._set_forfeit(ForfeitKind.CRASH)
        return TurnOutcome(
            action=CANONICAL_PASS,
            elapsed_s=time.monotonic() - start,
            deadline_s=deadline_s,
            faults=self.faults,
            forfeited=True,
            forfeit=ForfeitKind.CRASH,
            detail=detail,
        )

    def _fault_outcome(
        self, start: float, deadline_s: float, fault: FaultKind, detail: str = ""
    ) -> TurnOutcome:
        self.faults += 1
        if self.faults >= self.config.fault_limit:
            self._set_forfeit(ForfeitKind.FAULT_LIMIT)
        return TurnOutcome(
            action=CANONICAL_PASS,
            elapsed_s=time.monotonic() - start,
            deadline_s=deadline_s,
            faults=self.faults,
            fault=fault,
            forfeited=self.forfeited,
            forfeit=self.forfeit,
            detail=detail,
        )

    def request(self, observation_frame: bytes | str) -> TurnOutcome:
        """Send one frame and adjudicate its one reply before the deadline."""

        if self._closed:
            raise RuntimeError("submission harness is closed")
        if self.forfeited:
            raise RuntimeError(f"submission has already forfeited ({self.forfeit.value})")

        deadline_s = self.config.first_deadline_s if self.turns == 0 else self.config.later_deadline_s
        self.turns += 1
        start = time.monotonic()
        deadline = start + deadline_s

        # Complete lines owed by earlier timed-out observations are discarded
        # without another fault.  Any other pre-observation output is truly
        # unsolicited and remains a stale-reply fault.
        preflight = self._reader.drain()
        if preflight.eof or self.process.poll() is not None:
            return self._crash_outcome(start, deadline_s, "agent exited before observation")
        stale = self._unsolicited_pending
        self._unsolicited_pending = False
        if self._discard_expected_stale(preflight.events):
            stale = True
        if preflight.partial and self._stale_debt == 0:
            stale = True

        if isinstance(observation_frame, str):
            try:
                payload = observation_frame.encode("ascii")
            except UnicodeEncodeError as exc:
                raise ValueError("observation frame must be ASCII") from exc
        else:
            payload = observation_frame
        if not payload.endswith(b"\n"):
            payload += b"\n"

        # Preserve byte ordering after a partial write: an unsent suffix stays
        # ahead of the next observation in this queue.  The write and reply
        # share one wall-clock deadline.
        self._pending_input.extend(payload)
        write = self._flush_input(deadline)
        if write is _WriteKind.CRASH:
            return self._crash_outcome(start, deadline_s, "agent closed stdin")
        if write is _WriteKind.TIMEOUT:
            trailing = self._reader.drain(self.config.extra_reply_grace_s)
            if trailing.eof or self.process.poll() is not None:
                return self._crash_outcome(start, deadline_s, "agent exited during observation write")
            outcome = self._timeout_outcome(
                start,
                deadline_s,
                trailing.events,
                "observation write did not complete before deadline",
            )
            if trailing.partial and self._stale_debt == 0:
                self._unsolicited_pending = True
            return outcome

        event: _ReadEvent | None = None
        late_events: tuple[_ReadEvent, ...] = ()
        while True:
            candidate = self._reader.read_until(deadline)
            if candidate is None:
                break
            if candidate.kind is _ReadKind.EOF:
                return self._crash_outcome(start, deadline_s, "agent closed stdout")
            if time.monotonic() > deadline:
                late_events = (candidate,)
                break
            if self._stale_debt:
                self._stale_debt -= 1
                continue
            event = candidate
            break

        # A small bounded grace poll catches a bot that writes two action lines
        # in one flush.  Later output is caught as stale before the next frame.
        trailing = self._reader.drain(self.config.extra_reply_grace_s)
        if trailing.eof or self.process.poll() is not None:
            return self._crash_outcome(start, deadline_s, "agent exited after observation")

        if event is None:
            outcome = self._timeout_outcome(start, deadline_s, late_events + trailing.events)
            if trailing.partial and self._stale_debt == 0:
                self._unsolicited_pending = True
            return outcome
        if stale:
            return self._fault_outcome(start, deadline_s, FaultKind.STALE, "unsolicited output discarded")
        if event.kind is _ReadKind.OVERSIZE:
            return self._fault_outcome(start, deadline_s, FaultKind.MALFORMED, "reply line is too long")

        try:
            action = parse_action_line(event.line)
        except ValueError as exc:
            return self._fault_outcome(start, deadline_s, FaultKind.MALFORMED, str(exc))
        if trailing.has_reply_data:
            return self._fault_outcome(start, deadline_s, FaultKind.EXTRA, "more than one reply line")
        return TurnOutcome(
            action=action,
            elapsed_s=time.monotonic() - start,
            deadline_s=deadline_s,
            faults=self.faults,
        )

    def close(self) -> None:
        """Close stdin, then terminate an agent that does not exit promptly."""

        if self._closed:
            return
        self._closed = True
        self._sample_peak_rss()
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
        try:
            self.process.wait(timeout=self.config.shutdown_timeout_s)
        except subprocess.TimeoutExpired:
            self.shutdown_forced = True
            self.process.terminate()
            try:
                self.process.wait(timeout=self.config.shutdown_timeout_s)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.exit_code = self.process.returncode
        trailing = self._reader.drain()
        self.trailing_stdout = trailing.has_reply_data
        self._write_selector.close()
        self._reader.close()

    @property
    def closed_cleanly(self) -> bool:
        """Whether EOF produced an unforced successful process exit."""

        return bool(
            self._closed
            and not self.shutdown_forced
            and self.exit_code == 0
            and not self.trailing_stdout
        )


def iter_observation_frames(stream: TextIO, height: int) -> Iterator[str]:
    """Split a text stream into protocol frames for the command-line driver."""

    rows_per_frame = 3 * height
    while (scalars := stream.readline()) != "":
        rows = []
        for _ in range(rows_per_frame):
            row = stream.readline()
            if row == "":
                raise ValueError("truncated observation frame")
            rows.append(row)
        yield scalars + "".join(rows)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_sh", type=Path, help="agent run.sh to execute")
    parser.add_argument("--player-id", type=int, default=0)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--frames", type=Path, help="wire frames file (default: stdin)")
    parser.add_argument("--first-deadline", type=float, default=10.0, metavar="SECONDS")
    parser.add_argument("--later-deadline", type=float, default=0.150, metavar="SECONDS")
    parser.add_argument("--fault-limit", type=int, default=50)
    parser.add_argument("--extra-reply-grace", type=float, default=0.002, metavar="SECONDS")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    config = HarnessConfig(
        first_deadline_s=args.first_deadline,
        later_deadline_s=args.later_deadline,
        fault_limit=args.fault_limit,
        extra_reply_grace_s=args.extra_reply_grace,
    )
    source = args.frames.open() if args.frames is not None else sys.stdin
    try:
        with SubmissionHarness(
            args.run_sh,
            player_id=args.player_id,
            height=args.height,
            width=args.width,
            config=config,
        ) as harness:
            for outcome in (harness.request(frame) for frame in iter_observation_frames(source, args.height)):
                print(*outcome.action, flush=True)
                if outcome.fault is not None:
                    print(
                        f"[fidelity] fault={outcome.fault.value} count={outcome.faults} {outcome.detail}",
                        file=sys.stderr,
                    )
                if outcome.forfeited:
                    print(f"[fidelity] forfeit={outcome.forfeit.value}", file=sys.stderr)
                    return 2
    finally:
        if args.frames is not None:
            source.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
