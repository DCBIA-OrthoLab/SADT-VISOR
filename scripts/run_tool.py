#!/usr/bin/env python3
"""Run a tool from the command line, in its own venv, chaining to others.

    scripts/run_tool.py ALI --input scan.nii.gz --model bundle/ --output-dir out/
    scripts/run_tool.py ASO --input cohort/ --reference gold/ --output-dir out/ \
        --automation Fully-Automated --landmark-models ALI_CBCT_Models

One script for every tool: the parser is built from `run()`'s signature, so there
is no per-tool CLI to keep in step with anything. A tool that takes a supervisor
gets one, and its `sup.run("ALI", ...)` re-enters THIS script with ALI's
interpreter -- which is what makes chaining work, and nesting with it:
`AREG -> ASO -> ALI` is three levels of the same recursion, no special case.

**Developer convenience, not the deployment path.** In production the server's
runner invokes tools and sequences them; this exists so the same thing can be
done from a checkout, with no server, no Docker and no network. It is also the
reference a supervisor implementation can be read off.

Two layers, one file:

1. any interpreter -- resolve `tools/<name>/.venv/bin/python` and re-exec;
2. the tool's own venv -- import the package, build the parser, call `run()`.

It also sets `SADT_PROGRESS_FILE`, which is how the SERVER asks a tool for
progress, and echoes every line a tool appends to it. A tool's progress
reporting is therefore exercised from a checkout, on the same channel it will
use in production, rather than only being discovered to be silent once it is
deployed.

Stdlib only and Python 3.9 compatible, for the same reason `describe.py` is: it
has to run inside whichever interpreter a tool pinned. The annotation vocabulary
is imported FROM describe.py rather than restated, so the CLI can never offer an
option the schema does not, or refuse one it does.

It is also the supervisor a desktop client embeds -- the 3D Slicer extension
runs tools through it on the clinician's machine -- so the same code chains
tools on Linux, macOS and Windows, from a terminal or from a GUI:

- `SADT_TOOLS_DIR` points it at a folder of tools other than this checkout's
  `tools/` (a client's download cache), with the same layout;
- `SADT_DATA_DIR` is the DATA root a tool finds its own models under, injected
  as `data_root` exactly as the server injects it;
- `start(tool, params, job_dir)` launches a run without blocking and returns a
  `Job` to poll for progress, read the result from, or cancel -- the whole
  chain of processes below it at once;
- a failure is written to the result file as `{"kind": "error", "type": ...,
  "message": ...}`, the callee's own type and message carried up every level
  of a chain, so the caller can show the reason rather than "see the log".
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import signal
import tempfile
import threading
import time
import traceback
import typing
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS.parent

# Where the tools live. A client that downloads them on demand keeps them in a
# cache of its own and names it here; every nested call inherits the variable,
# so a whole chain resolves its tools in the same place.
TOOLS_DIR_VARIABLE = "SADT_TOOLS_DIR"
TOOLS_DIR = (
    Path(os.environ[TOOLS_DIR_VARIABLE]).resolve()
    if os.environ.get(TOOLS_DIR_VARIABLE)
    else REPO_ROOT / "tools"
)

# The DATA root: `<root>/<tool>/models/...`, the layout `scripts/fetch_data.py`
# writes and the server reads. A tool that declares `data_root` is handed it, as
# the server's runner does, to find ITS OWN models -- so a caller never names
# its neighbour's. Unset, nothing is injected and such a tool asks for its model
# by name.
DATA_DIR_VARIABLE = "SADT_DATA_DIR"

# The chain of tools already running above a call, comma-separated, and how
# deep it may grow. The same variable and the same cap as the server's runner,
# so a chain refused there is refused here, by name, before it starts a process.
SUPERVISOR_CHAIN_VARIABLE = "SADT_SUPERVISOR_CHAIN"
MAX_SUPERVISOR_DEPTH = 10

# The interface a desktop client drives this supervisor through: `start()`, the
# `Job` it returns, the result file and its error record, SADT_TOOLS_DIR and
# SADT_DATA_DIR. A client reads it from a release before offering that release
# as an update, and offers only the levels it knows. Raise it in the commit that
# changes that interface in a way an existing client cannot follow; adding
# something a client may ignore does not need it.
#   1  the command line only (before `start()`)
#   2  start() / Job, structured errors, SADT_TOOLS_DIR, SADT_DATA_DIR
#   3  pauses: `stop_after`, SADT_PAUSE_DIR / SADT_RESUME, `ToolStopped`, `rewind_to`
SUPERVISOR_API = 3

# -- pauses (quality-control checkpoints) -----------------------------------
# The same contract the server's runner implements (VISOR-serve,
# server/execution/runner.py), reduced to what one machine needs: no admission,
# no measurements, no archive. The names below are pinned equal to the runner's
# by a test, because a tool and a client are written against one vocabulary.
STOP_AFTER_ARGUMENT = "stop_after"
STOP_PATH_SEPARATOR = "/"
# The stops addressed to THIS level, as JSON, handed down by the level above.
STOPS_VARIABLE = "SADT_STOP_AFTER"
# Set on a run that carries on from a pause: what a nested call already
# produced is read back instead of recomputed.
RESUME_VARIABLE = "SADT_RESUME"
# Where a pausable run keeps its steps, beside the job and outliving it. A
# client sets it on the ROOT run; the supervisor sets it for each nested call
# to that call's own folder. Unset: nothing is kept and nothing can pause.
PAUSE_DIR_VARIABLE = "SADT_PAUSE_DIR"
SUP_DIRNAME = "sup"
MEMO_FILE = "memo.json"
STOPPED_FILE = "stopped.json"
RESUME_DIRNAME = "resume"
STOPPED_AFTER_KEY = "stopped_after"
PASSED_STOPS_KEY = "passed_stops"
QUALITY_CONTROL_KIND = "quality_control"
_ALL_STEPS = frozenset({"*"})

sys.path.insert(0, str(SCRIPTS))
import describe  # noqa: E402  -- one annotation vocabulary, not two


class ToolNotBuilt(Exception):
    """The tool has no venv yet, and the message says how to make one."""


class ToolFailed(RuntimeError):
    """A supervised tool failed. Raised under the CALLEE's own class name.

    The server maps a failure by its class name, and a clinician reads the
    message: re-raising a nested failure as a generic error would lose both.
    `failure_class` builds a subclass named after the callee's exception, so
    `ToolInputError` raised three levels down is still `ToolInputError` here.
    """

    tool = None


def failure_class(type_name):
    """A `ToolFailed` subclass named `type_name`, the callee's exception class."""
    name = type_name if str(type_name).isidentifier() else "ToolFailed"
    return type(name, (ToolFailed,), {})


def write_result(path, payload):
    """Write a result file atomically: serialized first, then moved into place.

    A reader polling for it -- a GUI waiting on a run -- must never see half of one.
    """
    path = Path(path)
    body = json.dumps(payload)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(body, encoding="utf-8")
    os.replace(str(temporary), str(path))


def error_payload(error):
    return {"kind": "error", "type": type(error).__name__, "message": str(error)}


class QualityControlStop(BaseException):
    """A run stopping where it was ASKED to stop, which is not a failure.

    A BaseException on purpose, as in the server's runner: a tool cannot import
    this class, so it cannot write `except QualityControlStop: raise`, and every
    `except Exception` it wraps around a `sup.run()` would otherwise turn "the
    reader asked to stop here" into "that step failed".
    """

    def __init__(self, name):
        super().__init__("stopped after {}".format(name))
        self.name = name


class ToolStopped(Exception):
    """What `Job.result()` raises for a run that paused at a checkpoint.

    Not an error: the run is waiting to be carried on. `stopped_after` is the
    checkpoint as a caller can arm it again (`ASO/ALI_CBCT`), `produced` the
    step folders that ran, in order (`01_ASO`), `pause_dir` where they are, and
    `output_dir` the stopped tool's own output, or None.
    """

    def __init__(self, stopped_after, produced=(), pause_dir=None, output_dir=None):
        super().__init__("stopped after {}".format(stopped_after))
        self.stopped_after = stopped_after
        self.produced = tuple(produced)
        self.pause_dir = pause_dir
        self.output_dir = output_dir


def wanted_steps(value):
    """The steps a `stop_after` names: a `{step: ticked}` dict, a list, or True."""
    if value is True:
        return _ALL_STEPS
    if isinstance(value, dict):
        return {str(name) for name, on in value.items() if on}
    if isinstance(value, (list, tuple, set, frozenset)):
        return {str(name) for name in value}
    if isinstance(value, str) and value.strip():
        return {part.strip() for part in value.split(",") if part.strip()}
    return set()


def stops_inside(stops, tool):
    """The entries of `stops` addressed INSIDE a call to `tool`, its name taken off."""
    below = set()
    for entry in stops:
        head, separator, rest = str(entry).partition(STOP_PATH_SEPARATOR)
        if separator and rest and head == tool:
            below.add(rest)
    return below


def stop_path(tool, name):
    """Where a child stopped, said from the parent's side: `ASO` + `ALI_CBCT`."""
    return tool + STOP_PATH_SEPARATOR + name


def inherited_stops():
    raw = os.environ.get(STOPS_VARIABLE)
    if not raw:
        return set()
    try:
        entries = json.loads(raw)
    except ValueError:
        return set()
    return {str(entry) for entry in entries} if isinstance(entries, list) else set()


def passed_stops(pause_dir):
    """Every checkpoint this run already went past, oldest first."""
    try:
        recorded = json.loads((Path(pause_dir) / STOPPED_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    passed = recorded.get(PASSED_STOPS_KEY)
    return [str(entry) for entry in passed if entry] if isinstance(passed, list) else []


def record_stop(pause_dir, name):
    """Write down the checkpoint this run stands on, and the ones behind it.

    Cumulative: a resume disarms what the run went past, so a reader who armed
    two checkpoints can carry on past the first and still stop at the second.
    """
    try:
        passed = [entry for entry in passed_stops(pause_dir) if entry != name] + [name]
        (Path(pause_dir) / STOPPED_FILE).write_text(
            json.dumps({STOPPED_AFTER_KEY: name, PASSED_STOPS_KEY: passed}), encoding="utf-8")
    except OSError as error:
        sys.stderr.write("could not record the stop: {}\n".format(error))


def rewind_to(pause_dir, name):
    """Arm `name` again, and everything the run passed after it.

    Nothing is deleted and no memo is touched: the step's own result is what the
    reader is being sent back to LOOK at. False when the run never went past
    `name`, so a caller cannot wait for a checkpoint that will not come.
    """
    passed = passed_stops(pause_dir)
    if name not in passed:
        return False
    # A checkpoint INSIDE a callee (`ASO/ALI_CBCT`) is only reached by entering
    # the callee again, which its recorded answer would otherwise stand in for
    # (and stop at the bare `ASO` instead): forget the answer of every call on
    # the way in. What the callee recorded for its own steps is kept.
    directory = Path(pause_dir)
    for segment in name.split(STOP_PATH_SEPARATOR)[:-1]:
        entered = None
        root = directory / SUP_DIRNAME
        for candidate in sorted(root.iterdir()) if root.is_dir() else ():
            if candidate.name.partition("_")[2] == segment:
                entered = candidate
                try:
                    (candidate / MEMO_FILE).unlink()
                except OSError:
                    pass
        if entered is None:
            break
        directory = entered
    kept = passed[:passed.index(name)]
    try:
        (Path(pause_dir) / STOPPED_FILE).write_text(
            json.dumps({STOPPED_AFTER_KEY: kept[-1] if kept else "", PASSED_STOPS_KEY: kept}),
            encoding="utf-8")
    except OSError:
        return False
    return True


# ---------------------------------------------------------------------------
# Layer 1: find the tool's interpreter
# ---------------------------------------------------------------------------

def tool_root(name):
    """The folder of a tool: `tools/<name>`, or `tools/<group>/<name>` for a tool that lives in a grouping
    folder (`ALI_CBCT` is `tools/ALI/ALI_CBCT`). A path such as `ALI/ALI_CBCT` is taken as given. This is how
    the server names a tool, so a tool that calls another one by its name finds it here as well."""
    direct = TOOLS_DIR / name
    if (direct / "pyproject.toml").is_file():
        return direct
    grouped = sorted(path.parent for path in TOOLS_DIR.glob("*/" + name + "/pyproject.toml"))
    return grouped[0] if grouped else direct


def tool_python(name):
    """The interpreter of the tool's own `.venv`."""
    root = tool_root(name)
    if not root.is_dir():
        available = sorted(
            path.name for path in TOOLS_DIR.iterdir()
            if (path / "pyproject.toml").is_file()
        )
        raise ToolNotBuilt(
            "There is no tool called {!r} under tools/. Available: {}.".format(
                name, ", ".join(available) or "none"
            )
        )
    for relative in ("bin/python", "Scripts/python.exe"):
        candidate = root / ".venv" / relative
        if candidate.is_file():
            return candidate
    raise ToolNotBuilt(
        "tools/{0} has no .venv. Build it with `cd tools/{0} && uv sync`.".format(name)
    )


# ---------------------------------------------------------------------------
# Layer 2: the parser, built from run()'s signature
# ---------------------------------------------------------------------------

# Above this many, an argument's options are validated but not spelled into the
# usage line -- ALI's `landmarks` has 119 and argparse prints them all.
_MAX_LISTED_CHOICES = 8


def option_name(argument):
    """`output_dir` -> `--output-dir`."""
    return "--" + argument.replace("_", "-")


def add_argument(parser, name, parameter, hints):
    """One `run()` parameter as one command-line option.

    Everything the schema can express has a command-line spelling, and nothing
    else does: `describe.type_name` decides, so an annotation the server would
    refuse cannot be smuggled in through here.
    """
    kind, choices = describe.type_name(hints[name], "argument '{}'".format(name))
    required = parameter.default is parameter.empty
    default = None if required else parameter.default
    flag = option_name(name)

    if kind == "bool":
        # A flag and its negation, both present, because a tool's default may be
        # either -- `--no-skip-segmented` has to exist for `skip_segmented=True`.
        group = parser.add_mutually_exclusive_group(required=required)
        group.add_argument(flag, dest=name, action="store_true", default=default)
        group.add_argument(
            option_name("no_" + name), dest=name, action="store_false", default=default
        )
        return

    scalar = {"path": str, "str": str, "int": int, "float": float, "bool": str}
    # A long option list is still VALIDATED, just not printed: ALI publishes 119
    # landmarks, and argparse spells every one of them into the usage line.
    metavar = name.upper() if (not choices or len(choices) > _MAX_LISTED_CHOICES) else None
    help_text = (
        "one of: {}".format(", ".join(str(c) for c in choices))
        if choices and metavar
        else None
    )

    if kind.startswith("list["):
        element = kind[len("list["):-1]
        parser.add_argument(
            flag, dest=name, nargs="*", required=required, default=default,
            type=scalar[element], choices=choices, metavar=metavar, help=help_text,
        )
        return

    parser.add_argument(
        flag, dest=name, required=required, default=default,
        type=scalar[kind], choices=choices, metavar=metavar, help=help_text,
    )


def build_parser(run, name):
    signature, hints = describe.inspect.signature(run), typing.get_type_hints(run)
    parser = argparse.ArgumentParser(
        prog="run_tool.py {}".format(name),
        description=(describe.inspect.getdoc(run) or "").strip().splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    for argument, parameter in signature.parameters.items():
        if describe.is_supervisor(argument, parameter, hints):
            continue  # injected, never typed by a human
        add_argument(parser, argument, parameter, hints)
    return parser


def takes_injected(run, argument):
    """Whether `run()` declares the injected `argument`, by describe.py's own rule.

    By NAME: `describe.is_supervisor` answers for every injected argument, so
    asking it of each parameter in turn would take a tool that declares only
    `data_root` for one that wants a supervisor.
    """
    parameters = describe.inspect.signature(run).parameters
    if argument not in parameters:
        return False
    return describe.is_supervisor(argument, parameters[argument], typing.get_type_hints(run))


def takes_supervisor(run):
    """Whether `run()` declares a supervisor."""
    return takes_injected(run, describe.SUPERVISOR)


def takes_data_root(run):
    """Whether `run()` declares the DATA root it finds its own models under."""
    return takes_injected(run, describe.DATA_ROOT)


def coerce(value, annotation):
    """JSON has no path type, so paths travel as strings and become `Path` here.

    The same coercion `sadt_testkit._driver` and the server's runner apply. If
    the three ever disagree, a chain that works from the CLI breaks in
    production, so keep this boring and keep it matching.

    An empty string is ABSENCE and stays a string. `Path("")` is
    `PosixPath(".")` -- the current directory, and truthy -- so coercing the
    "not supplied" default of an optional path turns it into a real directory
    the tool then walks. Calling `run()` directly in Python keeps the `""` the
    signature declares, so coercing it here is also what makes the two paths
    disagree.
    """
    if annotation is Path:
        return Path(value) if value != "" else value
    if typing.get_origin(annotation) is list and typing.get_args(annotation) == (Path,):
        return [Path(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Progress: the same channel the server uses
# ---------------------------------------------------------------------------

PROGRESS_VARIABLE = "SADT_PROGRESS_FILE"

# How often the echo below looks for new lines. The server has its own knob for
# the same thing (`RUN_EVENT_POLL_SECONDS`); this one only has to be fast
# enough that a developer reads it as live.
PROGRESS_POLL_SECONDS = 0.25


def append_progress(fraction, message, path=None):
    """One event, appended to the file named in the environment. Never raises.

    The same few lines every tool carries in its own `progress.py`, restated
    here rather than imported: this script runs in the TOOL's venv, and
    importing the tool's copy would mean reaching into a package before the
    tool has been resolved. It is short enough that the duplication costs less
    than the coupling.
    """
    path = path or os.environ.get(PROGRESS_VARIABLE)
    if not path:
        return False
    try:
        if fraction is not None:
            fraction = round(min(1.0, max(0.0, float(fraction))), 4)
        line = json.dumps(
            {"fraction": fraction, "message": str(message)[:200]}
        ).encode("utf-8") + b"\n"
        handle = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(handle, line)
        finally:
            os.close(handle)
        return True
    except Exception:  # noqa: BLE001 -- telemetry must never fail a run
        return False


def fold_fraction(fraction, span):
    """A callee's own 0..1 placed inside the share of its caller's bar it was given.

    No span, no fraction: the callee's 0..1 says nothing about where the CALLER
    is, and passing it on unchanged is what made a chain's bar run backwards
    (0.2 for "predicting landmarks", then 0.0 for ALI's first scan). The message
    still goes through.
    """
    if fraction is None or not span:
        return None
    start, end = float(span[0]), float(span[1])
    return start + (end - start) * min(1.0, max(0.0, float(fraction)))


def relay_progress(source, target, span):
    """Copy the events a callee appends to `source` onto `target`, folded into `span`.

    Returns a callable that relays what is left and stops. Each level of a
    chain relays its own callees, so a fraction is folded once per level and
    lands on the top bar where it belongs.
    """
    stopping = threading.Event()

    def relay():
        seen = 0
        while True:
            done = stopping.is_set()
            try:
                with open(str(source), "r", encoding="utf-8") as handle:
                    text = handle.read()
            except OSError:
                text = ""
            lines = text.split("\n")[:-1]
            for line in lines[seen:]:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                append_progress(
                    fold_fraction(event.get("fraction"), span),
                    event.get("message", ""),
                    path=str(target),
                )
            seen = len(lines)
            if done:
                return
            time.sleep(PROGRESS_POLL_SECONDS)

    thread = threading.Thread(target=relay, daemon=True)
    thread.start()

    def stop():
        stopping.set()
        thread.join(timeout=5)

    return stop


def format_progress(event):
    """One event as one stderr line, in the shape `LocalSupervisor.log` uses."""
    fraction = event.get("fraction")
    share = " --%" if fraction is None else "{:>4.0%}".format(fraction)
    return "[progress]{} {}".format(share, event.get("message", ""))


def watch_progress():
    """Set `SADT_PROGRESS_FILE` and echo what a tool appends to it.

    Returns a callable that drains and stops. It is a no-op when the variable
    is ALREADY set -- a nested `sup.run()` re-enters this script with the
    parent's file in its environment, which is exactly the inheritance the
    server relies on for chain progress, and a second echo would print every
    event once per level of the chain.
    """
    if os.environ.get(PROGRESS_VARIABLE):
        return lambda: None

    directory = tempfile.mkdtemp(prefix="sadt_progress_")
    path = os.path.join(directory, "events.jsonl")
    open(path, "a", encoding="utf-8").close()
    os.environ[PROGRESS_VARIABLE] = path

    stopping = threading.Event()

    def echo():
        seen = 0
        while True:
            done = stopping.is_set()
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    text = handle.read()
            except OSError:
                text = ""
            # COMPLETE lines only: whatever follows the last newline is a write
            # still in flight, and consuming it would lose the event rather
            # than print it late. Each event is one write, so this is at most
            # one poll behind.
            lines = text.split("\n")[:-1]
            for line in lines[seen:]:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # not ours, and not worth failing a run over
                sys.stderr.write(format_progress(event) + "\n")
                sys.stderr.flush()
            seen = len(lines)
            if done:
                return
            time.sleep(PROGRESS_POLL_SECONDS)

    # A daemon: an echo of telemetry must never be the reason the process
    # refuses to exit after the tool has returned.
    thread = threading.Thread(target=echo, daemon=True)
    thread.start()

    def stop():
        stopping.set()
        thread.join(timeout=5)
        os.environ.pop(PROGRESS_VARIABLE, None)
        shutil.rmtree(directory, ignore_errors=True)

    return stop


# ---------------------------------------------------------------------------
# The supervisor
# ---------------------------------------------------------------------------

# The step folders the supervisor of THIS process ran or replayed, in order: what
# a stop reports as `produced`. A process is one level, so one list is enough.
_SLOTS_SEEN = []
# The stopped tool's own output folder, for the same report.
_ROOT_OUTPUT = []


def _restored(payload):
    """A result file's payload as `run()` returned it: a `Path` or a dict of them."""
    if payload["kind"] == "path":
        return Path(payload["value"])
    return {key: Path(value) for key, value in payload["value"].items()}


class LocalSupervisor:
    """What a tool receives as `sup`, backed by sibling venvs on this machine.

    Five members and nothing more, matching what the server injects and what the
    tools' tests fake. A tool cannot tell the three apart, which is the point:
    nothing here is imported by a tool, and no shared package exists.

    `run()` re-enters this script rather than importing anything, so the callee
    gets its own interpreter and its own dependency set -- and its own
    supervisor, which is how nesting works without a special case.
    """

    def __init__(self, out, tmp, depth=0, chain=(), stops=(), keep=None):
        # Resolved, because `run()` below starts the callee from a NEUTRAL
        # working directory -- which is what makes "writes only under
        # output_dir" testable -- and a relative path handed across that
        # boundary resolves against the wrong place.
        self.out = Path(out).resolve()
        self.tmp = Path(tmp).resolve()
        self._depth = depth
        # The tools running above the callee, this one last.
        self._chain = list(chain)
        # Where the caller asked this run to stop: tool names it calls, names it
        # declared itself, and `Tool/step` paths into one of those calls. Empty
        # on an ordinary run, which is what makes `declareQualityControl` free.
        self._stops = frozenset(stops)
        # Where this level keeps its steps (`sup/<NN>_<tool>/`), or None: a run
        # nobody can pause keeps nothing, exactly as before.
        self._keep = Path(keep).resolve() if keep else None
        self._calls = 0
        self._resuming = bool(os.environ.get(RESUME_VARIABLE))
        # Latched when a memo is missing or names another tool: the slots after
        # it were numbered by a run that took a different path.
        self._diverged = False

    def run(self, tool, **params):
        # The caller's span of its own bar (`_progress=(start, end)`). The
        # callee declares no such argument, so it is taken out here exactly as
        # the server's supervisor takes it out, and used to fold the callee's
        # progress into the caller's bar (see `relay_progress`).
        span = params.pop("_progress", None)
        if tool in self._chain:
            raise RecursionError(
                "{} is already running above this call: {}.".format(
                    tool, " -> ".join(self._chain + [tool])
                )
            )
        if len(self._chain) >= MAX_SUPERVISOR_DEPTH:
            raise RecursionError(
                "Supervised calls are nested deeper than {}: {}.".format(
                    MAX_SUPERVISOR_DEPTH, " -> ".join(self._chain + [tool])
                )
            )
        slot = None
        if self._keep is not None:
            # A pausable run keeps each call where a resume can find it, under a
            # name that says its position: `01_ALI_CBCT`.
            self._calls += 1
            slot = "{:02d}_{}".format(self._calls, tool)
            # Whether an earlier call of this level already ran for real (or was
            # corrected): this one is then not a half-done call to carry on but
            # one whose input may have changed, so nothing recorded under it may
            # be trusted.
            stale = self._diverged
            remembered = self._memo(slot, tool)
            if remembered is not None:
                if self._substitute(slot):
                    # A reader changed this step's output: everything that was
                    # computed from it afterwards is out of date.
                    self._diverged = True
                _SLOTS_SEEN.append(slot)
                if tool in self._stops:
                    raise QualityControlStop(tool)
                return _restored(remembered["result"])
            scratch = self._keep / SUP_DIRNAME / slot
            if stale:
                shutil.rmtree(str(scratch), ignore_errors=True)
            scratch.mkdir(parents=True, exist_ok=True)
            _SLOTS_SEEN.append(slot)
            for leftover in ("result.json", "result.json.tmp"):
                try:
                    (scratch / leftover).unlink()
                except OSError:
                    pass
        else:
            scratch = Path(tempfile.mkdtemp(prefix="sup_", dir=str(self.tmp)))
        self._say("running {}".format(tool))
        # A callee declares `output_dir` as required, and a caller does not name one: where a supervised
        # tool writes is the supervisor's, as on the server. A caller that does name one is obeyed.
        params.setdefault("output_dir", scratch / ("output" if slot is not None else "out"))
        params_file, result_file = scratch / "params.json", scratch / "result.json"
        params_file.write_text(json.dumps(_jsonable(params)), encoding="utf-8")

        environment = dict(os.environ, **{SUPERVISOR_CHAIN_VARIABLE: ",".join(self._chain)})
        # Only the entries addressed to this callee, its own name stripped; and
        # nothing at all when there are none, because the environment is a copy
        # of this process's and the callee would answer to names that mean
        # something else in its parent.
        inside = stops_inside(self._stops, tool)
        if inside:
            environment[STOPS_VARIABLE] = json.dumps(sorted(inside))
        else:
            environment.pop(STOPS_VARIABLE, None)
        if slot is not None:
            environment[PAUSE_DIR_VARIABLE] = str(scratch)
            if stale:
                # Recomputed from scratch: the callee must not replay what it
                # recorded for an input that has since changed.
                environment.pop(RESUME_VARIABLE, None)
        else:
            environment.pop(PAUSE_DIR_VARIABLE, None)
        stop_relay = None
        if os.environ.get(PROGRESS_VARIABLE):
            # A file of the callee's own, relayed onto ours folded into its span:
            # written straight to ours, its 0..1 would move OUR bar backwards.
            own = scratch / "progress.jsonl"
            own.write_text("", encoding="utf-8")
            environment[PROGRESS_VARIABLE] = str(own)
            stop_relay = relay_progress(own, os.environ[PROGRESS_VARIABLE], span)
        try:
            completed = subprocess.run(
                [
                    sys.executable, str(SCRIPTS / "run_tool.py"), tool,
                    "--params-file", str(params_file),
                    "--result-file", str(result_file),
                    "--depth", str(self._depth + 1),
                ],
                # Not captured: a nested tool's progress is the only sign of life
                # during a run that can take an hour, and swallowing it is how a
                # chain looks hung. Its result never comes back on stdout anyway.
                cwd=str(scratch),
                env=environment,
                **_QUIET
            )
        finally:
            if stop_relay is not None:
                stop_relay()
        result = None
        if result_file.is_file():
            result = json.loads(result_file.read_text(encoding="utf-8"))
        if result is not None and result.get("kind") == QUALITY_CONTROL_KIND:
            # A child that STOPPED exits 0 and writes a result like any other. It
            # is re-raised, re-qualified with the callee's name, so the stop
            # unwinds every level: only the ROOT ends up paused, and its
            # `stopped_after` is a path the caller can arm again verbatim.
            raise QualityControlStop(stop_path(tool, result.get(STOPPED_AFTER_KEY) or ""))
        if result is not None and result.get("kind") == "error":
            # The callee's own class name and message, so the level above (and
            # the clinician at the top) reads WHY, not that something below failed.
            error = failure_class(result.get("type", "ToolFailed"))(result.get("message", ""))
            error.tool = tool
            raise error
        if completed.returncode != 0 or result is None:
            raise ToolFailed(
                "{} failed (exit {}). Its error is above.".format(tool, completed.returncode)
            )
        produced = _restored(result)
        if slot is not None:
            self._remember(scratch, tool, result)
            # AFTER the child has finished: it has written everything it will
            # write and nothing has consumed it yet, which is the whole point
            # of stopping here.
            if tool in self._stops:
                raise QualityControlStop(tool)
        return produced

    def declareQualityControl(self, name, kind="view"):
        """Offer the caller a place to stop, here, and stop if they asked.

        `kind` is declarative (what a reader may do at this point) and read by
        describe.py, never here. Returns False and costs nothing when nothing was
        armed; it never returns True, because an armed name raises.
        """
        if name in self._stops:
            raise QualityControlStop(name)
        return False

    def _memo(self, slot, tool):
        """What this slot produced last time, or None to run it for real.

        Only on a resume, and only when the chain asks for the SAME tool at the
        SAME position: a correction can change an earlier decision, and a chain
        that diverged must not be handed a neighbour's answer.
        """
        if not self._resuming or self._diverged:
            return None
        try:
            remembered = json.loads(
                (self._keep / SUP_DIRNAME / slot / MEMO_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._diverged = True
            return None
        if remembered.get("tool") != tool:
            self._diverged = True
            return None
        return remembered

    def _remember(self, scratch, tool, result):
        try:
            (scratch / MEMO_FILE).write_text(
                json.dumps({"tool": tool, "result": result}), encoding="utf-8")
        except (OSError, TypeError) as error:
            # Costs the resume of this call, not the run.
            self._say("could not record {}: {}".format(tool, error))

    def _substitute(self, slot):
        """Lay what the reader corrected OVER what the step produced, file by file.

        Laid over and not swapped in, so a client sends only what changed; a file
        it does not send is left as the step wrote it.
        """
        staged = self._keep / RESUME_DIRNAME / slot
        if not staged.is_dir():
            return False
        produced = self._keep / SUP_DIRNAME / slot / "output"
        replaced = False
        for source in sorted(staged.rglob("*")):
            if source.is_file():
                target = produced / source.relative_to(staged)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(target))
                replaced = True
        shutil.rmtree(str(staged), ignore_errors=True)
        if replaced:
            self._forget_after(slot)
        return replaced

    def _forget_after(self, slot):
        """Drop every call of this level numbered after `slot`, memo and files.

        They were computed from what the reader has just changed, and a later
        resume must not read them back -- not in this attempt, which latches
        `_diverged`, and not in one that comes after a pause in between.
        """
        here = int(slot.partition("_")[0])
        root = self._keep / SUP_DIRNAME
        for candidate in sorted(root.iterdir()) if root.is_dir() else ():
            number = candidate.name.partition("_")[0]
            if number.isdigit() and int(number) > here:
                shutil.rmtree(str(candidate), ignore_errors=True)

    def progress(self, fraction, message):
        # To the file first, because that is where the SERVER's supervisor
        # puts it: the waypoints tools already call this with have to land in
        # the same place as their own `progress.py` events, or a chain would
        # report half of itself on one channel and half on the other. The echo
        # thread prints it, so writing to stderr here as well would double
        # every line.
        if not append_progress(fraction, message):
            self._say("{:.0%} {}".format(fraction, message))

    def log(self, message, level="info", user=False):
        # The server's supervisor writes this to the run's events, for the
        # operator or for the clinician. Here there is only the developer at
        # the terminal, so it is the same line with its level and audience on.
        self._say("{}{}: {}".format("(user) " if user else "", str(level).upper(), message))

    def _say(self, message):
        # stderr, never stdout: stdout carries a result when this script is
        # driven by another copy of itself.
        sys.stderr.write("{}[sup] {}\n".format("  " * self._depth, message))
        sys.stderr.flush()


def _jsonable(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def call(name, params, depth):
    """Import the tool, inject a supervisor if it wants one, call `run()`."""
    src = tool_root(name) / "src"
    run = describe.load_run(src, describe.find_package(src))
    hints = typing.get_type_hints(run)
    arguments = {
        key: coerce(value, hints[key]) for key, value in params.items() if key in hints
    }

    if takes_data_root(run) and os.environ.get(DATA_DIR_VARIABLE):
        arguments[describe.DATA_ROOT] = Path(os.environ[DATA_DIR_VARIABLE]).resolve()

    # Taken out before the tool sees it (it is not among the tool's hints): no
    # tool declares `stop_after`, it is published for anything that can stop.
    stops = wanted_steps(params.get(STOP_AFTER_ARGUMENT))
    stops = set() if stops is _ALL_STEPS else set(stops)
    # A nested level is armed by its parent, never by its parameters.
    stops |= inherited_stops()
    keep = os.environ.get(PAUSE_DIR_VARIABLE) or None
    if stops and keep is None:
        raise ValueError(
            "A run can only be asked to stop where {} says it keeps its steps; "
            "none was set.".format(PAUSE_DIR_VARIABLE))
    if keep and os.environ.get(RESUME_VARIABLE) and depth == 0:
        # The checkpoint this run stands on is the one it was told to carry on
        # past: only THAT one is disarmed, so a second one still stops it. The
        # root alone keeps this record: a callee is handed only the stops its
        # parent left armed, and a record of its own would disarm a checkpoint
        # the reader went BACK to.
        stops.difference_update(passed_stops(keep))
    _SLOTS_SEEN[:] = []
    _ROOT_OUTPUT[:] = [str(arguments["output_dir"])] if arguments.get("output_dir") else []

    if not takes_supervisor(run):
        return run(**arguments)

    output_dir = Path(arguments.get("output_dir", Path.cwd()))
    output_dir.mkdir(parents=True, exist_ok=True)
    # OUTSIDE output_dir, and removed afterwards. The supervisor's scratch is
    # not the tool's output, and leaving it there would put files in the one
    # directory the caller keeps -- the tool is held to writing only inside it,
    # so whatever drives the tool should not undo that from the other side.
    scratch = Path(tempfile.mkdtemp(prefix="sadt_run_tool_"))
    try:
        above = [item for item in os.environ.get(SUPERVISOR_CHAIN_VARIABLE, "").split(",") if item]
        arguments["sup"] = LocalSupervisor(
            out=output_dir, tmp=scratch, depth=depth, chain=above + [name],
            stops=stops, keep=keep,
        )
        return run(**arguments)
    finally:
        shutil.rmtree(str(scratch), ignore_errors=True)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        sys.stderr.write(
            "usage: run_tool.py <TOOL> [--help]\n\ntools: {}\n".format(
                ", ".join(sorted(
                    path.name for path in TOOLS_DIR.iterdir()
                    if (path / "pyproject.toml").is_file()
                ))
            )
        )
        return 2

    name, rest = argv[0], argv[1:]

    # Read in BOTH layers: a failure in either has to reach the result file a
    # caller is waiting on, or a GUI can only say "it failed, see the log".
    machine = argparse.ArgumentParser(add_help=False)
    machine.add_argument("--params-file")
    machine.add_argument("--result-file")
    machine.add_argument("--depth", type=int, default=0)
    known, remaining = machine.parse_known_args(rest)

    def fail(error, code):
        sys.stderr.write("{}: {}\n".format(name, error))
        if known.result_file:
            write_result(known.result_file, error_payload(error))
        return code

    try:
        interpreter = tool_python(name)
    except ToolNotBuilt as error:
        return fail(error, 2)

    # Layer 1 -> layer 2. Compared by VENV, not by interpreter: uv's venvs all
    # symlink `bin/python` to the same underlying CPython, so resolving the
    # binary makes every tool look like every other one -- and the callee would
    # then be imported into its CALLER's environment, which is precisely the
    # dependency mixing this repository exists to prevent. `sys.prefix` is the
    # venv root inside a venv, so it is the thing that actually differs.
    if Path(sys.prefix).resolve() != (tool_root(name) / ".venv").resolve():
        return subprocess.run(
            [str(interpreter), str(Path(__file__).resolve()), name] + rest, **_QUIET
        ).returncode

    # -- layer 2, inside the tool's venv ------------------------------------
    src = tool_root(name) / "src"
    try:
        run = describe.load_run(src, describe.find_package(src))
    except describe.SchemaError as error:
        return fail(error, 2)

    if known.params_file:
        # Driven by a supervisor: arguments as JSON, result to a file. Never
        # parsed off stdout -- these tools print progress bars and nnUNet
        # banners, and anything scraped from stdout breaks the first time a
        # dependency prints something new.
        params = json.loads(Path(known.params_file).read_text(encoding="utf-8"))
    else:
        try:
            params = vars(build_parser(run, name).parse_args(remaining))
        except describe.SchemaError as error:
            return fail(error, 2)

    stop_watching = watch_progress()
    try:
        result = call(name, params, known.depth)
    except QualityControlStop as stop:
        # Not a failure: the run did what it was told. The result says so, and
        # names the steps that ran, so a client can show them to a reader.
        sys.stderr.write("stopped after {}\n".format(stop.name))
        keep = os.environ.get(PAUSE_DIR_VARIABLE)
        if keep:
            record_stop(keep, stop.name)
        if known.result_file:
            write_result(known.result_file, {
                "kind": QUALITY_CONTROL_KIND,
                STOPPED_AFTER_KEY: stop.name,
                "produced": list(_SLOTS_SEEN),
                "output_dir": _ROOT_OUTPUT[0] if _ROOT_OUTPUT else None,
            })
        return 0
    except Exception as error:  # noqa: BLE001 -- reported, never swallowed
        traceback.print_exc()
        return fail(error, 1)
    finally:
        stop_watching()

    if known.result_file:
        write_result(known.result_file, result_payload(result))
    else:
        print(result if isinstance(result, (str, os.PathLike))
              else json.dumps(_jsonable(result), indent=2))
    return 0


def result_payload(result):
    """What `run()` returned, as the result file carries it.

    A path may come back as a `Path` or as a plain `str` (AREG_CBCT returns its
    output folder as text, and the server accepts both): either is a path. A
    dict maps names to paths. Anything else is refused by name rather than
    crashing after an hour of work with a run that did finish.
    """
    if isinstance(result, (str, os.PathLike)):
        return {"kind": "path", "value": os.fspath(result)}
    if isinstance(result, dict):
        return {"kind": "dict", "value": {str(k): os.fspath(v) if isinstance(v, (str, os.PathLike))
                                          else str(v) for k, v in result.items()}}
    raise TypeError(
        "run() returned {}; a tool returns a path or a dict of paths.".format(type(result).__name__))


# ---------------------------------------------------------------------------
# Driving a run from another program (a GUI)
# ---------------------------------------------------------------------------

# Variables that point an interpreter at ANOTHER Python's library. A GUI that
# embeds Python (3D Slicer does) sets them for its own interpreter; inherited by
# a tool's venv they would load the GUI's standard library into it.
_FOREIGN_PYTHON_VARIABLES = ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONEXECUTABLE")

# How long a cancelled run is given to stop on its own before it is killed.
CANCEL_GRACE_SECONDS = 5.0


class Job:
    """One run started by `start()`: poll it, read its progress and result, cancel it.

    Everything goes through files in `job_dir`, never through pipes, so the
    caller can poll from a GUI timer with no thread of its own and nothing
    blocks when a tool prints a lot:

        params.json     what the tool was called with
        progress.jsonl  one JSON event per line, `{"fraction", "message"}`
        result.json     `{"kind": "path"|"dict"|"error", ...}`, written atomically
        run.log         everything the chain printed, stdout and stderr
    """

    def __init__(self, tool, job_dir, process, log_handle):
        self.tool = tool
        self.job_dir = Path(job_dir)
        self.process = process
        self._log_handle = log_handle
        self._read_events = 0
        # Set by `start()` when the run keeps its steps: a stop reports it.
        self._pause_dir = None

    @property
    def params_file(self):
        return self.job_dir / "params.json"

    @property
    def result_file(self):
        return self.job_dir / "result.json"

    @property
    def progress_file(self):
        return self.job_dir / "progress.jsonl"

    @property
    def log_file(self):
        return self.job_dir / "run.log"

    def poll(self):
        """The exit code once the whole run has ended, None while it runs."""
        code = self.process.poll()
        if code is not None:
            self._close_log()
        return code

    def wait(self, timeout=None):
        code = self.process.wait(timeout=timeout)
        self._close_log()
        return code

    def new_progress(self):
        """The progress events appended since the last call, oldest first."""
        try:
            text = self.progress_file.read_text(encoding="utf-8")
        except OSError:
            return []
        # Complete lines only: a line still being written is read next time.
        lines = text.split("\n")[:-1]
        events = []
        for line in lines[self._read_events:]:
            try:
                events.append(json.loads(line))
            except ValueError:
                continue
        self._read_events = len(lines)
        return events

    def result(self):
        """What `run()` returned -- a `Path` or a `dict` of them -- or raise its failure.

        Call it once `poll()` is not None. A failure is raised under the tool's
        own exception class name (see `ToolFailed`), with the tool's message.
        """
        if not self.result_file.is_file():
            raise ToolFailed(
                "{} ended (exit {}) without a result. See {}.".format(
                    self.tool, self.process.poll(), self.log_file
                )
            )
        payload = json.loads(self.result_file.read_text(encoding="utf-8"))
        if payload.get("kind") == "error":
            error = failure_class(payload.get("type", "ToolFailed"))(payload.get("message", ""))
            error.tool = self.tool
            raise error
        if payload.get("kind") == QUALITY_CONTROL_KIND:
            raise ToolStopped(
                payload.get(STOPPED_AFTER_KEY) or "", payload.get("produced") or (),
                self._pause_dir,
                payload.get("output_dir"))
        return _restored(payload)

    def cancel(self, grace=CANCEL_GRACE_SECONDS):
        """Stop the run and EVERY process below it: nested tools included.

        The run was started as the leader of its own process group (POSIX) or
        process group / tree (Windows), and every nested `sup.run()` is a
        descendant of it, so one signal reaches the whole chain. It is asked
        to stop first, then killed after `grace` seconds.
        """
        if self.process.poll() is None:
            if os.name == "nt":
                _stop_tree_windows(self.process, grace)
            else:
                _stop_group_posix(self.process, grace)
        self._close_log()

    def _close_log(self):
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None


def _stop_group_posix(process, grace):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            continue
        # The leader is gone; a descendant that ignored SIGTERM may not be.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        return


def _stop_tree_windows(process, grace):
    # CTRL_BREAK reaches the console process group the run leads; taskkill /T
    # then walks the tree by parent id, which is what reaches nested tools.
    try:
        process.send_signal(signal.CTRL_BREAK_EVENT)
        process.wait(timeout=grace)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    subprocess.run(
        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **_QUIET
    )
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass


_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
# For every process this script starts on Windows: no console window of its own.
_QUIET = {"creationflags": _CREATE_NO_WINDOW} if os.name == "nt" else {}


def start(tool, params, job_dir, env=None, data_dir=None):
    """Start `tool` with `params` in the background and return its `Job`.

    The run goes through this same script, in the tool's own venv, so it is
    exactly the path `run_tool.py <TOOL>` takes -- supervisor, chaining and
    progress included. `job_dir` is created and holds every file of the run.

    `env` is the environment to start from (default: this process's). A GUI
    that embeds Python should pass the environment it was launched with, from
    before it set its own library paths; the variables that would load another
    Python's standard library are removed either way. `data_dir` is the DATA
    root (see `SADT_DATA_DIR`), for tools that find their own models.
    """
    job_dir = Path(job_dir).resolve()
    job_dir.mkdir(parents=True, exist_ok=True)
    job = Job(tool, job_dir, None, None)

    job.params_file.write_text(json.dumps(_jsonable(dict(params))), encoding="utf-8")
    job.progress_file.write_text("", encoding="utf-8")
    # A folder used before must not answer for this run.
    if job.result_file.exists():
        job.result_file.unlink()

    environment = dict(os.environ if env is None else env)
    for variable in _FOREIGN_PYTHON_VARIABLES:
        environment.pop(variable, None)
    environment[PROGRESS_VARIABLE] = str(job.progress_file)
    environment[TOOLS_DIR_VARIABLE] = str(TOOLS_DIR)
    if data_dir is not None:
        environment[DATA_DIR_VARIABLE] = str(Path(data_dir).resolve())
    environment.pop(SUPERVISOR_CHAIN_VARIABLE, None)

    # A tool's output goes to a file, and on Windows a file is written in the
    # locale's code page unless told otherwise: one print() of a path in
    # another alphabet would then end the run with a UnicodeEncodeError.
    environment.setdefault("PYTHONUTF8", "1")

    if os.name == "nt":
        # No console window either: a GUI driver (Slicer) has none to share, so
        # each run would open one, and closing it would kill the run.
        group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW}
    else:
        group = {"start_new_session": True}

    log_handle = open(str(job.log_file), "wb")
    try:
        job.process = subprocess.Popen(
            [
                str(tool_python(tool)), str(Path(__file__).resolve()), tool,
                "--params-file", str(job.params_file),
                "--result-file", str(job.result_file),
            ],
            cwd=str(job_dir),
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            **group
        )
    except BaseException:
        log_handle.close()
        raise
    job._log_handle = log_handle
    job._pause_dir = environment.get(PAUSE_DIR_VARIABLE)
    return job


if __name__ == "__main__":
    sys.exit(main())
