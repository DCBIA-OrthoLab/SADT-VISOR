"""A run that pauses at a checkpoint and carries on, driven the way the Slicer
extension drives it.

Real processes, as in test_run_tool_driven.py: stand-in tools in bare venvs under
a tools folder named by `SADT_TOOLS_DIR`. What is under test is the contract the
server's runner already implements -- stop after a call, remember what a call
produced, replay it on a resume, lay a correction over it, go back -- reproduced
by the local supervisor.
"""

import os
import re
import sys
import textwrap
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_tool  # noqa: E402
from test_run_tool_driven import _make_venv  # noqa: E402

STAND_INS = {
    # Counts how many times it really ran, in the file it is given.
    "Step": '''
        from pathlib import Path

        def run(output_dir: Path, label: str = "step", tally: str = "") -> Path:
            """Write one file, and note that it ran."""
            if tally:
                with open(tally, "a") as handle:
                    handle.write(label + "\\n")
            output_dir.mkdir(parents=True, exist_ok=True)
            produced = output_dir / (label + ".txt")
            produced.write_text(label)
            return produced
    ''',
    # Two steps in a row; the first one's file is read back from disk, so a
    # correction laid over that step's output shows in the result.
    "Chain": '''
        from pathlib import Path

        def run(output_dir: Path, tally: str = "", *, sup=None) -> Path:
            """Run two steps and report what the first one holds."""
            first = sup.run("Step", label="one", tally=tally)
            sup.run("Step", label="two", tally=tally)
            output_dir.mkdir(parents=True, exist_ok=True)
            report = output_dir / "report.txt"
            report.write_text(first.read_text())
            return report
    ''',
    # A second tool the chain can call, so two checkpoints have distinct names.
    "Other": '''
        from pathlib import Path

        def run(output_dir: Path, tally: str = "") -> Path:
            """Write one file, and note that it ran."""
            if tally:
                with open(tally, "a") as handle:
                    handle.write("other\\n")
            output_dir.mkdir(parents=True, exist_ok=True)
            produced = output_dir / "other.txt"
            produced.write_text("other")
            return produced
    ''',
    # Two different tools in a row: two checkpoints a reader can walk between.
    "Pair": '''
        from pathlib import Path

        def run(output_dir: Path, tally: str = "", *, sup=None) -> Path:
            """Run Step then Other."""
            sup.run("Step", label="one", tally=tally)
            sup.run("Other", tally=tally)
            output_dir.mkdir(parents=True, exist_ok=True)
            done = output_dir / "done.txt"
            done.write_text("done")
            return done
    ''',
    # Reads what Step wrote and counts how many times it really ran: what depends
    # on a step, and must be recomputed when the reader corrects that step.
    "Reader": '''
        from pathlib import Path

        def run(output_dir: Path, source: str = "", tally: str = "") -> Path:
            """Copy what its source holds."""
            if tally:
                with open(tally, "a") as handle:
                    handle.write("reader\\n")
            output_dir.mkdir(parents=True, exist_ok=True)
            produced = output_dir / "read.txt"
            produced.write_text(Path(source).read_text())
            return produced
    ''',
    # Step, then a Reader of Step's file.
    "Dependent": '''
        from pathlib import Path

        def run(output_dir: Path, tally: str = "", *, sup=None) -> Path:
            """Run Step, then read what it wrote."""
            first = sup.run("Step", label="one", tally=tally)
            read = sup.run("Reader", source=str(first), tally=tally)
            output_dir.mkdir(parents=True, exist_ok=True)
            done = output_dir / "done.txt"
            done.write_text(read.read_text())
            return done
    ''',
    # Calls Chain: a stop inside Chain is addressed `Chain/Step`.
    "Outer": '''
        from pathlib import Path

        def run(output_dir: Path, tally: str = "", *, sup=None) -> Path:
            """Call Chain."""
            return sup.run("Chain", tally=tally)
    ''',
    # Declares a checkpoint of its own, in the middle of its work, and swallows
    # every Exception around a call the way an orchestrator wanting to keep a
    # cohort going would.
    "Declarer": '''
        from pathlib import Path

        def run(output_dir: Path, *, sup=None) -> Path:
            """Stop between two halves of its own work."""
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "half.txt").write_text("half")
            try:
                sup.run("Step", label="inner")
            except Exception:
                pass
            sup.declareQualityControl("midway", kind="view")
            (output_dir / "done.txt").write_text("done")
            return output_dir
    ''',
}


@pytest.fixture(scope="module")
def tools_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("pause_tools")
    for name, body in STAND_INS.items():
        tool = root / name
        package = tool / "src" / ("sadt_" + name.lower())
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(textwrap.dedent(body))
        (tool / "pyproject.toml").write_text('[project]\nname = "sadt-{}"\n'.format(name.lower()))
        _make_venv(tool / ".venv")
    return root


@pytest.fixture
def tools(tools_dir, monkeypatch):
    monkeypatch.setattr(run_tool, "TOOLS_DIR", tools_dir)
    for variable in (run_tool.PROGRESS_VARIABLE, run_tool.SUPERVISOR_CHAIN_VARIABLE,
                     run_tool.STOPS_VARIABLE, run_tool.RESUME_VARIABLE,
                     run_tool.PAUSE_DIR_VARIABLE):
        monkeypatch.delenv(variable, raising=False)
    return tools_dir


class Run:
    """One pausable run, started and resumed the way a client does it."""

    def __init__(self, tmp_path, tool, **params):
        self.tool, self.params = tool, params
        self.pause = tmp_path / "pause"
        self.out = tmp_path / "out"
        self.attempts = 0
        self.tmp_path = tmp_path

    def start(self, stop_after=(), resume=False):
        self.attempts += 1
        env = dict(os.environ, **{run_tool.PAUSE_DIR_VARIABLE: str(self.pause)})
        if resume:
            env[run_tool.RESUME_VARIABLE] = "1"
        params = dict(self.params, output_dir=str(self.out))
        if stop_after:
            params[run_tool.STOP_AFTER_ARGUMENT] = {name: True for name in stop_after}
        job = run_tool.start(self.tool, params, self.tmp_path / "job{}".format(self.attempts),
                             env=env)
        job.wait(timeout=90)
        assert job.poll() == 0, job.log_file.read_text()
        return job


def _tally(path):
    return path.read_text().split() if path.exists() else []


def test_a_run_stops_after_the_call_it_was_armed_on(tools, tmp_path):
    run = Run(tmp_path, "Chain", tally=str(tmp_path / "tally"))
    job = run.start(stop_after=["Step"])

    with pytest.raises(run_tool.ToolStopped) as stopped:
        job.result()
    assert stopped.value.stopped_after == "Step"
    assert stopped.value.produced == ("01_Step",)
    assert Path(stopped.value.pause_dir) == run.pause
    # Looked at where it was written, before anything consumed it.
    assert (run.pause / "sup" / "01_Step" / "output" / "one.txt").read_text() == "one"
    assert _tally(tmp_path / "tally") == ["one"]


def test_a_resume_reads_what_was_done_and_runs_only_what_is_left(tools, tmp_path):
    run = Run(tmp_path, "Chain", tally=str(tmp_path / "tally"))
    with pytest.raises(run_tool.ToolStopped):
        run.start(stop_after=["Step"]).result()

    # `Step` is still armed, and it is the checkpoint the run stands on: carrying
    # on disarms it BY NAME, so neither Step stops it again. The first call is
    # read back from its memo and only the second one runs.
    finished = run.start(stop_after=["Step"], resume=True).result()

    assert finished.read_text() == "one"
    assert _tally(tmp_path / "tally") == ["one", "two"]


def test_two_armed_checkpoints_stop_twice_and_the_second_resume_finishes(tools, tmp_path):
    run = Run(tmp_path, "Outer", tally=str(tmp_path / "tally"))
    armed = ["Chain/Step", "Chain"]
    with pytest.raises(run_tool.ToolStopped) as first:
        run.start(stop_after=armed).result()
    assert first.value.stopped_after == "Chain/Step"

    # Carrying on past the first leaves the second armed: it stops once Chain is
    # done, which is a different place from the one just passed.
    with pytest.raises(run_tool.ToolStopped) as second:
        run.start(stop_after=armed, resume=True).result()
    assert second.value.stopped_after == "Chain"

    finished = run.start(stop_after=armed, resume=True).result()
    assert finished.read_text() == "one"
    assert _tally(tmp_path / "tally") == ["one", "two"]


def test_a_correction_is_laid_over_the_step_before_the_run_carries_on(tools, tmp_path):
    run = Run(tmp_path, "Chain", tally=str(tmp_path / "tally"))
    with pytest.raises(run_tool.ToolStopped):
        run.start(stop_after=["Step"]).result()
    staged = run.pause / run_tool.RESUME_DIRNAME / "01_Step"
    staged.mkdir(parents=True)
    (staged / "one.txt").write_text("corrected")

    finished = run.start(resume=True).result()

    assert finished.read_text() == "corrected"
    assert not staged.exists()


def test_a_stop_inside_a_nested_call_is_named_by_its_path(tools, tmp_path):
    run = Run(tmp_path, "Outer", tally=str(tmp_path / "tally"))
    job = run.start(stop_after=["Chain/Step"])

    with pytest.raises(run_tool.ToolStopped) as stopped:
        job.result()
    # The root reports the whole path: the one spelling a reader can arm again.
    assert stopped.value.stopped_after == "Chain/Step"
    assert stopped.value.produced == ("01_Chain",)
    assert _tally(tmp_path / "tally") == ["one"]

    finished = run.start(resume=True).result()
    assert finished.read_text() == "one"
    assert _tally(tmp_path / "tally") == ["one", "two"]


def test_a_checkpoint_the_tool_declares_itself_stops_it_midway(tools, tmp_path):
    run = Run(tmp_path, "Declarer")
    job = run.start(stop_after=["midway"])

    with pytest.raises(run_tool.ToolStopped) as stopped:
        job.result()
    assert stopped.value.stopped_after == "midway"
    assert (run.out / "half.txt").exists()
    assert not (run.out / "done.txt").exists()

    run.start(resume=True).result()
    assert (run.out / "done.txt").exists()


def test_a_stop_is_not_swallowed_by_a_tool_that_catches_every_exception(tools, tmp_path):
    # `Declarer` wraps its `sup.run` in `except Exception: pass`, and the run
    # must still stop after that call.
    run = Run(tmp_path, "Declarer")
    with pytest.raises(run_tool.ToolStopped) as stopped:
        run.start(stop_after=["Step"]).result()
    assert stopped.value.stopped_after == "Step"


def test_going_back_arms_the_checkpoint_again_without_recomputing(tools, tmp_path):
    run = Run(tmp_path, "Pair", tally=str(tmp_path / "tally"))
    armed = ["Step", "Other"]
    with pytest.raises(run_tool.ToolStopped) as first:
        run.start(stop_after=armed).result()
    assert first.value.stopped_after == "Step"
    with pytest.raises(run_tool.ToolStopped) as second:
        run.start(stop_after=armed, resume=True).result()
    assert second.value.stopped_after == "Other"

    # Back to the first stop: the run stops there again, with that step's output
    # as it was, and nothing is recomputed.
    assert run_tool.rewind_to(run.pause, "Step") is True
    with pytest.raises(run_tool.ToolStopped) as again:
        run.start(stop_after=armed, resume=True).result()

    assert again.value.stopped_after == "Step"
    assert _tally(tmp_path / "tally") == ["one", "other"]


def test_a_step_computed_from_a_corrected_one_is_computed_again(tools, tmp_path):
    run = Run(tmp_path, "Dependent", tally=str(tmp_path / "tally"))
    armed = ["Step", "Reader"]
    with pytest.raises(run_tool.ToolStopped) as first:
        run.start(stop_after=armed).result()
    assert first.value.stopped_after == "Step"
    with pytest.raises(run_tool.ToolStopped) as second:
        run.start(stop_after=armed, resume=True).result()
    assert second.value.stopped_after == "Reader"

    # Back to Step, and correct what it wrote: the Reader that already ran read
    # the OLD file, so the memo it left must not answer for the new one.
    assert run_tool.rewind_to(run.pause, "Step") is True
    staged = run.pause / run_tool.RESUME_DIRNAME / "01_Step"
    staged.mkdir(parents=True)
    (staged / "one.txt").write_text("corrected")
    with pytest.raises(run_tool.ToolStopped) as again:
        run.start(stop_after=armed, resume=True).result()
    assert again.value.stopped_after == "Step"

    finished = run.start(resume=True).result()

    assert finished.read_text() == "corrected"
    assert _tally(tmp_path / "tally") == ["one", "reader", "reader"]


def test_going_back_inside_a_callee_stops_there_and_not_at_the_callee(tools, tmp_path):
    run = Run(tmp_path, "Outer", tally=str(tmp_path / "tally"))
    armed = ["Chain/Step", "Chain"]
    with pytest.raises(run_tool.ToolStopped):
        run.start(stop_after=armed).result()
    with pytest.raises(run_tool.ToolStopped) as second:
        run.start(stop_after=armed, resume=True).result()
    assert second.value.stopped_after == "Chain"

    assert run_tool.rewind_to(run.pause, "Chain/Step") is True
    with pytest.raises(run_tool.ToolStopped) as again:
        run.start(stop_after=armed, resume=True).result()

    # The answer Outer recorded for Chain would have stopped it at `Chain`; the
    # point asked for is inside it.
    assert again.value.stopped_after == "Chain/Step"
    # Nothing Chain had already done was done again.
    assert _tally(tmp_path / "tally") == ["one", "two"]


def test_going_back_to_a_checkpoint_never_passed_is_refused(tools, tmp_path):
    run = Run(tmp_path, "Chain", tally=str(tmp_path / "tally"))
    with pytest.raises(run_tool.ToolStopped):
        run.start(stop_after=["Step"]).result()
    assert run_tool.rewind_to(run.pause, "Elsewhere") is False


def test_a_run_nobody_armed_finishes_and_keeps_its_steps(tools, tmp_path):
    run = Run(tmp_path, "Chain", tally=str(tmp_path / "tally"))
    finished = run.start().result()

    assert finished.read_text() == "one"
    assert (run.pause / "sup" / "02_Step" / run_tool.MEMO_FILE).is_file()


def test_asking_to_stop_without_a_place_to_keep_the_steps_is_refused(tools, tmp_path):
    out = tmp_path / "out"
    job = run_tool.start("Chain", {"output_dir": str(out), run_tool.STOP_AFTER_ARGUMENT: ["Step"]},
                         tmp_path / "job")
    job.wait(timeout=60)

    with pytest.raises(run_tool.ToolFailed) as failure:
        job.result()
    assert run_tool.PAUSE_DIR_VARIABLE in str(failure.value)


def test_the_interface_level_and_the_vocabulary_of_a_pause_are_plain_text():
    source = Path(run_tool.__file__).read_text(encoding="utf-8")
    assert re.findall(r"^SUPERVISOR_API = (\d+)$", source, re.M) == ["3"]
    assert run_tool.STOP_AFTER_ARGUMENT == "stop_after"
    assert run_tool.STOP_PATH_SEPARATOR == "/"
