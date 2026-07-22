# A Finite Element Method for Phase Transitions in Rarefied Gas Dynamics
# Copyright (C) 2026 D. Weniger
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

from __future__ import annotations
from typing import List, Dict, Optional, Union
from contextlib import contextmanager, ExitStack, nullcontext
from pathlib import Path
from datetime import datetime
import os
import sys

from rich.progress import (
    Progress, SpinnerColumn, BarColumn, TextColumn,
    TimeElapsedColumn, TimeRemainingColumn
)
from rich.table import Table, box
from rich.panel import Panel
from rich.console import Group, RenderableType, Console
from rich.live import Live

def make_progress(verbose: int) -> Optional[Progress]:
    """
    Builds the progress-display depending on the verbose-value
    verbose<0: Nothing
    verbose=0: Progressbar 
    verbose>=1: Progressbar + Checklist
    """
    if verbose < 0:
        return None
    cols = [SpinnerColumn(), TextColumn("[bold]{task.description}")]
    if verbose >= 0:
        cols += [
            BarColumn(complete_style="cyan"),
            TextColumn("{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            TextColumn("ETA:"),
            TimeRemainingColumn(),
        ]
    return Progress(*cols)


def log_renderable_to_file(
    renderable: RenderableType,
    logfile: Union[str, Path],
    *,
    width: Optional[int] = None,
    include_header: bool = False,
) -> None:
    lf = Path(logfile)
    lf.parent.mkdir(parents=True, exist_ok=True)

    with lf.open("a", encoding="utf-8") as f:
        console = Console(
            file=f,
            force_terminal=False,
            color_system=None,
            width=width,
        )

        if include_header:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            console.print(f"\n── Rich snapshot @ {ts} ──")

        console.print(renderable)
        f.write("\n")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


def log_rich_snapshot(
    reporter,
    logfile: Union[str, Path],
    *,
    width: Optional[int] = None,
    include_header: bool = False,
) -> None:
    renderable = reporter.render_for_log()
    log_renderable_to_file(renderable, logfile, width=width, include_header=include_header)

class ProgressReporter:
    def __init__(self, total_iters: int, verbose: int = 2, logging = True, logfile = "meshing.log", 
                 phases: List[str] = ["Level-Set","Remeshing","Interpolation/Extrapolation","Assembling System","Solving System"] 
                 ):
        self.verbose = verbose
        self.total = total_iters
        self.phases = phases
        self.num_phases = len(self.phases)
        self._iter_index = 0
        self._current_phase: Optional[str] = None
        self._phase_done: Dict[str, bool] = {p: False for p in phases}
        self._live: Optional[Live] = None

        self._logging=logging
        self._logfile=logfile
        
        self._p_header = Progress(
            SpinnerColumn(),
            TextColumn("[bold]{task.description}"),
        )

        self._p_bar = Progress(
            BarColumn(complete_style="cyan"),
            TextColumn("{task.percentage:>3.0f}%"),
            TextColumn("ELAPSED:"),
            TimeElapsedColumn(),
            TextColumn("ETA:"),
            TextColumn(
                "[progress.remaining]{task.fields[eta_total]}[/progress.remaining]",
                justify="right",
            ),
        )



        self._task_header = self._p_header.add_task("Init", total=total_iters)
        self._task_bar = self._p_bar.add_task(
            "",
            total=total_iters,
            eta_total="--:--:--",  
        )


        self._p_header.start_task(self._task_header)
        self._p_bar.start_task(self._task_bar)
        self._global_start_ts = datetime.now()
        self._step_start_ts = None
        self._phase_elapsed_in_step: Dict[str, float] = {p: 0.0 for p in phases}
        self._phase_history_secs: Dict[str, List[float]] = {p: [] for p in phases}
        self._phase_start_ts: Optional[datetime] = None
        self._phase_eta_const: Dict[str, Optional[float]] = {p: None for p in phases}
        self._end_of_iteration: bool = False
        self._has_started = False
        self._p_preparing = Progress(
            SpinnerColumn(),
            TextColumn("Preparing")
        )
        self._task_preparing = self._p_preparing.add_task("", total=None)
        self._p_preparing.start_task(self._task_preparing)

    # ---------- API ----------
    def start_iter(self, i: int) -> None:
        self._step_start_ts = datetime.now()

        if (i==0) and self.verbose>=0:
            print(f"Preparations finished in {self._format_duration((self._step_start_ts-self._global_start_ts).total_seconds())}")

        self._has_started = True
        self._iter_index = i
        self._phase_done = {p: False for p in self.phases}
        self._phase_elapsed_in_step = {p: 0.0 for p in self.phases}
        self._current_phase = None
        self._phase_start_ts = None

        # ETA-Konstante für diesen Schritt fixieren (ab Schritt 2 wird sie angezeigt)
        self._phase_eta_const = {p: self._avg_phase_duration(p) for p in self.phases}

        self._update_desc()
        self._refresh()
        if self._logging:
            log_rich_snapshot(self, self._logfile)


    
    def end_iter(self, i: int) -> None:
        self._end_of_iteration=True
        if self._logging:
            log_rich_snapshot(self, self._logfile)
        self._end_of_iteration=False

    def phase_start(self, name: str) -> None:
        if self._current_phase and self._phase_start_ts is not None and not self._phase_done.get(self._current_phase, False):
            elapsed = (datetime.now() - self._phase_start_ts).total_seconds()
            self._phase_elapsed_in_step[self._current_phase] = elapsed

        self._current_phase = name
        self._phase_start_ts = datetime.now()
        self._update_desc()
        self._refresh()



    def phase_done(self, name: str) -> None:
        if self._current_phase == name and self._phase_start_ts is not None:
            elapsed = (datetime.now() - self._phase_start_ts).total_seconds()
            self._phase_elapsed_in_step[name] = elapsed
            self._phase_start_ts = None

        if self._phase_elapsed_in_step.get(name, 0.0) > 0:
            self._phase_history_secs.setdefault(name, []).append(self._phase_elapsed_in_step[name])

        self._phase_done[name] = True
        self._refresh()



    def advance(self) -> None:
        step = 1.0 / self.num_phases
        self._p_bar.update(self._task_bar, advance=step)
        self._refresh()

    # ---------- Live/Rendering ----------
    def attach_live(self, live: Live) -> None:
        self._live = live

    def render(self) -> RenderableType:
        if self.verbose < 0: 
            return ""
        if not self._has_started:
            if self._logging:
                return self._p_preparing
            else:
                return ""
        if self.verbose == 0:
            return Group(self._p_header, self._p_bar)
        return Group(Group(self._p_header, self._p_bar), self._render_checklist())

    def _refresh(self) -> None:
        if self.verbose < 0:
            return
        
        self._update_total_eta_field()

        if self._live:
            self._live.update(self.render())

    def _format_duration(self, secs: float | None) -> str:
        if secs is None:
            return "-"
        secs = max(0.0, float(secs))
        if secs < 0.001:
            return "0 ms"
        if secs < 1.0:
            ms = int(round(secs * 1000.0))
            return f"{ms} ms"
        if secs < 60.0:
            return f"{secs:.1f} s" if secs < 10 else f"{int(round(secs))} s"
        minutes, s = divmod(int(secs), 60)
        if secs < 3600.0:
            return f"{minutes}m {s:02d}s"
        hours, m = divmod(minutes, 60)
        if secs < 86400.0:
            return f"{hours}h {m:02d}m"
        days, h = divmod(hours, 24)
        return f"{days}d {h:02d}h"

    def _format_eta_hms(self, secs: float | None) -> str:
        if secs is None:
            return "--:--:--"

        secs_int = max(0, int(round(secs)))
        hours, rem = divmod(secs_int, 3600)
        minutes, seconds = divmod(rem, 60)

        hours = min(hours, 99)

        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _avg_phase_duration(self, phase: str) -> float | None:
        hist = self._phase_history_secs.get(phase, [])
        if not hist:
            return None
        
        # If we have two or more entries, ignore the first entry (because the first step often has unusual runtime)
        if len(hist) >= 2:
            hist = hist[1:]
        return sum(hist) / len(hist)

    def _avg_step_eta_secs(self) -> float | None:
        vals = [
            self._phase_eta_const.get(p)
            for p in self.phases
        ]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return sum(vals)

    def _current_step_remaining_secs(self, now: Optional[datetime] = None) -> float | None:
        if (self._iter_index + 1) < 3:
            return None

        if now is None:
            now = datetime.now()

        total_remaining = 0.0
        for p in self.phases:
            eta_p = self._phase_eta_const.get(p)
            if eta_p is None:
                continue  

            if self._phase_done.get(p, False):
                continue  

            if self._current_phase == p:
                elapsed = 0.0
                if self._phase_start_ts is not None:
                    elapsed = (now - self._phase_start_ts).total_seconds()
                remaining = max(eta_p - elapsed, 0.0)
            else:
                remaining = max(eta_p, 0.0)

            total_remaining += remaining

        return total_remaining

    def _total_eta_remaining_secs(self) -> float | None:
        if (self._iter_index + 1) < 3:
            return None

        now = datetime.now()
        current_step_remaining = self._current_step_remaining_secs(now)
        if current_step_remaining is None:
            return None

        steps_left_after_current = max(self.total - (self._iter_index + 1), 0)

        per_step_eta = self._avg_step_eta_secs()
        if per_step_eta is None:
            return current_step_remaining

        return current_step_remaining + steps_left_after_current * per_step_eta

    def _update_total_eta_field(self) -> None:
        if self.verbose < 0:
            return

        eta_secs = self._total_eta_remaining_secs()
        eta_str = self._format_eta_hms(eta_secs)  # <-  HH:MM:SS
        try:
            self._p_bar.update(self._task_bar, eta_total=eta_str)
        except Exception:
            pass
    
    

    def _update_desc(self) -> None:
        iter_txt = f"STEP {self._iter_index + 1}/{self.total}"
        phase_txt = f" - {self._current_phase}" if self._current_phase else ""
        desc = f"{iter_txt}{phase_txt}"
        self._p_header.update(self._task_header, description=desc)

    

    def _render_checklist(self) -> Panel:
        show_eta = (self._iter_index + 1) >= 3

        if show_eta:
            tbl = Table(expand=True, show_header=True, header_style="bold",box=box.SIMPLE_HEAD)
            tbl.add_column("Phase", justify="left",  no_wrap=True)
            tbl.add_column("Status")
            tbl.add_column("Elapsed", justify="right", no_wrap=True)
            tbl.add_column("ETA",         justify="right", no_wrap=True)
        else:
            tbl = Table(expand=True, show_header=True, header_style="bold", box=box.SIMPLE_HEAD)
            tbl.add_column("Phase", justify="left",  no_wrap=True)
            tbl.add_column("Status")
            tbl.add_column("Elapsed", justify="right", no_wrap=True)

        now = datetime.now()
        for p in self.phases:
            check = "[green]✔[/]" if self._phase_done[p] else "[dim]○[/]"
            label = f"[bold]{p}[/]" if self._current_phase == p else p

            if self._phase_done[p]:
                elapsed = self._phase_elapsed_in_step.get(p, 0.0)
            elif self._current_phase == p and self._phase_start_ts is not None:
                elapsed = (now - self._phase_start_ts).total_seconds()
            else:
                elapsed = 0.0

            if show_eta:
                eta_secs = self._phase_eta_const.get(p, None)
                tbl.add_row(label,check, self._format_duration(elapsed), self._format_duration(eta_secs))
            else:
                tbl.add_row(label,check, self._format_duration(elapsed))

        header = f"Step {self._iter_index + 1}/{self.total}"
        return Panel(tbl, title=f"[b]Phase-Checklist[/b] · {header}", border_style="cyan")

    
    
    def render_for_log(self) -> RenderableType:
        FIXED_WIDTH = 64
        phase = "Finished Step" if self._end_of_iteration else "Starting Step"

        header_tbl = Table(safe_box=True,width=FIXED_WIDTH, box=box.HORIZONTALS, show_header=False)
        header_tbl.add_column(justify="left", no_wrap=True)                 
        header_tbl.add_column(justify="right", no_wrap=True, ratio=1)       

        header_tbl.add_row("Step:", f"{self._iter_index + 1}/{self.total}")
        header_tbl.add_row("Status:", phase or "-")

        if(self._end_of_iteration):
            now = datetime.now()
            total_elapsed_secs = (now - self._global_start_ts).total_seconds()
            step_elapsed_secs = (now - self._step_start_ts).total_seconds()
            header_tbl.add_row()
            header_tbl.add_row("Elapsed Time")
            header_tbl.add_row("Total:", self._format_duration(total_elapsed_secs))
            header_tbl.add_row("-This Step:", self._format_duration(step_elapsed_secs))
            for p in self.phases:
                elapsed = self._phase_elapsed_in_step.get(p, 0.0)
                header_tbl.add_row(f"--{p}:", self._format_duration(elapsed))

        return header_tbl 


    def pause(self):
        live = getattr(self, "_live", None)
        if not live:
            @contextmanager
            def _null():
                yield
            return _null()

        @contextmanager
        def _cm():
            if hasattr(live, "pause"):
                with live.pause():
                    yield
            else:
                live.stop()
                try:
                    yield
                finally:
                    live.start(refresh=True)
                    self._refresh()
        return _cm()


@contextmanager
def _redirect_fds_to_file(logfile: str):
    try:
        if os.path.exists(logfile):
            os.remove(logfile)
    except Exception:
        pass

    saved_out = os.dup(1)
    saved_err = os.dup(2)

    log_f = open(logfile, "a", encoding="utf-8", buffering=1)
    log_fd = log_f.fileno()

    try:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass

        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)

        sys.stdout = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
        sys.stderr = os.fdopen(os.dup(2), "w", encoding="utf-8", buffering=1)

        yield
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass

        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)

        sys.stdout = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
        sys.stderr = os.fdopen(os.dup(2), "w", encoding="utf-8", buffering=1)

        log_f.close()


@contextmanager
def progress_live(
    reporter,
    *,
    refresh_per_second: int = 10,
    transient: bool = False,
):
    try:
        term_fd = (sys.__stdout__.fileno() if hasattr(sys.__stdout__, "fileno") else 1)
    except Exception:
        term_fd = 1

    terminal_stream = None
    try:
        tty_dup_fd = os.dup(term_fd)                  
        terminal_stream = os.fdopen(tty_dup_fd, "w", encoding="utf-8", buffering=1)
        terminal_console = Console(file=terminal_stream, force_terminal=True)
    except Exception:
        terminal_console = Console(force_terminal=True)

    logfile=reporter._logfile
    redirect_non_rich_to_log=reporter._logging
    redirect_cm = _redirect_fds_to_file(logfile) if redirect_non_rich_to_log else nullcontext()

    with ExitStack() as stack:
        if terminal_stream is not None:
            stack.callback(terminal_stream.close)

        if reporter.verbose < 0:
            with redirect_cm:
                yield
            return

        with redirect_cm:
            with Live(
                reporter.render(),
                refresh_per_second=refresh_per_second,
                transient=transient,
                console=terminal_console,
                redirect_stdout=False,             
                redirect_stderr=False,                
            ) as live:
                reporter.attach_live(live)
                import threading, time
                _stop_event = threading.Event()
                def _tick():
                    interval = max(0.05, 1.0/refresh_per_second) if isinstance(refresh_per_second, (int, float)) else 0.1
                    while not _stop_event.is_set():
                        try:
                            reporter._refresh()
                        except Exception:
                            pass
                        time.sleep(interval)
                _thr = threading.Thread(target=_tick, daemon=True)
                _thr.start()
                try:
                    yield
                finally:
                    _stop_event.set()
                    try:
                        _thr.join(timeout=1.0)
                    except Exception:
                        pass

