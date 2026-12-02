# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Fit the patterns of an indexing-results file in worker processes."""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
import math
import multiprocessing
from pathlib import Path
import signal

from lauelab.indexing.errors import InputError
from ._core import StrainRefiner, _select
from ._inputs import _Source, _geometry_from_snapshot, _geometry_snapshot, _index
from ._io import _destination, _header, _write_v2

# Longest wait between should_stop checks while tasks run.
_POLL_SECONDS = 0.2
_MAX_CHUNK = 256


@dataclass(frozen=True)
class StrainScanResult:
    """Outcome of ``StrainRefiner.refine_scan``.

    Attributes
    ----------
    results : tuple of StrainResult
        Fits in selection order, including unsuccessful ones. After a stop,
        only the patterns of finished tasks, still in selection order.
    path : pathlib.Path or None
        Written version-2 strain-results file; None when no output was
        requested or the run stopped.
    stopped : bool
        True when ``should_stop`` withdrew tasks, so that not every pattern
        was fitted.
    """

    results: tuple
    path: Path | None
    stopped: bool


def _fit_chunk(refiner, context, chunk):
    results = []
    for frame_index, rank, row in chunk:
        frame_id = context.source.frame_ids[frame_index]
        if context.pattern_rows.get((frame_id, rank)) != row:
            raise RuntimeError("the indexing-results file changed during the scan")
        results.append(refiner._refine_item(context, frame_id, rank))
    return results


_WORKER = None


def _start_worker(source, configuration, geometry, explicit, expected):
    """Load the refiner and source of one worker process.

    ``geometry`` is the coordinator's resolved geometry snapshot (or None when
    the coordinator resolved no geometry), ``explicit`` indicates whether the
    caller supplied ``refiner.geometry``, and ``expected`` is the identity and
    SHA-256 of the file the coordinator read.
    """
    # The coordinator decides what an interrupt means; a terminal Ctrl-C
    # reaches every process in the foreground group.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    global _WORKER
    try:
        resolved = None if geometry is None else _geometry_from_snapshot(geometry)
        if explicit:
            configuration = {**configuration, "geometry": resolved}
        refiner = StrainRefiner(**configuration)
        _WORKER = refiner, _Source(
            source, expected=expected, resolved_geometry=resolved
        )
    except Exception as error:
        # An initializer error would only break the pool; the first task
        # raises it instead, with its message.
        _WORKER = error


def _run_chunk(chunk):
    if isinstance(_WORKER, Exception):
        raise _WORKER
    refiner, context = _WORKER
    return _fit_chunk(refiner, context, chunk)


def _callable(value, name):
    if value is not None and not callable(value):
        raise InputError(f"{name} must be callable or None")
    return value


def refine_scan(
    refiner,
    source,
    *,
    output,
    frame_ids,
    patterns,
    workers,
    chunk_size,
    on_progress,
    should_stop,
    overwrite,
):
    if not isinstance(source, (str, Path)) or Path(source).suffix.lower() == ".xml":
        raise InputError("refine_scan reads an indexing-results HDF5 file path")
    source = Path(source)
    workers = _index(workers, "workers")
    if workers == 0:
        raise InputError("workers must be positive")
    if chunk_size is not None and _index(chunk_size, "chunk_size") == 0:
        raise InputError("chunk_size must be positive or None")
    _callable(on_progress, "on_progress")
    _callable(should_stop, "should_stop")
    if output is not None:
        output = _destination(output, (), overwrite)
        if output.resolve() == source.resolve():
            raise InputError(
                "write strain results to a separate destination from indexing input"
            )
    context = _Source(source, refiner.geometry)
    tasks = []
    for key in _select(context, frame_ids, patterns):
        row = context.pattern_rows[key]
        tasks.append((int(context.source.pattern_frame_indices[row]), key[1], row))
    total = len(tasks)
    size = chunk_size or max(1, min(_MAX_CHUNK, math.ceil(total / (8 * workers))))
    chunks = [tasks[i : i + size] for i in range(0, total, size)]
    done = {}
    completed = 0

    def record(index, results):
        nonlocal completed
        done[index] = results
        completed += len(results)
        if on_progress is not None:
            on_progress(completed, total)

    if workers == 1:
        for index, chunk in enumerate(chunks):
            if should_stop is not None and should_stop():
                break
            record(index, _fit_chunk(refiner, context, chunk))
    else:
        expected = (context.file_identity, context.info["sha256"])
        _run_parallel(
            refiner, context, source, expected, chunks, workers, record, should_stop
        )
    # A stop that withdrew no task leaves a complete scan.
    stopped = len(done) < len(chunks)
    results = tuple(result for index in sorted(done) for result in done[index])
    if stopped:
        return StrainScanResult(results, None, True)
    if output is not None:
        header = _header(context.info, refiner._settings(), refiner._reference_reciprocal)
        _write_v2(output, results, header, overwrite=overwrite)
    return StrainScanResult(results, output, False)


def _run_parallel(refiner, context, source, expected, chunks, workers, record, should_stop):
    """Run chunks in worker processes until done or stopped."""
    configuration = {name: getattr(refiner, name) for name in refiner._CONFIGURATION}
    # Geometry wraps a native handle; each worker loads the exact bytes this
    # process resolved (whether caller-supplied, embedded, or from /geometry's
    # path attribute), or None when this process resolved no geometry.
    explicit = refiner.geometry is not None
    configuration["geometry"] = None
    resolved = context.source.geometry
    geometry = None if resolved is None else _geometry_snapshot(resolved)
    pending = deque(enumerate(chunks))
    running = {}
    stopped = False

    def stop_requested():
        nonlocal stopped
        if not stopped and should_stop is not None and should_stop():
            stopped = True
            pending.clear()
            for future in list(running):
                if future.cancel():
                    del running[future]
        return stopped

    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start_worker,
        initargs=(str(source), configuration, geometry, explicit, expected),
    )
    try:
        while pending or running:
            # Two queued tasks per worker keep every worker busy between polls.
            while pending and len(running) < 2 * workers and not stop_requested():
                index, chunk = pending.popleft()
                running[pool.submit(_run_chunk, chunk)] = index
            if not running:
                break
            finished, _ = wait(running, timeout=_POLL_SECONDS, return_when=FIRST_COMPLETED)
            for future in finished:
                record(running.pop(future), future.result())
            if pending or running:
                stop_requested()
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
