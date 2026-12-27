"""Stage a set of native per-chain trajectories before exposing final paths."""
from array import array
from contextlib import ExitStack, contextmanager
from functools import partial
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .direct_writer import writer


def _annotate(index, chain, interval, times, steps, tree, count, dtype):
    tree["attrs"].update(
        creator="OpenMiChroM", coordinate_units="nanometer", coordinate_dtype=dtype.name,
        chain_index=index, chain_start=chain[0], chain_end=chain[1],
        is_ring=bool(chain[2]) if len(chain) > 2 else False, report_interval=interval,
    )
    for name, values, units in (("time", times, "picosecond"), ("simulation_step", steps, "step")):
        if values:
            if len(values) != count:
                raise ValueError(f"Incomplete simulation {name} axis.")
            tree["children"][name] = {"data": np.asarray(values), "attrs": {"units": units}}


@contextmanager
def simulation_files(prefix, chains, types, positions, interval, dtype, metadata):
    """Yield one append function. No existing file may be replaced, even at close."""
    if not chains or types is None:
        raise ValueError("CNDB 5 requires chains and one type per bead.")
    if positions is not None:
        positions = np.asarray(positions)
        if positions.shape != (len(types), 2) or positions.dtype.kind not in "iu":
            raise ValueError("Expected integer genomic positions of shape (beads, 2).")
    paths = [Path(f"{prefix}_{i}.cndb") for i in range(len(chains))]
    times, steps = array("d"), array("q")
    # Cap the combined coordinate spool, not just each chromosome's buffer.
    budget = max(1, 64 * 1024**2 // len(paths))
    with TemporaryDirectory(dir=paths[0].parent, prefix=".cndb-run-") as directory:
        with ExitStack() as stack:
            outputs = []
            for i, (path, chain) in enumerate(zip(paths, chains)):
                if os.path.lexists(path):
                    raise FileExistsError(path)
                if not 0 <= chain[0] <= chain[1] < len(types):
                    raise ValueError(f"Chain {i} is outside the supplied bead types.")
                region = slice(chain[0], chain[1] + 1)
                annotate = partial(_annotate, i, chain, interval, times, steps) if metadata else None
                stream = stack.enter_context(writer(
                    Path(directory) / path.name, types=types[region], version="5.0", dtype=dtype,
                    genomic_positions=None if positions is None else positions[region],
                    _report=annotate, _buffer_limit=budget,
                ))
                outputs.append((region, stream))

            def append(row, data, time, step):
                if data.shape != (len(types), 3):
                    raise ValueError("Simulation coordinates and bead types disagree.")
                if metadata:
                    if time is not None:
                        times.append(time)
                    if step is not None:
                        steps.append(step)
                for region, stream in outputs:
                    stream.write(row, np.asarray(data[region], dtype=dtype))

            yield append
        # Finish *all* writers before publishing the first chain. Roll back only
        # links to our own staging files if a concurrent output wins a race.
        published = []
        try:
            for path in paths:
                staged = Path(directory) / path.name
                os.link(staged, path)
                published.append((staged, path))
        except BaseException:
            for staged, path in published:
                if path.exists() and not path.is_symlink() and path.samefile(staged):
                    path.unlink()
            raise
