# Shared-memory trajectory readers

`project-derived` Use `mlx_atomistic.shared` when a second trusted local
Python 3.13 process needs live samples from a running `Simulation`. The
publisher stays inside the process that owns the simulation. An observer
cannot resume the simulation from these samples. For in-process work, see
[interactive MD](production-md.md#interactive-in-memory-simulation-runtime).

## Join before advancing

This example uses an existing `sim` and starts one independent interpreter.
The parent passes one pair of anonymous pipe ends to the child and sends
the invitation through standard input. The reader computes a scalar from
each frame and keeps no frame history. Size the timeouts for the slowest
expected join, sampling interval or analysis.

```python
import subprocess
import sys

from mlx_atomistic.shared import SharedTrajectoryRing

consumer = """
import sys
import mlx.core as mx
from mlx_atomistic.shared import SharedTrajectoryReader

mx.set_default_device(mx.Device(mx.cpu, 0))
invitation = sys.stdin.readline().strip()
fds = (int(sys.argv[1]), int(sys.argv[2]))
with SharedTrajectoryReader(invitation, fds=fds, max_bytes=64 << 20, timeout=30) as reader:
    while (frame := reader.read()) is not None:
        with frame:
            mean_x = mx.mean(frame.mlx()[:, 0])
            frame.release(mean_x)
            last_observation = (frame.step, frame.time, float(mean_x))
"""

n_atoms = sim.state.positions.shape[0]
with SharedTrajectoryRing(n_atoms, slots=3, max_bytes=64 << 20, timeout=30) as ring:
    with ring.reader_fds() as fds:
        child = subprocess.Popen(
            [sys.executable, "-B", "-c", consumer, *map(str, fds)],
            pass_fds=fds,
            stdin=subprocess.PIPE,
            text=True,
        )
    try:
        child.stdin.write(ring.descriptor + "\n")
        child.stdin.close()
        ring.wait_for_readers()
        sim.attach_sink(ring)
        try:
            sim.run(10)
        finally:
            sim.detach_sink(ring)
        ring.finish()
        if child.wait(timeout=30) != 0:
            raise RuntimeError("trajectory reader failed")
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=30)
        child.stdin.close()
```

Set `readers=N` and call `ring.reader_fds()` once per observer. Pass only
that observer's pair through `pass_fds` in the order returned. Leave the
handoff context immediately after launch to close the parent's copies.
The child reader owns the inherited ends and closes them on exit or
failed attachment. All readers receive the same private invitation before
`wait_for_readers()`. Membership is fixed for the generation. Each endpoint
runs on one thread. All readers see the same ordered samples,
including the initial sample when the simulation emits it. Diagnostics and
barostat events do not create extra frames.

## Sample fields and copy boundary

| Field | Representation |
| --- | --- |
| `step` and `time` | Signed 64-bit step and float64 time, returned as Python values |
| `positions` | Read-only NumPy view of `(n_atoms, 3)` float32 triples |
| `velocities` | Same layout with `velocities=True`, otherwise `None` |
| `cell` | Full `(3, 3)` float32 row-vector matrix, or `None` for a nonperiodic sample |
| `scalars` | Named float64 measurements, returned as Python floats |

Values retain the simulation's units and atom order. Agree on the topology
and units with the reader separately. Supply `measurements` to the publisher
as a mapping of names to scalar functions of the current sample. For example,
`{"mean_x": lambda event: mx.mean(event.state.positions[:, 0])}` computes one
coordinate mean. A diagnostic emitted separately may have a different
cadence. The publisher never substitutes a nearby measurement.

The publisher evaluates the selected private MLX arrays, borrows NumPy
views with `copy=False` and makes one host assignment per selected array into
a preallocated shared slot. Adding readers leaves this copy count unchanged.
The two control pipes per reader carry a generation token and fixed-size
sequence numbers. No array payload crosses either pipe.

NumPy readers alias the mapping. To borrow an MLX input, use
`frame.mlx("positions")`, `frame.mlx("velocities")` or `frame.mlx("cell")`.
The reader requires a page-aligned, dense native float32 array, calls
`mx.from_dlpack(..., copy=False)` and verifies the pointer, dtype, shape and
contiguity. Unsupported imports raise an exception. NumPy access remains
available when a CPU-only MLX build cannot import the buffer. Pointer
identity establishes the import boundary only. Subsequent computations
can allocate, copy or synchronize independently.

## Release and shutdown

Each reader holds at most one lease. Use the NumPy views inside
`with frame:` and discard all slices, memoryviews and other aliases before
exit. For MLX, use one stream throughout the lease and pass pending results
to `frame.release(*outputs)`. Release evaluates those results and synchronizes
the stream used for MLX import. A remaining input view, an output that
aliases it or an unevaluated graph can still keep the root alive. In that
case release raises `BufferError` and withholds the acknowledgment. Drop
the aliases, evaluate any outstanding graph and retry release on the same
frame. Field access ends at the first release attempt.

The publisher must receive the matching sequence acknowledgment from every
reader before reusing that slot. A stalled reader applies backpressure.
For large rings, the publisher also limits outstanding eight-byte records
to `PIPE_BUF // 8` so both control directions can make progress.
A control timeout, invalid acknowledgment or failed publication aborts the
generation. The publisher never assumes that a disconnected reader is done
with its slot. The timeout bounds pipe operations only. It cannot interrupt
an MLX evaluation or user callback.

Call `ring.finish()` to drain all acknowledgments, signal end of stream and
unlink the segment. Only the explicit end marker makes `read()` return
`None`. Plain `close()` or leaving the publisher context without finishing
aborts the stream. Closing a reader with a live lease sends no acknowledgment.
An outstanding view pins its local mapping even if the publisher unlinks the
name. Discard it promptly. A reader cannot unlink the name, so a failed
attachment leaves the segment available to the publisher, the other readers
and a later retry. Only the publisher removes the segment. It keeps Python's
resource tracker enabled as a crash safeguard.

### If a reader stops during a run

A reader that exits or exceeds the timeout makes `Simulation.run` raise. That
advance is incomplete, because random streams and observations can be ahead of
the committed state. The session then refuses its state, frames, exports,
checkpoints and further runs. Attaching another reader does not reopen it.

Call `sim.checkpoint()` before a run with readers. To continue, pass that
checkpoint to `Simulation.from_checkpoint`, attach a new ring and repeat the
steps that followed it.

## Budget and trust boundary

On little-endian macOS and Linux this uses POSIX shared memory and anonymous
kernel pipes. The publisher creates the segment with
`multiprocessing.shared_memory`, and readers open it directly. There is
no network listener, trajectory file, file-backed fallback, mounted
RAM disk or background writer. Linux may expose kernel-managed POSIX names under `/dev/shm`.
The operating system can page or swap memory. Shared memory offers no
guarantee of physical residency or zero system disk activity.

Use `SharedTrajectoryRing.required_bytes(n_atoms, slots=3)` to estimate the
shared allocation before opening the publisher. Include `velocities=True`
in the estimate when requested. One page holds the descriptor. Each slot contains
one page for its cell, header and scalar values, then one page-rounded
array for positions and another if velocities are enabled. Each vector
array needs `12 * n_atoms` bytes before rounding. Both endpoints require a
positive integer `max_bytes`. The publisher checks the full allocation
before creation. Readers check the invitation size against their budget.
Before mapping, they check that the segment belongs to the current user, is
private to that user and has exactly the expected size. They validate the
versioned header before joining.
The budget excludes private simulation arrays, process objects, pipe
buffers and analysis outputs. Check the host's available shared memory
separately.

Keep the descriptor private. The generation detects stale or mismatched
invitations. This protocol assumes cooperative local peers. NumPy views
are read-only, but native code and DLPack consumers can access writable
storage. Never mutate shared fields, retain raw pointers across release
or send an acknowledgment on behalf of another process.
