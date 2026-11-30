"""Compare the synchronous streamed writer with and without node-local admission."""

import argparse
import json
import os
import queue
import socket
from datetime import timedelta
from functools import wraps
from pathlib import Path
from threading import Event, Thread
from time import monotonic_ns
from unittest.mock import patch

import torch
from torch import distributed as dist
from torch.distributed.checkpoint import SavePlan
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.storage import WriteResult

from megatron.core.dist_checkpointing import ShardedObject, ShardedTensor, load, save
from megatron.core.dist_checkpointing.strategies import filesystem_async, state_dict_saver
from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy
from megatron.core.dist_checkpointing.strategies.writer_slot import node_writer_lock
from megatron.core.msc_utils import MultiStorageClientFeature


SHAPE = (3584, 8960)
COPIES = 8


def optional_memory_psi(path=Path("/proc/pressure/memory")):
    """Report unavailable kernel telemetry explicitly without failing the checkpoint."""
    try:
        return dict(status="available", value=path.read_text().strip())
    except (FileNotFoundError, PermissionError) as error:
        return dict(status="unavailable", reason=type(error).__name__)


def snapshot():
    """Capture this rank's node memory and CPU process memory without GPU synchronization."""
    keys = {"MemAvailable", "Dirty", "Writeback", "AnonPages", "Shmem", "Cached", "Unevictable"}
    memory = {k: int(v.split()[0]) for line in Path("/proc/meminfo").read_text().splitlines()
              for k, _, v in [line.partition(":")] if k in keys}
    process = {k: int(v.split()[0]) for line in Path("/proc/self/status").read_text().splitlines()
               for k, _, v in [line.partition(":")] if k in {"VmRSS", "VmHWM", "RssAnon"}}
    return dict(mem_kib=memory, process_kib=process, memory_psi=optional_memory_psi())


def child_rss_kib():
    """Report direct child RSS when procfs exposes it; RSS is not unique memory."""
    tasks = Path("/proc/self/task")
    children = set()
    try:
        for task in tasks.iterdir():
            try:
                children.update(int(pid) for pid in (task / "children").read_text().split())
            except FileNotFoundError:
                continue
    except OSError:
        return None
    rss = {}
    for pid in sorted(children):
        try:
            lines = Path(f"/proc/{pid}/status").read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            if line.startswith("VmRSS:"):
                rss[pid] = int(line.split()[1])
                break
    return rss


def run_arm(root, rank, world, mode):
    """Save full-sized tensor items and require exact reload with the unmodified loader."""
    checkpoint = root / mode
    if rank == 0:
        checkpoint.mkdir()
    dist.barrier()

    def state(*, empty):
        shard = {"iteration": 1, "rng": ShardedObject("rng", {"rank": rank}, (world,), (rank,))}
        for i in range(COPIES):
            for name, dtype in (("weight", torch.bfloat16), ("moment", torch.float32)):
                key = f"{name}_{i}"
                tensor = torch.full(SHAPE, 0 if empty else i * world + rank + 1,
                                    device="cuda", dtype=dtype)
                shard[key] = ShardedTensor.from_rank_offsets(key, tensor, (0, rank, world))
        return shard

    cls = filesystem_async.FileSystemWriterAsync
    prepare, write = cls.prepare_write_data, cls.write_preloaded_data
    item, fsync = filesystem_async._write_item, os.fsync
    gather, broadcast = state_dict_saver._DistWrapper.gather_object, dist.broadcast
    stages, group = [], None
    writing = False
    n_items = 0
    host = socket.gethostname()
    with (root / f"{mode}-rank-{rank}.jsonl").open("x") as events:
        def emit(event, **fields):
            print(json.dumps(dict(event=event, rank=rank, host=host,
                                  monotonic_ns=monotonic_ns(), **fields)), file=events, flush=True)

        def observe_prepare(writer, *args):
            compare_queue = mode in ("manager", "local")
            extra = {"child_rss_kib": child_rss_kib()} if compare_queue else {}
            emit("prepare_enter", **extra, **snapshot())
            result = prepare(writer, *args)
            if len(writer.write_buckets) != 1:
                raise ValueError("fixture expected one bucket per rank")
            if compare_queue:
                in_process = isinstance(writer.results_queue, queue.Queue)
                if in_process != (mode == "local"):
                    raise ValueError("unexpected synchronous writer results queue")
                emit("prepare_exit", local_results=in_process, child_rss_kib=child_rss_kib(), **snapshot())
            else:
                emit("prepare_exit", **snapshot())
            return result

        # The native writer uses inspect.signature to decide whether to pass use_msc.
        @wraps(write)
        def observe_write(*args, **kwargs):
            nonlocal writing
            emit("write_enter", **snapshot())
            writing = True
            try:
                result = write(*args, **kwargs)
                if result is None or isinstance(result[1], BaseException):
                    raise RuntimeError(f"fixture writer failed: {result}")
                return result
            finally:
                writing = False
                emit("write_exit", **snapshot())

        # Preserve the writer's separate serialization_format capability check.
        @wraps(item)
        def observe_item(transforms, stream, data, write_item, storage_key, **kwargs):
            nonlocal n_items
            if not isinstance(data, torch.Tensor):
                return item(transforms, stream, data, write_item, storage_key, **kwargs)
            if data.device.type != "cpu" or data.is_pinned():
                raise ValueError("expected pageable CPU serialization input")
            n_items += 1
            emit("serialize_enter", item=n_items, bytes=data.numel() * data.element_size(), **snapshot())
            result = item(transforms, stream, data, write_item, storage_key, **kwargs)
            emit("serialize_exit", item=n_items, **snapshot())
            return result

        def observe_fsync(fd):
            if not writing:
                return fsync(fd)
            emit("fsync_enter", **snapshot())
            result = fsync(fd)
            emit("fsync_exit", **snapshot())
            return result

        def observe_gather(wrapper, value):
            nonlocal group
            if (wrapper.group is None or dist.get_backend(wrapper.group) != "gloo"
                    or wrapper.get_world_size() != world or wrapper.rank != rank):
                raise ValueError("unexpected save metadata group")
            if group is None:
                group = wrapper.group
            if group is not wrapper.group:
                raise ValueError("save metadata switched groups")
            if isinstance(value, SavePlan):
                stage = "plan"
            elif isinstance(value, list) and value and all(isinstance(x, WriteResult) for x in value):
                stage = "write_results"
            else:
                raise ValueError("unexpected save metadata value")
            result = gather(wrapper, value)
            stages.append(stage)
            return result

        def observe_broadcast(tensor, *args, **kwargs):
            if group is not None and kwargs.get("group") is group:
                if tensor.device.type != "cpu" or tensor.numel() != 1 or kwargs.get("src") != 0:
                    raise ValueError("unexpected save status shape or device")
                stages.append("status")
            return broadcast(tensor, *args, **kwargs)

        strategy = TorchDistSaveShardedStrategy(metadata_gloo=True, sync_local_results=mode == "local")
        strategy.staging_mode = "streamed"
        if mode in ("one", "manager", "local"):
            strategy.streamed_writer_lock = node_writer_lock(os.environ["TMPDIR"], rank)
        payload = state(empty=False)
        dist.barrier()
        # Compare incremental writer memory; do not starve the node to manufacture a result.
        if snapshot()["mem_kib"]["MemAvailable"] < 16 * 2**20:
            raise ValueError("insufficient available memory for the bounded writer A/B")
        stop = Event()
        with (root / f"{mode}-memory-{rank}.jsonl").open("x") as samples:
            def sample():
                while not stop.is_set():
                    print(json.dumps(dict(monotonic_ns=monotonic_ns(), **snapshot())),
                          file=samples, flush=True)
                    stop.wait(0.1)

            sampler = Thread(target=sample)
            sampler.start()
            try:
                emit("save_enter", **snapshot())
                with (
                    patch.object(cls, "prepare_write_data", observe_prepare),
                    patch.object(cls, "write_preloaded_data", staticmethod(observe_write)),
                    patch.object(filesystem_async, "_write_item", observe_item),
                    patch.object(os, "fsync", observe_fsync),
                    patch.object(state_dict_saver._DistWrapper, "gather_object", observe_gather),
                    patch.object(dist, "broadcast", observe_broadcast),
                ):
                    save(payload, str(checkpoint), strategy)
                emit("save_exit", **snapshot())
            finally:
                stop.set()
                sampler.join()

        if n_items != 2 * COPIES or stages != ["plan", "write_results", "status"] or dist.get_backend() != "nccl":
            raise ValueError("unexpected save stages, item count, or default backend")
        del payload, strategy
        restored = load(state(empty=True), str(checkpoint))
        if restored["iteration"] != 1 or restored["rng"] != {"rank": rank}:
            raise ValueError("checkpoint iteration or rank object mismatch")
        for i in range(COPIES):
            for name, dtype in (("weight", torch.bfloat16), ("moment", torch.float32)):
                tensor = restored[f"{name}_{i}"]
                if tensor.dtype != dtype or tensor.shape != SHAPE or not torch.all(tensor == i * world + rank + 1):
                    raise ValueError(f"checkpoint tensor mismatch: {name}_{i}")
        emit("passed", metadata=stages, default_backend=dist.get_backend())
    dist.barrier()


def check_local_results_failure(root, rank, world):
    """Inject a local writer failure and require the native all-rank failure path."""
    checkpoint = root / "injected-failure"
    if rank == 0:
        checkpoint.mkdir()
    dist.barrier()

    cls = filesystem_async.FileSystemWriterAsync
    write = cls.write_preloaded_data
    marker = "injected synchronous writer failure"

    @wraps(write)
    def fail_on_rank_zero(*args, **kwargs):
        if rank == 0:
            raise OSError(marker)
        return write(*args, **kwargs)

    strategy = TorchDistSaveShardedStrategy(metadata_gloo=True, sync_local_results=True)
    strategy.staging_mode = "streamed"
    strategy.streamed_writer_lock = node_writer_lock(os.environ["TMPDIR"], rank)
    weight = torch.full((128,), rank, device="cuda", dtype=torch.bfloat16)
    state = {"weight": ShardedTensor.from_rank_offsets("weight", weight, (0, rank, world))}
    try:
        with patch.object(cls, "write_preloaded_data", staticmethod(fail_on_rank_zero)):
            save(state, str(checkpoint), strategy)
    except CheckpointException as error:
        if rank == 0 and (set(error.failures) != {0} or marker not in str(error)):
            raise ValueError("did not receive the expected rank-zero writer failure") from error
    else:
        raise ValueError("injected writer failure did not propagate")

    if any((checkpoint / name).exists()
           for name in (".metadata", "metadata.json", "latest_checkpointed_iteration.txt")):
        raise ValueError("a failed save was marked complete")
    with (root / f"injected-failure-rank-{rank}.json").open("x") as receipt:
        json.dump({"rank": rank, "host": socket.gethostname(), "failure_propagated": True}, receipt)
    dist.barrier()


def main():
    """Run two arms on the same two nodes; retain both checkpoints and traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--compare-local-results", action="store_true")
    args = parser.parse_args()
    if (int(os.environ["WORLD_SIZE"]) != 8 or not dist.is_gloo_available()
            or not MultiStorageClientFeature.is_enabled()):
        raise ValueError("expected two four-rank nodes with Gloo")
    if (torch.__version__, torch.version.hip) != ("2.14.0+rocm10.1.0", "7.16.26385"):
        raise ValueError("expected image 910")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0] != "gfx942":
        raise ValueError("expected gfx942")
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if rank == 0:
            args.root.mkdir()
        dist.barrier()
        # Run the local arm first: the process-global manager stays alive once created.
        modes = ("local", "manager") if args.compare_local_results else ("four", "one")
        for mode in modes:
            run_arm(args.root, rank, world, mode)
        if args.compare_local_results:
            check_local_results_failure(args.root, rank, world)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
