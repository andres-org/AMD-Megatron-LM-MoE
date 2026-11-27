"""Check the signed synchronous writer with GPU shards and CPU save metadata."""

import argparse
from datetime import timedelta
import os
from pathlib import Path
import socket
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed.checkpoint import SavePlan
from torch.distributed.checkpoint.storage import WriteResult

from megatron.core.dist_checkpointing import ShardedObject, ShardedTensor, load, save
from megatron.core.dist_checkpointing.strategies import state_dict_saver
from megatron.core.dist_checkpointing.strategies.torch import TorchDistSaveShardedStrategy


def main():
    """Require exact shard reload without replacing the default NCCL group."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    world = int(os.environ["WORLD_SIZE"])
    if (
        world < 2 or not dist.is_gloo_available()
        or (torch.__version__, torch.version.hip) != ("2.14.0+rocm10.1.0", "7.16.26385")
    ):
        raise ValueError("expected image 910 and a multi-rank fixture with Gloo")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0] != "gfx942":
        raise ValueError("expected gfx942")
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    try:
        rank = dist.get_rank()
        if rank == 0:
            args.checkpoint.mkdir()
        dist.barrier()
        expected = torch.arange(128, device="cuda", dtype=torch.bfloat16) + rank
        moment = expected.float() * 0.25

        def sharded(weight, optimizer, token):
            offset = (0, rank, world)
            return {
                "weight": ShardedTensor.from_rank_offsets("weight", weight, offset),
                "optimizer_moment": ShardedTensor.from_rank_offsets(
                    "optimizer_moment", optimizer, offset
                ),
                "rng": ShardedObject("rng", token, (world,), (rank,)),
                "iteration": 1,
            }

        stages = []
        group = None
        gather = state_dict_saver._DistWrapper.gather_object
        broadcast = dist.broadcast

        def observe_gather(wrapper, value):
            nonlocal group
            if (wrapper.group is None or dist.get_backend(wrapper.group) != "gloo"
                    or wrapper.get_world_size() != world or wrapper.rank != rank):
                raise ValueError("save metadata used the wrong group")
            if group is None:
                group = wrapper.group
            if wrapper.group is not group:
                raise ValueError("save metadata changed groups")
            if isinstance(value, SavePlan):
                stages.append("plan")
            elif isinstance(value, list) and value and all(isinstance(x, WriteResult) for x in value):
                stages.append("write_results")
            else:
                raise ValueError("unexpected save metadata payload")
            return gather(wrapper, value)

        def observe_broadcast(tensor, *args, **kwargs):
            if group is not None and kwargs.get("group") is group:
                if tensor.device.type != "cpu" or tensor.numel() != 1 or kwargs.get("src") != 0:
                    raise ValueError("save status must be a one-element CPU tensor from rank zero")
                stages.append("status")
            return broadcast(tensor, *args, **kwargs)

        strategy = TorchDistSaveShardedStrategy(metadata_gloo=True)
        strategy.staging_mode = "streamed"
        with patch.object(state_dict_saver._DistWrapper, "gather_object", observe_gather):
            with patch.object(dist, "broadcast", observe_broadcast):
                save(sharded(expected, moment, {"rank": rank}), str(args.checkpoint), strategy)
        if stages != ["plan", "write_results", "status"] or dist.get_backend() != "nccl":
            raise ValueError(f"wrong save path or modified training backend: {stages}")
        restored = load(sharded(torch.zeros_like(expected), torch.zeros_like(moment), None),
                        str(args.checkpoint))
        if (
            not torch.equal(restored["weight"], expected)
            or not torch.equal(restored["optimizer_moment"], moment)
            or restored["rng"] != {"rank": rank}
            or restored["iteration"] != 1
        ):
            raise ValueError("snapshot did not round-trip exactly")
        print(f"CKPT_METADATA_GLOO_PASS rank={rank} world={world} host={socket.gethostname()}",
              flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
