"""Exercise startup argument wiring without importing Torch or initializing GPUs."""

import argparse
import ast
from contextlib import contextmanager
from datetime import timedelta
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def load_stdlib_module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {name: module}):
        spec.loader.exec_module(module)
        yield module


class TestEagerNcclInit(unittest.TestCase):
    def test_cli_defaults_off(self):
        configs = load_stdlib_module("_dist_config_cpu", "megatron/training/config/common_config.py")
        factories = load_stdlib_module("_arg_factory_cpu", "megatron/training/argument_utils.py")
        with configs as config, factories as factory:
            parser = argparse.ArgumentParser()
            factory.ArgumentGroupFactory(config.DistributedInitConfig).build_group(parser, "distributed init")
            self.assertFalse(parser.parse_args([]).eager_nccl_init)
            self.assertTrue(parser.parse_args(["--eager-nccl-init"]).eager_nccl_init)

    def initialize(self, *, enabled=None, backend="nccl", gpus=4, fake=False, initialized=False):
        tree = ast.parse((ROOT / "megatron/training/initialize.py").read_text(encoding="utf-8"))
        function = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_initialize_distributed"
        )
        args = SimpleNamespace(
            distributed_backend=backend, distributed_timeout_minutes=20, local_rank=2,
            world_size=64, rank=6, fake_process_group=fake, cuda_graph_impl="none",
            flight_recorder_dump_path=None,
        )
        if enabled is not None:
            args.eager_nccl_init = enabled
        kwargs_seen, events = [], []
        fake_store, original_store = object(), object()

        def init_process_group(**kwargs):
            events.append(("init", None))
            kwargs_seen.append(kwargs)

        torch = SimpleNamespace(
            device=lambda name: name,
            cuda=SimpleNamespace(
                device_count=lambda: gpus, set_device=lambda rank: events.append(("select", rank)),
            ),
            distributed=SimpleNamespace(
                is_initialized=lambda: initialized, get_rank=lambda: 7, get_world_size=lambda: 8,
                init_process_group=init_process_group,
            ),
        )
        scope = dict(
            get_args=lambda: args, torch=torch, timedelta=timedelta,
            print_rank_0=lambda _: None, print=lambda _: None,
            os=SimpleNamespace(environ={}), is_torch_min_version=lambda _: True,
            inprocess_restart=SimpleNamespace(
                maybe_force_nccl_backend_init=lambda device: events.append(("restart", device)),
            ),
            mpu=SimpleNamespace(
                model_parallel_is_initialized=lambda: events.append(("check_mpu", None)) or True,
            ),
        )
        exec(compile(ast.Module(body=[function], type_ignores=[]), "initialize.py", "exec"), scope)
        with patch.dict(sys.modules, {
            "torch.testing._internal.distributed.fake_pg": SimpleNamespace(FakeStore=lambda: fake_store),
        }):
            scope["_initialize_distributed"](None, None, original_store)
        expected = dict(backend="fake" if fake else backend, timeout=timedelta(minutes=20),
                        store=fake_store if fake else original_store, world_size=64, rank=6)
        return kwargs_seen, expected, events, args

    def test_opt_in_binds_selected_gpu(self):
        calls, expected, events, _ = self.initialize(enabled=True)
        self.assertEqual(calls, [dict(expected, device_id="cuda:2")])
        self.assertEqual(events, [("select", 2), ("init", None), ("restart", "cuda:2"), ("check_mpu", None)])

    def test_default_and_other_backends_keep_original_kwargs(self):
        for options in ({}, {"enabled": False}, {"enabled": True, "backend": "gloo"},
                        {"enabled": True, "gpus": 0, "backend": "nccl"}, {"enabled": True, "fake": True}):
            with self.subTest(**options):
                calls, expected, _, _ = self.initialize(**options)
                self.assertEqual(calls, [expected])

    def test_existing_process_group_is_not_reinitialized(self):
        calls, _, events, args = self.initialize(enabled=True, initialized=True)
        self.assertEqual(calls, [])
        self.assertEqual(events, [("check_mpu", None)])
        self.assertEqual((args.rank, args.world_size), (7, 8))


if __name__ == "__main__":
    unittest.main()
