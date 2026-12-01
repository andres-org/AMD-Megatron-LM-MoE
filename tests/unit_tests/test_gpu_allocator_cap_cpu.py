"""Exercise rank-device selection and allocator cap wiring without importing Torch."""

import ast
from contextlib import redirect_stdout
from datetime import timedelta
from io import StringIO
import math
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[2]
CAP_ENV = "APERTUS_GPU_MEM_CAP_GIB"
GIB = 1 << 30


class TestGpuAllocatorCap(unittest.TestCase):
    def initialize(self, *, cap=None, gpus=4, initialized=False, error=None):
        tree = ast.parse((ROOT / "megatron/training/initialize.py").read_text(encoding="utf-8"))
        definitions = [
            node for node in tree.body
            if (isinstance(node, ast.FunctionDef)
                and node.name in {"_apply_gpu_memory_cap", "_initialize_distributed"})
            or (isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "_GPU_MEMORY_CAP_ENV"
                        for target in node.targets))
        ]
        events = []

        def properties(device):
            events.append(("properties", device))
            return SimpleNamespace(total_memory=128 * GIB)

        def set_fraction(fraction, *, device):
            events.append(("cap", fraction, device))

        args = SimpleNamespace(
            distributed_backend="nccl", distributed_timeout_minutes=20, local_rank=2,
            world_size=64, rank=6, fake_process_group=False, cuda_graph_impl="none",
            flight_recorder_dump_path=None,
        )
        torch = SimpleNamespace(
            device=lambda name: name,
            cuda=SimpleNamespace(
                device_count=lambda: gpus, set_device=lambda rank: events.append(("select", rank)),
                get_device_properties=properties, set_per_process_memory_fraction=set_fraction,
            ),
            distributed=SimpleNamespace(
                is_initialized=lambda: initialized, get_rank=lambda: 7, get_world_size=lambda: 8,
                init_process_group=lambda **kwargs: events.append(("init", kwargs)),
            ),
        )
        scope = dict(
            get_args=lambda: args, torch=torch, timedelta=timedelta, math=math,
            print_rank_0=lambda _: None,
            os=SimpleNamespace(environ={} if cap is None else {CAP_ENV: cap}),
            inprocess_restart=SimpleNamespace(
                maybe_force_nccl_backend_init=lambda device: events.append(("restart", device)),
            ),
            mpu=SimpleNamespace(model_parallel_is_initialized=lambda: True),
        )
        exec(compile(ast.Module(body=definitions, type_ignores=[]), "initialize.py", "exec"), scope)
        store = object()
        output = StringIO()
        with redirect_stdout(output):
            if error is None:
                scope["_initialize_distributed"](None, None, store)
            else:
                with self.assertRaisesRegex(ValueError, error):
                    scope["_initialize_distributed"](None, None, store)
        expected = dict(backend="nccl", timeout=timedelta(minutes=20), store=store, world_size=64, rank=6)
        return events, expected, output.getvalue(), args

    def test_unset_does_not_touch_allocator(self):
        events, expected, output, _ = self.initialize()
        self.assertEqual(events, [("select", 2), ("init", expected), ("restart", "cuda:2")])
        self.assertNotIn("allocator cap", output)

    def test_cap_binds_selected_gpu_before_distributed_init(self):
        events, expected, output, _ = self.initialize(cap="72.5")
        self.assertEqual(events, [
            ("select", 2), ("properties", "cuda:2"), ("cap", 72.5 / 128, "cuda:2"),
            ("init", expected), ("restart", "cuda:2"),
        ])
        self.assertIn("rank 6 device cuda:2: 72.5 GiB of 128 GiB", output)

    def test_invalid_caps_do_not_set_a_limit_or_initialize_distributed(self):
        for value in ("", "bogus", "nan", "inf", "0", "-1"):
            with self.subTest(value=value):
                events, _, _, _ = self.initialize(cap=value, error="finite positive number")
                self.assertEqual(events, [("select", 2)])
        for value in ("129", "1e-12", "1e308"):
            with self.subTest(value=value):
                events, _, _, _ = self.initialize(cap=value, error="at least one byte")
                self.assertEqual(events, [("select", 2), ("properties", "cuda:2")])

    def test_opt_in_rejects_no_gpu_or_preinitialized_group(self):
        for options, error in (({"gpus": 0}, "requires a visible GPU"),
                               ({"initialized": True}, "before distributed initialization")):
            with self.subTest(**options):
                events, _, _, _ = self.initialize(cap="72", error=error, **options)
                self.assertEqual(events, [])

    def test_unset_preserves_cpu_and_preinitialized_paths(self):
        events, expected, _, _ = self.initialize(gpus=0)
        self.assertEqual(events, [("init", expected), ("restart", None)])
        events, _, _, args = self.initialize(initialized=True)
        self.assertEqual(events, [])
        self.assertEqual((args.rank, args.world_size), (7, 8))


if __name__ == "__main__":
    unittest.main()
