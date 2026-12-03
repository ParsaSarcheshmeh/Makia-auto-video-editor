"""Unit coverage for local-only assistant routing without starting/downloading real models."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch


def fixture():
    name = "_makia_mobile_fixture"
    package = ModuleType(name)
    seen = []

    @contextmanager
    def run(model):
        seen.append(("run", model))
        yield "http://127.0.0.1:21500/v1"

    def chat(conn, model, messages, **kwargs):
        seen.append(("chat", conn, model, messages, kwargs))
        return '{"reply":"A proposed edit","action":null}'

    package.catalog = SimpleNamespace(get=lambda mid: {"id": mid}, is_installed=lambda _: True)
    package.clients = SimpleNamespace(Conn=lambda url, **kw: (url, kw), chat=chat)
    package.runtimes = SimpleNamespace(llama_server_bin=lambda: "/fixture/llama-server", llama=SimpleNamespace(run=run))
    with patch.dict(sys.modules, {name: package}):
        spec = importlib.util.spec_from_file_location(f"{name}.mobile_control", Path(__file__).with_name("mobile_control.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    mod._engine_available = lambda: bool(package.runtimes.llama_server_bin())
    return mod, package, seen


def request(model="gemma-4-e2b-qat"):
    return dict(model_id=model, duration_seconds=4., message="Trim the start", trim_start=0., trim_end=4.,
                speed=1., rotate=0, mute=False)


class TestMobileControl(unittest.TestCase):
    def test_local_fixed_model_no_fallback(self):
        mod, _pkg, seen = fixture()
        self.assertTrue(mod.ready("gemma-4-e2b-qat"))
        self.assertFalse(mod.ready("owner-provider"))
        response = mod.answer(request())
        self.assertEqual(response["action"], None)
        _, conn, name, messages, opts = seen[-1]
        self.assertEqual(seen[0], ("run", "gemma-4-e2b-qat"))
        self.assertEqual(conn[0], "http://127.0.0.1:21500/v1")
        self.assertTrue(conn[1]["local"])
        self.assertEqual(name, "local")
        self.assertIn("must review", messages[0]["content"])
        self.assertEqual(opts["max_tokens"], 320)
        with self.assertRaises(mod.NotReady):
            mod.answer(request("owner-provider"))
        self.assertEqual(len(seen), 2)

    def test_no_runtime_and_busy_fail_closed(self):
        mod, pkg, seen = fixture()
        pkg.runtimes.llama_server_bin = lambda: None
        self.assertFalse(mod.ready("gemma-4-e2b-qat"))
        with self.assertRaises(mod.NotReady):
            mod.answer(request())
        with mod._SLOT:
            with self.assertRaises(mod.Busy):
                mod.answer(request())
        self.assertFalse(seen)


if __name__ == "__main__":
    unittest.main()
