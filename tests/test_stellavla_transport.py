"""Local CPU websocket integration controls; run only within a Slurm allocation."""
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / ".runtime/repos/stellavla"))

if not os.environ.get("SLURM_JOB_ID"):
    raise unittest.SkipTest("Transport integration tests require a CPU allocation")

import numpy as np
from websockets.sync.server import serve
from deployment.model_server.tools import msgpack_numpy
from stellavla_transport import WebsocketClientPolicy


class TransportIntegration(unittest.TestCase):
    def start_server(self, handler):
        server = serve(handler, "127.0.0.1", 0, compression=None, max_size=None)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.shutdown)
        return server.socket.getsockname()[1]

    def test_metadata_and_ndarray_roundtrip_matches_released_bytes(self):
        image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        state = np.linspace(-1, 1, 8, dtype=np.float32)
        actions = np.linspace(-1, 1, 56, dtype=np.float64).reshape(1, 8, 7)
        request = {"examples": [{"image": [image, image[:, ::-1]], "lang": "task",
                    "state": state, "suite": "safety_static_obstacles", "level": 0,
                    "task_id": 0, "episode_id": "episode"}], "unnorm_key": "franka",
                    "do_sample": False, "use_ddim": True, "num_ddim_steps": 10}
        metadata = {"action_chunk_size": 8, "norm_mode": "min_max", "context_demo": True}
        received = []
        def handler(socket):
            socket.send(msgpack_numpy.packb(metadata))
            raw = socket.recv()
            received.append((raw, msgpack_numpy.unpackb(raw)))
            socket.send(msgpack_numpy.packb({"status": "ok", "data": {"actions": actions}}))
        port = self.start_server(handler)
        client = WebsocketClientPolicy("127.0.0.1", port)
        self.addCleanup(client.close)
        self.assertEqual(client.get_server_metadata(), metadata)
        result = client.predict_action(request)
        self.assertEqual(received[0][0], msgpack_numpy.Packer().pack(request))
        got = received[0][1]["examples"][0]
        for expected, actual in ((image, got["image"][0]), (image[:, ::-1], got["image"][1]),
                                 (state, got["state"]), (actions, result["data"]["actions"])):
            self.assertEqual(actual.shape, expected.shape)
            self.assertEqual(actual.dtype, expected.dtype)
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(client._recv_timeout, 1800)

    def test_text_error_is_not_an_action_response(self):
        def handler(socket):
            socket.send(msgpack_numpy.packb({"action_chunk_size": 8}))
            socket.recv()
            socket.send("deliberate mock server traceback")
        client = WebsocketClientPolicy("localhost", self.start_server(handler))
        self.addCleanup(client.close)
        with self.assertRaisesRegex(RuntimeError, "deliberate mock server traceback"):
            client.predict_action({"examples": []})

    def test_finite_receive_timeout(self):
        release = threading.Event()
        self.addCleanup(release.set)
        def handler(socket):
            socket.send(msgpack_numpy.packb({"action_chunk_size": 8}))
            socket.recv()
            release.wait(2)
        client = WebsocketClientPolicy("127.0.0.1", self.start_server(handler), recv_timeout=.05)
        self.addCleanup(client.close)
        with self.assertRaises(TimeoutError):
            client.predict_action({"examples": []})
        release.set()

    def test_nonlocal_destination_rejected_before_connect(self):
        for host in ("192.0.2.1", "0.0.0.0", "example.com"):
            with self.assertRaises(ValueError):
                WebsocketClientPolicy(host, 12345)

    def test_common_environment_imports_and_official_request_parity(self):
        from importlib.metadata import version
        import cv2
        from model2vla_arena_interface import ModelClient
        from stellavla_policy_adapter import _quat2axisangle, _binarize_gripper_open
        import ast
        import math
        source = ROOT / '.runtime/repos/stellavla/examples/VLA-Arena/eval_files/eval_vla_arena.py'
        parsed = ast.parse(source.read_text())
        names = {'_quat2axisangle', '_binarize_gripper_open'}
        helper_ast = ast.Module(body=[n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name in names],type_ignores=[])
        upstream = {'np': np, 'math': math}
        exec(compile(helper_ast, str(source), 'exec'),upstream)
        for q in ([0.,0.,0.,1.], [.2,.3,.1,.9273618495], [0.,0.,0.,1.00000001]):
            np.testing.assert_array_equal(_quat2axisangle(np.array(q)),upstream['_quat2axisangle'](np.array(q)))
        for g in (0., .499, .5, 1.):
            np.testing.assert_array_equal(_binarize_gripper_open(g),upstream['_binarize_gripper_open'](g))
        import websockets.sync.client
        self.assertEqual(version("websockets"), "14.2")
        self.assertEqual(version("mujoco"), "3.5.0")
        self.assertEqual(version("robosuite"), "1.5.1")
        # Deliberately broken released connection arguments fail before IO in
        # this exact environment; successful imports alone would miss this bug.
        with self.assertRaisesRegex(TypeError, "ping_interval"):
            websockets.sync.client.connect("ws://127.0.0.1:9", ping_interval=60,
                                           ping_timeout=120, open_timeout=.01)
        np.testing.assert_array_equal(_quat2axisangle(np.array([0., 0., 0., 1.])), np.zeros(3))
        self.assertEqual(_binarize_gripper_open(0.)[0], -1.)
        self.assertEqual(_binarize_gripper_open(1.)[0], 1.)
        image = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
        example = {"image": [image, image[::-1].copy()], "lang": "task",
                   "state": np.linspace(-1, 1, 8, dtype=np.float32),
                   "suite": "safety_static_obstacles", "level": 0, "task_id": 0,
                   "episode_id": "episode"}
        actions = np.arange(56, dtype=np.float64).reshape(1, 8, 7)
        queries = []
        def predict(query):
            queries.append(query)
            return {"status": "ok", "data": {"actions": actions}}
        # Exercise the official method with a plain carrier, without constructing
        # ModelClient (which would create an actual network connection).
        carrier = SimpleNamespace(task_description="task", use_ddim=True, num_ddim_steps=10,
            unnorm_key="franka", action_chunk_size=8, client=SimpleNamespace(predict_action=predict),
            _resize_image=lambda im: cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA))
        expected = {"examples": [dict(example)], "do_sample": False, "use_ddim": True,
                    "num_ddim_steps": 10, "unnorm_key": "franka"}
        reference = ModelClient.step(carrier, dict(example), step=0)
        self.assertEqual(msgpack_numpy.packb(queries[0]), msgpack_numpy.packb(expected))
        np.testing.assert_array_equal(reference["raw_action"]["world_vector"], actions[0, 0, :3])


if __name__ == "__main__":
    unittest.main()
