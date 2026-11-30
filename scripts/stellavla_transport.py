"""Local StellaVLA wire protocol compatible with the common Arena websockets 14.2.

Only transport differs from the released client: unsupported sync keepalive
arguments are omitted and receive calls have a finite timeout. Requests,
metadata, ndarray encoding, and responses use the released msgpack implementation.
"""
import ipaddress
import time

from websockets.sync.client import connect

from deployment.model_server.tools import msgpack_numpy


class WebsocketClientPolicy:
    def __init__(self, host="127.0.0.1", port=10093, *, recv_timeout=1800,
                 connect_timeout=30):
        address = "127.0.0.1" if host == "localhost" else host
        if not ipaddress.ip_address(address).is_loopback:
            raise ValueError("StellaVLA transport requires a loopback server")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Invalid local server port")
        if recv_timeout <= 0 or connect_timeout <= 0:
            raise ValueError("Transport timeouts must be positive")
        uri_host = f"[{address}]" if ":" in address else address
        self._uri = f"ws://{uri_host}:{port}"
        self._recv_timeout = recv_timeout
        self._packer = msgpack_numpy.Packer()
        # The supervisor's model-ready marker can precede listener binding by a
        # moment. Only connection refusal is retried, before any request is sent.
        deadline = time.monotonic() + connect_timeout
        while True:
            try:
                self._ws = connect(self._uri, compression=None, max_size=None,
                                   open_timeout=min(10, max(.01, deadline - time.monotonic())))
                break
            except ConnectionRefusedError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Local StellaVLA server did not bind within {connect_timeout}s") from None
                time.sleep(min(.1, remaining))
        try:
            self._server_metadata = self._receive()
        except BaseException:
            self.close()
            raise

    def _receive(self):
        response = self._ws.recv(timeout=self._recv_timeout)
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return msgpack_numpy.unpackb(response)

    def get_server_metadata(self):
        return self._server_metadata

    def predict_action(self, query_info):
        self._ws.send(self._packer.pack(query_info))
        return self._receive()

    def close(self):
        try:
            self._ws.close()
        except Exception:
            pass
