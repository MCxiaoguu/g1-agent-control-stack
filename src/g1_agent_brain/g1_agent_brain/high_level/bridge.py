import json
import socket


class BridgeClient:

    def __init__(self, host: str, port: int):
        self._host = host
        self._port = port
        self._sock: socket.socket | None = None

    def connect(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.connect((self._host, self._port))

    def call(self, req: dict) -> dict:
        if self._sock is None:
            self.connect()
        try:
            self._sock.sendall(json.dumps(req).encode() + b"\n")
            return self._recv_line()
        except (ConnectionResetError, BrokenPipeError, OSError):
            self.connect()
            self._sock.sendall(json.dumps(req).encode() + b"\n")
            return self._recv_line()

    def _recv_line(self) -> dict:
        buf = b""
        while b"\n" not in buf:
            data = self._sock.recv(65536)
            if not data:
                raise ConnectionError("bridge closed")
            buf += data
        line, _ = buf.split(b"\n", 1)
        return json.loads(line)

    def close(self):
        if self._sock:
            self._sock.close()
            self._sock = None
