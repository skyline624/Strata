"""Private companion socket for engines that support keeping their weights in RAM."""

import logging
import os
import socketserver
import threading
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def standby_socket(socket_path, suspend, resume):
    path = Path(str(socket_path) + ".memory")
    path.unlink(missing_ok=True)

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                self.connection.settimeout(5)
                action = self.rfile.readline(8)
                if action == b"sleep\n":
                    suspend()
                elif action == b"wake\n":
                    resume()
                else:
                    return
                self.wfile.write(b"OK\n")
            except Exception:
                logging.getLogger(__name__).exception("Engine standby command failed")
                self.wfile.write(b"ERROR\n")

    class Server(socketserver.UnixStreamServer):
        def server_bind(self):
            super().server_bind()
            os.chmod(path, 0o600)

    with Server(str(path), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join()
            path.unlink(missing_ok=True)
