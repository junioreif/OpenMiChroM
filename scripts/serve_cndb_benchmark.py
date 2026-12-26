"""Serve immutable CNDB files privately over an SSH port forward (Unix).

Run in the scratch directory, passing only the desired basenames. Keep the
printed base URL private; append each filename to it. Stop with Ctrl+C.
"""
import argparse
from contextlib import contextmanager, ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
import re
import secrets
import stat

MAX_RANGE = 64 * 1024**2


def _snapshot(fd):
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular file.")
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns


class _Ranges(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 30

    def log_message(self, *args):
        pass  # Request paths contain the session token.

    def do_GET(self):
        entry = self.server.files.get(self.path)
        if entry is None:
            return self.send_error(404)
        if "Transfer-Encoding" in self.headers or "Content-Length" in self.headers:
            return self.send_error(400)
        fd, snapshot, tag = entry
        if self.headers.get_all("If-Match", [tag]) != [tag] or _snapshot(fd) != snapshot:
            return self.send_error(412)
        size = snapshot[0]
        ranges = self.headers.get_all("Range", [])
        if len(ranges) != 1:
            return self.send_error(416)
        match = re.fullmatch(r"bytes=([0-9]{1,19})-([0-9]{1,19})", ranges[0])
        if not match:
            return self.send_error(416)
        start, end = map(int, match.groups())
        if not 0 <= end - start < MAX_RANGE or start >= size:
            return self.send_error(416)
        stop = min(end + 1, size)
        data = os.pread(fd, stop - start, start)
        if len(data) != stop - start or _snapshot(fd) != snapshot:
            return self.send_error(412)

        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{stop - 1}/{size}")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("ETag", tag)
        self.end_headers()
        self.wfile.write(data)


@contextmanager
def serve(files, port=0):
    prefix = "/" + secrets.token_urlsafe(32) + "/"
    entries = {}
    with ExitStack() as stack:
        for name in files:
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\.cndb", name) or prefix + name in entries:
                raise ValueError("Pass unique .cndb basenames in the current directory.")
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            stack.callback(os.close, fd)
            entries[prefix + name] = (fd, _snapshot(fd), '"' + secrets.token_hex(16) + '"')
        with ThreadingHTTPServer(("127.0.0.1", port), _Ranges) as server:
            server.daemon_threads = False  # Keep descriptors open through the final request.
            server.files = entries
            yield server, f"http://127.0.0.1:{server.server_port}{prefix}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    with serve(args.files, args.port) as (server, url):
        print(url, flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
