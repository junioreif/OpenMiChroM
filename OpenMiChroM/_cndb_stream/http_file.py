"""Bounded random-access HTTP file for h5py. No cookies or credentials."""
from collections import OrderedDict
from http.client import HTTPConnection, HTTPSConnection
import io
import re
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit

from .exceptions import RemoteAccessError, RangeRequestUnsupportedError
from .remote import validate_http_url
from .archive import NATIVES


def download_url(url):
    """Translate common public share URLs. Leave other (including signed) URLs intact."""
    parts = urlsplit(validate_http_url(url))
    if parts.username is not None or parts.password is not None:
        raise ValueError("Credentials in CNDB URLs are not supported.")
    host = parts.hostname
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    if host in ("www.dropbox.com", "dropbox.com") and parts.path.startswith(("/s/", "/scl/fi/")):
        query.pop("raw", None)
        query["dl"] = "1"
    elif host == "drive.google.com":
        match = re.fullmatch(r"/file/d/([\w-]+)(?:/(?:view|preview))?/?", parts.path)
        file_id = match[1] if match else query.get("id") if parts.path == "/open" else None
        if not file_id:
            return url
        keys = {"export": "download", "id": file_id}
        if "resourcekey" in query:
            keys["resourcekey"] = query["resourcekey"]
        return "https://drive.google.com/uc?" + urlencode(keys)
    elif host == "1drv.ms" or (host == "onedrive.live.com" and
                                parts.path in ("/", "/view", "/edit", "/redir")):
        query["download"] = "1"
    else:
        return url
    return parts._replace(query=urlencode(query), fragment="").geturl()


class RangeFile(io.RawIOBase):
    """One persistent connection, 64 bounded LRU pages. Strict 206 only."""

    def __init__(self, url, timeout=30, page_size=32768, request_limit=None):
        self.url = download_url(url)
        self.request_limit = request_limit
        self.timeout = timeout
        self.pages = OrderedDict()
        self.page_size = page_size
        self.pos = self.bytes_read = self.requests = 0
        self.connection = self.size = self.etag = None
        try:
            self.pages[0] = self.fetch(0, page_size)
            # A valid HDF5 file can start with a power-of-two user block.
            signature = b"\x89HDF\r\n\x1a\n"
            if not self.pages[0].startswith(NATIVES) and not any(self.pages[0].startswith(signature, offset)
                       for offset in (0, 512, 1024, 2048, 4096, 8192, 16384)):
                raise RemoteAccessError("Expected HDF5 or CNDB binary, not a preview or login page.")
        except BaseException:
            self.close()
            raise

    def _disconnect(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def close(self):
        self._disconnect()
        self.pages.clear()
        super().close()

    def fetch(self, start, stop):
        if not 0 <= start < stop or stop - start > 64 * 1024**2:
            raise RemoteAccessError("Invalid or oversized range.")
        retried = False
        for _ in range(6):
            if self.request_limit is not None and self.requests >= self.request_limit:
                raise RemoteAccessError("HTTP inspection request budget exhausted.")
            parts = urlsplit(self.url)
            if self.connection is None:
                cls = HTTPSConnection if parts.scheme == "https" else HTTPConnection
                self.connection = cls(parts.hostname, parts.port, timeout=self.timeout)
            headers = {"Range": f"bytes={start}-{stop-1}", "Accept-Encoding": "identity",
                       "User-Agent": "OpenMiChroM/CNDB"}
            if self.etag:
                headers["If-Match"] = self.etag
            self.requests += 1
            received_headers = False
            try:
                target = parts._replace(scheme="", netloc="", fragment="").geturl() or "/"
                self.connection.request("GET", target, headers=headers)
                with self.connection.getresponse() as response:
                    received_headers = True
                    if response.status in (301, 302, 303, 307, 308):
                        url = urljoin(self.url, response.getheader("Location", ""))
                        new = urlsplit(validate_http_url(url))
                        if new.username is not None or (parts.scheme == "https" and new.scheme != "https"):
                            raise RemoteAccessError("Unsafe CNDB redirect.")
                        self.url = url
                        self._disconnect()
                        continue
                    if response.status != 206:
                        raise RangeRequestUnsupportedError(
                            f"CNDB requires HTTP 206, received {response.status}. "
                            "Use a direct file URL with byte-range support.")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.getheader("Content-Range", ""))
                    if not match or response.getheader("Content-Encoding", "identity") != "identity":
                        raise RemoteAccessError("Invalid Content-Range or encoded response.")
                    first, last, size = map(int, match.groups())
                    if (first != start or last < first or last != min(size, stop)-1
                            or self.size not in (None, size)):
                        raise RemoteAccessError("Inconsistent HTTP range or file length.")
                    tag = response.getheader("ETag")
                    if self.etag and tag != self.etag:
                        raise RemoteAccessError("CNDB changed during streaming.")
                    self.size = size
                    self.etag = tag if tag and not tag.startswith("W/") else None
                    expected = last-first+1
                    data = response.read(expected+1)
                    if len(data) != expected:
                        raise RemoteAccessError("Incomplete CNDB range.")
                    self.bytes_read += len(data)
                    return data
            except (ConnectionResetError, BrokenPipeError):
                # The peer may retire an idle connection just before our GET
                # (RemoteDisconnected is a ConnectionResetError). Retry once
                # before any headers, preserving If-Match and the request cap.
                self._disconnect()
                if received_headers or retried:
                    raise
                retried = True
                continue
            except BaseException:
                self._disconnect()
                raise
        raise RemoteAccessError("Too many redirects.")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        pos = (0, self.pos, self.size)[whence] + offset
        if pos < 0:
            raise ValueError("Negative file position.")
        self.pos = pos
        return pos

    def readinto(self, buffer):
        length = min(len(buffer), self.size-self.pos)
        if length <= 0:
            return 0
        if length > self.page_size:
            buffer[:length] = self.fetch(self.pos, self.pos+length)
            self.pos += length
            return length
        cursor = 0
        while cursor < length:
            base = self.pos // self.page_size * self.page_size
            if base not in self.pages:
                self.pages[base] = self.fetch(base, min(self.size, base+self.page_size))
                if len(self.pages) > 64:
                    self.pages.popitem(last=False)
            self.pages.move_to_end(base)
            begin = self.pos - base
            data = self.pages[base][begin:begin+length-cursor]
            buffer[cursor:cursor+len(data)] = data
            cursor += len(data)
            self.pos += len(data)
        return length
