import sys
import threading
from pathlib import Path

import pytest

from drivevla.data.cache import (
    CacheFullError,
    CommandFetcher,
    FetchError,
    HttpFetcher,
    LocalFetcher,
    ShardCache,
)
from drivevla.utils.manifest import Manifest
from drivevla.utils.storage import directory_size

SIZE = 1000


@pytest.fixture
def source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    for i in range(6):
        (source / f"s{i}.tar").write_bytes(bytes([i]) * SIZE)
    return source


@pytest.fixture
def manifest(source: Path) -> Manifest:
    manifest = Manifest()
    for i in range(6):
        manifest.add_file(source, f"s{i}.tar")
        manifest.record_location(f"s{i}.tar", "laptop", archive=True)
    return manifest


def _cache(tmp_path: Path, manifest: Manifest, fetcher, limit: int = 3 * SIZE, **kwargs):
    return ShardCache(tmp_path / "cache", limit, manifest, fetcher, retry_delay_s=0, **kwargs)


def _names(cache: ShardCache) -> list[str]:
    return sorted(p.name for p in cache.root.glob("*.tar"))


class SpyFetcher(LocalFetcher):
    """Records fetches and the largest cache size ever seen, including partial files."""

    def __init__(self, source: Path, cache_root: Path) -> None:
        super().__init__(source)
        self.cache_root, self.fetched, self.peak = cache_root, [], 0

    def __call__(self, name: str, destination: Path) -> None:
        super().__call__(name, destination)
        self.fetched.append(name)
        self.peak = max(self.peak, directory_size(self.cache_root))


def test_never_goes_over_the_limit(tmp_path: Path, source: Path, manifest: Manifest) -> None:
    spy = SpyFetcher(source, tmp_path / "cache")
    with _cache(tmp_path, manifest, spy) as cache:
        for a, b in [(0, 1), (2, 3), (4, 5), (0, 3), (1, 5)]:
            names = [f"s{a}.tar", f"s{b}.tar"]
            for path in cache.acquire(names).values():
                assert path.stat().st_size == SIZE
            assert directory_size(cache.root) <= 3 * SIZE
            cache.release(names)
    assert spy.peak <= 3 * SIZE


def test_evicts_least_recently_used(tmp_path: Path, source: Path, manifest: Manifest) -> None:
    with _cache(tmp_path, manifest, LocalFetcher(source)) as cache:
        for i in (0, 1, 2, 0, 3):
            with cache.lease([f"s{i}.tar"]):
                pass
        assert _names(cache) == ["s0.tar", "s2.tar", "s3.tar"]


def test_shards_in_use_or_pinned_are_never_evicted(
    tmp_path: Path, source: Path, manifest: Manifest
) -> None:
    with _cache(tmp_path, manifest, LocalFetcher(source), pinned=["s5.tar"]) as cache:
        assert _names(cache) == ["s5.tar"]
        with cache.lease(["s0.tar", "s1.tar"]):
            with pytest.raises(CacheFullError):
                cache.acquire(["s2.tar"])
            assert _names(cache) == ["s0.tar", "s1.tar", "s5.tar"]
        with cache.lease(["s2.tar", "s3.tar"]):
            assert _names(cache) == ["s2.tar", "s3.tar", "s5.tar"]


def test_unarchived_shards_are_never_evicted(
    tmp_path: Path, source: Path, manifest: Manifest
) -> None:
    manifest.entries["s0.tar"].locations.clear()
    with _cache(tmp_path, manifest, LocalFetcher(source), limit=SIZE) as cache:
        with cache.lease(["s0.tar"]):
            pass
        with pytest.raises(CacheFullError, match=r"s0\.tar"):
            cache.acquire(["s1.tar"])
        assert _names(cache) == ["s0.tar"]


def test_hits_do_not_fetch_again_even_after_a_restart(
    tmp_path: Path, source: Path, manifest: Manifest
) -> None:
    spy = SpyFetcher(source, tmp_path / "cache")
    for _ in range(2):
        with _cache(tmp_path, manifest, spy) as cache:
            for _ in range(2):
                with cache.lease(["s0.tar"]):
                    pass
    assert spy.fetched == ["s0.tar"]


def test_a_file_corrupted_between_runs_is_fetched_again(
    tmp_path: Path, source: Path, manifest: Manifest
) -> None:
    with _cache(tmp_path, manifest, LocalFetcher(source)) as cache, cache.lease(["s0.tar"]):
        pass
    (tmp_path / "cache" / "s0.tar").write_bytes(b"\xff" * SIZE)
    with (
        _cache(tmp_path, manifest, LocalFetcher(source)) as cache,
        cache.lease(["s0.tar"]) as paths,
    ):
        assert paths["s0.tar"].read_bytes() == b"\0" * SIZE


def test_a_bad_download_is_never_exposed(tmp_path: Path, source: Path, manifest: Manifest) -> None:
    (source / "s0.tar").write_bytes(b"\xff" * SIZE)
    with _cache(tmp_path, manifest, LocalFetcher(source)) as cache:
        with pytest.raises(FetchError, match=r"s0\.tar"):
            cache.acquire(["s0.tar"])
        assert directory_size(cache.root) == 0


def test_a_flaky_fetch_is_retried(tmp_path: Path, source: Path, manifest: Manifest) -> None:
    calls = []

    def flaky(name: str, destination: Path) -> None:
        calls.append(name)
        if len(calls) == 1:
            raise OSError("connection reset")
        LocalFetcher(source)(name, destination)

    with _cache(tmp_path, manifest, flaky) as cache, cache.lease(["s0.tar"]):
        pass
    assert len(calls) == 2


def test_prefetch_runs_in_the_background_and_is_used(
    tmp_path: Path, source: Path, manifest: Manifest
) -> None:
    started, finish = threading.Event(), threading.Event()
    fetched = []

    def slow(name: str, destination: Path) -> None:
        fetched.append(name)
        if name == "s1.tar":
            started.set()
            assert finish.wait(10)
        LocalFetcher(source)(name, destination)

    with _cache(tmp_path, manifest, slow) as cache:
        with cache.lease(["s0.tar"]):
            cache.prefetch(["s1.tar"])
            assert started.wait(10)  # we got here while the fetch is still running
            finish.set()
        with cache.lease(["s1.tar"]):
            pass
    assert fetched == ["s0.tar", "s1.tar"]


def test_prefetch_without_room_is_skipped_not_an_error(
    tmp_path: Path, source: Path, manifest: Manifest
) -> None:
    with (
        _cache(tmp_path, manifest, LocalFetcher(source), limit=SIZE) as cache,
        cache.lease(["s0.tar"]),
    ):
        cache.prefetch(["s1.tar"])
        assert _names(cache) == ["s0.tar"]


def test_a_second_process_cannot_share_the_folder(
    tmp_path: Path, source: Path, manifest: Manifest
) -> None:
    with (
        _cache(tmp_path, manifest, LocalFetcher(source)),
        pytest.raises(RuntimeError, match="in use"),
    ):
        _cache(tmp_path, manifest, LocalFetcher(source))
    _cache(tmp_path, manifest, LocalFetcher(source)).close()


def test_command_fetcher_runs_an_argument_list(tmp_path: Path, source: Path) -> None:
    copy = "import shutil, sys; shutil.copy(sys.argv[1], sys.argv[2])"
    fetch = CommandFetcher([sys.executable, "-c", copy, f"{source}/{{name}}", "{destination}"])
    fetch("s2.tar", tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == b"\x02" * SIZE
    with pytest.raises(FetchError):
        fetch("nope.tar", tmp_path / "out2")


@pytest.fixture
def http_server():
    """A small server that supports Range and can cut the first response short."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    body = bytes(range(256)) * 40

    class Handler(BaseHTTPRequestHandler):
        requests: list[tuple[str | None, str | None]] = []
        cut_first = False
        support_range = True

        def do_GET(self) -> None:  # noqa: N802
            cls = type(self)
            cls.requests.append((self.headers.get("Range"), self.headers.get("Authorization")))
            if self.path.startswith("/redirect/"):
                self.send_response(302)
                self.send_header("Location", "/files/" + self.path.split("/")[-1])
                self.end_headers()
                return
            start = 0
            if cls.support_range and self.headers.get("Range"):
                start = int(self.headers["Range"].removeprefix("bytes=").rstrip("-"))
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body) - start))
            self.end_headers()
            cut = cls.cut_first and len(cls.requests) == 1
            self.wfile.write(body[start : 5000 if cut else None])

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", Handler, body
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("support_range", [True, False])
def test_http_fetcher_recovers_from_a_cut_connection(
    tmp_path: Path, http_server, support_range: bool
) -> None:
    url, handler, body = http_server
    handler.cut_first, handler.support_range = True, support_range
    fetch = HttpFetcher(f"{url}/files")
    with pytest.raises(OSError):
        fetch("a.tar", tmp_path / "a")
    fetch("a.tar", tmp_path / "a")
    assert (tmp_path / "a").read_bytes() == body
    assert handler.requests[1][0] == "bytes=5000-"


def test_http_token_is_not_forwarded_on_redirect(tmp_path: Path, http_server, monkeypatch) -> None:
    url, handler, body = http_server
    monkeypatch.setenv("SOME_TOKEN", "secret")
    HttpFetcher(f"{url}/redirect", token_env="SOME_TOKEN")("a.tar", tmp_path / "a")
    assert (tmp_path / "a").read_bytes() == body
    assert [auth for _, auth in handler.requests] == ["Bearer secret", None]
