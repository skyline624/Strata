import asyncio
import importlib.util
from pathlib import Path
import platform
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[2] / "deploy" / "modules"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_response_after_client_half_close(self):
        async def reply(reader, writer):
            body = await reader.read()
            writer.write(body.upper())
            await writer.drain()
            writer.close()

        relay = load("worker").relay
        async with await asyncio.start_server(reply, "127.0.0.1", 0) as upstream:
            target = upstream.sockets[0].getsockname()
            async with await asyncio.start_server(
                lambda r, w: relay(r, w, lambda: asyncio.open_connection(*target)),
                "127.0.0.1",
                0,
            ) as proxy:
                reader, writer = await asyncio.open_connection(
                    *proxy.sockets[0].getsockname()
                )
                writer.write(b"document")
                writer.write_eof()
                self.assertEqual(await asyncio.wait_for(reader.read(), 3), b"DOCUMENT")
                writer.close()
                await writer.wait_closed()


class MigrationTests(unittest.TestCase):
    def test_changed_content_and_missing_empty_directory_are_detected(self):
        inventory = load("migrate-data").inventory
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p / "index").write_bytes(b"old")
            (p / "collection").mkdir()
            initial = inventory(p)
            (p / "index").write_bytes(b"new")
            self.assertNotEqual(initial, inventory(p))
            (p / "index").write_bytes(b"old")
            (p / "collection").rmdir()
            self.assertNotEqual(initial, inventory(p))


@unittest.skipUnless(platform.system() == "Linux" and platform.machine() == "x86_64", "Linux x86-64 runtime")
class SearxngBundleTests(unittest.TestCase):
    def test_installs_from_the_checkout_without_running_docker(self):
        installer = load("install")
        with tempfile.TemporaryDirectory() as directory, patch.object(installer.subprocess, "run") as run:
            target = installer.install_image("searxng", Path(directory))
            self.assertTrue((target / "usr/local/searxng/searx/engines/ahmia.py").is_file())
            self.assertTrue((target / "usr/local/searxng/.venv/bin/granian").is_file())
            self.assertEqual(target, installer.install_image("searxng", Path(directory)))
            run.assert_not_called()

    def test_corrupt_archive_does_not_install_a_runtime(self):
        installer = load("install")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "broken.tar.xz"
            archive.write_bytes(b"corrupt archive")
            with patch.object(installer, "SEARX_BUNDLE", archive):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    installer.install_image("searxng", root)
            self.assertFalse((root / "images").exists())
