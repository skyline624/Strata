"""Loopback transport for the module's private engine. Closing stdin releases its systemd lease."""
import asyncio
import contextlib
import os
import sys
from worker import relay


async def run(engine, port):
    directory = "/run/studio-modules/" + engine
    reader, control = await asyncio.open_unix_connection(directory + "/control.sock")
    try:
        if await asyncio.wait_for(reader.readline(), 130) != b"ready\n":
            raise ConnectionError(engine + " failed to start")
        async with await asyncio.start_server(
            lambda r, w: relay(r, w, lambda: asyncio.open_unix_connection(directory + "/io/api.sock")), "127.0.0.1", port
        ):
            await reader.read(1)
    finally:
        control.close()
        await control.wait_closed()


async def main():
    engine, port = sys.argv[1], int(sys.argv[2])
    stdin = asyncio.StreamReader()
    await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(stdin), sys.stdin.buffer)
    stopped = asyncio.create_task(stdin.read())
    if engine == "playwright":
        path = "/run/studio-egress/proxy.sock"
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
        proxy_port = int(sys.argv[3])
        reverse = await asyncio.start_unix_server(lambda r, w: relay(r, w, lambda: asyncio.open_connection("127.0.0.1", proxy_port)), path)
        os.chmod(path, 0o660)
    try:
        task = asyncio.create_task(run(engine, port))
        await asyncio.wait((stopped, task), return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            await task
        else:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    finally:
        if engine == "playwright":
            reverse.close()
            with contextlib.suppress(FileNotFoundError):
                os.unlink(path)


if __name__ == "__main__":
    asyncio.run(main())
