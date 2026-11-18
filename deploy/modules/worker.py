"""Socket-activated module process. Runs inside the engine's filesystem and systemd sandbox."""
import asyncio
import contextlib
import os
import signal
import socket
import sys


async def relay(reader, writer, connect):
    peer = None
    try:
        other, peer = await connect()
        async def copy(source, target):
            while chunk := await source.read(65536):
                target.write(chunk)
                await target.drain()
            if target.can_write_eof():
                target.write_eof()
        async with asyncio.TaskGroup() as group:
            group.create_task(copy(reader, peer))
            group.create_task(copy(other, writer))
    except (OSError, ExceptionGroup):
        pass
    finally:
        for stream in (writer, peer):
            if stream:
                stream.close()


async def main():
    endpoint = sys.argv[1]
    def connect():
        return asyncio.open_unix_connection(endpoint) if endpoint.startswith("/") else asyncio.open_connection("127.0.0.1", int(endpoint))
    # StandardInput=socket passes one connected Unix socket. Its lifetime belongs to the Studio module.
    control = socket.socket(fileno=os.dup(0))
    reader, writer = await asyncio.open_unix_connection(sock=control)
    directory = "/run/studio-engine"
    sock = directory + "/api.sock"
    with contextlib.suppress(FileNotFoundError):
        os.unlink(sock)
    if os.getenv("STUDIO_PROXY"):
        await asyncio.start_server(lambda r, w: relay(r, w, lambda: asyncio.open_unix_connection("/run/studio-egress/proxy.sock")), "127.0.0.1", 3128)
    process = await asyncio.create_subprocess_exec(*sys.argv[2:], stdin=asyncio.subprocess.DEVNULL)
    exited = asyncio.create_task(process.wait())
    disconnected = asyncio.create_task(reader.read(1))
    try:
        # A freshly started engine must accept connections before the module opens its listener.
        async with asyncio.timeout(120):
            while not exited.done() and not disconnected.done():
                try:
                    _, probe = await connect()
                except OSError:
                    await asyncio.sleep(.25)
                    continue
                probe.close()
                await probe.wait_closed()
                break
        if exited.done() or disconnected.done():
            return
        server = await asyncio.start_unix_server(lambda r, w: relay(r, w, connect), sock)
        os.chmod(sock, 0o660)
        async with server:
            writer.write(b"ready\n")
            await writer.drain()
            await asyncio.wait((exited, disconnected), return_when=asyncio.FIRST_COMPLETED)
    finally:
        if process.returncode is None:
            process.send_signal(signal.SIGTERM)
            try:
                await asyncio.wait_for(asyncio.shield(exited), 20)
            except TimeoutError:
                process.kill()
                await exited
        writer.close()
        with contextlib.suppress(FileNotFoundError):
            os.unlink(sock)


if __name__ == "__main__":
    asyncio.run(main())
