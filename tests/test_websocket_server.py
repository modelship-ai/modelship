"""What /v1/realtime needs of uvicorn, which Ray Serve runs with its default WebSocket implementation."""

import asyncio
import socket

import pytest
import uvicorn
import websockets

MESSAGES = 500
MESSAGE = "x" * 32_000  # 16 MB in all: more than the socket buffers between a server and its client hold


@pytest.mark.asyncio
async def test_a_slow_client_that_pings_gets_everything_and_the_server_waits_for_it():
    sent = 0

    async def app(scope, receive, send):
        nonlocal sent
        await receive()  # websocket.connect
        await send({"type": "websocket.accept"})
        for _ in range(MESSAGES):
            await send({"type": "websocket.send", "text": MESSAGE})
            sent += 1
        while (await receive())["type"] != "websocket.disconnect":
            pass

    server = uvicorn.Server(uvicorn.Config(app, port=0, lifespan="off", log_level="warning"))
    serving = asyncio.create_task(server.serve())
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]

        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192)
        sock.connect(("127.0.0.1", port))
        sock.setblocking(False)
        # max_queue=1 stops the client reading its socket until recv() is called.
        async with websockets.connect(
            f"ws://127.0.0.1:{port}/", sock=sock, max_size=None, max_queue=1, compression=None, ping_interval=None
        ) as client:
            await asyncio.sleep(1)
            assert sent < MESSAGES, "the server queued every message for a client that reads nothing"

            pong = await client.ping()
            await asyncio.sleep(0.5)  # the server answers while its send is still waiting
            for _ in range(MESSAGES):
                assert await asyncio.wait_for(client.recv(), 5) == MESSAGE
            await asyncio.wait_for(pong, 5)
    finally:
        server.should_exit = True
        await serving
