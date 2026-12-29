"""Tests for SonosWebsocket."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from sonos_websocket import SonosWebsocket
from sonos_websocket.exception import SonosWebsocketError

PLAYER_ID = "RINCON_1234567890"
HOUSEHOLD_ID = "Sonos_test"
CLIP_ID_VALUE = "clip-abc-123"
TEST_URI = "http://example.com/clip.mp3"
MISSING_ID = [
    {"success": False, "type": "globalError"},
    {"errorCode": "ERROR_MISSING_PARAMETERS"},
]


@pytest.fixture
def ws() -> SonosWebsocket:
    """Return a SonosWebsocket instance with both IDs supplied."""
    mock_session = MagicMock()
    mock_session.closed = False
    instance = SonosWebsocket(
        "192.168.1.100",
        player_id=PLAYER_ID,
        household_id=HOUSEHOLD_ID,
        session=mock_session,
    )
    return instance


async def test_play_clip(ws: SonosWebsocket) -> None:
    """play_clip sends loadAudioClip with the expected namespace and streamUrl."""
    expected_response = [{"success": True}, {"id": CLIP_ID_VALUE, "status": "ACTIVE"}]

    with patch.object(
        ws, "send_command", new=AsyncMock(return_value=expected_response)
    ) as mock_send:
        result = await ws.play_clip(TEST_URI)

    command, options = mock_send.call_args.args
    assert command["namespace"] == "audioClip:1"
    assert command["command"] == "loadAudioClip"
    assert command["playerId"] == PLAYER_ID
    assert command["householdId"] == HOUSEHOLD_ID
    assert options["streamUrl"] == TEST_URI
    assert "volume" not in options
    assert result == expected_response


async def test_play_clip_with_volume(ws: SonosWebsocket) -> None:
    """play_clip includes volume in options when provided."""
    with patch.object(
        ws, "send_command", new=AsyncMock(return_value=[{}, {}])
    ) as mock_send:
        await ws.play_clip(TEST_URI, volume=50)

    _, options = mock_send.call_args.args
    assert options["volume"] == 50


async def test_cancel_clip(ws: SonosWebsocket) -> None:
    """cancel_clip sends cancelAudioClip with the clip ID in options."""
    expected_response = [{"success": True}, {}]

    with patch.object(
        ws, "send_command", new=AsyncMock(return_value=expected_response)
    ) as mock_send:
        result = await ws.cancel_clip(CLIP_ID_VALUE)

    command, options = mock_send.call_args.args
    assert command["namespace"] == "audioClip:1"
    assert command["command"] == "cancelAudioClip"
    assert command["playerId"] == PLAYER_ID
    assert command["householdId"] == HOUSEHOLD_ID
    assert options["id"] == CLIP_ID_VALUE
    assert result == expected_response


async def test_clip_with_player_id_only() -> None:
    """Discover the household once for playback and cancellation."""
    session = MagicMock()
    ws = SonosWebsocket("192.168.1.100", player_id=PLAYER_ID, session=session)
    discovery = [{"success": False, "householdId": HOUSEHOLD_ID}, {}]
    scheduled = [{"success": True}, {"id": CLIP_ID_VALUE}]
    with patch.object(
        ws, "send_command", side_effect=[discovery, scheduled, [{"success": True}, {}]]
    ) as send:
        _, clip = await ws.play_clip(TEST_URI)
        await ws.cancel_clip(clip["id"])

    probe, load, cancel = send.await_args_list
    assert probe.args == ({},)
    assert load.args[0]["householdId"] == HOUSEHOLD_ID
    assert cancel.args[0]["householdId"] == HOUSEHOLD_ID
    session.get.assert_not_called()


def _mock_status(session: MagicMock, body: bytes) -> None:
    """Return the given status XML from a mocked HTTP request."""
    response = MagicMock(status=200)
    response.content.iter_chunked.return_value.__aiter__.return_value = [body]
    session.get.return_value.__aenter__.return_value = response


async def test_household_id_from_status() -> None:
    """Use the full control ID for both commands when the probe omits it."""
    session = MagicMock()
    ws = SonosWebsocket("192.168.1.100", player_id=PLAYER_ID, session=session)
    _mock_status(
        session,
        b"<ZPSupportInfo><ZPInfo><CurrentHouseholdID>Sonos</CurrentHouseholdID>"
        b"<HouseholdControlID>Sonos_test</HouseholdControlID></ZPInfo></ZPSupportInfo>",
    )
    scheduled = [{"success": True}, {"id": CLIP_ID_VALUE}]
    with patch.object(
        ws, "send_command", side_effect=[MISSING_ID, scheduled, [{"success": True}, {}]]
    ) as send:
        _, clip = await ws.play_clip(TEST_URI)
        await ws.cancel_clip(clip["id"])

    session.get.assert_called_once_with(
        "http://192.168.1.100:1400/status/zp", allow_redirects=False
    )
    probe, load, cancel = send.await_args_list
    assert probe.args == ({},)
    for command in (load, cancel):
        assert command.args[0]["playerId"] == PLAYER_ID
        assert command.args[0]["householdId"] == HOUSEHOLD_ID


async def test_concurrent_household_discovery() -> None:
    """Share a slow status lookup without reversing playback order."""
    ws = SonosWebsocket("192.168.1.100", player_id=PLAYER_ID, session=MagicMock())

    async def lookup() -> str:
        await asyncio.sleep(0)
        return HOUSEHOLD_ID

    with (
        patch.object(ws, "_get_household_id_from_status", side_effect=lookup) as status,
        patch.object(ws, "send_command", return_value=MISSING_ID) as send,
    ):
        await asyncio.gather(ws.play_clip("first"), ws.play_clip("second"))

    status.assert_awaited_once()
    probe, first, second = send.await_args_list
    assert probe.args == ({},)
    assert first.args[1]["streamUrl"] == "first"
    assert second.args[1]["streamUrl"] == "second"


@pytest.mark.parametrize(
    "result",
    [
        b"<invalid",
        b"<ZPInfo><CurrentHouseholdID>Sonos</CurrentHouseholdID></ZPInfo>",
        b"<ZPInfo><HouseholdControlID> </HouseholdControlID></ZPInfo>",
        b"<ZPInfo><HouseholdControlID>two values</HouseholdControlID></ZPInfo>",
        TimeoutError,
        aiohttp.ClientConnectionError,
    ],
)
async def test_invalid_player_status(result: bytes | type[Exception]) -> None:
    """Stop before sending a clip if the control ID cannot be retrieved."""
    session = MagicMock()
    ws = SonosWebsocket("192.168.1.100", player_id=PLAYER_ID, session=session)
    if isinstance(result, bytes):
        _mock_status(session, result)
    else:
        session.get.return_value.__aenter__.side_effect = result
    with patch.object(ws, "send_command", return_value=MISSING_ID) as send:
        with pytest.raises(SonosWebsocketError, match="household ID"):
            await ws.play_clip(TEST_URI)
    send.assert_awaited_once_with({})
    session.get.assert_called_once()


async def test_close_during_discovery() -> None:
    """Closing a client with a shared session stops pending playback."""
    session = MagicMock()
    client = SonosWebsocket("192.168.1.100", player_id=PLAYER_ID, session=session)

    async def lookup() -> str:
        await client.close()
        return HOUSEHOLD_ID

    with (
        patch.object(client, "send_command", return_value=MISSING_ID) as send,
        patch.object(client, "_get_household_id_from_status", side_effect=lookup),
        pytest.raises(SonosWebsocketError, match="closed"),
    ):
        await client.play_clip(TEST_URI)
    send.assert_awaited_once_with({})
    session.close.assert_not_called()


def _socket(*frames: object) -> MagicMock:
    """Return a WebSocket with scripted incoming frames."""
    messages = [
        MagicMock(type=aiohttp.WSMsgType.TEXT, json=MagicMock(return_value=frame))
        if isinstance(frame, list)
        else frame
        for frame in frames
    ]
    return MagicMock(
        closed=False,
        send_json=AsyncMock(),
        receive=AsyncMock(side_effect=messages),
        close=AsyncMock(),
    )


@pytest.mark.parametrize(
    "failure",
    [TimeoutError(), ConnectionResetError(), MagicMock(type=aiohttp.WSMsgType.CLOSED)],
)
async def test_uncertain_load_is_not_replayed(failure: object) -> None:
    """Do not replay a load or reuse its connection after losing the reply."""
    late = [{"success": True}, {"id": CLIP_ID_VALUE}]
    first = _socket(failure, late)
    rejected = [{"success": False}, {"errorCode": "ERROR_MISSING_PARAMETERS"}]
    second = _socket(rejected)
    session = MagicMock(ws_connect=AsyncMock(side_effect=[first, second]))
    client = SonosWebsocket("192.168.1.100", PLAYER_ID, "Sonos_test", session)
    with pytest.raises(SonosWebsocketError, match="outcome unknown"):
        await client.play_clip(TEST_URI)
    first.send_json.assert_awaited_once()
    first.close.assert_awaited_once()
    assert await client.cancel_clip("previous") == rejected
    second.send_json.assert_awaited_once()


async def test_clip_events_do_not_displace_replies(ws: SonosWebsocket) -> None:
    """Wait for the command reply even when a status event arrives first."""
    event = [
        {"namespace": "audioClip:1", "type": "audioClipStatus"},
        {"audioClips": []},
    ]
    load = [{"success": True}, {"id": CLIP_ID_VALUE}]
    cancel = [{"success": True}, {}]
    ws.ws = _socket(event, load, event, cancel)
    assert await ws.play_clip(TEST_URI) == load
    assert await ws.cancel_clip(CLIP_ID_VALUE) == cancel


@pytest.mark.parametrize("data", [{}, {"id": ""}, {"id": "  "}, {"id": 7}])
async def test_load_requires_clip_id(ws: SonosWebsocket, data: dict) -> None:
    """A successful load without a usable ID cannot confirm the new clip."""
    ws.ws = _socket([{"success": True}, data])
    with pytest.raises(SonosWebsocketError, match="outcome unknown"):
        await ws.play_clip(TEST_URI)


@pytest.mark.parametrize(
    "frame",
    [
        [{"success": True}, {"id": "other"}],
        [{"success": True}, {"id": CLIP_ID_VALUE}],
        [{"success": True, "command": "loadAudioClip"}, {}],
        [{"success": True, "playerId": "other"}, {}],
        TimeoutError(),
    ],
)
async def test_uncertain_cancel(ws: SonosWebsocket, frame: object) -> None:
    """An unrelated success or lost acknowledgement cannot confirm cancellation."""
    socket = _socket(frame)
    ws.ws = socket
    with pytest.raises(SonosWebsocketError, match="outcome unknown"):
        await ws.cancel_clip(CLIP_ID_VALUE)
    socket.send_json.assert_awaited_once()


async def test_malformed_reply_does_not_repeat_command() -> None:
    """An invalid response cannot prove that a skip failed."""
    first = _socket(aiohttp.WSMessage(aiohttp.WSMsgType.TEXT, "{", None))
    second = _socket([{"success": True}, {}])
    session = MagicMock(ws_connect=AsyncMock(side_effect=[first, second]))
    client = SonosWebsocket("192.168.1.100", session=session)
    with pytest.raises(SonosWebsocketError, match="outcome unknown"):
        await client.send_command(
            {"namespace": "playback:1", "command": "skipToNextTrack"}
        )
    first.send_json.assert_awaited_once()
    second.send_json.assert_not_awaited()


async def test_command_inputs_are_copied() -> None:
    """Keep the original command and target while waiting for a connection."""
    command = {"namespace": "audioClip:1", "command": "cancelAudioClip"}
    options = {"id": CLIP_ID_VALUE}
    socket = _socket([{"success": True, "command": "cancelAudioClip"}, options.copy()])

    async def connect(*_args: object, **_kwargs: object) -> MagicMock:
        command["command"] = "loadAudioClip"
        options["id"] = "other"
        return socket

    session = MagicMock(ws_connect=AsyncMock(side_effect=connect))
    client = SonosWebsocket("192.168.1.100", session=session)
    await client.send_command(command, options)
    header, data = socket.send_json.await_args.args[0]
    assert header["command"] == "cancelAudioClip"
    assert data["id"] == CLIP_ID_VALUE
