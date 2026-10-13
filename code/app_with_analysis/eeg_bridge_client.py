from __future__ import annotations

import argparse
import time

import socketio
from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams

from eeg_attention_features import EegFeatureExtractor
from runtime_config import (
    DEFAULT_GANGLION_MAC_ADDRESS,
    DEFAULT_GANGLION_OTHER_INFO,
    DEFAULT_GANGLION_SERIAL_PORT,
)


def build_board(serial_port: str | None, mac_address: str | None, other_info: str | None) -> BoardShim:
    params = BrainFlowInputParams()
    if serial_port:
        params.serial_port = serial_port
    if mac_address:
        params.mac_address = mac_address
    if other_info is not None:
        params.other_info = other_info
    return BoardShim(BoardIds.GANGLION_BOARD.value, params)


def main() -> int:
    parser = argparse.ArgumentParser(description="Local OpenBCI EEG bridge for the Multimodel web service.")
    parser.add_argument("--server", required=True, help="Socket.IO server URL, for example https://multimodel.example.com")
    parser.add_argument("--session-id", required=True, help="Browser session id shown by the web app/localStorage")
    parser.add_argument("--token", default="", help="Optional EEG_BRIDGE_TOKEN configured on the server")
    parser.add_argument("--serial-port", default=DEFAULT_GANGLION_SERIAL_PORT)
    parser.add_argument("--mac-address", default=DEFAULT_GANGLION_MAC_ADDRESS)
    parser.add_argument("--other-info", default=DEFAULT_GANGLION_OTHER_INFO)
    parser.add_argument("--emit-interval", type=float, default=1.0)
    args = parser.parse_args()

    sio = socketio.Client(reconnection=True)
    sio.connect(args.server, auth={"session_id": args.session_id}, transports=["websocket", "polling"])

    board = build_board(args.serial_port, args.mac_address, args.other_info)
    extractor = EegFeatureExtractor()
    board_id = BoardIds.GANGLION_BOARD.value
    eeg_channels = BoardShim.get_eeg_channels(board_id)
    sampling_rate = BoardShim.get_sampling_rate(board_id)

    try:
        board.prepare_session()
        board.start_stream()
        print(f"EEG bridge connected: server={args.server}, session={args.session_id}")
        while True:
            data = board.get_board_data()
            features = extractor.compute(data, sampling_rate, eeg_channels)
            if features:
                payload = {"features": features}
                if args.token:
                    payload["token"] = args.token
                sio.emit("eeg_feature_sample", payload)
            time.sleep(max(0.2, args.emit_interval))
    finally:
        try:
            board.stop_stream()
        except Exception:
            pass
        try:
            board.release_session()
        except Exception:
            pass
        sio.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
