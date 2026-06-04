"""Receive mouth expression features from Vision Pro and print new samples."""

import argparse
import time

from avp_stream import VisionProStreamer
from avp_stream.mouth_expression import MouthExpressionReceiver, format_mouth_expression_status


def main():
    parser = argparse.ArgumentParser(description="Receive AVP mouth expression features")
    parser.add_argument("--ip", type=str, required=True, help="Vision Pro IP address or room code")
    parser.add_argument(
        "--ht-backend",
        choices=("grpc", "webrtc"),
        default="grpc",
        help="Hand tracking transport. Room codes automatically use WebRTC.",
    )
    parser.add_argument("--interval", type=float, default=1.0 / 60.0, help="Polling interval in seconds")
    parser.add_argument("--print-waiting", action="store_true", help="Print waiting status before first sample")
    args = parser.parse_args()

    streamer = VisionProStreamer(ip=args.ip, ht_backend=args.ht_backend)
    receiver = MouthExpressionReceiver()
    last_waiting_print = 0.0

    try:
        while True:
            latest = streamer.get_latest(use_cache=True, cache_ms=5)
            expression = receiver.update(latest)
            if expression is not None:
                print(format_mouth_expression_status(expression), flush=True)
            elif args.print_waiting and not receiver.has_received:
                now = time.monotonic()
                if now - last_waiting_print >= 1.0:
                    print("mouth waiting", flush=True)
                    last_waiting_print = now

            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopping...")


if __name__ == "__main__":
    main()
