from __future__ import annotations

import argparse

from .app import create_app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="启动描述增强图像识别 Web 系统。")
    parser.add_argument("--host", default="127.0.0.1", help="服务监听地址，默认 127.0.0.1。")
    parser.add_argument("--port", type=int, default=5000, help="服务端口，默认 5000。")
    parser.add_argument("--debug", action="store_true", help="是否开启 Flask 调试模式。")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = create_app()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
