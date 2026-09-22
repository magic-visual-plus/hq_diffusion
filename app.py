"""Run the local Defect Studio UI: python app.py."""

import argparse
import sys
import threading
import webbrowser
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="SD3 缺陷生成工作台")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "src"))
    try:
        from hq_diffusion.studio.server import create_app
    except ImportError as error:
        print(f'缺少应用依赖：{error}\n请在当前环境运行：python -m pip install -e ".[ui]"')
        return 1
    from werkzeug.serving import make_server

    application = create_app(root)
    try:
        server = make_server("127.0.0.1", args.port, application, threaded=True)
    except (OSError, SystemExit):
        print(f"端口 {args.port} 无法使用。请关闭旧窗口，或运行 python app.py --port 7861")
        return 1
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"\nSD3 缺陷生成工作台已启动：{url}\n请保持此窗口开启。关闭程序请按 Ctrl+C。\n")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
