"""Local read-only ALOHA dashboard for Direct and Agentic traces."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from ..agentic.ui import EpisodeStore, preview_episode
from ..direct.ui import TraceStore
from .configuration import default_trace_dir

ROOT = Path(__file__).resolve().parents[1]


def make_handler(directory=None, *, preview=False):
    if preview:
        from ..direct.ui import summarize_event
        from ..direct.ui_preview import preview_events
        events = preview_events(summarize_event)
        demo = preview_episode(events)
    else:
        store = TraceStore(directory)
        episodes = EpisodeStore(store.directory)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                self.route(self.path.split("?", 1)[0])
            except (BrokenPipeError, ConnectionResetError):
                pass
            except FileNotFoundError:
                self.send_error(404)

        def route(self, path):
            if path == "/":
                latest = "direct"
                if not preview:
                    runs = episodes.runs()
                    direct = max((p.stat().st_mtime_ns for p in store.directory.glob("*.json")
                                  if p.is_file()), default=0)
                    if runs and int(runs[0]["revision"]) > direct:
                        latest = "agentic"
                path = "/" + latest
            if path in ("/direct", "/agentic"):
                page = (ROOT / "tools/ui_page.html").read_text(encoding="utf-8")
                if preview:
                    page = page.replace('<div id="preview-banner" hidden>', '<div id="preview-banner">')
                return self.send_bytes(page.replace("__POLICY__", path[1:]).encode(), "text/html; charset=utf-8")
            if path in ("/direct.js", "/agentic.js"):
                return self.send_bytes((ROOT / path[1:-3] / "ui.js").read_bytes(), "text/javascript; charset=utf-8")
            if path == "/api/events":
                return self.send_json(events if preview else store.list_events())
            if path == "/api/agentic":
                return self.send_json([dict(id="demo", revision="1")] if preview else episodes.runs())
            if path.startswith("/api/agentic/"):
                name, slash, relative = path[len("/api/agentic/"):].partition("/")
                if not slash:
                    data = (demo if name == "demo" else None) if preview else episodes.episode(name)
                    if data is not None:
                        return self.send_json(data)
                elif not preview:
                    image = episodes.image(name, relative)
                    if image:
                        return self.send_bytes(image.read_bytes(), "image/jpeg")
            self.send_error(404)

        def send_json(self, data):
            self.send_bytes(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def send_bytes(self, content, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *_):
            pass

    return Handler


def serve(directory=None, port=7690, *, preview=False):
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(directory, preview=preview))
    print(f"ALOHA GPT UI: http://127.0.0.1:{server.server_port}/")
    if preview:
        print("Previewing built-in example data. Press Ctrl+C to stop.")
    else:
        print(f"Reading traces from {directory or default_trace_dir()}. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", type=Path, default=default_trace_dir())
    parser.add_argument("--preview", action="store_true",
                        help="Show synthetic example calls without reading traces or connecting devices")
    parser.add_argument("--port", type=int,
                        help="Local port (8765 for traces, 8766 for preview)")
    args = parser.parse_args(argv)
    serve(args.trace_dir, args.port if args.port is not None else (8766 if args.preview else 8765),
          preview=args.preview)


if __name__ == "__main__":
    main()
