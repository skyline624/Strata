"""Extract text from HTML already fetched by the brain. The process has no Internet route."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from lxml import html


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/health":
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        if self.path != "/extract":
            self.send_error(404)
            return
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 1024 * 1024:
                self.send_error(413)
                return
            source = self.rfile.read(size).decode("utf-8")
            result = LXMLWebScrapingStrategy().scrap(
                "https://example.invalid/", source, excluded_tags=["script", "style", "nav", "header", "footer", "aside", "form"]
            )
            document = html.fromstring(result.cleaned_html or "<div></div>")
            text = " ".join(" ".join(document.itertext()).split())
        except (ValueError, TypeError, KeyError):
            self.send_error(400)
            return
        payload = json.dumps({"text": text[:60000]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    HTTPServer(("0.0.0.0", 11235), Handler).serve_forever()
