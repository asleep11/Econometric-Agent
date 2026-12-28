"""Short-lived text extraction worker. Input and output are pipes, not user paths."""

import io
import json
import sys


def main():
    if sys.platform.startswith("linux"):
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (768 * 1024**2, 768 * 1024**2))
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(sys.stdin.buffer.read()))
    if reader.is_encrypted or len(reader.pages) > 150:
        raise ValueError()
    pages = []
    for i, page in enumerate(reader.pages, 1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append([i, text[:12000]])
    sys.stdout.buffer.write(json.dumps(pages, ensure_ascii=False).encode())


if __name__ == "__main__":
    main()
