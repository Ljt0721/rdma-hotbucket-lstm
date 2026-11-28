"""Archive public primary sources for the November forecasting screen."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    ("Toto_2_2026.pdf", "https://arxiv.org/pdf/2605.20119v2", "Toto 2.0: Time Series Forecasting Enters the Scaling Era", "arXiv report", "https://github.com/DataDog/toto"),
    ("TiRex_2_2026.pdf", "https://arxiv.org/pdf/2607.01204v1", "TiRex-2: Generalizing TiRex to Multivariate Data and Streaming", "arXiv paper; venue claim not independently checked", "https://github.com/NX-AI/tirex-2"),
    ("Chronos_2_2025.pdf", "https://arxiv.org/pdf/2510.15821v1", "Chronos-2: From Univariate to Universal Forecasting", "arXiv report", "https://github.com/amazon-science/chronos-forecasting"),
    ("TimesFM_3_official_blog.html", "https://research.google/blog/timesfm-3-a-zero-shot-foundation-model-for-multivariate-forecasting/", "TimesFM-3: A zero-shot foundation model for multivariate forecasting", "Google Research technical announcement; not a peer-reviewed paper", "https://github.com/google-research/timesfm"),
]


def main():
    root = ROOT / "references/foundation-models-2026-11-12"
    root.mkdir(parents=True, exist_ok=True)
    index = []
    for filename, url, title, kind, code in SOURCES:
        record = {"title": title, "url": url, "publication_status": kind, "code_url": code,
                  "as_of_date": "2026-11-12", "local_file": filename}
        try:
            path = root / filename
            if not path.exists():
                request = urllib.request.Request(url, headers={"User-Agent": "FYP-literature-research/1.0"})
                with urllib.request.urlopen(request, timeout=90) as stream:
                    content = stream.read()
                if filename.endswith(".pdf") and not content.startswith(b"%PDF"):
                    raise ValueError("download is not a PDF")
                path.write_bytes(content)
            record.update(status="downloaded", sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            print(f"Downloaded {filename}", flush=True)
        except Exception as exc:
            record.update(status="failed", error=str(exc))
            print(f"Failed {filename}: {exc}", flush=True)
        index.append(record)
    (root / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
