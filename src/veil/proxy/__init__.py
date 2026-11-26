"""OpenAI-compatible redacting proxy. Install with: pip install "veil[proxy]"."""

from veil.proxy.app import create_app
from veil.proxy.settings import Settings

__all__ = ["Settings", "create_app", "main"]


def main() -> None:
    """Entry point for the `veil-proxy` command."""
    import argparse
    import logging

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the veil redacting proxy.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run(create_app(), host=args.host, port=args.port)
