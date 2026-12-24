"""Command line: train, serve, produce, worker."""

from __future__ import annotations

import argparse
import logging

from telecomguard import __version__
from telecomguard.config import Settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="telecomguard", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="simulate data, train and evaluate every model")
    train.add_argument("--events", type=int, default=100_000)
    train.add_argument("--transactions", type=int, default=50_000)
    train.add_argument("--epochs", type=int, default=30, help="autoencoder epochs")
    train.add_argument("--graph-epochs", type=int, default=150)

    serve = commands.add_parser("serve", help="start the API and the dashboard")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    produce = commands.add_parser("produce", help="replay call records into Kafka")
    produce.add_argument("--limit", type=int, default=10_000)
    produce.add_argument("--rate", type=float, default=0, help="events per second, 0 = no limit")

    worker = commands.add_parser("worker", help="score Kafka events and publish alerts")
    worker.add_argument("--idle-timeout", type=float, help="stop after this many idle seconds")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point of the ``telecomguard`` command."""
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings()

    if args.command == "train":
        from telecomguard.train import run

        metrics = run(settings, args.events, args.transactions, args.epochs, args.graph_epochs)
        for stream in ("calls", "transactions"):
            scores = metrics[stream]["ranking"]["classifier"]
            print(f"{stream:<13} {scores}")
        print(f"{'accounts':<13} {metrics['accounts']['graphsage']}")
    elif args.command == "serve":
        import uvicorn

        # One process only: the 24-hour history lives in memory.
        uvicorn.run("telecomguard.api:app", host=args.host, port=args.port, workers=1)
    elif args.command == "produce":
        import pandas as pd

        from telecomguard.stream import create_topics, produce

        create_topics(settings)
        events = pd.read_parquet(settings.data_dir / "calls.parquet").tail(args.limit)
        print(f"{produce(settings, events, args.rate)} events published")
    elif args.command == "worker":
        from telecomguard.scoring import FraudScorer
        from telecomguard.stream import create_topics, run_worker

        create_topics(settings)
        totals = run_worker(settings, FraudScorer.load(settings.model_path), args.idle_timeout)
        print(dict(totals))


if __name__ == "__main__":
    main()
