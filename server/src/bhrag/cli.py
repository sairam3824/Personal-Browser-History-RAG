from __future__ import annotations

import json

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from bhrag.models import QueryRequest
from bhrag.service import BrowserHistoryRAGService

app = typer.Typer(help="Personal Browser History RAG CLI")
console = Console()


def _service() -> BrowserHistoryRAGService:
    return BrowserHistoryRAGService()


def _resolve_passphrase(passphrase: str | None) -> str:
    if passphrase:
        return passphrase
    return typer.prompt("Passphrase", hide_input=True)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    uvicorn.run("bhrag.app:app", host=host, port=port, reload=False)


@app.command()
def setup(passphrase: str | None = typer.Option(default=None, help="Initial SQLCipher passphrase")) -> None:
    resolved = _resolve_passphrase(passphrase)
    status = _service().setup(resolved)
    console.print(f"Configured: {status.configured}")
    console.print(f"Data directory: {status.data_root}")


@app.command()
def query(
    question: str,
    passphrase: str | None = typer.Option(default=None, help="SQLCipher passphrase"),
    engine: str = typer.Option(default="local", help="Answering engine: local or anthropic"),
    anthropic_api_key: str | None = typer.Option(default=None, help="Anthropic API key for opt-in cloud answering"),
) -> None:
    resolved = _resolve_passphrase(passphrase)
    response = _service().query(
        QueryRequest(question=question, engine=engine, anthropic_api_key=anthropic_api_key),
        passphrase=resolved,
    )
    console.print(response.answer)
    table = Table(title="Citations")
    table.add_column("Title")
    table.add_column("URL")
    for citation in response.citations:
        table.add_row(citation.title, citation.url)
    console.print(table)


@app.command()
def timeline(
    passphrase: str | None = typer.Option(default=None, help="SQLCipher passphrase"),
    weeks: int = typer.Option(default=12, min=1, max=52),
    anthropic_api_key: str | None = typer.Option(default=None, help="Optional Anthropic API key for topic labels"),
) -> None:
    resolved = _resolve_passphrase(passphrase)
    response = _service().timeline(passphrase=resolved, weeks=weeks, anthropic_api_key=anthropic_api_key)
    console.print_json(json.dumps(response.model_dump()))


@app.command()
def stats(passphrase: str | None = typer.Option(default=None, help="SQLCipher passphrase")) -> None:
    resolved = _resolve_passphrase(passphrase)
    response = _service().stats_response(passphrase=resolved)
    console.print_json(json.dumps(response.model_dump()))
