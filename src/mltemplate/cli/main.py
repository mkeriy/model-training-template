from __future__ import annotations

from pathlib import Path

import mlflow
import typer
from rich.console import Console
from rich.table import Table

import mltemplate.metrics  # noqa: F401 — triggers auto-discovery
import mltemplate.models  # noqa: F401 — triggers auto-discovery
import mltemplate.scalers  # noqa: F401 — triggers auto-discovery
import mltemplate.trainers  # noqa: F401 — triggers auto-discovery
import mltemplate.validators  # noqa: F401 — triggers auto-discovery
from mltemplate.config.schemas import ExperimentConfig
from mltemplate.config.settings import Settings
from mltemplate.core.artifacts import save_artifacts
from mltemplate.core.registry import (
    metric_registry,
    model_registry,
    scaler_registry,
    trainer_registry,
    validator_registry,
)
from mltemplate.data.csv_dataset import CsvDataset

app = typer.Typer(name="mltemplate", add_completion=False, pretty_exceptions_show_locals=False)
console = Console()


@app.command()
def train(
    config: Path = typer.Option(..., "--config", "-c", help="Path to experiment YAML"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate config only, skip training"),
) -> None:
    """Run a training experiment from a YAML config file."""
    exp = ExperimentConfig.from_yaml(config)
    console.print(f"[bold]Experiment:[/] {exp.name}")
    if exp.description:
        console.print(f"[dim]{exp.description}[/]")

    if dry_run:
        console.print("[yellow]Dry run — config valid, no training performed.[/]")
        return

    settings = Settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    model = model_registry.build(exp.training.model_key, **exp.training.model_params)
    trainer = trainer_registry.build(exp.training.trainer_key)
    validator = validator_registry.build(exp.validation.validator_key)
    scaler = scaler_registry.build(exp.data.scaler_key)
    dataset = CsvDataset(exp.data).load()

    output_dir = exp.output_dir / exp.name

    with mlflow.start_run(run_name=exp.name):
        mlflow.log_params({
            **exp.training.model_params,
            "model": exp.training.model_key,
            "trainer": exp.training.trainer_key,
            "scaler": exp.data.scaler_key,
            "validator": exp.validation.validator_key,
        })

        train_result = trainer.train(model, scaler, dataset, exp.training)
        console.print(f"Training loss: [cyan]{train_result.loss:.4f}[/]")
        mlflow.log_metric("train_loss", train_result.loss)

        val_result = validator.validate(model, scaler, dataset, exp.validation)
        mlflow.log_metrics(val_result.metrics)

        save_artifacts(model, scaler, val_result, config, output_dir)
        mlflow.log_artifacts(str(output_dir))

    console.print(val_result.summary())
    console.print(f"\n[green]Artifacts saved to:[/] {output_dir}")
    console.print(f"[green]MLflow run logged to:[/] {settings.mlflow_tracking_uri}")


@app.command(name="validate-config")
def validate_config(
    config: Path = typer.Option(..., "--config", "-c", help="Path to experiment YAML"),
) -> None:
    """Validate a YAML experiment config without running anything."""
    try:
        exp = ExperimentConfig.from_yaml(config)
        console.print(f"[green]Valid:[/] {exp.name}")
    except Exception as e:
        console.print(f"[red]Invalid:[/] {e}")
        raise typer.Exit(1)


@app.command(name="list-components")
def list_components() -> None:
    """List all registered models, trainers, validators, scalers, and metrics."""
    for registry, label in [
        (model_registry, "Models"),
        (trainer_registry, "Trainers"),
        (validator_registry, "Validators"),
        (scaler_registry, "Scalers"),
        (metric_registry, "Metrics"),
    ]:
        table = Table(title=label, show_header=False, box=None, padding=(0, 2))
        table.add_column("Key", style="cyan")
        for key in registry.available():
            table.add_row(key)
        console.print(table)
        console.print()


if __name__ == "__main__":
    app()
