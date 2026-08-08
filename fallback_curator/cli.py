"""Typer CLI. Every stage runs in-process (no subprocess dispatch) --
the only externally-called thing is your OpenAI-compatible endpoint for
verification, which is a plain HTTP call, not a locally-resident model.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Mine historical fallback utterances into a curated dataset.")


@app.command()
def doctor(config: str = typer.Option("balanced", help="Preset name or path to a config YAML")):
    """Preflight: config loads, data source is reachable, key deps for
    your configured backends are importable."""
    from fallback_curator.config import load_pipeline_config

    problems: list[str] = []
    try:
        cfg = load_pipeline_config(config)
        typer.echo(f"Config OK (profile={cfg.profile}, hash={cfg.hash()})")
    except Exception as e:  # noqa: BLE001
        typer.echo(f"FAILED to load config: {e}")
        raise typer.Exit(1)

    try:
        from fallback_curator.data import get_data_source

        source = get_data_source(cfg.data_source)
        df = source.load_utterances()
        typer.echo(f"Data source OK: {len(df)} utterances from backend={cfg.data_source.backend}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"data source: {e}")

    if cfg.semantic.enabled:
        try:
            import importlib

            mod = "sentence_transformers" if cfg.models.embedding.backend == "sentence_transformers" else "transformers"
            importlib.import_module(mod)
            typer.echo(f"Embedding backend OK: {mod} importable")
        except ImportError:
            problems.append(
                f"semantic.enabled=true but {cfg.models.embedding.backend} isn't installed. "
                "pip install fallback-curator[embeddings]"
            )

    if cfg.verification.enabled:
        try:
            import openai  # noqa: F401

            typer.echo("LLM backend OK: openai package importable")
        except ImportError:
            problems.append("verification.enabled=true but 'openai' isn't installed. pip install fallback-curator[llm]")

    if cfg.clustering.algorithm == "hdbscan":
        try:
            import hdbscan  # noqa: F401

            typer.echo("Clustering backend OK: hdbscan importable")
        except ImportError:
            problems.append(
                "clustering.algorithm=hdbscan but it isn't installed (pipeline will fall back to "
                "singleton clusters). pip install fallback-curator[clustering]"
            )

    if problems:
        typer.echo("\nISSUES:")
        for p in problems:
            typer.echo(f"  - {p}")
        raise typer.Exit(1)
    typer.echo("\nAll checks passed.")


@app.command()
def run(
    profile: str = typer.Option(..., "--profile", help="Path to a QueryProfile YAML file"),
    config: str = typer.Option("balanced", help="Preset name (balanced|precision|discovery) or path to a config YAML"),
    max_examples: int | None = typer.Option(None, help="Overrides the profile's max_examples if set"),
    save: bool = typer.Option(True, help="Persist the run to ./artifacts/ for the UI to browse later"),
    output_json: str | None = typer.Option(None, help="Write the curated set to this JSON file"),
):
    """Run one curation pass from the CLI."""
    from fallback_curator import store
    from fallback_curator.config import load_pipeline_config, load_query_profile
    from fallback_curator.corpus import build_index, load_and_prepare_corpus
    from fallback_curator.pipeline import run_curation

    query_profile = load_query_profile(profile)
    if max_examples:
        query_profile = query_profile.model_copy(update={"max_examples": max_examples})
    cfg = load_pipeline_config(config)

    typer.echo("Loading + preparing corpus...")
    corpus, stats = load_and_prepare_corpus(cfg)
    typer.echo(f"  {stats}")
    index = build_index(corpus, cfg)

    typer.echo(f"Running curation for topic={query_profile.topic!r} ...")
    result = run_curation(index, query_profile, cfg)

    if save:
        store.save_run(result)

    typer.echo(f"\nrun_id={result.run_id}  n_curated={len(result.curated)}  wall_clock={result.wall_clock_sec:.1f}s")
    for f in result.funnel:
        typer.echo(f"  {f.stage:28s} {f.count:>8d}  ({f.seconds:.2f}s)")

    cols = [c for c in ("utterance_text", "cohesion_score", "final_score", "acceptance_reason") if c in result.curated]
    typer.echo("\nTop results:")
    for _, row in result.curated[cols].head(10).iterrows():
        typer.echo(f"  [{row.get('final_score', 0):.2f}] {row['utterance_text']}")

    if output_json:
        Path(output_json).write_text(result.curated.to_json(orient="records", indent=2))
        typer.echo(f"\nWrote full curated set to {output_json}")


@app.command()
def init_config(
    preset: str = typer.Option("balanced", help="Which preset to start from: balanced|precision|discovery"),
    output: str = typer.Option("fallback_curator_config.yaml", help="Where to write the editable copy"),
):
    """Copy a preset config to a local file you can edit -- see
    docs/CONFIGURATION.md for what every field does."""
    from fallback_curator.config import PRESET_DIR

    src = PRESET_DIR / "base.yaml" if preset == "balanced" else PRESET_DIR / f"profile_{preset}.yaml"
    if not src.exists():
        typer.echo(f"Unknown preset {preset!r}")
        raise typer.Exit(1)
    shutil.copy(src, output)
    typer.echo(f"Wrote {output}. Edit it, then pass --config {output} to `fallback-curator run`.")


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8420,
    config: str = typer.Option("balanced", help="Preset name or path to a config YAML"),
):
    """Start the interactive local UI (FastAPI + static frontend)."""
    import os

    try:
        import uvicorn  # noqa: F401
    except ImportError:
        typer.echo("The UI requires extra dependencies: pip install fallback-curator[ui]")
        raise typer.Exit(1)

    os.environ["FALLBACK_CURATOR_CONFIG"] = config
    import uvicorn as uv

    uv.run("fallback_curator.ui.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
