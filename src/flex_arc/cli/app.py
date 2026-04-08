from __future__ import annotations

from pathlib import Path
from typing import Optional
import copy

import typer
from rich import print

from flex_arc.analysis.errors import summarize_errors
from flex_arc.analysis.checkpoint_report import write_checkpoint_report
from flex_arc.analysis.memory_rollup import write_memory_rollup
from flex_arc.analysis.overnight import write_overnight_report
from flex_arc.data.download import download_dataset
from flex_arc.data.prepare import prepare_dataset
from flex_arc.evaluation.evaluator import run_evaluation
from flex_arc.training.controller import train_controller
from flex_arc.training.continual import run_continual_prior_build
from flex_arc.training.operators import train_operator_modules
from flex_arc.training.perception import train_perception
from flex_arc.utils.config import apply_overrides, load_config, save_yaml
from flex_arc.utils.seed import set_seed

app = typer.Typer(help="FLEX-ARC research CLI")
data_app = typer.Typer(help="Data download and preparation")
train_app = typer.Typer(help="Training entry points")
tune_app = typer.Typer(help="Hyperparameter tuning")
benchmark_app = typer.Typer(help="Repeated benchmark commands")
ablation_app = typer.Typer(help="Ablation commands")
analysis_app = typer.Typer(help="Error analysis commands")
continual_app = typer.Typer(help="Continual prior-building commands")
app.add_typer(data_app, name="data")
app.add_typer(train_app, name="train")
app.add_typer(tune_app, name="tune")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(ablation_app, name="ablation")
app.add_typer(analysis_app, name="analysis")
app.add_typer(continual_app, name="continual")


def _load(config: Path, overrides: Optional[list[str]]) -> dict:
    cfg = apply_overrides(load_config(config), overrides or [])
    set_seed(int(cfg.get("seed", 0)))
    return cfg


@data_app.command("download")
def data_download(
    dataset: str = typer.Option("arc_agi_1"),
    raw_root: Path = typer.Option(Path("data/raw")),
    update: bool = typer.Option(True),
) -> None:
    path = download_dataset(dataset, raw_root, update=update)
    print(f"Downloaded/prepared raw dataset at [bold]{path}[/bold]")


@data_app.command("prepare")
def data_prepare(
    dataset: str = typer.Option("arc_agi_1"),
    raw_root: Path = typer.Option(Path("data/raw")),
    processed_root: Path = typer.Option(Path("data/processed")),
    validation_fraction: float = typer.Option(0.1),
    seed: int = typer.Option(0),
    debug_limit: int | None = typer.Option(None),
    task_ids: str | None = typer.Option(None, help="Comma-separated task ids"),
) -> None:
    ids = [item.strip() for item in task_ids.split(",")] if task_ids else None
    counts = prepare_dataset(
        dataset,
        raw_root,
        processed_root,
        validation_fraction=validation_fraction,
        seed=seed,
        debug_limit=debug_limit,
        task_ids=ids,
    )
    print(counts)


@app.command("evaluate")
def evaluate(
    config: Path = typer.Option(Path("configs/model/hybrid_baseline.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    run_dir = run_evaluation(cfg)
    print(f"Evaluation written to [bold]{run_dir}[/bold]")


@train_app.command("perception")
def train_perception_cmd(
    config: Path = typer.Option(Path("configs/train/perception.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    print(train_perception(_load(config, overrides)))


@train_app.command("operators")
def train_operators_cmd(
    config: Path = typer.Option(Path("configs/train/operators.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    print(train_operator_modules(_load(config, overrides)))


@train_app.command("controller")
def train_controller_cmd(
    config: Path = typer.Option(Path("configs/train/controller.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    print(train_controller(_load(config, overrides)))


@tune_app.command("optuna")
def tune_optuna(
    config: Path = typer.Option(Path("configs/tune/optuna.yaml"), "--config", "-c"),
    n_trials: int | None = typer.Option(None),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    import optuna

    base_cfg = _load(config, overrides)
    tune_cfg = base_cfg.get("tune", {})
    study_name = tune_cfg.get("study_name", "flex_arc_debug")
    storage_path = Path(tune_cfg.get("storage", "outputs/studies/flex_arc_debug.db"))
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_path}"

    def objective(trial: optuna.Trial) -> float:
        cfg = dict(base_cfg)
        cfg["search"] = dict(base_cfg.get("search", {}))
        cfg["model"] = dict(base_cfg.get("model", {}))
        cfg["data"] = dict(base_cfg.get("data", {}))
        cfg["search"]["beam_width"] = trial.suggest_int("beam_width", 1, 8)
        cfg["search"]["retrieval_top_k"] = trial.suggest_int("retrieval_top_k", 1, 8)
        cfg["search"]["compactness_penalty"] = trial.suggest_float("compactness_penalty", 0.0, 0.2)
        cfg["search"]["fallback_penalty"] = trial.suggest_float("fallback_penalty", 0.0, 0.5)
        cfg["search"]["dead_copy_penalty"] = trial.suggest_float("dead_copy_penalty", 0.0, 1.0)
        cfg["search"]["uncertainty_threshold"] = trial.suggest_float("uncertainty_threshold", 0.0, 0.8)
        cfg["model"]["max_candidate_parses"] = trial.suggest_int("max_candidate_parses", 1, 6)
        cfg["data"]["debug_limit"] = tune_cfg.get("debug_limit", 20)
        cfg["data"]["eval_split"] = tune_cfg.get("eval_split", cfg["data"].get("eval_split", "validation"))
        cfg.setdefault("memory", {})["updates_enabled"] = False
        cfg["run"] = {**base_cfg.get("run", {}), "name": f"trial_{trial.number}", "output_dir": "outputs/runs"}
        run_dir = run_evaluation(cfg, run_name=f"optuna_trial_{trial.number}")
        import json

        metrics = json.loads((run_dir / "metrics.json").read_text())
        trial.set_user_attr("run_dir", str(run_dir))
        save_yaml(Path("outputs/studies") / f"trial_{trial.number}_config.yaml", cfg)
        score = (
            metrics["exact_train_pair_consistency_rate"]
            + 0.25 * metrics["exact_task_solve_rate"]
            - 0.10 * metrics.get("fallback_trace_rate", 0.0)
            - 0.10 * metrics.get("dead_copy_trace_rate", 0.0)
            - cfg["search"]["compactness_penalty"] * metrics["compactness_score"] * 0.01
        )
        trial.report(float(score), step=0)
        if trial.should_prune():
            raise optuna.TrialPruned()
        return float(score)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction=tune_cfg.get("direction", "maximize"),
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=n_trials or tune_cfg.get("n_trials", 20), timeout=tune_cfg.get("timeout"))
    best_cfg = dict(base_cfg)
    best_cfg["search"] = dict(base_cfg.get("search", {}))
    best_cfg["model"] = dict(base_cfg.get("model", {}))
    for key in ("beam_width", "retrieval_top_k", "compactness_penalty", "fallback_penalty", "dead_copy_penalty", "uncertainty_threshold"):
        if key in study.best_params:
            best_cfg["search"][key] = study.best_params[key]
    if "max_candidate_parses" in study.best_params:
        best_cfg["model"]["max_candidate_parses"] = study.best_params["max_candidate_parses"]
    best_cfg["tune_best_params"] = study.best_params
    save_yaml(tune_cfg.get("export_best", "outputs/studies/best_config.yaml"), best_cfg)
    print({"best_value": study.best_value, "best_params": study.best_params})


@benchmark_app.command("repeated")
def benchmark_repeated(
    config: Path = typer.Option(Path("configs/base.yaml"), "--config", "-c"),
    seeds: str = typer.Option("0,1,2"),
    debug_limit: int | None = typer.Option(None),
    variants: str | None = typer.Option(None, help="Comma-separated config paths to compare"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    import json
    import pandas as pd

    variant_paths = [Path(item.strip()) for item in variants.split(",")] if variants else [config]
    rows = []
    for variant_path in variant_paths:
        base_cfg = _load(variant_path, overrides)
        for seed_text in seeds.split(","):
            cfg = copy.deepcopy(base_cfg)
            cfg["data"] = dict(base_cfg.get("data", {}))
            cfg["run"] = dict(base_cfg.get("run", {}))
            seed = int(seed_text.strip())
            cfg["seed"] = seed
            if debug_limit is not None:
                cfg["data"]["debug_limit"] = debug_limit
            variant = cfg.get("model", {}).get("name", variant_path.stem)
            cfg["run"]["name"] = f"benchmark_{variant}_seed_{seed}"
            run_dir = run_evaluation(cfg)
            metrics = json.loads((run_dir / "metrics.json").read_text())
            rows.append({"variant": variant, "seed": seed, "run_dir": str(run_dir), **metrics})
    out = Path("outputs/reports/repeated_benchmark.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Repeated benchmark written to [bold]{out}[/bold]")


@ablation_app.command("run")
def ablation_run(
    config: Path = typer.Option(..., "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    run_dir = run_evaluation(cfg)
    print(f"Ablation written to [bold]{run_dir}[/bold]")


@analysis_app.command("errors")
def analysis_errors(run: Path = typer.Option(..., "--run")) -> None:
    print(summarize_errors(run))


@analysis_app.command("overnight-report")
def analysis_overnight_report(
    benchmark_csv: Path = typer.Option(Path("outputs/reports/repeated_benchmark.csv"), "--benchmark-csv"),
    output: Path = typer.Option(Path("outputs/reports/overnight_report.md"), "--output"),
) -> None:
    report = write_overnight_report(benchmark_csv, output)
    print(f"Overnight report written to [bold]{report}[/bold]")


@analysis_app.command("checkpoint-report")
def analysis_checkpoint_report(
    run_dir: Path = typer.Option(..., "--run-dir"),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    report = write_checkpoint_report(run_dir, output)
    print(f"Checkpoint report written to [bold]{report}[/bold]")


@analysis_app.command("memory-rollup")
def analysis_memory_rollup(
    memory_output_root: Path = typer.Option(Path("outputs/memory"), "--memory-output-root"),
    output: Path = typer.Option(Path("outputs/continual/reports/memory_rollup.json"), "--output"),
) -> None:
    report = write_memory_rollup(memory_output_root, output)
    print(f"Memory rollup written to [bold]{report}[/bold]")


@continual_app.command("build-priors")
def continual_build_priors(
    config: Path = typer.Option(Path("configs/continual/prior_build.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    run_dir = run_continual_prior_build(_load(config, overrides))
    print(f"Continual prior-building run written to [bold]{run_dir}[/bold]")


if __name__ == "__main__":
    app()
