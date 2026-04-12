from __future__ import annotations

from pathlib import Path
from typing import Optional
import copy

import typer
from rich import print

from flex_arc.analysis.errors import summarize_errors
from flex_arc.analysis.build_subsets import build_subset_manifests
from flex_arc.analysis.checkpoint_report import write_checkpoint_report
from flex_arc.analysis.hypothesis_error_buckets import write_hypothesis_error_buckets
from flex_arc.analysis.hypothesis_eval import write_hypothesis_report
from flex_arc.analysis.memory_rollup import write_memory_rollup
from flex_arc.analysis.overnight import write_overnight_report
from flex_arc.analysis.proposal_recall import run_proposal_recall_diagnostics
from flex_arc.analysis.teacher_novelty_report import write_teacher_novelty_report
from flex_arc.analysis.teacher_report import write_teacher_report
from flex_arc.data.download import download_dataset
from flex_arc.data.prepare import prepare_dataset
from flex_arc.edit_script import build_script_dataset, train_script_model
from flex_arc.edit_script.jepa_dataset import build_jepa_dataset
from flex_arc.edit_script.jepa_training import train_jepa_model
from flex_arc.edit_script.jepa_metrics import run_eval as jepa_run_eval
from flex_arc.edit_script.jepa_visualize import generate_all_plots as jepa_generate_plots
from flex_arc.evaluation.evaluator import run_evaluation
from flex_arc.training.controller import train_controller
from flex_arc.training.continual import run_continual_prior_build
from flex_arc.training.library_learning import build_library_priors, gate_library_promotion
from flex_arc.training.operators import train_operator_modules
from flex_arc.training.plan5_dataset import build_plan5_dataset
from flex_arc.training.plan5_training import train_plan5_prior
from flex_arc.training.perception import train_perception
from flex_arc.training.teacher_training import train_teacher_prior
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
library_app = typer.Typer(help="Library learning commands")
hypothesis_app = typer.Typer(help="PLAN5/PLAN6 hypothesis commands")
script_app = typer.Typer(help="PLAN7 edit-script commands")
report_app = typer.Typer(help="Reporting and visualization")
app.add_typer(data_app, name="data")
app.add_typer(train_app, name="train")
app.add_typer(tune_app, name="tune")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(ablation_app, name="ablation")
app.add_typer(analysis_app, name="analysis")
app.add_typer(continual_app, name="continual")
app.add_typer(library_app, name="library")
app.add_typer(hypothesis_app, name="hypothesis")
app.add_typer(script_app, name="script")
app.add_typer(report_app, name="report")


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
        cfg["proposer"] = dict(base_cfg.get("proposer", {}))
        cfg["augment"] = dict(base_cfg.get("augment", {}))
        cfg["library"] = dict(base_cfg.get("library", {}))
        cfg["ranking"] = dict(base_cfg.get("ranking", {}))
        cfg["search"]["beam_width"] = trial.suggest_int("beam_width", 1, 8)
        cfg["search"]["retrieval_top_k"] = trial.suggest_int("retrieval_top_k", 1, 8)
        cfg["search"]["compactness_penalty"] = trial.suggest_float("compactness_penalty", 0.0, 0.2)
        cfg["search"]["fallback_penalty"] = trial.suggest_float("fallback_penalty", 0.0, 0.5)
        cfg["search"]["dead_copy_penalty"] = trial.suggest_float("dead_copy_penalty", 0.0, 1.0)
        cfg["search"]["uncertainty_threshold"] = trial.suggest_float("uncertainty_threshold", 0.0, 0.8)
        cfg["model"]["max_candidate_parses"] = trial.suggest_int("max_candidate_parses", 1, 6)
        if cfg.get("model", {}).get("solver") == "baseline_plus_proposer":
            cfg["proposer"]["max_candidates_per_schema"] = trial.suggest_int("proposer_max_candidates_per_schema", 4, 32)
            cfg["proposer"]["max_total_candidates"] = trial.suggest_int("proposer_max_total_candidates", 20, 160)
            cfg["proposer"]["param_search_budget"] = trial.suggest_int("proposer_param_search_budget", 16, 128)
            cfg["augment"]["max_perspectives"] = trial.suggest_int("augment_max_perspectives", 1, 6)
            cfg["library"]["promotion_threshold"] = trial.suggest_int("library_promotion_threshold", 2, 5)
            cfg["ranking"]["shape_mismatch_penalty"] = trial.suggest_float("ranking_shape_mismatch_penalty", 0.0, 1.0)
            cfg["ranking"]["special_case_penalty"] = trial.suggest_float("ranking_special_case_penalty", 0.0, 1.0)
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
    if best_cfg.get("model", {}).get("solver") == "baseline_plus_proposer":
        best_cfg["proposer"] = dict(base_cfg.get("proposer", {}))
        best_cfg["augment"] = dict(base_cfg.get("augment", {}))
        best_cfg["library"] = dict(base_cfg.get("library", {}))
        best_cfg["ranking"] = dict(base_cfg.get("ranking", {}))
        proposer_keys = {
            "proposer_max_candidates_per_schema": ("proposer", "max_candidates_per_schema"),
            "proposer_max_total_candidates": ("proposer", "max_total_candidates"),
            "proposer_param_search_budget": ("proposer", "param_search_budget"),
            "augment_max_perspectives": ("augment", "max_perspectives"),
            "library_promotion_threshold": ("library", "promotion_threshold"),
            "ranking_shape_mismatch_penalty": ("ranking", "shape_mismatch_penalty"),
            "ranking_special_case_penalty": ("ranking", "special_case_penalty"),
        }
        for trial_key, (section, key) in proposer_keys.items():
            if trial_key in study.best_params:
                best_cfg[section][key] = study.best_params[trial_key]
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


@analysis_app.command("build-subsets")
def analysis_build_subsets(
    dataset: str = typer.Option("arc_agi_1", "--dataset"),
    split: str = typer.Option("train", "--split"),
    processed_root: Path = typer.Option(Path("data/processed"), "--processed-root"),
    output_dir: Path = typer.Option(Path("outputs/reports/subsets"), "--output-dir"),
    limit: int | None = typer.Option(None, "--limit"),
) -> None:
    out = build_subset_manifests(dataset=dataset, split=split, processed_root=processed_root, output_dir=output_dir, limit=limit)
    print(f"Subset manifests written to [bold]{out}[/bold]")


@analysis_app.command("proposal-recall")
def analysis_proposal_recall(
    config: Path = typer.Option(Path("configs/model/baseline_plus_proposer.yaml"), "--config", "-c"),
    dataset: str = typer.Option("arc_agi_1", "--dataset"),
    split: str = typer.Option("train", "--split"),
    processed_root: Path = typer.Option(Path("data/processed"), "--processed-root"),
    limit: int | None = typer.Option(None, "--limit"),
    output_dir: Path = typer.Option(Path("outputs/reports/proposal_recall"), "--output-dir"),
    candidate_budget: int | None = typer.Option(None, "--candidate-budget"),
    progress_every: int = typer.Option(25, "--progress-every"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    result = run_proposal_recall_diagnostics(
        cfg,
        dataset=dataset,
        split=split,
        processed_root=processed_root,
        limit=limit,
        output_dir=output_dir,
        candidate_budget=candidate_budget,
        progress_every=progress_every,
    )
    print(f"Proposal recall diagnostics written to [bold]{result.output_dir}[/bold]")


@analysis_app.command("hypothesis-report")
def analysis_hypothesis_report(
    run_dir: Path = typer.Option(..., "--run-dir"),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    report = write_hypothesis_report(run_dir, output)
    buckets = write_hypothesis_error_buckets(run_dir)
    print({"hypothesis_report": str(report), "error_buckets": str(buckets)})


@continual_app.command("build-priors")
def continual_build_priors(
    config: Path = typer.Option(Path("configs/continual/prior_build.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    run_dir = run_continual_prior_build(_load(config, overrides))
    print(f"Continual prior-building run written to [bold]{run_dir}[/bold]")


@library_app.command("build-priors")
def library_build_priors(
    config: Path = typer.Option(Path("configs/library/learning.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    run_dir = build_library_priors(_load(config, overrides))
    print(f"Library priors written to [bold]{run_dir}[/bold]")


@library_app.command("gate-promotion")
def library_gate_promotion(
    config: Path = typer.Option(Path("configs/library/learning.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    run_dir = gate_library_promotion(_load(config, overrides))
    print(f"Library promotion gate written to [bold]{run_dir}[/bold]")


@hypothesis_app.command("build-deltas")
def hypothesis_build_deltas(
    config: Path = typer.Option(Path("configs/model/plan5_hypothesis.yaml"), "--config", "-c"),
    output: Path = typer.Option(Path("outputs/hypothesis_datasets/plan5_candidate_dataset.jsonl"), "--output"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    cfg.setdefault("hypothesis", {})["dataset_output_path"] = str(output)
    path = build_plan5_dataset(cfg)
    print(f"Hypothesis dataset written to [bold]{path}[/bold]")


@hypothesis_app.command("build-dataset")
def hypothesis_build_dataset(
    config: Path = typer.Option(Path("configs/hypothesis/train.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    path = build_plan5_dataset(cfg)
    print(f"Hypothesis dataset written to [bold]{path}[/bold]")


@hypothesis_app.command("eval")
def hypothesis_eval(
    config: Path = typer.Option(Path("configs/model/plan5_hypothesis.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    run_dir = run_evaluation(cfg)
    print(f"Hypothesis evaluation written to [bold]{run_dir}[/bold]")


@hypothesis_app.command("train-prior")
def hypothesis_train_prior(
    config: Path = typer.Option(Path("configs/hypothesis/train.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    hypothesis_cfg = cfg.setdefault("hypothesis", {})
    dataset_path = Path(hypothesis_cfg.get("dataset_path", "outputs/hypothesis_datasets/plan5_candidate_dataset.jsonl"))
    if not dataset_path.exists():
        dataset_path = build_plan5_dataset(cfg)
        hypothesis_cfg["dataset_path"] = str(dataset_path)
    out = train_plan5_prior(cfg)
    print({"dataset_path": str(dataset_path), "prior_path": str(out)})


@hypothesis_app.command("build-plan6-dataset")
def hypothesis_build_plan6_dataset(
    config: Path = typer.Option(Path("configs/hypothesis/plan6_train.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    path = build_plan5_dataset(cfg)
    print(f"PLAN6 hypothesis dataset written to [bold]{path}[/bold]")


@hypothesis_app.command("train-plan6-prior")
def hypothesis_train_plan6_prior(
    config: Path = typer.Option(Path("configs/hypothesis/plan6_train.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    hypothesis_cfg = cfg.setdefault("hypothesis", {})
    dataset_path = Path(hypothesis_cfg.get("dataset_path", "outputs/hypothesis_datasets/plan6_candidate_dataset.jsonl"))
    if not dataset_path.exists():
        dataset_path = build_plan5_dataset(cfg)
        hypothesis_cfg["dataset_path"] = str(dataset_path)
    out = train_plan5_prior(cfg)
    print({"dataset_path": str(dataset_path), "prior_path": str(out)})


@hypothesis_app.command("harvest-teachers")
def hypothesis_harvest_teachers(
    config: Path = typer.Option(Path("configs/hypothesis/plan6_teacher.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    from flex_arc.teacher import run_teacher_harvest

    cfg = _load(config, overrides)
    result = run_teacher_harvest(cfg)
    print(f"Teacher harvest written to [bold]{result.run_dir}[/bold]")
    print(result.summary)


@hypothesis_app.command("distill-teachers")
def hypothesis_distill_teachers(
    config: Path = typer.Option(Path("configs/hypothesis/plan6_teacher.yaml"), "--config", "-c"),
    harvest_dir: Path | None = typer.Option(None, "--harvest-dir"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    from flex_arc.teacher import run_teacher_distill, run_teacher_distill_from_config

    cfg = _load(config, overrides)
    if harvest_dir is not None:
        result = run_teacher_distill(harvest_dir, cfg)
    else:
        result = run_teacher_distill_from_config(cfg)
    print(f"Teacher distillation written to [bold]{result.run_dir}[/bold]")
    print(result.summary)


@hypothesis_app.command("train-teacher-prior")
def hypothesis_train_teacher_prior(
    config: Path = typer.Option(Path("configs/hypothesis/plan6_teacher_train.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    out = train_teacher_prior(cfg)
    print(f"Teacher prior written to [bold]{out}[/bold]")


@hypothesis_app.command("eval-teachers")
def hypothesis_eval_teachers(
    config: Path = typer.Option(Path("configs/model/plan6_teacher_hypothesis.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    run_dir = run_evaluation(cfg)
    print(f"Teacher hypothesis evaluation written to [bold]{run_dir}[/bold]")


@script_app.command("build-dataset")
def script_build_dataset(
    config: Path = typer.Option(Path("configs/script/train.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    path = build_script_dataset(_load(config, overrides))
    print(f"PLAN7 script dataset written to [bold]{path}[/bold]")


@script_app.command("train")
def script_train(
    config: Path = typer.Option(Path("configs/script/train.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    cfg = _load(config, overrides)
    script_cfg = cfg.setdefault("script", {})
    dataset_value = script_cfg.get("dataset_path")
    dataset_path = Path(dataset_value) if dataset_value else None
    if dataset_path is None or not dataset_path.exists():
        dataset_path = build_script_dataset(cfg)
        script_cfg["dataset_path"] = str(dataset_path)
    out = train_script_model(cfg)
    print(f"PLAN7 script model written to [bold]{out}[/bold]")


@script_app.command("build-jepa-dataset")
def script_build_jepa_dataset(
    config: Path = typer.Option(Path("configs/script/jepa_train.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    """Build a JEPA (pair_delta, script) compatibility dataset from an existing script dataset."""
    cfg = _load(config, overrides)
    jepa_cfg = cfg.setdefault("jepa", {})

    def _resolve_pairs_path(p: str | None) -> Path | None:
        """Resolve a path that may be a run dir or pairs.jsonl directly."""
        if not p:
            return None
        pp = Path(p)
        if pp.suffix == ".jsonl" and pp.exists():
            return pp
        candidate = pp / "pairs.jsonl"
        if candidate.exists():
            return candidate
        return None

    # Auto-build script dataset if needed
    script_ds_pairs = _resolve_pairs_path(jepa_cfg.get("script_dataset_path"))
    if script_ds_pairs is None:
        script_cfg = cfg.setdefault("script", {})
        script_ds_pairs = _resolve_pairs_path(script_cfg.get("dataset_path"))
        if script_ds_pairs is None:
            script_ds_run = build_script_dataset(cfg)
            script_ds_pairs = script_ds_run / "pairs.jsonl"
            script_cfg["dataset_path"] = str(script_ds_pairs)
        jepa_cfg["script_dataset_path"] = str(script_ds_pairs)
    run_dir = build_jepa_dataset(cfg)
    print(f"JEPA dataset written to [bold]{run_dir}[/bold]")


@script_app.command("train-jepa")
def script_train_jepa(
    config: Path = typer.Option(Path("configs/script/jepa_train.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    """Train the JEPA latent compatibility model (dual-encoder + multi-head scorer)."""
    cfg = _load(config, overrides)
    jepa_cfg = cfg.setdefault("jepa", {})

    def _resolve_jsonl(p: str | None, stem: str) -> Path | None:
        """Resolve a path that may be a run dir or a .jsonl file directly."""
        if not p:
            return None
        pp = Path(p)
        if pp.suffix == ".jsonl" and pp.exists():
            return pp
        candidate = pp / stem
        if candidate.exists():
            return candidate
        return None

    # Auto-build JEPA dataset if needed
    dataset_path = _resolve_jsonl(jepa_cfg.get("dataset_path"), "jepa_pairs.jsonl")
    if dataset_path is None:
        # Need script dataset first
        script_cfg = cfg.setdefault("script", {})
        script_pairs = _resolve_jsonl(script_cfg.get("dataset_path"), "pairs.jsonl")
        if script_pairs is None:
            print("Building script dataset first...")
            script_ds_run = build_script_dataset(cfg)
            script_pairs = script_ds_run / "pairs.jsonl"
            script_cfg["dataset_path"] = str(script_pairs)
        if not jepa_cfg.get("script_dataset_path"):
            jepa_cfg["script_dataset_path"] = str(script_pairs)
        print("Building JEPA pairs dataset...")
        jepa_run = build_jepa_dataset(cfg)
        dataset_path = jepa_run / "jepa_pairs.jsonl"
        jepa_cfg["dataset_path"] = str(dataset_path)

    run_dir = train_jepa_model(cfg)
    print(f"JEPA model written to [bold]{run_dir}[/bold]")


@script_app.command("eval-jepa")
def script_eval_jepa(
    config: Path = typer.Option(Path("configs/script/jepa_eval.yaml"), "--config", "-c"),
    overrides: Optional[list[str]] = typer.Argument(None),
) -> None:
    """Evaluate a trained JEPA model and report compatibility / order / repair metrics."""
    out = jepa_run_eval(_load(config, overrides))
    print(f"JEPA eval metrics written to [bold]{out}[/bold]")


@script_app.command("plot-jepa")
def script_plot_jepa(
    run_dir: Path = typer.Option(..., "--run-dir"),
) -> None:
    """Generate all JEPA diagnostic plots for a completed training run."""
    plots = jepa_generate_plots(run_dir)
    print(f"Generated {len(plots)} plots in [bold]{run_dir / 'plots'}[/bold]")
    for p in plots:
        print(f"  {p}")


@analysis_app.command("teacher-report")
def analysis_teacher_report(
    run_dir: Path = typer.Option(..., "--run-dir"),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    report = write_teacher_report(run_dir, output)
    print(f"Teacher report written to [bold]{report}[/bold]")


@analysis_app.command("teacher-novelty-report")
def analysis_teacher_novelty_report(
    run_dir: Path = typer.Option(..., "--run-dir"),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    report = write_teacher_novelty_report(run_dir, output)
    print(f"Teacher novelty report written to [bold]{report}[/bold]")


@report_app.command("run")
def report_run_cmd(
    run_dir: Path = typer.Option(..., "--run-dir", help="Path to run directory"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
) -> None:
    """Generate full figure report for a single evaluation run."""
    from flex_arc.reporting.run_report import generate_run_report
    from flex_arc.reporting.html_export import report_to_html
    out = generate_run_report(run_dir, output_dir)
    report_to_html(out)
    print(f"Report written to [bold]{out}[/bold]")


@report_app.command("compare")
def report_compare_cmd(
    run_dirs: str = typer.Option(..., "--run-dirs", help="Comma-separated run directory paths"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
    name: str = typer.Option("comparison", "--name"),
) -> None:
    """Generate comparison report for multiple runs."""
    from flex_arc.reporting.comparison_report import generate_comparison_report
    from flex_arc.reporting.html_export import report_to_html
    dirs = [Path(p.strip()) for p in run_dirs.split(",")]
    out = generate_comparison_report(dirs, output_dir, name=name)
    report_to_html(out)
    print(f"Comparison report written to [bold]{out}[/bold]")


@report_app.command("html")
def report_html_cmd(
    report_dir: Path = typer.Option(..., "--report-dir", help="Existing report directory"),
) -> None:
    """Regenerate HTML from an existing report directory."""
    from flex_arc.reporting.html_export import report_to_html
    out = report_to_html(report_dir)
    print(f"HTML written to [bold]{out}[/bold]")


if __name__ == "__main__":
    app()
