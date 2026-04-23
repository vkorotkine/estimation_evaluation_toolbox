#!/usr/bin/env python3
from typing import Callable, Dict, List
import pandas as pd
from pathlib import Path
from estimation_evaluation_toolbox.orchestration import Orchestrator
from estimation_evaluation_toolbox.datasets import Dataset
from estimation_evaluation_toolbox.override_config import OverrideConfig


class Analysis:
    """Coordinate a batch of :class:`~estimation_evaluation_toolbox.orchestration.Orchestrator` runs.

    Iterates over every (dataset, override) combination, executes the
    estimator pipeline for each, and aggregates results into a
    :class:`~pandas.DataFrame`.

    The ``orchestrator_factories`` dict maps a ``dataset_id`` string to a
    *factory callable* that accepts the standard
    :class:`~estimation_evaluation_toolbox.orchestration.Orchestrator` constructor
    arguments (``run_id``, ``dataset``, ``output_dir_top``, ``overrider``,
    ``metadata``).  Use :func:`functools.partial` to bind dataset-specific
    parameters::

        import functools
        factories = {
            "my_dataset": functools.partial(MyOrchestrator, lidar_topic="/os0"),
        }

    Args:
        analysis_id: Human-readable identifier; used as the output
            sub-directory under ``output_dir``.
        orchestrator_factories: Mapping from ``dataset_id`` to an
            :class:`~estimation_evaluation_toolbox.orchestration.Orchestrator`
            factory.  Every dataset in ``dataset_list`` must have a matching
            entry.
        dataset_list: Datasets to evaluate on.
        overriders: Parameter sweep configurations.  Defaults to a single
            no-op :class:`~estimation_evaluation_toolbox.override_config.OverrideConfig`.
        rerun_alg: Passed to :meth:`Orchestrator.execute`.
        rerun_plots: Passed to :meth:`Orchestrator.plot`.
        rerun_metrics: Passed to :meth:`Orchestrator.align` and
            :meth:`Orchestrator.to_rows`.
        output_dir: Root directory for all output.  Results are written to
            ``output_dir / analysis_id /``.
    """

    def __init__(
        self,
        analysis_id: str,
        orchestrator_factories: Dict[str, Callable[..., Orchestrator]],
        dataset_list: List[Dataset],
        overriders: List[OverrideConfig] = None,
        rerun_alg=[True, True],
        rerun_plots=[True, True],
        rerun_metrics=[True, True],
        output_dir: Path = None,
    ):
        self.analysis_id = analysis_id
        self.orchestrator_factories = orchestrator_factories
        self.dataset_list = dataset_list
        self.overriders = overriders if overriders is not None else [OverrideConfig()]
        self.rerun_alg = rerun_alg
        self.rerun_plots = rerun_plots
        self.rerun_metrics = rerun_metrics
        self.output_dir = output_dir / self.analysis_id

    def build_runs(self) -> List[Orchestrator]:
        """Build the list of orchestrators for all (dataset, override) pairs."""
        test_runs: List[Orchestrator] = []
        for ds in self.dataset_list:
            for overrider in self.overriders:
                test_runs.append(
                    self.orchestrator_factories[ds.dataset_id()](
                        run_id=f"{ds.dataset_id()}_{overrider.construct_override_id()}",
                        metadata=overrider.get_params(),
                        dataset=ds,
                        overrider=overrider,
                        output_dir_top=self.output_dir,
                    )
                )
        return test_runs

    def execute(self) -> pd.DataFrame:
        """Run all orchestrators and return the aggregated results DataFrame.

        Sequentially calls ``execute → align → plot → to_rows`` on each run.
        Results are cached as ``output_dir / analysis_id / results.pkl`` and
        reloaded even when ``rerun_metrics`` is all-False.

        Returns:
            DataFrame with one row per (dataset, override) combination,
            containing all metrics and metadata columns.
        """
        test_runs = self.build_runs()

        for test_run in test_runs:
            test_run.execute(rerun=self.rerun_alg)
            test_run.align(self.rerun_metrics)
            test_run.plot(self.rerun_plots)

        if any(self.rerun_metrics):
            rows = []
            for run in test_runs:
                for test_row in run.to_rows(self.rerun_metrics):
                    rows.append(test_row)
            df = pd.DataFrame(rows)
            df.to_pickle(self.output_dir / "results.pkl")

        df = pd.read_pickle(self.output_dir / "results.pkl")

        return df
