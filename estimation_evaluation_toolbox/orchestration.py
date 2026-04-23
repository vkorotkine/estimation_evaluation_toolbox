#!/usr/bin/env python3
from estimation_evaluation_toolbox.override_config import OverrideConfig
from estimation_evaluation_toolbox.datasets import Dataset
from typing import Dict, Any, List
from pathlib import Path
from abc import ABC, abstractmethod


class Orchestrator(ABC):
    """Abstract base class for a single evaluation run.

    One ``Orchestrator`` instance represents one (dataset, parameter-override)
    combination.  Subclass this and implement all abstract methods to plug a new
    estimator into the :class:`~estimation_evaluation_toolbox.analysis.Analysis`
    framework.

    The typical lifecycle called by :class:`Analysis` is::

        orch.execute(rerun=[...])   # run the estimator
        orch.align(rerun=[...])     # align output to ground truth, compute metrics
        orch.plot(rerun=[...])      # generate figures
        rows = orch.to_rows(...)    # return result dicts for the summary DataFrame

    Args:
        run_id: Unique string identifier for this run (used as the output
            sub-directory name).
        dataset: The dataset to evaluate on.
        output_dir_top: Parent directory under which ``run_id/`` is created.
        overrider: Parameter overrides applied to the estimator config.
        metadata: Arbitrary key-value pairs stored alongside metric results in
            the summary DataFrame.  Pass ``None`` for an empty dict.
    """

    def __init__(
        self,
        run_id: str,
        dataset: Dataset,
        output_dir_top: str,
        overrider: OverrideConfig,
        metadata: Dict[str, Any],
    ):
        self.run_id = run_id
        self.dataset = dataset
        self.overrider = overrider
        self.run_folder = Path(output_dir_top) / run_id
        self.plot_dir = self.run_folder / "plots"
        self.run_folder.mkdir(parents=True, exist_ok=True)
        self.plot_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.run_folder / "config.yaml"
        if metadata is None:
            self.metadata = {}
        else:
            self.metadata = metadata

    @abstractmethod
    def setup_config(self):
        """Write the estimator config file to ``self.config_path``.

        Also save override parameters to
        ``self.run_folder / "param_study_overrides.yaml"`` for reproducibility.
        The :func:`~estimation_evaluation_toolbox.utils.misc.merge_dicts` utility
        is useful here.
        """
        pass

    @abstractmethod
    def execute(self, rerun: List[bool] = None):
        """Run the estimator.

        Args:
            rerun: List of booleans controlling which sub-steps to re-execute.
                Useful when an estimator has multiple sequential stages.
                Use :func:`~estimation_evaluation_toolbox.utils.misc.run_terminal_command`
                to invoke external processes.
        """
        pass

    @abstractmethod
    def align(self, rerun: List[bool] = None):
        """Align estimator output to ground truth and compute metrics.

        Args:
            rerun: List of booleans controlling which sub-steps to re-run.
                Results should be persisted (e.g. as pickle) so that
                ``to_rows`` can load them without re-running alignment.
        """
        pass

    @abstractmethod
    def plot(self, rerun: List[bool] = None):
        """Generate and save visualisation figures to ``self.plot_dir``.

        Args:
            rerun: List of booleans controlling which plots to regenerate.
        """
        pass

    @abstractmethod
    def to_rows(self, rerun: List[bool] = None) -> List[Dict[str, Any]]:
        """Return result rows for the summary DataFrame.

        Each element of the returned list becomes one row in the
        :class:`~pandas.DataFrame` produced by
        :meth:`~estimation_evaluation_toolbox.analysis.Analysis.execute`.
        Include ``self.metadata`` and all computed metrics.

        Args:
            rerun: Passed through from :class:`Analysis`; use to decide
                whether to reload cached results.

        Returns:
            List of dicts, each mapping column name → value.
        """
        pass
