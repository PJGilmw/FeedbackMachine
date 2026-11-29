# -*- coding: utf-8 -*-
"""FeedbackMachine — model environmental feedback loops in Life Cycle Assessment.

A Brightway-based package to operationalize environmental feedbacks in LCA,
propagating them dynamically and prospectively on top of ``bw_timex`` and
``premise``.

Typical usage::

    import FeedbackMachine as fb

    registry = fb.ModelRegistry()
    lookup = fb.PatternLookup(patterns, param_points=points, param_names=names)
    machine = fb.FeedbackMachine(dict_feedbacks)
    machine.propagate()

See the demonstration notebook in ``examples/`` for a full walkthrough.
"""

from .machine import (
    FeedbackMachine,
    FeedbackMatrixGenerator,
    PropagationResults,
    RunawayFeedbackError,
    extract_year,
    # Deprecated aliases (kept for backward compatibility).
    Feedback_machine,
    Feedback_Matrix_Generator,
)
from .machine_faster import FeedbackMachineFaster
from .responses import (
    ExactModel,
    ModelRegistry,
    NDRBFModel,
    PatternLookup,
    build_nd_rbf_from_samples,
    check_partial_consistency,
    create_curve,
    finite_difference_partial,
    gaussian_rbf,
    gaussian_rbf_derivative,
    make_derivative,
    numerical_partial,
)
from .plotting import (
    animate_propagation,
    collect_results_for_plotting,
    export_analysis_report,
    plot_amplification_factor,
    plot_coupling_condition_estimate,
    plot_driver_pattern,
    plot_driver_pattern_lookup,
    plot_dynamic_characterized_impact,
    plot_dynamic_inventory,
    plot_emissions_decomposition,
    plot_emissions_decomposition_by_feedback,
    compute_feedback_channel_amounts,
    plot_endogenous_vs_exogenous,
    plot_exogenous_evolution,
    plot_feedback_flow_emissions,
    plot_feedback_network,
    plot_feedback_network_pair,
    plot_yearly_inventory,
    compute_feedback_accumulated_emission_flows,
    compute_feedback_instantaneous_emission_flows,
    plot_flow_contribution_summary,
    plot_feedback_driver_level_trajectories,
    plot_propagation_dashboard,
    plot_response_function,
    plot_static_impact_score,
    plot_demand_pipeline,
    plot_stock_pipeline,
)
from .project_batches import (
    ProjectBatchError,
    create_project_copies,
    delete_project_copies,
    estimate_project_size,
    merge_batch_results,
    setup_project_batches,
)

__version__ = "0.1.0"

__all__ = [
    # engine
    "FeedbackMachine",
    "FeedbackMachineFaster",
    "FeedbackMatrixGenerator",
    "PropagationResults",
    "RunawayFeedbackError",
    "extract_year",
    # response / modulation utilities
    "ExactModel",
    "ModelRegistry",
    "NDRBFModel",
    "PatternLookup",
    "build_nd_rbf_from_samples",
    "check_partial_consistency",
    "create_curve",
    "finite_difference_partial",
    "gaussian_rbf",
    "gaussian_rbf_derivative",
    "make_derivative",
    "numerical_partial",
    # analysis / plotting
    "animate_propagation",
    "collect_results_for_plotting",
    "export_analysis_report",
    "plot_amplification_factor",
    "plot_coupling_condition_estimate",
    "plot_driver_pattern",
    "plot_driver_pattern_lookup",
    "plot_dynamic_characterized_impact",
    "plot_dynamic_inventory",
    "plot_emissions_decomposition",
    "plot_emissions_decomposition_by_feedback",
    "compute_feedback_channel_amounts",
    "plot_endogenous_vs_exogenous",
    "plot_exogenous_evolution",
    "plot_feedback_flow_emissions",
    "plot_feedback_network",
    "plot_feedback_network_pair",
    "plot_yearly_inventory",
    "compute_feedback_accumulated_emission_flows",
    "compute_feedback_instantaneous_emission_flows",
    "plot_flow_contribution_summary",
    "plot_feedback_driver_level_trajectories",
    "plot_propagation_dashboard",
    "plot_response_function",
    "plot_static_impact_score",
    "plot_stock_pipeline",
    "plot_demand_pipeline",
    # project / batch utilities
    "ProjectBatchError",
    "create_project_copies",
    "delete_project_copies",
    "estimate_project_size",
    "merge_batch_results",
    "setup_project_batches",
    # deprecated aliases
    "Feedback_machine",
    "Feedback_Matrix_Generator",
    "__version__",
]
