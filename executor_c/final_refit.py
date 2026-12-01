"""Compatibility entry point for the unified registered-model refit worker."""
from executor_c.general_refit import refit_registered

RECOVERABLE_REFIT_ERRORS = frozenset({"FINAL_REFIT_TIMEOUT", "FINAL_REFIT_RESOURCE", "FINAL_REFIT_EXECUTION"})


def refit_leaf(prepared, plan, output_dir):
    """Preserve the original leaf entry point while sharing all fitting logic."""
    return refit_registered(prepared, plan, output_dir)
