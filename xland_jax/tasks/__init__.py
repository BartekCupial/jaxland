"""Procedural Appendix A.2 task generator and Table F.1 single-agent probe suite."""

from __future__ import annotations

from xland_jax.tasks.generator import generate_task, generate_task_from_topology
from xland_jax.tasks.probes import (
    EXTRA_EXPLOIT_PROBES,
    PROBE_NAMES,
    ProbeScriptedPolicy,
    ProbeVerificationResult,
    get_probe_scripted_policy,
    get_probe_task,
    list_probe_tasks,
    normalize_probe_name,
    verify_probe_task_mechanics,
)

__all__ = [
    "EXTRA_EXPLOIT_PROBES",
    "PROBE_NAMES",
    "ProbeScriptedPolicy",
    "ProbeVerificationResult",
    "generate_task",
    "generate_task_from_topology",
    "get_probe_scripted_policy",
    "get_probe_task",
    "list_probe_tasks",
    "normalize_probe_name",
    "verify_probe_task_mechanics",
]
