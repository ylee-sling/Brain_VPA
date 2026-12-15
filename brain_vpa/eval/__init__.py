# Copyright (C) 2026 SLING AI Inc.
# SPDX-License-Identifier: GPL-3.0-only
"""Evaluation harness (Section 4, Table 6) and DAgger data collection.

Off the hot paths: ``stats`` (Wilson, McNemar, Holm, sign test, AUROC), ``scenarios``,
``registry`` (arms A1-A10), ``missions``, ``runner`` (paired episodes), ``report``,
``recorder`` (drains the collection rings), ``dagger`` (episode assembly and collection),
``baselines`` (A4 governors). On the scanned fast path, because they run inside the
brainstem tick: ``probe`` (executor probe) and ``expert`` (privileged expert).
"""
