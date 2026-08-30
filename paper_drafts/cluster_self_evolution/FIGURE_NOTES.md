# Cluster-Guided EvolveMem Framework Figure

## Visual grammar

- Blue: components and behavior reused from the original EvolveMem system, including the high-value TODO checklist, triggered cookbook recipes, configuration action space, attempt-history constraints, and keep-best execution.
- Teal: cluster self-evolution components introduced by this work.
- Orange: the selective override decision and its action path.
- Dashed teal loop: feedback that becomes available only after execution and can update future cluster experience.

## Claim boundary

The cluster layer does not replace the native EvolveMem diagnosis or candidate-generation policy. Native TODO order, recipe triggers, expected lift, prerequisites, prior attempts, and step-cap rules form a static mechanism-driven priority prior. Historical cluster-conditioned effects provide a reliability-shrunk residual adjustment to that prior. The unified selector ranks only candidates produced by the original TODO and cookbook machinery. The framework visualizes the proposed mechanism, not a claim that the current router outperforms the matched Global baseline. Oracle response clusters and query-level action upper bounds are analysis-only and must not be described as deployable inputs.

## Editable source

The SVG is the canonical editable source. The PNG is a review/export preview, and the PDF is the paper inclusion artifact.
