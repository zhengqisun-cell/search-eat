# Problem Statement Revision Plan

Date: 2026-08-28

## Purpose

Compress the Problem Statement into a short task formulation that can be read at a glance, while preserving the information boundary, the action and safety constraints, the optimization objective, and the notation required by the Method section.

## Planned Structure

1. Define the retrieval task, the initially unknown cluttered environment, and the minimum physical assumptions.
2. Define the target specification, observation history, object-level map, volumetric map, and online information boundary.
3. Define the feedback action choices, admissibility constraints, success and safe-failure conditions, and cost objective.
4. End with one concise formal statement of the problem to be solved.

## Content Retained

- The uniquely specified target and its natural-language name with coarse three-dimensional size bounds.
- Wrist-mounted RGB-D observations, robot state, calibration, and observation history as the online information source.
- Object-level and volumetric scene maps, including free, occupied, and unobserved space.
- View, push, and grasp actions; grasp actions include blocker relocation and target retrieval.
- Reachability, joint-limit, clearance, collision, and limited-disturbance constraints.
- Stable target lifting, safe failure, and the weighted action-count and online-planning-time objective.

## Details Assigned to Method

- Construction and update rules for the scene maps and belief state.
- Reobservation and replanning after a physical scene change.
- Target-evidence thresholds, next-best-view scoring, blocker selection, and grasp proposal generation.
- Stage transitions and temporal-logic supervision.

## Notation Contract with Method

The revised text must continue to define (p_T), (H_t), (b_t), \(\mathcal{A}_{\mathrm{view}}\), \(\mathcal{A}_{\mathrm{push}}\), \(\mathcal{A}_{\mathrm{grasp}}\), and \(\mathcal{A}_{\mathrm{adm}}(b_t)\), because Method currently uses these symbols.

## Files and Rollback

- Active file: `problem_statement.tex`
- Unmodified archive: `archive/problem_statement_2026-08-28_pre_compaction.tex`
- Rollback: replace the active file with the archived copy.

## Verification

- [x] The active source is materially shorter than the archived version.
- [x] Every symbol referenced by Method remains defined.
- [x] The section contains no Method-level execution details.
- [x] A standalone two-column LaTeX syntax check succeeds.
- [x] Repository whitespace checks succeed.
