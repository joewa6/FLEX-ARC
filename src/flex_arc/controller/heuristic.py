from __future__ import annotations

from flex_arc.controller.types import ControllerAction, ControllerState


class HeuristicController:
    def decide(self, state: ControllerState) -> ControllerAction:
        if not state.consistency_failures:
            return ControllerAction.STOP_AND_COMMIT
        if state.parse_uncertainty > 0.35 and "switch_parse" not in state.revision_history:
            return ControllerAction.SWITCH_PARSE
        if state.schema_scores and max(state.schema_scores) < 0.25:
            return ControllerAction.SWITCH_SCHEMA
        if any("operator" in failure for failure in state.consistency_failures):
            return ControllerAction.PATCH_OPERATOR
        if any("params" in failure for failure in state.consistency_failures):
            return ControllerAction.RETUNE_PARAMS
        if state.trace_retrieval_scores:
            return ControllerAction.SPLICE_TRACE
        return ControllerAction.CONTINUE_SEARCH

