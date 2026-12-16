import json
import time
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from agent_system import (
    V_RetentionInput,
    V_UnitEconomicsInput,
    V_LevelFunnelInput,
    V_AdMonetizationInput,
    V_AdjustBudgetInput,
    get_cohort_retention,
    calculate_unit_economics,
    analyze_level_funnel,
    check_ad_monetization,
    adjust_ua_budget,
    build_guarded_react_graph,
    V_TrajectoryLogger,
)


class TestPydanticSchemas:
    def test_retention_valid(self):
        inp = V_RetentionInput(game_id="marble_out", country="us", platform="ios")
        assert inp.country == "US"

    def test_retention_invalid_country(self):
        with pytest.raises(Exception):
            V_RetentionInput(game_id="marble_out", country="USA")

    def test_unit_economics_negative_cpi(self):
        with pytest.raises(Exception):
            V_UnitEconomicsInput(cpi=-1.5, arpu_d7=0.5)

    def test_level_funnel_invalid_range(self):
        with pytest.raises(Exception):
            V_LevelFunnelInput(game_id="marble_out", start_level=10, end_level=2)

    def test_budget_out_of_bounds(self):
        with pytest.raises(Exception):
            V_AdjustBudgetInput(campaign_id="UA_1", new_daily_budget_usd=999999, reason="scale")

    def test_ad_format_invalid(self):
        with pytest.raises(Exception):
            V_AdMonetizationInput(game_id="marble_out", ad_format="popup")


class TestToolsExecution:
    def test_get_cohort_retention_ok(self):
        res = json.loads(get_cohort_retention.invoke({"game_id": "marble_out", "country": "US", "platform": "ios"}))
        assert res["status"] == "ok"
        assert res["data"]["d1"] == 46.0

    def test_calculate_unit_economics_scale(self):
        res = json.loads(calculate_unit_economics.invoke({"cpi": 1.5, "arpu_d7": 0.9, "ltv_multiplier": 2.5}))
        assert res["status"] == "ok"
        assert res["data"]["verdict"] == "SCALE"

    def test_analyze_level_funnel_bottleneck(self):
        res = json.loads(analyze_level_funnel.invoke({"game_id": "marble_out", "start_level": 1, "end_level": 6}))
        assert res["status"] == "ok"
        assert res["data"]["worst_level"] == 5

    def test_check_ad_monetization_ok(self):
        res = json.loads(check_ad_monetization.invoke({"game_id": "marble_out", "ad_format": "rewarded"}))
        assert res["status"] == "ok"
        assert res["data"]["ecpm"] == 14.8

    def test_adjust_ua_budget_ok(self):
        res = json.loads(adjust_ua_budget.invoke({"campaign_id": "UA_1", "new_daily_budget_usd": 500, "reason": "Good ROAS"}))
        assert res["status"] == "ok"


class TestBasicReActCycle:
    def test_react_tool_call_and_finish(self, tmp_path):
        """Базовий тест ReAct-циклу (agent -> tools -> agent -> END) із мок-LLM."""
        class FakeLLM:
            def __init__(self):
                self.calls = 0

            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[{"name": "calculate_unit_economics", "args": {"cpi": 2.0, "arpu_d7": 1.0}, "id": "call_1"}],
                    )
                return AIMessage(content="ROAS D7 = 50%, вердикт SCALE.")

        log_file = tmp_path / "traj.json"
        graph = build_guarded_react_graph(FakeLLM(), [calculate_unit_economics], V_TrajectoryLogger(str(log_file)))
        app = graph.compile()
        res = app.invoke({"messages": [HumanMessage(content="Порахуй ROAS")], "step_count": 0, "start_time": time.time(), "last_tool_calls": []})

        assert res["step_count"] == 2
        assert "SCALE" in res["messages"][-1].content