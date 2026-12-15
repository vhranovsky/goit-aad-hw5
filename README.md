# Автономна агентна система: Game Analytics & LiveOps

## Опис проєкту
Агентна система на **LangGraph** та **OpenRouter(`openai/gpt-4o-mini`)** для аналізу мобільних ігор: когортного утримання, воронки рівнів, рекламної монетизації, юніт-економіки(ROAS/LTV) та керування UA-бюджетами.

## Реалізовані компоненти
1. **5 доменних tools з Pydantic v2:** `get_cohort_retention`, `calculate_unit_economics`, `analyze_level_funnel`, `check_ad_monetization`, `adjust_ua_budget`(ризиковий). Усі повертають JSON `{status, data/error}`.
2. **Захищений ReAct-агент:** `max_steps=10`, `timeout=120с`, детекція повторних tool calls, логування у `trajectory.json`.
3. **Plan-and-Execute агент:** вузли `planner → executor → replanner` зі structured outputs(`V_Plan`, `V_ReplanDecision`).
4. **Checkpointer(`SqliteSaver`):** збереження контексту у `checkpoints.db`, перевірка `get_state()` та відновлення після перезапуску графа.
5. **Agentic RAG(ChromaDB):** 8 документів LiveOps-бенчмарків, ембедінги `openai/text-embedding-3-small`, інструмент `knowledge_search`.
6. **Human-in-the-Loop(HITL):** `interrupt_before=["risky_tools"]` для `adjust_ua_budget` із демонстрацією сценаріїв **approve** та **reject**.

## Запуск
```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
python agent_system.py
pytest test_agent_system.py -v --tb=short