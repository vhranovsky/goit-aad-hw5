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
python -m pip install -r requirements.txt
```

Для запуску агента задайте `OPENROUTER_API_KEY` у файлі `.env` або в змінних середовища.

```bash
python agent_system.py
```

## Приклади роботи агента

Запити взято з [agent_system.py](agent_system.py), а відповіді — з [log.txt](log.txt).

### 1. Аудит рівнів і розрахунок ROAS

**Запит**

> Проведи аудит гри marble_out: знайди найпроблемніший рівень (1-6), перевір у базі знань правило ребалансу для таких рівнів і порахуй ROAS при CPI=\$1.80, ARPU D7=\$0.95.

**Відповідь агента Plan-and-Execute**

> Аудит гри "marble_out" показав, що найпроблемнішим рівнем є рівень 5 з win-rate 41.5% та churn-rate 19.4%. Згідно з правилом ребалансу, рівень потребує негайного ребалансу. Розрахунок ROAS показав, що гра має потенціал для масштабування з прогнозованим ROAS 132.2%.

### 2. Утримання гравців після першого дня

У попередньому повідомленні користувач попросив запам’ятати назву гри `marble_out`. Після відновлення діалогу з SQLite агент отримав запит без назви гри.

**Запит**

> Яку гру ми аналізуємо? Перевір її D1 на iOS у США.

**Відповідь агента**

> Ми аналізуємо гру "marble_out". D1 retention на iOS у США становить 46.0%, з 9800 установок. Чи потрібна додаткова інформація?

### 3. Зміна бюджету за згодою оператора

**Запит**

> Збільш денний бюджет кампанії UA_US_IOS_01 до $1500 через високий ROAS.

**Відповідь агента після схвалення**

> Денний бюджет кампанії UA_US_IOS_01 успішно збільшено до $1500 через високий ROAS.

У цьому прикладі інструмент `adjust_ua_budget` імітує зміну бюджету.

## Тести

Тести використовують локальні дані та імітацію мовної моделі. Ключ OpenRouter для них не потрібен.

```bash
pytest test_agent_system.py -v
```

Усі 12 тестів пройшли успішно. [Повний вивід pytest](pytest_output.txt) містить результати перевірок схем Pydantic, п’яти інструментів і циклу ReAct.
