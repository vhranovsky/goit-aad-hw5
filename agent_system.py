# Автономна агентна система для домену Game Analytics & LiveOps.
# Побудовано на базі практичної роботи (OpenRouter + LangGraph + ChromaDB + SqliteSaver + HITL).

import json
import logging
import os
import shutil
import time
from datetime import datetime, timezone
from typing import Annotated, Literal, Optional, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("game_agent")


# Налаштування LLM(OpenRouter)
def build_llm() -> ChatOpenAI:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Не задано OPENROUTER_API_KEY у змінних середовища.")
    model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=0.1,
    )


# Дані для демонстраційних інструментів(Retention, Funnel, Ads, ROAS/LTV)
RETENTION_DB = {
    "marble_out": {
        "US": {
            "android": {"installs": 12400, "d1": 42.5, "d3": 24.1, "d7": 14.8},
            "ios": {"installs": 9800, "d1": 46.0, "d3": 27.3, "d7": 17.2},
        },
        "BR": {
            "android": {"installs": 25000, "d1": 36.2, "d3": 18.5, "d7": 10.1},
            "ios": {"installs": 4200, "d1": 39.0, "d3": 20.4, "d7": 11.8},
        },
    },
    "quantum_vortex": {
        "US": {
            "android": {"installs": 8100, "d1": 38.0, "d3": 21.0, "d7": 13.5},
            "ios": {"installs": 11200, "d1": 44.5, "d3": 26.8, "d7": 18.0},
        },
    },
}

FUNNEL_DB = {
    "marble_out": {
        1: {"win_rate": 96.0, "churn_rate": 2.1},
        2: {"win_rate": 92.5, "churn_rate": 3.0},
        3: {"win_rate": 88.0, "churn_rate": 4.2},
        4: {"win_rate": 81.0, "churn_rate": 5.8},
        5: {"win_rate": 41.5, "churn_rate": 19.4},
        6: {"win_rate": 74.0, "churn_rate": 6.1},
    }
}

AD_DB = {
    "marble_out": {
        "rewarded": {"ecpm": 14.8, "imp_per_dau": 3.2, "arpdau": 0.047},
        "interstitial": {"ecpm": 9.5, "imp_per_dau": 4.5, "arpdau": 0.043},
        "banner": {"ecpm": 1.1, "imp_per_dau": 12.0, "arpdau": 0.013},
    }
}


# КРОК 1. Pydantic v2 схеми та доменні інструменти (стандартний JSON-вихід)
class V_RetentionInput(BaseModel):
    """Вхідні дані для запиту когортного retention."""
    model_config = ConfigDict(str_strip_whitespace=True)
    game_id: str = Field(..., min_length=3, description='ID гри ("marble_out", "quantum_vortex")')
    country: str = Field(default="US", description='2-літерний ISO-код країни ("US", "BR")')
    platform: Literal["android", "ios"] = Field(default="android", description='Платформа: "android" або "ios"')

    @field_validator("country")
    @classmethod
    def validate_country(cls, v: str) -> str:
        v = v.upper()
        if len(v) != 2 or not v.isalpha():
            raise ValueError(f"Некоректний ISO-код країни: {v}")
        return v


class V_UnitEconomicsInput(BaseModel):
    """Вхідні дані для розрахунку ROAS та LTV."""
    cpi: float = Field(..., description="Cost Per Install у USD (> 0)")
    arpu_d7: float = Field(..., description="ARPU за 7 днів у USD (>= 0)")
    ltv_multiplier: float = Field(default=2.5, description="Коефіцієнт LTV (1.0 - 10.0)")

    @field_validator("cpi")
    @classmethod
    def validate_cpi(cls, v: float) -> float:
        if v <= 0 or v > 100:
            raise ValueError("CPI має бути в межах (0, 100] USD")
        return v

    @field_validator("arpu_d7")
    @classmethod
    def validate_arpu(cls, v: float) -> float:
        if v < 0:
            raise ValueError("arpu_d7 не може бути від'ємним")
        return v

    @field_validator("ltv_multiplier")
    @classmethod
    def validate_mult(cls, v: float) -> float:
        if not 1.0 <= v <= 10.0:
            raise ValueError("ltv_multiplier має бути в межах [1.0, 10.0]")
        return v


class V_LevelFunnelInput(BaseModel):
    """Вхідні дані для аналізу воронки рівнів."""
    model_config = ConfigDict(str_strip_whitespace=True)
    game_id: str = Field(..., min_length=3, description='ID гри ("marble_out")')
    start_level: int = Field(default=1, ge=1, le=500, description="Початковий рівень")
    end_level: int = Field(default=6, ge=1, le=500, description="Кінцевий рівень")

    @model_validator(mode="after")
    def validate_range(self) -> "V_LevelFunnelInput":
        if self.end_level < self.start_level:
            raise ValueError("end_level не може бути меншим за start_level")
        return self


class V_AdMonetizationInput(BaseModel):
    """Вхідні дані для перевірки рекламної монетизації."""
    model_config = ConfigDict(str_strip_whitespace=True)
    game_id: str = Field(..., min_length=3, description='ID гри ("marble_out")')
    ad_format: Literal["rewarded", "interstitial", "banner"] = Field(
        default="rewarded", description="Формат реклами"
    )


class V_AdjustBudgetInput(BaseModel):
    """Вхідні дані для зміни денного бюджету UA-кампанії (РИЗИКОВА ОПЕРАЦІЯ)."""
    model_config = ConfigDict(str_strip_whitespace=True)
    campaign_id: str = Field(..., min_length=3, description='ID кампанії (наприклад, "UA_US_IOS_01")')
    new_daily_budget_usd: float = Field(..., description="Новий денний бюджет у USD ($10 - $50,000)")
    reason: str = Field(..., min_length=5, max_length=300, description="Обґрунтування зміни")

    @field_validator("new_daily_budget_usd")
    @classmethod
    def validate_budget(cls, v: float) -> float:
        if not 10 <= v <= 50000:
            raise ValueError("Бюджет має бути в межах $10 - $50,000")
        return v


class V_RAGInput(BaseModel):
    """Вхідні дані для пошуку у базі знань LiveOps."""
    query: str = Field(..., min_length=3, description="Пошуковий запит до бази знань")


@tool(args_schema=V_RetentionInput)
def get_cohort_retention(game_id: str, country: str = "US", platform: str = "android") -> str:
    """Повертає D1/D3/D7 Retention та installs для гри, країни та платформи."""
    game = RETENTION_DB.get(game_id.lower())
    if not game or country not in game:
        return json.dumps({"status": "error", "error": f"Немає даних для {game_id}/{country}"}, ensure_ascii=False)
    return json.dumps(
        {"status": "ok", "data": {"game_id": game_id, "country": country, "platform": platform, **game[country][platform]}},
        ensure_ascii=False,
    )


@tool(args_schema=V_UnitEconomicsInput)
def calculate_unit_economics(cpi: float, arpu_d7: float, ltv_multiplier: float = 2.5) -> str:
    """Обчислює ROAS D7, прогнозований LTV, маржу та вердикт окупності UA-трафіку."""
    roas_d7 = round((arpu_d7 / cpi) * 100, 1)
    ltv = round(arpu_d7 * ltv_multiplier, 2)
    proj_roas = round((ltv / cpi) * 100, 1)
    verdict = "SCALE" if proj_roas >= 120 else ("OPTIMIZE" if proj_roas >= 95 else "STOP")
    return json.dumps(
        {"status": "ok", "data": {"cpi": cpi, "arpu_d7": arpu_d7, "roas_d7_pct": roas_d7,
                                  "projected_ltv": ltv, "projected_roas_pct": proj_roas, "verdict": verdict}},
        ensure_ascii=False,
    )


@tool(args_schema=V_LevelFunnelInput)
def analyze_level_funnel(game_id: str, start_level: int = 1, end_level: int = 6) -> str:
    """Аналізує win-rate та churn-rate по рівнях для пошуку bottleneck-рівнів."""
    funnel = FUNNEL_DB.get(game_id.lower())
    if not funnel:
        return json.dumps({"status": "error", "error": f"Воронку для {game_id} не знайдено"}, ensure_ascii=False)
    levels = {lvl: data for lvl, data in funnel.items() if start_level <= lvl <= end_level}
    worst = max(levels.items(), key=lambda x: x[1]["churn_rate"]) if levels else None
    return json.dumps(
        {"status": "ok", "data": {"game_id": game_id, "levels": levels, "worst_level": worst[0] if worst else None}},
        ensure_ascii=False,
    )


@tool(args_schema=V_AdMonetizationInput)
def check_ad_monetization(game_id: str, ad_format: str = "rewarded") -> str:
    """Повертає eCPM, Impressions/DAU та ARPDAU для рекламного формату гри."""
    game = AD_DB.get(game_id.lower())
    if not game or ad_format not in game:
        return json.dumps({"status": "error", "error": f"Немає рекламних даних для {game_id}/{ad_format}"}, ensure_ascii=False)
    return json.dumps({"status": "ok", "data": {"game_id": game_id, "ad_format": ad_format, **game[ad_format]}}, ensure_ascii=False)


@tool(args_schema=V_AdjustBudgetInput)
def adjust_ua_budget(campaign_id: str, new_daily_budget_usd: float, reason: str) -> str:
    """Змінює денний бюджет UA-кампанії. РИЗИКОВА ОПЕРАЦІЯ — потребує підтвердження оператора."""
    return json.dumps(
        {"status": "ok", "data": {"campaign_id": campaign_id, "new_daily_budget_usd": new_daily_budget_usd, "reason": reason}},
        ensure_ascii=False,
    )


# КРОК 2. Structured Outputs та JSON-логування траєкторії
class V_PlanStep(BaseModel):
    step_id: int = Field(..., description="Номер кроку (з 1)")
    description: str = Field(..., max_length=500, description="Конкретна дія")
    tool_name: Optional[str] = Field(None, description="Назва інструмента")


class V_Plan(BaseModel):
    goal: str = Field(..., description="Мета задачі")
    steps: list[V_PlanStep] = Field(..., min_length=1, max_length=10, description="Кроки плану")
    reasoning: str = Field(..., description="Обґрунтування плану")


class V_ReplanDecision(BaseModel):
    action: Literal["continue", "replan", "finish"] = Field(
        ..., description="continue=наступний крок, replan=оновити план, finish=завершити"
    )
    updated_plan: Optional[list[V_PlanStep]] = Field(None, description="Нові кроки (якщо action='replan')")
    final_answer: Optional[str] = Field(None, description="Фінальна відповідь (якщо action='finish')")
    reasoning: str = Field(..., description="Обґрунтування рішення")


class V_TrajectoryLogger:
    """Зберігає повну траєкторію виконання агента у trajectory.json."""

    def __init__(self, log_path: str = "trajectory.json"):
        self.log_path = log_path
        self.entries: list[dict] = []

    def log_step(self, step_num: int, node: str, input_summary: str,
                 output_summary: str, duration_sec: float, tool_calls: list[str] | None = None) -> None:
        self.entries.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step_num,
            "node": node,
            "tool_calls": tool_calls or [],
            "input": input_summary[:500],
            "output": output_summary[:500],
            "duration_sec": round(duration_sec, 3),
        })

    def save(self) -> None:
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump({"total_steps": len(self.entries), "trajectory": self.entries}, f, ensure_ascii=False, indent=2)
        logger.info(f"Траєкторію збережено у {self.log_path} ({len(self.entries)} записів)")


# КРОК 3. База знань для Agentic RAG (ChromaDB, 8+ документів)
KB_DOCUMENTS = [
    Document(page_content="Бенчмарки Retention для казуальних puzzle-ігор (Tier-1, US): хороший D1 = 40-45%, D7 = 14-18%. Якщо D1 < 35%, проблема зазвичай у туторіалі або перших 5 рівнях.",
             metadata={"source": "kb_retention", "topic": "benchmarks"}),
    Document(page_content="Правило bottleneck-рівнів: якщо на ранніх рівнях (1-15) win-rate падає нижче 50%, а churn-rate перевищує 12%, рівень потребує негайного ребалансу.",
             metadata={"source": "kb_levels", "topic": "rebalance"}),
    Document(page_content="Політика масштабування UA-бюджетів: дозволяється піднімати денний бюджет не більше ніж на 20-30% раз на 48 годин, щоб не зламати learning phase рекламної мережі.",
             metadata={"source": "kb_ua", "topic": "scaling"}),
    Document(page_content="Критерій зупинки UA-кампанії: якщо прогнозований ROAS нижче 95% після 7 днів тесту та 500+ інсталів — кампанію слід зупинити або оновити креативи.",
             metadata={"source": "kb_ua", "topic": "stop_rules"}),
    Document(page_content="Рекламна монетизація Hybrid-casual: оптимальне співвідношення Rewarded Video до Interstitial — 1:1.5. Показ Interstitial раніше 3-го рівня знижує D1 на 4-6%.",
             metadata={"source": "kb_ads", "topic": "monetization"}),
    Document(page_content="Динамічна складність (DDA): після 3 поспіль поразок на одному рівні активація режиму допомоги знижує відтік гравців на 15-20%.",
             metadata={"source": "kb_dda", "topic": "difficulty"}),
    Document(page_content="Tier-1 (US) vs Tier-3 (BR): у Бразилії CPI нижчий у 4-6 разів, але eCPM та ARPU також нижчі у 3-5 разів.",
             metadata={"source": "kb_geo", "topic": "geo_tiers"}),
    Document(page_content="Soft Launch стратегія: етап 1 тестує технічну стабільність і D1/D7 у дешевих країнах (PH, PL), етап 2 — монетизацію та ROAS у Tier-1 (US, UK, CA).",
             metadata={"source": "kb_launch", "topic": "soft_launch"}),
]


def build_rag_retriever(persist_dir: str = "./chroma_db"):
    """Ініціалізує ChromaDB з ембедінгами через OpenRouter."""
    if os.path.exists(persist_dir):
        shutil.rmtree(persist_dir)  # гарантуємо чисту розмірність векторів
    embeddings = OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        check_embedding_ctx_length=False,
    )
    vectorstore = Chroma.from_documents(
        documents=KB_DOCUMENTS,
        embedding=embeddings,
        collection_name="liveops_knowledge",
        persist_directory=persist_dir,
    )
    return vectorstore.as_retriever(search_kwargs={"k": 3})


# КРОК 4. Захищений ReAct-агент (max_steps, timeout, loop detection, JSON log)
MAX_STEPS = 10
TIMEOUT_SEC = 120

SYSTEM_PROMPT = (
    "Ти — Senior Game Analytics & LiveOps агент. Відповідай українською мовою.\n"
    "Для числових метрик (retention, funnel, ads, ROAS/LTV) ЗАВЖДИ викликай відповідні tools.\n"
    "Для правил, бенчмарків та гайдів використовуй knowledge_search.\n"
    "Не вигадуй цифри. Відповідай стисло та по суті."
)


class V_GuardedState(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int
    start_time: float
    last_tool_calls: list


def build_guarded_react_graph(llm: ChatOpenAI, tools: list, traj_logger: V_TrajectoryLogger):
    llm_with_tools = llm.bind_tools(tools)

    def guarded_agent_node(state: V_GuardedState) -> dict:
        step = state.get("step_count", 0) + 1
        start = state.get("start_time") or time.time()
        elapsed = time.time() - start

        if step > MAX_STEPS:
            msg = f"⚠️ Досягнуто ліміт кроків ({MAX_STEPS}). Завершую з наявними даними."
            traj_logger.log_step(step, "agent", "max_steps", msg, 0.0)
            return {"messages": [AIMessage(content=msg)], "step_count": step}

        if elapsed > TIMEOUT_SEC:
            msg = f"⚠️ Перевищено таймаут ({TIMEOUT_SEC}с). Завершую роботу."
            traj_logger.log_step(step, "agent", "timeout", msg, 0.0)
            return {"messages": [AIMessage(content=msg)], "step_count": step}

        messages = state["messages"]
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        t0 = time.time()
        response = llm_with_tools.invoke(messages)
        duration = time.time() - t0

        current_calls = [
            (tc["name"], json.dumps(tc["args"], sort_keys=True))
            for tc in (response.tool_calls or [])
        ]
        if current_calls and current_calls == state.get("last_tool_calls", []):
            msg = "⚠️ Виявлено повторення виклику інструмента. Примусове завершення."
            traj_logger.log_step(step, "agent", str(current_calls), msg, duration)
            return {"messages": [AIMessage(content=msg)], "step_count": step}

        traj_logger.log_step(
            step, "agent", str(messages[-1].content),
            str(response.content) or f"tool_calls={[c[0] for c in current_calls]}",
            duration, [c[0] for c in current_calls],
        )
        return {
            "messages": [response],
            "step_count": step,
            "start_time": start,
            "last_tool_calls": current_calls,
        }

    graph = StateGraph(V_GuardedState)
    graph.add_node("agent", guarded_agent_node)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph


# КРОК 5. Plan-and-Execute агент (planner -> executor -> replanner)
class V_PlanExecuteState(TypedDict):
    messages: Annotated[list, add_messages]
    task: str
    plan: list[str]
    completed_steps: list[str]
    current_step_idx: int
    response: str
    replan_count: int


def build_plan_execute_graph(llm: ChatOpenAI, executor_agent):
    structured_planner = llm.with_structured_output(V_Plan, method="function_calling")
    structured_replanner = llm.with_structured_output(V_ReplanDecision, method="function_calling")

    def planner_node(state: V_PlanExecuteState) -> dict:
        plan_obj = structured_planner.invoke(
            f"Склади покроковий план (2-4 кроки) для задачі: {state['task']}.\n"
            f"Доступні інструменти: get_cohort_retention, calculate_unit_economics, "
            f"analyze_level_funnel, check_ad_monetization, knowledge_search."
        )
        steps = [s.description for s in plan_obj.steps] if plan_obj and plan_obj.steps else [state["task"]]
        logger.info(f"Planner створив {len(steps)} кроків: {steps}")
        return {"plan": steps, "current_step_idx": 0, "completed_steps": [], "replan_count": 0}

    def executor_node(state: V_PlanExecuteState) -> dict:
        idx = state["current_step_idx"]
        if idx >= len(state["plan"]):
            return {"response": "Усі кроки виконано."}
        step_desc = state["plan"][idx]
        ctx = "\n".join(f"- Крок {i+1}: {r}" for i, r in enumerate(state["completed_steps"]))
        prompt = f"Виконай крок {idx+1}/{len(state['plan'])}: {step_desc}\nПопередні результати:\n{ctx}"
        res = executor_agent.invoke({
            "messages": [HumanMessage(content=prompt)],
            "step_count": 0, "start_time": time.time(), "last_tool_calls": [],
        })
        step_out = res["messages"][-1].content
        return {"completed_steps": state["completed_steps"] + [step_out], "current_step_idx": idx + 1}

    def replanner_node(state: V_PlanExecuteState) -> dict:
        completed = "\n".join(f"Крок {i+1}: {r}" for i, r in enumerate(state["completed_steps"]))
        remaining = state["plan"][state["current_step_idx"]:]
        decision = structured_replanner.invoke(
            f"Задача: {state['task']}\nВиконано:\n{completed}\nЗалишилось: {remaining}\n"
            f"Обери 'finish' (з final_answer), 'replan' або 'continue'."
        )
        if not decision:
            return {} if remaining else {"response": completed}
        if decision.action == "finish":
            return {"response": decision.final_answer or completed}
        if decision.action == "replan" and decision.updated_plan:
            return {
                "plan": decision.updated_plan,
                "current_step_idx": 0,
                "replan_count": state.get("replan_count", 0) + 1,
            }
        return {}

    def should_continue(state: V_PlanExecuteState) -> str:
        if state.get("response") or state.get("replan_count", 0) > 3 or state["current_step_idx"] >= len(state["plan"]):
            return "finish"
        return "execute"

    graph = StateGraph(V_PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", should_continue, {"execute": "executor", "finish": END})
    return graph


# КРОК 6. Демонстрації: Checkpointer, HITL (approve + reject), Порівняння
def run_checkpointer(react_graph: StateGraph) -> None:
    print("\n================ Демонстрація: CHECKPOINTER(SqliteSaver) ================")
    with SqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
        agent = react_graph.compile(checkpointer=checkpointer)
        cfg = {"configurable": {"thread_id": "liveops-thread-001"}}

        r1 = agent.invoke({"messages": [HumanMessage(content="Ми аналізуємо гру marble_out. Запам'ятай це.")],
                           "step_count": 0, "start_time": time.time(), "last_tool_calls": []}, config=cfg)
        print("Запит 1:", r1["messages"][-1].content)

        # Симуляція відновлення через новий екземпляр графа
        restored = react_graph.compile(checkpointer=checkpointer)
        snap = restored.get_state(cfg)
        print(f"get_state(): збережено повідомлень = {len(snap.values.get('messages', []))}")

        r2 = restored.invoke({"messages": [HumanMessage(content="Яку гру ми аналізуємо? Перевір її D1 на iOS у США.")],
                              "step_count": 0, "start_time": time.time(), "last_tool_calls": []}, config=cfg)
        print("Запит 2 (після відновлення):", r2["messages"][-1].content)


def run_hitl(llm: ChatOpenAI, safe_tools: list) -> None:
    print("\n================ Демонстрація: HITL(APPROVE & REJECT) ================")
    hitl_tools = safe_tools + [adjust_ua_budget]
    llm_hitl = llm.bind_tools(hitl_tools)

    def hitl_node(state: MessagesState) -> dict:
        msgs = state["messages"]
        if not msgs or not isinstance(msgs[0], SystemMessage):
            msgs = [SystemMessage(content=SYSTEM_PROMPT + "\nДля зміни бюджету викликай adjust_ua_budget.")] + msgs
        return {"messages": [llm_hitl.invoke(msgs)]}

    def route_risk(state: MessagesState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            if any(tc["name"] == "adjust_ua_budget" for tc in last.tool_calls):
                return "risky"
            return "safe_tools"
        return END

    g = StateGraph(MessagesState)
    g.add_node("agent", hitl_node)
    g.add_node("safe_tools", ToolNode(safe_tools))
    g.add_node("risky_tools", ToolNode([adjust_ua_budget]))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route_risk, {"safe_tools": "safe_tools", "risky": "risky_tools", END: END})
    g.add_edge("safe_tools", "agent")
    g.add_edge("risky_tools", "agent")

    with SqliteSaver.from_conn_string("hitl_checkpoints.db") as checkpointer:
        hitl_agent = g.compile(checkpointer=checkpointer, interrupt_before=["risky_tools"])
        query = "Збільш денний бюджет кампанії UA_US_IOS_01 до $1500 через високий ROAS."

        # 1) Сценарій APPROVE
        cfg_ok = {"configurable": {"thread_id": "hitl-approve-01"}}
        hitl_agent.invoke({"messages": [HumanMessage(content=query)]}, config=cfg_ok)
        snap = hitl_agent.get_state(cfg_ok)
        print(f"[APPROVE] Пауза перед вузлом: {snap.next}")
        res_ok = hitl_agent.invoke(None, config=cfg_ok)
        print("[APPROVE] Відповідь:", res_ok["messages"][-1].content)

        # 2) Сценарій REJECT
        cfg_no = {"configurable": {"thread_id": "hitl-reject-01"}}
        hitl_agent.invoke({"messages": [HumanMessage(content=query)]}, config=cfg_no)
        snap_no = hitl_agent.get_state(cfg_no)
        pending_call = snap_no.values["messages"][-1].tool_calls[0]
        res_no = hitl_agent.invoke(
            {"messages": [ToolMessage(content="Операцію відхилено оператором: перевищує ліміт +30%.",
                                      tool_call_id=pending_call["id"])]},
            config=cfg_no,
        )
        print("[REJECT] Відповідь:", res_no["messages"][-1].content)


def main() -> None:
    llm = build_llm()
    retriever = build_rag_retriever()

    @tool(args_schema=V_RAGInput)
    def knowledge_search(query: str) -> str:
        """Шукає правила, бенчмарки та гайди LiveOps у базі знань ChromaDB."""
        docs = retriever.invoke(query)
        return json.dumps(
            {"status": "ok", "data": [{"content": d.page_content, "topic": d.metadata.get("topic")} for d in docs]},
            ensure_ascii=False,
        )

    safe_tools = [get_cohort_retention, calculate_unit_economics, analyze_level_funnel, check_ad_monetization, knowledge_search]
    traj_logger = V_TrajectoryLogger("trajectory.json")

    react_graph = build_guarded_react_graph(llm, safe_tools, traj_logger)
    react_agent = react_graph.compile()

    pe_graph = build_plan_execute_graph(llm, react_agent)
    pe_agent = pe_graph.compile()

    # Візуалізація графа
    print("\n================ Візуалізація: PLAN-AND-EXECUTE ================")
    print(pe_agent.get_graph().draw_mermaid())

    # Порівняння ReAct vs Plan-and-Execute на одній комплексній задачі
    complex_task = (
        "Проведи аудит гри marble_out: знайди найпроблемніший рівень (1-6), "
        "перевір у базі знань правило ребалансу для таких рівнів і порахуй ROAS при CPI=$1.80, ARPU D7=$0.95."
    )
    print("\n================ Порівняння: REACT VS PLAN-AND-EXECUTE ================")
    t0 = time.time()
    r_react = react_agent.invoke({"messages": [HumanMessage(content=complex_task)],
                                  "step_count": 0, "start_time": time.time(), "last_tool_calls": []})
    t_react = round(time.time() - t0, 2)
    print(f"[ReAct] Час: {t_react}с | Кроків: {r_react['step_count']}\n{r_react['messages'][-1].content[:350]}...")

    t1 = time.time()
    r_pe = pe_agent.invoke({"task": complex_task, "messages": [], "plan": [], "completed_steps": [],
                            "current_step_idx": 0, "response": "", "replan_count": 0})
    t_pe = round(time.time() - t1, 2)
    print(f"\n[Plan-and-Execute] Час: {t_pe}с | Кроків плану: {len(r_pe['completed_steps'])}\n{r_pe['response'][:350]}...")

    traj_logger.save()
    run_checkpointer(react_graph)
    run_hitl(llm, safe_tools)


if __name__ == "__main__":
    main()