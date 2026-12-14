# КРОК 1 (продовження). Імпорти та налаштування
import os, json, time, logging
from datetime import datetime, timezone
from typing import Annotated, Literal, TypedDict, Optional
from operator import add as op_add

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import (
    HumanMessage, AIMessage, SystemMessage, ToolMessage
)
from langchain_core.tools import tool, StructuredTool

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_openai import ChatOpenAI

from langchain_chroma import Chroma

import numexpr as ne
import sqlite3

# Налаштування логування
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("agent")

# Створюємо LLM.
def build_llm():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Не задано OPENROUTER_API_KEY у змінних середовища.")
    model_name = os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    return ChatOpenAI(model=model_name, api_key=api_key, base_url="https://openrouter.ai/api/v1", temperature=0.1)

# КРОК 2. Pydantic-схеми для інструментів
 
# ── Схема: калькулятор ──
class V_CalcInput(BaseModel):
    """Вхідні дані для калькулятора."""
    expression: str = Field(
        ..., description="Математичний вираз (числа, +, -, *, /, дужки, степені)",
        min_length=1, max_length=200
    )
 
    @field_validator("expression")
    @classmethod
    def validate_expression(cls, v: str) -> str:
        allowed = set("0123456789+-*/().eE^ ,")
        if not all(ch in allowed for ch in v):
            raise ValueError(f"Неприпустимі символи у виразі: {v}")
        return v.strip()
 
 
# ── Схема: пошук у Wikipedia ──
class V_WikiInput(BaseModel):
    """Вхідні дані для пошуку в Wikipedia."""
    query: str = Field(..., description="Пошуковий запит", min_length=2, max_length=300)
    lang: str = Field(default="uk", description="Код мови (uk, en)")
 
    @field_validator("lang")
    @classmethod
    def validate_lang(cls, v: str) -> str:
        if v not in ("uk", "en", "de", "fr", "es"):
            raise ValueError(f"Непідтримувана мова: {v}")
        return v
 
 
# ── Схема: HTTP-запит ──
class V_HttpInput(BaseModel):
    """Вхідні дані для HTTP GET-запиту."""
    url: str = Field(..., description="URL для GET-запиту")
    timeout_sec: int = Field(default=10, ge=1, le=30, description="Таймаут у секундах")
 
    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("URL повинен починатися з http:// або https://")
        return v
 
 
# ── Схема: файлові операції (ризиковий інструмент) ──
class V_FileWriteInput(BaseModel):
    """Вхідні дані для запису у файл (ризикова операція)."""
    path: str = Field(..., description="Шлях до файлу")
    content: str = Field(..., description="Вміст для запису", max_length=10000)
 
    @field_validator("path")
    @classmethod
    def validate_path(cls, v: str) -> str:
        # Захист від виходу за межі робочої директорії
        if ".." in v or v.startswith("/"):
            raise ValueError("Шлях не повинен містити '..' або починатися з '/'")
        return v
 
 
# ── Схема: поточна дата/час ──
class V_DateTimeInput(BaseModel):
    """Вхідні дані для отримання поточної дати/часу."""
    format: str = Field(
        default="datetime",
        description="Формат: 'date', 'time', 'datetime', 'day', 'iso'"
    )
 
    @field_validator("format")
    @classmethod
    def validate_format(cls, v: str) -> str:
        valid = {"date", "time", "datetime", "day", "iso"}
        if v not in valid:
            raise ValueError(f"Формат '{v}' не підтримується. Допустимі: {valid}")
        return v
 
print("✅ Pydantic-схеми V_CalcInput, V_WikiInput, V_HttpInput, V_FileWriteInput, V_DateTimeInput визначено.")

# КРОК 2 (продовження). Реалізація інструментів
@tool(args_schema=V_CalcInput)
def calculator(expression: str) -> str:
    """Обчислює математичний вираз. Використовуй для арифметики, дужок, степенів."""
    try:
        result = ne.evaluate(expression)
        val = result.item() if hasattr(result, "item") else result
        return json.dumps({"status": "ok", "expression": expression, "result": val})
    except Exception as e:
        return json.dumps({"status": "error", "expression": expression, "error": str(e)})
 
 
@tool(args_schema=V_DateTimeInput)
def current_datetime(format: str = "datetime") -> str:
    """Повертає поточну дату, час або день тижня у вказаному форматі."""
    now = datetime.now()
    days_ua = {0: "Понеділок", 1: "Вівторок", 2: "Середа", 3: "Четвер",
               4: "П'ятниця", 5: "Субота", 6: "Неділя"}
    mapping = {
        "date": now.strftime("%d.%m.%Y"),
        "time": now.strftime("%H:%M:%S"),
        "datetime": now.strftime("%d.%m.%Y %H:%M:%S"),
        "day": days_ua.get(now.weekday(), "?"),
        "iso": now.isoformat(),
    }
    return json.dumps({"status": "ok", "format": format, "value": mapping.get(format, mapping["datetime"])})
 
 
@tool(args_schema=V_WikiInput)
def wikipedia_search(query: str, lang: str = "uk") -> str:
    """Шукає стислу інформацію у Wikipedia. Використовуй для фактів, біографій, визначень."""
    from langchain_community.utilities import WikipediaAPIWrapper
    wiki = WikipediaAPIWrapper(lang=lang, top_k_results=1, doc_content_chars_max=1000)
    try:
        result = wiki.run(query)
        return json.dumps({"status": "ok", "query": query, "summary": result[:1000]})
    except Exception as e:
        return json.dumps({"status": "error", "query": query, "error": str(e)})
 
 
@tool(args_schema=V_HttpInput)
def http_get(url: str, timeout_sec: int = 10) -> str:
    """Виконує HTTP GET-запит. Використовуй для отримання даних з публічних API."""
    import urllib.request
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AgentBot/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = resp.read(2000).decode("utf-8", errors="replace")
            return json.dumps({"status": "ok", "url": url, "code": resp.status, "body": data[:1500]})
    except Exception as e:
        return json.dumps({"status": "error", "url": url, "error": str(e)})
 
 
@tool(args_schema=V_FileWriteInput)
def file_write(path: str, content: str) -> str:
    """Записує вміст у файл. РИЗИКОВА ОПЕРАЦІЯ — потребує підтвердження оператора."""
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return json.dumps({"status": "ok", "path": path, "bytes_written": len(content.encode("utf-8"))})
    except Exception as e:
        return json.dumps({"status": "error", "path": path, "error": str(e)})


def agent_node(state: MessagesState) -> dict:
        """Вузол агента: викликає LLM із контекстом повідомлень."""
        messages = state["messages"]
        # Додаємо системний промпт, якщо його ще немає
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}


# КРОК 4. Structured outputs та логування траєкторії
# ── Structured output для планування ──
class V_PlanStep(BaseModel):
    """Один крок плану."""
    step_id: int = Field(..., description="Номер кроку (починаючи з 1)")
    description: str = Field(..., description="Опис дії", max_length=500)
    tool_name: Optional[str] = Field(None, description="Назва інструмента, якщо потрібен")

class V_Plan(BaseModel):
    """Структурований план виконання задачі."""
    goal: str = Field(..., description="Мета задачі")
    steps: list[V_PlanStep] = Field(..., description="Список кроків", min_length=1, max_length=15)
    reasoning: str = Field(..., description="Обґрунтування плану")

# ── JSON-логування траєкторії ──
class V_TrajectoryLogger:
    """Зберігає повну траєкторію виконання агента у JSON."""

    def __init__(self, log_path: str = "trajectory.json"):
        self.log_path = log_path
        self.entries = []

    def log_step(self, step_num: int, node: str, input_summary: str,
                 output_summary: str, duration_sec: float, tool_name: str = None):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "step": step_num,
            "node": node,
            "tool": tool_name,
            "input": input_summary[:500],
            "output": output_summary[:500],
            "duration_sec": round(duration_sec, 3),
        }
        self.entries.append(entry)
        logger.info(f"Step {step_num} | {node} | {duration_sec:.2f}s | tool={tool_name}")

    def save(self):
        with open(self.log_path, "w", encoding="utf-8") as f:
            json.dump(self.entries, f, ensure_ascii=False, indent=2)
        logger.info(f"Траєкторію збережено у {self.log_path} ({len(self.entries)} записів)")

    def summary(self) -> dict:
        total_time = sum(e["duration_sec"] for e in self.entries)
        tools_used = [e["tool"] for e in self.entries if e["tool"]]
        return {
            "total_steps": len(self.entries),
            "total_time_sec": round(total_time, 3),
            "tools_used": tools_used,
            "unique_tools": list(set(tools_used)),
        }

# КРОК 5. Захисні механізми: max_steps, timeout, детекція повторів
MAX_STEPS = 10
TIMEOUT_SEC = 120  # загальний таймаут на весь цикл

class V_GuardedState(TypedDict):
    messages: Annotated[list, add_messages]
    step_count: int
    start_time: float
    trajectory: list      # JSON-траєкторія
    last_tool_calls: list  # для детекції повторів
 
 
def guarded_agent_node(state: V_GuardedState) -> dict:
    """Агент із захистом від зациклення та перевищення часу."""
    step = state.get("step_count", 0) + 1
    start = state.get("start_time", time.time())
    elapsed = time.time() - start
 
    # Перевірка ліміту кроків
    if step > MAX_STEPS:
        logger.warning(f"Досягнуто ліміт кроків ({MAX_STEPS})")
        return {
            "messages": [AIMessage(content=f"⚠️ Досягнуто ліміт у {MAX_STEPS} кроків. "
                                           f"Надаю найкращу відповідь на основі зібраних даних.")],
            "step_count": step,
        }
 
    # Перевірка таймауту
    if elapsed > TIMEOUT_SEC:
        logger.warning(f"Перевищено таймаут ({TIMEOUT_SEC}с, пройшло {elapsed:.1f}с)")
        return {
            "messages": [AIMessage(content=f"⚠️ Перевищено таймаут ({TIMEOUT_SEC}с). "
                                           f"Завершую з наявними результатами.")],
            "step_count": step,
        }
 
    # Виклик LLM
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    t0 = time.time()
    response = llm_with_tools.invoke(messages)
    duration = time.time() - t0
 
    # Детекція повторів
    current_calls = []
    if response.tool_calls:
        current_calls = [(tc["name"], json.dumps(tc["args"], sort_keys=True))
                         for tc in response.tool_calls]
    prev_calls = state.get("last_tool_calls", [])
    if current_calls and current_calls == prev_calls:
        logger.warning("Виявлено повторний виклик інструмента — примусове завершення")
        return {
            "messages": [AIMessage(content="⚠️ Виявлено повторення дій. Завершую цикл.")],
            "step_count": step,
        }
 
    # Логування
    traj = state.get("trajectory", [])
    traj.append({
        "step": step, "node": "agent", "duration_sec": round(duration, 3),
        "tool_calls": [tc["name"] for tc in (response.tool_calls or [])],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })
 
    return {
        "messages": [response],
        "step_count": step,
        "start_time": start if step > 1 else time.time(),
        "trajectory": traj,
        "last_tool_calls": current_calls,
    }


# КРОК 6. Plan-and-Execute агент 
# ── Стан Plan-and-Execute ──
class V_PlanExecuteState(TypedDict):
    messages: Annotated[list, add_messages]
    task: str                    # вхідне завдання
    plan: list[str]              # поточний план (список описів кроків)
    completed_steps: list[str]   # результати виконаних кроків
    current_step_idx: int        # індекс поточного кроку
    response: str                # фінальна відповідь
    replan_count: int            # лічильник переплановувань
 
 
# ── Structured output для replanner ──
class V_ReplanDecision(BaseModel):
    """Рішення replanner-а."""
    action: Literal["continue", "replan", "finish"] = Field(
        ..., description="continue=виконувати наступний крок, replan=переплановувати, finish=завершити"
    )
    updated_plan: Optional[list[str]] = Field(None, description="Новий план (якщо action='replan')")
    final_answer: Optional[str] = Field(None, description="Фінальна відповідь (якщо action='finish')")
    reasoning: str = Field(..., description="Обґрунтування рішення")


# КРОК 6 (продовження). Вузли Plan-and-Execute
def planner_node(state: V_PlanExecuteState) -> dict:
    """Генерує план для задачі."""
    task = state["task"]
    structured_planner = llm.with_structured_output(V_Plan, method="function_calling")

    # Retry-логіка: Gemini іноді повертає None
    plan_obj = None
    for attempt in range(3):
        plan_obj = structured_planner.invoke(
            f"Склади покроковий план для виконання задачі: {task}. "
            f"Кожен крок має бути конкретною дією, яку можна виконати за допомогою "
            f"інструментів: calculator, current_datetime, wikipedia_search, http_get."
        )
        if plan_obj is not None and plan_obj.steps:
            break
        logger.warning(f"Planner: спроба {attempt+1}/3 — отримано порожню відповідь, повтор...")

    if plan_obj is None or not plan_obj.steps:
        # Fallback: простий однокроковий план
        logger.error("Planner: не вдалося згенерувати план, використовуємо fallback")
        return {"plan": [task], "current_step_idx": 0, "completed_steps": [], "replan_count": 0}

    steps = [s.description for s in plan_obj.steps]
    logger.info(f"Planner: створено план із {len(steps)} кроків для '{task}'")
    return {"plan": steps, "current_step_idx": 0, "completed_steps": [], "replan_count": 0}

def executor_node(state: V_PlanExecuteState) -> dict:
    """Виконує поточний крок плану за допомогою ReAct-агента."""
    idx = state["current_step_idx"]
    plan = state["plan"]

    if idx >= len(plan):
        return {"response": "Усі кроки плану виконано."}

    step_desc = plan[idx]
    context = ""
    if state["completed_steps"]:
        context = "\\nПопередні результати:\\n" + "\\n".join(
            f"- Крок {i+1}: {r}" for i, r in enumerate(state["completed_steps"])
        )

    prompt = (
        f"Виконай наступний крок: {step_desc}\\n"
        f"Це крок {idx+1} з {len(plan)} загального плану.{context}\\n"
        f"Використовуй інструменти за потребою. Поверни стислий результат."
    )

    result = react_agent.invoke({"messages": [HumanMessage(content=prompt)]})
    step_result = result["messages"][-1].content
    logger.info(f"Executor: крок {idx+1} — {step_result[:100]}...")

    completed = state["completed_steps"] + [step_result]
    return {"completed_steps": completed, "current_step_idx": idx + 1}

def replanner_node(state: V_PlanExecuteState) -> dict:
    """Оцінює прогрес і вирішує: продовжити, переплановувати чи завершити."""
    structured_replanner = llm.with_structured_output(V_ReplanDecision, method="function_calling")

    completed_summary = "\\n".join(
        f"Крок {i+1}: {r}" for i, r in enumerate(state["completed_steps"])
    )
    remaining = state["plan"][state["current_step_idx"]:]
    remaining_summary = "\\n".join(f"Крок {i+1}: {s}" for i, s in enumerate(remaining, state["current_step_idx"]+1))

    decision = None
    for attempt in range(3):
        decision = structured_replanner.invoke(
            f"Завдання: {state['task']}\\n\\n"
            f"Виконані кроки:\\n{completed_summary}\\n\\n"
            f"Залишились кроки:\\n{remaining_summary or '(немає)'}\\n\\n"
            f"Вирішуй: якщо завдання виконано — 'finish' (обов'язково вкажи final_answer); "
            f"якщо план треба змінити — 'replan'; якщо все ок — 'continue'."
        )
        if decision is not None:
            break
        logger.warning(f"Replanner: спроба {attempt+1}/3 — порожня відповідь, повтор...")

    if decision is None:
        # Fallback: якщо залишились кроки — continue, інакше — finish
        if remaining:
            return {}
        return {"response": "Завдання виконано (replanner не відповів)."}

    logger.info(f"Replanner: {decision.action} — {decision.reasoning[:80]}...")

    if decision.action == "finish":
        return {"response": decision.final_answer or "Завдання виконано."}
    elif decision.action == "replan" and decision.updated_plan:
        return {
            "plan": decision.updated_plan,
            "current_step_idx": 0,
            "completed_steps": state["completed_steps"],
            "replan_count": state.get("replan_count", 0) + 1,
        }
    else:
        return {}

# КРОК 6 (продовження). Збірка графа Plan-and-Execute
def should_continue(state: V_PlanExecuteState) -> str:
    """Визначає наступний вузол після replanner."""
    if state.get("response"):
        return "finish"
    if state.get("replan_count", 0) > 3:
        return "finish"  # захист від нескінченного переплановування
    if state["current_step_idx"] >= len(state["plan"]):
        return "finish"
    return "execute"

# КРОК 7. Checkpointer та відновлення 
# ── Компіляція графа з checkpointer ──
# ВАЖЛИВО: SqliteSaver потрібно використовувати як контекстний менеджер
def demo_checkpointer(react_graph: StateGraph):
    """Демонстрація checkpointer: запуск, переривання, відновлення."""
 
    with SqliteSaver.from_conn_string("checkpoints.db") as checkpointer:
        # Компілюємо ReAct-граф із checkpointer
        persistent_agent = react_graph.compile(checkpointer=checkpointer)
 
        thread_id = "demo-thread-001"
        config = {"configurable": {"thread_id": thread_id}}
 
        # 1) Перший запит — стан зберігається
        print("=" * 60)
        print("📌 Запит 1: починаємо діалог")
        result1 = persistent_agent.invoke(
            {"messages": [HumanMessage(content="Мене звати Олексій. Запам'ятай це.")]},
            config=config
        )
        print(f"🤖 {result1['messages'][-1].content}")
 
        # 2) Другий запит — агент має доступ до попереднього контексту
        print("\\n📌 Запит 2: перевіряємо, що контекст збережено")
        result2 = persistent_agent.invoke(
            {"messages": [HumanMessage(content="Як мене звати?")]},
            config=config
        )
        print(f"🤖 {result2['messages'][-1].content}")
 
        # 3) Отримуємо знімок стану
        snapshot = persistent_agent.get_state(config)
        print(f"\\n📊 Стан checkpointer:")
        print(f"   Thread: {thread_id}")
        print(f"   Кількість повідомлень: {len(snapshot.values.get('messages', []))}")
        print(f"   Конфігурація: {snapshot.config}")
 
        # 4) Симуляція відновлення: створюємо НОВИЙ екземпляр агента
        # з тим самим checkpointer та thread_id
        print("\\n🔄 Симуляція відновлення (новий екземпляр агента)...")
        restored_agent = react_graph.compile(checkpointer=checkpointer)
        result3 = restored_agent.invoke(
            {"messages": [HumanMessage(content="Нагадай, як мене звати, і порахуй 42 * 58")]},
            config=config
        )
        print(f"🤖 {result3['messages'][-1].content}")
 
    print("\\n✅ Демонстрація checkpointer завершена.")

# КРОК 8. Agentic RAG з ChromaDB
# ── Підготовка документів та векторного сховища ──
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

# Приклад документів (у реальному проєкті — завантаження з файлів)
documents = [
    Document(
        page_content="LangGraph — це бібліотека для побудови агентних систем як графів станів. "
                     "Вона підтримує цикли, умовні переходи, checkpointing та human-in-the-loop.",
        metadata={"source": "lecture_03", "topic": "langgraph"}
    ),
    Document(
        page_content="ReAct (Reasoning + Acting) — патерн, що чергує кроки міркування та дії. "
                     "Агент аналізує стан, обирає інструмент, отримує результат і формує наступне рішення.",
        metadata={"source": "lecture_02", "topic": "react"}
    ),
    Document(
        page_content="Plan-and-Execute розділяє планування та виконання. Planner генерує план, "
                     "executor виконує кроки, replanner адаптує стратегію за результатами.",
        metadata={"source": "lecture_03", "topic": "plan_execute"}
    ),
    Document(
        page_content="Pydantic v2 використовується для створення схем інструментів. BaseModel "
                     "із Field та field_validator забезпечує валідацію входів і виходів.",
        metadata={"source": "lecture_02", "topic": "pydantic"}
    ),
    Document(
        page_content="SqliteSaver — це checkpointer у LangGraph на базі SQLite. "
                     "Зберігає стан після кожного вузла. Потребує контекстного менеджера (with).",
        metadata={"source": "lecture_03", "topic": "checkpointer"}
    ),
    Document(
        page_content="Agentic RAG відрізняється від класичного RAG тим, що агент сам вирішує, "
                     "чи потрібен пошук, як сформулювати запит і чи достатньо результатів.",
        metadata={"source": "lecture_03", "topic": "agentic_rag"}
    ),
    Document(
        page_content="Human-in-the-Loop реалізується через interrupt_before на вузлах графа. "
                     "Виконання зупиняється, стан зберігається, чекає підтвердження оператора.",
        metadata={"source": "lecture_03", "topic": "hitl"}
    ),
    Document(
        page_content="Structured outputs гарантують, що відповідь LLM відповідає Pydantic-схемі. "
                     "Метод with_structured_output повертає типізований об'єкт замість тексту.",
        metadata={"source": "lecture_02", "topic": "structured_outputs"}
    ),
]

# КРОК 8 (продовження). RAG-інструмент
class V_RAGInput(BaseModel):
    """Вхідні дані для пошуку в базі знань курсу."""
    query: str = Field(..., description="Пошуковий запит до бази знань", min_length=3)
 
@tool(args_schema=V_RAGInput)
def knowledge_search(query: str) -> str:
    """Шукає релевантну інформацію в базі знань курсу (лекції, матеріали).
    Використовуй, коли потрібна інформація про LangGraph, ReAct, Plan-and-Execute,
    Pydantic, checkpointer, agentic RAG або HITL."""
    docs = retriever.invoke(query)
    if not docs:
        return json.dumps({"status": "not_found", "query": query})
    results = []
    for d in docs:
        results.append({
            "content": d.page_content,
            "source": d.metadata.get("source", "?"),
            "topic": d.metadata.get("topic", "?"),
        })
    return json.dumps({"status": "ok", "query": query, "results": results}, ensure_ascii=False)
 

def rag_agent_node(state: MessagesState) -> dict:
    """Вузол агента з RAG-можливостями."""
    messages = state["messages"]
    system = SystemMessage(content=(
        SYSTEM_PROMPT +
        "\\nТакож ти маєш інструмент knowledge_search для пошуку в базі знань курсу. "
        "Використовуй його для питань про LangGraph, ReAct, Plan-and-Execute тощо."
    ))
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [system] + messages
    response = llm_with_rag_tools.invoke(messages)
    return {"messages": [response]}

# КРОК 9. Human-in-the-Loop 
def hitl_agent_node(state: MessagesState) -> dict:
    """Вузол агента з HITL-інструментами."""
    messages = state["messages"]
    system = SystemMessage(content=(
        SYSTEM_PROMPT +
        "\\nТакож ти маєш інструмент file_write для запису у файл. "
        "Це ризикова операція — система запитає підтвердження оператора."
    ))
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [system] + messages
    response = llm_with_hitl_tools.invoke(messages)
    return {"messages": [response]}
 
 
def is_risky_tool(state: MessagesState) -> str:
    """Перевіряє, чи останній tool_call є ризиковим."""
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        for tc in last.tool_calls:
            if tc["name"] == "file_write":
                return "risky"
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "safe_tools"
    return END
  
def demo_hitl(hitl_graph: StateGraph):
    """Демонстрація Human-in-the-Loop."""
    with SqliteSaver.from_conn_string("hitl_checkpoints.db") as checkpointer:
        # Компілюємо з interrupt_before на ризиковому вузлі
        hitl_agent = hitl_graph.compile(
            checkpointer=checkpointer,
            interrupt_before=["risky_tools"]
        )
 
        thread_id = "hitl-demo-001"
        config = {"configurable": {"thread_id": thread_id}}
 
        # 1) Запит, що потребує запису у файл
        print("=" * 60)
        print("📌 Запит: записати дані у файл")
        result = hitl_agent.invoke(
            {"messages": [HumanMessage(
                content="Запиши у файл report.txt текст: 'Звіт від агента: усі системи працюють.'"
            )]},
            config=config
        )
 
        # 2) Перевіряємо стан — має бути interrupt
        snapshot = hitl_agent.get_state(config)
        print(f"\\n⏸️  Виконання призупинено (interrupt_before='risky_tools')")
        print(f"   Наступний вузол: {snapshot.next}")
 
        # Показуємо, що саме агент хоче зробити
        pending = snapshot.values["messages"][-1]
        if hasattr(pending, "tool_calls") and pending.tool_calls:
            for tc in pending.tool_calls:
                print(f"   🔧 Інструмент: {tc['name']}")
                print(f"   📝 Аргументи: {json.dumps(tc['args'], ensure_ascii=False)}")
 
        # 3) Симуляція підтвердження оператора
        approval = True  # У реальній системі — input() або API-виклик
        print(f"\\n{'✅ Оператор затвердив' if approval else '❌ Оператор відхилив'} операцію.")
 
        if approval:
            # Продовжуємо виконання (None = без нових повідомлень)
            result = hitl_agent.invoke(None, config=config)
            print(f"\\n🤖 {result['messages'][-1].content}")
        else:
            # Відхилення: додаємо повідомлення про відмову
            result = hitl_agent.invoke(
                {"messages": [ToolMessage(
                    content="Операцію відхилено оператором.",
                    tool_call_id=pending.tool_calls[0]["id"]
                )]},
                config=config
            )
            print(f"\\n🤖 {result['messages'][-1].content}")
 
    print("\\n✅ Демонстрація HITL завершена.") 


if __name__ == "__main__":
    # Ініціалізація моделі
    llm = build_llm()
    print("✅ Середовище підготовлено. Модель:", llm.model)

    # Список усіх інструментів
    all_tools = [calculator, current_datetime, wikipedia_search, http_get, file_write]
    # Безпечні інструменти (без file_write)
    safe_tools = [calculator, current_datetime, wikipedia_search, http_get]
 
    print("✅ Інструменти створено:", [t.name for t in all_tools])

    # Прив'язуємо інструменти до моделі
    llm_with_tools = llm.bind_tools(safe_tools)
    
    # Системний промпт
    SYSTEM_PROMPT = """Ти — інтелектуальний асистент-агент. Відповідай українською мовою.
    Ти маєш доступ до інструментів: calculator, current_datetime, wikipedia_search, http_get.
    Перед відповіддю на фактологічне питання ЗАВЖДИ використовуй відповідний інструмент.
    Для обчислень ЗАВЖДИ використовуй calculator, не рахуй самостійно.
    Відповідай стисло та по суті. Якщо інструмент повернув помилку, повідом користувача."""
    
    # Вузол інструментів (prebuilt)
    tool_node = ToolNode(safe_tools)
    
    # Побудова графа
    react_graph = StateGraph(MessagesState)
    react_graph.add_node("agent", agent_node)
    react_graph.add_node("tools", tool_node)
    react_graph.add_edge(START, "agent")
    react_graph.add_conditional_edges(
        "agent",
        tools_condition,   # перевіряє, чи є tool_calls у відповіді LLM
        {"tools": "tools", END: END}
    )
    react_graph.add_edge("tools", "agent")  # після tools — назад у agent (цикл)
    
    # Компіляція без checkpointer (буде додано пізніше)
    react_agent = react_graph.compile()
    print("✅ ReAct-граф скомпільовано. Вузли:", list(react_graph.nodes))

    # КРОК 3 (продовження). Тестування ReAct-агента
    test_queries = [
        "Скільки буде 1234 * 5678 + 99?",
        "Яка сьогодні дата?",
        "Хто такий Тарас Шевченко?",
    ]
    
    for q in test_queries:
        print(f"\\n{'='*60}")
        print(f"👤 Запит: {q}")
        result = react_agent.invoke({"messages": [HumanMessage(content=q)]})
        final = result["messages"][-1]
        print(f"🤖 Відповідь: {final.content}")
        # Показуємо траєкторію (які інструменти було використано)
        tool_calls = [m for m in result["messages"] if isinstance(m, ToolMessage)]
        if tool_calls:
            print(f"🔧 Інструменти: {[m.name for m in tool_calls]}")
    print(f"\\n{'='*60}")
    print("✅ Тестування ReAct-агента завершено.")

    # Тестування structured output
    # ВАЖЛИВО: для Gemini потрібно method="function_calling" (JSON-режим часто не працює)
    structured_llm = llm.with_structured_output(V_Plan, method="function_calling")
    test_plan = structured_llm.invoke(
        "Склади план, щоб дізнатися населення п'яти найбільших міст України"    
    )

    print(f"✅ Structured output працює. Мета: {test_plan.goal}")
    for s in test_plan.steps:
        print(f"   Крок {s.step_id}: {s.description} (tool: {s.tool_name})")


    # Крок 5: Побудова захищеного графа
    guarded_graph = StateGraph(V_GuardedState)
    guarded_graph.add_node("agent", guarded_agent_node)
    guarded_graph.add_node("tools", ToolNode(safe_tools))
    guarded_graph.add_edge(START, "agent")
    guarded_graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    guarded_graph.add_edge("tools", "agent")
    
    guarded_agent = guarded_graph.compile()
    
    # Тестування
    result = guarded_agent.invoke({
        "messages": [HumanMessage(content="Порахуй 2^10 + 3^5 та скажи, яка сьогодні дата")],
        "step_count": 0, "start_time": time.time(), "trajectory": [], "last_tool_calls": []
    })
    print(f"✅ Результат: {result['messages'][-1].content}")
    print(f"   Кроків: {result['step_count']}, траєкторія: {len(result['trajectory'])} записів")


    # КРОК 6 (продовження). Збірка графа Plan-and-Execute
    pe_graph = StateGraph(V_PlanExecuteState)
    pe_graph.add_node("planner", planner_node)
    pe_graph.add_node("executor", executor_node)
    pe_graph.add_node("replanner", replanner_node)
    
    pe_graph.add_edge(START, "planner")
    pe_graph.add_edge("planner", "executor")
    pe_graph.add_edge("executor", "replanner")
    pe_graph.add_conditional_edges(
        "replanner",
        should_continue,
        {"execute": "executor", "finish": END}
    )
    
    pe_agent = pe_graph.compile()
    print("✅ Plan-and-Execute граф скомпільовано.")
    
    # Тестування
    result = pe_agent.invoke({
        "task": "Дізнайся поточну дату, порахуй скільки днів у цьому місяці, і знайди в Wikipedia, "
                "яка подія сталася в цей день в історії.",
        "messages": [], "plan": [], "completed_steps": [],
        "current_step_idx": 0, "response": "", "replan_count": 0
    })
    print(f"\\n📋 Фінальна відповідь:\\n{result.get('response', 'N/A')}")
    print(f"   Виконано кроків: {len(result.get('completed_steps', []))}")

    # КРОК 7. Checkpointer та відновлення 
    demo_checkpointer(react_graph)

    # КРОК 8. Agentic RAG з ChromaDB
    # Створюємо векторне сховище
    # embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    embeddings = OpenAIEmbeddings(
        model="openai/text-embedding-3-small",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
        check_embedding_ctx_length=False,
    )
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name="course_knowledge",
        persist_directory="./chroma_db"
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    print(f"✅ ChromaDB: {len(documents)} документів проіндексовано.")

    # Розширений набір інструментів із RAG
    rag_tools = safe_tools + [knowledge_search]
    llm_with_rag_tools = llm.bind_tools(rag_tools)

    # Побудова RAG-агента
    rag_graph = StateGraph(MessagesState)
    rag_graph.add_node("agent", rag_agent_node)
    rag_graph.add_node("tools", ToolNode(rag_tools))
    rag_graph.add_edge(START, "agent")
    rag_graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    rag_graph.add_edge("tools", "agent")
    
    rag_agent = rag_graph.compile()
    
    # Тестування agentic RAG
    test_rag_queries = [
        "Що таке Plan-and-Execute і чим він відрізняється від ReAct?",
        "Як працює SqliteSaver у LangGraph?",
        "Порахуй 256 * 512 і знайди в базі знань інформацію про structured outputs",
    ]
    for q in test_rag_queries:
        print(f"\\n{'='*60}")
        print(f"👤 {q}")
        r = rag_agent.invoke({"messages": [HumanMessage(content=q)]})
        print(f"🤖 {r['messages'][-1].content[:300]}...")
    print("\\n✅ Agentic RAG працює.")

    # КРОК 9. Human-in-the-Loop
    # Усі інструменти, включаючи ризиковий file_write
    hitl_tools = safe_tools + [file_write]
    llm_with_hitl_tools = llm.bind_tools(hitl_tools)

    # Побудова HITL-графа
    hitl_graph = StateGraph(MessagesState)
    hitl_graph.add_node("agent", hitl_agent_node)
    hitl_graph.add_node("safe_tools", ToolNode(safe_tools))
    hitl_graph.add_node("risky_tools", ToolNode([file_write]))
    hitl_graph.add_edge(START, "agent")
    hitl_graph.add_conditional_edges(
        "agent", is_risky_tool,
        {"safe_tools": "safe_tools", "risky": "risky_tools", END: END}
    )
    hitl_graph.add_edge("safe_tools", "agent")
    hitl_graph.add_edge("risky_tools", "agent")
     
    demo_hitl(hitl_graph)
