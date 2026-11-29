import logging
from typing import List, Optional, Type

from langchain_openai import ChatOpenAI
from langchain_core.tools import BaseTool
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, BaseMessage
from pydantic import BaseModel

from src.rag.utils.tools import RoutingTool
from src.rag.utils.prompts import build_extraction_prompt
from src.rag.models.states import ComplexTranscriptSummary
from src.utils import apply_meeting_date_to_markdown, is_empty_meta_value

log = logging.getLogger(__name__)

_MAX_TOOL_ITERATIONS = 8


class AnalyzerAgent:

    def __init__(
        self,
        llm: ChatOpenAI,
        tools: List[BaseTool],
        prompt: str
    ):
        self._llm = llm
        self._tools = tools
        self._prompt = prompt

    async def analyze(self, context: str) -> str:
        llm_with_tools = self._llm.bind_tools(self._tools)

        messages = [
            SystemMessage(content=self._prompt),
            HumanMessage(content=context)
        ]

        response = None
        for _ in range(_MAX_TOOL_ITERATIONS):
            response = await llm_with_tools.ainvoke(messages)
            messages.append(response)

            if not getattr(response, "tool_calls", None):
                return response.content or ""

            for tool_call in response.tool_calls:
                log.info("[Agent] Вызов инструмента: %s", tool_call.get("name"))
                args_str = str(tool_call.get("args", ""))
                log.info("[Agent] Аргументы: %s...", args_str[:100])

                tool = next(
                    (t for t in self._tools if t.name == tool_call["name"]),
                    None
                )

                if tool is not None:
                    result = await tool.ainvoke(tool_call["args"])
                else:
                    result = f"Error: Tool '{tool_call['name']}' not found."

                messages.append(
                    ToolMessage(
                        content=str(result),
                        tool_call_id=tool_call["id"]
                    )
                )

        if response is not None and getattr(response, "content", None):
            return response.content
        return "Анализ не был сформирован: превышен лимит вызовов инструментов."


class RouterAgent:
    """
    Считывает предыдущий контекст
    и выбирает маршрут рабочего процесса, вызывая RoutingTool.
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        routing_tool: RoutingTool,
        prompt: str,
    ):
        self._llm = llm
        self._routing_tool = routing_tool
        self._prompt = prompt

    @property
    def route(self) -> Optional[str]:
        """Маршрут, выбранный LLM после выполнения задания."""
        return self._routing_tool.route

    async def decide(self, context: str) -> str:
        """Запустите маршрутизатор: LLM считывает контекст и вызывает функцию select_route."""

        llm_with_tools = self._llm.bind_tools(
            [self._routing_tool.select_route_tool]
        )

        messages = [
            SystemMessage(content=self._prompt),
            HumanMessage(content=context)
        ]

        response = await llm_with_tools.ainvoke(messages)

        if getattr(response, "tool_calls", None):
            tool_call = response.tool_calls[0]
            await self._routing_tool.select_route_tool.ainvoke(tool_call["args"])
        elif not self._routing_tool.route:
            self._routing_tool.select_route(
                route="finalize",
                quality_score=7,
                reasoning="Маршрутизатор не вызвал инструмент — завершение по умолчанию.",
            )

        return self._routing_tool.route or "finalize"


class ReportCompiler:
    """
    Извлекает структурированные данные из истории переписки
    и преобразует их в проверенную схему Pydantic.
    Никаких инструментов, никаких логических циклов — чистое извлечение.
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        schema: Type[BaseModel] = ComplexTranscriptSummary,
        prompt: str = None,
    ):
        self._llm = llm
        self._schema = schema
        self._prompt = prompt or build_extraction_prompt(schema)

    async def compile(self, messages: List[BaseMessage], fallback_date: str = "") -> str:
        """
        Принимает историю переписки и возвращает Markdown-отчёт.
        """

        structured_llm = self._llm.with_structured_output(self._schema)

        all_messages = [
            SystemMessage(content=self._prompt)
        ] + messages

        parsed_data: ComplexTranscriptSummary = await structured_llm.ainvoke(all_messages)
        return self.to_markdown(parsed_data, fallback_date=fallback_date)

    @staticmethod
    def to_markdown(data: BaseModel, fallback_date: str = "") -> str:
        """Конвертирует структурированный объект Pydantic в адаптивный Markdown."""
        md = []

        title = data.meeting_title if not is_empty_meta_value(data.meeting_title) else "Отчет по встрече"
        md.append(f"# {title}\n")

        date_val = data.date if not is_empty_meta_value(data.date) else (fallback_date or "")
        if is_empty_meta_value(date_val):
            date_val = "Не указана"
        dur_val = data.duration if not is_empty_meta_value(data.duration) else "Не указана"

        md.append(f"- **Дата:** {date_val}")
        md.append(f"- **Длительность:** {dur_val}")
        if getattr(data, "meeting_goal", None) and not is_empty_meta_value(data.meeting_goal):
            md.append(f"- **Цель встречи:** {data.meeting_goal}")
        md.append("")

        participants = getattr(data, "participants", None) or getattr(data, "patricipants", None)
        if participants:
            md.append("## Участники")
            for p in participants:
                extras = []
                if not is_empty_meta_value(p.role):
                    extras.append(p.role.strip())
                if not is_empty_meta_value(p.department):
                    extras.append(p.department.strip())

                extras_str = f" ({', '.join(extras)})" if extras else ""
                md.append(f"- **{p.name.strip()}**{extras_str}")
            md.append("")

        if getattr(data, "executive_summary", None) and not is_empty_meta_value(data.executive_summary):
            md.append("## Резюме совещания")
            md.append(f"{data.executive_summary}\n")

        if getattr(data, "phases", None) and len(data.phases) > 0:
            md.append("## Этапы встречи\n")

            has_duration = any(not is_empty_meta_value(p.duration) for p in data.phases)
            has_topics = any(bool(p.key_topics) for p in data.phases)

            if has_duration or has_topics:
                md.append("| Этап / Хронология | Длительность | Ключевые темы | Результат |")
                md.append("|---|---|---|---|")
                for phase in data.phases:
                    p_name = phase.phase_name if not is_empty_meta_value(phase.phase_name) else "Этап"
                    p_dur = phase.duration if not is_empty_meta_value(phase.duration) else "-"
                    p_out = phase.outcome if not is_empty_meta_value(phase.outcome) else "-"

                    if phase.key_topics:
                        topics = "<br> • ".join([t.replace("|", "/") for t in phase.key_topics])
                        topics = f"• {topics}"
                    else:
                        topics = "-"

                    md.append(
                        f"| {p_name.replace('|', '/')} | {p_dur} | {topics} | {p_out.replace('|', '/')} |"
                    )
            else:
                md.append("| Хронология обсуждения | Краткий итог |")
                md.append("|---|---|")
                for phase in data.phases:
                    p_name = phase.phase_name if not is_empty_meta_value(phase.phase_name) else "Этап"
                    p_out = phase.outcome if not is_empty_meta_value(phase.outcome) else "-"
                    md.append(f"| {p_name.replace('|', '/')} | {p_out.replace('|', '/')} |")
            md.append("")

        md.append("## Принятые решения")
        if getattr(data, "decisions", None) and len(data.decisions) > 0:
            md.append("")
            md.append("| Решение | Обоснование | Участники | Время |")
            md.append("|---|---|---|---|")
            for dec in data.decisions:
                d_dec = dec.decision if not is_empty_meta_value(dec.decision) else "-"
                d_rat = dec.rationale if not is_empty_meta_value(dec.rationale) else "-"
                d_time = dec.timestamp if not is_empty_meta_value(dec.timestamp) else "-"
                d_stakeholders = ", ".join(dec.stakeholders) if dec.stakeholders else "-"

                md.append(f"| {d_dec} | {d_rat} | {d_stakeholders} | {d_time} |")
        else:
            md.append("Решения не озвучены явно или носят рекомендательный характер.\n")
        md.append("")

        if getattr(data, "actions_items", None) and len(data.actions_items) > 0:
            md.append("## Задачи")
            for act in data.actions_items:
                assignee = act.assignee if not is_empty_meta_value(act.assignee) else "Не назначен"

                meta = []
                if not is_empty_meta_value(act.deadline):
                    meta.append(f"Срок: {act.deadline}")
                if not is_empty_meta_value(act.priority):
                    meta.append(f"Приоритет: {act.priority}")
                meta_str = f" ({', '.join(meta)})" if meta else ""

                deps = f" <br>*Зависимости: {', '.join(act.dependencies)}*" if act.dependencies else ""

                md.append(f"- [ ] **{act.task}** — @{assignee}{meta_str}{deps}")
            md.append("")

        if getattr(data, "key_insights", None) and len(data.key_insights) > 0:
            md.append("## Ключевые инсайты")
            for insight in data.key_insights:
                md.append(f"- {insight}")
            md.append("")

        if getattr(data, "next_steps", None) and len(data.next_steps) > 0:
            md.append("## Следующие шаги")
            for step in data.next_steps:
                md.append(f"- {step}")

        if getattr(data, "open_questions", None):
            md.extend(["", "## Открытые вопросы"])
            md.extend(f"- {question}" for question in data.open_questions)

        report = "\n".join(md).strip()
        if fallback_date:
            report = apply_meeting_date_to_markdown(report, fallback_date, overwrite=False)
        return report
