from typing import Annotated, Sequence, TypedDict, List, Dict, Any, Optional
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class ComplexAgentState(TypedDict):
    """Расширенное состояние для сложного процесса извлечения данных."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    transcript: str
    meeting_date: str
    todos: List[Dict[str, Any]]
    extraction_attempts: int
    validation_feedback: List[str]
    extraction_data: Dict[str, Any]
    requires_refinement: bool
    processing_complete: bool
    error_count: int


class ParticipantRole(BaseModel):
    name: str = Field(description="Имя участника или псевдоним (например, SPEAKER_00, Участник 1)")
    role: str = Field(default="", description="Роль в проекте или на встрече, если указана")
    department: str = Field(default="", description="Отдел или подразделение, если указано")


class MeetingPhase(BaseModel):
    phase_name: str = Field(description="Название или тема этапа встречи")
    duration: str = Field(default="", description="Хронология или временной интервал этапа")
    key_topics: List[str] = Field(default_factory=list, description="Ключевые темы, обсужденные на этапе")
    outcome: str = Field(default="", description="Краткий итог обсуждения этапа")


class DecisionItem(BaseModel):
    decision: str = Field(description="Что было решено")
    rationale: str = Field(default="", description="Обоснование решения")
    stakeholders: List[str] = Field(default_factory=list, description="Кто принимает участие или отвечает")
    timestamp: str = Field(default="", description="Хронологическая привязка")


class ActionItem(BaseModel):
    task: str = Field(description="Суть задачи")
    assignee: str = Field(default="", description="Ответственный за задачу")
    deadline: str = Field(default="", description="Срок выполнения")
    priority: str = Field(default="", description="Приоритет или статус")
    dependencies: List[str] = Field(default_factory=list, description="Зависимости задачи")


class ComplexTranscriptSummary(BaseModel):
    """Полная структура детализированного отчета о встрече."""
    meeting_title: str = Field(default="Отчет по встрече", description="Тема или название встречи")
    meeting_goal: str = Field(default="", description="Цель или задача проведения встречи, если она озвучена")
    date: Optional[str] = Field(default="Не указана", description="Дата проведения встречи")
    duration: Optional[str] = Field(default="Не указана", description="Общая длительность встречи")
    participants: List[ParticipantRole] = Field(
        default_factory=list,
        description="Список участников с ролями и отделами",
    )

    executive_summary: str = Field(default="", description="Общее резюме совещания")
    phases: List[MeetingPhase] = Field(default_factory=list, description="Хронологические этапы встречи")
    decisions: List[DecisionItem] = Field(
        default_factory=list,
        description="Список принятых решений с обоснованием",
    )
    actions_items: List[ActionItem] = Field(
        default_factory=list,
        description="Список задач и поручений",
    )

    key_insights: List[str] = Field(default_factory=list, description="Ключевые инсайты, риски и неопределенности")
    open_questions: List[str] = Field(default_factory=list, description="Открытые вопросы встречи")
    next_steps: List[str] = Field(default_factory=list, description="Следующие шаги")


class CompiledReport(BaseModel):
    report_markdown: str = Field(
        description="Готовый отформатированный отчет в формате Markdown в строгом соответствии с требованиями."
    )
