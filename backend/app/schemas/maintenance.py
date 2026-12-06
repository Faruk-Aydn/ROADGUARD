"""Work order (maintenance record) request/response schemas."""

from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, Field


class WorkOrderUpsertRequest(BaseModel):
    team: str | None = Field(default=None, max_length=120)
    planned_date: date | None = None
    estimated_cost: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=2)
    actual_cost: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=2)
    description: str | None = Field(default=None, max_length=2000)


class WorkOrderResponse(BaseModel):
    id: int
    detection_id: int
    status: str
    team: str | None
    planned_date: date | None
    estimated_cost: float | None
    actual_cost: float | None
    description: str | None
    created_by_name: str | None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None
    overdue: bool


class WorkOrderListItem(WorkOrderResponse):
    raw_class_name: str
    damage_type: str
    priority_level: str
    priority_score: float
    detected_at: datetime
    source_name: str
    source_type: str


class WorkOrderSummary(BaseModel):
    total: int
    open: int
    overdue: int
    completed: int
    estimated_cost_open: float
    actual_cost_completed: float


class WorkOrderListResponse(BaseModel):
    items: list[WorkOrderListItem]
    summary: WorkOrderSummary
