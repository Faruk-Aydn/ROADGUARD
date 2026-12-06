"""Version 1 API router aggregation."""

from fastapi import APIRouter

from app.api.v1 import (
    analyses,
    auth,
    detections,
    evidence,
    gps,
    insights,
    maintenance,
    reports,
    system,
    users,
)

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_v1_router.include_router(analyses.router, prefix="/analyses", tags=["analyses"])
api_v1_router.include_router(detections.router, prefix="/detections", tags=["detections"])
api_v1_router.include_router(
    maintenance.detection_router, prefix="/detections", tags=["maintenance"]
)
api_v1_router.include_router(maintenance.router, prefix="/maintenance", tags=["maintenance"])
api_v1_router.include_router(reports.router, prefix="/reports", tags=["reports"])
api_v1_router.include_router(evidence.router, prefix="/evidence", tags=["evidence"])
api_v1_router.include_router(gps.router, prefix="/gps", tags=["gps"])
api_v1_router.include_router(system.router, prefix="/system", tags=["system"])
api_v1_router.include_router(insights.dashboard_router, prefix="/dashboard", tags=["dashboard"])
api_v1_router.include_router(insights.map_router, prefix="/map", tags=["map"])
api_v1_router.include_router(users.router, prefix="/users", tags=["users"])
