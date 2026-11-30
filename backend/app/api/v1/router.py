"""Version 1 API router aggregation."""

from fastapi import APIRouter

from app.api.v1 import auth, system

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_v1_router.include_router(system.router, prefix="/system", tags=["system"])
