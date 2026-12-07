"""HTTP API: create a request, start its processing, read its status."""

import hashlib
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from notifier.logging import request_id_var
from notifier.models import CreateRequestIn, CreateRequestOut, RequestRecord, StatusOut
from notifier.orchestrator import Orchestrator
from notifier.repository import RequestRepository
from notifier.state import TERMINAL

logger = logging.getLogger(__name__)

NOT_FOUND = "request not found"

router = APIRouter()


def get_repo(request: Request) -> RequestRepository:
    repo: RequestRepository = request.app.state.repo
    return repo


def get_orchestrator(request: Request) -> Orchestrator:
    orchestrator: Orchestrator = request.app.state.orchestrator
    return orchestrator


RepoDep = Annotated[RequestRepository, Depends(get_repo)]
OrchestratorDep = Annotated[Orchestrator, Depends(get_orchestrator)]


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/v1/requests", status_code=201)
async def create_request(body: CreateRequestIn, repo: RepoDep) -> CreateRequestOut:
    record = RequestRecord.new(body.user_input)
    request_id_var.set(record.id)
    await repo.add(record)
    logger.info(
        "request %s: created",
        record.id,
        extra={
            "request_id": record.id,
            "status": record.status.value,
            "stage": record.stage.value,
            "outcome": "created",
            # Length and a short hash identify the input without logging it.
            "input_length": len(body.user_input),
            "input_sha256": hashlib.sha256(body.user_input.encode()).hexdigest()[:12],
        },
    )
    return CreateRequestOut(id=record.id)


@router.post(
    "/v1/requests/{id}/process",
    status_code=202,
    responses={200: {"model": StatusOut, "description": "Already in a terminal status"}},
)
async def process_request(id: str, response: Response, orchestrator: OrchestratorDep) -> StatusOut:
    # Set before spawning the pipeline so its tasks inherit the request id for logging.
    request_id_var.set(id)
    record = await orchestrator.request_processing(id)
    if record is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    if record.status in TERMINAL:
        response.status_code = 200
    return StatusOut(id=record.id, status=record.status)


@router.get("/v1/requests/{id}")
async def get_request(id: str, repo: RepoDep) -> StatusOut:
    record = await repo.get(id)
    if record is None:
        raise HTTPException(status_code=404, detail=NOT_FOUND)
    return StatusOut(id=record.id, status=record.status)
