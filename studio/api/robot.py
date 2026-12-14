"""Real-robot connection, shared control and live camera view."""
import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import Field, StrictInt, StrictStr
from starlette.concurrency import run_in_threadpool

from studio.api.dependencies import http_error
from studio.api.models import StrictModel

router = APIRouter(prefix="/api/robot", tags=["robot"])


class RobotOperationRequest(StrictModel):
    operation: Literal["home", "recover", "disable"]


class RobotCheckRequest(StrictModel):
    part: Literal["arm", "cameras"]


class RobotTaskRequest(StrictModel):
    prompt: StrictStr = Field(min_length=1)
    label: StrictStr = ""


class RobotSessionRequest(StrictModel):
    task_id: StrictStr = Field(min_length=1)
    policy_id: StrictStr = Field(min_length=1)
    max_steps: StrictInt = Field(ge=1, le=10000)
    open_loop_steps: StrictInt | None = Field(default=None, ge=1)


class RobotFinishRequest(StrictModel):
    outcome: Literal["success", "failure", "stopped"]


def service(request: Request):
    current = getattr(request.app.state, "robot_service", None)
    if current is None:
        raise HTTPException(status_code=503, detail="Robot service is unavailable")
    return current


async def _call(function, *args, **kwargs):
    try:
        return await run_in_threadpool(function, *args, **kwargs)
    except Exception as exc:
        raise http_error(exc) from exc


@router.get("")
async def status(request: Request):
    return await _call(service(request).status)


@router.post("/connect")
async def connect(request: Request):
    return await _call(service(request).connect)


@router.post("/disconnect")
async def disconnect(request: Request):
    return await _call(service(request).disconnect)


@router.post("/operate")
async def operate(body: RobotOperationRequest, request: Request):
    return await _call(service(request).operate, body.operation)


@router.post("/check")
async def check(body: RobotCheckRequest, request: Request):
    """Read-only test of one link; the robot must not be connected."""
    return await _call(service(request).check, body.part)


@router.get("/tasks")
async def tasks(request: Request):
    return await _call(service(request).task_list)


@router.post("/tasks", status_code=201)
async def create_task(body: RobotTaskRequest, request: Request):
    """Define a task from a prompt; every answer is the new list."""
    return await _call(service(request).create_task, **body.model_dump())


@router.delete("/tasks/{task_id}")
async def delete_task(task_id: str, request: Request):
    return await _call(service(request).delete_task, task_id)


@router.post("/session", status_code=201)
async def start(body: RobotSessionRequest, request: Request):
    """Load the policy; the arm waits for ``/session/begin``."""
    return await _call(service(request).start, **body.model_dump())


@router.post("/session/begin")
async def begin(request: Request):
    return await _call(service(request).begin)


@router.post("/session/takeover")
async def takeover(request: Request):
    return await _call(service(request).take_over)


@router.post("/session/handback")
async def handback(request: Request):
    return await _call(service(request).hand_back)


@router.post("/session/finish")
async def finish(body: RobotFinishRequest, request: Request):
    return await _call(service(request).finish, body.outcome)


@router.get("/stream.mjpeg")
async def stream(request: Request):
    """Both policy cameras side by side while the robot is connected."""
    current = service(request)

    async def generate():
        version = -1
        while not await request.is_disconnected():
            jpeg, latest = current.preview
            if jpeg is not None and latest != version:
                version = latest
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n"
                       + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii") + jpeg + b"\r\n")
            elif jpeg is None and version != -1:
                break
            await asyncio.sleep(0.03)

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})
