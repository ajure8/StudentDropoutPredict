from __future__ import annotations

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
from uuid import uuid4
from threading import Thread, Lock
from datetime import datetime

import predict_app as pa

app = FastAPI(title="Predict API", version="0.1")

_jobs = {}
_jobs_lock = Lock()


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _set_job(job_id, **kwargs):
    with _jobs_lock:
        job = _jobs.get(job_id, {})
        job.update(kwargs)
        _jobs[job_id] = job


def _run_job(job_id: str, demo_bytes: bytes, rokovi_bytes: bytes, bodovi_bytes: bytes, test_size: float):
    log_lines = []

    def log(msg: str):
        s = str(msg)
        s_up = s.upper()
        if s_up.startswith("DEBUG"):
            level = "DEBUG"
        elif s_up.startswith("ERROR"):
            level = "ERROR"
        elif s_up.startswith("WARN") or s_up.startswith("WARNING"):
            level = "WARN"
        else:
            level = "INFO"
        log_lines.append((_now(), level, s))
        _set_job(job_id, logs=log_lines)

    def on_status(msg: str):
        _set_job(job_id, status_msg=str(msg))

    results_live = []

    def on_result(res):
        results_live.append(res)
        _set_job(job_id, results=pa.serialize_results(results_live, include_charts=True))

    try:
        _set_job(job_id, status="running", status_msg="Loading data", started_at=_now())
        stud_static, all_steps, observed, bodovi_id_set = pa.load_stud_data_unified(
            demo_bytes=demo_bytes,
            rokovi_bytes=rokovi_bytes,
            bodovi_bytes=bodovi_bytes,
            log=log,
            ost_visible_at=pa.OST_VISIBLE_AT_DEFAULT,
        )
        results = pa.train_test_model_unified(
            stud_static,
            all_steps,
            observed=observed,
            bodovi_id_set=bodovi_id_set,
            log=log,
            test_size=test_size,
            split_mode=pa.SPLIT_MODE_DEFAULT,
            horizon_steps=pa.HORIZON_STEPS_DEFAULT,
            min_students_after_filter=50,
            min_pos_for_training=10,
            on_status=on_status,
            on_result=on_result,
        )
        _set_job(
            job_id,
            status="done",
            status_msg="Finished",
            finished_at=_now(),
            results=pa.serialize_results(results, include_charts=True),
            logs=log_lines,
        )
    except Exception as e:
        _set_job(job_id, status="error", status_msg=repr(e), finished_at=_now(), logs=log_lines)


@app.post("/jobs")
async def create_job(
    demo_file: UploadFile = File(..., description="Demographic data (xlsx)"),
    rokovi_file: UploadFile = File(..., description="Exams data (csv)"),
    bodovi_file: UploadFile = File(..., description="First two years data (csv)"),
    test_size: float = Form(pa.TEST_SIZE_DEFAULT),
):
    if not (0.05 <= test_size <= 0.95):
        raise HTTPException(status_code=400, detail="test_size must be in [0.05, 0.95]")

    demo_bytes = await demo_file.read()
    rokovi_bytes = await rokovi_file.read()
    bodovi_bytes = await bodovi_file.read()

    job_id = str(uuid4())
    _set_job(job_id, status="queued", created_at=_now(), logs=[])

    t = Thread(target=_run_job, args=(job_id, demo_bytes, rokovi_bytes, bodovi_bytes, test_size), daemon=True)
    t.start()

    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with _jobs_lock:
        job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    return JSONResponse(job)

