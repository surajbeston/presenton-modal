from __future__ import annotations

import asyncio
import json
import os
import subprocess
import time
import uuid
from typing import Any

import aiohttp
import modal


def env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def split_csv(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [part.strip() for part in raw.split(",") if part.strip()]


APP_NAME = os.getenv("MODAL_APP_NAME", "modal-llm-vllm-inference")
HF_SECRET_NAME = os.getenv("HF_SECRET_NAME", "huggingface-secret")
MODEL_NAME = os.getenv("MODEL_NAME", "google/gemma-4-26B-A4B-it")
MODEL_REVISION = os.getenv(
    "MODEL_REVISION",
    "47b6801b24d15ff9bcd8c96dfaea0be9ed3a0301",
)
SERVED_MODEL_NAME = os.getenv("SERVED_MODEL_NAME", "llm")
GPU_TYPE = os.getenv("GPU_TYPE", "H200")
N_GPU = int(os.getenv("N_GPU", "1"))
FAST_BOOT = env_flag("FAST_BOOT", True)
ENABLE_GPU_SNAPSHOT = env_flag("ENABLE_GPU_SNAPSHOT", True)
MIN_CONTAINERS = int(os.getenv("MIN_CONTAINERS", "0"))
BUFFER_CONTAINERS = int(os.getenv("BUFFER_CONTAINERS", "0"))
MAX_CONTAINERS = (
    int(os.environ["MAX_CONTAINERS"]) if "MAX_CONTAINERS" in os.environ else None
)
TARGET_CONCURRENCY = int(os.getenv("TARGET_CONCURRENCY", "100"))
SCALEDOWN_WINDOW_SECONDS = int(os.getenv("SCALEDOWN_WINDOW_SECONDS", "5"))
STARTUP_TIMEOUT_SECONDS = int(os.getenv("STARTUP_TIMEOUT_SECONDS", str(20 * 60)))
EXIT_GRACE_PERIOD_SECONDS = int(os.getenv("EXIT_GRACE_PERIOD_SECONDS", "20"))
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "120"))
REMOTE_PROBE_TIMEOUT_SECONDS = int(
    os.getenv("REMOTE_PROBE_TIMEOUT_SECONDS", str(20 * 60))
)
VLLM_PORT = int(os.getenv("VLLM_PORT", "8000"))
GPU_MEMORY_UTILIZATION = os.getenv("GPU_MEMORY_UTILIZATION", "0.8")
MAX_NUM_SEQS = int(os.getenv("MAX_NUM_SEQS", str(TARGET_CONCURRENCY)))
SLEEP_LEVEL = int(os.getenv("SLEEP_LEVEL", "1"))
PROXY_REGIONS = split_csv("PROXY_REGIONS", "us-east")
RUN_REGION = os.getenv("RUN_REGION")
PUBLIC_ENDPOINT_LABEL = os.getenv("PUBLIC_ENDPOINT_LABEL", "serve")
PUBLIC_PROXY_TIMEOUT_SECONDS = int(
    os.getenv("PUBLIC_PROXY_TIMEOUT_SECONDS", str(30 * 60))
)

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install("requests>=2.32,<3", "vllm==0.19.0")
    .uv_pip_install("transformers==5.5.0")
    .env(
        {
            "HF_HOME": "/root/.cache/huggingface",
            "HF_HUB_CACHE": "/root/.cache/huggingface/hub",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TORCHINDUCTOR_COMPILE_THREADS": "1",
            "TORCH_CPP_LOG_LEVEL": "FATAL",
            "VLLM_SERVER_DEV_MODE": "1",
        }
    )
)

proxy_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "aiohttp>=3.12,<4",
    "fastapi>=0.115,<1",
)

hf_cache_vol = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)

app = modal.App(APP_NAME)

server_kwargs: dict[str, Any] = {
    "image": vllm_image,
    "gpu": f"{GPU_TYPE}:{N_GPU}",
    "volumes": {
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
    },
    "secrets": [modal.Secret.from_name(HF_SECRET_NAME)],
    "min_containers": MIN_CONTAINERS,
    "max_containers": MAX_CONTAINERS,
    "buffer_containers": BUFFER_CONTAINERS,
    "scaledown_window": SCALEDOWN_WINDOW_SECONDS,
    "port": VLLM_PORT,
    "startup_timeout": STARTUP_TIMEOUT_SECONDS,
    "exit_grace_period": EXIT_GRACE_PERIOD_SECONDS,
    "proxy_regions": PROXY_REGIONS,
    "target_concurrency": TARGET_CONCURRENCY,
    "enable_memory_snapshot": True,
}
if RUN_REGION:
    server_kwargs["region"] = RUN_REGION
if ENABLE_GPU_SNAPSHOT:
    server_kwargs["experimental_options"] = {"enable_gpu_snapshot": True}


@app._experimental_server(**server_kwargs)
class VLLMServer:
    @modal.enter(snap=True)
    def boot_and_snapshot(self) -> None:
        import requests

        print(f"HF token configured: {'yes' if bool(os.getenv('HF_TOKEN')) else 'no'}")
        self.process = self._launch_server()
        self._wait_for_health(requests)
        self._warm_up_engine(requests)
        self._sleep_engine(requests)

    @modal.enter(snap=False)
    def wake_from_snapshot(self) -> None:
        import requests

        self._wake_engine(requests)
        self._wait_for_health(requests)

    @modal.exit()
    def stop(self) -> None:
        process = getattr(self, "process", None)
        if process is None or process.poll() is not None:
            return

        process.terminate()
        try:
            process.wait(timeout=EXIT_GRACE_PERIOD_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)

    def _launch_server(self) -> subprocess.Popen[str]:
        cmd = self._build_cmd()
        print("Starting vLLM:", " ".join(cmd))
        return subprocess.Popen(
            cmd,
            env=os.environ.copy(),
            text=True,
            start_new_session=True,
        )

    def _build_cmd(self) -> list[str]:
        cmd = [
            "vllm",
            "serve",
            MODEL_NAME,
            "--revision",
            MODEL_REVISION,
            "--served-model-name",
            MODEL_NAME,
            SERVED_MODEL_NAME,
            "--host",
            "0.0.0.0",
            "--port",
            str(VLLM_PORT),
            "--dtype",
            "bfloat16",
            "--gpu-memory-utilization",
            GPU_MEMORY_UTILIZATION,
            "--max-num-seqs",
            str(MAX_NUM_SEQS),
            "--uvicorn-log-level",
            "info",
            "--tensor-parallel-size",
            str(N_GPU),
            "--limit-mm-per-prompt",
            json.dumps({"image": 0, "video": 0, "audio": 0}),
            "--enable-auto-tool-choice",
            "--reasoning-parser",
            "gemma4",
            "--tool-call-parser",
            "gemma4",
            "--enable-sleep-mode",
        ]
        cmd.append("--enforce-eager" if FAST_BOOT else "--no-enforce-eager")
        return cmd

    @staticmethod
    def _local_url(path: str) -> str:
        return f"http://127.0.0.1:{VLLM_PORT}{path}"

    def _wait_for_health(self, requests_module: Any) -> None:
        self._wait_for_status(
            requests_module=requests_module,
            path="/health",
            timeout=STARTUP_TIMEOUT_SECONDS,
        )

    def _wait_for_status(
        self,
        requests_module: Any,
        path: str,
        timeout: int,
    ) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            process = getattr(self, "process", None)
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"vLLM process exited early with code {process.returncode}")
            try:
                response = requests_module.get(
                    self._local_url(path),
                    timeout=10,
                )
                if response.status_code == 200:
                    return
            except requests_module.RequestException:
                pass
            time.sleep(2)
        raise TimeoutError(f"Timed out waiting for {path} after {timeout} seconds")

    def _warm_up_engine(self, requests_module: Any) -> None:
        prompts = [
            "Reply with exactly the word ready.",
            "Reply with exactly the word warm.",
        ]
        for prompt in prompts:
            response = requests_module.post(
                self._local_url("/v1/chat/completions"),
                json={
                    "model": SERVED_MODEL_NAME,
                    "stream": False,
                    "max_tokens": 16,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": "You answer with one word."},
                        {"role": "user", "content": prompt},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()

    def _sleep_engine(self, requests_module: Any) -> None:
        response = requests_module.post(
            self._local_url(f"/sleep?level={SLEEP_LEVEL}"),
            timeout=60,
        )
        response.raise_for_status()
        self._wait_for_sleep_state(requests_module, sleeping=True)

    def _wake_engine(self, requests_module: Any) -> None:
        response = requests_module.post(
            self._local_url("/wake_up"),
            timeout=60,
        )
        response.raise_for_status()
        self._wait_for_sleep_state(requests_module, sleeping=False)

    def _wait_for_sleep_state(self, requests_module: Any, *, sleeping: bool) -> None:
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            response = requests_module.get(
                self._local_url("/is_sleeping"),
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            state = self._extract_sleep_state(payload)
            if state is sleeping:
                return
            time.sleep(1)
        raise TimeoutError(f"Timed out waiting for sleeping={sleeping}")

    @staticmethod
    def _extract_sleep_state(payload: Any) -> bool:
        if isinstance(payload, bool):
            return payload
        if isinstance(payload, dict):
            if "is_sleeping" in payload:
                return bool(payload["is_sleeping"])
            if "sleeping" in payload:
                return bool(payload["sleeping"])
        raise RuntimeError(f"Unexpected /is_sleeping payload: {payload!r}")


@app.function(
    image=proxy_image,
    timeout=PUBLIC_PROXY_TIMEOUT_SECONDS,
    scaledown_window=SCALEDOWN_WINDOW_SECONDS,
)
@modal.asgi_app(label=PUBLIC_ENDPOINT_LABEL)
def public_api():
    from fastapi import FastAPI, HTTPException
    from starlette.responses import Response, StreamingResponse

    api = FastAPI(title="Modal vLLM Public Proxy")

    async def resolve_base_url() -> str:
        urls = await VLLMServer.get_urls.aio()
        if not urls:
            raise HTTPException(status_code=503, detail="No vLLM server URL is available")
        return next(iter(urls.values()))

    async def wait_for_upstream(base_url: str) -> None:
        timeout = aiohttp.ClientTimeout(total=15)
        deadline = time.monotonic() + REMOTE_PROBE_TIMEOUT_SECONDS
        async with aiohttp.ClientSession(base_url=base_url, timeout=timeout) as session:
            while time.monotonic() < deadline:
                try:
                    async with session.get("/health") as response:
                        if response.status == 200:
                            return
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(2)
        raise HTTPException(status_code=504, detail="Timed out waiting for the vLLM server")

    def filter_response_headers(headers: Any) -> dict[str, str]:
        excluded = {
            "connection",
            "content-length",
            "content-encoding",
            "transfer-encoding",
        }
        return {
            key: value
            for key, value in headers.items()
            if key.lower() not in excluded
        }

    async def proxy_json_request(
        *,
        path: str,
        method: str,
        wait_for_health: bool,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> Response:
        base_url = await resolve_base_url()
        if wait_for_health:
            await wait_for_upstream(base_url)

        timeout = aiohttp.ClientTimeout(total=PUBLIC_PROXY_TIMEOUT_SECONDS)

        async with aiohttp.ClientSession(base_url=base_url, timeout=timeout) as session:
            async with session.request(method, path, data=body, headers=headers) as upstream:
                payload = await upstream.read()
                return Response(
                    content=payload,
                    status_code=upstream.status,
                    media_type=upstream.headers.get("Content-Type"),
                    headers=filter_response_headers(upstream.headers),
                )

    @api.get("/health")
    async def health():
        return await proxy_json_request(
            path="/health",
            method="GET",
            wait_for_health=True,
        )

    @api.get("/v1/models")
    async def models():
        return await proxy_json_request(
            path="/v1/models",
            method="GET",
            wait_for_health=True,
        )

    @api.post("/v1/chat/completions")
    async def chat_completions(payload: dict[str, Any]):
        body = json.dumps(payload).encode()
        base_url = await resolve_base_url()
        await wait_for_upstream(base_url)
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if payload.get("stream") else "application/json",
        }
        timeout = aiohttp.ClientTimeout(total=PUBLIC_PROXY_TIMEOUT_SECONDS)

        if not payload.get("stream"):
            async with aiohttp.ClientSession(base_url=base_url, timeout=timeout) as session:
                async with session.post(
                    "/v1/chat/completions",
                    data=body,
                    headers=headers,
                ) as upstream:
                    content = await upstream.read()
                    return Response(
                        content=content,
                        status_code=upstream.status,
                        media_type=upstream.headers.get("Content-Type"),
                        headers=filter_response_headers(upstream.headers),
                    )

        session = aiohttp.ClientSession(base_url=base_url, timeout=timeout)
        upstream = await session.post(
            "/v1/chat/completions",
            data=body,
            headers=headers,
        )
        if upstream.status >= 400:
            detail = await upstream.read()
            await session.close()
            return Response(
                content=detail,
                status_code=upstream.status,
                media_type=upstream.headers.get("Content-Type"),
                headers=filter_response_headers(upstream.headers),
            )

        async def event_stream():
            try:
                async for chunk in upstream.content.iter_any():
                    if chunk:
                        yield chunk
            finally:
                upstream.close()
                await session.close()

        return StreamingResponse(
            event_stream(),
            status_code=upstream.status,
            media_type=upstream.headers.get("Content-Type", "text/event-stream"),
            headers=filter_response_headers(upstream.headers),
        )

    return api


@app.local_entrypoint()
async def test(
    content: str = "Explain singular value decomposition in simple terms.",
    twice: bool = True,
) -> None:
    urls = await VLLMServer.get_urls.aio()
    if not urls:
        raise RuntimeError("No server URLs were returned by Modal")

    url = next(iter(urls.values()))
    headers = {"Modal-Session-ID": str(uuid.uuid4())}
    messages = [
        {"role": "system", "content": "You answer directly and briefly."},
        {"role": "user", "content": content},
    ]

    async with aiohttp.ClientSession(base_url=url, headers=headers) as session:
        await _probe_remote_server(session)
        print(f"Sending messages to {url}:", *messages, sep="\n\t")
        await _send_request(session, SERVED_MODEL_NAME, messages)

        if twice:
            messages[0]["content"] = "You are Jar Jar Binks."
            print(f"Sending messages to {url}:", *messages, sep="\n\t")
            await _send_request(session, SERVED_MODEL_NAME, messages)


async def _probe_remote_server(session: aiohttp.ClientSession) -> None:
    deadline = time.monotonic() + REMOTE_PROBE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            async with session.get("/health", timeout=15) as response:
                if response.status == 200:
                    print(f"Successful health check for server at {session._base_url}")
                    return
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        await asyncio.sleep(2)
    raise TimeoutError("Timed out waiting for the remote server to become healthy")


async def _send_request(
    session: aiohttp.ClientSession,
    model: str,
    messages: list[dict[str, str]],
) -> None:
    payload: dict[str, Any] = {
        "messages": messages,
        "model": model,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    async with session.post("/v1/chat/completions", json=payload, headers=headers) as resp:
        async for raw in resp.content:
            resp.raise_for_status()
            line = raw.decode().strip()
            if not line or line == "data: [DONE]":
                continue
            if line.startswith("data: "):
                line = line[len("data: ") :]
            chunk = json.loads(line)
            assert chunk["object"] == "chat.completion.chunk"
            delta = chunk["choices"][0]["delta"]
            content = (
                delta.get("content")
                or delta.get("reasoning")
                or delta.get("reasoning_content")
            )
            if content:
                print(content, end="")
            else:
                print("\n", chunk)
    print()
