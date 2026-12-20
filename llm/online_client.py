import json
import logging
import os
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import replace

from app.core.config import settings
from app.tools.contracts import ToolResult
from app.tools.provider_normalization import normalize_tool_call

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 12
_UNSUPPORTED_OPENAI_FIELDS = {"logprobs", "logit_bias", "top_logprobs"}


def _record_first_token(request_state, text):
    if not text or request_state is None:
        return
    response_started = request_state.get("response_started_at")
    if response_started is not None and request_state.get("first_token_ms") is None:
        request_state["first_token_ms"] = (
            time.perf_counter() - response_started
        ) * 1000


class OnlineLLMClient:
    def __init__(self):
        self.base_url = settings.ONLINE_API_BASE_URL
        self.api_key = settings.ONLINE_API_KEY
        self.model = settings.ONLINE_MODEL
        self.timeout = settings.ONLINE_TIMEOUT_SECONDS
        self.gemini_api_key = settings.GEMINI_API_KEY
        self.gemini_model = settings.GEMINI_MODEL
        self.gemini_timeout = settings.GEMINI_TIMEOUT_SECONDS

    def is_configured(self) -> bool:
        return bool(self._provider_order())

    def _provider_order(self, prompt_length: int = 0) -> list[str]:
        groq_configured = bool(
            self.base_url.strip() and self.api_key.strip() and self.model.strip()
        )
        gemini_configured = bool(
            self.gemini_api_key.strip() and self.gemini_model.strip()
        )
        providers = []
        if prompt_length > 12000 and gemini_configured:
            providers.append("gemini")
        if groq_configured:
            providers.append("groq")
        if gemini_configured and "gemini" not in providers:
            providers.append("gemini")
        return providers

    @staticmethod
    def _clean_openai_messages(messages: list[dict]) -> list[dict]:
        cleaned = []
        for message in messages:
            cleaned_message = {
                key: value
                for key, value in message.items()
                if key != "name" and key not in _UNSUPPORTED_OPENAI_FIELDS
            }
            cleaned.append(cleaned_message)
        return cleaned

    @staticmethod
    def _read_http_error(exc: urllib.error.HTTPError) -> RuntimeError:
        return RuntimeError(f"Online HTTP error {exc.code}")

    def _groq_request(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        request_state: dict | None = None,
        response_format: dict | str | None = None,
        cancellation_event=None,
        model_override: str | None = None,
        api_key_override: str | None = None,
        base_url_override: str | None = None,
    ):
        payload = {
            "model": model_override or self.model,
            "messages": self._clean_openai_messages(messages),
            "stream": True,
        }
        if tools:
            payload["tools"] = tools
        if response_format is not None:
            payload["response_format"] = (
                response_format
                if isinstance(response_format, dict)
                else {"type": response_format}
            )
        active_base_url = (base_url_override or self.base_url).rstrip("/")
        active_api_key = api_key_override or self.api_key
        request = urllib.request.Request(
            active_base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {active_api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "User-Agent": "VESPER/1.0",
            },
            method="POST",
        )
        content = []
        tool_calls = {}
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for raw_line in response:
                    if cancellation_event is not None and cancellation_event.is_set():
                        return "".join(content), [
                            tool_calls[index] for index in sorted(tool_calls)
                        ]
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        break
                    event = json.loads(data)
                    if "error" in event:
                        raise RuntimeError("Online provider returned an error")
                    for choice in event.get("choices") or []:
                        delta = choice.get("delta") or {}
                        text = delta.get("content")
                        if text:
                            content.append(text)
                            _record_first_token(request_state, text)
                        for call in delta.get("tool_calls") or []:
                            index = call.get("index", 0)
                            current = tool_calls.setdefault(index, {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            })
                            current["id"] = call.get("id") or current["id"]
                            current["type"] = call.get("type") or current["type"]
                            function = call.get("function") or {}
                            current["function"]["name"] += function.get("name", "")
                            arguments = function.get("arguments", "")
                            if isinstance(arguments, dict):
                                arguments = json.dumps(arguments)
                            current["function"]["arguments"] += arguments
        except urllib.error.HTTPError as exc:
            raise self._read_http_error(exc) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("Online request failed") from exc
        return "".join(content), [tool_calls[index] for index in sorted(tool_calls)]

    @staticmethod
    def _gemini_contents(messages: list[dict]):
        contents = []
        system_parts = []
        call_names = {}
        for message in messages:
            role = message.get("role")
            if role == "system":
                text = message.get("content")
                if text:
                    system_parts.append({"text": str(text)})
            elif role == "assistant" and message.get("tool_calls"):
                parts = []
                for call in message["tool_calls"]:
                    function = call.get("function") or {}
                    name = function.get("name", "")
                    call_id = call.get("id", "")
                    call_names[call_id] = name
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except json.JSONDecodeError:
                            arguments = {}
                    parts.append({"functionCall": {"name": name, "args": arguments}})
                contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                call_id = message.get("tool_call_id", "")
                name = message.get("name") or call_names.get(call_id, "tool")
                try:
                    result = json.loads(message.get("content", ""))
                except (TypeError, json.JSONDecodeError):
                    result = {"result": message.get("content", "")}
                contents.append({
                    "role": "user",
                    "parts": [{"functionResponse": {"name": name, "response": result}}],
                })
            else:
                text = message.get("content")
                if text:
                    contents.append({
                        "role": "model" if role == "assistant" else "user",
                        "parts": [{"text": str(text)}],
                    })
        return contents, system_parts

    @staticmethod
    def _gemini_tools(tools: list[dict] | None):
        declarations = []
        for tool in tools or []:
            function = tool.get("function") or {}
            if function.get("name"):
                declarations.append({
                    "name": function["name"],
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters", {"type": "object"}),
                })
        return [{"functionDeclarations": declarations}] if declarations else []

    @staticmethod
    def _extract_gemini_response(response: dict):
        content = []
        tool_calls = []
        for candidate in response.get("candidates") or []:
            for part in (candidate.get("content") or {}).get("parts") or []:
                if part.get("text"):
                    content.append(part["text"])
                function_call = part.get("functionCall")
                if function_call and function_call.get("name"):
                    call_id = function_call.get("id") or f"gemini_call_{len(tool_calls)}"
                    tool_calls.append({
                        "id": str(call_id),
                        "type": "function",
                        "function": {
                            "name": function_call["name"],
                            "arguments": function_call.get("args") or {},
                        },
                    })
        return "".join(content), tool_calls

    def _gemini_request(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        stream: bool,
        request_state: dict | None = None,
        response_format: dict | str | None = None,
        cancellation_event=None,
        model_override: str | None = None,
        api_key_override: str | None = None,
    ):
        contents, system_parts = self._gemini_contents(messages)
        body: dict[str, object] = {"contents": contents}
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        declarations = self._gemini_tools(tools)
        if declarations:
            body["tools"] = declarations
        if response_format is not None:
            body["generationConfig"] = {
                "responseMimeType": (
                    response_format
                    if isinstance(response_format, str)
                    else response_format.get("type", "text")
                )
            }
        action = "streamGenerateContent" if stream else "generateContent"
        query = "?alt=sse" if stream else ""
        model = urllib.parse.quote(model_override or self.gemini_model, safe="-")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:{action}{query}"
        )
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "x-goog-api-key": api_key_override or self.gemini_api_key,
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if stream else "application/json",
                "User-Agent": "VESPER/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.gemini_timeout) as response:
                if not stream:
                    result = json.loads(response.read().decode("utf-8"))
                    text, calls = self._extract_gemini_response(result)
                    _record_first_token(request_state, text)
                    return text, calls
                content = []
                tool_calls = []
                for raw_line in response:
                    if cancellation_event is not None and cancellation_event.is_set():
                        return "".join(content), tool_calls
                    line = raw_line.decode("utf-8").strip()
                    if line.startswith("data:"):
                        line = line[5:].strip()
                    if not line or line == "[DONE]":
                        continue
                    text, calls = self._extract_gemini_response(json.loads(line))
                    _record_first_token(request_state, text)
                    content.append(text)
                    tool_calls.extend(calls)
                unique_calls = []
                seen = set()
                for call in tool_calls:
                    key = (
                        call["function"]["name"],
                        json.dumps(call["function"]["arguments"], sort_keys=True),
                    )
                    if key not in seen:
                        seen.add(key)
                        unique_calls.append(call)
                return "".join(content), unique_calls
        except urllib.error.HTTPError as exc:
            raise self._read_http_error(exc) from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError("Gemini request failed") from exc

    @staticmethod
    def _tool_key(name: str, arguments: dict) -> tuple[str, str]:
        return name, json.dumps(arguments, sort_keys=True, ensure_ascii=False)

    def generate_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        tool_orchestrator=None,
        tool_executor=None,
        *,
        task: str = "response",
        memory_context: str = "",
        environment_context: str = "",
        response_format: dict | str | None = None,
        cancellation_event=None,
        request_state: dict | None = None,
        provider: str | None = None,
        model_override: str | None = None,
        api_key_override: str | None = None,
        base_url_override: str | None = None,
    ):
        """Stream a response from an online provider.

        `provider` pins a single backend ("groq" or "gemini"). This is how the
        explicit model switch expresses "use this provider and nothing else":
        no ordering, no fallback to the other online provider, and no Ollama.
        """
        if tool_executor is not None:
            raise ValueError("Custom tool callbacks are disabled; provide the central orchestrator")
        from app.tools.orchestrator import ToolOrchestrator
        if tool_orchestrator is not None and not isinstance(tool_orchestrator, ToolOrchestrator):
            raise TypeError("Tool calls require a ToolOrchestrator")

        prompt_length = sum(
            len(str(message.get("content", "")))
            for message in messages
        )
        providers = self._provider_order(prompt_length)
        if provider:
            if provider in {"groq", "nvidia"} and (api_key_override or provider == "nvidia"):
                providers = [provider]
            elif provider == "gemini" and api_key_override:
                providers = ["gemini"]
            else:
                providers = [p for p in providers if p == provider]
            if not providers:
                raise RuntimeError(
                    f"Requested online provider '{provider}' is not configured"
                )
        if not providers:
            raise RuntimeError("Online LLM is not configured")

        working_messages = [dict(message) for message in messages]
        failures = []
        chrome_browser_tools = {
            "google_search", "play_youtube", "search_youtube",
            "open_url", "open_website", "open_chrome",
            "browser_navigate", "browser_new_tab",
        }
        for provider_index, provider in enumerate(providers):
            if model_override:
                model = model_override
            elif provider == "groq":
                model = self.model
            elif provider == "nvidia":
                model = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
            else:
                model = self.gemini_model
            fallback = provider_index > 0
            try:
                response_messages = [dict(message) for message in working_messages]
                active_tools = list(tools) if tools is not None else None
                browser_action_executed = False
                for round_number in range(MAX_TOOL_ROUNDS):
                    started = time.perf_counter()
                    logger.info(
                        "[LLM] provider=online_api backend=%s model=%s "
                        "task=%s fallback=%s status=started",
                        provider,
                        model,
                        task,
                        str(fallback).lower(),
                    )
                    try:
                        if provider in {"groq", "nvidia"}:
                            nv_key = os.getenv("NVIDIA_API_KEY", "").strip() if provider == "nvidia" else None
                            nv_url = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").strip() if provider == "nvidia" else None
                            text, calls = self._groq_request(
                                response_messages,
                                active_tools,
                                request_state,
                                response_format=response_format,
                                cancellation_event=cancellation_event,
                                model_override=model,
                                api_key_override=api_key_override or nv_key,
                                base_url_override=base_url_override or nv_url,
                            )
                        else:
                            text, calls = self._gemini_request(
                                response_messages,
                                active_tools,
                                stream=(round_number == 0),
                                request_state=request_state,
                                response_format=response_format,
                                cancellation_event=cancellation_event,
                                model_override=model,
                                api_key_override=api_key_override,
                            )
                    except Exception as exc:
                        logger.warning(
                            "[LLM] provider=online_api backend=%s model=%s "
                            "task=%s fallback=%s status=failed duration_ms=%.1f error=%s",
                            provider,
                            model,
                            task,
                            str(fallback).lower(),
                            (time.perf_counter() - started) * 1000,
                            exc,
                        )
                        raise
                    logger.info(
                        "[LLM] provider=online_api backend=%s model=%s "
                        "task=%s fallback=%s status=success duration_ms=%.1f",
                        provider,
                        model,
                        task,
                        str(fallback).lower(),
                        (time.perf_counter() - started) * 1000,
                    )
                    if request_state is not None:
                        request_state.update({
                            "provider": "online_api",
                            "backend": provider,
                            "model": model,
                            "fallback": fallback,
                        })
                    if not calls:
                        if text and request_state is not None:
                            request_state["llm_output_started"] = True
                        yield text
                        return
                    if tool_orchestrator is None:
                        raise RuntimeError("Tool calls were returned without an authorized executor")
                    normalized_batch_calls = []
                    for index, raw_call in enumerate(calls):
                        call = dict(raw_call) if isinstance(raw_call, dict) else raw_call
                        if isinstance(call, dict) and (
                            not call.get("id") or str(call.get("id")).startswith("gemini_call_")
                        ):
                            call["id"] = f"{provider}_{round_number}_{index}_{uuid.uuid4().hex[:8]}"
                        normalized_batch_calls.append(call)
                    response_messages.append({
                        "role": "assistant",
                        "content": text,
                        "tool_calls": normalized_batch_calls,
                    })
                    executed_calls = {}
                    for index, call in enumerate(normalized_batch_calls):
                        if cancellation_event is not None and cancellation_event.is_set():
                            return
                        tool_call = normalize_tool_call(call, provider, index=index)
                        tool_call = replace(
                            tool_call, metadata={**tool_call.metadata, "round": round_number}
                        )
                        name = tool_call.tool_name
                        arguments = tool_call.arguments

                        key = self._tool_key(name, arguments)
                        if key not in executed_calls:
                            redundant_chrome = (
                                name == "open_application"
                                and str(arguments.get("app_name", "")).lower() == "chrome"
                                and (
                                    any(
                                        (item.get("function") or {}).get("name") in chrome_browser_tools
                                        for item in normalized_batch_calls
                                    )
                                    or browser_action_executed
                                )
                            )
                            # Call executor with ToolCall object, expect ToolResult
                            result_data = (
                                ToolResult(tool_call.call_id, name, True,
                                           "Skipped redundant Chrome launch", status="succeeded")
                                if redundant_chrome
                                else tool_orchestrator.dispatch(tool_call)
                            )
                            if name in chrome_browser_tools:
                                browser_action_executed = True
                            if (
                                name == "discover_tools"
                                and result_data.success
                                and isinstance(result_data.output, dict)
                            ):
                                discovered_names = [
                                    item.get("name")
                                    for item in (result_data.output.get("tools") or [])
                                    if isinstance(item, dict) and item.get("name")
                                ]
                                if discovered_names:
                                    if active_tools is None:
                                        active_tools = []
                                    existing_names = {
                                        (t.get("function") or {}).get("name")
                                        for t in active_tools
                                    }
                                    extra_schemas = tool_orchestrator.authorized_schemas(
                                        "", include=discovered_names,
                                        limit=max(len(discovered_names) + 8, 24),
                                    )
                                    for schema in extra_schemas:
                                        s_name = (schema.get("function") or {}).get("name")
                                        if s_name and s_name in discovered_names and s_name not in existing_names:
                                            active_tools.append(schema)
                                            existing_names.add(s_name)
                            executed_calls[key] = json.dumps({
                                "ok": result_data.success,
                                "status": result_data.status,
                                "result": result_data.output,
                                "error": result_data.error,
                                "error_code": result_data.error_code,
                                "confirmation_id": result_data.metadata.get("confirmation_id"),
                                "confirmation_command": result_data.metadata.get("confirmation_command"),
                            }, ensure_ascii=False)

                        response_messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.call_id,
                            "name": tool_call.tool_name,
                            "content": executed_calls[key],
                        })
                else:
                    yield "I completed the authorized tool-call limit; the overall request may need another step."
                    return
            except Exception as exc:
                failures.append(exc)

        if failures:
            raise RuntimeError(
                f"Online providers failed ({len(failures)} attempts)"
            ) from failures[-1]
        raise RuntimeError("No online provider was available")

    def generate_for_task(
        self,
        messages: list[dict],
        task: str,
        memory_context: str = "",
        *,
        environment_context: str = "",
        response_format: dict | str | None = None,
    ) -> str:
        """Non-streaming single-call generation for controlled tasks."""
        return "".join(
            self.generate_stream(
                messages,
                tools=None,
                task=task,
                memory_context=memory_context,
                environment_context=environment_context,
                response_format=response_format,
            )
        ).strip()
