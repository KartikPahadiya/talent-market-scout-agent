import json
from typing import Any, TypeVar

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from app.config import Settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class ModelConfigurationError(RuntimeError):
    """Raised when the configured model provider cannot be used."""


def make_model(settings: Settings, *, small: bool) -> Any:
    api_key = settings.selected_api_key
    if not api_key:
        key_name = {
            "openrouter": "OPENROUTER_API_KEY",
            "nvidia": "NVIDIA_API_KEY",
            "gemini": "GEMINI_API_KEY",
        }[settings.llm_provider]
        raise ModelConfigurationError(f"Set {key_name} to use the configured LLM provider.")

    model_name = settings.selected_small_model if small else settings.selected_main_model
    if settings.llm_provider == "gemini":
        return ChatGoogleGenerativeAI(model=model_name, api_key=api_key, temperature=0)

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=settings.selected_base_url,
        temperature=0,
        timeout=settings.request_timeout_seconds,
        max_retries=1,
    )


def make_guardrail_model(settings: Settings) -> Any:
    """Use Groq for per-turn guardrails when GROQ_API_KEY is configured."""
    api_key = settings.selected_groq_api_key
    if not api_key:
        return make_model(settings, small=True)
    return ChatOpenAI(
        model=settings.groq_guardrail_model,
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        temperature=0,
        timeout=settings.request_timeout_seconds,
        max_retries=1,
    )


def invoke_json(
    model: Any,
    schema: type[SchemaT],
    system_prompt: str,
    user_prompt: str,
    *,
    fallback_model: str | None = None,
    structured_method: str | None = None,
) -> SchemaT:
    """Request schema-constrained output and validate the resulting Pydantic value."""
    is_gemini = isinstance(model, ChatGoogleGenerativeAI)
    method = structured_method or ("json_schema" if is_gemini else "function_calling")
    messages = [("system", system_prompt), ("human", user_prompt)]
    structured_kwargs = {"strict": False} if method == "json_schema" and not is_gemini else {}
    structured_model = model.with_structured_output(
        schema,
        method=method,
        include_raw=True,
        **structured_kwargs,
    )
    try:
        return _validated_result(structured_model.invoke(messages), schema)
    except (ValueError, ValidationError) as first_error:
        # Do not retry transport, quota, or provider errors. Retry only malformed output.
        if is_gemini or method == "json_schema":
            repair_messages = [
                *messages,
                (
                    "human",
                    "Your last response did not satisfy the required structured schema. "
                    "Return a corrected response now. Use only facts from the provided input; "
                    "use empty arrays or explicit uncertainty instead of placeholders.",
                ),
            ]
            try:
                return _validated_result(structured_model.invoke(repair_messages), schema)
            except (ValueError, ValidationError) as retry_error:
                raise ValueError(
                    f"{schema.__name__} structured output remained invalid after one repair attempt."
                ) from retry_error

    # Some OpenRouter free models omit the requested call. Retry only that
    # exceptional case on a free constrained-decoding model that returns the tool.
    if not fallback_model:
        repair_messages = [
            *messages,
            (
                "human",
                "Your last response did not satisfy the required structured schema. "
                "Return a corrected response now. Use only facts from the provided input; "
                "use empty arrays or explicit uncertainty instead of placeholders.",
            ),
        ]
        try:
            return _validated_result(structured_model.invoke(repair_messages), schema)
        except (ValueError, ValidationError) as retry_error:
            raise ValueError(
                f"{schema.__name__} structured output remained invalid after one repair attempt."
            ) from retry_error
    fallback = ChatOpenAI(
        model=fallback_model,
        api_key=model.openai_api_key,
        base_url=model.openai_api_base,
        temperature=0,
        timeout=model.request_timeout,
        max_retries=1,
    )
    fallback_structured = fallback.with_structured_output(
        schema,
        method="function_calling",
        include_raw=True,
    )
    try:
        return _validated_result(fallback_structured.invoke(messages), schema)
    except (ValueError, ValidationError) as exc:
        raise ValueError(f"{schema.__name__} structured output failed on the configured and fallback models.") from exc


def _validated_result(result: Any, schema: type[SchemaT]) -> SchemaT:
    if isinstance(result, schema):
        return result
    if isinstance(result, dict) and "raw" in result:
        parsed = result.get("parsed")
        if isinstance(parsed, schema):
            return parsed
        if isinstance(parsed, dict):
            return schema.model_validate(parsed)
        raw = result.get("raw")
        args = _tool_arguments(raw, schema.__name__)
        if args is not None:
            return schema.model_validate(args)
        parser_error = result.get("parsing_error")
        error_name = type(parser_error).__name__ if parser_error else "no tool call returned"
        raise ValueError(f"{schema.__name__} structured output unavailable ({error_name}).")
    if isinstance(result, dict):
        return schema.model_validate(result)
    raise ValueError(f"{schema.__name__} structured output had unexpected type {type(result).__name__}.")


def _tool_arguments(message: object, expected_name: str) -> dict | None:
    calls = getattr(message, "tool_calls", None) or []
    for call in calls:
        if isinstance(call, dict):
            name = call.get("name")
            args = call.get("args")
        else:
            name = getattr(call, "name", None)
            args = getattr(call, "args", None)
        if name and name != expected_name:
            continue
        if isinstance(args, dict):
            return args
        if isinstance(args, str):
            parsed = _decode_json_object(args)
            if parsed is not None:
                return parsed

    additional = getattr(message, "additional_kwargs", {}) or {}
    raw_calls = additional.get("tool_calls", []) if isinstance(additional, dict) else []
    for call in raw_calls:
        function = call.get("function", {}) if isinstance(call, dict) else {}
        name = function.get("name")
        if name and name != expected_name:
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            parsed = _decode_json_object(arguments)
            if parsed is not None:
                return parsed
    return None


def _decode_json_object(value: str) -> dict | None:
    text = value.strip()
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            decoded = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return decoded if isinstance(decoded, dict) else None

