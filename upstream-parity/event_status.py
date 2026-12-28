"""Classify only the final OpenHands 0.56 controller state, never agent text."""


class ProviderFailure(ValueError):
    """Provider or transport failure, even if an earlier request succeeded."""


def event_status(state, reason):
    """Distinguish graded stops from infrastructure errors without logging private reasons."""
    if state == "rate_limited":
        raise ProviderFailure("OpenHands stopped at a provider rate limit")
    if state != "error":
        return state
    if not isinstance(reason, str):
        raise ValueError("Malformed OpenHands error reason")

    # AgentController._react_to_exception uses either an exception class
    # followed by ': ...' or a RuntimeStatus value when callbacks are enabled.
    kind = reason.partition(":")[0]
    if kind in ("LLMContextWindowExceedError", "ContextWindowExceededError", "ContextLengthExceededError"):
        return "context_limit"
    if kind in ("ContentPolicyViolationError", "STATUS$ERROR_LLM_CONTENT_POLICY_VIOLATION"):
        return "refusal"
    if kind == "BadRequestError":
        if any(code in reason for code in ("context_length_exceeded", "context_window_exceeded",
                                           "max_tokens_exceeded")):
            return "context_limit"
        if any(code in reason for code in ("ContentPolicyViolationError", "content_policy_violation",
                                           "content_filter")):
            return "refusal"
    if kind in (
        "APIConnectionError", "APIError", "APITimeoutError", "AuthenticationError",
        "BadRequestError", "InternalServerError", "NotFoundError", "PermissionDeniedError",
        "RateLimitError", "ServiceUnavailableError", "Timeout", "UnsupportedParamsError",
        "STATUS$ERROR_LLM_AUTHENTICATION", "STATUS$ERROR_LLM_SERVICE_UNAVAILABLE",
        "STATUS$ERROR_LLM_INTERNAL_SERVER_ERROR", "STATUS$ERROR_LLM_OUT_OF_CREDITS",
        "CHAT_INTERFACE$AGENT_RATE_LIMITED_STOPPED_MESSAGE",
    ):
        raise ProviderFailure("OpenHands reported a provider or transport failure")
    return state
