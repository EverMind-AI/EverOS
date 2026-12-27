"""Connection settings for named providers in everos.toml."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import (
    AfterValidator,
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

ProviderName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")]
EndpointAuth = Literal["bearer", "none"]
ProviderCapability = Literal["chat", "embedding", "rerank", "vision", "audio"]
Capabilities = Annotated[frozenset[ProviderCapability], Field(min_length=1)]
EndpointApiType = Literal[
    "openai", "litellm", "deepinfra_rerank", "vllm_rerank", "dashscope_rerank"
]


def _http_url(value: str) -> str:
    if value.lower().startswith(("http://", "https://")):
        try:
            AnyHttpUrl(value)
            return value
        except ValueError:
            pass
    raise ValueError("expected an absolute HTTP or HTTPS base URL")


ProviderBaseUrl = Annotated[str, AfterValidator(_http_url)]


def _native_capabilities(api_type: EndpointApiType) -> frozenset[ProviderCapability]:
    if api_type == "openai":
        return frozenset({"chat", "embedding", "vision", "audio"})
    if api_type == "litellm":
        return frozenset({"chat", "embedding"})
    return frozenset({"rerank"})


def _validate_capabilities(
    api_type: EndpointApiType, capabilities: Capabilities
) -> None:
    allowed = _native_capabilities(api_type)
    if not capabilities <= allowed:
        raise ValueError(
            f"capabilities for {api_type} must be drawn from {sorted(allowed)}"
        )


class ProviderReference(BaseModel):
    """Optional selection of a named provider and endpoint."""

    provider_ref: ProviderName | None = None
    endpoint: ProviderName | None = None

    @field_validator("provider_ref", "endpoint", mode="before")
    @classmethod
    def _blank_reference_inherits(cls, value: object) -> object:
        return None if value == "" else value


class ProviderEndpoint(BaseModel):
    """A named wire protocol and its HTTP base URL."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    api_type: EndpointApiType = "openai"
    capabilities: Capabilities | None = None
    base_url: ProviderBaseUrl = Field(repr=False)
    auth: EndpointAuth = "bearer"

    @model_validator(mode="after")
    def _compatible_capabilities(self) -> Self:
        if self.api_type == "litellm" and self.auth != "bearer":
            raise ValueError("LiteLLM endpoints require explicit API-key auth")
        if self.capabilities is not None:
            _validate_capabilities(self.api_type, self.capabilities)
        return self

    def offers(self, capability: ProviderCapability) -> bool:
        """An omitted list keeps all roles supported by the endpoint format."""
        return capability in (self.capabilities or _native_capabilities(self.api_type))


class ProviderSettings(BaseModel):
    """Credentials shared by a preset, one compatible URL or named endpoints."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    api_key: SecretStr | None = None
    headers: dict[str, SecretStr] = Field(default_factory=dict)
    preset: Literal["deepinfra", "dashscope", "openrouter", "trustedrouter"] | None = (
        None
    )
    base_url: ProviderBaseUrl | None = Field(default=None, repr=False)
    capabilities: Capabilities | None = None
    endpoints: dict[ProviderName, ProviderEndpoint] = Field(default_factory=dict)

    @property
    def resolved_endpoints(self) -> dict[str, ProviderEndpoint]:
        """Expand only explicitly selected presets, never the operator's alias."""
        if self.preset == "openrouter":
            return {"openai": ProviderEndpoint(base_url="https://openrouter.ai/api/v1")}
        if self.preset == "trustedrouter":
            return {
                "openai": ProviderEndpoint(base_url="https://api.trustedrouter.com/v1")
            }
        if self.preset == "deepinfra":
            return {
                "openai": ProviderEndpoint(
                    base_url="https://api.deepinfra.com/v1/openai"
                ),
                "rerank": ProviderEndpoint(
                    base_url="https://api.deepinfra.com/v1/inference",
                    api_type="deepinfra_rerank",
                ),
            }
        if self.preset == "dashscope":
            return {
                "openai": ProviderEndpoint(
                    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                ),
                "rerank": ProviderEndpoint(
                    base_url="https://dashscope.aliyuncs.com",
                    api_type="dashscope_rerank",
                ),
            }
        return self.endpoints

    @model_validator(mode="after")
    def _one_endpoint_form(self) -> Self:
        if self.preset is not None:
            if (
                self.base_url is not None
                or self.endpoints
                or self.capabilities is not None
            ):
                raise ValueError("a preset supplies its own URLs and capabilities")
            if self.preset == "trustedrouter" and not any(
                name.lower() == "x-title" for name in self.headers
            ):
                self.headers["X-Title"] = SecretStr("EverOS")
            return self
        if self.capabilities is not None:
            if self.base_url is None:
                raise ValueError("declare capabilities on each named endpoint")
            _validate_capabilities("openai", self.capabilities)
        if self.base_url is None and "endpoints" not in self.model_fields_set:
            raise ValueError(
                "a provider needs a base_url, an endpoints table or a preset"
            )
        if self.base_url is not None and self.endpoints:
            raise ValueError("set either base_url or named endpoints on the provider")
        return self

    @field_validator("api_key")
    @classmethod
    def _blank_key(cls, value: SecretStr | None) -> SecretStr | None:
        return value if value and value.get_secret_value().strip() else None

    @field_validator("headers")
    @classmethod
    def _reserve_authorization(
        cls, value: dict[str, SecretStr]
    ) -> dict[str, SecretStr]:
        if any(name.lower() == "authorization" for name in value):
            raise ValueError(
                "Authorization is reserved for the endpoint's auth setting"
            )
        return value
