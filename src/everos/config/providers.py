"""Connection settings for named providers in everos.toml."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
)

ProviderName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")]
EndpointAuth = Literal["bearer", "none"]


class ProviderReference(BaseModel):
    """Optional connection selection at the chat default or task level."""

    provider_ref: ProviderName | None = None
    endpoint: ProviderName | None = None

    @field_validator("provider_ref", "endpoint", mode="before")
    @classmethod
    def _blank_reference_inherits(cls, value: object) -> object:
        return None if value == "" else value


class ProviderEndpoint(BaseModel):
    """A named wire protocol and its HTTP base URL."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    api_type: Literal["openai", "deepinfra_rerank", "vllm_rerank", "dashscope_rerank"]
    base_url: str
    auth: EndpointAuth = "bearer"

    @field_validator("base_url")
    @classmethod
    def _http_url(cls, value: str) -> str:
        if value.lower().startswith(("http://", "https://")):
            try:
                AnyHttpUrl(value)
                return value
            except ValueError:
                pass
        raise ValueError("expected an absolute HTTP or HTTPS base URL")


class ProviderSettings(BaseModel):
    """Credentials and named endpoints shared by references to this provider."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    api_key: SecretStr | None = None
    headers: dict[str, SecretStr] = Field(default_factory=dict)
    endpoints: dict[ProviderName, ProviderEndpoint]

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
