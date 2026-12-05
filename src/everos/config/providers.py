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
EndpointApiType = Literal[
    "openai", "deepinfra_rerank", "vllm_rerank", "dashscope_rerank"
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
    base_url: ProviderBaseUrl = Field(repr=False)
    auth: EndpointAuth = "bearer"


class ProviderSettings(BaseModel):
    """Credentials shared by a single OpenAI-compatible URL or named endpoints."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    api_key: SecretStr | None = None
    headers: dict[str, SecretStr] = Field(default_factory=dict)
    base_url: ProviderBaseUrl | None = Field(default=None, repr=False)
    endpoints: dict[ProviderName, ProviderEndpoint] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_endpoint_form(self) -> Self:
        if self.base_url is None and "endpoints" not in self.model_fields_set:
            raise ValueError("a provider needs a base_url or an endpoints table")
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
