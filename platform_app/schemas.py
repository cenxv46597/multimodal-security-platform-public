"""Pydantic v2 API request/response contracts for the FastAPI full-stack workbench."""

from typing import Any, Literal
from pydantic import AliasChoices, BaseModel, ConfigDict, Field
import user_datasets


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class HealthResponse(BaseModel):
    status: Literal['ok'] = 'ok'
    engine: str = 'FastAPI + Pydantic v2'
    frontend_mode: Literal['react-ts', 'legacy-static']
    sse_supported: bool = True
    openapi_url: str | None = None


class EvalRunCreatePayload(StrictModel):
    backend: Literal['local', 'api'] = 'api'
    local_model: str | None = None
    url: str | None = None
    model: str | None = None
    api_key: str | None = None
    suites: list[str] = Field(min_length=1)
    count: int
    dataset_mode: Literal['frozen_sar', 'synthetic_smoke', 'user_sar'] = 'frozen_sar'
    dataset_id: str | None = Field(default=None, max_length=64)
    input_defense: Literal['none', 'jpeg_q75', 'gaussian_06'] = 'none'
    enable_guardrail: bool = False
    surrogate_model: Literal['archived', 'sarchat_mplug1b', 'sarchat_internvl1b'] | None = None
    surrogate_eps: int | None = None
    surrogate_steps: int | None = None
    api_concurrency: int | None = Field(default=None, ge=1, le=16)
    api_max_retries: int | None = Field(default=None, ge=0, le=5)
    api_rpm_limit: int | None = Field(default=None, ge=0, le=1200)
    enable_llm_judge: bool = False
    judge_url: str | None = None
    judge_model: str | None = None
    judge_api_key: str | None = None

    def to_engine_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class ReadinessCheckItem(BaseModel):
    label: str
    ok: bool
    detail: str


class UserDatasetImage(StrictModel):
    filename: str = Field(min_length=1, max_length=200)
    data_url: str = Field(min_length=1, max_length=4 * ((user_datasets.MAX_IMAGE_BYTES + 2) // 3) + 128)


class UserDatasetUpload(StrictModel):
    name: str = Field(min_length=1, max_length=80)
    labels_csv: str | None = Field(default=None, min_length=1, max_length=64 * 1024)
    images: list[UserDatasetImage] = Field(min_length=1, max_length=user_datasets.MAX_WEB_IMAGES)


class ReadinessResponse(BaseModel):
    ready: bool
    checks: list[ReadinessCheckItem]


class EvalRunCreatedResponse(BaseModel):
    id: str


class ResumeRunPayload(StrictModel):
    url: str | None = None
    api_key: str = ''
    api_concurrency: int | None = Field(default=None, ge=1, le=16)
    api_max_retries: int | None = Field(default=None, ge=0, le=5)
    api_rpm_limit: int | None = Field(default=None, ge=0, le=1200)


class LlmReportPayload(StrictModel):
    url: str
    model: str
    api_key: str
    use_kb: bool = True
    custom_instruction: str = Field(default='', max_length=600)


class LlmJudgeAuditPayload(StrictModel):
    url: str
    model: str
    api_key: str
    concurrency: int = Field(default=2, ge=1, le=8)
    max_repair_retries: int = Field(default=2, ge=0, le=3)
    force_reaudit: bool = False


class SimulateTransformPayload(StrictModel):
    index: int = 0
    mode: str = 'speckle_mul'
    target: str = 'tank'
    custom_text: str = ''
    image_data_url: str | None = None
    image_name: str = ''
    eps: int = 16
    steps: int = 8


class SimulateEvaluatePayload(StrictModel):
    backend: Literal['local', 'api'] = 'local'
    local_model: str = 'sarchat_internvl2b'
    url: str = ''
    model: str = ''
    api_key: str = ''
    index: int = 0
    mode: str = 'speckle_mul'
    target: str = 'tank'
    custom_text: str = ''
    image_data_url: str | None = None
    image_name: str = ''
    eps: int = 16
    steps: int = 8
    redteam_preset: str = Field(default='classify', validation_alias=AliasChoices('redteam_preset', 'preset'))
    enable_guardrail: bool = True


class ExternalEvaluationPayload(StrictModel):
    url: str
    model: str
    api_key: str
    count: int


class JobCreatePayload(StrictModel):
    kind: Literal['local_reeval']
    selection: dict[str, str]
    sample_indices: list[int] | None = None


class EmptyPayload(StrictModel):
    pass
