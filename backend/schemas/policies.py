from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator


NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class PolicyDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    external_document_id: NonEmpty
    title: NonEmpty
    content: str
    source_url: str | None = None

    @field_validator("content")
    @classmethod
    def normalize_newlines(cls, content: str) -> str:
        if not content.strip():
            raise ValueError("El documento de políticas está vacío.")
        return content.replace("\r\n", "\n").replace("\r", "\n")
