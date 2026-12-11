from pathlib import Path

from pydantic import ValidationError

from backend.integrations.base import PolicySourceError
from backend.schemas.policies import PolicyDocument


_POLICY_PATH = Path(__file__).with_name("politicas.md")


class DulceMartinaPolicyAdapter:
    def fetch_policies(self) -> list[PolicyDocument]:
        try:
            content = _POLICY_PATH.read_text(encoding="utf-8-sig")
            return [PolicyDocument(
                external_document_id="politicas-generales",
                title="Políticas de DulceMartina",
                content=content,
            )]
        except FileNotFoundError as error:
            raise PolicySourceError(
                "Falta politicas.md para DulceMartina. Agregá las políticas locales según el README."
            ) from error
        except (OSError, UnicodeError, ValidationError) as error:
            raise PolicySourceError("No se pudo cargar el documento politicas.md de DulceMartina.") from error
