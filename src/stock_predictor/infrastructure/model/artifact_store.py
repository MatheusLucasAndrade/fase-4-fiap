from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib

try:
    import torch
except Exception:
    torch = None

from http import HTTPStatus

from stock_predictor.domain.entities import LoadedModelArtifact, ModelArtifact
from stock_predictor.exceptions import ModelNotFoundError
from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("ArtifactStore")


class TorchArtifactStore:

    def __init__(
        self,
        root_dir: Path,
        model_factory: Callable[[dict[str, Any]], torch.nn.Module],
        retention_policy: int = 5,
    ) -> None:
        self._root_dir = root_dir
        self._model_factory = model_factory
        self._retention_policy = retention_policy
        self._root_dir.mkdir(parents=True, exist_ok=True)

    def save(self, model: Any, scaler: Any, metadata: dict[str, Any]) -> ModelArtifact:
        logger.info("salvando artefato", status=HTTPStatus.OK)

        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y%m%dT%H%M%S") + f"_{now.microsecond:06d}Z"
        model_name = str(metadata["model_name"])
        stem = f"{model_name}_{timestamp}"

        model_path = self._root_dir / f"{stem}.pt"
        scaler_path = self._root_dir / f"{stem}_scaler.joblib"
        metadata_path = self._root_dir / f"{stem}.json"

        metadata_to_store = dict(metadata)
        if torch is not None and hasattr(model, "state_dict"):

            torch.save({"state_dict": model.state_dict()}, model_path)
            metadata_to_store.update(
                {"model_type": "torch", "model_path": str(model_path)}
            )
        else:

            model_path = self._root_dir / f"{stem}.joblib"
            joblib.dump(model, model_path)
            metadata_to_store.update(
                {"model_type": "joblib", "model_path": str(model_path)}
            )

        joblib.dump(scaler, scaler_path)
        metadata_to_store.update(
            {"scaler_path": str(scaler_path), "metadata_path": str(metadata_path)}
        )
        metadata_path.write_text(
            json.dumps(metadata_to_store, indent=2, default=str), encoding="utf-8"
        )

        deleted = self._cleanup_old_artifacts(model_name)

        logger.info("artefato salvo", status=HTTPStatus.OK)

        return ModelArtifact(
            model_path=str(model_path),
            scaler_path=str(scaler_path),
            metadata_path=str(metadata_path),
            metadata=metadata_to_store,
        )

    def load_latest(self, model_name: str) -> LoadedModelArtifact:
        metadata_files = sorted(
            self._root_dir.glob(f"{model_name}_*.json"),
            key=lambda path: path.name,
        )
        if not metadata_files:
            logger.warning(
                f"nenhum artefato encontrado para {model_name}",
                status=HTTPStatus.NOT_FOUND,
            )
            raise ModelNotFoundError(model_name)

        metadata_path = metadata_files[-1]
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        model_type = metadata.get("model_type", "torch")
        model_path = self._resolve_artifact_path(metadata["model_path"])
        scaler_path = self._resolve_artifact_path(metadata["scaler_path"])
        if model_type == "torch" and torch is not None:
            model = self._model_factory(metadata["model_kwargs"])
            state = torch.load(model_path, map_location="cpu")
            model.load_state_dict(state["state_dict"])
            model.eval()
        else:

            model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)

        logger.info(
            f"carregado artefato mais recente para {model_name}", status=HTTPStatus.OK
        )
        return LoadedModelArtifact(model=model, scaler=scaler, metadata=metadata)

    def list_artifacts(self, model_name: str) -> list[dict[str, Any]]:
        metadata_files = sorted(
            self._root_dir.glob(f"{model_name}_*.json"),
            key=lambda path: path.name,
        )
        result: list[dict[str, Any]] = []
        for p in metadata_files:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                result.append(data)
            except Exception:
                continue
        logger.info(
            f"listados {len(result)} artefatos para {model_name}", status=HTTPStatus.OK
        )
        return result

    def load_by_stem(self, stem: str) -> LoadedModelArtifact:
        json_files = list(self._root_dir.glob(f"{stem}.json"))
        if not json_files:
            logger.warning(
                f"artefato não encontrado para stem={stem}", status=HTTPStatus.NOT_FOUND
            )
            raise ModelNotFoundError(stem)
        metadata = json.loads(json_files[0].read_text(encoding="utf-8"))
        model_type = metadata.get("model_type", "torch")
        model_path = self._resolve_artifact_path(metadata["model_path"])
        scaler_path = self._resolve_artifact_path(metadata["scaler_path"])
        if model_type == "torch" and torch is not None:
            model = self._model_factory(metadata["model_kwargs"])
            state = torch.load(model_path, map_location="cpu")
            model.load_state_dict(state["state_dict"])
            model.eval()
        else:
            model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        logger.info(f"artefato carregado para stem={stem}", status=HTTPStatus.OK)
        return LoadedModelArtifact(model=model, scaler=scaler, metadata=metadata)

    def metadata_by_stem(self, stem: str) -> dict[str, Any]:

        json_files = list(self._root_dir.glob(f"{stem}.json"))
        if not json_files:
            logger.warning(
                f"metadata não encontrada para stem={stem}", status=HTTPStatus.NOT_FOUND
            )
            raise ModelNotFoundError(stem)
        metadata = json.loads(json_files[0].read_text(encoding="utf-8"))
        logger.info(f"metadata recuperada para stem={stem}", status=HTTPStatus.OK)
        return metadata

    def _cleanup_old_artifacts(self, model_name: str) -> int:

        metadata_files = sorted(
            self._root_dir.glob(f"{model_name}_*.json"),
            key=lambda path: path.name,
        )
        if len(metadata_files) <= self._retention_policy:
            return 0

        to_delete = metadata_files[: -self._retention_policy]
        deleted_count = 0

        for metadata_file in to_delete:
            try:
                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
                model_path = self._resolve_artifact_path(metadata["model_path"])
                scaler_path = self._resolve_artifact_path(metadata["scaler_path"])

                if model_path.exists():
                    model_path.unlink()

                if scaler_path.exists():
                    scaler_path.unlink()

                metadata_file.unlink()

                deleted_count += 1
            except Exception:
                continue

        if deleted_count:
            logger.info(
                f"limpeza removeu {deleted_count} artefatos antigos para {model_name}",
                status=HTTPStatus.OK,
            )
        return deleted_count

    def tag_artifact(self, stem: str, tag: str) -> bool:

        json_files = list(self._root_dir.glob(f"{stem}.json"))
        if not json_files:
            return False

        metadata_file = json_files[0]
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if "tags" not in metadata:
            metadata["tags"] = []
        if tag not in metadata["tags"]:
            metadata["tags"].append(tag)

        metadata_file.write_text(
            json.dumps(metadata, indent=2, default=str), encoding="utf-8"
        )
        logger.info(f"artefato rotulado stem={stem} tag={tag}", status=HTTPStatus.OK)
        return True

    def get_artifacts_by_tag(self, model_name: str, tag: str) -> list[dict[str, Any]]:

        artifacts = self.list_artifacts(model_name)
        return [a for a in artifacts if tag in a.get("tags", [])]

    def cleanup_all(self, model_name: str, keep_tagged: bool = True) -> int:

        metadata_files = sorted(
            self._root_dir.glob(f"{model_name}_*.json"),
            key=lambda path: path.name,
        )

        deleted_count = 0
        for metadata_file in metadata_files:
            try:
                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

                if keep_tagged and metadata.get("tags"):
                    continue

                model_path = self._resolve_artifact_path(metadata["model_path"])
                scaler_path = self._resolve_artifact_path(metadata["scaler_path"])

                if model_path.exists():
                    model_path.unlink()
                if scaler_path.exists():
                    scaler_path.unlink()

                metadata_file.unlink()
                deleted_count += 1
            except Exception:
                continue

        if deleted_count:
            logger.info(
                f"limpeza completa removeu {deleted_count} artefatos para {model_name}",
                status=HTTPStatus.OK,
            )
        return deleted_count

    def _resolve_artifact_path(self, path_value: str) -> Path:

        candidate = Path(path_value)
        if candidate.exists():
            return candidate

        fallback = self._root_dir / candidate.name
        if fallback.exists():
            return fallback

        return candidate
