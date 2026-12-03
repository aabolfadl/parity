"""Charmed Kubeflow from parity's side: kubectl, and the object storage a profile's models live in.

Everything here runs on a machine whose ``kubectl`` talks to the cluster (the MP2 VM) and that
can reach ClusterIPs (the node itself). No credentials are stored: the S3 endpoint and keys are
read, when needed, from the secret that the storage initializer itself uses, the one
``resource-dispatcher`` puts in every profile namespace (``kserve-controller-s3``), and they are
never logged or written to a record.
"""

from __future__ import annotations

import base64
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROFILE_SA = "kserve-controller-s3"


class KubectlError(RuntimeError):
    pass


def kubectl(*args: str, stdin: str | None = None, timeout: float = 300, check: bool = True) -> str:
    proc = subprocess.run(
        ["kubectl", *args],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        raise KubectlError(f"kubectl {' '.join(args[:3])}: {proc.stderr.strip()[:500]}")
    return proc.stdout


def kubectl_json(*args: str, timeout: float = 120) -> dict[str, Any]:
    return json.loads(kubectl(*args, "-o", "json", timeout=timeout))


def service_ip(name: str, namespace: str) -> str:
    """A Service's ClusterIP: reachable from the node, where parity's cluster harness runs."""
    return kubectl_json("get", "service", name, "-n", namespace)["spec"]["clusterIP"]


@dataclass(frozen=True)
class ObjectStore:
    """The S3 store behind a profile's ``kserve-controller-s3`` service account (MLflow's MinIO)."""

    endpoint_url: str  # http://<ClusterIP>:<port>, resolved from the secret's s3-endpoint
    bucket: str
    access_key: str
    secret_key: str

    def __repr__(self) -> str:  # keep the keys out of logs and tracebacks
        return f"ObjectStore({self.endpoint_url!r}, bucket={self.bucket!r})"

    @classmethod
    def for_profile(cls, namespace: str, bucket: str = "mlflow") -> ObjectStore:
        sa = kubectl_json("get", "serviceaccount", PROFILE_SA, "-n", namespace)
        secret_name = sa["secrets"][0]["name"]
        secret = kubectl_json("get", "secret", secret_name, "-n", namespace)
        annotations = secret["metadata"].get("annotations", {})
        host, port = annotations["serving.kserve.io/s3-endpoint"].rsplit(":", 1)
        service, service_ns = host.split(".", 1)
        scheme = "https" if annotations.get("serving.kserve.io/s3-usehttps") == "1" else "http"
        data = secret["data"]
        return cls(
            endpoint_url=f"{scheme}://{service_ip(service, service_ns)}:{port}",
            bucket=bucket,
            access_key=base64.b64decode(data["AWS_ACCESS_KEY_ID"]).decode(),
            secret_key=base64.b64decode(data["AWS_SECRET_ACCESS_KEY"]).decode(),
        )

    def _client(self) -> Any:
        import boto3  # pyright: ignore[reportMissingImports]  (the 'cluster' extra)

        return boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            aws_access_key_id=self.access_key,
            aws_secret_access_key=self.secret_key,
            region_name="us-east-1",
        )

    def upload_dir(self, local: Path, key: str) -> str:
        """Upload every file under ``local`` to ``key/``; return the s3:// URI a storageUri uses."""
        client = self._client()
        for path in sorted(p for p in local.rglob("*") if p.is_file()):
            client.upload_file(str(path), self.bucket, f"{key}/{path.relative_to(local)}")
        return f"s3://{self.bucket}/{key}"
