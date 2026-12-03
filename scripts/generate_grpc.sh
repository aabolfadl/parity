#!/usr/bin/env bash
# Regenerate the Open Inference Protocol (V2) gRPC stubs in src/parity/serving/proto/.
#
# The .proto is KServe's (python/kserve/kserve/protocol/grpc/grpc_predict_v2.proto at v0.17.0,
# Apache-2.0), unchanged. The stubs are generated here instead of copied from KServe because
# KServe's were generated for protobuf 5.26 and parity runs protobuf 7 (MLflow's). Compiling from
# the package path makes the generated imports package-qualified.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m grpc_tools.protoc -I src \
  --python_out=src --pyi_out=src --grpc_python_out=src \
  src/parity/serving/proto/grpc_predict_v2.proto
