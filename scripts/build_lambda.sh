#!/usr/bin/env bash
# Package the Lambda: handler, code, documents and the anthropic library (Linux wheels for Lambda).
set -euo pipefail
cd "$(dirname "$0")/.."
rm -rf build/lambda && mkdir -p build/lambda
python3 -m pip install "anthropic[bedrock]" -t build/lambda -q \
  --platform manylinux2014_x86_64 --only-binary=:all: --python-version 3.12 --implementation cp
cp -r api src docs build/lambda/
echo "built build/lambda"
