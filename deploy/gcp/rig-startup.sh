#!/usr/bin/env bash
# Boot script for the rig VMs (deploy/gcp/rig.sh). The VM's role comes from
# instance metadata: "engine" builds and runs the engine with its Postgres and
# the host probe; "bench" installs the harness, a pgvector Postgres and the
# probe. Idempotent: a reboot re-runs it and leaves a ready VM alone.
set -euxo pipefail
# /var/run is cleared on reboot, so this script runs again after one: every
# step below is safe to repeat, and the ready marker is written only once
# the services are up again.
[ -f /var/run/vlb-ready ] && exit 0
md() { curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" || true; }
ROLE=$(md role); ENGINE_REF=$(md engine-ref); BENCH_REF=$(md bench-ref)
MODEL=$(md model); THINKING_BUDGET=$(md thinking-budget)
JUDGE=$(md judge); JUDGE=${JUDGE:-jev}  # metadata set before the knob existed meant Jev
PROJECT=$(curl -sf -H "Metadata-Flavor: Google" http://metadata.google.internal/computeMetadata/v1/project/project-id)

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y ca-certificates curl git jq docker.io python3 python3-venv stress-ng sysstat
systemctl enable --now docker
curl -fsSL https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh

secret() { gcloud secrets versions access latest --secret="$1" --project="$PROJECT"; }

# The probe agent ships with the harness; both VMs run it from the bench repo.
[ -d /opt/vectorless-bench/.git ] || git clone -q https://github.com/hallelx2/vectorless-bench.git /opt/vectorless-bench
# Check out the ref as fetched: a plain checkout of a branch that already
# exists locally keeps its old commit, so a restarted VM would run stale code.
checkout_ref() { git -C "$1" checkout -q --detach "origin/$2" 2>/dev/null || git -C "$1" checkout -q --detach "$2"; }
git -C /opt/vectorless-bench fetch -q origin || true
checkout_ref /opt/vectorless-bench "$BENCH_REF"

# The generative provider follows the model: claude-* runs on Anthropic
# (2026-12-20), anything else on Vertex Gemini. Thinking budget 0 is
# "thinking off" on both.
case "$MODEL" in claude-*) PROVIDER=anthropic ;; *) PROVIDER=vertex ;; esac

if [ "$ROLE" = engine ]; then
  GO=1.25.1
  curl -fsSL https://go.dev/dl/go$GO.linux-amd64.tar.gz | tar -C /usr/local -xz
  export PATH=/usr/local/go/bin:$PATH HOME=/root GOPATH=/root/go
  [ -d /opt/vectorless-engine/.git ] || git clone -q https://github.com/hallelx2/vectorless-engine.git /opt/vectorless-engine
  cd /opt/vectorless-engine && git fetch -q origin || true
  checkout_ref /opt/vectorless-engine "$ENGINE_REF"
  SHA=$(git rev-parse --short=12 HEAD)
  go build -trimpath -ldflags "-X main.version=${ENGINE_REF}-${SHA}" -o /usr/local/bin/vls-server ./cmd/server

  docker start vlb-pg 2>/dev/null || docker run -d --restart unless-stopped --name vlb-pg -e POSTGRES_USER=vectorless -e POSTGRES_PASSWORD=vectorless \
    -e POSTGRES_DB=engine -p 127.0.0.1:5432:5432 postgres:16
  mkdir -p /var/lib/vectorless/documents
  # The selfhost config, with the document root moved and no retrieval cache
  # (a cached answer would time the cache, not the engine).
  sed "s|/data/documents|/var/lib/vectorless/documents|" selfhost/engine.yaml > /etc/vectorless-engine.yaml
  # Request bodies up to 100 MiB (the default is 32): MMLongBench holds a
  # 45.7 MB PDF, and a refused upload leaves Vectorless with no document.
  printf '\ngovernance:\n  max_body_size_bytes: 104857600\n' >> /etc/vectorless-engine.yaml
  # A benchmark measures cold retrieval: the engine's result cache would
  # answer a repeated (document, question) from memory with no cost and no
  # confidences (retrievers/vectorless.py, note 2).
  sed -i 's|^  retrieval:$|  retrieval:\n    cache:\n      enabled: false|' /etc/vectorless-engine.yaml
  umask 077
  cat > /etc/vectorless-engine.env <<EOF
VLS_DATABASE_URL=postgres://vectorless:vectorless@127.0.0.1:5432/engine?sslmode=disable
VLS_AUTH_API_KEY=$(secret vlbench-engine-api-key)
VLS_TYPESAFE_API_KEY=$(secret vlbench-typesafe-api-key)
EOF
  if [ "$JUDGE" = gemini ]; then
    # Gemini Decision 2 as the Judge, on the VM's service account. The
    # explicit driver wins over the TypeSafe key above.
    cat >> /etc/vectorless-engine.env <<EOF
VLS_LLM_JUDGE_DRIVER=gemini
VLS_LLM_JUDGE_GEMINI_PROJECT=$PROJECT
VLS_LLM_JUDGE_GEMINI_LOCATION=us
EOF
  fi
  if [ "$PROVIDER" = anthropic ]; then
    cat >> /etc/vectorless-engine.env <<EOF
VLS_LLM_DRIVER=anthropic
VLS_LLM_ANTHROPIC_API_KEY=$(secret vlbench-anthropic-api-key)
VLS_LLM_ANTHROPIC_MODEL=$MODEL
VLS_LLM_ANTHROPIC_THINKING=$([ "$THINKING_BUDGET" = 0 ] && echo disabled || echo adaptive)
EOF
  else
    cat >> /etc/vectorless-engine.env <<EOF
VLS_LLM_DRIVER=vertex
VLS_LLM_VERTEX_PROJECT=$PROJECT
VLS_LLM_VERTEX_LOCATION=global
VLS_LLM_VERTEX_MODEL=$MODEL
VLS_LLM_VERTEX_THINKING_BUDGET=$THINKING_BUDGET
EOF
  fi
  cat > /etc/systemd/system/vls-server.service <<'EOF'
[Unit]
Description=Vectorless engine (benchmark rig)
After=docker.service network-online.target
[Service]
EnvironmentFile=/etc/vectorless-engine.env
ExecStart=/usr/local/bin/vls-server --config /etc/vectorless-engine.yaml --role server
Restart=on-failure
[Install]
WantedBy=multi-user.target
EOF
  until docker exec vlb-pg pg_isready -U vectorless >/dev/null 2>&1; do sleep 1; done
  # restart, not enable --now: on a reboot systemd has already started the
  # old binary with the old environment, and enable --now leaves it running.
  systemctl daemon-reload && systemctl enable vls-server && systemctl restart vls-server
  until curl -sf localhost:8080/v1/version | grep -q "$SHA"; do sleep 1; done
else
  docker start vlb-pgvector 2>/dev/null || docker run -d --restart unless-stopped --name vlb-pgvector -e POSTGRES_USER=vlbench -e POSTGRES_PASSWORD=vlbench \
    -e POSTGRES_DB=vlbench -p 127.0.0.1:5433:5432 pgvector/pgvector:pg16
  cd /opt/vectorless-bench && HOME=/root uv sync -q --extra all
  # 0600 before the first secret lands, whoever created the file: rig.sh may
  # have appended the engine address already, under a default umask.
  touch /etc/vlbench.env && chmod 600 /etc/vlbench.env
  sed -i '/^\(GOOGLE_CLOUD_PROJECT\|GOOGLE_CLOUD_LOCATION\|VLBENCH_THINKING_BUDGET\|VLBENCH_PG_DSN\|VECTORLESS_API_KEY\|TYPESAFE_API_KEY\|ANTHROPIC_API_KEY\|VLBENCH_LLM_CONCURRENCY\|VLBENCH_PAGEINDEX_SUMMARY_CONCURRENCY\|VLBENCH_RAPTOR_BUILD_CONCURRENCY\)=/d' /etc/vlbench.env
  cat >> /etc/vlbench.env <<EOF
GOOGLE_CLOUD_PROJECT=$PROJECT
GOOGLE_CLOUD_LOCATION=global
VLBENCH_THINKING_BUDGET=$THINKING_BUDGET
VLBENCH_PG_DSN=postgresql://vlbench:vlbench@127.0.0.1:5433/vlbench
VECTORLESS_API_KEY=$(secret vlbench-engine-api-key)
TYPESAFE_API_KEY=$(secret vlbench-typesafe-api-key)
EOF
  if [ "$PROVIDER" = anthropic ]; then
    # Anthropic's limits on this key are 4,000 requests and 2M input tokens
    # a minute (measured 2026-12-20), far above Vertex's shared pool, so a
    # wider gate; refusals still back off (_llm._busy).
    cat >> /etc/vlbench.env <<EOF
ANTHROPIC_API_KEY=$(secret vlbench-anthropic-api-key)
VLBENCH_LLM_CONCURRENCY=32
VLBENCH_PAGEINDEX_SUMMARY_CONCURRENCY=8
VLBENCH_RAPTOR_BUILD_CONCURRENCY=8
EOF
  fi
  mkdir -p /results
fi

cat > /etc/systemd/system/vlb-probe.service <<'EOF'
[Unit]
Description=vectorless-bench host probe (read-only CPU and process counters, VPC only)
[Service]
ExecStart=/usr/bin/python3 /opt/vectorless-bench/src/vectorless_bench/hostprobe.py serve --port 9101
Restart=always
[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload && systemctl enable --now vlb-probe
touch /var/run/vlb-ready
