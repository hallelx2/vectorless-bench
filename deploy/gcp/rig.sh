#!/usr/bin/env bash
# The speed rig on GCP (HAL-3032): the engine and its Postgres on one VM, the
# harness and every rival system on another, in one zone, on dedicated-core
# machines. A run happens on the bench VM; results go to GCS; `down` deletes
# both VMs.
#
#   deploy/gcp/rig.sh up                     # create vlb-engine + vlb-bench, wait until ready
#   deploy/gcp/rig.sh run configs/x.yaml     # run one config on the bench VM, upload results
#   deploy/gcp/rig.sh status                 # what is running, and the engine's version
#   deploy/gcp/rig.sh down                   # delete both VMs (results stay in GCS)
#
# Parallel accuracy workers (HAL-3143). A worker runs one dataset's accuracy
# pass: quality, cost and graded answers, with no timing recorded as speed.
# It shares the engine VM and the Vertex project; it has its own harness,
# pgvector and rival indexes. Timed numbers still come only from the rig.
#
#   deploy/gcp/rig.sh data-push              # on the bench VM: datasets + embedding cache -> GCS
#   deploy/gcp/rig.sh worker-up NAME         # create a worker (WORKER_MACHINE, default e2-standard-2)
#   deploy/gcp/rig.sh worker-run NAME "D1 D2"   # pull each dataset, run its accuracy pass, upload
#   deploy/gcp/rig.sh worker-down NAME
#
# Knobs (env): PROJECT ZONE MACHINE ENGINE_REF BENCH_REF BUCKET MODEL THINKING_BUDGET
#   JUDGE (gemini | jev: the engine's Judge and the bench's grader; default gemini)
#   ANSWER_MODEL (worker-run: the shared model every system and the answer step use)
#   WORKER_SYSTEMS (worker-run: a comma list, to split one dataset's systems across workers)
#   WORKER_ARGS (worker-run: extra vlbench run flags, e.g. "--sample-seed 1 --holdout-seed 0" for the dev split)
#   ENGINE_ZONE (the engine VM's zone when workers sit in another one; the VPC is global)
# Prereqs: gcloud logged in; the vlbench-runner service account (Vertex user,
# bucket writer, secret accessor); secrets vlbench-typesafe-api-key (the Jev
# key) and vlbench-engine-api-key (created by `up` if missing); for a claude-*
# MODEL, vlbench-anthropic-api-key (the Claude key every system and the
# engine use). Embeddings stay on Vertex whatever the MODEL.
#
# Restart stopped VMs on new refs or a new model, keeping their disks:
#   MODEL=claude-haiku-5-5 ENGINE_REF=... BENCH_REF=... deploy/gcp/rig.sh restart VM [VM ...]
set -euo pipefail

PROJECT=${PROJECT:-vectorless-prod}
ZONE=${ZONE:-us-central1-a}
# Dedicated cores only: never e2 or shared-core types, whose CPU steal is the
# competition the rig exists to rule out.
MACHINE=${MACHINE:-n2-standard-8}
ENGINE_REF=${ENGINE_REF:-main}
BENCH_REF=${BENCH_REF:-main}
BUCKET=${BUCKET:-gs://vectorless-prod-bench}
MODEL=${MODEL:-gemini-2.5-flash-lite}
THINKING_BUDGET=${THINKING_BUDGET:-0}
# The Judge for both the engine's navigation and the bench's grading:
# "gemini" (Gemini Decision 2 on the Decisions API, the VM's service
# account, no key) or "jev" (TypeSafe, secret vlbench-typesafe-api-key).
# Gemini since 2026-12-21, when Jev's credit had run out.
JUDGE=${JUDGE:-gemini}
case $JUDGE in gemini) JUDGE_MODEL=gemini-decision-2 ;; jev) JUDGE_MODEL=jev-latest ;;
  *) echo "JUDGE must be gemini or jev, got $JUDGE" >&2; exit 2 ;; esac
SA=${SA:-vlbench-runner@${PROJECT}.iam.gserviceaccount.com}
ENGINE_VM=${ENGINE_VM:-vlb-engine}
ENGINE_ZONE=${ENGINE_ZONE:-$ZONE}
BENCH_VM=${BENCH_VM:-vlb-bench}

HERE="$(cd "$(dirname "$0")" && pwd)"
g() { gcloud --project="$PROJECT" --quiet "$@"; }
on() { local vm=$1; shift; g compute ssh "$vm" --zone="$ZONE" --command="$*"; }

WORKER_MACHINE=${WORKER_MACHINE:-e2-standard-2}

rig_machine_ok() {
  # Timed VMs only: a worker's numbers are never read as speed.
  case $MACHINE in
    e2-*|*-micro|*-small|*-medium)
      echo "refusing $MACHINE for the rig: shared-core / E2 machines show CPU steal; use n2d, n2 or c3" >&2; exit 2 ;;
  esac
}

ensure_secrets() {
  g services enable secretmanager.googleapis.com >/dev/null
  if ! g secrets describe vlbench-engine-api-key >/dev/null 2>&1; then
    head -c 32 /dev/urandom | base64 | tr -d '/+=\n' | g secrets create vlbench-engine-api-key --data-file=- >/dev/null
    echo "created secret vlbench-engine-api-key"
  fi
  if ! g secrets describe vlbench-typesafe-api-key >/dev/null 2>&1; then
    echo "missing secret vlbench-typesafe-api-key (the Jev key). Create it with:" >&2
    echo "  printf %s \"\$TYPESAFE_API_KEY\" | gcloud secrets create vlbench-typesafe-api-key --project $PROJECT --data-file=-" >&2
    exit 1
  fi
  local secrets="vlbench-engine-api-key vlbench-typesafe-api-key"
  case "$MODEL" in claude-*)
    if ! g secrets describe vlbench-anthropic-api-key >/dev/null 2>&1; then
      echo "missing secret vlbench-anthropic-api-key (MODEL=$MODEL runs on Anthropic): create it" >&2
      echo "from a file holding the key, with gcloud secrets create ... --data-file=FILE" >&2
      exit 1
    fi
    secrets="$secrets vlbench-anthropic-api-key" ;;
  esac
  for s in $secrets; do
    g secrets add-iam-policy-binding "$s" --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor >/dev/null
  done
}

create_vm() {
  local name=$1 role=$2 machine=${3:-$MACHINE} disk=${4:-100GB} disk_type=${5:-pd-balanced}
  g compute instances describe "$name" --zone="$ZONE" >/dev/null 2>&1 && { echo "$name exists"; return; }
  g compute instances create "$name" --zone="$ZONE" --machine-type="$machine" \
    --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
    --boot-disk-size="$disk" --boot-disk-type="$disk_type" \
    --service-account="$SA" --scopes=cloud-platform \
    --labels="vlbench=1,role=$role" \
    --metadata="engine-ref=$ENGINE_REF,bench-ref=$BENCH_REF,model=$MODEL,thinking-budget=$THINKING_BUDGET,judge=$JUDGE,role=$role" \
    --metadata-from-file=startup-script="$HERE/rig-startup.sh" >/dev/null
  echo "created $name ($machine, $ZONE)"
}

wait_ready() {
  local name=$1
  for _ in $(seq 1 80); do
    if on "$name" "test -f /var/run/vlb-ready" >/dev/null 2>&1; then echo "$name ready"; return; fi
    sleep 15
  done
  echo "$name did not become ready; see: gcloud compute instances get-serial-port-output $name --zone $ZONE" >&2
  exit 1
}

engine_ip() { g compute instances describe "$ENGINE_VM" --zone="$ENGINE_ZONE" --format='value(networkInterfaces[0].networkIP)'; }

cmd=${1:-}
case $cmd in
  up)
    rig_machine_ok
    ensure_secrets
    create_vm "$ENGINE_VM" engine
    create_vm "$BENCH_VM" bench
    wait_ready "$ENGINE_VM"
    IP=$(engine_ip)
    on "$BENCH_VM" "sudo bash -c 'touch /etc/vlbench.env && chmod 600 /etc/vlbench.env && sed -i \"/^\\(VECTORLESS_BASE_URL\\|VLBENCH_ENGINE_PROBE\\)=/d\" /etc/vlbench.env && echo VECTORLESS_BASE_URL=http://$IP:8080 >> /etc/vlbench.env && echo VLBENCH_ENGINE_PROBE=http://$IP:9101 >> /etc/vlbench.env'"
    wait_ready "$BENCH_VM"
    on "$BENCH_VM" "curl -sf http://$IP:8080/v1/version && echo && curl -sf http://$IP:9101/health"
    ;;
  run)
    CONFIG=${2:?usage: rig.sh run <config.yaml> [extra vlbench args]}
    shift 2
    RUN_NAME="rig-$(date +%Y%m%d-%H%M%S)"
    on "$BENCH_VM" "set -euo pipefail; set -a; source /etc/vlbench.env; set +a; cd /opt/vectorless-bench && \
      sudo -E HOME=/root /usr/local/bin/uv run vlbench run --config '$CONFIG' --out /results/$RUN_NAME \
        --engine-probe \"\$VLBENCH_ENGINE_PROBE\" $* && \
      sudo gcloud storage cp -r /results/$RUN_NAME '$BUCKET/runs/'"
    echo "results: $BUCKET/runs/$RUN_NAME/"
    ;;
  status)
    g compute instances list --filter="labels.vlbench=1" --format="table(name,zone.basename(),machineType.basename(),status,networkInterfaces[0].networkIP)"
    g compute instances describe "$ENGINE_VM" --zone="$ZONE" >/dev/null 2>&1 && on "$BENCH_VM" "set -a; source /etc/vlbench.env; set +a; curl -s \$VECTORLESS_BASE_URL/v1/version; echo" || true
    ;;
  down)
    for vm in "$BENCH_VM" "$ENGINE_VM"; do
      g compute instances delete "$vm" --zone="$ZONE" >/dev/null 2>&1 && echo "deleted $vm" || echo "$vm not present"
    done
    left=$(g compute instances list --filter="labels.vlbench=1 AND labels.role!=dev" --format='value(name)')
    [ -z "$left" ] && echo "no rig VMs left running" || echo "still running: $left"
    ;;
  data-push)
    # Run on the bench VM, from the repo root: every fetched dataset and the
    # per-document embedding cache, so a worker pulls instead of re-fetching.
    gcloud storage rsync -r --quiet data "$BUCKET/data"
    echo "pushed data/ -> $BUCKET/data"
    ;;
  worker-up)
    NAME=${2:?usage: rig.sh worker-up NAME}
    ensure_secrets
    # Standard disk: a worker holds one dataset (under 1 GB) and the
    # environment; it does not need SSD, and pd-standard does not count
    # against the SSD quota.
    create_vm "$NAME" worker "$WORKER_MACHINE" 40GB pd-standard
    IP=$(engine_ip)
    wait_ready "$NAME"
    on "$NAME" "sudo bash -c 'touch /etc/vlbench.env && chmod 600 /etc/vlbench.env && sed -i \"/^VECTORLESS_BASE_URL=/d\" /etc/vlbench.env && echo VECTORLESS_BASE_URL=http://$IP:8080 >> /etc/vlbench.env'"
    on "$NAME" "curl -sf http://$IP:8080/v1/version && echo"
    ;;
  worker-run)
    NAME=${2:?usage: rig.sh worker-run NAME "DATASET [DATASET ...]"}
    DATASETS=${3:?usage: rig.sh worker-run NAME "DATASET [DATASET ...]"}
    STAMP=$(date +%Y%m%d-%H%M%S)
    JOB="acc-$NAME-$STAMP"
    # The run script goes over ssh's stdin (no nested quoting), then runs
    # detached so it outlives this session. The worker runs its datasets in
    # turn; each result directory and the log go to GCS as soon as it ends.
    g compute ssh "$NAME" --zone="$ZONE" --command="sudo tee /root/$JOB.sh >/dev/null" <<EOS
set -uo pipefail
set -a; . /etc/vlbench.env; set +a
cd /opt/vectorless-bench
git fetch -q origin && { git checkout -q --detach origin/$BENCH_REF 2>/dev/null || git checkout -q --detach $BENCH_REF; } \
  || { echo "=== cannot check out $BENCH_REF: refusing to run stale code"; gcloud storage cp /root/$JOB.log $BUCKET/runs/$JOB.log; exit 1; }
HOME=/root /usr/local/bin/uv sync -q --extra all
mkdir -p data/cache
gcloud storage rsync -r --quiet $BUCKET/data/cache data/cache
failed=""
for d in $DATASETS; do
  echo "=== \$(date -u +%FT%TZ) \$d"
  mkdir -p data/\$d
  gcloud storage rsync -r --quiet $BUCKET/data/\$d data/\$d
  out=/results/acc-\$d${ANSWER_MODEL:+-$ANSWER_MODEL}-$JUDGE${RUN_TAG:+-$RUN_TAG}-$NAME-$STAMP
  HOME=/root /usr/local/bin/uv run --no-sync vlbench run --config configs/pilot/\$d.yaml --phase accuracy --out \$out ${ANSWER_MODEL:+--answer-model $ANSWER_MODEL} --judge-model $JUDGE_MODEL ${WORKER_SYSTEMS:+--systems $WORKER_SYSTEMS} ${WORKER_ARGS:-} || failed="\$failed \$d"
  gcloud storage cp -r \$out $BUCKET/runs/
  gcloud storage cp /root/$JOB.log $BUCKET/runs/$JOB.log
done
echo "=== \$(date -u +%FT%TZ) worker done; failed:\${failed:- none}"
gcloud storage cp /root/$JOB.log $BUCKET/runs/$JOB.log
EOS
    on "$NAME" "sudo bash -c 'setsid nohup bash /root/$JOB.sh > /root/$JOB.log 2>&1 < /dev/null &'; echo started"
    echo "started $JOB on $NAME ($DATASETS); results -> $BUCKET/runs/acc-<dataset>-$STAMP/"
    ;;
  restart)
    # A stopped VM keeps its disk (datasets, environment, indexes): give it
    # the current startup script and refs, start it, wait until ready. The
    # startup script re-runs on every boot and re-reads this metadata.
    shift
    [ $# -gt 0 ] || { echo "usage: rig.sh restart VM [VM ...]" >&2; exit 2; }
    ensure_secrets
    for vm in "$@"; do
      g compute instances add-metadata "$vm" --zone="$ZONE" \
        --metadata="engine-ref=$ENGINE_REF,bench-ref=$BENCH_REF,model=$MODEL,thinking-budget=$THINKING_BUDGET,judge=$JUDGE" \
        --metadata-from-file=startup-script="$HERE/rig-startup.sh" >/dev/null
      if [ "$(g compute instances describe "$vm" --zone="$ZONE" --format='value(status)')" = RUNNING ]; then
        # A running VM does not boot, so its startup script would not re-run
        # and the old ready marker would pass wait_ready at once while the old
        # build kept serving. Clear the marker and run the script now.
        on "$vm" "sudo rm -f /var/run/vlb-ready && sudo nohup google_metadata_script_runner startup >/dev/null 2>&1 &" >/dev/null
        echo "re-running startup on $vm"
      else
        g compute instances start "$vm" --zone="$ZONE" >/dev/null && echo "started $vm"
      fi
    done
    for vm in "$@"; do wait_ready "$vm"; done
    ;;
  worker-down)
    NAME=${2:?usage: rig.sh worker-down NAME}
    g compute instances delete "$NAME" --zone="$ZONE" >/dev/null 2>&1 && echo "deleted $NAME" || echo "$NAME not present"
    ;;
  *)
    sed -n 2,26p "$0"; exit 2 ;;
esac
