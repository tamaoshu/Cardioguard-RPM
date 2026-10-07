
set -eu

echo "Waiting for Redpanda..."
for i in $(seq 1 60); do
  if rpk cluster info -X brokers=redpanda:9092 >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

rpk topic create telemetry.control \
  -X brokers=redpanda:9092 \
  --partitions 1 --replicas 1 || true
rpk topic create telemetry.processed \
  -X brokers=redpanda:9092 \
  --partitions 1 --replicas 1 || true
rpk topic create telemetry.alerts \
  -X brokers=redpanda:9092 \
  --partitions 1 --replicas 1 || true

echo "Kafka topics ready:"
rpk topic list -X brokers=redpanda:9092
