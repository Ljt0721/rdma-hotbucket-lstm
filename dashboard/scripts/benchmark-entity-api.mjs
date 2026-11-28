const baseUrl = process.env.BENCHMARK_API_URL || "http://127.0.0.1:8787";
const entityId = Number(process.env.BENCHMARK_ENTITY_ID || 9_999_999);

const entity = {
  id: entityId,
  callsign: `Tank-${entityId}`,
  entityType: "MainBattleTank",
  attributes: [
    { name: "health", valueType: "Float", value: "1.00" },
    { name: "position", valueType: "Vector3", value: "0,0,0" },
  ],
};

async function timed(name, path, options = {}) {
  const started = performance.now();
  const response = await fetch(`${baseUrl}${path}`, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(`${name}: ${payload.error || response.status}`);
  return { operation: name, elapsedMs: performance.now() - started };
}

const jsonOptions = (method, value) => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(value),
});

const results = [];
await timed("warmup", "/api/kv/entities?limit=1");
results.push(await timed("create", "/api/kv/entities", jsonOptions("POST", entity)));
results.push(await timed("update", `/api/kv/entities/${entityId}`, jsonOptions("PUT", {
  ...entity,
  attributes: entity.attributes.map((attribute) => (
    attribute.name === "health" ? { ...attribute, value: "0.75" } : attribute
  )),
})));
results.push(await timed("get", `/api/kv/entities/${entityId}`));
results.push(await timed("delete", `/api/kv/entities/${entityId}`, { method: "DELETE" }));

for (const result of results) {
  console.log(`${result.operation}=${result.elapsedMs.toFixed(2)} ms`);
}
