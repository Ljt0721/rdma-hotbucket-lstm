import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Boxes,
  Clock3,
  Copy,
  Database,
  Flame,
  Gauge,
  MemoryStick,
  Play,
  Plus,
  Search,
  Server,
  Square,
  TerminalSquare,
} from "lucide-react";

const initialSettings = {
  mode: "local",
  policy: "recent-window",
  nodes: 5,
  buckets: 64,
  entities: 10,
  windows: 40,
  requests: 4000,
  nodeCapacity: 1800,
  hotspotDuration: 5,
  threshold: 1200,
  delay: 250,
  seed: 42,
  readRatio: 0.9,
  hotspotShare: 0.65,
};

const policyLabels = {
  "no-action": "No action",
  reactive: "Reactive",
  kvswitch: "KVSwitch-style",
  "recent-window": "Recent window",
  lstm: "Cost-aware LSTM",
};

function formatNumber(value, digits = 0) {
  if (!Number.isFinite(value)) return "-";
  return new Intl.NumberFormat("en-US", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  }).format(value);
}

function formatBytes(value) {
  if (!Number.isFinite(value)) return "-";
  if (value >= 1024) return `${formatNumber(value / 1024, 2)} KiB`;
  return `${formatNumber(value)} B`;
}

function allocationKey(entity) {
  return `${entity.id}:${entity.nodeId}:${entity.isReplica ? "replica" : "primary"}`;
}

function Metric({ icon: Icon, label, value, detail, tone = "blue" }) {
  return (
    <div className="metric">
      <span className={`metric-icon ${tone}`}><Icon size={18} /></span>
      <div>
        <div className="metric-label">{label}</div>
        <div className="metric-value">{value}</div>
        <div className="metric-detail">{detail}</div>
      </div>
    </div>
  );
}

function LineChart({ history, valueKey, color, label, unit }) {
  const values = history.map((entry) => Number(entry[valueKey]) || 0);
  const width = 640;
  const height = 154;
  const left = 38;
  const right = 10;
  const top = 12;
  const bottom = 24;
  const max = Math.max(...values, 1);
  const min = Math.min(...values, 0);
  const range = Math.max(max - min, 0.001);
  const points = values.map((value, index) => {
    const x = left + (index / Math.max(values.length - 1, 1)) * (width - left - right);
    const y = top + ((max - value) / range) * (height - top - bottom);
    return `${x},${y}`;
  }).join(" ");

  return (
    <div className="chart-wrap">
      <div className="chart-heading">
        <span>{label}</span>
        <strong>{values.length ? `${formatNumber(values.at(-1), 2)}${unit}` : "Waiting"}</strong>
      </div>
      <svg className="line-chart" viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label}>
        {[0, 0.5, 1].map((position) => {
          const y = top + position * (height - top - bottom);
          return <line key={position} x1={left} x2={width - right} y1={y} y2={y} className="grid-line" />;
        })}
        <line x1={left} x2={left} y1={top} y2={height - bottom} className="axis-line" />
        <line x1={left} x2={width - right} y1={height - bottom} y2={height - bottom} className="axis-line" />
        <text x={left - 6} y={top + 4} textAnchor="end" className="axis-label">{formatNumber(max, 1)}</text>
        <text x={left - 6} y={height - bottom + 4} textAnchor="end" className="axis-label">{formatNumber(min, 1)}</text>
        {points && <polyline points={points} fill="none" stroke={color} strokeWidth="2.5" vectorEffect="non-scaling-stroke" />}
        {values.length > 0 && (() => {
          const [x, y] = points.split(" ").at(-1).split(",");
          return <circle cx={x} cy={y} r="4" fill={color} />;
        })()}
        <text x={left} y={height - 5} className="axis-label">W1</text>
        <text x={width - right} y={height - 5} textAnchor="end" className="axis-label">
          W{Math.max(history.length, 1)}
        </text>
      </svg>
    </div>
  );
}

function NodeLoads({ nodes = [] }) {
  return (
    <div className="node-list">
      {nodes.map((node) => {
        const percent = node.loadRatio * 100;
        const level = percent >= 100 ? "danger" : percent >= 75 ? "warning" : "healthy";
        return (
          <div className="node-row" key={node.id}>
            <div className="node-label">
              <span>Node {node.id}</span>
              <span>{formatNumber(node.operations)} ops</span>
            </div>
            <div className="load-track" aria-label={`Node ${node.id} load ${formatNumber(percent, 1)} percent`}>
              <div className={`load-fill ${level}`} style={{ width: `${Math.min(percent, 100)}%` }} />
              {percent > 100 && <span className="overload-mark">+{formatNumber(percent - 100, 0)}%</span>}
            </div>
            <span className={`load-value ${level}`}>{formatNumber(percent, 1)}%</span>
          </div>
        );
      })}
      {!nodes.length && <div className="empty-state">No node measurements</div>}
    </div>
  );
}

function BucketMap({ buckets = [], hotBucket }) {
  const maxGets = Math.max(...buckets.map((bucket) => bucket.gets), 1);
  return (
    <div className="bucket-map" style={{ "--bucket-columns": Math.min(16, Math.max(8, Math.ceil(Math.sqrt(buckets.length * 2)))) }}>
      {buckets.map((bucket) => {
        const intensity = bucket.gets / maxGets;
        const level = intensity > 0.66 ? "high" : intensity > 0.25 ? "medium" : "low";
        const className = [
          "bucket-cell",
          level,
          bucket.id === hotBucket ? "current-hot" : "",
          bucket.replicas > 0 ? "replicated" : "",
        ].filter(Boolean).join(" ");
        return (
          <div
            key={bucket.id}
            className={className}
            title={`Bucket ${bucket.id}: ${bucket.gets} GET, ${bucket.puts} PUT, ${bucket.replicas} replicas`}
          >
            <span>{bucket.id}</span>
            {bucket.replicas > 0 && <i aria-label="replicated" />}
          </div>
        );
      })}
      {!buckets.length && <div className="empty-state bucket-empty">Run the simulation to populate buckets</div>}
    </div>
  );
}

function EntityMemoryAllocation({ placement, selectedAllocationKey, onSelect, hotBucket }) {
  const detailed = placement?.detailed !== false;
  const entities = detailed
    ? placement?.nodes?.flatMap((node) => node.entities) || []
    : [];
  const selected = entities.find((entity) => allocationKey(entity) === selectedAllocationKey)
    || entities.find((entity) => !entity.isReplica)
    || entities[0];

  return (
    <section className="panel memory-panel">
      <div className="section-heading">
        <div><MemoryStick size={18} /><h2>Entity memory allocation</h2></div>
        <span>
          {placement
            ? `${placement.primaryCount.toLocaleString()} primary entities · ${placement.replicaCount.toLocaleString()} replica records`
            : "Loading placement"}
        </span>
      </div>

      {placement ? (
        <>
          <div className="memory-summary">
            <div><span>Total pool</span><strong>{formatBytes(placement.totalCapacityBytes)}</strong></div>
            <div><span>Allocated</span><strong>{formatBytes(placement.totalUsedBytes)}</strong></div>
            <div><span>Utilization</span><strong>{formatNumber((placement.totalUsedBytes / placement.totalCapacityBytes) * 100, 1)}%</strong></div>
            <div><span>Replica records</span><strong>{formatNumber(placement.replicaCount)}</strong></div>
          </div>

          <div className="memory-node-grid">
            {placement.nodes.map((node) => {
              const utilization = (node.usedBytes / node.capacityBytes) * 100;
              const primaryCount = node.primaryCount
                ?? node.entities.filter((entity) => !entity.isReplica).length;
              const replicaCount = node.replicaCount
                ?? node.entities.length - primaryCount;
              return (
                <article className="memory-node" key={node.id}>
                  <header>
                    <div><Server size={15} /><strong>Node {node.id}</strong></div>
                    <span>{primaryCount.toLocaleString()} primary · {replicaCount.toLocaleString()} replicas</span>
                  </header>
                  <div className="node-memory-stats">
                    <span>{formatBytes(node.usedBytes)} used</span>
                    <span>{formatNumber(utilization, 1)}%</span>
                  </div>
                  <div className="memory-addresses"><span>0 B</span><span>{formatBytes(node.capacityBytes)}</span></div>
                  <div className="memory-pool-track" aria-label={`Node ${node.id} memory layout`}>
                    {detailed
                      ? node.entities.map((entity) => {
                          const left = (entity.offsetBytes / node.capacityBytes) * 100;
                          const width = (entity.allocatedBytes / node.capacityBytes) * 100;
                          const isHot = entity.bucketId === hotBucket;
                          const justCopied = entity.isReplica
                            && placement.copiedBucket === entity.bucketId
                            && placement.copiedToNode === entity.nodeId;
                          return (
                            <button
                              key={allocationKey(entity)}
                              type="button"
                              className={`memory-segment type-${entity.id % 6} ${entity.isReplica ? "replica" : "primary"} ${isHot ? "hot" : ""} ${justCopied ? "just-copied" : ""}`}
                              style={{ left: `${left}%`, width: `${width}%` }}
                              onClick={() => onSelect(allocationKey(entity))}
                              title={`${entity.callsign} ${entity.isReplica ? "replica" : "primary"}: offset ${entity.offsetBytes} B, allocation ${entity.allocatedBytes} B`}
                              aria-label={`Select ${entity.callsign}`}
                            />
                          );
                        })
                      : node.blocks.map((block, index) => {
                          const left = (block.offsetBytes / node.capacityBytes) * 100;
                          const width = (block.spanBytes / node.capacityBytes) * 100;
                          const isHot = block.isReplica && block.bucketId === hotBucket;
                          const justCopied = block.isReplica
                            && placement.copiedBucket === block.bucketId
                            && placement.copiedToNode === node.id;
                          return (
                            <div
                              key={`${node.id}-${block.offsetBytes}-${index}`}
                              className={`memory-block ${block.isReplica ? "replica" : "primary"} ${isHot ? "hot" : ""} ${justCopied ? "just-copied" : ""}`}
                              style={{ left: `${left}%`, width: `${width}%` }}
                              title={`${block.entityCount.toLocaleString()} ${block.isReplica ? "replica" : "primary"} entities, ${formatBytes(block.usedBytes)}`}
                            >
                              {width >= 12 ? block.entityCount.toLocaleString() : ""}
                            </div>
                          );
                        })}
                  </div>
                  <div className="node-entity-list">
                    {detailed
                      ? node.entities.map((entity) => (
                          <button
                            key={allocationKey(entity)}
                            type="button"
                            className={`${selected && allocationKey(selected) === allocationKey(entity) ? "selected" : ""} ${entity.bucketId === hotBucket ? "hot" : ""} ${entity.isReplica ? "replica" : "primary"}`}
                            onClick={() => onSelect(allocationKey(entity))}
                          >
                            <span className={`entity-color type-${entity.id % 6}`} />
                            <span className="entity-name">
                              <strong>{entity.callsign}</strong>
                              <small>{entity.isReplica ? `Replica · expires after W${entity.expiresAfterWindow + 1}` : entity.entityType}</small>
                            </span>
                            <span className="entity-size">{entity.isReplica ? <Copy size={13} /> : null}{formatBytes(entity.allocatedBytes)}</span>
                          </button>
                        ))
                      : node.blocks.map((block, index) => (
                          <div
                            className={`aggregate-block-row ${block.isReplica ? "replica" : "primary"}`}
                            key={`${node.id}-summary-${block.offsetBytes}-${index}`}
                          >
                            <span className="aggregate-block-mark" />
                            <span>
                              <strong>{block.entityCount.toLocaleString()} entities</strong>
                              <small>
                                {block.isReplica
                                  ? `Replica bucket ${block.bucketId ?? "mixed"}`
                                  : `Primary IDs ${block.firstEntityId}-${block.lastEntityId}`}
                              </small>
                            </span>
                            <b>{formatBytes(block.usedBytes)}</b>
                          </div>
                        ))}
                  </div>
                </article>
              );
            })}
          </div>

          {selected && (
            <div className="entity-inspector">
              <div className="entity-inspector-heading">
                <div className={`entity-avatar type-${selected.id % 6}`}><Boxes size={18} /></div>
                <div>
                  <strong>{selected.callsign}</strong>
                  <span>{selected.entityType} · EntityID {selected.id} · {selected.isReplica ? "Temporary replica" : "Primary copy"}</span>
                </div>
              </div>
              <dl className="entity-mapping">
                <div><dt>KV key</dt><dd>{selected.id}</dd></div>
                <div><dt>Bucket</dt><dd>#{selected.bucketId}</dd></div>
                <div><dt>Memory node</dt><dd>Node {selected.nodeId}</dd></div>
                <div><dt>Home node</dt><dd>Node {selected.homeNode}</dd></div>
                <div><dt>Offset</dt><dd>{formatBytes(selected.offsetBytes)}</dd></div>
                <div><dt>Serialized</dt><dd>{formatBytes(selected.serializedBytes)}</dd></div>
                <div><dt>Allocated</dt><dd>{formatBytes(selected.allocatedBytes)}</dd></div>
              </dl>
              <div className="attribute-table-wrap">
                <table className="attribute-table">
                  <thead><tr><th>Attribute key</th><th>Type</th><th>Value</th><th>Size</th></tr></thead>
                  <tbody>
                    {selected.attributes.map((attribute) => (
                      <tr key={attribute.name}>
                        <td>{attribute.name}</td>
                        <td>{attribute.valueType}</td>
                        <td title={attribute.value}>{attribute.value}</td>
                        <td>{formatBytes(attribute.valueBytes)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
          {!detailed && (
            <div className="aggregate-placement-note">
              <strong>Aggregate placement view</strong>
              <span>{placement.primaryCount.toLocaleString()} primary records summarized in memory blocks of at most 10,000 entities.</span>
            </div>
          )}
        </>
      ) : (
        <div className="empty-state memory-empty">Waiting for the C++ memory placement snapshot</div>
      )}
    </section>
  );
}

function KvStorePanel({ store, keyValue, onKeyChange, onQuery, onCreateTank, record, message, disabled }) {
  return (
    <section className="panel kv-panel">
      <div className="section-heading">
        <div><Database size={18} /><h2>Persistent entity KV store</h2></div>
        <span>{store ? `${store.count} records · ${store.store}` : "Loading HBKV file"}</span>
      </div>
      <div className="kv-toolbar">
        <form onSubmit={onQuery}>
          <label htmlFor="kv-key">EntityID key</label>
          <input
            id="kv-key"
            value={keyValue}
            inputMode="numeric"
            onChange={(event) => onKeyChange(event.target.value)}
            disabled={disabled}
          />
          <button type="submit" title="Query entity by key" disabled={disabled}>
            <Search size={16} />
          </button>
        </form>
        <button className="create-entity-button" type="button" onClick={onCreateTank} disabled={disabled}>
          <Plus size={16} /> Create tank with this key
        </button>
        <span className="kv-message">{message}</span>
      </div>
      {record && (
        <div className="kv-result">
          <div className="kv-record-heading">
            <strong>{record.callsign}</strong>
            <span>{record.entityType} · key {record.id} · bucket #{record.bucketId} · {formatBytes(record.serializedBytes)} on disk</span>
          </div>
          <div className="attribute-table-wrap">
            <table className="attribute-table">
              <thead><tr><th>Attribute key</th><th>Type</th><th>Value</th><th>Size</th></tr></thead>
              <tbody>
                {record.attributes.map((attribute) => (
                  <tr key={attribute.name}>
                    <td>{attribute.name}</td>
                    <td>{attribute.valueType}</td>
                    <td title={attribute.value}>{attribute.value}</td>
                    <td>{formatBytes(attribute.valueBytes)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}

function PolicyComparison({ comparison, state, onRun, disabled }) {
  return (
    <section className="panel comparison-panel">
      <div className="section-heading">
        <div><Activity size={18} /><h2>Same-trace policy comparison</h2></div>
        <button type="button" className="compare-button" onClick={onRun} disabled={disabled || state === "running"}>
          <Play size={14} /> {state === "running" ? "Running five policies" : "Run comparison"}
        </button>
      </div>
      {comparison ? (
        <>
          <div className="comparison-trace">
            <strong>Frozen input</strong>
            <span>
              seed {comparison.trace.seed} · {comparison.trace.entities.toLocaleString()} initial entities · create {comparison.trace.creates.toLocaleString()} · delete {comparison.trace.deletes.toLocaleString()} · {comparison.trace.windows} windows · {comparison.trace.operationMix}
            </span>
          </div>
          <div className="event-table-wrap">
            <table>
              <thead>
                <tr><th>Policy</th><th>Actual CRUD time</th><th>Modeled total time</th><th>Overload windows</th><th>Peak node load</th><th>Copies</th></tr>
              </thead>
              <tbody>
                {comparison.results.map((result) => (
                  <tr key={result.policy} className={result.policy === "lstm" ? "comparison-focus" : ""}>
                    <td>{policyLabels[result.policy] || result.policy}</td>
                    <td>{formatNumber(result.crudActualMs, 2)} ms</td>
                    <td>{formatNumber(result.totalCompletionMs, 2)} ms</td>
                    <td className={result.overloadWindowRate > 0 ? "danger-text" : ""}>{formatNumber(result.overloadWindowRate * 100, 1)}%</td>
                    <td>{formatNumber(result.maxNodeLoadRatio * 100, 1)}%</td>
                    <td>{formatNumber(result.copies)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="comparison-note">{comparison.note}</p>
        </>
      ) : (
        <div className="empty-state comparison-empty">
          All policies will replay the same generated request sequence. Only the hotspot policy changes.
        </div>
      )}
    </section>
  );
}

function NumberField({ label, name, value, min, max, step = 1, onChange, disabled }) {
  return (
    <label className="field">
      <span>{label}</span>
      <input
        type="number"
        name={name}
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={onChange}
        disabled={disabled}
      />
    </label>
  );
}

export default function App() {
  const [settings, setSettings] = useState(initialSettings);
  const [status, setStatus] = useState("idle");
  const [history, setHistory] = useState([]);
  const [latest, setLatest] = useState(null);
  const [placement, setPlacement] = useState(null);
  const [selectedAllocationKey, setSelectedAllocationKey] = useState(null);
  const [message, setMessage] = useState("Ready");
  const [debugLogs, setDebugLogs] = useState([]);
  const [logEndpoint, setLogEndpoint] = useState("/api/logs");
  const [rdmaHealth, setRdmaHealth] = useState(null);
  const [kvStore, setKvStore] = useState(null);
  const [kvKey, setKvKey] = useState("1002");
  const [kvRecord, setKvRecord] = useState(null);
  const [kvMessage, setKvMessage] = useState("Query a durable entity record by key");
  const [comparison, setComparison] = useState(null);
  const [comparisonState, setComparisonState] = useState("idle");
  const [modelInfo, setModelInfo] = useState(null);
  const sourceRef = useRef(null);

  useEffect(() => {
    const controller = new AbortController();
    fetch(`/api/placement?nodes=${initialSettings.nodes}&buckets=${initialSettings.buckets}&entities=${initialSettings.entities}`, {
      signal: controller.signal,
    })
      .then((response) => {
        if (!response.ok) throw new Error(`Placement request failed (${response.status})`);
        return response.json();
      })
      .then((payload) => {
        setPlacement(payload);
        const first = payload.nodes?.flatMap((node) => node.entities)?.[0];
        setSelectedAllocationKey(first ? allocationKey(first) : null);
      })
      .catch((error) => {
        if (error.name !== "AbortError") appendDebug("ERROR", error.message);
      });
    return () => {
      controller.abort();
      sourceRef.current?.close();
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/kv/entities", { signal: controller.signal })
      .then(async (response) => {
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || `Entity store request failed (${response.status})`);
        setKvStore(payload);
        setSettings((current) => ({ ...current, entities: Math.min(100000, payload.count) }));
      })
      .catch((error) => {
        if (error.name !== "AbortError") setKvMessage(error.message);
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (settings.mode !== "rdma") {
      setRdmaHealth(null);
      return undefined;
    }
    const controller = new AbortController();
    setRdmaHealth({ checking: true });
    fetch("/api/rdma/health", { signal: controller.signal })
      .then(async (response) => {
        const payload = await response.json();
        setRdmaHealth(payload);
      })
      .catch((error) => {
        if (error.name !== "AbortError") {
          setRdmaHealth({ ok: false, error: error.message });
        }
      });
    return () => controller.abort();
  }, [settings.mode]);

  const hotBucket = latest?.buckets?.find((bucket) => bucket.id === latest.hotBucket);
  const progress = latest ? ((latest.windowId + 1) / latest.windowCount) * 100 : 0;
  const processedRequests = latest ? (latest.windowId + 1) * settings.requests : 0;
  const throughput = latest?.totalCompletionMs > 0
    ? processedRequests / (latest.totalCompletionMs / 1000)
    : 0;

  const eventRows = useMemo(() => history.slice(-7).reverse(), [history]);

  function appendDebug(level, text) {
    setDebugLogs((current) => [
      ...current,
      { time: new Date().toLocaleTimeString("en-GB"), level, text },
    ].slice(-80));
  }

  function changeSetting(event) {
    const { name, value } = event.target;
    setSettings((current) => ({ ...current, [name]: Number(value) }));
  }

  function selectPolicy(policy) {
    setSettings((current) => ({ ...current, policy }));
  }

  function selectMode(mode) {
    setSettings((current) => ({ ...current, mode }));
  }

  async function refreshEntityStoreAndPlacement(preferredId = null) {
    const storeResponse = await fetch("/api/kv/entities");
    const storePayload = await storeResponse.json();
    if (!storeResponse.ok) throw new Error(storePayload.error || "Could not refresh the entity store.");
    setKvStore(storePayload);
    const entityCount = Math.min(100000, storePayload.count);
    setSettings((current) => ({ ...current, entities: entityCount }));
    const placementResponse = await fetch(
      `/api/placement?nodes=${settings.nodes}&buckets=${settings.buckets}&entities=${entityCount}`,
    );
    const placementPayload = await placementResponse.json();
    if (!placementResponse.ok) throw new Error(placementPayload.error || "Could not refresh placement.");
    setPlacement(placementPayload);
    const allocated = placementPayload.nodes?.flatMap((node) => node.entities) || [];
    const selected = preferredId == null
      ? allocated.find((entity) => !entity.isReplica)
      : allocated.find((entity) => entity.id === preferredId && !entity.isReplica);
    if (selected) setSelectedAllocationKey(allocationKey(selected));
  }

  async function queryEntity(event) {
    event?.preventDefault();
    const id = Number(kvKey);
    if (!Number.isSafeInteger(id) || id <= 0) {
      setKvMessage("Enter a positive EntityID");
      return;
    }
    try {
      const response = await fetch(`/api/kv/entities/${id}`);
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || `Query failed (${response.status})`);
      setKvRecord(payload.entity);
      setKvMessage(`Loaded key ${id} from the durable HBKV file`);
      const allocated = placement?.nodes?.flatMap((node) => node.entities) || [];
      const primary = allocated.find((entity) => entity.id === id && !entity.isReplica);
      if (primary) setSelectedAllocationKey(allocationKey(primary));
    } catch (error) {
      setKvRecord(null);
      setKvMessage(error.message);
    }
  }

  async function createTank() {
    const id = Number(kvKey);
    if (!Number.isSafeInteger(id) || id <= 0) {
      setKvMessage("Enter a new positive EntityID first");
      return;
    }
    try {
      const response = await fetch("/api/kv/entities", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          id,
          callsign: `Tank-${id}`,
          entityType: "MainBattleTank",
          attributes: [
            { name: "position", valueType: "Vector3", value: "0.00,0.00,0.00" },
            { name: "velocity", valueType: "Vector3", value: "0.00,0.00,0.00" },
            { name: "health", valueType: "Float", value: "1.00" },
            { name: "ammunition", valueType: "Record", value: "APFSDS=30;HEAT=20;SMOKE=8" },
            { name: "status", valueType: "Enum", value: "READY" },
          ],
        }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || `Create failed (${response.status})`);
      setKvRecord(payload.entity);
      if ((kvStore?.count || 0) <= 1000) {
        await refreshEntityStoreAndPlacement(id);
        setKvMessage(`Created tank ${id}; placement has been refreshed`);
      } else {
        setKvStore((current) => current ? { ...current, count: current.count + 1 } : current);
        setSettings((current) => ({
          ...current,
          entities: Math.min(100000, current.entities + 1),
        }));
        setKvMessage(`Created tank ${id} in the durable log; placement refreshes on the next run`);
      }
    } catch (error) {
      setKvMessage(error.message);
    }
  }

  function stopRun() {
    sourceRef.current?.close();
    sourceRef.current = null;
    setStatus((current) => current === "running" ? "stopped" : current);
    setMessage("Stopped");
  }

  function startRun() {
    sourceRef.current?.close();
    setHistory([]);
    setLatest(null);
    setDebugLogs([]);
    setModelInfo(null);
    setStatus("running");
    setMessage(settings.mode === "rdma" ? "Connecting to both VMs" : "Starting simulator");

    const params = new URLSearchParams(
      Object.entries(settings).map(([key, value]) => [key, String(value)]),
    );
    const source = new EventSource(`/api/simulate?${params.toString()}`);
    sourceRef.current = source;

    source.onmessage = (event) => {
      const payload = JSON.parse(event.data);
      if (payload.type === "started") {
        setLogEndpoint(payload.logEndpoint || "/api/logs");
        appendDebug(
          "INFO",
          payload.mode === "rdma"
            ? `Run ${payload.runId} started on the compute VM`
            : `Run ${payload.runId} started with the local simulator`,
        );
        appendDebug("INFO", `${payload.policy}, ${payload.nodes} nodes, ${payload.entities} entities`);
        if (payload.lstmPrediction) {
          setModelInfo(payload.lstmPrediction);
          appendDebug(
            "INFO",
            `Frozen LSTM ${payload.lstmPrediction.checkpointHash} · threshold ${payload.lstmPrediction.minimumProbability}`,
          );
        }
        setMessage(`${policyLabels[payload.policy]} · ${payload.nodes} nodes · ${payload.entities} entities`);
      } else if (payload.type === "status" || payload.type === "rdma-status") {
        appendDebug("INFO", payload.message);
        setMessage(payload.message);
      } else if (payload.type === "rdma-log") {
        appendDebug(payload.level || "INFO", payload.message);
      } else if (payload.type === "placement") {
        setPlacement(payload);
        const allocated = payload.nodes?.flatMap((node) => node.entities) || [];
        setSelectedAllocationKey((current) => (
          allocated.some((entity) => allocationKey(entity) === current)
            ? current
            : allocated[0] ? allocationKey(allocated[0]) : null
        ));
        appendDebug(
          "INFO",
          `Allocated ${payload.entityCount} entities across ${payload.nodeCount} memory nodes (${formatBytes(payload.totalUsedBytes)})`,
        );
      } else if (payload.type === "window") {
        setLatest(payload);
        setHistory((current) => [...current, payload]);
        const copiedBucket = payload.decision?.bucketId;
        const copyMatchedHotspot = copiedBucket === payload.hotBucket;
        appendDebug(
          payload.copyApplied ? (copyMatchedHotspot ? "INFO" : "WARN") : "DEBUG",
          `W${payload.windowId + 1}: hot bucket ${payload.hotBucket}, load ${formatNumber(payload.maxLoadRatio * 100, 1)}%${payload.copyApplied ? `; copied bucket ${copiedBucket} to node ${payload.decision?.targetNode}${payload.rdmaCopy ? ` with RDMA sequence ${payload.rdmaSequence}` : ""}${copyMatchedHotspot ? "" : " (stale prediction)"}` : ""}`,
        );
        setMessage(`Window ${payload.windowId + 1} of ${payload.windowCount}`);
      } else if (payload.type === "memory") {
        setPlacement(payload);
        const allocated = payload.nodes?.flatMap((node) => node.entities) || [];
        setSelectedAllocationKey((current) => {
          if (allocated.some((entity) => allocationKey(entity) === current)) return current;
          const firstPrimary = allocated.find((entity) => !entity.isReplica);
          return firstPrimary ? allocationKey(firstPrimary) : null;
        });
        if (payload.expiredReplicas?.length) {
          const locations = payload.expiredReplicas
            .map((replica) => `bucket ${replica.bucketId} on node ${replica.nodeId}`)
            .join(", ");
          appendDebug("DEBUG", `W${payload.windowId + 1}: expired ${locations}`);
        }
      } else if (payload.type === "complete") {
        appendDebug("INFO", `Completed with ${payload.copies ?? 0} copies in ${formatNumber(payload.totalCompletionMs, 2)} ms`);
        setStatus("complete");
        setMessage(`Complete · CSV: ${payload.csv || "results/dashboard"}`);
        source.close();
        sourceRef.current = null;
      } else if (payload.type === "error") {
        appendDebug("ERROR", payload.message);
        setStatus("error");
        setMessage(payload.message);
        source.close();
        sourceRef.current = null;
      }
    };

    source.onerror = () => {
      if (sourceRef.current === source && source.readyState === EventSource.CLOSED) {
        setStatus("error");
        setMessage("Connection to the simulation service was closed");
      }
    };
  }

  async function runComparison() {
    setComparisonState("running");
    appendDebug("INFO", "Running all policies against one frozen request trace");
    try {
      const params = new URLSearchParams(
        Object.entries(settings).map(([key, value]) => [key, String(value)]),
      );
      const response = await fetch(`/api/compare?${params.toString()}`);
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || `Comparison failed (${response.status})`);
      setComparison(payload);
      setComparisonState("complete");
      appendDebug("INFO", `Policy comparison ${payload.runId} completed on the same trace`);
    } catch (error) {
      setComparisonState("error");
      appendDebug("ERROR", error.message);
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-block">
          <Database size={22} />
          <div>
            <h1>Hot-Bucket Replication Monitor</h1>
            <span>Local simulation and Soft-RoCE experiment controller</span>
          </div>
        </div>
        <div className="run-state">
          <span className={`state-dot ${status}`} />
          <div>
            <strong>{status === "running" ? "RUNNING" : status.toUpperCase()}</strong>
            <span>{message}</span>
          </div>
          <span className={`simulation-tag ${settings.mode === "rdma" ? "rdma" : ""}`}>
            {settings.mode === "rdma" ? "REAL RDMA" : "SIMULATION"}
          </span>
        </div>
      </header>

      <div className="workspace">
        <aside className="control-panel">
          <div className="panel-title">
            <h2>Run configuration</h2>
            <span>Seed {settings.seed}</span>
          </div>

          <div className="control-group">
            <label className="group-label">Execution mode</label>
            <div className="segment-control mode-control">
              <button
                type="button"
                className={settings.mode === "local" ? "active" : ""}
                onClick={() => selectMode("local")}
                disabled={status === "running"}
              >
                Local simulation
              </button>
              <button
                type="button"
                className={settings.mode === "rdma" ? "active" : ""}
                onClick={() => selectMode("rdma")}
                disabled={status === "running"}
              >
                Real RDMA
              </button>
            </div>
            {settings.mode === "rdma" && (
              <div className={`rdma-health ${rdmaHealth?.ok ? "ready" : rdmaHealth?.checking ? "checking" : "error"}`}>
                <strong>
                  {rdmaHealth?.checking
                    ? "Checking both VMs"
                    : rdmaHealth?.ok
                      ? "Both VMs ready"
                      : "VMs not ready"}
                </strong>
                <span>
                  {rdmaHealth?.ok
                    ? `${rdmaHealth.memory?.host} · ${rdmaHealth.client?.host} · ${rdmaHealth.calibration?.percentile} calibrated`
                    : rdmaHealth?.error
                      || rdmaHealth?.memory?.error
                      || rdmaHealth?.client?.error
                      || rdmaHealth?.calibration?.error
                      || "Power on both Ubuntu VMs first."}
                </span>
              </div>
            )}
          </div>

          <div className="control-group">
            <label className="group-label">Policy</label>
            <div className="segment-control">
              {Object.entries(policyLabels).map(([policy, label]) => (
                <button
                  key={policy}
                  type="button"
                  className={settings.policy === policy ? "active" : ""}
                  onClick={() => selectPolicy(policy)}
                  disabled={status === "running"}
                >
                  {label}
                </button>
              ))}
            </div>
            {settings.policy === "lstm" && (
              <div className="model-status">
                <strong>Frozen topology model</strong>
                <span>
                  {modelInfo
                    ? `${modelInfo.checkpointHash} · gate ${modelInfo.minimumProbability}`
                    : "One checkpoint is reused when Nodes or Buckets change"}
                </span>
              </div>
            )}
          </div>

          <div className="field-grid">
            <NumberField label="Nodes" name="nodes" value={settings.nodes} min={2} max={16} onChange={changeSetting} disabled={status === "running"} />
            <NumberField label="Buckets" name="buckets" value={settings.buckets} min={8} max={512} onChange={changeSetting} disabled={status === "running"} />
            <NumberField label="Entities" name="entities" value={settings.entities} min={2} max={100000} onChange={changeSetting} disabled={status === "running"} />
            <NumberField label="Windows" name="windows" value={settings.windows} min={7} max={200} onChange={changeSetting} disabled={status === "running"} />
            <NumberField label="Requests / window" name="requests" value={settings.requests} min={100} max={1000000} step={100} onChange={changeSetting} disabled={status === "running"} />
            <NumberField label="Node capacity" name="nodeCapacity" value={settings.nodeCapacity} min={100} max={1000000} step={100} onChange={changeSetting} disabled={status === "running"} />
            <NumberField label="Hotspot duration" name="hotspotDuration" value={settings.hotspotDuration} min={1} max={100} onChange={changeSetting} disabled={status === "running"} />
            <NumberField label="Severe threshold" name="threshold" value={settings.threshold} min={1} max={1000000} step={100} onChange={changeSetting} disabled={status === "running"} />
            <NumberField label="Seed" name="seed" value={settings.seed} min={0} max={4294967295} onChange={changeSetting} disabled={status === "running"} />
          </div>

          <div className="control-group range-group">
            <div className="range-label">
              <label htmlFor="delay">Playback delay</label>
              <span>{settings.delay} ms</span>
            </div>
            <input
              id="delay"
              name="delay"
              type="range"
              min="0"
              max="1000"
              step="50"
              value={settings.delay}
              onChange={changeSetting}
              disabled={status === "running"}
            />
          </div>

          {status === "running" ? (
            <button type="button" className="run-button stop" onClick={stopRun}>
              <Square size={17} fill="currentColor" /> Stop run
            </button>
          ) : (
            <button type="button" className="run-button" onClick={startRun}>
              <Play size={18} fill="currentColor" />
              {settings.mode === "rdma" ? "Start RDMA run" : "Start simulation"}
            </button>
          )}
        </aside>

        <main className="dashboard-main">
          <div className="progress-track"><div style={{ width: `${progress}%` }} /></div>

          <section className="metrics-row" aria-label="Current simulation metrics">
            <Metric icon={Flame} label="Current hot bucket" value={latest ? `#${latest.hotBucket}` : "-"} detail={hotBucket ? `${formatNumber(hotBucket.gets)} GET · Node ${hotBucket.homeNode}` : "No active window"} tone="red" />
            <Metric icon={Gauge} label="Maximum node load" value={latest ? `${formatNumber(latest.maxLoadRatio * 100, 1)}%` : "-"} detail={latest?.maxLoadRatio > 1 ? "Capacity exceeded" : "Within capacity"} tone={latest?.maxLoadRatio > 1 ? "red" : "green"} />
            <Metric icon={Activity} label="Simulated throughput" value={latest ? `${formatNumber(throughput / 1000, 1)}K` : "-"} detail="logical ops / second" tone="blue" />
            <Metric
              icon={Copy}
              label="Copies applied"
              value={latest ? formatNumber(latest.copies) : "-"}
              detail={latest?.rdmaCopy
                ? `S${latest.rdmaSequence} · WRITE ${formatNumber(latest.rdmaWriteMs, 2)} ms · ACK ${formatNumber(latest.rdmaEndToEndMs, 2)} ms`
                : latest
                  ? `${formatNumber(latest.copyCostMs, 2)} ms current cost`
                  : "No decisions"}
              tone="amber"
            />
          </section>

          <PolicyComparison
            comparison={comparison}
            state={comparisonState}
            onRun={runComparison}
            disabled={status === "running"}
          />

          <KvStorePanel
            store={kvStore}
            keyValue={kvKey}
            onKeyChange={setKvKey}
            onQuery={queryEntity}
            onCreateTank={createTank}
            record={kvRecord}
            message={kvMessage}
            disabled={status === "running"}
          />

          <EntityMemoryAllocation
            placement={placement}
            selectedAllocationKey={selectedAllocationKey}
            onSelect={(key) => {
              setSelectedAllocationKey(key);
              const selected = placement?.nodes?.flatMap((node) => node.entities)
                .find((entity) => allocationKey(entity) === key);
              if (selected) setKvKey(String(selected.id));
            }}
            hotBucket={latest?.hotBucket}
          />

          <div className="dashboard-grid">
            <section className="panel node-panel">
              <div className="section-heading">
                <div><Server size={18} /><h2>Node load</h2></div>
                <span>Window {latest ? latest.windowId + 1 : 0}</span>
              </div>
              <NodeLoads nodes={latest?.nodes} />
            </section>

            <section className="panel decision-panel">
              <div className="section-heading">
                <div><Copy size={18} /><h2>Replication decision</h2></div>
                <span className={latest?.copyApplied ? "decision-applied" : "decision-idle"}>
                  {latest?.copyApplied ? "APPLIED" : "NO COPY"}
                </span>
              </div>
              {latest?.decision ? (
                <div className="decision-content">
                  <div className="decision-route">
                    <div><span>Bucket</span><strong>#{latest.decision.bucketId}</strong></div>
                    <span className="route-arrow">→</span>
                    <div><span>Target</span><strong>Node {latest.decision.targetNode}</strong></div>
                  </div>
                  <dl>
                    <div><dt>Predicted GET</dt><dd>{formatNumber(latest.decision.predictedGets)}</dd></div>
                    <div><dt>Expected benefit</dt><dd>{formatNumber(latest.decision.expectedBenefitMs, 2)} ms</dd></div>
                    <div><dt>Expected cost</dt><dd>{formatNumber(latest.decision.expectedCostMs, 2)} ms</dd></div>
                  </dl>
                  <p>{latest.decision.reason}</p>
                </div>
              ) : (
                <div className="empty-state decision-empty">The policy made no replication decision in this window</div>
              )}
            </section>

            <section className="panel chart-panel">
              <LineChart history={history} valueKey="maxLoadRatio" color="#d33d3d" label="Maximum node load" unit="×" />
            </section>

            <section className="panel chart-panel">
              <LineChart history={history} valueKey="windowCompletionMs" color="#1f6f8b" label="Window completion time" unit=" ms" />
            </section>

            <section className="panel bucket-panel">
              <div className="section-heading">
                <div><Database size={18} /><h2>Bucket activity</h2></div>
                <div className="legend">
                  <span><i className="legend-low" />Low</span>
                  <span><i className="legend-high" />High</span>
                  <span><i className="legend-hot" />Hot</span>
                </div>
              </div>
              <BucketMap buckets={latest?.buckets} hotBucket={latest?.hotBucket} />
            </section>

            <section className="panel event-panel">
              <div className="section-heading">
                <div><Clock3 size={18} /><h2>Recent windows</h2></div>
                <span>{history.length} received</span>
              </div>
              <div className="event-table-wrap">
                <table>
                  <thead><tr><th>Window</th><th>Hot bucket</th><th>Load</th><th>Copy</th><th>Time</th></tr></thead>
                  <tbody>
                    {eventRows.map((entry) => (
                      <tr key={entry.windowId}>
                        <td>W{entry.windowId + 1}</td>
                        <td>#{entry.hotBucket}</td>
                        <td className={entry.maxLoadRatio > 1 ? "danger-text" : ""}>{formatNumber(entry.maxLoadRatio * 100, 1)}%</td>
                        <td>{entry.copyApplied ? `→ N${entry.decision?.targetNode}${entry.rdmaCopy ? ` · S${entry.rdmaSequence}` : ""}` : "-"}</td>
                        <td>{formatNumber(entry.windowCompletionMs, 2)} ms</td>
                      </tr>
                    ))}
                    {!eventRows.length && <tr><td colSpan="5" className="table-empty">No windows received</td></tr>}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="panel debug-panel">
              <div className="section-heading">
                <div><TerminalSquare size={18} /><h2>Debug log</h2></div>
                <a href={logEndpoint} target="_blank" rel="noreferrer">Open backend JSON</a>
              </div>
              <div className="debug-console" role="log" aria-live="polite">
                {debugLogs.map((entry, index) => (
                  <div className="debug-line" key={`${entry.time}-${index}`}>
                    <span className="log-time">{entry.time}</span>
                    <span className={`log-level ${entry.level.toLowerCase()}`}>{entry.level}</span>
                    <span>{entry.text}</span>
                  </div>
                ))}
                {!debugLogs.length && <div className="debug-empty">No backend events</div>}
              </div>
            </section>
          </div>
        </main>
      </div>
    </div>
  );
}
