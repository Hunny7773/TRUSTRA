import { useEffect, useMemo, useState } from "react";

import {
  getHealth,
  getModel,
  type HealthResponse,
  type ModelResponse,
} from "./api/trustra";

type IconName =
  | "overview"
  | "shield"
  | "users"
  | "events"
  | "analytics"
  | "model"
  | "monitor"
  | "activity"
  | "server"
  | "layers"
  | "clock"
  | "arrow"
  | "check"
  | "spark";

interface NavItem {
  label: string;
  icon: IconName;
}

const navItems: NavItem[] = [
  { label: "Overview", icon: "overview" },
  { label: "Risk Feed", icon: "shield" },
  { label: "Users", icon: "users" },
  { label: "Events", icon: "events" },
  { label: "Analytics", icon: "analytics" },
  { label: "Models", icon: "model" },
  { label: "Monitoring", icon: "monitor" },
];

function App() {
  const [health, setHealth] =
    useState<HealthResponse | null>(null);

  const [model, setModel] =
    useState<ModelResponse | null>(null);

  const [activePage, setActivePage] =
    useState("Overview");

  const [loading, setLoading] =
    useState(true);

  const [error, setError] =
    useState<string | null>(null);

  useEffect(() => {
    let mounted = true;

    async function loadSystemState() {
      try {
        setLoading(true);
        setError(null);

        const [
          healthResponse,
          modelResponse,
        ] = await Promise.all([
          getHealth(),
          getModel(),
        ]);

        if (!mounted) {
          return;
        }

        setHealth(healthResponse);
        setModel(modelResponse);
      } catch (err) {
        if (!mounted) {
          return;
        }

        setError(
          err instanceof Error
            ? err.message
            : "Unable to connect to TRUSTRA API.",
        );
      } finally {
        if (mounted) {
          setLoading(false);
        }
      }
    }

    loadSystemState();

    return () => {
      mounted = false;
    };
  }, []);

  const apiOnline =
    health?.status === "ok" &&
    health.model_loaded === true;

  const fusionWeights =
    model?.fusion?.weights;

  const runtimeLabel = useMemo(() => {
    if (loading) {
      return "Checking";
    }

    return apiOnline ? "Operational" : "Unavailable";
  }, [loading, apiOnline]);

  return (
    <div className="min-h-screen bg-[#060b12] text-slate-100">
      <div className="flex min-h-screen">
        {/* -------------------------------------------------- */}
        {/* SIDEBAR                                            */}
        {/* -------------------------------------------------- */}
        <aside className="hidden w-[248px] shrink-0 border-r border-white/[0.06] bg-[#08101a] lg:flex lg:flex-col">
          <div className="flex h-[76px] items-center border-b border-white/[0.06] px-5">
            <div className="flex items-center gap-3">
              <div className="relative flex h-10 w-10 items-center justify-center rounded-[13px] border border-cyan-400/20 bg-cyan-400/[0.07]">
                <div className="absolute inset-0 rounded-[13px] bg-cyan-400/[0.06] blur-md" />

                <div className="relative flex h-6 w-6 items-center justify-center rounded-md border border-cyan-300/30 bg-cyan-300/[0.08]">
                  <Icon
                    name="shield"
                    size={14}
                    className="text-cyan-300"
                  />
                </div>
              </div>

              <div>
                <p className="text-[15px] font-semibold tracking-[0.015em]">
                  TRUSTRA
                </p>

                <p className="mt-0.5 text-[10px] uppercase tracking-[0.16em] text-slate-500">
                  Risk Intelligence
                </p>
              </div>
            </div>
          </div>

          <div className="px-4 pt-7">
            <p className="px-3 text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-600">
              Workspace
            </p>

            <nav className="mt-3 space-y-1">
              {navItems.map((item) => {
                const active =
                  activePage === item.label;

                return (
                  <button
                    key={item.label}
                    type="button"
                    onClick={() =>
                      setActivePage(item.label)
                    }
                    className={`group flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition ${
                      active
                        ? "bg-white/[0.055] text-slate-100 ring-1 ring-white/[0.05]"
                        : "text-slate-500 hover:bg-white/[0.025] hover:text-slate-300"
                    }`}
                  >
                    <Icon
                      name={item.icon}
                      size={16}
                      className={
                        active
                          ? "text-cyan-300"
                          : "text-slate-600 group-hover:text-slate-400"
                      }
                    />

                    <span className="text-[13px] font-medium">
                      {item.label}
                    </span>

                    {item.label === "Risk Feed" && (
                      <span className="ml-auto h-1.5 w-1.5 rounded-full bg-amber-300/80" />
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="mt-auto border-t border-white/[0.06] p-4">
            <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-3.5 py-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      apiOnline
                        ? "bg-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.55)]"
                        : "bg-rose-400"
                    }`}
                  />

                  <span className="text-[11px] font-medium text-slate-300">
                    {runtimeLabel}
                  </span>
                </div>

                <Icon
                  name="activity"
                  size={13}
                  className="text-slate-600"
                />
              </div>

              <p className="mt-2 text-[10px] leading-4 text-slate-600">
                TRUSTRA inference service
              </p>
            </div>
          </div>
        </aside>

        {/* -------------------------------------------------- */}
        {/* MAIN                                                */}
        {/* -------------------------------------------------- */}
        <main className="min-w-0 flex-1">
          {/* Header */}
          <header className="flex min-h-[76px] items-center justify-between border-b border-white/[0.06] bg-[#07101a]/85 px-5 backdrop-blur-xl lg:px-8">
            <div>
              <div className="flex items-center gap-2">
                <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-600">
                  Security Intelligence
                </p>

                <span className="hidden h-px w-5 bg-slate-800 sm:block" />

                <span className="hidden text-[10px] uppercase tracking-[0.15em] text-slate-700 sm:block">
                  Local Runtime
                </span>
              </div>

              <h1 className="mt-1.5 text-[19px] font-semibold tracking-[-0.02em] text-slate-100">
                {activePage}
              </h1>
            </div>

            <div className="flex items-center gap-3">
              <div className="hidden items-center gap-2 rounded-full border border-white/[0.06] bg-white/[0.02] px-3 py-1.5 sm:flex">
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    apiOnline
                      ? "bg-emerald-400"
                      : "bg-rose-400"
                  }`}
                />

                <span className="text-[10px] font-medium text-slate-400">
                  {apiOnline
                    ? "API CONNECTED"
                    : "API OFFLINE"}
                </span>
              </div>

              <div className="flex h-9 w-9 items-center justify-center rounded-full border border-white/[0.08] bg-white/[0.035] text-[11px] font-semibold text-slate-300">
                JB
              </div>
            </div>
          </header>

          {/* Content */}
          <section className="px-5 py-7 lg:px-8 lg:py-8">
            {/* Hero */}
            <div className="relative overflow-hidden rounded-[20px] border border-white/[0.07] bg-gradient-to-br from-[#0c1824] via-[#0a131e] to-[#091019] p-6 shadow-[0_20px_60px_rgba(0,0,0,0.18)] lg:p-7">
              <div className="pointer-events-none absolute -right-20 -top-28 h-72 w-72 rounded-full bg-cyan-400/[0.055] blur-3xl" />
              <div className="pointer-events-none absolute bottom-[-120px] left-[32%] h-64 w-64 rounded-full bg-blue-500/[0.045] blur-3xl" />

              <div className="relative flex flex-col justify-between gap-7 xl:flex-row xl:items-end">
                <div className="max-w-2xl">
                  <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/10 bg-cyan-400/[0.045] px-2.5 py-1.5">
                    <Icon
                      name="spark"
                      size={12}
                      className="text-cyan-300"
                    />

                    <span className="text-[10px] font-semibold uppercase tracking-[0.16em] text-cyan-300/90">
                      Hybrid Detection Engine
                    </span>
                  </div>

                  <h2 className="mt-5 text-[28px] font-semibold tracking-[-0.035em] text-white sm:text-[32px]">
                    Behavioral threat intelligence,
                    <span className="text-slate-500">
                      {" "}
                      built around context.
                    </span>
                  </h2>

                  <p className="mt-4 max-w-xl text-[13px] leading-6 text-slate-500">
                    TRUSTRA combines learned behavioral patterns
                    with user-specific context to produce a
                    transparent anomaly and identity-risk decision.
                  </p>
                </div>

                <div className="flex shrink-0 flex-col items-start gap-2 xl:items-end">
                  <div className="flex items-center gap-2">
                    <span
                      className={`h-2 w-2 rounded-full ${
                        apiOnline
                          ? "bg-emerald-400 shadow-[0_0_12px_rgba(52,211,153,0.55)]"
                          : "bg-rose-400"
                      }`}
                    />

                    <span className="text-sm font-medium text-slate-200">
                      {runtimeLabel}
                    </span>
                  </div>

                  <span className="text-[10px] uppercase tracking-[0.16em] text-slate-600">
                    Inference runtime
                  </span>
                </div>
              </div>
            </div>

            {error && (
              <div className="mt-5 rounded-xl border border-rose-500/15 bg-rose-500/[0.04] px-4 py-3 text-[12px] text-rose-300">
                {error}
              </div>
            )}

            {/* Operational snapshot */}
            <div className="mt-5 grid gap-3 md:grid-cols-2 xl:grid-cols-4">
              <SnapshotCard
                icon="server"
                label="API"
                value={
                  loading
                    ? "Checking"
                    : apiOnline
                      ? "Operational"
                      : "Unavailable"
                }
                detail="FastAPI inference service"
                tone="cyan"
              />

              <SnapshotCard
                icon="layers"
                label="Model"
                value={
                  model?.artifact_schema_version
                    ? `Schema ${model.artifact_schema_version}`
                    : "—"
                }
                detail="Loaded artifact"
                tone="blue"
              />

              <SnapshotCard
                icon="users"
                label="Baselines"
                value={
                  model?.baseline_users?.toString() ??
                  "—"
                }
                detail="User profiles loaded"
                tone="violet"
              />

              <SnapshotCard
                icon="shield"
                label="Fusion"
                value={
                  model?.fusion?.threshold !== undefined
                    ? model.fusion.threshold.toFixed(2)
                    : "—"
                }
                detail="Frozen decision threshold"
                tone="amber"
              />
            </div>

            {/* Main content */}
            <div className="mt-5 grid gap-5 xl:grid-cols-[minmax(0,1.5fr)_minmax(320px,0.9fr)]">
              {/* Detection architecture */}
              <section className="rounded-[18px] border border-white/[0.07] bg-[#09111b]">
                <div className="flex items-center justify-between border-b border-white/[0.06] px-5 py-4">
                  <div>
                    <h3 className="text-[13px] font-semibold text-slate-200">
                      Detection Architecture
                    </h3>

                    <p className="mt-1 text-[10px] text-slate-600">
                      Components currently loaded by the runtime
                    </p>
                  </div>

                  <span className="rounded-md border border-white/[0.06] bg-white/[0.02] px-2.5 py-1 text-[9px] font-semibold uppercase tracking-[0.14em] text-slate-500">
                    Live
                  </span>
                </div>

                <div className="p-5">
                  <div className="grid gap-3 md:grid-cols-3">
                    <EngineCard
                      index="01"
                      title="Random Forest"
                      description="Primary learned anomaly detector"
                      value={
                        fusionWeights
                          ? `${Math.round(
                              fusionWeights.random_forest *
                                100,
                            )}%`
                          : "—"
                      }
                      accent="cyan"
                    />

                    <EngineCard
                      index="02"
                      title="Behavioral Risk"
                      description="User-specific contextual signal"
                      value={
                        fusionWeights
                          ? `${Math.round(
                              fusionWeights.behavioral_risk *
                                100,
                            )}%`
                          : "—"
                      }
                      accent="violet"
                    />

                    <EngineCard
                      index="03"
                      title="Risk Fusion"
                      description="Frozen hybrid decision layer"
                      value={
                        model?.fusion?.threshold !== undefined
                          ? model.fusion.threshold.toFixed(2)
                          : "—"
                      }
                      accent="amber"
                    />
                  </div>

                  <div className="mt-4 rounded-xl border border-dashed border-white/[0.07] bg-white/[0.012] px-4 py-4">
                    <div className="flex gap-3">
                      <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-cyan-400/10 bg-cyan-400/[0.045]">
                        <Icon
                          name="activity"
                          size={13}
                          className="text-cyan-300"
                        />
                      </div>

                      <div>
                        <p className="text-[12px] font-medium text-slate-300">
                          Event stream not connected yet
                        </p>

                        <p className="mt-1 text-[11px] leading-5 text-slate-600">
                          The inference engine is ready. Live
                          event telemetry will populate this area
                          after the streaming layer is connected.
                        </p>
                      </div>
                    </div>
                  </div>
                </div>
              </section>

              {/* Runtime configuration */}
              <section className="rounded-[18px] border border-white/[0.07] bg-[#09111b]">
                <div className="border-b border-white/[0.06] px-5 py-4">
                  <h3 className="text-[13px] font-semibold text-slate-200">
                    Runtime Configuration
                  </h3>

                  <p className="mt-1 text-[10px] text-slate-600">
                    Read directly from the active artifact
                  </p>
                </div>

                <div className="space-y-2 p-5">
                  <ConfigItem
                    label="RF threshold"
                    value={
                      model?.random_forest?.threshold?.toFixed(
                        2,
                      ) ?? "—"
                    }
                  />

                  <ConfigItem
                    label="Estimators"
                    value={
                      model?.random_forest?.n_estimators?.toString() ??
                      "—"
                    }
                  />

                  <ConfigItem
                    label="Max depth"
                    value={
                      model?.random_forest?.max_depth?.toString() ??
                      "—"
                    }
                  />

                  <ConfigItem
                    label="Fusion threshold"
                    value={
                      model?.fusion?.threshold?.toFixed(
                        2,
                      ) ?? "—"
                    }
                  />

                  <ConfigItem
                    label="Baseline users"
                    value={
                      model?.baseline_users?.toString() ??
                      "—"
                    }
                  />

                  <ConfigItem
                    label="Artifact schema"
                    value={
                      model?.artifact_schema_version ??
                      "—"
                    }
                  />
                </div>

                <div className="px-5 pb-5">
                  <div className="rounded-xl bg-gradient-to-r from-cyan-400/[0.04] to-blue-400/[0.025] px-4 py-3.5">
                    <div className="flex items-start gap-3">
                      <Icon
                        name="check"
                        size={14}
                        className="mt-0.5 text-emerald-400"
                      />

                      <div>
                        <p className="text-[11px] font-medium text-slate-300">
                          Model artifact verified
                        </p>

                        <p className="mt-1 text-[10px] leading-4 text-slate-600">
                          Loaded successfully without retraining.
                        </p>
                      </div>
                    </div>
                  </div>
                </div>
              </section>
            </div>

            {/* Lower row */}
            <div className="mt-5 grid gap-5 lg:grid-cols-[1.15fr_0.85fr]">
              <section className="rounded-[18px] border border-white/[0.07] bg-[#09111b]">
                <div className="border-b border-white/[0.06] px-5 py-4">
                  <div className="flex items-center justify-between">
                    <div>
                      <h3 className="text-[13px] font-semibold text-slate-200">
                        System Signals
                      </h3>

                      <p className="mt-1 text-[10px] text-slate-600">
                        Current application state
                      </p>
                    </div>

                    <Icon
                      name="activity"
                      size={14}
                      className="text-slate-600"
                    />
                  </div>
                </div>

                <div className="grid gap-px bg-white/[0.04] sm:grid-cols-3">
                  <SignalCell
                    label="API"
                    value={
                      apiOnline
                        ? "Connected"
                        : "Offline"
                    }
                    positive={apiOnline}
                  />

                  <SignalCell
                    label="Model"
                    value={
                      model?.model_loaded
                        ? "Loaded"
                        : "Missing"
                    }
                    positive={
                      model?.model_loaded === true
                    }
                  />

                  <SignalCell
                    label="Inference"
                    value={
                      apiOnline
                        ? "Ready"
                        : "Blocked"
                    }
                    positive={apiOnline}
                  />
                </div>
              </section>

              <section className="rounded-[18px] border border-white/[0.07] bg-[#09111b]">
                <div className="border-b border-white/[0.06] px-5 py-4">
                  <h3 className="text-[13px] font-semibold text-slate-200">
                    Artifact
                  </h3>

                  <p className="mt-1 text-[10px] text-slate-600">
                    Model provenance
                  </p>
                </div>

                <div className="p-5">
                  <div className="flex items-start gap-3">
                    <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-blue-400/10 bg-blue-400/[0.04]">
                      <Icon
                        name="clock"
                        size={14}
                        className="text-blue-300"
                      />
                    </div>

                    <div className="min-w-0">
                      <p className="text-[10px] uppercase tracking-[0.15em] text-slate-600">
                        Created
                      </p>

                      <p className="mt-1 text-[12px] font-medium text-slate-300">
                        {model?.artifact_created_at
                          ? new Date(
                              model.artifact_created_at,
                            ).toLocaleString()
                          : "—"}
                      </p>
                    </div>
                  </div>

                  <div className="mt-4 flex items-center gap-2 border-t border-white/[0.05] pt-4">
                    <span className="text-[10px] text-slate-600">
                      Schema
                    </span>

                    <span className="text-[11px] font-semibold text-slate-300">
                      {model?.artifact_schema_version ??
                        "—"}
                    </span>

                    <Icon
                      name="arrow"
                      size={11}
                      className="ml-auto text-slate-700"
                    />
                  </div>
                </div>
              </section>
            </div>
          </section>
        </main>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Small components                                                    */
/* ------------------------------------------------------------------ */

interface SnapshotCardProps {
  icon: IconName;
  label: string;
  value: string;
  detail: string;
  tone: "cyan" | "blue" | "violet" | "amber";
}

function SnapshotCard({
  icon,
  label,
  value,
  detail,
  tone,
}: SnapshotCardProps) {
  const toneClasses = {
    cyan: "border-cyan-400/10 bg-cyan-400/[0.035] text-cyan-300",
    blue: "border-blue-400/10 bg-blue-400/[0.035] text-blue-300",
    violet: "border-violet-400/10 bg-violet-400/[0.035] text-violet-300",
    amber: "border-amber-400/10 bg-amber-400/[0.035] text-amber-300",
  };

  return (
    <div className="rounded-[16px] border border-white/[0.07] bg-[#09111b] p-4 transition duration-200 hover:border-white/[0.11] hover:bg-[#0a131f]">
      <div className="flex items-center justify-between">
        <div
          className={`flex h-7 w-7 items-center justify-center rounded-lg border ${toneClasses[tone]}`}
        >
          <Icon
            name={icon}
            size={13}
          />
        </div>

        <span className="text-[9px] font-medium uppercase tracking-[0.14em] text-slate-700">
          Runtime
        </span>
      </div>

      <p className="mt-4 text-[10px] uppercase tracking-[0.14em] text-slate-600">
        {label}
      </p>

      <p className="mt-1.5 text-[18px] font-semibold tracking-[-0.025em] text-slate-200">
        {value}
      </p>

      <p className="mt-1 text-[10px] text-slate-600">
        {detail}
      </p>
    </div>
  );
}

interface EngineCardProps {
  index: string;
  title: string;
  description: string;
  value: string;
  accent: "cyan" | "violet" | "amber";
}

function EngineCard({
  index,
  title,
  description,
  value,
  accent,
}: EngineCardProps) {
  const accents = {
    cyan: {
      dot: "bg-cyan-300",
      glow: "bg-cyan-300/[0.08]",
      value: "text-cyan-300",
    },
    violet: {
      dot: "bg-violet-300",
      glow: "bg-violet-300/[0.08]",
      value: "text-violet-300",
    },
    amber: {
      dot: "bg-amber-300",
      glow: "bg-amber-300/[0.08]",
      value: "text-amber-300",
    },
  };

  const current = accents[accent];

  return (
    <div className="relative overflow-hidden rounded-xl border border-white/[0.06] bg-white/[0.018] p-4">
      <div
        className={`pointer-events-none absolute -right-8 -top-8 h-20 w-20 rounded-full blur-2xl ${current.glow}`}
      />

      <div className="relative">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span
              className={`h-1.5 w-1.5 rounded-full ${current.dot}`}
            />

            <span className="text-[9px] font-semibold uppercase tracking-[0.15em] text-slate-600">
              {index}
            </span>
          </div>

          <span
            className={`text-[18px] font-semibold tracking-[-0.025em] ${current.value}`}
          >
            {value}
          </span>
        </div>

        <h4 className="mt-5 text-[12px] font-semibold text-slate-300">
          {title}
        </h4>

        <p className="mt-1.5 text-[10px] leading-4 text-slate-600">
          {description}
        </p>
      </div>
    </div>
  );
}

interface ConfigItemProps {
  label: string;
  value: string;
}

function ConfigItem({
  label,
  value,
}: ConfigItemProps) {
  return (
    <div className="flex items-center justify-between rounded-lg border border-white/[0.05] bg-white/[0.015] px-3.5 py-3">
      <span className="text-[10px] text-slate-600">
        {label}
      </span>

      <span className="text-[11px] font-semibold text-slate-300">
        {value}
      </span>
    </div>
  );
}

interface SignalCellProps {
  label: string;
  value: string;
  positive: boolean;
}

function SignalCell({
  label,
  value,
  positive,
}: SignalCellProps) {
  return (
    <div className="bg-[#09111b] px-5 py-4">
      <p className="text-[9px] uppercase tracking-[0.15em] text-slate-700">
        {label}
      </p>

      <div className="mt-2 flex items-center gap-2">
        <span
          className={`h-1.5 w-1.5 rounded-full ${
            positive
              ? "bg-emerald-400"
              : "bg-rose-400"
          }`}
        />

        <span className="text-[11px] font-medium text-slate-400">
          {value}
        </span>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Inline icons                                                        */
/* ------------------------------------------------------------------ */

interface IconProps {
  name: IconName;
  size?: number;
  className?: string;
}

function Icon({
  name,
  size = 16,
  className = "",
}: IconProps) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.7,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    className,
  };

  switch (name) {
    case "overview":
      return (
        <svg {...common}>
          <rect x="3" y="3" width="7" height="7" rx="1.5" />
          <rect x="14" y="3" width="7" height="7" rx="1.5" />
          <rect x="3" y="14" width="7" height="7" rx="1.5" />
          <rect x="14" y="14" width="7" height="7" rx="1.5" />
        </svg>
      );

    case "shield":
      return (
        <svg {...common}>
          <path d="M12 3.5 19 6v5.3c0 4.3-2.7 7.8-7 9.2-4.3-1.4-7-4.9-7-9.2V6l7-2.5Z" />
          <path d="m9 12 2 2 4-4" />
        </svg>
      );

    case "users":
      return (
        <svg {...common}>
          <path d="M16 21v-1.6a3.4 3.4 0 0 0-3.4-3.4H7.4A3.4 3.4 0 0 0 4 19.4V21" />
          <circle cx="10" cy="8" r="3.2" />
          <path d="M20 21v-1.4a3.4 3.4 0 0 0-2.5-3.2" />
          <path d="M15.8 5.1a3.2 3.2 0 0 1 0 6.1" />
        </svg>
      );

    case "events":
      return (
        <svg {...common}>
          <rect x="4" y="4.5" width="16" height="15" rx="2" />
          <path d="M8 2.8v3.4M16 2.8v3.4M4 9h16" />
          <path d="M8 13h3M8 16h5" />
        </svg>
      );

    case "analytics":
      return (
        <svg {...common}>
          <path d="M4 19V5" />
          <path d="M4 19h16" />
          <path d="m7 15 3-4 3 2 5-7" />
        </svg>
      );

    case "model":
      return (
        <svg {...common}>
          <rect x="5" y="4" width="14" height="16" rx="2" />
          <path d="M9 8h6M9 12h6M9 16h3" />
        </svg>
      );

    case "monitor":
      return (
        <svg {...common}>
          <rect x="3.5" y="4" width="17" height="12" rx="2" />
          <path d="M8 20h8M12 16v4" />
        </svg>
      );

    case "activity":
      return (
        <svg {...common}>
          <path d="M3 12h4l2-6 4 12 2-6h6" />
        </svg>
      );

    case "server":
      return (
        <svg {...common}>
          <rect x="4" y="4" width="16" height="6" rx="1.5" />
          <rect x="4" y="14" width="16" height="6" rx="1.5" />
          <path d="M8 7h.01M8 17h.01" />
        </svg>
      );

    case "layers":
      return (
        <svg {...common}>
          <path d="m12 3 8 4-8 4-8-4 8-4Z" />
          <path d="m4 12 8 4 8-4M4 17l8 4 8-4" />
        </svg>
      );

    case "clock":
      return (
        <svg {...common}>
          <circle cx="12" cy="12" r="8.5" />
          <path d="M12 7v5l3 2" />
        </svg>
      );

    case "arrow":
      return (
        <svg {...common}>
          <path d="M5 12h13" />
          <path d="m13 7 5 5-5 5" />
        </svg>
      );

    case "check":
      return (
        <svg {...common}>
          <path d="m5 12 4 4L19 6" />
        </svg>
      );

    case "spark":
      return (
        <svg {...common}>
          <path d="m12 3 1.2 4.8L18 9l-4.8 1.2L12 15l-1.2-4.8L6 9l4.8-1.2L12 3Z" />
          <path d="m18.5 14 .6 2.2 2.1.6-2.1.6-.6 2.1-.6-2.1-2.1-.6 2.1-.6.6-2.2Z" />
        </svg>
      );

    default:
      return null;
  }
}

export default App;