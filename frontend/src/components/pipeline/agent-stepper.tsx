"use client";

import * as React from "react";
import {
  Camera,
  Eye,
  CheckCircle2,
  AlertTriangle,
  Flame,
  Cpu,
  BookOpen,
  Sparkles,
  ShieldCheck,
  RotateCw,
  XCircle,
  MinusCircle,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { AgriGuardDiagnosisResult } from "@/lib/types";

interface AgentStepperProps {
  currentDiagnosis: AgriGuardDiagnosisResult | null;
  isLoading: boolean;
  activeStageIndex?: number;
}

interface AgentDefinition {
  number: number;
  name: string;
  role: string;
  icon: React.ElementType;
}

const AGENTS: AgentDefinition[] = [
  { number: 1, name: "Quality Guard", role: "Laplacian Blur & Lux", icon: Camera },
  { number: 2, name: "Leaf Presence", role: "ExG & HSV Masking", icon: Eye },
  { number: 3, name: "Apple Validator", role: "Malus Species Gate", icon: ShieldCheck },
  { number: 4, name: "Policy Router", role: "PASS / REVIEW / REJECT", icon: AlertTriangle },
  { number: 5, name: "Severity Profiler", role: "Lesion Quantification", icon: Flame },
  { number: 6, name: "Disease Classifier", role: "LightGBM + Voting", icon: Cpu },
  { number: 7, name: "RAG Retrieval", role: "Extension Sources", icon: BookOpen },
  { number: 8, name: "LLM Advisory", role: "IPM & Safety Guard", icon: Sparkles },
];

export function AgentStepper({
  currentDiagnosis,
  isLoading,
  activeStageIndex = 0,
}: AgentStepperProps) {
  const getAgentState = (index: number): { status: "completed" | "running" | "idle" | "failed" | "skipped"; metricBadge: string } => {
    if (isLoading) {
      if (index < activeStageIndex) return { status: "completed", metricBadge: "Done" };
      if (index === activeStageIndex) return { status: "running", metricBadge: "Running" };
      return { status: "idle", metricBadge: "" };
    }

    if (!currentDiagnosis) {
      return { status: "idle", metricBadge: "" };
    }

    const qPass = currentDiagnosis.quality?.passed ?? false;
    const lPass = currentDiagnosis.leafPresence?.passed ?? false;
    const aPass = currentDiagnosis.appleValidator?.passed ?? false;
    const decision = currentDiagnosis.policy.decision;

    // Agent 1: Quality
    if (index === 0) {
      return {
        status: qPass ? "completed" : "failed",
        metricBadge: `${Math.round(currentDiagnosis.quality.blurScore)} focus`,
      };
    }

    // Agent 2: Leaf Presence (short-circuited if Agent 1 failed)
    if (index === 1) {
      if (!qPass) return { status: "skipped", metricBadge: "Skipped" };
      return {
        status: lPass ? "completed" : "failed",
        metricBadge: `${Math.round(currentDiagnosis.leafPresence.leafAreaFraction * 100)}% leaf`,
      };
    }

    // Agent 3: Apple Validator (short-circuited if Agent 1 or 2 failed)
    if (index === 2) {
      if (!qPass || !lPass) return { status: "skipped", metricBadge: "Skipped" };
      return {
        status: aPass ? "completed" : "failed",
        metricBadge: `${Math.round(currentDiagnosis.appleValidator.appleConfidence * 100)}% Malus`,
      };
    }

    // Agent 4: Policy Router (always runs!)
    if (index === 3) {
      return {
        status: decision === "PASS" ? "completed" : "failed",
        metricBadge: decision,
      };
    }

    // Agents 5-8 only execute when Policy Router issues PASS
    if (decision !== "PASS") {
      return { status: "skipped", metricBadge: "Gated" };
    }

    if (index === 4) {
      return {
        status: "completed",
        metricBadge:
          currentDiagnosis.severity?.severityPercentage !== null &&
          currentDiagnosis.severity?.severityPercentage !== undefined
            ? `${currentDiagnosis.severity.severityPercentage}% area`
            : "Evaluated",
      };
    }
    if (index === 5) {
      return {
        status: "completed",
        metricBadge: currentDiagnosis.classifier
          ? `${Math.round(currentDiagnosis.classifier.confidence * 100)}% conf`
          : "Done",
      };
    }
    if (index === 6) {
      return {
        status: "completed",
        metricBadge: `${currentDiagnosis.sources?.length || 0} sources`,
      };
    }
    return { status: "completed", metricBadge: "Validated" };
  };

  return (
    <Card className="w-full overflow-hidden border border-slate-200/90 dark:border-slate-800 bg-white/95 dark:bg-slate-900/90 shadow-sm">
      <CardHeader className="py-3.5 px-5 border-b border-slate-100 dark:border-slate-800 bg-gradient-to-r from-slate-50/90 via-emerald-50/35 to-teal-50/35 dark:from-slate-900 dark:via-emerald-950/20 dark:to-slate-900 flex flex-row items-center justify-between gap-2">
        <div className="flex items-center gap-2.5">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-emerald-500 to-teal-600 text-white shadow-xs">
            <Cpu className="h-4 w-4" />
          </div>
          <div>
            <CardTitle className="text-sm font-bold text-slate-900 dark:text-white">
              LangGraph Multi-Agent Execution Trace
            </CardTitle>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Short-circuiting validation gates &amp; explainable diagnostic stages
            </p>
          </div>
        </div>

        {currentDiagnosis && (
          <Badge
            variant={
              currentDiagnosis.policy.decision === "PASS"
                ? "success"
                : currentDiagnosis.policy.decision === "REVIEW"
                ? "warning"
                : "destructive"
            }
            className="text-xs px-2.5 py-0.5 font-semibold"
          >
            Gate Status: {currentDiagnosis.policy.decision}
          </Badge>
        )}
      </CardHeader>

      <CardContent className="p-4 sm:p-5">
        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-2.5">
          {AGENTS.map((agent, index) => {
            const Icon = agent.icon;
            const { status, metricBadge } = getAgentState(index);

            return (
              <div
                key={agent.number}
                className={`relative flex flex-col rounded-xl border p-3 transition-all duration-300 ${
                  status === "running"
                    ? "border-emerald-500 bg-gradient-to-br from-emerald-50 to-teal-50/80 shadow-md ring-2 ring-emerald-500/20 dark:from-emerald-950/60 dark:to-teal-950/40 dark:border-emerald-400"
                    : status === "completed"
                    ? "border-emerald-200/80 bg-gradient-to-b from-white to-emerald-50/35 dark:border-emerald-900/70 dark:from-slate-900 dark:to-emerald-950/20"
                    : status === "failed"
                    ? "border-rose-300 bg-gradient-to-b from-rose-50/90 to-white dark:border-rose-800/80 dark:from-rose-950/40 dark:to-slate-900"
                    : "border-slate-200/70 bg-slate-50/60 opacity-60 dark:border-slate-800 dark:bg-slate-900/40"
                }`}
              >
                {/* Header row */}
                <div className="flex items-center justify-between mb-2">
                  <span className="text-[10px] font-mono font-bold text-slate-400 dark:text-slate-500">
                    A0{agent.number}
                  </span>
                  {status === "completed" && (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                  )}
                  {status === "running" && (
                    <RotateCw className="h-3.5 w-3.5 animate-spin text-emerald-600 dark:text-emerald-400" />
                  )}
                  {status === "failed" && (
                    <XCircle className="h-3.5 w-3.5 text-rose-600 dark:text-rose-400" />
                  )}
                  {status === "skipped" && (
                    <MinusCircle className="h-3.5 w-3.5 text-slate-400 dark:text-slate-500" />
                  )}
                </div>

                {/* Icon & Name */}
                <div className="mb-1.5 flex items-center gap-2">
                  <div
                    className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-lg ${
                      status === "running"
                        ? "bg-gradient-to-br from-emerald-500 to-teal-600 text-white"
                        : status === "completed"
                        ? "bg-emerald-100/90 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300"
                        : status === "failed"
                        ? "bg-rose-100 text-rose-700 dark:bg-rose-950 dark:text-rose-300"
                        : "bg-slate-100 text-slate-400 dark:bg-slate-800 dark:text-slate-500"
                    }`}
                  >
                    <Icon className="h-3.5 w-3.5" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-xs font-semibold text-slate-900 dark:text-slate-100">
                      {agent.name}
                    </p>
                  </div>
                </div>

                {/* Role / Metric */}
                <p className="truncate text-[10px] text-slate-500 dark:text-slate-400 mb-2">
                  {agent.role}
                </p>

                {metricBadge && (
                  <div className="mt-auto pt-1">
                    <span
                      className={`inline-block rounded-md px-1.5 py-0.5 text-[9px] font-mono font-semibold ${
                        status === "failed"
                          ? "bg-rose-100/80 text-rose-700 dark:bg-rose-950/70 dark:text-rose-300"
                          : status === "completed"
                          ? "bg-emerald-100/70 text-emerald-800 dark:bg-emerald-950/70 dark:text-emerald-300"
                          : "bg-slate-100 text-slate-600 dark:bg-slate-800 dark:text-slate-400"
                      }`}
                    >
                      {metricBadge}
                    </span>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}
