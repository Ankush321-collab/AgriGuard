"use client";

import * as React from "react";
import { Clock, Layers, Sparkles, Download } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { AgriGuardDiagnosisResult } from "@/lib/types";

interface DiagnosisHeroProps {
  diagnosis: AgriGuardDiagnosisResult;
  onExportReport?: () => void;
}

export function DiagnosisHero({ diagnosis }: DiagnosisHeroProps) {
  const isHealthy = diagnosis.classifier?.diseaseName === "Healthy";
  const confidencePct = Math.round((diagnosis.classifier?.confidence || 0) * 100);
  const decision = diagnosis.policy.decision;

  const downloadReportJson = () => {
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(diagnosis, null, 2));
    const downloadAnchor = document.createElement("a");
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute(
      "download",
      `AgriGuard_Report_${diagnosis.classifier?.diseaseName || "Diagnosis"}_${Date.now()}.json`
    );
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();
  };

  // Status-aware subtle simple gradients
  const cardGradient =
    decision === "REJECT" || decision === "RETAKE"
      ? "border-rose-200/80 dark:border-rose-900/60 bg-gradient-to-br from-rose-50/85 via-white to-orange-50/40 dark:from-rose-950/35 dark:via-slate-900/95 dark:to-slate-900"
      : decision === "REVIEW"
      ? "border-amber-200/80 dark:border-amber-900/60 bg-gradient-to-br from-amber-50/85 via-white to-yellow-50/40 dark:from-amber-950/35 dark:via-slate-900/95 dark:to-slate-900"
      : isHealthy
      ? "border-emerald-200/80 dark:border-emerald-900/60 bg-gradient-to-br from-emerald-50/90 via-teal-50/40 to-white dark:from-emerald-950/40 dark:via-slate-900/95 dark:to-teal-950/25"
      : "border-amber-200/80 dark:border-amber-900/50 bg-gradient-to-br from-amber-50/70 via-white to-rose-50/35 dark:from-amber-950/25 dark:via-slate-900/95 dark:to-rose-950/20";

  return (
    <Card className={`overflow-hidden border shadow-sm ${cardGradient}`}>
      <CardContent className="p-6">
        <div className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-6">
          {/* Main Diagnosis Info */}
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <Badge
                variant={
                  decision === "REJECT" || decision === "RETAKE"
                    ? "destructive"
                    : decision === "REVIEW"
                    ? "warning"
                    : isHealthy
                    ? "success"
                    : "destructive"
                }
                className="text-xs px-2.5 py-1 font-semibold uppercase tracking-wide"
              >
                {decision === "REJECT"
                  ? "Validation Gate: REJECT"
                  : decision === "RETAKE"
                  ? "Quality Gate: RETAKE"
                  : decision === "REVIEW"
                  ? "Expert Review Required"
                  : isHealthy
                  ? "Healthy Foliage"
                  : "Pathogen Detected"}
              </Badge>
              <Badge
                variant="outline"
                className="border-slate-300/80 dark:border-slate-700 bg-white/80 dark:bg-slate-900/80 text-xs px-2 py-0.5"
              >
                Gate Status: {decision}
              </Badge>
              {decision === "PASS" && (
                <Badge
                  variant="secondary"
                  className="text-xs px-2 py-0.5 bg-white/80 dark:bg-slate-800/90 text-slate-700 dark:text-slate-300"
                >
                  848 Handcrafted Features
                </Badge>
              )}
            </div>

            <div>
              <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
                {decision === "REJECT"
                  ? "Invalid or Non-Apple Leaf Rejected"
                  : decision === "RETAKE"
                  ? "Image Quality Issue — Retake Needed"
                  : decision === "REVIEW"
                  ? "Marginal Verification — Review Needed"
                  : diagnosis.classifier?.diseaseName || "Diagnosed Condition"}
              </h2>
              <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 mt-1.5 max-w-2xl leading-relaxed">
                {decision !== "PASS" && diagnosis.policy.reason
                  ? diagnosis.policy.reason
                  : diagnosis.advisory?.summary ||
                    "Diagnosis synthesized from multi-agent validation and LightGBM classification."}
              </p>
            </div>

            {/* Quick Metrics Strip */}
            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 dark:text-slate-400 pt-1">
              <div className="flex items-center gap-1.5">
                <Clock className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                <span>
                  Latency: <strong>{diagnosis.totalProcessingTimeMs}ms</strong>
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <Layers className="h-3.5 w-3.5 text-teal-600 dark:text-teal-400" />
                <span>
                  Validation: <strong>{decision === "PASS" ? "Full Consensus" : "Short-Circuited"}</strong>
                </span>
              </div>
              <div className="flex items-center gap-1.5">
                <Sparkles className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" />
                <span>
                  Pipeline: <strong>Multi-Agent LangGraph</strong>
                </span>
              </div>
            </div>
          </div>

          {/* Confidence Meter Badge & Export Button */}
          <div className="flex flex-col sm:flex-row lg:flex-col items-center sm:items-end justify-between w-full lg:w-auto gap-4 border-t lg:border-t-0 pt-4 lg:pt-0 border-slate-200/80 dark:border-slate-800">
            <div className="flex items-center gap-3 bg-white/90 dark:bg-slate-800/90 backdrop-blur-sm p-3.5 rounded-2xl border border-slate-200/70 dark:border-slate-700/70 shadow-xs">
              <div
                className={`relative flex h-14 w-14 items-center justify-center rounded-full font-extrabold text-base border-2 ${
                  decision !== "PASS"
                    ? "bg-gradient-to-br from-rose-50 to-orange-50 text-rose-600 border-rose-300 dark:from-rose-950/70 dark:to-slate-900 dark:text-rose-400 dark:border-rose-800"
                    : isHealthy
                    ? "bg-gradient-to-br from-emerald-50 to-teal-50 text-emerald-700 border-emerald-400/60 dark:from-emerald-950/70 dark:to-teal-950/50 dark:text-emerald-300"
                    : "bg-gradient-to-br from-amber-50 to-orange-50 text-amber-700 border-amber-400/60 dark:from-amber-950/60 dark:to-slate-900 dark:text-amber-300"
                }`}
              >
                {decision !== "PASS" ? "N/A" : `${confidencePct}%`}
              </div>
              <div>
                <p className="text-[11px] font-semibold text-slate-500 dark:text-slate-400 uppercase tracking-wider">
                  {decision !== "PASS" ? "Validation Status" : "Diagnostic Confidence"}
                </p>
                <p className="text-xs font-bold text-slate-900 dark:text-slate-100">
                  {decision === "REJECT"
                    ? "Rejected: Gate Policy"
                    : decision === "RETAKE"
                    ? "Rejected: Quality Threshold"
                    : decision === "REVIEW"
                    ? "Flagged: Extension Review"
                    : confidencePct >= 90
                    ? "High Statistical Certainty"
                    : confidencePct >= 75
                    ? "Adequate Confidence"
                    : "Marginal — Review Flag"}
                </p>
              </div>
            </div>

            <Button
              variant="outline"
              size="sm"
              onClick={downloadReportJson}
              className="w-full sm:w-auto gap-2 text-xs bg-white/90 dark:bg-slate-900/90"
            >
              <Download className="h-3.5 w-3.5" />
              Export Agronomy Report (.JSON)
            </Button>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
