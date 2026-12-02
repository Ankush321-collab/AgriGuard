"use client";

import * as React from "react";
import { Flame } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { SeverityResult } from "@/lib/types";

interface SeverityGaugeProps {
  severity?: SeverityResult;
}

export function SeverityGauge({ severity }: SeverityGaugeProps) {
  if (!severity) {
    return null;
  }

  const pct = severity.severityPercentage;
  const tier = severity.severityTier || "Unavailable";
  const isWithheld = pct === null || tier.includes("Unavailable") || tier.includes("Indeterminate");

  let tierBadgeVariant: "success" | "warning" | "destructive" | "secondary" = "success";
  let progressColor = "bg-gradient-to-r from-emerald-500 to-teal-500";
  let shortTierLabel = tier;

  if (isWithheld) {
    tierBadgeVariant = "secondary";
    progressColor = "bg-slate-300 dark:bg-slate-700";
    shortTierLabel = "Withheld";
  } else if (tier.includes("Healthy") || tier === "Minimal" || (pct !== null && pct < 1.0)) {
    tierBadgeVariant = "success";
    progressColor = "bg-gradient-to-r from-emerald-500 to-teal-500";
    shortTierLabel = "Healthy / Trace";
  } else if (tier.includes("Mild") || tier === "Low" || (pct !== null && pct < 10.0)) {
    tierBadgeVariant = "warning";
    progressColor = "bg-gradient-to-r from-amber-400 to-amber-500";
    shortTierLabel = "Mild (Stage 1)";
  } else if (tier.includes("Moderate") || (pct !== null && pct < 25.0)) {
    tierBadgeVariant = "warning";
    progressColor = "bg-gradient-to-r from-amber-500 to-orange-500";
    shortTierLabel = "Moderate (Stage 2)";
  } else {
    tierBadgeVariant = "destructive";
    progressColor = "bg-gradient-to-r from-orange-500 to-rose-600";
    shortTierLabel = "Severe (Stage 3)";
  }

  return (
    <Card className="overflow-hidden border-slate-200/80 bg-gradient-to-b from-white to-amber-50/20 dark:border-slate-800/80 dark:from-slate-900/95 dark:to-slate-900/80 backdrop-blur-sm">
      <CardHeader className="p-4 pb-3 border-b border-slate-100 dark:border-slate-800/80 bg-gradient-to-r from-amber-50/60 via-orange-50/30 to-transparent dark:from-amber-950/25 dark:to-transparent flex flex-row items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-amber-500 to-orange-500 text-white shadow-2xs">
            <Flame className="h-4 w-4" />
          </div>
          <CardTitle className="text-sm font-bold text-slate-900 dark:text-white">
            Agent 5: Severity Quantification
          </CardTitle>
        </div>
        <Badge variant={tierBadgeVariant} className="text-xs font-semibold">
          {isWithheld ? "Pending" : shortTierLabel}
        </Badge>
      </CardHeader>

      <CardContent className="p-4 pt-4 space-y-3.5">
        <div className="flex items-baseline justify-between">
          <span className="text-3xl font-black tracking-tight text-slate-900 dark:text-white">
            {isWithheld ? "Pending" : `${pct}%`}
          </span>
          <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
            {isWithheld ? "Segmentation Unavailable" : "Visible Foliar Lesion Area"}
          </span>
        </div>

        <Progress
          value={isWithheld ? 0 : Math.min(pct ?? 0, 100)}
          indicatorClassName={progressColor}
          className="h-2.5 bg-slate-100 dark:bg-slate-800"
        />

        <div className="grid grid-cols-4 text-[10px] text-slate-400 font-mono text-center pt-1.5 border-t border-slate-100 dark:border-slate-800/70">
          <span className={pct !== null && pct < 1 ? "font-bold text-emerald-600 dark:text-emerald-400" : ""}>
            &lt;1% Trace
          </span>
          <span className={pct !== null && pct >= 1 && pct < 10 ? "font-bold text-amber-500 dark:text-amber-400" : ""}>
            1-10% Mild
          </span>
          <span className={pct !== null && pct >= 10 && pct < 25 ? "font-bold text-orange-500 dark:text-orange-400" : ""}>
            10-25% Mod
          </span>
          <span className={pct !== null && pct >= 25 ? "font-bold text-rose-600 dark:text-rose-400" : ""}>
            &ge;25% Sev
          </span>
        </div>

        <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed pt-1">
          {severity.severityNote ||
            (isWithheld
              ? "Severity quantification could not be reliably computed for this image."
              : pct === 0
              ? "Specimen demonstrates clean leaf blade with negligible necrotic tissue detected."
              : `Localized lesions cover ${pct}% of the visible leaf blade (not whole-tree harvest loss).`)}
        </p>
      </CardContent>
    </Card>
  );
}
