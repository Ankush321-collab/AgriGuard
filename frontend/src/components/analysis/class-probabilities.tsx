"use client";

import * as React from "react";
import { BarChart3, TrendingUp } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { AppleLeafClass } from "@/lib/types";

interface ClassProbabilitiesProps {
  probabilities?: Record<AppleLeafClass, number>;
  predictedClass?: AppleLeafClass;
}

export function ClassProbabilities({
  probabilities,
  predictedClass,
}: ClassProbabilitiesProps) {
  if (!probabilities) return null;

  const sortedEntries = Object.entries(probabilities).sort(
    ([, a], [, b]) => b - a
  ) as [AppleLeafClass, number][];

  return (
    <Card className="overflow-hidden border-slate-200/80 bg-gradient-to-b from-white to-emerald-50/20 dark:border-slate-800/80 dark:from-slate-900/95 dark:to-slate-900/80 backdrop-blur-sm">
      <CardHeader className="p-4 pb-3 border-b border-slate-100 dark:border-slate-800/80 bg-gradient-to-r from-emerald-50/65 via-teal-50/35 to-transparent dark:from-emerald-950/25 dark:to-transparent flex flex-row items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-emerald-500 to-teal-600 text-white shadow-2xs">
            <BarChart3 className="h-4 w-4" />
          </div>
          <CardTitle className="text-sm font-bold text-slate-900 dark:text-white">
            Agent 6: 9-Class Probability Spectrum
          </CardTitle>
        </div>
        <span className="text-[11px] font-mono text-slate-500 dark:text-slate-400">
          LightGBM + Voting
        </span>
      </CardHeader>

      <CardContent className="p-4 pt-3 space-y-2.5">
        {sortedEntries.map(([className, prob]) => {
          const isWinner = className === predictedClass;
          const pct = Math.round(prob * 1000) / 10;

          return (
            <div key={className} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span
                  className={`truncate max-w-[180px] sm:max-w-none ${
                    isWinner
                      ? "font-bold text-emerald-700 dark:text-emerald-400 flex items-center gap-1.5"
                      : "text-slate-600 dark:text-slate-400 font-medium"
                  }`}
                >
                  {isWinner && <TrendingUp className="h-3.5 w-3.5 inline shrink-0" />}
                  {className}
                </span>
                <span
                  className={`font-mono text-[11px] ${
                    isWinner
                      ? "font-bold text-emerald-700 dark:text-emerald-400"
                      : "text-slate-400 dark:text-slate-500"
                  }`}
                >
                  {pct.toFixed(1)}%
                </span>
              </div>

              <Progress
                value={Math.max(pct, 1)}
                className="h-1.5 bg-slate-100 dark:bg-slate-800"
                indicatorClassName={
                  isWinner
                    ? "bg-gradient-to-r from-emerald-500 via-teal-500 to-cyan-500"
                    : "bg-slate-300 dark:bg-slate-700"
                }
              />
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
}
