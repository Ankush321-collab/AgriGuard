"use client";

import * as React from "react";
import { SAMPLE_LEAVES } from "@/lib/sample-data";
import { SampleLeaf } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Sparkles, CheckCircle2 } from "lucide-react";

interface SamplePickerProps {
  selectedSampleId: string | null;
  onSelectSample: (sample: SampleLeaf) => void;
  isLoading?: boolean;
}

export function SamplePicker({
  selectedSampleId,
  onSelectSample,
  isLoading = false,
}: SamplePickerProps) {
  return (
    <div className="w-full space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="flex h-6 w-6 items-center justify-center rounded-md bg-gradient-to-br from-emerald-500/15 to-teal-500/20 text-emerald-700 dark:text-emerald-400">
            <Sparkles className="h-3.5 w-3.5" />
          </span>
          <h3 className="text-sm font-bold text-slate-800 dark:text-slate-100">
            Or Test with AppleLeaf9 Dataset Samples
          </h3>
        </div>
        <span className="text-xs font-medium text-slate-500 dark:text-slate-400">
          9 Curated Benchmark Classes
        </span>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 lg:grid-cols-9 gap-2.5">
        {SAMPLE_LEAVES.map((sample) => {
          const isSelected = selectedSampleId === sample.id;
          const isHealthy = sample.className === "Healthy";

          return (
            <button
              key={sample.id}
              onClick={() => onSelectSample(sample)}
              disabled={isLoading}
              className={`group relative flex flex-col rounded-xl border p-2 text-left transition-all duration-200 focus:outline-none focus:ring-2 focus:ring-emerald-500 cursor-pointer overflow-hidden ${
                isSelected
                  ? "border-emerald-500 bg-gradient-to-b from-emerald-50/90 to-teal-50/60 shadow-md shadow-emerald-500/10 ring-1 ring-emerald-500/60 dark:from-emerald-950/60 dark:to-teal-950/40 dark:border-emerald-400"
                  : "border-slate-200/80 bg-white/90 hover:border-emerald-300/80 hover:-translate-y-0.5 hover:shadow-md dark:border-slate-800 dark:bg-slate-900/90 dark:hover:border-emerald-700/70"
              }`}
            >
              {/* Image thumbnail container */}
              <div className="relative aspect-square w-full overflow-hidden rounded-lg bg-slate-100 dark:bg-slate-800 mb-2">
                <img
                  src={sample.imageUrl}
                  alt={sample.className}
                  className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
                  loading="lazy"
                />
                {isSelected && (
                  <div className="absolute inset-0 bg-gradient-to-t from-emerald-900/45 via-emerald-600/20 to-transparent backdrop-blur-[1px] flex items-center justify-center">
                    <CheckCircle2 className="h-6 w-6 text-white drop-shadow-md" />
                  </div>
                )}
                <div className="absolute top-1 right-1">
                  <Badge
                    variant={isHealthy ? "success" : "secondary"}
                    className="text-[9px] px-1.5 py-0 font-semibold backdrop-blur-md bg-white/85 dark:bg-slate-900/85 shadow-2xs"
                  >
                    {isHealthy ? "Control" : "Sample"}
                  </Badge>
                </div>
              </div>

              {/* Title & Pathogen */}
              <div className="flex-1 min-w-0">
                <p className="truncate text-xs font-semibold text-slate-800 dark:text-slate-200 group-hover:text-emerald-600 dark:group-hover:text-emerald-400 transition-colors">
                  {sample.className}
                </p>
                <p className="truncate text-[10px] text-slate-500 dark:text-slate-400 italic">
                  {sample.pathogen.split(" ")[0]}
                </p>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
