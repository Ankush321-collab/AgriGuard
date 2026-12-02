"use client";

import * as React from "react";
import { BookOpen, ExternalLink, GraduationCap } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { RAGSource } from "@/lib/types";

interface RAGSourcesCardProps {
  sources?: RAGSource[];
}

export function RAGSourcesCard({ sources }: RAGSourcesCardProps) {
  if (!sources || sources.length === 0) return null;

  return (
    <Card className="overflow-hidden border-slate-200/90 bg-white/90 dark:border-slate-800/80 dark:bg-slate-900/85 backdrop-blur-sm shadow-sm">
      <CardHeader className="p-4 pb-3 border-b border-slate-100 dark:border-slate-800 bg-gradient-to-r from-teal-50/75 via-cyan-50/35 to-transparent dark:from-teal-950/30 dark:to-transparent flex flex-row items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-teal-500 to-cyan-600 text-white shadow-2xs">
            <BookOpen className="h-4 w-4" />
          </div>
          <CardTitle className="text-sm font-bold text-slate-900 dark:text-white">
            Agent 7: Extension Sources (RAG)
          </CardTitle>
        </div>
        <Badge variant="outline" className="text-xs shrink-0 bg-white/80 dark:bg-slate-800">
          {sources.length} Peer Sources
        </Badge>
      </CardHeader>

      <CardContent className="p-4 pt-3 space-y-3">
        {sources.map((src, i) => (
          <div
            key={i}
            className="rounded-xl border border-slate-200/70 bg-gradient-to-b from-slate-50/80 to-white p-3.5 dark:border-slate-800 dark:from-slate-800/60 dark:to-slate-900/60 space-y-1.5 transition-all hover:border-teal-300/80 dark:hover:border-teal-700/70"
          >
            <div className="flex items-start justify-between gap-2">
              <h5 className="text-xs font-bold text-slate-900 dark:text-slate-100 flex items-center gap-1.5">
                <GraduationCap className="h-3.5 w-3.5 text-teal-600 dark:text-teal-400 shrink-0" />
                <span>{src.title}</span>
              </h5>
              <Badge variant="secondary" className="font-mono text-[10px] shrink-0">
                {Math.round(src.relevanceScore * 100)}% Match
              </Badge>
            </div>

            <p className="text-[11px] font-medium text-emerald-700 dark:text-emerald-300 flex flex-wrap items-center gap-1">
              <span>{src.institution}</span>
              {src.year && <span>• {src.year}</span>}
              <span className="text-slate-400 dark:text-slate-500 font-normal">({src.source})</span>
            </p>

            <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
              {src.summary}
            </p>

            {src.url && (
              <a
                href={src.url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-[11px] font-semibold text-teal-700 dark:text-teal-400 hover:text-teal-800 dark:hover:text-teal-300 hover:underline pt-1"
              >
                <span>Read Extension Guidance</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            )}
          </div>
        ))}
      </CardContent>
    </Card>
  );
}
