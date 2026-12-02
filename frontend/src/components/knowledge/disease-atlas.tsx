"use client";

import * as React from "react";
import { SAMPLE_LEAVES } from "@/lib/sample-data";
import { SampleLeaf } from "@/lib/types";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Search, Sparkles, Layers, ArrowUpRight, ExternalLink, Leaf, FlaskConical } from "lucide-react";

interface DiseaseAtlasProps {
  onTestDisease: (sample: SampleLeaf) => void;
}

interface BackendSourceItem {
  disease_target: string;
  disease_synonyms?: string[];
  cultural_controls?: string[];
  chemical_regulations?: string;
  retrieved_passage?: string;
  organization?: string;
  url?: string;
}

export function DiseaseAtlas({ onTestDisease }: DiseaseAtlasProps) {
  const [searchQuery, setSearchQuery] = React.useState("");
  const [filterType, setFilterType] = React.useState<"all" | "fungal" | "viral" | "healthy">("all");
  const [backendSources, setBackendSources] = React.useState<BackendSourceItem[]>([]);

  React.useEffect(() => {
    fetch("/api/knowledge")
      .then((res) => res.json())
      .then((data) => {
        if (data && data.sources) {
          setBackendSources(data.sources);
        }
      })
      .catch((err) => console.error("Could not fetch backend KB:", err));
  }, []);

  const mergedLeaves = React.useMemo(() => {
    return SAMPLE_LEAVES.map((sample) => {
      const match = backendSources.find(
        (s) =>
          s.disease_target.toLowerCase() === sample.className.toLowerCase() ||
          (s.disease_synonyms &&
            s.disease_synonyms.some((syn) => syn.toLowerCase() === sample.className.toLowerCase()))
      );

      return {
        ...sample,
        backendSource: match || null,
        culturalControls: match?.cultural_controls || [],
        chemicalRegulations: match?.chemical_regulations || "Consult local agricultural extension guidelines.",
        passage: match?.retrieved_passage || sample.description,
        sourceOrg: match?.organization || "University Agricultural Extension",
        sourceUrl: match?.url || "https://ipm.ucanr.edu/",
      };
    });
  }, [backendSources]);

  const filteredLeaves = mergedLeaves.filter((leaf) => {
    const matchesSearch =
      leaf.className.toLowerCase().includes(searchQuery.toLowerCase()) ||
      leaf.pathogen.toLowerCase().includes(searchQuery.toLowerCase()) ||
      leaf.symptomsShort.toLowerCase().includes(searchQuery.toLowerCase());

    if (!matchesSearch) return false;

    if (filterType === "healthy") return leaf.className === "Healthy";
    if (filterType === "viral") return leaf.className === "Mosaic";
    if (filterType === "fungal") return leaf.className !== "Healthy" && leaf.className !== "Mosaic";
    return true;
  });

  return (
    <div className="space-y-6">
      {/* Intro Banner */}
      <section className="rounded-2xl border border-emerald-200/70 dark:border-emerald-900/50 bg-gradient-to-br from-emerald-50/85 via-teal-50/45 to-sky-50/65 dark:from-emerald-950/40 dark:via-slate-900/95 dark:to-teal-950/35 p-6 shadow-sm space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/25 bg-white/80 dark:bg-slate-900/80 px-3 py-1 text-[11px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-300 mb-2">
              <Layers className="h-3.5 w-3.5" />
              <span>Backend Curated Agronomy Database</span>
            </div>
            <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
              AppleLeaf9 Pathological Encyclopedia
            </h2>
            <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 mt-1 max-w-2xl">
              Verified precautions, cultural sanitation protocols, and chemical regulations fetched directly from the backend knowledge base.
            </p>
          </div>

          {/* Search & Filter Pills */}
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3">
            <div className="relative">
              <Search className="absolute left-3 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-slate-400" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search disease or pathogen..."
                className="w-full sm:w-56 rounded-full border border-slate-200/90 dark:border-slate-700 bg-white/90 dark:bg-slate-900/90 pl-8 pr-3.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-emerald-500/50"
              />
            </div>

            <div className="flex items-center gap-1.5 flex-wrap">
              {(["all", "fungal", "viral", "healthy"] as const).map((type) => (
                <button
                  key={type}
                  onClick={() => setFilterType(type)}
                  className={`rounded-full px-3 py-1.5 text-xs font-semibold capitalize transition-all cursor-pointer ${
                    filterType === type
                      ? "bg-gradient-to-r from-emerald-600 to-teal-600 text-white shadow-sm"
                      : "bg-white/90 dark:bg-slate-900/80 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-300 hover:bg-white dark:hover:bg-slate-800"
                  }`}
                >
                  {type === "all" ? "All 9 Classes" : type}
                </button>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* Grid of Diseases */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
        {filteredLeaves.map((leaf) => {
          const isHealthy = leaf.className === "Healthy";
          const isViral = leaf.className === "Mosaic";

          return (
            <Card
              key={leaf.id}
              className="clean-card group overflow-hidden rounded-xl transition-all duration-200 flex flex-col"
            >
              <div className="relative aspect-[16/10] w-full overflow-hidden bg-slate-100 dark:bg-slate-800 border-b border-slate-100 dark:border-slate-800">
                <img
                  src={leaf.imageUrl}
                  alt={leaf.className}
                  className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
                  loading="lazy"
                />
                <div className="absolute inset-0 bg-gradient-to-t from-slate-900/35 via-transparent to-transparent opacity-60" />
                <div className="absolute top-3 left-3">
                  <Badge
                    variant={isHealthy ? "success" : isViral ? "purple" : "destructive"}
                    className="text-xs font-semibold shadow-xs"
                  >
                    {isHealthy ? "Physiological Clean" : isViral ? "Systemic Virus" : "Fungal Pathogen"}
                  </Badge>
                </div>
              </div>

              <CardContent className="p-5 space-y-4 flex-1 flex flex-col">
                <div>
                  <h3 className="text-lg font-bold text-slate-900 dark:text-white group-hover:text-emerald-600 dark:group-hover:text-emerald-400 transition-colors">
                    {leaf.className}
                  </h3>
                  <p className="text-xs font-medium text-emerald-700 dark:text-emerald-400 italic">
                    {leaf.pathogen}
                  </p>
                </div>

                <div className="rounded-xl bg-slate-50/90 dark:bg-slate-800/60 border border-slate-200/70 dark:border-slate-700/60 p-3.5 space-y-2.5 text-xs flex-1">
                  <p className="text-slate-700 dark:text-slate-300 leading-relaxed font-normal">
                    {leaf.passage}
                  </p>

                  {leaf.culturalControls.length > 0 && (
                    <div className="pt-2 border-t border-slate-200/70 dark:border-slate-700/70 space-y-1">
                      <span className="text-[11px] font-bold text-slate-800 dark:text-slate-200 uppercase tracking-wider flex items-center gap-1">
                        <Leaf className="h-3 w-3 text-emerald-600 dark:text-emerald-400" />
                        Cultural Precautions:
                      </span>
                      <ul className="space-y-1 pl-1">
                        {leaf.culturalControls.slice(0, 3).map((ctrl, idx) => (
                          <li key={idx} className="text-[11px] text-slate-600 dark:text-slate-400 leading-normal">
                            • {ctrl}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <div className="pt-2 border-t border-slate-200/70 dark:border-slate-700/70">
                    <span className="text-[11px] font-bold text-slate-800 dark:text-slate-200 uppercase tracking-wider flex items-center gap-1">
                      <FlaskConical className="h-3 w-3 text-sky-600 dark:text-sky-400" />
                      Regulatory Notice:
                    </span>
                    <p className="text-[11px] text-slate-600 dark:text-slate-400 leading-normal mt-0.5">
                      {leaf.chemicalRegulations}
                    </p>
                  </div>
                </div>

                <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 pt-1">
                  <span className="truncate max-w-[180px] font-medium">{leaf.sourceOrg}</span>
                  <a
                    href={leaf.sourceUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="text-emerald-600 dark:text-emerald-400 hover:text-emerald-700 flex items-center gap-1 font-semibold"
                  >
                    Source <ExternalLink className="h-3 w-3" />
                  </a>
                </div>

                <Button
                  size="sm"
                  variant="outline"
                  onClick={() => onTestDisease(leaf)}
                  className="w-full text-xs gap-1.5 bg-white dark:bg-slate-900 hover:bg-gradient-to-r hover:from-emerald-50 hover:to-teal-50 dark:hover:from-emerald-950/60 dark:hover:to-teal-950/60 hover:text-emerald-700 dark:hover:text-emerald-300 hover:border-emerald-300 dark:hover:border-emerald-700 border-slate-200 dark:border-slate-700 font-semibold"
                >
                  <Sparkles className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                  Test Specimen In Studio
                  <ArrowUpRight className="h-3.5 w-3.5 ml-auto" />
                </Button>
              </CardContent>
            </Card>
          );
        })}
      </div>
    </div>
  );
}
