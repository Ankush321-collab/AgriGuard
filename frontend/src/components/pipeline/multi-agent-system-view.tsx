"use client";

import * as React from "react";
import {
  Camera,
  Eye,
  ShieldCheck,
  Flame,
  Cpu,
  BookOpen,
  Sparkles,
  CheckCircle2,
  XCircle,
  HelpCircle,
  Zap,
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

export function MultiAgentSystemView() {
  return (
    <div className="space-y-8">
      {/* Overview header */}
      <section className="rounded-2xl border border-emerald-200/70 dark:border-emerald-900/50 bg-gradient-to-br from-emerald-50/85 via-teal-50/45 to-sky-50/70 dark:from-emerald-950/40 dark:via-slate-900/95 dark:to-teal-950/35 p-6 shadow-sm">
        <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/25 bg-white/80 dark:bg-slate-900/80 px-3 py-1 text-[11px] font-semibold uppercase tracking-wider text-emerald-700 dark:text-emerald-300 mb-2">
          <Cpu className="h-3.5 w-3.5" />
          <span>LangGraph StateGraph Architecture</span>
        </div>
        <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
          8-Agent Validation &amp; Diagnostic Pipeline
        </h2>
        <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 mt-1 max-w-3xl">
          Sequential short-circuiting validation gates protect the classical ML core from blurry, non-foliar, or foreign crop photos before quantifying severity and retrieving extension guidance.
        </p>
      </section>

      {/* 4-Phase Workflow Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        {/* Phase 1: Pre-classification */}
        <Card className="border-emerald-200/80 bg-gradient-to-b from-emerald-50/70 via-teal-50/25 to-white dark:border-emerald-900/60 dark:from-emerald-950/35 dark:via-slate-900/90 dark:to-slate-900">
          <CardHeader className="p-4 pb-2">
            <Badge variant="outline" className="w-fit text-[10px] border-emerald-500/40 bg-white/80 dark:bg-slate-900/80 text-emerald-700 dark:text-emerald-300">
              Phase 1: Pre-Classification
            </Badge>
            <CardTitle className="text-sm font-bold text-slate-900 dark:text-white mt-1">
              Quality &amp; Species Guards
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4 pt-1 space-y-3 text-xs">
            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-slate-200/70 dark:border-slate-800">
              <div className="flex items-center gap-2 font-semibold text-slate-800 dark:text-slate-200">
                <Camera className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                Agent 1: Quality Guard
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                Checks resolution (&ge; 256px), Laplacian variance (&ge; 8.0), and brightness (35–225). Short-circuits blurry photos.
              </p>
            </div>

            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-slate-200/70 dark:border-slate-800">
              <div className="flex items-center gap-2 font-semibold text-slate-800 dark:text-slate-200">
                <Eye className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                Agent 2: Leaf Presence
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                Applies Excess Green (ExG &ge; 8%) and HSV foliage + micro-texture variance (&ge; 10.0) to block non-plant objects.
              </p>
            </div>

            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-slate-200/70 dark:border-slate-800">
              <div className="flex items-center gap-2 font-semibold text-slate-800 dark:text-slate-200">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                Agent 3: Apple Validator
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                HistGradientBoosting on 848 features separates <em>Malus domestica</em> from pear, strawberry, citrus, and other crops.
              </p>
            </div>
          </CardContent>
        </Card>

        {/* Phase 2: Policy Gate */}
        <Card className="border-amber-200/80 bg-gradient-to-b from-amber-50/70 via-orange-50/20 to-white dark:border-amber-900/60 dark:from-amber-950/30 dark:via-slate-900/90 dark:to-slate-900">
          <CardHeader className="p-4 pb-2">
            <Badge variant="outline" className="w-fit text-[10px] border-amber-500/40 bg-white/80 dark:bg-slate-900/80 text-amber-700 dark:text-amber-300">
              Phase 2: Short-Circuit Gate
            </Badge>
            <CardTitle className="text-sm font-bold text-slate-900 dark:text-white mt-1">
              Agent 4: Policy Router
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4 pt-1 space-y-2.5 text-xs">
            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-emerald-200 dark:border-emerald-900/60">
              <div className="flex items-center gap-1.5 font-bold text-emerald-700 dark:text-emerald-400">
                <CheckCircle2 className="h-3.5 w-3.5" />
                PASS Outcome (&ge; 75% Malus)
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                All pre-checks satisfied. Image advances to severity quantification and LightGBM classification.
              </p>
            </div>

            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-amber-200 dark:border-amber-900/60">
              <div className="flex items-center gap-1.5 font-bold text-amber-700 dark:text-amber-400">
                <HelpCircle className="h-3.5 w-3.5" />
                REVIEW Outcome (50–75%)
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                Marginal confidence. Abstains from chemical spray advice; escalates to extension inspection.
              </p>
            </div>

            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-rose-200 dark:border-rose-900/60">
              <div className="flex items-center gap-1.5 font-bold text-rose-700 dark:text-rose-400">
                <XCircle className="h-3.5 w-3.5" />
                RETAKE / REJECT
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                Blurry, poorly lit, non-leaf, or foreign crop image blocked with actionable feedback.
              </p>
            </div>
          </CardContent>
        </Card>

        {/* Phase 3: Classical ML Engine */}
        <Card className="border-sky-200/80 bg-gradient-to-b from-sky-50/70 via-cyan-50/25 to-white dark:border-sky-900/60 dark:from-sky-950/30 dark:via-slate-900/90 dark:to-slate-900">
          <CardHeader className="p-4 pb-2">
            <Badge variant="outline" className="w-fit text-[10px] border-sky-500/40 bg-white/80 dark:bg-slate-900/80 text-sky-700 dark:text-sky-300">
              Phase 3: Explainable ML Core
            </Badge>
            <CardTitle className="text-sm font-bold text-slate-900 dark:text-white mt-1">
              848 → 801 Active Features
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4 pt-1 space-y-3 text-xs">
            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-slate-200/70 dark:border-slate-800">
              <div className="flex items-center gap-2 font-semibold text-slate-800 dark:text-slate-200">
                <Flame className="h-3.5 w-3.5 text-amber-500" />
                Agent 5: Severity Quantification
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                Multi-range OpenCV HSV lesion segmentation computes infected leaf pixel ratio (Trace &rarr; Stage 3 Severe).
              </p>
            </div>

            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-slate-200/70 dark:border-slate-800">
              <div className="flex items-center gap-2 font-semibold text-slate-800 dark:text-slate-200">
                <Cpu className="h-3.5 w-3.5 text-sky-600 dark:text-sky-400" />
                Agent 6: Disease Classifier
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                Consensus engine combining LightGBM and Soft-Voting Ensemble across 9 AppleLeaf9 classes on CPU.
              </p>
            </div>
          </CardContent>
        </Card>

        {/* Phase 4: RAG & Safety Advisory */}
        <Card className="border-teal-200/80 bg-gradient-to-b from-teal-50/70 via-emerald-50/25 to-white dark:border-teal-900/60 dark:from-teal-950/30 dark:via-slate-900/90 dark:to-slate-900">
          <CardHeader className="p-4 pb-2">
            <Badge variant="outline" className="w-fit text-[10px] border-teal-500/40 bg-white/80 dark:bg-slate-900/80 text-teal-700 dark:text-teal-300">
              Phase 4: Post-Diagnosis RAG
            </Badge>
            <CardTitle className="text-sm font-bold text-slate-900 dark:text-white mt-1">
              Agronomy Guidance
            </CardTitle>
          </CardHeader>
          <CardContent className="p-4 pt-1 space-y-3 text-xs">
            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-slate-200/70 dark:border-slate-800">
              <div className="flex items-center gap-2 font-semibold text-slate-800 dark:text-slate-200">
                <BookOpen className="h-3.5 w-3.5 text-teal-600 dark:text-teal-400" />
                Agent 7: Extension RAG
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                Retrieves verified factsheets from UC IPM, CABI PlantwisePlus, Cornell, and Penn State libraries.
              </p>
            </div>

            <div className="rounded-xl bg-white/95 p-3 shadow-2xs dark:bg-slate-900/90 border border-slate-200/70 dark:border-slate-800">
              <div className="flex items-center gap-2 font-semibold text-slate-800 dark:text-slate-200">
                <Sparkles className="h-3.5 w-3.5 text-emerald-600 dark:text-emerald-400" />
                Agent 8: Safety &amp; Advisory
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400 mt-1">
                Synthesizes cultural sanitation and regulatory guidance while blocking hallucinated chemical dosages.
              </p>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Feature Engineering Breakdown Table */}
      <Card className="overflow-hidden border-slate-200/90 bg-white/90 dark:border-slate-800 dark:bg-slate-900/90 shadow-sm">
        <CardHeader className="p-5 pb-3 border-b border-slate-100 dark:border-slate-800 bg-gradient-to-r from-slate-50/90 via-emerald-50/35 to-transparent dark:from-slate-900 dark:via-emerald-950/20 dark:to-transparent">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Zap className="h-4 w-4 text-emerald-600 dark:text-emerald-400" />
              <CardTitle className="text-sm font-bold text-slate-900 dark:text-white">
                Handcrafted Feature Engineering (Total: 848 Raw &rarr; 801 Active Features)
              </CardTitle>
            </div>
            <Badge variant="secondary" className="text-xs">
              Zero Deep Learning Latency (CPU Native)
            </Badge>
          </div>
        </CardHeader>
        <CardContent className="p-5 pt-2">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 dark:border-slate-800 text-slate-500 dark:text-slate-400">
                <tr>
                  <th className="py-2.5 pr-4 font-semibold">Descriptor Family</th>
                  <th className="py-2.5 pr-4 font-semibold">Dimensions</th>
                  <th className="py-2.5 pr-4 font-semibold">Extracted Descriptors</th>
                  <th className="py-2.5 font-semibold">Biological Rationale</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/70 text-slate-700 dark:text-slate-300">
                <tr>
                  <td className="py-3 pr-4 font-semibold text-emerald-700 dark:text-emerald-400">
                    Color Histogram &amp; Moments
                  </td>
                  <td className="py-3 pr-4 font-mono">524</td>
                  <td className="py-3 pr-4">3D HSV histogram (8&times;8&times;8 = 512) + RGB/HSV mean &amp; std (12)</td>
                  <td className="py-3 text-slate-500 dark:text-slate-400">
                    Captures chlorotic yellow halos in Rust, dark necrosis in Alternaria, and olive tones in Scab
                  </td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-semibold text-teal-700 dark:text-teal-400">
                    HOG (Oriented Gradients)
                  </td>
                  <td className="py-3 pr-4 font-mono">288</td>
                  <td className="py-3 pr-4">128&times;128 gray, 8 orientations, 32&times;32 cells, 2&times;2 blocks</td>
                  <td className="py-3 text-slate-500 dark:text-slate-400">
                    Distinguishes feathery Scab lesion borders from circular Frogeye margins and primary leaf veins
                  </td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-semibold text-sky-700 dark:text-sky-400">
                    GLCM Haralick &amp; LBP Texture
                  </td>
                  <td className="py-3 pr-4 font-mono">23</td>
                  <td className="py-3 pr-4">13 Haralick texture moments + 10 Uniform LBP bins (P=8, R=1)</td>
                  <td className="py-3 text-slate-500 dark:text-slate-400">
                    Separates powdery mildew surface roughness and fungal mycelium from smooth healthy cuticles
                  </td>
                </tr>
                <tr>
                  <td className="py-3 pr-4 font-semibold text-amber-700 dark:text-amber-400">
                    Hu Moments &amp; Contour Shape
                  </td>
                  <td className="py-3 pr-4 font-mono">13</td>
                  <td className="py-3 pr-4">7 log Hu Moments + 6 contour metrics (solidity, circularity, extent, etc.)</td>
                  <td className="py-3 text-slate-500 dark:text-slate-400">
                    Quantifies blade aspect ratio, curling, and perimeter irregularity invariant to rotation/scale
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
