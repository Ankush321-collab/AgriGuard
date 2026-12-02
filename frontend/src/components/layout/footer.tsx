import * as React from "react";
import { Leaf, ShieldCheck } from "lucide-react";

export function Footer() {
  return (
    <footer className="relative border-t border-slate-200/80 bg-gradient-to-b from-slate-50/90 to-white dark:border-slate-800/80 dark:from-slate-950/90 dark:to-slate-950 py-10 text-xs text-slate-500 dark:text-slate-400">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8 mb-8">
          <div className="space-y-3">
            <div className="flex items-center gap-2 font-bold text-slate-900 dark:text-white text-sm">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-gradient-to-br from-emerald-500 to-teal-600 text-white shadow-xs">
                <Leaf className="h-3.5 w-3.5" />
              </span>
              AgriGuard-ML
            </div>
            <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
              Classical ML-only, multi-agent apple leaf disease detection framework utilizing 848 handcrafted visual descriptors and short-circuiting validation gates.
            </p>
          </div>

          <div>
            <h4 className="font-semibold text-slate-900 dark:text-slate-200 text-xs uppercase tracking-wider mb-2.5">
              Multi-Agent Architecture
            </h4>
            <ul className="space-y-1.5">
              <li>Quality Guard (Laplacian Blur &amp; Brightness)</li>
              <li>Foliage Presence (ExG &amp; HSV Texture)</li>
              <li>Species Gate (HistGradientBoosting)</li>
              <li>Policy Router (PASS / REVIEW / RETAKE / REJECT)</li>
              <li>Severity Profiler &amp; LightGBM Consensus</li>
            </ul>
          </div>

          <div>
            <h4 className="font-semibold text-slate-900 dark:text-slate-200 text-xs uppercase tracking-wider mb-2.5">
              Agronomy Knowledge Sources
            </h4>
            <ul className="space-y-1.5">
              <li>UC Integrated Pest Management (UC IPM)</li>
              <li>CABI PlantwisePlus Extension Repository</li>
              <li>Cornell &amp; Penn State Tree Fruit Guides</li>
              <li>USDA-ARS Apple Pathology Bulletins</li>
            </ul>
          </div>

          <div>
            <h4 className="font-semibold text-slate-900 dark:text-slate-200 text-xs uppercase tracking-wider mb-2.5">
              Compliance &amp; Safety
            </h4>
            <p className="text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
              AgriGuard-ML enforces IPM pesticide safety guardrails, zero-hallucination dosage abstention, and human-in-the-loop extension escalation on marginal cases.
            </p>
            <div className="mt-3 inline-flex items-center gap-1.5 rounded-full bg-emerald-50 dark:bg-emerald-950/50 border border-emerald-200/70 dark:border-emerald-800/60 px-2.5 py-1 text-[11px] font-medium text-emerald-700 dark:text-emerald-300">
              <ShieldCheck className="h-3.5 w-3.5" />
              <span>Evidence-Grounded Advisory</span>
            </div>
          </div>
        </div>

        <div className="border-t border-slate-200/70 dark:border-slate-800/70 pt-5 flex flex-col sm:flex-row items-center justify-between gap-3 text-slate-400 dark:text-slate-500">
          <div className="flex items-center gap-1.5">
            <span>Built for AppleLeaf9 Precision Agriculture</span>
            <span>•</span>
            <span>Next.js 16 + Tailwind CSS</span>
          </div>
          <div className="flex items-center gap-3">
            <span>CPU-Native Classical ML</span>
            <span>•</span>
            <span>Explainable AI</span>
          </div>
        </div>
      </div>
    </footer>
  );
}
