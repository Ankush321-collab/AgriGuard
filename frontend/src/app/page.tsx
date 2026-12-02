"use client";

import * as React from "react";
import confetti from "canvas-confetti";
import { Header } from "@/components/layout/header";
import { Footer } from "@/components/layout/footer";
import { ImageUploader } from "@/components/diagnosis/image-uploader";
import { SamplePicker } from "@/components/diagnosis/sample-picker";
import { DiagnosisHero } from "@/components/analysis/diagnosis-hero";
import { SeverityGauge } from "@/components/analysis/severity-gauge";
import { ClassProbabilities } from "@/components/analysis/class-probabilities";
import { AdvisoryReport } from "@/components/advisory/advisory-report";
import { RAGSourcesCard } from "@/components/advisory/rag-sources-card";
import { DiseaseAtlas } from "@/components/knowledge/disease-atlas";
import { MultiAgentSystemView } from "@/components/pipeline/multi-agent-system-view";
import { AgentStepper } from "@/components/pipeline/agent-stepper";
import { SAMPLE_LEAVES } from "@/lib/sample-data";
import { SampleLeaf, AgriGuardDiagnosisResult } from "@/lib/types";
import { ShieldCheck, RefreshCw, AlertCircle, Loader2, Cpu, Layers, Zap } from "lucide-react";
import { Button } from "@/components/ui/button";

export default function Home() {
  const [activeTab, setActiveTab] = React.useState<string>("diagnosis");
  const [selectedFile, setSelectedFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(() => SAMPLE_LEAVES[1]?.imageUrl ?? null);
  const [selectedSample, setSelectedSample] = React.useState<SampleLeaf | null>(() => SAMPLE_LEAVES[1] ?? null);
  const [isLoading, setIsLoading] = React.useState(false);
  const [activeStageIndex, setActiveStageIndex] = React.useState(0);
  const [diagnosisResult, setDiagnosisResult] = React.useState<AgriGuardDiagnosisResult | null>(null);
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);
  const resultsRef = React.useRef<HTMLDivElement>(null);

  // Subtle stage progression indicator while backend LangGraph pipeline runs
  React.useEffect(() => {
    if (!isLoading) return;
    const timer = setInterval(() => {
      setActiveStageIndex((prev) => (prev < 7 ? prev + 1 : prev));
    }, 550);
    return () => clearInterval(timer);
  }, [isLoading]);

  const handleImageSelected = (file: File | null, url: string | null) => {
    setSelectedFile(file);
    setPreviewUrl(url);
    setSelectedSample(null);
    setDiagnosisResult(null);
    setErrorMessage(null);
  };

  const handleSelectSample = (sample: SampleLeaf) => {
    setSelectedSample(sample);
    setSelectedFile(null);
    setPreviewUrl(sample.imageUrl);
    setDiagnosisResult(null);
    setErrorMessage(null);
  };

  const handleTestFromAtlas = (sample: SampleLeaf) => {
    setSelectedSample(sample);
    setSelectedFile(null);
    setPreviewUrl(sample.imageUrl);
    setActiveTab("diagnosis");
    setDiagnosisResult(null);
    setErrorMessage(null);
  };

  const runDiagnosis = async () => {
    if (!previewUrl && !selectedFile && !selectedSample) return;

    setIsLoading(true);
    setActiveStageIndex(0);
    setErrorMessage(null);

    try {
      let resData: AgriGuardDiagnosisResult;

      if (selectedFile) {
        const formData = new FormData();
        formData.append("file", selectedFile);
        const res = await fetch("/api/diagnose", {
          method: "POST",
          body: formData,
        });
        if (!res.ok) throw new Error("Diagnosis API failed");
        resData = await res.json();
      } else if (selectedSample) {
        const res = await fetch("/api/diagnose", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sampleFilename: selectedSample.filename,
            sampleId: selectedSample.id,
          }),
        });
        if (!res.ok) throw new Error("Diagnosis API failed");
        resData = await res.json();
      } else {
        throw new Error("No image selected");
      }

      setDiagnosisResult(resData);

      // Trigger celebratory confetti on validated diagnosis
      if (resData.policy.decision === "PASS") {
        try {
          confetti({
            particleCount: 45,
            spread: 60,
            origin: { y: 0.6 },
            colors: ["#10b981", "#14b8a6", "#0ea5e9"],
          });
        } catch {
          // ignore in SSR/no-canvas
        }
      }

      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 150);
    } catch (err: unknown) {
      console.error("Diagnosis error:", err);
      const msg = err instanceof Error ? err.message : "Failed to execute backend diagnosis pipeline";
      setErrorMessage(msg);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col text-slate-900 dark:text-slate-100 subtle-mesh-bg selection:bg-emerald-500 selection:text-white">
      <Header activeTab={activeTab} onTabChange={setActiveTab} />

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
        {/* Tab 1: Diagnosis Studio */}
        {activeTab === "diagnosis" && (
          <div className="space-y-8">
            {/* Refined Gradient Hero Intro */}
            <section className="relative overflow-hidden rounded-2xl border border-emerald-200/70 dark:border-emerald-900/50 bg-gradient-to-br from-emerald-50/90 via-teal-50/50 to-sky-50/75 dark:from-emerald-950/45 dark:via-slate-900/95 dark:to-teal-950/40 p-6 sm:p-8 shadow-sm">
              <div className="pointer-events-none absolute -right-16 -top-16 h-56 w-56 rounded-full bg-gradient-to-br from-emerald-400/20 to-teal-400/10 blur-2xl" />
              <div className="relative flex flex-col lg:flex-row lg:items-center justify-between gap-6">
                <div className="space-y-2.5">
                  <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/25 bg-white/80 dark:bg-slate-900/80 px-3 py-1 text-[11px] font-semibold tracking-wide uppercase text-emerald-700 dark:text-emerald-300 shadow-2xs">
                    <ShieldCheck className="h-3.5 w-3.5" />
                    <span>Precision Agronomy Diagnostic Studio</span>
                  </div>

                  <h1 className="text-2xl sm:text-3xl lg:text-4xl font-extrabold tracking-tight text-slate-900 dark:text-white">
                    Apple Leaf{" "}
                    <span className="bg-gradient-to-r from-emerald-600 via-teal-600 to-cyan-600 dark:from-emerald-400 dark:via-teal-300 dark:to-cyan-400 bg-clip-text text-transparent">
                      Disease Detection
                    </span>
                  </h1>

                  <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 max-w-2xl leading-relaxed">
                    Upload an apple leaf photograph or pick a benchmark specimen. Our 8-agent LangGraph pipeline validates image clarity, confirms <em>Malus domestica</em> species, extracts 848 handcrafted descriptors, and generates citation-backed IPM guidance.
                  </p>
                </div>

                <div className="flex flex-col sm:flex-row lg:flex-col items-start sm:items-center lg:items-end gap-3 shrink-0">
                  <div className="grid grid-cols-3 gap-2 text-center">
                    <div className="rounded-xl border border-white/80 dark:border-slate-800 bg-white/80 dark:bg-slate-900/80 backdrop-blur-sm px-3 py-2 shadow-2xs">
                      <div className="flex items-center justify-center gap-1 text-[11px] font-bold text-emerald-700 dark:text-emerald-400">
                        <Cpu className="h-3 w-3" />
                        <span>8 Agents</span>
                      </div>
                      <p className="text-[10px] text-slate-500 dark:text-slate-400">LangGraph</p>
                    </div>
                    <div className="rounded-xl border border-white/80 dark:border-slate-800 bg-white/80 dark:bg-slate-900/80 backdrop-blur-sm px-3 py-2 shadow-2xs">
                      <div className="flex items-center justify-center gap-1 text-[11px] font-bold text-teal-700 dark:text-teal-400">
                        <Layers className="h-3 w-3" />
                        <span>848 → 801</span>
                      </div>
                      <p className="text-[10px] text-slate-500 dark:text-slate-400">Features</p>
                    </div>
                    <div className="rounded-xl border border-white/80 dark:border-slate-800 bg-white/80 dark:bg-slate-900/80 backdrop-blur-sm px-3 py-2 shadow-2xs">
                      <div className="flex items-center justify-center gap-1 text-[11px] font-bold text-sky-700 dark:text-sky-400">
                        <Zap className="h-3 w-3" />
                        <span>9 Classes</span>
                      </div>
                      <p className="text-[10px] text-slate-500 dark:text-slate-400">CPU Native</p>
                    </div>
                  </div>

                  {diagnosisResult && (
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => {
                        setDiagnosisResult(null);
                        setSelectedFile(null);
                        setSelectedSample(null);
                        setPreviewUrl(null);
                      }}
                      className="w-fit text-xs gap-1.5 bg-white/90 dark:bg-slate-900/90"
                    >
                      <RefreshCw className="h-3.5 w-3.5" />
                      New Scan
                    </Button>
                  )}
                </div>
              </div>
            </section>

            {/* Interactive Uploader & Sample Picker */}
            <div className="space-y-6">
              <ImageUploader
                onImageSelected={handleImageSelected}
                onRunDiagnosis={runDiagnosis}
                selectedPreviewUrl={previewUrl}
                selectedFileName={selectedFile?.name || null}
                isLoading={isLoading}
                activeSampleTitle={selectedSample?.name}
              />

              <SamplePicker
                selectedSampleId={selectedSample?.id || null}
                onSelectSample={handleSelectSample}
                isLoading={isLoading}
              />
            </div>

            {/* Live Loading State + Pipeline Stepper */}
            {isLoading && (
              <div className="space-y-4">
                <div className="flex flex-col items-center justify-center p-7 rounded-2xl border border-emerald-200/80 bg-gradient-to-r from-emerald-50/75 via-teal-50/55 to-sky-50/70 dark:border-emerald-900/50 dark:from-emerald-950/35 dark:via-slate-900/80 dark:to-teal-950/35 text-center shadow-sm">
                  <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-emerald-500 to-teal-600 text-white mb-3 shadow-md shadow-emerald-500/20">
                    <Loader2 className="h-6 w-6 animate-spin" />
                  </div>
                  <h3 className="text-sm font-bold text-slate-800 dark:text-slate-100">
                    Executing LangGraph Multi-Agent Pipeline...
                  </h3>
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-1 max-w-md">
                    Running blur/exposure audit, leaf segmentation, species verification, LightGBM ensemble scoring, and extension RAG lookup.
                  </p>
                </div>

                <AgentStepper
                  currentDiagnosis={null}
                  isLoading={true}
                  activeStageIndex={activeStageIndex}
                />
              </div>
            )}

            {/* Error Message */}
            {errorMessage && (
              <div className="rounded-xl border border-red-200 bg-gradient-to-r from-red-50 to-rose-50/60 p-4 text-xs text-red-800 dark:border-red-900 dark:from-red-950/50 dark:to-rose-950/40 dark:text-red-300 flex items-center gap-2.5 shadow-xs">
                <AlertCircle className="h-4 w-4 shrink-0 text-red-600 dark:text-red-400" />
                <span>{errorMessage}</span>
              </div>
            )}

            {/* Pop-Up Results Section with Smooth Scroll Target */}
            {diagnosisResult && (
              <div
                ref={resultsRef}
                className="space-y-6 animate-popup-in scroll-mt-24"
              >
                {/* 8-Agent Execution Stepper Trace */}
                <AgentStepper
                  currentDiagnosis={diagnosisResult}
                  isLoading={false}
                />

                {/* Hero Diagnosis Banner */}
                <DiagnosisHero diagnosis={diagnosisResult} />

                {/* 2-Column Diagnostic Breakdown (Only when PASS) */}
                {diagnosisResult.policy.decision === "PASS" && (
                  <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                    <SeverityGauge severity={diagnosisResult.severity} />
                    <ClassProbabilities
                      probabilities={diagnosisResult.classifier?.probabilities}
                      predictedClass={diagnosisResult.classifier?.diseaseName}
                    />
                  </div>
                )}

                {/* Advisory Report & Citations */}
                <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
                  <div
                    className={
                      diagnosisResult.policy.decision === "PASS" &&
                      diagnosisResult.sources &&
                      diagnosisResult.sources.length > 0
                        ? "lg:col-span-2"
                        : "lg:col-span-3"
                    }
                  >
                    <AdvisoryReport
                      advisory={diagnosisResult.advisory}
                      diseaseName={diagnosisResult.classifier?.diseaseName}
                    />
                  </div>
                  {diagnosisResult.policy.decision === "PASS" &&
                    diagnosisResult.sources &&
                    diagnosisResult.sources.length > 0 && (
                      <div>
                        <RAGSourcesCard sources={diagnosisResult.sources} />
                      </div>
                    )}
                </div>
              </div>
            )}
          </div>
        )}

        {/* Tab 2: AppleLeaf9 Atlas */}
        {activeTab === "atlas" && (
          <DiseaseAtlas onTestDisease={handleTestFromAtlas} />
        )}

        {/* Tab 3: Multi-Agent Architecture */}
        {activeTab === "agents" && <MultiAgentSystemView />}
      </main>

      <Footer />
    </div>
  );
}
