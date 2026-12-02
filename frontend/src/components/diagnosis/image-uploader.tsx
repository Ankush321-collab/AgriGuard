"use client";

import * as React from "react";
import { UploadCloud, Image as ImageIcon, X, AlertCircle, Play } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";

interface ImageUploaderProps {
  onImageSelected: (file: File | null, previewUrl: string | null) => void;
  onRunDiagnosis: () => void;
  selectedPreviewUrl: string | null;
  selectedFileName: string | null;
  isLoading: boolean;
  activeSampleTitle?: string | null;
}

export function ImageUploader({
  onImageSelected,
  onRunDiagnosis,
  selectedPreviewUrl,
  selectedFileName,
  isLoading,
  activeSampleTitle,
}: ImageUploaderProps) {
  const [isDragging, setIsDragging] = React.useState(false);
  const [errorMessage, setErrorMessage] = React.useState<string | null>(null);
  const fileInputRef = React.useRef<HTMLInputElement>(null);

  const handleFile = (file: File) => {
    setErrorMessage(null);
    if (!file.type.startsWith("image/")) {
      setErrorMessage("Please upload a valid image file (JPG, PNG, WEBP).");
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      setErrorMessage("File size exceeds 15MB limit.");
      return;
    }

    const previewUrl = URL.createObjectURL(file);
    onImageSelected(file, previewUrl);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const clearSelection = (e: React.MouseEvent) => {
    e.stopPropagation();
    onImageSelected(null, null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  return (
    <Card className="overflow-hidden border-2 border-dashed border-slate-200/90 dark:border-slate-800 bg-gradient-to-br from-white via-slate-50/50 to-emerald-50/30 dark:from-slate-900/95 dark:via-slate-900/90 dark:to-emerald-950/20 shadow-sm transition-all duration-300 hover:border-emerald-300/80 dark:hover:border-emerald-700/70">
      <CardContent className="p-5 sm:p-6">
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          className="hidden"
          onChange={(e) => {
            if (e.target.files && e.target.files[0]) {
              handleFile(e.target.files[0]);
            }
          }}
        />

        {!selectedPreviewUrl ? (
          <div
            onClick={() => fileInputRef.current?.click()}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            className={`group flex flex-col items-center justify-center rounded-xl py-12 px-6 text-center transition-all cursor-pointer border border-transparent ${
              isDragging
                ? "bg-gradient-to-br from-emerald-50/90 via-teal-50/70 to-sky-50/70 dark:from-emerald-950/60 dark:to-teal-950/40 border-emerald-400 scale-[0.99]"
                : "hover:bg-gradient-to-br hover:from-emerald-50/40 hover:via-white/60 hover:to-teal-50/40 dark:hover:from-emerald-950/25 dark:hover:to-slate-900/60"
            }`}
          >
            <div className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-gradient-to-br from-emerald-500 to-teal-600 text-white shadow-lg shadow-emerald-500/20 group-hover:scale-110 transition-transform duration-200">
              <UploadCloud className="h-8 w-8 stroke-[1.75]" />
            </div>

            <h4 className="text-base font-bold text-slate-900 dark:text-slate-100 mb-1">
              Upload Apple Leaf Photo
            </h4>
            <p className="max-w-md text-xs text-slate-500 dark:text-slate-400 mb-5 leading-relaxed">
              Drag and drop a high-resolution foliage image here, or click to browse. Supported formats: JPG, PNG, WEBP (up to 15MB).
            </p>

            <div className="flex flex-wrap items-center justify-center gap-2">
              <Badge variant="secondary" className="text-[11px] font-medium bg-white/90 dark:bg-slate-800/90 border border-slate-200/70 dark:border-slate-700/70">
                Pre-check: Blur &amp; Brightness
              </Badge>
              <Badge variant="secondary" className="text-[11px] font-medium bg-white/90 dark:bg-slate-800/90 border border-slate-200/70 dark:border-slate-700/70">
                Species Gate (Malus)
              </Badge>
              <Badge variant="secondary" className="text-[11px] font-medium bg-white/90 dark:bg-slate-800/90 border border-slate-200/70 dark:border-slate-700/70">
                848 Handcrafted Features
              </Badge>
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            <div className="relative overflow-hidden rounded-xl bg-gradient-to-br from-slate-100/90 via-slate-50 to-emerald-50/30 dark:from-slate-950 dark:via-slate-900 dark:to-emerald-950/20 flex items-center justify-center max-h-[380px] p-3 group border border-slate-200/80 dark:border-slate-800 shadow-inner">
              <img
                src={selectedPreviewUrl}
                alt="Selected leaf specimen"
                className="max-h-[348px] w-auto object-contain rounded-lg shadow-sm"
              />

              {/* Top overlay metadata badge */}
              <div className="absolute top-3 left-3 flex flex-wrap items-center gap-2">
                <Badge className="bg-white/95 dark:bg-slate-900/95 backdrop-blur-md text-slate-900 dark:text-slate-100 border-slate-200 dark:border-slate-700 shadow-xs text-xs font-semibold">
                  {activeSampleTitle ? activeSampleTitle : selectedFileName || "Uploaded Leaf"}
                </Badge>
                {activeSampleTitle && (
                  <Badge variant="success" className="text-xs shadow-xs">
                    Benchmark Specimen
                  </Badge>
                )}
              </div>

              {/* Close / clear button */}
              {!isLoading && (
                <button
                  onClick={clearSelection}
                  className="absolute top-3 right-3 rounded-full bg-white/95 dark:bg-slate-900/95 border border-slate-200 dark:border-slate-700 p-1.5 text-slate-700 dark:text-slate-300 shadow-md hover:bg-red-50 hover:text-red-600 dark:hover:bg-red-950/60 dark:hover:text-red-400 transition-colors cursor-pointer"
                  title="Remove image"
                >
                  <X className="h-4 w-4" />
                </button>
              )}
            </div>

            <div className="flex flex-col sm:flex-row items-center justify-between gap-3 pt-1">
              <div className="text-xs text-slate-600 dark:text-slate-400 flex items-center gap-2">
                <span className="flex h-6 w-6 items-center justify-center rounded-md bg-emerald-100/80 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-400">
                  <ImageIcon className="h-3.5 w-3.5" />
                </span>
                <span>Ready for 8-agent validation &amp; LightGBM disease consensus</span>
              </div>

              <div className="flex items-center gap-2.5 w-full sm:w-auto">
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={isLoading}
                  className="w-full sm:w-auto text-xs bg-white/90 dark:bg-slate-900/90"
                >
                  Choose Different
                </Button>
                <Button
                  variant="glow"
                  size="default"
                  onClick={onRunDiagnosis}
                  disabled={isLoading}
                  className="w-full sm:w-auto gap-2 font-semibold bg-gradient-to-r from-emerald-600 via-teal-600 to-emerald-700 hover:from-emerald-500 hover:via-teal-500 hover:to-emerald-600"
                >
                  {isLoading ? (
                    <>
                      <span className="h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent" />
                      Running Multi-Agent Pipeline...
                    </>
                  ) : (
                    <>
                      <Play className="h-4 w-4 fill-white" />
                      Execute Diagnosis Pipeline
                    </>
                  )}
                </Button>
              </div>
            </div>
          </div>
        )}

        {errorMessage && (
          <div className="mt-3 flex items-center gap-2 rounded-lg bg-red-50 p-2.5 text-xs text-red-700 dark:bg-red-950/50 dark:text-red-300 border border-red-200 dark:border-red-900">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{errorMessage}</span>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
