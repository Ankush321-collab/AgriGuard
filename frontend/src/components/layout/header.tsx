"use client";

import * as React from "react";
import { ShieldCheck, Sparkles, Activity, Layers } from "lucide-react";
import { ThemeToggle } from "./theme-toggle";
import { Badge } from "@/components/ui/badge";

interface HeaderProps {
  activeTab?: string;
  onTabChange?: (tab: string) => void;
}

const NAV_ITEMS = [
  { id: "diagnosis", label: "Diagnosis Studio", icon: Sparkles },
  { id: "atlas", label: "AppleLeaf9 Atlas", icon: Layers },
  { id: "agents", label: "Multi-Agent System", icon: Activity },
];

export function Header({ activeTab = "diagnosis", onTabChange }: HeaderProps) {
  return (
    <header className="sticky top-0 z-40 w-full border-b border-slate-200/80 bg-white/80 backdrop-blur-xl dark:border-slate-800/80 dark:bg-slate-950/80">
      {/* Subtle top gradient accent bar */}
      <div className="h-0.5 w-full bg-gradient-to-r from-emerald-500 via-teal-500 to-sky-500" />

      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
        {/* Brand */}
        <button
          type="button"
          onClick={() => onTabChange?.("diagnosis")}
          className="flex items-center gap-3 text-left group cursor-pointer focus:outline-none"
        >
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 via-teal-500 to-cyan-600 text-white shadow-md shadow-emerald-500/20 transition-transform duration-200 group-hover:scale-105">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-lg font-extrabold tracking-tight text-slate-900 dark:text-white">
                Agri
                <span className="bg-gradient-to-r from-emerald-600 to-teal-600 dark:from-emerald-400 dark:to-teal-300 bg-clip-text text-transparent">
                  Guard
                </span>
              </span>
              <Badge
                variant="outline"
                className="border-emerald-500/30 bg-emerald-50/70 dark:bg-emerald-950/50 text-emerald-700 dark:text-emerald-300 font-mono text-[10px] px-1.5 py-0"
              >
                ML-v2.4
              </Badge>
            </div>
            <p className="hidden sm:block text-[11px] font-medium text-slate-500 dark:text-slate-400">
              Precision Apple Foliage Diagnostic Platform
            </p>
          </div>
        </button>

        {/* Center Nav tabs (Desktop) */}
        <nav className="hidden md:flex items-center gap-1 rounded-full border border-slate-200/80 bg-slate-100/75 p-1 backdrop-blur-sm dark:border-slate-800 dark:bg-slate-900/80">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onTabChange?.(item.id)}
                className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold transition-all cursor-pointer ${
                  isActive
                    ? "bg-gradient-to-r from-emerald-600 to-teal-600 text-white shadow-sm shadow-emerald-600/20"
                    : "text-slate-600 hover:text-slate-900 hover:bg-white/70 dark:text-slate-400 dark:hover:text-slate-200 dark:hover:bg-slate-800/70"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {item.label}
              </button>
            );
          })}
        </nav>

        {/* Right Actions */}
        <div className="flex items-center gap-2 sm:gap-3">
          <div className="hidden lg:flex items-center gap-2 rounded-full border border-emerald-500/25 bg-gradient-to-r from-emerald-50/90 to-teal-50/80 px-3 py-1 text-xs text-emerald-800 dark:border-emerald-500/30 dark:from-emerald-950/50 dark:to-teal-950/50 dark:text-emerald-300 shadow-2xs">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-75"></span>
              <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-500"></span>
            </span>
            <span className="font-semibold">8 Agents Ready</span>
          </div>

          <ThemeToggle />
        </div>
      </div>

      {/* Mobile Navigation Bar */}
      <div className="flex md:hidden items-center justify-around gap-1 border-t border-slate-200/70 dark:border-slate-800/70 px-3 py-1.5 bg-slate-50/70 dark:bg-slate-900/70">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onTabChange?.(item.id)}
              className={`flex flex-1 items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-[11px] font-semibold transition-all cursor-pointer ${
                isActive
                  ? "bg-gradient-to-r from-emerald-600 to-teal-600 text-white shadow-xs"
                  : "text-slate-600 dark:text-slate-400"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span className="truncate">{item.label.split(" ")[0]}</span>
            </button>
          );
        })}
      </div>
    </header>
  );
}
