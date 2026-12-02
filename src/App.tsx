import React, { useEffect, useState } from 'react';
import {
  FileText,
  Film,
  Github,
  Sparkles,
  Download,
  ArrowUpRight,
  Layers,
  ShieldCheck,
  TrendingUp,
  Brain,
} from 'lucide-react';
import {
  CalibrationData,
  DiscoveryRow,
  ExomeCloudsData,
  PathwaysData,
  Portal14Row,
  VideoChaptersData,
} from './types';
import { Studio3B1B } from './components/Studio3B1B';
import { DriverExplorer } from './components/DriverExplorer';
import { PathwayExplorer } from './components/PathwayExplorer';
import { MethodologyPdfSection } from './components/MethodologyPdfSection';
import { MathTex } from './components/MathTex';

const REPO_URL = 'https://github.com/marivascruz/bipex-bayesian-metaregression';

export default function App() {
  const [discoveries, setDiscoveries] = useState<DiscoveryRow[]>([]);
  const [discoveriesAf0001, setDiscoveriesAf0001] = useState<DiscoveryRow[]>([]);
  const [portal14, setPortal14] = useState<Portal14Row[]>([]);
  const [calibration, setCalibration] = useState<CalibrationData | null>(null);
  const [pathways, setPathways] = useState<PathwaysData | null>(null);
  const [clouds, setClouds] = useState<ExomeCloudsData | null>(null);
  const [chapters, setChapters] = useState<VideoChaptersData | null>(null);
  const [loading, setLoading] = useState(true);
  const [studioInitialMode, setStudioInitialMode] = useState<'interactive' | 'video'>('interactive');
  const [studioKey, setStudioKey] = useState(0);

  useEffect(() => {
    let alive = true;
    async function loadAll() {
      try {
        const [discRes, disc01Res, p14Res, calRes, pwRes, cldRes, chRes] = await Promise.all([
          fetch('./data/discoveries_4axis.json'),
          fetch('./data/discoveries_af0001_sensitivity.json'),
          fetch('./data/bipex_portal_14_comparison.json'),
          fetch('./data/calibration.json'),
          fetch('./data/pathways.json'),
          fetch('./data/exome_clouds.json'),
          fetch('./data/video_chapters.json').catch(() => null),
        ]);
        const [disc, disc01, p14, cal, pw, cld] = await Promise.all([
          discRes.json(),
          disc01Res.json(),
          p14Res.json(),
          calRes.json(),
          pwRes.json(),
          cldRes.json(),
        ]);
        let ch: VideoChaptersData | null = null;
        if (chRes && chRes.ok) {
          ch = await chRes.json();
        }
        if (!alive) return;
        setDiscoveries(disc);
        setDiscoveriesAf0001(disc01);
        setPortal14(p14);
        setCalibration(cal);
        setPathways(pw);
        setClouds(cld);
        setChapters(ch);
      } catch (err) {
        console.error('Failed to load BipEx site data:', err);
      } finally {
        if (alive) setLoading(false);
      }
    }
    loadAll();
    return () => {
      alive = false;
    };
  }, []);

  const jumpToVideo = () => {
    setStudioInitialMode('video');
    setStudioKey((k) => k + 1);
    document.getElementById('studio')?.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen bg-[#060913] text-slate-100">
      {/* Sticky Top Navigation */}
      <header className="sticky top-0 z-40 border-b border-slate-800/80 bg-[#060913]/90 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-4 sm:px-6 lg:px-8">
          <a href="#" className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-sky-400/40 bg-sky-500/15 font-mono text-xs font-extrabold text-sky-300">
              BP
            </div>
            <div className="leading-tight">
              <div className="text-sm font-bold text-white">BipEx v2 Bayesian Meta-Regression</div>
              <div className="font-mono text-[10px] text-slate-400">
                64,435 Bipolar Cases · 168,101 Controls · 4-Axis Discovery
              </div>
            </div>
          </a>

          <nav className="hidden items-center gap-5 text-xs font-semibold text-slate-300 md:flex">
            <a href="#studio" className="transition hover:text-sky-300">
              3B1B Studio
            </a>
            <a href="#drivers" className="transition hover:text-amber-300">
              New Findings &amp; Drivers
            </a>
            <a href="#pathways" className="transition hover:text-emerald-300">
              Pathways
            </a>
            <a href="#methodology" className="transition hover:text-purple-300">
              Manuscript PDF
            </a>
            <a
              href="https://marivascruz.github.io/"
              className="text-slate-400 transition hover:text-white"
            >
              Rivas Lab Hub
            </a>
            <a
              href={REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-slate-200 transition hover:border-slate-500 hover:text-white"
            >
              <Github className="h-3.5 w-3.5" />
              GitHub
            </a>
          </nav>
        </div>
      </header>

      {/* Hero Section */}
      <section className="relative overflow-hidden border-b border-slate-800/80 bg-blackboard-grid py-14 sm:py-20">
        <div className="pointer-events-none absolute -top-24 left-1/2 h-72 w-[780px] -translate-x-1/2 rounded-full bg-sky-500/10 blur-3xl" />
        <div className="relative mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
          <div className="max-w-4xl">
            <div className="mb-4 flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-full border border-sky-400/40 bg-sky-500/15 px-3 py-1 font-mono text-xs font-semibold text-sky-300">
                <Brain className="h-3.5 w-3.5" />
                BipEx v2 · 64,435 Cases vs. 168,101 Controls
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-purple-400/40 bg-purple-500/15 px-3 py-1 font-mono text-xs font-semibold text-purple-200">
                <Sparkles className="h-3.5 w-3.5" />
                AI Agent + Neon Model · bioRxiv (BIORXIV/2026/770872)
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-400/40 bg-emerald-500/15 px-3 py-1 font-mono text-xs font-semibold text-emerald-300">
                6.66M LD-Pruned Coding Sites · 646 AN Strata · IGLL5 Audited
              </span>
            </div>

            <h1 className="text-3xl font-extrabold tracking-tight text-white sm:text-5xl">
              Bayesian Beta-Binomial Meta-Regression for Bipolar Disorder Exomes
            </h1>

            <p className="mt-4 max-w-3xl text-base leading-relaxed text-slate-300 sm:text-lg">
              Driven by human-in-the-loop{' '}
              <strong className="text-purple-200">AI agents powered by the Neon model</strong>, our
              pseudocount-free Bayesian Beta-Binomial Meta-Regression across{' '}
              <strong className="text-emerald-300">18,035 LD-pruned coding genes</strong> achieves flat,
              length-invariant calibration (<strong className="text-emerald-300">0 / 291 giant genes</strong>),
              recovers 9 of 14 established BipEx v2 loci, and uncovers{' '}
              <strong className="text-white">8 new germline Bipolar Disorder risk genes</strong> missed by{' '}
              <a
                href="https://bipex.broadinstitute.org/results"
                target="_blank"
                rel="noreferrer"
                className="font-mono text-sky-300 underline decoration-sky-500/40 hover:text-sky-200"
              >
                bipex.broadinstitute.org/results
              </a>{' '}
              (plus ultra-rare lithium-pathway kinase <strong className="text-amber-300">DGKB</strong> &amp;{' '}
              <strong className="text-amber-300">TMUB2</strong>) — uniting directly into the{' '}
              <span className="font-semibold text-rose-300">451× NCoR1–HDAC3 valproate complex</span>, a{' '}
              <span className="font-semibold text-amber-300">169–515× neuronal Ca²⁺ clearance triad</span>,
              and a <span className="font-semibold text-purple-300">29× thyroid hormone axis</span>.
            </p>

            {/* Shared Linear Predictor Highlight */}
            <div className="mt-6 inline-block rounded-xl border border-slate-700/80 bg-slate-950/85 px-4 py-2.5 shadow-lg">
              <MathTex tex="\theta_i \;=\; \textcolor{#38bdf8}{\alpha_g} \;+\; \textcolor{#fb7185}{\beta_{\mathrm{LoF}}\,\mathbb{I}(\mathrm{pLoF}_i)} \;+\; \textcolor{#facc15}{\beta_{\mathrm{AM}}\,x_{\mathrm{AM},i}} \;+\; \textcolor{#c084fc}{\beta_{\mathrm{con}}\,x_{\mathrm{con},i}}" />
            </div>

            {/* Hero Action Buttons */}
            <div className="mt-7 flex flex-wrap items-center gap-3">
              <a
                href="#studio"
                className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-5 py-3 text-sm font-bold text-slate-950 shadow-lg shadow-sky-500/20 transition hover:bg-sky-400"
              >
                <Sparkles className="h-4 w-4" />
                Explore 3B1B Visualizer
              </a>
              <button
                type="button"
                onClick={jumpToVideo}
                className="inline-flex items-center gap-2 rounded-xl border border-amber-400/50 bg-amber-400/15 px-5 py-3 text-sm font-bold text-amber-200 transition hover:bg-amber-400/25"
              >
                <Film className="h-4 w-4" />
                Watch 1080p 3B1B Video
              </button>
              <a
                href="./docs/bipex_bayesian_metaregression_manuscript.pdf"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/90 px-5 py-3 text-sm font-bold text-slate-100 transition hover:border-purple-400/60 hover:text-white"
              >
                <FileText className="h-4 w-4 text-purple-300" />
                Research Manuscript PDF (12 pp.)
              </a>
              <a
                href="./data/discoveries_4axis_af001.tsv"
                download="bipex_discoveries_4axis_af001.tsv"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-4 py-3 text-xs font-bold text-slate-300 transition hover:border-slate-600 hover:text-white"
              >
                <Download className="h-4 w-4 text-emerald-400" />
                4-Axis TSV
              </a>
            </div>
          </div>

          {/* 4 Executive KPI Cards */}
          <div className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-2xl border border-emerald-500/30 bg-slate-950/85 p-5 shadow-lg">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  Bayesian Calibration
                </span>
                <ShieldCheck className="h-4 w-4 text-emerald-400" />
              </div>
              <div className="mt-2 font-mono text-3xl font-extrabold text-emerald-400">0 / 291</div>
              <p className="mt-1 text-xs text-slate-400">
                Giant coding genes surviving (n_g ≥ 1,500; median log₁₀BF_joint = −0.49, TTN = −1.07).
              </p>
            </div>

            <div className="rounded-2xl border border-sky-500/30 bg-slate-950/85 p-5 shadow-lg">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  New Beyond BipEx v2
                </span>
                <Sparkles className="h-4 w-4 text-sky-400" />
              </div>
              <div className="mt-2 font-mono text-3xl font-extrabold text-sky-300">8 + 2</div>
              <p className="mt-1 text-xs text-slate-400">
                ATP2A2, NCOR1, RBM12, SLC8A2, GRM7, WNK2, HDAC3 &amp; UPF1 (AF ≤ 10⁻³), plus DGKB &amp; TMUB2 (10⁻⁴).
              </p>
            </div>

            <div className="rounded-2xl border border-amber-400/30 bg-slate-950/85 p-5 shadow-lg">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  New Hits Driver Profile
                </span>
                <TrendingUp className="h-4 w-4 text-amber-300" />
              </div>
              <div className="mt-2 font-mono text-3xl font-extrabold text-amber-300">87.5% β</div>
              <p className="mt-1 text-xs text-slate-400">
                7 / 8 new Bipolar hits led by functional slopes (5/8 AlphaMissense, 1/8 pLoF, 1/8 Constraint).
              </p>
            </div>

            <div className="rounded-2xl border border-purple-500/30 bg-slate-950/85 p-5 shadow-lg">
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400">
                  FDR &lt; 0.02 Complex Peaks
                </span>
                <Layers className="h-4 w-4 text-purple-300" />
              </div>
              <div className="mt-2 font-mono text-3xl font-extrabold text-purple-300">451× / 515×</div>
              <p className="mt-1 text-xs text-slate-400">
                451× NCoR1–HDAC3 valproate complex (100% new) &amp; 515× P-type Ca²⁺ pump (ATP2B2, ATP2A2).
              </p>
            </div>
          </div>
        </div>
      </section>

      {loading ? (
        <div className="mx-auto max-w-7xl px-4 py-20 text-center text-sm text-slate-400">
          Loading BipEx v2 exome-wide 4-axis meta-regression data...
        </div>
      ) : (
        <>
          <Studio3B1B
            key={studioKey}
            discoveries={discoveries}
            discoveriesAf0001={discoveriesAf0001}
            clouds={clouds}
            chaptersData={chapters}
            initialMode={studioInitialMode}
          />
          <DriverExplorer
            discoveries={discoveries}
            discoveriesAf0001={discoveriesAf0001}
            portal14={portal14}
          />
          <PathwayExplorer pathways={pathways} />
          <MethodologyPdfSection calibration={calibration} />
        </>
      )}

      {/* Footer */}
      <footer className="border-t border-slate-800/80 bg-slate-950 py-10">
        <div className="mx-auto flex max-w-7xl flex-col items-center justify-between gap-4 px-4 text-xs text-slate-400 sm:flex-row sm:px-6 lg:px-8">
          <div>
            <span className="font-bold text-slate-200">
              BipEx v2 Bayesian Beta-Binomial Meta-Regression
            </span>{' '}
            · Rivas Lab Gemini AI Agent · 64,435 Bipolar Cases vs. 168,101 Controls
          </div>
          <div className="flex flex-wrap items-center gap-5">
            <a href="https://marivascruz.github.io/" className="inline-flex items-center gap-1 hover:text-white">
              Rivas Lab Hub <ArrowUpRight className="h-3 w-3" />
            </a>
            <a
              href="./docs/bipex_bayesian_metaregression_manuscript.pdf"
              target="_blank"
              rel="noreferrer"
              className="hover:text-sky-300"
            >
              Manuscript PDF (bioRxiv)
            </a>
            <a
              href="./data/discoveries_4axis_af001.tsv"
              download="bipex_discoveries_4axis_af001.tsv"
              className="hover:text-amber-300"
            >
              4-Axis TSV
            </a>
            <a href={REPO_URL} target="_blank" rel="noreferrer" className="hover:text-white">
              GitHub Repository
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
