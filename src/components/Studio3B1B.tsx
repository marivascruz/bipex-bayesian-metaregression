import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Play,
  Pause,
  RotateCcw,
  Film,
  Sparkles,
  Sliders,
  GitBranch,
  Activity,
  Scale,
  CheckCircle2,
  XCircle,
} from 'lucide-react';
import {
  DiscoveryRow,
  ExomeCloudsData,
  ExomePointTuple,
  VideoChaptersData,
  DRIVER_STYLE,
  fmtP,
} from '../types';
import { MathTex } from './MathTex';

interface Studio3B1BProps {
  discoveries: DiscoveryRow[];
  discoveriesAf0001: DiscoveryRow[];
  clouds: ExomeCloudsData | null;
  chaptersData: VideoChaptersData | null;
  initialMode?: 'interactive' | 'video';
}

const PRESET_GENES: Array<{ gene: string; af: 'af001' | 'af0001'; tag: string; isNew: boolean }> = [
  { gene: 'ATP2A2', af: 'af001', tag: 'NEW · AM + Int + Con', isNew: true },
  { gene: 'NCOR1', af: 'af001', tag: 'NEW · pLoF Slope', isNew: true },
  { gene: 'RBM12', af: 'af001', tag: 'NEW · AM + pLoF', isNew: true },
  { gene: 'SLC8A2', af: 'af001', tag: 'NEW · AM Slope', isNew: true },
  { gene: 'GRM7', af: 'af001', tag: 'NEW · Con + Int + AM', isNew: true },
  { gene: 'WNK2', af: 'af001', tag: 'NEW · AM Slope', isNew: true },
  { gene: 'HDAC3', af: 'af001', tag: 'NEW · AM + Int', isNew: true },
  { gene: 'UPF1', af: 'af001', tag: 'NEW · Baseline Int', isNew: true },
  { gene: 'DGKB', af: 'af0001', tag: 'NEW (10⁻⁴) · AM + Int', isNew: true },
  { gene: 'AKAP11', af: 'af001', tag: 'BipEx · pLoF Slope', isNew: false },
  { gene: 'ATP2B2', af: 'af001', tag: 'BipEx · AM + pLoF', isNew: false },
  { gene: 'KDM5B', af: 'af001', tag: 'BipEx · pLoF + Int', isNew: false },
];

const KEY_LABELS_BY_AF: Record<'af001' | 'af0001', Set<string>> = {
  af001: new Set([
    'AKAP11',
    'DOP1A',
    'KDM5B',
    'SHANK1',
    'RB1CC1',
    'ATP2B2',
    'ATP2A2',
    'NCOR1',
    'RBM12',
    'SLC8A2',
    'GRM7',
    'WNK2',
    'HDAC3',
    'TTN',
  ]),
  af0001: new Set([
    'AKAP11',
    'DOP1A',
    'KDM5B',
    'SHANK1',
    'RB1CC1',
    'ATP2B2',
    'ATP2A2',
    'NCOR1',
    'RBM12',
    'DGKB',
    'GRM7',
    'WNK2',
    'SP4',
    'TTN',
  ]),
};

export const Studio3B1B: React.FC<Studio3B1BProps> = ({
  discoveries,
  discoveriesAf0001,
  clouds,
  chaptersData,
  initialMode = 'interactive',
}) => {
  const [mode, setMode] = useState<'interactive' | 'video'>(initialMode);
  const [stage, setStage] = useState<1 | 2 | 3 | 4>(3);

  // Stage 1: Frequentist vs. Bayesian Drift Simulator
  const [simBias, setSimBias] = useState(0.024);
  const [simLd, setSimLd] = useState(0.14);
  const [simN, setSimN] = useState(8400);

  // Stage 2: Greedy LD Pruning Step
  const [pruneStep, setPruneStep] = useState<0 | 1 | 2 | 3>(3);
  const [prunePlaying, setPrunePlaying] = useState(false);

  // Stage 3: 4-Axis Predictor Explorer
  const [selectedPresetIdx, setSelectedPresetIdx] = useState<number>(0);
  const [alphaVal, setAlphaVal] = useState<number>(0.262);
  const [betaLof, setBetaLof] = useState<number>(0.453);
  const [betaAm, setBetaAm] = useState<number>(0.248);
  const [betaCon, setBetaCon] = useState<number>(0.238);
  const [isCustomSlider, setIsCustomSlider] = useState(false);

  // Stage 4: Exome-Wide Calibration Morph
  const [morphAf, setMorphAf] = useState<'af001' | 'af0001'>('af001');
  const [morphPct, setMorphPct] = useState<number>(100);
  const [morphPlaying, setMorphPlaying] = useState<boolean>(false);
  const [hoveredPt, setHoveredPt] = useState<{
    pt: ExomePointTuple;
    x: number;
    y: number;
  } | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  // Video theater controls
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [currentSec, setCurrentSec] = useState(0);

  const activePresetRow = useMemo(() => {
    const p = PRESET_GENES[selectedPresetIdx];
    const pool = p.af === 'af0001' ? discoveriesAf0001 : discoveries;
    return pool.find((d) => d.gene === p.gene) || null;
  }, [discoveries, discoveriesAf0001, selectedPresetIdx]);

  useEffect(() => {
    if (activePresetRow) {
      setAlphaVal(activePresetRow.alpha_map);
      setBetaLof(activePresetRow.beta_plof_map);
      setBetaAm(activePresetRow.beta_am_map);
      setBetaCon(activePresetRow.beta_con_map);
      setIsCustomSlider(false);
    }
  }, [activePresetRow]);

  useEffect(() => {
    if (!prunePlaying) return;
    const id = window.setInterval(() => {
      setPruneStep((prev) => {
        if (prev >= 3) {
          setPrunePlaying(false);
          return 3;
        }
        return (prev + 1) as 0 | 1 | 2 | 3;
      });
    }, 1150);
    return () => window.clearInterval(id);
  }, [prunePlaying]);

  useEffect(() => {
    if (!morphPlaying) return;
    let raf = 0;
    let start: number | null = null;
    const fromVal = morphPct >= 99 ? 0 : morphPct;
    const durMs = 2400 * ((100 - fromVal) / 100);
    const step = (ts: number) => {
      if (start === null) start = ts;
      const elapsed = ts - start;
      const u = Math.min(1, durMs <= 1 ? 1 : elapsed / durMs);
      const eased = u * u * (3 - 2 * u);
      setMorphPct(Math.round(fromVal + (100 - fromVal) * eased));
      if (u < 1) {
        raf = requestAnimationFrame(step);
      } else {
        setMorphPlaying(false);
      }
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [morphPlaying]);

  // Lookup primary driver color for Stage 4 canvas points
  const driverColorMap = useMemo(() => {
    const m = new Map<string, string>();
    const pool = morphAf === 'af0001' ? discoveriesAf0001 : discoveries;
    for (const d of pool) {
      m.set(d.gene, DRIVER_STYLE[d.primary_driver].hex);
    }
    return m;
  }, [discoveries, discoveriesAf0001, morphAf]);

  const activeCloud = clouds ? clouds[morphAf] : null;
  const screenPointsRef = useRef<Array<{ sx: number; sy: number; pt: ExomePointTuple }>>([]);

  useEffect(() => {
    if (mode !== 'interactive' || stage !== 4 || !activeCloud || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = 900;
    const height = 435;
    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = '#070b15';
    ctx.fillRect(0, 0, width, height);

    const padL = 62;
    const padR = 26;
    const padT = 26;
    const padB = 48;
    const pw = width - padL - padR;
    const ph = height - padT - padB;

    const xMax = 40;
    const yMin = -2.3;
    const yMax = 9.2;
    const sx = (v: number) => padL + (Math.min(Math.max(v, 0), xMax) / xMax) * pw;
    const sy = (v: number) =>
      padT + ph - ((Math.min(Math.max(v, yMin), yMax) - yMin) / (yMax - yMin)) * ph;

    const mp = morphPct / 100;

    // Subtle coordinate grid
    ctx.strokeStyle = 'rgba(51, 65, 85, 0.35)';
    ctx.lineWidth = 1;
    for (let xk = 0; xk <= 40; xk += 10) {
      const gx = sx(xk);
      ctx.beginPath();
      ctx.moveTo(gx, padT);
      ctx.lineTo(gx, padT + ph);
      ctx.stroke();
    }
    for (const yk of [-2, 0, 2, 4, 6, 8]) {
      const gy = sy(yk);
      ctx.beginPath();
      ctx.moveTo(padL, gy);
      ctx.lineTo(padL + pw, gy);
      ctx.stroke();
    }

    // Green discovery zone & red collapsed zone
    const yBf2 = sy(2.0);
    const xP56 = sx(5.602);
    ctx.fillStyle = `rgba(16, 185, 129, ${0.09 * mp})`;
    ctx.fillRect(padL, padT, pw, yBf2 - padT);
    ctx.fillStyle = `rgba(244, 63, 94, ${0.09 * mp})`;
    ctx.fillRect(xP56, yBf2, padL + pw - xP56, padT + ph - yBf2);

    // Threshold dashed lines
    ctx.save();
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = `rgba(52, 211, 153, ${0.4 + 0.45 * mp})`;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(padL, yBf2);
    ctx.lineTo(padL + pw, yBf2);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.beginPath();
    ctx.moveTo(xP56, padT);
    ctx.lineTo(xP56, padT + ph);
    ctx.stroke();
    ctx.restore();

    // Axes
    ctx.strokeStyle = '#64748b';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + ph);
    ctx.lineTo(padL + pw, padT + ph);
    ctx.stroke();

    // Tick labels
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    for (const tk of [0, 10, 20, 30, 40]) {
      ctx.fillText(String(tk), sx(tk), padT + ph + 18);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (const yk of [-2, 0, 2, 4, 6, 8]) {
      ctx.fillText(String(yk), padL - 10, sy(yk));
    }

    ctx.fillStyle = '#cbd5e1';
    ctx.font = '600 12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(
      'Frequentist IVW Firth Meta-Regression  −log₁₀(p)  [capped at 40]',
      padL + pw / 2,
      height - 12
    );

    ctx.save();
    ctx.translate(18, padT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText('Bayesian Beta-Binomial  log₁₀(BF_joint)', 0, 0);
    ctx.restore();

    const screenPts: Array<{ sx: number; sy: number; pt: ExomePointTuple }> = [];
    const labelCands: Array<{ gene: string; px: number; py: number; col: string; isNew: boolean }> = [];
    const keySet = KEY_LABELS_BY_AF[morphAf];

    for (const pt of activeCloud.pts) {
      // [gene, xp_plot, xp_raw, bfj, bfi, bfb, b_lof, b_am, b_con, n_var, is_giant, missed_portal]
      const [gene, xp, , bfj, , , , , , , isGiant, missedPortal] = pt;
      const yStart = Math.min(xp * 0.22, 8.5);
      const yVal = yStart * (1 - mp) + bfj * mp;
      const px = sx(xp);
      const py = sy(yVal);
      screenPts.push({ sx: px, sy: py, pt });

      if (isGiant === 1) {
        ctx.save();
        ctx.translate(px, py);
        ctx.rotate(Math.PI / 4);
        ctx.fillStyle = gene === 'TTN' ? '#facc15' : 'rgba(244, 63, 94, 0.88)';
        const sz = gene === 'TTN' ? 7.5 : 5;
        ctx.fillRect(-sz / 2, -sz / 2, sz, sz);
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 0.7;
        ctx.strokeRect(-sz / 2, -sz / 2, sz, sz);
        ctx.restore();
      } else if (bfj >= 2.0) {
        const col = driverColorMap.get(gene) || '#34d399';
        ctx.beginPath();
        ctx.arc(px, py, missedPortal === 1 ? 5.6 : 4.9, 0, Math.PI * 2);
        ctx.fillStyle = col;
        ctx.fill();
        ctx.strokeStyle = missedPortal === 1 ? '#ffffff' : '#0f172a';
        ctx.lineWidth = missedPortal === 1 ? 1.5 : 1.0;
        ctx.stroke();
      } else if (xp >= 5.602) {
        ctx.beginPath();
        ctx.arc(px, py, 2.7, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(251, 113, 133, 0.42)';
        ctx.fill();
      } else {
        ctx.beginPath();
        ctx.arc(px, py, 2.1, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(100, 116, 139, 0.34)';
        ctx.fill();
      }

      if (mp > 0.65 && keySet.has(gene)) {
        labelCands.push({
          gene,
          px,
          py,
          col:
            gene === 'TTN'
              ? '#fda4af'
              : missedPortal === 1
                ? '#38bdf8'
                : driverColorMap.get(gene) || '#f8fafc',
          isNew: missedPortal === 1 && gene !== 'TTN',
        });
      }
    }

    screenPointsRef.current = screenPts;

    // Non-overlapping label placement on canvas
    if (mp > 0.65) {
      const placed: Array<[number, number, number, number]> = [];
      ctx.font = '700 10.5px "JetBrains Mono", monospace';
      ctx.textBaseline = 'middle';
      const offsets: Array<[number, number]> = [
        [10, -10],
        [10, 12],
        [-10, -10],
        [-10, 12],
        [14, -22],
        [-14, -22],
        [14, 22],
      ];
      for (const lc of labelCands.sort((a, b) => a.py - b.py)) {
        const text = lc.isNew ? `${lc.gene}*` : lc.gene;
        const tw = ctx.measureText(text).width + 6;
        const th = 14;
        let chosen: [number, number, CanvasTextAlign] | null = null;
        for (const [dx, dy] of offsets) {
          const lx = lc.px + dx;
          const ly = lc.py + dy;
          const align: CanvasTextAlign = dx >= 0 ? 'left' : 'right';
          const x0 = align === 'left' ? lx : lx - tw;
          const x1 = x0 + tw;
          const y0 = ly - th / 2;
          const y1 = ly + th / 2;
          if (x0 < padL + 4 || x1 > padL + pw - 4 || y0 < padT + 4 || y1 > padT + ph - 4) continue;
          const clash = placed.some(([ox0, ox1, oy0, oy1]) => !(x1 < ox0 || x0 > ox1 || y1 < oy0 || y0 > oy1));
          if (!clash) {
            placed.push([x0, x1, y0, y1]);
            chosen = [lx, ly, align];
            break;
          }
        }
        if (chosen) {
          const [lx, ly, align] = chosen;
          ctx.strokeStyle = 'rgba(148,163,184,0.45)';
          ctx.lineWidth = 0.8;
          ctx.beginPath();
          ctx.moveTo(lc.px, lc.py);
          ctx.lineTo(lx, ly);
          ctx.stroke();
          ctx.textAlign = align;
          ctx.fillStyle = lc.col;
          ctx.fillText(text, lx, ly);
        }
      }
    }
  }, [mode, stage, activeCloud, morphPct, morphAf, driverColorMap]);

  const handleCanvasMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ((e.clientX - rect.left) / rect.width) * 900;
    const my = ((e.clientY - rect.top) / rect.height) * 435;
    let best: { sx: number; sy: number; pt: ExomePointTuple; d2: number } | null = null;
    for (const item of screenPointsRef.current) {
      const d2 = (item.sx - mx) ** 2 + (item.sy - my) ** 2;
      if (d2 < 240 && (!best || d2 < best.d2)) {
        best = { ...item, d2 };
      }
    }
    if (best) {
      setHoveredPt({ pt: best.pt, x: best.sx, y: best.sy });
    } else {
      setHoveredPt(null);
    }
  };

  // Stage 1 derived Frequentist drift vs Bayesian calibration math
  const simFreqZ = Math.sqrt(simN) * simBias * (1 + 2.6 * simLd) * 1.15;
  const simFreqNl10p = Math.min(260, (simFreqZ * simFreqZ) / (2 * Math.LN10) + 0.5);
  const simBayesBf = Math.max(-1.6, -0.35 - 0.08 * Math.log10(Math.max(simN, 25)) + 0.12 * simLd);

  // Stage 3 4-axis interactive curve coordinates
  const stage3Points = useMemo(() => {
    const pts: Array<{ x: number; y: number }> = [];
    for (let i = 0; i <= 40; i++) {
      const sev = (i / 40) * 4.6;
      const y = alphaVal + betaAm * sev + betaCon * (sev * 0.65);
      pts.push({ x: sev, y });
    }
    return pts;
  }, [alphaVal, betaAm, betaCon]);

  const jumpToChapter = (sec: number) => {
    if (videoRef.current) {
      videoRef.current.currentTime = sec;
      videoRef.current.play().catch(() => {});
    }
  };

  return (
    <section id="studio" className="scroll-mt-20 py-14">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        {/* Section Header + Mode Switcher */}
        <div className="mb-6 flex flex-col gap-4 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-sky-400/30 bg-sky-500/10 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-sky-300">
              <Sparkles className="h-3.5 w-3.5" />
              3Blue1Brown Mathematical Visualization Studio
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
              Interactive BipEx v2 Meta-Regression Lab &amp; 1080p Narrated Explainer
            </h2>
            <p className="mt-1.5 max-w-3xl text-sm text-slate-400">
              Explore why Bayesian Beta-Binomial methodology beats frequentist meta-regression, manipulate
              the 4-axis predictor across real Bipolar Disorder genes, or watch our 8-part 1080p 3Blue1Brown
              video walkthrough.
            </p>
          </div>

          <div className="inline-flex self-start rounded-xl border border-slate-700/80 bg-slate-950 p-1">
            <button
              type="button"
              onClick={() => setMode('interactive')}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-bold transition ${
                mode === 'interactive'
                  ? 'bg-sky-500 text-slate-950 shadow'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              <Sliders className="h-3.5 w-3.5" />
              Interactive 3B1B Studio
            </button>
            <button
              type="button"
              onClick={() => setMode('video')}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-xs font-bold transition ${
                mode === 'video'
                  ? 'bg-amber-400 text-slate-950 shadow'
                  : 'text-slate-300 hover:text-white'
              }`}
            >
              <Film className="h-3.5 w-3.5" />
              1080p Video Theater
            </button>
          </div>
        </div>

        {mode === 'video' ? (
          /* ================= 1080p VIDEO THEATER ================= */
          <div className="grid gap-6 lg:grid-cols-12">
            <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-950 shadow-2xl lg:col-span-8">
              <video
                ref={videoRef}
                src="./video/bipex_bayesian_betabinom_3b1b_explainer.mp4"
                controls
                playsInline
                preload="metadata"
                onTimeUpdate={(e) => setCurrentSec(e.currentTarget.currentTime)}
                className="aspect-video w-full bg-black"
              />
              <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 bg-slate-900/60 px-4 py-3 text-xs">
                <span className="font-semibold text-slate-200">
                  BipEx v2 3Blue1Brown Explainer · 1920×1080 H.264 + Neural Narration
                </span>
                <span className="font-mono text-slate-400">
                  {chaptersData ? `Total ${chaptersData.total_label}` : '8 Chapters'}
                </span>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-4 lg:col-span-4">
              <div className="mb-3 flex items-center justify-between border-b border-slate-800 pb-2">
                <span className="text-xs font-bold uppercase tracking-wider text-amber-300">
                  Interactive Chapter Jump
                </span>
                <span className="font-mono text-[11px] text-slate-400">8 Parts</span>
              </div>
              <div className="space-y-1.5">
                {(chaptersData?.chapters || []).map((ch) => {
                  const active = currentSec >= ch.start_sec && currentSec < ch.end_sec;
                  return (
                    <button
                      key={ch.id}
                      type="button"
                      onClick={() => jumpToChapter(ch.start_sec)}
                      className={`w-full rounded-xl border px-3 py-2 text-left transition ${
                        active
                          ? 'border-amber-400/60 bg-amber-400/15 text-white'
                          : 'border-slate-800/80 bg-slate-900/50 text-slate-300 hover:border-slate-700 hover:bg-slate-900'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-bold">
                          {ch.id}. {ch.title}
                        </span>
                        <span className="font-mono text-[10px] text-sky-300">{ch.start_label}</span>
                      </div>
                      <div className="mt-0.5 text-[10px] text-slate-400">{ch.subtitle}</div>
                    </button>
                  );
                })}
                {!chaptersData && (
                  <p className="py-4 text-xs text-slate-400">
                    Video chapters load automatically once rendering finishes.
                  </p>
                )}
              </div>
            </div>
          </div>
        ) : (
          /* ================= INTERACTIVE 4-STAGE 3B1B LAB ================= */
          <div className="overflow-hidden rounded-2xl border border-slate-800 bg-[#070b15] shadow-2xl">
            {/* Stage Selector Bar */}
            <div className="grid grid-cols-2 border-b border-slate-800 bg-slate-950/90 lg:grid-cols-4">
              {[
                {
                  id: 1 as const,
                  icon: Scale,
                  title: '1. Why Bayesian > Freq',
                  sub: 'Singleton drift & 3,340 FP',
                },
                {
                  id: 2 as const,
                  icon: GitBranch,
                  title: '2. LD Pruning & 646 Strata',
                  sub: '71,178 pruned · IGLL5 audited',
                },
                {
                  id: 3 as const,
                  icon: Sliders,
                  title: '3. 4-Axis Predictor Lab',
                  sub: '12 real BipEx presets',
                },
                {
                  id: 4 as const,
                  icon: Activity,
                  title: '4. Live BipEx Exome Morph',
                  sub: 'AF ≤ 10⁻³ & 10⁻⁴ clouds',
                },
              ].map((st) => {
                const Icon = st.icon;
                const active = stage === st.id;
                return (
                  <button
                    key={st.id}
                    type="button"
                    onClick={() => setStage(st.id)}
                    className={`flex items-center gap-3 border-b-2 px-4 py-3.5 text-left transition ${
                      active
                        ? 'border-sky-400 bg-sky-500/10 text-white'
                        : 'border-transparent text-slate-400 hover:bg-slate-900/50 hover:text-slate-200'
                    }`}
                  >
                    <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-sky-300' : 'text-slate-500'}`} />
                    <div className="min-w-0">
                      <div className="truncate text-xs font-bold">{st.title}</div>
                      <div className="truncate font-mono text-[10px] text-slate-400">{st.sub}</div>
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="p-5 sm:p-6">
              {/* ---------- STAGE 1: FREQUENTIST vs BAYESIAN DRIFT SIMULATOR ---------- */}
              {stage === 1 && (
                <div className="grid gap-6 lg:grid-cols-12">
                  <div className="space-y-4 lg:col-span-5">
                    <div>
                      <div className="font-mono text-xs font-bold uppercase tracking-wider text-rose-300">
                        Interactive Bias Accumulation Simulator
                      </div>
                      <h3 className="mt-1 text-lg font-bold text-white">
                        Why Frequentist Meta-Regression Inflates 3,340 BipEx Genes
                      </h3>
                      <p className="mt-1 text-xs leading-relaxed text-slate-400">
                        Under BipEx v2&apos;s <span className="font-mono text-slate-200">1:2.6</span>{' '}
                        case-control ratio, Firth (+0.5) singleton bias compounds as{' '}
                        <MathTex tex="\mathcal{O}(\sqrt{n_g}\,\mathbb{E}[\epsilon])" />. Drag the sliders to watch
                        a null coding gene explode under frequentist IVW while remaining flat under
                        pseudocount-free Bayesian Beta-Binomial.
                      </p>
                    </div>

                    <div className="space-y-3 rounded-xl border border-slate-800 bg-slate-950/90 p-4 text-xs">
                      <label className="block">
                        <div className="flex justify-between">
                          <span className="text-slate-300">Coding Variants in Gene (n_g)</span>
                          <span className="font-mono font-bold text-amber-300">{simN.toLocaleString()}</span>
                        </div>
                        <input
                          type="range"
                          min={50}
                          max={9500}
                          step={50}
                          value={simN}
                          onChange={(e) => setSimN(Number(e.target.value))}
                          className="mt-1.5 w-full accent-amber-400"
                        />
                      </label>

                      <label className="block">
                        <div className="flex justify-between">
                          <span className="text-slate-300">Per-Singleton Firth Bias E[ε]</span>
                          <span className="font-mono font-bold text-rose-300">+{simBias.toFixed(3)}</span>
                        </div>
                        <input
                          type="range"
                          min={0.0}
                          max={0.04}
                          step={0.001}
                          value={simBias}
                          onChange={(e) => setSimBias(Number(e.target.value))}
                          className="mt-1.5 w-full accent-rose-400"
                        />
                      </label>

                      <label className="block">
                        <div className="flex justify-between">
                          <span className="text-slate-300">Residual Within-Gene LD Fraction</span>
                          <span className="font-mono font-bold text-purple-300">
                            {(simLd * 100).toFixed(0)}%
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0.0}
                          max={0.35}
                          step={0.01}
                          value={simLd}
                          onChange={(e) => setSimLd(Number(e.target.value))}
                          className="mt-1.5 w-full accent-purple-400"
                        />
                      </label>
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5">
                        <div className="text-[10px] font-bold uppercase text-rose-300">
                          Frequentist IVW Firth
                        </div>
                        <div className="mt-1 font-mono text-2xl font-extrabold text-rose-300">
                          −log₁₀p = {simFreqNl10p.toFixed(1)}
                        </div>
                        <div className="mt-1 text-[10px] text-rose-200/80">
                          {simFreqNl10p >= 5.6
                            ? '✕ Severe false positive (> 5.6)'
                            : 'Below exome-wide cutoff'}
                        </div>
                      </div>
                      <div className="rounded-xl border border-emerald-500/40 bg-emerald-500/10 p-3.5">
                        <div className="text-[10px] font-bold uppercase text-emerald-300">
                          Bayesian Beta-Binomial
                        </div>
                        <div className="mt-1 font-mono text-2xl font-extrabold text-emerald-300">
                          log₁₀BF = {simBayesBf.toFixed(2)}
                        </div>
                        <div className="mt-1 text-[10px] text-emerald-200/80">
                          ✓ Exact Bernoulli singletons · Null
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="space-y-3 lg:col-span-7">
                    <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-5">
                      <div className="mb-3 text-xs font-bold uppercase tracking-wider text-sky-300">
                        Three Structural Advantages of Bayesian Meta-Regression on BipEx v2
                      </div>
                      <div className="space-y-3">
                        {[
                          {
                            freq: 'Firth (+0.5) singleton drift inflates 3,340 genes & 245 / 247 giant genes',
                            bayes: 'Exact Beta-Binomial reduces identically to Bernoulli at m = 1 → 0 / 245 giants survive',
                          },
                          {
                            freq: 'Sparse pLoF classes diverge (β̂ → ±∞) & testing 7 subsets pays harsh Bonferroni tax',
                            bayes: 'Gaussian priors yield unique finite MAP; Laplace BMA integrates smoothly across M1–M7',
                          },
                          {
                            freq: 'Hard BipEx portal masks drop 50–92% of AM ≥ 0.56 or test 0 missense (GRM7, WNK2)',
                            bayes: 'Continuous 4-axis slopes unlock 8 new Bipolar risk genes (+ ultra-rare DGKB)',
                          },
                        ].map((row, idx) => (
                          <div
                            key={idx}
                            className="grid gap-2.5 rounded-xl border border-slate-800/80 bg-slate-900/50 p-3 sm:grid-cols-2"
                          >
                            <div className="flex items-start gap-2 text-xs text-rose-200/90">
                              <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                              <span>{row.freq}</span>
                            </div>
                            <div className="flex items-start gap-2 text-xs text-emerald-200/95">
                              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                              <span>{row.bayes}</span>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* ---------- STAGE 2: LD PRUNING & 646 EXPOSURE STRATA ---------- */}
              {stage === 2 && (
                <div className="grid gap-6 lg:grid-cols-12">
                  <div className="space-y-4 lg:col-span-5">
                    <div>
                      <div className="font-mono text-xs font-bold uppercase tracking-wider text-sky-300">
                        MAC-Ordered Within-Gene Pruning &amp; Exposure Calibration
                      </div>
                      <h3 className="mt-1 text-lg font-bold text-white">
                        6.73M → 6.66M Independent Coding Variants Across 646 AN Strata
                      </h3>
                      <p className="mt-1 text-xs leading-relaxed text-slate-400">
                        Step through our ephemeral per-chromosome LD pruning algorithm (0 B LD retained on
                        disk): variants within each gene are sorted by descending total allele count{' '}
                        <span className="font-mono text-slate-200">m_i = y_i + c_i</span>, removing every
                        coupled coding site at <span className="font-mono text-rose-300">|r| &gt; 0.05</span>.
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          if (pruneStep >= 3) setPruneStep(0);
                          setPrunePlaying((p) => !p);
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3.5 py-2 text-xs font-bold text-slate-950 hover:bg-sky-400"
                      >
                        {prunePlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                        {prunePlaying ? 'Pause' : 'Animate Pruning'}
                      </button>
                      {([0, 1, 2, 3] as const).map((s) => (
                        <button
                          key={s}
                          type="button"
                          onClick={() => {
                            setPrunePlaying(false);
                            setPruneStep(s);
                          }}
                          className={`rounded-lg border px-2.5 py-2 font-mono text-xs font-bold ${
                            pruneStep === s
                              ? 'border-amber-400 bg-amber-400/20 text-amber-200'
                              : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-white'
                          }`}
                        >
                          Step {s}
                        </button>
                      ))}
                    </div>

                    <div className="space-y-2 rounded-xl border border-slate-800 bg-slate-950/90 p-4 font-mono text-[11px]">
                      <div className="flex justify-between">
                        <span className="text-slate-400">Raw BipEx v2 meta rows:</span>
                        <span className="text-slate-200">32,128,470</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Strictly coding (AF ≤ 10⁻³):</span>
                        <span className="text-sky-300">6,728,799 (+208 IGLL5)</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Pruned at |r| &gt; 0.05:</span>
                        <span className="text-rose-300">−71,178 (1.06%)</span>
                      </div>
                      <div className="flex justify-between border-t border-slate-800 pt-2">
                        <span className="text-slate-300">Independent coding sites:</span>
                        <span className="font-bold text-emerald-300">6,657,621 (18,035 genes)</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Discrete (AN₁, AN₀) strata:</span>
                        <span className="font-bold text-amber-300">646 strata (φ_c = 18.72)</span>
                      </div>
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-slate-950/90 p-5 lg:col-span-7">
                    <svg viewBox="0 0 640 280" className="h-auto w-full">
                      {[
                        [150, 95, 95, 195, 1],
                        [150, 95, 215, 195, 1],
                        [95, 195, 215, 195, 1],
                        [370, 95, 315, 195, 2],
                        [370, 95, 435, 195, 2],
                      ].map(([x1, y1, x2, y2, stepReq], i) => {
                        const pruned = pruneStep >= stepReq;
                        return (
                          <line
                            key={i}
                            x1={x1}
                            y1={y1}
                            x2={x2}
                            y2={y2}
                            stroke={pruned ? '#f43f5e' : '#fb7185'}
                            strokeWidth={pruned ? 1.5 : 2.6}
                            strokeDasharray={pruned ? '5 5' : undefined}
                            opacity={pruned ? 0.25 : 0.85}
                          />
                        );
                      })}
                      {[
                        { x: 150, y: 95, r: 24, mac: 'MAC 42', keep: true, req: 1 },
                        { x: 95, y: 195, r: 15, mac: 'MAC 7', keep: false, req: 1 },
                        { x: 215, y: 195, r: 17, mac: 'MAC 11', keep: false, req: 1 },
                        { x: 370, y: 95, r: 22, mac: 'MAC 19', keep: true, req: 2 },
                        { x: 315, y: 195, r: 14, mac: 'MAC 4', keep: false, req: 2 },
                        { x: 435, y: 195, r: 13, mac: 'MAC 3', keep: false, req: 2 },
                        { x: 550, y: 135, r: 19, mac: 'MAC 9', keep: true, req: 3 },
                      ].map((n, i) => {
                        const pruned = !n.keep && pruneStep >= n.req;
                        const anchored = n.keep && pruneStep >= n.req;
                        return (
                          <g key={i} opacity={pruned ? 0.22 : 1}>
                            <circle
                              cx={n.x}
                              cy={n.y}
                              r={n.r}
                              fill={anchored ? '#38bdf8' : pruned ? '#f43f5e' : '#1e293b'}
                              stroke={anchored ? '#e0f2fe' : '#94a3b8'}
                              strokeWidth={2}
                            />
                            <text
                              x={n.x}
                              y={n.y + n.r + 16}
                              textAnchor="middle"
                              fill={anchored ? '#7dd3fc' : '#cbd5e1'}
                              fontSize="11"
                              fontFamily="JetBrains Mono, monospace"
                              fontWeight="700"
                            >
                              {n.mac}
                            </text>
                          </g>
                        );
                      })}
                      <text
                        x="320"
                        y="264"
                        textAnchor="middle"
                        fill="#94a3b8"
                        fontSize="11"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {pruneStep === 0
                          ? 'Step 0: Raw coding variants with |r| > 0.05 haplotype edges'
                          : pruneStep === 1
                            ? 'Step 1: Highest-MAC anchor (42) prunes correlated coding neighbors'
                            : pruneStep === 2
                              ? 'Step 2: Next anchor (19) prunes second coupled coding cluster'
                              : 'Step 3: Independent coding set retained (0 B LD stored on disk)'}
                      </text>
                    </svg>
                  </div>
                </div>
              )}

              {/* ---------- STAGE 3: INTERACTIVE 4-AXIS PREDICTOR LAB ---------- */}
              {stage === 3 && (
                <div className="space-y-5">
                  {/* 12 Real BipEx Preset Pills */}
                  <div>
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                      <span className="font-bold uppercase tracking-wider text-amber-300">
                        Select a Real BipEx v2 Gene Preset (9 New Beyond Browser + 3 Established):
                      </span>
                      <span className="font-mono text-[11px] text-slate-400">
                        Click any preset or drag sliders to deform θ_i live
                      </span>
                    </div>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
                      {PRESET_GENES.map((p, idx) => {
                        const active = selectedPresetIdx === idx && !isCustomSlider;
                        return (
                          <button
                            key={`${p.gene}-${p.af}`}
                            type="button"
                            onClick={() => setSelectedPresetIdx(idx)}
                            className={`rounded-xl border px-3 py-2 text-left transition ${
                              active
                                ? 'border-sky-400 bg-sky-500/20 text-white shadow'
                                : p.isNew
                                  ? 'border-sky-500/25 bg-slate-950/90 text-slate-200 hover:border-sky-400/50'
                                  : 'border-slate-800 bg-slate-950/70 text-slate-300 hover:border-slate-600'
                            }`}
                          >
                            <div className="font-mono text-xs font-extrabold">
                              {p.gene}
                              {p.isNew ? (p.af === 'af0001' ? '†' : '*') : ''}
                            </div>
                            <div className="truncate text-[10px] text-slate-400">{p.tag}</div>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="grid gap-6 lg:grid-cols-12">
                    {/* Left: Interactive 2D Dose-Response SVG */}
                    <div className="rounded-2xl border border-slate-800 bg-slate-950/95 p-4 lg:col-span-7">
                      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                        <span className="font-mono text-xs font-bold text-white">
                          {activePresetRow && !isCustomSlider
                            ? `${activePresetRow.gene} (${activePresetRow.portal_badge})`
                            : 'Custom 4-Axis Predictor θ_i'}
                        </span>
                        {activePresetRow && !isCustomSlider && (
                          <span className="font-mono text-xs font-bold text-emerald-300">
                            log₁₀(BF_joint) = +{activePresetRow.bf_joint.toFixed(2)}
                          </span>
                        )}
                      </div>

                      <svg viewBox="0 0 600 280" className="h-auto w-full">
                        {(() => {
                          const x0 = 56;
                          const y0 = 232;
                          const w = 445;
                          const h = 195;
                          const yMin = -0.5;
                          const yMax = 2.6;
                          const sx = (v: number) => x0 + (v / 4.6) * w;
                          const sy = (v: number) =>
                            y0 - ((Math.min(Math.max(v, yMin), yMax) - yMin) / (yMax - yMin)) * h;
                          const pathD = stage3Points
                            .map((pt, idx) => `${idx === 0 ? 'M' : 'L'}${sx(pt.x).toFixed(1)},${sy(pt.y).toFixed(1)}`)
                            .join(' ');
                          const lofY = alphaVal + betaLof;
                          return (
                            <>
                              <line x1={x0} y1={sy(0)} x2={575} y2={sy(0)} stroke="#475569" strokeDasharray="4 4" />
                              <line x1={x0} y1={y0} x2={575} y2={y0} stroke="#64748b" strokeWidth={1.2} />
                              <line x1={x0} y1={y0 - h} x2={x0} y2={y0} stroke="#64748b" strokeWidth={1.2} />

                              {/* Baseline Intercept horizontal line */}
                              <line
                                x1={x0}
                                y1={sy(alphaVal)}
                                x2={x0 + w}
                                y2={sy(alphaVal)}
                                stroke="#38bdf8"
                                strokeWidth={1.8}
                                strokeDasharray="6 4"
                              />
                              <circle cx={x0} cy={sy(alphaVal)} r={5.5} fill="#38bdf8" stroke="#fff" strokeWidth={1.2} />
                              <text x={x0 + 8} y={sy(alphaVal) - 8} fill="#38bdf8" fontSize="11" fontWeight="700">
                                α_g = {alphaVal >= 0 ? '+' : ''}{alphaVal.toFixed(2)}
                              </text>

                              {/* Continuous AM + Constraint dose-response curve */}
                              <path d={pathD} fill="none" stroke="#facc15" strokeWidth={3.2} />

                              {/* pLoF Step Marker on Right */}
                              <line
                                x1={540}
                                y1={sy(alphaVal)}
                                x2={540}
                                y2={sy(lofY)}
                                stroke="#fb7185"
                                strokeWidth={3}
                              />
                              <rect
                                x={533}
                                y={sy(lofY) - 7}
                                width={14}
                                height={14}
                                rx={3}
                                fill="#fb7185"
                                stroke="#fff"
                                strokeWidth={1.2}
                              />
                              <text
                                x={540}
                                y={sy(lofY) - 13}
                                textAnchor="middle"
                                fill="#fb7185"
                                fontSize="11"
                                fontWeight="700"
                              >
                                pLoF ({lofY >= 0 ? '+' : ''}{lofY.toFixed(2)})
                              </text>

                              <text x={x0 + w / 2} y={266} textAnchor="middle" fill="#94a3b8" fontSize="11">
                                Continuous Severity  x_AM, x_con = −ln(1 − p)  [0 → 4.6]
                              </text>
                              <text x={540} y={266} textAnchor="middle" fill="#fb7185" fontSize="11" fontWeight="700">
                                pLoF
                              </text>
                              <text
                                x={16}
                                y={y0 - h / 2}
                                textAnchor="middle"
                                fill="#94a3b8"
                                fontSize="11"
                                transform={`rotate(-90 16 ${y0 - h / 2})`}
                              >
                                Log-Odds θ_i
                              </text>
                            </>
                          );
                        })()}
                      </svg>

                      {activePresetRow && !isCustomSlider && (
                        <div className="mt-3 rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-xs">
                          <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                            <span className="font-bold text-amber-300">
                              Driver: {activePresetRow.driver_profile}
                            </span>
                            <span className="text-rose-300">
                              BipEx browser p_min = {fmtP(activePresetRow.portal_min_p)}
                            </span>
                          </div>
                          <p className="mt-1.5 leading-relaxed text-slate-300">{activePresetRow.bio_note}</p>
                        </div>
                      )}
                    </div>

                    {/* Right: 4 Interactive Sliders + Real 4-Axis Atomic Bayes Factor Bars */}
                    <div className="space-y-4 lg:col-span-5">
                      <div className="space-y-3 rounded-2xl border border-slate-800 bg-slate-950/90 p-4 text-xs">
                        <div className="flex items-center justify-between">
                          <span className="font-bold uppercase tracking-wider text-slate-300">
                            4-Axis Parameters (MAP)
                          </span>
                          {isCustomSlider && (
                            <button
                              type="button"
                              onClick={() => {
                                if (activePresetRow) {
                                  setAlphaVal(activePresetRow.alpha_map);
                                  setBetaLof(activePresetRow.beta_plof_map);
                                  setBetaAm(activePresetRow.beta_am_map);
                                  setBetaCon(activePresetRow.beta_con_map);
                                  setIsCustomSlider(false);
                                }
                              }}
                              className="inline-flex items-center gap-1 text-[11px] font-semibold text-sky-300 hover:underline"
                            >
                              <RotateCcw className="h-3 w-3" /> Reset Preset
                            </button>
                          )}
                        </div>

                        {[
                          {
                            label: 'Baseline Intercept (α_g)',
                            val: alphaVal,
                            set: setAlphaVal,
                            min: -0.6,
                            max: 1.0,
                            accent: 'accent-sky-400',
                            col: 'text-sky-300',
                          },
                          {
                            label: 'Slope of pLoF (β_LoF)',
                            val: betaLof,
                            set: setBetaLof,
                            min: -0.5,
                            max: 1.8,
                            accent: 'accent-rose-400',
                            col: 'text-rose-300',
                          },
                          {
                            label: 'Slope of AlphaMissense (β_AM)',
                            val: betaAm,
                            set: setBetaAm,
                            min: -0.3,
                            max: 0.6,
                            accent: 'accent-amber-400',
                            col: 'text-amber-300',
                          },
                          {
                            label: 'Slope of Constraint (β_con)',
                            val: betaCon,
                            set: setBetaCon,
                            min: -0.3,
                            max: 0.6,
                            accent: 'accent-purple-400',
                            col: 'text-purple-300',
                          },
                        ].map((sl) => (
                          <label key={sl.label} className="block">
                            <div className="flex justify-between">
                              <span className={`font-semibold ${sl.col}`}>{sl.label}</span>
                              <span className="font-mono font-bold text-white">
                                {sl.val >= 0 ? '+' : ''}
                                {sl.val.toFixed(3)}
                              </span>
                            </div>
                            <input
                              type="range"
                              min={sl.min}
                              max={sl.max}
                              step={0.01}
                              value={sl.val}
                              onChange={(e) => {
                                sl.set(Number(e.target.value));
                                setIsCustomSlider(true);
                              }}
                              className={`mt-1 w-full ${sl.accent}`}
                            />
                          </label>
                        ))}
                      </div>

                      {activePresetRow && (
                        <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-4">
                          <div className="mb-2.5 text-xs font-bold uppercase tracking-wider text-slate-300">
                            Exact Atomic log₁₀ Bayes Factors ({activePresetRow.gene})
                          </div>
                          <div className="space-y-2.5">
                            {[
                              { lbl: 'Baseline Intercept (log₁₀ BF_α)', val: activePresetRow.bf_intercept, col: '#38bdf8' },
                              { lbl: 'Slope of pLoF (log₁₀ BF_M1)', val: activePresetRow.bf_lof, col: '#fb7185' },
                              { lbl: 'Slope of AlphaMissense (log₁₀ BF_M2)', val: activePresetRow.bf_am, col: '#facc15' },
                              { lbl: 'Slope of Constraint (log₁₀ BF_M3)', val: activePresetRow.bf_con, col: '#c084fc' },
                            ].map((bar) => {
                              const maxAbs = Math.max(
                                3.2,
                                activePresetRow.bf_intercept,
                                activePresetRow.bf_lof,
                                activePresetRow.bf_am,
                                activePresetRow.bf_con
                              );
                              const pct = Math.max(0, Math.min(100, (Math.max(0, bar.val) / maxAbs) * 100));
                              return (
                                <div key={bar.lbl}>
                                  <div className="flex justify-between text-[11px]">
                                    <span className="text-slate-300">{bar.lbl}</span>
                                    <span className="font-mono font-bold text-white">
                                      {bar.val >= 0 ? '+' : ''}
                                      {bar.val.toFixed(2)}
                                    </span>
                                  </div>
                                  <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                                    <div
                                      className="h-full rounded-full transition-all duration-300"
                                      style={{ width: `${pct}%`, backgroundColor: bar.col }}
                                    />
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* ---------- STAGE 4: LIVE BIPEX v2 EXOME CALIBRATION MORPH ---------- */}
              {stage === 4 && activeCloud && (
                <div className="space-y-4">
                  <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
                    <div className="flex flex-wrap items-center gap-2">
                      {(['af001', 'af0001'] as const).map((af) => (
                        <button
                          key={af}
                          type="button"
                          onClick={() => setMorphAf(af)}
                          className={`rounded-lg border px-3 py-1.5 font-mono text-xs font-bold transition ${
                            morphAf === af
                              ? 'border-sky-400 bg-sky-500/20 text-sky-200'
                              : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-white'
                          }`}
                        >
                          {af === 'af001' ? 'Primary: AF ≤ 10⁻³' : 'Sensitivity: AF ≤ 10⁻⁴'}
                        </button>
                      ))}

                      <button
                        type="button"
                        onClick={() => setMorphPlaying(true)}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3.5 py-1.5 text-xs font-bold text-slate-950 hover:bg-emerald-400"
                      >
                        <Play className="h-3.5 w-3.5" />
                        Replay Morph (0% → 100%)
                      </button>
                    </div>

                    <div className="flex items-center gap-3 font-mono text-xs">
                      <span className="text-rose-300">
                        Freq FP: <strong>{activeCloud.freq_sig_pre.toLocaleString()}</strong>
                      </span>
                      <span className="text-slate-500">→</span>
                      <span className="text-emerald-300">
                        log₁₀BF ≥ 2: <strong>{activeCloud.bf2}</strong>
                      </span>
                      <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                        Giants: {activeCloud.giants_orig} → 0
                      </span>
                    </div>
                  </div>

                  <div className="flex items-center gap-3">
                    <span className="font-mono text-[11px] text-rose-300">Frequentist</span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={morphPct}
                      onChange={(e) => {
                        setMorphPlaying(false);
                        setMorphPct(Number(e.target.value));
                      }}
                      className="flex-1 accent-emerald-400"
                    />
                    <span className="font-mono text-[11px] text-emerald-300">
                      Bayesian ({morphPct}%)
                    </span>
                  </div>

                  <div className="relative overflow-hidden rounded-xl border border-slate-800 bg-[#070b15]">
                    <canvas
                      ref={canvasRef}
                      onMouseMove={handleCanvasMouseMove}
                      onMouseLeave={() => setHoveredPt(null)}
                      className="block h-auto w-full cursor-crosshair"
                    />
                    {hoveredPt && (
                      <div
                        className="pointer-events-none absolute z-20 w-60 rounded-xl border border-slate-700 bg-slate-950/95 p-3 text-[11px] shadow-2xl"
                        style={{
                          left: `${Math.min(72, Math.max(4, (hoveredPt.x / 900) * 100 + 2))}%`,
                          top: `${Math.min(62, Math.max(6, (hoveredPt.y / 435) * 100 - 12))}%`,
                        }}
                      >
                        <div className="flex items-center justify-between font-mono font-bold text-white">
                          <span>
                            {hoveredPt.pt[0]}
                            {hoveredPt.pt[11] === 1 && hoveredPt.pt[3] >= 2 ? '*' : ''}
                          </span>
                          <span className="text-emerald-300">log₁₀BF {hoveredPt.pt[3].toFixed(2)}</span>
                        </div>
                        <div className="mt-1 space-y-0.5 font-mono text-[10px] text-slate-300">
                          <div>Freq −log₁₀p: {hoveredPt.pt[2].toFixed(2)}</div>
                          <div>
                            log₁₀ Int: {hoveredPt.pt[4].toFixed(2)} · LoF: {hoveredPt.pt[6].toFixed(2)} · AM:{' '}
                            {hoveredPt.pt[7].toFixed(2)} · Con: {hoveredPt.pt[8].toFixed(2)}
                          </div>
                          <div className="text-slate-400">
                            Coding variants: {hoveredPt.pt[9].toLocaleString()}
                            {hoveredPt.pt[10] === 1 ? ' (Giant Gene)' : ''}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </section>
  );
};
