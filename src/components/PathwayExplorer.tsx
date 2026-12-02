import React, { useState } from 'react';
import { Dna, Sparkles } from 'lucide-react';
import { PathwaysData } from '../types';

interface PathwayExplorerProps {
  pathways: PathwaysData | null;
}

const SLICE_OPTIONS: Array<{ key: string; label: string; desc: string }> = [
  {
    key: 'BIPEX_RISK',
    label: 'Positive Germline Risk (AF ≤ 10⁻³)',
    desc: '16 clean positive risk genes (8 established + 8 new beyond BipEx browser)',
  },
  {
    key: 'BIPEX_ALL',
    label: 'All BipEx Discoveries (AF ≤ 10⁻³)',
    desc: 'All 21 discoveries at log₁₀(BF_joint) ≥ 2.0 including 5 control-enriched loci',
  },
  {
    key: 'BIPEX_AF0001',
    label: 'Ultra-Rare Sensitivity (AF ≤ 10⁻⁴)',
    desc: '20 ultra-rare discoveries (adds DGKB, SP4 & TMUB2; drops control-enriched loci)',
  },
];

const NEW_BIPEX_GENES = new Set([
  'ATP2A2',
  'NCOR1',
  'RBM12',
  'SLC8A2',
  'GRM7',
  'WNK2',
  'HDAC3',
  'UPF1',
  'DGKB',
  'TMUB2',
]);

export const PathwayExplorer: React.FC<PathwayExplorerProps> = ({ pathways }) => {
  const [slice, setSlice] = useState<string>('BIPEX_RISK');
  const [thresh, setThresh] = useState<'2' | '3' | '4'>('2');
  const [libKind, setLibKind] = useState<'mech' | 'clin'>('mech');

  const bucket = pathways?.[slice]?.[thresh] ?? null;
  const rows = bucket ? (libKind === 'mech' ? bucket.mech : bucket.clin) : [];
  const maxFe = Math.max(50, ...rows.map((r) => r.fe));

  return (
    <section id="pathways" className="scroll-mt-20 border-t border-slate-800/80 py-14">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="mb-6">
          <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-emerald-400/30 bg-emerald-500/10 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-emerald-300">
            <Dna className="h-3.5 w-3.5" />
            Exact-Universe Pathway Convergence
          </div>
          <h2 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
            Stratified Enrichment Across <span className="font-mono">log₁₀(BF_joint) ≥ 2, 3, 4</span>
          </h2>
          <p className="mt-1.5 max-w-3xl text-sm text-slate-400">
            Hypergeometric tests evaluated strictly against the exact LD-pruned coding universe (
            <span className="font-mono text-slate-300">M = 18,034</span> unique symbols, excluding{' '}
            <span className="font-mono text-slate-300">IGLL5</span>), paired with variant-count-matched fold
            enrichment (<span className="font-mono text-slate-300">FE_vc</span>). Genes tagged in{' '}
            <span className="font-semibold text-sky-300">cyan</span> are NEW discoveries missed by{' '}
            <span className="font-mono text-slate-300">bipex.broadinstitute.org/results</span>.
          </p>
        </div>

        {/* Highlight Banner for Top Two Complexes */}
        <div className="mb-6 grid gap-4 md:grid-cols-3">
          <div className="rounded-2xl border border-rose-500/30 bg-slate-950/90 p-4">
            <div className="font-mono text-[11px] font-bold uppercase tracking-wider text-rose-300">
              Reactome · FDR q = 0.013 · 100% NEW
            </div>
            <div className="mt-1 font-mono text-2xl font-extrabold text-white">450.8×</div>
            <div className="mt-0.5 text-xs font-semibold text-slate-200">
              MECP2 Binding to NCoR/SMRT Complex
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              Driven 100% by <strong className="text-sky-300">NCOR1*</strong> (+3.54) &amp;{' '}
              <strong className="text-sky-300">HDAC3*</strong> (+2.15) — direct epigenetic target of valproate.
            </p>
          </div>
          <div className="rounded-2xl border border-amber-400/30 bg-slate-950/90 p-4">
            <div className="font-mono text-[11px] font-bold uppercase tracking-wider text-amber-300">
              GO:MF · FDR q = 0.0055 at log₁₀BF ≥ 3
            </div>
            <div className="mt-1 font-mono text-2xl font-extrabold text-white">322× → 515.3×</div>
            <div className="mt-0.5 text-xs font-semibold text-slate-200">
              P-Type Calcium Transporter Activity
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              Unites <strong className="text-emerald-300">ATP2B2</strong> (+4.19) with newly rescued{' '}
              <strong className="text-sky-300">ATP2A2*</strong> (+3.92, Darier disease / SERCA2).
            </p>
          </div>
          <div className="rounded-2xl border border-emerald-400/30 bg-slate-950/90 p-4">
            <div className="font-mono text-[11px] font-bold uppercase tracking-wider text-emerald-300">
              GO:BP · FDR q = 0.0034 · 3-Gene Triad
            </div>
            <div className="mt-1 font-mono text-2xl font-extrabold text-white">169.1×</div>
            <div className="mt-0.5 text-xs font-semibold text-slate-200">
              Excitable Membrane Conduction &amp; Ca²⁺ Clearance
            </div>
            <p className="mt-1 text-[11px] text-slate-400">
              All 3 neuronal Ca²⁺ clearers: <strong className="text-emerald-300">ATP2B2</strong>,{' '}
              <strong className="text-sky-300">ATP2A2*</strong>, &amp;{' '}
              <strong className="text-sky-300">SLC8A2*</strong> (+2.43); 250.5× Cytosolic Ca²⁺ Reduction.
            </p>
          </div>
        </div>

        {/* Control Bar */}
        <div className="mb-6 flex flex-col gap-4 rounded-2xl border border-slate-800 bg-slate-950/85 p-4 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-2">
            {SLICE_OPTIONS.map((opt) => (
              <button
                key={opt.key}
                type="button"
                onClick={() => setSlice(opt.key)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-bold transition ${
                  slice === opt.key
                    ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                    : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-white'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg border border-slate-700 bg-slate-900 p-0.5">
              {(['2', '3', '4'] as const).map((t) => {
                const cnt = pathways?.[slice]?.[t]?.n_genes ?? 0;
                return (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setThresh(t)}
                    className={`rounded-md px-2.5 py-1 font-mono text-xs font-bold transition ${
                      thresh === t ? 'bg-amber-400 text-slate-950' : 'text-slate-300 hover:text-white'
                    }`}
                  >
                    log₁₀BF ≥ {t} ({cnt})
                  </button>
                );
              })}
            </div>

            <div className="inline-flex rounded-lg border border-slate-700 bg-slate-900 p-0.5">
              <button
                type="button"
                onClick={() => setLibKind('mech')}
                className={`rounded-md px-2.5 py-1 text-xs font-bold transition ${
                  libKind === 'mech' ? 'bg-sky-500 text-slate-950' : 'text-slate-300 hover:text-white'
                }`}
              >
                Mechanistic
              </button>
              <button
                type="button"
                onClick={() => setLibKind('clin')}
                className={`rounded-md px-2.5 py-1 text-xs font-bold transition ${
                  libKind === 'clin' ? 'bg-purple-400 text-slate-950' : 'text-slate-300 hover:text-white'
                }`}
              >
                Clinical / DisGeNET
              </button>
            </div>
          </div>
        </div>

        {/* Summary Strip + Pathway Bars */}
        {bucket && (
          <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-5 shadow-xl">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3 text-xs">
              <div className="flex flex-wrap items-center gap-4">
                <span className="font-mono text-sm font-bold text-white">
                  {SLICE_OPTIONS.find((s) => s.key === slice)?.label} · log₁₀(BF_joint) ≥ {thresh}
                </span>
                <span className="text-slate-400">
                  Tested Universe M ={' '}
                  <strong className="font-mono text-slate-200">{bucket.M.toLocaleString()}</strong>
                </span>
                <span className="text-slate-400">
                  Genes = <strong className="font-mono text-emerald-300">{bucket.n_genes}</strong>
                </span>
                <span className="text-slate-400">
                  Mechanistic FDR &lt; 0.05 ={' '}
                  <strong className="font-mono text-amber-300">{bucket.n_mech_fdr05}</strong>
                </span>
              </div>
              <span className="inline-flex items-center gap-1 text-[11px] text-slate-400">
                <Sparkles className="h-3 w-3 text-amber-300" />
                Cyan pills = NEW beyond BipEx browser
              </span>
            </div>

            {rows.length > 0 ? (
              <div className="space-y-3">
                {rows.map((r, idx) => {
                  const pct = Math.max(4, Math.min(100, (r.fe / maxFe) * 100));
                  const fdr05 = r.q < 0.05;
                  const fdr10 = !fdr05 && r.q < 0.1;
                  return (
                    <div
                      key={`${r.db}-${r.term}-${idx}`}
                      className="rounded-xl border border-slate-800/80 bg-slate-900/50 p-3.5 transition hover:border-slate-700"
                    >
                      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] font-bold text-sky-300">
                              {r.db}
                            </span>
                            <span className="text-sm font-bold text-white">{r.term}</span>
                            {fdr05 && (
                              <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 font-mono text-[10px] font-bold text-emerald-300">
                                FDR &lt; 0.05
                              </span>
                            )}
                            {fdr10 && (
                              <span className="rounded-full bg-amber-400/20 px-2 py-0.5 font-mono text-[10px] font-bold text-amber-300">
                                FDR &lt; 0.10
                              </span>
                            )}
                          </div>
                        </div>

                        <div className="flex shrink-0 items-center gap-4 font-mono text-xs">
                          <span className="text-slate-400">
                            k/K = <strong className="text-slate-200">{r.k}/{r.K}</strong>
                          </span>
                          <span className="text-amber-300">
                            <strong>{r.fe.toFixed(1)}×</strong>{' '}
                            <span className="text-[10px] text-slate-400">(vc: {r.fe_vc.toFixed(1)}×)</span>
                          </span>
                          <span className="text-slate-300">
                            q = {r.q < 0.001 ? r.q.toExponential(1) : r.q.toFixed(3)}
                          </span>
                        </div>
                      </div>

                      <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          className={`h-full rounded-full ${
                            fdr05
                              ? 'bg-gradient-to-r from-emerald-400 to-sky-400'
                              : 'bg-gradient-to-r from-amber-400/80 to-rose-400/80'
                          }`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>

                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {r.genes.map((g) => {
                          const sym = g.split('(')[0];
                          const isNew = NEW_BIPEX_GENES.has(sym);
                          return (
                            <span
                              key={g}
                              className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                                isNew
                                  ? 'border-sky-400/50 bg-sky-500/15 text-sky-200'
                                  : 'border-slate-700/80 bg-slate-950/80 text-slate-200'
                              }`}
                            >
                              {isNew ? `${sym}* (${g.split('(')[1]}` : g}
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="py-8 text-center text-sm text-slate-400">
                No {libKind === 'mech' ? 'mechanistic' : 'clinical/DisGeNET'} terms with overlap k ≥ 2 at{' '}
                <span className="font-mono">log₁₀(BF_joint) ≥ {thresh}</span>. Try switching to log₁₀BF ≥ 2 or ≥ 3.
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
};
