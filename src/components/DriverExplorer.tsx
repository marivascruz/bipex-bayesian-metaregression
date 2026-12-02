import React, { useMemo, useState } from 'react';
import {
  Search,
  Download,
  ChevronDown,
  ChevronUp,
  Layers,
  Filter,
  ArrowUpDown,
  Sparkles,
  ExternalLink,
  CheckCircle2,
  AlertTriangle,
  RotateCcw,
} from 'lucide-react';
import {
  DiscoveryRow,
  Portal14Row,
  PrimaryDriver,
  DRIVER_STYLE,
  fmtP,
} from '../types';

interface DriverExplorerProps {
  discoveries: DiscoveryRow[];
  discoveriesAf0001: DiscoveryRow[];
  portal14: Portal14Row[];
}

const ALL_DRIVERS: PrimaryDriver[] = [
  'Baseline Intercept',
  'Slope of pLoF',
  'Slope of AlphaMissense',
  'Slope of Constraint',
];

type SortField = 'bf_joint' | 'bf_intercept' | 'bf_lof' | 'bf_am' | 'bf_con' | 'portal_min_p';
type ScopeFilter = 'all' | 'new_risk' | 'all_risk' | 'ctrl_neg';

export const DriverExplorer: React.FC<DriverExplorerProps> = ({
  discoveries,
  discoveriesAf0001,
  portal14,
}) => {
  const [viewTab, setViewTab] = useState<'af001' | 'af0001' | 'portal14'>('af001');
  const [scopeFilter, setScopeFilter] = useState<ScopeFilter>('all');
  const [driverFilter, setDriverFilter] = useState<PrimaryDriver | 'ALL'>('ALL');
  const [multiOnly, setMultiOnly] = useState<boolean>(false);
  const [query, setQuery] = useState<string>('');
  const [sortBy, setSortBy] = useState<SortField>('bf_joint');
  const [sortDesc, setSortDesc] = useState<boolean>(true);
  const [expandedKey, setExpandedKey] = useState<string | null>('ATP2A2__af001');

  const activeRowsSource = viewTab === 'af0001' ? discoveriesAf0001 : discoveries;

  const scrollToTable = () => {
    window.setTimeout(() => {
      document.getElementById('bipex-driver-table')?.scrollIntoView({
        behavior: 'smooth',
        block: 'start',
      });
    }, 40);
  };

  // Architectural Contrast: New Beyond BipEx Browser (8) vs Established BipEx Browser Recovered (8)
  const archStats = useMemo(() => {
    const clean = discoveries.filter((d) => d.qc_flag === 'Clean Germline Risk');
    const calc = (sub: DiscoveryRow[]) => {
      const total = sub.length || 1;
      return {
        total: sub.length,
        counts: ALL_DRIVERS.map((drv) => {
          const n = sub.filter((d) => d.primary_driver === drv).length;
          return { driver: drv, n, pct: (n / total) * 100 };
        }),
      };
    };
    return {
      novel: calc(clean.filter((d) => d.missed_portal)),
      established: calc(clean.filter((d) => !d.missed_portal)),
    };
  }, [discoveries]);

  // Scope counts for current AF tab
  const scopeCounts = useMemo(() => {
    const all = activeRowsSource.length;
    const allRisk = activeRowsSource.filter((d) => d.qc_flag === 'Clean Germline Risk').length;
    const newRisk = activeRowsSource.filter(
      (d) => d.missed_portal && d.qc_flag === 'Clean Germline Risk'
    ).length;
    const ctrlNeg = activeRowsSource.filter((d) => d.qc_flag !== 'Clean Germline Risk').length;
    return { all, newRisk, allRisk, ctrlNeg };
  }, [activeRowsSource]);

  const baseFiltered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return activeRowsSource.filter((d) => {
      if (scopeFilter === 'new_risk' && !(d.missed_portal && d.qc_flag === 'Clean Germline Risk')) {
        return false;
      }
      if (scopeFilter === 'all_risk' && d.qc_flag !== 'Clean Germline Risk') {
        return false;
      }
      if (scopeFilter === 'ctrl_neg' && d.qc_flag === 'Clean Germline Risk') {
        return false;
      }
      if (multiOnly && !d.is_multi_driver) return false;
      if (q) {
        const hay = `${d.gene} ${d.primary_driver} ${d.driver_profile} ${d.bio_note} ${d.qc_flag} ${d.portal_badge}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [activeRowsSource, scopeFilter, multiOnly, query]);

  const driverCounts = useMemo(() => {
    const m: Record<string, number> = { ALL: baseFiltered.length };
    for (const drv of ALL_DRIVERS) {
      m[drv] = baseFiltered.filter((d) => d.primary_driver === drv).length;
    }
    return m;
  }, [baseFiltered]);

  const rows = useMemo(() => {
    const filtered =
      driverFilter === 'ALL'
        ? baseFiltered
        : baseFiltered.filter((d) => d.primary_driver === driverFilter);

    return [...filtered].sort((a, b) => {
      let av: number;
      let bv: number;
      if (sortBy === 'portal_min_p') {
        av = a.portal_min_p ?? 1.0;
        bv = b.portal_min_p ?? 1.0;
      } else {
        av = a[sortBy];
        bv = b[sortBy];
      }
      return sortDesc ? bv - av : av - bv;
    });
  }, [baseFiltered, driverFilter, sortBy, sortDesc]);

  const toggleSort = (field: SortField) => {
    if (sortBy === field) {
      setSortDesc((prev) => !prev);
    } else {
      setSortBy(field);
      setSortDesc(field !== 'portal_min_p');
    }
  };

  const resetAllFilters = () => {
    setScopeFilter('all');
    setDriverFilter('ALL');
    setMultiOnly(false);
    setQuery('');
  };

  const hasActiveFilter =
    scopeFilter !== 'all' || driverFilter !== 'ALL' || multiOnly || query.trim() !== '';

  const novelHighlightGenes = useMemo(() => {
    const base8 = discoveries.filter((d) => d.qc_flag === 'Clean Germline Risk' && d.missed_portal);
    const dgkb = discoveriesAf0001.find((d) => d.gene === 'DGKB');
    return dgkb ? [...base8, dgkb] : base8;
  }, [discoveries, discoveriesAf0001]);

  const scopeLabelMap: Record<ScopeFilter, string> = {
    all: 'All Discoveries',
    new_risk: '★ New Bipolar Risk Hits Only',
    all_risk: '✓ All Positive Risk',
    ctrl_neg: 'Control-Enriched (−) Audit',
  };

  return (
    <section id="drivers" className="scroll-mt-20 border-t border-slate-800/80 py-14">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="mb-6 flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
          <div>
            <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-amber-400/30 bg-amber-400/10 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-amber-300">
              <Layers className="h-3.5 w-3.5" />
              New Beyond BipEx Browser &amp; Four-Axis log₁₀(BF) Attribution
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
              What Drives Every BipEx Discovery? (8 New Risk Genes + Official 14 Comparison)
            </h2>
            <p className="mt-1.5 max-w-3xl text-sm text-slate-400">
              Every discovery at <span className="font-mono text-slate-200">log₁₀(BF_joint) ≥ 2.0</span> (raw
              Bayes factor ≥ 100) is cross-referenced against{' '}
              <a
                href="https://bipex.broadinstitute.org/results"
                target="_blank"
                rel="noreferrer"
                className="font-mono text-sky-300 underline decoration-sky-500/40 hover:text-sky-200"
              >
                bipex.broadinstitute.org/results
              </a>{' '}
              and decomposed into four atomic <span className="font-mono text-slate-200">log₁₀</span> Bayes
              factors:{' '}
              <span className="font-semibold text-sky-300">Baseline Intercept (log₁₀ BF_α)</span>,{' '}
              <span className="font-semibold text-rose-300">Slope of pLoF (log₁₀ M1)</span>,{' '}
              <span className="font-semibold text-amber-300">Slope of AlphaMissense (log₁₀ M2)</span>, and{' '}
              <span className="font-semibold text-purple-300">Slope of Constraint (log₁₀ M3)</span>.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <a
              href="./data/discoveries_4axis_af001.tsv"
              download="bipex_discoveries_4axis_af001.tsv"
              className="inline-flex shrink-0 items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-bold text-slate-200 transition hover:border-sky-400/50 hover:text-white"
            >
              <Download className="h-3.5 w-3.5 text-sky-400" />
              AF ≤ 10⁻³ TSV
            </a>
            <a
              href="./data/discoveries_4axis_af0001.tsv"
              download="bipex_discoveries_4axis_af0001.tsv"
              className="inline-flex shrink-0 items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-3.5 py-2 text-xs font-bold text-slate-200 transition hover:border-amber-400/50 hover:text-white"
            >
              <Download className="h-3.5 w-3.5 text-amber-300" />
              AF ≤ 10⁻⁴ TSV
            </a>
          </div>
        </div>

        {/* Dedicated Spotlight Grid: 8 NEW Positive Risk Genes Missed by BipEx Browser (+ DGKB) */}
        <div className="mb-8 rounded-2xl border border-sky-500/30 bg-slate-950/90 p-5 shadow-xl">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-sky-300">
                <Sparkles className="h-4 w-4" />
                Spotlight: New Bipolar Disorder Risk Genes Not Captured by bipex.broadinstitute.org/results
              </div>
              <p className="mt-0.5 text-xs text-slate-400">
                All 8 positive germline risk hits at primary AF ≤ 10⁻³ (p_min ≥ 2.5×10⁻⁶ on BipEx browser) plus
                ultra-rare sensitivity locus <strong className="text-amber-300">DGKB†</strong> (AF ≤ 10⁻⁴). Click
                any card or the button on the right to restrict and jump directly to the interactive table below.
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setViewTab('af001');
                setScopeFilter('new_risk');
                setDriverFilter('ALL');
                setMultiOnly(false);
                setQuery('');
                setExpandedKey('ATP2A2__af001');
                scrollToTable();
              }}
              className={`rounded-lg border px-3.5 py-2 text-xs font-bold transition ${
                viewTab === 'af001' && scopeFilter === 'new_risk'
                  ? 'border-sky-400 bg-sky-500 text-slate-950 shadow'
                  : 'border-sky-400/50 bg-sky-500/15 text-sky-200 hover:bg-sky-500/25'
              }`}
            >
              ★ Restrict Table to 8 New Risk Hits ↓
            </button>
          </div>

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {novelHighlightGenes.map((g) => {
              const st = DRIVER_STYLE[g.primary_driver];
              const isDgkb = g.gene === 'DGKB';
              return (
                <button
                  key={`${g.gene}-${g.af_tag}`}
                  type="button"
                  onClick={() => {
                    setViewTab(isDgkb ? 'af0001' : 'af001');
                    setScopeFilter('new_risk');
                    setDriverFilter('ALL');
                    setMultiOnly(false);
                    setQuery('');
                    setExpandedKey(`${g.gene}__${g.af_tag}`);
                    scrollToTable();
                  }}
                  className="group rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 text-left transition hover:border-sky-400/50 hover:bg-slate-900"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-sm font-extrabold text-white group-hover:text-sky-300">
                        {g.gene}
                        {isDgkb ? '†' : '*'}
                      </span>
                      <span
                        className={`rounded-md border px-1.5 py-0.5 text-[10px] font-bold ${st.border} ${st.bg} ${st.text}`}
                      >
                        {st.short}
                      </span>
                    </div>
                    <span className="font-mono text-xs font-extrabold text-emerald-300">
                      log₁₀BF +{g.bf_joint.toFixed(2)}
                    </span>
                  </div>
                  <div className="mt-1 flex items-center justify-between font-mono text-[10px]">
                    <span className="text-rose-300">
                      BipEx:{' '}
                      {g.portal_mis_p === null && (g.gene === 'GRM7' || g.gene === 'WNK2')
                        ? `mis_p = NA (p=${fmtP(g.portal_min_p)})`
                        : `p = ${fmtP(g.portal_min_p)}`}
                    </span>
                    <span className="text-slate-400">
                      {isDgkb
                        ? 'AF ≤ 10⁻⁴ (+1.77 at 10⁻³)'
                        : `AF ≤ 10⁻⁴: +${g.bf_joint_af0001?.toFixed(2)}`}
                    </span>
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-[11px] leading-relaxed text-slate-400">
                    {g.bio_note}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Architectural Contrast: New Beyond BipEx vs Established BipEx Browser */}
        <div className="mb-6 grid gap-4 md:grid-cols-2">
          {[
            {
              title: 'New Beyond BipEx Browser (Clean Risk)',
              subtitle: `${archStats.novel.total} NEW hits • 87.5% functional slope driven (62.5% AlphaMissense Slope!)`,
              data: archStats.novel,
            },
            {
              title: 'Established BipEx Browser Hits Recovered',
              subtitle: `${archStats.established.total} hits at AF ≤ 10⁻³ (9 w/ SP4 at 10⁻⁴) • 75.0% Slope of pLoF`,
              data: archStats.established,
            },
          ].map((panel) => (
            <div
              key={panel.title}
              className="rounded-2xl border border-slate-800 bg-slate-950/85 p-5 shadow-lg"
            >
              <div className="flex items-baseline justify-between gap-2">
                <h3 className="text-sm font-bold text-white">{panel.title}</h3>
                <span className="font-mono text-xs text-slate-400">n = {panel.data.total}</span>
              </div>
              <p className="mt-0.5 text-xs text-slate-400">{panel.subtitle}</p>
              <div className="mt-3 flex h-4 w-full overflow-hidden rounded-full bg-slate-800">
                {panel.data.counts.map((c) =>
                  c.pct > 0 ? (
                    <div
                      key={c.driver}
                      title={`${c.driver}: ${c.n} (${c.pct.toFixed(1)}%)`}
                      style={{
                        width: `${c.pct}%`,
                        backgroundColor: DRIVER_STYLE[c.driver].hex,
                      }}
                      className="h-full transition-all"
                    />
                  ) : null
                )}
              </div>
              <div className="mt-3 grid grid-cols-2 gap-2 text-xs sm:grid-cols-4">
                {panel.data.counts.map((c) => (
                  <div
                    key={c.driver}
                    className="rounded-lg border border-slate-800/80 bg-slate-900/70 px-2.5 py-1.5"
                  >
                    <div className={`truncate text-[10px] font-semibold ${DRIVER_STYLE[c.driver].text}`}>
                      {DRIVER_STYLE[c.driver].short}
                    </div>
                    <div className="mt-0.5 font-mono text-xs font-bold text-white">
                      {c.n}{' '}
                      <span className="font-normal text-slate-400">({c.pct.toFixed(1)}%)</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>

        {/* Anchor for smooth jumping directly to table controls */}
        <div id="bipex-driver-table" className="scroll-mt-24">
          {/* View Mode Tabs: AF <= 10^-3 | AF <= 10^-4 | Official 14 BipEx Browser */}
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="inline-flex flex-wrap rounded-xl border border-slate-700/80 bg-slate-950 p-1">
              <button
                type="button"
                onClick={() => setViewTab('af001')}
                className={`rounded-lg px-3.5 py-2 text-xs font-bold transition ${
                  viewTab === 'af001'
                    ? 'bg-sky-500 text-slate-950'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                Primary AF ≤ 10⁻³ ({discoveries.length} hits)
              </button>
              <button
                type="button"
                onClick={() => setViewTab('af0001')}
                className={`rounded-lg px-3.5 py-2 text-xs font-bold transition ${
                  viewTab === 'af0001'
                    ? 'bg-amber-400 text-slate-950'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                Ultra-Rare AF ≤ 10⁻⁴ ({discoveriesAf0001.length} hits)
              </button>
              <button
                type="button"
                onClick={() => setViewTab('portal14')}
                className={`rounded-lg px-3.5 py-2 text-xs font-bold transition ${
                  viewTab === 'portal14'
                    ? 'bg-emerald-400 text-slate-950'
                    : 'text-slate-300 hover:text-white'
                }`}
              >
                Official 14 BipEx Browser Hits
              </button>
            </div>

            <a
              href="https://bipex.broadinstitute.org/results"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-300 hover:text-sky-200"
            >
              Open bipex.broadinstitute.org/results
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>

          {viewTab === 'portal14' ? (
            /* Official 14 BipEx Browser Genes Comparison Table */
            <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-950/90 shadow-xl">
              <div className="border-b border-slate-800 bg-slate-900/60 px-4 py-3 text-xs text-slate-300">
                Cross-reference of all <strong className="text-white">14 exome-wide significant genes</strong> (
                <span className="font-mono">p &lt; 2.5×10⁻⁶</span>) on{' '}
                <span className="font-mono text-sky-300">bipex.broadinstitute.org/results</span> against our
                LD-pruned Bayesian Beta-Binomial model (<strong className="text-emerald-300">9 / 14</strong> reach{' '}
                <span className="font-mono">log₁₀(BF_joint) ≥ 2</span> across primary &amp; ultra-rare thresholds;{' '}
                <strong className="text-sky-300">2 more</strong> show sub-threshold support at AF ≤ 10⁻⁴).
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 bg-slate-900/40 text-[11px] text-slate-400">
                      <th className="px-4 py-3">Gene</th>
                      <th className="px-3 py-3 text-right">BipEx min p</th>
                      <th className="px-3 py-3 text-right">BipEx PTV p</th>
                      <th className="px-3 py-3 text-right">BipEx Mis p</th>
                      <th className="px-3 py-3 text-right">log₁₀BF (AF ≤ 10⁻³)</th>
                      <th className="px-3 py-3 text-right">log₁₀BF (AF ≤ 10⁻⁴)</th>
                      <th className="px-3 py-3">4-Axis Driver Profile</th>
                      <th className="px-4 py-3 text-right">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70">
                    {portal14.map((r) => {
                      const st = DRIVER_STYLE[r.primary_driver];
                      return (
                        <tr key={r.gene} className="hover:bg-slate-900/50">
                          <td className="px-4 py-3 font-mono text-sm font-extrabold text-white">{r.gene}</td>
                          <td className="px-3 py-3 text-right font-mono text-slate-200">{fmtP(r.portal_min_p)}</td>
                          <td className="px-3 py-3 text-right font-mono text-slate-400">{fmtP(r.portal_ptv_p)}</td>
                          <td className="px-3 py-3 text-right font-mono text-slate-400">{fmtP(r.portal_mis_p)}</td>
                          <td
                            className={`px-3 py-3 text-right font-mono font-bold ${
                              r.bf_joint_af001 >= 2.0 ? 'text-emerald-300' : 'text-slate-400'
                            }`}
                          >
                            {r.bf_joint_af001 >= 0 ? '+' : ''}
                            {r.bf_joint_af001.toFixed(2)}
                          </td>
                          <td
                            className={`px-3 py-3 text-right font-mono font-bold ${
                              (r.bf_joint_af0001 ?? -9) >= 2.0 ? 'text-amber-300' : 'text-slate-400'
                            }`}
                          >
                            {r.bf_joint_af0001 !== null
                              ? `${r.bf_joint_af0001 >= 0 ? '+' : ''}${r.bf_joint_af0001.toFixed(2)}`
                              : 'NA'}
                          </td>
                          <td className="px-3 py-3">
                            <span
                              className={`inline-block rounded-md border px-2 py-0.5 text-[10px] font-bold ${st.border} ${st.bg} ${st.text}`}
                            >
                              {r.driver_profile}
                            </span>
                          </td>
                          <td className="px-4 py-3 text-right">
                            {r.recovered_bf2 ? (
                              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[10px] font-bold text-emerald-300">
                                <CheckCircle2 className="h-3 w-3" /> Recovered (log₁₀BF ≥ 2)
                              </span>
                            ) : (
                              <span className="inline-flex items-center gap-1 rounded-full bg-slate-800 px-2.5 py-0.5 text-[10px] font-semibold text-slate-400">
                                Attenuated under φ_c
                              </span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <>
              {/* Filter Controls */}
              <div className="mb-4 space-y-3 rounded-2xl border border-slate-800 bg-slate-950/85 p-4">
                {/* Row 1: Explicit Scope Filter (mutually clear!) */}
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="mr-1 inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-400">
                      <Sparkles className="h-3.5 w-3.5 text-sky-400" /> Subset:
                    </span>
                    <button
                      type="button"
                      onClick={() => setScopeFilter('all')}
                      className={`rounded-lg border px-3 py-1.5 text-xs font-bold transition ${
                        scopeFilter === 'all'
                          ? 'border-white/50 bg-white/15 text-white'
                          : 'border-slate-700 bg-slate-900 text-slate-300 hover:text-white'
                      }`}
                    >
                      All ({scopeCounts.all})
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setScopeFilter((prev) => (prev === 'new_risk' ? 'all' : 'new_risk'))
                      }
                      className={`rounded-lg border px-3 py-1.5 text-xs font-bold transition ${
                        scopeFilter === 'new_risk'
                          ? 'border-sky-400 bg-sky-500/25 text-sky-100 shadow'
                          : 'border-sky-500/40 bg-sky-500/10 text-sky-300 hover:bg-sky-500/20'
                      }`}
                    >
                      ★ New Beyond BipEx Browser ({scopeCounts.newRisk})
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setScopeFilter((prev) => (prev === 'all_risk' ? 'all' : 'all_risk'))
                      }
                      className={`rounded-lg border px-3 py-1.5 text-xs font-bold transition ${
                        scopeFilter === 'all_risk'
                          ? 'border-emerald-400 bg-emerald-500/20 text-emerald-200'
                          : 'border-slate-700 bg-slate-900 text-slate-300 hover:text-white'
                      }`}
                    >
                      ✓ All Positive Risk ({scopeCounts.allRisk})
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setScopeFilter((prev) => (prev === 'ctrl_neg' ? 'all' : 'ctrl_neg'))
                      }
                      className={`rounded-lg border px-3 py-1.5 text-xs font-bold transition ${
                        scopeFilter === 'ctrl_neg'
                          ? 'border-rose-400 bg-rose-500/20 text-rose-200'
                          : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-white'
                      }`}
                    >
                      Control-Enriched (−) ({scopeCounts.ctrlNeg})
                    </button>
                    <button
                      type="button"
                      onClick={() => setMultiOnly((v) => !v)}
                      className={`rounded-lg border px-3 py-1.5 text-xs font-bold transition ${
                        multiOnly
                          ? 'border-purple-400 bg-purple-500/20 text-purple-200'
                          : 'border-slate-700 bg-slate-900 text-slate-300 hover:text-white'
                      }`}
                    >
                      Multi-Axis Synergy (2+)
                    </button>
                  </div>

                  <div className="relative w-full lg:w-64">
                    <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
                    <input
                      type="text"
                      value={query}
                      onChange={(e) => setQuery(e.target.value)}
                      placeholder="Search gene, biology, driver..."
                      className="w-full rounded-lg border border-slate-700 bg-slate-900 py-1.5 pl-9 pr-3 text-xs text-white placeholder-slate-500 focus:border-sky-400 focus:outline-none"
                    />
                  </div>
                </div>

                {/* Row 2: Primary Driver Pills */}
                <div className="flex flex-wrap items-center gap-2 border-t border-slate-800/80 pt-3">
                  <span className="mr-1 inline-flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-400">
                    <Filter className="h-3.5 w-3.5" /> Primary Driver:
                  </span>
                  <button
                    type="button"
                    onClick={() => setDriverFilter('ALL')}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-bold transition ${
                      driverFilter === 'ALL'
                        ? 'border-white/50 bg-white/15 text-white'
                        : 'border-slate-700 bg-slate-900 text-slate-400 hover:text-white'
                    }`}
                  >
                    All Drivers ({driverCounts.ALL})
                  </button>
                  {ALL_DRIVERS.map((drv) => {
                    const st = DRIVER_STYLE[drv];
                    const active = driverFilter === drv;
                    return (
                      <button
                        key={drv}
                        type="button"
                        onClick={() => setDriverFilter(active ? 'ALL' : drv)}
                        className={`rounded-lg border px-3 py-1.5 text-xs font-bold transition ${
                          active
                            ? `${st.border} ${st.bg} ${st.text} shadow`
                            : 'border-slate-700 bg-slate-900 text-slate-300 hover:border-slate-500 hover:text-white'
                        }`}
                      >
                        <span
                          className="mr-1.5 inline-block h-2 w-2 rounded-full"
                          style={{ backgroundColor: st.hex }}
                        />
                        {drv} ({driverCounts[drv] || 0})
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Interactive 4-Axis Table */}
              <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-950/90 shadow-xl">
                {/* Live Status Bar */}
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/75 px-4 py-2.5 text-xs">
                  <div className="flex flex-wrap items-center gap-2 text-slate-300">
                    <span>
                      Showing <strong className="font-mono text-white">{rows.length}</strong> of{' '}
                      <strong className="font-mono text-slate-200">{activeRowsSource.length}</strong>{' '}
                      discoveries ({viewTab === 'af001' ? 'AF ≤ 10⁻³' : 'AF ≤ 10⁻⁴'})
                    </span>
                    <span className="rounded-md bg-sky-500/15 px-2 py-0.5 font-semibold text-sky-300">
                      {scopeLabelMap[scopeFilter]}
                    </span>
                    {driverFilter !== 'ALL' && (
                      <span className="rounded-md bg-amber-400/15 px-2 py-0.5 font-semibold text-amber-300">
                        {driverFilter}
                      </span>
                    )}
                  </div>
                  {hasActiveFilter && (
                    <button
                      type="button"
                      onClick={resetAllFilters}
                      className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-800 px-2.5 py-1 text-[11px] font-bold text-slate-200 hover:border-slate-500 hover:text-white"
                    >
                      <RotateCcw className="h-3 w-3" /> Reset Filters
                    </button>
                  )}
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-800 bg-slate-900/50 text-[11px] text-slate-400">
                        <th className="px-4 py-3">Gene &amp; Portal Status</th>
                        <th className="px-3 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => toggleSort('bf_joint')}
                            className="inline-flex items-center gap-1 font-bold hover:text-white"
                          >
                            log₁₀BF_joint <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </th>
                        <th className="px-3 py-3">Primary Driver(s)</th>
                        <th className="px-3 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => toggleSort('bf_intercept')}
                            className="inline-flex items-center gap-1 text-sky-300 hover:text-sky-200"
                          >
                            log₁₀BF_α <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </th>
                        <th className="px-3 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => toggleSort('bf_lof')}
                            className="inline-flex items-center gap-1 text-rose-300 hover:text-rose-200"
                          >
                            log₁₀M1 <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </th>
                        <th className="px-3 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => toggleSort('bf_am')}
                            className="inline-flex items-center gap-1 text-amber-300 hover:text-amber-200"
                          >
                            log₁₀M2 <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </th>
                        <th className="px-3 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => toggleSort('bf_con')}
                            className="inline-flex items-center gap-1 text-purple-300 hover:text-purple-200"
                          >
                            log₁₀M3 <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </th>
                        <th className="px-3 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => toggleSort('portal_min_p')}
                            className="inline-flex items-center gap-1 hover:text-white"
                          >
                            BipEx p_min <ArrowUpDown className="h-3 w-3" />
                          </button>
                        </th>
                        <th className="px-3 py-3 text-right">log₁₀BF (10⁻⁴)</th>
                        <th className="w-8 px-2 py-3" />
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/70">
                      {rows.map((r) => {
                        const rk = `${r.gene}__${r.af_tag}`;
                        const isExp = expandedKey === rk;
                        const st = DRIVER_STYLE[r.primary_driver];
                        const isNeg = r.qc_flag !== 'Clean Germline Risk';
                        return (
                          <React.Fragment key={rk}>
                            <tr
                              onClick={() => setExpandedKey(isExp ? null : rk)}
                              className={`cursor-pointer transition ${
                                isExp ? 'bg-slate-900/90' : 'hover:bg-slate-900/45'
                              }`}
                            >
                              <td className="px-4 py-3">
                                <div className="flex flex-wrap items-center gap-1.5">
                                  <span className="font-mono text-sm font-extrabold text-white">
                                    {r.gene}
                                  </span>
                                  {r.missed_portal && !isNeg && (
                                    <span className="rounded bg-sky-500/20 px-1.5 py-0.5 text-[10px] font-bold text-sky-300">
                                      NEW
                                    </span>
                                  )}
                                  {!r.missed_portal && (
                                    <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-300">
                                      BipEx Sig
                                    </span>
                                  )}
                                  {isNeg && (
                                    <span className="inline-flex items-center gap-0.5 rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] font-bold text-rose-300">
                                      <AlertTriangle className="h-2.5 w-2.5" /> Ctrl (−)
                                    </span>
                                  )}
                                </div>
                              </td>
                              <td className="px-3 py-3 text-right font-mono text-sm font-extrabold text-emerald-300">
                                +{r.bf_joint.toFixed(2)}
                              </td>
                              <td className="px-3 py-3">
                                <span
                                  className={`inline-block rounded-md border px-2 py-0.5 text-[10px] font-bold ${st.border} ${st.bg} ${st.text}`}
                                >
                                  {r.driver_profile}
                                </span>
                              </td>
                              <td
                                className={`px-3 py-3 text-right font-mono ${
                                  r.bf_intercept >= 1.0 ? 'font-bold text-sky-300' : 'text-slate-400'
                                }`}
                              >
                                {r.bf_intercept >= 0 ? '+' : ''}
                                {r.bf_intercept.toFixed(2)}
                              </td>
                              <td
                                className={`px-3 py-3 text-right font-mono ${
                                  r.bf_lof >= 1.0 ? 'font-bold text-rose-300' : 'text-slate-400'
                                }`}
                              >
                                {r.bf_lof >= 0 ? '+' : ''}
                                {r.bf_lof.toFixed(2)}
                              </td>
                              <td
                                className={`px-3 py-3 text-right font-mono ${
                                  r.bf_am >= 1.0 ? 'font-bold text-amber-300' : 'text-slate-400'
                                }`}
                              >
                                {r.bf_am >= 0 ? '+' : ''}
                                {r.bf_am.toFixed(2)}
                              </td>
                              <td
                                className={`px-3 py-3 text-right font-mono ${
                                  r.bf_con >= 1.0 ? 'font-bold text-purple-300' : 'text-slate-400'
                                }`}
                              >
                                {r.bf_con >= 0 ? '+' : ''}
                                {r.bf_con.toFixed(2)}
                              </td>
                              <td className="px-3 py-3 text-right font-mono text-slate-300">
                                {fmtP(r.portal_min_p)}
                              </td>
                              <td className="px-3 py-3 text-right font-mono text-slate-300">
                                {r.bf_joint_af0001 !== null
                                  ? `${r.bf_joint_af0001 >= 0 ? '+' : ''}${r.bf_joint_af0001.toFixed(2)}`
                                  : 'NA'}
                              </td>
                              <td className="px-2 py-3 text-slate-500">
                                {isExp ? (
                                  <ChevronUp className="h-4 w-4 text-sky-400" />
                                ) : (
                                  <ChevronDown className="h-4 w-4" />
                                )}
                              </td>
                            </tr>
                            {isExp && (
                              <tr className="bg-slate-900/75">
                                <td colSpan={10} className="px-5 py-4">
                                  <div className="grid gap-4 lg:grid-cols-12">
                                    <div className="lg:col-span-6">
                                      <div className="text-[11px] font-bold uppercase tracking-wider text-sky-300">
                                        Biological Mechanism &amp; BipEx Browser Comparison
                                      </div>
                                      <p className="mt-1.5 text-xs leading-relaxed text-slate-200">
                                        {r.bio_note ||
                                          'LD-pruned Bipolar exome coding discovery passing log₁₀(BF_joint) ≥ 2.0.'}
                                      </p>
                                      <div className="mt-3 flex flex-wrap gap-3 font-mono text-[11px] text-slate-400">
                                        <span>
                                          Variants: <strong className="text-slate-200">{r.n_variants}</strong> (
                                          {r.n_plof} pLoF)
                                        </span>
                                        <span>
                                          BipEx PTV p:{' '}
                                          <strong className="text-slate-200">{fmtP(r.portal_ptv_p)}</strong>
                                        </span>
                                        <span>
                                          BipEx Mis p:{' '}
                                          <strong className="text-slate-200">{fmtP(r.portal_mis_p)}</strong>
                                        </span>
                                        <span>
                                          Freq −log₁₀p:{' '}
                                          <strong className="text-rose-300">{r.nl10_freq_pre.toFixed(2)}</strong>
                                        </span>
                                      </div>
                                    </div>

                                    <div className="lg:col-span-3">
                                      <div className="text-[11px] font-bold uppercase tracking-wider text-amber-300">
                                        Signed MAP Parameters
                                      </div>
                                      <div className="mt-1.5 space-y-1 font-mono text-[11px]">
                                        <div className="flex justify-between">
                                          <span className="text-sky-300">α̂ (Intercept):</span>
                                          <span className="font-bold text-white">
                                            {r.alpha_map >= 0 ? '+' : ''}
                                            {r.alpha_map.toFixed(3)}
                                          </span>
                                        </div>
                                        <div className="flex justify-between">
                                          <span className="text-rose-300">β̂_LoF:</span>
                                          <span className="font-bold text-white">
                                            {r.beta_plof_map >= 0 ? '+' : ''}
                                            {r.beta_plof_map.toFixed(3)}
                                          </span>
                                        </div>
                                        <div className="flex justify-between">
                                          <span className="text-amber-300">β̂_AM:</span>
                                          <span className="font-bold text-white">
                                            {r.beta_am_map >= 0 ? '+' : ''}
                                            {r.beta_am_map.toFixed(3)}
                                          </span>
                                        </div>
                                        <div className="flex justify-between">
                                          <span className="text-purple-300">β̂_con:</span>
                                          <span className="font-bold text-white">
                                            {r.beta_con_map >= 0 ? '+' : ''}
                                            {r.beta_con_map.toFixed(3)}
                                          </span>
                                        </div>
                                      </div>
                                    </div>

                                    <div className="lg:col-span-3">
                                      <div className="text-[11px] font-bold uppercase tracking-wider text-purple-300">
                                        Joint Multi-Slope log₁₀(BF) (M4–M7)
                                      </div>
                                      <div className="mt-1.5 space-y-1 font-mono text-[11px]">
                                        <div className="flex justify-between">
                                          <span className="text-slate-400">log₁₀ M4 (LoF+Con):</span>
                                          <span className="text-slate-200">{r.bf_m4.toFixed(2)}</span>
                                        </div>
                                        <div className="flex justify-between">
                                          <span className="text-slate-400">log₁₀ M5 (AM+LoF):</span>
                                          <span className="text-slate-200">{r.bf_m5.toFixed(2)}</span>
                                        </div>
                                        <div className="flex justify-between">
                                          <span className="text-slate-400">log₁₀ M6 (AM+Con):</span>
                                          <span className="text-slate-200">{r.bf_m6.toFixed(2)}</span>
                                        </div>
                                        <div className="flex justify-between">
                                          <span className="text-slate-400">log₁₀ M7 (All 3):</span>
                                          <span className="text-slate-200">{r.bf_m7.toFixed(2)}</span>
                                        </div>
                                      </div>
                                    </div>
                                  </div>
                                </td>
                              </tr>
                            )}
                          </React.Fragment>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                {rows.length === 0 && (
                  <div className="py-10 text-center text-xs text-slate-400">
                    No BipEx discoveries match the current filters.{' '}
                    <button
                      type="button"
                      onClick={resetAllFilters}
                      className="font-bold text-sky-300 underline hover:text-sky-200"
                    >
                      Reset all filters
                    </button>
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </section>
  );
};
