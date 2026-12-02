import React from 'react';
import { FileText, Download, ExternalLink, ShieldAlert, CheckCircle2 } from 'lucide-react';
import { CalibrationData } from '../types';
import { MathTex } from './MathTex';

interface MethodologyPdfSectionProps {
  calibration: CalibrationData | null;
}

export const MethodologyPdfSection: React.FC<MethodologyPdfSectionProps> = ({ calibration }) => {
  return (
    <section id="methodology" className="scroll-mt-20 border-t border-slate-800/80 py-14">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="mb-8 flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
          <div>
            <div className="mb-2 inline-flex items-center gap-2 rounded-full border border-purple-400/30 bg-purple-500/10 px-3 py-1 text-xs font-semibold uppercase tracking-wider text-purple-300">
              <FileText className="h-3.5 w-3.5" />
              Research Article Manuscript · bioRxiv (BIORXIV/2026/770872)
            </div>
            <h2 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
              Pseudocount-Free Beta-Binomial Model, BipEx v2 Comparison &amp; 12-Page Manuscript PDF
            </h2>
            <p className="mt-1.5 max-w-3xl text-sm text-slate-400">
              Full research article manuscript by Manuel A. Rivas (Stanford University) presenting our Bayesian
              Beta-Binomial meta-regression framework, head-to-head comparison with all 14{' '}
              <span className="font-mono text-slate-300">bipex.broadinstitute.org</span> genes, five publication
              vector figures, biological and pharmacological synthesis, and AI-agent / Neon model workflow disclosure.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <a
              href="./docs/bipex_bayesian_metaregression_manuscript.pdf"
              download="bipex_bayesian_metaregression_manuscript.pdf"
              className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-4 py-2.5 text-xs font-bold text-slate-950 transition hover:bg-sky-400"
            >
              <Download className="h-4 w-4" />
              Download Manuscript PDF (12 pages)
            </a>
            <a
              href="./docs/bipex_bayesian_metaregression_manuscript.pdf"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2.5 text-xs font-bold text-slate-200 transition hover:border-slate-500 hover:text-white"
            >
              <ExternalLink className="h-4 w-4" />
              Open Fullscreen PDF
            </a>
          </div>
        </div>

        {/* Mathematical Formulation Cards (KaTeX) */}
        <div className="mb-8 grid gap-5 lg:grid-cols-2">
          <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-5">
            <div className="text-xs font-bold uppercase tracking-wider text-emerald-400">
              1 · Pseudocount-Free Beta-Binomial Likelihood on BipEx v2 Counts
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Exact discrete case/control allele counts <MathTex tex="(y_i, c_i)" /> without Firth or Jeffreys (+0.5) penalization:
            </p>
            <MathTex
              display
              tex="y_i \mid m_i \;\sim\; \mathrm{BetaBinomial}\!\left(m_i,\; \mathrm{logit}^{-1}(\eta_{0,s(i)} + \theta_i),\; \phi_c\right)"
            />
            <p className="text-xs leading-relaxed text-slate-400">
              Singletons (<MathTex tex="m_i = 1" />) reduce identically to exact Bernoulli trials independent of{' '}
              <MathTex tex="\phi_c" />; multi-carrier overdispersion (<MathTex tex="\hat{\phi}_c = 18.72" />,{' '}
              <MathTex tex="\hat{\rho}_c = 0.0507" />) absorbs sub-cohort allele clustering.
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-5">
            <div className="text-xs font-bold uppercase tracking-wider text-sky-400">
              2 · 646 Discrete Multi-Biobank Exposure Strata &amp; Greedy |r| ≤ 0.05 Pruning
            </div>
            <p className="mt-1 text-xs text-slate-400">
              Calibrates variable cohort haplotype coverage <MathTex tex="(\mathrm{AN}_{1,i}, \mathrm{AN}_{0,i})" /> across BipEx sequencing centers:
            </p>
            <MathTex
              display
              tex="\eta_{0,s(i)} \;=\; \ln\!\left(\frac{\mathrm{AN}_{1,i}}{\mathrm{AN}_{0,i}}\right) + d_0 + d_{\mathrm{strat}(i)}, \qquad d_{\mathrm{strat}} \sim \mathcal{N}(0, \kappa^{-1})"
            />
            <p className="text-xs leading-relaxed text-slate-400">
              With <MathTex tex="\kappa = 25" /> ridge shrinkage + bulk score centering{' '}
              <MathTex tex="\sum_i (y_i - m_i \mu_{0,i}) = 0" />, after ephemerally pruning 71,178 coupled coding
              variants (<MathTex tex="|r| > 0.05" />, 0 B LD matrices retained locally).
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-5">
            <div className="text-xs font-bold uppercase tracking-wider text-purple-400">
              3 · Exact Laplace Marginal Likelihoods &amp; Omnibus log₁₀(BF_joint)
            </div>
            <MathTex
              display
              tex="\ln p(\mathbf{D}_g \mid m, \sigma) = \mathcal{L}_g(\hat{\bm{\vartheta}}) - \tfrac{1}{2}\hat{\bm{\vartheta}}^\top\bm{\Sigma}_0^{-1}\hat{\bm{\vartheta}} - \tfrac{1}{2}\ln\det(\bm{\Sigma}_0\mathbf{H})"
            />
            <MathTex
              display
              tex="\mathrm{BF}_{\mathrm{joint}} = \frac{1}{3}\,\mathrm{BF}_{\mathrm{intercept}} + \frac{1}{3}\,\mathrm{BF}_{\beta\text{-only}} + \frac{1}{3}\,\mathrm{BF}_{\mathrm{full}}"
            />
            <p className="text-xs leading-relaxed text-slate-400">
              All discovery metrics are reported as base-10 log Bayes factors{' '}
              <MathTex tex="\log_{10}\mathrm{BF}_{\mathrm{joint}}" /> (<MathTex tex="\log_{10}\mathrm{BF} \ge 2.0 \iff \mathrm{BF} \ge 100" />).
            </p>
          </div>

          <div className="rounded-2xl border border-slate-800 bg-slate-950/90 p-5">
            <div className="text-xs font-bold uppercase tracking-wider text-amber-300">
              4 · Four-Axis Atomic Driver Decomposition
            </div>
            <MathTex
              display
              tex="\mathbf{b}_g = \Big(\;\textcolor{#38bdf8}{\log_{10}\mathrm{BF}_\alpha},\;\; \textcolor{#fb7185}{\log_{10}\mathrm{BF}_{M_1}},\;\; \textcolor{#facc15}{\log_{10}\mathrm{BF}_{M_2}},\;\; \textcolor{#c084fc}{\log_{10}\mathrm{BF}_{M_3}}\;\Big)"
            />
            <p className="text-xs leading-relaxed text-slate-400">
              Primary driver = <MathTex tex="\arg\max_k b_{g,k}" />; axes with <MathTex tex="b_{g,k} \ge 1.0" /> or
              multi-slope gain <MathTex tex="\ge +0.50" /> are flagged as co-drivers. Sign of the primary MAP
              parameter separates positive Bipolar risk (<MathTex tex=">0" />) from control-enriched loci (<MathTex tex="<0" />).
            </p>
          </div>
        </div>

        {/* Calibration & IGLL5 Audit Tables */}
        {calibration && (
          <div className="mb-8 grid gap-5 lg:grid-cols-12">
            <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-950/90 lg:col-span-8">
              <div className="flex items-center justify-between border-b border-slate-800 bg-slate-900/50 px-4 py-3">
                <span className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-emerald-300">
                  <CheckCircle2 className="h-4 w-4" />
                  BipEx v2 Exome Calibration (64,435 Cases vs. 168,101 Controls · 0 Surviving Giants)
                </span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-[11px] text-slate-400">
                      <th className="px-3 py-2.5">AF Threshold</th>
                      <th className="px-3 py-2.5 text-right">Pruned Sites</th>
                      <th className="px-3 py-2.5 text-right">AN Strata</th>
                      <th className="px-3 py-2.5 text-right">φ_c / ρ_c</th>
                      <th className="px-3 py-2.5 text-right">Freq FP</th>
                      <th className="px-3 py-2.5 text-right">TTN Freq → log₁₀BF</th>
                      <th className="px-3 py-2.5 text-right">Giants</th>
                      <th className="px-3 py-2.5 text-right">log₁₀BF ≥ 2/3/4</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/70 font-mono">
                    {calibration.cohorts.map((c) => (
                      <tr key={c.af_tag} className="hover:bg-slate-900/40">
                        <td className="px-3 py-2.5 font-bold text-white">
                          {c.af_label}{' '}
                          <span className="font-sans text-[10px] font-normal text-slate-500">
                            ({c.af_tag === 'af001' ? 'Primary' : 'Sensitivity'})
                          </span>
                        </td>
                        <td className="px-3 py-2.5 text-right text-slate-300">
                          {c.n_variants_post_ld.toLocaleString()}
                        </td>
                        <td className="px-3 py-2.5 text-right text-sky-300">{c.n_an_strata}</td>
                        <td className="px-3 py-2.5 text-right text-slate-300">
                          {c.phi_c.toFixed(2)} / {c.rho_c.toFixed(4)}
                        </td>
                        <td className="px-3 py-2.5 text-right text-rose-300">
                          {c.freq_sig_pre.toLocaleString()}
                        </td>
                        <td className="px-3 py-2.5 text-right">
                          <span className="text-rose-300">{c.ttn_orig.toFixed(1)}</span> →{' '}
                          <span className="text-emerald-300">{c.ttn_bf.toFixed(2)}</span>
                        </td>
                        <td className="px-3 py-2.5 text-right">
                          <span className="text-rose-400">{c.giants_orig}</span> →{' '}
                          <strong className="text-emerald-400">{c.giants_bf}</strong>
                        </td>
                        <td className="px-3 py-2.5 text-right font-bold text-emerald-300">
                          {c.bf2} / {c.bf3} / {c.bf4}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* IGLL5 Audit */}
            <div className="overflow-hidden rounded-2xl border border-rose-500/30 bg-slate-950/90 lg:col-span-4">
              <div className="border-b border-rose-500/20 bg-rose-500/10 px-4 py-3">
                <span className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-rose-300">
                  <ShieldAlert className="h-4 w-4" />
                  Excluded Locus Audit: IGLL5 (chr22q11.22)
                </span>
              </div>
              <div className="p-3.5 text-xs text-slate-300">
                <p className="mb-3 leading-relaxed text-slate-400">
                  Explicitly excluded for B-cell AID somatic hypermutation &amp; &gt;99%{' '}
                  <code className="text-rose-200">IGLL1</code> paralog misalignment, matching our IBD &amp;
                  Epilepsy protocol. Audited independently on BipEx v2 (zero inflation):
                </p>
                <table className="w-full text-left font-mono text-[11px]">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-1">Cutoff</th>
                      <th className="py-1 text-right">Sites</th>
                      <th className="py-1 text-right">log₁₀BF_α</th>
                      <th className="py-1 text-right">log₁₀BF_β</th>
                      <th className="py-1 text-right">log₁₀BF_j</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {calibration.igll5_audit.map((r) => (
                      <tr key={r.af_tag}>
                        <td className="py-1.5 font-bold text-slate-200">
                          {r.af_tag === 'af001' ? 'AF ≤ 10⁻³' : 'AF ≤ 10⁻⁴'}
                        </td>
                        <td className="py-1.5 text-right text-slate-400">{r.n_variants}</td>
                        <td className="py-1.5 text-right text-slate-300">
                          {r.bf_intercept >= 0 ? '+' : ''}
                          {r.bf_intercept.toFixed(2)}
                        </td>
                        <td className="py-1.5 text-right text-slate-400">
                          {r.bf_beta >= 0 ? '+' : ''}
                          {r.bf_beta.toFixed(2)}
                        </td>
                        <td className="py-1.5 text-right font-bold text-emerald-300">
                          {r.bf_joint >= 0 ? '+' : ''}
                          {r.bf_joint.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* Embedded Manuscript PDF Preview */}
        <div className="overflow-hidden rounded-2xl border border-slate-800 bg-slate-950 shadow-2xl">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 bg-slate-900/70 px-4 py-3 text-xs">
            <span className="font-bold text-white">
              Embedded Research Article Manuscript PDF (bipex_bayesian_metaregression_manuscript.pdf · 12 pages)
            </span>
            <div className="flex items-center gap-4">
              <a
                href="https://github.com/marivascruz/bipex-bayesian-metaregression/blob/main/manuscript/bipex_bayesian_metaregression_manuscript.tex"
                target="_blank"
                rel="noreferrer"
                className="font-semibold text-purple-300 hover:underline"
              >
                View LaTeX Source (.tex)
              </a>
              <a
                href="./docs/bipex_bayesian_metaregression_manuscript.pdf"
                target="_blank"
                rel="noreferrer"
                className="font-semibold text-sky-300 hover:underline"
              >
                Open in New Tab
              </a>
            </div>
          </div>
          <object
            data="./docs/bipex_bayesian_metaregression_manuscript.pdf#view=FitH"
            type="application/pdf"
            className="h-[760px] w-full bg-slate-900"
          >
            <div className="flex h-full flex-col items-center justify-center gap-4 p-8 text-center">
              <FileText className="h-12 w-12 text-sky-400" />
              <div>
                <div className="text-base font-bold text-white">
                  Inline PDF Preview Unavailable in This Browser
                </div>
                <p className="mt-1 max-w-md text-xs text-slate-400">
                  Use the buttons below to open or download the compiled 12-page research article manuscript PDF.
                </p>
              </div>
              <a
                href="./docs/bipex_bayesian_metaregression_manuscript.pdf"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-2 rounded-xl bg-sky-500 px-5 py-2.5 text-xs font-bold text-slate-950 hover:bg-sky-400"
              >
                <Download className="h-4 w-4" />
                Open / Download Manuscript PDF (12 pp.)
              </a>
            </div>
          </object>
        </div>
      </div>
    </section>
  );
};
