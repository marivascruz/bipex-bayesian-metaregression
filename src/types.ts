export type PrimaryDriver =
  | 'Baseline Intercept'
  | 'Slope of pLoF'
  | 'Slope of AlphaMissense'
  | 'Slope of Constraint';

export type PrimaryKey = 'intercept' | 'lof' | 'am' | 'con';

export interface DiscoveryRow {
  af_tag: 'af001' | 'af0001';
  cohort: string;
  gene_id: string;
  gene: string;
  n_variants: number;
  n_plof: number;
  phi_gene: number;
  bf_joint: number;
  bf_joint_af0001: number | null;
  bf_intercept: number;
  bf_beta_bma: number;
  bf_lof: number;
  bf_am: number;
  bf_con: number;
  bf_m4: number;
  bf_m5: number;
  bf_m6: number;
  bf_m7: number;
  alpha_map: number;
  beta_plof_map: number;
  beta_am_map: number;
  beta_con_map: number;
  nl10_freq_pre: number;
  portal_min_p: number | null;
  portal_ptv_p: number | null;
  portal_mis_p: number | null;
  portal_ptv_mis_p: number | null;
  missed_portal: boolean;
  portal_badge: string;
  qc_flag: string;
  bio_note: string;
  primary_driver: PrimaryDriver;
  primary_key: PrimaryKey;
  driver_profile: string;
  active_axes: string[];
  is_multi_driver: boolean;
  direction: string;
  best_slope_model: string;
  best_slope_bf: number;
}

export interface Portal14Row {
  gene: string;
  portal_min_p: number;
  portal_ptv_p: number | null;
  portal_mis_p: number | null;
  bf_joint_af001: number;
  bf_joint_af0001: number | null;
  primary_driver: PrimaryDriver;
  driver_profile: string;
  recovered_bf2: boolean;
}

export interface CohortCalibration {
  af_tag: 'af001' | 'af0001';
  af_label: string;
  n_cases: number;
  n_controls: number;
  n_variants_pre_ld: number;
  n_variants_post_ld: number;
  n_an_strata: number;
  phi_c: number;
  rho_c: number;
  tau0: number;
  n_genes: number;
  freq_sig_pre: number;
  giants_orig: number;
  giants_bf: number;
  ttn_orig: number;
  ttn_bf: number;
  bf2: number;
  bf3: number;
  bf4: number;
}

export interface Igll5AuditRow {
  af_tag: string;
  n_variants: number;
  bf_intercept: number;
  bf_beta: number;
  bf_joint: number;
}

export interface CalibrationData {
  cohorts: CohortCalibration[];
  driver_counts: {
    all_af001: Record<PrimaryDriver, number>;
    clean_risk_af001: Record<PrimaryDriver, number>;
    novel_risk_af001: Record<PrimaryDriver, number>;
    total_hits: number;
    clean_risk_hits: number;
    novel_clean_risk_hits: number;
    established_recovered: number;
    portal_total_sig: number;
  };
  igll5_audit: Igll5AuditRow[];
}

export interface PathwayRow {
  db: string;
  term: string;
  k: number;
  K: number;
  fe: number;
  fe_vc: number;
  p: string;
  q: number;
  genes: string[];
}

export interface PathwayThresholdBucket {
  M: number;
  n_genes: number;
  n_mech_fdr05: number;
  mech: PathwayRow[];
  clin: PathwayRow[];
}

export type PathwaysData = Record<string, Record<'2' | '3' | '4', PathwayThresholdBucket>>;

// [gene, xp_plot, xp_raw, bfj, bfi, bfb, b_lof, b_am, b_con, n_var, is_giant, missed_portal]
export type ExomePointTuple = [
  string,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number
];

export interface CohortCloud {
  af_tag: 'af001' | 'af0001';
  n_genes: number;
  freq_sig_pre: number;
  freq_sig_post: number;
  bf2: number;
  bf3: number;
  bf4: number;
  giants_orig: number;
  giants_bf: number;
  ttn_orig: number;
  ttn_bf: number;
  pts: ExomePointTuple[];
}

export type ExomeCloudsData = Record<'af001' | 'af0001', CohortCloud>;

export interface VideoChapter {
  id: number;
  title: string;
  subtitle: string;
  start_sec: number;
  end_sec: number;
  start_label: string;
  end_label: string;
}

export interface VideoChaptersData {
  total_duration_sec: number;
  total_label: string;
  chapters: VideoChapter[];
}

export const DRIVER_STYLE: Record<
  PrimaryDriver,
  {
    short: string;
    symbol: string;
    hex: string;
    bg: string;
    border: string;
    text: string;
    bar: string;
  }
> = {
  'Baseline Intercept': {
    short: 'Baseline Intercept',
    symbol: 'α_g',
    hex: '#38bdf8',
    bg: 'bg-sky-500/15',
    border: 'border-sky-400/50',
    text: 'text-sky-300',
    bar: 'bg-sky-400',
  },
  'Slope of pLoF': {
    short: 'Slope of pLoF',
    symbol: 'β_LoF',
    hex: '#fb7185',
    bg: 'bg-rose-500/15',
    border: 'border-rose-400/50',
    text: 'text-rose-300',
    bar: 'bg-rose-400',
  },
  'Slope of AlphaMissense': {
    short: 'Slope of AM',
    symbol: 'β_AM',
    hex: '#facc15',
    bg: 'bg-amber-400/15',
    border: 'border-amber-400/50',
    text: 'text-amber-300',
    bar: 'bg-amber-400',
  },
  'Slope of Constraint': {
    short: 'Slope of Con',
    symbol: 'β_con',
    hex: '#c084fc',
    bg: 'bg-purple-500/15',
    border: 'border-purple-400/50',
    text: 'text-purple-300',
    bar: 'bg-purple-400',
  },
};

export function fmtP(p: number | null | undefined): string {
  if (p === null || p === undefined || Number.isNaN(p)) return 'NA';
  if (p === 0) return '< 1e-300';
  if (p < 1e-3) return p.toExponential(2);
  return p.toFixed(4);
}
