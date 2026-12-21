#!/usr/bin/env bash
# Reproduce every CPA result from the offline caches (no network). Run from the repository root.
# Thread counts that affect floating-point results are pinned in code (encoder and HGB: 4, MLP: 2).
# Expected time on a 40-core CPU machine with one GPU for the neural control: about 8 hours.
set -euo pipefail
export PYTHONPATH=src OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} TOKENIZERS_PARALLELISM=false
PY=${PY:-python}
J=${JOBS:-8}
run() {  # run <name> [options]: all five seeds
  local name=$1; shift
  for s in 0 1 2 3 4; do echo "$name|$*|$s"; done
}
{
run p1_main
run gold_main --entities gold --cache warm
# calibration x cache
run p1_warmcache_pooled --cache warm --calibration pooled
run p1_warmcache_fold --cache warm
run p1_calib_pooled --calibration pooled
run p1_calib_pooled_fitprior --calibration pooled_fitprior
run p1_calib_slice --calibration slice
run gold_calib_pooled --entities gold --cache warm --calibration pooled
run gold_calib_pooled_fitprior --entities gold --cache warm --calibration pooled_fitprior
run gold_calib_slice --entities gold --cache warm --calibration slice
run gold_gen_G0_pooled --entities gold --cache warm --generator G0 --calibration pooled
run gold_recovery_pooled --entities gold --cache warm --generator recovery --calibration pooled
# snapshot and cache policy
run p1_snapshot_june_records --cache warm --links prediction --subject-columns predicted
run p1_snapshot_warm_policy_2026 --record-mode warm_policy
run p1_snapshot_fresh_2026 --record-mode fresh
# generator ladder (G1 = enriched = main, G4 = recovery) and leave-one-matcher-out
for e in p1 gold; do
  a=""; [ $e = gold ] && a="--entities gold --cache warm"
  run ${e}_gen_G0 $a --generator G0
  run ${e}_gen_G2 $a --generator G2
  run ${e}_gen_G3 $a --generator G3
  run ${e}_recovery $a --generator recovery
  for m in label qualifier rich_literal; do run ${e}_gen_recovery-$m $a --generator recovery-$m; done
  # header ablation: header text removed from every ranker input
  run ${e}_headers_blank $a --headers blank
  # scorer controls
  run ${e}_mlp_enriched $a --scorer mlp
  run ${e}_mlp_recovery $a --scorer mlp --generator recovery
done
} | while IFS='|' read -r name args seed; do
  out=experiments/cpa/runs/$name; mkdir -p $out
  [ -f $out/scores_s$seed.json.gz ] || echo "$PY scripts/cpa/run_cpa.py $args --seeds $seed --out $out > $out/log_s$seed.txt 2>&1"
done | xargs -d '\n' -P $J -I{} bash -c "{}"

# neural cross-encoder control (GPU)
for e in p1 gold; do
  a=""; [ $e = gold ] && a="--entities gold --cache warm"
  for g in enriched recovery; do
    for s in 0 1 2 3 4; do
      out=experiments/cpa/runs/${e}_neural_$g; mkdir -p $out
      [ -f $out/scores_s$s.json.gz ] || $PY scripts/cpa/run_cpa.py $a --scorer neural --generator $g --seeds $s --out $out > $out/log_s$s.txt 2>&1
    done
  done
done

# generator ladder without retraining
for e in pred gold; do
  $PY scripts/cpa/frozen_generator.py --entities $e --start G1 --stages G2 G3 G4
  $PY scripts/cpa/frozen_generator.py --entities $e --start G0 --stages G1 G2 G3 G4
done

# analyses
$PY scripts/cpa/coverage_ladder.py
$PY scripts/cpa/linking_diagnostics.py
for r in p1_main p1_recovery gold_main gold_recovery gold_gen_G0; do $PY scripts/cpa/error_ledger.py $r D2@own --per-relation; done
$PY scripts/cpa/decision_audit.py p1_main
$PY scripts/cpa/tfood_eval.py
for ds in hardtables wikidatatables; do for p in valid_to_test cv; do for h in verbatim blank; do
  $PY scripts/cpa/semtab_cpa.py --dataset $ds --protocol $p --headers $h --out experiments/semtab/cpa
  $PY scripts/flint_cta_ranker.py --dataset $ds --protocol $p --headers $h --out experiments/semtab/cta/${ds}_${p}_${h}.json
done; done
  # diagnostic: training-frequency prior feature held constant
  $PY scripts/flint_cta_ranker.py --dataset $ds --protocol valid_to_test --headers verbatim --prior off --seeds 0 \
    --out experiments/semtab/cta_diagnostic/${ds}_valid_to_test_verbatim_prior_off.json
done
$PY scripts/cpa/semtab_official.py   # official SemTab CPA scorer on the submission files
# column types on 250WT (5-fold CV), verbatim and blank headers
for h in verbatim blank; do $PY scripts/flint_cta_ranker.py --dataset 250wt --protocol cv --headers $h --out experiments/cta/250wt_cv_$h.json; done
# warm offline timings (run on an otherwise idle machine)
for k in 0 1 2; do $PY scripts/cpa/profile_pipeline.py --out experiments/cpa/analysis/runtime_r$k.json; done

# evaluation, paired comparisons, tables, figures
ls experiments/cpa/runs | xargs -P $J -I{} $PY scripts/cpa/evaluate_runs.py {} > /dev/null
$PY scripts/cpa/check_counts.py
$PY scripts/cpa/baselines_common_metric.py p1_main
$PY scripts/cpa/structure_audit.py --runs p1_main gold_main
$PY scripts/cpa/make_tables.py --no-eval --list-pairs | sed -n 's/^PAIR //p' \
  | awk '{k=$1" "$2; if(!(k in L)){o[++n]=k; L[k]=k}; for(i=3;i<=NF;i++) if(index(" "L[k]" "," "$i" ")==0) L[k]=L[k]" "$i}
         END{for(i=1;i<=n;i++) print L[o[i]]}' \
  | xargs -P $J -L 1 $PY scripts/cpa/compare_runs.py > /dev/null
$PY scripts/cpa/make_tables.py --no-eval
$PY scripts/cpa/make_figures.py
