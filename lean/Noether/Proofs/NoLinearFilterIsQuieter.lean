import Noether
import Noether.Generated.NoLinearFilterIsQuieter

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: no_linear_filter_is_quieter_never_positive stmt-hash=99319b879993
theorem no_linear_filter_is_quieter_never_positive (weights0 : ℝ) (weights1 : ℝ) (variance0 : ℝ) (variance1 : ℝ) (target0 : ℝ) (target1 : ℝ) (hyp0 : variance0 > (0 : ℝ)) (hyp1 : variance1 > (0 : ℝ)) (hyp2 : target0 < (0 : ℝ)) (hdom0 : (((target0 * (target0 / variance0)) + (target1 * (target1 / variance1)))) ≥ 0) (hdom1 : (variance0) ≠ 0) (hdom2 : (variance1) ≠ 0) :
    (((((Real.sqrt ((target0 * (target0 / variance0)) + (target1 * (target1 / variance1)))) ^ (-1 : ℤ)) ^ (2 : ℕ)) * (((weights0 * target0) + (weights1 * target1)) ^ (2 : ℕ))) - ((weights0 * (variance0 * weights0)) + (weights1 * (variance1 * weights1)))) ≤ (0 : ℝ) := by
  have absorbs : target0 ≠ 0 := hyp2.ne
  have energy : 0 < target0 * (target0 / variance0) + target1 * (target1 / variance1) := by
    rw [mul_div_assoc', mul_div_assoc', ← pow_two, ← pow_two]
    positivity
  rw [zpow_neg_one, inv_pow, Real.sq_sqrt hdom0, sub_nonpos, inv_mul_le_iff₀ energy]
  -- Cauchy–Schwarz, with what it leaves out
  have gap : (target0 * (target0 / variance0) + target1 * (target1 / variance1)) *
      (weights0 * (variance0 * weights0) + weights1 * (variance1 * weights1)) -
      (weights0 * target0 + weights1 * target1) ^ 2 =
      (weights0 * variance0 * target1 - weights1 * variance1 * target0) ^ 2 /
        (variance0 * variance1) := by
    field_simp
    ring
  have : 0 ≤ (weights0 * variance0 * target1 - weights1 * variance1 * target0) ^ 2 /
      (variance0 * variance1) := by positivity
  linarith

end Noether.Generated
