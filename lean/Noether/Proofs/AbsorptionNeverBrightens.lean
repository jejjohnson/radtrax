import Noether
import Noether.Generated.AbsorptionNeverBrightens

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: absorption_never_brightens_never_positive stmt-hash=3a61859a2f93
theorem absorption_never_brightens_never_positive (t0 : ℝ) (t1 : ℝ) (mu0 : ℝ) (mu : ℝ) (albedo : ℝ) (hyp0 : t0 > (0 : ℝ)) (hyp1 : t1 > (0 : ℝ)) (hyp2 : albedo > (0 : ℝ)) (hyp3 : mu0 > (0 : ℝ)) (hyp4 : mu0 ≤ (1 : ℝ)) (hyp5 : mu > (0 : ℝ)) (hyp6 : mu ≤ (1 : ℝ)) (hdom0 : ((3.141592653589793 : ℝ)) ≠ 0) (hdom1 : (mu0) ≠ 0) (hdom2 : (mu) ≠ 0) :
    ((((((1 : ℝ) * mu0) / (3.141592653589793 : ℝ)) * albedo) * (Real.exp (((fun x => -x) (((1 : ℝ) / mu0) + ((1 : ℝ) / mu))) * (t0 + t1)))) - (((((1 : ℝ) * mu0) / (3.141592653589793 : ℝ)) * albedo) * (Real.exp (((fun x => -x) (((1 : ℝ) / mu0) + ((1 : ℝ) / mu))) * t0)))) ≤ (0 : ℝ) := by
  beta_reduce
  have hm : 0 < 1 / mu0 + 1 / mu := by positivity
  have hc : 0 ≤ (1 : ℝ) * mu0 / 3.141592653589793 * albedo := by positivity
  have less : -(1 / mu0 + 1 / mu) * (t0 + t1) ≤ -(1 / mu0 + 1 / mu) * t0 := by
    nlinarith [mul_pos hm hyp1]
  linarith [mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr less) hc]

end Noether.Generated
