import Noether
import Noether.Generated.ScoreOfAPlumeIsItsAmount

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: score_of_a_plume_is_its_amount_is_zero stmt-hash=8cefe7120800
theorem score_of_a_plume_is_its_amount_is_zero (amount : ℝ) (mean0 : ℝ) (mean1 : ℝ) (mean2 : ℝ) (variance0 : ℝ) (variance1 : ℝ) (variance2 : ℝ) (target0 : ℝ) (target1 : ℝ) (target2 : ℝ) (hyp0 : variance0 > (0 : ℝ)) (hyp1 : variance1 > (0 : ℝ)) (hyp2 : variance2 > (0 : ℝ)) (hyp3 : target0 < (0 : ℝ)) (hdom0 : ((((target0 * (target0 / variance0)) + (target1 * (target1 / variance1))) + (target2 * (target2 / variance2)))) ≠ 0) (hdom1 : (variance0) ≠ 0) (hdom2 : (variance1) ≠ 0) (hdom3 : (variance2) ≠ 0) :
    (((((((mean0 + (amount * target0)) - mean0) * (target0 / variance0)) + (((mean1 + (amount * target1)) - mean1) * (target1 / variance1))) + (((mean2 + (amount * target2)) - mean2) * (target2 / variance2))) / (((target0 * (target0 / variance0)) + (target1 * (target1 / variance1))) + (target2 * (target2 / variance2)))) - amount) = (0 : ℝ) := by
  rw [sub_eq_zero, div_eq_iff hdom0]
  ring

end Noether.Generated
