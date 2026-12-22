import Noether
import Noether.Generated.MbmpLogReadsTheOpticalDepth

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: mbmp_log_reads_the_optical_depth_is_zero stmt-hash=38eed6111171
theorem mbmp_log_reads_the_optical_depth_is_zero (depth : ℝ) (r110 : ℝ) (r111 : ℝ) (r120 : ℝ) (r121 : ℝ) (hyp0 : r110 > (0 : ℝ)) (hyp1 : r111 > (0 : ℝ)) (hyp2 : r120 > (0 : ℝ)) (hyp3 : r121 > (0 : ℝ)) (hdom0 : (((max r110 (0 : ℝ)) + (0 : ℝ))) > 0) (hdom1 : (((max (r120 * (Real.exp ((fun x => -x) depth))) (0 : ℝ)) + (0 : ℝ))) > 0) (hdom2 : (((max r120 (0 : ℝ)) + (0 : ℝ))) > 0) :
    ((((Real.log ((max r110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max (r120 * (Real.exp ((fun x => -x) depth))) (0 : ℝ)) + (0 : ℝ)))) - ((Real.log ((max r110 (0 : ℝ)) + (0 : ℝ))) - (Real.log ((max r120 (0 : ℝ)) + (0 : ℝ))))) - depth) = (0 : ℝ) := by
  have hp : 0 < r120 * Real.exp (-depth) := by positivity
  beta_reduce
  simp only [max_eq_left hyp0.le, max_eq_left hyp2.le, max_eq_left hp.le, add_zero]
  rw [Real.log_mul hyp2.ne' (Real.exp_pos _).ne', Real.log_exp]
  ring

end Noether.Generated
