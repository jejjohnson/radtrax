import Noether
import Noether.Generated.SunAndSensorCanSwap

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: sun_and_sensor_can_swap_is_zero stmt-hash=37f7d168e58d
theorem sun_and_sensor_can_swap_is_zero (t0 : ℝ) (t1 : ℝ) (mu0 : ℝ) (mu : ℝ) (albedo : ℝ) (hyp0 : mu0 > (0 : ℝ)) (hyp1 : mu0 ≤ (1 : ℝ)) (hyp2 : mu > (0 : ℝ)) (hyp3 : mu ≤ (1 : ℝ)) (hdom0 : (mu0) ≠ 0) (hdom1 : ((3.141592653589793 : ℝ)) ≠ 0) (hdom2 : (mu) ≠ 0) :
    (((((((1 : ℝ) * mu0) / (3.141592653589793 : ℝ)) * albedo) * (Real.exp (((fun x => -x) (((1 : ℝ) / mu0) + ((1 : ℝ) / mu))) * (t0 + t1)))) / mu0) - ((((((1 : ℝ) * mu) / (3.141592653589793 : ℝ)) * albedo) * (Real.exp (((fun x => -x) (((1 : ℝ) / mu) + ((1 : ℝ) / mu0))) * (t0 + t1)))) / mu)) = (0 : ℝ) := by
  beta_reduce
  rw [add_comm (1 / mu) (1 / mu0)]
  generalize Real.exp _ = e
  field_simp
  ring

end Noether.Generated
