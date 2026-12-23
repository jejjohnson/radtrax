import Noether
import Noether.Generated.FirstOrderOverstatesAbsorption

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: first_order_overstates_absorption_never_positive stmt-hash=55729b20784c
theorem first_order_overstates_absorption_never_positive (sigma : ℝ) (vmr : ℝ) (path : ℝ) (amf : ℝ) :
    (((1 : ℝ) - ((((sigma * (2.6210499554919457e+19 : ℝ)) * path) * amf) * vmr)) - (Real.exp ((fun x => -x) ((((sigma * (2.6210499554919457e+19 : ℝ)) * vmr) * path) * amf)))) ≤ (0 : ℝ) := by
  beta_reduce
  -- 1 + x ≤ eˣ at x = −τ
  linarith [Real.add_one_le_exp (-((((sigma * (26210499554919457000 : ℝ)) * vmr) * path) * amf))]

end Noether.Generated
