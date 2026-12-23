import Noether
import Noether.Generated.NormalisedModelIsARatio

/-!
Hand-written proofs for obligations that `noether_auto` could not discharge.

**Noether never overwrites this file.**  If the corresponding Python changes,
the recorded `stmt-hash` below stops matching and Noether reports the proof as
STALE rather than silently reporting a pass.
-/

open Noether Noether.Tensor

namespace Noether.Generated

-- noether: normalised_model_is_a_ratio_is_zero stmt-hash=5cc29d7e0747
theorem normalised_model_is_a_ratio_is_zero (sigma : ℝ) (delta : ℝ) (path : ℝ) (amf : ℝ) (albedo : ℝ) (background : ℝ) (hdom0 : ((3.141592653589793 : ℝ)) ≠ 0) :
    (((((1 : ℝ) * albedo) / (3.141592653589793 : ℝ)) * (Real.exp ((fun x => -x) ((((sigma * (2.6210499554919457e+19 : ℝ)) * (background + delta)) * path) * amf)))) - ((Real.exp ((fun x => -x) ((((sigma * (2.6210499554919457e+19 : ℝ)) * path) * amf) * delta))) * ((((1 : ℝ) * albedo) / (3.141592653589793 : ℝ)) * (Real.exp ((fun x => -x) ((((sigma * (2.6210499554919457e+19 : ℝ)) * background) * path) * amf)))))) = (0 : ℝ) := by
  beta_reduce
  have split : ∀ k : ℝ, Real.exp (-((((sigma * k) * (background + delta)) * path) * amf)) =
      Real.exp (-((((sigma * k) * path) * amf) * delta)) *
        Real.exp (-((((sigma * k) * background) * path) * amf)) := by
    intro k
    rw [← Real.exp_add]
    congr 1
    ring
  rw [split]
  ring

end Noether.Generated
