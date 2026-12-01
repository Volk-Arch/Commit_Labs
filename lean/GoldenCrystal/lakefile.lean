import Lake
open Lake DSL

package GoldenCrystal where
  version := v!"2.0.0"

@[default_target]
lean_lib GoldenCrystal where
  roots := #[`GoldenCrystal]
