/-
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-/

import GLExport.Generated.FTA
import GLExport.NatModel

namespace GLExport.NatResults

theorem peano_source_000 : (∀ (a : Nat) (y : Nat) (d : Nat), ((NatModel.addition a y d) → (∀ (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((NatModel.successor b y) → (NatModel.successor c d)))))) := by
  exact GLExport.peano_source_000 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_001 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (y : Nat), ((NatModel.successor b y) → (∀ (z : Nat), ((NatModel.successor c z) → (NatModel.addition a y z))))))) := by
  exact GLExport.peano_source_001 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_006 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (c = 0)) → (¬ (b = 0))))) := by
  exact GLExport.peano_source_006 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_007 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((b = 0) → (c = 0)))) := by
  exact GLExport.peano_source_007 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_010 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → ((x = z) → (y = t)))))) := by
  exact GLExport.peano_source_010 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_011 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → ((¬ (y = t)) → (¬ (x = z))))))) := by
  exact GLExport.peano_source_011 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_014 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor z y) → (x = z))))) := by
  exact GLExport.peano_source_014 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_017 : (∀ (a : Nat) (y : Nat) (d : Nat), ((NatModel.multiplication a y d) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((NatModel.successor b y) → (NatModel.addition c a d)))))) := by
  exact GLExport.peano_source_017 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_020 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 0 c) → (a = c))) := by
  exact GLExport.peano_source_020 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_032 : (∀ (b : Nat) (c : Nat), ((NatModel.addition 1 b c) → (NatModel.successor b c))) := by
  exact GLExport.peano_source_032 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_041 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 0 c) → (0 = c))) := by
  exact GLExport.peano_source_041 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_054 : (∀ (c : Nat) (a : Nat) (d : Nat), ((NatModel.addition c a d) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((NatModel.multiplication a x c) → (NatModel.multiplication a y d)))))) := by
  exact GLExport.peano_source_054 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_057 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 0) → (a = b))) := by
  exact GLExport.peano_source_057 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_061 : (∀ (p : Nat), ((NatModel.domain p) → ((¬ (gl_inSequence NatModel.domain p NatModel.successor)) → (0 = p)))) := by
  exact GLExport.peano_source_061 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_002 : (∀ (x : Nat) (t : Nat) (c : Nat), ((NatModel.addition x t c) → (∀ (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor z t) → (NatModel.addition y z c))))))) := by
  exact GLExport.peano_source_002 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_003 : (∀ (c : Nat) (d : Nat) (c₁ : Nat), ((NatModel.addition c d c₁) → (∀ (a : Nat) (b : Nat), ((NatModel.addition a b c) → (∀ (e : Nat), ((NatModel.addition b d e) → (NatModel.addition a e c₁))))))) := by
  exact GLExport.peano_source_003 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_005 : (∀ (y : Nat) (z : Nat) (c : Nat), ((NatModel.addition y z c) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (t : Nat), ((NatModel.successor z t) → (NatModel.addition x t c))))))) := by
  exact GLExport.peano_source_005 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_008 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or2 c 0 b))) := by
  exact GLExport.peano_source_008 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_009 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or2 c 0 b))) := by
  exact GLExport.peano_source_009 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_012 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → (gl_or0 y t x z))))) := by
  exact GLExport.peano_source_012 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_013 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → (gl_or0 y t x z))))) := by
  exact GLExport.peano_source_013 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_015 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → (∀ (a : Nat), ((NatModel.addition a y t) → (NatModel.addition a x z))))))) := by
  exact GLExport.peano_source_015 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_016 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.addition d b c) → (a = d))))) := by
  exact GLExport.peano_source_016 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_021 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (NatModel.addition x 1 y))) := by
  exact GLExport.peano_source_021 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_023 : (∀ (b : Nat) (c : Nat), ((NatModel.addition 0 b c) → (b = c))) := by
  exact GLExport.peano_source_023 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_026 : (∀ (y : Nat) (b : Nat) (d : Nat), ((NatModel.addition y b d) → (∀ (a : Nat) (c : Nat), ((NatModel.addition a b c) → ((NatModel.successor a y) → (NatModel.successor c d)))))) := by
  exact GLExport.peano_source_026 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_033 : (∀ (b : Nat) (c : Nat), ((NatModel.addition 1 b c) → (NatModel.addition b 1 c))) := by
  exact GLExport.peano_source_033 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_034 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 0 c) → (NatModel.addition 0 a c))) := by
  exact GLExport.peano_source_034 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_042 : (∀ (b : Nat) (c : Nat), ((NatModel.multiplication 0 b c) → (0 = c))) := by
  exact GLExport.peano_source_042 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_046 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (NatModel.successor a c))) := by
  exact GLExport.peano_source_046 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_052 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 0) → (0 = b))) := by
  exact GLExport.peano_source_052 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_055 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 0 c) → (NatModel.multiplication 0 a c))) := by
  exact GLExport.peano_source_055 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_062 : (∀ (p : Nat), ((NatModel.domain p) → (gl_or3 NatModel.domain p NatModel.successor 0))) := by
  exact GLExport.peano_source_062 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_063 : (∀ (p : Nat), ((NatModel.domain p) → (gl_or3 NatModel.domain p NatModel.successor 0))) := by
  exact GLExport.peano_source_063 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_004 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition a d e) → (∀ (c₁ : Nat), ((NatModel.addition c d c₁) → (NatModel.addition e b c₁))))))) := by
  exact GLExport.peano_source_004 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_018 : (∀ (e : Nat) (c₁ : Nat) (d₁ : Nat), ((NatModel.addition e c₁ d₁) → (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.multiplication d a e) → ((NatModel.multiplication d b c₁) → (NatModel.multiplication d c d₁)))))))) := by
  exact GLExport.peano_source_018 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_019 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication a d e) → (∀ (c₁ : Nat) (d₁ : Nat), ((NatModel.multiplication a c₁ d₁) → ((NatModel.addition b d c₁) → (NatModel.addition c e d₁)))))))) := by
  exact GLExport.peano_source_019 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_024 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 1 c) → (a = c))) := by
  exact GLExport.peano_source_024 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_025 : (∀ (b : Nat) (c : Nat), ((NatModel.addition 0 b c) → (NatModel.addition b 0 c))) := by
  exact GLExport.peano_source_025 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_035 : (∀ (t : Nat) (x : Nat) (c : Nat), ((NatModel.addition t x c) → (∀ (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor z t) → (NatModel.addition y z c))))))) := by
  exact GLExport.peano_source_035 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_036 : (∀ (y : Nat) (z : Nat) (c : Nat), ((NatModel.addition y z c) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (t : Nat), ((NatModel.successor z t) → (NatModel.addition t x c))))))) := by
  exact GLExport.peano_source_036 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_039 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (y : Nat), ((NatModel.successor a y) → (∀ (z : Nat), ((NatModel.successor c z) → (NatModel.addition y b z))))))) := by
  exact GLExport.peano_source_039 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_047 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (NatModel.addition 1 x y))) := by
  exact GLExport.peano_source_047 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_049 : (∀ (b : Nat) (c : Nat), ((NatModel.multiplication 1 b c) → (b = c))) := by
  exact GLExport.peano_source_049 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_053 : (∀ (b : Nat) (a : Nat), ((b = a) → ((NatModel.multiplication a b 0) → (0 = a)))) := by
  exact GLExport.peano_source_053 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_056 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 0) → (NatModel.multiplication b a 0))) := by
  exact GLExport.peano_source_056 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_058 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 1) → (NatModel.addition b a 1))) := by
  exact GLExport.peano_source_058 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_059 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((b = c) → (0 = a)))) := by
  exact GLExport.peano_source_059 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_022 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (e : Nat) (c₁ : Nat), ((NatModel.multiplication a e c₁) → (∀ (d : Nat), ((NatModel.multiplication b d e) → (NatModel.multiplication c d c₁))))))) := by
  exact GLExport.peano_source_022 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_027 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (NatModel.addition b a c))) := by
  exact GLExport.peano_source_027 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_037 : (∀ (c : Nat) (d : Nat) (c₁ : Nat), ((NatModel.addition c d c₁) → (∀ (a : Nat) (b : Nat), ((NatModel.addition a b c) → (∀ (e : Nat), ((NatModel.addition d b e) → (NatModel.addition e a c₁))))))) := by
  exact GLExport.peano_source_037 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_038 : (∀ (e : Nat) (a : Nat) (c₁ : Nat), ((NatModel.addition e a c₁) → (∀ (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.addition d b e) → (NatModel.addition c d c₁))))))) := by
  exact GLExport.peano_source_038 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_040 : (∀ (y : Nat) (b : Nat) (d : Nat), ((NatModel.multiplication y b d) → (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((NatModel.successor a y) → (NatModel.addition b c d)))))) := by
  exact GLExport.peano_source_040 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_048 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (NatModel.addition 1 a c))) := by
  exact GLExport.peano_source_048 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_050 : (∀ (b : Nat) (c : Nat), ((NatModel.multiplication 1 b c) → (NatModel.multiplication b 1 c))) := by
  exact GLExport.peano_source_050 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_051 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 1 c) → (NatModel.multiplication 1 a c))) := by
  exact GLExport.peano_source_051 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_068 : (∀ (z : Nat) (y : Nat) (t : Nat), ((NatModel.multiplication z y t) → (∀ (x : Nat), ((NatModel.successor x y) → ((NatModel.successor z t) → (NatModel.multiplication z x 1)))))) := by
  exact GLExport.peano_source_068 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_028 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.addition a d c) → (b = d))))) := by
  exact GLExport.peano_source_028 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_029 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (c = 0)) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.peano_source_029 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_043 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (NatModel.multiplication b a c))) := by
  exact GLExport.peano_source_043 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_060 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((gl_preorder NatModel.domain NatModel.addition m n) → (n = m)))) := by
  exact GLExport.peano_source_060 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_064 : (∀ (a : Nat) (y : Nat) (c : Nat), ((NatModel.multiplication a y c) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (b : Nat), ((NatModel.addition a b c) → (NatModel.multiplication a x b))))))) := by
  exact GLExport.peano_source_064 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_069 : (∀ (x : Nat) (y : Nat), ((gl_preorder NatModel.domain NatModel.multiplication x y) → ((NatModel.successor x y) → ((¬ (y = 0)) → (gl_preorder NatModel.domain NatModel.multiplication x 1))))) := by
  exact GLExport.peano_source_069 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_030 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or9 c 0 NatModel.domain NatModel.addition a))) := by
  exact GLExport.peano_source_030 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_031 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or9 c 0 NatModel.domain NatModel.addition a))) := by
  exact GLExport.peano_source_031 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_044 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 1) → (NatModel.multiplication b a 1))) := by
  exact GLExport.peano_source_044 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_045 : (∀ (e : Nat) (a : Nat) (c₁ : Nat), ((NatModel.multiplication e a c₁) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b e) → (NatModel.multiplication c d c₁))))))) := by
  exact GLExport.peano_source_045 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_065 : (∀ (a : Nat) (c : Nat), ((gl_preorder NatModel.domain NatModel.multiplication a c) → (∀ (b : Nat), ((NatModel.addition a b c) → ((¬ (c = 0)) → (gl_preorder NatModel.domain NatModel.multiplication a b)))))) := by
  exact GLExport.peano_source_065 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_070 : (∀ (x : Nat) (y : Nat), ((gl_preorder NatModel.domain NatModel.multiplication x y) → ((NatModel.successor x y) → (gl_or8 y 0 NatModel.domain NatModel.multiplication x 1)))) := by
  exact GLExport.peano_source_070 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_071 : (∀ (x : Nat) (y : Nat), ((gl_preorder NatModel.domain NatModel.multiplication x y) → ((NatModel.successor x y) → (gl_or8 y 0 NatModel.domain NatModel.multiplication x 1)))) := by
  exact GLExport.peano_source_071 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_072 : (∀ (c : Nat) (d : Nat) (c₁ : Nat), ((NatModel.multiplication c d c₁) → (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b c) → (∀ (e : Nat), ((NatModel.multiplication d b e) → (NatModel.multiplication e a c₁))))))) := by
  exact GLExport.peano_source_072 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_066 : (∀ (a : Nat) (c : Nat), ((gl_preorder NatModel.domain NatModel.multiplication a c) → (∀ (b : Nat), ((NatModel.addition a b c) → (gl_or8 c 0 NatModel.domain NatModel.multiplication a b))))) := by
  exact GLExport.peano_source_066 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_067 : (∀ (a : Nat) (c : Nat), ((gl_preorder NatModel.domain NatModel.multiplication a c) → (∀ (b : Nat), ((NatModel.addition a b c) → (gl_or8 c 0 NatModel.domain NatModel.multiplication a b))))) := by
  exact GLExport.peano_source_067 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem gauss_source_073 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_preorder NatModel.domain NatModel.addition x y))) := by
  exact GLExport.gauss_source_073 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_074 : (gl_AnchorPeano NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1) := by
  exact GLExport.gauss_source_074 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_075 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (NatModel.multiplication b a c))) := by
  exact GLExport.gauss_source_075 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_076 : (∀ (m : Nat) (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 m M) → (M m))) := by
  exact GLExport.gauss_source_076 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_079 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n x) → (gl_preorder NatModel.domain NatModel.addition n y))))) := by
  exact GLExport.gauss_source_079 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_084 : (∀ (f : GLBinaryRelation Nat) (X : GLSet Nat), ((gl_fXY f X NatModel.domain) → (∀ (m : Nat), ((gl_interval NatModel.domain NatModel.addition 0 m X) → (gl_sequence NatModel.domain NatModel.addition 0 m f))))) := by
  exact GLExport.gauss_source_084 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_085 : (∀ (m : Nat) (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 m M) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (gl_fXY f M NatModel.domain))))) := by
  exact GLExport.gauss_source_085 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_106 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (NatModel.addition b a c))) := by
  exact GLExport.gauss_source_106 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_077 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 y g) → (gl_sequence NatModel.domain NatModel.addition 0 x f)))))) := by
  exact GLExport.gauss_source_077 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_078 : (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 1 M) → (M 1))) := by
  exact GLExport.gauss_source_078 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_080 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M x L) → ((gl_interval NatModel.domain NatModel.addition 0 y M) → (gl_interval NatModel.domain NatModel.addition 0 x L)))))) := by
  exact GLExport.gauss_source_080 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_088 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M x L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_088 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_093 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 y M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x M)))))) := by
  exact GLExport.gauss_source_093 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_096 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M x L) → ((gl_interval NatModel.domain NatModel.addition 0 1 M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_096 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_098 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y M)))))) := by
  exact GLExport.gauss_source_098 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_107 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.addition m k) → (gl_preorder NatModel.domain NatModel.addition n k))))) := by
  exact GLExport.gauss_source_107 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_081 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 y M) → (gl_existence7 NatModel.domain NatModel.addition M x 0))))) := by
  exact GLExport.gauss_source_081 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_089 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence8 NatModel.domain NatModel.addition M x 0 y))))) := by
  exact GLExport.gauss_source_089 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_090 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M y L) → ((gl_interval NatModel.domain NatModel.addition 0 y L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x M))))))) := by
  exact GLExport.gauss_source_090 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_091 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M y L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_091 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_094 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 1 L) → ((gl_interval NatModel.domain NatModel.addition 0 y L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x M))))))) := by
  exact GLExport.gauss_source_094 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_095 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 2 L) → ((gl_interval NatModel.domain NatModel.addition 0 y L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x M))))))) := by
  exact GLExport.gauss_source_095 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_097 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 1 M) → (gl_existence8 NatModel.domain NatModel.addition M x 0 y))))) := by
  exact GLExport.gauss_source_097 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_099 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M y L) → ((gl_interval NatModel.domain NatModel.addition 0 x L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y M))))))) := by
  exact GLExport.gauss_source_099 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_100 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M y L) → ((gl_interval NatModel.domain NatModel.addition 0 y M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x L))))))) := by
  exact GLExport.gauss_source_100 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_102 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 1 L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_102 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_104 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 2 L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_104 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_108 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 0 L) → ((gl_interval NatModel.domain NatModel.addition 0 y L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x M))))))) := by
  exact GLExport.gauss_source_108 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_109 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 0 L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_109 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_082 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_sequence NatModel.domain NatModel.addition 0 x g)))))) := by
  exact GLExport.gauss_source_082 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_092 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence9 NatModel.domain NatModel.addition M y 0))))) := by
  exact GLExport.gauss_source_092 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_101 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 y M) → (gl_existence8 NatModel.domain NatModel.addition M y 0 x))))) := by
  exact GLExport.gauss_source_101 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_103 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence8 NatModel.domain NatModel.addition M 1 0 y))))) := by
  exact GLExport.gauss_source_103 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_105 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence8 NatModel.domain NatModel.addition M 2 0 y))))) := by
  exact GLExport.gauss_source_105 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_110 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence10 NatModel.domain NatModel.addition M 0 y))))) := by
  exact GLExport.gauss_source_110 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_083 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_existence11 NatModel.domain NatModel.addition x f 0))))) := by
  exact GLExport.gauss_source_083 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_086 : (∀ (m : Nat) (y : Nat) (c : Nat), ((NatModel.multiplication m y c) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition NatModel.identity 0 m p) → ((NatModel.successor m y) → (NatModel.multiplication 2 p c)))))) := by
  exact GLExport.gauss_source_086 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_087 : (∀ (y : Nat) (m : Nat) (c : Nat), ((NatModel.multiplication y m c) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition NatModel.identity 0 m p) → ((NatModel.successor m y) → (NatModel.multiplication 2 p c)))))) := by
  exact GLExport.gauss_source_087 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_111 : (∀ (m : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition NatModel.identity 0 m p) → (∀ (y : Nat), ((NatModel.successor m y) → (∀ (c : Nat), ((NatModel.multiplication 2 p c) → (NatModel.multiplication m y c))))))) := by
  exact GLExport.gauss_source_111 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem fta_source_112 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (1 = n))))) := by
  exact GLExport.FTA.fta_source_112 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_113 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n k)) → (¬ (m = k)))))) := by
  exact GLExport.FTA.fta_source_113 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_114 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (k : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication k m)) → (¬ (n = k)))))) := by
  exact GLExport.FTA.fta_source_114 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_115 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (k : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n k)) → (¬ (m = k)))))) := by
  exact GLExport.FTA.fta_source_115 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_116 : (gl_AnchorGauss NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity) := by
  exact GLExport.FTA.fta_source_116 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_117 : (∀ (m : Nat), ((NatModel.domain m) → ((¬ (0 = m)) → (gl_preorder NatModel.domain NatModel.addition 1 m)))) := by
  exact GLExport.FTA.fta_source_117 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_118 : (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 m)) → (0 = m)))) := by
  exact GLExport.FTA.fta_source_118 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_121 : (gl_AnchorPeano NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1) := by
  exact GLExport.FTA.fta_source_121 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_128 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (0 = m)))) := by
  exact GLExport.FTA.fta_source_128 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_148 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((b = c) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_148 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_153 : (∀ (c : Nat) (a : Nat), ((¬ (c = a)) → (∀ (b : Nat), ((NatModel.addition a b c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_153 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_171 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (¬ (gl_preorder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_171 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_172 : (∀ (m : Nat) (n : Nat), ((¬ (m = n)) → ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_172 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_179 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.addition m n)) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_179 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_186 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition n m)) → (n = m)))) := by
  exact GLExport.FTA.fta_source_186 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_192 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.addition m n)) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_192 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_193 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition n m)) → (gl_preorder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_193 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_202 : (∀ (n : Nat) (m : Nat), ((¬ (n = m)) → ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_202 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_205 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition n m)) → (m = n)))) := by
  exact GLExport.FTA.fta_source_205 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_212 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication 0 m) → (0 = m))) := by
  exact GLExport.FTA.fta_source_212 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_218 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.multiplication m n) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_218 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_219 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((m = n) → (gl_preorder NatModel.domain NatModel.multiplication m n)))) := by
  exact GLExport.FTA.fta_source_219 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_228 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication m n)) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_228 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_259 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (¬ (m = n)))))) := by
  exact GLExport.FTA.fta_source_259 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_294 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (¬ (n = m)))))) := by
  exact GLExport.FTA.fta_source_294 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_298 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((n = m) → (gl_preorder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_298 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_301 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (0 = m)))))) := by
  exact GLExport.FTA.fta_source_301 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_339 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((0 = n) → (gl_preorder NatModel.domain NatModel.multiplication m n)))) := by
  exact GLExport.FTA.fta_source_339 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_348 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition k m)) → (¬ (n = k)))))) := by
  exact GLExport.FTA.fta_source_348 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_426 : (gl_AnchorPeano NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1) := by
  exact GLExport.FTA.fta_source_426 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_427 : (∀ (n : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence n a f g) → (∀ (h : GLBinaryRelation Nat), ((gl_appendToSequence n a f h) → (g = h))))) := by
  exact GLExport.FTA.fta_source_427 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_430 : (∀ (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (∀ (g : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b g) → (f = g))))) := by
  exact GLExport.FTA.fta_source_430 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_433 : (∀ (n : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence n a f g) → (g n a))) := by
  exact GLExport.FTA.fta_source_433 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_438 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (c₁ : Nat), ((NatModel.addition c d c₁) → (∀ (x : Nat) (y : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication 1 d x a y) → (∀ (e : Nat), ((NatModel.multiplication b x e) → (gl_existence16 e y NatModel.addition NatModel.domain NatModel.multiplication 1 c₁ x a))))))))) := by
  exact GLExport.FTA.fta_source_438 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_439 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (c₁ : Nat), ((NatModel.addition c d c₁) → (∀ (x : Nat) (y : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication 1 a x d y) → (∀ (e : Nat), ((NatModel.multiplication b y e) → (gl_existence17 x e NatModel.addition NatModel.domain NatModel.multiplication 1 a c₁ y))))))))) := by
  exact GLExport.FTA.fta_source_439 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_441 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (b₁ : Nat) (c₁ : Nat), ((NatModel.addition c b₁ c₁) → (∀ (e : Nat), ((NatModel.multiplication a e c₁) → (∀ (d : Nat), ((NatModel.addition b d e) → (NatModel.multiplication a d b₁))))))))) := by
  exact GLExport.FTA.fta_source_441 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_443 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (∀ (b : Nat) (d : Nat), ((NatModel.multiplication b a d) → (∀ (e : Nat), ((NatModel.multiplication b c e) → (NatModel.addition d b e))))))) := by
  exact GLExport.FTA.fta_source_443 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_451 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((f x y) → (∀ (z : Nat) (t : Nat), ((f z t) → ((¬ (y = t)) → (¬ (x = z))))))))) := by
  exact GLExport.FTA.fta_source_451 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_454 : (∀ (m : Nat) (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 m M) → (∀ (L : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 m L) → (M = L))))) := by
  exact GLExport.FTA.fta_source_454 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_456 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((f x y) → (∀ (z : Nat) (t : Nat), ((f z t) → ((x = z) → (y = t)))))))) := by
  exact GLExport.FTA.fta_source_456 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_463 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (y : Nat), ((f m y) → (gl_inSequence NatModel.domain y f))))) := by
  exact GLExport.FTA.fta_source_463 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_465 : (∀ (f : GLBinaryRelation Nat) (X : GLSet Nat), ((gl_fXY f X NatModel.domain) → (∀ (Y : GLSet Nat), ((gl_fXY f Y NatModel.domain) → (X = Y))))) := by
  exact GLExport.FTA.fta_source_465 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_468 : (∀ (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (∀ (p : Nat), ((b = p) → (gl_inSequence NatModel.domain p f))))) := by
  exact GLExport.FTA.fta_source_468 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_477 : (∀ (k : Nat) (D : GLSet Nat), ((gl_divisorSet NatModel.domain NatModel.addition NatModel.multiplication 2 k D) → (gl_subset D NatModel.domain))) := by
  exact GLExport.FTA.fta_source_477 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_485 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 p f) → (gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f))))) := by
  exact GLExport.FTA.fta_source_485 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_487 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n p) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((¬ (n = 1)) → (gl_preorder NatModel.domain NatModel.multiplication p m)))))))) := by
  exact GLExport.FTA.fta_source_487 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_498 : (∀ (P : GLBinaryRelation Nat), ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 P) → (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (n : Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence n p P g) → (gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 g))))))) := by
  exact GLExport.FTA.fta_source_498 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_504 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (y : Nat), ((f m y) → ((gl_ordered NatModel.domain NatModel.addition f) → (∀ (p : Nat), ((gl_inSequence NatModel.domain p f) → (gl_preorder NatModel.domain NatModel.addition y p)))))))) := by
  exact GLExport.FTA.fta_source_504 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_543 : (∀ (a : Nat) (n : Nat) (P : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a n P) → (gl_existence0 NatModel.domain n P))) := by
  exact GLExport.FTA.fta_source_543 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_570 : (∀ (a : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a 0 p) → (p = 1))) := by
  exact GLExport.FTA.fta_source_570 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_577 : (∀ (f : GLBinaryRelation Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 0 p) → (∀ (y : Nat), ((f 0 y) → (p = y))))) := by
  exact GLExport.FTA.fta_source_577 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_119 : (∀ (m : Nat), ((NatModel.domain m) → (gl_or15 NatModel.domain NatModel.addition 1 m 0))) := by
  exact GLExport.FTA.fta_source_119 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_122 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((gl_preorder NatModel.domain NatModel.multiplication a d) → (gl_preorder NatModel.domain NatModel.multiplication c e)))))) := by
  exact GLExport.FTA.fta_source_122 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_130 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition b m)) → (¬ (c = m)))))) := by
  exact GLExport.FTA.fta_source_130 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_132 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b c)) → (¬ (b = c))))) := by
  exact GLExport.FTA.fta_source_132 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_135 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b a)) → (¬ (a = c))))) := by
  exact GLExport.FTA.fta_source_135 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_138 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (¬ (1 = a))))) := by
  exact GLExport.FTA.fta_source_138 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_141 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (¬ (b = c))))) := by
  exact GLExport.FTA.fta_source_141 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_145 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_preorder NatModel.domain NatModel.addition b c))) := by
  exact GLExport.FTA.fta_source_145 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_149 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (¬ (1 = a))))) := by
  exact GLExport.FTA.fta_source_149 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_150 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_preorder NatModel.domain NatModel.multiplication b c))) := by
  exact GLExport.FTA.fta_source_150 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_154 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or17 c a NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_154 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_155 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or17 c a NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_155 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_161 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n x) → (¬ (y = n)))))) := by
  exact GLExport.FTA.fta_source_161 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_170 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((gl_preorder NatModel.domain NatModel.addition 1 n) → (¬ (0 = m))))) := by
  exact GLExport.FTA.fta_source_170 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_173 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition c b) → (b = c)))) := by
  exact GLExport.FTA.fta_source_173 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_180 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.addition m n) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_180 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_187 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition b a)) → (gl_strictOrder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_187 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_190 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_strictOrder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_190 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_194 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or20 NatModel.domain NatModel.addition m n))) := by
  exact GLExport.FTA.fta_source_194 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_195 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or20 NatModel.domain NatModel.addition m n))) := by
  exact GLExport.FTA.fta_source_195 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_203 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or18 n m NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_203 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_204 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or18 n m NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_204 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_206 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or17 m n NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_206 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_207 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or17 m n NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_207 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_208 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (0 = m)))) := by
  exact GLExport.FTA.fta_source_208 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_209 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((¬ (0 = m)) → (gl_preorder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_209 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_213 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.multiplication x y) → (¬ (1 = y))))) := by
  exact GLExport.FTA.fta_source_213 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_220 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or16 NatModel.domain NatModel.multiplication m n))) := by
  exact GLExport.FTA.fta_source_220 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_221 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or16 NatModel.domain NatModel.multiplication m n))) := by
  exact GLExport.FTA.fta_source_221 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_222 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_222 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_223 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_strictOrder NatModel.domain NatModel.addition c b) → (0 = c)))) := by
  exact GLExport.FTA.fta_source_223 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_225 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_225 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_227 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication m n)) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_227 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_233 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_strictOrder NatModel.domain NatModel.addition b a) → (¬ (b = c))))) := by
  exact GLExport.FTA.fta_source_233 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_234 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 c) → ((gl_strictOrder NatModel.domain NatModel.addition b a) → (gl_preorder NatModel.domain NatModel.addition 2 c))))) := by
  exact GLExport.FTA.fta_source_234 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_243 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (¬ (0 = n)))))) := by
  exact GLExport.FTA.fta_source_243 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_267 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_267 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_268 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_268 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_280 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_280 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_281 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((0 = n) → (gl_preorder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_281 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_287 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((¬ (gl_preorder NatModel.domain NatModel.addition m n)) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_287 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_288 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((0 = n) → (gl_preorder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_288 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_295 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.addition 1 n) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_295 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_296 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication 2 n) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_296 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_297 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_297 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_305 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_strictOrder NatModel.domain NatModel.addition m n) → (gl_preorder NatModel.domain NatModel.multiplication 2 m)))) := by
  exact GLExport.FTA.fta_source_305 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_306 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.addition 1 n) → (¬ (0 = m))))) := by
  exact GLExport.FTA.fta_source_306 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_307 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.multiplication 2 n) → (¬ (0 = m))))) := by
  exact GLExport.FTA.fta_source_307 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_308 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (gl_strictOrder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_308 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_318 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication 2 c)) → (gl_preorder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_318 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_322 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (¬ (a = c))))) := by
  exact GLExport.FTA.fta_source_322 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_324 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (¬ (gl_strictOrder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_324 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_332 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.addition m n) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_332 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_338 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication m n)) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_338 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_342 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (¬ (a = c))))) := by
  exact GLExport.FTA.fta_source_342 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_344 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b a)) → (¬ (b = c))))) := by
  exact GLExport.FTA.fta_source_344 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_345 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((b = c) → (gl_preorder NatModel.domain NatModel.multiplication b a)))) := by
  exact GLExport.FTA.fta_source_345 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_363 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((gl_preorder NatModel.domain NatModel.addition a d) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_363 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_388 : (∀ (m : Nat), ((NatModel.domain m) → (gl_preorder NatModel.domain NatModel.addition 0 m))) := by
  exact GLExport.FTA.fta_source_388 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_389 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_strictOrder NatModel.domain NatModel.addition c b) → (0 = a)))) := by
  exact GLExport.FTA.fta_source_389 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_406 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((gl_preorder NatModel.domain NatModel.addition a d) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_406 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_410 : (∀ (m : Nat), ((NatModel.domain m) → (gl_preorder NatModel.domain NatModel.multiplication 1 m))) := by
  exact GLExport.FTA.fta_source_410 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_415 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 2 m) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_415 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_421 : (∀ (m : Nat), ((¬ (0 = m)) → ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → (gl_preorder NatModel.domain NatModel.addition 2 m)))) := by
  exact GLExport.FTA.fta_source_421 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_422 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 m)) → (0 = m)))) := by
  exact GLExport.FTA.fta_source_422 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_428 : (∀ (n : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence n a f g) → (gl_existence21 n a f g))) := by
  exact GLExport.FTA.fta_source_428 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_429 : (∀ (n : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence n a f g) → (gl_existence20 n a f g))) := by
  exact GLExport.FTA.fta_source_429 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_431 : (∀ (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_existence24 0 b f))) := by
  exact GLExport.FTA.fta_source_431 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_432 : (∀ (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_existence23 0 b f))) := by
  exact GLExport.FTA.fta_source_432 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_440 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (b : Nat) (c : Nat), ((NatModel.addition m b c) → ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 n b) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 c n)))))) := by
  exact GLExport.FTA.fta_source_440 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_449 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_preorder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_449 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_457 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((f x y) → (∀ (z : Nat) (t : Nat), ((f z t) → (gl_or0 y t x z))))))) := by
  exact GLExport.FTA.fta_source_457 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_460 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (y : Nat), ((f m y) → ((gl_ordered NatModel.domain NatModel.addition f) → (∀ (u : Nat), ((gl_preorder NatModel.domain NatModel.addition u y) → (∀ (x : Nat) (z : Nat) (t : Nat), ((gl_or12 x z f t u) → (gl_preorder NatModel.domain NatModel.addition u z)))))))))) := by
  exact GLExport.FTA.fta_source_460 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_466 : (∀ (m : Nat) (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 m M) → (∀ (k : Nat), ((gl_interval NatModel.domain NatModel.addition 0 k M) → (m = k))))) := by
  exact GLExport.FTA.fta_source_466 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_469 : (∀ (b : Nat) (p : Nat), ((b = p) → (gl_existence22 0 b NatModel.domain p))) := by
  exact GLExport.FTA.fta_source_469 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_470 : (∀ (e : Nat) (b : Nat), ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication e b) → (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.addition c d e) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b d))))))) := by
  exact GLExport.FTA.fta_source_470 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_480 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication p m)) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n p) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (n = 1)))))))) := by
  exact GLExport.FTA.fta_source_480 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_486 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (gl_existence19 0 p NatModel.domain NatModel.addition NatModel.multiplication 1 2))) := by
  exact GLExport.FTA.fta_source_486 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_503 : (∀ (n : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition n f g) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication g 0 n p) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 n p))))) := by
  exact GLExport.FTA.fta_source_503 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_506 : (∀ (c : Nat) (a : Nat) (x : Nat) (b : Nat) (y : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication c a x b y) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication c d e) → (∀ (c₁ : Nat), ((NatModel.multiplication x d c₁) → (∀ (d₁ : Nat), ((NatModel.multiplication y d d₁) → (gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication e a c₁ b d₁))))))))) := by
  exact GLExport.FTA.fta_source_506 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_507 : (∀ (a : Nat) (b : Nat) (d : Nat), ((gl_gcd NatModel.domain NatModel.addition NatModel.multiplication a b d) → (∀ (e : Nat), ((gl_gcd NatModel.domain NatModel.addition NatModel.multiplication a b e) → (d = e))))) := by
  exact GLExport.FTA.fta_source_507 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_508 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication a d e) → (∀ (n : Nat) (a₁ : Nat) (b₁ : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication n c a₁ e b₁) → (∀ (c₁ : Nat), ((NatModel.addition a₁ d c₁) → (∀ (d₁ : Nat), ((NatModel.addition b₁ b d₁) → (gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication n c c₁ e d₁))))))))))) := by
  exact GLExport.FTA.fta_source_508 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_513 : (∀ (c : Nat) (a : Nat) (x : Nat) (b : Nat) (y : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication c a x b y) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication c d e) → (gl_existence37 x d NatModel.multiplication y NatModel.domain NatModel.addition e a b))))) := by
  exact GLExport.FTA.fta_source_513 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_517 : (∀ (a : Nat) (x : Nat) (b : Nat) (y : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication 1 a x b y) → (∀ (c : Nat) (d : Nat), ((NatModel.multiplication c a d) → (∀ (e : Nat), ((NatModel.multiplication c b e) → (gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication c d x e y))))))) := by
  exact GLExport.FTA.fta_source_517 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_519 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n k) → (∀ (c : Nat), ((NatModel.addition m k c) → (gl_preorder NatModel.domain NatModel.multiplication n c))))))) := by
  exact GLExport.FTA.fta_source_519 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_524 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (c₁ : Nat), ((NatModel.addition c d c₁) → (∀ (n : Nat) (x : Nat) (y : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication n d x a y) → (∀ (e : Nat), ((NatModel.multiplication b x e) → (gl_existence16 e y NatModel.addition NatModel.domain NatModel.multiplication n c₁ x a))))))))) := by
  exact GLExport.FTA.fta_source_524 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_525 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (c₁ : Nat), ((NatModel.addition c d c₁) → (∀ (n : Nat) (x : Nat) (y : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication n a x d y) → (∀ (e : Nat), ((NatModel.multiplication b y e) → (gl_existence17 x e NatModel.addition NatModel.domain NatModel.multiplication n a c₁ y))))))))) := by
  exact GLExport.FTA.fta_source_525 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_541 : (∀ (a : Nat) (b : Nat), ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a b) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n b) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a n))))) := by
  exact GLExport.FTA.fta_source_541 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_545 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 2 c) → (NatModel.addition a a c))) := by
  exact GLExport.FTA.fta_source_545 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_551 : (∀ (n : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition n f g) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 n p) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication g 0 n p))))) := by
  exact GLExport.FTA.fta_source_551 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_562 : (∀ (a : Nat) (n : Nat) (P : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a n P) → (∀ (Q : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a n Q) → (∀ (x : Nat) (y : Nat), ((P x y) → (gl_existence0 NatModel.domain x Q))))))) := by
  exact GLExport.FTA.fta_source_562 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_567 : (∀ (n : Nat) (m : Nat) (p : Nat), ((gl_residual n m p NatModel.addition) → (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.multiplication p c d) → (gl_existence54 n a NatModel.multiplication b m NatModel.addition d))))))) := by
  exact GLExport.FTA.fta_source_567 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_120 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((1 = c) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_120 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_123 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (a = b)) → (gl_preorder NatModel.domain NatModel.addition 1 c)))) := by
  exact GLExport.FTA.fta_source_123 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_126 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (b = c)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_126 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_131 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → ((¬ (gl_preorder NatModel.domain NatModel.addition d b)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))))) := by
  exact GLExport.FTA.fta_source_131 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_133 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or16 NatModel.domain NatModel.multiplication b c))) := by
  exact GLExport.FTA.fta_source_133 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_134 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or16 NatModel.domain NatModel.multiplication b c))) := by
  exact GLExport.FTA.fta_source_134 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_136 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or25 NatModel.domain NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_136 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_137 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or25 NatModel.domain NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_137 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_139 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 NatModel.domain NatModel.multiplication c b 1 a))) := by
  exact GLExport.FTA.fta_source_139 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_140 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 NatModel.domain NatModel.multiplication c b 1 a))) := by
  exact GLExport.FTA.fta_source_140 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_142 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.addition m n) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_142 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_146 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → ((gl_preorder NatModel.domain NatModel.addition b d) → (gl_preorder NatModel.domain NatModel.addition e a)))))) := by
  exact GLExport.FTA.fta_source_146 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_151 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication c m) → (gl_preorder NatModel.domain NatModel.multiplication b m))))) := by
  exact GLExport.FTA.fta_source_151 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_156 : (∀ (c : Nat) (a : Nat), ((¬ (c = a)) → (∀ (b : Nat), ((NatModel.multiplication a b c) → (gl_preorder NatModel.domain NatModel.addition 1 a))))) := by
  exact GLExport.FTA.fta_source_156 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_160 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n x) → (gl_strictOrder NatModel.domain NatModel.addition n y))))) := by
  exact GLExport.FTA.fta_source_160 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_162 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition y m) → (¬ (x = m)))))) := by
  exact GLExport.FTA.fta_source_162 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_168 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.addition 1 y) → (¬ (x = y))))) := by
  exact GLExport.FTA.fta_source_168 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_169 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_169 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_174 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((gl_preorder NatModel.domain NatModel.addition 2 n) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_174 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_175 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 x)) → (1 = y)))) := by
  exact GLExport.FTA.fta_source_175 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_176 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((¬ (1 = y)) → (gl_preorder NatModel.domain NatModel.addition 1 x)))) := by
  exact GLExport.FTA.fta_source_176 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_181 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_strictOrder NatModel.domain NatModel.addition b c) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_181 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_182 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b c)) → (gl_strictOrder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_182 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_188 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or27 NatModel.domain NatModel.addition b a c))) := by
  exact GLExport.FTA.fta_source_188 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_189 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or27 NatModel.domain NatModel.addition b a c))) := by
  exact GLExport.FTA.fta_source_189 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_210 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or15 NatModel.domain NatModel.addition n m 0))) := by
  exact GLExport.FTA.fta_source_210 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_211 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or15 NatModel.domain NatModel.addition n m 0))) := by
  exact GLExport.FTA.fta_source_211 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_214 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication m n) → (¬ (1 = n))))) := by
  exact GLExport.FTA.fta_source_214 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_215 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((1 = m) → (gl_preorder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_215 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_226 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_strictOrder NatModel.domain NatModel.addition m n) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_226 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_230 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.addition 1 x) → (gl_preorder NatModel.domain NatModel.addition 2 y)))) := by
  exact GLExport.FTA.fta_source_230 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_238 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or21 NatModel.domain NatModel.addition n m 1))) := by
  exact GLExport.FTA.fta_source_238 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_240 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or21 NatModel.domain NatModel.addition n m 1))) := by
  exact GLExport.FTA.fta_source_240 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_244 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_244 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_245 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_245 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_246 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition a b)) → (gl_preorder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_246 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_249 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_249 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_256 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication m n) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_256 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_260 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (¬ (1 = c))))) := by
  exact GLExport.FTA.fta_source_260 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_276 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 1 c)))) := by
  exact GLExport.FTA.fta_source_276 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_282 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or24 NatModel.domain NatModel.addition n m 0))) := by
  exact GLExport.FTA.fta_source_282 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_283 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or24 NatModel.domain NatModel.addition n m 0))) := by
  exact GLExport.FTA.fta_source_283 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_284 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((¬ (gl_preorder NatModel.domain NatModel.addition m n)) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_284 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_289 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or21 NatModel.domain NatModel.addition m n 0))) := by
  exact GLExport.FTA.fta_source_289 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_293 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or21 NatModel.domain NatModel.addition m n 0))) := by
  exact GLExport.FTA.fta_source_293 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_299 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or16 NatModel.domain NatModel.addition n m))) := by
  exact GLExport.FTA.fta_source_299 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_300 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or16 NatModel.domain NatModel.addition n m))) := by
  exact GLExport.FTA.fta_source_300 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_309 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or31 NatModel.domain NatModel.multiplication c b NatModel.addition a))) := by
  exact GLExport.FTA.fta_source_309 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_310 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or31 NatModel.domain NatModel.multiplication c b NatModel.addition a))) := by
  exact GLExport.FTA.fta_source_310 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_311 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (¬ (1 = c))))) := by
  exact GLExport.FTA.fta_source_311 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_315 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication e c)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))))) := by
  exact GLExport.FTA.fta_source_315 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_319 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or22 NatModel.domain NatModel.multiplication 2 c NatModel.addition b))) := by
  exact GLExport.FTA.fta_source_319 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_320 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or22 NatModel.domain NatModel.multiplication 2 c NatModel.addition b))) := by
  exact GLExport.FTA.fta_source_320 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_321 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (gl_preorder NatModel.domain NatModel.addition 1 c)))) := by
  exact GLExport.FTA.fta_source_321 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_323 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_323 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_329 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication 2 a)) → (gl_preorder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_329 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_333 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or24 NatModel.domain NatModel.multiplication m n 0))) := by
  exact GLExport.FTA.fta_source_333 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_334 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or24 NatModel.domain NatModel.multiplication m n 0))) := by
  exact GLExport.FTA.fta_source_334 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_335 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_strictOrder NatModel.domain NatModel.addition m n) → (gl_preorder NatModel.domain NatModel.addition 1 m)))) := by
  exact GLExport.FTA.fta_source_335 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_340 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or21 NatModel.domain NatModel.multiplication m n 0))) := by
  exact GLExport.FTA.fta_source_340 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_341 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or21 NatModel.domain NatModel.multiplication m n 0))) := by
  exact GLExport.FTA.fta_source_341 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_343 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition c b) → (gl_preorder NatModel.domain NatModel.multiplication 2 a)))) := by
  exact GLExport.FTA.fta_source_343 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_346 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or23 NatModel.domain NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_346 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_347 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or23 NatModel.domain NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_347 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_391 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication b a) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_391 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_400 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition a b)) → (gl_preorder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_400 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_412 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (1 = n)))))) := by
  exact GLExport.FTA.fta_source_412 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_413 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (gl_preorder NatModel.domain NatModel.addition 1 m))) := by
  exact GLExport.FTA.fta_source_413 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_417 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (1 = n))))) := by
  exact GLExport.FTA.fta_source_417 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_423 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → (gl_or15 NatModel.domain NatModel.addition 2 m 0))) := by
  exact GLExport.FTA.fta_source_423 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_424 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → (gl_or15 NatModel.domain NatModel.addition 2 m 0))) := by
  exact GLExport.FTA.fta_source_424 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_467 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (k : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 k f) → (m = k))))) := by
  exact GLExport.FTA.fta_source_467 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_473 : (∀ (b : Nat), ((NatModel.domain b) → (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_ordered NatModel.domain NatModel.addition f))))) := by
  exact GLExport.FTA.fta_source_473 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_481 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication p m)) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication p m))))) := by
  exact GLExport.FTA.fta_source_481 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_488 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n p) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or8 n 1 NatModel.domain NatModel.multiplication p m))))))) := by
  exact GLExport.FTA.fta_source_488 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_491 : (∀ (M : GLSet Nat), ((gl_EnumerationSet1 0 M) → (gl_interval NatModel.domain NatModel.addition 0 0 M))) := by
  exact GLExport.FTA.fta_source_491 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_496 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_preorder NatModel.domain NatModel.addition 1 n)))) := by
  exact GLExport.FTA.fta_source_496 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_514 : (∀ (d : Nat) (a : Nat) (b : Nat), ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication d a b) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication d m) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication m a b))))) := by
  exact GLExport.FTA.fta_source_514 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_518 : (∀ (a : Nat) (b : Nat), ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 a b) → (∀ (c : Nat) (d : Nat), ((NatModel.multiplication c a d) → (∀ (e : Nat), ((NatModel.multiplication c b e) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication c d e))))))) := by
  exact GLExport.FTA.fta_source_518 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_521 : (∀ (a : Nat) (d : Nat), ((gl_remainder NatModel.domain NatModel.addition NatModel.multiplication a d 0) → (gl_preorder NatModel.domain NatModel.multiplication d a))) := by
  exact GLExport.FTA.fta_source_521 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_526 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (b : Nat) (c : Nat), ((NatModel.addition m b c) → (∀ (d : Nat), ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication d n b) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication d c n))))))) := by
  exact GLExport.FTA.fta_source_526 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_534 : (∀ (b : Nat) (c : Nat), ((NatModel.addition 1 b c) → (∀ (n : Nat) (a₁ : Nat) (a : Nat) (d : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication n a₁ a c d) → (∀ (e : Nat), ((NatModel.multiplication b d e) → (∀ (c₁ : Nat), ((NatModel.multiplication b a c₁) → (gl_existence38 e n NatModel.addition NatModel.domain NatModel.multiplication c a₁ c₁))))))))) := by
  exact GLExport.FTA.fta_source_534 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_547 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication n b c) → (∀ (d : Nat), ((NatModel.multiplication m b d) → (gl_preorder NatModel.domain NatModel.addition c d))))))) := by
  exact GLExport.FTA.fta_source_547 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_549 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.addition m k) → (∀ (c : Nat), ((NatModel.multiplication m k c) → (∀ (d : Nat), ((NatModel.multiplication n n d) → (gl_preorder NatModel.domain NatModel.addition d c)))))))))) := by
  exact GLExport.FTA.fta_source_549 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_552 : (∀ (f : GLBinaryRelation Nat) (m : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → (gl_existence55 NatModel.domain NatModel.addition m f NatModel.successor NatModel.multiplication 0 p))) := by
  exact GLExport.FTA.fta_source_552 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_555 : (∀ (a : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a y f) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → (gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a x g))))))) := by
  exact GLExport.FTA.fta_source_555 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_557 : (∀ (f : GLBinaryRelation Nat) (y : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 y p) → (∀ (x : Nat), ((NatModel.successor x y) → (gl_existence44 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x))))) := by
  exact GLExport.FTA.fta_source_557 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_568 : (∀ (n : Nat) (m : Nat) (p : Nat), ((gl_residual n m p NatModel.addition) → (∀ (c : Nat), ((NatModel.addition n m c) → (∀ (a : Nat), ((NatModel.multiplication p c a) → (∀ (d : Nat), ((NatModel.multiplication n n d) → (∀ (e : Nat), ((NatModel.multiplication m m e) → (NatModel.addition a e d))))))))))) := by
  exact GLExport.FTA.fta_source_568 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_124 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or8 a b NatModel.domain NatModel.addition 1 c))) := by
  exact GLExport.FTA.fta_source_124 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_125 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or8 a b NatModel.domain NatModel.addition 1 c))) := by
  exact GLExport.FTA.fta_source_125 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_127 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_strictOrder NatModel.domain NatModel.addition b c) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_127 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_129 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n y) → (gl_preorder NatModel.domain NatModel.addition n x))))) := by
  exact GLExport.FTA.fta_source_129 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_143 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → (gl_or26 NatModel.domain NatModel.addition d b 1 a))))) := by
  exact GLExport.FTA.fta_source_143 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_144 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → (gl_or26 NatModel.domain NatModel.addition d b 1 a))))) := by
  exact GLExport.FTA.fta_source_144 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_147 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((gl_preorder NatModel.domain NatModel.addition c e) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_147 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_152 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → (¬ (1 = n))))) := by
  exact GLExport.FTA.fta_source_152 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_157 : (∀ (n : Nat) (m : Nat), ((¬ (n = m)) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_preorder NatModel.domain NatModel.addition 1 n)))) := by
  exact GLExport.FTA.fta_source_157 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_163 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → ((gl_preorder NatModel.domain NatModel.addition 2 m) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_163 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_164 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (gl_strictOrder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_164 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_177 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_or33 1 y NatModel.domain NatModel.addition x))) := by
  exact GLExport.FTA.fta_source_177 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_178 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_or33 1 y NatModel.domain NatModel.addition x))) := by
  exact GLExport.FTA.fta_source_178 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_183 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_183 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_191 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition 2 b) → ((gl_preorder NatModel.domain NatModel.addition 1 c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_191 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_196 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition x m) → (gl_preorder NatModel.domain NatModel.addition y m))))) := by
  exact GLExport.FTA.fta_source_196 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_197 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_strictOrder NatModel.domain NatModel.addition x y))) := by
  exact GLExport.FTA.fta_source_197 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_198 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or16 NatModel.domain NatModel.multiplication m n))) := by
  exact GLExport.FTA.fta_source_198 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_201 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or16 NatModel.domain NatModel.multiplication m n))) := by
  exact GLExport.FTA.fta_source_201 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_216 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or24 NatModel.domain NatModel.addition m n 1))) := by
  exact GLExport.FTA.fta_source_216 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_217 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or24 NatModel.domain NatModel.addition m n 1))) := by
  exact GLExport.FTA.fta_source_217 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_224 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.multiplication x y) → (1 = x)))) := by
  exact GLExport.FTA.fta_source_224 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_229 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.multiplication m n) → (¬ (1 = n))))) := by
  exact GLExport.FTA.fta_source_229 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_231 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 m)) → (1 = m)))) := by
  exact GLExport.FTA.fta_source_231 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_232 : (∀ (m : Nat), ((¬ (1 = m)) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_preorder NatModel.domain NatModel.addition 2 m)))) := by
  exact GLExport.FTA.fta_source_232 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_239 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 2 n) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_239 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_247 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or28 NatModel.domain NatModel.addition b c a))) := by
  exact GLExport.FTA.fta_source_247 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_248 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or28 NatModel.domain NatModel.addition b c a))) := by
  exact GLExport.FTA.fta_source_248 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_250 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or26 NatModel.domain NatModel.addition c b 1 a))) := by
  exact GLExport.FTA.fta_source_250 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_255 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or26 NatModel.domain NatModel.addition c b 1 a))) := by
  exact GLExport.FTA.fta_source_255 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_257 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or24 NatModel.domain NatModel.addition m n 0))) := by
  exact GLExport.FTA.fta_source_257 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_258 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or24 NatModel.domain NatModel.addition m n 0))) := by
  exact GLExport.FTA.fta_source_258 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_261 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or24 NatModel.domain NatModel.addition c b 1))) := by
  exact GLExport.FTA.fta_source_261 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_266 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or24 NatModel.domain NatModel.addition c b 1))) := by
  exact GLExport.FTA.fta_source_266 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_277 : (∀ (m : Nat) (n : Nat), ((¬ (m = n)) → ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_preorder NatModel.domain NatModel.addition 1 m)))) := by
  exact GLExport.FTA.fta_source_277 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_285 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or20 NatModel.domain NatModel.addition m n))) := by
  exact GLExport.FTA.fta_source_285 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_286 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or20 NatModel.domain NatModel.addition m n))) := by
  exact GLExport.FTA.fta_source_286 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_290 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication c b) → (gl_preorder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_290 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_312 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.addition m n) → (¬ (1 = n))))) := by
  exact GLExport.FTA.fta_source_312 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_316 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → (gl_or29 NatModel.domain NatModel.multiplication e c NatModel.addition 1 a))))) := by
  exact GLExport.FTA.fta_source_316 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_317 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → (gl_or29 NatModel.domain NatModel.multiplication e c NatModel.addition 1 a))))) := by
  exact GLExport.FTA.fta_source_317 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_330 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or29 NatModel.domain NatModel.multiplication 2 a NatModel.addition b c))) := by
  exact GLExport.FTA.fta_source_330 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_331 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or29 NatModel.domain NatModel.multiplication 2 a NatModel.addition b c))) := by
  exact GLExport.FTA.fta_source_331 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_336 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (gl_or22 NatModel.domain NatModel.multiplication m n NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_336 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_337 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (gl_or22 NatModel.domain NatModel.multiplication m n NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_337 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_385 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.multiplication y x) → (0 = x)))) := by
  exact GLExport.FTA.fta_source_385 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_390 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_strictOrder NatModel.domain NatModel.addition a d) → (gl_preorder NatModel.domain NatModel.multiplication d b)))))) := by
  exact GLExport.FTA.fta_source_390 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_395 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_strictOrder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_395 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_398 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.addition 2 y) → (gl_preorder NatModel.domain NatModel.addition 1 x)))) := by
  exact GLExport.FTA.fta_source_398 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_401 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or38 NatModel.domain NatModel.addition a b c))) := by
  exact GLExport.FTA.fta_source_401 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_402 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or38 NatModel.domain NatModel.addition a b c))) := by
  exact GLExport.FTA.fta_source_402 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_418 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (1 = n))))) := by
  exact GLExport.FTA.fta_source_418 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_446 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.multiplication m k) → (gl_preorder NatModel.domain NatModel.multiplication n k))))) := by
  exact GLExport.FTA.fta_source_446 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_474 : (∀ (b : Nat), ((NatModel.domain b) → (gl_existence25 0 b NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_474 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_492 : (gl_existence26 0 NatModel.domain NatModel.addition) := by
  exact GLExport.FTA.fta_source_492 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_535 : (∀ (b : Nat) (c : Nat), ((NatModel.addition 1 b c) → (∀ (n : Nat) (a : Nat) (x : Nat) (y : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication n a x c y) → (gl_existence40 b y NatModel.multiplication x n NatModel.addition NatModel.domain c a))))) := by
  exact GLExport.FTA.fta_source_535 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_556 : (∀ (a : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a y f) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → (gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a x p))))))) := by
  exact GLExport.FTA.fta_source_556 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_561 : (∀ (a : Nat) (y : Nat) (P : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a y P) → (∀ (x : Nat), ((NatModel.successor x y) → (gl_existence56 NatModel.domain NatModel.addition x P NatModel.successor 0 1 a))))) := by
  exact GLExport.FTA.fta_source_561 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_158 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or9 n m NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_158 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_159 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or9 n m NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_159 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_165 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication m n)) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_165 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_184 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or39 NatModel.domain NatModel.multiplication n m NatModel.addition))) := by
  exact GLExport.FTA.fta_source_184 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_185 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or39 NatModel.domain NatModel.multiplication n m NatModel.addition))) := by
  exact GLExport.FTA.fta_source_185 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_199 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_199 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_200 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.addition 1 n) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_200 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_235 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 c) → ((gl_strictOrder NatModel.domain NatModel.addition b a) → (gl_preorder NatModel.domain NatModel.addition 2 a))))) := by
  exact GLExport.FTA.fta_source_235 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_236 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_or15 NatModel.domain NatModel.addition 2 m 1))) := by
  exact GLExport.FTA.fta_source_236 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_237 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_or15 NatModel.domain NatModel.addition 2 m 1))) := by
  exact GLExport.FTA.fta_source_237 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_241 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or24 NatModel.domain NatModel.multiplication m n 1))) := by
  exact GLExport.FTA.fta_source_241 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_242 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or24 NatModel.domain NatModel.multiplication m n 1))) := by
  exact GLExport.FTA.fta_source_242 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_251 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 2 a)))) := by
  exact GLExport.FTA.fta_source_251 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_252 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 a)) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_252 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_265 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.multiplication 2 n) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_265 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_269 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition b a)) → (¬ (1 = c))))) := by
  exact GLExport.FTA.fta_source_269 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_272 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 2 c)))) := by
  exact GLExport.FTA.fta_source_272 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_273 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 c)) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_273 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_278 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or9 m n NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_278 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_279 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or9 m n NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_279 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_291 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.multiplication m n) → (n = m)))) := by
  exact GLExport.FTA.fta_source_291 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_292 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.multiplication n m) → (¬ (gl_strictOrder NatModel.domain NatModel.multiplication m n)))) := by
  exact GLExport.FTA.fta_source_292 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_302 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (n = m)))))) := by
  exact GLExport.FTA.fta_source_302 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_303 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_303 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_304 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.multiplication 2 n) → (¬ (n = m))))) := by
  exact GLExport.FTA.fta_source_304 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_313 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or24 NatModel.domain NatModel.multiplication m n 1))) := by
  exact GLExport.FTA.fta_source_313 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_314 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or24 NatModel.domain NatModel.multiplication m n 1))) := by
  exact GLExport.FTA.fta_source_314 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_325 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 c)) → (gl_preorder NatModel.domain NatModel.multiplication c b)))) := by
  exact GLExport.FTA.fta_source_325 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_326 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (gl_preorder NatModel.domain NatModel.addition 2 c)))) := by
  exact GLExport.FTA.fta_source_326 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_349 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (gl_preorder NatModel.domain NatModel.addition m n)))))) := by
  exact GLExport.FTA.fta_source_349 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_362 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (m = n)))))) := by
  exact GLExport.FTA.fta_source_362 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_386 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication c b) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_386 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_396 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or20 NatModel.domain NatModel.addition n m))) := by
  exact GLExport.FTA.fta_source_396 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_397 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or20 NatModel.domain NatModel.addition n m))) := by
  exact GLExport.FTA.fta_source_397 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_399 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 b) → ((gl_preorder NatModel.domain NatModel.addition 1 c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_399 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_414 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition 2 b) → ((gl_preorder NatModel.domain NatModel.addition 2 c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_414 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_416 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 b) → ((gl_preorder NatModel.domain NatModel.addition 2 c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_416 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_419 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or24 NatModel.domain NatModel.multiplication n m 1))) := by
  exact GLExport.FTA.fta_source_419 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_420 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or24 NatModel.domain NatModel.multiplication n m 1))) := by
  exact GLExport.FTA.fta_source_420 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_434 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (∀ (L : GLSet Nat), ((gl_addToSet M y L) → (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.FTA.fta_source_434 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_447 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication m b c) → (gl_preorder NatModel.domain NatModel.multiplication n c))))) := by
  exact GLExport.FTA.fta_source_447 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_452 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (∀ (z : Nat), ((f y z) → (∀ (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → (gl_appendToSequence y z g f))))))))) := by
  exact GLExport.FTA.fta_source_452 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_461 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (z : Nat), ((f x z) → ((gl_ordered NatModel.domain NatModel.addition f) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n z) → (∀ (g : GLBinaryRelation Nat), ((gl_appendToSequence y n f g) → (gl_ordered NatModel.domain NatModel.addition g)))))))))))) := by
  exact GLExport.FTA.fta_source_461 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_471 : (∀ (a : Nat), ((NatModel.domain a) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_existence18 NatModel.domain NatModel.addition NatModel.multiplication a m))))) := by
  exact GLExport.FTA.fta_source_471 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_489 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n p) → ((gl_preorder NatModel.domain NatModel.addition 2 n) → (n = p)))))) := by
  exact GLExport.FTA.fta_source_489 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_493 : (∀ (b : Nat), ((NatModel.domain b) → (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_sequence NatModel.domain NatModel.addition 0 0 f))))) := by
  exact GLExport.FTA.fta_source_493 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_497 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition 2 a) → ((gl_preorder NatModel.domain NatModel.addition 1 c) → (gl_strictOrder NatModel.domain NatModel.addition b c))))) := by
  exact GLExport.FTA.fta_source_497 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_501 : (∀ (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition 0 m) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (y : Nat), ((f m y) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → (gl_strictOrder NatModel.domain NatModel.addition y p)))))))))) := by
  exact GLExport.FTA.fta_source_501 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_502 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (∀ (z : Nat), ((f y z) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → (∀ (q : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 y q) → (NatModel.multiplication p z q))))))))))) := by
  exact GLExport.FTA.fta_source_502 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_536 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (d : Nat) (b : Nat), ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication d m b) → (gl_linSol NatModel.domain NatModel.addition NatModel.multiplication d m b))))) := by
  exact GLExport.FTA.fta_source_536 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_550 : (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 1 f) → ((gl_sequence NatModel.domain NatModel.addition 0 0 f) → (∀ (a : Nat), ((NatModel.domain a) → (gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a 0 f)))))) := by
  exact GLExport.FTA.fta_source_550 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_166 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or37 NatModel.domain NatModel.multiplication m n NatModel.addition))) := by
  exact GLExport.FTA.fta_source_166 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_167 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or37 NatModel.domain NatModel.multiplication m n NatModel.addition))) := by
  exact GLExport.FTA.fta_source_167 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_253 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or26 NatModel.domain NatModel.addition c b 2 a))) := by
  exact GLExport.FTA.fta_source_253 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_254 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or26 NatModel.domain NatModel.addition c b 2 a))) := by
  exact GLExport.FTA.fta_source_254 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_262 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b a)) → (¬ (1 = c))))) := by
  exact GLExport.FTA.fta_source_262 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_270 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 NatModel.domain NatModel.addition b a 1 c))) := by
  exact GLExport.FTA.fta_source_270 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_271 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 NatModel.domain NatModel.addition b a 1 c))) := by
  exact GLExport.FTA.fta_source_271 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_274 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or28 NatModel.domain NatModel.addition c b 2))) := by
  exact GLExport.FTA.fta_source_274 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_275 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or28 NatModel.domain NatModel.addition c b 2))) := by
  exact GLExport.FTA.fta_source_275 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_327 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or30 NatModel.domain NatModel.multiplication c b NatModel.addition 2))) := by
  exact GLExport.FTA.fta_source_327 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_328 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or30 NatModel.domain NatModel.multiplication c b NatModel.addition 2))) := by
  exact GLExport.FTA.fta_source_328 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_350 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or35 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_350 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_351 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or35 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_351 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_352 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((¬ (gl_preorder NatModel.domain NatModel.addition d a)) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_352 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_356 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition n m)) → ((¬ (n = m)) → (gl_strictOrder NatModel.domain NatModel.addition m n))))))) := by
  exact GLExport.FTA.fta_source_356 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_359 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition a e)) → (gl_preorder NatModel.domain NatModel.addition b d)))))) := by
  exact GLExport.FTA.fta_source_359 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_364 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_364 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_382 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition a d)) → (gl_strictOrder NatModel.domain NatModel.addition d a)))))) := by
  exact GLExport.FTA.fta_source_382 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_387 : (∀ (m : Nat), ((NatModel.domain m) → ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_387 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_435 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence28 M y NatModel.domain NatModel.addition 0))))) := by
  exact GLExport.FTA.fta_source_435 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_450 : (∀ (k : Nat) (D : GLSet Nat), ((gl_divisorSet NatModel.domain NatModel.addition NatModel.multiplication 2 k D) → (∀ (m : Nat), ((gl_minimum NatModel.domain NatModel.addition D m) → (gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 m))))) := by
  exact GLExport.FTA.fta_source_450 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_453 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (∀ (z : Nat), ((f y z) → (gl_existence31 NatModel.domain NatModel.addition x f y z))))))) := by
  exact GLExport.FTA.fta_source_453 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_462 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (z : Nat), ((f x z) → ((gl_ordered NatModel.domain NatModel.addition f) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n z) → (gl_existence29 y n f NatModel.domain NatModel.addition)))))))))) := by
  exact GLExport.FTA.fta_source_462 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_472 : (∀ (a : Nat), ((NatModel.domain a) → (∀ (b : Nat), ((NatModel.domain b) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a b) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 a b)))))) := by
  exact GLExport.FTA.fta_source_472 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_494 : (∀ (b : Nat), ((NatModel.domain b) → (gl_existence27 0 b NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_494 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_527 : (∀ (a : Nat), ((NatModel.domain a) → (∀ (b : Nat), ((NatModel.domain b) → (gl_bezGcd NatModel.domain NatModel.addition NatModel.multiplication a b))))) := by
  exact GLExport.FTA.fta_source_527 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_546 : (∀ (a : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a 1 p) → (p = a))) := by
  exact GLExport.FTA.fta_source_546 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_558 : (∀ (a : Nat) (y : Nat) (P : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a y P) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication P 0 y p) → (gl_existence45 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication P 0 x a p))))))) := by
  exact GLExport.FTA.fta_source_558 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_563 : (∀ (a : Nat) (n : Nat) (P : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a n P) → (∀ (Q : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a n Q) → (∀ (x : Nat) (y : Nat), ((P x y) → (Q x y))))))) := by
  exact GLExport.FTA.fta_source_563 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_578 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → (∀ (q : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m q) → (p = q))))))) := by
  exact GLExport.FTA.fta_source_578 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_263 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 NatModel.domain NatModel.multiplication b a 1 c))) := by
  exact GLExport.FTA.fta_source_263 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_264 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 NatModel.domain NatModel.multiplication b a 1 c))) := by
  exact GLExport.FTA.fta_source_264 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_353 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition e c)) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_353 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_357 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or41 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_357 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_358 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or41 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_358 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_360 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → (gl_or40 NatModel.domain NatModel.addition a e b d))))) := by
  exact GLExport.FTA.fta_source_360 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_361 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → (gl_or40 NatModel.domain NatModel.addition a e b d))))) := by
  exact GLExport.FTA.fta_source_361 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_365 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication a d)) → (gl_preorder NatModel.domain NatModel.addition b d)))))) := by
  exact GLExport.FTA.fta_source_365 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_368 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication d b)) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))) := by
  exact GLExport.FTA.fta_source_368 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_369 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication a d)) → (gl_preorder NatModel.domain NatModel.multiplication d b)))))) := by
  exact GLExport.FTA.fta_source_369 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_372 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication 2 b)) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))) := by
  exact GLExport.FTA.fta_source_372 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_373 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication a d)) → (gl_preorder NatModel.domain NatModel.multiplication 2 b)))))) := by
  exact GLExport.FTA.fta_source_373 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_376 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition b d)) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_376 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_379 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication d b)) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_379 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_383 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or20 NatModel.domain NatModel.addition a d))))) := by
  exact GLExport.FTA.fta_source_383 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_394 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or20 NatModel.domain NatModel.addition a d))))) := by
  exact GLExport.FTA.fta_source_394 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_403 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication a d)) → (gl_strictOrder NatModel.domain NatModel.addition b d)))))) := by
  exact GLExport.FTA.fta_source_403 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_404 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition b d)) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))) := by
  exact GLExport.FTA.fta_source_404 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_411 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))) := by
  exact GLExport.FTA.fta_source_411 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_436 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (a : Nat), ((NatModel.domain a) → (∀ (g : GLBinaryRelation Nat), ((gl_appendToSequence y a f g) → (gl_sequence NatModel.domain NatModel.addition 0 y g))))))))) := by
  exact GLExport.FTA.fta_source_436 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_475 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (X : GLSet Nat), ((gl_subset X NatModel.domain) → ((¬ (gl_hasMinimum NatModel.domain NatModel.addition X)) → (∀ (n : Nat), ((X n) → (¬ (gl_preorder NatModel.domain NatModel.addition n m))))))))) := by
  exact GLExport.FTA.fta_source_475 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_495 : (∀ (b : Nat), ((NatModel.domain b) → (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 0 b))))) := by
  exact GLExport.FTA.fta_source_495 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_531 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication m b c) → ((gl_preorder NatModel.domain NatModel.addition c m) → (gl_preorder NatModel.domain NatModel.addition b 1)))))) := by
  exact GLExport.FTA.fta_source_531 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_559 : (∀ (a : Nat) (y : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a y p) → (∀ (x : Nat), ((NatModel.successor x y) → (gl_existence48 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a x p))))) := by
  exact GLExport.FTA.fta_source_559 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_564 : (∀ (a : Nat) (n : Nat) (P : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a n P) → (∀ (Q : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a n Q) → (P = Q))))) := by
  exact GLExport.FTA.fta_source_564 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_354 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or40 NatModel.domain NatModel.addition e c a d))))) := by
  exact GLExport.FTA.fta_source_354 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_355 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or40 NatModel.domain NatModel.addition e c a d))))) := by
  exact GLExport.FTA.fta_source_355 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_366 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or22 NatModel.domain NatModel.multiplication a d NatModel.addition b))))) := by
  exact GLExport.FTA.fta_source_366 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_367 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or22 NatModel.domain NatModel.multiplication a d NatModel.addition b))))) := by
  exact GLExport.FTA.fta_source_367 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_370 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or28 NatModel.domain NatModel.multiplication d b a))))) := by
  exact GLExport.FTA.fta_source_370 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_371 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or28 NatModel.domain NatModel.multiplication d b a))))) := by
  exact GLExport.FTA.fta_source_371 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_374 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or26 NatModel.domain NatModel.multiplication 2 b a d))))) := by
  exact GLExport.FTA.fta_source_374 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_375 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or26 NatModel.domain NatModel.multiplication 2 b a d))))) := by
  exact GLExport.FTA.fta_source_375 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_377 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or32 NatModel.domain NatModel.addition b d a))))) := by
  exact GLExport.FTA.fta_source_377 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_378 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or32 NatModel.domain NatModel.addition b d a))))) := by
  exact GLExport.FTA.fta_source_378 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_380 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or30 NatModel.domain NatModel.multiplication d b NatModel.addition a))))) := by
  exact GLExport.FTA.fta_source_380 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_381 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or30 NatModel.domain NatModel.multiplication d b NatModel.addition a))))) := by
  exact GLExport.FTA.fta_source_381 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_384 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition d a)) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_384 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_405 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or43 NatModel.domain NatModel.multiplication a d NatModel.addition b))))) := by
  exact GLExport.FTA.fta_source_405 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_425 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or43 NatModel.domain NatModel.multiplication a d NatModel.addition b))))) := by
  exact GLExport.FTA.fta_source_425 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_437 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (a : Nat), ((NatModel.domain a) → (gl_existence33 y a f NatModel.domain NatModel.addition 0))))))) := by
  exact GLExport.FTA.fta_source_437 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_455 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → (∀ (q : Nat), ((gl_inSequence NatModel.domain q f) → (gl_preorder NatModel.domain NatModel.multiplication q p))))))) := by
  exact GLExport.FTA.fta_source_455 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_476 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (X : GLSet Nat), ((gl_subset X NatModel.domain) → (∀ (n : Nat), ((X n) → (gl_or44 NatModel.domain NatModel.addition X n m))))))) := by
  exact GLExport.FTA.fta_source_476 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_500 : (∀ (b : Nat), ((NatModel.domain b) → (gl_existence30 0 b NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication))) := by
  exact GLExport.FTA.fta_source_500 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_512 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication m b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication m d e) → (∀ (a : Nat) (c₁ : Nat), ((NatModel.multiplication c a c₁) → (∀ (b₁ : Nat), ((NatModel.multiplication e b₁ c₁) → (gl_existence42 b a NatModel.multiplication d b₁))))))))))) := by
  exact GLExport.FTA.fta_source_512 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_528 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (a : Nat) (e : Nat) (c : Nat), ((NatModel.multiplication a e c) → (∀ (b : Nat), ((NatModel.multiplication m b c) → (∀ (d : Nat), ((NatModel.multiplication m d e) → (NatModel.multiplication a d b))))))))) := by
  exact GLExport.FTA.fta_source_528 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_532 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (b : Nat) (d : Nat), ((gl_gcd NatModel.domain NatModel.addition NatModel.multiplication m b d) → (∀ (c : Nat), ((NatModel.multiplication d c m) → (∀ (e : Nat), ((NatModel.multiplication d e b) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c e))))))))) := by
  exact GLExport.FTA.fta_source_532 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_553 : (∀ (a : Nat) (n : Nat) (P : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a n P) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (g : GLBinaryRelation Nat), ((gl_appendToSequence y a P g) → (gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a y g))))))) := by
  exact GLExport.FTA.fta_source_553 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_560 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 m n p) → (gl_preorder NatModel.domain NatModel.addition 1 p))))) := by
  exact GLExport.FTA.fta_source_560 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_573 : (∀ (a : Nat), ((NatModel.domain a) → (gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a 0 1))) := by
  exact GLExport.FTA.fta_source_573 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_579 : (∀ (a : Nat) (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n p) → (∀ (q : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n q) → (p = q))))) := by
  exact GLExport.FTA.fta_source_579 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_392 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or40 NatModel.domain NatModel.addition d a c e))))) := by
  exact GLExport.FTA.fta_source_392 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_393 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or40 NatModel.domain NatModel.addition d a c e))))) := by
  exact GLExport.FTA.fta_source_393 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_407 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition d a)) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_407 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_458 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (a : Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence y a f g) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → (∀ (c : Nat), ((NatModel.multiplication p a c) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication g 0 y c))))))))))) := by
  exact GLExport.FTA.fta_source_458 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_464 : (∀ (k : Nat) (P : GLBinaryRelation Nat) (n : Nat), ((gl_primeFactorSeq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 k P n) → (∀ (m : Nat) (c : Nat), ((NatModel.multiplication m n c) → (∀ (M : GLSet Nat), ((gl_divisorSet NatModel.domain NatModel.addition NatModel.multiplication 2 c M) → ((gl_minimum NatModel.domain NatModel.addition M m) → (∀ (y : Nat), ((P k y) → (gl_preorder NatModel.domain NatModel.addition m y)))))))))) := by
  exact GLExport.FTA.fta_source_464 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_478 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (∀ (D : GLSet Nat), ((gl_divisorSet NatModel.domain NatModel.addition NatModel.multiplication 2 m D) → (gl_hasMinimum NatModel.domain NatModel.addition D))))) := by
  exact GLExport.FTA.fta_source_478 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_533 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (b : Nat) (d : Nat), ((gl_gcd NatModel.domain NatModel.addition NatModel.multiplication m b d) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication d m b))))) := by
  exact GLExport.FTA.fta_source_533 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_537 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (b : Nat) (d : Nat), ((gl_gcd NatModel.domain NatModel.addition NatModel.multiplication m b d) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.multiplication d k) → (gl_linSol NatModel.domain NatModel.addition NatModel.multiplication k m b))))))) := by
  exact GLExport.FTA.fta_source_537 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_544 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (∀ (z : Nat), ((f y z) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → (∀ (c : Nat), ((NatModel.multiplication p z c) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 y c))))))))))) := by
  exact GLExport.FTA.fta_source_544 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_548 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.addition m k) → (∀ (c : Nat), ((NatModel.multiplication n n c) → (∀ (d : Nat), ((NatModel.multiplication m k d) → (gl_preorder NatModel.domain NatModel.addition c d))))))))) := by
  exact GLExport.FTA.fta_source_548 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_565 : (∀ (a : Nat) (n : Nat) (P : GLBinaryRelation Nat), ((gl_powSeq NatModel.domain NatModel.successor NatModel.addition 0 1 a n P) → (∀ (y : Nat), ((NatModel.successor n y) → (gl_existence57 y a P NatModel.domain NatModel.successor NatModel.addition 0 1))))) := by
  exact GLExport.FTA.fta_source_565 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_408 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → (gl_or40 NatModel.domain NatModel.addition d a c e))))) := by
  exact GLExport.FTA.fta_source_408 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_409 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → (gl_or40 NatModel.domain NatModel.addition d a c e))))) := by
  exact GLExport.FTA.fta_source_409 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_459 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication p b c) → (gl_existence34 y b f NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 c))))))))) := by
  exact GLExport.FTA.fta_source_459 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_479 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (gl_existence32 NatModel.domain NatModel.addition NatModel.multiplication 2 m))) := by
  exact GLExport.FTA.fta_source_479 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_554 : (∀ (a : Nat) (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n p) → (∀ (y : Nat), ((NatModel.successor n y) → (gl_existence46 p a NatModel.multiplication NatModel.domain 0 NatModel.successor NatModel.addition 1 y))))) := by
  exact GLExport.FTA.fta_source_554 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_566 : (∀ (a : Nat) (y : Nat) (q : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a y q) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a x p) → (NatModel.multiplication p a q))))))) := by
  exact GLExport.FTA.fta_source_566 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_575 : (∀ (a : Nat) (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n p) → (∀ (y : Nat), ((NatModel.successor n y) → (gl_existence47 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a y))))) := by
  exact GLExport.FTA.fta_source_575 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_442 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (b : Nat) (c : Nat), ((NatModel.addition m b c) → ((gl_preorder NatModel.domain NatModel.multiplication n c) → (gl_preorder NatModel.domain NatModel.multiplication n b)))))) := by
  exact GLExport.FTA.fta_source_442 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_499 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (gl_hasPrimeFactorization NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m))) := by
  exact GLExport.FTA.fta_source_499 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_569 : (∀ (a : Nat) (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n p) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (c : Nat), ((NatModel.multiplication p a c) → (gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a y c))))))) := by
  exact GLExport.FTA.fta_source_569 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_576 : (∀ (a : Nat), ((NatModel.domain a) → (∀ (n : Nat), ((NatModel.domain n) → (gl_existence47 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n))))) := by
  exact GLExport.FTA.fta_source_576 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_444 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (∀ (b : Nat) (d : Nat), ((NatModel.multiplication b a d) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n c) → ((gl_preorder NatModel.domain NatModel.multiplication n d) → (gl_preorder NatModel.domain NatModel.multiplication n b)))))))) := by
  exact GLExport.FTA.fta_source_444 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_445 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (∀ (b : Nat) (d : Nat), ((NatModel.multiplication b c d) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n a) → ((gl_preorder NatModel.domain NatModel.multiplication n d) → (gl_preorder NatModel.domain NatModel.multiplication n b)))))))) := by
  exact GLExport.FTA.fta_source_445 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_509 : (∀ (c : Nat) (a : Nat) (b : Nat), ((gl_linSol NatModel.domain NatModel.addition NatModel.multiplication c a b) → (∀ (d : Nat), ((gl_gcd NatModel.domain NatModel.addition NatModel.multiplication a b d) → (gl_preorder NatModel.domain NatModel.multiplication d c))))) := by
  exact GLExport.FTA.fta_source_509 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_511 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (c : Nat) (a : Nat) (x : Nat) (y : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication c a x m y) → (∀ (d : Nat) (z : Nat), ((gl_bezEq NatModel.domain NatModel.addition NatModel.multiplication c a d m z) → (∀ (b : Nat), ((NatModel.addition x b d) → (∀ (e : Nat), ((NatModel.multiplication a b e) → (gl_existence41 y z NatModel.addition m e NatModel.multiplication))))))))))) := by
  exact GLExport.FTA.fta_source_511 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_515 : (∀ (a : Nat) (b : Nat) (m : Nat), ((gl_lcm NatModel.domain NatModel.addition NatModel.multiplication 1 a b m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.multiplication a k) → ((gl_preorder NatModel.domain NatModel.multiplication b k) → (∀ (r : Nat), ((gl_remainder NatModel.domain NatModel.addition NatModel.multiplication k m r) → (r = 0)))))))) := by
  exact GLExport.FTA.fta_source_515 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_520 : (∀ (a : Nat) (b : Nat) (d : Nat), ((gl_gcd NatModel.domain NatModel.addition NatModel.multiplication a b d) → (∀ (r : Nat), ((gl_remainder NatModel.domain NatModel.addition NatModel.multiplication a b r) → (gl_gcd NatModel.domain NatModel.addition NatModel.multiplication b r d))))) := by
  exact GLExport.FTA.fta_source_520 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_538 : (∀ (d : Nat) (a : Nat) (b : Nat), ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication d a b) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n a) → ((gl_preorder NatModel.domain NatModel.multiplication n b) → (gl_preorder NatModel.domain NatModel.multiplication n d)))))) := by
  exact GLExport.FTA.fta_source_538 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_571 : (∀ (a : Nat) (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n p) → (∀ (m : Nat) (q : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a m q) → (∀ (c : Nat), ((NatModel.addition n m c) → (∀ (d : Nat), ((NatModel.multiplication p q d) → (gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a c d))))))))) := by
  exact GLExport.FTA.fta_source_571 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_574 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 0 m 0))) := by
  exact GLExport.FTA.fta_source_574 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_580 : (∀ (a : Nat) (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n p) → (∀ (b : Nat) (q : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 b n q) → (∀ (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication p q d) → (gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 c n d))))))))) := by
  exact GLExport.FTA.fta_source_580 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_581 : (∀ (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 1 n p) → (p = 1))) := by
  exact GLExport.FTA.fta_source_581 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_448 : (∀ (a : Nat) (b : Nat), ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 a b) → (∀ (c : Nat) (d : Nat), ((NatModel.multiplication b c d) → ((gl_preorder NatModel.domain NatModel.multiplication a d) → (gl_preorder NatModel.domain NatModel.multiplication a c)))))) := by
  exact GLExport.FTA.fta_source_448 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_516 : (∀ (a : Nat) (b : Nat) (m : Nat), ((gl_lcm NatModel.domain NatModel.addition NatModel.multiplication 1 a b m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.multiplication a k) → ((gl_preorder NatModel.domain NatModel.multiplication b k) → (gl_remainder NatModel.domain NatModel.addition NatModel.multiplication k m 0)))))) := by
  exact GLExport.FTA.fta_source_516 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_522 : (∀ (a : Nat) (b : Nat) (m : Nat), ((gl_lcm NatModel.domain NatModel.addition NatModel.multiplication 1 a b m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.multiplication a k) → ((gl_preorder NatModel.domain NatModel.multiplication b k) → (gl_preorder NatModel.domain NatModel.multiplication m k)))))) := by
  exact GLExport.FTA.fta_source_522 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_539 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n k) → ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication n m k) → (gl_gcd NatModel.domain NatModel.addition NatModel.multiplication m k n)))))))) := by
  exact GLExport.FTA.fta_source_539 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_572 : (∀ (a : Nat) (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n p) → (∀ (c : Nat), ((NatModel.multiplication n 2 c) → (∀ (d : Nat), ((NatModel.multiplication p p d) → (gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a c d))))))) := by
  exact GLExport.FTA.fta_source_572 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_582 : (∀ (a : Nat) (n : Nat) (p : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a n p) → (∀ (b : Nat) (q : Nat), ((gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 p b q) → (∀ (c : Nat), ((NatModel.multiplication n b c) → (gl_power NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 a c q))))))) := by
  exact GLExport.FTA.fta_source_582 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_482 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication p c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication p a)) → (gl_preorder NatModel.domain NatModel.multiplication p b))))))) := by
  exact GLExport.FTA.fta_source_482 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_483 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication p c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication p b)) → (gl_preorder NatModel.domain NatModel.multiplication p a))))))) := by
  exact GLExport.FTA.fta_source_483 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_510 : (∀ (a : Nat) (b : Nat), ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a b) → (∀ (c : Nat) (d : Nat), ((NatModel.multiplication b c d) → ((gl_preorder NatModel.domain NatModel.multiplication a d) → (gl_preorder NatModel.domain NatModel.multiplication a c)))))) := by
  exact GLExport.FTA.fta_source_510 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_523 : (∀ (m : Nat) (c : Nat) (k : Nat), ((gl_lcm NatModel.domain NatModel.addition NatModel.multiplication 1 m c k) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (b : Nat), ((NatModel.multiplication n b c) → (∀ (d : Nat), ((NatModel.multiplication m b d) → (gl_preorder NatModel.domain NatModel.multiplication k d))))))))) := by
  exact GLExport.FTA.fta_source_523 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_529 : (∀ (a : Nat) (b : Nat), ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a b) → (∀ (c : Nat) (d : Nat), ((NatModel.multiplication c a d) → (∀ (e : Nat), ((NatModel.multiplication c b e) → (∀ (c₁ : Nat), ((NatModel.multiplication d b c₁) → (∀ (m : Nat), ((gl_lcm NatModel.domain NatModel.addition NatModel.multiplication 1 d e m) → (gl_preorder NatModel.domain NatModel.multiplication c₁ m))))))))))) := by
  exact GLExport.FTA.fta_source_529 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_530 : (∀ (a : Nat) (b : Nat) (d : Nat), ((gl_gcd NatModel.domain NatModel.addition NatModel.multiplication a b d) → (∀ (m : Nat), ((gl_lcm NatModel.domain NatModel.addition NatModel.multiplication 1 a b m) → (∀ (c : Nat), ((NatModel.multiplication a b c) → (NatModel.multiplication d m c))))))) := by
  exact GLExport.FTA.fta_source_530 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_540 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (∀ (b : Nat), ((NatModel.domain b) → (gl_existence43 NatModel.domain NatModel.addition NatModel.multiplication m b))))) := by
  exact GLExport.FTA.fta_source_540 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_542 : (∀ (a : Nat) (b : Nat), ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a b) → (∀ (c : Nat), ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a c) → (∀ (d : Nat), ((NatModel.multiplication b c d) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a d))))))) := by
  exact GLExport.FTA.fta_source_542 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_484 : (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication p c) → (gl_or45 NatModel.domain NatModel.multiplication p a b)))))) := by
  exact GLExport.FTA.fta_source_484 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_490 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → (∀ (q : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 q) → ((gl_preorder NatModel.domain NatModel.multiplication q p) → (gl_inSequence NatModel.domain q f))))))))) := by
  exact GLExport.FTA.fta_source_490 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_505 : (∀ (k : Nat) (P : GLBinaryRelation Nat) (n : Nat), ((gl_primeFactorSeq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 k P n) → (∀ (m : Nat) (Q : GLBinaryRelation Nat), ((gl_primeFactorSeq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m Q n) → (P = Q))))) := by
  exact GLExport.FTA.fta_source_505 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

end GLExport.NatResults
