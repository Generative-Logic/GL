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

theorem peano_source_000 : (∀ (a : Nat) (y : Nat) (d : Nat), ((NatModel.multiplication a y d) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((NatModel.successor b y) → (NatModel.addition c a d)))))) := by
  exact GLExport.peano_source_000 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_001 : (∀ (a : Nat) (y : Nat) (d : Nat), ((NatModel.addition a y d) → (∀ (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((NatModel.successor b y) → (NatModel.successor c d)))))) := by
  exact GLExport.peano_source_001 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_008 : (∀ (a : Nat) (c : Nat) (d : Nat), ((NatModel.addition a c d) → (∀ (b : Nat), ((NatModel.multiplication 0 b c) → (a = d))))) := by
  exact GLExport.peano_source_008 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_015 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → ((¬ (y = t)) → (¬ (x = z))))))) := by
  exact GLExport.peano_source_015 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_016 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → ((x = z) → (y = t)))))) := by
  exact GLExport.peano_source_016 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_019 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor z y) → (x = z))))) := by
  exact GLExport.peano_source_019 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_022 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 0 c) → (a = c))) := by
  exact GLExport.peano_source_022 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_036 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (c : Nat), ((NatModel.addition x 0 c) → (NatModel.successor c y))))) := by
  exact GLExport.peano_source_036 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_041 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor 0 z) → (NatModel.addition x z y))))) := by
  exact GLExport.peano_source_041 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_044 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (NatModel.addition x 1 y))) := by
  exact GLExport.peano_source_044 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_045 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (y : Nat), ((NatModel.successor b y) → (∀ (z : Nat), ((NatModel.successor c z) → (NatModel.addition a y z))))))) := by
  exact GLExport.peano_source_045 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_050 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 0 c) → (0 = c))) := by
  exact GLExport.peano_source_050 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_051 : (∀ (y : Nat) (c : Nat), ((NatModel.multiplication y 0 c) → (∀ (x : Nat), ((NatModel.successor x y) → (0 = c))))) := by
  exact GLExport.peano_source_051 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_079 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 0) → (a = b))) := by
  exact GLExport.peano_source_079 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_083 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (b : Nat), ((NatModel.addition y b 0) → (x = b))))) := by
  exact GLExport.peano_source_083 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_102 : (∀ (p : Nat), ((NatModel.domain p) → ((¬ (gl_inSequence NatModel.domain p NatModel.successor)) → (0 = p)))) := by
  exact GLExport.peano_source_102 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_002 : (∀ (a : Nat) (y : Nat) (t : Nat), ((NatModel.addition a y t) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor z t) → (NatModel.addition a x z))))))) := by
  exact GLExport.peano_source_002 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_003 : (∀ (c : Nat) (d : Nat) (c₁ : Nat), ((NatModel.addition c d c₁) → (∀ (a : Nat) (b : Nat), ((NatModel.addition a b c) → (∀ (e : Nat), ((NatModel.addition b d e) → (NatModel.addition a e c₁))))))) := by
  exact GLExport.peano_source_003 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_005 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.addition d b c) → (a = d))))) := by
  exact GLExport.peano_source_005 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_011 : (∀ (x : Nat) (t : Nat) (c : Nat), ((NatModel.addition x t c) → (∀ (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor z t) → (NatModel.addition y z c))))))) := by
  exact GLExport.peano_source_011 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_013 : (∀ (y : Nat) (b : Nat) (d : Nat), ((NatModel.addition y b d) → (∀ (a : Nat) (c : Nat), ((NatModel.addition a b c) → ((NatModel.successor a y) → (NatModel.successor c d)))))) := by
  exact GLExport.peano_source_013 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_017 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → (gl_or1 y t x z))))) := by
  exact GLExport.peano_source_017 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_018 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → (gl_or1 y t x z))))) := by
  exact GLExport.peano_source_018 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_020 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((NatModel.addition x 0 y) → (0 = x)))) := by
  exact GLExport.peano_source_020 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_023 : (∀ (b : Nat) (c : Nat), ((NatModel.addition 0 b c) → (b = c))) := by
  exact GLExport.peano_source_023 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_037 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 0 c) → (NatModel.addition 0 a c))) := by
  exact GLExport.peano_source_037 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_042 : (∀ (y : Nat) (z : Nat) (c : Nat), ((NatModel.addition y z c) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (t : Nat), ((NatModel.successor z t) → (NatModel.addition x t c))))))) := by
  exact GLExport.peano_source_042 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_052 : (∀ (b : Nat) (c : Nat), ((NatModel.multiplication 0 b c) → (0 = c))) := by
  exact GLExport.peano_source_052 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_056 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (NatModel.successor a c))) := by
  exact GLExport.peano_source_056 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_062 : (∀ (y : Nat) (b : Nat) (c : Nat), ((NatModel.addition y b c) → ((NatModel.successor 0 y) → (NatModel.successor b c)))) := by
  exact GLExport.peano_source_062 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_069 : (∀ (b : Nat) (c : Nat), ((NatModel.multiplication 0 b c) → (NatModel.multiplication b 0 c))) := by
  exact GLExport.peano_source_069 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_070 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 0 c) → (NatModel.multiplication 0 a c))) := by
  exact GLExport.peano_source_070 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_071 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 0) → (0 = b))) := by
  exact GLExport.peano_source_071 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_077 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 0) → (0 = a))) := by
  exact GLExport.peano_source_077 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_080 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((NatModel.successor c 1) → (a = b)))) := by
  exact GLExport.peano_source_080 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_091 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (a : Nat), ((NatModel.addition a y 1) → (x = a))))) := by
  exact GLExport.peano_source_091 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_103 : (∀ (p : Nat), ((NatModel.domain p) → (gl_or0 NatModel.domain p NatModel.successor 0))) := by
  exact GLExport.peano_source_103 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_105 : (∀ (p : Nat), ((NatModel.domain p) → (gl_or0 NatModel.domain p NatModel.successor 0))) := by
  exact GLExport.peano_source_105 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_004 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.addition m k) → (gl_preorder NatModel.domain NatModel.addition n k))))) := by
  exact GLExport.peano_source_004 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_006 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((NatModel.multiplication b y c) → (NatModel.multiplication b x a)))))) := by
  exact GLExport.peano_source_006 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_007 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 1) → (∀ (c : Nat), ((NatModel.addition c b 1) → (a = c))))) := by
  exact GLExport.peano_source_007 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_009 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication a d e) → (∀ (c₁ : Nat) (d₁ : Nat), ((NatModel.multiplication a c₁ d₁) → ((NatModel.addition b d c₁) → (NatModel.addition c e d₁)))))))) := by
  exact GLExport.peano_source_009 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_012 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition a d e) → (∀ (c₁ : Nat), ((NatModel.addition c d c₁) → (NatModel.addition e b c₁))))))) := by
  exact GLExport.peano_source_012 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_014 : (∀ (y : Nat) (b : Nat) (t : Nat), ((NatModel.addition y b t) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor z t) → (NatModel.addition x b z))))))) := by
  exact GLExport.peano_source_014 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_024 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 1 c) → (a = c))) := by
  exact GLExport.peano_source_024 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_025 : (∀ (b : Nat) (c : Nat), ((NatModel.addition 0 b c) → (NatModel.addition b 0 c))) := by
  exact GLExport.peano_source_025 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_046 : (∀ (y : Nat) (z : Nat) (c : Nat), ((NatModel.addition y z c) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (t : Nat), ((NatModel.successor z t) → (NatModel.addition t x c))))))) := by
  exact GLExport.peano_source_046 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_047 : (∀ (t : Nat) (x : Nat) (c : Nat), ((NatModel.addition t x c) → (∀ (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor z t) → (NatModel.addition y z c))))))) := by
  exact GLExport.peano_source_047 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_048 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (y : Nat), ((NatModel.successor a y) → (∀ (z : Nat), ((NatModel.successor c z) → (NatModel.addition y b z))))))) := by
  exact GLExport.peano_source_048 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_057 : (∀ (b : Nat) (c : Nat), ((NatModel.multiplication 1 b c) → (b = c))) := by
  exact GLExport.peano_source_057 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_059 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (NatModel.addition 1 x y))) := by
  exact GLExport.peano_source_059 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_063 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (b : Nat), ((NatModel.addition 1 b y) → (x = b))))) := by
  exact GLExport.peano_source_063 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_068 : (∀ (b : Nat) (c : Nat), ((NatModel.multiplication 0 b c) → (gl_preorder NatModel.domain NatModel.addition c b))) := by
  exact GLExport.peano_source_068 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_072 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 0) → (NatModel.multiplication b a 0))) := by
  exact GLExport.peano_source_072 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_073 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 1) → ((¬ (1 = b)) → (1 = a)))) := by
  exact GLExport.peano_source_073 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_076 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((NatModel.multiplication y x 0) → (0 = x)))) := by
  exact GLExport.peano_source_076 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_078 : (∀ (c : Nat) (a : Nat), ((NatModel.multiplication c a 0) → (∀ (b : Nat), ((NatModel.addition a b c) → (0 = a))))) := by
  exact GLExport.peano_source_078 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_081 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((NatModel.addition c b 1) → (1 = a)))) := by
  exact GLExport.peano_source_081 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_082 : (∀ (b : Nat) (c : Nat), ((NatModel.addition b c 1) → (∀ (a : Nat), ((NatModel.addition a 1 c) → (b = a))))) := by
  exact GLExport.peano_source_082 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_085 : (∀ (y : Nat) (b : Nat), ((NatModel.multiplication y b 0) → (∀ (x : Nat), ((NatModel.successor x y) → (0 = b))))) := by
  exact GLExport.peano_source_085 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_087 : (∀ (b : Nat) (c : Nat), ((NatModel.addition 1 b c) → (NatModel.addition b 1 c))) := by
  exact GLExport.peano_source_087 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_089 : (∀ (c : Nat) (a : Nat), ((NatModel.addition c a 1) → (∀ (b : Nat), ((NatModel.multiplication a b c) → (1 = a))))) := by
  exact GLExport.peano_source_089 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_090 : (∀ (c : Nat) (b : Nat), ((NatModel.addition c b 1) → (∀ (a : Nat), ((NatModel.multiplication a b c) → (1 = b))))) := by
  exact GLExport.peano_source_090 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_093 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((NatModel.addition 0 b c) → (0 = a)))) := by
  exact GLExport.peano_source_093 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_095 : (∀ (e : Nat) (c₁ : Nat) (d₁ : Nat), ((NatModel.addition e c₁ d₁) → (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.multiplication d a e) → ((NatModel.multiplication d b c₁) → (NatModel.multiplication d c d₁)))))))) := by
  exact GLExport.peano_source_095 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_101 : (∀ (a : Nat) (y : Nat), ((NatModel.multiplication a y 0) → (∀ (x : Nat), ((NatModel.successor x y) → (0 = a))))) := by
  exact GLExport.peano_source_101 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_010 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (e : Nat) (c₁ : Nat), ((NatModel.multiplication a e c₁) → (∀ (d : Nat), ((NatModel.multiplication b d e) → (NatModel.multiplication c d c₁))))))) := by
  exact GLExport.peano_source_010 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_021 : (∀ (c : Nat) (b₁ : Nat) (e : Nat), ((NatModel.addition c b₁ e) → (∀ (a : Nat) (b : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.addition d b e) → (NatModel.addition a b₁ d))))))) := by
  exact GLExport.peano_source_021 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_026 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 1 c) → (gl_preorder NatModel.domain NatModel.addition c a))) := by
  exact GLExport.peano_source_026 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_027 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (NatModel.addition b a c))) := by
  exact GLExport.peano_source_027 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_038 : (∀ (e : Nat) (a : Nat) (c₁ : Nat), ((NatModel.addition e a c₁) → (∀ (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.addition d b e) → (NatModel.addition c d c₁))))))) := by
  exact GLExport.peano_source_038 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_039 : (∀ (c : Nat) (d : Nat) (c₁ : Nat), ((NatModel.addition c d c₁) → (∀ (a : Nat) (b : Nat), ((NatModel.addition a b c) → (∀ (e : Nat), ((NatModel.addition d b e) → (NatModel.addition e a c₁))))))) := by
  exact GLExport.peano_source_039 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_040 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((NatModel.addition a 0 c) → (0 = b)))) := by
  exact GLExport.peano_source_040 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_043 : (∀ (y : Nat) (d : Nat) (c : Nat), ((NatModel.addition y d c) → (∀ (a : Nat) (b : Nat), ((NatModel.addition a b c) → ((NatModel.successor b y) → (NatModel.successor d a)))))) := by
  exact GLExport.peano_source_043 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_049 : (∀ (y : Nat) (b : Nat) (d : Nat), ((NatModel.multiplication y b d) → (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((NatModel.successor a y) → (NatModel.addition b c d)))))) := by
  exact GLExport.peano_source_049 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_058 : (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a 1 c) → (NatModel.multiplication 1 a c))) := by
  exact GLExport.peano_source_058 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_061 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (NatModel.addition 1 a c))) := by
  exact GLExport.peano_source_061 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_064 : (∀ (b : Nat) (c : Nat) (d : Nat), ((NatModel.addition b c d) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((NatModel.multiplication x b c) → (NatModel.multiplication y b d)))))) := by
  exact GLExport.peano_source_064 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_074 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 1) → (gl_or4 1 b a))) := by
  exact GLExport.peano_source_074 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_075 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 1) → (gl_or4 1 b a))) := by
  exact GLExport.peano_source_075 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_084 : (∀ (c : Nat) (b : Nat), ((NatModel.addition c b 1) → (∀ (a : Nat), ((NatModel.addition a 1 c) → (b = a))))) := by
  exact GLExport.peano_source_084 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_086 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 0) → ((¬ (gl_preorder NatModel.domain NatModel.addition a b)) → (0 = b)))) := by
  exact GLExport.peano_source_086 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_088 : (∀ (a : Nat) (b : Nat), ((NatModel.addition a b 1) → (NatModel.addition b a 1))) := by
  exact GLExport.peano_source_088 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_098 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 1) → (1 = a))) := by
  exact GLExport.peano_source_098 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_099 : (∀ (b : Nat) (c : Nat), ((NatModel.multiplication 1 b c) → (NatModel.multiplication b 1 c))) := by
  exact GLExport.peano_source_099 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_104 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 0) → ((¬ (b = 0)) → (0 = a)))) := by
  exact GLExport.peano_source_104 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_106 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 0) → ((¬ (0 = b)) → (gl_preorder NatModel.domain NatModel.addition a b)))) := by
  exact GLExport.peano_source_106 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_028 : (∀ (a₁ : Nat) (c : Nat) (e : Nat), ((NatModel.addition a₁ c e) → (∀ (a : Nat) (b : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.addition b d e) → (NatModel.addition a a₁ d))))))) := by
  exact GLExport.peano_source_028 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_029 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((NatModel.addition a d c) → (b = d))))) := by
  exact GLExport.peano_source_029 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_030 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (0 = b)) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.peano_source_030 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_033 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (b = c)) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.peano_source_033 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_053 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (0 = c)) → (gl_preorder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.peano_source_053 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_060 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((NatModel.addition a 1 c) → (1 = b)))) := by
  exact GLExport.peano_source_060 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_065 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (NatModel.multiplication b a c))) := by
  exact GLExport.peano_source_065 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_092 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((NatModel.multiplication y x 1) → (1 = x)))) := by
  exact GLExport.peano_source_092 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_094 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((gl_preorder NatModel.domain NatModel.addition m n) → (n = m)))) := by
  exact GLExport.peano_source_094 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_096 : (∀ (c : Nat) (d : Nat) (c₁ : Nat), ((NatModel.multiplication c d c₁) → (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b c) → (∀ (e : Nat), ((NatModel.multiplication b d e) → (NatModel.multiplication a e c₁))))))) := by
  exact GLExport.peano_source_096 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_107 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 0) → (gl_or7 0 b NatModel.domain NatModel.addition a))) := by
  exact GLExport.peano_source_107 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_108 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 0) → (gl_or7 0 b NatModel.domain NatModel.addition a))) := by
  exact GLExport.peano_source_108 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_109 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (∀ (b : Nat), ((NatModel.multiplication a b c) → (1 = a))))) := by
  exact GLExport.peano_source_109 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_031 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or10 0 b NatModel.domain NatModel.addition a c))) := by
  exact GLExport.peano_source_031 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_032 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or10 0 b NatModel.domain NatModel.addition a c))) := by
  exact GLExport.peano_source_032 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_034 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 b c NatModel.domain NatModel.addition a))) := by
  exact GLExport.peano_source_034 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_035 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 b c NatModel.domain NatModel.addition a))) := by
  exact GLExport.peano_source_035 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_054 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 0 c NatModel.domain NatModel.addition b))) := by
  exact GLExport.peano_source_054 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_055 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 0 c NatModel.domain NatModel.addition b))) := by
  exact GLExport.peano_source_055 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_066 : (∀ (c : Nat) (d : Nat) (c₁ : Nat), ((NatModel.multiplication c d c₁) → (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b c) → (∀ (e : Nat), ((NatModel.multiplication d b e) → (NatModel.multiplication e a c₁))))))) := by
  exact GLExport.peano_source_066 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_067 : (∀ (e : Nat) (a : Nat) (c₁ : Nat), ((NatModel.multiplication e a c₁) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b e) → (NatModel.multiplication c d c₁))))))) := by
  exact GLExport.peano_source_067 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_097 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.multiplication m k) → (gl_preorder NatModel.domain NatModel.multiplication n k))))) := by
  exact GLExport.peano_source_097 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_100 : (∀ (a : Nat) (b : Nat), ((NatModel.multiplication a b 1) → (1 = b))) := by
  exact GLExport.peano_source_100 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem peano_source_110 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (∀ (b : Nat), ((NatModel.multiplication b a c) → (1 = a))))) := by
  exact GLExport.peano_source_110 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 NatModel.anchorPeano NatModel.induction NatModel.strongInduction

theorem gauss_source_111 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_preorder NatModel.domain NatModel.addition x y))) := by
  exact GLExport.gauss_source_111 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_112 : (gl_AnchorPeano NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1) := by
  exact GLExport.gauss_source_112 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_113 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n x) → (gl_preorder NatModel.domain NatModel.addition n y))))) := by
  exact GLExport.gauss_source_113 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_118 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (NatModel.multiplication b a c))) := by
  exact GLExport.gauss_source_118 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_119 : (∀ (m : Nat) (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 m M) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (gl_fXY f M NatModel.domain))))) := by
  exact GLExport.gauss_source_119 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_120 : (∀ (f : GLBinaryRelation Nat) (X : GLSet Nat), ((gl_fXY f X NatModel.domain) → (∀ (m : Nat), ((gl_interval NatModel.domain NatModel.addition 0 m X) → (gl_sequence NatModel.domain NatModel.addition 0 m f))))) := by
  exact GLExport.gauss_source_120 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_121 : (∀ (m : Nat) (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 m M) → (M m))) := by
  exact GLExport.gauss_source_121 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_126 : (∀ (f : GLBinaryRelation Nat) (X : GLSet Nat), ((gl_fXY f X NatModel.domain) → (∀ (m : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (gl_interval NatModel.domain NatModel.addition 0 m X))))) := by
  exact GLExport.gauss_source_126 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_149 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.addition m k) → (gl_preorder NatModel.domain NatModel.addition n k))))) := by
  exact GLExport.gauss_source_149 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_114 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M x L) → ((gl_interval NatModel.domain NatModel.addition 0 y M) → (gl_interval NatModel.domain NatModel.addition 0 x L)))))) := by
  exact GLExport.gauss_source_114 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_122 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M y L) → ((gl_interval NatModel.domain NatModel.addition 0 x L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y M))))))) := by
  exact GLExport.gauss_source_122 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_123 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 1 L) → ((gl_interval NatModel.domain NatModel.addition 0 y L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x M))))))) := by
  exact GLExport.gauss_source_123 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_124 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 2 L) → ((gl_interval NatModel.domain NatModel.addition 0 y L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x M))))))) := by
  exact GLExport.gauss_source_124 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_127 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (¬ (gl_sequence NatModel.domain NatModel.addition 0 y f)))))) := by
  exact GLExport.gauss_source_127 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_128 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M x L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_128 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_134 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M x L) → ((gl_interval NatModel.domain NatModel.addition 0 1 M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_134 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_136 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 1 L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_136 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_138 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 2 L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_138 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_142 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (¬ (gl_sequence NatModel.domain NatModel.addition 0 x f)))))) := by
  exact GLExport.gauss_source_142 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_150 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 0 L) → ((gl_interval NatModel.domain NatModel.addition 0 y L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x M))))))) := by
  exact GLExport.gauss_source_150 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_151 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M 0 L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_151 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_115 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 y M) → (gl_existence7 NatModel.domain NatModel.addition M x 0))))) := by
  exact GLExport.gauss_source_115 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_129 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence8 NatModel.domain NatModel.addition M x 0 y))))) := by
  exact GLExport.gauss_source_129 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_130 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M y L) → ((gl_interval NatModel.domain NatModel.addition 0 y L) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x M))))))) := by
  exact GLExport.gauss_source_130 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_132 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M y L) → ((gl_interval NatModel.domain NatModel.addition 0 y M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 x L))))))) := by
  exact GLExport.gauss_source_132 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_135 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 1 M) → (gl_existence8 NatModel.domain NatModel.addition M x 0 y))))) := by
  exact GLExport.gauss_source_135 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_137 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence8 NatModel.domain NatModel.addition M 1 0 y))))) := by
  exact GLExport.gauss_source_137 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_139 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence8 NatModel.domain NatModel.addition M 2 0 y))))) := by
  exact GLExport.gauss_source_139 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_140 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat) (L : GLSet Nat), ((gl_limitSet NatModel.domain NatModel.addition M y L) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (¬ (gl_interval NatModel.domain NatModel.addition 0 y L))))))) := by
  exact GLExport.gauss_source_140 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_143 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition 1 f g) → ((gl_sequence NatModel.domain NatModel.addition 0 y g) → (¬ (gl_sequence NatModel.domain NatModel.addition 0 x f))))))) := by
  exact GLExport.gauss_source_143 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_146 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition 2 f g) → ((gl_sequence NatModel.domain NatModel.addition 0 y g) → (¬ (gl_sequence NatModel.domain NatModel.addition 0 x f))))))) := by
  exact GLExport.gauss_source_146 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_152 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence10 NatModel.domain NatModel.addition M 0 y))))) := by
  exact GLExport.gauss_source_152 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_116 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_sequence NatModel.domain NatModel.addition 0 x g)))))) := by
  exact GLExport.gauss_source_116 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_131 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 y g) → (gl_sequence NatModel.domain NatModel.addition 0 x f)))))) := by
  exact GLExport.gauss_source_131 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_133 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 y M) → (gl_existence8 NatModel.domain NatModel.addition M y 0 x))))) := by
  exact GLExport.gauss_source_133 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_141 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence9 NatModel.domain NatModel.addition M y 0))))) := by
  exact GLExport.gauss_source_141 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_144 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition 1 f g) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (¬ (gl_sequence NatModel.domain NatModel.addition 0 y g))))))) := by
  exact GLExport.gauss_source_144 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_147 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition 2 f g) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (¬ (gl_sequence NatModel.domain NatModel.addition 0 y g))))))) := by
  exact GLExport.gauss_source_147 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_117 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_existence11 NatModel.domain NatModel.addition x f 0))))) := by
  exact GLExport.gauss_source_117 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_145 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_existence12 NatModel.domain NatModel.addition 1 f 0 y))))) := by
  exact GLExport.gauss_source_145 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_148 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_existence12 NatModel.domain NatModel.addition 2 f 0 y))))) := by
  exact GLExport.gauss_source_148 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_125 : (∀ (m : Nat) (y : Nat) (c : Nat), ((NatModel.multiplication m y c) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition NatModel.identity 0 m p) → ((NatModel.successor m y) → (NatModel.multiplication 2 p c)))))) := by
  exact GLExport.gauss_source_125 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_153 : (∀ (y : Nat) (m : Nat) (c : Nat), ((NatModel.multiplication y m c) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition NatModel.identity 0 m p) → ((NatModel.successor m y) → (NatModel.multiplication 2 p c)))))) := by
  exact GLExport.gauss_source_153 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem gauss_source_154 : (∀ (m : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition NatModel.identity 0 m p) → (∀ (y : Nat), ((NatModel.successor m y) → (∀ (c : Nat), ((NatModel.multiplication 2 p c) → (NatModel.multiplication m y c))))))) := by
  exact GLExport.gauss_source_154 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorGauss NatModel.induction NatModel.strongInduction

theorem fta_source_155 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (∀ (k : Nat), ((gl_strictOrder NatModel.domain NatModel.addition k m) → (¬ (n = k)))))) := by
  exact GLExport.FTA.fta_source_155 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_156 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (∀ (k : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n k) → (¬ (m = k)))))) := by
  exact GLExport.FTA.fta_source_156 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_157 : (∀ (a : Nat) (b : Nat), ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 a b) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 b a))) := by
  exact GLExport.FTA.fta_source_157 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_158 : (∀ (p : Nat) (P : GLBinaryRelation Nat), ((gl_inSequence NatModel.domain p P) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 P) → (gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p)))) := by
  exact GLExport.FTA.fta_source_158 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_159 : (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 m)) → (gl_preorder NatModel.domain NatModel.multiplication 0 m)))) := by
  exact GLExport.FTA.fta_source_159 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_160 : (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication 0 m)) → (gl_preorder NatModel.domain NatModel.addition 1 m)))) := by
  exact GLExport.FTA.fta_source_160 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_162 : (gl_AnchorGauss NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity) := by
  exact GLExport.FTA.fta_source_162 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_164 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (¬ (gl_preorder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_164 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_166 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (0 = m)))) := by
  exact GLExport.FTA.fta_source_166 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_167 : (∀ (m : Nat), ((NatModel.domain m) → ((¬ (0 = m)) → (gl_preorder NatModel.domain NatModel.addition 1 m)))) := by
  exact GLExport.FTA.fta_source_167 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_168 : (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 m)) → (0 = m)))) := by
  exact GLExport.FTA.fta_source_168 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_172 : (gl_AnchorPeano NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1) := by
  exact GLExport.FTA.fta_source_172 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_182 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_appendToSequence x y g f)))))) := by
  exact GLExport.FTA.fta_source_182 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_184 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_appendToSequence x y f g)))))) := by
  exact GLExport.FTA.fta_source_184 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_234 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication 0 m) → (0 = m))) := by
  exact GLExport.FTA.fta_source_234 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_236 : (∀ (m : Nat) (n : Nat), ((¬ (m = n)) → ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_236 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_240 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n x) → (gl_preorder NatModel.domain NatModel.addition n y))))) := by
  exact GLExport.FTA.fta_source_240 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_241 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → ((x = z) → (y = t)))))) := by
  exact GLExport.FTA.fta_source_241 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_242 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → ((¬ (y = t)) → (¬ (x = z))))))) := by
  exact GLExport.FTA.fta_source_242 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_274 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition n m)) → (m = n)))) := by
  exact GLExport.FTA.fta_source_274 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_290 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (¬ (m = n)))))) := by
  exact GLExport.FTA.fta_source_290 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_304 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (¬ (n = m)))))) := by
  exact GLExport.FTA.fta_source_304 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_321 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (0 = m)))))) := by
  exact GLExport.FTA.fta_source_321 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_345 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.multiplication b a) → (gl_preorder NatModel.domain NatModel.multiplication b c)))) := by
  exact GLExport.FTA.fta_source_345 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_409 : (∀ (a : Nat) (b : Nat), ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a b) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b a))) := by
  exact GLExport.FTA.fta_source_409 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_161 : (∀ (m : Nat), ((NatModel.domain m) → (gl_or31 NatModel.domain NatModel.multiplication 0 m NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_161 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_163 : (∀ (a : Nat) (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 a b f) → ((gl_sequence NatModel.domain NatModel.addition 0 b f) → (gl_sequence NatModel.domain NatModel.addition 0 a f)))) := by
  exact GLExport.FTA.fta_source_163 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_165 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((gl_strictOrder NatModel.domain NatModel.addition k n) → (¬ (m = k)))))) := by
  exact GLExport.FTA.fta_source_165 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_169 : (∀ (m : Nat), ((NatModel.domain m) → (gl_or7 0 m NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_169 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_173 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (z : Nat) (g : GLBinaryRelation Nat), ((g z y) → ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 z f) → (gl_sequence NatModel.domain NatModel.addition 0 x f))))))) := by
  exact GLExport.FTA.fta_source_173 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_174 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((gl_preorder NatModel.domain NatModel.addition c e) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_174 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_175 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n c)) → (¬ (b = n)))))) := by
  exact GLExport.FTA.fta_source_175 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_176 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication c m) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c m) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b c)))))) := by
  exact GLExport.FTA.fta_source_176 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_177 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n c) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c n) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b n)))))) := by
  exact GLExport.FTA.fta_source_177 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_178 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b c) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b a)))) := by
  exact GLExport.FTA.fta_source_178 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_179 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_strictOrder NatModel.domain NatModel.addition b c) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_179 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_180 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.multiplication x y) → (1 = x)))) := by
  exact GLExport.FTA.fta_source_180 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_183 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_existence448 NatModel.domain NatModel.addition x f y)))) := by
  exact GLExport.FTA.fta_source_183 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_185 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_existence450 NatModel.domain NatModel.addition x f y)))) := by
  exact GLExport.FTA.fta_source_185 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_186 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition b a)) → (gl_strictOrder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_186 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_202 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (¬ (a = c))))) := by
  exact GLExport.FTA.fta_source_202 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_208 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b a)) → (¬ (1 = c))))) := by
  exact GLExport.FTA.fta_source_208 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_211 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b a)) → (¬ (a = c))))) := by
  exact GLExport.FTA.fta_source_211 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_212 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((a = c) → (gl_preorder NatModel.domain NatModel.multiplication b a)))) := by
  exact GLExport.FTA.fta_source_212 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_215 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (¬ (1 = a))))) := by
  exact GLExport.FTA.fta_source_215 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_216 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((1 = a) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_216 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_219 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (¬ (1 = a))))) := by
  exact GLExport.FTA.fta_source_219 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_222 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition b m)) → (¬ (c = m)))))) := by
  exact GLExport.FTA.fta_source_222 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_223 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (NatModel.addition b a c))) := by
  exact GLExport.FTA.fta_source_223 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_224 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((gl_preorder NatModel.domain NatModel.addition a d) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_224 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_226 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication b m)) → (¬ (c = m)))))) := by
  exact GLExport.FTA.fta_source_226 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_227 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_preorder NatModel.domain NatModel.multiplication b c))) := by
  exact GLExport.FTA.fta_source_227 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_235 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((0 = n) → (gl_preorder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_235 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_237 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((gl_preorder NatModel.domain NatModel.addition 1 n) → (¬ (0 = m))))) := by
  exact GLExport.FTA.fta_source_237 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_238 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.multiplication x y) → (¬ (1 = y))))) := by
  exact GLExport.FTA.fta_source_238 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_243 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → (gl_or1 y t x z))))) := by
  exact GLExport.FTA.fta_source_243 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_244 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → (gl_or1 y t x z))))) := by
  exact GLExport.FTA.fta_source_244 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_245 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (z : Nat), ((NatModel.successor x z) → (∀ (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition z f g) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_appendToSequence x y g f)))))))) := by
  exact GLExport.FTA.fta_source_245 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_247 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (z : Nat), ((NatModel.successor x z) → (∀ (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition z f g) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_appendToSequence x y f g)))))))) := by
  exact GLExport.FTA.fta_source_247 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_249 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n x) → (¬ (y = n)))))) := by
  exact GLExport.FTA.fta_source_249 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_251 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_preorder NatModel.domain NatModel.addition b c))) := by
  exact GLExport.FTA.fta_source_251 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_255 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_sequence NatModel.domain NatModel.addition 0 x g)))))) := by
  exact GLExport.FTA.fta_source_255 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_257 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.addition 2 x) → (¬ (1 = y))))) := by
  exact GLExport.FTA.fta_source_257 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_264 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_preorder NatModel.domain NatModel.addition 1 x) → (gl_preorder NatModel.domain NatModel.addition 2 y)))) := by
  exact GLExport.FTA.fta_source_264 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_266 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((gl_strictOrder NatModel.domain NatModel.addition m k) → (¬ (n = k)))))) := by
  exact GLExport.FTA.fta_source_266 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_272 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 2 m) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_272 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_278 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or32 m n NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_278 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_279 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or32 m n NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_279 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_280 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (0 = m)))) := by
  exact GLExport.FTA.fta_source_280 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_281 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((¬ (0 = m)) → (gl_preorder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_281 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_286 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (¬ (gl_strictOrder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_286 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_297 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((¬ (gl_preorder NatModel.domain NatModel.addition m n)) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_297 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_303 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.addition m k) → (gl_preorder NatModel.domain NatModel.addition n k))))) := by
  exact GLExport.FTA.fta_source_303 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_307 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition b a) → (gl_preorder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_307 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_309 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((1 = c) → (gl_preorder NatModel.domain NatModel.addition b a)))) := by
  exact GLExport.FTA.fta_source_309 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_326 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_strictOrder NatModel.domain NatModel.addition m n) → (gl_preorder NatModel.domain NatModel.multiplication 2 m)))) := by
  exact GLExport.FTA.fta_source_326 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_332 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (¬ (a = c))))) := by
  exact GLExport.FTA.fta_source_332 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_336 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((a = c) → (gl_preorder NatModel.domain NatModel.multiplication c b)))) := by
  exact GLExport.FTA.fta_source_336 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_344 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_344 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_346 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_strictOrder NatModel.domain NatModel.addition c b) → (0 = a)))) := by
  exact GLExport.FTA.fta_source_346 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_367 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n y)) → (¬ (x = n)))))) := by
  exact GLExport.FTA.fta_source_367 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_373 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((gl_preorder NatModel.domain NatModel.addition a d) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_373 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_380 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_380 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_401 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_preorder NatModel.domain NatModel.addition x y))) := by
  exact GLExport.FTA.fta_source_401 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_404 : (∀ (m : Nat), ((NatModel.domain m) → (gl_preorder NatModel.domain NatModel.addition 0 m))) := by
  exact GLExport.FTA.fta_source_404 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_406 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (b : Nat), ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication m b) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b n))))) := by
  exact GLExport.FTA.fta_source_406 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_407 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n b) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b n) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c n)))))) := by
  exact GLExport.FTA.fta_source_407 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_419 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n a) → ((gl_preorder NatModel.domain NatModel.multiplication n b) → (gl_preorder NatModel.domain NatModel.multiplication n c)))))) := by
  exact GLExport.FTA.fta_source_419 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_428 : (∀ (m : Nat), ((NatModel.domain m) → (gl_preorder NatModel.domain NatModel.multiplication 1 m))) := by
  exact GLExport.FTA.fta_source_428 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_433 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((gl_preorder NatModel.domain NatModel.multiplication a d) → (gl_preorder NatModel.domain NatModel.multiplication c e)))))) := by
  exact GLExport.FTA.fta_source_433 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_435 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (gl_preorder NatModel.domain NatModel.multiplication 0 m)))) := by
  exact GLExport.FTA.fta_source_435 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_436 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n c)) → (¬ (b = n)))))) := by
  exact GLExport.FTA.fta_source_436 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_491 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (z : Nat) (t : Nat), ((f z t) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → ((gl_sequence NatModel.domain NatModel.addition 0 z f) → (gl_preorder NatModel.domain NatModel.addition y t))))))) := by
  exact GLExport.FTA.fta_source_491 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_496 : (∀ (M : GLSet Nat), ((gl_EnumerationSet1 0 M) → (gl_interval NatModel.domain NatModel.addition 0 0 M))) := by
  exact GLExport.FTA.fta_source_496 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_170 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 x)) → (1 = y)))) := by
  exact GLExport.FTA.fta_source_170 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_171 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((¬ (1 = y)) → (gl_preorder NatModel.domain NatModel.addition 1 x)))) := by
  exact GLExport.FTA.fta_source_171 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_181 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 c)) → (gl_preorder NatModel.domain NatModel.multiplication b a)))) := by
  exact GLExport.FTA.fta_source_181 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_187 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or40 NatModel.domain NatModel.addition b a c))) := by
  exact GLExport.FTA.fta_source_187 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_188 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or40 NatModel.domain NatModel.addition b a c))) := by
  exact GLExport.FTA.fta_source_188 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_189 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_preorder NatModel.domain NatModel.addition m n) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_189 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_192 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 a)) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_192 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_193 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_193 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_196 : (∀ (m : Nat) (n : Nat), ((¬ (m = n)) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_preorder NatModel.domain NatModel.addition 1 n)))) := by
  exact GLExport.FTA.fta_source_196 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_199 : (∀ (m : Nat) (n : Nat), ((¬ (m = n)) → ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_preorder NatModel.domain NatModel.addition 1 m)))) := by
  exact GLExport.FTA.fta_source_199 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_203 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 c)) → (a = b)))) := by
  exact GLExport.FTA.fta_source_203 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_204 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 a)) → (b = c)))) := by
  exact GLExport.FTA.fta_source_204 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_205 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (b = c)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_205 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_209 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or45 NatModel.domain NatModel.multiplication b a 1 c))) := by
  exact GLExport.FTA.fta_source_209 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_210 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or45 NatModel.domain NatModel.multiplication b a 1 c))) := by
  exact GLExport.FTA.fta_source_210 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_213 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or39 NatModel.domain NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_213 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_214 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or39 NatModel.domain NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_214 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_217 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or45 NatModel.domain NatModel.addition c b 1 a))) := by
  exact GLExport.FTA.fta_source_217 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_218 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or45 NatModel.domain NatModel.addition c b 1 a))) := by
  exact GLExport.FTA.fta_source_218 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_220 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or45 NatModel.domain NatModel.multiplication c b 1 a))) := by
  exact GLExport.FTA.fta_source_220 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_221 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or45 NatModel.domain NatModel.multiplication c b 1 a))) := by
  exact GLExport.FTA.fta_source_221 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_228 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b d)) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_preorder NatModel.domain NatModel.multiplication a e))))))) := by
  exact GLExport.FTA.fta_source_228 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_231 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication d a)) → (gl_preorder NatModel.domain NatModel.multiplication d b))))))) := by
  exact GLExport.FTA.fta_source_231 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_239 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication m n) → (¬ (1 = n))))) := by
  exact GLExport.FTA.fta_source_239 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_246 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (z : Nat), ((NatModel.successor x z) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_existence449 NatModel.domain NatModel.addition z f x y)))))) := by
  exact GLExport.FTA.fta_source_246 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_248 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (z : Nat), ((NatModel.successor x z) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_existence451 NatModel.domain NatModel.addition z f x y)))))) := by
  exact GLExport.FTA.fta_source_248 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_250 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n x) → (gl_strictOrder NatModel.domain NatModel.addition n y))))) := by
  exact GLExport.FTA.fta_source_250 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_252 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → ((gl_preorder NatModel.domain NatModel.addition b d) → (gl_preorder NatModel.domain NatModel.addition e a)))))) := by
  exact GLExport.FTA.fta_source_252 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_256 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_existence11 NatModel.domain NatModel.addition x f 0))))) := by
  exact GLExport.FTA.fta_source_256 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_258 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.addition 2 m) → (¬ (1 = n))))) := by
  exact GLExport.FTA.fta_source_258 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_262 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((1 = m) → (gl_preorder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_262 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_268 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → ((¬ (gl_preorder NatModel.domain NatModel.addition d b)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))))) := by
  exact GLExport.FTA.fta_source_268 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_273 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition c b) → (¬ (1 = a))))) := by
  exact GLExport.FTA.fta_source_273 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_275 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication c b) → (gl_preorder NatModel.domain NatModel.multiplication a b)))) := by
  exact GLExport.FTA.fta_source_275 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_282 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or7 0 m NatModel.domain NatModel.addition n))) := by
  exact GLExport.FTA.fta_source_282 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_283 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or7 0 m NatModel.domain NatModel.addition n))) := by
  exact GLExport.FTA.fta_source_283 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_291 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (a = b)) → (gl_preorder NatModel.domain NatModel.addition 1 c)))) := by
  exact GLExport.FTA.fta_source_291 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_294 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → ((gl_preorder NatModel.domain NatModel.multiplication n m) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_294 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_298 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or34 NatModel.domain NatModel.addition m n 0))) := by
  exact GLExport.FTA.fta_source_298 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_299 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or34 NatModel.domain NatModel.addition m n 0))) := by
  exact GLExport.FTA.fta_source_299 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_300 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication c b) → (gl_preorder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_300 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_305 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (¬ (0 = n)))))) := by
  exact GLExport.FTA.fta_source_305 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_308 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition b a)) → (¬ (1 = c))))) := by
  exact GLExport.FTA.fta_source_308 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_312 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 1 b)))) := by
  exact GLExport.FTA.fta_source_312 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_316 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_316 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_327 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b a)) → (¬ (b = c))))) := by
  exact GLExport.FTA.fta_source_327 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_328 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_strictOrder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_328 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_333 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (gl_strictOrder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_333 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_337 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((b = c) → (gl_preorder NatModel.domain NatModel.multiplication b a)))) := by
  exact GLExport.FTA.fta_source_337 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_340 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or33 NatModel.domain NatModel.multiplication c b a))) := by
  exact GLExport.FTA.fta_source_340 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_341 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or33 NatModel.domain NatModel.multiplication c b a))) := by
  exact GLExport.FTA.fta_source_341 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_343 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b a)) → (gl_preorder NatModel.domain NatModel.addition 1 c)))) := by
  exact GLExport.FTA.fta_source_343 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_354 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_354 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_357 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication m n)) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_357 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_402 : (∀ (m : Nat), ((NatModel.domain m) → ((gl_preorder NatModel.domain NatModel.addition 2 m) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_402 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_427 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n a) → ((gl_preorder NatModel.domain NatModel.addition n b) → (gl_preorder NatModel.domain NatModel.addition n c)))))) := by
  exact GLExport.FTA.fta_source_427 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_443 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b d)) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_preorder NatModel.domain NatModel.multiplication d a))))))) := by
  exact GLExport.FTA.fta_source_443 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_444 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication d a)) → (gl_preorder NatModel.domain NatModel.multiplication b d))))))) := by
  exact GLExport.FTA.fta_source_444 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_460 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((NatModel.successor y z) → (gl_strictOrder NatModel.domain NatModel.addition x z))))) := by
  exact GLExport.FTA.fta_source_460 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_461 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (gl_preorder NatModel.domain NatModel.addition 1 m))) := by
  exact GLExport.FTA.fta_source_461 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_497 : (gl_existence338 0 NatModel.domain NatModel.addition) := by
  exact GLExport.FTA.fta_source_497 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_511 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (1 = n)))))) := by
  exact GLExport.FTA.fta_source_511 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_517 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((gl_preorder NatModel.domain NatModel.addition 2 n) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_517 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_190 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or33 NatModel.domain NatModel.multiplication m n 0))) := by
  exact GLExport.FTA.fta_source_190 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_191 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or33 NatModel.domain NatModel.multiplication m n 0))) := by
  exact GLExport.FTA.fta_source_191 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_194 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or35 NatModel.domain NatModel.addition c b 1 a))) := by
  exact GLExport.FTA.fta_source_194 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_195 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or35 NatModel.domain NatModel.addition c b 1 a))) := by
  exact GLExport.FTA.fta_source_195 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_197 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or7 m n NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_197 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_198 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or7 m n NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_198 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_200 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or37 m n NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_200 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_201 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or37 m n NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_201 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_206 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or10 b c NatModel.domain NatModel.addition 1 a))) := by
  exact GLExport.FTA.fta_source_206 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_207 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or10 b c NatModel.domain NatModel.addition 1 a))) := by
  exact GLExport.FTA.fta_source_207 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_229 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_or35 NatModel.domain NatModel.multiplication b d a e)))))) := by
  exact GLExport.FTA.fta_source_229 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_230 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_or35 NatModel.domain NatModel.multiplication b d a e)))))) := by
  exact GLExport.FTA.fta_source_230 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_232 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_or49 NatModel.domain NatModel.multiplication d a b)))))) := by
  exact GLExport.FTA.fta_source_232 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_233 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_or49 NatModel.domain NatModel.multiplication d a b)))))) := by
  exact GLExport.FTA.fta_source_233 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_259 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_or38 1 y NatModel.domain NatModel.addition x))) := by
  exact GLExport.FTA.fta_source_259 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_261 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_or38 1 y NatModel.domain NatModel.addition x))) := by
  exact GLExport.FTA.fta_source_261 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_263 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.multiplication 2 n) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_263 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_270 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((1 = m) → (gl_preorder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_270 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_276 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_strictOrder NatModel.domain NatModel.addition x y))) := by
  exact GLExport.FTA.fta_source_276 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_284 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or33 NatModel.domain NatModel.addition m n 1))) := by
  exact GLExport.FTA.fta_source_284 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_285 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or33 NatModel.domain NatModel.addition m n 1))) := by
  exact GLExport.FTA.fta_source_285 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_292 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or10 a b NatModel.domain NatModel.addition 1 c))) := by
  exact GLExport.FTA.fta_source_292 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_293 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or10 a b NatModel.domain NatModel.addition 1 c))) := by
  exact GLExport.FTA.fta_source_293 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_301 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.multiplication n m) → (¬ (gl_strictOrder NatModel.domain NatModel.multiplication m n)))) := by
  exact GLExport.FTA.fta_source_301 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_302 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.multiplication n m) → (∀ (k : Nat), ((gl_strictOrder NatModel.domain NatModel.multiplication m k) → (gl_strictOrder NatModel.domain NatModel.multiplication n k))))) := by
  exact GLExport.FTA.fta_source_302 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_310 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or45 NatModel.domain NatModel.addition b a 1 c))) := by
  exact GLExport.FTA.fta_source_310 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_311 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or45 NatModel.domain NatModel.addition b a 1 c))) := by
  exact GLExport.FTA.fta_source_311 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_313 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or36 NatModel.domain NatModel.addition c b 1))) := by
  exact GLExport.FTA.fta_source_313 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_315 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or36 NatModel.domain NatModel.addition c b 1))) := by
  exact GLExport.FTA.fta_source_315 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_317 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or35 NatModel.domain NatModel.addition c b 1 a))) := by
  exact GLExport.FTA.fta_source_317 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_318 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or35 NatModel.domain NatModel.addition c b 1 a))) := by
  exact GLExport.FTA.fta_source_318 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_329 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b a)) → (gl_strictOrder NatModel.domain NatModel.addition b c)))) := by
  exact GLExport.FTA.fta_source_329 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_334 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or44 NatModel.domain NatModel.multiplication c b NatModel.addition a))) := by
  exact GLExport.FTA.fta_source_334 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_335 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or44 NatModel.domain NatModel.multiplication c b NatModel.addition a))) := by
  exact GLExport.FTA.fta_source_335 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_338 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or43 NatModel.domain NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_338 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_339 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or43 NatModel.domain NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_339 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_347 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.multiplication c b) → (gl_preorder NatModel.domain NatModel.multiplication c a)))) := by
  exact GLExport.FTA.fta_source_347 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_351 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or41 NatModel.domain NatModel.addition 1 c NatModel.multiplication b a))) := by
  exact GLExport.FTA.fta_source_351 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_353 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or41 NatModel.domain NatModel.addition 1 c NatModel.multiplication b a))) := by
  exact GLExport.FTA.fta_source_353 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_355 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or48 NatModel.domain NatModel.multiplication n m NatModel.addition))) := by
  exact GLExport.FTA.fta_source_355 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_356 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or48 NatModel.domain NatModel.multiplication n m NatModel.addition))) := by
  exact GLExport.FTA.fta_source_356 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_362 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_362 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_363 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or47 NatModel.domain NatModel.multiplication m n NatModel.addition))) := by
  exact GLExport.FTA.fta_source_363 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_364 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or47 NatModel.domain NatModel.multiplication m n NatModel.addition))) := by
  exact GLExport.FTA.fta_source_364 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_403 : (∀ (p : Nat) (P : GLBinaryRelation Nat), ((gl_inSequence NatModel.domain p P) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication p m) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 m) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 P) → (gl_preorder NatModel.domain NatModel.multiplication m p))))))) := by
  exact GLExport.FTA.fta_source_403 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_421 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication b a) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_421 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_439 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.multiplication m n) → (n = m)))) := by
  exact GLExport.FTA.fta_source_439 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_445 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_or53 NatModel.domain NatModel.multiplication b d a)))))) := by
  exact GLExport.FTA.fta_source_445 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_446 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_or53 NatModel.domain NatModel.multiplication b d a)))))) := by
  exact GLExport.FTA.fta_source_446 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_459 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition y m) → (¬ (x = m)))))) := by
  exact GLExport.FTA.fta_source_459 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_464 : (∀ (m : Nat), ((NatModel.domain m) → ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_464 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_470 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 2 n) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_470 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_474 : (∀ (p : Nat) (P : GLBinaryRelation Nat), ((gl_inSequence NatModel.domain p P) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n p) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 n) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 P) → (gl_preorder NatModel.domain NatModel.multiplication p n))))))) := by
  exact GLExport.FTA.fta_source_474 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_480 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition 1 a) → ((gl_preorder NatModel.domain NatModel.addition 2 b) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_480 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_498 : (∀ (b : Nat), ((NatModel.domain b) → (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_sequence NatModel.domain NatModel.addition 0 0 f))))) := by
  exact GLExport.FTA.fta_source_498 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_225 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition x m) → (gl_preorder NatModel.domain NatModel.addition y m))))) := by
  exact GLExport.FTA.fta_source_225 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_260 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 m)) → (1 = m)))) := by
  exact GLExport.FTA.fta_source_260 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_265 : (∀ (m : Nat), ((¬ (1 = m)) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_preorder NatModel.domain NatModel.addition 2 m)))) := by
  exact GLExport.FTA.fta_source_265 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_267 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → ((gl_preorder NatModel.domain NatModel.addition 1 n) → (gl_preorder NatModel.domain NatModel.addition 2 m)))) := by
  exact GLExport.FTA.fta_source_267 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_271 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n y) → (gl_preorder NatModel.domain NatModel.addition n x))))) := by
  exact GLExport.FTA.fta_source_271 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_277 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 b) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_preorder NatModel.domain NatModel.multiplication a b))))) := by
  exact GLExport.FTA.fta_source_277 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_287 : (∀ (M : GLSet Nat) (m : Nat), ((gl_minimum NatModel.domain NatModel.addition M m) → (∀ (k : Nat), ((gl_divisorSet NatModel.domain NatModel.addition NatModel.multiplication 2 k M) → (gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 m))))) := by
  exact GLExport.FTA.fta_source_287 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_295 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or34 NatModel.domain NatModel.addition n m 1))) := by
  exact GLExport.FTA.fta_source_295 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_296 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or34 NatModel.domain NatModel.addition n m 1))) := by
  exact GLExport.FTA.fta_source_296 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_322 : (∀ (n : Nat) (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → ((gl_strictOrder NatModel.domain NatModel.addition m n) → (gl_preorder NatModel.domain NatModel.addition 2 n)))) := by
  exact GLExport.FTA.fta_source_322 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_323 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 m)) → (gl_preorder NatModel.domain NatModel.multiplication m n)))) := by
  exact GLExport.FTA.fta_source_323 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_330 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or46 NatModel.domain NatModel.multiplication b a NatModel.addition c))) := by
  exact GLExport.FTA.fta_source_330 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_331 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or46 NatModel.domain NatModel.multiplication b a NatModel.addition c))) := by
  exact GLExport.FTA.fta_source_331 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_342 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_strictOrder NatModel.domain NatModel.addition a d) → (gl_preorder NatModel.domain NatModel.multiplication d b)))))) := by
  exact GLExport.FTA.fta_source_342 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_348 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b c)) → (¬ (a = b))))) := by
  exact GLExport.FTA.fta_source_348 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_352 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.multiplication b c) → (gl_preorder NatModel.domain NatModel.multiplication b a)))) := by
  exact GLExport.FTA.fta_source_352 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_365 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or41 NatModel.domain NatModel.multiplication c b NatModel.addition 1 a))) := by
  exact GLExport.FTA.fta_source_365 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_366 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or41 NatModel.domain NatModel.multiplication c b NatModel.addition 1 a))) := by
  exact GLExport.FTA.fta_source_366 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_420 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n b) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c n) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication n a)))))) := by
  exact GLExport.FTA.fta_source_420 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_426 : (∀ (a : Nat), ((NatModel.domain a) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_existence16 NatModel.domain NatModel.addition NatModel.multiplication a m))))) := by
  exact GLExport.FTA.fta_source_426 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_465 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 a) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_preorder NatModel.domain NatModel.multiplication 2 d))))))) := by
  exact GLExport.FTA.fta_source_465 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_469 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 a) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_preorder NatModel.domain NatModel.multiplication b d))))))) := by
  exact GLExport.FTA.fta_source_469 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_471 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_strictOrder NatModel.domain NatModel.addition a d) → (gl_preorder NatModel.domain NatModel.multiplication 2 b)))))) := by
  exact GLExport.FTA.fta_source_471 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_481 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition 2 b) → ((gl_preorder NatModel.domain NatModel.addition 2 c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_481 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_482 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 b) → ((gl_preorder NatModel.domain NatModel.addition 2 c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_482 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_483 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication c b) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 a) → (gl_preorder NatModel.domain NatModel.multiplication 2 c))))) := by
  exact GLExport.FTA.fta_source_483 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_484 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 b) → ((gl_preorder NatModel.domain NatModel.addition 1 c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_484 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_490 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition 2 b) → ((gl_preorder NatModel.domain NatModel.addition 1 c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_490 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_499 : (∀ (b : Nat), ((NatModel.domain b) → (gl_existence388 0 b NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_499 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_253 : (∀ (M : GLSet Nat) (a : Nat) (L : GLSet Nat), ((gl_addToSet M a L) → (∀ (x : Nat), ((NatModel.successor x a) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_interval NatModel.domain NatModel.addition 0 a L)))))) := by
  exact GLExport.FTA.fta_source_253 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_269 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition 2 c) → ((gl_strictOrder NatModel.domain NatModel.addition b a) → (gl_preorder NatModel.domain NatModel.addition 2 a))))) := by
  exact GLExport.FTA.fta_source_269 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_288 : (∀ (y : Nat) (z : Nat) (f : GLBinaryRelation Nat), ((f y z) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_appendToSequence y z g f)))))))) := by
  exact GLExport.FTA.fta_source_288 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_306 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 c)) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_306 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_314 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 2 c)))) := by
  exact GLExport.FTA.fta_source_314 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_324 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (gl_or42 NatModel.domain NatModel.addition 2 m NatModel.multiplication n))) := by
  exact GLExport.FTA.fta_source_324 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_325 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (gl_or42 NatModel.domain NatModel.addition 2 m NatModel.multiplication n))) := by
  exact GLExport.FTA.fta_source_325 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_349 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or33 NatModel.domain NatModel.multiplication b c a))) := by
  exact GLExport.FTA.fta_source_349 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_350 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or33 NatModel.domain NatModel.multiplication b c a))) := by
  exact GLExport.FTA.fta_source_350 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_358 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 c)) → (gl_preorder NatModel.domain NatModel.multiplication c b)))) := by
  exact GLExport.FTA.fta_source_358 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_359 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (gl_preorder NatModel.domain NatModel.addition 2 c)))) := by
  exact GLExport.FTA.fta_source_359 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_368 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (gl_preorder NatModel.domain NatModel.addition m n)))))) := by
  exact GLExport.FTA.fta_source_368 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_377 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (m = n)))))) := by
  exact GLExport.FTA.fta_source_377 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_422 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition d a)) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_422 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_429 : (∀ (a : Nat), ((NatModel.domain a) → (∀ (b : Nat), ((NatModel.domain b) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a b) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 b a)))))) := by
  exact GLExport.FTA.fta_source_429 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_441 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (p : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication p b c) → ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_preorder NatModel.domain NatModel.multiplication y c))))))) := by
  exact GLExport.FTA.fta_source_441 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_453 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_or7 1 m NatModel.domain NatModel.addition 2))) := by
  exact GLExport.FTA.fta_source_453 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_454 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_or7 1 m NatModel.domain NatModel.addition 2))) := by
  exact GLExport.FTA.fta_source_454 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_455 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 a)) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_455 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_466 : (∀ (p : Nat) (q : Nat), ((gl_preorder NatModel.domain NatModel.multiplication p q) → (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 q) → (gl_inSequence NatModel.domain p f))))))) := by
  exact GLExport.FTA.fta_source_466 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_472 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_preorder NatModel.domain NatModel.multiplication b d) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 c) → (gl_preorder NatModel.domain NatModel.multiplication e a))))))) := by
  exact GLExport.FTA.fta_source_472 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_473 : (∀ (p : Nat) (k : Nat), ((gl_strictOrder NatModel.domain NatModel.addition p k) → (∀ (P : GLBinaryRelation Nat), ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 P) → (∀ (m : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m P) → ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication P 0 m p) → (gl_preorder NatModel.domain NatModel.addition 2 k)))))))) := by
  exact GLExport.FTA.fta_source_473 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_475 : (∀ (M : GLSet Nat) (m : Nat), ((gl_minimum NatModel.domain NatModel.addition M m) → ((gl_divisorSet NatModel.domain NatModel.addition NatModel.multiplication 2 m M) → (gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 m)))) := by
  exact GLExport.FTA.fta_source_475 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_485 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → (gl_preorder NatModel.domain NatModel.addition 1 p)))))) := by
  exact GLExport.FTA.fta_source_485 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_486 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (n = m)))))) := by
  exact GLExport.FTA.fta_source_486 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_500 : (∀ (b : Nat), ((NatModel.domain b) → (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 0 b))))) := by
  exact GLExport.FTA.fta_source_500 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_254 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence452 M y NatModel.domain NatModel.addition 0))))) := by
  exact GLExport.FTA.fta_source_254 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_289 : (∀ (y : Nat) (z : Nat) (f : GLBinaryRelation Nat), ((f y z) → (∀ (x : Nat), ((NatModel.successor x y) → ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_existence449 NatModel.domain NatModel.addition x f y z)))))) := by
  exact GLExport.FTA.fta_source_289 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_319 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or53 NatModel.domain NatModel.addition 2 c b))) := by
  exact GLExport.FTA.fta_source_319 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_320 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or53 NatModel.domain NatModel.addition 2 c b))) := by
  exact GLExport.FTA.fta_source_320 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_360 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or42 NatModel.domain NatModel.addition 2 c NatModel.multiplication b))) := by
  exact GLExport.FTA.fta_source_360 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_361 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or42 NatModel.domain NatModel.addition 2 c NatModel.multiplication b))) := by
  exact GLExport.FTA.fta_source_361 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_369 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition a e)) → (gl_preorder NatModel.domain NatModel.addition b d)))))) := by
  exact GLExport.FTA.fta_source_369 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_374 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((gl_strictOrder NatModel.domain NatModel.addition c e) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_374 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_378 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_378 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_398 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition n m)) → ((¬ (n = m)) → (gl_strictOrder NatModel.domain NatModel.addition m n))))))) := by
  exact GLExport.FTA.fta_source_398 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_423 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → (gl_or58 NatModel.domain NatModel.addition d a c e))))) := by
  exact GLExport.FTA.fta_source_423 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_425 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → (gl_or58 NatModel.domain NatModel.addition d a c e))))) := by
  exact GLExport.FTA.fta_source_425 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_430 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_strictOrder NatModel.domain NatModel.addition b d) → (gl_preorder NatModel.domain NatModel.addition e a)))))) := by
  exact GLExport.FTA.fta_source_430 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_442 : (∀ (p : Nat) (P : GLBinaryRelation Nat), ((gl_inSequence NatModel.domain p P) → (∀ (m : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m P) → (∀ (q : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication P 0 m q) → (gl_preorder NatModel.domain NatModel.multiplication p q))))))) := by
  exact GLExport.FTA.fta_source_442 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_456 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 2 a)))) := by
  exact GLExport.FTA.fta_source_456 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_467 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (gl_inSequence NatModel.domain p f)))))) := by
  exact GLExport.FTA.fta_source_467 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_487 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (p : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication p y)) → ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_strictOrder NatModel.domain NatModel.addition y p)))))))) := by
  exact GLExport.FTA.fta_source_487 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_501 : (∀ (X : GLSet Nat), ((gl_subset X NatModel.domain) → (∀ (x : Nat), ((X x) → (gl_hasMinimum NatModel.domain NatModel.addition X))))) := by
  exact GLExport.FTA.fta_source_501 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_505 : (∀ (b : Nat), ((NatModel.domain b) → (gl_existence453 0 b NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication))) := by
  exact GLExport.FTA.fta_source_505 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_515 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or54 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_515 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_516 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or54 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_516 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_370 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition e c)) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_370 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_375 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n b) → ((gl_preorder NatModel.domain NatModel.multiplication n c) → (gl_preorder NatModel.domain NatModel.multiplication n a)))))) := by
  exact GLExport.FTA.fta_source_375 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_379 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication d b)) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))) := by
  exact GLExport.FTA.fta_source_379 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_381 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (d : Nat), ((NatModel.multiplication p d c) → ((gl_preorder NatModel.domain NatModel.multiplication b p) → (gl_preorder NatModel.domain NatModel.multiplication d a)))))))) := by
  exact GLExport.FTA.fta_source_381 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_382 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication a d)) → (gl_preorder NatModel.domain NatModel.multiplication d b)))))) := by
  exact GLExport.FTA.fta_source_382 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_385 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication a d)) → (gl_preorder NatModel.domain NatModel.multiplication 2 b)))))) := by
  exact GLExport.FTA.fta_source_385 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_386 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication 2 b)) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))) := by
  exact GLExport.FTA.fta_source_386 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_389 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication a d)) → (gl_preorder NatModel.domain NatModel.addition b d)))))) := by
  exact GLExport.FTA.fta_source_389 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_392 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition b d)) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_392 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_395 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication d b)) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_395 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_399 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or55 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_399 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_400 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or55 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_400 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_405 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication a d)) → (gl_strictOrder NatModel.domain NatModel.addition b d)))))) := by
  exact GLExport.FTA.fta_source_405 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_416 : (∀ (y : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence y a f g) → (∀ (x : Nat), ((NatModel.successor x y) → ((NatModel.domain a) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_sequence NatModel.domain NatModel.addition 0 y g))))))) := by
  exact GLExport.FTA.fta_source_416 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_424 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication b m) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b m) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c a)))))) := by
  exact GLExport.FTA.fta_source_424 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_431 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))) := by
  exact GLExport.FTA.fta_source_431 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_432 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → ((NatModel.multiplication p b c) → ((gl_preorder NatModel.domain NatModel.multiplication b p) → (gl_preorder NatModel.domain NatModel.multiplication p a))))))) := by
  exact GLExport.FTA.fta_source_432 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_437 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 a d) → (gl_preorder NatModel.domain NatModel.multiplication d b)))))) := by
  exact GLExport.FTA.fta_source_437 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_457 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or35 NatModel.domain NatModel.addition c b 2 a))) := by
  exact GLExport.FTA.fta_source_457 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_458 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or35 NatModel.domain NatModel.addition c b 2 a))) := by
  exact GLExport.FTA.fta_source_458 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_462 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → (gl_preorder NatModel.domain NatModel.addition 2 p)))))) := by
  exact GLExport.FTA.fta_source_462 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_463 : (∀ (p : Nat) (P : GLBinaryRelation Nat), ((gl_inSequence NatModel.domain p P) → (∀ (m : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m P) → (∀ (q : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication P 0 m q) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 q) → (gl_preorder NatModel.domain NatModel.addition 1 p)))))))) := by
  exact GLExport.FTA.fta_source_463 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_468 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((gl_preorder NatModel.domain NatModel.multiplication c e) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 b) → (gl_preorder NatModel.domain NatModel.multiplication a d))))))) := by
  exact GLExport.FTA.fta_source_468 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_476 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_preorder NatModel.domain NatModel.multiplication 2 a) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 b) → (gl_preorder NatModel.domain NatModel.multiplication 2 d))))))) := by
  exact GLExport.FTA.fta_source_476 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_488 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (d : Nat), ((NatModel.multiplication p d c) → ((gl_preorder NatModel.domain NatModel.multiplication p b) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))))) := by
  exact GLExport.FTA.fta_source_488 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_494 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition d a)) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_494 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_502 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (∀ (D : GLSet Nat), ((gl_divisorSet NatModel.domain NatModel.addition NatModel.multiplication 2 m D) → (gl_hasMinimum NatModel.domain NatModel.addition D))))) := by
  exact GLExport.FTA.fta_source_502 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_508 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_or47 NatModel.domain NatModel.multiplication p y NatModel.addition))))))) := by
  exact GLExport.FTA.fta_source_508 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_509 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_or47 NatModel.domain NatModel.multiplication p y NatModel.addition))))))) := by
  exact GLExport.FTA.fta_source_509 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_513 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → (gl_or58 NatModel.domain NatModel.addition a e b d))))) := by
  exact GLExport.FTA.fta_source_513 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_514 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → (gl_or58 NatModel.domain NatModel.addition a e b d))))) := by
  exact GLExport.FTA.fta_source_514 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_371 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or58 NatModel.domain NatModel.addition e c a d))))) := by
  exact GLExport.FTA.fta_source_371 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_372 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or58 NatModel.domain NatModel.addition e c a d))))) := by
  exact GLExport.FTA.fta_source_372 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_376 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication 2 m) → ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 b c) → (gl_preorder NatModel.domain NatModel.multiplication b m)))))) := by
  exact GLExport.FTA.fta_source_376 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_383 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or53 NatModel.domain NatModel.multiplication a d b))))) := by
  exact GLExport.FTA.fta_source_383 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_384 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or53 NatModel.domain NatModel.multiplication a d b))))) := by
  exact GLExport.FTA.fta_source_384 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_387 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or35 NatModel.domain NatModel.multiplication 2 b a d))))) := by
  exact GLExport.FTA.fta_source_387 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_388 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or35 NatModel.domain NatModel.multiplication 2 b a d))))) := by
  exact GLExport.FTA.fta_source_388 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_390 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or31 NatModel.domain NatModel.multiplication a d NatModel.addition b))))) := by
  exact GLExport.FTA.fta_source_390 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_391 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or31 NatModel.domain NatModel.multiplication a d NatModel.addition b))))) := by
  exact GLExport.FTA.fta_source_391 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_393 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or36 NatModel.domain NatModel.addition b d a))))) := by
  exact GLExport.FTA.fta_source_393 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_394 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or36 NatModel.domain NatModel.addition b d a))))) := by
  exact GLExport.FTA.fta_source_394 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_396 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or42 NatModel.domain NatModel.addition a d NatModel.multiplication b))))) := by
  exact GLExport.FTA.fta_source_396 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_397 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or42 NatModel.domain NatModel.addition a d NatModel.multiplication b))))) := by
  exact GLExport.FTA.fta_source_397 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_408 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n b) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication n a) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c n)))))) := by
  exact GLExport.FTA.fta_source_408 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_410 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication b m) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c m) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c a)))))) := by
  exact GLExport.FTA.fta_source_410 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_411 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((gl_preorder NatModel.domain NatModel.multiplication c d) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b d) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c a)))))) := by
  exact GLExport.FTA.fta_source_411 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_412 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat), ((gl_preorder NatModel.domain NatModel.multiplication d c) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b d) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication d a)))))) := by
  exact GLExport.FTA.fta_source_412 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_413 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b a) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b c)))) := by
  exact GLExport.FTA.fta_source_413 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_414 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or59 NatModel.domain NatModel.multiplication a d NatModel.addition b))))) := by
  exact GLExport.FTA.fta_source_414 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_415 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → (gl_or59 NatModel.domain NatModel.multiplication a d NatModel.addition b))))) := by
  exact GLExport.FTA.fta_source_415 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_417 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (a : Nat), ((NatModel.domain a) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_existence455 y a f NatModel.domain NatModel.addition 0))))))) := by
  exact GLExport.FTA.fta_source_417 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_434 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 b c) → (gl_preorder NatModel.domain NatModel.multiplication c a)))) := by
  exact GLExport.FTA.fta_source_434 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_438 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 b d) → (gl_preorder NatModel.domain NatModel.multiplication d a)))))) := by
  exact GLExport.FTA.fta_source_438 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_492 : (∀ (p : Nat) (P : GLBinaryRelation Nat), ((gl_inSequence NatModel.domain p P) → (∀ (m : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m P) → (∀ (q : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication P 0 m q) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 P) → (gl_preorder NatModel.domain NatModel.addition p q)))))))) := by
  exact GLExport.FTA.fta_source_492 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_493 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → ((gl_preorder NatModel.domain NatModel.addition 1 x) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_strictOrder NatModel.domain NatModel.addition y p)))))))) := by
  exact GLExport.FTA.fta_source_493 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_503 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (gl_existence454 NatModel.domain NatModel.addition NatModel.multiplication 2 m))) := by
  exact GLExport.FTA.fta_source_503 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_506 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or58 NatModel.domain NatModel.addition d a c e))))) := by
  exact GLExport.FTA.fta_source_506 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_507 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or58 NatModel.domain NatModel.addition d a c e))))) := by
  exact GLExport.FTA.fta_source_507 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_418 : (∀ (y : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence y a f g) → (∀ (m : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → (∀ (c : Nat), ((NatModel.multiplication a p c) → ((NatModel.successor m y) → ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication g 0 y c))))))))) := by
  exact GLExport.FTA.fta_source_418 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_440 : (∀ (a : Nat) (b : Nat), ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 a b) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b a))) := by
  exact GLExport.FTA.fta_source_440 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_447 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b d)) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 b) → (gl_preorder NatModel.domain NatModel.multiplication d a))))))) := by
  exact GLExport.FTA.fta_source_447 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_477 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (d : Nat), ((NatModel.multiplication p d c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication p b)) → (gl_preorder NatModel.domain NatModel.multiplication p a)))))))) := by
  exact GLExport.FTA.fta_source_477 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_495 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (m : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → ((gl_preorder NatModel.domain NatModel.addition 1 x) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → (gl_strictOrder NatModel.domain NatModel.addition y p))))))))) := by
  exact GLExport.FTA.fta_source_495 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_448 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 b) → (gl_or53 NatModel.domain NatModel.multiplication b d a)))))) := by
  exact GLExport.FTA.fta_source_448 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_449 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 b) → (gl_or53 NatModel.domain NatModel.multiplication b d a)))))) := by
  exact GLExport.FTA.fta_source_449 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_478 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (d : Nat), ((NatModel.multiplication p d c) → (gl_or49 NatModel.domain NatModel.multiplication p b a))))))) := by
  exact GLExport.FTA.fta_source_478 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_504 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (gl_existence447 NatModel.domain NatModel.addition 0 NatModel.successor NatModel.multiplication 1 2 m))) := by
  exact GLExport.FTA.fta_source_504 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_510 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (d : Nat), ((NatModel.multiplication p d c) → (gl_or49 NatModel.domain NatModel.multiplication p b a))))))) := by
  exact GLExport.FTA.fta_source_510 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_512 : (∀ (f : GLBinaryRelation Nat) (m : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a p c) → (∀ (y : Nat), ((NatModel.successor m y) → ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (gl_existence456 y a f NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 c)))))))) := by
  exact GLExport.FTA.fta_source_512 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_450 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication d b)) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 a) → (gl_preorder NatModel.domain NatModel.multiplication a d))))))) := by
  exact GLExport.FTA.fta_source_450 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_479 : (∀ (q : Nat) (p : Nat), ((gl_preorder NatModel.domain NatModel.multiplication q p) → (∀ (P : GLBinaryRelation Nat), ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 P) → (∀ (m : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m P) → ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication P 0 m p) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 q) → (gl_inSequence NatModel.domain q P))))))))) := by
  exact GLExport.FTA.fta_source_479 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_489 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (p : Nat), ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 p) → (∀ (d : Nat), ((NatModel.multiplication p d c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b d)) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))))) := by
  exact GLExport.FTA.fta_source_489 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_451 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 a) → (gl_or53 NatModel.domain NatModel.multiplication a d b)))))) := by
  exact GLExport.FTA.fta_source_451 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_452 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 a) → (gl_or53 NatModel.domain NatModel.multiplication a d b)))))) := by
  exact GLExport.FTA.fta_source_452 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_518 : (∀ (k : Nat) (P : GLBinaryRelation Nat) (n : Nat), ((gl_primeFactorSeq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 k P n) → (∀ (m : Nat) (Q : GLBinaryRelation Nat), ((gl_primeFactorSeq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m Q n) → (P = Q))))) := by
  exact GLExport.FTA.fta_source_518 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

end GLExport.NatResults
