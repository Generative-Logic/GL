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

theorem fta_source_155 : (gl_AnchorGauss NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity) := by
  exact GLExport.FTA.fta_source_155 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_156 : (gl_AnchorPeano NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1) := by
  exact GLExport.FTA.fta_source_156 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_157 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 a)) → (gl_preorder NatModel.domain NatModel.multiplication c b)))) := by
  exact GLExport.FTA.fta_source_157 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_158 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_158 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_161 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition b m)) → (¬ (c = m)))))) := by
  exact GLExport.FTA.fta_source_161 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_163 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (NatModel.addition b a c))) := by
  exact GLExport.FTA.fta_source_163 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_165 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_strictOrder NatModel.domain NatModel.addition b c) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_165 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_166 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (n = m)) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_166 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_169 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition n m)) → (n = m)))) := by
  exact GLExport.FTA.fta_source_169 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_175 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((gl_strictOrder NatModel.domain NatModel.addition m k) → (¬ (n = k)))))) := by
  exact GLExport.FTA.fta_source_175 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_179 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (NatModel.multiplication b a c))) := by
  exact GLExport.FTA.fta_source_179 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_182 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition n m)) → (gl_preorder NatModel.domain NatModel.multiplication m n)))) := by
  exact GLExport.FTA.fta_source_182 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_183 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication m n)) → (gl_strictOrder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_183 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_186 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((gl_preorder NatModel.domain NatModel.addition 1 n) → (¬ (0 = m))))) := by
  exact GLExport.FTA.fta_source_186 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_189 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((gl_preorder NatModel.domain NatModel.addition a d) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_189 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_193 : (∀ (n : Nat) (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (¬ (gl_strictOrder NatModel.domain NatModel.addition m n)))) := by
  exact GLExport.FTA.fta_source_193 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_194 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_preorder NatModel.domain NatModel.multiplication b c))) := by
  exact GLExport.FTA.fta_source_194 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_197 : (∀ (m : Nat), ((NatModel.domain m) → (gl_preorder NatModel.domain NatModel.multiplication 1 m))) := by
  exact GLExport.FTA.fta_source_197 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_206 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (∀ (b : Nat), ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication m b) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication b n))))) := by
  exact GLExport.FTA.fta_source_206 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_207 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n a) → ((gl_preorder NatModel.domain NatModel.multiplication n b) → (gl_preorder NatModel.domain NatModel.multiplication n c)))))) := by
  exact GLExport.FTA.fta_source_207 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_224 : (∀ (M : GLSet Nat), ((gl_EnumerationSet1 0 M) → (gl_interval NatModel.domain NatModel.addition 0 0 M))) := by
  exact GLExport.FTA.fta_source_224 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_232 : (∀ (n : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence n a f g) → (g n a))) := by
  exact GLExport.FTA.fta_source_232 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_233 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((gl_preorder NatModel.domain NatModel.addition c e) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_233 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_235 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition c b) → (0 = a)))) := by
  exact GLExport.FTA.fta_source_235 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_241 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a 1 c) → (∀ (b : Nat) (d : Nat), ((NatModel.multiplication b a d) → (∀ (e : Nat), ((NatModel.multiplication b c e) → (NatModel.addition d b e))))))) := by
  exact GLExport.FTA.fta_source_241 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_242 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (y : Nat), ((f m y) → (gl_inSequence NatModel.domain y f))))) := by
  exact GLExport.FTA.fta_source_242 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_243 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (¬ (0 = n)))))) := by
  exact GLExport.FTA.fta_source_243 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_246 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication 0 m) → (0 = m))) := by
  exact GLExport.FTA.fta_source_246 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_247 : (gl_AnchorPeano NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1) := by
  exact GLExport.FTA.fta_source_247 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_251 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (¬ (a = c))))) := by
  exact GLExport.FTA.fta_source_251 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_252 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((a = c) → (gl_preorder NatModel.domain NatModel.multiplication c b)))) := by
  exact GLExport.FTA.fta_source_252 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_254 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_preorder NatModel.domain NatModel.addition b c))) := by
  exact GLExport.FTA.fta_source_254 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_261 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (b = c)) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_261 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_262 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition a c)) → (b = c)))) := by
  exact GLExport.FTA.fta_source_262 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_264 : (∀ (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (∀ (g : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b g) → (f = g))))) := by
  exact GLExport.FTA.fta_source_264 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_267 : (∀ (f : GLBinaryRelation Nat) (X : GLSet Nat), ((gl_fXY f X NatModel.domain) → (∀ (Y : GLSet Nat), ((gl_fXY f Y NatModel.domain) → (X = Y))))) := by
  exact GLExport.FTA.fta_source_267 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_274 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (∀ (k : Nat), ((gl_strictOrder NatModel.domain NatModel.addition k n) → (¬ (m = k)))))) := by
  exact GLExport.FTA.fta_source_274 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_279 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((¬ (n = m)) → (gl_preorder NatModel.domain NatModel.addition 1 n)))) := by
  exact GLExport.FTA.fta_source_279 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_281 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((f x y) → (∀ (z : Nat) (t : Nat), ((f z t) → ((¬ (y = t)) → (¬ (x = z))))))))) := by
  exact GLExport.FTA.fta_source_281 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_282 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((f x y) → (∀ (z : Nat) (t : Nat), ((f z t) → ((x = z) → (y = t)))))))) := by
  exact GLExport.FTA.fta_source_282 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_285 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (¬ (n = m)))))) := by
  exact GLExport.FTA.fta_source_285 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_296 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((gl_preorder NatModel.domain NatModel.multiplication a d) → (gl_preorder NatModel.domain NatModel.multiplication c e)))))) := by
  exact GLExport.FTA.fta_source_296 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_300 : (∀ (m : Nat) (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 m M) → (∀ (L : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 m L) → (M = L))))) := by
  exact GLExport.FTA.fta_source_300 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_301 : (∀ (m : Nat), ((NatModel.domain m) → (gl_preorder NatModel.domain NatModel.addition 0 m))) := by
  exact GLExport.FTA.fta_source_301 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_310 : (∀ (n : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (T : GLBinaryRelation Nat), ((gl_termSeq NatModel.domain NatModel.addition NatModel.multiplication 0 n U P T) → (∀ (R : GLBinaryRelation Nat), ((gl_termSeq NatModel.domain NatModel.addition NatModel.multiplication 0 n U P R) → (∀ (x : Nat) (y : Nat), ((T x y) → (gl_existence0 NatModel.domain x R))))))) := by
  exact GLExport.FTA.fta_source_310 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_322 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((f x y) → (∀ (z : Nat), ((f x z) → (y = z))))))) := by
  exact GLExport.FTA.fta_source_322 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_324 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (k : Nat) (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 k g) → (∀ (i : Nat) (t : Nat), ((gl_termAt NatModel.multiplication i g f t) → (∀ (x : Nat), ((gl_termAt NatModel.multiplication i g f x) → (t = x))))))))) := by
  exact GLExport.FTA.fta_source_324 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_327 : (∀ (f : GLBinaryRelation Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 0 p) → (∀ (y : Nat), ((f 0 y) → (p = y))))) := by
  exact GLExport.FTA.fta_source_327 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_345 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shiftRight NatModel.domain NatModel.addition 0 n 0 P Q) → (gl_agree NatModel.domain NatModel.addition n P Q))) := by
  exact GLExport.FTA.fta_source_345 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_410 : (∀ (n : Nat) (r : Nat) (k : Nat) (x : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shrInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n r k x U P Q) → (∀ (c : Nat), ((NatModel.addition r k c) → ((gl_preorder NatModel.domain NatModel.addition c n) → (gl_shrEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r c k x U P Q)))))) := by
  exact GLExport.FTA.fta_source_410 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_418 : (∀ (n : Nat) (r : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shlInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n r k U P Q) → (∀ (c : Nat), ((NatModel.addition r k c) → ((gl_preorder NatModel.domain NatModel.addition c n) → (gl_shlEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r c k U P Q)))))) := by
  exact GLExport.FTA.fta_source_418 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_435 : (∀ (n : Nat) (d : Nat) (r : Nat) (U : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_tailInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n d r U Q) → (∀ (c : Nat), ((NatModel.addition d r c) → ((gl_preorder NatModel.domain NatModel.addition c n) → (gl_tailEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 d c U Q)))))) := by
  exact GLExport.FTA.fta_source_435 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_437 : (∀ (a : Nat) (b : Nat), ((gl_xnorGate 0 1 a b 1) → (a = b))) := by
  exact GLExport.FTA.fta_source_437 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_440 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xnorGate 0 1 a b c) → ((a = b) → (c = 1)))) := by
  exact GLExport.FTA.fta_source_440 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_442 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_agree NatModel.domain NatModel.addition y P Q) → (gl_agree NatModel.domain NatModel.addition x P Q))))) := by
  exact GLExport.FTA.fta_source_442 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_450 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → (gl_sumBit 0 1 a b c x))) := by
  exact GLExport.FTA.fta_source_450 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_451 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (z : Nat) (g : GLBinaryRelation Nat), ((g x z) → (∀ (t : Nat) (h : GLBinaryRelation Nat), ((h x t) → ((gl_faCOut NatModel.domain 0 1 y z t) → (gl_carryAtOut NatModel.domain 0 1 x f g h)))))))) := by
  exact GLExport.FTA.fta_source_451 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_452 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (z : Nat) (g : GLBinaryRelation Nat), ((g x z) → (∀ (t : Nat) (h : GLBinaryRelation Nat), ((h x t) → ((gl_sumBitOut NatModel.domain 0 1 y z t) → (gl_sumAtOut NatModel.domain 0 1 x f g h)))))))) := by
  exact GLExport.FTA.fta_source_452 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_453 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → (∀ (c₁ : Nat), ((gl_andGate 0 1 a b c₁) → (∀ (b₁ : Nat) (c₂ : Nat), ((gl_andGate 0 1 c b₁ c₂) → (∀ (c₃ : Nat), ((gl_xorGate 0 1 c b₁ c₃) → (∀ (c₄ : Nat), ((gl_orGate 0 1 c₁ c₂ c₄) → (gl_fullAdder 0 1 a b b₁ c₃ c₄))))))))))) := by
  exact GLExport.FTA.fta_source_453 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_454 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → (∀ (c₁ : Nat), ((gl_andGate 0 1 a b c₁) → (∀ (b₂ : Nat) (b₁ : Nat), ((gl_andGate 0 1 c b₂ b₁) → (∀ (c₂ : Nat), ((gl_xorGate 0 1 c b₂ c₂) → ((gl_orOut NatModel.domain 0 1 c₁ b₁) → (gl_faY NatModel.domain 0 1 a b b₂ c₂)))))))))) := by
  exact GLExport.FTA.fta_source_454 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_455 : (∀ (i : Nat) (Q : GLBinaryRelation Nat) (q : Nat), ((gl_loAndCell 0 1 i Q q) → (q = 0))) := by
  exact GLExport.FTA.fta_source_455 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_457 : (∀ (a : Nat) (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 a b f) → (f a b))) := by
  exact GLExport.FTA.fta_source_457 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_463 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_andGate 0 1 a b c) → ((¬ (c = 0)) → (c = 1)))) := by
  exact GLExport.FTA.fta_source_463 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_464 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_andGate 0 1 a b c) → ((¬ (c = 1)) → (c = 0)))) := by
  exact GLExport.FTA.fta_source_464 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_466 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_orGate 0 1 a b c) → ((¬ (c = 0)) → (c = 1)))) := by
  exact GLExport.FTA.fta_source_466 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_468 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → ((¬ (y = 1)) → (y = 0)))) := by
  exact GLExport.FTA.fta_source_468 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_470 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → ((¬ (c = 1)) → (c = 0)))) := by
  exact GLExport.FTA.fta_source_470 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_471 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → ((¬ (c = 0)) → (c = 1)))) := by
  exact GLExport.FTA.fta_source_471 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_476 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((f x y) → (gl_preorder NatModel.domain NatModel.addition x m))))) := by
  exact GLExport.FTA.fta_source_476 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_484 : (∀ (n : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence n a f g) → (∀ (x : Nat) (y : Nat), ((g x y) → ((gl_strictOrder NatModel.domain NatModel.addition x n) → (f x y)))))) := by
  exact GLExport.FTA.fta_source_484 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_485 : (∀ (n : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence n a f g) → (∀ (x : Nat) (y : Nat), ((f x y) → (g x y))))) := by
  exact GLExport.FTA.fta_source_485 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_486 : (∀ (P : GLBinaryRelation Nat), ((gl_bitSeq NatModel.domain NatModel.addition 2 P) → (∀ (n : Nat) (a : Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence n a P g) → ((gl_strictOrder NatModel.domain NatModel.addition a 2) → (gl_bitSeq NatModel.domain NatModel.addition 2 g)))))) := by
  exact GLExport.FTA.fta_source_486 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_491 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_orGate 0 1 a b c) → ((¬ (c = 1)) → (c = 0)))) := by
  exact GLExport.FTA.fta_source_491 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_496 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((f x y) → (NatModel.domain x))))) := by
  exact GLExport.FTA.fta_source_496 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_512 : (∀ (i : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (e : Nat), ((gl_loCell 0 1 i P Q e) → (P i e))) := by
  exact GLExport.FTA.fta_source_512 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_556 : (∀ (e : Nat) (P : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P R) → (∀ (n : Nat) (k : Nat) (P₁ : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_downLevel NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P₁ Q P S) → (gl_classCarry NatModel.domain NatModel.multiplication e S R))))) := by
  exact GLExport.FTA.fta_source_556 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_577 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_exclPair NatModel.multiplication 0 P Q) → (gl_exclClass NatModel.domain NatModel.multiplication 0 1 P Q))) := by
  exact GLExport.FTA.fta_source_577 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_578 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → (gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R))) := by
  exact GLExport.FTA.fta_source_578 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_591 : (∀ (a : Nat), ((a = 0) → (∀ (x : Nat), ((gl_or4 x 0 1) → (gl_andOut NatModel.domain 0 1 a x))))) := by
  exact GLExport.FTA.fta_source_591 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_595 : (∀ (a : Nat), ((a = 1) → (∀ (x : Nat), ((gl_or4 x 0 1) → (gl_orOut NatModel.domain 0 1 a x))))) := by
  exact GLExport.FTA.fta_source_595 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_604 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_faX NatModel.domain 0 1 a b c) → (gl_sumBitOut NatModel.domain 0 1 a b c))) := by
  exact GLExport.FTA.fta_source_604 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_611 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (gl_preorder NatModel.domain NatModel.addition m m))) := by
  exact GLExport.FTA.fta_source_611 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_612 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (c : Nat) (R : GLBinaryRelation Nat), ((gl_carryRun NatModel.domain NatModel.successor NatModel.addition 0 1 2 y P Q c R) → (gl_adderFrame NatModel.domain NatModel.successor NatModel.addition 0 1 2 n y P Q c R))))))) := by
  exact GLExport.FTA.fta_source_612 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_616 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_faX NatModel.domain 0 1 a b c) → (gl_faCOut NatModel.domain 0 1 a b c))) := by
  exact GLExport.FTA.fta_source_616 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_159 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or17 NatModel.domain NatModel.multiplication c b NatModel.addition 1 a))) := by
  exact GLExport.FTA.fta_source_159 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_160 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or17 NatModel.domain NatModel.multiplication c b NatModel.addition 1 a))) := by
  exact GLExport.FTA.fta_source_160 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_162 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n b) → (gl_preorder NatModel.domain NatModel.addition n c))))) := by
  exact GLExport.FTA.fta_source_162 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_164 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → ((gl_preorder NatModel.domain NatModel.addition b d) → (gl_preorder NatModel.domain NatModel.addition e a)))))) := by
  exact GLExport.FTA.fta_source_164 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_170 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or15 n m NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_170 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_171 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or15 n m NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_171 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_176 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_strictOrder NatModel.domain NatModel.addition x y))) := by
  exact GLExport.FTA.fta_source_176 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_184 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or16 NatModel.domain NatModel.multiplication m n NatModel.addition))) := by
  exact GLExport.FTA.fta_source_184 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_185 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or16 NatModel.domain NatModel.multiplication m n NatModel.addition))) := by
  exact GLExport.FTA.fta_source_185 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_225 : (gl_existence19 0 NatModel.domain NatModel.addition) := by
  exact GLExport.FTA.fta_source_225 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_236 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (m : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication b m)) → (¬ (c = m)))))) := by
  exact GLExport.FTA.fta_source_236 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_238 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n a) → ((gl_preorder NatModel.domain NatModel.addition n b) → (gl_preorder NatModel.domain NatModel.addition n c)))))) := by
  exact GLExport.FTA.fta_source_238 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_239 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication c b) → (gl_preorder NatModel.domain NatModel.multiplication a b)))) := by
  exact GLExport.FTA.fta_source_239 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_240 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_strictOrder NatModel.domain NatModel.addition c b) → (0 = a)))) := by
  exact GLExport.FTA.fta_source_240 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_244 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((¬ (gl_preorder NatModel.domain NatModel.multiplication n m)) → (¬ (1 = n)))))) := by
  exact GLExport.FTA.fta_source_244 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_253 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or25 NatModel.domain NatModel.multiplication c b a))) := by
  exact GLExport.FTA.fta_source_253 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_255 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_strictOrder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_255 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_258 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c b)) → (¬ (1 = a))))) := by
  exact GLExport.FTA.fta_source_258 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_259 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((1 = a) → (gl_preorder NatModel.domain NatModel.multiplication c b)))) := by
  exact GLExport.FTA.fta_source_259 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_263 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or7 b c NatModel.domain NatModel.addition a))) := by
  exact GLExport.FTA.fta_source_263 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_265 : (∀ (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_existence28 0 b f))) := by
  exact GLExport.FTA.fta_source_265 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_266 : (∀ (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_existence27 0 b f))) := by
  exact GLExport.FTA.fta_source_266 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_268 : (∀ (n : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition n f g) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication g 0 n p) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 n p))))) := by
  exact GLExport.FTA.fta_source_268 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_271 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((¬ (1 = y)) → (gl_preorder NatModel.domain NatModel.addition 1 x)))) := by
  exact GLExport.FTA.fta_source_271 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_272 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 x)) → (1 = y)))) := by
  exact GLExport.FTA.fta_source_272 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_280 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → (gl_or22 n m NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_280 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_283 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((f x y) → (∀ (z : Nat) (t : Nat), ((f z t) → (gl_or1 y t x z))))))) := by
  exact GLExport.FTA.fta_source_283 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_284 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 a)) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_284 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_288 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.multiplication b a) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_288 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_291 : (∀ (m : Nat), ((NatModel.domain m) → ((¬ (0 = m)) → (gl_preorder NatModel.domain NatModel.addition 1 m)))) := by
  exact GLExport.FTA.fta_source_291 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_298 : (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 m)) → (0 = m)))) := by
  exact GLExport.FTA.fta_source_298 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_309 : (∀ (p : Nat) (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d u e) → (∀ (p₁ : Nat) (d₁ : Nat) (e₁ : Nat), ((gl_mac NatModel.addition NatModel.multiplication p₁ d₁ u e₁) → (∀ (c : Nat), ((NatModel.addition p p₁ c) → (∀ (a : Nat), ((NatModel.addition d d₁ a) → (∀ (e₂ : Nat), ((gl_mac NatModel.addition NatModel.multiplication c a u e₂) → (NatModel.addition e e₁ e₂))))))))))) := by
  exact GLExport.FTA.fta_source_309 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_311 : (∀ (f : GLBinaryRelation Nat) (y : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 y p) → (∀ (x : Nat), ((NatModel.successor x y) → (gl_existence39 NatModel.domain NatModel.successor NatModel.addition f 0 x))))) := by
  exact GLExport.FTA.fta_source_311 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_312 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_orGate 0 1 a b c) → (∀ (c₁ : Nat), ((gl_andGate 0 1 a b c₁) → (∀ (d : Nat), ((NatModel.addition c c₁ d) → (NatModel.addition a b d))))))) := by
  exact GLExport.FTA.fta_source_312 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_314 : (∀ (n : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition n f g) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 n p) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition g 0 n p))))) := by
  exact GLExport.FTA.fta_source_314 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_316 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_andGate 0 1 a b c) → (NatModel.multiplication a b c))) := by
  exact GLExport.FTA.fta_source_316 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_325 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (k : Nat) (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 k g) → (∀ (n : Nat) (T : GLBinaryRelation Nat), ((gl_termSeq NatModel.domain NatModel.addition NatModel.multiplication 0 n g f T) → (∀ (i : Nat) (t : Nat), ((gl_termAt NatModel.multiplication i g f t) → (gl_onlyValue i t T))))))))) := by
  exact GLExport.FTA.fta_source_325 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_326 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (k : Nat) (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 k g) → (∀ (n : Nat) (T : GLBinaryRelation Nat), ((gl_termSeq NatModel.domain NatModel.addition NatModel.multiplication 0 n g f T) → (∀ (R : GLBinaryRelation Nat), ((gl_termSeq NatModel.domain NatModel.addition NatModel.multiplication 0 n g f R) → (T = R))))))))) := by
  exact GLExport.FTA.fta_source_326 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_335 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat) (u : Nat), ((gl_adderEq NatModel.addition NatModel.multiplication a b c x y u) → (∀ (a₁ : Nat) (b₁ : Nat) (x₁ : Nat) (y₁ : Nat), ((gl_adderEq NatModel.addition NatModel.multiplication a₁ b₁ y x₁ y₁ 2) → (∀ (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication a a₁ u e) → (∀ (e₁ : Nat), ((gl_mac NatModel.addition NatModel.multiplication b b₁ u e₁) → (∀ (e₂ : Nat), ((gl_mac NatModel.addition NatModel.multiplication x x₁ u e₂) → (∀ (d : Nat), ((NatModel.multiplication 2 u d) → (gl_adderEq NatModel.addition NatModel.multiplication e e₁ c e₂ y₁ d))))))))))))) := by
  exact GLExport.FTA.fta_source_335 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_342 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (e : Nat) (c₁ : Nat), ((NatModel.multiplication a e c₁) → (∀ (d : Nat), ((NatModel.multiplication d b e) → (NatModel.multiplication d c c₁))))))) := by
  exact GLExport.FTA.fta_source_342 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_349 : (∀ (p : Nat) (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d u e) → (∀ (p₁ : Nat) (c : Nat), ((gl_mac NatModel.addition NatModel.multiplication p₁ c u e) → (∀ (b : Nat), ((NatModel.addition d b c) → (gl_mac NatModel.addition NatModel.multiplication p₁ b u p))))))) := by
  exact GLExport.FTA.fta_source_349 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_352 : (∀ (n : Nat) (q : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_muxWord NatModel.domain NatModel.addition 0 1 n q P Q R) → (∀ (x : Nat) (y : Nat), ((R x y) → (gl_muxCell 0 1 x q P Q y))))) := by
  exact GLExport.FTA.fta_source_352 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_376 : (∀ (a : Nat) (c : Nat), ((gl_notGate 0 1 a c) → (NatModel.addition a c 1))) := by
  exact GLExport.FTA.fta_source_376 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_383 : (∀ (a : Nat) (b : Nat) (x : Nat) (u : Nat), ((gl_adderEq NatModel.addition NatModel.multiplication a b 1 x 1 u) → (∀ (a₁ : Nat), ((gl_sumSucc NatModel.successor NatModel.addition a₁ b u) → (NatModel.addition a₁ x a))))) := by
  exact GLExport.FTA.fta_source_383 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_386 : (∀ (a : Nat) (b : Nat) (x : Nat) (u : Nat), ((gl_adderEq NatModel.addition NatModel.multiplication a b 1 x 0 u) → (∀ (a₁ : Nat), ((gl_sumSucc NatModel.successor NatModel.addition a₁ b u) → (gl_sumEq NatModel.addition a₁ x a u))))) := by
  exact GLExport.FTA.fta_source_386 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_392 : (∀ (a : Nat) (c : Nat) (x : Nat) (y : Nat) (u : Nat), ((gl_incEq NatModel.addition NatModel.multiplication a c x y u) → (∀ (a₁ : Nat) (x₁ : Nat) (y₁ : Nat), ((gl_incEq NatModel.addition NatModel.multiplication a₁ y x₁ y₁ 2) → (∀ (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication a a₁ u e) → (∀ (e₁ : Nat), ((gl_mac NatModel.addition NatModel.multiplication x x₁ u e₁) → (∀ (d : Nat), ((NatModel.multiplication 2 u d) → (gl_incEq NatModel.addition NatModel.multiplication e c e₁ y₁ d))))))))))) := by
  exact GLExport.FTA.fta_source_392 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_403 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat) (t : Nat), ((NatModel.successor z t) → (∀ (c : Nat), ((NatModel.addition z y c) → (∀ (u : Nat), ((NatModel.successor c u) → (gl_dropFrame NatModel.successor NatModel.addition c u y t x z))))))))) := by
  exact GLExport.FTA.fta_source_403 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_411 : (∀ (p : Nat) (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d u e) → (∀ (d₁ : Nat) (u₁ : Nat) (e₁ : Nat), ((gl_mac NatModel.addition NatModel.multiplication u d₁ u₁ e₁) → (∀ (c : Nat) (e₂ : Nat), ((gl_mac NatModel.addition NatModel.multiplication e d₁ c e₂) → ((NatModel.multiplication d u₁ c) → (gl_mac NatModel.addition NatModel.multiplication p d e₁ e₂)))))))) := by
  exact GLExport.FTA.fta_source_411 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_420 : (∀ (r : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (x : Nat), ((gl_valStep NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r k U P x) → (∀ (r₁ : Nat) (j : Nat) (P₁ : GLBinaryRelation Nat) (y : Nat), ((gl_valStep NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r₁ j U P₁ y) → (∀ (k₁ : Nat), ((gl_shlEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r r₁ k₁ U P P₁) → ((gl_shlCell NatModel.multiplication k j k₁ U P P₁) → (∀ (z : Nat), ((U k₁ z) → (NatModel.multiplication z x y)))))))))) := by
  exact GLExport.FTA.fta_source_420 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_424 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m g) → ((gl_agree NatModel.domain NatModel.addition m f g) → (f = g)))))) := by
  exact GLExport.FTA.fta_source_424 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_427 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (r : Nat) (k : Nat) (U : GLBinaryRelation Nat) (x : Nat), ((gl_valStep NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r k U f x) → ((gl_valZero NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r U f) → ((f k 0) → (x = 0))))))) := by
  exact GLExport.FTA.fta_source_427 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_430 : (∀ (r : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (x : Nat), ((gl_valStep NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r k U P x) → ((gl_valZero NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r U P) → (gl_termAt NatModel.multiplication k U P x)))) := by
  exact GLExport.FTA.fta_source_430 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_433 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication b d u e) → (∀ (c₁ : Nat), ((NatModel.multiplication a d c₁) → (gl_shlSplitEq NatModel.addition NatModel.multiplication c c₁ u a e))))))) := by
  exact GLExport.FTA.fta_source_433 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_441 : (∀ (a : Nat) (c : Nat), ((gl_xnorGate 0 1 a a c) → (c = 1))) := by
  exact GLExport.FTA.fta_source_441 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_449 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_strictOrder NatModel.domain NatModel.addition n k) → (gl_agree NatModel.domain NatModel.addition n P R)))) := by
  exact GLExport.FTA.fta_source_449 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_456 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_prefixLevel NatModel.domain NatModel.addition 0 1 n k P Q R S) → (gl_exclBelow NatModel.domain NatModel.addition NatModel.multiplication 0 k R S))) := by
  exact GLExport.FTA.fta_source_456 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_465 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_andGate 0 1 a b c) → (gl_or4 c 0 1))) := by
  exact GLExport.FTA.fta_source_465 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_467 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → ((¬ (y = 0)) → (y = 1)))) := by
  exact GLExport.FTA.fta_source_467 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_472 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → ((¬ (x = 0)) → (x = 1)))) := by
  exact GLExport.FTA.fta_source_472 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_473 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → ((¬ (x = 1)) → (x = 0)))) := by
  exact GLExport.FTA.fta_source_473 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_475 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → (gl_or4 c 0 1))) := by
  exact GLExport.FTA.fta_source_475 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_479 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((NatModel.domain n) → (gl_existence0 NatModel.domain n f)))))) := by
  exact GLExport.FTA.fta_source_479 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_492 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_orGate 0 1 a b c) → (gl_or4 c 0 1))) := by
  exact GLExport.FTA.fta_source_492 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_494 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (m : Nat) (c : Nat) (R : GLBinaryRelation Nat), ((gl_carryRun NatModel.domain NatModel.successor NatModel.addition 0 1 2 m P Q c R) → (∀ (y : Nat), ((gl_carryAt NatModel.domain 0 1 m P Q R y) → (gl_carryCol NatModel.domain 0 1 m P Q R y))))))) := by
  exact GLExport.FTA.fta_source_494 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_513 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_prefixLevel NatModel.domain NatModel.addition 0 1 n k P Q R₁ S) → (gl_agreeBelow NatModel.domain NatModel.addition k R₁ R))))) := by
  exact GLExport.FTA.fta_source_513 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_548 : (∀ (n : Nat) (m : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat), ((gl_adderFrame NatModel.domain NatModel.successor NatModel.addition 0 1 2 n m P Q c R) → (∀ (k : Nat) (x : Nat), ((gl_sumAt 0 1 k P Q R x) → (∀ (y : Nat), ((P k y) → (∀ (z : Nat), ((Q k z) → (∀ (t : Nat), ((R k t) → (gl_sumBit 0 1 y z t x))))))))))) := by
  exact GLExport.FTA.fta_source_548 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_550 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (e : Nat), ((NatModel.addition c b e) → (∀ (d : Nat), ((NatModel.addition b b d) → (NatModel.addition a d e))))))) := by
  exact GLExport.FTA.fta_source_550 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_568 : (∀ (n : Nat) (k : Nat) (e : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_classLevel NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q R S) → (gl_exclClassBelow NatModel.domain NatModel.addition NatModel.multiplication 0 e k R S))) := by
  exact GLExport.FTA.fta_source_568 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_576 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (R : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication 1 f R) → (gl_agree NatModel.domain NatModel.addition m f R))))) := by
  exact GLExport.FTA.fta_source_576 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_167 : (∀ (M : GLSet Nat) (a : Nat) (L : GLSet Nat), ((gl_addToSet M a L) → (∀ (x : Nat), ((NatModel.successor x a) → ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_interval NatModel.domain NatModel.addition 0 a L)))))) := by
  exact GLExport.FTA.fta_source_167 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_172 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (n : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n y) → (gl_preorder NatModel.domain NatModel.addition n x))))) := by
  exact GLExport.FTA.fta_source_172 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_188 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition x m) → (gl_preorder NatModel.domain NatModel.addition y m))))) := by
  exact GLExport.FTA.fta_source_188 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_208 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n b) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication c n) → (gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication n a)))))) := by
  exact GLExport.FTA.fta_source_208 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_212 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition 2 b) → ((gl_preorder NatModel.domain NatModel.addition 1 c) → (gl_strictOrder NatModel.domain NatModel.addition a c))))) := by
  exact GLExport.FTA.fta_source_212 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_226 : (∀ (b : Nat), ((NatModel.domain b) → (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_sequence NatModel.domain NatModel.addition 0 0 f))))) := by
  exact GLExport.FTA.fta_source_226 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_245 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (gl_preorder NatModel.domain NatModel.addition 1 m))) := by
  exact GLExport.FTA.fta_source_245 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_256 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 a)) → (gl_preorder NatModel.domain NatModel.multiplication b c)))) := by
  exact GLExport.FTA.fta_source_256 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_260 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or21 NatModel.domain NatModel.multiplication c b 1 a))) := by
  exact GLExport.FTA.fta_source_260 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_273 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (gl_or23 1 y NatModel.domain NatModel.addition x))) := by
  exact GLExport.FTA.fta_source_273 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_275 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 2 n) → (¬ (1 = m))))) := by
  exact GLExport.FTA.fta_source_275 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_276 : (∀ (m : Nat) (n : Nat), ((¬ (m = n)) → ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_preorder NatModel.domain NatModel.addition 1 m)))) := by
  exact GLExport.FTA.fta_source_276 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_277 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 1 m)) → (m = n)))) := by
  exact GLExport.FTA.fta_source_277 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_286 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition c b)) → (gl_preorder NatModel.domain NatModel.addition 1 a)))) := by
  exact GLExport.FTA.fta_source_286 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_289 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.multiplication m n) → (n = m)))) := by
  exact GLExport.FTA.fta_source_289 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_290 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (0 = n))))) := by
  exact GLExport.FTA.fta_source_290 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_293 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (¬ (0 = m)))) := by
  exact GLExport.FTA.fta_source_293 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_299 : (∀ (m : Nat), ((NatModel.domain m) → (gl_or7 0 m NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_299 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_313 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → (∀ (c₁ : Nat), ((gl_andGate 0 1 a b c₁) → (∀ (d : Nat), ((NatModel.multiplication 2 c₁ d) → (∀ (e : Nat), ((NatModel.addition c d e) → (NatModel.addition a b e))))))))) := by
  exact GLExport.FTA.fta_source_313 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_315 : (∀ (f : GLBinaryRelation Nat) (m : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 m p) → (gl_existence41 NatModel.domain NatModel.addition m f NatModel.successor 0 p))) := by
  exact GLExport.FTA.fta_source_315 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_317 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → (∀ (c₁ : Nat), ((gl_andGate 0 1 a b c₁) → (∀ (b₁ : Nat) (c₂ : Nat), ((gl_andGate 0 1 c b₁ c₂) → (∀ (c₃ : Nat), ((gl_orGate 0 1 c₁ c₂ c₃) → (NatModel.addition c₁ c₂ c₃))))))))) := by
  exact GLExport.FTA.fta_source_317 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_328 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 m p) → (∀ (q : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 m q) → (p = q))))))) := by
  exact GLExport.FTA.fta_source_328 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_343 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_muxGate 0 1 0 a b c) → (c = a))) := by
  exact GLExport.FTA.fta_source_343 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_344 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_muxGate 0 1 1 a b c) → (c = b))) := by
  exact GLExport.FTA.fta_source_344 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_350 : (∀ (p : Nat) (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d u e) → ((gl_strictOrder NatModel.domain NatModel.addition e u) → (d = 0)))) := by
  exact GLExport.FTA.fta_source_350 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_353 : (∀ (i : Nat) (q : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat), ((gl_muxCell 0 1 i q P Q c) → (gl_strictOrder NatModel.domain NatModel.addition c 2))) := by
  exact GLExport.FTA.fta_source_353 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_355 : (∀ (i : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat), ((gl_muxCell 0 1 i 0 P Q c) → (P i c))) := by
  exact GLExport.FTA.fta_source_355 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_358 : (∀ (i : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat), ((gl_muxCell 0 1 i 1 P Q c) → (Q i c))) := by
  exact GLExport.FTA.fta_source_358 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_369 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → (gl_strictOrder NatModel.domain NatModel.addition c 2))) := by
  exact GLExport.FTA.fta_source_369 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_379 : (∀ (a : Nat) (c : Nat), ((gl_notGate 0 1 a c) → (gl_strictOrder NatModel.domain NatModel.addition c 2))) := by
  exact GLExport.FTA.fta_source_379 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_412 : (∀ (r : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (x : Nat), ((gl_valStep NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r k U P x) → (∀ (r₁ : Nat) (j : Nat) (P₁ : GLBinaryRelation Nat) (y : Nat), ((gl_valStep NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r₁ j U P₁ y) → (∀ (k₁ : Nat) (z : Nat), ((gl_shrEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r r₁ k₁ z U P₁ P) → ((gl_shlCell NatModel.multiplication k j k₁ U P P₁) → (∀ (t : Nat), ((U k₁ t) → (gl_mac NatModel.addition NatModel.multiplication z t x y)))))))))) := by
  exact GLExport.FTA.fta_source_412 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_425 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shiftRight NatModel.domain NatModel.addition 0 n 0 P Q) → (P = Q))) := by
  exact GLExport.FTA.fta_source_425 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_445 : (∀ (a : Nat) (c : Nat), ((gl_notGate 0 1 a c) → (gl_strictOrder NatModel.domain NatModel.addition a 2))) := by
  exact GLExport.FTA.fta_source_445 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_460 : (∀ (a : Nat) (p : Nat) (c : Nat) (y : Nat), ((gl_carryCell 0 1 a p c y) → (∀ (b : Nat) (c₁ : Nat), ((gl_andGate 0 1 p b c₁) → ((NatModel.multiplication a p 0) → ((NatModel.multiplication c b 0) → (NatModel.multiplication y c₁ 0))))))) := by
  exact GLExport.FTA.fta_source_460 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_469 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → (gl_or4 y 0 1))) := by
  exact GLExport.FTA.fta_source_469 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_474 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → (gl_or4 x 0 1))) := by
  exact GLExport.FTA.fta_source_474 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_477 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_strictOrder NatModel.domain NatModel.addition m n) → (m = 0)))) := by
  exact GLExport.FTA.fta_source_477 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_480 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition y m) → (gl_strictOrder NatModel.domain NatModel.addition x m))))) := by
  exact GLExport.FTA.fta_source_480 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_504 : (∀ (n : Nat), ((NatModel.domain n) → (gl_preorder NatModel.domain NatModel.multiplication n 0))) := by
  exact GLExport.FTA.fta_source_504 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_507 : (∀ (p : Nat) (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d u e) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication d b c) → (∀ (u₁ : Nat) (e₁ : Nat), ((gl_mac NatModel.addition NatModel.multiplication u b u₁ e₁) → (∀ (e₂ : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d e₁ e₂) → (gl_mac NatModel.addition NatModel.multiplication e c u₁ e₂))))))))) := by
  exact GLExport.FTA.fta_source_507 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_521 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_strictOrder NatModel.domain NatModel.addition n k) → (P = R)))) := by
  exact GLExport.FTA.fta_source_521 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_526 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_generateWord NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R) → (∀ (R₁ : GLBinaryRelation Nat), ((gl_propagateWord NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R₁) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((R y z) → (∀ (t : Nat), ((R₁ y t) → (gl_pairAt 0 1 x P Q z t))))))))))) := by
  exact GLExport.FTA.fta_source_526 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_551 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a a c) → (∀ (i : Nat), ((gl_lowerInClass NatModel.domain NatModel.addition NatModel.multiplication a c i) → (∀ (d : Nat), ((NatModel.addition i a d) → (gl_preorder NatModel.domain NatModel.multiplication c d))))))) := by
  exact GLExport.FTA.fta_source_551 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_592 : (∀ (a : Nat), ((a = 1) → (∀ (x : Nat), ((gl_or4 x 0 1) → (gl_andOut NatModel.domain 0 1 a x))))) := by
  exact GLExport.FTA.fta_source_592 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_599 : (∀ (a : Nat), ((a = 1) → (∀ (x : Nat), ((gl_or4 x 0 1) → (gl_xorOut NatModel.domain 0 1 a x))))) := by
  exact GLExport.FTA.fta_source_599 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_168 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (M : GLSet Nat), ((gl_interval NatModel.domain NatModel.addition 0 x M) → (gl_existence21 M y NatModel.domain NatModel.addition 0))))) := by
  exact GLExport.FTA.fta_source_168 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_173 : (∀ (y : Nat) (z : Nat) (f : GLBinaryRelation Nat), ((f y z) → (∀ (x : Nat), ((NatModel.successor x y) → (∀ (g : GLBinaryRelation Nat), ((gl_limitSequence NatModel.domain NatModel.addition x f g) → ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_appendToSequence y z g f)))))))) := by
  exact GLExport.FTA.fta_source_173 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_187 : (∀ (a : Nat), ((NatModel.domain a) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_existence16 NatModel.domain NatModel.addition NatModel.multiplication a m))))) := by
  exact GLExport.FTA.fta_source_187 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_190 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition d a)) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_190 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_198 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (gl_preorder NatModel.domain NatModel.addition m n)))))) := by
  exact GLExport.FTA.fta_source_198 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_215 : (∀ (x : Nat) (y : Nat) (f : GLBinaryRelation Nat), ((f x y) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → ((gl_preorder NatModel.domain NatModel.addition 1 x) → ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 f) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_strictOrder NatModel.domain NatModel.addition y p)))))))) := by
  exact GLExport.FTA.fta_source_215 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_227 : (∀ (b : Nat), ((NatModel.domain b) → (gl_existence20 0 b NatModel.domain NatModel.addition))) := by
  exact GLExport.FTA.fta_source_227 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_230 : (∀ (M : GLSet Nat) (m : Nat), ((gl_minimum NatModel.domain NatModel.addition M m) → (∀ (k : Nat), ((gl_divisorSet NatModel.domain NatModel.addition NatModel.multiplication 2 k M) → (gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 m))))) := by
  exact GLExport.FTA.fta_source_230 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_257 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or17 NatModel.domain NatModel.addition 1 a NatModel.multiplication b c))) := by
  exact GLExport.FTA.fta_source_257 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_278 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_or22 m n NatModel.domain NatModel.addition 1))) := by
  exact GLExport.FTA.fta_source_278 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_287 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (gl_or24 NatModel.domain NatModel.addition 1 a c b))) := by
  exact GLExport.FTA.fta_source_287 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_292 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_preorder NatModel.domain NatModel.addition 1 n)))) := by
  exact GLExport.FTA.fta_source_292 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_294 : (∀ (n : Nat) (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n m) → ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_preorder NatModel.domain NatModel.addition n m)))) := by
  exact GLExport.FTA.fta_source_294 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_295 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_preorder NatModel.domain NatModel.addition a c)))) := by
  exact GLExport.FTA.fta_source_295 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_302 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (∀ (z : Nat), ((f y z) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → (∀ (q : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 y q) → (NatModel.multiplication p z q))))))))))) := by
  exact GLExport.FTA.fta_source_302 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_303 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 m)) → (1 = m)))) := by
  exact GLExport.FTA.fta_source_303 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_306 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → ((¬ (1 = m)) → (gl_preorder NatModel.domain NatModel.addition 2 m)))) := by
  exact GLExport.FTA.fta_source_306 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_329 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (k : Nat) (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 k g) → (∀ (n : Nat) (x : Nat), ((gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n g f x) → (∀ (y : Nat), ((gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n g f y) → (x = y))))))))) := by
  exact GLExport.FTA.fta_source_329 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_330 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (m : Nat) (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m U) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x U P Q R S) → (gl_adderLaw NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x y U P Q R S)))))))) := by
  exact GLExport.FTA.fta_source_330 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_340 : (∀ (q : Nat) (a : Nat) (b : Nat) (c : Nat), ((gl_muxGate 0 1 q a b c) → (∀ (d : Nat), ((NatModel.multiplication q a d) → (∀ (c₁ : Nat), ((NatModel.addition c d c₁) → (∀ (e : Nat), ((NatModel.multiplication q b e) → (NatModel.addition a e c₁))))))))) := by
  exact GLExport.FTA.fta_source_340 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_346 : (∀ (n : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat), ((gl_valBound NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P) → (∀ (Q : GLBinaryRelation Nat) (x : Nat), ((gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U Q x) → (∀ (y : Nat), ((P n y) → ((y = 1) → (∀ (z : Nat), ((Q n z) → ((z = 0) → (gl_signedLt NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q))))))))))) := by
  exact GLExport.FTA.fta_source_346 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_354 : (∀ (n : Nat) (q : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_muxWord NatModel.domain NatModel.addition 0 1 n q P Q R) → (gl_bitWord NatModel.domain NatModel.addition 0 2 n R))) := by
  exact GLExport.FTA.fta_source_354 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_356 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_muxWord NatModel.domain NatModel.addition 0 1 n 0 P Q R) → (R = P))) := by
  exact GLExport.FTA.fta_source_356 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_357 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bsStage NatModel.domain NatModel.addition 0 1 n k 0 P Q) → (Q = P))) := by
  exact GLExport.FTA.fta_source_357 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_359 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_muxWord NatModel.domain NatModel.addition 0 1 n 1 P Q R) → (R = Q))) := by
  exact GLExport.FTA.fta_source_359 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_365 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bsStage NatModel.domain NatModel.addition 0 1 n k 1 P Q) → (gl_shiftLeft NatModel.domain NatModel.addition 0 n k P Q))) := by
  exact GLExport.FTA.fta_source_365 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_370 : (∀ (i : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (x : Nat), ((gl_sumCell 0 1 NatModel.successor i P Q R x) → (gl_strictOrder NatModel.domain NatModel.addition x 2))) := by
  exact GLExport.FTA.fta_source_370 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_375 : (∀ (p : Nat) (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d u e) → (∀ (p₁ : Nat) (d₁ : Nat) (e₁ : Nat), ((gl_mac NatModel.addition NatModel.multiplication p₁ d₁ u e₁) → ((gl_sumSucc NatModel.successor NatModel.addition p p₁ u) → ((NatModel.addition d d₁ 1) → (∀ (c : Nat), ((NatModel.multiplication 2 u c) → (gl_sumSucc NatModel.successor NatModel.addition e e₁ c))))))))) := by
  exact GLExport.FTA.fta_source_375 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_380 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_notWord NatModel.domain NatModel.addition 0 1 n P Q) → (gl_bitWord NatModel.domain NatModel.addition 0 2 n Q))) := by
  exact GLExport.FTA.fta_source_380 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_390 : (∀ (a : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_halfAdder 0 1 a c x y) → (gl_incEq NatModel.addition NatModel.multiplication a c x y 2))) := by
  exact GLExport.FTA.fta_source_390 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_397 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_agree NatModel.domain NatModel.addition x P Q) → (∀ (z : Nat), ((gl_strictOrder NatModel.domain NatModel.addition z y) → (∀ (t : Nat), ((P z t) → (Q z t))))))))) := by
  exact GLExport.FTA.fta_source_397 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_446 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_notWord NatModel.domain NatModel.addition 0 1 n P Q) → (gl_bitWord NatModel.domain NatModel.addition 0 2 n P))) := by
  exact GLExport.FTA.fta_source_446 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_458 : (∀ (b : Nat) (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_sumAt 0 1 0 P Q R b) → ((NatModel.domain b) → (gl_sumRun NatModel.domain NatModel.addition 0 1 0 P Q R f)))))) := by
  exact GLExport.FTA.fta_source_458 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_461 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (k : Nat) (i : Nat) (e : Nat) (q : Nat), ((gl_hiCell 0 1 NatModel.addition k i P Q e q) → (NatModel.multiplication e q 0))))) := by
  exact GLExport.FTA.fta_source_461 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_478 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → (∀ (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition n m) → (gl_classCarry NatModel.domain NatModel.multiplication m P R))))) := by
  exact GLExport.FTA.fta_source_478 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_527 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → (∀ (c₁ : Nat), ((gl_andGate 0 1 a b c₁) → (NatModel.multiplication c₁ c 0))))) := by
  exact GLExport.FTA.fta_source_527 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_528 : (∀ (a : Nat) (b : Nat) (c : Nat) (e : Nat), ((gl_sumBit 0 1 a b c e) → (NatModel.domain e))) := by
  exact GLExport.FTA.fta_source_528 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_552 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a a c) → (∀ (b : Nat) (d : Nat), ((NatModel.multiplication a b d) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c d)) → (gl_lowerInClass NatModel.domain NatModel.addition NatModel.multiplication a c d)))))) := by
  exact GLExport.FTA.fta_source_552 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_562 : (∀ (n : Nat), ((NatModel.domain n) → (gl_preorder NatModel.domain NatModel.multiplication n n))) := by
  exact GLExport.FTA.fta_source_562 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_566 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a a c) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication c m) → (gl_preorder NatModel.domain NatModel.multiplication a m))))) := by
  exact GLExport.FTA.fta_source_566 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_593 : (∀ (x : Nat), ((gl_or4 x 0 1) → (∀ (y : Nat), ((gl_or4 y 0 1) → (gl_andOut NatModel.domain 0 1 x y))))) := by
  exact GLExport.FTA.fta_source_593 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_174 : (∀ (y : Nat) (z : Nat) (f : GLBinaryRelation Nat), ((f y z) → (∀ (x : Nat), ((NatModel.successor x y) → ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (gl_existence23 NatModel.domain NatModel.addition x f y z)))))) := by
  exact GLExport.FTA.fta_source_174 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_177 : (∀ (y : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence y a f g) → (∀ (x : Nat), ((NatModel.successor x y) → ((NatModel.domain a) → ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_sequence NatModel.domain NatModel.addition 0 y g))))))) := by
  exact GLExport.FTA.fta_source_177 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_191 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → (gl_or19 NatModel.domain NatModel.addition c e d a))))) := by
  exact GLExport.FTA.fta_source_191 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_192 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d b e) → (gl_or19 NatModel.domain NatModel.addition c e d a))))) := by
  exact GLExport.FTA.fta_source_192 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_199 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((¬ (gl_preorder NatModel.domain NatModel.addition c e)) → (gl_strictOrder NatModel.domain NatModel.addition d a)))))) := by
  exact GLExport.FTA.fta_source_199 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_200 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition a e)) → (gl_preorder NatModel.domain NatModel.addition b d)))))) := by
  exact GLExport.FTA.fta_source_200 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_203 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → ((¬ (gl_preorder NatModel.domain NatModel.addition b d)) → (gl_strictOrder NatModel.domain NatModel.addition a e)))))) := by
  exact GLExport.FTA.fta_source_203 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_209 : (∀ (a : Nat), ((NatModel.domain a) → (∀ (b : Nat), ((NatModel.domain b) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a b) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 b a)))))) := by
  exact GLExport.FTA.fta_source_209 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_211 : (∀ (p : Nat) (P : GLBinaryRelation Nat), ((gl_inSequence NatModel.domain p P) → (∀ (m : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m P) → (∀ (q : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication P 0 m q) → (gl_preorder NatModel.domain NatModel.multiplication p q))))))) := by
  exact GLExport.FTA.fta_source_211 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_216 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_216 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_219 : (∀ (X : GLSet Nat), ((gl_subset X NatModel.domain) → (∀ (x : Nat), ((X x) → (gl_hasMinimum NatModel.domain NatModel.addition X))))) := by
  exact GLExport.FTA.fta_source_219 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_222 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or18 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_222 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_223 : (∀ (n : Nat), ((NatModel.domain n) → (∀ (m : Nat), ((NatModel.domain m) → (gl_or18 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_223 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_228 : (∀ (b : Nat), ((NatModel.domain b) → (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 0 b))))) := by
  exact GLExport.FTA.fta_source_228 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_304 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → ((¬ (gl_preorder NatModel.domain NatModel.addition 2 a)) → (gl_preorder NatModel.domain NatModel.addition c b)))) := by
  exact GLExport.FTA.fta_source_304 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_307 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 1 m) → (gl_or7 1 m NatModel.domain NatModel.addition 2))) := by
  exact GLExport.FTA.fta_source_307 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_318 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → (∀ (d : Nat), ((NatModel.addition a b d) → (∀ (c₁ : Nat), ((NatModel.addition d c c₁) → (∀ (e : Nat), ((NatModel.multiplication 2 y e) → (NatModel.addition x e c₁))))))))) := by
  exact GLExport.FTA.fta_source_318 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_338 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_subtractor NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (m : Nat) (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m U) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_valSumTop NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U Q S P) → (gl_valSumTopLaw NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n y U Q S P)))))))) := by
  exact GLExport.FTA.fta_source_338 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_339 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_subtractor NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (m : Nat) (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m U) → ((gl_valSum NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U Q S P) → (gl_valSumLaw NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U Q S P)))))) := by
  exact GLExport.FTA.fta_source_339 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_347 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifter NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → ((gl_preorder NatModel.domain NatModel.addition k n) → (∀ (y : Nat), ((U k y) → (∀ (t : Nat), ((gl_termAt NatModel.multiplication 0 U P t) → (∀ (x : Nat), ((gl_termAt NatModel.multiplication k U Q x) → (NatModel.multiplication y t x)))))))))) := by
  exact GLExport.FTA.fta_source_347 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_371 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_sequence NatModel.domain NatModel.addition 0 y R) → (∀ (x : Nat) (z : Nat), ((S x z) → (gl_sumCell 0 1 NatModel.successor x P Q R z)))))))) := by
  exact GLExport.FTA.fta_source_371 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_382 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_notWord NatModel.domain NatModel.addition 0 1 n P Q) → (∀ (m : Nat) (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m U) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_complSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x U P Q) → (gl_complLaw NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x y U P Q)))))))) := by
  exact GLExport.FTA.fta_source_382 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_395 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_halfAdderChain NatModel.domain NatModel.successor NatModel.addition 0 1 n P R S) → (∀ (m : Nat) (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m U) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_chainSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x U P R S) → (gl_chainLaw NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x y U P R S)))))))) := by
  exact GLExport.FTA.fta_source_395 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_398 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (Q : GLBinaryRelation Nat), ((gl_agree NatModel.domain NatModel.addition x f Q) → (∀ (z : Nat), ((f y z) → ((Q y z) → (gl_agree NatModel.domain NatModel.addition y f Q)))))))))) := by
  exact GLExport.FTA.fta_source_398 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_400 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (k : Nat) (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 k g) → (∀ (r : Nat) (j : Nat) (x : Nat), ((gl_valStep NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r j g f x) → (gl_valStepLaw NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 r j g f x))))))) := by
  exact GLExport.FTA.fta_source_400 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_401 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (k : Nat) (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 k g) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_valBound NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x g f) → (gl_valBoundLaw NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x y g f)))))))) := by
  exact GLExport.FTA.fta_source_401 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_459 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (x : Nat), ((gl_sumAt 0 1 0 P Q R x) → ((gl_existence20 0 x NatModel.domain NatModel.addition) → (gl_sumOut NatModel.domain NatModel.addition 0 1 0 P Q R)))) := by
  exact GLExport.FTA.fta_source_459 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_462 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_prefixLevel NatModel.domain NatModel.addition 0 1 n k P Q R S) → ((gl_exclPair NatModel.multiplication 0 P Q) → (gl_exclFrom NatModel.domain NatModel.addition NatModel.multiplication 0 k R S)))) := by
  exact GLExport.FTA.fta_source_462 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_505 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_orGate 0 1 a b c) → ((NatModel.multiplication a b 0) → (NatModel.addition a b c)))) := by
  exact GLExport.FTA.fta_source_505 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_529 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → (∀ (e : Nat), ((gl_sumBit 0 1 a b c e) → (e = x))))) := by
  exact GLExport.FTA.fta_source_529 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_532 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → (∀ (c₁ : Nat), ((gl_xorGate 0 1 a b c₁) → (∀ (c₂ : Nat), ((gl_andGate 0 1 a b c₂) → (gl_mac NatModel.addition NatModel.multiplication c₂ c₁ c y))))))) := by
  exact GLExport.FTA.fta_source_532 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_534 : (∀ (i : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (x : Nat) (z : Nat), ((gl_pairAt 0 1 i P Q x z) → (NatModel.multiplication x z 0))) := by
  exact GLExport.FTA.fta_source_534 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_553 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a a c) → (∀ (b : Nat) (d : Nat), ((NatModel.multiplication a b d) → (gl_or295 NatModel.domain NatModel.multiplication c d NatModel.addition a))))) := by
  exact GLExport.FTA.fta_source_553 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_560 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a a c) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication a m) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication c m)) → (gl_lowerInClass NatModel.domain NatModel.addition NatModel.multiplication a c m)))))) := by
  exact GLExport.FTA.fta_source_560 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_563 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → ((gl_preorder NatModel.domain NatModel.multiplication b c) → (gl_preorder NatModel.domain NatModel.multiplication b a)))) := by
  exact GLExport.FTA.fta_source_563 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_594 : (∀ (a : Nat), ((a = 0) → (∀ (x : Nat), ((gl_or4 x 0 1) → (gl_orOut NatModel.domain 0 1 a x))))) := by
  exact GLExport.FTA.fta_source_594 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_598 : (∀ (a : Nat), ((a = 0) → (∀ (x : Nat), ((gl_or4 x 0 1) → (gl_xorOut NatModel.domain 0 1 a x))))) := by
  exact GLExport.FTA.fta_source_598 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_603 : (∀ (P : GLBinaryRelation Nat), ((gl_bitSeq NatModel.domain NatModel.addition 2 P) → (gl_bits01 0 1 P))) := by
  exact GLExport.FTA.fta_source_603 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_608 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (x : Nat), ((gl_sumAt 0 1 0 P Q R x) → ((NatModel.domain x) → (gl_existence140 0 x NatModel.domain NatModel.addition 1 P Q R)))) := by
  exact GLExport.FTA.fta_source_608 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_621 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition m 2) → (gl_carryInto NatModel.domain NatModel.successor NatModel.addition 0 1 2 0 P Q m m))))) := by
  exact GLExport.FTA.fta_source_621 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_178 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (a : Nat), ((NatModel.domain a) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (gl_existence24 y a f NatModel.domain NatModel.addition 0))))))) := by
  exact GLExport.FTA.fta_source_178 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_195 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.multiplication n b) → ((gl_preorder NatModel.domain NatModel.multiplication n c) → (gl_preorder NatModel.domain NatModel.multiplication n a)))))) := by
  exact GLExport.FTA.fta_source_195 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_201 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or19 NatModel.domain NatModel.addition c e d a))))) := by
  exact GLExport.FTA.fta_source_201 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_202 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or19 NatModel.domain NatModel.addition c e d a))))) := by
  exact GLExport.FTA.fta_source_202 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_204 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → (gl_or19 NatModel.domain NatModel.addition b d a e))))) := by
  exact GLExport.FTA.fta_source_204 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_205 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d e c) → (gl_or19 NatModel.domain NatModel.addition b d a e))))) := by
  exact GLExport.FTA.fta_source_205 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_220 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (∀ (D : GLSet Nat), ((gl_divisorSet NatModel.domain NatModel.addition NatModel.multiplication 2 m D) → (gl_hasMinimum NatModel.domain NatModel.addition D))))) := by
  exact GLExport.FTA.fta_source_220 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_229 : (∀ (b : Nat), ((NatModel.domain b) → (gl_existence22 0 b NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication))) := by
  exact GLExport.FTA.fta_source_229 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_237 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat), ((NatModel.multiplication d b c) → ((gl_preorder NatModel.domain NatModel.addition 1 b) → (gl_preorder NatModel.domain NatModel.multiplication a d)))))) := by
  exact GLExport.FTA.fta_source_237 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_305 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (gl_or24 NatModel.domain NatModel.addition 2 a c b))) := by
  exact GLExport.FTA.fta_source_305 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_308 : (∀ (a : Nat), ((NatModel.domain a) → (∀ (b : Nat), ((NatModel.domain b) → ((gl_coprime NatModel.domain 0 NatModel.successor NatModel.multiplication a b) → (gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 a b)))))) := by
  exact GLExport.FTA.fta_source_308 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_319 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → (gl_adderEq NatModel.addition NatModel.multiplication a b c x y 2))) := by
  exact GLExport.FTA.fta_source_319 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_331 : (∀ (b : Nat), ((NatModel.domain b) → (∀ (f : GLBinaryRelation Nat), ((gl_EnumerationRelationSet1 0 b f) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 0 b))))) := by
  exact GLExport.FTA.fta_source_331 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_348 : (∀ (n : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifter NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n 0 U P Q) → (gl_shlInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n 0 0 U P Q))) := by
  exact GLExport.FTA.fta_source_348 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_372 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (gl_bitWord NatModel.domain NatModel.addition 0 2 n S))))) := by
  exact GLExport.FTA.fta_source_372 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_438 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_xnorWord NatModel.domain NatModel.addition 0 1 n P Q R) → (∀ (S : GLBinaryRelation Nat), ((gl_andChain NatModel.domain NatModel.successor NatModel.addition 0 1 n R S) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (∀ (y : Nat), ((NatModel.successor m y) → ((S y 1) → (gl_agree NatModel.domain NatModel.addition m P Q)))))))))) := by
  exact GLExport.FTA.fta_source_438 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_481 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_sumRun NatModel.domain NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (x : Nat), ((gl_sumAt 0 1 y P Q R x) → (∀ (g : GLBinaryRelation Nat), ((gl_appendToSequence y x S g) → ((NatModel.domain x) → (gl_sumRun NatModel.domain NatModel.addition 0 1 y P Q R g)))))))))) := by
  exact GLExport.FTA.fta_source_481 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_487 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat), ((gl_carryRun NatModel.domain NatModel.successor NatModel.addition 0 1 2 n P Q c R) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (y₁ : Nat), ((gl_carryCol NatModel.domain 0 1 n P Q R y₁) → (∀ (g : GLBinaryRelation Nat), ((gl_appendToSequence y y₁ R g) → ((gl_strictOrder NatModel.domain NatModel.addition y₁ 2) → (gl_carryRun NatModel.domain NatModel.successor NatModel.addition 0 1 2 y P Q c g)))))))))) := by
  exact GLExport.FTA.fta_source_487 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_489 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((NatModel.domain n) → ((¬ (gl_preorder NatModel.domain NatModel.addition n m)) → (gl_strictOrder NatModel.domain NatModel.addition m n)))))) := by
  exact GLExport.FTA.fta_source_489 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_506 : (∀ (a : Nat) (p : Nat) (c : Nat) (y : Nat), ((gl_carryCell 0 1 a p c y) → ((NatModel.multiplication a p 0) → (gl_mac NatModel.addition NatModel.multiplication a p c y)))) := by
  exact GLExport.FTA.fta_source_506 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_530 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_sumWord NatModel.domain NatModel.addition 0 1 n P Q R S) → (∀ (i : Nat) (x : Nat), ((gl_sumCell 0 1 NatModel.successor i P Q R x) → (S i x))))) := by
  exact GLExport.FTA.fta_source_530 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_533 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (i : Nat) (x : Nat) (z : Nat), ((gl_pairAt 0 1 i P Q x z) → (∀ (y : Nat), ((NatModel.successor i y) → (∀ (t : Nat), ((R i t) → (∀ (u : Nat), ((R y u) → (gl_mac NatModel.addition NatModel.multiplication x z t u))))))))))) := by
  exact GLExport.FTA.fta_source_533 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_535 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_generateWord NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R) → (∀ (R₁ : GLBinaryRelation Nat), ((gl_propagateWord NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R₁) → ((R₁ 0 0) → (∀ (x : Nat) (y : Nat), ((R x y) → (∀ (z : Nat), ((R₁ x z) → (NatModel.multiplication y z 0)))))))))) := by
  exact GLExport.FTA.fta_source_535 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_547 : (∀ (a : Nat) (b : Nat) (c : Nat) (e : Nat), ((gl_sumBit 0 1 a b c e) → (∀ (y : Nat), ((gl_faC NatModel.domain 0 1 a b c y) → (gl_fullAdder 0 1 a b c e y))))) := by
  exact GLExport.FTA.fta_source_547 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_554 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (P₁ : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P₁ R) → (∀ (i : Nat) (e₁ : Nat), ((gl_finCell NatModel.domain 0 1 NatModel.addition NatModel.multiplication k e i P Q P₁ e₁) → ((gl_preorder NatModel.domain NatModel.multiplication k i) → (R i e₁))))))))) := by
  exact GLExport.FTA.fta_source_554 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_559 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a a c) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication a m) → ((¬ (gl_lowerInClass NatModel.domain NatModel.addition NatModel.multiplication a c m)) → (gl_preorder NatModel.domain NatModel.multiplication c m)))))) := by
  exact GLExport.FTA.fta_source_559 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_565 : (∀ (e : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_exclClass NatModel.domain NatModel.multiplication 0 e P Q) → (∀ (i : Nat) (e₁ : Nat) (q : Nat), ((gl_hiCell 0 1 NatModel.addition e i P Q e₁ q) → ((gl_preorder NatModel.domain NatModel.multiplication e i) → (NatModel.multiplication e₁ q 0)))))) := by
  exact GLExport.FTA.fta_source_565 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_596 : (∀ (x : Nat), ((gl_or4 x 0 1) → (∀ (y : Nat), ((gl_or4 y 0 1) → (gl_orOut NatModel.domain 0 1 x y))))) := by
  exact GLExport.FTA.fta_source_596 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_600 : (∀ (x : Nat), ((gl_or4 x 0 1) → (∀ (y : Nat), ((gl_or4 y 0 1) → (gl_xorOut NatModel.domain 0 1 x y))))) := by
  exact GLExport.FTA.fta_source_600 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_609 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_sumAtOut NatModel.domain 0 1 0 P Q R) → (gl_sumOut NatModel.domain NatModel.addition 0 1 0 P Q R))) := by
  exact GLExport.FTA.fta_source_609 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_180 : (∀ (y : Nat) (a : Nat) (f : GLBinaryRelation Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence y a f g) → (∀ (m : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → (∀ (c : Nat), ((NatModel.multiplication a p c) → ((NatModel.successor m y) → ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication g 0 y c))))))))) := by
  exact GLExport.FTA.fta_source_180 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_196 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 b d) → (gl_preorder NatModel.domain NatModel.multiplication d a)))))) := by
  exact GLExport.FTA.fta_source_196 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_221 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (gl_existence25 NatModel.domain NatModel.addition NatModel.multiplication 2 m))) := by
  exact GLExport.FTA.fta_source_221 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_234 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((gl_preorder NatModel.domain NatModel.addition a d) → (gl_preorder NatModel.domain NatModel.addition c e)))))) := by
  exact GLExport.FTA.fta_source_234 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_248 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((¬ (gl_preorder NatModel.domain NatModel.addition a d)) → (gl_strictOrder NatModel.domain NatModel.addition e c)))))) := by
  exact GLExport.FTA.fta_source_248 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_249 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → ((¬ (gl_strictOrder NatModel.domain NatModel.addition e c)) → (gl_preorder NatModel.domain NatModel.addition a d)))))) := by
  exact GLExport.FTA.fta_source_249 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_297 : (∀ (a : Nat) (b : Nat), ((gl_bez1 NatModel.domain NatModel.addition NatModel.multiplication 1 a b) → (∀ (c : Nat) (d : Nat), ((NatModel.multiplication b c d) → ((gl_preorder NatModel.domain NatModel.multiplication a d) → (gl_preorder NatModel.domain NatModel.multiplication a c)))))) := by
  exact GLExport.FTA.fta_source_297 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_320 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (a : Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence y a f g) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 x p) → (∀ (c : Nat), ((NatModel.addition p a c) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition g 0 y c))))))))))) := by
  exact GLExport.FTA.fta_source_320 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_323 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → (∀ (z : Nat), ((f y z) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 x p) → (∀ (c : Nat), ((NatModel.addition p z c) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 y c))))))))))) := by
  exact GLExport.FTA.fta_source_323 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_332 : (∀ (b : Nat), ((NatModel.domain b) → (gl_existence40 0 b NatModel.domain NatModel.successor NatModel.addition))) := by
  exact GLExport.FTA.fta_source_332 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_333 : (∀ (y : Nat) (f : GLBinaryRelation Nat), ((f 0 y) → (∀ (z : Nat) (g : GLBinaryRelation Nat), ((g 0 z) → (∀ (c : Nat), ((NatModel.multiplication y z c) → (gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 0 g f c))))))) := by
  exact GLExport.FTA.fta_source_333 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_341 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shiftLeft NatModel.domain NatModel.addition 0 n k P Q) → (∀ (j : Nat) (Q₁ : GLBinaryRelation Nat), ((gl_shiftLeft NatModel.domain NatModel.addition 0 n j Q Q₁) → (∀ (c : Nat), ((NatModel.addition k j c) → (gl_zeroBetween NatModel.domain NatModel.addition 0 n j c Q₁))))))) := by
  exact GLExport.FTA.fta_source_341 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_360 : (∀ (n : Nat) (k : Nat) (q : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bsStage NatModel.domain NatModel.addition 0 1 n k q P Q) → ((gl_strictOrder NatModel.domain NatModel.addition q 2) → ((gl_strictOrder NatModel.domain NatModel.addition 0 q) → (∀ (c : Nat), ((NatModel.multiplication q k c) → (gl_shiftLeft NatModel.domain NatModel.addition 0 n c P Q))))))) := by
  exact GLExport.FTA.fta_source_360 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_388 : (∀ (m : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_valSumTop NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m U P Q S) → ((gl_valBound NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m U Q) → ((gl_sequence NatModel.domain NatModel.addition 0 m Q) → (∀ (n : Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n U) → (gl_valLt NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m U S P))))))) := by
  exact GLExport.FTA.fta_source_388 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_482 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_sumRun NatModel.domain NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (x : Nat), ((gl_sumAt 0 1 y P Q R x) → ((NatModel.domain x) → (gl_existence141 y x S NatModel.domain NatModel.addition 0 1 P Q R)))))))) := by
  exact GLExport.FTA.fta_source_482 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_488 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat), ((gl_carryRun NatModel.domain NatModel.successor NatModel.addition 0 1 2 n P Q c R) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (y₁ : Nat), ((gl_carryCol NatModel.domain 0 1 n P Q R y₁) → ((gl_strictOrder NatModel.domain NatModel.addition y₁ 2) → (gl_existence142 y y₁ R NatModel.domain NatModel.successor NatModel.addition 0 1 2 P Q c)))))))) := by
  exact GLExport.FTA.fta_source_488 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_490 : (∀ (m : Nat), ((NatModel.domain m) → (∀ (n : Nat), ((NatModel.domain n) → (gl_or294 NatModel.domain NatModel.addition n m))))) := by
  exact GLExport.FTA.fta_source_490 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_508 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (i : Nat) (e : Nat) (q : Nat), ((gl_hiCell 0 1 NatModel.addition k i P Q e q) → (∀ (c : Nat), ((NatModel.addition k k c) → (gl_pairStep NatModel.addition NatModel.multiplication c i R e q)))))))) := by
  exact GLExport.FTA.fta_source_508 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_510 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (i : Nat) (e : Nat) (q : Nat), ((gl_hiCell 0 1 NatModel.addition k i P Q e q) → (∀ (c : Nat), ((NatModel.addition k k c) → ((gl_strictOrder NatModel.domain NatModel.addition i c) → (R i e))))))))) := by
  exact GLExport.FTA.fta_source_510 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_531 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (S₁ : GLBinaryRelation Nat), ((gl_sumWord NatModel.domain NatModel.addition 0 1 n P Q R S₁) → (gl_agree NatModel.domain NatModel.addition n S S₁))))))) := by
  exact GLExport.FTA.fta_source_531 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_536 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (S₁ : GLBinaryRelation Nat), ((gl_sumWord NatModel.domain NatModel.addition 0 1 n P Q R S₁) → (S = S₁))))))) := by
  exact GLExport.FTA.fta_source_536 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_537 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (R₁ : GLBinaryRelation Nat), ((gl_generateWord NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R₁) → (∀ (R₂ : GLBinaryRelation Nat), ((gl_propagateWord NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R₂) → (∀ (z : Nat), ((R 0 z) → ((R₁ 0 z) → (gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 y 1 R₁ R₂ R)))))))))))) := by
  exact GLExport.FTA.fta_source_537 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_538 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_generateWord NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R) → (∀ (R₁ : GLBinaryRelation Nat), ((gl_propagateWord NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R₁) → ((R₁ 0 0) → (gl_exclPair NatModel.multiplication 0 R R₁)))))) := by
  exact GLExport.FTA.fta_source_538 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_549 : (∀ (n : Nat) (m : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat), ((gl_adderFrame NatModel.domain NatModel.successor NatModel.addition 0 1 2 n m P Q c R) → (∀ (S : GLBinaryRelation Nat), ((gl_sumRun NatModel.domain NatModel.addition 0 1 n P Q R S) → (gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S))))) := by
  exact GLExport.FTA.fta_source_549 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_555 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (P₁ : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P₁ R) → (∀ (S : GLBinaryRelation Nat), ((gl_downLevel NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q P₁ S) → (gl_classCarryLow NatModel.domain NatModel.addition NatModel.multiplication k e S R)))))))) := by
  exact GLExport.FTA.fta_source_555 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_561 : (∀ (a : Nat) (c : Nat), ((NatModel.addition a a c) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.multiplication a m) → (gl_or295 NatModel.domain NatModel.multiplication c m NatModel.addition a))))) := by
  exact GLExport.FTA.fta_source_561 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_564 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (i : Nat) (e : Nat) (q : Nat), ((gl_hiCell 0 1 NatModel.addition k i P Q e q) → ((gl_preorder NatModel.domain NatModel.multiplication k i) → (∀ (c : Nat), ((NatModel.addition k k c) → (gl_pairStep NatModel.addition NatModel.multiplication c i R e q))))))))) := by
  exact GLExport.FTA.fta_source_564 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_567 : (∀ (n : Nat) (k : Nat) (e : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_classLevel NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q R S) → ((NatModel.addition k k e) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (gl_exclClassFrom NatModel.domain NatModel.addition NatModel.multiplication 0 e k R S))))) := by
  exact GLExport.FTA.fta_source_567 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_597 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → (∀ (c₁ : Nat), ((gl_andGate 0 1 a b c₁) → (∀ (b₁ : Nat) (c₂ : Nat), ((gl_andGate 0 1 c b₁ c₂) → ((gl_xorOut NatModel.domain 0 1 c b₁) → (gl_faX NatModel.domain 0 1 a b b₁)))))))) := by
  exact GLExport.FTA.fta_source_597 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_181 : (∀ (f : GLBinaryRelation Nat) (m : Nat) (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 m p) → (∀ (a : Nat) (c : Nat), ((NatModel.multiplication a p c) → (∀ (y : Nat), ((NatModel.successor m y) → ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (gl_existence26 y a f NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 c)))))))) := by
  exact GLExport.FTA.fta_source_181 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_210 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((¬ (gl_preorder NatModel.domain NatModel.multiplication b d)) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 b) → (gl_preorder NatModel.domain NatModel.multiplication d a))))))) := by
  exact GLExport.FTA.fta_source_210 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_231 : (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition 2 m) → (gl_existence18 NatModel.domain NatModel.addition 0 NatModel.successor NatModel.multiplication 1 2 m))) := by
  exact GLExport.FTA.fta_source_231 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_250 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.addition d b e) → (gl_or19 NatModel.domain NatModel.addition a d e c))))) := by
  exact GLExport.FTA.fta_source_250 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_269 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (a : Nat) (g : GLBinaryRelation Nat), ((gl_appendToSequence y a f g) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → (∀ (c : Nat), ((NatModel.multiplication p a c) → (gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication g 0 y c))))))))))) := by
  exact GLExport.FTA.fta_source_269 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_321 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.addition f 0 x p) → (∀ (b : Nat) (c : Nat), ((NatModel.addition p b c) → (gl_existence42 y b f NatModel.domain NatModel.successor NatModel.addition 0 c))))))))) := by
  exact GLExport.FTA.fta_source_321 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_334 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (z : Nat), ((gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x U P z) → (∀ (t : Nat), ((P y t) → (∀ (u : Nat), ((U y u) → (∀ (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication z t u e) → (gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 y U P e))))))))))) := by
  exact GLExport.FTA.fta_source_334 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_361 : (∀ (n : Nat) (k : Nat) (q : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bsStage NatModel.domain NatModel.addition 0 1 n k q P Q) → ((gl_strictOrder NatModel.domain NatModel.addition q 2) → (∀ (c : Nat), ((NatModel.multiplication q k c) → (gl_shiftLeft NatModel.domain NatModel.addition 0 n c P Q)))))) := by
  exact GLExport.FTA.fta_source_361 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_362 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shiftLeft NatModel.domain NatModel.addition 0 n k P Q) → (∀ (j : Nat) (Q₁ : GLBinaryRelation Nat), ((gl_shiftLeft NatModel.domain NatModel.addition 0 n j Q Q₁) → (∀ (c : Nat), ((NatModel.addition k j c) → (gl_shiftLeft NatModel.domain NatModel.addition 0 n c P Q₁))))))) := by
  exact GLExport.FTA.fta_source_362 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_391 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (k : Nat) (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 k g) → (∀ (x : Nat), ((gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 0 g f x) → (∀ (y : Nat), ((f 0 y) → (∀ (z : Nat), ((g 0 z) → (NatModel.multiplication y z x))))))))))) := by
  exact GLExport.FTA.fta_source_391 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_407 : (∀ (n : Nat) (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n U) → (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.addition a b c) → (∀ (y : Nat), ((U a y) → (∀ (z : Nat), ((U b z) → (∀ (t : Nat), ((U c t) → (NatModel.multiplication y z t))))))))))) := by
  exact GLExport.FTA.fta_source_407 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_443 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_eqComparator NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q S) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (∀ (y : Nat), ((NatModel.successor m y) → ((gl_agree NatModel.domain NatModel.addition m P Q) → (S y 1)))))))) := by
  exact GLExport.FTA.fta_source_443 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_483 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_sumRun NatModel.domain NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_sumAtOut NatModel.domain 0 1 y P Q R) → (gl_sumOut NatModel.domain NatModel.addition 0 1 y P Q R)))))) := by
  exact GLExport.FTA.fta_source_483 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_493 : (∀ (a : Nat) (b : Nat) (c : Nat) (x : Nat) (y : Nat), ((gl_fullAdder 0 1 a b c x y) → (gl_strictOrder NatModel.domain NatModel.addition y 2))) := by
  exact GLExport.FTA.fta_source_493 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_497 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_prefixLevel NatModel.domain NatModel.addition 0 1 n k P Q R S) → ((gl_exclPair NatModel.multiplication 0 P Q) → ((NatModel.domain k) → (gl_exclPair NatModel.multiplication 0 R S))))) := by
  exact GLExport.FTA.fta_source_497 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_509 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_prefixLevel NatModel.domain NatModel.addition 0 1 n k P Q R₁ S) → (∀ (c : Nat), ((NatModel.addition k k c) → (gl_carryStep NatModel.addition NatModel.multiplication c R₁ S R)))))))) := by
  exact GLExport.FTA.fta_source_509 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_511 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_prefixLevel NatModel.domain NatModel.addition 0 1 n k P Q R₁ S) → (∀ (c : Nat), ((NatModel.addition k k c) → (gl_agreeBetween NatModel.domain NatModel.addition k c R₁ R)))))))) := by
  exact GLExport.FTA.fta_source_511 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_514 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_prefixLevel NatModel.domain NatModel.addition 0 1 n k P Q R₁ S) → (∀ (c : Nat), ((NatModel.addition k k c) → (gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n c R₁ S R)))))))) := by
  exact GLExport.FTA.fta_source_514 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_557 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (P₁ : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P₁ R) → (∀ (S : GLBinaryRelation Nat), ((gl_downLevel NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q P₁ S) → ((NatModel.addition k k e) → (gl_classCarry NatModel.domain NatModel.multiplication k S R))))))))) := by
  exact GLExport.FTA.fta_source_557 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_570 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_classLevel NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q R₁ S) → ((NatModel.addition k k e) → (gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n e R₁ S R))))))) := by
  exact GLExport.FTA.fta_source_570 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_601 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → (∀ (c₁ : Nat), ((gl_andGate 0 1 a b c₁) → (∀ (x : Nat), ((gl_or4 x 0 1) → ((gl_andOut NatModel.domain 0 1 c x) → (gl_faX NatModel.domain 0 1 a b x)))))))) := by
  exact GLExport.FTA.fta_source_601 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_607 : (∀ (n : Nat) (m : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat), ((gl_adderFrame NatModel.domain NatModel.successor NatModel.addition 0 1 2 n m P Q c R) → ((gl_sumOut NatModel.domain NatModel.addition 0 1 n P Q R) → (gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c)))) := by
  exact GLExport.FTA.fta_source_607 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_213 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 b) → (gl_or20 NatModel.domain NatModel.multiplication b d a)))))) := by
  exact GLExport.FTA.fta_source_213 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_218 : (∀ (a : Nat) (b : Nat) (c : Nat), ((NatModel.multiplication a b c) → (∀ (d : Nat) (e : Nat), ((NatModel.multiplication d e c) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 b) → (gl_or20 NatModel.domain NatModel.multiplication b d a)))))) := by
  exact GLExport.FTA.fta_source_218 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_270 : (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 x f) → (∀ (p : Nat), ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication f 0 x p) → (∀ (b : Nat) (c : Nat), ((NatModel.multiplication p b c) → (gl_existence26 y b f NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 c))))))))) := by
  exact GLExport.FTA.fta_source_270 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_336 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m U P Q R S))))))))) := by
  exact GLExport.FTA.fta_source_336 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_351 : (∀ (p : Nat) (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d u e) → (∀ (p₁ : Nat) (d₁ : Nat), ((gl_mac NatModel.addition NatModel.multiplication p₁ d₁ u e) → ((gl_strictOrder NatModel.domain NatModel.addition p u) → ((gl_strictOrder NatModel.domain NatModel.addition p₁ u) → (d = d₁))))))) := by
  exact GLExport.FTA.fta_source_351 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_363 : (∀ (n : Nat) (k : Nat) (q : Nat) (m : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bsStageBy NatModel.domain NatModel.addition NatModel.multiplication 0 1 2 n k q m P Q) → (∀ (j : Nat) (q₁ : Nat) (m₁ : Nat) (Q₁ : GLBinaryRelation Nat), ((gl_bsStageBy NatModel.domain NatModel.addition NatModel.multiplication 0 1 2 n j q₁ m₁ Q Q₁) → (∀ (k₁ : Nat) (q₂ : Nat) (m₂ : Nat) (Q₂ : GLBinaryRelation Nat), ((gl_bsStageBy NatModel.domain NatModel.addition NatModel.multiplication 0 1 2 n k₁ q₂ m₂ Q₁ Q₂) → (∀ (c : Nat), ((NatModel.addition m m₁ c) → (∀ (d : Nat), ((NatModel.addition c m₂ d) → (gl_shiftLeft NatModel.domain NatModel.addition 0 n d P Q₂))))))))))) := by
  exact GLExport.FTA.fta_source_363 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_364 : (∀ (n : Nat) (k : Nat) (q : Nat) (m : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bsStageBy NatModel.domain NatModel.addition NatModel.multiplication 0 1 2 n k q m P Q) → (∀ (j : Nat) (q₁ : Nat) (m₁ : Nat) (Q₁ : GLBinaryRelation Nat), ((gl_bsStageBy NatModel.domain NatModel.addition NatModel.multiplication 0 1 2 n j q₁ m₁ Q Q₁) → (∀ (c : Nat), ((NatModel.addition m m₁ c) → (gl_shiftLeft NatModel.domain NatModel.addition 0 n c P Q₁))))))) := by
  exact GLExport.FTA.fta_source_364 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_366 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bsStage NatModel.domain NatModel.addition 0 1 n k 1 P Q) → (∀ (j : Nat) (Q₁ : GLBinaryRelation Nat), ((gl_bsStage NatModel.domain NatModel.addition 0 1 n j 1 Q Q₁) → (∀ (k₁ : Nat) (Q₂ : GLBinaryRelation Nat), ((gl_bsStage NatModel.domain NatModel.addition 0 1 n k₁ 1 Q₁ Q₂) → (∀ (c : Nat), ((NatModel.addition k j c) → (∀ (d : Nat), ((NatModel.addition c k₁ d) → (gl_shiftLeft NatModel.domain NatModel.addition 0 n d P Q₂))))))))))) := by
  exact GLExport.FTA.fta_source_366 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_367 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bsStage NatModel.domain NatModel.addition 0 1 n k 1 P Q) → (∀ (j : Nat) (Q₁ : GLBinaryRelation Nat), ((gl_bsStage NatModel.domain NatModel.addition 0 1 n j 1 Q Q₁) → (∀ (c : Nat), ((NatModel.addition k j c) → (gl_shiftLeft NatModel.domain NatModel.addition 0 n c P Q₁))))))) := by
  exact GLExport.FTA.fta_source_367 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_373 : (∀ (p : Nat) (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d u e) → ((gl_strictOrder NatModel.domain NatModel.addition p u) → ((gl_strictOrder NatModel.domain NatModel.addition d 2) → (∀ (c : Nat), ((NatModel.multiplication 2 u c) → (gl_strictOrder NatModel.domain NatModel.addition e c))))))) := by
  exact GLExport.FTA.fta_source_373 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_377 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_notWord NatModel.domain NatModel.addition 0 1 n P Q) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (gl_complSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m U P Q))))))))) := by
  exact GLExport.FTA.fta_source_377 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_381 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (y : Nat), ((NatModel.successor m y) → (∀ (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y g) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_existence80 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n g f))))))))) := by
  exact GLExport.FTA.fta_source_381 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_408 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifterR NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (a : Nat) (c : Nat), ((NatModel.addition a k c) → (gl_shlCell NatModel.multiplication a c k U Q P))))) := by
  exact GLExport.FTA.fta_source_408 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_416 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shiftRight NatModel.domain NatModel.addition 0 n k P Q) → (∀ (a : Nat), ((NatModel.addition a k n) → (gl_zeroAbove NatModel.domain NatModel.addition 0 a n Q))))) := by
  exact GLExport.FTA.fta_source_416 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_419 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifter NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (a : Nat) (c : Nat), ((NatModel.addition a k c) → ((gl_preorder NatModel.domain NatModel.addition c n) → (gl_shlCell NatModel.multiplication a c k U P Q)))))) := by
  exact GLExport.FTA.fta_source_419 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_447 : (∀ (n : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_valLt NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q) → (∀ (y : Nat), ((P n y) → ((NatModel.domain y) → (∀ (z : Nat), ((Q n z) → ((y = z) → (∀ (t : Nat), ((NatModel.successor n t) → (∀ (u : Nat), ((U t u) → ((NatModel.domain u) → (gl_signedLt NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q)))))))))))))) := by
  exact GLExport.FTA.fta_source_447 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_495 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (m : Nat) (c : Nat) (R : GLBinaryRelation Nat), ((gl_carryRun NatModel.domain NatModel.successor NatModel.addition 0 1 2 m P Q c R) → (∀ (y : Nat), ((NatModel.successor m y) → ((gl_carryAtOut NatModel.domain 0 1 m P Q R) → (gl_cinOut NatModel.domain NatModel.successor NatModel.addition 0 1 2 y P Q c)))))))) := by
  exact GLExport.FTA.fta_source_495 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_498 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (n : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks1 NatModel.domain NatModel.addition 0 1 n P Q R S c) → (gl_exclPair NatModel.multiplication 0 R S))))) := by
  exact GLExport.FTA.fta_source_498 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_515 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks1 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → (gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n c R₁ S R)))))) := by
  exact GLExport.FTA.fta_source_515 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_558 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (P₁ : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P₁ R) → (∀ (S : GLBinaryRelation Nat), ((gl_bk1 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q P₁ S) → (gl_classCarry NatModel.domain NatModel.multiplication k S R)))))))) := by
  exact GLExport.FTA.fta_source_558 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_569 : (∀ (n : Nat) (k : Nat) (e : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_classLevel NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q R S) → ((NatModel.addition k k e) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (gl_exclClass NatModel.domain NatModel.multiplication 0 e R S))))) := by
  exact GLExport.FTA.fta_source_569 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_602 : (∀ (a : Nat) (b : Nat) (c : Nat), ((gl_xorGate 0 1 a b c) → ((gl_andOut NatModel.domain 0 1 a b) → (∀ (x : Nat), ((gl_or4 x 0 1) → (gl_faX NatModel.domain 0 1 a b x)))))) := by
  exact GLExport.FTA.fta_source_602 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_214 : (∀ (q : Nat) (p : Nat), ((gl_preorder NatModel.domain NatModel.multiplication q p) → (∀ (P : GLBinaryRelation Nat), ((gl_primeseq NatModel.domain NatModel.addition NatModel.multiplication 1 2 P) → (∀ (m : Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m P) → ((gl_fold NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication P 0 m p) → ((gl_prime NatModel.domain NatModel.addition NatModel.multiplication 1 2 q) → (gl_inSequence NatModel.domain q P))))))))) := by
  exact GLExport.FTA.fta_source_214 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_337 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))) := by
  exact GLExport.FTA.fta_source_337 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_368 : (∀ (p : Nat) (d : Nat) (u : Nat) (e : Nat), ((gl_mac NatModel.addition NatModel.multiplication p d u e) → (∀ (p₁ : Nat) (d₁ : Nat), ((gl_mac NatModel.addition NatModel.multiplication p₁ d₁ u e) → ((gl_strictOrder NatModel.domain NatModel.addition p u) → ((gl_strictOrder NatModel.domain NatModel.addition p₁ u) → (p = p₁))))))) := by
  exact GLExport.FTA.fta_source_368 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_374 : (∀ (n : Nat) (P : GLBinaryRelation Nat), ((gl_bitWord NatModel.domain NatModel.addition 0 2 n P) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (gl_valBound NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m U P))))))))) := by
  exact GLExport.FTA.fta_source_374 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_378 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_notWord NatModel.domain NatModel.addition 0 1 n P Q) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (gl_complSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q))))))) := by
  exact GLExport.FTA.fta_source_378 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_393 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_halfAdderChain NatModel.domain NatModel.successor NatModel.addition 0 1 n P R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (gl_chainSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m U P R S))))))))) := by
  exact GLExport.FTA.fta_source_393 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_399 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (y : Nat), ((NatModel.successor m y) → (∀ (g : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y g) → (∀ (x : Nat) (z : Nat), ((NatModel.successor x z) → ((gl_preorder NatModel.domain NatModel.addition z m) → (∀ (x₁ : Nat), ((gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 z g f x₁) → (gl_valStep NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x z g f x₁)))))))))))) := by
  exact GLExport.FTA.fta_source_399 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_439 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_eqComparator NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((S y 1) → (gl_valEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q)))))))) := by
  exact GLExport.FTA.fta_source_439 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_499 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (n : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks2 NatModel.domain NatModel.addition 0 1 n P Q R S c) → (gl_exclPair NatModel.multiplication 0 R S))))) := by
  exact GLExport.FTA.fta_source_499 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_516 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks2 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → (gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n c R₁ S R)))))) := by
  exact GLExport.FTA.fta_source_516 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_571 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (P₁ : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P₁ R) → (∀ (S : GLBinaryRelation Nat), ((gl_bk2 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q P₁ S) → (gl_classCarry NatModel.domain NatModel.multiplication k S R)))))))) := by
  exact GLExport.FTA.fta_source_571 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_605 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 y f) → ((gl_bitSeq NatModel.domain NatModel.addition 2 f) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (gl_sumAtOut NatModel.domain 0 1 m P Q f)))))))))) := by
  exact GLExport.FTA.fta_source_605 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_614 : (∀ (x : Nat), ((gl_or4 x 0 1) → (∀ (y : Nat), ((gl_or4 y 0 1) → (∀ (z : Nat), ((gl_or4 z 0 1) → ((gl_xorOut NatModel.domain 0 1 x y) → (gl_faX NatModel.domain 0 1 x y z)))))))) := by
  exact GLExport.FTA.fta_source_614 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_217 : (∀ (k : Nat) (P : GLBinaryRelation Nat) (n : Nat), ((gl_primeFactorSeq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 k P n) → (∀ (m : Nat) (Q : GLBinaryRelation Nat), ((gl_primeFactorSeq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m Q n) → (P = Q))))) := by
  exact GLExport.FTA.fta_source_217 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_384 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_subtractor NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((R y 1) → (gl_valLe NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U Q P)))))))) := by
  exact GLExport.FTA.fta_source_384 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_385 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_subtractor NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((R y 1) → (gl_valSum NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U Q S P)))))))) := by
  exact GLExport.FTA.fta_source_385 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_387 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_subtractor NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((R y 0) → (gl_valSumTop NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U Q S P)))))))) := by
  exact GLExport.FTA.fta_source_387 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_389 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_subtractor NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((R y 0) → (gl_valLt NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q)))))))) := by
  exact GLExport.FTA.fta_source_389 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_394 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_halfAdderChain NatModel.domain NatModel.successor NatModel.addition 0 1 n P R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (gl_chainSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P R S))))))) := by
  exact GLExport.FTA.fta_source_394 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_396 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_incrementer NatModel.domain NatModel.successor NatModel.addition 0 1 n P R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (gl_incSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n U P R S))))))) := by
  exact GLExport.FTA.fta_source_396 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_402 : (∀ (n : Nat) (P : GLBinaryRelation Nat), ((gl_bitWord NatModel.domain NatModel.addition 0 2 n P) → (∀ (P₁ : GLBinaryRelation Nat), ((gl_bitWord NatModel.domain NatModel.addition 0 2 n P₁) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (∀ (x : Nat) (z : Nat), ((NatModel.successor x z) → ((gl_preorder NatModel.domain NatModel.addition z n) → ((gl_valEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 z U P P₁) → (gl_valEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x U P P₁))))))))))))) := by
  exact GLExport.FTA.fta_source_402 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_405 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (U : GLBinaryRelation Nat), ((gl_weights NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m U) → (∀ (d : Nat), ((gl_zeroAbove NatModel.domain NatModel.addition 0 d m f) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_tailInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m d x U f) → (gl_tailInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m d y U f)))))))))) := by
  exact GLExport.FTA.fta_source_405 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_409 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifterR NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (x : Nat), ((NatModel.successor x k) → (∀ (y : Nat), ((gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x U P y) → (gl_shrInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n 0 k y U P Q))))))) := by
  exact GLExport.FTA.fta_source_409 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_413 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifterR NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → (∀ (z : Nat), ((gl_shrInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n x k z U P Q) → (gl_shrInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n y k z U P Q))))))) := by
  exact GLExport.FTA.fta_source_413 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_421 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifter NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_shlInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n x k U P Q) → (gl_shlInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n y k U P Q)))))) := by
  exact GLExport.FTA.fta_source_421 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_428 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (U : GLBinaryRelation Nat), ((gl_weights NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m U) → (∀ (x : Nat) (y : Nat), ((NatModel.successor x y) → ((gl_valZero NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x U f) → ((f y 0) → (gl_valZero NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 y U f))))))))) := by
  exact GLExport.FTA.fta_source_428 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_448 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_subtractor NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((R y 0) → (∀ (z : Nat), ((P n z) → (∀ (t : Nat), ((Q n t) → ((z = t) → (gl_signedLt NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q))))))))))))) := by
  exact GLExport.FTA.fta_source_448 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_500 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (n : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks3 NatModel.domain NatModel.addition 0 1 n P Q R S c) → (gl_exclPair NatModel.multiplication 0 R S))))) := by
  exact GLExport.FTA.fta_source_500 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_517 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks3 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → (gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n c R₁ S R)))))) := by
  exact GLExport.FTA.fta_source_517 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_525 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks3 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → ((gl_strictOrder NatModel.domain NatModel.addition n c) → (R₁ = R))))))) := by
  exact GLExport.FTA.fta_source_525 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_572 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (P₁ : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P₁ R) → (∀ (S : GLBinaryRelation Nat), ((gl_bk3 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q P₁ S) → (gl_classCarry NatModel.domain NatModel.multiplication k S R)))))))) := by
  exact GLExport.FTA.fta_source_572 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_579 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (c : Nat) (S : GLBinaryRelation Nat), ((gl_bk3 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n 1 c P Q P S) → ((gl_strictOrder NatModel.domain NatModel.addition n c) → (S = R))))))) := by
  exact GLExport.FTA.fta_source_579 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_606 : (∀ (n : Nat) (m : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat), ((gl_adderFrame NatModel.domain NatModel.successor NatModel.addition 0 1 2 n m P Q c R) → (∀ (y : Nat), ((gl_preorder NatModel.domain NatModel.addition y n) → (∀ (k : Nat) (S : GLBinaryRelation Nat), ((gl_sumRun NatModel.domain NatModel.addition 0 1 k P Q R S) → ((NatModel.successor k y) → (gl_sumOut NatModel.domain NatModel.addition 0 1 y P Q R)))))))) := by
  exact GLExport.FTA.fta_source_606 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_610 : (∀ (n : Nat) (m : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat), ((gl_adderFrame NatModel.domain NatModel.successor NatModel.addition 0 1 2 n m P Q c R) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.addition k n) → (gl_sumOut NatModel.domain NatModel.addition 0 1 k P Q R))))) := by
  exact GLExport.FTA.fta_source_610 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_615 : (∀ (x : Nat), ((gl_or4 x 0 1) → (∀ (y : Nat), ((gl_or4 y 0 1) → (∀ (z : Nat), ((gl_or4 z 0 1) → (gl_faX NatModel.domain 0 1 x y z))))))) := by
  exact GLExport.FTA.fta_source_615 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_617 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → ((gl_bitSeq NatModel.domain NatModel.addition 2 f) → ((gl_preorder NatModel.domain NatModel.addition m n) → (gl_carryAtOut NatModel.domain 0 1 m P Q f))))))) := by
  exact GLExport.FTA.fta_source_617 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_404 : (∀ (n : Nat) (P : GLBinaryRelation Nat), ((gl_bitWord NatModel.domain NatModel.addition 0 2 n P) → (∀ (P₁ : GLBinaryRelation Nat), ((gl_bitWord NatModel.domain NatModel.addition 0 2 n P₁) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → ((gl_valEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m U P P₁) → (gl_agree NatModel.domain NatModel.addition m P P₁)))))))))))) := by
  exact GLExport.FTA.fta_source_404 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_406 : (∀ (m : Nat) (f : GLBinaryRelation Nat), ((gl_sequence NatModel.domain NatModel.addition 0 m f) → (∀ (U : GLBinaryRelation Nat), ((gl_weights NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 m U) → (∀ (d : Nat), ((gl_zeroAbove NatModel.domain NatModel.addition 0 d m f) → (∀ (n : Nat), ((gl_preorder NatModel.domain NatModel.addition n m) → (gl_tailInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m d n U f))))))))) := by
  exact GLExport.FTA.fta_source_406 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_414 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifterR NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (x : Nat), ((gl_shrInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n 0 k x U P Q) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (gl_shrInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n m k x U P Q))))))) := by
  exact GLExport.FTA.fta_source_414 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_422 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifter NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → ((gl_shlInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n 0 k U P Q) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (gl_shlInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n m k U P Q)))))) := by
  exact GLExport.FTA.fta_source_422 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_429 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shiftLeft NatModel.domain NatModel.addition 0 n k P Q) → (∀ (U : GLBinaryRelation Nat), ((gl_weights NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n U) → (∀ (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition m k) → ((gl_preorder NatModel.domain NatModel.addition m n) → (gl_valZero NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 m U Q)))))))) := by
  exact GLExport.FTA.fta_source_429 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_501 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (n : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks4 NatModel.domain NatModel.addition 0 1 n P Q R S c) → (gl_exclPair NatModel.multiplication 0 R S))))) := by
  exact GLExport.FTA.fta_source_501 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_518 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks4 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → (gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n c R₁ S R)))))) := by
  exact GLExport.FTA.fta_source_518 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_522 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks4 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → ((gl_strictOrder NatModel.domain NatModel.addition n c) → (R₁ = R))))))) := by
  exact GLExport.FTA.fta_source_522 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_539 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder3 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (R₁ = R)))))))))) := by
  exact GLExport.FTA.fta_source_539 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_540 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder3 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (S₁ = S)))))))))) := by
  exact GLExport.FTA.fta_source_540 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_573 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (P₁ : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P₁ R) → (∀ (S : GLBinaryRelation Nat), ((gl_bk4 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q P₁ S) → (gl_classCarry NatModel.domain NatModel.multiplication k S R)))))))) := by
  exact GLExport.FTA.fta_source_573 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_580 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder3 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (R₁ = R)))))))))) := by
  exact GLExport.FTA.fta_source_580 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_581 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (c : Nat) (S : GLBinaryRelation Nat), ((gl_bk4 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n 1 c P Q P S) → ((gl_strictOrder NatModel.domain NatModel.addition n c) → (S = R))))))) := by
  exact GLExport.FTA.fta_source_581 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_590 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder3 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (S₁ = S)))))))))) := by
  exact GLExport.FTA.fta_source_590 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_613 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (c : Nat) (y₁ : Nat), ((gl_carryInto NatModel.domain NatModel.successor NatModel.addition 0 1 2 y P Q c y₁) → (gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c))))))) := by
  exact GLExport.FTA.fta_source_613 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_618 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (∀ (c : Nat) (y : Nat), ((gl_carryInto NatModel.domain NatModel.successor NatModel.addition 0 1 2 m P Q c y) → (∀ (z : Nat), ((NatModel.successor m z) → (gl_cinOut NatModel.domain NatModel.successor NatModel.addition 0 1 2 z P Q c))))))))) := by
  exact GLExport.FTA.fta_source_618 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_620 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder3 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))) := by
  exact GLExport.FTA.fta_source_620 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_622 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition m 2) → (∀ (k : Nat), ((gl_preorder NatModel.domain NatModel.addition k n) → (gl_cinOut NatModel.domain NatModel.successor NatModel.addition 0 1 2 k P Q m))))))) := by
  exact GLExport.FTA.fta_source_622 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_623 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (m : Nat), ((gl_preorder NatModel.domain NatModel.addition m n) → (∀ (c : Nat), ((gl_cinOut NatModel.domain NatModel.successor NatModel.addition 0 1 2 m P Q c) → (∀ (y : Nat), ((NatModel.successor m y) → (gl_cinOut NatModel.domain NatModel.successor NatModel.addition 0 1 2 y P Q c))))))))) := by
  exact GLExport.FTA.fta_source_623 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_630 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder3 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))) := by
  exact GLExport.FTA.fta_source_630 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_415 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifterR NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (x : Nat), ((NatModel.successor x k) → (∀ (a : Nat), ((NatModel.addition a k n) → (∀ (y : Nat), ((gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x U P y) → (gl_shrEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 a n k y U P Q))))))))) := by
  exact GLExport.FTA.fta_source_415 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_417 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifterR NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (x : Nat), ((NatModel.successor x k) → (∀ (a : Nat), ((NatModel.addition a k n) → (∀ (y : Nat), ((gl_placeVal NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 x U P y) → (gl_shrEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n n k y U P Q))))))))) := by
  exact GLExport.FTA.fta_source_417 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_423 : (∀ (n : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifter NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n 0 U P Q) → (gl_shlEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n n 0 U P Q))) := by
  exact GLExport.FTA.fta_source_423 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_426 : (∀ (n : Nat) (P : GLBinaryRelation Nat), ((gl_bitWord NatModel.domain NatModel.addition 0 2 n P) → (∀ (P₁ : GLBinaryRelation Nat), ((gl_bitWord NatModel.domain NatModel.addition 0 2 n P₁) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_valEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P P₁) → (P = P₁)))))))))) := by
  exact GLExport.FTA.fta_source_426 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_431 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifter NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (x : Nat), ((NatModel.successor x k) → (gl_shlInv NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n 0 k U P Q))))) := by
  exact GLExport.FTA.fta_source_431 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_436 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifterR NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (a : Nat), ((NatModel.addition a k n) → (gl_tailEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 a n U Q))))) := by
  exact GLExport.FTA.fta_source_436 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_444 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_eqComparator NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q S) → ((gl_bitWord NatModel.domain NatModel.addition 0 2 n P) → ((gl_bitWord NatModel.domain NatModel.addition 0 2 n Q) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_valEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q) → (S y 1)))))))))) := by
  exact GLExport.FTA.fta_source_444 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_502 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (n : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks5 NatModel.domain NatModel.addition 0 1 n P Q R S c) → (gl_exclPair NatModel.multiplication 0 R S))))) := by
  exact GLExport.FTA.fta_source_502 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_519 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks5 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → (gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n c R₁ S R)))))) := by
  exact GLExport.FTA.fta_source_519 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_523 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks5 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → ((gl_strictOrder NatModel.domain NatModel.addition n c) → (R₁ = R))))))) := by
  exact GLExport.FTA.fta_source_523 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_545 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder4 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (R₁ = R)))))))))) := by
  exact GLExport.FTA.fta_source_545 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_546 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder4 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (S₁ = S)))))))))) := by
  exact GLExport.FTA.fta_source_546 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_574 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (P₁ : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P₁ R) → (∀ (S : GLBinaryRelation Nat), ((gl_bk5 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q P₁ S) → (gl_classCarry NatModel.domain NatModel.multiplication k S R)))))))) := by
  exact GLExport.FTA.fta_source_574 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_582 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder4 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (R₁ = R)))))))))) := by
  exact GLExport.FTA.fta_source_582 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_583 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (c : Nat) (S : GLBinaryRelation Nat), ((gl_bk5 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n 1 c P Q P S) → ((gl_strictOrder NatModel.domain NatModel.addition n c) → (S = R))))))) := by
  exact GLExport.FTA.fta_source_583 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_589 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder4 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (S₁ = S)))))))))) := by
  exact GLExport.FTA.fta_source_589 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_619 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (y : Nat), ((NatModel.successor n y) → (∀ (c : Nat), ((gl_cinOut NatModel.domain NatModel.successor NatModel.addition 0 1 2 y P Q c) → (gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c))))))) := by
  exact GLExport.FTA.fta_source_619 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_626 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder4 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))) := by
  exact GLExport.FTA.fta_source_626 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_632 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder4 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))) := by
  exact GLExport.FTA.fta_source_632 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_432 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifter NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (x : Nat), ((NatModel.successor x k) → (∀ (a : Nat), ((NatModel.addition a k n) → (gl_shlEq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 a n k U P Q))))))) := by
  exact GLExport.FTA.fta_source_432 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_434 : (∀ (n : Nat) (k : Nat) (U : GLBinaryRelation Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_shifter NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n k U P Q) → (∀ (j : Nat) (Q₁ : GLBinaryRelation Nat), ((gl_shifterR NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 n j U P Q₁) → (∀ (m : Nat) (k₁ : Nat) (d : Nat), ((gl_dropFrame NatModel.successor NatModel.addition n m k j k₁ d) → (gl_shlFull NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n m k U P Q Q₁))))))) := by
  exact GLExport.FTA.fta_source_434 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_503 : (∀ (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (n : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks6 NatModel.domain NatModel.addition 0 1 n P Q R S c) → (gl_exclPair NatModel.multiplication 0 R S))))) := by
  exact GLExport.FTA.fta_source_503 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_520 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks6 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → (gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n c R₁ S R)))))) := by
  exact GLExport.FTA.fta_source_520 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_524 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (R₁ : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (c : Nat), ((gl_ks6 NatModel.domain NatModel.addition 0 1 n P Q R₁ S c) → ((gl_strictOrder NatModel.domain NatModel.addition n c) → (R₁ = R))))))) := by
  exact GLExport.FTA.fta_source_524 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_543 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder5 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (R₁ = R)))))))))) := by
  exact GLExport.FTA.fta_source_543 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_544 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder5 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (S₁ = S)))))))))) := by
  exact GLExport.FTA.fta_source_544 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_575 : (∀ (n : Nat) (k : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_classSpan NatModel.domain NatModel.addition NatModel.multiplication 0 n k P Q R) → ((gl_exclClass NatModel.domain NatModel.multiplication 0 k P Q) → (∀ (e : Nat) (P₁ : GLBinaryRelation Nat), ((gl_classCarry NatModel.domain NatModel.multiplication e P₁ R) → (∀ (S : GLBinaryRelation Nat), ((gl_bk6 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n k e P Q P₁ S) → (gl_classCarry NatModel.domain NatModel.multiplication k S R)))))))) := by
  exact GLExport.FTA.fta_source_575 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_584 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder5 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (R₁ = R)))))))))) := by
  exact GLExport.FTA.fta_source_584 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_585 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat), ((gl_carrySpan NatModel.domain NatModel.addition NatModel.multiplication 0 n 1 P Q R) → ((gl_exclPair NatModel.multiplication 0 P Q) → (∀ (c : Nat) (S : GLBinaryRelation Nat), ((gl_bk6 NatModel.domain NatModel.addition NatModel.multiplication 0 1 n 1 c P Q P S) → ((gl_strictOrder NatModel.domain NatModel.addition n c) → (S = R))))))) := by
  exact GLExport.FTA.fta_source_585 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_588 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder5 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (S₁ = S)))))))))) := by
  exact GLExport.FTA.fta_source_588 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_624 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (m : Nat), ((gl_strictOrder NatModel.domain NatModel.addition m 2) → (∀ (y : Nat), ((NatModel.successor n y) → (gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q m))))))) := by
  exact GLExport.FTA.fta_source_624 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_628 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder5 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))) := by
  exact GLExport.FTA.fta_source_628 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_634 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder5 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))) := by
  exact GLExport.FTA.fta_source_634 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_541 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder6 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (R₁ = R)))))))))) := by
  exact GLExport.FTA.fta_source_541 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_542 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder6 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (S₁ = S)))))))))) := by
  exact GLExport.FTA.fta_source_542 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_586 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder6 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (R₁ = R)))))))))) := by
  exact GLExport.FTA.fta_source_586 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_587 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat), ((gl_rippleCarry NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q R S) → (∀ (y : Nat), ((R 0 y) → (∀ (R₁ : GLBinaryRelation Nat) (S₁ : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder6 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q y R₁ S₁ m) → (∀ (z : Nat), ((NatModel.successor n z) → ((gl_strictOrder NatModel.domain NatModel.addition z m) → (S₁ = S)))))))))) := by
  exact GLExport.FTA.fta_source_587 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_625 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder3 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_strictOrder NatModel.domain NatModel.addition c 2) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))))) := by
  exact GLExport.FTA.fta_source_625 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_627 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder4 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_strictOrder NatModel.domain NatModel.addition c 2) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))))) := by
  exact GLExport.FTA.fta_source_627 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_629 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder5 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_strictOrder NatModel.domain NatModel.addition c 2) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))))) := by
  exact GLExport.FTA.fta_source_629 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_631 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder3 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_strictOrder NatModel.domain NatModel.addition c 2) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))))) := by
  exact GLExport.FTA.fta_source_631 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_633 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder4 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_strictOrder NatModel.domain NatModel.addition c 2) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))))) := by
  exact GLExport.FTA.fta_source_633 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_635 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder5 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_strictOrder NatModel.domain NatModel.addition c 2) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))))) := by
  exact GLExport.FTA.fta_source_635 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_636 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder6 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))) := by
  exact GLExport.FTA.fta_source_636 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_638 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat) (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder6 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_rcOut NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))) := by
  exact GLExport.FTA.fta_source_638 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_637 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_ksAdder6 NatModel.domain NatModel.successor NatModel.addition 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_strictOrder NatModel.domain NatModel.addition c 2) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))))) := by
  exact GLExport.FTA.fta_source_637 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

theorem fta_source_639 : (∀ (n : Nat) (P : GLBinaryRelation Nat) (Q : GLBinaryRelation Nat), ((gl_bitWords NatModel.domain NatModel.addition 0 2 n P Q) → (∀ (c : Nat) (R : GLBinaryRelation Nat) (S : GLBinaryRelation Nat) (m : Nat), ((gl_bkAdder6 NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 n P Q c R S m) → (∀ (y : Nat), ((NatModel.successor n y) → ((gl_strictOrder NatModel.domain NatModel.addition y m) → (∀ (U : GLBinaryRelation Nat), ((gl_pow2Seq NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 1 2 y U) → ((gl_strictOrder NatModel.domain NatModel.addition c 2) → (gl_adderSpec NatModel.domain NatModel.successor NatModel.addition NatModel.multiplication 0 n U P Q R S))))))))))) := by
  exact GLExport.FTA.fta_source_639 NatModel.domain 0 NatModel.successor NatModel.addition NatModel.multiplication 1 2 NatModel.identity NatModel.anchorFTA NatModel.induction NatModel.strongInduction

end GLExport.NatResults
