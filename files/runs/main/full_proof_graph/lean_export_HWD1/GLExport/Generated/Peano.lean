/-
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-/

import GLExport.Generated.Definitions

set_option linter.unusedVariables false

namespace GLExport

universe u

theorem peano_source_000
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (y : α) (d : α), ((add a y d) → (∀ (b : α) (c : α), ((add a b c) → ((succ b y) → (succ c d)))))) := by
  intro a
  intro y
  intro d
  intro premise_1
  intro b
  intro c
  intro premise_2
  intro premise_3
  -- chapter_0_line_15: GL tag task formulation.
  have row_15 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_0_line_14: GL tag expansion.
  have row_14 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_15)
  -- chapter_0_line_13: GL tag disintegration.
  have row_13 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_14.1
  -- chapter_0_line_12: GL tag expansion.
  have row_12 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_13)
  -- chapter_0_line_11: GL tag disintegration.
  have row_11 : (gl_fXY succ N N) := by
    exact row_12.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_0_line_10: GL tag expansion.
  have row_10 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_11)
  -- chapter_0_line_9: GL tag disintegration.
  have row_9 : (gl_implication0 succ N) := by
    exact row_10.1.1.1
  -- chapter_0_line_8: GL tag expansion.
  have row_8 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_9)
  -- chapter_0_line_7: GL tag disintegration.
  have row_7 : (gl_implication23 N succ add) := by
    exact row_12.1.1.1.1.1.1.2
  -- chapter_0_line_6: GL tag expansion.
  have row_6 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_7)
  -- chapter_0_line_5: GL tag task formulation.
  have row_5 : (add a y d) := by
    exact premise_1
  -- chapter_0_line_4: GL tag task formulation.
  have row_4 : (add a b c) := by
    exact premise_2
  -- chapter_0_line_3: GL tag task formulation.
  have row_3 : (succ b y) := by
    exact premise_3
  -- chapter_0_line_2: GL tag implication.
  have row_2 : (N b) := by
    apply row_8
    exact row_3
  -- chapter_0_line_1: GL tag implication.
  have row_1 : (succ c d) := by
    apply row_6
    exact row_2
    exact row_3
    exact row_4
    exact row_5
  exact row_1

theorem peano_source_001
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (y : α), ((succ b y) → (∀ (z : α), ((succ c z) → (add a y z))))))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro y
  intro premise_2
  intro z
  intro premise_3
  -- chapter_1_line_22: GL tag task formulation.
  have row_22 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_1_line_21: GL tag expansion.
  have row_21 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_22)
  -- chapter_1_line_20: GL tag disintegration.
  have row_20 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_21.1
  -- chapter_1_line_19: GL tag expansion.
  have row_19 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_20)
  -- chapter_1_line_18: GL tag disintegration.
  have row_18 : (gl_fXYZ add N N N) := by
    exact row_19.1.1.1.1.1.1.1.1.1.2
  -- chapter_1_line_17: GL tag expansion.
  have row_17 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_18)
  -- chapter_1_line_16: GL tag disintegration.
  have row_16 : (gl_implication13 add N) := by
    exact row_17.1.1.2
  -- chapter_1_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_16)
  -- chapter_1_line_14: GL tag disintegration.
  have row_14 : (gl_implication12 add N) := by
    exact row_17.1.1.1.2
  -- chapter_1_line_13: GL tag expansion.
  have row_13 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_14)
  -- chapter_1_line_12: GL tag disintegration.
  have row_12 : (gl_implication11 add N) := by
    exact row_17.1.1.1.1
  -- chapter_1_line_11: GL tag expansion.
  have row_11 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_12)
  -- chapter_1_line_10: GL tag disintegration.
  have row_10 : (gl_implication24 N succ add) := by
    exact row_19.1.1.1.1.1.2
  -- chapter_1_line_9: GL tag expansion.
  have row_9 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_10)
  -- chapter_1_line_8: GL tag task formulation.
  have row_8 : (add a b c) := by
    exact premise_1
  -- chapter_1_line_7: GL tag task formulation.
  have row_7 : (succ b y) := by
    exact premise_2
  -- chapter_1_line_6: GL tag task formulation.
  have row_6 : (succ c z) := by
    exact premise_3
  -- chapter_1_line_5: GL tag implication grouping.
  have row_5 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_11
    have auxiliary_source_2 := row_13
    have auxiliary_source_3 := row_15
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_1_line_4: GL tag implication.
  have row_4 : (gl_and21 a N b N c N) := by
    apply row_5
    exact row_8
  -- chapter_1_line_3: GL tag expansion.
  have row_3 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_4)
  -- chapter_1_line_2: GL tag disintegration.
  have row_2 : (N b) := by
    exact row_3.1.2
  -- chapter_1_line_1: GL tag implication.
  have row_1 : (add a y z) := by
    apply row_9
    exact row_2
    exact row_7
    exact row_8
    exact row_6
  exact row_1

theorem peano_source_006
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → ((¬ (c = zero)) → (¬ (b = zero))))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro premise_2
  intro reductio
  -- chapter_14_line_19: GL tag task formulation.
  have row_19 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_14_line_18: GL tag expansion.
  have row_18 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_19)
  -- chapter_14_line_17: GL tag disintegration.
  have row_17 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_18.1
  -- chapter_14_line_16: GL tag expansion.
  have row_16 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_17)
  -- chapter_14_line_15: GL tag disintegration.
  have row_15 : (gl_fXYZ mul N N N) := by
    exact row_16.1.1.1.1.2
  -- chapter_14_line_14: GL tag expansion.
  have row_14 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_15)
  -- chapter_14_line_13: GL tag disintegration.
  have row_13 : (gl_implication11 mul N) := by
    exact row_14.1.1.1.1
  -- chapter_14_line_12: GL tag expansion.
  have row_12 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_13)
  -- chapter_14_line_11: GL tag disintegration.
  have row_11 : (gl_implication25 N zero mul) := by
    exact row_16.1.1.1.2
  -- chapter_14_line_10: GL tag expansion.
  have row_10 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_11)
  -- chapter_14_line_9: GL tag task formulation.
  have row_9 : (mul a b c) := by
    exact premise_1
  -- chapter_14_line_8: GL tag task formulation.
  have row_8 : (¬ (c = zero)) := by
    exact premise_2
  -- chapter_14_line_7: GL tag task formulation.
  have row_7 : (b = zero) := by
    exact reductio
  -- chapter_14_line_6: GL tag equality1.
  have row_6 : (mul a zero c) := by
    have equality_source := row_9
    have equality_step_1 := row_7
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_14_line_5: GL tag implication.
  have row_5 : (N a) := by
    apply row_12
    exact row_6
  -- chapter_14_line_4: GL tag implication.
  have row_4 : (c = zero) := by
    apply row_10
    exact row_5
    exact row_6
  -- chapter_14_line_3: GL tag equality1.
  have row_3 : (¬ (zero = zero)) := by
    have equality_source := row_8
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize c = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_14_line_2: GL tag symmetry of equality.
  have row_2 : (zero = b) := by
    exact Eq.symm row_7
  -- chapter_14_line_1: GL tag equality1.
  have row_1 : (¬ (b = zero)) := by
    have equality_source := row_3
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize zero = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1 reductio

theorem peano_source_007
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → ((b = zero) → (c = zero)))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro premise_2
  -- chapter_15_line_15: GL tag task formulation.
  have row_15 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_15_line_14: GL tag expansion.
  have row_14 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_15)
  -- chapter_15_line_13: GL tag disintegration.
  have row_13 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_14.1
  -- chapter_15_line_12: GL tag expansion.
  have row_12 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_13)
  -- chapter_15_line_11: GL tag disintegration.
  have row_11 : (gl_fXYZ mul N N N) := by
    exact row_12.1.1.1.1.2
  -- chapter_15_line_10: GL tag expansion.
  have row_10 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_11)
  -- chapter_15_line_9: GL tag disintegration.
  have row_9 : (gl_implication11 mul N) := by
    exact row_10.1.1.1.1
  -- chapter_15_line_8: GL tag expansion.
  have row_8 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_9)
  -- chapter_15_line_7: GL tag disintegration.
  have row_7 : (gl_implication25 N zero mul) := by
    exact row_12.1.1.1.2
  -- chapter_15_line_6: GL tag expansion.
  have row_6 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_7)
  -- chapter_15_line_5: GL tag task formulation.
  have row_5 : (mul a b c) := by
    exact premise_1
  -- chapter_15_line_4: GL tag task formulation.
  have row_4 : (b = zero) := by
    exact premise_2
  -- chapter_15_line_3: GL tag equality1.
  have row_3 : (mul a zero c) := by
    have equality_source := row_5
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_15_line_2: GL tag implication.
  have row_2 : (N a) := by
    apply row_8
    exact row_3
  -- chapter_15_line_1: GL tag implication.
  have row_1 : (c = zero) := by
    apply row_6
    exact row_2
    exact row_3
  exact row_1

theorem peano_source_010
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (z : α) (t : α), ((succ z t) → ((x = z) → (y = t)))))) := by
  intro x
  intro y
  intro premise_1
  intro z
  intro t
  intro premise_2
  intro premise_3
  -- chapter_18_line_17: GL tag task formulation.
  have row_17 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_18_line_16: GL tag expansion.
  have row_16 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_17)
  -- chapter_18_line_15: GL tag disintegration.
  have row_15 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_16.1
  -- chapter_18_line_14: GL tag expansion.
  have row_14 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_15)
  -- chapter_18_line_13: GL tag disintegration.
  have row_13 : (gl_fXY succ N N) := by
    exact row_14.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_18_line_12: GL tag expansion.
  have row_12 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_13)
  -- chapter_18_line_11: GL tag disintegration.
  have row_11 : (gl_implication0 succ N) := by
    exact row_12.1.1.1
  -- chapter_18_line_10: GL tag expansion.
  have row_10 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_11)
  -- chapter_18_line_9: GL tag disintegration.
  have row_9 : (gl_implication7 N succ) := by
    exact row_12.2
  -- chapter_18_line_8: GL tag expansion.
  have row_8 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_9)
  -- chapter_18_line_7: GL tag task formulation.
  have row_7 : (succ x y) := by
    exact premise_1
  -- chapter_18_line_6: GL tag task formulation.
  have row_6 : (succ z t) := by
    exact premise_2
  -- chapter_18_line_5: GL tag task formulation.
  have row_5 : (x = z) := by
    exact premise_3
  -- chapter_18_line_4: GL tag symmetry of equality.
  have row_4 : (z = x) := by
    exact Eq.symm row_5
  -- chapter_18_line_3: GL tag equality1.
  have row_3 : (succ x t) := by
    have equality_source := row_6
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize z = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_18_line_2: GL tag implication.
  have row_2 : (N x) := by
    apply row_10
    exact row_3
  -- chapter_18_line_1: GL tag implication.
  have row_1 : (y = t) := by
    apply row_8
    exact row_2
    exact row_7
    exact row_3
  exact row_1

theorem peano_source_011
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (z : α) (t : α), ((succ z t) → ((¬ (y = t)) → (¬ (x = z))))))) := by
  intro x
  intro y
  intro premise_1
  intro z
  intro t
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_19_line_19: GL tag task formulation.
  have row_19 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_19_line_18: GL tag expansion.
  have row_18 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_19)
  -- chapter_19_line_17: GL tag disintegration.
  have row_17 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_18.1
  -- chapter_19_line_16: GL tag expansion.
  have row_16 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_17)
  -- chapter_19_line_15: GL tag disintegration.
  have row_15 : (gl_fXY succ N N) := by
    exact row_16.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_19_line_14: GL tag expansion.
  have row_14 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_15)
  -- chapter_19_line_13: GL tag disintegration.
  have row_13 : (gl_implication0 succ N) := by
    exact row_14.1.1.1
  -- chapter_19_line_12: GL tag expansion.
  have row_12 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_13)
  -- chapter_19_line_11: GL tag disintegration.
  have row_11 : (gl_implication7 N succ) := by
    exact row_14.2
  -- chapter_19_line_10: GL tag expansion.
  have row_10 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_11)
  -- chapter_19_line_9: GL tag task formulation.
  have row_9 : (succ x y) := by
    exact premise_1
  -- chapter_19_line_8: GL tag task formulation.
  have row_8 : (succ z t) := by
    exact premise_2
  -- chapter_19_line_7: GL tag task formulation.
  have row_7 : (¬ (y = t)) := by
    exact premise_3
  -- chapter_19_line_6: GL tag task formulation.
  have row_6 : (x = z) := by
    exact reductio
  -- chapter_19_line_5: GL tag symmetry of equality.
  have row_5 : (z = x) := by
    exact Eq.symm row_6
  -- chapter_19_line_4: GL tag equality1.
  have row_4 : (succ x t) := by
    have equality_source := row_8
    have equality_step_1 := row_5
    revert equality_source
    revert equality_step_1
    generalize z = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_19_line_3: GL tag implication.
  have row_3 : (N x) := by
    apply row_12
    exact row_4
  -- chapter_19_line_2: GL tag implication.
  have row_2 : (y = t) := by
    apply row_10
    exact row_3
    exact row_9
    exact row_4
  -- chapter_19_line_1: GL tag contradiction.
  have row_1 : (¬ (x = z)) := by
    exact False.elim (row_7 row_2)
  exact row_1 reductio

theorem peano_source_014
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (z : α), ((succ z y) → (x = z))))) := by
  intro x
  intro y
  intro premise_1
  intro z
  intro premise_2
  -- chapter_22_line_14: GL tag task formulation.
  have row_14 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_22_line_13: GL tag expansion.
  have row_13 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_14)
  -- chapter_22_line_12: GL tag disintegration.
  have row_12 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_13.1
  -- chapter_22_line_11: GL tag expansion.
  have row_11 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_12)
  -- chapter_22_line_10: GL tag disintegration.
  have row_10 : (gl_fXY succ N N) := by
    exact row_11.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_22_line_9: GL tag expansion.
  have row_9 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_10)
  -- chapter_22_line_8: GL tag disintegration.
  have row_8 : (gl_implication1 succ N) := by
    exact row_9.1.1.2
  -- chapter_22_line_7: GL tag expansion.
  have row_7 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_8)
  -- chapter_22_line_6: GL tag disintegration.
  have row_6 : (gl_implication10 N succ) := by
    exact row_11.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_22_line_5: GL tag expansion.
  have row_5 : (∀ («ỹ» : α), ((N «ỹ») → (∀ («x̃» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «z̃» «ỹ») → («x̃» = «z̃»))))))) := by
    simpa only [gl_implication10] using (row_6)
  -- chapter_22_line_4: GL tag task formulation.
  have row_4 : (succ x y) := by
    exact premise_1
  -- chapter_22_line_3: GL tag task formulation.
  have row_3 : (succ z y) := by
    exact premise_2
  -- chapter_22_line_2: GL tag implication.
  have row_2 : (N y) := by
    apply row_7
    exact row_3
  -- chapter_22_line_1: GL tag implication.
  have row_1 : (x = z) := by
    apply row_5
    exact row_2
    exact row_4
    exact row_3
  exact row_1

theorem peano_source_017
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (y : α) (d : α), ((mul a y d) → (∀ (b : α) (c : α), ((mul a b c) → ((succ b y) → (add c a d)))))) := by
  intro a
  intro y
  intro d
  intro premise_1
  intro b
  intro c
  intro premise_2
  intro premise_3
  -- chapter_27_line_15: GL tag task formulation.
  have row_15 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_27_line_14: GL tag expansion.
  have row_14 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_15)
  -- chapter_27_line_13: GL tag disintegration.
  have row_13 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_14.1
  -- chapter_27_line_12: GL tag expansion.
  have row_12 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_13)
  -- chapter_27_line_11: GL tag disintegration.
  have row_11 : (gl_fXY succ N N) := by
    exact row_12.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_27_line_10: GL tag expansion.
  have row_10 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_11)
  -- chapter_27_line_9: GL tag disintegration.
  have row_9 : (gl_implication0 succ N) := by
    exact row_10.1.1.1
  -- chapter_27_line_8: GL tag expansion.
  have row_8 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_9)
  -- chapter_27_line_7: GL tag disintegration.
  have row_7 : (gl_implication28 N succ mul add) := by
    exact row_12.2
  -- chapter_27_line_6: GL tag expansion.
  have row_6 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((mul «ã» «x̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «ỹ» «d̃») → (add «c̃» «ã» «d̃»))))))))) := by
    simpa only [gl_implication28] using (row_7)
  -- chapter_27_line_5: GL tag task formulation.
  have row_5 : (mul a y d) := by
    exact premise_1
  -- chapter_27_line_4: GL tag task formulation.
  have row_4 : (mul a b c) := by
    exact premise_2
  -- chapter_27_line_3: GL tag task formulation.
  have row_3 : (succ b y) := by
    exact premise_3
  -- chapter_27_line_2: GL tag implication.
  have row_2 : (N b) := by
    apply row_8
    exact row_3
  -- chapter_27_line_1: GL tag implication.
  have row_1 : (add c a d) := by
    apply row_6
    exact row_2
    exact row_3
    exact row_4
    exact row_5
  exact row_1

theorem peano_source_020
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((add a zero c) → (a = c))) := by
  intro a
  intro c
  intro premise_1
  -- chapter_34_line_13: GL tag task formulation.
  have row_13 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_34_line_12: GL tag expansion.
  have row_12 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_13)
  -- chapter_34_line_11: GL tag disintegration.
  have row_11 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_12.1
  -- chapter_34_line_10: GL tag expansion.
  have row_10 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_11)
  -- chapter_34_line_9: GL tag disintegration.
  have row_9 : (gl_fXYZ add N N N) := by
    exact row_10.1.1.1.1.1.1.1.1.1.2
  -- chapter_34_line_8: GL tag expansion.
  have row_8 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_9)
  -- chapter_34_line_7: GL tag disintegration.
  have row_7 : (gl_implication11 add N) := by
    exact row_8.1.1.1.1
  -- chapter_34_line_6: GL tag expansion.
  have row_6 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_7)
  -- chapter_34_line_5: GL tag disintegration.
  have row_5 : (gl_implication21 N zero add) := by
    exact row_10.1.1.1.1.1.1.1.1.2
  -- chapter_34_line_4: GL tag expansion.
  have row_4 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_5)
  -- chapter_34_line_3: GL tag task formulation.
  have row_3 : (add a zero c) := by
    exact premise_1
  -- chapter_34_line_2: GL tag implication.
  have row_2 : (N a) := by
    apply row_6
    exact row_3
  -- chapter_34_line_1: GL tag implication.
  have row_1 : (a = c) := by
    apply row_4
    exact row_2
    exact row_3
  exact row_1

private theorem peano_source_032_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (assumption_2 : (add one b c))
    : (N b) := by
  -- chapter_56_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_56_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_56_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_56_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_56_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_56_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_56_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_56_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_56_line_2: GL tag task formulation.
  have row_2 : (add one b c) := by
    exact assumption_2
  -- chapter_56_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_032_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (assumption_10 : (add one b c))
    (assumption_9 : (b = zero))
    : (succ b c) := by
  -- chapter_57_line_25: GL tag task formulation.
  have row_25 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_57_line_24: GL tag expansion.
  have row_24 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_25)
  -- chapter_57_line_23: GL tag disintegration.
  have row_23 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_24.1
  -- chapter_57_line_22: GL tag expansion.
  have row_22 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_23)
  -- chapter_57_line_21: GL tag disintegration.
  have row_21 : (gl_fXYZ add N N N) := by
    exact row_22.1.1.1.1.1.1.1.1.1.2
  -- chapter_57_line_20: GL tag expansion.
  have row_20 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_21)
  -- chapter_57_line_19: GL tag disintegration.
  have row_19 : (gl_implication13 add N) := by
    exact row_20.1.1.2
  -- chapter_57_line_18: GL tag expansion.
  have row_18 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_19)
  -- chapter_57_line_17: GL tag disintegration.
  have row_17 : (gl_implication12 add N) := by
    exact row_20.1.1.1.2
  -- chapter_57_line_16: GL tag expansion.
  have row_16 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_17)
  -- chapter_57_line_15: GL tag disintegration.
  have row_15 : (gl_implication11 add N) := by
    exact row_20.1.1.1.1
  -- chapter_57_line_14: GL tag expansion.
  have row_14 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_15)
  -- chapter_57_line_13: GL tag disintegration.
  have row_13 : (gl_implication21 N zero add) := by
    exact row_22.1.1.1.1.1.1.1.1.2
  -- chapter_57_line_12: GL tag expansion.
  have row_12 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_13)
  -- chapter_57_line_11: GL tag disintegration.
  have row_11 : (succ zero one) := by
    exact row_24.2
  -- chapter_57_line_10: GL tag task formulation.
  have row_10 : (add one b c) := by
    exact assumption_10
  -- chapter_57_line_9: GL tag recursion.
  have row_9 : (b = zero) := by
    exact assumption_9
  -- chapter_57_line_8: GL tag implication grouping.
  have row_8 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_14
    have auxiliary_source_2 := row_16
    have auxiliary_source_3 := row_18
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_57_line_7: GL tag implication.
  have row_7 : (gl_and21 one N b N c N) := by
    apply row_8
    exact row_10
  -- chapter_57_line_6: GL tag expansion.
  have row_6 : (((N one) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_7)
  -- chapter_57_line_5: GL tag disintegration.
  have row_5 : (N one) := by
    exact row_6.1.1
  -- chapter_57_line_4: GL tag equality1.
  have row_4 : (add one zero c) := by
    have equality_source := row_10
    have equality_step_1 := row_9
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_57_line_3: GL tag implication.
  have row_3 : (one = c) := by
    apply row_12
    exact row_5
    exact row_4
  -- chapter_57_line_2: GL tag symmetry of equality.
  have row_2 : (zero = b) := by
    exact Eq.symm row_9
  -- chapter_57_line_1: GL tag equality1.
  have row_1 : (succ b c) := by
    have equality_source := row_11
    have equality_step_1 := row_2
    have equality_step_2 := row_3
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize b = equality_name_2
    generalize one = equality_name_3
    generalize c = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_032_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (previous : α)
    (assumption_12 : (add one b c))
    (assumption_11 : (∀ («c̃» : α), ((add one previous «c̃») → (succ previous «c̃»))))
    (assumption_10 : (succ previous b))
    : (succ b c) := by
  -- chapter_58_line_31: GL tag task formulation.
  have row_31 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_58_line_30: GL tag expansion.
  have row_30 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_31)
  -- chapter_58_line_29: GL tag disintegration.
  have row_29 : (succ zero one) := by
    exact row_30.2
  -- chapter_58_line_28: GL tag disintegration.
  have row_28 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_30.1
  -- chapter_58_line_27: GL tag expansion.
  have row_27 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_28)
  -- chapter_58_line_26: GL tag disintegration.
  have row_26 : (gl_fXY succ N N) := by
    exact row_27.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_58_line_25: GL tag expansion.
  have row_25 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_26)
  -- chapter_58_line_24: GL tag disintegration.
  have row_24 : (gl_implication7 N succ) := by
    exact row_25.2
  -- chapter_58_line_23: GL tag expansion.
  have row_23 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_24)
  -- chapter_58_line_22: GL tag disintegration.
  have row_22 : (gl_implication0 succ N) := by
    exact row_25.1.1.1
  -- chapter_58_line_21: GL tag expansion.
  have row_21 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_22)
  -- chapter_58_line_20: GL tag disintegration.
  have row_20 : (gl_implication1 succ N) := by
    exact row_25.1.1.2
  -- chapter_58_line_19: GL tag expansion.
  have row_19 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_20)
  -- chapter_58_line_18: GL tag disintegration.
  have row_18 : (gl_fXYZ add N N N) := by
    exact row_27.1.1.1.1.1.1.1.1.1.2
  -- chapter_58_line_17: GL tag expansion.
  have row_17 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_18)
  -- chapter_58_line_16: GL tag disintegration.
  have row_16 : (gl_implication18 N N N add) := by
    exact row_17.1.2
  -- chapter_58_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_16)
  -- chapter_58_line_14: GL tag disintegration.
  have row_14 : (gl_implication23 N succ add) := by
    exact row_27.1.1.1.1.1.1.2
  -- chapter_58_line_13: GL tag expansion.
  have row_13 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_14)
  -- chapter_58_line_12: GL tag task formulation.
  have row_12 : (add one b c) := by
    exact assumption_12
  -- chapter_58_line_11: GL tag recursion.
  have row_11 : (∀ («c̃» : α), ((add one previous «c̃») → (succ previous «c̃»))) := by
    exact assumption_11
  -- chapter_58_line_10: GL tag recursion.
  have row_10 : (succ previous b) := by
    exact assumption_10
  -- chapter_58_line_9: GL tag implication.
  have row_9 : (N previous) := by
    apply row_21
    exact row_10
  -- chapter_58_line_8: GL tag implication.
  have row_8 : (N one) := by
    apply row_19
    exact row_29
  -- chapter_58_line_7: GL tag implication.
  have row_7 : (gl_existence1 N one previous add) := by
    apply row_15
    exact row_8
    exact row_9
  -- chapter_58_line_6: GL tag expansion.
  have row_6 : (¬ (∀ (x : α), ((N x) → (¬ (add one previous x))))) := by
    simpa only [gl_existence1] using (row_7)
  have exists_row_6 : ∃ (x : α), ((N x) ∧ (add one previous x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_6
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_6⟩ := exists_row_6
  -- chapter_58_line_5: GL tag disintegration.
  have row_5 : (add one previous x) := by
    exact witness_row_6.2
  -- chapter_58_line_4: GL tag implication.
  have row_4 : (succ previous x) := by
    apply row_11
    exact row_5
  -- chapter_58_line_3: GL tag implication.
  have row_3 : (succ x c) := by
    apply row_13
    exact row_9
    exact row_10
    exact row_5
    exact row_12
  -- chapter_58_line_2: GL tag implication.
  have row_2 : (x = b) := by
    apply row_23
    exact row_9
    exact row_4
    exact row_10
  -- chapter_58_line_1: GL tag equality1.
  have row_1 : (succ b c) := by
    have equality_source := row_3
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_032
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (b : α) (c : α), ((add one b c) → (succ b c))) := by
  intro b
  intro c
  intro premise_1
  have inductionMember : N b := by
    have typingRule := peano_source_032_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b c premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (c : α), ((add one zero c) → (succ zero c))) := by
    intro c
    intro base_premise_1
    have zeroRule := peano_source_032_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero c base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (c : α), ((add one induction_n c) → (succ induction_n c))) → ∀ induction_m, succ induction_n induction_m → (∀ (c : α), ((add one induction_m c) → (succ induction_m c))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro c
    intro step_premise_1
    have step_induction_assumption_1 :
        (∀ («c̃» : α), ((add one induction_n «c̃») → (succ induction_n «c̃»))) := by
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_032_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_m c induction_n step_premise_1 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (c : α), ((add one b c) → (succ b c))) := by
    exact relationalInduction
      (fun induction_value => (∀ (c : α), ((add one induction_value c) → (succ induction_value c))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty c premise_1

theorem peano_source_041
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((mul a zero c) → (zero = c))) := by
  intro a
  intro c
  intro premise_1
  -- chapter_79_line_14: GL tag task formulation.
  have row_14 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_79_line_13: GL tag expansion.
  have row_13 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_14)
  -- chapter_79_line_12: GL tag disintegration.
  have row_12 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_13.1
  -- chapter_79_line_11: GL tag expansion.
  have row_11 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_12)
  -- chapter_79_line_10: GL tag disintegration.
  have row_10 : (gl_fXYZ mul N N N) := by
    exact row_11.1.1.1.1.2
  -- chapter_79_line_9: GL tag expansion.
  have row_9 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_10)
  -- chapter_79_line_8: GL tag disintegration.
  have row_8 : (gl_implication11 mul N) := by
    exact row_9.1.1.1.1
  -- chapter_79_line_7: GL tag expansion.
  have row_7 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_8)
  -- chapter_79_line_6: GL tag disintegration.
  have row_6 : (gl_implication25 N zero mul) := by
    exact row_11.1.1.1.2
  -- chapter_79_line_5: GL tag expansion.
  have row_5 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_6)
  -- chapter_79_line_4: GL tag task formulation.
  have row_4 : (mul a zero c) := by
    exact premise_1
  -- chapter_79_line_3: GL tag implication.
  have row_3 : (N a) := by
    apply row_7
    exact row_4
  -- chapter_79_line_2: GL tag implication.
  have row_2 : (c = zero) := by
    apply row_5
    exact row_3
    exact row_4
  -- chapter_79_line_1: GL tag symmetry of equality.
  have row_1 : (zero = c) := by
    exact Eq.symm row_2
  exact row_1

theorem peano_source_054
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (c : α) (a : α) (d : α), ((add c a d) → (∀ (x : α) (y : α), ((succ x y) → ((mul a x c) → (mul a y d)))))) := by
  intro c
  intro a
  intro d
  intro premise_1
  intro x
  intro y
  intro premise_2
  intro premise_3
  -- chapter_104_line_15: GL tag task formulation.
  have row_15 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_104_line_14: GL tag expansion.
  have row_14 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_15)
  -- chapter_104_line_13: GL tag disintegration.
  have row_13 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_14.1
  -- chapter_104_line_12: GL tag expansion.
  have row_12 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_13)
  -- chapter_104_line_11: GL tag disintegration.
  have row_11 : (gl_fXYZ mul N N N) := by
    exact row_12.1.1.1.1.2
  -- chapter_104_line_10: GL tag expansion.
  have row_10 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_11)
  -- chapter_104_line_9: GL tag disintegration.
  have row_9 : (gl_implication12 mul N) := by
    exact row_10.1.1.1.2
  -- chapter_104_line_8: GL tag expansion.
  have row_8 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_9)
  -- chapter_104_line_7: GL tag disintegration.
  have row_7 : (gl_implication27 N succ mul add) := by
    exact row_12.1.2
  -- chapter_104_line_6: GL tag expansion.
  have row_6 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((mul «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «c̃» «ã» «d̃») → (mul «ã» «ỹ» «d̃»))))))))) := by
    simpa only [gl_implication27] using (row_7)
  -- chapter_104_line_5: GL tag task formulation.
  have row_5 : (add c a d) := by
    exact premise_1
  -- chapter_104_line_4: GL tag task formulation.
  have row_4 : (succ x y) := by
    exact premise_2
  -- chapter_104_line_3: GL tag task formulation.
  have row_3 : (mul a x c) := by
    exact premise_3
  -- chapter_104_line_2: GL tag implication.
  have row_2 : (N x) := by
    apply row_8
    exact row_3
  -- chapter_104_line_1: GL tag implication.
  have row_1 : (mul a y d) := by
    apply row_6
    exact row_2
    exact row_4
    exact row_3
    exact row_5
  exact row_1

private theorem peano_source_057_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (assumption_2 : (add a b zero))
    : (N b) := by
  -- chapter_111_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_111_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_111_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_111_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_111_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_111_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_111_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_111_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_111_line_2: GL tag task formulation.
  have row_2 : (add a b zero) := by
    exact assumption_2
  -- chapter_111_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_057_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (assumption_9 : (add a b zero))
    (assumption_8 : (b = zero))
    : (a = b) := by
  -- chapter_112_line_23: GL tag task formulation.
  have row_23 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_112_line_22: GL tag expansion.
  have row_22 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_23)
  -- chapter_112_line_21: GL tag disintegration.
  have row_21 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_22.1
  -- chapter_112_line_20: GL tag expansion.
  have row_20 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_21)
  -- chapter_112_line_19: GL tag disintegration.
  have row_19 : (gl_fXYZ add N N N) := by
    exact row_20.1.1.1.1.1.1.1.1.1.2
  -- chapter_112_line_18: GL tag expansion.
  have row_18 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_19)
  -- chapter_112_line_17: GL tag disintegration.
  have row_17 : (gl_implication13 add N) := by
    exact row_18.1.1.2
  -- chapter_112_line_16: GL tag expansion.
  have row_16 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_17)
  -- chapter_112_line_15: GL tag disintegration.
  have row_15 : (gl_implication12 add N) := by
    exact row_18.1.1.1.2
  -- chapter_112_line_14: GL tag expansion.
  have row_14 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_15)
  -- chapter_112_line_13: GL tag disintegration.
  have row_13 : (gl_implication11 add N) := by
    exact row_18.1.1.1.1
  -- chapter_112_line_12: GL tag expansion.
  have row_12 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_13)
  -- chapter_112_line_11: GL tag disintegration.
  have row_11 : (gl_implication21 N zero add) := by
    exact row_20.1.1.1.1.1.1.1.1.2
  -- chapter_112_line_10: GL tag expansion.
  have row_10 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_11)
  -- chapter_112_line_9: GL tag task formulation.
  have row_9 : (add a b zero) := by
    exact assumption_9
  -- chapter_112_line_8: GL tag recursion.
  have row_8 : (b = zero) := by
    exact assumption_8
  -- chapter_112_line_7: GL tag implication grouping.
  have row_7 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_12
    have auxiliary_source_2 := row_14
    have auxiliary_source_3 := row_16
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_112_line_6: GL tag implication.
  have row_6 : (gl_and21 a N b N zero N) := by
    apply row_7
    exact row_9
  -- chapter_112_line_5: GL tag expansion.
  have row_5 : (((N a) ∧ (N b)) ∧ (N zero)) := by
    simpa only [gl_and21] using (row_6)
  -- chapter_112_line_4: GL tag disintegration.
  have row_4 : (N a) := by
    exact row_5.1.1
  -- chapter_112_line_3: GL tag symmetry of equality.
  have row_3 : (zero = b) := by
    exact Eq.symm row_8
  -- chapter_112_line_2: GL tag equality1.
  have row_2 : (add a zero b) := by
    have equality_source := row_9
    have equality_step_1 := row_8
    have equality_step_2 := row_3
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_112_line_1: GL tag implication.
  have row_1 : (a = b) := by
    apply row_10
    exact row_4
    exact row_2
  exact row_1

private theorem peano_source_057_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (previous : α)
    (assumption_11 : (add a b zero))
    (assumption_10 : (succ previous b))
    : (a = b) := by
  -- chapter_113_line_29: GL tag task formulation.
  have row_29 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_113_line_28: GL tag expansion.
  have row_28 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_29)
  -- chapter_113_line_27: GL tag disintegration.
  have row_27 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_28.1
  -- chapter_113_line_26: GL tag expansion.
  have row_26 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_27)
  -- chapter_113_line_25: GL tag disintegration.
  have row_25 : (gl_implication23 N succ add) := by
    exact row_26.1.1.1.1.1.1.2
  -- chapter_113_line_24: GL tag expansion.
  have row_24 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_25)
  -- chapter_113_line_23: GL tag disintegration.
  have row_23 : (gl_fXY succ N N) := by
    exact row_26.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_113_line_22: GL tag expansion.
  have row_22 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_23)
  -- chapter_113_line_21: GL tag disintegration.
  have row_21 : (gl_implication0 succ N) := by
    exact row_22.1.1.1
  -- chapter_113_line_20: GL tag expansion.
  have row_20 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_21)
  -- chapter_113_line_19: GL tag disintegration.
  have row_19 : (gl_fXYZ add N N N) := by
    exact row_26.1.1.1.1.1.1.1.1.1.2
  -- chapter_113_line_18: GL tag expansion.
  have row_18 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_19)
  -- chapter_113_line_17: GL tag disintegration.
  have row_17 : (gl_implication11 add N) := by
    exact row_18.1.1.1.1
  -- chapter_113_line_16: GL tag expansion.
  have row_16 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_17)
  -- chapter_113_line_15: GL tag disintegration.
  have row_15 : (gl_implication18 N N N add) := by
    exact row_18.1.2
  -- chapter_113_line_14: GL tag expansion.
  have row_14 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_15)
  -- chapter_113_line_13: GL tag disintegration.
  have row_13 : (gl_implication9 N zero succ) := by
    exact row_26.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_113_line_12: GL tag expansion.
  have row_12 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_13)
  -- chapter_113_line_11: GL tag task formulation.
  have row_11 : (add a b zero) := by
    exact assumption_11
  -- chapter_113_line_10: GL tag recursion.
  have row_10 : (succ previous b) := by
    exact assumption_10
  -- chapter_113_line_9: GL tag implication.
  have row_9 : (N a) := by
    apply row_16
    exact row_11
  -- chapter_113_line_8: GL tag implication.
  have row_8 : (N previous) := by
    apply row_20
    exact row_10
  -- chapter_113_line_7: GL tag implication.
  have row_7 : (gl_existence1 N a previous add) := by
    apply row_14
    exact row_9
    exact row_8
  -- chapter_113_line_6: GL tag expansion.
  have row_6 : (¬ (∀ (x : α), ((N x) → (¬ (add a previous x))))) := by
    simpa only [gl_existence1] using (row_7)
  have exists_row_6 : ∃ (x : α), ((N x) ∧ (add a previous x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_6
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_6⟩ := exists_row_6
  -- chapter_113_line_5: GL tag disintegration.
  have row_5 : (add a previous x) := by
    exact witness_row_6.2
  -- chapter_113_line_4: GL tag disintegration.
  have row_4 : (N x) := by
    exact witness_row_6.1
  -- chapter_113_line_3: GL tag implication.
  have row_3 : (succ x zero) := by
    apply row_24
    exact row_8
    exact row_10
    exact row_5
    exact row_11
  -- chapter_113_line_2: GL tag implication.
  have row_2 : (¬ (succ x zero)) := by
    apply row_12
    exact row_4
  -- chapter_113_line_1: GL tag vacuous truth.
  have row_1 : (a = b) := by
    exact False.elim (row_2 row_3)
  exact row_1

theorem peano_source_057
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α), ((add a b zero) → (a = b))) := by
  intro a
  intro b
  intro premise_1
  have inductionMember : N b := by
    have typingRule := peano_source_057_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α), ((add a zero zero) → (a = zero))) := by
    intro a
    intro base_premise_1
    have zeroRule := peano_source_057_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α), ((add a induction_n zero) → (a = induction_n))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α), ((add a induction_m zero) → (a = induction_m))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro step_premise_1
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_057_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m induction_n step_premise_1 step_induction_assumption_1
  have inductionProperty : (∀ (a : α), ((add a b zero) → (a = b))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α), ((add a induction_value zero) → (a = induction_value))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a premise_1

private theorem peano_source_061_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (p : α)
    (assumption_1 : (N p))
    : (N p) := by
  -- chapter_119_line_1: GL tag task formulation.
  have row_1 : (N p) := by
    exact assumption_1
  exact row_1

private theorem peano_source_061_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (p : α)
    (assumption_2 : (p = zero))
    : (zero = p) := by
  -- chapter_120_line_2: GL tag recursion.
  have row_2 : (p = zero) := by
    exact assumption_2
  -- chapter_120_line_1: GL tag symmetry of equality.
  have row_1 : (zero = p) := by
    exact Eq.symm row_2
  exact row_1

private theorem peano_source_061_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (p : α)
    (previous : α)
    (assumption_7 : (¬ (gl_inSequence N p succ)))
    (assumption_6 : (succ previous p))
    : (zero = p) := by
  -- chapter_121_line_15: GL tag task formulation.
  have row_15 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_121_line_14: GL tag expansion.
  have row_14 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_15)
  -- chapter_121_line_13: GL tag disintegration.
  have row_13 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_14.1
  -- chapter_121_line_12: GL tag expansion.
  have row_12 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_13)
  -- chapter_121_line_11: GL tag disintegration.
  have row_11 : (gl_fXY succ N N) := by
    exact row_12.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_121_line_10: GL tag expansion.
  have row_10 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_11)
  -- chapter_121_line_9: GL tag disintegration.
  have row_9 : (gl_implication0 succ N) := by
    exact row_10.1.1.1
  -- chapter_121_line_8: GL tag expansion.
  have row_8 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_9)
  -- chapter_121_line_7: GL tag task formulation.
  have row_7 : (¬ (gl_inSequence N p succ)) := by
    exact assumption_7
  -- chapter_121_line_6: GL tag recursion.
  have row_6 : (succ previous p) := by
    exact assumption_6
  -- chapter_121_line_5: GL tag implication.
  have row_5 : (N previous) := by
    apply row_8
    exact row_6
  -- chapter_121_line_4: GL tag expansion.
  have row_4 : (gl_implication69 p succ N) := by
    simp only [gl_implication69]
    intro existence_witness_1 compact_premise compact_negated
    have unfolded_row_7 := row_7
    simp only [gl_inSequence] at unfolded_row_7
    apply unfolded_row_7
    intro positive_row_7
    exact positive_row_7 existence_witness_1 compact_negated compact_premise
  -- chapter_121_line_3: GL tag expansion.
  have row_3 : (∀ («x̃» : α), ((succ «x̃» p) → (¬ (N «x̃»)))) := by
    simpa only [gl_implication69] using (row_4)
  -- chapter_121_line_2: GL tag implication.
  have row_2 : (¬ (N previous)) := by
    apply row_3
    exact row_6
  -- chapter_121_line_1: GL tag vacuous truth.
  have row_1 : (zero = p) := by
    exact False.elim (row_2 row_5)
  exact row_1

theorem peano_source_061
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (p : α), ((N p) → ((¬ (gl_inSequence N p succ)) → (zero = p)))) := by
  intro p
  intro premise_1
  intro premise_2
  have inductionMember : N p := by
    have typingRule := peano_source_061_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule p premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : ((¬ (gl_inSequence N zero succ)) → (zero = zero)) := by
    intro base_premise_1
    have zeroRule := peano_source_061_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero rfl
  have inductionStep :
      ∀ induction_n, N induction_n → ((¬ (gl_inSequence N induction_n succ)) → (zero = induction_n)) → ∀ induction_m, succ induction_n induction_m → ((¬ (gl_inSequence N induction_m succ)) → (zero = induction_m)) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro step_premise_1
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_061_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_m induction_n step_premise_1 step_induction_assumption_1
  have inductionProperty : ((¬ (gl_inSequence N p succ)) → (zero = p)) := by
    exact relationalInduction
      (fun induction_value => ((¬ (gl_inSequence N induction_value succ)) → (zero = induction_value)))
      p
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty premise_2

private theorem peano_source_002_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (t : α)
    (z : α)
    (assumption_2 : (succ z t))
    : (N z) := by
  -- chapter_2_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_2_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_2_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_2_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_2_line_6: GL tag disintegration.
  have row_6 : (gl_fXY succ N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_2_line_5: GL tag expansion.
  have row_5 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_6)
  -- chapter_2_line_4: GL tag disintegration.
  have row_4 : (gl_implication0 succ N) := by
    exact row_5.1.1.1
  -- chapter_2_line_3: GL tag expansion.
  have row_3 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_4)
  -- chapter_2_line_2: GL tag task formulation.
  have row_2 : (succ z t) := by
    exact assumption_2
  -- chapter_2_line_1: GL tag implication.
  have row_1 : (N z) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_002_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (c : α)
    (t : α)
    (x : α)
    (y : α)
    (z : α)
    (assumption_34 : (add x t c))
    (assumption_33 : (succ x y))
    (assumption_32 : (succ z t))
    (assumption_31 : (z = zero))
    : (add y z c) := by
  -- chapter_3_line_58: GL tag task formulation.
  have row_58 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_3_line_57: GL tag expansion.
  have row_57 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_58)
  -- chapter_3_line_56: GL tag disintegration.
  have row_56 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_57.1
  -- chapter_3_line_55: GL tag expansion.
  have row_55 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_56)
  -- chapter_3_line_54: GL tag disintegration.
  have row_54 : (gl_implication21 N zero add) := by
    exact row_55.1.1.1.1.1.1.1.1.2
  -- chapter_3_line_53: GL tag expansion.
  have row_53 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_54)
  -- chapter_3_line_52: GL tag disintegration.
  have row_52 : (gl_fXY succ N N) := by
    exact row_55.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_3_line_51: GL tag expansion.
  have row_51 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_52)
  -- chapter_3_line_50: GL tag disintegration.
  have row_50 : (gl_implication7 N succ) := by
    exact row_51.2
  -- chapter_3_line_49: GL tag expansion.
  have row_49 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_50)
  -- chapter_3_line_48: GL tag disintegration.
  have row_48 : (gl_implication1 succ N) := by
    exact row_51.1.1.2
  -- chapter_3_line_47: GL tag expansion.
  have row_47 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_48)
  -- chapter_3_line_46: GL tag disintegration.
  have row_46 : (gl_implication0 succ N) := by
    exact row_51.1.1.1
  -- chapter_3_line_45: GL tag expansion.
  have row_45 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_46)
  -- chapter_3_line_44: GL tag disintegration.
  have row_44 : (gl_fXYZ add N N N) := by
    exact row_55.1.1.1.1.1.1.1.1.1.2
  -- chapter_3_line_43: GL tag expansion.
  have row_43 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_44)
  -- chapter_3_line_42: GL tag disintegration.
  have row_42 : (gl_implication13 add N) := by
    exact row_43.1.1.2
  -- chapter_3_line_41: GL tag expansion.
  have row_41 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_42)
  -- chapter_3_line_40: GL tag disintegration.
  have row_40 : (gl_implication12 add N) := by
    exact row_43.1.1.1.2
  -- chapter_3_line_39: GL tag expansion.
  have row_39 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_40)
  -- chapter_3_line_38: GL tag disintegration.
  have row_38 : (gl_implication11 add N) := by
    exact row_43.1.1.1.1
  -- chapter_3_line_37: GL tag expansion.
  have row_37 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_38)
  -- chapter_3_line_36: GL tag disintegration.
  have row_36 : (gl_implication18 N N N add) := by
    exact row_43.1.2
  -- chapter_3_line_35: GL tag expansion.
  have row_35 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_36)
  -- chapter_3_line_34: GL tag task formulation.
  have row_34 : (add x t c) := by
    exact assumption_34
  -- chapter_3_line_33: GL tag task formulation.
  have row_33 : (succ x y) := by
    exact assumption_33
  -- chapter_3_line_32: GL tag task formulation.
  have row_32 : (succ z t) := by
    exact assumption_32
  -- chapter_3_line_31: GL tag recursion.
  have row_31 : (z = zero) := by
    exact assumption_31
  -- chapter_3_line_30: GL tag implication grouping.
  have row_30 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_37
    have auxiliary_source_2 := row_39
    have auxiliary_source_3 := row_41
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_3_line_29: GL tag implication.
  have row_29 : (gl_and21 x N t N c N) := by
    apply row_30
    exact row_34
  -- chapter_3_line_28: GL tag implication grouping.
  have row_28 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_45
    have auxiliary_source_2 := row_47
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_3_line_27: GL tag expansion.
  have row_27 : (((N x) ∧ (N t)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_29)
  -- chapter_3_line_26: GL tag disintegration.
  have row_26 : (N x) := by
    exact row_27.1.1
  -- chapter_3_line_25: GL tag implication.
  have row_25 : (gl_and20 z N t N) := by
    apply row_28
    exact row_32
  -- chapter_3_line_24: GL tag expansion.
  have row_24 : ((N z) ∧ (N t)) := by
    simpa only [gl_and20] using (row_25)
  -- chapter_3_line_23: GL tag disintegration.
  have row_23 : (N z) := by
    exact row_24.1
  -- chapter_3_line_22: GL tag implication.
  have row_22 : (gl_and20 x N y N) := by
    apply row_28
    exact row_33
  -- chapter_3_line_21: GL tag expansion.
  have row_21 : ((N x) ∧ (N y)) := by
    simpa only [gl_and20] using (row_22)
  -- chapter_3_line_20: GL tag disintegration.
  have row_20 : (N y) := by
    exact row_21.2
  -- chapter_3_line_19: GL tag implication.
  have row_19 : (gl_existence1 N y z add) := by
    apply row_35
    exact row_20
    exact row_23
  -- chapter_3_line_18: GL tag expansion.
  have row_18 : (¬ (∀ (d : α), ((N d) → (¬ (add y z d))))) := by
    simpa only [gl_existence1] using (row_19)
  have exists_row_18 : ∃ (d : α), ((N d) ∧ (add y z d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_18
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_18⟩ := exists_row_18
  -- chapter_3_line_17: GL tag disintegration.
  have row_17 : (add y z d) := by
    exact witness_row_18.2
  -- chapter_3_line_16: GL tag equality1.
  have row_16 : (add y zero d) := by
    have equality_source := row_17
    have equality_step_1 := row_31
    revert equality_source
    revert equality_step_1
    generalize z = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_3_line_15: GL tag implication.
  have row_15 : (y = d) := by
    apply row_53
    exact row_20
    exact row_16
  -- chapter_3_line_14: GL tag symmetry of equality.
  have row_14 : (d = y) := by
    exact Eq.symm row_15
  -- chapter_3_line_13: GL tag equality1.
  have row_13 : (add y zero y) := by
    have equality_source := row_16
    have equality_step_1 := row_14
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_3_line_12: GL tag implication.
  have row_12 : (gl_existence1 N x z add) := by
    apply row_35
    exact row_26
    exact row_23
  -- chapter_3_line_11: GL tag expansion.
  have row_11 : (¬ (∀ (u : α), ((N u) → (¬ (add x z u))))) := by
    simpa only [gl_existence1] using (row_12)
  have exists_row_11 : ∃ (u : α), ((N u) ∧ (add x z u)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_11
      intro u counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u, witness_row_11⟩ := exists_row_11
  -- chapter_3_line_10: GL tag disintegration.
  have row_10 : (add x z u) := by
    exact witness_row_11.2
  -- chapter_3_line_9: GL tag disintegration.
  have row_9 : (N u) := by
    exact witness_row_11.1
  -- chapter_3_line_8: GL tag equality1.
  have row_8 : (add x zero u) := by
    have equality_source := row_10
    have equality_step_1 := row_31
    revert equality_source
    revert equality_step_1
    generalize z = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_3_line_7: GL tag implication.
  have row_7 : (x = u) := by
    apply row_53
    exact row_26
    exact row_8
  -- chapter_3_line_6: GL tag equality1.
  have row_6 : (succ u y) := by
    have equality_source := row_33
    have equality_step_1 := row_7
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize u = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_3_line_5: GL tag theorem.
  have row_5 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_3_line_4: GL tag implication.
  have row_4 : (succ u c) := by
    apply row_5
    exact row_34
    exact row_10
    exact row_32
  -- chapter_3_line_3: GL tag implication.
  have row_3 : (y = c) := by
    apply row_49
    exact row_9
    exact row_6
    exact row_4
  -- chapter_3_line_2: GL tag symmetry of equality.
  have row_2 : (zero = z) := by
    exact Eq.symm row_31
  -- chapter_3_line_1: GL tag equality1.
  have row_1 : (add y z c) := by
    have equality_source := row_13
    have equality_step_1 := row_3
    have equality_step_2 := row_2
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize c = equality_name_2
    generalize zero = equality_name_3
    generalize z = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_002_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (c : α)
    (previous : α)
    (t : α)
    (x : α)
    (y : α)
    (z : α)
    (assumption_17 : (add x t c))
    (assumption_16 : (succ x y))
    (assumption_15 : (succ z t))
    (assumption_14 : (∀ («ỹ» : α) («c̃» : α), ((add x «ỹ» «c̃») → ((succ x y) → ((succ previous «ỹ») → (add y previous «c̃»))))))
    (assumption_13 : (succ previous z))
    : (add y z c) := by
  -- chapter_4_line_37: GL tag task formulation.
  have row_37 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_4_line_36: GL tag expansion.
  have row_36 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_37)
  -- chapter_4_line_35: GL tag disintegration.
  have row_35 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_36.1
  -- chapter_4_line_34: GL tag expansion.
  have row_34 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_35)
  -- chapter_4_line_33: GL tag disintegration.
  have row_33 : (gl_fXY succ N N) := by
    exact row_34.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_4_line_32: GL tag expansion.
  have row_32 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_33)
  -- chapter_4_line_31: GL tag disintegration.
  have row_31 : (gl_implication1 succ N) := by
    exact row_32.1.1.2
  -- chapter_4_line_30: GL tag expansion.
  have row_30 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_31)
  -- chapter_4_line_29: GL tag disintegration.
  have row_29 : (gl_fXYZ add N N N) := by
    exact row_34.1.1.1.1.1.1.1.1.1.2
  -- chapter_4_line_28: GL tag expansion.
  have row_28 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_29)
  -- chapter_4_line_27: GL tag disintegration.
  have row_27 : (gl_implication13 add N) := by
    exact row_28.1.1.2
  -- chapter_4_line_26: GL tag expansion.
  have row_26 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_27)
  -- chapter_4_line_25: GL tag disintegration.
  have row_25 : (gl_implication12 add N) := by
    exact row_28.1.1.1.2
  -- chapter_4_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_25)
  -- chapter_4_line_23: GL tag disintegration.
  have row_23 : (gl_implication11 add N) := by
    exact row_28.1.1.1.1
  -- chapter_4_line_22: GL tag expansion.
  have row_22 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_23)
  -- chapter_4_line_21: GL tag disintegration.
  have row_21 : (gl_implication18 N N N add) := by
    exact row_28.1.2
  -- chapter_4_line_20: GL tag expansion.
  have row_20 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_21)
  -- chapter_4_line_19: GL tag disintegration.
  have row_19 : (gl_implication23 N succ add) := by
    exact row_34.1.1.1.1.1.1.2
  -- chapter_4_line_18: GL tag expansion.
  have row_18 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_19)
  -- chapter_4_line_17: GL tag task formulation.
  have row_17 : (add x t c) := by
    exact assumption_17
  -- chapter_4_line_16: GL tag task formulation.
  have row_16 : (succ x y) := by
    exact assumption_16
  -- chapter_4_line_15: GL tag task formulation.
  have row_15 : (succ z t) := by
    exact assumption_15
  -- chapter_4_line_14: GL tag recursion.
  have row_14 : (∀ («ỹ» : α) («c̃» : α), ((add x «ỹ» «c̃») → ((succ x y) → ((succ previous «ỹ») → (add y previous «c̃»))))) := by
    exact assumption_14
  -- chapter_4_line_13: GL tag recursion.
  have row_13 : (succ previous z) := by
    exact assumption_13
  -- chapter_4_line_12: GL tag implication.
  have row_12 : (N z) := by
    apply row_30
    exact row_13
  -- chapter_4_line_11: GL tag implication grouping.
  have row_11 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_22
    have auxiliary_source_2 := row_24
    have auxiliary_source_3 := row_26
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_4_line_10: GL tag implication.
  have row_10 : (gl_and21 x N t N c N) := by
    apply row_11
    exact row_17
  -- chapter_4_line_9: GL tag expansion.
  have row_9 : (((N x) ∧ (N t)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_10)
  -- chapter_4_line_8: GL tag disintegration.
  have row_8 : (N x) := by
    exact row_9.1.1
  -- chapter_4_line_7: GL tag implication.
  have row_7 : (gl_existence1 N x z add) := by
    apply row_20
    exact row_8
    exact row_12
  -- chapter_4_line_6: GL tag expansion.
  have row_6 : (¬ (∀ (u : α), ((N u) → (¬ (add x z u))))) := by
    simpa only [gl_existence1] using (row_7)
  have exists_row_6 : ∃ (u : α), ((N u) ∧ (add x z u)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_6
      intro u counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u, witness_row_6⟩ := exists_row_6
  -- chapter_4_line_5: GL tag disintegration.
  have row_5 : (add x z u) := by
    exact witness_row_6.2
  -- chapter_4_line_4: GL tag implication.
  have row_4 : (add y previous u) := by
    apply row_14
    exact row_5
    exact row_16
    exact row_13
  -- chapter_4_line_3: GL tag implication.
  have row_3 : (succ u c) := by
    apply row_18
    exact row_12
    exact row_15
    exact row_5
    exact row_17
  -- chapter_4_line_2: GL tag theorem.
  have row_2 := peano_source_001 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_4_line_1: GL tag implication.
  have row_1 : (add y z c) := by
    apply row_2
    exact row_4
    exact row_13
    exact row_3
  exact row_1

theorem peano_source_002
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (t : α) (c : α), ((add x t c) → (∀ (y : α), ((succ x y) → (∀ (z : α), ((succ z t) → (add y z c))))))) := by
  intro x
  intro t
  intro c
  intro premise_1
  intro y
  intro premise_2
  intro z
  intro premise_3
  have inductionMember : N z := by
    have typingRule := peano_source_002_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule t z premise_3
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (x : α) (t : α) (c : α), ((add x t c) → (∀ (y : α), ((succ x y) → ((succ zero t) → (add y zero c)))))) := by
    intro x
    intro t
    intro c
    intro base_premise_1
    intro y
    intro base_premise_2
    intro base_premise_3
    have zeroRule := peano_source_002_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule c t x y zero base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (x : α) (t : α) (c : α), ((add x t c) → (∀ (y : α), ((succ x y) → ((succ induction_n t) → (add y induction_n c)))))) → ∀ induction_m, succ induction_n induction_m → (∀ (x : α) (t : α) (c : α), ((add x t c) → (∀ (y : α), ((succ x y) → ((succ induction_m t) → (add y induction_m c)))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro x
    intro t
    intro c
    intro step_premise_1
    intro y
    intro step_premise_2
    intro step_premise_3
    have step_induction_assumption_1 :
        (∀ («ỹ» : α) («c̃» : α), ((add x «ỹ» «c̃») → ((succ x y) → ((succ induction_n «ỹ») → (add y induction_n «c̃»))))) := by
      intro «ỹ»
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      intro step_induction_assumption_1_premise_2
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_002_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule c induction_n t x y induction_m step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (x : α) (t : α) (c : α), ((add x t c) → (∀ (y : α), ((succ x y) → ((succ z t) → (add y z c)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (x : α) (t : α) (c : α), ((add x t c) → (∀ (y : α), ((succ x y) → ((succ induction_value t) → (add y induction_value c)))))))
      z
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty x t c premise_1 y premise_2 premise_3

private theorem peano_source_003_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (d : α)
    (e : α)
    (assumption_2 : (add b d e))
    : (N d) := by
  -- chapter_5_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_5_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_5_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_5_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_5_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_5_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_5_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_5_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_5_line_2: GL tag task formulation.
  have row_2 : (add b d e) := by
    exact assumption_2
  -- chapter_5_line_1: GL tag implication.
  have row_1 : (N d) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_003_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (assumption_14 : (add c d c₁))
    (assumption_13 : (add a b c))
    (assumption_12 : (add b d e))
    (assumption_11 : (d = zero))
    : (add a e c₁) := by
  -- chapter_6_line_28: GL tag task formulation.
  have row_28 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_6_line_27: GL tag expansion.
  have row_27 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_28)
  -- chapter_6_line_26: GL tag disintegration.
  have row_26 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_27.1
  -- chapter_6_line_25: GL tag expansion.
  have row_25 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_26)
  -- chapter_6_line_24: GL tag disintegration.
  have row_24 : (gl_fXYZ add N N N) := by
    exact row_25.1.1.1.1.1.1.1.1.1.2
  -- chapter_6_line_23: GL tag expansion.
  have row_23 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_24)
  -- chapter_6_line_22: GL tag disintegration.
  have row_22 : (gl_implication13 add N) := by
    exact row_23.1.1.2
  -- chapter_6_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_22)
  -- chapter_6_line_20: GL tag disintegration.
  have row_20 : (gl_implication12 add N) := by
    exact row_23.1.1.1.2
  -- chapter_6_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_20)
  -- chapter_6_line_18: GL tag disintegration.
  have row_18 : (gl_implication11 add N) := by
    exact row_23.1.1.1.1
  -- chapter_6_line_17: GL tag expansion.
  have row_17 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_18)
  -- chapter_6_line_16: GL tag disintegration.
  have row_16 : (gl_implication21 N zero add) := by
    exact row_25.1.1.1.1.1.1.1.1.2
  -- chapter_6_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_16)
  -- chapter_6_line_14: GL tag task formulation.
  have row_14 : (add c d c₁) := by
    exact assumption_14
  -- chapter_6_line_13: GL tag task formulation.
  have row_13 : (add a b c) := by
    exact assumption_13
  -- chapter_6_line_12: GL tag task formulation.
  have row_12 : (add b d e) := by
    exact assumption_12
  -- chapter_6_line_11: GL tag recursion.
  have row_11 : (d = zero) := by
    exact assumption_11
  -- chapter_6_line_10: GL tag equality1.
  have row_10 : (add b zero e) := by
    have equality_source := row_12
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_6_line_9: GL tag equality1.
  have row_9 : (add c zero c₁) := by
    have equality_source := row_14
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_6_line_8: GL tag implication grouping.
  have row_8 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_17
    have auxiliary_source_2 := row_19
    have auxiliary_source_3 := row_21
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_6_line_7: GL tag implication.
  have row_7 : (gl_and21 a N b N c N) := by
    apply row_8
    exact row_13
  -- chapter_6_line_6: GL tag expansion.
  have row_6 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_7)
  -- chapter_6_line_5: GL tag disintegration.
  have row_5 : (N c) := by
    exact row_6.2
  -- chapter_6_line_4: GL tag disintegration.
  have row_4 : (N b) := by
    exact row_6.1.2
  -- chapter_6_line_3: GL tag implication.
  have row_3 : (c = c₁) := by
    apply row_15
    exact row_5
    exact row_9
  -- chapter_6_line_2: GL tag implication.
  have row_2 : (b = e) := by
    apply row_15
    exact row_4
    exact row_10
  -- chapter_6_line_1: GL tag equality1.
  have row_1 : (add a e c₁) := by
    have equality_source := row_13
    have equality_step_1 := row_2
    have equality_step_2 := row_3
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize b = equality_name_1
    generalize e = equality_name_2
    generalize c = equality_name_3
    generalize c₁ = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_003_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (previous : α)
    (assumption_23 : (add c d c₁))
    (assumption_22 : (add a b c))
    (assumption_21 : (add b d e))
    (assumption_20 : (∀ («d̃» : α), ((add c previous «d̃») → ((add a b c) → (∀ («c̃» : α), ((add b previous «c̃») → (add a «c̃» «d̃»)))))))
    (assumption_19 : (succ previous d))
    : (add a e c₁) := by
  -- chapter_7_line_41: GL tag task formulation.
  have row_41 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_7_line_40: GL tag expansion.
  have row_40 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_41)
  -- chapter_7_line_39: GL tag disintegration.
  have row_39 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_40.1
  -- chapter_7_line_38: GL tag expansion.
  have row_38 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_39)
  -- chapter_7_line_37: GL tag disintegration.
  have row_37 : (gl_fXY succ N N) := by
    exact row_38.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_7_line_36: GL tag expansion.
  have row_36 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_37)
  -- chapter_7_line_35: GL tag disintegration.
  have row_35 : (gl_implication0 succ N) := by
    exact row_36.1.1.1
  -- chapter_7_line_34: GL tag expansion.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_35)
  -- chapter_7_line_33: GL tag disintegration.
  have row_33 : (gl_fXYZ add N N N) := by
    exact row_38.1.1.1.1.1.1.1.1.1.2
  -- chapter_7_line_32: GL tag expansion.
  have row_32 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_33)
  -- chapter_7_line_31: GL tag disintegration.
  have row_31 : (gl_implication13 add N) := by
    exact row_32.1.1.2
  -- chapter_7_line_30: GL tag expansion.
  have row_30 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_31)
  -- chapter_7_line_29: GL tag disintegration.
  have row_29 : (gl_implication12 add N) := by
    exact row_32.1.1.1.2
  -- chapter_7_line_28: GL tag expansion.
  have row_28 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_29)
  -- chapter_7_line_27: GL tag disintegration.
  have row_27 : (gl_implication11 add N) := by
    exact row_32.1.1.1.1
  -- chapter_7_line_26: GL tag expansion.
  have row_26 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_27)
  -- chapter_7_line_25: GL tag disintegration.
  have row_25 : (gl_implication18 N N N add) := by
    exact row_32.1.2
  -- chapter_7_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_25)
  -- chapter_7_line_23: GL tag task formulation.
  have row_23 : (add c d c₁) := by
    exact assumption_23
  -- chapter_7_line_22: GL tag task formulation.
  have row_22 : (add a b c) := by
    exact assumption_22
  -- chapter_7_line_21: GL tag task formulation.
  have row_21 : (add b d e) := by
    exact assumption_21
  -- chapter_7_line_20: GL tag recursion.
  have row_20 : (∀ («d̃» : α), ((add c previous «d̃») → ((add a b c) → (∀ («c̃» : α), ((add b previous «c̃») → (add a «c̃» «d̃»)))))) := by
    exact assumption_20
  -- chapter_7_line_19: GL tag recursion.
  have row_19 : (succ previous d) := by
    exact assumption_19
  -- chapter_7_line_18: GL tag implication grouping.
  have row_18 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_26
    have auxiliary_source_2 := row_28
    have auxiliary_source_3 := row_30
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_7_line_17: GL tag implication.
  have row_17 : (gl_and21 a N b N c N) := by
    apply row_18
    exact row_22
  -- chapter_7_line_16: GL tag implication.
  have row_16 : (N previous) := by
    apply row_34
    exact row_19
  -- chapter_7_line_15: GL tag expansion.
  have row_15 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_17)
  -- chapter_7_line_14: GL tag disintegration.
  have row_14 : (N c) := by
    exact row_15.2
  -- chapter_7_line_13: GL tag disintegration.
  have row_13 : (N b) := by
    exact row_15.1.2
  -- chapter_7_line_12: GL tag implication.
  have row_12 : (gl_existence1 N c previous add) := by
    apply row_24
    exact row_14
    exact row_16
  -- chapter_7_line_11: GL tag expansion.
  have row_11 : (¬ (∀ (y : α), ((N y) → (¬ (add c previous y))))) := by
    simpa only [gl_existence1] using (row_12)
  have exists_row_11 : ∃ (y : α), ((N y) ∧ (add c previous y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_11
      intro y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨y, witness_row_11⟩ := exists_row_11
  -- chapter_7_line_10: GL tag disintegration.
  have row_10 : (add c previous y) := by
    exact witness_row_11.2
  -- chapter_7_line_9: GL tag implication.
  have row_9 : (gl_existence1 N b previous add) := by
    apply row_24
    exact row_13
    exact row_16
  -- chapter_7_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (x : α), ((N x) → (¬ (add b previous x))))) := by
    simpa only [gl_existence1] using (row_9)
  have exists_row_8 : ∃ (x : α), ((N x) ∧ (add b previous x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_8⟩ := exists_row_8
  -- chapter_7_line_7: GL tag disintegration.
  have row_7 : (add b previous x) := by
    exact witness_row_8.2
  -- chapter_7_line_6: GL tag implication.
  have row_6 : (add a x y) := by
    apply row_20
    exact row_10
    exact row_22
    exact row_7
  -- chapter_7_line_5: GL tag theorem.
  have row_5 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_7_line_4: GL tag implication.
  have row_4 : (succ x e) := by
    apply row_5
    exact row_21
    exact row_7
    exact row_19
  -- chapter_7_line_3: GL tag implication.
  have row_3 : (succ y c₁) := by
    apply row_5
    exact row_23
    exact row_10
    exact row_19
  -- chapter_7_line_2: GL tag theorem.
  have row_2 := peano_source_001 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_7_line_1: GL tag implication.
  have row_1 : (add a e c₁) := by
    apply row_2
    exact row_6
    exact row_4
    exact row_3
  exact row_1

theorem peano_source_003
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (c : α) (d : α) (c₁ : α), ((add c d c₁) → (∀ (a : α) (b : α), ((add a b c) → (∀ (e : α), ((add b d e) → (add a e c₁))))))) := by
  intro c
  intro d
  intro c₁
  intro premise_1
  intro a
  intro b
  intro premise_2
  intro e
  intro premise_3
  have inductionMember : N d := by
    have typingRule := peano_source_003_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b d e premise_3
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (c : α) (c₁ : α), ((add c zero c₁) → (∀ (a : α) (b : α), ((add a b c) → (∀ (e : α), ((add b zero e) → (add a e c₁))))))) := by
    intro c
    intro c₁
    intro base_premise_1
    intro a
    intro b
    intro base_premise_2
    intro e
    intro base_premise_3
    have zeroRule := peano_source_003_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a b c c₁ zero e base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (c : α) (c₁ : α), ((add c induction_n c₁) → (∀ (a : α) (b : α), ((add a b c) → (∀ (e : α), ((add b induction_n e) → (add a e c₁))))))) → ∀ induction_m, succ induction_n induction_m → (∀ (c : α) (c₁ : α), ((add c induction_m c₁) → (∀ (a : α) (b : α), ((add a b c) → (∀ (e : α), ((add b induction_m e) → (add a e c₁))))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro c
    intro c₁
    intro step_premise_1
    intro a
    intro b
    intro step_premise_2
    intro e
    intro step_premise_3
    have step_induction_assumption_1 :
        (∀ («d̃» : α), ((add c induction_n «d̃») → ((add a b c) → (∀ («c̃» : α), ((add b induction_n «c̃») → (add a «c̃» «d̃»)))))) := by
      intro «d̃»
      intro step_induction_assumption_1_premise_1
      intro step_induction_assumption_1_premise_2
      intro «c̃»
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_003_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a b c c₁ induction_m e induction_n step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (c : α) (c₁ : α), ((add c d c₁) → (∀ (a : α) (b : α), ((add a b c) → (∀ (e : α), ((add b d e) → (add a e c₁))))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (c : α) (c₁ : α), ((add c induction_value c₁) → (∀ (a : α) (b : α), ((add a b c) → (∀ (e : α), ((add b induction_value e) → (add a e c₁))))))))
      d
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty c c₁ premise_1 a b premise_2 e premise_3

private theorem peano_source_005_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (t : α)
    (z : α)
    (assumption_2 : (succ z t))
    : (N z) := by
  -- chapter_11_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_11_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_11_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_11_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_11_line_6: GL tag disintegration.
  have row_6 : (gl_fXY succ N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_11_line_5: GL tag expansion.
  have row_5 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_6)
  -- chapter_11_line_4: GL tag disintegration.
  have row_4 : (gl_implication0 succ N) := by
    exact row_5.1.1.1
  -- chapter_11_line_3: GL tag expansion.
  have row_3 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_4)
  -- chapter_11_line_2: GL tag task formulation.
  have row_2 : (succ z t) := by
    exact assumption_2
  -- chapter_11_line_1: GL tag implication.
  have row_1 : (N z) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_005_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (c : α)
    (t : α)
    (x : α)
    (y : α)
    (z : α)
    (assumption_22 : (add y z c))
    (assumption_21 : (succ x y))
    (assumption_20 : (succ z t))
    (assumption_19 : (z = zero))
    : (add x t c) := by
  -- chapter_12_line_46: GL tag task formulation.
  have row_46 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_12_line_45: GL tag expansion.
  have row_45 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_46)
  -- chapter_12_line_44: GL tag disintegration.
  have row_44 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_45.1
  -- chapter_12_line_43: GL tag expansion.
  have row_43 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_44)
  -- chapter_12_line_42: GL tag disintegration.
  have row_42 : (gl_fXY succ N N) := by
    exact row_43.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_12_line_41: GL tag expansion.
  have row_41 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_42)
  -- chapter_12_line_40: GL tag disintegration.
  have row_40 : (gl_implication1 succ N) := by
    exact row_41.1.1.2
  -- chapter_12_line_39: GL tag expansion.
  have row_39 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_40)
  -- chapter_12_line_38: GL tag disintegration.
  have row_38 : (gl_implication0 succ N) := by
    exact row_41.1.1.1
  -- chapter_12_line_37: GL tag expansion.
  have row_37 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_38)
  -- chapter_12_line_36: GL tag disintegration.
  have row_36 : (gl_fXYZ add N N N) := by
    exact row_43.1.1.1.1.1.1.1.1.1.2
  -- chapter_12_line_35: GL tag expansion.
  have row_35 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_36)
  -- chapter_12_line_34: GL tag disintegration.
  have row_34 : (gl_implication13 add N) := by
    exact row_35.1.1.2
  -- chapter_12_line_33: GL tag expansion.
  have row_33 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_34)
  -- chapter_12_line_32: GL tag disintegration.
  have row_32 : (gl_implication12 add N) := by
    exact row_35.1.1.1.2
  -- chapter_12_line_31: GL tag expansion.
  have row_31 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_32)
  -- chapter_12_line_30: GL tag disintegration.
  have row_30 : (gl_implication11 add N) := by
    exact row_35.1.1.1.1
  -- chapter_12_line_29: GL tag expansion.
  have row_29 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_30)
  -- chapter_12_line_28: GL tag disintegration.
  have row_28 : (gl_implication18 N N N add) := by
    exact row_35.1.2
  -- chapter_12_line_27: GL tag expansion.
  have row_27 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_28)
  -- chapter_12_line_26: GL tag disintegration.
  have row_26 : (gl_implication21 N zero add) := by
    exact row_43.1.1.1.1.1.1.1.1.2
  -- chapter_12_line_25: GL tag expansion.
  have row_25 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_26)
  -- chapter_12_line_24: GL tag disintegration.
  have row_24 : (gl_implication24 N succ add) := by
    exact row_43.1.1.1.1.1.2
  -- chapter_12_line_23: GL tag expansion.
  have row_23 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_24)
  -- chapter_12_line_22: GL tag task formulation.
  have row_22 : (add y z c) := by
    exact assumption_22
  -- chapter_12_line_21: GL tag task formulation.
  have row_21 : (succ x y) := by
    exact assumption_21
  -- chapter_12_line_20: GL tag task formulation.
  have row_20 : (succ z t) := by
    exact assumption_20
  -- chapter_12_line_19: GL tag recursion.
  have row_19 : (z = zero) := by
    exact assumption_19
  -- chapter_12_line_18: GL tag implication grouping.
  have row_18 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_29
    have auxiliary_source_2 := row_31
    have auxiliary_source_3 := row_33
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_12_line_17: GL tag implication.
  have row_17 : (gl_and21 y N z N c N) := by
    apply row_18
    exact row_22
  -- chapter_12_line_16: GL tag implication grouping.
  have row_16 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_37
    have auxiliary_source_2 := row_39
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_12_line_15: GL tag implication.
  have row_15 : (gl_and20 x N y N) := by
    apply row_16
    exact row_21
  -- chapter_12_line_14: GL tag expansion.
  have row_14 : ((N x) ∧ (N y)) := by
    simpa only [gl_and20] using (row_15)
  -- chapter_12_line_13: GL tag disintegration.
  have row_13 : (N x) := by
    exact row_14.1
  -- chapter_12_line_12: GL tag expansion.
  have row_12 : (((N y) ∧ (N z)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_17)
  -- chapter_12_line_11: GL tag disintegration.
  have row_11 : (N z) := by
    exact row_12.1.2
  -- chapter_12_line_10: GL tag disintegration.
  have row_10 : (N y) := by
    exact row_12.1.1
  -- chapter_12_line_9: GL tag implication.
  have row_9 : (gl_existence1 N x z add) := by
    apply row_27
    exact row_13
    exact row_11
  -- chapter_12_line_8: GL tag equality1.
  have row_8 : (add y zero c) := by
    have equality_source := row_22
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize z = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_12_line_7: GL tag implication.
  have row_7 : (y = c) := by
    apply row_25
    exact row_10
    exact row_8
  -- chapter_12_line_6: GL tag expansion.
  have row_6 : (¬ (∀ (u : α), ((N u) → (¬ (add x z u))))) := by
    simpa only [gl_existence1] using (row_9)
  have exists_row_6 : ∃ (u : α), ((N u) ∧ (add x z u)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_6
      intro u counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u, witness_row_6⟩ := exists_row_6
  -- chapter_12_line_5: GL tag disintegration.
  have row_5 : (add x z u) := by
    exact witness_row_6.2
  -- chapter_12_line_4: GL tag equality1.
  have row_4 : (add x zero u) := by
    have equality_source := row_5
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize z = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_12_line_3: GL tag implication.
  have row_3 : (x = u) := by
    apply row_25
    exact row_13
    exact row_4
  -- chapter_12_line_2: GL tag equality1.
  have row_2 : (succ u c) := by
    have equality_source := row_21
    have equality_step_1 := row_3
    have equality_step_2 := row_7
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize u = equality_name_2
    generalize y = equality_name_3
    generalize c = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_12_line_1: GL tag implication.
  have row_1 : (add x t c) := by
    apply row_23
    exact row_11
    exact row_20
    exact row_5
    exact row_2
  exact row_1

private theorem peano_source_005_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (c : α)
    (previous : α)
    (t : α)
    (x : α)
    (y : α)
    (z : α)
    (assumption_18 : (add y z c))
    (assumption_17 : (succ x y))
    (assumption_16 : (succ z t))
    (assumption_15 : (∀ («c̃» : α), ((add y previous «c̃») → ((succ x y) → (∀ («ỹ» : α), ((succ previous «ỹ») → (add x «ỹ» «c̃»)))))))
    (assumption_14 : (succ previous z))
    : (add x t c) := by
  -- chapter_13_line_36: GL tag task formulation.
  have row_36 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_13_line_35: GL tag expansion.
  have row_35 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_36)
  -- chapter_13_line_34: GL tag disintegration.
  have row_34 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_35.1
  -- chapter_13_line_33: GL tag expansion.
  have row_33 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_34)
  -- chapter_13_line_32: GL tag disintegration.
  have row_32 : (gl_fXY succ N N) := by
    exact row_33.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_13_line_31: GL tag expansion.
  have row_31 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_32)
  -- chapter_13_line_30: GL tag disintegration.
  have row_30 : (gl_implication0 succ N) := by
    exact row_31.1.1.1
  -- chapter_13_line_29: GL tag expansion.
  have row_29 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_30)
  -- chapter_13_line_28: GL tag disintegration.
  have row_28 : (gl_fXYZ add N N N) := by
    exact row_33.1.1.1.1.1.1.1.1.1.2
  -- chapter_13_line_27: GL tag expansion.
  have row_27 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_28)
  -- chapter_13_line_26: GL tag disintegration.
  have row_26 : (gl_implication13 add N) := by
    exact row_27.1.1.2
  -- chapter_13_line_25: GL tag expansion.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_26)
  -- chapter_13_line_24: GL tag disintegration.
  have row_24 : (gl_implication12 add N) := by
    exact row_27.1.1.1.2
  -- chapter_13_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_24)
  -- chapter_13_line_22: GL tag disintegration.
  have row_22 : (gl_implication11 add N) := by
    exact row_27.1.1.1.1
  -- chapter_13_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_22)
  -- chapter_13_line_20: GL tag disintegration.
  have row_20 : (gl_implication18 N N N add) := by
    exact row_27.1.2
  -- chapter_13_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_20)
  -- chapter_13_line_18: GL tag task formulation.
  have row_18 : (add y z c) := by
    exact assumption_18
  -- chapter_13_line_17: GL tag task formulation.
  have row_17 : (succ x y) := by
    exact assumption_17
  -- chapter_13_line_16: GL tag task formulation.
  have row_16 : (succ z t) := by
    exact assumption_16
  -- chapter_13_line_15: GL tag recursion.
  have row_15 : (∀ («c̃» : α), ((add y previous «c̃») → ((succ x y) → (∀ («ỹ» : α), ((succ previous «ỹ») → (add x «ỹ» «c̃»)))))) := by
    exact assumption_15
  -- chapter_13_line_14: GL tag recursion.
  have row_14 : (succ previous z) := by
    exact assumption_14
  -- chapter_13_line_13: GL tag implication grouping.
  have row_13 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_21
    have auxiliary_source_2 := row_23
    have auxiliary_source_3 := row_25
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_13_line_12: GL tag implication.
  have row_12 : (gl_and21 y N z N c N) := by
    apply row_13
    exact row_18
  -- chapter_13_line_11: GL tag implication.
  have row_11 : (N previous) := by
    apply row_29
    exact row_14
  -- chapter_13_line_10: GL tag expansion.
  have row_10 : (((N y) ∧ (N z)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_12)
  -- chapter_13_line_9: GL tag disintegration.
  have row_9 : (N y) := by
    exact row_10.1.1
  -- chapter_13_line_8: GL tag implication.
  have row_8 : (gl_existence1 N y previous add) := by
    apply row_19
    exact row_9
    exact row_11
  -- chapter_13_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (u : α), ((N u) → (¬ (add y previous u))))) := by
    simpa only [gl_existence1] using (row_8)
  have exists_row_7 : ∃ (u : α), ((N u) ∧ (add y previous u)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro u counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u, witness_row_7⟩ := exists_row_7
  -- chapter_13_line_6: GL tag disintegration.
  have row_6 : (add y previous u) := by
    exact witness_row_7.2
  -- chapter_13_line_5: GL tag implication.
  have row_5 : (add x z u) := by
    apply row_15
    exact row_6
    exact row_17
    exact row_14
  -- chapter_13_line_4: GL tag theorem.
  have row_4 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_13_line_3: GL tag implication.
  have row_3 : (succ u c) := by
    apply row_4
    exact row_18
    exact row_6
    exact row_14
  -- chapter_13_line_2: GL tag theorem.
  have row_2 := peano_source_001 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_13_line_1: GL tag implication.
  have row_1 : (add x t c) := by
    apply row_2
    exact row_5
    exact row_16
    exact row_3
  exact row_1

theorem peano_source_005
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (y : α) (z : α) (c : α), ((add y z c) → (∀ (x : α), ((succ x y) → (∀ (t : α), ((succ z t) → (add x t c))))))) := by
  intro y
  intro z
  intro c
  intro premise_1
  intro x
  intro premise_2
  intro t
  intro premise_3
  have inductionMember : N z := by
    have typingRule := peano_source_005_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule t z premise_3
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (y : α) (c : α), ((add y zero c) → (∀ (x : α), ((succ x y) → (∀ (t : α), ((succ zero t) → (add x t c))))))) := by
    intro y
    intro c
    intro base_premise_1
    intro x
    intro base_premise_2
    intro t
    intro base_premise_3
    have zeroRule := peano_source_005_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule c t x y zero base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (y : α) (c : α), ((add y induction_n c) → (∀ (x : α), ((succ x y) → (∀ (t : α), ((succ induction_n t) → (add x t c))))))) → ∀ induction_m, succ induction_n induction_m → (∀ (y : α) (c : α), ((add y induction_m c) → (∀ (x : α), ((succ x y) → (∀ (t : α), ((succ induction_m t) → (add x t c))))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro y
    intro c
    intro step_premise_1
    intro x
    intro step_premise_2
    intro t
    intro step_premise_3
    have step_induction_assumption_1 :
        (∀ («c̃» : α), ((add y induction_n «c̃») → ((succ x y) → (∀ («ỹ» : α), ((succ induction_n «ỹ») → (add x «ỹ» «c̃»)))))) := by
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      intro step_induction_assumption_1_premise_2
      intro «ỹ»
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_005_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule c induction_n t x y induction_m step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (y : α) (c : α), ((add y z c) → (∀ (x : α), ((succ x y) → (∀ (t : α), ((succ z t) → (add x t c))))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α) (c : α), ((add y induction_value c) → (∀ (x : α), ((succ x y) → (∀ (t : α), ((succ induction_value t) → (add x t c))))))))
      z
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y c premise_1 x premise_2 t premise_3

theorem peano_source_008
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (gl_or2 c zero b))) := by
  intro a
  intro b
  intro c
  intro premise_1
  have or_parent_1 := peano_source_006 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  have or_parent_2 := peano_source_007 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_16_line_1: GL tag or theorem.
  have row_1 : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (gl_or2 c zero b))) := by
    classical
    intro a
    intro b
    intro c
    intro or_parent_premise_1
    simp only [gl_or2]
    by_cases or_case_1 : (c = zero)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 a b c or_parent_premise_1 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_009
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (gl_or2 c zero b))) := by
  intro a
  intro b
  intro c
  intro premise_1
  have or_parent_1 := peano_source_006 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  have or_parent_2 := peano_source_007 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_17_line_1: GL tag or theorem.
  have row_1 : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (gl_or2 c zero b))) := by
    classical
    intro a
    intro b
    intro c
    intro or_parent_premise_1
    simp only [gl_or2]
    by_cases or_case_1 : (c = zero)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 a b c or_parent_premise_1 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_012
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (z : α) (t : α), ((succ z t) → (gl_or0 y t x z))))) := by
  intro x
  intro y
  intro premise_1
  intro z
  intro t
  intro premise_2
  have or_parent_1 := peano_source_011 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  have or_parent_2 := peano_source_010 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_20_line_1: GL tag or theorem.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (z : α) (t : α), ((succ z t) → (gl_or0 y t x z))))) := by
    classical
    intro x
    intro y
    intro or_parent_premise_1
    intro z
    intro t
    intro or_parent_premise_2
    simp only [gl_or0]
    by_cases or_case_1 : (y = t)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 x y or_parent_premise_1 z t or_parent_premise_2 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_013
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (z : α) (t : α), ((succ z t) → (gl_or0 y t x z))))) := by
  intro x
  intro y
  intro premise_1
  intro z
  intro t
  intro premise_2
  have or_parent_1 := peano_source_011 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  have or_parent_2 := peano_source_010 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_21_line_1: GL tag or theorem.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (z : α) (t : α), ((succ z t) → (gl_or0 y t x z))))) := by
    classical
    intro x
    intro y
    intro or_parent_premise_1
    intro z
    intro t
    intro or_parent_premise_2
    simp only [gl_or0]
    by_cases or_case_1 : (y = t)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 x y or_parent_premise_1 z t or_parent_premise_2 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_015
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (z : α) (t : α), ((succ z t) → (∀ (a : α), ((add a y t) → (add a x z))))))) := by
  intro x
  intro y
  intro premise_1
  intro z
  intro t
  intro premise_2
  intro a
  intro premise_3
  -- chapter_23_line_27: GL tag task formulation.
  have row_27 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_23_line_26: GL tag expansion.
  have row_26 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_27)
  -- chapter_23_line_25: GL tag disintegration.
  have row_25 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_26.1
  -- chapter_23_line_24: GL tag expansion.
  have row_24 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_25)
  -- chapter_23_line_23: GL tag disintegration.
  have row_23 : (gl_fXY succ N N) := by
    exact row_24.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_23_line_22: GL tag expansion.
  have row_22 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_23)
  -- chapter_23_line_21: GL tag disintegration.
  have row_21 : (gl_implication0 succ N) := by
    exact row_22.1.1.1
  -- chapter_23_line_20: GL tag expansion.
  have row_20 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_21)
  -- chapter_23_line_19: GL tag disintegration.
  have row_19 : (gl_fXYZ add N N N) := by
    exact row_24.1.1.1.1.1.1.1.1.1.2
  -- chapter_23_line_18: GL tag expansion.
  have row_18 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_19)
  -- chapter_23_line_17: GL tag disintegration.
  have row_17 : (gl_implication11 add N) := by
    exact row_18.1.1.1.1
  -- chapter_23_line_16: GL tag expansion.
  have row_16 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_17)
  -- chapter_23_line_15: GL tag disintegration.
  have row_15 : (gl_implication18 N N N add) := by
    exact row_18.1.2
  -- chapter_23_line_14: GL tag expansion.
  have row_14 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_15)
  -- chapter_23_line_13: GL tag task formulation.
  have row_13 : (succ x y) := by
    exact premise_1
  -- chapter_23_line_12: GL tag task formulation.
  have row_12 : (succ z t) := by
    exact premise_2
  -- chapter_23_line_11: GL tag task formulation.
  have row_11 : (add a y t) := by
    exact premise_3
  -- chapter_23_line_10: GL tag implication.
  have row_10 : (N a) := by
    apply row_16
    exact row_11
  -- chapter_23_line_9: GL tag implication.
  have row_9 : (N x) := by
    apply row_20
    exact row_13
  -- chapter_23_line_8: GL tag implication.
  have row_8 : (gl_existence1 N a x add) := by
    apply row_14
    exact row_10
    exact row_9
  -- chapter_23_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (c : α), ((N c) → (¬ (add a x c))))) := by
    simpa only [gl_existence1] using (row_8)
  have exists_row_7 : ∃ (c : α), ((N c) ∧ (add a x c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_7⟩ := exists_row_7
  -- chapter_23_line_6: GL tag disintegration.
  have row_6 : (add a x c) := by
    exact witness_row_7.2
  -- chapter_23_line_5: GL tag theorem.
  have row_5 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_23_line_4: GL tag implication.
  have row_4 : (succ c t) := by
    apply row_5
    exact row_11
    exact row_6
    exact row_13
  -- chapter_23_line_3: GL tag theorem.
  have row_3 := peano_source_014 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_23_line_2: GL tag implication.
  have row_2 : (c = z) := by
    apply row_3
    exact row_4
    exact row_12
  -- chapter_23_line_1: GL tag equality1.
  have row_1 : (add a x z) := by
    have equality_source := row_6
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize c = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_016_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (d : α)
    (assumption_2 : (add d b c))
    : (N b) := by
  -- chapter_24_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_24_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_24_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_24_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_24_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_24_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_24_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_24_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_24_line_2: GL tag task formulation.
  have row_2 : (add d b c) := by
    exact assumption_2
  -- chapter_24_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_016_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (d : α)
    (assumption_16 : (add a b c))
    (assumption_15 : (add d b c))
    (assumption_14 : (b = zero))
    : (a = d) := by
  -- chapter_25_line_30: GL tag task formulation.
  have row_30 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_25_line_29: GL tag expansion.
  have row_29 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_30)
  -- chapter_25_line_28: GL tag disintegration.
  have row_28 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_29.1
  -- chapter_25_line_27: GL tag expansion.
  have row_27 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_28)
  -- chapter_25_line_26: GL tag disintegration.
  have row_26 : (gl_fXYZ add N N N) := by
    exact row_27.1.1.1.1.1.1.1.1.1.2
  -- chapter_25_line_25: GL tag expansion.
  have row_25 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_26)
  -- chapter_25_line_24: GL tag disintegration.
  have row_24 : (gl_implication13 add N) := by
    exact row_25.1.1.2
  -- chapter_25_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_24)
  -- chapter_25_line_22: GL tag disintegration.
  have row_22 : (gl_implication12 add N) := by
    exact row_25.1.1.1.2
  -- chapter_25_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_22)
  -- chapter_25_line_20: GL tag disintegration.
  have row_20 : (gl_implication11 add N) := by
    exact row_25.1.1.1.1
  -- chapter_25_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_20)
  -- chapter_25_line_18: GL tag disintegration.
  have row_18 : (gl_implication21 N zero add) := by
    exact row_27.1.1.1.1.1.1.1.1.2
  -- chapter_25_line_17: GL tag expansion.
  have row_17 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_18)
  -- chapter_25_line_16: GL tag task formulation.
  have row_16 : (add a b c) := by
    exact assumption_16
  -- chapter_25_line_15: GL tag task formulation.
  have row_15 : (add d b c) := by
    exact assumption_15
  -- chapter_25_line_14: GL tag recursion.
  have row_14 : (b = zero) := by
    exact assumption_14
  -- chapter_25_line_13: GL tag implication grouping.
  have row_13 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_19
    have auxiliary_source_2 := row_21
    have auxiliary_source_3 := row_23
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_25_line_12: GL tag implication.
  have row_12 : (gl_and21 d N b N c N) := by
    apply row_13
    exact row_15
  -- chapter_25_line_11: GL tag expansion.
  have row_11 : (((N d) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_12)
  -- chapter_25_line_10: GL tag disintegration.
  have row_10 : (N d) := by
    exact row_11.1.1
  -- chapter_25_line_9: GL tag equality1.
  have row_9 : (add d zero c) := by
    have equality_source := row_15
    have equality_step_1 := row_14
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_25_line_8: GL tag implication.
  have row_8 : (d = c) := by
    apply row_17
    exact row_10
    exact row_9
  -- chapter_25_line_7: GL tag implication.
  have row_7 : (gl_and21 a N b N c N) := by
    apply row_13
    exact row_16
  -- chapter_25_line_6: GL tag expansion.
  have row_6 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_7)
  -- chapter_25_line_5: GL tag disintegration.
  have row_5 : (N a) := by
    exact row_6.1.1
  -- chapter_25_line_4: GL tag equality1.
  have row_4 : (add a zero c) := by
    have equality_source := row_16
    have equality_step_1 := row_14
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_25_line_3: GL tag implication.
  have row_3 : (a = c) := by
    apply row_17
    exact row_5
    exact row_4
  -- chapter_25_line_2: GL tag symmetry of equality.
  have row_2 : (c = d) := by
    exact Eq.symm row_8
  -- chapter_25_line_1: GL tag equality2.
  have row_1 : (a = d) := by
    exact Eq.trans row_3 row_2
  exact row_1

private theorem peano_source_016_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (d : α)
    (previous : α)
    (assumption_23 : (add a b c))
    (assumption_22 : (add d b c))
    (assumption_21 : (succ previous b))
    (assumption_20 : (∀ («c̃» : α), ((add a previous «c̃») → ((add d previous «c̃») → (a = d)))))
    : (a = d) := by
  -- chapter_26_line_37: GL tag task formulation.
  have row_37 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_26_line_36: GL tag expansion.
  have row_36 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_37)
  -- chapter_26_line_35: GL tag disintegration.
  have row_35 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_36.1
  -- chapter_26_line_34: GL tag expansion.
  have row_34 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_35)
  -- chapter_26_line_33: GL tag disintegration.
  have row_33 : (gl_fXY succ N N) := by
    exact row_34.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_26_line_32: GL tag expansion.
  have row_32 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_33)
  -- chapter_26_line_31: GL tag disintegration.
  have row_31 : (gl_implication0 succ N) := by
    exact row_32.1.1.1
  -- chapter_26_line_30: GL tag expansion.
  have row_30 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_31)
  -- chapter_26_line_29: GL tag disintegration.
  have row_29 : (gl_fXYZ add N N N) := by
    exact row_34.1.1.1.1.1.1.1.1.1.2
  -- chapter_26_line_28: GL tag expansion.
  have row_28 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_29)
  -- chapter_26_line_27: GL tag disintegration.
  have row_27 : (gl_implication11 add N) := by
    exact row_28.1.1.1.1
  -- chapter_26_line_26: GL tag expansion.
  have row_26 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_27)
  -- chapter_26_line_25: GL tag disintegration.
  have row_25 : (gl_implication18 N N N add) := by
    exact row_28.1.2
  -- chapter_26_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_25)
  -- chapter_26_line_23: GL tag task formulation.
  have row_23 : (add a b c) := by
    exact assumption_23
  -- chapter_26_line_22: GL tag task formulation.
  have row_22 : (add d b c) := by
    exact assumption_22
  -- chapter_26_line_21: GL tag recursion.
  have row_21 : (succ previous b) := by
    exact assumption_21
  -- chapter_26_line_20: GL tag recursion.
  have row_20 : (∀ («c̃» : α), ((add a previous «c̃») → ((add d previous «c̃») → (a = d)))) := by
    exact assumption_20
  -- chapter_26_line_19: GL tag theorem.
  have row_19 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_26_line_18: GL tag theorem.
  have row_18 := peano_source_014 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_26_line_17: GL tag implication.
  have row_17 : (N previous) := by
    apply row_30
    exact row_21
  -- chapter_26_line_16: GL tag variable copy.
  have row_16 : (c = c) := by
    rfl
  -- chapter_26_line_15: GL tag equality1.
  have row_15 : (add a b c) := by
    have equality_source := row_23
    have equality_step_1 := row_16
    revert equality_source
    revert equality_step_1
    generalize c = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_26_line_14: GL tag implication.
  have row_14 : (N a) := by
    apply row_26
    exact row_15
  -- chapter_26_line_13: GL tag implication.
  have row_13 : (gl_existence1 N a previous add) := by
    apply row_24
    exact row_14
    exact row_17
  -- chapter_26_line_12: GL tag equality1.
  have row_12 : (add d b c) := by
    have equality_source := row_22
    have equality_step_1 := row_16
    revert equality_source
    revert equality_step_1
    generalize c = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_26_line_11: GL tag implication.
  have row_11 : (N d) := by
    apply row_26
    exact row_12
  -- chapter_26_line_10: GL tag implication.
  have row_10 : (gl_existence1 N d previous add) := by
    apply row_24
    exact row_11
    exact row_17
  -- chapter_26_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (e : α), ((N e) → (¬ (add d previous e))))) := by
    simpa only [gl_existence1] using (row_10)
  have exists_row_9 : ∃ (e : α), ((N e) ∧ (add d previous e)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_9⟩ := exists_row_9
  -- chapter_26_line_8: GL tag disintegration.
  have row_8 : (add d previous e) := by
    exact witness_row_9.2
  -- chapter_26_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (c₁ : α), ((N c₁) → (¬ (add a previous c₁))))) := by
    simpa only [gl_existence1] using (row_13)
  have exists_row_7 : ∃ (c₁ : α), ((N c₁) ∧ (add a previous c₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro c₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c₁, witness_row_7⟩ := exists_row_7
  -- chapter_26_line_6: GL tag disintegration.
  have row_6 : (add a previous c₁) := by
    exact witness_row_7.2
  -- chapter_26_line_5: GL tag implication.
  have row_5 : (succ e c) := by
    apply row_19
    exact row_22
    exact row_8
    exact row_21
  -- chapter_26_line_4: GL tag implication.
  have row_4 : (succ c₁ c) := by
    apply row_19
    exact row_23
    exact row_6
    exact row_21
  -- chapter_26_line_3: GL tag implication.
  have row_3 : (c₁ = e) := by
    apply row_18
    exact row_4
    exact row_5
  -- chapter_26_line_2: GL tag equality1.
  have row_2 : (add a previous e) := by
    have equality_source := row_6
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize c₁ = equality_name_1
    generalize e = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_26_line_1: GL tag implication.
  have row_1 : (a = d) := by
    apply row_20
    exact row_2
    exact row_8
  exact row_1

theorem peano_source_016
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (d : α), ((add d b c) → (a = d))))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro d
  intro premise_2
  have inductionMember : N b := by
    have typingRule := peano_source_016_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b c d premise_2
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α) (c : α), ((add a zero c) → (∀ (d : α), ((add d zero c) → (a = d))))) := by
    intro a
    intro c
    intro base_premise_1
    intro d
    intro base_premise_2
    have zeroRule := peano_source_016_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero c d base_premise_1 base_premise_2 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α) (c : α), ((add a induction_n c) → (∀ (d : α), ((add d induction_n c) → (a = d))))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α) (c : α), ((add a induction_m c) → (∀ (d : α), ((add d induction_m c) → (a = d))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro c
    intro step_premise_1
    intro d
    intro step_premise_2
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have step_induction_assumption_2 :
        (∀ («c̃» : α), ((add a induction_n «c̃») → ((add d induction_n «c̃») → (a = d)))) := by
      intro «c̃»
      intro step_induction_assumption_2_premise_1
      intro step_induction_assumption_2_premise_2
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_2_premise_1, step_induction_assumption_2_premise_2]
    have stepRule := peano_source_016_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m c d induction_n step_premise_1 step_premise_2 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (a : α) (c : α), ((add a b c) → (∀ (d : α), ((add d b c) → (a = d))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α) (c : α), ((add a induction_value c) → (∀ (d : α), ((add d induction_value c) → (a = d))))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a c premise_1 d premise_2

theorem peano_source_021
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((succ x y) → (add x one y))) := by
  intro x
  intro y
  intro premise_1
  -- chapter_35_line_25: GL tag task formulation.
  have row_25 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_35_line_24: GL tag expansion.
  have row_24 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_25)
  -- chapter_35_line_23: GL tag disintegration.
  have row_23 : (succ zero one) := by
    exact row_24.2
  -- chapter_35_line_22: GL tag disintegration.
  have row_22 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_24.1
  -- chapter_35_line_21: GL tag expansion.
  have row_21 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_22)
  -- chapter_35_line_20: GL tag disintegration.
  have row_20 : (gl_fXY succ N N) := by
    exact row_21.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_35_line_19: GL tag expansion.
  have row_19 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_20)
  -- chapter_35_line_18: GL tag disintegration.
  have row_18 : (gl_implication0 succ N) := by
    exact row_19.1.1.1
  -- chapter_35_line_17: GL tag expansion.
  have row_17 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_18)
  -- chapter_35_line_16: GL tag disintegration.
  have row_16 : (N zero) := by
    exact row_21.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_35_line_15: GL tag disintegration.
  have row_15 : (gl_fXYZ add N N N) := by
    exact row_21.1.1.1.1.1.1.1.1.1.2
  -- chapter_35_line_14: GL tag expansion.
  have row_14 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_15)
  -- chapter_35_line_13: GL tag disintegration.
  have row_13 : (gl_implication18 N N N add) := by
    exact row_14.1.2
  -- chapter_35_line_12: GL tag expansion.
  have row_12 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_13)
  -- chapter_35_line_11: GL tag disintegration.
  have row_11 : (gl_implication24 N succ add) := by
    exact row_21.1.1.1.1.1.2
  -- chapter_35_line_10: GL tag expansion.
  have row_10 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_11)
  -- chapter_35_line_9: GL tag task formulation.
  have row_9 : (succ x y) := by
    exact premise_1
  -- chapter_35_line_8: GL tag implication.
  have row_8 : (N x) := by
    apply row_17
    exact row_9
  -- chapter_35_line_7: GL tag implication.
  have row_7 : (gl_existence1 N x zero add) := by
    apply row_12
    exact row_8
    exact row_16
  -- chapter_35_line_6: GL tag expansion.
  have row_6 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_7)
  have exists_row_6 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_6
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_6⟩ := exists_row_6
  -- chapter_35_line_5: GL tag disintegration.
  have row_5 : (add x zero z) := by
    exact witness_row_6.2
  -- chapter_35_line_4: GL tag theorem.
  have row_4 := peano_source_020 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_35_line_3: GL tag implication.
  have row_3 : (x = z) := by
    apply row_4
    exact row_5
  -- chapter_35_line_2: GL tag equality1.
  have row_2 : (succ z y) := by
    have equality_source := row_9
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_35_line_1: GL tag implication.
  have row_1 : (add x one y) := by
    apply row_10
    exact row_16
    exact row_23
    exact row_5
    exact row_2
  exact row_1

private theorem peano_source_023_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (assumption_2 : (add zero b c))
    : (N b) := by
  -- chapter_39_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_39_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_39_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_39_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_39_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_39_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_39_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_39_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_39_line_2: GL tag task formulation.
  have row_2 : (add zero b c) := by
    exact assumption_2
  -- chapter_39_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_023_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (assumption_18 : (add zero b c))
    (assumption_17 : (b = zero))
    : (b = c) := by
  -- chapter_40_line_35: GL tag task formulation.
  have row_35 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_40_line_34: GL tag expansion.
  have row_34 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_35)
  -- chapter_40_line_33: GL tag disintegration.
  have row_33 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_34.1
  -- chapter_40_line_32: GL tag expansion.
  have row_32 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_33)
  -- chapter_40_line_31: GL tag disintegration.
  have row_31 : (N zero) := by
    exact row_32.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_40_line_30: GL tag disintegration.
  have row_30 : (gl_fXYZ add N N N) := by
    exact row_32.1.1.1.1.1.1.1.1.1.2
  -- chapter_40_line_29: GL tag expansion.
  have row_29 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_30)
  -- chapter_40_line_28: GL tag disintegration.
  have row_28 : (gl_implication13 add N) := by
    exact row_29.1.1.2
  -- chapter_40_line_27: GL tag expansion.
  have row_27 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_28)
  -- chapter_40_line_26: GL tag disintegration.
  have row_26 : (gl_implication12 add N) := by
    exact row_29.1.1.1.2
  -- chapter_40_line_25: GL tag expansion.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_26)
  -- chapter_40_line_24: GL tag disintegration.
  have row_24 : (gl_implication11 add N) := by
    exact row_29.1.1.1.1
  -- chapter_40_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_24)
  -- chapter_40_line_22: GL tag disintegration.
  have row_22 : (gl_implication18 N N N add) := by
    exact row_29.1.2
  -- chapter_40_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_22)
  -- chapter_40_line_20: GL tag disintegration.
  have row_20 : (gl_implication19 N N add) := by
    exact row_29.2
  -- chapter_40_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_20)
  -- chapter_40_line_18: GL tag task formulation.
  have row_18 : (add zero b c) := by
    exact assumption_18
  -- chapter_40_line_17: GL tag recursion.
  have row_17 : (b = zero) := by
    exact assumption_17
  -- chapter_40_line_16: GL tag implication grouping.
  have row_16 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_23
    have auxiliary_source_2 := row_25
    have auxiliary_source_3 := row_27
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_40_line_15: GL tag implication.
  have row_15 : (gl_and21 zero N b N c N) := by
    apply row_16
    exact row_18
  -- chapter_40_line_14: GL tag expansion.
  have row_14 : (((N zero) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_15)
  -- chapter_40_line_13: GL tag disintegration.
  have row_13 : (N b) := by
    exact row_14.1.2
  -- chapter_40_line_12: GL tag implication.
  have row_12 : (gl_existence1 N b zero add) := by
    apply row_21
    exact row_13
    exact row_31
  -- chapter_40_line_11: GL tag expansion.
  have row_11 : (¬ (∀ (a : α), ((N a) → (¬ (add b zero a))))) := by
    simpa only [gl_existence1] using (row_12)
  have exists_row_11 : ∃ (a : α), ((N a) ∧ (add b zero a)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_11
      intro a counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a, witness_row_11⟩ := exists_row_11
  -- chapter_40_line_10: GL tag disintegration.
  have row_10 : (add b zero a) := by
    exact witness_row_11.2
  -- chapter_40_line_9: GL tag disintegration.
  have row_9 : (N a) := by
    exact witness_row_11.1
  -- chapter_40_line_8: GL tag theorem.
  have row_8 := peano_source_020 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_40_line_7: GL tag implication.
  have row_7 : (b = a) := by
    apply row_8
    exact row_10
  -- chapter_40_line_6: GL tag symmetry of equality.
  have row_6 : (a = b) := by
    exact Eq.symm row_7
  -- chapter_40_line_5: GL tag equality1.
  have row_5 : (add a zero b) := by
    have equality_source := row_10
    have equality_step_1 := row_7
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize b = equality_name_1
    generalize a = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_40_line_4: GL tag symmetry of equality.
  have row_4 : (zero = b) := by
    exact Eq.symm row_17
  -- chapter_40_line_3: GL tag equality2.
  have row_3 : (zero = a) := by
    exact Eq.trans row_4 row_7
  -- chapter_40_line_2: GL tag equality1.
  have row_2 : (add a zero c) := by
    have equality_source := row_18
    have equality_step_1 := row_3
    have equality_step_2 := row_17
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize a = equality_name_2
    generalize b = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_40_line_1: GL tag implication.
  have row_1 : (b = c) := by
    apply row_19
    exact row_9
    exact row_31
    exact row_5
    exact row_2
  exact row_1

private theorem peano_source_023_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (previous : α)
    (assumption_11 : (add zero b c))
    (assumption_10 : (succ previous b))
    (assumption_9 : (∀ («c̃» : α), ((add zero previous «c̃») → (previous = «c̃»))))
    : (b = c) := by
  -- chapter_41_line_26: GL tag task formulation.
  have row_26 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_41_line_25: GL tag expansion.
  have row_25 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_26)
  -- chapter_41_line_24: GL tag disintegration.
  have row_24 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_25.1
  -- chapter_41_line_23: GL tag expansion.
  have row_23 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_24)
  -- chapter_41_line_22: GL tag disintegration.
  have row_22 : (gl_implication23 N succ add) := by
    exact row_23.1.1.1.1.1.1.2
  -- chapter_41_line_21: GL tag expansion.
  have row_21 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_22)
  -- chapter_41_line_20: GL tag disintegration.
  have row_20 : (gl_fXY succ N N) := by
    exact row_23.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_41_line_19: GL tag expansion.
  have row_19 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_20)
  -- chapter_41_line_18: GL tag disintegration.
  have row_18 : (gl_implication0 succ N) := by
    exact row_19.1.1.1
  -- chapter_41_line_17: GL tag expansion.
  have row_17 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_18)
  -- chapter_41_line_16: GL tag disintegration.
  have row_16 : (N zero) := by
    exact row_23.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_41_line_15: GL tag disintegration.
  have row_15 : (gl_fXYZ add N N N) := by
    exact row_23.1.1.1.1.1.1.1.1.1.2
  -- chapter_41_line_14: GL tag expansion.
  have row_14 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_15)
  -- chapter_41_line_13: GL tag disintegration.
  have row_13 : (gl_implication18 N N N add) := by
    exact row_14.1.2
  -- chapter_41_line_12: GL tag expansion.
  have row_12 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_13)
  -- chapter_41_line_11: GL tag task formulation.
  have row_11 : (add zero b c) := by
    exact assumption_11
  -- chapter_41_line_10: GL tag recursion.
  have row_10 : (succ previous b) := by
    exact assumption_10
  -- chapter_41_line_9: GL tag recursion.
  have row_9 : (∀ («c̃» : α), ((add zero previous «c̃») → (previous = «c̃»))) := by
    exact assumption_9
  -- chapter_41_line_8: GL tag implication.
  have row_8 : (N previous) := by
    apply row_17
    exact row_10
  -- chapter_41_line_7: GL tag implication.
  have row_7 : (gl_existence1 N zero previous add) := by
    apply row_12
    exact row_16
    exact row_8
  -- chapter_41_line_6: GL tag expansion.
  have row_6 : (¬ (∀ (y : α), ((N y) → (¬ (add zero previous y))))) := by
    simpa only [gl_existence1] using (row_7)
  have exists_row_6 : ∃ (y : α), ((N y) ∧ (add zero previous y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_6
      intro y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨y, witness_row_6⟩ := exists_row_6
  -- chapter_41_line_5: GL tag disintegration.
  have row_5 : (add zero previous y) := by
    exact witness_row_6.2
  -- chapter_41_line_4: GL tag implication.
  have row_4 : (previous = y) := by
    apply row_9
    exact row_5
  -- chapter_41_line_3: GL tag implication.
  have row_3 : (succ y c) := by
    apply row_21
    exact row_8
    exact row_10
    exact row_5
    exact row_11
  -- chapter_41_line_2: GL tag theorem.
  have row_2 := peano_source_010 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_41_line_1: GL tag implication.
  have row_1 : (b = c) := by
    apply row_2
    exact row_10
    exact row_3
    exact row_4
  exact row_1

theorem peano_source_023
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (b : α) (c : α), ((add zero b c) → (b = c))) := by
  intro b
  intro c
  intro premise_1
  have inductionMember : N b := by
    have typingRule := peano_source_023_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b c premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (c : α), ((add zero zero c) → (zero = c))) := by
    intro c
    intro base_premise_1
    have zeroRule := peano_source_023_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero c base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (c : α), ((add zero induction_n c) → (induction_n = c))) → ∀ induction_m, succ induction_n induction_m → (∀ (c : α), ((add zero induction_m c) → (induction_m = c))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro c
    intro step_premise_1
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have step_induction_assumption_2 :
        (∀ («c̃» : α), ((add zero induction_n «c̃») → (induction_n = «c̃»))) := by
      intro «c̃»
      intro step_induction_assumption_2_premise_1
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_2_premise_1]
    have stepRule := peano_source_023_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_m c induction_n step_premise_1 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (c : α), ((add zero b c) → (b = c))) := by
    exact relationalInduction
      (fun induction_value => (∀ (c : α), ((add zero induction_value c) → (induction_value = c))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty c premise_1

private theorem peano_source_026_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (assumption_5 : (add a b c))
    : (N b) := by
  -- chapter_44_line_17: GL tag task formulation.
  have row_17 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_44_line_16: GL tag expansion.
  have row_16 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_17)
  -- chapter_44_line_15: GL tag disintegration.
  have row_15 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_16.1
  -- chapter_44_line_14: GL tag expansion.
  have row_14 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_15)
  -- chapter_44_line_13: GL tag disintegration.
  have row_13 : (gl_fXYZ add N N N) := by
    exact row_14.1.1.1.1.1.1.1.1.1.2
  -- chapter_44_line_12: GL tag expansion.
  have row_12 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_13)
  -- chapter_44_line_11: GL tag disintegration.
  have row_11 : (gl_implication13 add N) := by
    exact row_12.1.1.2
  -- chapter_44_line_10: GL tag expansion.
  have row_10 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_11)
  -- chapter_44_line_9: GL tag disintegration.
  have row_9 : (gl_implication12 add N) := by
    exact row_12.1.1.1.2
  -- chapter_44_line_8: GL tag expansion.
  have row_8 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_9)
  -- chapter_44_line_7: GL tag disintegration.
  have row_7 : (gl_implication11 add N) := by
    exact row_12.1.1.1.1
  -- chapter_44_line_6: GL tag expansion.
  have row_6 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_7)
  -- chapter_44_line_5: GL tag task formulation.
  have row_5 : (add a b c) := by
    exact assumption_5
  -- chapter_44_line_4: GL tag implication grouping.
  have row_4 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_6
    have auxiliary_source_2 := row_8
    have auxiliary_source_3 := row_10
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_44_line_3: GL tag implication.
  have row_3 : (gl_and21 a N b N c N) := by
    apply row_4
    exact row_5
  -- chapter_44_line_2: GL tag expansion.
  have row_2 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_3)
  -- chapter_44_line_1: GL tag disintegration.
  have row_1 : (N b) := by
    exact row_2.1.2
  exact row_1

private theorem peano_source_026_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (d : α)
    (y : α)
    (assumption_16 : (add y b d))
    (assumption_15 : (add a b c))
    (assumption_14 : (succ a y))
    (assumption_13 : (b = zero))
    : (succ c d) := by
  -- chapter_45_line_30: GL tag task formulation.
  have row_30 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_45_line_29: GL tag expansion.
  have row_29 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_30)
  -- chapter_45_line_28: GL tag disintegration.
  have row_28 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_29.1
  -- chapter_45_line_27: GL tag expansion.
  have row_27 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_28)
  -- chapter_45_line_26: GL tag disintegration.
  have row_26 : (gl_fXYZ add N N N) := by
    exact row_27.1.1.1.1.1.1.1.1.1.2
  -- chapter_45_line_25: GL tag expansion.
  have row_25 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_26)
  -- chapter_45_line_24: GL tag disintegration.
  have row_24 : (gl_implication13 add N) := by
    exact row_25.1.1.2
  -- chapter_45_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_24)
  -- chapter_45_line_22: GL tag disintegration.
  have row_22 : (gl_implication12 add N) := by
    exact row_25.1.1.1.2
  -- chapter_45_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_22)
  -- chapter_45_line_20: GL tag disintegration.
  have row_20 : (gl_implication11 add N) := by
    exact row_25.1.1.1.1
  -- chapter_45_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_20)
  -- chapter_45_line_18: GL tag disintegration.
  have row_18 : (gl_implication21 N zero add) := by
    exact row_27.1.1.1.1.1.1.1.1.2
  -- chapter_45_line_17: GL tag expansion.
  have row_17 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_18)
  -- chapter_45_line_16: GL tag task formulation.
  have row_16 : (add y b d) := by
    exact assumption_16
  -- chapter_45_line_15: GL tag task formulation.
  have row_15 : (add a b c) := by
    exact assumption_15
  -- chapter_45_line_14: GL tag task formulation.
  have row_14 : (succ a y) := by
    exact assumption_14
  -- chapter_45_line_13: GL tag recursion.
  have row_13 : (b = zero) := by
    exact assumption_13
  -- chapter_45_line_12: GL tag implication grouping.
  have row_12 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_19
    have auxiliary_source_2 := row_21
    have auxiliary_source_3 := row_23
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_45_line_11: GL tag implication.
  have row_11 : (gl_and21 y N b N d N) := by
    apply row_12
    exact row_16
  -- chapter_45_line_10: GL tag expansion.
  have row_10 : (((N y) ∧ (N b)) ∧ (N d)) := by
    simpa only [gl_and21] using (row_11)
  -- chapter_45_line_9: GL tag disintegration.
  have row_9 : (N y) := by
    exact row_10.1.1
  -- chapter_45_line_8: GL tag equality1.
  have row_8 : (add y zero d) := by
    have equality_source := row_16
    have equality_step_1 := row_13
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_45_line_7: GL tag implication.
  have row_7 : (y = d) := by
    apply row_17
    exact row_9
    exact row_8
  -- chapter_45_line_6: GL tag implication.
  have row_6 : (gl_and21 a N b N c N) := by
    apply row_12
    exact row_15
  -- chapter_45_line_5: GL tag expansion.
  have row_5 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_6)
  -- chapter_45_line_4: GL tag disintegration.
  have row_4 : (N a) := by
    exact row_5.1.1
  -- chapter_45_line_3: GL tag equality1.
  have row_3 : (add a zero c) := by
    have equality_source := row_15
    have equality_step_1 := row_13
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_45_line_2: GL tag implication.
  have row_2 : (a = c) := by
    apply row_17
    exact row_4
    exact row_3
  -- chapter_45_line_1: GL tag equality1.
  have row_1 : (succ c d) := by
    have equality_source := row_14
    have equality_step_1 := row_2
    have equality_step_2 := row_7
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize a = equality_name_1
    generalize c = equality_name_2
    generalize y = equality_name_3
    generalize d = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_026_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (d : α)
    (previous : α)
    (y : α)
    (assumption_26 : (add y b d))
    (assumption_25 : (add a b c))
    (assumption_24 : (succ a y))
    (assumption_23 : (∀ («d̃» : α), ((add y previous «d̃») → (∀ («c̃» : α), ((add a previous «c̃») → ((succ a y) → (succ «c̃» «d̃»)))))))
    (assumption_22 : (succ previous b))
    : (succ c d) := by
  -- chapter_46_line_46: GL tag task formulation.
  have row_46 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_46_line_45: GL tag expansion.
  have row_45 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_46)
  -- chapter_46_line_44: GL tag disintegration.
  have row_44 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_45.1
  -- chapter_46_line_43: GL tag expansion.
  have row_43 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_44)
  -- chapter_46_line_42: GL tag disintegration.
  have row_42 : (gl_fXY succ N N) := by
    exact row_43.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_46_line_41: GL tag expansion.
  have row_41 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_42)
  -- chapter_46_line_40: GL tag disintegration.
  have row_40 : (gl_implication7 N succ) := by
    exact row_41.2
  -- chapter_46_line_39: GL tag expansion.
  have row_39 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_40)
  -- chapter_46_line_38: GL tag disintegration.
  have row_38 : (gl_implication0 succ N) := by
    exact row_41.1.1.1
  -- chapter_46_line_37: GL tag expansion.
  have row_37 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_38)
  -- chapter_46_line_36: GL tag disintegration.
  have row_36 : (gl_fXYZ add N N N) := by
    exact row_43.1.1.1.1.1.1.1.1.1.2
  -- chapter_46_line_35: GL tag expansion.
  have row_35 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_36)
  -- chapter_46_line_34: GL tag disintegration.
  have row_34 : (gl_implication13 add N) := by
    exact row_35.1.1.2
  -- chapter_46_line_33: GL tag expansion.
  have row_33 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_34)
  -- chapter_46_line_32: GL tag disintegration.
  have row_32 : (gl_implication12 add N) := by
    exact row_35.1.1.1.2
  -- chapter_46_line_31: GL tag expansion.
  have row_31 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_32)
  -- chapter_46_line_30: GL tag disintegration.
  have row_30 : (gl_implication11 add N) := by
    exact row_35.1.1.1.1
  -- chapter_46_line_29: GL tag expansion.
  have row_29 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_30)
  -- chapter_46_line_28: GL tag disintegration.
  have row_28 : (gl_implication18 N N N add) := by
    exact row_35.1.2
  -- chapter_46_line_27: GL tag expansion.
  have row_27 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_28)
  -- chapter_46_line_26: GL tag task formulation.
  have row_26 : (add y b d) := by
    exact assumption_26
  -- chapter_46_line_25: GL tag task formulation.
  have row_25 : (add a b c) := by
    exact assumption_25
  -- chapter_46_line_24: GL tag task formulation.
  have row_24 : (succ a y) := by
    exact assumption_24
  -- chapter_46_line_23: GL tag recursion.
  have row_23 : (∀ («d̃» : α), ((add y previous «d̃») → (∀ («c̃» : α), ((add a previous «c̃») → ((succ a y) → (succ «c̃» «d̃»)))))) := by
    exact assumption_23
  -- chapter_46_line_22: GL tag recursion.
  have row_22 : (succ previous b) := by
    exact assumption_22
  -- chapter_46_line_21: GL tag implication grouping.
  have row_21 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_29
    have auxiliary_source_2 := row_31
    have auxiliary_source_3 := row_33
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_46_line_20: GL tag implication.
  have row_20 : (N previous) := by
    apply row_37
    exact row_22
  -- chapter_46_line_19: GL tag implication.
  have row_19 : (gl_and21 a N b N c N) := by
    apply row_21
    exact row_25
  -- chapter_46_line_18: GL tag expansion.
  have row_18 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_19)
  -- chapter_46_line_17: GL tag disintegration.
  have row_17 : (N a) := by
    exact row_18.1.1
  -- chapter_46_line_16: GL tag implication.
  have row_16 : (gl_existence1 N a previous add) := by
    apply row_27
    exact row_17
    exact row_20
  -- chapter_46_line_15: GL tag implication.
  have row_15 : (gl_and21 y N b N d N) := by
    apply row_21
    exact row_26
  -- chapter_46_line_14: GL tag expansion.
  have row_14 : (((N y) ∧ (N b)) ∧ (N d)) := by
    simpa only [gl_and21] using (row_15)
  -- chapter_46_line_13: GL tag disintegration.
  have row_13 : (N y) := by
    exact row_14.1.1
  -- chapter_46_line_12: GL tag implication.
  have row_12 : (gl_existence1 N y previous add) := by
    apply row_27
    exact row_13
    exact row_20
  -- chapter_46_line_11: GL tag expansion.
  have row_11 : (¬ (∀ (x : α), ((N x) → (¬ (add y previous x))))) := by
    simpa only [gl_existence1] using (row_12)
  have exists_row_11 : ∃ (x : α), ((N x) ∧ (add y previous x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_11
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_11⟩ := exists_row_11
  -- chapter_46_line_10: GL tag disintegration.
  have row_10 : (add y previous x) := by
    exact witness_row_11.2
  -- chapter_46_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (z : α), ((N z) → (¬ (add a previous z))))) := by
    simpa only [gl_existence1] using (row_16)
  have exists_row_9 : ∃ (z : α), ((N z) ∧ (add a previous z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_9⟩ := exists_row_9
  -- chapter_46_line_8: GL tag disintegration.
  have row_8 : (add a previous z) := by
    exact witness_row_9.2
  -- chapter_46_line_7: GL tag disintegration.
  have row_7 : (N z) := by
    exact witness_row_9.1
  -- chapter_46_line_6: GL tag implication.
  have row_6 : (succ z x) := by
    apply row_23
    exact row_10
    exact row_8
    exact row_24
  -- chapter_46_line_5: GL tag theorem.
  have row_5 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_46_line_4: GL tag implication.
  have row_4 : (succ z c) := by
    apply row_5
    exact row_25
    exact row_8
    exact row_22
  -- chapter_46_line_3: GL tag implication.
  have row_3 : (x = c) := by
    apply row_39
    exact row_7
    exact row_6
    exact row_4
  -- chapter_46_line_2: GL tag implication.
  have row_2 : (succ x d) := by
    apply row_5
    exact row_26
    exact row_10
    exact row_22
  -- chapter_46_line_1: GL tag equality1.
  have row_1 : (succ c d) := by
    have equality_source := row_2
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize c = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_026
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (y : α) (b : α) (d : α), ((add y b d) → (∀ (a : α) (c : α), ((add a b c) → ((succ a y) → (succ c d)))))) := by
  intro y
  intro b
  intro d
  intro premise_1
  intro a
  intro c
  intro premise_2
  intro premise_3
  have inductionMember : N b := by
    have typingRule := peano_source_026_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b c premise_2
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (y : α) (d : α), ((add y zero d) → (∀ (a : α) (c : α), ((add a zero c) → ((succ a y) → (succ c d)))))) := by
    intro y
    intro d
    intro base_premise_1
    intro a
    intro c
    intro base_premise_2
    intro base_premise_3
    have zeroRule := peano_source_026_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero c d y base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (y : α) (d : α), ((add y induction_n d) → (∀ (a : α) (c : α), ((add a induction_n c) → ((succ a y) → (succ c d)))))) → ∀ induction_m, succ induction_n induction_m → (∀ (y : α) (d : α), ((add y induction_m d) → (∀ (a : α) (c : α), ((add a induction_m c) → ((succ a y) → (succ c d)))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro y
    intro d
    intro step_premise_1
    intro a
    intro c
    intro step_premise_2
    intro step_premise_3
    have step_induction_assumption_1 :
        (∀ («d̃» : α), ((add y induction_n «d̃») → (∀ («c̃» : α), ((add a induction_n «c̃») → ((succ a y) → (succ «c̃» «d̃»)))))) := by
      intro «d̃»
      intro step_induction_assumption_1_premise_1
      intro «c̃»
      intro step_induction_assumption_1_premise_2
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_026_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m c d induction_n y step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (y : α) (d : α), ((add y b d) → (∀ (a : α) (c : α), ((add a b c) → ((succ a y) → (succ c d)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α) (d : α), ((add y induction_value d) → (∀ (a : α) (c : α), ((add a induction_value c) → ((succ a y) → (succ c d)))))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y d premise_1 a c premise_2 premise_3

theorem peano_source_033
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (b : α) (c : α), ((add one b c) → (add b one c))) := by
  intro b
  intro c
  intro premise_1
  -- chapter_59_line_25: GL tag task formulation.
  have row_25 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_59_line_24: GL tag expansion.
  have row_24 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_25)
  -- chapter_59_line_23: GL tag disintegration.
  have row_23 : (succ zero one) := by
    exact row_24.2
  -- chapter_59_line_22: GL tag disintegration.
  have row_22 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_24.1
  -- chapter_59_line_21: GL tag expansion.
  have row_21 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_22)
  -- chapter_59_line_20: GL tag disintegration.
  have row_20 : (N zero) := by
    exact row_21.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_59_line_19: GL tag disintegration.
  have row_19 : (gl_fXYZ add N N N) := by
    exact row_21.1.1.1.1.1.1.1.1.1.2
  -- chapter_59_line_18: GL tag expansion.
  have row_18 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_19)
  -- chapter_59_line_17: GL tag disintegration.
  have row_17 : (gl_implication12 add N) := by
    exact row_18.1.1.1.2
  -- chapter_59_line_16: GL tag expansion.
  have row_16 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_17)
  -- chapter_59_line_15: GL tag disintegration.
  have row_15 : (gl_implication18 N N N add) := by
    exact row_18.1.2
  -- chapter_59_line_14: GL tag expansion.
  have row_14 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_15)
  -- chapter_59_line_13: GL tag disintegration.
  have row_13 : (gl_implication24 N succ add) := by
    exact row_21.1.1.1.1.1.2
  -- chapter_59_line_12: GL tag expansion.
  have row_12 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_13)
  -- chapter_59_line_11: GL tag task formulation.
  have row_11 : (add one b c) := by
    exact premise_1
  -- chapter_59_line_10: GL tag implication.
  have row_10 : (N b) := by
    apply row_16
    exact row_11
  -- chapter_59_line_9: GL tag implication.
  have row_9 : (gl_existence1 N b zero add) := by
    apply row_14
    exact row_10
    exact row_20
  -- chapter_59_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (x : α), ((N x) → (¬ (add b zero x))))) := by
    simpa only [gl_existence1] using (row_9)
  have exists_row_8 : ∃ (x : α), ((N x) ∧ (add b zero x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_8⟩ := exists_row_8
  -- chapter_59_line_7: GL tag disintegration.
  have row_7 : (add b zero x) := by
    exact witness_row_8.2
  -- chapter_59_line_6: GL tag theorem.
  have row_6 := peano_source_020 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_59_line_5: GL tag implication.
  have row_5 : (b = x) := by
    apply row_6
    exact row_7
  -- chapter_59_line_4: GL tag equality1.
  have row_4 : (add one x c) := by
    have equality_source := row_11
    have equality_step_1 := row_5
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_59_line_3: GL tag theorem.
  have row_3 := peano_source_032 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_59_line_2: GL tag implication.
  have row_2 : (succ x c) := by
    apply row_3
    exact row_4
  -- chapter_59_line_1: GL tag implication.
  have row_1 : (add b one c) := by
    apply row_12
    exact row_20
    exact row_23
    exact row_7
    exact row_2
  exact row_1

private theorem peano_source_034_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (c : α)
    (assumption_2 : (add a zero c))
    : (N a) := by
  -- chapter_60_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_60_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_60_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_60_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_60_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_60_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_60_line_4: GL tag disintegration.
  have row_4 : (gl_implication11 add N) := by
    exact row_5.1.1.1.1
  -- chapter_60_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_4)
  -- chapter_60_line_2: GL tag task formulation.
  have row_2 : (add a zero c) := by
    exact assumption_2
  -- chapter_60_line_1: GL tag implication.
  have row_1 : (N a) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_034_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (c : α)
    (assumption_8 : (add a zero c))
    (assumption_7 : (a = zero))
    : (add zero a c) := by
  -- chapter_61_line_22: GL tag task formulation.
  have row_22 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_61_line_21: GL tag expansion.
  have row_21 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_22)
  -- chapter_61_line_20: GL tag disintegration.
  have row_20 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_21.1
  -- chapter_61_line_19: GL tag expansion.
  have row_19 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_20)
  -- chapter_61_line_18: GL tag disintegration.
  have row_18 : (gl_fXYZ add N N N) := by
    exact row_19.1.1.1.1.1.1.1.1.1.2
  -- chapter_61_line_17: GL tag expansion.
  have row_17 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_18)
  -- chapter_61_line_16: GL tag disintegration.
  have row_16 : (gl_implication13 add N) := by
    exact row_17.1.1.2
  -- chapter_61_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_16)
  -- chapter_61_line_14: GL tag disintegration.
  have row_14 : (gl_implication12 add N) := by
    exact row_17.1.1.1.2
  -- chapter_61_line_13: GL tag expansion.
  have row_13 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_14)
  -- chapter_61_line_12: GL tag disintegration.
  have row_12 : (gl_implication11 add N) := by
    exact row_17.1.1.1.1
  -- chapter_61_line_11: GL tag expansion.
  have row_11 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_12)
  -- chapter_61_line_10: GL tag disintegration.
  have row_10 : (gl_implication21 N zero add) := by
    exact row_19.1.1.1.1.1.1.1.1.2
  -- chapter_61_line_9: GL tag expansion.
  have row_9 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_10)
  -- chapter_61_line_8: GL tag task formulation.
  have row_8 : (add a zero c) := by
    exact assumption_8
  -- chapter_61_line_7: GL tag recursion.
  have row_7 : (a = zero) := by
    exact assumption_7
  -- chapter_61_line_6: GL tag implication grouping.
  have row_6 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_11
    have auxiliary_source_2 := row_13
    have auxiliary_source_3 := row_15
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_61_line_5: GL tag implication.
  have row_5 : (gl_and21 a N zero N c N) := by
    apply row_6
    exact row_8
  -- chapter_61_line_4: GL tag expansion.
  have row_4 : (((N a) ∧ (N zero)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_5)
  -- chapter_61_line_3: GL tag disintegration.
  have row_3 : (N a) := by
    exact row_4.1.1
  -- chapter_61_line_2: GL tag symmetry of equality.
  have row_2 : (zero = a) := by
    exact Eq.symm row_7
  -- chapter_61_line_1: GL tag equality1.
  have row_1 : (add zero a c) := by
    have equality_source := row_8
    have equality_step_1 := row_7
    have equality_step_2 := row_2
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize a = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_034_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (c : α)
    (previous : α)
    (assumption_19 : (add a zero c))
    (assumption_18 : (∀ («c̃» : α), ((add previous zero «c̃») → (add zero previous «c̃»))))
    (assumption_17 : (succ previous a))
    : (add zero a c) := by
  -- chapter_62_line_36: GL tag task formulation.
  have row_36 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_62_line_35: GL tag expansion.
  have row_35 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_36)
  -- chapter_62_line_34: GL tag disintegration.
  have row_34 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_35.1
  -- chapter_62_line_33: GL tag expansion.
  have row_33 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_34)
  -- chapter_62_line_32: GL tag disintegration.
  have row_32 : (gl_implication21 N zero add) := by
    exact row_33.1.1.1.1.1.1.1.1.2
  -- chapter_62_line_31: GL tag expansion.
  have row_31 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_32)
  -- chapter_62_line_30: GL tag disintegration.
  have row_30 : (gl_fXY succ N N) := by
    exact row_33.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_62_line_29: GL tag expansion.
  have row_29 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_30)
  -- chapter_62_line_28: GL tag disintegration.
  have row_28 : (gl_implication1 succ N) := by
    exact row_29.1.1.2
  -- chapter_62_line_27: GL tag expansion.
  have row_27 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_28)
  -- chapter_62_line_26: GL tag disintegration.
  have row_26 : (gl_implication0 succ N) := by
    exact row_29.1.1.1
  -- chapter_62_line_25: GL tag expansion.
  have row_25 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_26)
  -- chapter_62_line_24: GL tag disintegration.
  have row_24 : (N zero) := by
    exact row_33.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_62_line_23: GL tag disintegration.
  have row_23 : (gl_fXYZ add N N N) := by
    exact row_33.1.1.1.1.1.1.1.1.1.2
  -- chapter_62_line_22: GL tag expansion.
  have row_22 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_23)
  -- chapter_62_line_21: GL tag disintegration.
  have row_21 : (gl_implication18 N N N add) := by
    exact row_22.1.2
  -- chapter_62_line_20: GL tag expansion.
  have row_20 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_21)
  -- chapter_62_line_19: GL tag task formulation.
  have row_19 : (add a zero c) := by
    exact assumption_19
  -- chapter_62_line_18: GL tag recursion.
  have row_18 : (∀ («c̃» : α), ((add previous zero «c̃») → (add zero previous «c̃»))) := by
    exact assumption_18
  -- chapter_62_line_17: GL tag recursion.
  have row_17 : (succ previous a) := by
    exact assumption_17
  -- chapter_62_line_16: GL tag implication.
  have row_16 : (N a) := by
    apply row_27
    exact row_17
  -- chapter_62_line_15: GL tag implication.
  have row_15 : (a = c) := by
    apply row_31
    exact row_16
    exact row_19
  -- chapter_62_line_14: GL tag equality1.
  have row_14 : (succ previous c) := by
    have equality_source := row_17
    have equality_step_1 := row_15
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize c = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_62_line_13: GL tag implication.
  have row_13 : (N previous) := by
    apply row_25
    exact row_17
  -- chapter_62_line_12: GL tag implication.
  have row_12 : (gl_existence1 N previous zero add) := by
    apply row_20
    exact row_13
    exact row_24
  -- chapter_62_line_11: GL tag expansion.
  have row_11 : (¬ (∀ (x : α), ((N x) → (¬ (add previous zero x))))) := by
    simpa only [gl_existence1] using (row_12)
  have exists_row_11 : ∃ (x : α), ((N x) ∧ (add previous zero x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_11
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_11⟩ := exists_row_11
  -- chapter_62_line_10: GL tag disintegration.
  have row_10 : (add previous zero x) := by
    exact witness_row_11.2
  -- chapter_62_line_9: GL tag implication.
  have row_9 : (add zero previous x) := by
    apply row_18
    exact row_10
  -- chapter_62_line_8: GL tag theorem.
  have row_8 := peano_source_020 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_62_line_7: GL tag implication.
  have row_7 : (previous = x) := by
    apply row_8
    exact row_10
  -- chapter_62_line_6: GL tag symmetry of equality.
  have row_6 : (x = previous) := by
    exact Eq.symm row_7
  -- chapter_62_line_5: GL tag equality1.
  have row_5 : (add zero x previous) := by
    have equality_source := row_9
    have equality_step_1 := row_7
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_62_line_4: GL tag equality1.
  have row_4 : (succ x a) := by
    have equality_source := row_17
    have equality_step_1 := row_7
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_62_line_3: GL tag anchor handling.
  have row_3 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_36
  -- chapter_62_line_2: GL tag theorem.
  have row_2 := peano_source_001 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_62_line_1: GL tag implication.
  have row_1 : (add zero a c) := by
    apply row_2
    exact row_5
    exact row_4
    exact row_14
  exact row_1

theorem peano_source_034
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((add a zero c) → (add zero a c))) := by
  intro a
  intro c
  intro premise_1
  have inductionMember : N a := by
    have typingRule := peano_source_034_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a c premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (c : α), ((add zero zero c) → (add zero zero c))) := by
    intro c
    intro base_premise_1
    have zeroRule := peano_source_034_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero c base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (c : α), ((add induction_n zero c) → (add zero induction_n c))) → ∀ induction_m, succ induction_n induction_m → (∀ (c : α), ((add induction_m zero c) → (add zero induction_m c))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro c
    intro step_premise_1
    have step_induction_assumption_1 :
        (∀ («c̃» : α), ((add induction_n zero «c̃») → (add zero induction_n «c̃»))) := by
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_034_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_m c induction_n step_premise_1 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (c : α), ((add a zero c) → (add zero a c))) := by
    exact relationalInduction
      (fun induction_value => (∀ (c : α), ((add induction_value zero c) → (add zero induction_value c))))
      a
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty c premise_1

private theorem peano_source_042_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (assumption_2 : (mul zero b c))
    : (N b) := by
  -- chapter_80_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_80_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_80_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_80_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_80_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ mul N N N) := by
    exact row_7.1.1.1.1.2
  -- chapter_80_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_80_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 mul N) := by
    exact row_5.1.1.1.2
  -- chapter_80_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_80_line_2: GL tag task formulation.
  have row_2 : (mul zero b c) := by
    exact assumption_2
  -- chapter_80_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_042_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (assumption_18 : (mul zero b c))
    (assumption_17 : (b = zero))
    : (zero = c) := by
  -- chapter_81_line_37: GL tag task formulation.
  have row_37 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_81_line_36: GL tag expansion.
  have row_36 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_37)
  -- chapter_81_line_35: GL tag disintegration.
  have row_35 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_36.1
  -- chapter_81_line_34: GL tag expansion.
  have row_34 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_35)
  -- chapter_81_line_33: GL tag disintegration.
  have row_33 : (gl_implication25 N zero mul) := by
    exact row_34.1.1.1.2
  -- chapter_81_line_32: GL tag expansion.
  have row_32 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_33)
  -- chapter_81_line_31: GL tag disintegration.
  have row_31 : (N zero) := by
    exact row_34.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_81_line_30: GL tag disintegration.
  have row_30 : (gl_fXYZ mul N N N) := by
    exact row_34.1.1.1.1.2
  -- chapter_81_line_29: GL tag expansion.
  have row_29 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_30)
  -- chapter_81_line_28: GL tag disintegration.
  have row_28 : (gl_implication13 mul N) := by
    exact row_29.1.1.2
  -- chapter_81_line_27: GL tag expansion.
  have row_27 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_28)
  -- chapter_81_line_26: GL tag disintegration.
  have row_26 : (gl_implication12 mul N) := by
    exact row_29.1.1.1.2
  -- chapter_81_line_25: GL tag expansion.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_26)
  -- chapter_81_line_24: GL tag disintegration.
  have row_24 : (gl_implication11 mul N) := by
    exact row_29.1.1.1.1
  -- chapter_81_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_24)
  -- chapter_81_line_22: GL tag disintegration.
  have row_22 : (gl_implication18 N N N mul) := by
    exact row_29.1.2
  -- chapter_81_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_22)
  -- chapter_81_line_20: GL tag disintegration.
  have row_20 : (gl_implication19 N N mul) := by
    exact row_29.2
  -- chapter_81_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((mul «ã» «b̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_20)
  -- chapter_81_line_18: GL tag task formulation.
  have row_18 : (mul zero b c) := by
    exact assumption_18
  -- chapter_81_line_17: GL tag recursion.
  have row_17 : (b = zero) := by
    exact assumption_17
  -- chapter_81_line_16: GL tag implication grouping.
  have row_16 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_23
    have auxiliary_source_2 := row_25
    have auxiliary_source_3 := row_27
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_81_line_15: GL tag implication.
  have row_15 : (gl_and21 zero N b N c N) := by
    apply row_16
    exact row_18
  -- chapter_81_line_14: GL tag expansion.
  have row_14 : (((N zero) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_15)
  -- chapter_81_line_13: GL tag disintegration.
  have row_13 : (N b) := by
    exact row_14.1.2
  -- chapter_81_line_12: GL tag implication.
  have row_12 : (gl_existence1 N b zero mul) := by
    apply row_21
    exact row_13
    exact row_31
  -- chapter_81_line_11: GL tag expansion.
  have row_11 : (¬ (∀ (d : α), ((N d) → (¬ (mul b zero d))))) := by
    simpa only [gl_existence1] using (row_12)
  have exists_row_11 : ∃ (d : α), ((N d) ∧ (mul b zero d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_11
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_11⟩ := exists_row_11
  -- chapter_81_line_10: GL tag disintegration.
  have row_10 : (mul b zero d) := by
    exact witness_row_11.2
  -- chapter_81_line_9: GL tag disintegration.
  have row_9 : (N d) := by
    exact witness_row_11.1
  -- chapter_81_line_8: GL tag implication.
  have row_8 : (d = zero) := by
    apply row_32
    exact row_13
    exact row_10
  -- chapter_81_line_7: GL tag theorem.
  have row_7 := peano_source_041 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_81_line_6: GL tag implication.
  have row_6 : (zero = d) := by
    apply row_7
    exact row_10
  -- chapter_81_line_5: GL tag equality1.
  have row_5 : (mul b d zero) := by
    have equality_source := row_10
    have equality_step_1 := row_6
    have equality_step_2 := row_8
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize d = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_81_line_4: GL tag equality1.
  have row_4 : (mul zero zero c) := by
    have equality_source := row_18
    have equality_step_1 := row_17
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_81_line_3: GL tag symmetry of equality.
  have row_3 : (zero = b) := by
    exact Eq.symm row_17
  -- chapter_81_line_2: GL tag equality1.
  have row_2 : (mul b d c) := by
    have equality_source := row_4
    have equality_step_1 := row_3
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize b = equality_name_2
    generalize d = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_81_line_1: GL tag implication.
  have row_1 : (zero = c) := by
    apply row_19
    exact row_13
    exact row_9
    exact row_5
    exact row_2
  exact row_1

private theorem peano_source_042_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (previous : α)
    (assumption_23 : (mul zero b c))
    (assumption_22 : (∀ («c̃» : α), ((mul zero previous «c̃») → (zero = «c̃»))))
    (assumption_21 : (succ previous b))
    : (zero = c) := by
  -- chapter_82_line_40: GL tag task formulation.
  have row_40 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_82_line_39: GL tag expansion.
  have row_39 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_40)
  -- chapter_82_line_38: GL tag disintegration.
  have row_38 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_39.1
  -- chapter_82_line_37: GL tag expansion.
  have row_37 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_38)
  -- chapter_82_line_36: GL tag disintegration.
  have row_36 : (gl_fXY succ N N) := by
    exact row_37.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_82_line_35: GL tag expansion.
  have row_35 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_36)
  -- chapter_82_line_34: GL tag disintegration.
  have row_34 : (gl_implication0 succ N) := by
    exact row_35.1.1.1
  -- chapter_82_line_33: GL tag expansion.
  have row_33 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_34)
  -- chapter_82_line_32: GL tag disintegration.
  have row_32 : (gl_implication1 succ N) := by
    exact row_35.1.1.2
  -- chapter_82_line_31: GL tag expansion.
  have row_31 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_32)
  -- chapter_82_line_30: GL tag disintegration.
  have row_30 : (N zero) := by
    exact row_37.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_82_line_29: GL tag disintegration.
  have row_29 : (gl_fXYZ mul N N N) := by
    exact row_37.1.1.1.1.2
  -- chapter_82_line_28: GL tag expansion.
  have row_28 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_29)
  -- chapter_82_line_27: GL tag disintegration.
  have row_27 : (gl_implication18 N N N mul) := by
    exact row_28.1.2
  -- chapter_82_line_26: GL tag expansion.
  have row_26 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_27)
  -- chapter_82_line_25: GL tag disintegration.
  have row_25 : (gl_implication25 N zero mul) := by
    exact row_37.1.1.1.2
  -- chapter_82_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_25)
  -- chapter_82_line_23: GL tag task formulation.
  have row_23 : (mul zero b c) := by
    exact assumption_23
  -- chapter_82_line_22: GL tag recursion.
  have row_22 : (∀ («c̃» : α), ((mul zero previous «c̃») → (zero = «c̃»))) := by
    exact assumption_22
  -- chapter_82_line_21: GL tag recursion.
  have row_21 : (succ previous b) := by
    exact assumption_21
  -- chapter_82_line_20: GL tag implication.
  have row_20 : (N previous) := by
    apply row_33
    exact row_21
  -- chapter_82_line_19: GL tag implication.
  have row_19 : (gl_existence1 N zero previous mul) := by
    apply row_26
    exact row_30
    exact row_20
  -- chapter_82_line_18: GL tag expansion.
  have row_18 : (¬ (∀ (a : α), ((N a) → (¬ (mul zero previous a))))) := by
    simpa only [gl_existence1] using (row_19)
  have exists_row_18 : ∃ (a : α), ((N a) ∧ (mul zero previous a)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_18
      intro a counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a, witness_row_18⟩ := exists_row_18
  -- chapter_82_line_17: GL tag disintegration.
  have row_17 : (mul zero previous a) := by
    exact witness_row_18.2
  -- chapter_82_line_16: GL tag implication.
  have row_16 : (zero = a) := by
    apply row_22
    exact row_17
  -- chapter_82_line_15: GL tag implication.
  have row_15 : (N b) := by
    apply row_31
    exact row_21
  -- chapter_82_line_14: GL tag implication.
  have row_14 : (gl_existence1 N b zero mul) := by
    apply row_26
    exact row_15
    exact row_30
  -- chapter_82_line_13: GL tag expansion.
  have row_13 : (¬ (∀ (y : α), ((N y) → (¬ (mul b zero y))))) := by
    simpa only [gl_existence1] using (row_14)
  have exists_row_13 : ∃ (y : α), ((N y) ∧ (mul b zero y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_13
      intro y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨y, witness_row_13⟩ := exists_row_13
  -- chapter_82_line_12: GL tag disintegration.
  have row_12 : (mul b zero y) := by
    exact witness_row_13.2
  -- chapter_82_line_11: GL tag implication.
  have row_11 : (y = zero) := by
    apply row_24
    exact row_15
    exact row_12
  -- chapter_82_line_10: GL tag symmetry of equality.
  have row_10 : (zero = y) := by
    exact Eq.symm row_11
  -- chapter_82_line_9: GL tag symmetry of equality.
  have row_9 : (a = zero) := by
    exact Eq.symm row_16
  -- chapter_82_line_8: GL tag equality2.
  have row_8 : (a = y) := by
    exact Eq.trans row_9 row_10
  -- chapter_82_line_7: GL tag anchor handling.
  have row_7 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_40
  -- chapter_82_line_6: GL tag theorem.
  have row_6 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_82_line_5: GL tag implication.
  have row_5 : (add a zero c) := by
    apply row_6
    exact row_23
    exact row_17
    exact row_21
  -- chapter_82_line_4: GL tag equality1.
  have row_4 : (add y zero c) := by
    have equality_source := row_5
    have equality_step_1 := row_8
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_82_line_3: GL tag theorem.
  have row_3 := peano_source_020 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_82_line_2: GL tag implication.
  have row_2 : (y = c) := by
    apply row_3
    exact row_4
  -- chapter_82_line_1: GL tag equality2.
  have row_1 : (zero = c) := by
    exact Eq.trans row_10 row_2
  exact row_1

theorem peano_source_042
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (b : α) (c : α), ((mul zero b c) → (zero = c))) := by
  intro b
  intro c
  intro premise_1
  have inductionMember : N b := by
    have typingRule := peano_source_042_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b c premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (c : α), ((mul zero zero c) → (zero = c))) := by
    intro c
    intro base_premise_1
    have zeroRule := peano_source_042_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero c base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (c : α), ((mul zero induction_n c) → (zero = c))) → ∀ induction_m, succ induction_n induction_m → (∀ (c : α), ((mul zero induction_m c) → (zero = c))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro c
    intro step_premise_1
    have step_induction_assumption_1 :
        (∀ («c̃» : α), ((mul zero induction_n «c̃») → (zero = «c̃»))) := by
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_042_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_m c induction_n step_premise_1 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (c : α), ((mul zero b c) → (zero = c))) := by
    exact relationalInduction
      (fun induction_value => (∀ (c : α), ((mul zero induction_value c) → (zero = c))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty c premise_1

theorem peano_source_046
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((add a one c) → (succ a c))) := by
  intro a
  intro c
  intro premise_1
  -- chapter_88_line_24: GL tag task formulation.
  have row_24 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_88_line_23: GL tag expansion.
  have row_23 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_24)
  -- chapter_88_line_22: GL tag disintegration.
  have row_22 : (succ zero one) := by
    exact row_23.2
  -- chapter_88_line_21: GL tag disintegration.
  have row_21 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_23.1
  -- chapter_88_line_20: GL tag expansion.
  have row_20 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_21)
  -- chapter_88_line_19: GL tag disintegration.
  have row_19 : (N zero) := by
    exact row_20.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_88_line_18: GL tag disintegration.
  have row_18 : (gl_fXYZ add N N N) := by
    exact row_20.1.1.1.1.1.1.1.1.1.2
  -- chapter_88_line_17: GL tag expansion.
  have row_17 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_18)
  -- chapter_88_line_16: GL tag disintegration.
  have row_16 : (gl_implication11 add N) := by
    exact row_17.1.1.1.1
  -- chapter_88_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_16)
  -- chapter_88_line_14: GL tag disintegration.
  have row_14 : (gl_implication18 N N N add) := by
    exact row_17.1.2
  -- chapter_88_line_13: GL tag expansion.
  have row_13 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_14)
  -- chapter_88_line_12: GL tag disintegration.
  have row_12 : (gl_implication23 N succ add) := by
    exact row_20.1.1.1.1.1.1.2
  -- chapter_88_line_11: GL tag expansion.
  have row_11 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_12)
  -- chapter_88_line_10: GL tag task formulation.
  have row_10 : (add a one c) := by
    exact premise_1
  -- chapter_88_line_9: GL tag implication.
  have row_9 : (N a) := by
    apply row_15
    exact row_10
  -- chapter_88_line_8: GL tag implication.
  have row_8 : (gl_existence1 N a zero add) := by
    apply row_13
    exact row_9
    exact row_19
  -- chapter_88_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (x : α), ((N x) → (¬ (add a zero x))))) := by
    simpa only [gl_existence1] using (row_8)
  have exists_row_7 : ∃ (x : α), ((N x) ∧ (add a zero x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_7⟩ := exists_row_7
  -- chapter_88_line_6: GL tag disintegration.
  have row_6 : (add a zero x) := by
    exact witness_row_7.2
  -- chapter_88_line_5: GL tag implication.
  have row_5 : (succ x c) := by
    apply row_11
    exact row_19
    exact row_22
    exact row_6
    exact row_10
  -- chapter_88_line_4: GL tag theorem.
  have row_4 := peano_source_020 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_88_line_3: GL tag implication.
  have row_3 : (a = x) := by
    apply row_4
    exact row_6
  -- chapter_88_line_2: GL tag symmetry of equality.
  have row_2 : (x = a) := by
    exact Eq.symm row_3
  -- chapter_88_line_1: GL tag equality1.
  have row_1 : (succ a c) := by
    have equality_source := row_5
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize a = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_052_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (assumption_2 : (add a b zero))
    : (N b) := by
  -- chapter_98_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_98_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_98_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_98_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_98_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_98_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_98_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_98_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_98_line_2: GL tag task formulation.
  have row_2 : (add a b zero) := by
    exact assumption_2
  -- chapter_98_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_052_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (assumption_2 : (b = zero))
    : (zero = b) := by
  -- chapter_99_line_2: GL tag recursion.
  have row_2 : (b = zero) := by
    exact assumption_2
  -- chapter_99_line_1: GL tag symmetry of equality.
  have row_1 : (zero = b) := by
    exact Eq.symm row_2
  exact row_1

private theorem peano_source_052_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (previous : α)
    (assumption_13 : (add a b zero))
    (assumption_12 : (succ previous b))
    : (zero = b) := by
  -- chapter_100_line_29: GL tag task formulation.
  have row_29 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_100_line_28: GL tag expansion.
  have row_28 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_29)
  -- chapter_100_line_27: GL tag disintegration.
  have row_27 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_28.1
  -- chapter_100_line_26: GL tag expansion.
  have row_26 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_27)
  -- chapter_100_line_25: GL tag disintegration.
  have row_25 : (gl_fXY succ N N) := by
    exact row_26.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_100_line_24: GL tag expansion.
  have row_24 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_25)
  -- chapter_100_line_23: GL tag disintegration.
  have row_23 : (gl_implication0 succ N) := by
    exact row_24.1.1.1
  -- chapter_100_line_22: GL tag expansion.
  have row_22 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_23)
  -- chapter_100_line_21: GL tag disintegration.
  have row_21 : (gl_fXYZ add N N N) := by
    exact row_26.1.1.1.1.1.1.1.1.1.2
  -- chapter_100_line_20: GL tag expansion.
  have row_20 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_21)
  -- chapter_100_line_19: GL tag disintegration.
  have row_19 : (gl_implication11 add N) := by
    exact row_20.1.1.1.1
  -- chapter_100_line_18: GL tag expansion.
  have row_18 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_19)
  -- chapter_100_line_17: GL tag disintegration.
  have row_17 : (gl_implication18 N N N add) := by
    exact row_20.1.2
  -- chapter_100_line_16: GL tag expansion.
  have row_16 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_17)
  -- chapter_100_line_15: GL tag disintegration.
  have row_15 : (gl_implication9 N zero succ) := by
    exact row_26.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_100_line_14: GL tag expansion.
  have row_14 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_15)
  -- chapter_100_line_13: GL tag task formulation.
  have row_13 : (add a b zero) := by
    exact assumption_13
  -- chapter_100_line_12: GL tag recursion.
  have row_12 : (succ previous b) := by
    exact assumption_12
  -- chapter_100_line_11: GL tag implication.
  have row_11 : (N previous) := by
    apply row_22
    exact row_12
  -- chapter_100_line_10: GL tag implication.
  have row_10 : (N a) := by
    apply row_18
    exact row_13
  -- chapter_100_line_9: GL tag implication.
  have row_9 : (gl_existence1 N a previous add) := by
    apply row_16
    exact row_10
    exact row_11
  -- chapter_100_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (x : α), ((N x) → (¬ (add a previous x))))) := by
    simpa only [gl_existence1] using (row_9)
  have exists_row_8 : ∃ (x : α), ((N x) ∧ (add a previous x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_8⟩ := exists_row_8
  -- chapter_100_line_7: GL tag disintegration.
  have row_7 : (add a previous x) := by
    exact witness_row_8.2
  -- chapter_100_line_6: GL tag disintegration.
  have row_6 : (N x) := by
    exact witness_row_8.1
  -- chapter_100_line_5: GL tag anchor handling.
  have row_5 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_29
  -- chapter_100_line_4: GL tag theorem.
  have row_4 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_100_line_3: GL tag implication.
  have row_3 : (succ x zero) := by
    apply row_4
    exact row_13
    exact row_7
    exact row_12
  -- chapter_100_line_2: GL tag implication.
  have row_2 : (¬ (succ x zero)) := by
    apply row_14
    exact row_6
  -- chapter_100_line_1: GL tag vacuous truth.
  have row_1 : (zero = b) := by
    exact False.elim (row_2 row_3)
  exact row_1

theorem peano_source_052
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α), ((add a b zero) → (zero = b))) := by
  intro a
  intro b
  intro premise_1
  have inductionMember : N b := by
    have typingRule := peano_source_052_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α), ((add a zero zero) → (zero = zero))) := by
    intro a
    intro base_premise_1
    have zeroRule := peano_source_052_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α), ((add a induction_n zero) → (zero = induction_n))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α), ((add a induction_m zero) → (zero = induction_m))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro step_premise_1
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_052_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m induction_n step_premise_1 step_induction_assumption_1
  have inductionProperty : (∀ (a : α), ((add a b zero) → (zero = b))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α), ((add a induction_value zero) → (zero = induction_value))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a premise_1

private theorem peano_source_055_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (c : α)
    (assumption_2 : (mul a zero c))
    : (N a) := by
  -- chapter_105_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_105_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_105_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_105_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_105_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ mul N N N) := by
    exact row_7.1.1.1.1.2
  -- chapter_105_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_105_line_4: GL tag disintegration.
  have row_4 : (gl_implication11 mul N) := by
    exact row_5.1.1.1.1
  -- chapter_105_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_4)
  -- chapter_105_line_2: GL tag task formulation.
  have row_2 : (mul a zero c) := by
    exact assumption_2
  -- chapter_105_line_1: GL tag implication.
  have row_1 : (N a) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_055_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (c : α)
    (assumption_8 : (mul a zero c))
    (assumption_7 : (a = zero))
    : (mul zero a c) := by
  -- chapter_106_line_22: GL tag task formulation.
  have row_22 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_106_line_21: GL tag expansion.
  have row_21 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_22)
  -- chapter_106_line_20: GL tag disintegration.
  have row_20 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_21.1
  -- chapter_106_line_19: GL tag expansion.
  have row_19 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_20)
  -- chapter_106_line_18: GL tag disintegration.
  have row_18 : (gl_fXYZ mul N N N) := by
    exact row_19.1.1.1.1.2
  -- chapter_106_line_17: GL tag expansion.
  have row_17 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_18)
  -- chapter_106_line_16: GL tag disintegration.
  have row_16 : (gl_implication13 mul N) := by
    exact row_17.1.1.2
  -- chapter_106_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_16)
  -- chapter_106_line_14: GL tag disintegration.
  have row_14 : (gl_implication12 mul N) := by
    exact row_17.1.1.1.2
  -- chapter_106_line_13: GL tag expansion.
  have row_13 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_14)
  -- chapter_106_line_12: GL tag disintegration.
  have row_12 : (gl_implication11 mul N) := by
    exact row_17.1.1.1.1
  -- chapter_106_line_11: GL tag expansion.
  have row_11 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_12)
  -- chapter_106_line_10: GL tag disintegration.
  have row_10 : (gl_implication25 N zero mul) := by
    exact row_19.1.1.1.2
  -- chapter_106_line_9: GL tag expansion.
  have row_9 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_10)
  -- chapter_106_line_8: GL tag task formulation.
  have row_8 : (mul a zero c) := by
    exact assumption_8
  -- chapter_106_line_7: GL tag recursion.
  have row_7 : (a = zero) := by
    exact assumption_7
  -- chapter_106_line_6: GL tag implication grouping.
  have row_6 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_11
    have auxiliary_source_2 := row_13
    have auxiliary_source_3 := row_15
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_106_line_5: GL tag implication.
  have row_5 : (gl_and21 a N zero N c N) := by
    apply row_6
    exact row_8
  -- chapter_106_line_4: GL tag expansion.
  have row_4 : (((N a) ∧ (N zero)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_5)
  -- chapter_106_line_3: GL tag disintegration.
  have row_3 : (N a) := by
    exact row_4.1.1
  -- chapter_106_line_2: GL tag symmetry of equality.
  have row_2 : (zero = a) := by
    exact Eq.symm row_7
  -- chapter_106_line_1: GL tag equality1.
  have row_1 : (mul zero a c) := by
    have equality_source := row_8
    have equality_step_1 := row_7
    have equality_step_2 := row_2
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize a = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_055_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (c : α)
    (previous : α)
    (assumption_19 : (mul a zero c))
    (assumption_18 : (∀ («c̃» : α), ((mul previous zero «c̃») → (mul zero previous «c̃»))))
    (assumption_17 : (succ previous a))
    : (mul zero a c) := by
  -- chapter_107_line_40: GL tag task formulation.
  have row_40 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_107_line_39: GL tag expansion.
  have row_39 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_40)
  -- chapter_107_line_38: GL tag disintegration.
  have row_38 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_39.1
  -- chapter_107_line_37: GL tag expansion.
  have row_37 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_38)
  -- chapter_107_line_36: GL tag disintegration.
  have row_36 : (gl_implication25 N zero mul) := by
    exact row_37.1.1.1.2
  -- chapter_107_line_35: GL tag expansion.
  have row_35 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_36)
  -- chapter_107_line_34: GL tag disintegration.
  have row_34 : (gl_implication22 N zero add) := by
    exact row_37.1.1.1.1.1.1.1.2
  -- chapter_107_line_33: GL tag expansion.
  have row_33 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_34)
  -- chapter_107_line_32: GL tag disintegration.
  have row_32 : (gl_fXY succ N N) := by
    exact row_37.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_107_line_31: GL tag expansion.
  have row_31 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_32)
  -- chapter_107_line_30: GL tag disintegration.
  have row_30 : (gl_implication1 succ N) := by
    exact row_31.1.1.2
  -- chapter_107_line_29: GL tag expansion.
  have row_29 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_30)
  -- chapter_107_line_28: GL tag disintegration.
  have row_28 : (gl_implication0 succ N) := by
    exact row_31.1.1.1
  -- chapter_107_line_27: GL tag expansion.
  have row_27 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_28)
  -- chapter_107_line_26: GL tag disintegration.
  have row_26 : (N zero) := by
    exact row_37.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_107_line_25: GL tag disintegration.
  have row_25 : (gl_fXYZ mul N N N) := by
    exact row_37.1.1.1.1.2
  -- chapter_107_line_24: GL tag expansion.
  have row_24 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_25)
  -- chapter_107_line_23: GL tag disintegration.
  have row_23 : (gl_implication13 mul N) := by
    exact row_24.1.1.2
  -- chapter_107_line_22: GL tag expansion.
  have row_22 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_23)
  -- chapter_107_line_21: GL tag disintegration.
  have row_21 : (gl_implication18 N N N mul) := by
    exact row_24.1.2
  -- chapter_107_line_20: GL tag expansion.
  have row_20 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_21)
  -- chapter_107_line_19: GL tag task formulation.
  have row_19 : (mul a zero c) := by
    exact assumption_19
  -- chapter_107_line_18: GL tag recursion.
  have row_18 : (∀ («c̃» : α), ((mul previous zero «c̃») → (mul zero previous «c̃»))) := by
    exact assumption_18
  -- chapter_107_line_17: GL tag recursion.
  have row_17 : (succ previous a) := by
    exact assumption_17
  -- chapter_107_line_16: GL tag implication.
  have row_16 : (N a) := by
    apply row_29
    exact row_17
  -- chapter_107_line_15: GL tag implication.
  have row_15 : (c = zero) := by
    apply row_35
    exact row_16
    exact row_19
  -- chapter_107_line_14: GL tag symmetry of equality.
  have row_14 : (zero = c) := by
    exact Eq.symm row_15
  -- chapter_107_line_13: GL tag implication.
  have row_13 : (N c) := by
    apply row_22
    exact row_19
  -- chapter_107_line_12: GL tag implication.
  have row_12 : (add zero zero c) := by
    apply row_33
    exact row_14
    exact row_26
    exact row_13
  -- chapter_107_line_11: GL tag implication.
  have row_11 : (N previous) := by
    apply row_27
    exact row_17
  -- chapter_107_line_10: GL tag implication.
  have row_10 : (gl_existence1 N previous zero mul) := by
    apply row_20
    exact row_11
    exact row_26
  -- chapter_107_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (d : α), ((N d) → (¬ (mul previous zero d))))) := by
    simpa only [gl_existence1] using (row_10)
  have exists_row_9 : ∃ (d : α), ((N d) ∧ (mul previous zero d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_9⟩ := exists_row_9
  -- chapter_107_line_8: GL tag disintegration.
  have row_8 : (mul previous zero d) := by
    exact witness_row_9.2
  -- chapter_107_line_7: GL tag implication.
  have row_7 : (mul zero previous d) := by
    apply row_18
    exact row_8
  -- chapter_107_line_6: GL tag theorem.
  have row_6 := peano_source_041 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_107_line_5: GL tag implication.
  have row_5 : (zero = d) := by
    apply row_6
    exact row_8
  -- chapter_107_line_4: GL tag equality1.
  have row_4 : (add d zero c) := by
    have equality_source := row_12
    have equality_step_1 := row_5
    revert equality_source
    revert equality_step_1
    generalize zero = equality_name_1
    generalize d = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_107_line_3: GL tag anchor handling.
  have row_3 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_40
  -- chapter_107_line_2: GL tag theorem.
  have row_2 := peano_source_054 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_107_line_1: GL tag implication.
  have row_1 : (mul zero a c) := by
    apply row_2
    exact row_4
    exact row_17
    exact row_7
  exact row_1

theorem peano_source_055
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((mul a zero c) → (mul zero a c))) := by
  intro a
  intro c
  intro premise_1
  have inductionMember : N a := by
    have typingRule := peano_source_055_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a c premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (c : α), ((mul zero zero c) → (mul zero zero c))) := by
    intro c
    intro base_premise_1
    have zeroRule := peano_source_055_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero c base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (c : α), ((mul induction_n zero c) → (mul zero induction_n c))) → ∀ induction_m, succ induction_n induction_m → (∀ (c : α), ((mul induction_m zero c) → (mul zero induction_m c))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro c
    intro step_premise_1
    have step_induction_assumption_1 :
        (∀ («c̃» : α), ((mul induction_n zero «c̃») → (mul zero induction_n «c̃»))) := by
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_055_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_m c induction_n step_premise_1 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (c : α), ((mul a zero c) → (mul zero a c))) := by
    exact relationalInduction
      (fun induction_value => (∀ (c : α), ((mul induction_value zero c) → (mul zero induction_value c))))
      a
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty c premise_1

theorem peano_source_062
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (p : α), ((N p) → (gl_or3 N p succ zero))) := by
  intro p
  intro premise_1
  have or_parent_1 := peano_source_061 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_122_line_1: GL tag or theorem.
  have row_1 : (∀ (p : α), ((N p) → (gl_or3 N p succ zero))) := by
    classical
    intro p
    intro or_parent_premise_1
    simp only [gl_or3]
    by_cases or_case_1 : (gl_inSequence N p succ)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 p or_parent_premise_1 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_063
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (p : α), ((N p) → (gl_or3 N p succ zero))) := by
  intro p
  intro premise_1
  have or_parent_1 := peano_source_061 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_123_line_1: GL tag or theorem.
  have row_1 : (∀ (p : α), ((N p) → (gl_or3 N p succ zero))) := by
    classical
    intro p
    intro or_parent_premise_1
    simp only [gl_or3]
    by_cases or_case_1 : (gl_inSequence N p succ)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 p or_parent_premise_1 or_case_1))
  solve_by_elim [row_1]

private theorem peano_source_004_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (c : α)
    (c₁ : α)
    (d : α)
    (assumption_2 : (add c d c₁))
    : (N d) := by
  -- chapter_8_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_8_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_8_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_8_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_8_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_8_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_8_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_8_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_8_line_2: GL tag task formulation.
  have row_2 : (add c d c₁) := by
    exact assumption_2
  -- chapter_8_line_1: GL tag implication.
  have row_1 : (N d) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_004_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (assumption_31 : (add a b c))
    (assumption_30 : (add a d e))
    (assumption_29 : (add c d c₁))
    (assumption_28 : (d = zero))
    : (add e b c₁) := by
  -- chapter_9_line_50: GL tag task formulation.
  have row_50 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_9_line_49: GL tag expansion.
  have row_49 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_50)
  -- chapter_9_line_48: GL tag disintegration.
  have row_48 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_49.1
  -- chapter_9_line_47: GL tag expansion.
  have row_47 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_48)
  -- chapter_9_line_46: GL tag disintegration.
  have row_46 : (gl_implication21 N zero add) := by
    exact row_47.1.1.1.1.1.1.1.1.2
  -- chapter_9_line_45: GL tag expansion.
  have row_45 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_46)
  -- chapter_9_line_44: GL tag disintegration.
  have row_44 : (N zero) := by
    exact row_47.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_9_line_43: GL tag disintegration.
  have row_43 : (gl_fXYZ add N N N) := by
    exact row_47.1.1.1.1.1.1.1.1.1.2
  -- chapter_9_line_42: GL tag expansion.
  have row_42 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_43)
  -- chapter_9_line_41: GL tag disintegration.
  have row_41 : (gl_implication19 N N add) := by
    exact row_42.2
  -- chapter_9_line_40: GL tag expansion.
  have row_40 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_41)
  -- chapter_9_line_39: GL tag disintegration.
  have row_39 : (gl_implication13 add N) := by
    exact row_42.1.1.2
  -- chapter_9_line_38: GL tag expansion.
  have row_38 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_39)
  -- chapter_9_line_37: GL tag disintegration.
  have row_37 : (gl_implication12 add N) := by
    exact row_42.1.1.1.2
  -- chapter_9_line_36: GL tag expansion.
  have row_36 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_37)
  -- chapter_9_line_35: GL tag disintegration.
  have row_35 : (gl_implication11 add N) := by
    exact row_42.1.1.1.1
  -- chapter_9_line_34: GL tag expansion.
  have row_34 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_35)
  -- chapter_9_line_33: GL tag disintegration.
  have row_33 : (gl_implication18 N N N add) := by
    exact row_42.1.2
  -- chapter_9_line_32: GL tag expansion.
  have row_32 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_33)
  -- chapter_9_line_31: GL tag task formulation.
  have row_31 : (add a b c) := by
    exact assumption_31
  -- chapter_9_line_30: GL tag task formulation.
  have row_30 : (add a d e) := by
    exact assumption_30
  -- chapter_9_line_29: GL tag task formulation.
  have row_29 : (add c d c₁) := by
    exact assumption_29
  -- chapter_9_line_28: GL tag recursion.
  have row_28 : (d = zero) := by
    exact assumption_28
  -- chapter_9_line_27: GL tag equality1.
  have row_27 : (add c zero c₁) := by
    have equality_source := row_29
    have equality_step_1 := row_28
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_9_line_26: GL tag implication grouping.
  have row_26 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_34
    have auxiliary_source_2 := row_36
    have auxiliary_source_3 := row_38
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_9_line_25: GL tag implication.
  have row_25 : (gl_and21 a N b N c N) := by
    apply row_26
    exact row_31
  -- chapter_9_line_24: GL tag expansion.
  have row_24 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_25)
  -- chapter_9_line_23: GL tag disintegration.
  have row_23 : (N b) := by
    exact row_24.1.2
  -- chapter_9_line_22: GL tag disintegration.
  have row_22 : (N c) := by
    exact row_24.2
  -- chapter_9_line_21: GL tag implication.
  have row_21 : (gl_and21 a N d N e N) := by
    apply row_26
    exact row_30
  -- chapter_9_line_20: GL tag expansion.
  have row_20 : (((N a) ∧ (N d)) ∧ (N e)) := by
    simpa only [gl_and21] using (row_21)
  -- chapter_9_line_19: GL tag disintegration.
  have row_19 : (N a) := by
    exact row_20.1.1
  -- chapter_9_line_18: GL tag disintegration.
  have row_18 : (N d) := by
    exact row_20.1.2
  -- chapter_9_line_17: GL tag equality1.
  have row_17 : (add a zero e) := by
    have equality_source := row_30
    have equality_step_1 := row_28
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_9_line_16: GL tag implication.
  have row_16 : (a = e) := by
    apply row_45
    exact row_19
    exact row_17
  -- chapter_9_line_15: GL tag implication.
  have row_15 : (gl_existence1 N b d add) := by
    apply row_32
    exact row_23
    exact row_18
  -- chapter_9_line_14: GL tag implication.
  have row_14 : (gl_existence1 N c zero add) := by
    apply row_32
    exact row_22
    exact row_44
  -- chapter_9_line_13: GL tag expansion.
  have row_13 : (¬ (∀ (d₁ : α), ((N d₁) → (¬ (add c zero d₁))))) := by
    simpa only [gl_existence1] using (row_14)
  have exists_row_13 : ∃ (d₁ : α), ((N d₁) ∧ (add c zero d₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_13
      intro d₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d₁, witness_row_13⟩ := exists_row_13
  -- chapter_9_line_12: GL tag disintegration.
  have row_12 : (add c zero d₁) := by
    exact witness_row_13.2
  -- chapter_9_line_11: GL tag implication.
  have row_11 : (d₁ = c₁) := by
    apply row_40
    exact row_22
    exact row_44
    exact row_12
    exact row_27
  -- chapter_9_line_10: GL tag expansion.
  have row_10 : (¬ (∀ (b₁ : α), ((N b₁) → (¬ (add b d b₁))))) := by
    simpa only [gl_existence1] using (row_15)
  have exists_row_10 : ∃ (b₁ : α), ((N b₁) ∧ (add b d b₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_10
      intro b₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b₁, witness_row_10⟩ := exists_row_10
  -- chapter_9_line_9: GL tag disintegration.
  have row_9 : (add b d b₁) := by
    exact witness_row_10.2
  -- chapter_9_line_8: GL tag symmetry of equality.
  have row_8 : (zero = d) := by
    exact Eq.symm row_28
  -- chapter_9_line_7: GL tag equality1.
  have row_7 : (add c d d₁) := by
    have equality_source := row_12
    have equality_step_1 := row_8
    revert equality_source
    revert equality_step_1
    generalize zero = equality_name_1
    generalize d = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_9_line_6: GL tag equality1.
  have row_6 : (add b zero b₁) := by
    have equality_source := row_9
    have equality_step_1 := row_28
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_9_line_5: GL tag implication.
  have row_5 : (b = b₁) := by
    apply row_45
    exact row_23
    exact row_6
  -- chapter_9_line_4: GL tag theorem.
  have row_4 := peano_source_003 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_9_line_3: GL tag implication.
  have row_3 : (add a b₁ d₁) := by
    apply row_4
    exact row_7
    exact row_31
    exact row_9
  -- chapter_9_line_2: GL tag symmetry of equality.
  have row_2 : (b₁ = b) := by
    exact Eq.symm row_5
  -- chapter_9_line_1: GL tag equality1.
  have row_1 : (add e b c₁) := by
    have equality_source := row_3
    have equality_step_1 := row_16
    have equality_step_2 := row_11
    have equality_step_3 := row_2
    revert equality_source
    revert equality_step_3
    revert equality_step_2
    revert equality_step_1
    generalize a = equality_name_1
    generalize e = equality_name_2
    generalize d₁ = equality_name_3
    generalize c₁ = equality_name_4
    generalize b₁ = equality_name_5
    generalize b = equality_name_6
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_step_3
    cases equality_step_3
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_004_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (previous : α)
    (assumption_31 : (add a b c))
    (assumption_30 : (add a d e))
    (assumption_29 : (add c d c₁))
    (assumption_28 : ((add a b c) → (∀ («c̃» : α), ((add a previous «c̃») → (∀ («d̃» : α), ((add c previous «d̃») → (add «c̃» b «d̃»)))))))
    (assumption_27 : (succ previous d))
    : (add e b c₁) := by
  -- chapter_10_line_51: GL tag task formulation.
  have row_51 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_10_line_50: GL tag expansion.
  have row_50 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_51)
  -- chapter_10_line_49: GL tag disintegration.
  have row_49 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_50.1
  -- chapter_10_line_48: GL tag expansion.
  have row_48 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_49)
  -- chapter_10_line_47: GL tag disintegration.
  have row_47 : (gl_fXYZ add N N N) := by
    exact row_48.1.1.1.1.1.1.1.1.1.2
  -- chapter_10_line_46: GL tag expansion.
  have row_46 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_47)
  -- chapter_10_line_45: GL tag disintegration.
  have row_45 : (gl_implication13 add N) := by
    exact row_46.1.1.2
  -- chapter_10_line_44: GL tag expansion.
  have row_44 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_45)
  -- chapter_10_line_43: GL tag disintegration.
  have row_43 : (gl_implication11 add N) := by
    exact row_46.1.1.1.1
  -- chapter_10_line_42: GL tag expansion.
  have row_42 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_43)
  -- chapter_10_line_41: GL tag disintegration.
  have row_41 : (gl_implication18 N N N add) := by
    exact row_46.1.2
  -- chapter_10_line_40: GL tag expansion.
  have row_40 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_41)
  -- chapter_10_line_39: GL tag disintegration.
  have row_39 : (gl_implication12 add N) := by
    exact row_46.1.1.1.2
  -- chapter_10_line_38: GL tag expansion.
  have row_38 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_39)
  -- chapter_10_line_37: GL tag disintegration.
  have row_37 : (gl_fXY succ N N) := by
    exact row_48.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_10_line_36: GL tag expansion.
  have row_36 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_37)
  -- chapter_10_line_35: GL tag disintegration.
  have row_35 : (gl_implication0 succ N) := by
    exact row_36.1.1.1
  -- chapter_10_line_34: GL tag expansion.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_35)
  -- chapter_10_line_33: GL tag disintegration.
  have row_33 : (gl_implication6 N N succ) := by
    exact row_36.1.2
  -- chapter_10_line_32: GL tag expansion.
  have row_32 : (∀ («x̃» : α), ((N «x̃») → (gl_existence0 N «x̃» succ))) := by
    simpa only [gl_implication6] using (row_33)
  -- chapter_10_line_31: GL tag task formulation.
  have row_31 : (add a b c) := by
    exact assumption_31
  -- chapter_10_line_30: GL tag task formulation.
  have row_30 : (add a d e) := by
    exact assumption_30
  -- chapter_10_line_29: GL tag task formulation.
  have row_29 : (add c d c₁) := by
    exact assumption_29
  -- chapter_10_line_28: GL tag recursion.
  have row_28 : ((add a b c) → (∀ («c̃» : α), ((add a previous «c̃») → (∀ («d̃» : α), ((add c previous «d̃») → (add «c̃» b «d̃»)))))) := by
    exact assumption_28
  -- chapter_10_line_27: GL tag recursion.
  have row_27 : (succ previous d) := by
    exact assumption_27
  -- chapter_10_line_26: GL tag implication.
  have row_26 : (N previous) := by
    apply row_34
    exact row_27
  -- chapter_10_line_25: GL tag implication grouping.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_42
    have auxiliary_source_2 := row_38
    have auxiliary_source_3 := row_44
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_10_line_24: GL tag implication.
  have row_24 : (gl_and21 a N b N c N) := by
    apply row_25
    exact row_31
  -- chapter_10_line_23: GL tag expansion.
  have row_23 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_24)
  -- chapter_10_line_22: GL tag disintegration.
  have row_22 : (N c) := by
    exact row_23.2
  -- chapter_10_line_21: GL tag implication.
  have row_21 : (gl_existence1 N c previous add) := by
    apply row_40
    exact row_22
    exact row_26
  -- chapter_10_line_20: GL tag expansion.
  have row_20 : (¬ (∀ (z : α), ((N z) → (¬ (add c previous z))))) := by
    simpa only [gl_existence1] using (row_21)
  have exists_row_20 : ∃ (z : α), ((N z) ∧ (add c previous z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_20
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_20⟩ := exists_row_20
  -- chapter_10_line_19: GL tag disintegration.
  have row_19 : (add c previous z) := by
    exact witness_row_20.2
  -- chapter_10_line_18: GL tag implication.
  have row_18 : (gl_and21 a N d N e N) := by
    apply row_25
    exact row_30
  -- chapter_10_line_17: GL tag expansion.
  have row_17 : (((N a) ∧ (N d)) ∧ (N e)) := by
    simpa only [gl_and21] using (row_18)
  -- chapter_10_line_16: GL tag disintegration.
  have row_16 : (N a) := by
    exact row_17.1.1
  -- chapter_10_line_15: GL tag implication.
  have row_15 : (gl_existence1 N a previous add) := by
    apply row_40
    exact row_16
    exact row_26
  -- chapter_10_line_14: GL tag expansion.
  have row_14 : (¬ (∀ (x : α), ((N x) → (¬ (add a previous x))))) := by
    simpa only [gl_existence1] using (row_15)
  have exists_row_14 : ∃ (x : α), ((N x) ∧ (add a previous x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_14
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_14⟩ := exists_row_14
  -- chapter_10_line_13: GL tag disintegration.
  have row_13 : (add a previous x) := by
    exact witness_row_14.2
  -- chapter_10_line_12: GL tag implication.
  have row_12 : (add x b z) := by
    apply row_28
    exact row_31
    exact row_13
    exact row_19
  -- chapter_10_line_11: GL tag implication.
  have row_11 : (N b) := by
    apply row_38
    exact row_31
  -- chapter_10_line_10: GL tag implication.
  have row_10 : (gl_existence0 N b succ) := by
    apply row_32
    exact row_11
  -- chapter_10_line_9: GL tag theorem.
  have row_9 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_10_line_8: GL tag implication.
  have row_8 : (succ z c₁) := by
    apply row_9
    exact row_29
    exact row_19
    exact row_27
  -- chapter_10_line_7: GL tag implication.
  have row_7 : (succ x e) := by
    apply row_9
    exact row_30
    exact row_13
    exact row_27
  -- chapter_10_line_6: GL tag expansion.
  have row_6 : (¬ (∀ (y : α), ((N y) → (¬ (succ b y))))) := by
    simpa only [gl_existence0] using (row_10)
  have exists_row_6 : ∃ (y : α), ((N y) ∧ (succ b y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_6
      intro y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨y, witness_row_6⟩ := exists_row_6
  -- chapter_10_line_5: GL tag disintegration.
  have row_5 : (succ b y) := by
    exact witness_row_6.2
  -- chapter_10_line_4: GL tag theorem.
  have row_4 := peano_source_001 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_10_line_3: GL tag implication.
  have row_3 : (add x y c₁) := by
    apply row_4
    exact row_12
    exact row_5
    exact row_8
  -- chapter_10_line_2: GL tag theorem.
  have row_2 := peano_source_002 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_10_line_1: GL tag implication.
  have row_1 : (add e b c₁) := by
    apply row_2
    exact row_3
    exact row_7
    exact row_5
  exact row_1

theorem peano_source_004
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (d : α) (e : α), ((add a d e) → (∀ (c₁ : α), ((add c d c₁) → (add e b c₁))))))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro d
  intro e
  intro premise_2
  intro c₁
  intro premise_3
  have inductionMember : N d := by
    have typingRule := peano_source_004_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule c c₁ d premise_3
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (e : α), ((add a zero e) → (∀ (c₁ : α), ((add c zero c₁) → (add e b c₁))))))) := by
    intro a
    intro b
    intro c
    intro base_premise_1
    intro e
    intro base_premise_2
    intro c₁
    intro base_premise_3
    have zeroRule := peano_source_004_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a b c c₁ zero e base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (e : α), ((add a induction_n e) → (∀ (c₁ : α), ((add c induction_n c₁) → (add e b c₁))))))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (e : α), ((add a induction_m e) → (∀ (c₁ : α), ((add c induction_m c₁) → (add e b c₁))))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro b
    intro c
    intro step_premise_1
    intro e
    intro step_premise_2
    intro c₁
    intro step_premise_3
    have step_induction_assumption_1 :
        ((add a b c) → (∀ («c̃» : α), ((add a induction_n «c̃») → (∀ («d̃» : α), ((add c induction_n «d̃») → (add «c̃» b «d̃»)))))) := by
      intro step_induction_assumption_1_premise_1
      intro «c̃»
      intro step_induction_assumption_1_premise_2
      intro «d̃»
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_004_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a b c c₁ induction_m e induction_n step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (e : α), ((add a d e) → (∀ (c₁ : α), ((add c d c₁) → (add e b c₁))))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (e : α), ((add a induction_value e) → (∀ (c₁ : α), ((add c induction_value c₁) → (add e b c₁))))))))
      d
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a b c premise_1 e premise_2 c₁ premise_3

private theorem peano_source_018_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c₁ : α)
    (d : α)
    (assumption_2 : (mul d b c₁))
    : (N b) := by
  -- chapter_28_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_28_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_28_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_28_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_28_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ mul N N N) := by
    exact row_7.1.1.1.1.2
  -- chapter_28_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_28_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 mul N) := by
    exact row_5.1.1.1.2
  -- chapter_28_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_28_line_2: GL tag task formulation.
  have row_2 : (mul d b c₁) := by
    exact assumption_2
  -- chapter_28_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_018_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (d₁ : α)
    (e : α)
    (assumption_38 : (add e c₁ d₁))
    (assumption_37 : (add a b c))
    (assumption_36 : (mul d a e))
    (assumption_35 : (mul d b c₁))
    (assumption_34 : (b = zero))
    : (mul d c d₁) := by
  -- chapter_29_line_67: GL tag task formulation.
  have row_67 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_29_line_66: GL tag expansion.
  have row_66 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_67)
  -- chapter_29_line_65: GL tag disintegration.
  have row_65 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_66.1
  -- chapter_29_line_64: GL tag expansion.
  have row_64 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_65)
  -- chapter_29_line_63: GL tag disintegration.
  have row_63 : (gl_fXYZ mul N N N) := by
    exact row_64.1.1.1.1.2
  -- chapter_29_line_62: GL tag expansion.
  have row_62 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_63)
  -- chapter_29_line_61: GL tag disintegration.
  have row_61 : (gl_implication13 mul N) := by
    exact row_62.1.1.2
  -- chapter_29_line_60: GL tag expansion.
  have row_60 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_61)
  -- chapter_29_line_59: GL tag disintegration.
  have row_59 : (gl_implication12 mul N) := by
    exact row_62.1.1.1.2
  -- chapter_29_line_58: GL tag expansion.
  have row_58 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_59)
  -- chapter_29_line_57: GL tag disintegration.
  have row_57 : (gl_implication11 mul N) := by
    exact row_62.1.1.1.1
  -- chapter_29_line_56: GL tag expansion.
  have row_56 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_57)
  -- chapter_29_line_55: GL tag disintegration.
  have row_55 : (gl_implication25 N zero mul) := by
    exact row_64.1.1.1.2
  -- chapter_29_line_54: GL tag expansion.
  have row_54 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_55)
  -- chapter_29_line_53: GL tag disintegration.
  have row_53 : (N zero) := by
    exact row_64.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_29_line_52: GL tag disintegration.
  have row_52 : (gl_fXYZ add N N N) := by
    exact row_64.1.1.1.1.1.1.1.1.1.2
  -- chapter_29_line_51: GL tag expansion.
  have row_51 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_52)
  -- chapter_29_line_50: GL tag disintegration.
  have row_50 : (gl_implication19 N N add) := by
    exact row_51.2
  -- chapter_29_line_49: GL tag expansion.
  have row_49 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_50)
  -- chapter_29_line_48: GL tag disintegration.
  have row_48 : (gl_implication18 N N N add) := by
    exact row_51.1.2
  -- chapter_29_line_47: GL tag expansion.
  have row_47 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_48)
  -- chapter_29_line_46: GL tag disintegration.
  have row_46 : (gl_implication13 add N) := by
    exact row_51.1.1.2
  -- chapter_29_line_45: GL tag expansion.
  have row_45 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_46)
  -- chapter_29_line_44: GL tag disintegration.
  have row_44 : (gl_implication12 add N) := by
    exact row_51.1.1.1.2
  -- chapter_29_line_43: GL tag expansion.
  have row_43 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_44)
  -- chapter_29_line_42: GL tag disintegration.
  have row_42 : (gl_implication11 add N) := by
    exact row_51.1.1.1.1
  -- chapter_29_line_41: GL tag expansion.
  have row_41 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_42)
  -- chapter_29_line_40: GL tag disintegration.
  have row_40 : (gl_implication21 N zero add) := by
    exact row_64.1.1.1.1.1.1.1.1.2
  -- chapter_29_line_39: GL tag expansion.
  have row_39 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_40)
  -- chapter_29_line_38: GL tag task formulation.
  have row_38 : (add e c₁ d₁) := by
    exact assumption_38
  -- chapter_29_line_37: GL tag task formulation.
  have row_37 : (add a b c) := by
    exact assumption_37
  -- chapter_29_line_36: GL tag task formulation.
  have row_36 : (mul d a e) := by
    exact assumption_36
  -- chapter_29_line_35: GL tag task formulation.
  have row_35 : (mul d b c₁) := by
    exact assumption_35
  -- chapter_29_line_34: GL tag recursion.
  have row_34 : (b = zero) := by
    exact assumption_34
  -- chapter_29_line_33: GL tag equality1.
  have row_33 : (mul d zero c₁) := by
    have equality_source := row_35
    have equality_step_1 := row_34
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_29_line_32: GL tag implication grouping.
  have row_32 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_41
    have auxiliary_source_2 := row_43
    have auxiliary_source_3 := row_45
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_29_line_31: GL tag implication grouping.
  have row_31 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_56
    have auxiliary_source_2 := row_58
    have auxiliary_source_3 := row_60
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_29_line_30: GL tag implication.
  have row_30 : (gl_and21 d N a N e N) := by
    apply row_31
    exact row_36
  -- chapter_29_line_29: GL tag expansion.
  have row_29 : (((N d) ∧ (N a)) ∧ (N e)) := by
    simpa only [gl_and21] using (row_30)
  -- chapter_29_line_28: GL tag disintegration.
  have row_28 : (N d) := by
    exact row_29.1.1
  -- chapter_29_line_27: GL tag implication.
  have row_27 : (c₁ = zero) := by
    apply row_54
    exact row_28
    exact row_33
  -- chapter_29_line_26: GL tag implication.
  have row_26 : (gl_and21 a N b N c N) := by
    apply row_32
    exact row_37
  -- chapter_29_line_25: GL tag equality1.
  have row_25 : (add a zero c) := by
    have equality_source := row_37
    have equality_step_1 := row_34
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_29_line_24: GL tag implication.
  have row_24 : (gl_and21 e N c₁ N d₁ N) := by
    apply row_32
    exact row_38
  -- chapter_29_line_23: GL tag expansion.
  have row_23 : (((N e) ∧ (N c₁)) ∧ (N d₁)) := by
    simpa only [gl_and21] using (row_24)
  -- chapter_29_line_22: GL tag disintegration.
  have row_22 : (N d₁) := by
    exact row_23.2
  -- chapter_29_line_21: GL tag implication.
  have row_21 : (gl_existence1 N d₁ zero add) := by
    apply row_47
    exact row_22
    exact row_53
  -- chapter_29_line_20: GL tag expansion.
  have row_20 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_26)
  -- chapter_29_line_19: GL tag disintegration.
  have row_19 : (N a) := by
    exact row_20.1.1
  -- chapter_29_line_18: GL tag disintegration.
  have row_18 : (N b) := by
    exact row_20.1.2
  -- chapter_29_line_17: GL tag implication.
  have row_17 : (a = c) := by
    apply row_39
    exact row_19
    exact row_25
  -- chapter_29_line_16: GL tag expansion.
  have row_16 : (¬ (∀ (e₁ : α), ((N e₁) → (¬ (add d₁ zero e₁))))) := by
    simpa only [gl_existence1] using (row_21)
  have exists_row_16 : ∃ (e₁ : α), ((N e₁) ∧ (add d₁ zero e₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_16
      intro e₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e₁, witness_row_16⟩ := exists_row_16
  -- chapter_29_line_15: GL tag disintegration.
  have row_15 : (add d₁ zero e₁) := by
    exact witness_row_16.2
  -- chapter_29_line_14: GL tag implication.
  have row_14 : (gl_existence1 N d₁ b add) := by
    apply row_47
    exact row_22
    exact row_18
  -- chapter_29_line_13: GL tag expansion.
  have row_13 : (¬ (∀ (a₁ : α), ((N a₁) → (¬ (add d₁ b a₁))))) := by
    simpa only [gl_existence1] using (row_14)
  have exists_row_13 : ∃ (a₁ : α), ((N a₁) ∧ (add d₁ b a₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_13
      intro a₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a₁, witness_row_13⟩ := exists_row_13
  -- chapter_29_line_12: GL tag disintegration.
  have row_12 : (add d₁ b a₁) := by
    exact witness_row_13.2
  -- chapter_29_line_11: GL tag symmetry of equality.
  have row_11 : (zero = b) := by
    exact Eq.symm row_34
  -- chapter_29_line_10: GL tag equality1.
  have row_10 : (add d₁ b e₁) := by
    have equality_source := row_15
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize zero = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_29_line_9: GL tag implication.
  have row_9 : (a₁ = e₁) := by
    apply row_49
    exact row_22
    exact row_18
    exact row_12
    exact row_10
  -- chapter_29_line_8: GL tag equality1.
  have row_8 : (add d₁ zero a₁) := by
    have equality_source := row_12
    have equality_step_1 := row_34
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_29_line_7: GL tag symmetry of equality.
  have row_7 : (zero = c₁) := by
    exact Eq.symm row_27
  -- chapter_29_line_6: GL tag equality1.
  have row_6 : (add d₁ c₁ e₁) := by
    have equality_source := row_8
    have equality_step_1 := row_7
    have equality_step_2 := row_9
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize c₁ = equality_name_2
    generalize a₁ = equality_name_3
    generalize e₁ = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_29_line_5: GL tag implication.
  have row_5 : (d₁ = e₁) := by
    apply row_39
    exact row_22
    exact row_15
  -- chapter_29_line_4: GL tag equality1.
  have row_4 : (add e c₁ e₁) := by
    have equality_source := row_38
    have equality_step_1 := row_5
    revert equality_source
    revert equality_step_1
    generalize d₁ = equality_name_1
    generalize e₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_29_line_3: GL tag theorem.
  have row_3 := peano_source_016 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_29_line_2: GL tag implication.
  have row_2 : (e = d₁) := by
    apply row_3
    exact row_4
    exact row_6
  -- chapter_29_line_1: GL tag equality1.
  have row_1 : (mul d c d₁) := by
    have equality_source := row_36
    have equality_step_1 := row_17
    have equality_step_2 := row_2
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize a = equality_name_1
    generalize c = equality_name_2
    generalize e = equality_name_3
    generalize d₁ = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_018_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (d₁ : α)
    (e : α)
    (previous : α)
    (assumption_44 : (add e c₁ d₁))
    (assumption_43 : (add a b c))
    (assumption_42 : (mul d a e))
    (assumption_41 : (mul d b c₁))
    (assumption_40 : (∀ («d̃» : α) («ẽ» : α), ((add e «d̃» «ẽ») → (∀ («c̃» : α), ((add a previous «c̃») → ((mul d a e) → ((mul d previous «d̃») → (mul d «c̃» «ẽ»))))))))
    (assumption_39 : (succ previous b))
    : (mul d c d₁) := by
  -- chapter_30_line_76: GL tag task formulation.
  have row_76 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_30_line_75: GL tag expansion.
  have row_75 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_76)
  -- chapter_30_line_74: GL tag disintegration.
  have row_74 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_75.1
  -- chapter_30_line_73: GL tag expansion.
  have row_73 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_74)
  -- chapter_30_line_72: GL tag disintegration.
  have row_72 : (gl_implication28 N succ mul add) := by
    exact row_73.2
  -- chapter_30_line_71: GL tag expansion.
  have row_71 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((mul «ã» «x̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «ỹ» «d̃») → (add «c̃» «ã» «d̃»))))))))) := by
    simpa only [gl_implication28] using (row_72)
  -- chapter_30_line_70: GL tag disintegration.
  have row_70 : (gl_fXY succ N N) := by
    exact row_73.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_30_line_69: GL tag expansion.
  have row_69 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_70)
  -- chapter_30_line_68: GL tag disintegration.
  have row_68 : (gl_implication0 succ N) := by
    exact row_69.1.1.1
  -- chapter_30_line_67: GL tag expansion.
  have row_67 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_68)
  -- chapter_30_line_66: GL tag disintegration.
  have row_66 : (gl_fXYZ add N N N) := by
    exact row_73.1.1.1.1.1.1.1.1.1.2
  -- chapter_30_line_65: GL tag expansion.
  have row_65 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_66)
  -- chapter_30_line_64: GL tag disintegration.
  have row_64 : (gl_implication12 add N) := by
    exact row_65.1.1.1.2
  -- chapter_30_line_63: GL tag expansion.
  have row_63 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_64)
  -- chapter_30_line_62: GL tag disintegration.
  have row_62 : (gl_implication11 add N) := by
    exact row_65.1.1.1.1
  -- chapter_30_line_61: GL tag expansion.
  have row_61 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_62)
  -- chapter_30_line_60: GL tag disintegration.
  have row_60 : (gl_implication18 N N N add) := by
    exact row_65.1.2
  -- chapter_30_line_59: GL tag expansion.
  have row_59 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_60)
  -- chapter_30_line_58: GL tag disintegration.
  have row_58 : (gl_implication19 N N add) := by
    exact row_65.2
  -- chapter_30_line_57: GL tag expansion.
  have row_57 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_58)
  -- chapter_30_line_56: GL tag disintegration.
  have row_56 : (gl_implication13 add N) := by
    exact row_65.1.1.2
  -- chapter_30_line_55: GL tag expansion.
  have row_55 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_56)
  -- chapter_30_line_54: GL tag disintegration.
  have row_54 : (gl_fXYZ mul N N N) := by
    exact row_73.1.1.1.1.2
  -- chapter_30_line_53: GL tag expansion.
  have row_53 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_54)
  -- chapter_30_line_52: GL tag disintegration.
  have row_52 : (gl_implication13 mul N) := by
    exact row_53.1.1.2
  -- chapter_30_line_51: GL tag expansion.
  have row_51 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_52)
  -- chapter_30_line_50: GL tag disintegration.
  have row_50 : (gl_implication12 mul N) := by
    exact row_53.1.1.1.2
  -- chapter_30_line_49: GL tag expansion.
  have row_49 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_50)
  -- chapter_30_line_48: GL tag disintegration.
  have row_48 : (gl_implication11 mul N) := by
    exact row_53.1.1.1.1
  -- chapter_30_line_47: GL tag expansion.
  have row_47 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_48)
  -- chapter_30_line_46: GL tag disintegration.
  have row_46 : (gl_implication18 N N N mul) := by
    exact row_53.1.2
  -- chapter_30_line_45: GL tag expansion.
  have row_45 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_46)
  -- chapter_30_line_44: GL tag task formulation.
  have row_44 : (add e c₁ d₁) := by
    exact assumption_44
  -- chapter_30_line_43: GL tag task formulation.
  have row_43 : (add a b c) := by
    exact assumption_43
  -- chapter_30_line_42: GL tag task formulation.
  have row_42 : (mul d a e) := by
    exact assumption_42
  -- chapter_30_line_41: GL tag task formulation.
  have row_41 : (mul d b c₁) := by
    exact assumption_41
  -- chapter_30_line_40: GL tag recursion.
  have row_40 : (∀ («d̃» : α) («ẽ» : α), ((add e «d̃» «ẽ») → (∀ («c̃» : α), ((add a previous «c̃») → ((mul d a e) → ((mul d previous «d̃») → (mul d «c̃» «ẽ»))))))) := by
    exact assumption_40
  -- chapter_30_line_39: GL tag recursion.
  have row_39 : (succ previous b) := by
    exact assumption_39
  -- chapter_30_line_38: GL tag implication grouping.
  have row_38 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_47
    have auxiliary_source_2 := row_49
    have auxiliary_source_3 := row_51
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_30_line_37: GL tag theorem.
  have row_37 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_30_line_36: GL tag implication.
  have row_36 : (gl_and21 d N a N e N) := by
    apply row_38
    exact row_42
  -- chapter_30_line_35: GL tag expansion.
  have row_35 : (((N d) ∧ (N a)) ∧ (N e)) := by
    simpa only [gl_and21] using (row_36)
  -- chapter_30_line_34: GL tag disintegration.
  have row_34 : (N d) := by
    exact row_35.1.1
  -- chapter_30_line_33: GL tag disintegration.
  have row_33 : (N e) := by
    exact row_35.2
  -- chapter_30_line_32: GL tag implication grouping.
  have row_32 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_61
    have auxiliary_source_2 := row_63
    have auxiliary_source_3 := row_55
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_30_line_31: GL tag implication.
  have row_31 : (gl_and21 a N b N c N) := by
    apply row_32
    exact row_43
  -- chapter_30_line_30: GL tag implication.
  have row_30 : (N previous) := by
    apply row_67
    exact row_39
  -- chapter_30_line_29: GL tag expansion.
  have row_29 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_31)
  -- chapter_30_line_28: GL tag disintegration.
  have row_28 : (N a) := by
    exact row_29.1.1
  -- chapter_30_line_27: GL tag implication.
  have row_27 : (gl_existence1 N a previous add) := by
    apply row_59
    exact row_28
    exact row_30
  -- chapter_30_line_26: GL tag expansion.
  have row_26 : (¬ (∀ (x : α), ((N x) → (¬ (add a previous x))))) := by
    simpa only [gl_existence1] using (row_27)
  have exists_row_26 : ∃ (x : α), ((N x) ∧ (add a previous x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_26
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_26⟩ := exists_row_26
  -- chapter_30_line_25: GL tag disintegration.
  have row_25 : (add a previous x) := by
    exact witness_row_26.2
  -- chapter_30_line_24: GL tag disintegration.
  have row_24 : (N x) := by
    exact witness_row_26.1
  -- chapter_30_line_23: GL tag implication.
  have row_23 : (gl_existence1 N d previous mul) := by
    apply row_45
    exact row_34
    exact row_30
  -- chapter_30_line_22: GL tag expansion.
  have row_22 : (¬ (∀ (b₁ : α), ((N b₁) → (¬ (mul d previous b₁))))) := by
    simpa only [gl_existence1] using (row_23)
  have exists_row_22 : ∃ (b₁ : α), ((N b₁) ∧ (mul d previous b₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_22
      intro b₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b₁, witness_row_22⟩ := exists_row_22
  -- chapter_30_line_21: GL tag disintegration.
  have row_21 : (N b₁) := by
    exact witness_row_22.1
  -- chapter_30_line_20: GL tag disintegration.
  have row_20 : (mul d previous b₁) := by
    exact witness_row_22.2
  -- chapter_30_line_19: GL tag implication.
  have row_19 : (gl_existence1 N e b₁ add) := by
    apply row_59
    exact row_33
    exact row_21
  -- chapter_30_line_18: GL tag expansion.
  have row_18 : (¬ (∀ (a₁ : α), ((N a₁) → (¬ (add e b₁ a₁))))) := by
    simpa only [gl_existence1] using (row_19)
  have exists_row_18 : ∃ (a₁ : α), ((N a₁) ∧ (add e b₁ a₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_18
      intro a₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a₁, witness_row_18⟩ := exists_row_18
  -- chapter_30_line_17: GL tag disintegration.
  have row_17 : (add e b₁ a₁) := by
    exact witness_row_18.2
  -- chapter_30_line_16: GL tag implication.
  have row_16 : (mul d x a₁) := by
    apply row_40
    exact row_17
    exact row_25
    exact row_42
    exact row_20
  -- chapter_30_line_15: GL tag implication.
  have row_15 : (succ x c) := by
    apply row_37
    exact row_43
    exact row_25
    exact row_39
  -- chapter_30_line_14: GL tag implication.
  have row_14 : (N c) := by
    apply row_55
    exact row_43
  -- chapter_30_line_13: GL tag implication.
  have row_13 : (gl_existence1 N d c mul) := by
    apply row_45
    exact row_34
    exact row_14
  -- chapter_30_line_12: GL tag expansion.
  have row_12 : (¬ (∀ (e₁ : α), ((N e₁) → (¬ (mul d c e₁))))) := by
    simpa only [gl_existence1] using (row_13)
  have exists_row_12 : ∃ (e₁ : α), ((N e₁) ∧ (mul d c e₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_12
      intro e₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e₁, witness_row_12⟩ := exists_row_12
  -- chapter_30_line_11: GL tag disintegration.
  have row_11 : (mul d c e₁) := by
    exact witness_row_12.2
  -- chapter_30_line_10: GL tag implication.
  have row_10 : (add a₁ d e₁) := by
    apply row_71
    exact row_24
    exact row_15
    exact row_16
    exact row_11
  -- chapter_30_line_9: GL tag theorem.
  have row_9 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_30_line_8: GL tag implication.
  have row_8 : (add b₁ d c₁) := by
    apply row_9
    exact row_41
    exact row_20
    exact row_39
  -- chapter_30_line_7: GL tag theorem.
  have row_7 := peano_source_003 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_30_line_6: GL tag implication.
  have row_6 : (add e c₁ e₁) := by
    apply row_7
    exact row_10
    exact row_17
    exact row_8
  -- chapter_30_line_5: GL tag implication.
  have row_5 : (gl_and21 d N b N c₁ N) := by
    apply row_38
    exact row_41
  -- chapter_30_line_4: GL tag expansion.
  have row_4 : (((N d) ∧ (N b)) ∧ (N c₁)) := by
    simpa only [gl_and21] using (row_5)
  -- chapter_30_line_3: GL tag disintegration.
  have row_3 : (N c₁) := by
    exact row_4.2
  -- chapter_30_line_2: GL tag implication.
  have row_2 : (e₁ = d₁) := by
    apply row_57
    exact row_33
    exact row_3
    exact row_6
    exact row_44
  -- chapter_30_line_1: GL tag equality1.
  have row_1 : (mul d c d₁) := by
    have equality_source := row_11
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize e₁ = equality_name_1
    generalize d₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_018
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (e : α) (c₁ : α) (d₁ : α), ((add e c₁ d₁) → (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (d : α), ((mul d a e) → ((mul d b c₁) → (mul d c d₁)))))))) := by
  intro e
  intro c₁
  intro d₁
  intro premise_1
  intro a
  intro b
  intro c
  intro premise_2
  intro d
  intro premise_3
  intro premise_4
  have inductionMember : N b := by
    have typingRule := peano_source_018_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b c₁ d premise_4
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (e : α) (c₁ : α) (d₁ : α), ((add e c₁ d₁) → (∀ (a : α) (c : α), ((add a zero c) → (∀ (d : α), ((mul d a e) → ((mul d zero c₁) → (mul d c d₁)))))))) := by
    intro e
    intro c₁
    intro d₁
    intro base_premise_1
    intro a
    intro c
    intro base_premise_2
    intro d
    intro base_premise_3
    intro base_premise_4
    have zeroRule := peano_source_018_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero c c₁ d d₁ e base_premise_1 base_premise_2 base_premise_3 base_premise_4 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (e : α) (c₁ : α) (d₁ : α), ((add e c₁ d₁) → (∀ (a : α) (c : α), ((add a induction_n c) → (∀ (d : α), ((mul d a e) → ((mul d induction_n c₁) → (mul d c d₁)))))))) → ∀ induction_m, succ induction_n induction_m → (∀ (e : α) (c₁ : α) (d₁ : α), ((add e c₁ d₁) → (∀ (a : α) (c : α), ((add a induction_m c) → (∀ (d : α), ((mul d a e) → ((mul d induction_m c₁) → (mul d c d₁)))))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro e
    intro c₁
    intro d₁
    intro step_premise_1
    intro a
    intro c
    intro step_premise_2
    intro d
    intro step_premise_3
    intro step_premise_4
    have step_induction_assumption_1 :
        (∀ («d̃» : α) («ẽ» : α), ((add e «d̃» «ẽ») → (∀ («c̃» : α), ((add a induction_n «c̃») → ((mul d a e) → ((mul d induction_n «d̃») → (mul d «c̃» «ẽ»))))))) := by
      intro «d̃»
      intro «ẽ»
      intro step_induction_assumption_1_premise_1
      intro «c̃»
      intro step_induction_assumption_1_premise_2
      intro step_induction_assumption_1_premise_3
      intro step_induction_assumption_1_premise_4
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3, step_induction_assumption_1_premise_4]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_018_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m c c₁ d d₁ e induction_n step_premise_1 step_premise_2 step_premise_3 step_premise_4 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (e : α) (c₁ : α) (d₁ : α), ((add e c₁ d₁) → (∀ (a : α) (c : α), ((add a b c) → (∀ (d : α), ((mul d a e) → ((mul d b c₁) → (mul d c d₁)))))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (e : α) (c₁ : α) (d₁ : α), ((add e c₁ d₁) → (∀ (a : α) (c : α), ((add a induction_value c) → (∀ (d : α), ((mul d a e) → ((mul d induction_value c₁) → (mul d c d₁)))))))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty e c₁ d₁ premise_1 a c premise_2 d premise_3 premise_4

private theorem peano_source_019_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c₁ : α)
    (d : α)
    (assumption_2 : (add b d c₁))
    : (N d) := by
  -- chapter_31_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_31_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_31_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_31_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_31_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_31_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_31_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_31_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_31_line_2: GL tag task formulation.
  have row_2 : (add b d c₁) := by
    exact assumption_2
  -- chapter_31_line_1: GL tag implication.
  have row_1 : (N d) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_019_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (d₁ : α)
    (e : α)
    (assumption_31 : (mul a b c))
    (assumption_30 : (mul a d e))
    (assumption_29 : (mul a c₁ d₁))
    (assumption_28 : (add b d c₁))
    (assumption_27 : (d = zero))
    : (add c e d₁) := by
  -- chapter_32_line_53: GL tag task formulation.
  have row_53 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_32_line_52: GL tag expansion.
  have row_52 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_53)
  -- chapter_32_line_51: GL tag disintegration.
  have row_51 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_52.1
  -- chapter_32_line_50: GL tag expansion.
  have row_50 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_51)
  -- chapter_32_line_49: GL tag disintegration.
  have row_49 : (gl_implication21 N zero add) := by
    exact row_50.1.1.1.1.1.1.1.1.2
  -- chapter_32_line_48: GL tag expansion.
  have row_48 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_49)
  -- chapter_32_line_47: GL tag disintegration.
  have row_47 : (gl_implication25 N zero mul) := by
    exact row_50.1.1.1.2
  -- chapter_32_line_46: GL tag expansion.
  have row_46 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_47)
  -- chapter_32_line_45: GL tag disintegration.
  have row_45 : (gl_fXYZ mul N N N) := by
    exact row_50.1.1.1.1.2
  -- chapter_32_line_44: GL tag expansion.
  have row_44 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_45)
  -- chapter_32_line_43: GL tag disintegration.
  have row_43 : (gl_implication19 N N mul) := by
    exact row_44.2
  -- chapter_32_line_42: GL tag expansion.
  have row_42 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((mul «ã» «b̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_43)
  -- chapter_32_line_41: GL tag disintegration.
  have row_41 : (gl_implication13 mul N) := by
    exact row_44.1.1.2
  -- chapter_32_line_40: GL tag expansion.
  have row_40 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_41)
  -- chapter_32_line_39: GL tag disintegration.
  have row_39 : (gl_implication12 mul N) := by
    exact row_44.1.1.1.2
  -- chapter_32_line_38: GL tag expansion.
  have row_38 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_39)
  -- chapter_32_line_37: GL tag disintegration.
  have row_37 : (gl_implication11 mul N) := by
    exact row_44.1.1.1.1
  -- chapter_32_line_36: GL tag expansion.
  have row_36 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_37)
  -- chapter_32_line_35: GL tag disintegration.
  have row_35 : (gl_fXYZ add N N N) := by
    exact row_50.1.1.1.1.1.1.1.1.1.2
  -- chapter_32_line_34: GL tag expansion.
  have row_34 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_35)
  -- chapter_32_line_33: GL tag disintegration.
  have row_33 : (gl_implication18 N N N add) := by
    exact row_34.1.2
  -- chapter_32_line_32: GL tag expansion.
  have row_32 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_33)
  -- chapter_32_line_31: GL tag task formulation.
  have row_31 : (mul a b c) := by
    exact assumption_31
  -- chapter_32_line_30: GL tag task formulation.
  have row_30 : (mul a d e) := by
    exact assumption_30
  -- chapter_32_line_29: GL tag task formulation.
  have row_29 : (mul a c₁ d₁) := by
    exact assumption_29
  -- chapter_32_line_28: GL tag task formulation.
  have row_28 : (add b d c₁) := by
    exact assumption_28
  -- chapter_32_line_27: GL tag recursion.
  have row_27 : (d = zero) := by
    exact assumption_27
  -- chapter_32_line_26: GL tag equality1.
  have row_26 : (add b zero c₁) := by
    have equality_source := row_28
    have equality_step_1 := row_27
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_32_line_25: GL tag implication grouping.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_36
    have auxiliary_source_2 := row_38
    have auxiliary_source_3 := row_40
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_32_line_24: GL tag implication.
  have row_24 : (gl_and21 a N b N c N) := by
    apply row_25
    exact row_31
  -- chapter_32_line_23: GL tag expansion.
  have row_23 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_24)
  -- chapter_32_line_22: GL tag disintegration.
  have row_22 : (N b) := by
    exact row_23.1.2
  -- chapter_32_line_21: GL tag disintegration.
  have row_21 : (N c) := by
    exact row_23.2
  -- chapter_32_line_20: GL tag implication.
  have row_20 : (b = c₁) := by
    apply row_48
    exact row_22
    exact row_26
  -- chapter_32_line_19: GL tag equality1.
  have row_19 : (mul a c₁ c) := by
    have equality_source := row_31
    have equality_step_1 := row_20
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize c₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_32_line_18: GL tag implication.
  have row_18 : (gl_and21 a N d N e N) := by
    apply row_25
    exact row_30
  -- chapter_32_line_17: GL tag expansion.
  have row_17 : (((N a) ∧ (N d)) ∧ (N e)) := by
    simpa only [gl_and21] using (row_18)
  -- chapter_32_line_16: GL tag disintegration.
  have row_16 : (N a) := by
    exact row_17.1.1
  -- chapter_32_line_15: GL tag disintegration.
  have row_15 : (N e) := by
    exact row_17.2
  -- chapter_32_line_14: GL tag implication.
  have row_14 : (gl_and21 a N c₁ N d₁ N) := by
    apply row_25
    exact row_29
  -- chapter_32_line_13: GL tag expansion.
  have row_13 : (((N a) ∧ (N c₁)) ∧ (N d₁)) := by
    simpa only [gl_and21] using (row_14)
  -- chapter_32_line_12: GL tag disintegration.
  have row_12 : (N c₁) := by
    exact row_13.1.2
  -- chapter_32_line_11: GL tag implication.
  have row_11 : (c = d₁) := by
    apply row_42
    exact row_16
    exact row_12
    exact row_19
    exact row_29
  -- chapter_32_line_10: GL tag equality1.
  have row_10 : (mul a zero e) := by
    have equality_source := row_30
    have equality_step_1 := row_27
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_32_line_9: GL tag implication.
  have row_9 : (e = zero) := by
    apply row_46
    exact row_16
    exact row_10
  -- chapter_32_line_8: GL tag implication.
  have row_8 : (gl_existence1 N c e add) := by
    apply row_32
    exact row_21
    exact row_15
  -- chapter_32_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (e₁ : α), ((N e₁) → (¬ (add c e e₁))))) := by
    simpa only [gl_existence1] using (row_8)
  have exists_row_7 : ∃ (e₁ : α), ((N e₁) ∧ (add c e e₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro e₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e₁, witness_row_7⟩ := exists_row_7
  -- chapter_32_line_6: GL tag disintegration.
  have row_6 : (add c e e₁) := by
    exact witness_row_7.2
  -- chapter_32_line_5: GL tag equality1.
  have row_5 : (add c zero e₁) := by
    have equality_source := row_6
    have equality_step_1 := row_9
    revert equality_source
    revert equality_step_1
    generalize e = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_32_line_4: GL tag implication.
  have row_4 : (c = e₁) := by
    apply row_48
    exact row_21
    exact row_5
  -- chapter_32_line_3: GL tag symmetry of equality.
  have row_3 : (e₁ = c) := by
    exact Eq.symm row_4
  -- chapter_32_line_2: GL tag equality2.
  have row_2 : (e₁ = d₁) := by
    exact Eq.trans row_3 row_11
  -- chapter_32_line_1: GL tag equality1.
  have row_1 : (add c e d₁) := by
    have equality_source := row_6
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize e₁ = equality_name_1
    generalize d₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_019_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (d₁ : α)
    (e : α)
    (previous : α)
    (assumption_32 : (mul a b c))
    (assumption_31 : (mul a d e))
    (assumption_30 : (mul a c₁ d₁))
    (assumption_29 : (add b d c₁))
    (assumption_28 : (succ previous d))
    (assumption_27 : ((mul a b c) → (∀ («c̃» : α), ((mul a previous «c̃») → (∀ («d̃» : α) («ẽ» : α), ((mul a «d̃» «ẽ») → ((add b previous «d̃») → (add c «c̃» «ẽ»))))))))
    : (add c e d₁) := by
  -- chapter_33_line_54: GL tag task formulation.
  have row_54 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_33_line_53: GL tag expansion.
  have row_53 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_54)
  -- chapter_33_line_52: GL tag disintegration.
  have row_52 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_53.1
  -- chapter_33_line_51: GL tag expansion.
  have row_51 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_52)
  -- chapter_33_line_50: GL tag disintegration.
  have row_50 : (gl_fXY succ N N) := by
    exact row_51.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_33_line_49: GL tag expansion.
  have row_49 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_50)
  -- chapter_33_line_48: GL tag disintegration.
  have row_48 : (gl_implication0 succ N) := by
    exact row_49.1.1.1
  -- chapter_33_line_47: GL tag expansion.
  have row_47 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_48)
  -- chapter_33_line_46: GL tag disintegration.
  have row_46 : (gl_fXYZ add N N N) := by
    exact row_51.1.1.1.1.1.1.1.1.1.2
  -- chapter_33_line_45: GL tag expansion.
  have row_45 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_46)
  -- chapter_33_line_44: GL tag disintegration.
  have row_44 : (gl_implication18 N N N add) := by
    exact row_45.1.2
  -- chapter_33_line_43: GL tag expansion.
  have row_43 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_44)
  -- chapter_33_line_42: GL tag disintegration.
  have row_42 : (gl_fXYZ mul N N N) := by
    exact row_51.1.1.1.1.2
  -- chapter_33_line_41: GL tag expansion.
  have row_41 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_42)
  -- chapter_33_line_40: GL tag disintegration.
  have row_40 : (gl_implication13 mul N) := by
    exact row_41.1.1.2
  -- chapter_33_line_39: GL tag expansion.
  have row_39 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_40)
  -- chapter_33_line_38: GL tag disintegration.
  have row_38 : (gl_implication12 mul N) := by
    exact row_41.1.1.1.2
  -- chapter_33_line_37: GL tag expansion.
  have row_37 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_38)
  -- chapter_33_line_36: GL tag disintegration.
  have row_36 : (gl_implication11 mul N) := by
    exact row_41.1.1.1.1
  -- chapter_33_line_35: GL tag expansion.
  have row_35 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_36)
  -- chapter_33_line_34: GL tag disintegration.
  have row_34 : (gl_implication18 N N N mul) := by
    exact row_41.1.2
  -- chapter_33_line_33: GL tag expansion.
  have row_33 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_34)
  -- chapter_33_line_32: GL tag task formulation.
  have row_32 : (mul a b c) := by
    exact assumption_32
  -- chapter_33_line_31: GL tag task formulation.
  have row_31 : (mul a d e) := by
    exact assumption_31
  -- chapter_33_line_30: GL tag task formulation.
  have row_30 : (mul a c₁ d₁) := by
    exact assumption_30
  -- chapter_33_line_29: GL tag task formulation.
  have row_29 : (add b d c₁) := by
    exact assumption_29
  -- chapter_33_line_28: GL tag recursion.
  have row_28 : (succ previous d) := by
    exact assumption_28
  -- chapter_33_line_27: GL tag recursion.
  have row_27 : ((mul a b c) → (∀ («c̃» : α), ((mul a previous «c̃») → (∀ («d̃» : α) («ẽ» : α), ((mul a «d̃» «ẽ») → ((add b previous «d̃») → (add c «c̃» «ẽ»))))))) := by
    exact assumption_27
  -- chapter_33_line_26: GL tag implication grouping.
  have row_26 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_35
    have auxiliary_source_2 := row_37
    have auxiliary_source_3 := row_39
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_33_line_25: GL tag implication.
  have row_25 : (N previous) := by
    apply row_47
    exact row_28
  -- chapter_33_line_24: GL tag implication.
  have row_24 : (gl_and21 a N b N c N) := by
    apply row_26
    exact row_32
  -- chapter_33_line_23: GL tag expansion.
  have row_23 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_24)
  -- chapter_33_line_22: GL tag disintegration.
  have row_22 : (N b) := by
    exact row_23.1.2
  -- chapter_33_line_21: GL tag implication.
  have row_21 : (gl_existence1 N b previous add) := by
    apply row_43
    exact row_22
    exact row_25
  -- chapter_33_line_20: GL tag implication.
  have row_20 : (gl_and21 a N d N e N) := by
    apply row_26
    exact row_31
  -- chapter_33_line_19: GL tag expansion.
  have row_19 : (((N a) ∧ (N d)) ∧ (N e)) := by
    simpa only [gl_and21] using (row_20)
  -- chapter_33_line_18: GL tag disintegration.
  have row_18 : (N a) := by
    exact row_19.1.1
  -- chapter_33_line_17: GL tag implication.
  have row_17 : (gl_existence1 N a previous mul) := by
    apply row_33
    exact row_18
    exact row_25
  -- chapter_33_line_16: GL tag expansion.
  have row_16 : (¬ (∀ (b₁ : α), ((N b₁) → (¬ (mul a previous b₁))))) := by
    simpa only [gl_existence1] using (row_17)
  have exists_row_16 : ∃ (b₁ : α), ((N b₁) ∧ (mul a previous b₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_16
      intro b₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b₁, witness_row_16⟩ := exists_row_16
  -- chapter_33_line_15: GL tag disintegration.
  have row_15 : (mul a previous b₁) := by
    exact witness_row_16.2
  -- chapter_33_line_14: GL tag expansion.
  have row_14 : (¬ (∀ (x : α), ((N x) → (¬ (add b previous x))))) := by
    simpa only [gl_existence1] using (row_21)
  have exists_row_14 : ∃ (x : α), ((N x) ∧ (add b previous x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_14
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_14⟩ := exists_row_14
  -- chapter_33_line_13: GL tag disintegration.
  have row_13 : (N x) := by
    exact witness_row_14.1
  -- chapter_33_line_12: GL tag disintegration.
  have row_12 : (add b previous x) := by
    exact witness_row_14.2
  -- chapter_33_line_11: GL tag implication.
  have row_11 : (gl_existence1 N a x mul) := by
    apply row_33
    exact row_18
    exact row_13
  -- chapter_33_line_10: GL tag expansion.
  have row_10 : (¬ (∀ (e₁ : α), ((N e₁) → (¬ (mul a x e₁))))) := by
    simpa only [gl_existence1] using (row_11)
  have exists_row_10 : ∃ (e₁ : α), ((N e₁) ∧ (mul a x e₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_10
      intro e₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e₁, witness_row_10⟩ := exists_row_10
  -- chapter_33_line_9: GL tag disintegration.
  have row_9 : (mul a x e₁) := by
    exact witness_row_10.2
  -- chapter_33_line_8: GL tag implication.
  have row_8 : (add c b₁ e₁) := by
    apply row_27
    exact row_32
    exact row_15
    exact row_9
    exact row_12
  -- chapter_33_line_7: GL tag theorem.
  have row_7 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_33_line_6: GL tag implication.
  have row_6 : (add b₁ a e) := by
    apply row_7
    exact row_31
    exact row_15
    exact row_28
  -- chapter_33_line_5: GL tag theorem.
  have row_5 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_33_line_4: GL tag implication.
  have row_4 : (succ x c₁) := by
    apply row_5
    exact row_29
    exact row_12
    exact row_28
  -- chapter_33_line_3: GL tag implication.
  have row_3 : (add e₁ a d₁) := by
    apply row_7
    exact row_30
    exact row_9
    exact row_4
  -- chapter_33_line_2: GL tag theorem.
  have row_2 := peano_source_003 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_33_line_1: GL tag implication.
  have row_1 : (add c e d₁) := by
    apply row_2
    exact row_3
    exact row_8
    exact row_6
  exact row_1

theorem peano_source_019
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (d : α) (e : α), ((mul a d e) → (∀ (c₁ : α) (d₁ : α), ((mul a c₁ d₁) → ((add b d c₁) → (add c e d₁)))))))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro d
  intro e
  intro premise_2
  intro c₁
  intro d₁
  intro premise_3
  intro premise_4
  have inductionMember : N d := by
    have typingRule := peano_source_019_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b c₁ d premise_4
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α), ((mul a zero e) → (∀ (c₁ : α) (d₁ : α), ((mul a c₁ d₁) → ((add b zero c₁) → (add c e d₁)))))))) := by
    intro a
    intro b
    intro c
    intro base_premise_1
    intro e
    intro base_premise_2
    intro c₁
    intro d₁
    intro base_premise_3
    intro base_premise_4
    have zeroRule := peano_source_019_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a b c c₁ zero d₁ e base_premise_1 base_premise_2 base_premise_3 base_premise_4 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α), ((mul a induction_n e) → (∀ (c₁ : α) (d₁ : α), ((mul a c₁ d₁) → ((add b induction_n c₁) → (add c e d₁)))))))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α), ((mul a induction_m e) → (∀ (c₁ : α) (d₁ : α), ((mul a c₁ d₁) → ((add b induction_m c₁) → (add c e d₁)))))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro b
    intro c
    intro step_premise_1
    intro e
    intro step_premise_2
    intro c₁
    intro d₁
    intro step_premise_3
    intro step_premise_4
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have step_induction_assumption_2 :
        ((mul a b c) → (∀ («c̃» : α), ((mul a induction_n «c̃») → (∀ («d̃» : α) («ẽ» : α), ((mul a «d̃» «ẽ») → ((add b induction_n «d̃») → (add c «c̃» «ẽ»))))))) := by
      intro step_induction_assumption_2_premise_1
      intro «c̃»
      intro step_induction_assumption_2_premise_2
      intro «d̃»
      intro «ẽ»
      intro step_induction_assumption_2_premise_3
      intro step_induction_assumption_2_premise_4
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_2_premise_1, step_induction_assumption_2_premise_2, step_induction_assumption_2_premise_3, step_induction_assumption_2_premise_4]
    have stepRule := peano_source_019_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a b c c₁ induction_m d₁ e induction_n step_premise_1 step_premise_2 step_premise_3 step_premise_4 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α), ((mul a d e) → (∀ (c₁ : α) (d₁ : α), ((mul a c₁ d₁) → ((add b d c₁) → (add c e d₁)))))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α), ((mul a induction_value e) → (∀ (c₁ : α) (d₁ : α), ((mul a c₁ d₁) → ((add b induction_value c₁) → (add c e d₁)))))))))
      d
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a b c premise_1 e premise_2 c₁ d₁ premise_3 premise_4

theorem peano_source_024
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((mul a one c) → (a = c))) := by
  intro a
  intro c
  intro premise_1
  -- chapter_42_line_26: GL tag task formulation.
  have row_26 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_42_line_25: GL tag expansion.
  have row_25 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_26)
  -- chapter_42_line_24: GL tag disintegration.
  have row_24 : (succ zero one) := by
    exact row_25.2
  -- chapter_42_line_23: GL tag disintegration.
  have row_23 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_25.1
  -- chapter_42_line_22: GL tag expansion.
  have row_22 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_23)
  -- chapter_42_line_21: GL tag disintegration.
  have row_21 : (gl_implication25 N zero mul) := by
    exact row_22.1.1.1.2
  -- chapter_42_line_20: GL tag expansion.
  have row_20 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_21)
  -- chapter_42_line_19: GL tag disintegration.
  have row_19 : (N zero) := by
    exact row_22.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_42_line_18: GL tag disintegration.
  have row_18 : (gl_fXYZ mul N N N) := by
    exact row_22.1.1.1.1.2
  -- chapter_42_line_17: GL tag expansion.
  have row_17 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_18)
  -- chapter_42_line_16: GL tag disintegration.
  have row_16 : (gl_implication11 mul N) := by
    exact row_17.1.1.1.1
  -- chapter_42_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_16)
  -- chapter_42_line_14: GL tag disintegration.
  have row_14 : (gl_implication18 N N N mul) := by
    exact row_17.1.2
  -- chapter_42_line_13: GL tag expansion.
  have row_13 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_14)
  -- chapter_42_line_12: GL tag disintegration.
  have row_12 : (gl_implication28 N succ mul add) := by
    exact row_22.2
  -- chapter_42_line_11: GL tag expansion.
  have row_11 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((mul «ã» «x̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «ỹ» «d̃») → (add «c̃» «ã» «d̃»))))))))) := by
    simpa only [gl_implication28] using (row_12)
  -- chapter_42_line_10: GL tag task formulation.
  have row_10 : (mul a one c) := by
    exact premise_1
  -- chapter_42_line_9: GL tag implication.
  have row_9 : (N a) := by
    apply row_15
    exact row_10
  -- chapter_42_line_8: GL tag implication.
  have row_8 : (gl_existence1 N a zero mul) := by
    apply row_13
    exact row_9
    exact row_19
  -- chapter_42_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (b : α), ((N b) → (¬ (mul a zero b))))) := by
    simpa only [gl_existence1] using (row_8)
  have exists_row_7 : ∃ (b : α), ((N b) ∧ (mul a zero b)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro b counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b, witness_row_7⟩ := exists_row_7
  -- chapter_42_line_6: GL tag disintegration.
  have row_6 : (mul a zero b) := by
    exact witness_row_7.2
  -- chapter_42_line_5: GL tag implication.
  have row_5 : (add b a c) := by
    apply row_11
    exact row_19
    exact row_24
    exact row_6
    exact row_10
  -- chapter_42_line_4: GL tag implication.
  have row_4 : (b = zero) := by
    apply row_20
    exact row_9
    exact row_6
  -- chapter_42_line_3: GL tag equality1.
  have row_3 : (add zero a c) := by
    have equality_source := row_5
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_42_line_2: GL tag theorem.
  have row_2 := peano_source_023 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_42_line_1: GL tag implication.
  have row_1 : (a = c) := by
    apply row_2
    exact row_3
  exact row_1

theorem peano_source_025
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (b : α) (c : α), ((add zero b c) → (add b zero c))) := by
  intro b
  intro c
  intro premise_1
  -- chapter_43_line_23: GL tag task formulation.
  have row_23 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_43_line_22: GL tag expansion.
  have row_22 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_23)
  -- chapter_43_line_21: GL tag disintegration.
  have row_21 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_22.1
  -- chapter_43_line_20: GL tag expansion.
  have row_20 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_21)
  -- chapter_43_line_19: GL tag disintegration.
  have row_19 : (N zero) := by
    exact row_20.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_43_line_18: GL tag disintegration.
  have row_18 : (gl_fXYZ add N N N) := by
    exact row_20.1.1.1.1.1.1.1.1.1.2
  -- chapter_43_line_17: GL tag expansion.
  have row_17 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_18)
  -- chapter_43_line_16: GL tag disintegration.
  have row_16 : (gl_implication12 add N) := by
    exact row_17.1.1.1.2
  -- chapter_43_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_16)
  -- chapter_43_line_14: GL tag disintegration.
  have row_14 : (gl_implication18 N N N add) := by
    exact row_17.1.2
  -- chapter_43_line_13: GL tag expansion.
  have row_13 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_14)
  -- chapter_43_line_12: GL tag task formulation.
  have row_12 : (add zero b c) := by
    exact premise_1
  -- chapter_43_line_11: GL tag implication.
  have row_11 : (N b) := by
    apply row_15
    exact row_12
  -- chapter_43_line_10: GL tag implication.
  have row_10 : (gl_existence1 N b zero add) := by
    apply row_13
    exact row_11
    exact row_19
  -- chapter_43_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (d : α), ((N d) → (¬ (add b zero d))))) := by
    simpa only [gl_existence1] using (row_10)
  have exists_row_9 : ∃ (d : α), ((N d) ∧ (add b zero d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_9⟩ := exists_row_9
  -- chapter_43_line_8: GL tag disintegration.
  have row_8 : (add b zero d) := by
    exact witness_row_9.2
  -- chapter_43_line_7: GL tag theorem.
  have row_7 := peano_source_023 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_43_line_6: GL tag implication.
  have row_6 : (b = c) := by
    apply row_7
    exact row_12
  -- chapter_43_line_5: GL tag theorem.
  have row_5 := peano_source_020 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_43_line_4: GL tag implication.
  have row_4 : (b = d) := by
    apply row_5
    exact row_8
  -- chapter_43_line_3: GL tag symmetry of equality.
  have row_3 : (d = b) := by
    exact Eq.symm row_4
  -- chapter_43_line_2: GL tag equality1.
  have row_2 : (add b zero b) := by
    have equality_source := row_8
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_43_line_1: GL tag equality1.
  have row_1 : (add b zero c) := by
    have equality_source := row_2
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize c = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_035_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (t : α)
    (z : α)
    (assumption_2 : (succ z t))
    : (N z) := by
  -- chapter_63_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_63_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_63_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_63_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_63_line_6: GL tag disintegration.
  have row_6 : (gl_fXY succ N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_63_line_5: GL tag expansion.
  have row_5 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_6)
  -- chapter_63_line_4: GL tag disintegration.
  have row_4 : (gl_implication0 succ N) := by
    exact row_5.1.1.1
  -- chapter_63_line_3: GL tag expansion.
  have row_3 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_4)
  -- chapter_63_line_2: GL tag task formulation.
  have row_2 : (succ z t) := by
    exact assumption_2
  -- chapter_63_line_1: GL tag implication.
  have row_1 : (N z) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_035_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (c : α)
    (t : α)
    (x : α)
    (y : α)
    (z : α)
    (assumption_30 : (add t x c))
    (assumption_29 : (succ x y))
    (assumption_28 : (succ z t))
    (assumption_27 : (z = zero))
    : (add y z c) := by
  -- chapter_64_line_53: GL tag task formulation.
  have row_53 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_64_line_52: GL tag expansion.
  have row_52 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_53)
  -- chapter_64_line_51: GL tag disintegration.
  have row_51 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_52.1
  -- chapter_64_line_50: GL tag expansion.
  have row_50 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_51)
  -- chapter_64_line_49: GL tag disintegration.
  have row_49 : (N zero) := by
    exact row_50.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_64_line_48: GL tag disintegration.
  have row_48 : (gl_fXYZ add N N N) := by
    exact row_50.1.1.1.1.1.1.1.1.1.2
  -- chapter_64_line_47: GL tag expansion.
  have row_47 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_48)
  -- chapter_64_line_46: GL tag disintegration.
  have row_46 : (gl_implication19 N N add) := by
    exact row_47.2
  -- chapter_64_line_45: GL tag expansion.
  have row_45 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_46)
  -- chapter_64_line_44: GL tag disintegration.
  have row_44 : (gl_implication13 add N) := by
    exact row_47.1.1.2
  -- chapter_64_line_43: GL tag expansion.
  have row_43 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_44)
  -- chapter_64_line_42: GL tag disintegration.
  have row_42 : (gl_implication12 add N) := by
    exact row_47.1.1.1.2
  -- chapter_64_line_41: GL tag expansion.
  have row_41 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_42)
  -- chapter_64_line_40: GL tag disintegration.
  have row_40 : (gl_implication11 add N) := by
    exact row_47.1.1.1.1
  -- chapter_64_line_39: GL tag expansion.
  have row_39 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_40)
  -- chapter_64_line_38: GL tag disintegration.
  have row_38 : (gl_fXY succ N N) := by
    exact row_50.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_64_line_37: GL tag expansion.
  have row_37 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_38)
  -- chapter_64_line_36: GL tag disintegration.
  have row_36 : (gl_implication6 N N succ) := by
    exact row_37.1.2
  -- chapter_64_line_35: GL tag expansion.
  have row_35 : (∀ («x̃» : α), ((N «x̃») → (gl_existence0 N «x̃» succ))) := by
    simpa only [gl_implication6] using (row_36)
  -- chapter_64_line_34: GL tag disintegration.
  have row_34 : (gl_implication7 N succ) := by
    exact row_37.2
  -- chapter_64_line_33: GL tag expansion.
  have row_33 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_34)
  -- chapter_64_line_32: GL tag disintegration.
  have row_32 : (gl_implication22 N zero add) := by
    exact row_50.1.1.1.1.1.1.1.2
  -- chapter_64_line_31: GL tag expansion.
  have row_31 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_32)
  -- chapter_64_line_30: GL tag task formulation.
  have row_30 : (add t x c) := by
    exact assumption_30
  -- chapter_64_line_29: GL tag task formulation.
  have row_29 : (succ x y) := by
    exact assumption_29
  -- chapter_64_line_28: GL tag task formulation.
  have row_28 : (succ z t) := by
    exact assumption_28
  -- chapter_64_line_27: GL tag recursion.
  have row_27 : (z = zero) := by
    exact assumption_27
  -- chapter_64_line_26: GL tag implication grouping.
  have row_26 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_39
    have auxiliary_source_2 := row_41
    have auxiliary_source_3 := row_43
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_64_line_25: GL tag theorem.
  have row_25 := peano_source_021 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_64_line_24: GL tag implication.
  have row_24 : (add x one y) := by
    apply row_25
    exact row_29
  -- chapter_64_line_23: GL tag implication.
  have row_23 : (gl_and21 x N one N y N) := by
    apply row_26
    exact row_24
  -- chapter_64_line_22: GL tag expansion.
  have row_22 : (((N x) ∧ (N one)) ∧ (N y)) := by
    simpa only [gl_and21] using (row_23)
  -- chapter_64_line_21: GL tag disintegration.
  have row_21 : (N y) := by
    exact row_22.2
  -- chapter_64_line_20: GL tag implication.
  have row_20 : (gl_and21 t N x N c N) := by
    apply row_26
    exact row_30
  -- chapter_64_line_19: GL tag expansion.
  have row_19 : (((N t) ∧ (N x)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_20)
  -- chapter_64_line_18: GL tag disintegration.
  have row_18 : (N x) := by
    exact row_19.1.2
  -- chapter_64_line_17: GL tag implication.
  have row_17 : (gl_existence0 N x succ) := by
    apply row_35
    exact row_18
  -- chapter_64_line_16: GL tag expansion.
  have row_16 : (¬ (∀ (b : α), ((N b) → (¬ (succ x b))))) := by
    simpa only [gl_existence0] using (row_17)
  have exists_row_16 : ∃ (b : α), ((N b) ∧ (succ x b)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_16
      intro b counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b, witness_row_16⟩ := exists_row_16
  -- chapter_64_line_15: GL tag disintegration.
  have row_15 : (succ x b) := by
    exact witness_row_16.2
  -- chapter_64_line_14: GL tag disintegration.
  have row_14 : (N b) := by
    exact witness_row_16.1
  -- chapter_64_line_13: GL tag implication.
  have row_13 : (b = y) := by
    apply row_33
    exact row_18
    exact row_15
    exact row_29
  -- chapter_64_line_12: GL tag implication.
  have row_12 : (y = b) := by
    apply row_33
    exact row_18
    exact row_29
    exact row_15
  -- chapter_64_line_11: GL tag implication.
  have row_11 : (add y zero b) := by
    apply row_31
    exact row_12
    exact row_21
    exact row_14
  -- chapter_64_line_10: GL tag equality1.
  have row_10 : (add y zero y) := by
    have equality_source := row_11
    have equality_step_1 := row_13
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_64_line_9: GL tag implication.
  have row_9 : (add b zero y) := by
    apply row_31
    exact row_13
    exact row_14
    exact row_21
  -- chapter_64_line_8: GL tag theorem.
  have row_8 := peano_source_034 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_64_line_7: GL tag implication.
  have row_7 : (add zero b y) := by
    apply row_8
    exact row_9
  -- chapter_64_line_6: GL tag theorem.
  have row_6 := peano_source_005 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_64_line_5: GL tag implication.
  have row_5 : (add z y c) := by
    apply row_6
    exact row_30
    exact row_28
    exact row_29
  -- chapter_64_line_4: GL tag equality1.
  have row_4 : (add zero b c) := by
    have equality_source := row_5
    have equality_step_1 := row_27
    have equality_step_2 := row_12
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize z = equality_name_1
    generalize zero = equality_name_2
    generalize y = equality_name_3
    generalize b = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_64_line_3: GL tag implication.
  have row_3 : (y = c) := by
    apply row_45
    exact row_49
    exact row_14
    exact row_7
    exact row_4
  -- chapter_64_line_2: GL tag symmetry of equality.
  have row_2 : (zero = z) := by
    exact Eq.symm row_27
  -- chapter_64_line_1: GL tag equality1.
  have row_1 : (add y z c) := by
    have equality_source := row_10
    have equality_step_1 := row_3
    have equality_step_2 := row_2
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize c = equality_name_2
    generalize zero = equality_name_3
    generalize z = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_035_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (c : α)
    (previous : α)
    (t : α)
    (x : α)
    (y : α)
    (z : α)
    (assumption_18 : (add t x c))
    (assumption_17 : (succ x y))
    (assumption_16 : (succ z t))
    (assumption_15 : (∀ («ỹ» : α) («c̃» : α), ((add «ỹ» x «c̃») → ((succ x y) → ((succ previous «ỹ») → (add y previous «c̃»))))))
    (assumption_14 : (succ previous z))
    : (add y z c) := by
  -- chapter_65_line_40: GL tag task formulation.
  have row_40 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_65_line_39: GL tag expansion.
  have row_39 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_40)
  -- chapter_65_line_38: GL tag disintegration.
  have row_38 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_39.1
  -- chapter_65_line_37: GL tag expansion.
  have row_37 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_38)
  -- chapter_65_line_36: GL tag disintegration.
  have row_36 : (gl_fXY succ N N) := by
    exact row_37.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_65_line_35: GL tag expansion.
  have row_35 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_36)
  -- chapter_65_line_34: GL tag disintegration.
  have row_34 : (gl_implication0 succ N) := by
    exact row_35.1.1.1
  -- chapter_65_line_33: GL tag expansion.
  have row_33 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_34)
  -- chapter_65_line_32: GL tag disintegration.
  have row_32 : (gl_implication1 succ N) := by
    exact row_35.1.1.2
  -- chapter_65_line_31: GL tag expansion.
  have row_31 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_32)
  -- chapter_65_line_30: GL tag disintegration.
  have row_30 : (gl_fXYZ add N N N) := by
    exact row_37.1.1.1.1.1.1.1.1.1.2
  -- chapter_65_line_29: GL tag expansion.
  have row_29 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_30)
  -- chapter_65_line_28: GL tag disintegration.
  have row_28 : (gl_implication13 add N) := by
    exact row_29.1.1.2
  -- chapter_65_line_27: GL tag expansion.
  have row_27 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_28)
  -- chapter_65_line_26: GL tag disintegration.
  have row_26 : (gl_implication12 add N) := by
    exact row_29.1.1.1.2
  -- chapter_65_line_25: GL tag expansion.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_26)
  -- chapter_65_line_24: GL tag disintegration.
  have row_24 : (gl_implication11 add N) := by
    exact row_29.1.1.1.1
  -- chapter_65_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_24)
  -- chapter_65_line_22: GL tag disintegration.
  have row_22 : (gl_implication18 N N N add) := by
    exact row_29.1.2
  -- chapter_65_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_22)
  -- chapter_65_line_20: GL tag disintegration.
  have row_20 : (gl_implication24 N succ add) := by
    exact row_37.1.1.1.1.1.2
  -- chapter_65_line_19: GL tag expansion.
  have row_19 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_20)
  -- chapter_65_line_18: GL tag task formulation.
  have row_18 : (add t x c) := by
    exact assumption_18
  -- chapter_65_line_17: GL tag task formulation.
  have row_17 : (succ x y) := by
    exact assumption_17
  -- chapter_65_line_16: GL tag task formulation.
  have row_16 : (succ z t) := by
    exact assumption_16
  -- chapter_65_line_15: GL tag recursion.
  have row_15 : (∀ («ỹ» : α) («c̃» : α), ((add «ỹ» x «c̃») → ((succ x y) → ((succ previous «ỹ») → (add y previous «c̃»))))) := by
    exact assumption_15
  -- chapter_65_line_14: GL tag recursion.
  have row_14 : (succ previous z) := by
    exact assumption_14
  -- chapter_65_line_13: GL tag implication grouping.
  have row_13 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_23
    have auxiliary_source_2 := row_25
    have auxiliary_source_3 := row_27
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_65_line_12: GL tag implication.
  have row_12 : (gl_and21 t N x N c N) := by
    apply row_13
    exact row_18
  -- chapter_65_line_11: GL tag implication.
  have row_11 : (N z) := by
    apply row_31
    exact row_14
  -- chapter_65_line_10: GL tag expansion.
  have row_10 : (((N t) ∧ (N x)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_12)
  -- chapter_65_line_9: GL tag disintegration.
  have row_9 : (N x) := by
    exact row_10.1.2
  -- chapter_65_line_8: GL tag implication.
  have row_8 : (gl_existence1 N z x add) := by
    apply row_21
    exact row_11
    exact row_9
  -- chapter_65_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (u : α), ((N u) → (¬ (add z x u))))) := by
    simpa only [gl_existence1] using (row_8)
  have exists_row_7 : ∃ (u : α), ((N u) ∧ (add z x u)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro u counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u, witness_row_7⟩ := exists_row_7
  -- chapter_65_line_6: GL tag disintegration.
  have row_6 : (add z x u) := by
    exact witness_row_7.2
  -- chapter_65_line_5: GL tag implication.
  have row_5 : (add y previous u) := by
    apply row_15
    exact row_6
    exact row_17
    exact row_14
  -- chapter_65_line_4: GL tag theorem.
  have row_4 := peano_source_026 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_65_line_3: GL tag implication.
  have row_3 : (succ u c) := by
    apply row_4
    exact row_18
    exact row_6
    exact row_16
  -- chapter_65_line_2: GL tag implication.
  have row_2 : (N previous) := by
    apply row_33
    exact row_14
  -- chapter_65_line_1: GL tag implication.
  have row_1 : (add y z c) := by
    apply row_19
    exact row_2
    exact row_14
    exact row_5
    exact row_3
  exact row_1

theorem peano_source_035
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (t : α) (x : α) (c : α), ((add t x c) → (∀ (y : α), ((succ x y) → (∀ (z : α), ((succ z t) → (add y z c))))))) := by
  intro t
  intro x
  intro c
  intro premise_1
  intro y
  intro premise_2
  intro z
  intro premise_3
  have inductionMember : N z := by
    have typingRule := peano_source_035_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule t z premise_3
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (t : α) (x : α) (c : α), ((add t x c) → (∀ (y : α), ((succ x y) → ((succ zero t) → (add y zero c)))))) := by
    intro t
    intro x
    intro c
    intro base_premise_1
    intro y
    intro base_premise_2
    intro base_premise_3
    have zeroRule := peano_source_035_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule c t x y zero base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (t : α) (x : α) (c : α), ((add t x c) → (∀ (y : α), ((succ x y) → ((succ induction_n t) → (add y induction_n c)))))) → ∀ induction_m, succ induction_n induction_m → (∀ (t : α) (x : α) (c : α), ((add t x c) → (∀ (y : α), ((succ x y) → ((succ induction_m t) → (add y induction_m c)))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro t
    intro x
    intro c
    intro step_premise_1
    intro y
    intro step_premise_2
    intro step_premise_3
    have step_induction_assumption_1 :
        (∀ («ỹ» : α) («c̃» : α), ((add «ỹ» x «c̃») → ((succ x y) → ((succ induction_n «ỹ») → (add y induction_n «c̃»))))) := by
      intro «ỹ»
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      intro step_induction_assumption_1_premise_2
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_035_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule c induction_n t x y induction_m step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (t : α) (x : α) (c : α), ((add t x c) → (∀ (y : α), ((succ x y) → ((succ z t) → (add y z c)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (t : α) (x : α) (c : α), ((add t x c) → (∀ (y : α), ((succ x y) → ((succ induction_value t) → (add y induction_value c)))))))
      z
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty t x c premise_1 y premise_2 premise_3

private theorem peano_source_036_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (x : α)
    (y : α)
    (assumption_2 : (succ x y))
    : (N x) := by
  -- chapter_66_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_66_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_66_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_66_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_66_line_6: GL tag disintegration.
  have row_6 : (gl_fXY succ N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_66_line_5: GL tag expansion.
  have row_5 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_6)
  -- chapter_66_line_4: GL tag disintegration.
  have row_4 : (gl_implication0 succ N) := by
    exact row_5.1.1.1
  -- chapter_66_line_3: GL tag expansion.
  have row_3 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_4)
  -- chapter_66_line_2: GL tag task formulation.
  have row_2 : (succ x y) := by
    exact assumption_2
  -- chapter_66_line_1: GL tag implication.
  have row_1 : (N x) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_036_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (c : α)
    (t : α)
    (x : α)
    (y : α)
    (z : α)
    (assumption_34 : (add y z c))
    (assumption_33 : (succ x y))
    (assumption_32 : (succ z t))
    (assumption_31 : (x = zero))
    : (add t x c) := by
  -- chapter_67_line_57: GL tag task formulation.
  have row_57 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_67_line_56: GL tag expansion.
  have row_56 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_57)
  -- chapter_67_line_55: GL tag disintegration.
  have row_55 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_56.1
  -- chapter_67_line_54: GL tag expansion.
  have row_54 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_55)
  -- chapter_67_line_53: GL tag disintegration.
  have row_53 : (N zero) := by
    exact row_54.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_67_line_52: GL tag disintegration.
  have row_52 : (gl_fXYZ add N N N) := by
    exact row_54.1.1.1.1.1.1.1.1.1.2
  -- chapter_67_line_51: GL tag expansion.
  have row_51 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_52)
  -- chapter_67_line_50: GL tag disintegration.
  have row_50 : (gl_implication19 N N add) := by
    exact row_51.2
  -- chapter_67_line_49: GL tag expansion.
  have row_49 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_50)
  -- chapter_67_line_48: GL tag disintegration.
  have row_48 : (gl_implication13 add N) := by
    exact row_51.1.1.2
  -- chapter_67_line_47: GL tag expansion.
  have row_47 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_48)
  -- chapter_67_line_46: GL tag disintegration.
  have row_46 : (gl_implication12 add N) := by
    exact row_51.1.1.1.2
  -- chapter_67_line_45: GL tag expansion.
  have row_45 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_46)
  -- chapter_67_line_44: GL tag disintegration.
  have row_44 : (gl_implication11 add N) := by
    exact row_51.1.1.1.1
  -- chapter_67_line_43: GL tag expansion.
  have row_43 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_44)
  -- chapter_67_line_42: GL tag disintegration.
  have row_42 : (gl_fXY succ N N) := by
    exact row_54.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_67_line_41: GL tag expansion.
  have row_41 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_42)
  -- chapter_67_line_40: GL tag disintegration.
  have row_40 : (gl_implication6 N N succ) := by
    exact row_41.1.2
  -- chapter_67_line_39: GL tag expansion.
  have row_39 : (∀ («x̃» : α), ((N «x̃») → (gl_existence0 N «x̃» succ))) := by
    simpa only [gl_implication6] using (row_40)
  -- chapter_67_line_38: GL tag disintegration.
  have row_38 : (gl_implication7 N succ) := by
    exact row_41.2
  -- chapter_67_line_37: GL tag expansion.
  have row_37 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_38)
  -- chapter_67_line_36: GL tag disintegration.
  have row_36 : (gl_implication22 N zero add) := by
    exact row_54.1.1.1.1.1.1.1.2
  -- chapter_67_line_35: GL tag expansion.
  have row_35 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_36)
  -- chapter_67_line_34: GL tag task formulation.
  have row_34 : (add y z c) := by
    exact assumption_34
  -- chapter_67_line_33: GL tag task formulation.
  have row_33 : (succ x y) := by
    exact assumption_33
  -- chapter_67_line_32: GL tag task formulation.
  have row_32 : (succ z t) := by
    exact assumption_32
  -- chapter_67_line_31: GL tag recursion.
  have row_31 : (x = zero) := by
    exact assumption_31
  -- chapter_67_line_30: GL tag implication grouping.
  have row_30 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_43
    have auxiliary_source_2 := row_45
    have auxiliary_source_3 := row_47
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_67_line_29: GL tag implication.
  have row_29 : (gl_and21 y N z N c N) := by
    apply row_30
    exact row_34
  -- chapter_67_line_28: GL tag expansion.
  have row_28 : (((N y) ∧ (N z)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_29)
  -- chapter_67_line_27: GL tag disintegration.
  have row_27 : (N c) := by
    exact row_28.2
  -- chapter_67_line_26: GL tag disintegration.
  have row_26 : (N z) := by
    exact row_28.1.2
  -- chapter_67_line_25: GL tag implication.
  have row_25 : (gl_existence0 N c succ) := by
    apply row_39
    exact row_27
  -- chapter_67_line_24: GL tag expansion.
  have row_24 : (¬ (∀ (u : α), ((N u) → (¬ (succ c u))))) := by
    simpa only [gl_existence0] using (row_25)
  have exists_row_24 : ∃ (u : α), ((N u) ∧ (succ c u)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_24
      intro u counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u, witness_row_24⟩ := exists_row_24
  -- chapter_67_line_23: GL tag disintegration.
  have row_23 : (succ c u) := by
    exact witness_row_24.2
  -- chapter_67_line_22: GL tag theorem.
  have row_22 := peano_source_001 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_67_line_21: GL tag implication.
  have row_21 : (add y t u) := by
    apply row_22
    exact row_34
    exact row_32
    exact row_23
  -- chapter_67_line_20: GL tag implication.
  have row_20 : (gl_and21 y N t N u N) := by
    apply row_30
    exact row_21
  -- chapter_67_line_19: GL tag expansion.
  have row_19 : (((N y) ∧ (N t)) ∧ (N u)) := by
    simpa only [gl_and21] using (row_20)
  -- chapter_67_line_18: GL tag disintegration.
  have row_18 : (N t) := by
    exact row_19.1.2
  -- chapter_67_line_17: GL tag implication.
  have row_17 : (gl_existence0 N z succ) := by
    apply row_39
    exact row_26
  -- chapter_67_line_16: GL tag expansion.
  have row_16 : (¬ (∀ (d : α), ((N d) → (¬ (succ z d))))) := by
    simpa only [gl_existence0] using (row_17)
  have exists_row_16 : ∃ (d : α), ((N d) ∧ (succ z d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_16
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_16⟩ := exists_row_16
  -- chapter_67_line_15: GL tag disintegration.
  have row_15 : (succ z d) := by
    exact witness_row_16.2
  -- chapter_67_line_14: GL tag disintegration.
  have row_14 : (N d) := by
    exact witness_row_16.1
  -- chapter_67_line_13: GL tag implication.
  have row_13 : (d = t) := by
    apply row_37
    exact row_26
    exact row_15
    exact row_32
  -- chapter_67_line_12: GL tag implication.
  have row_12 : (t = d) := by
    apply row_37
    exact row_26
    exact row_32
    exact row_15
  -- chapter_67_line_11: GL tag implication.
  have row_11 : (add d zero t) := by
    apply row_35
    exact row_13
    exact row_14
    exact row_18
  -- chapter_67_line_10: GL tag theorem.
  have row_10 := peano_source_034 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_67_line_9: GL tag implication.
  have row_9 : (add zero d t) := by
    apply row_10
    exact row_11
  -- chapter_67_line_8: GL tag theorem.
  have row_8 := peano_source_005 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_67_line_7: GL tag implication.
  have row_7 : (add x t c) := by
    apply row_8
    exact row_34
    exact row_33
    exact row_32
  -- chapter_67_line_6: GL tag equality1.
  have row_6 : (add zero d c) := by
    have equality_source := row_7
    have equality_step_1 := row_31
    have equality_step_2 := row_12
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    generalize t = equality_name_3
    generalize d = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_67_line_5: GL tag implication.
  have row_5 : (t = c) := by
    apply row_49
    exact row_53
    exact row_14
    exact row_9
    exact row_6
  -- chapter_67_line_4: GL tag implication.
  have row_4 : (add t zero d) := by
    apply row_35
    exact row_12
    exact row_18
    exact row_14
  -- chapter_67_line_3: GL tag equality1.
  have row_3 : (add t zero t) := by
    have equality_source := row_4
    have equality_step_1 := row_13
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize t = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_67_line_2: GL tag symmetry of equality.
  have row_2 : (zero = x) := by
    exact Eq.symm row_31
  -- chapter_67_line_1: GL tag equality1.
  have row_1 : (add t x c) := by
    have equality_source := row_3
    have equality_step_1 := row_5
    have equality_step_2 := row_2
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize t = equality_name_1
    generalize c = equality_name_2
    generalize zero = equality_name_3
    generalize x = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_036_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (c : α)
    (previous : α)
    (t : α)
    (x : α)
    (y : α)
    (z : α)
    (assumption_18 : (add y z c))
    (assumption_17 : (succ x y))
    (assumption_16 : (succ z t))
    (assumption_15 : (∀ («ỹ» : α) («c̃» : α), ((add «ỹ» z «c̃») → ((succ previous «ỹ») → ((succ z t) → (add t previous «c̃»))))))
    (assumption_14 : (succ previous x))
    : (add t x c) := by
  -- chapter_68_line_40: GL tag task formulation.
  have row_40 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_68_line_39: GL tag expansion.
  have row_39 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_40)
  -- chapter_68_line_38: GL tag disintegration.
  have row_38 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_39.1
  -- chapter_68_line_37: GL tag expansion.
  have row_37 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_38)
  -- chapter_68_line_36: GL tag disintegration.
  have row_36 : (gl_fXY succ N N) := by
    exact row_37.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_68_line_35: GL tag expansion.
  have row_35 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_36)
  -- chapter_68_line_34: GL tag disintegration.
  have row_34 : (gl_implication0 succ N) := by
    exact row_35.1.1.1
  -- chapter_68_line_33: GL tag expansion.
  have row_33 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_34)
  -- chapter_68_line_32: GL tag disintegration.
  have row_32 : (gl_implication1 succ N) := by
    exact row_35.1.1.2
  -- chapter_68_line_31: GL tag expansion.
  have row_31 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_32)
  -- chapter_68_line_30: GL tag disintegration.
  have row_30 : (gl_fXYZ add N N N) := by
    exact row_37.1.1.1.1.1.1.1.1.1.2
  -- chapter_68_line_29: GL tag expansion.
  have row_29 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_30)
  -- chapter_68_line_28: GL tag disintegration.
  have row_28 : (gl_implication13 add N) := by
    exact row_29.1.1.2
  -- chapter_68_line_27: GL tag expansion.
  have row_27 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_28)
  -- chapter_68_line_26: GL tag disintegration.
  have row_26 : (gl_implication12 add N) := by
    exact row_29.1.1.1.2
  -- chapter_68_line_25: GL tag expansion.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_26)
  -- chapter_68_line_24: GL tag disintegration.
  have row_24 : (gl_implication11 add N) := by
    exact row_29.1.1.1.1
  -- chapter_68_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_24)
  -- chapter_68_line_22: GL tag disintegration.
  have row_22 : (gl_implication18 N N N add) := by
    exact row_29.1.2
  -- chapter_68_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_22)
  -- chapter_68_line_20: GL tag disintegration.
  have row_20 : (gl_implication24 N succ add) := by
    exact row_37.1.1.1.1.1.2
  -- chapter_68_line_19: GL tag expansion.
  have row_19 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_20)
  -- chapter_68_line_18: GL tag task formulation.
  have row_18 : (add y z c) := by
    exact assumption_18
  -- chapter_68_line_17: GL tag task formulation.
  have row_17 : (succ x y) := by
    exact assumption_17
  -- chapter_68_line_16: GL tag task formulation.
  have row_16 : (succ z t) := by
    exact assumption_16
  -- chapter_68_line_15: GL tag recursion.
  have row_15 : (∀ («ỹ» : α) («c̃» : α), ((add «ỹ» z «c̃») → ((succ previous «ỹ») → ((succ z t) → (add t previous «c̃»))))) := by
    exact assumption_15
  -- chapter_68_line_14: GL tag recursion.
  have row_14 : (succ previous x) := by
    exact assumption_14
  -- chapter_68_line_13: GL tag implication grouping.
  have row_13 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_23
    have auxiliary_source_2 := row_25
    have auxiliary_source_3 := row_27
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_68_line_12: GL tag implication.
  have row_12 : (gl_and21 y N z N c N) := by
    apply row_13
    exact row_18
  -- chapter_68_line_11: GL tag implication.
  have row_11 : (N x) := by
    apply row_31
    exact row_14
  -- chapter_68_line_10: GL tag expansion.
  have row_10 : (((N y) ∧ (N z)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_12)
  -- chapter_68_line_9: GL tag disintegration.
  have row_9 : (N z) := by
    exact row_10.1.2
  -- chapter_68_line_8: GL tag implication.
  have row_8 : (gl_existence1 N x z add) := by
    apply row_21
    exact row_11
    exact row_9
  -- chapter_68_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (u : α), ((N u) → (¬ (add x z u))))) := by
    simpa only [gl_existence1] using (row_8)
  have exists_row_7 : ∃ (u : α), ((N u) ∧ (add x z u)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro u counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u, witness_row_7⟩ := exists_row_7
  -- chapter_68_line_6: GL tag disintegration.
  have row_6 : (add x z u) := by
    exact witness_row_7.2
  -- chapter_68_line_5: GL tag implication.
  have row_5 : (add t previous u) := by
    apply row_15
    exact row_6
    exact row_14
    exact row_16
  -- chapter_68_line_4: GL tag theorem.
  have row_4 := peano_source_026 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_68_line_3: GL tag implication.
  have row_3 : (succ u c) := by
    apply row_4
    exact row_18
    exact row_6
    exact row_17
  -- chapter_68_line_2: GL tag implication.
  have row_2 : (N previous) := by
    apply row_33
    exact row_14
  -- chapter_68_line_1: GL tag implication.
  have row_1 : (add t x c) := by
    apply row_19
    exact row_2
    exact row_14
    exact row_5
    exact row_3
  exact row_1

theorem peano_source_036
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (y : α) (z : α) (c : α), ((add y z c) → (∀ (x : α), ((succ x y) → (∀ (t : α), ((succ z t) → (add t x c))))))) := by
  intro y
  intro z
  intro c
  intro premise_1
  intro x
  intro premise_2
  intro t
  intro premise_3
  have inductionMember : N x := by
    have typingRule := peano_source_036_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule x y premise_2
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (y : α) (z : α) (c : α), ((add y z c) → ((succ zero y) → (∀ (t : α), ((succ z t) → (add t zero c)))))) := by
    intro y
    intro z
    intro c
    intro base_premise_1
    intro base_premise_2
    intro t
    intro base_premise_3
    have zeroRule := peano_source_036_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule c t zero y z base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (y : α) (z : α) (c : α), ((add y z c) → ((succ induction_n y) → (∀ (t : α), ((succ z t) → (add t induction_n c)))))) → ∀ induction_m, succ induction_n induction_m → (∀ (y : α) (z : α) (c : α), ((add y z c) → ((succ induction_m y) → (∀ (t : α), ((succ z t) → (add t induction_m c)))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro y
    intro z
    intro c
    intro step_premise_1
    intro step_premise_2
    intro t
    intro step_premise_3
    have step_induction_assumption_1 :
        (∀ («ỹ» : α) («c̃» : α), ((add «ỹ» z «c̃») → ((succ induction_n «ỹ») → ((succ z t) → (add t induction_n «c̃»))))) := by
      intro «ỹ»
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      intro step_induction_assumption_1_premise_2
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_036_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule c induction_n t induction_m y z step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (y : α) (z : α) (c : α), ((add y z c) → ((succ x y) → (∀ (t : α), ((succ z t) → (add t x c)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α) (z : α) (c : α), ((add y z c) → ((succ induction_value y) → (∀ (t : α), ((succ z t) → (add t induction_value c)))))))
      x
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y z c premise_1 premise_2 t premise_3

theorem peano_source_039
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (y : α), ((succ a y) → (∀ (z : α), ((succ c z) → (add y b z))))))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro y
  intro premise_2
  intro z
  intro premise_3
  -- chapter_75_line_23: GL tag task formulation.
  have row_23 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_75_line_22: GL tag expansion.
  have row_22 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_23)
  -- chapter_75_line_21: GL tag disintegration.
  have row_21 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_22.1
  -- chapter_75_line_20: GL tag expansion.
  have row_20 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_21)
  -- chapter_75_line_19: GL tag disintegration.
  have row_19 : (gl_fXYZ add N N N) := by
    exact row_20.1.1.1.1.1.1.1.1.1.2
  -- chapter_75_line_18: GL tag expansion.
  have row_18 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_19)
  -- chapter_75_line_17: GL tag disintegration.
  have row_17 : (gl_implication12 add N) := by
    exact row_18.1.1.1.2
  -- chapter_75_line_16: GL tag expansion.
  have row_16 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_17)
  -- chapter_75_line_15: GL tag disintegration.
  have row_15 : (gl_fXY succ N N) := by
    exact row_20.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_75_line_14: GL tag expansion.
  have row_14 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_15)
  -- chapter_75_line_13: GL tag disintegration.
  have row_13 : (gl_implication6 N N succ) := by
    exact row_14.1.2
  -- chapter_75_line_12: GL tag expansion.
  have row_12 : (∀ («x̃» : α), ((N «x̃») → (gl_existence0 N «x̃» succ))) := by
    simpa only [gl_implication6] using (row_13)
  -- chapter_75_line_11: GL tag task formulation.
  have row_11 : (add a b c) := by
    exact premise_1
  -- chapter_75_line_10: GL tag task formulation.
  have row_10 : (succ a y) := by
    exact premise_2
  -- chapter_75_line_9: GL tag task formulation.
  have row_9 : (succ c z) := by
    exact premise_3
  -- chapter_75_line_8: GL tag implication.
  have row_8 : (N b) := by
    apply row_16
    exact row_11
  -- chapter_75_line_7: GL tag implication.
  have row_7 : (gl_existence0 N b succ) := by
    apply row_12
    exact row_8
  -- chapter_75_line_6: GL tag expansion.
  have row_6 : (¬ (∀ (t : α), ((N t) → (¬ (succ b t))))) := by
    simpa only [gl_existence0] using (row_7)
  have exists_row_6 : ∃ (t : α), ((N t) ∧ (succ b t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_6
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_6⟩ := exists_row_6
  -- chapter_75_line_5: GL tag disintegration.
  have row_5 : (succ b t) := by
    exact witness_row_6.2
  -- chapter_75_line_4: GL tag theorem.
  have row_4 := peano_source_001 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_75_line_3: GL tag implication.
  have row_3 : (add a t z) := by
    apply row_4
    exact row_11
    exact row_5
    exact row_9
  -- chapter_75_line_2: GL tag theorem.
  have row_2 := peano_source_002 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_75_line_1: GL tag implication.
  have row_1 : (add y b z) := by
    apply row_2
    exact row_3
    exact row_10
    exact row_5
  exact row_1

private theorem peano_source_047_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (x : α)
    (y : α)
    (assumption_2 : (succ x y))
    : (N x) := by
  -- chapter_89_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_89_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_89_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_89_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_89_line_6: GL tag disintegration.
  have row_6 : (gl_fXY succ N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_89_line_5: GL tag expansion.
  have row_5 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_6)
  -- chapter_89_line_4: GL tag disintegration.
  have row_4 : (gl_implication0 succ N) := by
    exact row_5.1.1.1
  -- chapter_89_line_3: GL tag expansion.
  have row_3 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_4)
  -- chapter_89_line_2: GL tag task formulation.
  have row_2 : (succ x y) := by
    exact assumption_2
  -- chapter_89_line_1: GL tag implication.
  have row_1 : (N x) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_047_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (x : α)
    (y : α)
    (assumption_26 : (succ x y))
    (assumption_25 : (x = zero))
    : (add one x y) := by
  -- chapter_90_line_46: GL tag task formulation.
  have row_46 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_90_line_45: GL tag expansion.
  have row_45 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_46)
  -- chapter_90_line_44: GL tag disintegration.
  have row_44 : (succ zero one) := by
    exact row_45.2
  -- chapter_90_line_43: GL tag disintegration.
  have row_43 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_45.1
  -- chapter_90_line_42: GL tag expansion.
  have row_42 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_43)
  -- chapter_90_line_41: GL tag disintegration.
  have row_41 : (N zero) := by
    exact row_42.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_90_line_40: GL tag disintegration.
  have row_40 : (gl_fXYZ add N N N) := by
    exact row_42.1.1.1.1.1.1.1.1.1.2
  -- chapter_90_line_39: GL tag expansion.
  have row_39 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_40)
  -- chapter_90_line_38: GL tag disintegration.
  have row_38 : (gl_implication18 N N N add) := by
    exact row_39.1.2
  -- chapter_90_line_37: GL tag expansion.
  have row_37 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_38)
  -- chapter_90_line_36: GL tag disintegration.
  have row_36 : (gl_fXY succ N N) := by
    exact row_42.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_90_line_35: GL tag expansion.
  have row_35 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_36)
  -- chapter_90_line_34: GL tag disintegration.
  have row_34 : (gl_implication1 succ N) := by
    exact row_35.1.1.2
  -- chapter_90_line_33: GL tag expansion.
  have row_33 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_34)
  -- chapter_90_line_32: GL tag disintegration.
  have row_32 : (gl_implication0 succ N) := by
    exact row_35.1.1.1
  -- chapter_90_line_31: GL tag expansion.
  have row_31 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_32)
  -- chapter_90_line_30: GL tag disintegration.
  have row_30 : (gl_implication7 N succ) := by
    exact row_35.2
  -- chapter_90_line_29: GL tag expansion.
  have row_29 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_30)
  -- chapter_90_line_28: GL tag disintegration.
  have row_28 : (gl_implication22 N zero add) := by
    exact row_42.1.1.1.1.1.1.1.2
  -- chapter_90_line_27: GL tag expansion.
  have row_27 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_28)
  -- chapter_90_line_26: GL tag task formulation.
  have row_26 : (succ x y) := by
    exact assumption_26
  -- chapter_90_line_25: GL tag recursion.
  have row_25 : (x = zero) := by
    exact assumption_25
  -- chapter_90_line_24: GL tag implication grouping.
  have row_24 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_31
    have auxiliary_source_2 := row_33
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_90_line_23: GL tag implication.
  have row_23 : (gl_and20 x N y N) := by
    apply row_24
    exact row_26
  -- chapter_90_line_22: GL tag expansion.
  have row_22 : ((N x) ∧ (N y)) := by
    simpa only [gl_and20] using (row_23)
  -- chapter_90_line_21: GL tag disintegration.
  have row_21 : (N x) := by
    exact row_22.1
  -- chapter_90_line_20: GL tag implication.
  have row_20 : (gl_and20 zero N one N) := by
    apply row_24
    exact row_44
  -- chapter_90_line_19: GL tag expansion.
  have row_19 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_20)
  -- chapter_90_line_18: GL tag disintegration.
  have row_18 : (N one) := by
    exact row_19.2
  -- chapter_90_line_17: GL tag implication.
  have row_17 : (gl_existence1 N x one add) := by
    apply row_37
    exact row_21
    exact row_18
  -- chapter_90_line_16: GL tag expansion.
  have row_16 : (¬ (∀ (c : α), ((N c) → (¬ (add x one c))))) := by
    simpa only [gl_existence1] using (row_17)
  have exists_row_16 : ∃ (c : α), ((N c) ∧ (add x one c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_16
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_16⟩ := exists_row_16
  -- chapter_90_line_15: GL tag disintegration.
  have row_15 : (add x one c) := by
    exact witness_row_16.2
  -- chapter_90_line_14: GL tag disintegration.
  have row_14 : (N c) := by
    exact witness_row_16.1
  -- chapter_90_line_13: GL tag theorem.
  have row_13 := peano_source_046 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_90_line_12: GL tag implication.
  have row_12 : (succ x c) := by
    apply row_13
    exact row_15
  -- chapter_90_line_11: GL tag implication.
  have row_11 : (y = c) := by
    apply row_29
    exact row_21
    exact row_26
    exact row_12
  -- chapter_90_line_10: GL tag implication.
  have row_10 : (N y) := by
    apply row_33
    exact row_26
  -- chapter_90_line_9: GL tag implication.
  have row_9 : (add y zero c) := by
    apply row_27
    exact row_11
    exact row_10
    exact row_14
  -- chapter_90_line_8: GL tag symmetry of equality.
  have row_8 : (zero = x) := by
    exact Eq.symm row_25
  -- chapter_90_line_7: GL tag equality1.
  have row_7 : (succ x one) := by
    have equality_source := row_44
    have equality_step_1 := row_8
    revert equality_source
    revert equality_step_1
    generalize zero = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_90_line_6: GL tag implication.
  have row_6 : (c = one) := by
    apply row_29
    exact row_21
    exact row_12
    exact row_7
  -- chapter_90_line_5: GL tag equality1.
  have row_5 : (succ zero y) := by
    have equality_source := row_26
    have equality_step_1 := row_25
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_90_line_4: GL tag implication.
  have row_4 : (y = one) := by
    apply row_29
    exact row_41
    exact row_5
    exact row_44
  -- chapter_90_line_3: GL tag equality1.
  have row_3 : (add one zero one) := by
    have equality_source := row_9
    have equality_step_1 := row_4
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize one = equality_name_2
    generalize c = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_90_line_2: GL tag implication.
  have row_2 : (one = y) := by
    apply row_29
    exact row_41
    exact row_44
    exact row_5
  -- chapter_90_line_1: GL tag equality1.
  have row_1 : (add one x y) := by
    have equality_source := row_3
    have equality_step_1 := row_8
    have equality_step_2 := row_2
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize x = equality_name_2
    generalize one = equality_name_3
    generalize y = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_047_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (previous : α)
    (x : α)
    (y : α)
    (assumption_10 : (succ x y))
    (assumption_9 : (∀ («ỹ» : α), ((succ previous «ỹ») → (add one previous «ỹ»))))
    (assumption_8 : (succ previous x))
    : (add one x y) := by
  -- chapter_91_line_29: GL tag task formulation.
  have row_29 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_91_line_28: GL tag expansion.
  have row_28 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_29)
  -- chapter_91_line_27: GL tag disintegration.
  have row_27 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_28.1
  -- chapter_91_line_26: GL tag expansion.
  have row_26 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_27)
  -- chapter_91_line_25: GL tag disintegration.
  have row_25 : (gl_fXY succ N N) := by
    exact row_26.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_91_line_24: GL tag expansion.
  have row_24 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_25)
  -- chapter_91_line_23: GL tag disintegration.
  have row_23 : (gl_implication0 succ N) := by
    exact row_24.1.1.1
  -- chapter_91_line_22: GL tag expansion.
  have row_22 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_23)
  -- chapter_91_line_21: GL tag disintegration.
  have row_21 : (gl_implication1 succ N) := by
    exact row_24.1.1.2
  -- chapter_91_line_20: GL tag expansion.
  have row_20 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_21)
  -- chapter_91_line_19: GL tag disintegration.
  have row_19 : (N zero) := by
    exact row_26.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_91_line_18: GL tag disintegration.
  have row_18 : (gl_fXYZ add N N N) := by
    exact row_26.1.1.1.1.1.1.1.1.1.2
  -- chapter_91_line_17: GL tag expansion.
  have row_17 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_18)
  -- chapter_91_line_16: GL tag disintegration.
  have row_16 : (gl_implication18 N N N add) := by
    exact row_17.1.2
  -- chapter_91_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_16)
  -- chapter_91_line_14: GL tag disintegration.
  have row_14 : (gl_implication21 N zero add) := by
    exact row_26.1.1.1.1.1.1.1.1.2
  -- chapter_91_line_13: GL tag expansion.
  have row_13 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_14)
  -- chapter_91_line_12: GL tag disintegration.
  have row_12 : (gl_implication24 N succ add) := by
    exact row_26.1.1.1.1.1.2
  -- chapter_91_line_11: GL tag expansion.
  have row_11 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_12)
  -- chapter_91_line_10: GL tag task formulation.
  have row_10 : (succ x y) := by
    exact assumption_10
  -- chapter_91_line_9: GL tag recursion.
  have row_9 : (∀ («ỹ» : α), ((succ previous «ỹ») → (add one previous «ỹ»))) := by
    exact assumption_9
  -- chapter_91_line_8: GL tag recursion.
  have row_8 : (succ previous x) := by
    exact assumption_8
  -- chapter_91_line_7: GL tag implication.
  have row_7 : (N x) := by
    apply row_20
    exact row_8
  -- chapter_91_line_6: GL tag implication.
  have row_6 : (gl_existence1 N x zero add) := by
    apply row_15
    exact row_7
    exact row_19
  -- chapter_91_line_5: GL tag expansion.
  have row_5 : (¬ (∀ (c : α), ((N c) → (¬ (add x zero c))))) := by
    simpa only [gl_existence1] using (row_6)
  have exists_row_5 : ∃ (c : α), ((N c) ∧ (add x zero c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_5
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_5⟩ := exists_row_5
  -- chapter_91_line_4: GL tag disintegration.
  have row_4 : (add x zero c) := by
    exact witness_row_5.2
  -- chapter_91_line_3: GL tag implication.
  have row_3 : (add one previous x) := by
    apply row_9
    exact row_8
  -- chapter_91_line_2: GL tag implication.
  have row_2 : (N previous) := by
    apply row_22
    exact row_8
  -- chapter_91_line_1: GL tag implication.
  have row_1 : (add one x y) := by
    apply row_11
    exact row_2
    exact row_8
    exact row_3
    exact row_10
  exact row_1

theorem peano_source_047
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((succ x y) → (add one x y))) := by
  intro x
  intro y
  intro premise_1
  have inductionMember : N x := by
    have typingRule := peano_source_047_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule x y premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (y : α), ((succ zero y) → (add one zero y))) := by
    intro y
    intro base_premise_1
    have zeroRule := peano_source_047_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero y base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (y : α), ((succ induction_n y) → (add one induction_n y))) → ∀ induction_m, succ induction_n induction_m → (∀ (y : α), ((succ induction_m y) → (add one induction_m y))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro y
    intro step_premise_1
    have step_induction_assumption_1 :
        (∀ («ỹ» : α), ((succ induction_n «ỹ») → (add one induction_n «ỹ»))) := by
      intro «ỹ»
      intro step_induction_assumption_1_premise_1
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_047_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_n induction_m y step_premise_1 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (y : α), ((succ x y) → (add one x y))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α), ((succ induction_value y) → (add one induction_value y))))
      x
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y premise_1

private theorem peano_source_049_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (assumption_2 : (mul one b c))
    : (N b) := by
  -- chapter_93_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_93_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_93_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_93_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_93_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ mul N N N) := by
    exact row_7.1.1.1.1.2
  -- chapter_93_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_93_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 mul N) := by
    exact row_5.1.1.1.2
  -- chapter_93_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_93_line_2: GL tag task formulation.
  have row_2 : (mul one b c) := by
    exact assumption_2
  -- chapter_93_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_049_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (assumption_21 : (mul one b c))
    (assumption_20 : (b = zero))
    : (b = c) := by
  -- chapter_94_line_42: GL tag task formulation.
  have row_42 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_94_line_41: GL tag expansion.
  have row_41 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_42)
  -- chapter_94_line_40: GL tag disintegration.
  have row_40 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_41.1
  -- chapter_94_line_39: GL tag expansion.
  have row_39 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_40)
  -- chapter_94_line_38: GL tag disintegration.
  have row_38 : (N zero) := by
    exact row_39.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_94_line_37: GL tag disintegration.
  have row_37 : (gl_implication25 N zero mul) := by
    exact row_39.1.1.1.2
  -- chapter_94_line_36: GL tag expansion.
  have row_36 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_37)
  -- chapter_94_line_35: GL tag disintegration.
  have row_35 : (gl_implication26 zero N mul) := by
    exact row_39.1.1.2
  -- chapter_94_line_34: GL tag expansion.
  have row_34 : (∀ («c̃» : α), ((«c̃» = zero) → (∀ («ã» : α), ((N «ã») → ((N «c̃») → (mul «ã» zero «c̃»)))))) := by
    simpa only [gl_implication26] using (row_35)
  -- chapter_94_line_33: GL tag disintegration.
  have row_33 : (gl_fXYZ mul N N N) := by
    exact row_39.1.1.1.1.2
  -- chapter_94_line_32: GL tag expansion.
  have row_32 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_33)
  -- chapter_94_line_31: GL tag disintegration.
  have row_31 : (gl_implication13 mul N) := by
    exact row_32.1.1.2
  -- chapter_94_line_30: GL tag expansion.
  have row_30 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_31)
  -- chapter_94_line_29: GL tag disintegration.
  have row_29 : (gl_implication12 mul N) := by
    exact row_32.1.1.1.2
  -- chapter_94_line_28: GL tag expansion.
  have row_28 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_29)
  -- chapter_94_line_27: GL tag disintegration.
  have row_27 : (gl_implication11 mul N) := by
    exact row_32.1.1.1.1
  -- chapter_94_line_26: GL tag expansion.
  have row_26 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_27)
  -- chapter_94_line_25: GL tag disintegration.
  have row_25 : (gl_implication18 N N N mul) := by
    exact row_32.1.2
  -- chapter_94_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_25)
  -- chapter_94_line_23: GL tag disintegration.
  have row_23 : (gl_implication19 N N mul) := by
    exact row_32.2
  -- chapter_94_line_22: GL tag expansion.
  have row_22 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((mul «ã» «b̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_23)
  -- chapter_94_line_21: GL tag task formulation.
  have row_21 : (mul one b c) := by
    exact assumption_21
  -- chapter_94_line_20: GL tag recursion.
  have row_20 : (b = zero) := by
    exact assumption_20
  -- chapter_94_line_19: GL tag implication grouping.
  have row_19 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_26
    have auxiliary_source_2 := row_28
    have auxiliary_source_3 := row_30
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_94_line_18: GL tag implication.
  have row_18 : (gl_and21 one N b N c N) := by
    apply row_19
    exact row_21
  -- chapter_94_line_17: GL tag expansion.
  have row_17 : (((N one) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_18)
  -- chapter_94_line_16: GL tag disintegration.
  have row_16 : (N b) := by
    exact row_17.1.2
  -- chapter_94_line_15: GL tag disintegration.
  have row_15 : (N one) := by
    exact row_17.1.1
  -- chapter_94_line_14: GL tag implication.
  have row_14 : (gl_existence1 N b zero mul) := by
    apply row_24
    exact row_16
    exact row_38
  -- chapter_94_line_13: GL tag expansion.
  have row_13 : (¬ (∀ (d : α), ((N d) → (¬ (mul b zero d))))) := by
    simpa only [gl_existence1] using (row_14)
  have exists_row_13 : ∃ (d : α), ((N d) ∧ (mul b zero d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_13
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_13⟩ := exists_row_13
  -- chapter_94_line_12: GL tag disintegration.
  have row_12 : (mul b zero d) := by
    exact witness_row_13.2
  -- chapter_94_line_11: GL tag disintegration.
  have row_11 : (N d) := by
    exact witness_row_13.1
  -- chapter_94_line_10: GL tag implication.
  have row_10 : (d = zero) := by
    apply row_36
    exact row_16
    exact row_12
  -- chapter_94_line_9: GL tag implication.
  have row_9 : (mul one zero d) := by
    apply row_34
    exact row_10
    exact row_15
    exact row_11
  -- chapter_94_line_8: GL tag equality1.
  have row_8 : (mul one zero zero) := by
    have equality_source := row_9
    have equality_step_1 := row_10
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_94_line_7: GL tag theorem.
  have row_7 := peano_source_041 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_94_line_6: GL tag implication.
  have row_6 : (zero = d) := by
    apply row_7
    exact row_12
  -- chapter_94_line_5: GL tag symmetry of equality.
  have row_5 : (zero = b) := by
    exact Eq.symm row_20
  -- chapter_94_line_4: GL tag equality1.
  have row_4 : (mul one d b) := by
    have equality_source := row_8
    have equality_step_1 := row_5
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize b = equality_name_2
    generalize d = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_94_line_3: GL tag equality1.
  have row_3 : (mul one zero c) := by
    have equality_source := row_21
    have equality_step_1 := row_20
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_94_line_2: GL tag equality1.
  have row_2 : (mul one d c) := by
    have equality_source := row_3
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize zero = equality_name_1
    generalize d = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_94_line_1: GL tag implication.
  have row_1 : (b = c) := by
    apply row_22
    exact row_15
    exact row_11
    exact row_4
    exact row_2
  exact row_1

private theorem peano_source_049_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (c : α)
    (previous : α)
    (assumption_15 : (mul one b c))
    (assumption_14 : (∀ («c̃» : α), ((mul one previous «c̃») → (previous = «c̃»))))
    (assumption_13 : (succ previous b))
    : (b = c) := by
  -- chapter_95_line_34: GL tag task formulation.
  have row_34 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_95_line_33: GL tag expansion.
  have row_33 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_34)
  -- chapter_95_line_32: GL tag disintegration.
  have row_32 : (succ zero one) := by
    exact row_33.2
  -- chapter_95_line_31: GL tag disintegration.
  have row_31 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_33.1
  -- chapter_95_line_30: GL tag expansion.
  have row_30 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_31)
  -- chapter_95_line_29: GL tag disintegration.
  have row_29 : (gl_implication28 N succ mul add) := by
    exact row_30.2
  -- chapter_95_line_28: GL tag expansion.
  have row_28 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((mul «ã» «x̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «ỹ» «d̃») → (add «c̃» «ã» «d̃»))))))))) := by
    simpa only [gl_implication28] using (row_29)
  -- chapter_95_line_27: GL tag disintegration.
  have row_27 : (gl_fXYZ mul N N N) := by
    exact row_30.1.1.1.1.2
  -- chapter_95_line_26: GL tag expansion.
  have row_26 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_27)
  -- chapter_95_line_25: GL tag disintegration.
  have row_25 : (gl_implication18 N N N mul) := by
    exact row_26.1.2
  -- chapter_95_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_25)
  -- chapter_95_line_23: GL tag disintegration.
  have row_23 : (gl_fXY succ N N) := by
    exact row_30.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_95_line_22: GL tag expansion.
  have row_22 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_23)
  -- chapter_95_line_21: GL tag disintegration.
  have row_21 : (gl_implication0 succ N) := by
    exact row_22.1.1.1
  -- chapter_95_line_20: GL tag expansion.
  have row_20 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_21)
  -- chapter_95_line_19: GL tag disintegration.
  have row_19 : (gl_implication1 succ N) := by
    exact row_22.1.1.2
  -- chapter_95_line_18: GL tag expansion.
  have row_18 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_19)
  -- chapter_95_line_17: GL tag disintegration.
  have row_17 : (gl_implication7 N succ) := by
    exact row_22.2
  -- chapter_95_line_16: GL tag expansion.
  have row_16 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_17)
  -- chapter_95_line_15: GL tag task formulation.
  have row_15 : (mul one b c) := by
    exact assumption_15
  -- chapter_95_line_14: GL tag recursion.
  have row_14 : (∀ («c̃» : α), ((mul one previous «c̃») → (previous = «c̃»))) := by
    exact assumption_14
  -- chapter_95_line_13: GL tag recursion.
  have row_13 : (succ previous b) := by
    exact assumption_13
  -- chapter_95_line_12: GL tag implication.
  have row_12 : (N previous) := by
    apply row_20
    exact row_13
  -- chapter_95_line_11: GL tag implication.
  have row_11 : (N one) := by
    apply row_18
    exact row_32
  -- chapter_95_line_10: GL tag implication.
  have row_10 : (gl_existence1 N one previous mul) := by
    apply row_24
    exact row_11
    exact row_12
  -- chapter_95_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (x : α), ((N x) → (¬ (mul one previous x))))) := by
    simpa only [gl_existence1] using (row_10)
  have exists_row_9 : ∃ (x : α), ((N x) ∧ (mul one previous x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_9⟩ := exists_row_9
  -- chapter_95_line_8: GL tag disintegration.
  have row_8 : (mul one previous x) := by
    exact witness_row_9.2
  -- chapter_95_line_7: GL tag disintegration.
  have row_7 : (N x) := by
    exact witness_row_9.1
  -- chapter_95_line_6: GL tag implication.
  have row_6 : (previous = x) := by
    apply row_14
    exact row_8
  -- chapter_95_line_5: GL tag implication.
  have row_5 : (add x one c) := by
    apply row_28
    exact row_12
    exact row_13
    exact row_8
    exact row_15
  -- chapter_95_line_4: GL tag theorem.
  have row_4 := peano_source_046 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_95_line_3: GL tag implication.
  have row_3 : (succ x c) := by
    apply row_4
    exact row_5
  -- chapter_95_line_2: GL tag equality1.
  have row_2 : (succ x b) := by
    have equality_source := row_13
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_95_line_1: GL tag implication.
  have row_1 : (b = c) := by
    apply row_16
    exact row_7
    exact row_2
    exact row_3
  exact row_1

theorem peano_source_049
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (b : α) (c : α), ((mul one b c) → (b = c))) := by
  intro b
  intro c
  intro premise_1
  have inductionMember : N b := by
    have typingRule := peano_source_049_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b c premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (c : α), ((mul one zero c) → (zero = c))) := by
    intro c
    intro base_premise_1
    have zeroRule := peano_source_049_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero c base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (c : α), ((mul one induction_n c) → (induction_n = c))) → ∀ induction_m, succ induction_n induction_m → (∀ (c : α), ((mul one induction_m c) → (induction_m = c))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro c
    intro step_premise_1
    have step_induction_assumption_1 :
        (∀ («c̃» : α), ((mul one induction_n «c̃») → (induction_n = «c̃»))) := by
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_049_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_m c induction_n step_premise_1 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (c : α), ((mul one b c) → (b = c))) := by
    exact relationalInduction
      (fun induction_value => (∀ (c : α), ((mul one induction_value c) → (induction_value = c))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty c premise_1

private theorem peano_source_053_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (assumption_5 : (b = a))
    (assumption_4 : (mul a b zero))
    : (N b) := by
  -- chapter_101_line_13: GL tag task formulation.
  have row_13 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_101_line_12: GL tag expansion.
  have row_12 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_13)
  -- chapter_101_line_11: GL tag disintegration.
  have row_11 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_12.1
  -- chapter_101_line_10: GL tag expansion.
  have row_10 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_11)
  -- chapter_101_line_9: GL tag disintegration.
  have row_9 : (gl_fXYZ mul N N N) := by
    exact row_10.1.1.1.1.2
  -- chapter_101_line_8: GL tag expansion.
  have row_8 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_9)
  -- chapter_101_line_7: GL tag disintegration.
  have row_7 : (gl_implication11 mul N) := by
    exact row_8.1.1.1.1
  -- chapter_101_line_6: GL tag expansion.
  have row_6 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_7)
  -- chapter_101_line_5: GL tag task formulation.
  have row_5 : (b = a) := by
    exact assumption_5
  -- chapter_101_line_4: GL tag task formulation.
  have row_4 : (mul a b zero) := by
    exact assumption_4
  -- chapter_101_line_3: GL tag symmetry of equality.
  have row_3 : (a = b) := by
    exact Eq.symm row_5
  -- chapter_101_line_2: GL tag equality1.
  have row_2 : (mul b a zero) := by
    have equality_source := row_4
    have equality_step_1 := row_5
    have equality_step_2 := row_3
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize b = equality_name_1
    generalize a = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_101_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_6
    exact row_2
  exact row_1

private theorem peano_source_053_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (assumption_4 : (b = a))
    (assumption_3 : (b = zero))
    : (zero = a) := by
  -- chapter_102_line_4: GL tag task formulation.
  have row_4 : (b = a) := by
    exact assumption_4
  -- chapter_102_line_3: GL tag recursion.
  have row_3 : (b = zero) := by
    exact assumption_3
  -- chapter_102_line_2: GL tag symmetry of equality.
  have row_2 : (zero = b) := by
    exact Eq.symm row_3
  -- chapter_102_line_1: GL tag equality2.
  have row_1 : (zero = a) := by
    exact Eq.trans row_2 row_4
  exact row_1

private theorem peano_source_053_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (previous : α)
    (assumption_16 : (b = a))
    (assumption_15 : (mul a b zero))
    (assumption_14 : (succ previous b))
    : (zero = a) := by
  -- chapter_103_line_30: GL tag task formulation.
  have row_30 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_103_line_29: GL tag expansion.
  have row_29 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_30)
  -- chapter_103_line_28: GL tag disintegration.
  have row_28 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_29.1
  -- chapter_103_line_27: GL tag expansion.
  have row_27 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_28)
  -- chapter_103_line_26: GL tag disintegration.
  have row_26 : (gl_fXY succ N N) := by
    exact row_27.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_103_line_25: GL tag expansion.
  have row_25 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_26)
  -- chapter_103_line_24: GL tag disintegration.
  have row_24 : (gl_implication0 succ N) := by
    exact row_25.1.1.1
  -- chapter_103_line_23: GL tag expansion.
  have row_23 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_24)
  -- chapter_103_line_22: GL tag disintegration.
  have row_22 : (gl_fXYZ mul N N N) := by
    exact row_27.1.1.1.1.2
  -- chapter_103_line_21: GL tag expansion.
  have row_21 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_22)
  -- chapter_103_line_20: GL tag disintegration.
  have row_20 : (gl_implication11 mul N) := by
    exact row_21.1.1.1.1
  -- chapter_103_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_20)
  -- chapter_103_line_18: GL tag disintegration.
  have row_18 : (gl_implication18 N N N mul) := by
    exact row_21.1.2
  -- chapter_103_line_17: GL tag expansion.
  have row_17 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_18)
  -- chapter_103_line_16: GL tag task formulation.
  have row_16 : (b = a) := by
    exact assumption_16
  -- chapter_103_line_15: GL tag task formulation.
  have row_15 : (mul a b zero) := by
    exact assumption_15
  -- chapter_103_line_14: GL tag recursion.
  have row_14 : (succ previous b) := by
    exact assumption_14
  -- chapter_103_line_13: GL tag symmetry of equality.
  have row_13 : (a = b) := by
    exact Eq.symm row_16
  -- chapter_103_line_12: GL tag equality1.
  have row_12 : (mul b a zero) := by
    have equality_source := row_15
    have equality_step_1 := row_13
    have equality_step_2 := row_16
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize a = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_103_line_11: GL tag implication.
  have row_11 : (N b) := by
    apply row_19
    exact row_12
  -- chapter_103_line_10: GL tag implication.
  have row_10 : (N previous) := by
    apply row_23
    exact row_14
  -- chapter_103_line_9: GL tag implication.
  have row_9 : (gl_existence1 N b previous mul) := by
    apply row_17
    exact row_11
    exact row_10
  -- chapter_103_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (c : α), ((N c) → (¬ (mul b previous c))))) := by
    simpa only [gl_existence1] using (row_9)
  have exists_row_8 : ∃ (c : α), ((N c) ∧ (mul b previous c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_8⟩ := exists_row_8
  -- chapter_103_line_7: GL tag disintegration.
  have row_7 : (mul b previous c) := by
    exact witness_row_8.2
  -- chapter_103_line_6: GL tag equality1.
  have row_6 : (mul a previous c) := by
    have equality_source := row_7
    have equality_step_1 := row_16
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize a = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_103_line_5: GL tag anchor handling.
  have row_5 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_30
  -- chapter_103_line_4: GL tag theorem.
  have row_4 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_103_line_3: GL tag implication.
  have row_3 : (add c a zero) := by
    apply row_4
    exact row_15
    exact row_6
    exact row_14
  -- chapter_103_line_2: GL tag theorem.
  have row_2 := peano_source_052 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_103_line_1: GL tag implication.
  have row_1 : (zero = a) := by
    apply row_2
    exact row_3
  exact row_1

theorem peano_source_053
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (b : α) (a : α), ((b = a) → ((mul a b zero) → (zero = a)))) := by
  intro b
  intro a
  intro premise_1
  intro premise_2
  have inductionMember : N b := by
    have typingRule := peano_source_053_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b premise_1 premise_2
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α), ((zero = a) → ((mul a zero zero) → (zero = a)))) := by
    intro a
    intro base_premise_1
    intro base_premise_2
    have zeroRule := peano_source_053_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α), ((induction_n = a) → ((mul a induction_n zero) → (zero = a)))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α), ((induction_m = a) → ((mul a induction_m zero) → (zero = a)))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro step_premise_1
    intro step_premise_2
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_053_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m induction_n step_premise_1 step_premise_2 step_induction_assumption_1
  have inductionProperty : (∀ (a : α), ((b = a) → ((mul a b zero) → (zero = a)))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α), ((induction_value = a) → ((mul a induction_value zero) → (zero = a)))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a premise_1 premise_2

private theorem peano_source_056_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (assumption_2 : (mul a b zero))
    : (N b) := by
  -- chapter_108_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_108_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_108_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_108_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_108_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ mul N N N) := by
    exact row_7.1.1.1.1.2
  -- chapter_108_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_108_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 mul N) := by
    exact row_5.1.1.1.2
  -- chapter_108_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_108_line_2: GL tag task formulation.
  have row_2 : (mul a b zero) := by
    exact assumption_2
  -- chapter_108_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_056_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (assumption_7 : (mul a b zero))
    (assumption_6 : (b = zero))
    : (mul b a zero) := by
  -- chapter_109_line_8: GL tag task formulation.
  have row_8 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_109_line_7: GL tag task formulation.
  have row_7 : (mul a b zero) := by
    exact assumption_7
  -- chapter_109_line_6: GL tag recursion.
  have row_6 : (b = zero) := by
    exact assumption_6
  -- chapter_109_line_5: GL tag symmetry of equality.
  have row_5 : (zero = b) := by
    exact Eq.symm row_6
  -- chapter_109_line_4: GL tag equality1.
  have row_4 : (mul a zero b) := by
    have equality_source := row_7
    have equality_step_1 := row_6
    have equality_step_2 := row_5
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_109_line_3: GL tag theorem.
  have row_3 := peano_source_055 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_109_line_2: GL tag implication.
  have row_2 : (mul zero a b) := by
    apply row_3
    exact row_4
  -- chapter_109_line_1: GL tag equality1.
  have row_1 : (mul b a zero) := by
    have equality_source := row_2
    have equality_step_1 := row_5
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_056_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (previous : α)
    (assumption_16 : (mul a b zero))
    (assumption_15 : (succ previous b))
    : (mul b a zero) := by
  -- chapter_110_line_34: GL tag task formulation.
  have row_34 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_110_line_33: GL tag expansion.
  have row_33 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_34)
  -- chapter_110_line_32: GL tag disintegration.
  have row_32 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_33.1
  -- chapter_110_line_31: GL tag expansion.
  have row_31 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_32)
  -- chapter_110_line_30: GL tag disintegration.
  have row_30 : (gl_fXY succ N N) := by
    exact row_31.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_110_line_29: GL tag expansion.
  have row_29 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_30)
  -- chapter_110_line_28: GL tag disintegration.
  have row_28 : (gl_implication1 succ N) := by
    exact row_29.1.1.2
  -- chapter_110_line_27: GL tag expansion.
  have row_27 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_28)
  -- chapter_110_line_26: GL tag disintegration.
  have row_26 : (gl_implication0 succ N) := by
    exact row_29.1.1.1
  -- chapter_110_line_25: GL tag expansion.
  have row_25 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_26)
  -- chapter_110_line_24: GL tag disintegration.
  have row_24 : (gl_fXYZ mul N N N) := by
    exact row_31.1.1.1.1.2
  -- chapter_110_line_23: GL tag expansion.
  have row_23 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_24)
  -- chapter_110_line_22: GL tag disintegration.
  have row_22 : (gl_implication11 mul N) := by
    exact row_23.1.1.1.1
  -- chapter_110_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_22)
  -- chapter_110_line_20: GL tag disintegration.
  have row_20 : (gl_implication18 N N N mul) := by
    exact row_23.1.2
  -- chapter_110_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_20)
  -- chapter_110_line_18: GL tag disintegration.
  have row_18 : (gl_implication26 zero N mul) := by
    exact row_31.1.1.2
  -- chapter_110_line_17: GL tag expansion.
  have row_17 : (∀ («c̃» : α), ((«c̃» = zero) → (∀ («ã» : α), ((N «ã») → ((N «c̃») → (mul «ã» zero «c̃»)))))) := by
    simpa only [gl_implication26] using (row_18)
  -- chapter_110_line_16: GL tag task formulation.
  have row_16 : (mul a b zero) := by
    exact assumption_16
  -- chapter_110_line_15: GL tag recursion.
  have row_15 : (succ previous b) := by
    exact assumption_15
  -- chapter_110_line_14: GL tag implication.
  have row_14 : (N previous) := by
    apply row_25
    exact row_15
  -- chapter_110_line_13: GL tag implication.
  have row_13 : (N a) := by
    apply row_21
    exact row_16
  -- chapter_110_line_12: GL tag implication.
  have row_12 : (gl_existence1 N a previous mul) := by
    apply row_19
    exact row_13
    exact row_14
  -- chapter_110_line_11: GL tag expansion.
  have row_11 : (¬ (∀ (c : α), ((N c) → (¬ (mul a previous c))))) := by
    simpa only [gl_existence1] using (row_12)
  have exists_row_11 : ∃ (c : α), ((N c) ∧ (mul a previous c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_11
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_11⟩ := exists_row_11
  -- chapter_110_line_10: GL tag disintegration.
  have row_10 : (mul a previous c) := by
    exact witness_row_11.2
  -- chapter_110_line_9: GL tag anchor handling.
  have row_9 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_34
  -- chapter_110_line_8: GL tag theorem.
  have row_8 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_110_line_7: GL tag implication.
  have row_7 : (add c a zero) := by
    apply row_8
    exact row_16
    exact row_10
    exact row_15
  -- chapter_110_line_6: GL tag implication.
  have row_6 : (N b) := by
    apply row_27
    exact row_15
  -- chapter_110_line_5: GL tag theorem.
  have row_5 := peano_source_052 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_110_line_4: GL tag implication.
  have row_4 : (zero = a) := by
    apply row_5
    exact row_7
  -- chapter_110_line_3: GL tag symmetry of equality.
  have row_3 : (a = zero) := by
    exact Eq.symm row_4
  -- chapter_110_line_2: GL tag implication.
  have row_2 : (mul b zero a) := by
    apply row_17
    exact row_3
    exact row_6
    exact row_13
  -- chapter_110_line_1: GL tag equality1.
  have row_1 : (mul b a zero) := by
    have equality_source := row_2
    have equality_step_1 := row_4
    have equality_step_2 := row_3
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize a = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_056
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α), ((mul a b zero) → (mul b a zero))) := by
  intro a
  intro b
  intro premise_1
  have inductionMember : N b := by
    have typingRule := peano_source_056_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α), ((mul a zero zero) → (mul zero a zero))) := by
    intro a
    intro base_premise_1
    have zeroRule := peano_source_056_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α), ((mul a induction_n zero) → (mul induction_n a zero))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α), ((mul a induction_m zero) → (mul induction_m a zero))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro step_premise_1
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_056_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m induction_n step_premise_1 step_induction_assumption_1
  have inductionProperty : (∀ (a : α), ((mul a b zero) → (mul b a zero))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α), ((mul a induction_value zero) → (mul induction_value a zero))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a premise_1

private theorem peano_source_058_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (assumption_2 : (add a b one))
    : (N b) := by
  -- chapter_114_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_114_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_114_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_114_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_114_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_114_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_114_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_114_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_114_line_2: GL tag task formulation.
  have row_2 : (add a b one) := by
    exact assumption_2
  -- chapter_114_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_058_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (assumption_19 : (add a b one))
    (assumption_18 : (b = zero))
    : (add b a one) := by
  -- chapter_115_line_35: GL tag task formulation.
  have row_35 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_115_line_34: GL tag expansion.
  have row_34 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_35)
  -- chapter_115_line_33: GL tag disintegration.
  have row_33 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_34.1
  -- chapter_115_line_32: GL tag expansion.
  have row_32 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_33)
  -- chapter_115_line_31: GL tag disintegration.
  have row_31 : (gl_implication21 N zero add) := by
    exact row_32.1.1.1.1.1.1.1.1.2
  -- chapter_115_line_30: GL tag expansion.
  have row_30 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_31)
  -- chapter_115_line_29: GL tag disintegration.
  have row_29 : (gl_fXYZ add N N N) := by
    exact row_32.1.1.1.1.1.1.1.1.1.2
  -- chapter_115_line_28: GL tag expansion.
  have row_28 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_29)
  -- chapter_115_line_27: GL tag disintegration.
  have row_27 : (gl_implication13 add N) := by
    exact row_28.1.1.2
  -- chapter_115_line_26: GL tag expansion.
  have row_26 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_27)
  -- chapter_115_line_25: GL tag disintegration.
  have row_25 : (gl_implication12 add N) := by
    exact row_28.1.1.1.2
  -- chapter_115_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_25)
  -- chapter_115_line_23: GL tag disintegration.
  have row_23 : (gl_implication11 add N) := by
    exact row_28.1.1.1.1
  -- chapter_115_line_22: GL tag expansion.
  have row_22 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_23)
  -- chapter_115_line_21: GL tag disintegration.
  have row_21 : (gl_implication18 N N N add) := by
    exact row_28.1.2
  -- chapter_115_line_20: GL tag expansion.
  have row_20 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_21)
  -- chapter_115_line_19: GL tag task formulation.
  have row_19 : (add a b one) := by
    exact assumption_19
  -- chapter_115_line_18: GL tag recursion.
  have row_18 : (b = zero) := by
    exact assumption_18
  -- chapter_115_line_17: GL tag implication grouping.
  have row_17 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_22
    have auxiliary_source_2 := row_24
    have auxiliary_source_3 := row_26
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_115_line_16: GL tag implication.
  have row_16 : (gl_and21 a N b N one N) := by
    apply row_17
    exact row_19
  -- chapter_115_line_15: GL tag expansion.
  have row_15 : (((N a) ∧ (N b)) ∧ (N one)) := by
    simpa only [gl_and21] using (row_16)
  -- chapter_115_line_14: GL tag disintegration.
  have row_14 : (N a) := by
    exact row_15.1.1
  -- chapter_115_line_13: GL tag disintegration.
  have row_13 : (N b) := by
    exact row_15.1.2
  -- chapter_115_line_12: GL tag equality1.
  have row_12 : (add a zero one) := by
    have equality_source := row_19
    have equality_step_1 := row_18
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_115_line_11: GL tag implication.
  have row_11 : (a = one) := by
    apply row_30
    exact row_14
    exact row_12
  -- chapter_115_line_10: GL tag implication.
  have row_10 : (gl_existence1 N b a add) := by
    apply row_20
    exact row_13
    exact row_14
  -- chapter_115_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (c : α), ((N c) → (¬ (add b a c))))) := by
    simpa only [gl_existence1] using (row_10)
  have exists_row_9 : ∃ (c : α), ((N c) ∧ (add b a c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_9⟩ := exists_row_9
  -- chapter_115_line_8: GL tag disintegration.
  have row_8 : (add b a c) := by
    exact witness_row_9.2
  -- chapter_115_line_7: GL tag equality1.
  have row_7 : (add zero a c) := by
    have equality_source := row_8
    have equality_step_1 := row_18
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_115_line_6: GL tag theorem.
  have row_6 := peano_source_023 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_115_line_5: GL tag implication.
  have row_5 : (a = c) := by
    apply row_6
    exact row_7
  -- chapter_115_line_4: GL tag symmetry of equality.
  have row_4 : (c = a) := by
    exact Eq.symm row_5
  -- chapter_115_line_3: GL tag equality2.
  have row_3 : (c = one) := by
    exact Eq.trans row_4 row_11
  -- chapter_115_line_2: GL tag symmetry of equality.
  have row_2 : (zero = b) := by
    exact Eq.symm row_18
  -- chapter_115_line_1: GL tag equality1.
  have row_1 : (add b a one) := by
    have equality_source := row_7
    have equality_step_1 := row_2
    have equality_step_2 := row_3
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize b = equality_name_2
    generalize c = equality_name_3
    generalize one = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_058_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (previous : α)
    (assumption_30 : (add a b one))
    (assumption_29 : (succ previous b))
    : (add b a one) := by
  -- chapter_116_line_54: GL tag task formulation.
  have row_54 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_116_line_53: GL tag expansion.
  have row_53 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_54)
  -- chapter_116_line_52: GL tag disintegration.
  have row_52 : (succ zero one) := by
    exact row_53.2
  -- chapter_116_line_51: GL tag disintegration.
  have row_51 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_53.1
  -- chapter_116_line_50: GL tag expansion.
  have row_50 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_51)
  -- chapter_116_line_49: GL tag disintegration.
  have row_49 : (N zero) := by
    exact row_50.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_116_line_48: GL tag disintegration.
  have row_48 : (gl_implication10 N succ) := by
    exact row_50.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_116_line_47: GL tag expansion.
  have row_47 : (∀ («ỹ» : α), ((N «ỹ») → (∀ («x̃» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «z̃» «ỹ») → («x̃» = «z̃»))))))) := by
    simpa only [gl_implication10] using (row_48)
  -- chapter_116_line_46: GL tag disintegration.
  have row_46 : (gl_implication21 N zero add) := by
    exact row_50.1.1.1.1.1.1.1.1.2
  -- chapter_116_line_45: GL tag expansion.
  have row_45 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_46)
  -- chapter_116_line_44: GL tag disintegration.
  have row_44 : (gl_fXY succ N N) := by
    exact row_50.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_116_line_43: GL tag expansion.
  have row_43 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_44)
  -- chapter_116_line_42: GL tag disintegration.
  have row_42 : (gl_implication7 N succ) := by
    exact row_43.2
  -- chapter_116_line_41: GL tag expansion.
  have row_41 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_42)
  -- chapter_116_line_40: GL tag disintegration.
  have row_40 : (gl_implication0 succ N) := by
    exact row_43.1.1.1
  -- chapter_116_line_39: GL tag expansion.
  have row_39 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_40)
  -- chapter_116_line_38: GL tag disintegration.
  have row_38 : (gl_implication1 succ N) := by
    exact row_43.1.1.2
  -- chapter_116_line_37: GL tag expansion.
  have row_37 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_38)
  -- chapter_116_line_36: GL tag disintegration.
  have row_36 : (gl_fXYZ add N N N) := by
    exact row_50.1.1.1.1.1.1.1.1.1.2
  -- chapter_116_line_35: GL tag expansion.
  have row_35 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_36)
  -- chapter_116_line_34: GL tag disintegration.
  have row_34 : (gl_implication11 add N) := by
    exact row_35.1.1.1.1
  -- chapter_116_line_33: GL tag expansion.
  have row_33 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_34)
  -- chapter_116_line_32: GL tag disintegration.
  have row_32 : (gl_implication18 N N N add) := by
    exact row_35.1.2
  -- chapter_116_line_31: GL tag expansion.
  have row_31 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_32)
  -- chapter_116_line_30: GL tag task formulation.
  have row_30 : (add a b one) := by
    exact assumption_30
  -- chapter_116_line_29: GL tag recursion.
  have row_29 : (succ previous b) := by
    exact assumption_29
  -- chapter_116_line_28: GL tag implication.
  have row_28 : (N previous) := by
    apply row_39
    exact row_29
  -- chapter_116_line_27: GL tag implication.
  have row_27 : (N a) := by
    apply row_33
    exact row_30
  -- chapter_116_line_26: GL tag implication.
  have row_26 : (gl_existence1 N a previous add) := by
    apply row_31
    exact row_27
    exact row_28
  -- chapter_116_line_25: GL tag expansion.
  have row_25 : (¬ (∀ (d : α), ((N d) → (¬ (add a previous d))))) := by
    simpa only [gl_existence1] using (row_26)
  have exists_row_25 : ∃ (d : α), ((N d) ∧ (add a previous d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_25
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_25⟩ := exists_row_25
  -- chapter_116_line_24: GL tag disintegration.
  have row_24 : (add a previous d) := by
    exact witness_row_25.2
  -- chapter_116_line_23: GL tag implication.
  have row_23 : (N b) := by
    apply row_37
    exact row_29
  -- chapter_116_line_22: GL tag implication.
  have row_22 : (gl_existence1 N b a add) := by
    apply row_31
    exact row_23
    exact row_27
  -- chapter_116_line_21: GL tag anchor handling.
  have row_21 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_54
  -- chapter_116_line_20: GL tag theorem.
  have row_20 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_116_line_19: GL tag implication.
  have row_19 : (succ d one) := by
    apply row_20
    exact row_30
    exact row_24
    exact row_29
  -- chapter_116_line_18: GL tag implication.
  have row_18 : (N one) := by
    apply row_37
    exact row_52
  -- chapter_116_line_17: GL tag implication.
  have row_17 : (d = zero) := by
    apply row_47
    exact row_18
    exact row_19
    exact row_52
  -- chapter_116_line_16: GL tag equality1.
  have row_16 : (add a previous zero) := by
    have equality_source := row_24
    have equality_step_1 := row_17
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_116_line_15: GL tag theorem.
  have row_15 := peano_source_052 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_116_line_14: GL tag implication.
  have row_14 : (zero = previous) := by
    apply row_15
    exact row_16
  -- chapter_116_line_13: GL tag symmetry of equality.
  have row_13 : (previous = zero) := by
    exact Eq.symm row_14
  -- chapter_116_line_12: GL tag equality1.
  have row_12 : (succ zero b) := by
    have equality_source := row_29
    have equality_step_1 := row_13
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_116_line_11: GL tag implication.
  have row_11 : (b = one) := by
    apply row_41
    exact row_49
    exact row_12
    exact row_52
  -- chapter_116_line_10: GL tag expansion.
  have row_10 : (¬ (∀ (c : α), ((N c) → (¬ (add b a c))))) := by
    simpa only [gl_existence1] using (row_22)
  have exists_row_10 : ∃ (c : α), ((N c) ∧ (add b a c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_10
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_10⟩ := exists_row_10
  -- chapter_116_line_9: GL tag disintegration.
  have row_9 : (add b a c) := by
    exact witness_row_10.2
  -- chapter_116_line_8: GL tag theorem.
  have row_8 := peano_source_057 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_116_line_7: GL tag implication.
  have row_7 : (a = previous) := by
    apply row_8
    exact row_16
  -- chapter_116_line_6: GL tag equality2.
  have row_6 : (a = zero) := by
    exact Eq.trans row_7 row_13
  -- chapter_116_line_5: GL tag equality1.
  have row_5 : (add b zero c) := by
    have equality_source := row_9
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_116_line_4: GL tag implication.
  have row_4 : (b = c) := by
    apply row_45
    exact row_23
    exact row_5
  -- chapter_116_line_3: GL tag symmetry of equality.
  have row_3 : (c = b) := by
    exact Eq.symm row_4
  -- chapter_116_line_2: GL tag equality2.
  have row_2 : (c = one) := by
    exact Eq.trans row_3 row_11
  -- chapter_116_line_1: GL tag equality1.
  have row_1 : (add b a one) := by
    have equality_source := row_9
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize c = equality_name_1
    generalize one = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_058
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α), ((add a b one) → (add b a one))) := by
  intro a
  intro b
  intro premise_1
  have inductionMember : N b := by
    have typingRule := peano_source_058_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α), ((add a zero one) → (add zero a one))) := by
    intro a
    intro base_premise_1
    have zeroRule := peano_source_058_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α), ((add a induction_n one) → (add induction_n a one))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α), ((add a induction_m one) → (add induction_m a one))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro step_premise_1
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_058_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m induction_n step_premise_1 step_induction_assumption_1
  have inductionProperty : (∀ (a : α), ((add a b one) → (add b a one))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α), ((add a induction_value one) → (add induction_value a one))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a premise_1

theorem peano_source_059
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((add a b c) → ((b = c) → (zero = a)))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro premise_2
  -- chapter_117_line_22: GL tag task formulation.
  have row_22 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_117_line_21: GL tag expansion.
  have row_21 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_22)
  -- chapter_117_line_20: GL tag disintegration.
  have row_20 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_21.1
  -- chapter_117_line_19: GL tag expansion.
  have row_19 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_20)
  -- chapter_117_line_18: GL tag disintegration.
  have row_18 : (gl_fXYZ add N N N) := by
    exact row_19.1.1.1.1.1.1.1.1.1.2
  -- chapter_117_line_17: GL tag expansion.
  have row_17 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_18)
  -- chapter_117_line_16: GL tag disintegration.
  have row_16 : (gl_implication12 add N) := by
    exact row_17.1.1.1.2
  -- chapter_117_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_16)
  -- chapter_117_line_14: GL tag disintegration.
  have row_14 : (gl_implication22 N zero add) := by
    exact row_19.1.1.1.1.1.1.1.2
  -- chapter_117_line_13: GL tag expansion.
  have row_13 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_14)
  -- chapter_117_line_12: GL tag task formulation.
  have row_12 : (add a b c) := by
    exact premise_1
  -- chapter_117_line_11: GL tag task formulation.
  have row_11 : (b = c) := by
    exact premise_2
  -- chapter_117_line_10: GL tag symmetry of equality.
  have row_10 : (c = b) := by
    exact Eq.symm row_11
  -- chapter_117_line_9: GL tag equality1.
  have row_9 : (add a c b) := by
    have equality_source := row_12
    have equality_step_1 := row_11
    have equality_step_2 := row_10
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize b = equality_name_1
    generalize c = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_117_line_8: GL tag implication.
  have row_8 : (N c) := by
    apply row_15
    exact row_9
  -- chapter_117_line_7: GL tag implication.
  have row_7 : (N b) := by
    apply row_15
    exact row_12
  -- chapter_117_line_6: GL tag implication.
  have row_6 : (add b zero c) := by
    apply row_13
    exact row_11
    exact row_7
    exact row_8
  -- chapter_117_line_5: GL tag theorem.
  have row_5 := peano_source_034 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_117_line_4: GL tag implication.
  have row_4 : (add zero b c) := by
    apply row_5
    exact row_6
  -- chapter_117_line_3: GL tag anchor handling.
  have row_3 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_22
  -- chapter_117_line_2: GL tag theorem.
  have row_2 := peano_source_016 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_117_line_1: GL tag implication.
  have row_1 : (zero = a) := by
    apply row_2
    exact row_4
    exact row_12
  exact row_1

private theorem peano_source_022_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (d : α)
    (e : α)
    (assumption_2 : (mul b d e))
    : (N d) := by
  -- chapter_36_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_36_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_36_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_36_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_36_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ mul N N N) := by
    exact row_7.1.1.1.1.2
  -- chapter_36_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_36_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 mul N) := by
    exact row_5.1.1.1.2
  -- chapter_36_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_36_line_2: GL tag task formulation.
  have row_2 : (mul b d e) := by
    exact assumption_2
  -- chapter_36_line_1: GL tag implication.
  have row_1 : (N d) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_022_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (assumption_26 : (mul a b c))
    (assumption_25 : (mul a e c₁))
    (assumption_24 : (mul b d e))
    (assumption_23 : (d = zero))
    : (mul c d c₁) := by
  -- chapter_37_line_44: GL tag task formulation.
  have row_44 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_37_line_43: GL tag expansion.
  have row_43 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_44)
  -- chapter_37_line_42: GL tag disintegration.
  have row_42 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_43.1
  -- chapter_37_line_41: GL tag expansion.
  have row_41 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_42)
  -- chapter_37_line_40: GL tag disintegration.
  have row_40 : (gl_implication25 N zero mul) := by
    exact row_41.1.1.1.2
  -- chapter_37_line_39: GL tag expansion.
  have row_39 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_40)
  -- chapter_37_line_38: GL tag disintegration.
  have row_38 : (gl_fXYZ mul N N N) := by
    exact row_41.1.1.1.1.2
  -- chapter_37_line_37: GL tag expansion.
  have row_37 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_38)
  -- chapter_37_line_36: GL tag disintegration.
  have row_36 : (gl_implication19 N N mul) := by
    exact row_37.2
  -- chapter_37_line_35: GL tag expansion.
  have row_35 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((mul «ã» «b̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_36)
  -- chapter_37_line_34: GL tag disintegration.
  have row_34 : (gl_implication13 mul N) := by
    exact row_37.1.1.2
  -- chapter_37_line_33: GL tag expansion.
  have row_33 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_34)
  -- chapter_37_line_32: GL tag disintegration.
  have row_32 : (gl_implication12 mul N) := by
    exact row_37.1.1.1.2
  -- chapter_37_line_31: GL tag expansion.
  have row_31 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_32)
  -- chapter_37_line_30: GL tag disintegration.
  have row_30 : (gl_implication11 mul N) := by
    exact row_37.1.1.1.1
  -- chapter_37_line_29: GL tag expansion.
  have row_29 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_30)
  -- chapter_37_line_28: GL tag disintegration.
  have row_28 : (gl_implication26 zero N mul) := by
    exact row_41.1.1.2
  -- chapter_37_line_27: GL tag expansion.
  have row_27 : (∀ («c̃» : α), ((«c̃» = zero) → (∀ («ã» : α), ((N «ã») → ((N «c̃») → (mul «ã» zero «c̃»)))))) := by
    simpa only [gl_implication26] using (row_28)
  -- chapter_37_line_26: GL tag task formulation.
  have row_26 : (mul a b c) := by
    exact assumption_26
  -- chapter_37_line_25: GL tag task formulation.
  have row_25 : (mul a e c₁) := by
    exact assumption_25
  -- chapter_37_line_24: GL tag task formulation.
  have row_24 : (mul b d e) := by
    exact assumption_24
  -- chapter_37_line_23: GL tag recursion.
  have row_23 : (d = zero) := by
    exact assumption_23
  -- chapter_37_line_22: GL tag implication grouping.
  have row_22 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_29
    have auxiliary_source_2 := row_31
    have auxiliary_source_3 := row_33
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_37_line_21: GL tag implication.
  have row_21 : (gl_and21 a N b N c N) := by
    apply row_22
    exact row_26
  -- chapter_37_line_20: GL tag expansion.
  have row_20 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_21)
  -- chapter_37_line_19: GL tag disintegration.
  have row_19 : (N b) := by
    exact row_20.1.2
  -- chapter_37_line_18: GL tag disintegration.
  have row_18 : (N c) := by
    exact row_20.2
  -- chapter_37_line_17: GL tag equality1.
  have row_17 : (mul b zero e) := by
    have equality_source := row_24
    have equality_step_1 := row_23
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_37_line_16: GL tag implication.
  have row_16 : (e = zero) := by
    apply row_39
    exact row_19
    exact row_17
  -- chapter_37_line_15: GL tag symmetry of equality.
  have row_15 : (zero = d) := by
    exact Eq.symm row_23
  -- chapter_37_line_14: GL tag equality2.
  have row_14 : (e = d) := by
    exact Eq.trans row_16 row_15
  -- chapter_37_line_13: GL tag equality1.
  have row_13 : (mul a d c₁) := by
    have equality_source := row_25
    have equality_step_1 := row_14
    revert equality_source
    revert equality_step_1
    generalize e = equality_name_1
    generalize d = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_37_line_12: GL tag implication.
  have row_12 : (gl_and21 a N e N c₁ N) := by
    apply row_22
    exact row_25
  -- chapter_37_line_11: GL tag expansion.
  have row_11 : (((N a) ∧ (N e)) ∧ (N c₁)) := by
    simpa only [gl_and21] using (row_12)
  -- chapter_37_line_10: GL tag disintegration.
  have row_10 : (N a) := by
    exact row_11.1.1
  -- chapter_37_line_9: GL tag implication.
  have row_9 : (gl_and21 b N d N e N) := by
    apply row_22
    exact row_24
  -- chapter_37_line_8: GL tag expansion.
  have row_8 : (((N b) ∧ (N d)) ∧ (N e)) := by
    simpa only [gl_and21] using (row_9)
  -- chapter_37_line_7: GL tag disintegration.
  have row_7 : (N d) := by
    exact row_8.1.2
  -- chapter_37_line_6: GL tag implication.
  have row_6 : (mul a zero d) := by
    apply row_27
    exact row_23
    exact row_10
    exact row_7
  -- chapter_37_line_5: GL tag equality1.
  have row_5 : (mul a d zero) := by
    have equality_source := row_6
    have equality_step_1 := row_15
    have equality_step_2 := row_23
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize d = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_37_line_4: GL tag implication.
  have row_4 : (zero = c₁) := by
    apply row_35
    exact row_10
    exact row_7
    exact row_5
    exact row_13
  -- chapter_37_line_3: GL tag implication.
  have row_3 : (mul c zero d) := by
    apply row_27
    exact row_23
    exact row_18
    exact row_7
  -- chapter_37_line_2: GL tag equality1.
  have row_2 : (mul c zero zero) := by
    have equality_source := row_3
    have equality_step_1 := row_23
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_37_line_1: GL tag equality1.
  have row_1 : (mul c d c₁) := by
    have equality_source := row_2
    have equality_step_1 := row_4
    have equality_step_2 := row_15
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize c₁ = equality_name_2
    generalize d = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_022_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (previous : α)
    (assumption_41 : (mul a b c))
    (assumption_40 : (mul a e c₁))
    (assumption_39 : (mul b d e))
    (assumption_38 : ((mul a b c) → (∀ («c̃» : α) («d̃» : α), ((mul a «c̃» «d̃») → ((mul b previous «c̃») → (mul c previous «d̃»))))))
    (assumption_37 : (succ previous d))
    : (mul c d c₁) := by
  -- chapter_38_line_73: GL tag task formulation.
  have row_73 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_38_line_72: GL tag expansion.
  have row_72 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_73)
  -- chapter_38_line_71: GL tag disintegration.
  have row_71 : (succ zero one) := by
    exact row_72.2
  -- chapter_38_line_70: GL tag disintegration.
  have row_70 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_72.1
  -- chapter_38_line_69: GL tag expansion.
  have row_69 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_70)
  -- chapter_38_line_68: GL tag disintegration.
  have row_68 : (gl_implication21 N zero add) := by
    exact row_69.1.1.1.1.1.1.1.1.2
  -- chapter_38_line_67: GL tag expansion.
  have row_67 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_68)
  -- chapter_38_line_66: GL tag disintegration.
  have row_66 : (gl_fXYZ mul N N N) := by
    exact row_69.1.1.1.1.2
  -- chapter_38_line_65: GL tag expansion.
  have row_65 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_66)
  -- chapter_38_line_64: GL tag disintegration.
  have row_64 : (gl_implication19 N N mul) := by
    exact row_65.2
  -- chapter_38_line_63: GL tag expansion.
  have row_63 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((mul «ã» «b̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_64)
  -- chapter_38_line_62: GL tag disintegration.
  have row_62 : (gl_implication12 mul N) := by
    exact row_65.1.1.1.2
  -- chapter_38_line_61: GL tag expansion.
  have row_61 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_62)
  -- chapter_38_line_60: GL tag disintegration.
  have row_60 : (gl_implication11 mul N) := by
    exact row_65.1.1.1.1
  -- chapter_38_line_59: GL tag expansion.
  have row_59 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_60)
  -- chapter_38_line_58: GL tag disintegration.
  have row_58 : (gl_implication13 mul N) := by
    exact row_65.1.1.2
  -- chapter_38_line_57: GL tag expansion.
  have row_57 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_58)
  -- chapter_38_line_56: GL tag disintegration.
  have row_56 : (gl_implication18 N N N mul) := by
    exact row_65.1.2
  -- chapter_38_line_55: GL tag expansion.
  have row_55 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_56)
  -- chapter_38_line_54: GL tag disintegration.
  have row_54 : (gl_fXY succ N N) := by
    exact row_69.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_38_line_53: GL tag expansion.
  have row_53 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_54)
  -- chapter_38_line_52: GL tag disintegration.
  have row_52 : (gl_implication0 succ N) := by
    exact row_53.1.1.1
  -- chapter_38_line_51: GL tag expansion.
  have row_51 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_52)
  -- chapter_38_line_50: GL tag disintegration.
  have row_50 : (N zero) := by
    exact row_69.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_38_line_49: GL tag disintegration.
  have row_49 : (gl_fXYZ add N N N) := by
    exact row_69.1.1.1.1.1.1.1.1.1.2
  -- chapter_38_line_48: GL tag expansion.
  have row_48 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_49)
  -- chapter_38_line_47: GL tag disintegration.
  have row_47 : (gl_implication18 N N N add) := by
    exact row_48.1.2
  -- chapter_38_line_46: GL tag expansion.
  have row_46 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_47)
  -- chapter_38_line_45: GL tag disintegration.
  have row_45 : (gl_implication23 N succ add) := by
    exact row_69.1.1.1.1.1.1.2
  -- chapter_38_line_44: GL tag expansion.
  have row_44 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_45)
  -- chapter_38_line_43: GL tag disintegration.
  have row_43 : (gl_implication27 N succ mul add) := by
    exact row_69.1.2
  -- chapter_38_line_42: GL tag expansion.
  have row_42 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((mul «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «c̃» «ã» «d̃») → (mul «ã» «ỹ» «d̃»))))))))) := by
    simpa only [gl_implication27] using (row_43)
  -- chapter_38_line_41: GL tag task formulation.
  have row_41 : (mul a b c) := by
    exact assumption_41
  -- chapter_38_line_40: GL tag task formulation.
  have row_40 : (mul a e c₁) := by
    exact assumption_40
  -- chapter_38_line_39: GL tag task formulation.
  have row_39 : (mul b d e) := by
    exact assumption_39
  -- chapter_38_line_38: GL tag recursion.
  have row_38 : ((mul a b c) → (∀ («c̃» : α) («d̃» : α), ((mul a «c̃» «d̃») → ((mul b previous «c̃») → (mul c previous «d̃»))))) := by
    exact assumption_38
  -- chapter_38_line_37: GL tag recursion.
  have row_37 : (succ previous d) := by
    exact assumption_37
  -- chapter_38_line_36: GL tag implication.
  have row_36 : (N previous) := by
    apply row_51
    exact row_37
  -- chapter_38_line_35: GL tag implication grouping.
  have row_35 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_59
    have auxiliary_source_2 := row_61
    have auxiliary_source_3 := row_57
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_38_line_34: GL tag implication.
  have row_34 : (gl_and21 a N e N c₁ N) := by
    apply row_35
    exact row_40
  -- chapter_38_line_33: GL tag implication.
  have row_33 : (gl_and21 a N b N c N) := by
    apply row_35
    exact row_41
  -- chapter_38_line_32: GL tag expansion.
  have row_32 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_33)
  -- chapter_38_line_31: GL tag disintegration.
  have row_31 : (N b) := by
    exact row_32.1.2
  -- chapter_38_line_30: GL tag implication.
  have row_30 : (gl_existence1 N b previous mul) := by
    apply row_55
    exact row_31
    exact row_36
  -- chapter_38_line_29: GL tag expansion.
  have row_29 : (¬ (∀ (b₁ : α), ((N b₁) → (¬ (mul b previous b₁))))) := by
    simpa only [gl_existence1] using (row_30)
  have exists_row_29 : ∃ (b₁ : α), ((N b₁) ∧ (mul b previous b₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_29
      intro b₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b₁, witness_row_29⟩ := exists_row_29
  -- chapter_38_line_28: GL tag disintegration.
  have row_28 : (N b₁) := by
    exact witness_row_29.1
  -- chapter_38_line_27: GL tag disintegration.
  have row_27 : (mul b previous b₁) := by
    exact witness_row_29.2
  -- chapter_38_line_26: GL tag expansion.
  have row_26 : (((N a) ∧ (N e)) ∧ (N c₁)) := by
    simpa only [gl_and21] using (row_34)
  -- chapter_38_line_25: GL tag disintegration.
  have row_25 : (N a) := by
    exact row_26.1.1
  -- chapter_38_line_24: GL tag implication.
  have row_24 : (gl_existence1 N a b₁ mul) := by
    apply row_55
    exact row_25
    exact row_28
  -- chapter_38_line_23: GL tag expansion.
  have row_23 : (¬ (∀ (e₁ : α), ((N e₁) → (¬ (mul a b₁ e₁))))) := by
    simpa only [gl_existence1] using (row_24)
  have exists_row_23 : ∃ (e₁ : α), ((N e₁) ∧ (mul a b₁ e₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_23
      intro e₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e₁, witness_row_23⟩ := exists_row_23
  -- chapter_38_line_22: GL tag disintegration.
  have row_22 : (mul a b₁ e₁) := by
    exact witness_row_23.2
  -- chapter_38_line_21: GL tag implication.
  have row_21 : (mul c previous e₁) := by
    apply row_38
    exact row_41
    exact row_22
    exact row_27
  -- chapter_38_line_20: GL tag implication.
  have row_20 : (gl_existence1 N previous zero add) := by
    apply row_46
    exact row_36
    exact row_50
  -- chapter_38_line_19: GL tag implication.
  have row_19 : (N c) := by
    apply row_57
    exact row_41
  -- chapter_38_line_18: GL tag implication.
  have row_18 : (gl_existence1 N c previous mul) := by
    apply row_55
    exact row_19
    exact row_36
  -- chapter_38_line_17: GL tag expansion.
  have row_17 : (¬ (∀ (d₁ : α), ((N d₁) → (¬ (mul c previous d₁))))) := by
    simpa only [gl_existence1] using (row_18)
  have exists_row_17 : ∃ (d₁ : α), ((N d₁) ∧ (mul c previous d₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_17
      intro d₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d₁, witness_row_17⟩ := exists_row_17
  -- chapter_38_line_16: GL tag disintegration.
  have row_16 : (mul c previous d₁) := by
    exact witness_row_17.2
  -- chapter_38_line_15: GL tag implication.
  have row_15 : (e₁ = d₁) := by
    apply row_63
    exact row_19
    exact row_36
    exact row_21
    exact row_16
  -- chapter_38_line_14: GL tag equality1.
  have row_14 : (mul a b₁ d₁) := by
    have equality_source := row_22
    have equality_step_1 := row_15
    revert equality_source
    revert equality_step_1
    generalize e₁ = equality_name_1
    generalize d₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_38_line_13: GL tag theorem.
  have row_13 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_38_line_12: GL tag implication.
  have row_12 : (add b₁ b e) := by
    apply row_13
    exact row_39
    exact row_27
    exact row_37
  -- chapter_38_line_11: GL tag theorem.
  have row_11 := peano_source_019 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_38_line_10: GL tag implication.
  have row_10 : (add d₁ c c₁) := by
    apply row_11
    exact row_14
    exact row_41
    exact row_40
    exact row_12
  -- chapter_38_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (x : α), ((N x) → (¬ (add previous zero x))))) := by
    simpa only [gl_existence1] using (row_20)
  have exists_row_9 : ∃ (x : α), ((N x) ∧ (add previous zero x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_9⟩ := exists_row_9
  -- chapter_38_line_8: GL tag disintegration.
  have row_8 : (add previous zero x) := by
    exact witness_row_9.2
  -- chapter_38_line_7: GL tag disintegration.
  have row_7 : (N x) := by
    exact witness_row_9.1
  -- chapter_38_line_6: GL tag implication.
  have row_6 : (previous = x) := by
    apply row_67
    exact row_36
    exact row_8
  -- chapter_38_line_5: GL tag equality1.
  have row_5 : (mul c x d₁) := by
    have equality_source := row_16
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_38_line_4: GL tag theorem.
  have row_4 := peano_source_021 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_38_line_3: GL tag implication.
  have row_3 : (add previous one d) := by
    apply row_4
    exact row_37
  -- chapter_38_line_2: GL tag implication.
  have row_2 : (succ x d) := by
    apply row_44
    exact row_50
    exact row_71
    exact row_8
    exact row_3
  -- chapter_38_line_1: GL tag implication.
  have row_1 : (mul c d c₁) := by
    apply row_42
    exact row_7
    exact row_2
    exact row_5
    exact row_10
  exact row_1

theorem peano_source_022
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α) (c₁ : α), ((mul a e c₁) → (∀ (d : α), ((mul b d e) → (mul c d c₁))))))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro e
  intro c₁
  intro premise_2
  intro d
  intro premise_3
  have inductionMember : N d := by
    have typingRule := peano_source_022_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b d e premise_3
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α) (c₁ : α), ((mul a e c₁) → ((mul b zero e) → (mul c zero c₁)))))) := by
    intro a
    intro b
    intro c
    intro base_premise_1
    intro e
    intro c₁
    intro base_premise_2
    intro base_premise_3
    have zeroRule := peano_source_022_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a b c c₁ zero e base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α) (c₁ : α), ((mul a e c₁) → ((mul b induction_n e) → (mul c induction_n c₁)))))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α) (c₁ : α), ((mul a e c₁) → ((mul b induction_m e) → (mul c induction_m c₁)))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro b
    intro c
    intro step_premise_1
    intro e
    intro c₁
    intro step_premise_2
    intro step_premise_3
    have step_induction_assumption_1 :
        ((mul a b c) → (∀ («c̃» : α) («d̃» : α), ((mul a «c̃» «d̃») → ((mul b induction_n «c̃») → (mul c induction_n «d̃»))))) := by
      intro step_induction_assumption_1_premise_1
      intro «c̃»
      intro «d̃»
      intro step_induction_assumption_1_premise_2
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_022_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a b c c₁ induction_m e induction_n step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α) (c₁ : α), ((mul a e c₁) → ((mul b d e) → (mul c d c₁)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α) (b : α) (c : α), ((mul a b c) → (∀ (e : α) (c₁ : α), ((mul a e c₁) → ((mul b induction_value e) → (mul c induction_value c₁)))))))
      d
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a b c premise_1 e c₁ premise_2 premise_3

private theorem peano_source_027_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (assumption_2 : (add a b c))
    : (N a) := by
  -- chapter_47_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_47_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_47_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_47_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_47_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_47_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_47_line_4: GL tag disintegration.
  have row_4 : (gl_implication11 add N) := by
    exact row_5.1.1.1.1
  -- chapter_47_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_4)
  -- chapter_47_line_2: GL tag task formulation.
  have row_2 : (add a b c) := by
    exact assumption_2
  -- chapter_47_line_1: GL tag implication.
  have row_1 : (N a) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_027_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (assumption_7 : (add a b c))
    (assumption_6 : (a = zero))
    : (add b a c) := by
  -- chapter_48_line_8: GL tag task formulation.
  have row_8 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_48_line_7: GL tag task formulation.
  have row_7 : (add a b c) := by
    exact assumption_7
  -- chapter_48_line_6: GL tag recursion.
  have row_6 : (a = zero) := by
    exact assumption_6
  -- chapter_48_line_5: GL tag equality1.
  have row_5 : (add zero b c) := by
    have equality_source := row_7
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_48_line_4: GL tag theorem.
  have row_4 := peano_source_025 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_48_line_3: GL tag implication.
  have row_3 : (add b zero c) := by
    apply row_4
    exact row_5
  -- chapter_48_line_2: GL tag symmetry of equality.
  have row_2 : (zero = a) := by
    exact Eq.symm row_6
  -- chapter_48_line_1: GL tag equality1.
  have row_1 : (add b a c) := by
    have equality_source := row_3
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize zero = equality_name_1
    generalize a = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_027_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (previous : α)
    (assumption_12 : (add a b c))
    (assumption_11 : (∀ («c̃» : α), ((add previous b «c̃») → (add b previous «c̃»))))
    (assumption_10 : (succ previous a))
    : (add b a c) := by
  -- chapter_49_line_28: GL tag task formulation.
  have row_28 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_49_line_27: GL tag expansion.
  have row_27 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_28)
  -- chapter_49_line_26: GL tag disintegration.
  have row_26 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_27.1
  -- chapter_49_line_25: GL tag expansion.
  have row_25 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_26)
  -- chapter_49_line_24: GL tag disintegration.
  have row_24 : (gl_fXY succ N N) := by
    exact row_25.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_49_line_23: GL tag expansion.
  have row_23 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_24)
  -- chapter_49_line_22: GL tag disintegration.
  have row_22 : (gl_implication0 succ N) := by
    exact row_23.1.1.1
  -- chapter_49_line_21: GL tag expansion.
  have row_21 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_22)
  -- chapter_49_line_20: GL tag disintegration.
  have row_20 : (gl_fXYZ add N N N) := by
    exact row_25.1.1.1.1.1.1.1.1.1.2
  -- chapter_49_line_19: GL tag expansion.
  have row_19 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_20)
  -- chapter_49_line_18: GL tag disintegration.
  have row_18 : (gl_implication12 add N) := by
    exact row_19.1.1.1.2
  -- chapter_49_line_17: GL tag expansion.
  have row_17 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_18)
  -- chapter_49_line_16: GL tag disintegration.
  have row_16 : (gl_implication18 N N N add) := by
    exact row_19.1.2
  -- chapter_49_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_16)
  -- chapter_49_line_14: GL tag disintegration.
  have row_14 : (gl_implication24 N succ add) := by
    exact row_25.1.1.1.1.1.2
  -- chapter_49_line_13: GL tag expansion.
  have row_13 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_14)
  -- chapter_49_line_12: GL tag task formulation.
  have row_12 : (add a b c) := by
    exact assumption_12
  -- chapter_49_line_11: GL tag recursion.
  have row_11 : (∀ («c̃» : α), ((add previous b «c̃») → (add b previous «c̃»))) := by
    exact assumption_11
  -- chapter_49_line_10: GL tag recursion.
  have row_10 : (succ previous a) := by
    exact assumption_10
  -- chapter_49_line_9: GL tag implication.
  have row_9 : (N previous) := by
    apply row_21
    exact row_10
  -- chapter_49_line_8: GL tag implication.
  have row_8 : (N b) := by
    apply row_17
    exact row_12
  -- chapter_49_line_7: GL tag implication.
  have row_7 : (gl_existence1 N previous b add) := by
    apply row_15
    exact row_9
    exact row_8
  -- chapter_49_line_6: GL tag expansion.
  have row_6 : (¬ (∀ (x : α), ((N x) → (¬ (add previous b x))))) := by
    simpa only [gl_existence1] using (row_7)
  have exists_row_6 : ∃ (x : α), ((N x) ∧ (add previous b x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_6
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_6⟩ := exists_row_6
  -- chapter_49_line_5: GL tag disintegration.
  have row_5 : (add previous b x) := by
    exact witness_row_6.2
  -- chapter_49_line_4: GL tag implication.
  have row_4 : (add b previous x) := by
    apply row_11
    exact row_5
  -- chapter_49_line_3: GL tag theorem.
  have row_3 := peano_source_026 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_49_line_2: GL tag implication.
  have row_2 : (succ x c) := by
    apply row_3
    exact row_12
    exact row_5
    exact row_10
  -- chapter_49_line_1: GL tag implication.
  have row_1 : (add b a c) := by
    apply row_13
    exact row_9
    exact row_10
    exact row_4
    exact row_2
  exact row_1

theorem peano_source_027
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((add a b c) → (add b a c))) := by
  intro a
  intro b
  intro c
  intro premise_1
  have inductionMember : N a := by
    have typingRule := peano_source_027_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b c premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (b : α) (c : α), ((add zero b c) → (add b zero c))) := by
    intro b
    intro c
    intro base_premise_1
    have zeroRule := peano_source_027_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero b c base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (b : α) (c : α), ((add induction_n b c) → (add b induction_n c))) → ∀ induction_m, succ induction_n induction_m → (∀ (b : α) (c : α), ((add induction_m b c) → (add b induction_m c))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro b
    intro c
    intro step_premise_1
    have step_induction_assumption_1 :
        (∀ («c̃» : α), ((add induction_n b «c̃») → (add b induction_n «c̃»))) := by
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_027_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_m b c induction_n step_premise_1 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (b : α) (c : α), ((add a b c) → (add b a c))) := by
    exact relationalInduction
      (fun induction_value => (∀ (b : α) (c : α), ((add induction_value b c) → (add b induction_value c))))
      a
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty b c premise_1

private theorem peano_source_037_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (d : α)
    (e : α)
    (assumption_2 : (add d b e))
    : (N b) := by
  -- chapter_69_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_69_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_69_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_69_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_69_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_69_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_69_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_69_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_69_line_2: GL tag task formulation.
  have row_2 : (add d b e) := by
    exact assumption_2
  -- chapter_69_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_037_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (assumption_18 : (add c d c₁))
    (assumption_17 : (add a b c))
    (assumption_16 : (add d b e))
    (assumption_15 : (b = zero))
    : (add e a c₁) := by
  -- chapter_70_line_32: GL tag task formulation.
  have row_32 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_70_line_31: GL tag expansion.
  have row_31 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_32)
  -- chapter_70_line_30: GL tag disintegration.
  have row_30 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_31.1
  -- chapter_70_line_29: GL tag expansion.
  have row_29 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_30)
  -- chapter_70_line_28: GL tag disintegration.
  have row_28 : (gl_fXYZ add N N N) := by
    exact row_29.1.1.1.1.1.1.1.1.1.2
  -- chapter_70_line_27: GL tag expansion.
  have row_27 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_28)
  -- chapter_70_line_26: GL tag disintegration.
  have row_26 : (gl_implication13 add N) := by
    exact row_27.1.1.2
  -- chapter_70_line_25: GL tag expansion.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_26)
  -- chapter_70_line_24: GL tag disintegration.
  have row_24 : (gl_implication12 add N) := by
    exact row_27.1.1.1.2
  -- chapter_70_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_24)
  -- chapter_70_line_22: GL tag disintegration.
  have row_22 : (gl_implication11 add N) := by
    exact row_27.1.1.1.1
  -- chapter_70_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_22)
  -- chapter_70_line_20: GL tag disintegration.
  have row_20 : (gl_implication21 N zero add) := by
    exact row_29.1.1.1.1.1.1.1.1.2
  -- chapter_70_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_20)
  -- chapter_70_line_18: GL tag task formulation.
  have row_18 : (add c d c₁) := by
    exact assumption_18
  -- chapter_70_line_17: GL tag task formulation.
  have row_17 : (add a b c) := by
    exact assumption_17
  -- chapter_70_line_16: GL tag task formulation.
  have row_16 : (add d b e) := by
    exact assumption_16
  -- chapter_70_line_15: GL tag recursion.
  have row_15 : (b = zero) := by
    exact assumption_15
  -- chapter_70_line_14: GL tag equality1.
  have row_14 : (add d zero e) := by
    have equality_source := row_16
    have equality_step_1 := row_15
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_70_line_13: GL tag implication grouping.
  have row_13 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_21
    have auxiliary_source_2 := row_23
    have auxiliary_source_3 := row_25
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_70_line_12: GL tag implication.
  have row_12 : (gl_and21 c N d N c₁ N) := by
    apply row_13
    exact row_18
  -- chapter_70_line_11: GL tag expansion.
  have row_11 : (((N c) ∧ (N d)) ∧ (N c₁)) := by
    simpa only [gl_and21] using (row_12)
  -- chapter_70_line_10: GL tag disintegration.
  have row_10 : (N d) := by
    exact row_11.1.2
  -- chapter_70_line_9: GL tag implication.
  have row_9 : (gl_and21 a N b N c N) := by
    apply row_13
    exact row_17
  -- chapter_70_line_8: GL tag expansion.
  have row_8 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_9)
  -- chapter_70_line_7: GL tag disintegration.
  have row_7 : (N a) := by
    exact row_8.1.1
  -- chapter_70_line_6: GL tag equality1.
  have row_6 : (add a zero c) := by
    have equality_source := row_17
    have equality_step_1 := row_15
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_70_line_5: GL tag theorem.
  have row_5 := peano_source_034 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_70_line_4: GL tag implication.
  have row_4 : (add zero a c) := by
    apply row_5
    exact row_6
  -- chapter_70_line_3: GL tag implication.
  have row_3 : (add zero d e) := by
    apply row_5
    exact row_14
  -- chapter_70_line_2: GL tag theorem.
  have row_2 := peano_source_004 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_70_line_1: GL tag implication.
  have row_1 : (add e a c₁) := by
    apply row_2
    exact row_4
    exact row_3
    exact row_18
  exact row_1

private theorem peano_source_037_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (previous : α)
    (assumption_35 : (add c d c₁))
    (assumption_34 : (add a b c))
    (assumption_33 : (add d b e))
    (assumption_32 : (∀ («c̃» : α) («ẽ» : α), ((add «c̃» d «ẽ») → ((add a previous «c̃») → (∀ («d̃» : α), ((add d previous «d̃») → (add «d̃» a «ẽ»)))))))
    (assumption_31 : (succ previous b))
    : (add e a c₁) := by
  -- chapter_71_line_55: GL tag task formulation.
  have row_55 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_71_line_54: GL tag expansion.
  have row_54 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_55)
  -- chapter_71_line_53: GL tag disintegration.
  have row_53 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_54.1
  -- chapter_71_line_52: GL tag expansion.
  have row_52 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_53)
  -- chapter_71_line_51: GL tag disintegration.
  have row_51 : (gl_fXY succ N N) := by
    exact row_52.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_71_line_50: GL tag expansion.
  have row_50 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_51)
  -- chapter_71_line_49: GL tag disintegration.
  have row_49 : (gl_implication0 succ N) := by
    exact row_50.1.1.1
  -- chapter_71_line_48: GL tag expansion.
  have row_48 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_49)
  -- chapter_71_line_47: GL tag disintegration.
  have row_47 : (gl_implication7 N succ) := by
    exact row_50.2
  -- chapter_71_line_46: GL tag expansion.
  have row_46 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_47)
  -- chapter_71_line_45: GL tag disintegration.
  have row_45 : (gl_fXYZ add N N N) := by
    exact row_52.1.1.1.1.1.1.1.1.1.2
  -- chapter_71_line_44: GL tag expansion.
  have row_44 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_45)
  -- chapter_71_line_43: GL tag disintegration.
  have row_43 : (gl_implication12 add N) := by
    exact row_44.1.1.1.2
  -- chapter_71_line_42: GL tag expansion.
  have row_42 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_43)
  -- chapter_71_line_41: GL tag disintegration.
  have row_41 : (gl_implication13 add N) := by
    exact row_44.1.1.2
  -- chapter_71_line_40: GL tag expansion.
  have row_40 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_41)
  -- chapter_71_line_39: GL tag disintegration.
  have row_39 : (gl_implication11 add N) := by
    exact row_44.1.1.1.1
  -- chapter_71_line_38: GL tag expansion.
  have row_38 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_39)
  -- chapter_71_line_37: GL tag disintegration.
  have row_37 : (gl_implication18 N N N add) := by
    exact row_44.1.2
  -- chapter_71_line_36: GL tag expansion.
  have row_36 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_37)
  -- chapter_71_line_35: GL tag task formulation.
  have row_35 : (add c d c₁) := by
    exact assumption_35
  -- chapter_71_line_34: GL tag task formulation.
  have row_34 : (add a b c) := by
    exact assumption_34
  -- chapter_71_line_33: GL tag task formulation.
  have row_33 : (add d b e) := by
    exact assumption_33
  -- chapter_71_line_32: GL tag recursion.
  have row_32 : (∀ («c̃» : α) («ẽ» : α), ((add «c̃» d «ẽ») → ((add a previous «c̃») → (∀ («d̃» : α), ((add d previous «d̃») → (add «d̃» a «ẽ»)))))) := by
    exact assumption_32
  -- chapter_71_line_31: GL tag recursion.
  have row_31 : (succ previous b) := by
    exact assumption_31
  -- chapter_71_line_30: GL tag implication.
  have row_30 : (N a) := by
    apply row_38
    exact row_34
  -- chapter_71_line_29: GL tag implication grouping.
  have row_29 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_38
    have auxiliary_source_2 := row_42
    have auxiliary_source_3 := row_40
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_71_line_28: GL tag implication.
  have row_28 : (gl_and21 c N d N c₁ N) := by
    apply row_29
    exact row_35
  -- chapter_71_line_27: GL tag implication.
  have row_27 : (N previous) := by
    apply row_48
    exact row_31
  -- chapter_71_line_26: GL tag expansion.
  have row_26 : (((N c) ∧ (N d)) ∧ (N c₁)) := by
    simpa only [gl_and21] using (row_28)
  -- chapter_71_line_25: GL tag disintegration.
  have row_25 : (N d) := by
    exact row_26.1.2
  -- chapter_71_line_24: GL tag implication.
  have row_24 : (gl_existence1 N d previous add) := by
    apply row_36
    exact row_25
    exact row_27
  -- chapter_71_line_23: GL tag implication.
  have row_23 : (gl_existence1 N a previous add) := by
    apply row_36
    exact row_30
    exact row_27
  -- chapter_71_line_22: GL tag expansion.
  have row_22 : (¬ (∀ (z : α), ((N z) → (¬ (add d previous z))))) := by
    simpa only [gl_existence1] using (row_24)
  have exists_row_22 : ∃ (z : α), ((N z) ∧ (add d previous z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_22
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_22⟩ := exists_row_22
  -- chapter_71_line_21: GL tag disintegration.
  have row_21 : (add d previous z) := by
    exact witness_row_22.2
  -- chapter_71_line_20: GL tag expansion.
  have row_20 : (¬ (∀ (y : α), ((N y) → (¬ (add a previous y))))) := by
    simpa only [gl_existence1] using (row_23)
  have exists_row_20 : ∃ (y : α), ((N y) ∧ (add a previous y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_20
      intro y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨y, witness_row_20⟩ := exists_row_20
  -- chapter_71_line_19: GL tag disintegration.
  have row_19 : (N y) := by
    exact witness_row_20.1
  -- chapter_71_line_18: GL tag disintegration.
  have row_18 : (add a previous y) := by
    exact witness_row_20.2
  -- chapter_71_line_17: GL tag implication.
  have row_17 : (gl_existence1 N y d add) := by
    apply row_36
    exact row_19
    exact row_25
  -- chapter_71_line_16: GL tag expansion.
  have row_16 : (¬ (∀ (x : α), ((N x) → (¬ (add y d x))))) := by
    simpa only [gl_existence1] using (row_17)
  have exists_row_16 : ∃ (x : α), ((N x) ∧ (add y d x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_16
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_16⟩ := exists_row_16
  -- chapter_71_line_15: GL tag disintegration.
  have row_15 : (add y d x) := by
    exact witness_row_16.2
  -- chapter_71_line_14: GL tag disintegration.
  have row_14 : (N x) := by
    exact witness_row_16.1
  -- chapter_71_line_13: GL tag implication.
  have row_13 : (add z a x) := by
    apply row_32
    exact row_15
    exact row_18
    exact row_21
  -- chapter_71_line_12: GL tag implication.
  have row_12 : (N e) := by
    apply row_40
    exact row_33
  -- chapter_71_line_11: GL tag implication.
  have row_11 : (gl_existence1 N e a add) := by
    apply row_36
    exact row_12
    exact row_30
  -- chapter_71_line_10: GL tag expansion.
  have row_10 : (¬ (∀ (d₁ : α), ((N d₁) → (¬ (add e a d₁))))) := by
    simpa only [gl_existence1] using (row_11)
  have exists_row_10 : ∃ (d₁ : α), ((N d₁) ∧ (add e a d₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_10
      intro d₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d₁, witness_row_10⟩ := exists_row_10
  -- chapter_71_line_9: GL tag disintegration.
  have row_9 : (add e a d₁) := by
    exact witness_row_10.2
  -- chapter_71_line_8: GL tag theorem.
  have row_8 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_71_line_7: GL tag implication.
  have row_7 : (succ z e) := by
    apply row_8
    exact row_33
    exact row_21
    exact row_31
  -- chapter_71_line_6: GL tag implication.
  have row_6 : (succ y c) := by
    apply row_8
    exact row_34
    exact row_18
    exact row_31
  -- chapter_71_line_5: GL tag theorem.
  have row_5 := peano_source_026 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_71_line_4: GL tag implication.
  have row_4 : (succ x d₁) := by
    apply row_5
    exact row_9
    exact row_13
    exact row_7
  -- chapter_71_line_3: GL tag implication.
  have row_3 : (succ x c₁) := by
    apply row_5
    exact row_35
    exact row_15
    exact row_6
  -- chapter_71_line_2: GL tag implication.
  have row_2 : (d₁ = c₁) := by
    apply row_46
    exact row_14
    exact row_4
    exact row_3
  -- chapter_71_line_1: GL tag equality1.
  have row_1 : (add e a c₁) := by
    have equality_source := row_9
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize d₁ = equality_name_1
    generalize c₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_037
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (c : α) (d : α) (c₁ : α), ((add c d c₁) → (∀ (a : α) (b : α), ((add a b c) → (∀ (e : α), ((add d b e) → (add e a c₁))))))) := by
  intro c
  intro d
  intro c₁
  intro premise_1
  intro a
  intro b
  intro premise_2
  intro e
  intro premise_3
  have inductionMember : N b := by
    have typingRule := peano_source_037_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b d e premise_3
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (c : α) (d : α) (c₁ : α), ((add c d c₁) → (∀ (a : α), ((add a zero c) → (∀ (e : α), ((add d zero e) → (add e a c₁))))))) := by
    intro c
    intro d
    intro c₁
    intro base_premise_1
    intro a
    intro base_premise_2
    intro e
    intro base_premise_3
    have zeroRule := peano_source_037_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero c c₁ d e base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (c : α) (d : α) (c₁ : α), ((add c d c₁) → (∀ (a : α), ((add a induction_n c) → (∀ (e : α), ((add d induction_n e) → (add e a c₁))))))) → ∀ induction_m, succ induction_n induction_m → (∀ (c : α) (d : α) (c₁ : α), ((add c d c₁) → (∀ (a : α), ((add a induction_m c) → (∀ (e : α), ((add d induction_m e) → (add e a c₁))))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro c
    intro d
    intro c₁
    intro step_premise_1
    intro a
    intro step_premise_2
    intro e
    intro step_premise_3
    have step_induction_assumption_1 :
        (∀ («c̃» : α) («ẽ» : α), ((add «c̃» d «ẽ») → ((add a induction_n «c̃») → (∀ («d̃» : α), ((add d induction_n «d̃») → (add «d̃» a «ẽ»)))))) := by
      intro «c̃»
      intro «ẽ»
      intro step_induction_assumption_1_premise_1
      intro step_induction_assumption_1_premise_2
      intro «d̃»
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_037_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m c c₁ d e induction_n step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (c : α) (d : α) (c₁ : α), ((add c d c₁) → (∀ (a : α), ((add a b c) → (∀ (e : α), ((add d b e) → (add e a c₁))))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (c : α) (d : α) (c₁ : α), ((add c d c₁) → (∀ (a : α), ((add a induction_value c) → (∀ (e : α), ((add d induction_value e) → (add e a c₁))))))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty c d c₁ premise_1 a premise_2 e premise_3

private theorem peano_source_038_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (b : α)
    (d : α)
    (e : α)
    (assumption_2 : (add d b e))
    : (N b) := by
  -- chapter_72_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_72_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_72_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_72_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_72_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ add N N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.2
  -- chapter_72_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_72_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 add N) := by
    exact row_5.1.1.1.2
  -- chapter_72_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_72_line_2: GL tag task formulation.
  have row_2 : (add d b e) := by
    exact assumption_2
  -- chapter_72_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_038_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (assumption_18 : (add e a c₁))
    (assumption_17 : (add a b c))
    (assumption_16 : (add d b e))
    (assumption_15 : (b = zero))
    : (add c d c₁) := by
  -- chapter_73_line_32: GL tag task formulation.
  have row_32 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_73_line_31: GL tag expansion.
  have row_31 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_32)
  -- chapter_73_line_30: GL tag disintegration.
  have row_30 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_31.1
  -- chapter_73_line_29: GL tag expansion.
  have row_29 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_30)
  -- chapter_73_line_28: GL tag disintegration.
  have row_28 : (gl_fXYZ add N N N) := by
    exact row_29.1.1.1.1.1.1.1.1.1.2
  -- chapter_73_line_27: GL tag expansion.
  have row_27 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_28)
  -- chapter_73_line_26: GL tag disintegration.
  have row_26 : (gl_implication13 add N) := by
    exact row_27.1.1.2
  -- chapter_73_line_25: GL tag expansion.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_26)
  -- chapter_73_line_24: GL tag disintegration.
  have row_24 : (gl_implication12 add N) := by
    exact row_27.1.1.1.2
  -- chapter_73_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_24)
  -- chapter_73_line_22: GL tag disintegration.
  have row_22 : (gl_implication11 add N) := by
    exact row_27.1.1.1.1
  -- chapter_73_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_22)
  -- chapter_73_line_20: GL tag disintegration.
  have row_20 : (gl_implication21 N zero add) := by
    exact row_29.1.1.1.1.1.1.1.1.2
  -- chapter_73_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_20)
  -- chapter_73_line_18: GL tag task formulation.
  have row_18 : (add e a c₁) := by
    exact assumption_18
  -- chapter_73_line_17: GL tag task formulation.
  have row_17 : (add a b c) := by
    exact assumption_17
  -- chapter_73_line_16: GL tag task formulation.
  have row_16 : (add d b e) := by
    exact assumption_16
  -- chapter_73_line_15: GL tag recursion.
  have row_15 : (b = zero) := by
    exact assumption_15
  -- chapter_73_line_14: GL tag equality1.
  have row_14 : (add a zero c) := by
    have equality_source := row_17
    have equality_step_1 := row_15
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_73_line_13: GL tag implication grouping.
  have row_13 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_21
    have auxiliary_source_2 := row_23
    have auxiliary_source_3 := row_25
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_73_line_12: GL tag implication.
  have row_12 : (gl_and21 e N a N c₁ N) := by
    apply row_13
    exact row_18
  -- chapter_73_line_11: GL tag expansion.
  have row_11 : (((N e) ∧ (N a)) ∧ (N c₁)) := by
    simpa only [gl_and21] using (row_12)
  -- chapter_73_line_10: GL tag disintegration.
  have row_10 : (N a) := by
    exact row_11.1.2
  -- chapter_73_line_9: GL tag implication.
  have row_9 : (gl_and21 d N b N e N) := by
    apply row_13
    exact row_16
  -- chapter_73_line_8: GL tag expansion.
  have row_8 : (((N d) ∧ (N b)) ∧ (N e)) := by
    simpa only [gl_and21] using (row_9)
  -- chapter_73_line_7: GL tag disintegration.
  have row_7 : (N d) := by
    exact row_8.1.1
  -- chapter_73_line_6: GL tag equality1.
  have row_6 : (add d zero e) := by
    have equality_source := row_16
    have equality_step_1 := row_15
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_73_line_5: GL tag theorem.
  have row_5 := peano_source_034 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_73_line_4: GL tag implication.
  have row_4 : (add zero d e) := by
    apply row_5
    exact row_6
  -- chapter_73_line_3: GL tag implication.
  have row_3 : (add zero a c) := by
    apply row_5
    exact row_14
  -- chapter_73_line_2: GL tag theorem.
  have row_2 := peano_source_004 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_73_line_1: GL tag implication.
  have row_1 : (add c d c₁) := by
    apply row_2
    exact row_4
    exact row_3
    exact row_18
  exact row_1

private theorem peano_source_038_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (c₁ : α)
    (d : α)
    (e : α)
    (previous : α)
    (assumption_35 : (add e a c₁))
    (assumption_34 : (add a b c))
    (assumption_33 : (add d b e))
    (assumption_32 : (∀ («d̃» : α) («ẽ» : α), ((add «d̃» a «ẽ») → (∀ («c̃» : α), ((add a previous «c̃») → ((add d previous «d̃») → (add «c̃» d «ẽ»)))))))
    (assumption_31 : (succ previous b))
    : (add c d c₁) := by
  -- chapter_74_line_55: GL tag task formulation.
  have row_55 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_74_line_54: GL tag expansion.
  have row_54 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_55)
  -- chapter_74_line_53: GL tag disintegration.
  have row_53 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_54.1
  -- chapter_74_line_52: GL tag expansion.
  have row_52 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_53)
  -- chapter_74_line_51: GL tag disintegration.
  have row_51 : (gl_fXY succ N N) := by
    exact row_52.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_74_line_50: GL tag expansion.
  have row_50 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_51)
  -- chapter_74_line_49: GL tag disintegration.
  have row_49 : (gl_implication0 succ N) := by
    exact row_50.1.1.1
  -- chapter_74_line_48: GL tag expansion.
  have row_48 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_49)
  -- chapter_74_line_47: GL tag disintegration.
  have row_47 : (gl_implication7 N succ) := by
    exact row_50.2
  -- chapter_74_line_46: GL tag expansion.
  have row_46 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_47)
  -- chapter_74_line_45: GL tag disintegration.
  have row_45 : (gl_fXYZ add N N N) := by
    exact row_52.1.1.1.1.1.1.1.1.1.2
  -- chapter_74_line_44: GL tag expansion.
  have row_44 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_45)
  -- chapter_74_line_43: GL tag disintegration.
  have row_43 : (gl_implication12 add N) := by
    exact row_44.1.1.1.2
  -- chapter_74_line_42: GL tag expansion.
  have row_42 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_43)
  -- chapter_74_line_41: GL tag disintegration.
  have row_41 : (gl_implication11 add N) := by
    exact row_44.1.1.1.1
  -- chapter_74_line_40: GL tag expansion.
  have row_40 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_41)
  -- chapter_74_line_39: GL tag disintegration.
  have row_39 : (gl_implication13 add N) := by
    exact row_44.1.1.2
  -- chapter_74_line_38: GL tag expansion.
  have row_38 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_39)
  -- chapter_74_line_37: GL tag disintegration.
  have row_37 : (gl_implication18 N N N add) := by
    exact row_44.1.2
  -- chapter_74_line_36: GL tag expansion.
  have row_36 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_37)
  -- chapter_74_line_35: GL tag task formulation.
  have row_35 : (add e a c₁) := by
    exact assumption_35
  -- chapter_74_line_34: GL tag task formulation.
  have row_34 : (add a b c) := by
    exact assumption_34
  -- chapter_74_line_33: GL tag task formulation.
  have row_33 : (add d b e) := by
    exact assumption_33
  -- chapter_74_line_32: GL tag recursion.
  have row_32 : (∀ («d̃» : α) («ẽ» : α), ((add «d̃» a «ẽ») → (∀ («c̃» : α), ((add a previous «c̃») → ((add d previous «d̃») → (add «c̃» d «ẽ»)))))) := by
    exact assumption_32
  -- chapter_74_line_31: GL tag recursion.
  have row_31 : (succ previous b) := by
    exact assumption_31
  -- chapter_74_line_30: GL tag implication.
  have row_30 : (N d) := by
    apply row_40
    exact row_33
  -- chapter_74_line_29: GL tag implication grouping.
  have row_29 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_40
    have auxiliary_source_2 := row_42
    have auxiliary_source_3 := row_38
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_74_line_28: GL tag implication.
  have row_28 : (gl_and21 e N a N c₁ N) := by
    apply row_29
    exact row_35
  -- chapter_74_line_27: GL tag implication.
  have row_27 : (N previous) := by
    apply row_48
    exact row_31
  -- chapter_74_line_26: GL tag implication.
  have row_26 : (gl_existence1 N d previous add) := by
    apply row_36
    exact row_30
    exact row_27
  -- chapter_74_line_25: GL tag expansion.
  have row_25 : (((N e) ∧ (N a)) ∧ (N c₁)) := by
    simpa only [gl_and21] using (row_28)
  -- chapter_74_line_24: GL tag disintegration.
  have row_24 : (N a) := by
    exact row_25.1.2
  -- chapter_74_line_23: GL tag implication.
  have row_23 : (gl_existence1 N a previous add) := by
    apply row_36
    exact row_24
    exact row_27
  -- chapter_74_line_22: GL tag expansion.
  have row_22 : (¬ (∀ (z : α), ((N z) → (¬ (add a previous z))))) := by
    simpa only [gl_existence1] using (row_23)
  have exists_row_22 : ∃ (z : α), ((N z) ∧ (add a previous z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_22
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_22⟩ := exists_row_22
  -- chapter_74_line_21: GL tag disintegration.
  have row_21 : (add a previous z) := by
    exact witness_row_22.2
  -- chapter_74_line_20: GL tag expansion.
  have row_20 : (¬ (∀ (y : α), ((N y) → (¬ (add d previous y))))) := by
    simpa only [gl_existence1] using (row_26)
  have exists_row_20 : ∃ (y : α), ((N y) ∧ (add d previous y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_20
      intro y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨y, witness_row_20⟩ := exists_row_20
  -- chapter_74_line_19: GL tag disintegration.
  have row_19 : (N y) := by
    exact witness_row_20.1
  -- chapter_74_line_18: GL tag disintegration.
  have row_18 : (add d previous y) := by
    exact witness_row_20.2
  -- chapter_74_line_17: GL tag implication.
  have row_17 : (gl_existence1 N y a add) := by
    apply row_36
    exact row_19
    exact row_24
  -- chapter_74_line_16: GL tag expansion.
  have row_16 : (¬ (∀ (x : α), ((N x) → (¬ (add y a x))))) := by
    simpa only [gl_existence1] using (row_17)
  have exists_row_16 : ∃ (x : α), ((N x) ∧ (add y a x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_16
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_16⟩ := exists_row_16
  -- chapter_74_line_15: GL tag disintegration.
  have row_15 : (add y a x) := by
    exact witness_row_16.2
  -- chapter_74_line_14: GL tag disintegration.
  have row_14 : (N x) := by
    exact witness_row_16.1
  -- chapter_74_line_13: GL tag implication.
  have row_13 : (add z d x) := by
    apply row_32
    exact row_15
    exact row_21
    exact row_18
  -- chapter_74_line_12: GL tag implication.
  have row_12 : (N c) := by
    apply row_38
    exact row_34
  -- chapter_74_line_11: GL tag implication.
  have row_11 : (gl_existence1 N c d add) := by
    apply row_36
    exact row_12
    exact row_30
  -- chapter_74_line_10: GL tag expansion.
  have row_10 : (¬ (∀ (d₁ : α), ((N d₁) → (¬ (add c d d₁))))) := by
    simpa only [gl_existence1] using (row_11)
  have exists_row_10 : ∃ (d₁ : α), ((N d₁) ∧ (add c d d₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_10
      intro d₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d₁, witness_row_10⟩ := exists_row_10
  -- chapter_74_line_9: GL tag disintegration.
  have row_9 : (add c d d₁) := by
    exact witness_row_10.2
  -- chapter_74_line_8: GL tag theorem.
  have row_8 := peano_source_000 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_74_line_7: GL tag implication.
  have row_7 : (succ z c) := by
    apply row_8
    exact row_34
    exact row_21
    exact row_31
  -- chapter_74_line_6: GL tag implication.
  have row_6 : (succ y e) := by
    apply row_8
    exact row_33
    exact row_18
    exact row_31
  -- chapter_74_line_5: GL tag theorem.
  have row_5 := peano_source_026 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_74_line_4: GL tag implication.
  have row_4 : (succ x d₁) := by
    apply row_5
    exact row_9
    exact row_13
    exact row_7
  -- chapter_74_line_3: GL tag implication.
  have row_3 : (succ x c₁) := by
    apply row_5
    exact row_35
    exact row_15
    exact row_6
  -- chapter_74_line_2: GL tag implication.
  have row_2 : (d₁ = c₁) := by
    apply row_46
    exact row_14
    exact row_4
    exact row_3
  -- chapter_74_line_1: GL tag equality1.
  have row_1 : (add c d c₁) := by
    have equality_source := row_9
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize d₁ = equality_name_1
    generalize c₁ = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_038
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (e : α) (a : α) (c₁ : α), ((add e a c₁) → (∀ (b : α) (c : α), ((add a b c) → (∀ (d : α), ((add d b e) → (add c d c₁))))))) := by
  intro e
  intro a
  intro c₁
  intro premise_1
  intro b
  intro c
  intro premise_2
  intro d
  intro premise_3
  have inductionMember : N b := by
    have typingRule := peano_source_038_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule b d e premise_3
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (e : α) (a : α) (c₁ : α), ((add e a c₁) → (∀ (c : α), ((add a zero c) → (∀ (d : α), ((add d zero e) → (add c d c₁))))))) := by
    intro e
    intro a
    intro c₁
    intro base_premise_1
    intro c
    intro base_premise_2
    intro d
    intro base_premise_3
    have zeroRule := peano_source_038_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero c c₁ d e base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (e : α) (a : α) (c₁ : α), ((add e a c₁) → (∀ (c : α), ((add a induction_n c) → (∀ (d : α), ((add d induction_n e) → (add c d c₁))))))) → ∀ induction_m, succ induction_n induction_m → (∀ (e : α) (a : α) (c₁ : α), ((add e a c₁) → (∀ (c : α), ((add a induction_m c) → (∀ (d : α), ((add d induction_m e) → (add c d c₁))))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro e
    intro a
    intro c₁
    intro step_premise_1
    intro c
    intro step_premise_2
    intro d
    intro step_premise_3
    have step_induction_assumption_1 :
        (∀ («d̃» : α) («ẽ» : α), ((add «d̃» a «ẽ») → (∀ («c̃» : α), ((add a induction_n «c̃») → ((add d induction_n «d̃») → (add «c̃» d «ẽ»)))))) := by
      intro «d̃»
      intro «ẽ»
      intro step_induction_assumption_1_premise_1
      intro «c̃»
      intro step_induction_assumption_1_premise_2
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_038_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m c c₁ d e induction_n step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (e : α) (a : α) (c₁ : α), ((add e a c₁) → (∀ (c : α), ((add a b c) → (∀ (d : α), ((add d b e) → (add c d c₁))))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (e : α) (a : α) (c₁ : α), ((add e a c₁) → (∀ (c : α), ((add a induction_value c) → (∀ (d : α), ((add d induction_value e) → (add c d c₁))))))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty e a c₁ premise_1 c premise_2 d premise_3

private theorem peano_source_040_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (assumption_5 : (mul a b c))
    : (N b) := by
  -- chapter_76_line_17: GL tag task formulation.
  have row_17 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_76_line_16: GL tag expansion.
  have row_16 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_17)
  -- chapter_76_line_15: GL tag disintegration.
  have row_15 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_16.1
  -- chapter_76_line_14: GL tag expansion.
  have row_14 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_15)
  -- chapter_76_line_13: GL tag disintegration.
  have row_13 : (gl_fXYZ mul N N N) := by
    exact row_14.1.1.1.1.2
  -- chapter_76_line_12: GL tag expansion.
  have row_12 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_13)
  -- chapter_76_line_11: GL tag disintegration.
  have row_11 : (gl_implication13 mul N) := by
    exact row_12.1.1.2
  -- chapter_76_line_10: GL tag expansion.
  have row_10 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_11)
  -- chapter_76_line_9: GL tag disintegration.
  have row_9 : (gl_implication12 mul N) := by
    exact row_12.1.1.1.2
  -- chapter_76_line_8: GL tag expansion.
  have row_8 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_9)
  -- chapter_76_line_7: GL tag disintegration.
  have row_7 : (gl_implication11 mul N) := by
    exact row_12.1.1.1.1
  -- chapter_76_line_6: GL tag expansion.
  have row_6 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_7)
  -- chapter_76_line_5: GL tag task formulation.
  have row_5 : (mul a b c) := by
    exact assumption_5
  -- chapter_76_line_4: GL tag implication grouping.
  have row_4 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_6
    have auxiliary_source_2 := row_8
    have auxiliary_source_3 := row_10
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_76_line_3: GL tag implication.
  have row_3 : (gl_and21 a N b N c N) := by
    apply row_4
    exact row_5
  -- chapter_76_line_2: GL tag expansion.
  have row_2 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_3)
  -- chapter_76_line_1: GL tag disintegration.
  have row_1 : (N b) := by
    exact row_2.1.2
  exact row_1

private theorem peano_source_040_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (d : α)
    (y : α)
    (assumption_34 : (mul y b d))
    (assumption_33 : (mul a b c))
    (assumption_32 : (succ a y))
    (assumption_31 : (b = zero))
    : (add b c d) := by
  -- chapter_77_line_60: GL tag task formulation.
  have row_60 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_77_line_59: GL tag expansion.
  have row_59 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_60)
  -- chapter_77_line_58: GL tag disintegration.
  have row_58 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_59.1
  -- chapter_77_line_57: GL tag expansion.
  have row_57 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_58)
  -- chapter_77_line_56: GL tag disintegration.
  have row_56 : (gl_implication21 N zero add) := by
    exact row_57.1.1.1.1.1.1.1.1.2
  -- chapter_77_line_55: GL tag expansion.
  have row_55 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_56)
  -- chapter_77_line_54: GL tag disintegration.
  have row_54 : (gl_implication25 N zero mul) := by
    exact row_57.1.1.1.2
  -- chapter_77_line_53: GL tag expansion.
  have row_53 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_54)
  -- chapter_77_line_52: GL tag disintegration.
  have row_52 : (gl_fXYZ mul N N N) := by
    exact row_57.1.1.1.1.2
  -- chapter_77_line_51: GL tag expansion.
  have row_51 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_52)
  -- chapter_77_line_50: GL tag disintegration.
  have row_50 : (gl_implication13 mul N) := by
    exact row_51.1.1.2
  -- chapter_77_line_49: GL tag expansion.
  have row_49 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_50)
  -- chapter_77_line_48: GL tag disintegration.
  have row_48 : (gl_implication12 mul N) := by
    exact row_51.1.1.1.2
  -- chapter_77_line_47: GL tag expansion.
  have row_47 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_48)
  -- chapter_77_line_46: GL tag disintegration.
  have row_46 : (gl_implication11 mul N) := by
    exact row_51.1.1.1.1
  -- chapter_77_line_45: GL tag expansion.
  have row_45 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_46)
  -- chapter_77_line_44: GL tag disintegration.
  have row_44 : (gl_fXYZ add N N N) := by
    exact row_57.1.1.1.1.1.1.1.1.1.2
  -- chapter_77_line_43: GL tag expansion.
  have row_43 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_44)
  -- chapter_77_line_42: GL tag disintegration.
  have row_42 : (gl_implication13 add N) := by
    exact row_43.1.1.2
  -- chapter_77_line_41: GL tag expansion.
  have row_41 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_42)
  -- chapter_77_line_40: GL tag disintegration.
  have row_40 : (gl_implication12 add N) := by
    exact row_43.1.1.1.2
  -- chapter_77_line_39: GL tag expansion.
  have row_39 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_40)
  -- chapter_77_line_38: GL tag disintegration.
  have row_38 : (gl_implication11 add N) := by
    exact row_43.1.1.1.1
  -- chapter_77_line_37: GL tag expansion.
  have row_37 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_38)
  -- chapter_77_line_36: GL tag disintegration.
  have row_36 : (gl_implication18 N N N add) := by
    exact row_43.1.2
  -- chapter_77_line_35: GL tag expansion.
  have row_35 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_36)
  -- chapter_77_line_34: GL tag task formulation.
  have row_34 : (mul y b d) := by
    exact assumption_34
  -- chapter_77_line_33: GL tag task formulation.
  have row_33 : (mul a b c) := by
    exact assumption_33
  -- chapter_77_line_32: GL tag task formulation.
  have row_32 : (succ a y) := by
    exact assumption_32
  -- chapter_77_line_31: GL tag recursion.
  have row_31 : (b = zero) := by
    exact assumption_31
  -- chapter_77_line_30: GL tag equality1.
  have row_30 : (mul y zero d) := by
    have equality_source := row_34
    have equality_step_1 := row_31
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_77_line_29: GL tag implication grouping.
  have row_29 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_37
    have auxiliary_source_2 := row_39
    have auxiliary_source_3 := row_41
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_77_line_28: GL tag implication grouping.
  have row_28 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_45
    have auxiliary_source_2 := row_47
    have auxiliary_source_3 := row_49
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_77_line_27: GL tag theorem.
  have row_27 := peano_source_021 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_77_line_26: GL tag implication.
  have row_26 : (add a one y) := by
    apply row_27
    exact row_32
  -- chapter_77_line_25: GL tag implication.
  have row_25 : (gl_and21 a N one N y N) := by
    apply row_29
    exact row_26
  -- chapter_77_line_24: GL tag implication.
  have row_24 : (gl_and21 a N b N c N) := by
    apply row_28
    exact row_33
  -- chapter_77_line_23: GL tag expansion.
  have row_23 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_24)
  -- chapter_77_line_22: GL tag disintegration.
  have row_22 : (N c) := by
    exact row_23.2
  -- chapter_77_line_21: GL tag disintegration.
  have row_21 : (N b) := by
    exact row_23.1.2
  -- chapter_77_line_20: GL tag implication.
  have row_20 : (gl_existence1 N c b add) := by
    apply row_35
    exact row_22
    exact row_21
  -- chapter_77_line_19: GL tag expansion.
  have row_19 : (¬ (∀ (e : α), ((N e) → (¬ (add c b e))))) := by
    simpa only [gl_existence1] using (row_20)
  have exists_row_19 : ∃ (e : α), ((N e) ∧ (add c b e)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_19
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_19⟩ := exists_row_19
  -- chapter_77_line_18: GL tag disintegration.
  have row_18 : (add c b e) := by
    exact witness_row_19.2
  -- chapter_77_line_17: GL tag equality1.
  have row_17 : (add c zero e) := by
    have equality_source := row_18
    have equality_step_1 := row_31
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_77_line_16: GL tag implication.
  have row_16 : (c = e) := by
    apply row_55
    exact row_22
    exact row_17
  -- chapter_77_line_15: GL tag expansion.
  have row_15 : (((N a) ∧ (N one)) ∧ (N y)) := by
    simpa only [gl_and21] using (row_25)
  -- chapter_77_line_14: GL tag disintegration.
  have row_14 : (N y) := by
    exact row_15.2
  -- chapter_77_line_13: GL tag disintegration.
  have row_13 : (N a) := by
    exact row_15.1.1
  -- chapter_77_line_12: GL tag implication.
  have row_12 : (d = zero) := by
    apply row_53
    exact row_14
    exact row_30
  -- chapter_77_line_11: GL tag equality1.
  have row_11 : (mul a zero c) := by
    have equality_source := row_33
    have equality_step_1 := row_31
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_77_line_10: GL tag implication.
  have row_10 : (c = zero) := by
    apply row_53
    exact row_13
    exact row_11
  -- chapter_77_line_9: GL tag symmetry of equality.
  have row_9 : (e = c) := by
    exact Eq.symm row_16
  -- chapter_77_line_8: GL tag equality2.
  have row_8 : (e = zero) := by
    exact Eq.trans row_9 row_10
  -- chapter_77_line_7: GL tag theorem.
  have row_7 := peano_source_034 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_77_line_6: GL tag implication.
  have row_6 : (add zero c e) := by
    apply row_7
    exact row_17
  -- chapter_77_line_5: GL tag equality1.
  have row_5 : (add zero zero zero) := by
    have equality_source := row_6
    have equality_step_1 := row_10
    have equality_step_2 := row_8
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize c = equality_name_1
    generalize zero = equality_name_2
    generalize e = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_77_line_4: GL tag symmetry of equality.
  have row_4 : (zero = d) := by
    exact Eq.symm row_12
  -- chapter_77_line_3: GL tag symmetry of equality.
  have row_3 : (zero = c) := by
    exact Eq.symm row_10
  -- chapter_77_line_2: GL tag symmetry of equality.
  have row_2 : (zero = b) := by
    exact Eq.symm row_31
  -- chapter_77_line_1: GL tag equality1.
  have row_1 : (add b c d) := by
    have equality_source := row_5
    have equality_step_1 := row_3
    have equality_step_2 := row_2
    have equality_step_3 := row_4
    revert equality_source
    revert equality_step_3
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize c = equality_name_2
    generalize b = equality_name_3
    generalize d = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_step_3
    cases equality_step_3
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_040_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (d : α)
    (previous : α)
    (y : α)
    (assumption_32 : (mul y b d))
    (assumption_31 : (mul a b c))
    (assumption_30 : (succ a y))
    (assumption_29 : (∀ («d̃» : α), ((mul y previous «d̃») → (∀ («c̃» : α), ((mul a previous «c̃») → ((succ a y) → (add previous «c̃» «d̃»)))))))
    (assumption_28 : (succ previous b))
    : (add b c d) := by
  -- chapter_78_line_56: GL tag task formulation.
  have row_56 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_78_line_55: GL tag expansion.
  have row_55 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_56)
  -- chapter_78_line_54: GL tag disintegration.
  have row_54 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_55.1
  -- chapter_78_line_53: GL tag expansion.
  have row_53 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_54)
  -- chapter_78_line_52: GL tag disintegration.
  have row_52 : (gl_fXY succ N N) := by
    exact row_53.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_78_line_51: GL tag expansion.
  have row_51 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_52)
  -- chapter_78_line_50: GL tag disintegration.
  have row_50 : (gl_implication0 succ N) := by
    exact row_51.1.1.1
  -- chapter_78_line_49: GL tag expansion.
  have row_49 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_50)
  -- chapter_78_line_48: GL tag disintegration.
  have row_48 : (gl_fXYZ mul N N N) := by
    exact row_53.1.1.1.1.2
  -- chapter_78_line_47: GL tag expansion.
  have row_47 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_48)
  -- chapter_78_line_46: GL tag disintegration.
  have row_46 : (gl_implication18 N N N mul) := by
    exact row_47.1.2
  -- chapter_78_line_45: GL tag expansion.
  have row_45 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_46)
  -- chapter_78_line_44: GL tag disintegration.
  have row_44 : (gl_implication13 mul N) := by
    exact row_47.1.1.2
  -- chapter_78_line_43: GL tag expansion.
  have row_43 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_44)
  -- chapter_78_line_42: GL tag disintegration.
  have row_42 : (gl_implication12 mul N) := by
    exact row_47.1.1.1.2
  -- chapter_78_line_41: GL tag expansion.
  have row_41 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_42)
  -- chapter_78_line_40: GL tag disintegration.
  have row_40 : (gl_implication11 mul N) := by
    exact row_47.1.1.1.1
  -- chapter_78_line_39: GL tag expansion.
  have row_39 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_40)
  -- chapter_78_line_38: GL tag disintegration.
  have row_38 : (gl_fXYZ add N N N) := by
    exact row_53.1.1.1.1.1.1.1.1.1.2
  -- chapter_78_line_37: GL tag expansion.
  have row_37 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_38)
  -- chapter_78_line_36: GL tag disintegration.
  have row_36 : (gl_implication18 N N N add) := by
    exact row_37.1.2
  -- chapter_78_line_35: GL tag expansion.
  have row_35 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_36)
  -- chapter_78_line_34: GL tag disintegration.
  have row_34 : (gl_implication23 N succ add) := by
    exact row_53.1.1.1.1.1.1.2
  -- chapter_78_line_33: GL tag expansion.
  have row_33 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_34)
  -- chapter_78_line_32: GL tag task formulation.
  have row_32 : (mul y b d) := by
    exact assumption_32
  -- chapter_78_line_31: GL tag task formulation.
  have row_31 : (mul a b c) := by
    exact assumption_31
  -- chapter_78_line_30: GL tag task formulation.
  have row_30 : (succ a y) := by
    exact assumption_30
  -- chapter_78_line_29: GL tag recursion.
  have row_29 : (∀ («d̃» : α), ((mul y previous «d̃») → (∀ («c̃» : α), ((mul a previous «c̃») → ((succ a y) → (add previous «c̃» «d̃»)))))) := by
    exact assumption_29
  -- chapter_78_line_28: GL tag recursion.
  have row_28 : (succ previous b) := by
    exact assumption_28
  -- chapter_78_line_27: GL tag implication grouping.
  have row_27 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_39
    have auxiliary_source_2 := row_41
    have auxiliary_source_3 := row_43
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_78_line_26: GL tag implication.
  have row_26 : (gl_and21 a N b N c N) := by
    apply row_27
    exact row_31
  -- chapter_78_line_25: GL tag expansion.
  have row_25 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_26)
  -- chapter_78_line_24: GL tag disintegration.
  have row_24 : (N a) := by
    exact row_25.1.1
  -- chapter_78_line_23: GL tag implication.
  have row_23 : (N previous) := by
    apply row_49
    exact row_28
  -- chapter_78_line_22: GL tag implication.
  have row_22 : (gl_and21 y N b N d N) := by
    apply row_27
    exact row_32
  -- chapter_78_line_21: GL tag expansion.
  have row_21 : (((N y) ∧ (N b)) ∧ (N d)) := by
    simpa only [gl_and21] using (row_22)
  -- chapter_78_line_20: GL tag disintegration.
  have row_20 : (N y) := by
    exact row_21.1.1
  -- chapter_78_line_19: GL tag implication.
  have row_19 : (gl_existence1 N y previous mul) := by
    apply row_45
    exact row_20
    exact row_23
  -- chapter_78_line_18: GL tag implication.
  have row_18 : (gl_existence1 N a previous mul) := by
    apply row_45
    exact row_24
    exact row_23
  -- chapter_78_line_17: GL tag expansion.
  have row_17 : (¬ (∀ (e : α), ((N e) → (¬ (mul a previous e))))) := by
    simpa only [gl_existence1] using (row_18)
  have exists_row_17 : ∃ (e : α), ((N e) ∧ (mul a previous e)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_17
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_17⟩ := exists_row_17
  -- chapter_78_line_16: GL tag disintegration.
  have row_16 : (mul a previous e) := by
    exact witness_row_17.2
  -- chapter_78_line_15: GL tag expansion.
  have row_15 : (¬ (∀ (a₁ : α), ((N a₁) → (¬ (mul y previous a₁))))) := by
    simpa only [gl_existence1] using (row_19)
  have exists_row_15 : ∃ (a₁ : α), ((N a₁) ∧ (mul y previous a₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_15
      intro a₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a₁, witness_row_15⟩ := exists_row_15
  -- chapter_78_line_14: GL tag disintegration.
  have row_14 : (mul y previous a₁) := by
    exact witness_row_15.2
  -- chapter_78_line_13: GL tag disintegration.
  have row_13 : (N a₁) := by
    exact witness_row_15.1
  -- chapter_78_line_12: GL tag implication.
  have row_12 : (add previous e a₁) := by
    apply row_29
    exact row_14
    exact row_16
    exact row_30
  -- chapter_78_line_11: GL tag theorem.
  have row_11 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_78_line_10: GL tag implication.
  have row_10 : (add e a c) := by
    apply row_11
    exact row_31
    exact row_16
    exact row_28
  -- chapter_78_line_9: GL tag implication.
  have row_9 : (add a₁ y d) := by
    apply row_11
    exact row_32
    exact row_14
    exact row_28
  -- chapter_78_line_8: GL tag implication.
  have row_8 : (gl_existence1 N a₁ a add) := by
    apply row_35
    exact row_13
    exact row_24
  -- chapter_78_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (x : α), ((N x) → (¬ (add a₁ a x))))) := by
    simpa only [gl_existence1] using (row_8)
  have exists_row_7 : ∃ (x : α), ((N x) ∧ (add a₁ a x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_7⟩ := exists_row_7
  -- chapter_78_line_6: GL tag disintegration.
  have row_6 : (add a₁ a x) := by
    exact witness_row_7.2
  -- chapter_78_line_5: GL tag implication.
  have row_5 : (succ x d) := by
    apply row_33
    exact row_24
    exact row_30
    exact row_6
    exact row_9
  -- chapter_78_line_4: GL tag theorem.
  have row_4 := peano_source_003 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_78_line_3: GL tag implication.
  have row_3 : (add previous c x) := by
    apply row_4
    exact row_6
    exact row_12
    exact row_10
  -- chapter_78_line_2: GL tag theorem.
  have row_2 := peano_source_039 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_78_line_1: GL tag implication.
  have row_1 : (add b c d) := by
    apply row_2
    exact row_3
    exact row_28
    exact row_5
  exact row_1

theorem peano_source_040
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (y : α) (b : α) (d : α), ((mul y b d) → (∀ (a : α) (c : α), ((mul a b c) → ((succ a y) → (add b c d)))))) := by
  intro y
  intro b
  intro d
  intro premise_1
  intro a
  intro c
  intro premise_2
  intro premise_3
  have inductionMember : N b := by
    have typingRule := peano_source_040_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b c premise_2
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (y : α) (d : α), ((mul y zero d) → (∀ (a : α) (c : α), ((mul a zero c) → ((succ a y) → (add zero c d)))))) := by
    intro y
    intro d
    intro base_premise_1
    intro a
    intro c
    intro base_premise_2
    intro base_premise_3
    have zeroRule := peano_source_040_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero c d y base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (y : α) (d : α), ((mul y induction_n d) → (∀ (a : α) (c : α), ((mul a induction_n c) → ((succ a y) → (add induction_n c d)))))) → ∀ induction_m, succ induction_n induction_m → (∀ (y : α) (d : α), ((mul y induction_m d) → (∀ (a : α) (c : α), ((mul a induction_m c) → ((succ a y) → (add induction_m c d)))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro y
    intro d
    intro step_premise_1
    intro a
    intro c
    intro step_premise_2
    intro step_premise_3
    have step_induction_assumption_1 :
        (∀ («d̃» : α), ((mul y induction_n «d̃») → (∀ («c̃» : α), ((mul a induction_n «c̃») → ((succ a y) → (add induction_n «c̃» «d̃»)))))) := by
      intro «d̃»
      intro step_induction_assumption_1_premise_1
      intro «c̃»
      intro step_induction_assumption_1_premise_2
      intro step_induction_assumption_1_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1, step_induction_assumption_1_premise_2, step_induction_assumption_1_premise_3]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_040_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m c d induction_n y step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (y : α) (d : α), ((mul y b d) → (∀ (a : α) (c : α), ((mul a b c) → ((succ a y) → (add b c d)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α) (d : α), ((mul y induction_value d) → (∀ (a : α) (c : α), ((mul a induction_value c) → ((succ a y) → (add induction_value c d)))))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y d premise_1 a c premise_2 premise_3

theorem peano_source_048
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((add a one c) → (add one a c))) := by
  intro a
  intro c
  intro premise_1
  -- chapter_92_line_26: GL tag task formulation.
  have row_26 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_92_line_25: GL tag expansion.
  have row_25 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_26)
  -- chapter_92_line_24: GL tag disintegration.
  have row_24 : (succ zero one) := by
    exact row_25.2
  -- chapter_92_line_23: GL tag disintegration.
  have row_23 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_25.1
  -- chapter_92_line_22: GL tag expansion.
  have row_22 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_23)
  -- chapter_92_line_21: GL tag disintegration.
  have row_21 : (N zero) := by
    exact row_22.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_92_line_20: GL tag disintegration.
  have row_20 : (gl_fXYZ add N N N) := by
    exact row_22.1.1.1.1.1.1.1.1.1.2
  -- chapter_92_line_19: GL tag expansion.
  have row_19 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_20)
  -- chapter_92_line_18: GL tag disintegration.
  have row_18 : (gl_implication11 add N) := by
    exact row_19.1.1.1.1
  -- chapter_92_line_17: GL tag expansion.
  have row_17 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_18)
  -- chapter_92_line_16: GL tag disintegration.
  have row_16 : (gl_implication18 N N N add) := by
    exact row_19.1.2
  -- chapter_92_line_15: GL tag expansion.
  have row_15 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_16)
  -- chapter_92_line_14: GL tag disintegration.
  have row_14 : (gl_implication23 N succ add) := by
    exact row_22.1.1.1.1.1.1.2
  -- chapter_92_line_13: GL tag expansion.
  have row_13 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_14)
  -- chapter_92_line_12: GL tag task formulation.
  have row_12 : (add a one c) := by
    exact premise_1
  -- chapter_92_line_11: GL tag implication.
  have row_11 : (N a) := by
    apply row_17
    exact row_12
  -- chapter_92_line_10: GL tag implication.
  have row_10 : (gl_existence1 N a zero add) := by
    apply row_15
    exact row_11
    exact row_21
  -- chapter_92_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (x : α), ((N x) → (¬ (add a zero x))))) := by
    simpa only [gl_existence1] using (row_10)
  have exists_row_9 : ∃ (x : α), ((N x) ∧ (add a zero x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_9⟩ := exists_row_9
  -- chapter_92_line_8: GL tag disintegration.
  have row_8 : (add a zero x) := by
    exact witness_row_9.2
  -- chapter_92_line_7: GL tag implication.
  have row_7 : (succ x c) := by
    apply row_13
    exact row_21
    exact row_24
    exact row_8
    exact row_12
  -- chapter_92_line_6: GL tag theorem.
  have row_6 := peano_source_020 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_92_line_5: GL tag implication.
  have row_5 : (a = x) := by
    apply row_6
    exact row_8
  -- chapter_92_line_4: GL tag symmetry of equality.
  have row_4 : (x = a) := by
    exact Eq.symm row_5
  -- chapter_92_line_3: GL tag equality1.
  have row_3 : (succ a c) := by
    have equality_source := row_7
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize a = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_92_line_2: GL tag theorem.
  have row_2 := peano_source_047 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_92_line_1: GL tag implication.
  have row_1 : (add one a c) := by
    apply row_2
    exact row_3
  exact row_1

theorem peano_source_050
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (b : α) (c : α), ((mul one b c) → (mul b one c))) := by
  intro b
  intro c
  intro premise_1
  -- chapter_96_line_39: GL tag task formulation.
  have row_39 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_96_line_38: GL tag expansion.
  have row_38 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_39)
  -- chapter_96_line_37: GL tag disintegration.
  have row_37 : (succ zero one) := by
    exact row_38.2
  -- chapter_96_line_36: GL tag disintegration.
  have row_36 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_38.1
  -- chapter_96_line_35: GL tag expansion.
  have row_35 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_36)
  -- chapter_96_line_34: GL tag disintegration.
  have row_34 : (gl_implication25 N zero mul) := by
    exact row_35.1.1.1.2
  -- chapter_96_line_33: GL tag expansion.
  have row_33 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_34)
  -- chapter_96_line_32: GL tag disintegration.
  have row_32 : (N zero) := by
    exact row_35.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_96_line_31: GL tag disintegration.
  have row_31 : (gl_implication28 N succ mul add) := by
    exact row_35.2
  -- chapter_96_line_30: GL tag expansion.
  have row_30 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((mul «ã» «x̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «ỹ» «d̃») → (add «c̃» «ã» «d̃»))))))))) := by
    simpa only [gl_implication28] using (row_31)
  -- chapter_96_line_29: GL tag disintegration.
  have row_29 : (gl_fXY succ N N) := by
    exact row_35.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_96_line_28: GL tag expansion.
  have row_28 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_29)
  -- chapter_96_line_27: GL tag disintegration.
  have row_27 : (gl_implication1 succ N) := by
    exact row_28.1.1.2
  -- chapter_96_line_26: GL tag expansion.
  have row_26 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_27)
  -- chapter_96_line_25: GL tag disintegration.
  have row_25 : (gl_fXYZ mul N N N) := by
    exact row_35.1.1.1.1.2
  -- chapter_96_line_24: GL tag expansion.
  have row_24 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_25)
  -- chapter_96_line_23: GL tag disintegration.
  have row_23 : (gl_implication12 mul N) := by
    exact row_24.1.1.1.2
  -- chapter_96_line_22: GL tag expansion.
  have row_22 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_23)
  -- chapter_96_line_21: GL tag disintegration.
  have row_21 : (gl_implication18 N N N mul) := by
    exact row_24.1.2
  -- chapter_96_line_20: GL tag expansion.
  have row_20 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_21)
  -- chapter_96_line_19: GL tag task formulation.
  have row_19 : (mul one b c) := by
    exact premise_1
  -- chapter_96_line_18: GL tag implication.
  have row_18 : (N b) := by
    apply row_22
    exact row_19
  -- chapter_96_line_17: GL tag implication.
  have row_17 : (N one) := by
    apply row_26
    exact row_37
  -- chapter_96_line_16: GL tag implication.
  have row_16 : (gl_existence1 N b one mul) := by
    apply row_20
    exact row_18
    exact row_17
  -- chapter_96_line_15: GL tag implication.
  have row_15 : (gl_existence1 N b zero mul) := by
    apply row_20
    exact row_18
    exact row_32
  -- chapter_96_line_14: GL tag expansion.
  have row_14 : (¬ (∀ (a : α), ((N a) → (¬ (mul b zero a))))) := by
    simpa only [gl_existence1] using (row_15)
  have exists_row_14 : ∃ (a : α), ((N a) ∧ (mul b zero a)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_14
      intro a counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a, witness_row_14⟩ := exists_row_14
  -- chapter_96_line_13: GL tag disintegration.
  have row_13 : (mul b zero a) := by
    exact witness_row_14.2
  -- chapter_96_line_12: GL tag implication.
  have row_12 : (a = zero) := by
    apply row_33
    exact row_18
    exact row_13
  -- chapter_96_line_11: GL tag expansion.
  have row_11 : (¬ (∀ (d : α), ((N d) → (¬ (mul b one d))))) := by
    simpa only [gl_existence1] using (row_16)
  have exists_row_11 : ∃ (d : α), ((N d) ∧ (mul b one d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_11
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_11⟩ := exists_row_11
  -- chapter_96_line_10: GL tag disintegration.
  have row_10 : (mul b one d) := by
    exact witness_row_11.2
  -- chapter_96_line_9: GL tag implication.
  have row_9 : (add a b d) := by
    apply row_30
    exact row_32
    exact row_37
    exact row_13
    exact row_10
  -- chapter_96_line_8: GL tag equality1.
  have row_8 : (add zero b d) := by
    have equality_source := row_9
    have equality_step_1 := row_12
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_96_line_7: GL tag theorem.
  have row_7 := peano_source_023 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_96_line_6: GL tag implication.
  have row_6 : (b = d) := by
    apply row_7
    exact row_8
  -- chapter_96_line_5: GL tag symmetry of equality.
  have row_5 : (d = b) := by
    exact Eq.symm row_6
  -- chapter_96_line_4: GL tag equality1.
  have row_4 : (mul b one b) := by
    have equality_source := row_10
    have equality_step_1 := row_5
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_96_line_3: GL tag theorem.
  have row_3 := peano_source_049 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_96_line_2: GL tag implication.
  have row_2 : (b = c) := by
    apply row_3
    exact row_19
  -- chapter_96_line_1: GL tag equality1.
  have row_1 : (mul b one c) := by
    have equality_source := row_4
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize c = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_051
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((mul a one c) → (mul one a c))) := by
  intro a
  intro c
  intro premise_1
  -- chapter_97_line_39: GL tag task formulation.
  have row_39 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_97_line_38: GL tag expansion.
  have row_38 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_39)
  -- chapter_97_line_37: GL tag disintegration.
  have row_37 : (succ zero one) := by
    exact row_38.2
  -- chapter_97_line_36: GL tag disintegration.
  have row_36 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_38.1
  -- chapter_97_line_35: GL tag expansion.
  have row_35 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_36)
  -- chapter_97_line_34: GL tag disintegration.
  have row_34 : (gl_implication25 N zero mul) := by
    exact row_35.1.1.1.2
  -- chapter_97_line_33: GL tag expansion.
  have row_33 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((mul «ã» zero «c̃») → («c̃» = zero))))) := by
    simpa only [gl_implication25] using (row_34)
  -- chapter_97_line_32: GL tag disintegration.
  have row_32 : (N zero) := by
    exact row_35.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_97_line_31: GL tag disintegration.
  have row_31 : (gl_implication28 N succ mul add) := by
    exact row_35.2
  -- chapter_97_line_30: GL tag expansion.
  have row_30 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((mul «ã» «x̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «ỹ» «d̃») → (add «c̃» «ã» «d̃»))))))))) := by
    simpa only [gl_implication28] using (row_31)
  -- chapter_97_line_29: GL tag disintegration.
  have row_29 : (gl_fXY succ N N) := by
    exact row_35.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_97_line_28: GL tag expansion.
  have row_28 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_29)
  -- chapter_97_line_27: GL tag disintegration.
  have row_27 : (gl_implication1 succ N) := by
    exact row_28.1.1.2
  -- chapter_97_line_26: GL tag expansion.
  have row_26 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_27)
  -- chapter_97_line_25: GL tag disintegration.
  have row_25 : (gl_fXYZ mul N N N) := by
    exact row_35.1.1.1.1.2
  -- chapter_97_line_24: GL tag expansion.
  have row_24 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_25)
  -- chapter_97_line_23: GL tag disintegration.
  have row_23 : (gl_implication11 mul N) := by
    exact row_24.1.1.1.1
  -- chapter_97_line_22: GL tag expansion.
  have row_22 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_23)
  -- chapter_97_line_21: GL tag disintegration.
  have row_21 : (gl_implication18 N N N mul) := by
    exact row_24.1.2
  -- chapter_97_line_20: GL tag expansion.
  have row_20 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_21)
  -- chapter_97_line_19: GL tag task formulation.
  have row_19 : (mul a one c) := by
    exact premise_1
  -- chapter_97_line_18: GL tag implication.
  have row_18 : (N a) := by
    apply row_22
    exact row_19
  -- chapter_97_line_17: GL tag implication.
  have row_17 : (N one) := by
    apply row_26
    exact row_37
  -- chapter_97_line_16: GL tag implication.
  have row_16 : (gl_existence1 N one a mul) := by
    apply row_20
    exact row_17
    exact row_18
  -- chapter_97_line_15: GL tag implication.
  have row_15 : (gl_existence1 N a zero mul) := by
    apply row_20
    exact row_18
    exact row_32
  -- chapter_97_line_14: GL tag expansion.
  have row_14 : (¬ (∀ (b : α), ((N b) → (¬ (mul a zero b))))) := by
    simpa only [gl_existence1] using (row_15)
  have exists_row_14 : ∃ (b : α), ((N b) ∧ (mul a zero b)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_14
      intro b counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b, witness_row_14⟩ := exists_row_14
  -- chapter_97_line_13: GL tag disintegration.
  have row_13 : (mul a zero b) := by
    exact witness_row_14.2
  -- chapter_97_line_12: GL tag implication.
  have row_12 : (b = zero) := by
    apply row_33
    exact row_18
    exact row_13
  -- chapter_97_line_11: GL tag implication.
  have row_11 : (add b a c) := by
    apply row_30
    exact row_32
    exact row_37
    exact row_13
    exact row_19
  -- chapter_97_line_10: GL tag equality1.
  have row_10 : (add zero a c) := by
    have equality_source := row_11
    have equality_step_1 := row_12
    revert equality_source
    revert equality_step_1
    generalize b = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_97_line_9: GL tag theorem.
  have row_9 := peano_source_023 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_97_line_8: GL tag implication.
  have row_8 : (a = c) := by
    apply row_9
    exact row_10
  -- chapter_97_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (d : α), ((N d) → (¬ (mul one a d))))) := by
    simpa only [gl_existence1] using (row_16)
  have exists_row_7 : ∃ (d : α), ((N d) ∧ (mul one a d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_7⟩ := exists_row_7
  -- chapter_97_line_6: GL tag disintegration.
  have row_6 : (mul one a d) := by
    exact witness_row_7.2
  -- chapter_97_line_5: GL tag theorem.
  have row_5 := peano_source_049 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_97_line_4: GL tag implication.
  have row_4 : (a = d) := by
    apply row_5
    exact row_6
  -- chapter_97_line_3: GL tag symmetry of equality.
  have row_3 : (d = a) := by
    exact Eq.symm row_4
  -- chapter_97_line_2: GL tag equality2.
  have row_2 : (d = c) := by
    exact Eq.trans row_3 row_8
  -- chapter_97_line_1: GL tag equality1.
  have row_1 : (mul one a c) := by
    have equality_source := row_6
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize c = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_068
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (z : α) (y : α) (t : α), ((mul z y t) → (∀ (x : α), ((succ x y) → ((succ z t) → (mul z x one)))))) := by
  intro z
  intro y
  intro t
  intro premise_1
  intro x
  intro premise_2
  intro premise_3
  -- chapter_128_line_37: GL tag task formulation.
  have row_37 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_128_line_36: GL tag expansion.
  have row_36 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_37)
  -- chapter_128_line_35: GL tag disintegration.
  have row_35 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_36.1
  -- chapter_128_line_34: GL tag expansion.
  have row_34 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_35)
  -- chapter_128_line_33: GL tag disintegration.
  have row_33 : (gl_fXY succ N N) := by
    exact row_34.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_128_line_32: GL tag expansion.
  have row_32 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_33)
  -- chapter_128_line_31: GL tag disintegration.
  have row_31 : (gl_implication0 succ N) := by
    exact row_32.1.1.1
  -- chapter_128_line_30: GL tag expansion.
  have row_30 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_31)
  -- chapter_128_line_29: GL tag disintegration.
  have row_29 : (gl_fXYZ mul N N N) := by
    exact row_34.1.1.1.1.2
  -- chapter_128_line_28: GL tag expansion.
  have row_28 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_29)
  -- chapter_128_line_27: GL tag disintegration.
  have row_27 : (gl_implication13 mul N) := by
    exact row_28.1.1.2
  -- chapter_128_line_26: GL tag expansion.
  have row_26 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_27)
  -- chapter_128_line_25: GL tag disintegration.
  have row_25 : (gl_implication12 mul N) := by
    exact row_28.1.1.1.2
  -- chapter_128_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_25)
  -- chapter_128_line_23: GL tag disintegration.
  have row_23 : (gl_implication11 mul N) := by
    exact row_28.1.1.1.1
  -- chapter_128_line_22: GL tag expansion.
  have row_22 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_23)
  -- chapter_128_line_21: GL tag disintegration.
  have row_21 : (gl_implication18 N N N mul) := by
    exact row_28.1.2
  -- chapter_128_line_20: GL tag expansion.
  have row_20 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_21)
  -- chapter_128_line_19: GL tag task formulation.
  have row_19 : (mul z y t) := by
    exact premise_1
  -- chapter_128_line_18: GL tag task formulation.
  have row_18 : (succ x y) := by
    exact premise_2
  -- chapter_128_line_17: GL tag task formulation.
  have row_17 : (succ z t) := by
    exact premise_3
  -- chapter_128_line_16: GL tag implication grouping.
  have row_16 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_22
    have auxiliary_source_2 := row_24
    have auxiliary_source_3 := row_26
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_128_line_15: GL tag implication.
  have row_15 : (gl_and21 z N y N t N) := by
    apply row_16
    exact row_19
  -- chapter_128_line_14: GL tag implication.
  have row_14 : (N x) := by
    apply row_30
    exact row_18
  -- chapter_128_line_13: GL tag expansion.
  have row_13 : (((N z) ∧ (N y)) ∧ (N t)) := by
    simpa only [gl_and21] using (row_15)
  -- chapter_128_line_12: GL tag disintegration.
  have row_12 : (N z) := by
    exact row_13.1.1
  -- chapter_128_line_11: GL tag implication.
  have row_11 : (gl_existence1 N z x mul) := by
    apply row_20
    exact row_12
    exact row_14
  -- chapter_128_line_10: GL tag theorem.
  have row_10 := peano_source_047 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_128_line_9: GL tag implication.
  have row_9 : (add one z t) := by
    apply row_10
    exact row_17
  -- chapter_128_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (c : α), ((N c) → (¬ (mul z x c))))) := by
    simpa only [gl_existence1] using (row_11)
  have exists_row_8 : ∃ (c : α), ((N c) ∧ (mul z x c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_8⟩ := exists_row_8
  -- chapter_128_line_7: GL tag disintegration.
  have row_7 : (mul z x c) := by
    exact witness_row_8.2
  -- chapter_128_line_6: GL tag anchor handling.
  have row_6 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_37
  -- chapter_128_line_5: GL tag theorem.
  have row_5 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_128_line_4: GL tag implication.
  have row_4 : (add c z t) := by
    apply row_5
    exact row_19
    exact row_7
    exact row_18
  -- chapter_128_line_3: GL tag theorem.
  have row_3 := peano_source_016 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_128_line_2: GL tag implication.
  have row_2 : (c = one) := by
    apply row_3
    exact row_4
    exact row_9
  -- chapter_128_line_1: GL tag equality1.
  have row_1 : (mul z x one) := by
    have equality_source := row_7
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize c = equality_name_1
    generalize one = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_028
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((add a b c) → (∀ (d : α), ((add a d c) → (b = d))))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro d
  intro premise_2
  -- chapter_50_line_12: GL tag task formulation.
  have row_12 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_50_line_11: GL tag task formulation.
  have row_11 : (add a b c) := by
    exact premise_1
  -- chapter_50_line_10: GL tag task formulation.
  have row_10 : (add a d c) := by
    exact premise_2
  -- chapter_50_line_9: GL tag variable copy.
  have row_9 : (c = c) := by
    rfl
  -- chapter_50_line_8: GL tag equality1.
  have row_8 : (add a b c) := by
    have equality_source := row_11
    have equality_step_1 := row_9
    revert equality_source
    revert equality_step_1
    generalize c = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_50_line_7: GL tag theorem.
  have row_7 := peano_source_027 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_50_line_6: GL tag implication.
  have row_6 : (add b a c) := by
    apply row_7
    exact row_8
  -- chapter_50_line_5: GL tag symmetry of equality.
  have row_5 : (c = c) := by
    exact Eq.symm row_9
  -- chapter_50_line_4: GL tag equality1.
  have row_4 : (add b a c) := by
    have equality_source := row_6
    have equality_step_1 := row_5
    revert equality_source
    revert equality_step_1
    generalize c = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_50_line_3: GL tag implication.
  have row_3 : (add d a c) := by
    apply row_7
    exact row_10
  -- chapter_50_line_2: GL tag theorem.
  have row_2 := peano_source_016 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_50_line_1: GL tag implication.
  have row_1 : (b = d) := by
    apply row_2
    exact row_4
    exact row_3
  exact row_1

private theorem peano_source_029_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (assumption_2 : (mul a b c))
    : (N b) := by
  -- chapter_51_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_51_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_51_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_51_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_51_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ mul N N N) := by
    exact row_7.1.1.1.1.2
  -- chapter_51_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_51_line_4: GL tag disintegration.
  have row_4 : (gl_implication12 mul N) := by
    exact row_5.1.1.1.2
  -- chapter_51_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_4)
  -- chapter_51_line_2: GL tag task formulation.
  have row_2 : (mul a b c) := by
    exact assumption_2
  -- chapter_51_line_1: GL tag implication.
  have row_1 : (N b) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_029_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (assumption_6 : (mul a b c))
    (assumption_5 : (¬ (c = zero)))
    (assumption_4 : (b = zero))
    : (gl_preorder N add a c) := by
  -- chapter_52_line_7: GL tag task formulation.
  have row_7 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_52_line_6: GL tag task formulation.
  have row_6 : (mul a b c) := by
    exact assumption_6
  -- chapter_52_line_5: GL tag task formulation.
  have row_5 : (¬ (c = zero)) := by
    exact assumption_5
  -- chapter_52_line_4: GL tag recursion.
  have row_4 : (b = zero) := by
    exact assumption_4
  -- chapter_52_line_3: GL tag theorem.
  have row_3 := peano_source_006 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_52_line_2: GL tag implication.
  have row_2 : (¬ (b = zero)) := by
    apply row_3
    exact row_6
    exact row_5
  -- chapter_52_line_1: GL tag vacuous truth.
  have row_1 : (gl_preorder N add a c) := by
    exact False.elim (row_2 row_4)
  exact row_1

private theorem peano_source_029_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (previous : α)
    (assumption_16 : (mul a b c))
    (assumption_15 : (succ previous b))
    : (gl_preorder N add a c) := by
  -- chapter_53_line_30: GL tag task formulation.
  have row_30 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_53_line_29: GL tag expansion.
  have row_29 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_30)
  -- chapter_53_line_28: GL tag disintegration.
  have row_28 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_29.1
  -- chapter_53_line_27: GL tag expansion.
  have row_27 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_28)
  -- chapter_53_line_26: GL tag disintegration.
  have row_26 : (gl_fXY succ N N) := by
    exact row_27.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_53_line_25: GL tag expansion.
  have row_25 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_26)
  -- chapter_53_line_24: GL tag disintegration.
  have row_24 : (gl_implication0 succ N) := by
    exact row_25.1.1.1
  -- chapter_53_line_23: GL tag expansion.
  have row_23 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_24)
  -- chapter_53_line_22: GL tag disintegration.
  have row_22 : (gl_fXYZ mul N N N) := by
    exact row_27.1.1.1.1.2
  -- chapter_53_line_21: GL tag expansion.
  have row_21 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_22)
  -- chapter_53_line_20: GL tag disintegration.
  have row_20 : (gl_implication11 mul N) := by
    exact row_21.1.1.1.1
  -- chapter_53_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_20)
  -- chapter_53_line_18: GL tag disintegration.
  have row_18 : (gl_implication18 N N N mul) := by
    exact row_21.1.2
  -- chapter_53_line_17: GL tag expansion.
  have row_17 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_18)
  -- chapter_53_line_16: GL tag task formulation.
  have row_16 : (mul a b c) := by
    exact assumption_16
  -- chapter_53_line_15: GL tag recursion.
  have row_15 : (succ previous b) := by
    exact assumption_15
  -- chapter_53_line_14: GL tag theorem.
  have row_14 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_53_line_13: GL tag theorem.
  have row_13 := peano_source_027 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_53_line_12: GL tag implication.
  have row_12 : (N previous) := by
    apply row_23
    exact row_15
  -- chapter_53_line_11: GL tag implication.
  have row_11 : (N a) := by
    apply row_19
    exact row_16
  -- chapter_53_line_10: GL tag implication.
  have row_10 : (gl_existence1 N a previous mul) := by
    apply row_17
    exact row_11
    exact row_12
  -- chapter_53_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (e : α), ((N e) → (¬ (mul a previous e))))) := by
    simpa only [gl_existence1] using (row_10)
  have exists_row_9 : ∃ (e : α), ((N e) ∧ (mul a previous e)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_9⟩ := exists_row_9
  -- chapter_53_line_8: GL tag disintegration.
  have row_8 : (mul a previous e) := by
    exact witness_row_9.2
  -- chapter_53_line_7: GL tag disintegration.
  have row_7 : (N e) := by
    exact witness_row_9.1
  -- chapter_53_line_6: GL tag implication.
  have row_6 : (add e a c) := by
    apply row_14
    exact row_16
    exact row_8
    exact row_15
  -- chapter_53_line_5: GL tag implication.
  have row_5 : (add a e c) := by
    apply row_13
    exact row_6
  -- chapter_53_line_4: GL tag expansion for integration.
  have row_4 : ((gl_preorder N add a c) ↔ (¬ (∀ (b₁ : α), ((N b₁) → (¬ (add a b₁ c)))))) := by
    exact Iff.rfl
  -- chapter_53_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : α), ((N cr3_1) → ((add a cr3_1 c) → (gl_preorder N add a c)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_53_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication39 N a c add) := by
    simpa only [gl_implication39] using row_3_rule
  -- chapter_53_line_2: GL tag expansion.
  have row_2 : (∀ (d : α), ((N d) → ((add a d c) → (gl_preorder N add a c)))) := by
    simpa only [gl_implication39] using (row_3)
  -- chapter_53_line_1: GL tag implication.
  have row_1 : (gl_preorder N add a c) := by
    apply row_2
    exact row_7
    exact row_5
  exact row_1

theorem peano_source_029
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → ((¬ (c = zero)) → (gl_preorder N add a c)))) := by
  intro a
  intro b
  intro c
  intro premise_1
  intro premise_2
  have inductionMember : N b := by
    have typingRule := peano_source_029_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b c premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (a : α) (c : α), ((mul a zero c) → ((¬ (c = zero)) → (gl_preorder N add a c)))) := by
    intro a
    intro c
    intro base_premise_1
    intro base_premise_2
    have zeroRule := peano_source_029_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule a zero c base_premise_1 base_premise_2 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (a : α) (c : α), ((mul a induction_n c) → ((¬ (c = zero)) → (gl_preorder N add a c)))) → ∀ induction_m, succ induction_n induction_m → (∀ (a : α) (c : α), ((mul a induction_m c) → ((¬ (c = zero)) → (gl_preorder N add a c)))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro a
    intro c
    intro step_premise_1
    intro step_premise_2
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_029_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule a induction_m c induction_n step_premise_1 step_induction_assumption_1
  have inductionProperty : (∀ (a : α) (c : α), ((mul a b c) → ((¬ (c = zero)) → (gl_preorder N add a c)))) := by
    exact relationalInduction
      (fun induction_value => (∀ (a : α) (c : α), ((mul a induction_value c) → ((¬ (c = zero)) → (gl_preorder N add a c)))))
      b
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty a c premise_1 premise_2

private theorem peano_source_043_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (assumption_2 : (mul a b c))
    : (N a) := by
  -- chapter_83_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_83_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_10)
  -- chapter_83_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1
  -- chapter_83_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_83_line_6: GL tag disintegration.
  have row_6 : (gl_fXYZ mul N N N) := by
    exact row_7.1.1.1.1.2
  -- chapter_83_line_5: GL tag expansion.
  have row_5 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_6)
  -- chapter_83_line_4: GL tag disintegration.
  have row_4 : (gl_implication11 mul N) := by
    exact row_5.1.1.1.1
  -- chapter_83_line_3: GL tag expansion.
  have row_3 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_4)
  -- chapter_83_line_2: GL tag task formulation.
  have row_2 : (mul a b c) := by
    exact assumption_2
  -- chapter_83_line_1: GL tag implication.
  have row_1 : (N a) := by
    apply row_3
    exact row_2
  exact row_1

private theorem peano_source_043_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (assumption_14 : (mul a b c))
    (assumption_13 : (a = zero))
    : (mul b a c) := by
  -- chapter_84_line_28: GL tag task formulation.
  have row_28 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_84_line_27: GL tag expansion.
  have row_27 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_28)
  -- chapter_84_line_26: GL tag disintegration.
  have row_26 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_27.1
  -- chapter_84_line_25: GL tag expansion.
  have row_25 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_26)
  -- chapter_84_line_24: GL tag disintegration.
  have row_24 : (gl_fXYZ mul N N N) := by
    exact row_25.1.1.1.1.2
  -- chapter_84_line_23: GL tag expansion.
  have row_23 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_24)
  -- chapter_84_line_22: GL tag disintegration.
  have row_22 : (gl_implication13 mul N) := by
    exact row_23.1.1.2
  -- chapter_84_line_21: GL tag expansion.
  have row_21 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_22)
  -- chapter_84_line_20: GL tag disintegration.
  have row_20 : (gl_implication12 mul N) := by
    exact row_23.1.1.1.2
  -- chapter_84_line_19: GL tag expansion.
  have row_19 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_20)
  -- chapter_84_line_18: GL tag disintegration.
  have row_18 : (gl_implication11 mul N) := by
    exact row_23.1.1.1.1
  -- chapter_84_line_17: GL tag expansion.
  have row_17 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_18)
  -- chapter_84_line_16: GL tag disintegration.
  have row_16 : (gl_implication26 zero N mul) := by
    exact row_25.1.1.2
  -- chapter_84_line_15: GL tag expansion.
  have row_15 : (∀ («c̃» : α), ((«c̃» = zero) → (∀ («ã» : α), ((N «ã») → ((N «c̃») → (mul «ã» zero «c̃»)))))) := by
    simpa only [gl_implication26] using (row_16)
  -- chapter_84_line_14: GL tag task formulation.
  have row_14 : (mul a b c) := by
    exact assumption_14
  -- chapter_84_line_13: GL tag recursion.
  have row_13 : (a = zero) := by
    exact assumption_13
  -- chapter_84_line_12: GL tag implication grouping.
  have row_12 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_17
    have auxiliary_source_2 := row_19
    have auxiliary_source_3 := row_21
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_84_line_11: GL tag implication.
  have row_11 : (gl_and21 a N b N c N) := by
    apply row_12
    exact row_14
  -- chapter_84_line_10: GL tag equality1.
  have row_10 : (mul zero b c) := by
    have equality_source := row_14
    have equality_step_1 := row_13
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_84_line_9: GL tag theorem.
  have row_9 := peano_source_042 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_84_line_8: GL tag implication.
  have row_8 : (zero = c) := by
    apply row_9
    exact row_10
  -- chapter_84_line_7: GL tag expansion.
  have row_7 : (((N a) ∧ (N b)) ∧ (N c)) := by
    simpa only [gl_and21] using (row_11)
  -- chapter_84_line_6: GL tag disintegration.
  have row_6 : (N b) := by
    exact row_7.1.2
  -- chapter_84_line_5: GL tag disintegration.
  have row_5 : (N a) := by
    exact row_7.1.1
  -- chapter_84_line_4: GL tag implication.
  have row_4 : (mul b zero a) := by
    apply row_15
    exact row_13
    exact row_6
    exact row_5
  -- chapter_84_line_3: GL tag equality1.
  have row_3 : (mul b zero zero) := by
    have equality_source := row_4
    have equality_step_1 := row_13
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_84_line_2: GL tag symmetry of equality.
  have row_2 : (zero = a) := by
    exact Eq.symm row_13
  -- chapter_84_line_1: GL tag equality1.
  have row_1 : (mul b a c) := by
    have equality_source := row_3
    have equality_step_1 := row_2
    have equality_step_2 := row_8
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize a = equality_name_2
    generalize c = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem peano_source_043_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    (a : α)
    (b : α)
    (c : α)
    (previous : α)
    (assumption_22 : (mul a b c))
    (assumption_21 : (∀ («c̃» : α), ((mul previous b «c̃») → (mul b previous «c̃»))))
    (assumption_20 : (succ previous a))
    : (mul b a c) := by
  -- chapter_85_line_42: GL tag task formulation.
  have row_42 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_85_line_41: GL tag expansion.
  have row_41 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_42)
  -- chapter_85_line_40: GL tag disintegration.
  have row_40 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_41.1
  -- chapter_85_line_39: GL tag expansion.
  have row_39 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_40)
  -- chapter_85_line_38: GL tag disintegration.
  have row_38 : (gl_fXYZ add N N N) := by
    exact row_39.1.1.1.1.1.1.1.1.1.2
  -- chapter_85_line_37: GL tag expansion.
  have row_37 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_38)
  -- chapter_85_line_36: GL tag disintegration.
  have row_36 : (gl_implication19 N N add) := by
    exact row_37.2
  -- chapter_85_line_35: GL tag expansion.
  have row_35 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_36)
  -- chapter_85_line_34: GL tag disintegration.
  have row_34 : (gl_fXY succ N N) := by
    exact row_39.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_85_line_33: GL tag expansion.
  have row_33 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_34)
  -- chapter_85_line_32: GL tag disintegration.
  have row_32 : (gl_implication0 succ N) := by
    exact row_33.1.1.1
  -- chapter_85_line_31: GL tag expansion.
  have row_31 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_32)
  -- chapter_85_line_30: GL tag disintegration.
  have row_30 : (gl_implication1 succ N) := by
    exact row_33.1.1.2
  -- chapter_85_line_29: GL tag expansion.
  have row_29 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_30)
  -- chapter_85_line_28: GL tag disintegration.
  have row_28 : (gl_fXYZ mul N N N) := by
    exact row_39.1.1.1.1.2
  -- chapter_85_line_27: GL tag expansion.
  have row_27 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_28)
  -- chapter_85_line_26: GL tag disintegration.
  have row_26 : (gl_implication12 mul N) := by
    exact row_27.1.1.1.2
  -- chapter_85_line_25: GL tag expansion.
  have row_25 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((mul «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_26)
  -- chapter_85_line_24: GL tag disintegration.
  have row_24 : (gl_implication18 N N N mul) := by
    exact row_27.1.2
  -- chapter_85_line_23: GL tag expansion.
  have row_23 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_24)
  -- chapter_85_line_22: GL tag task formulation.
  have row_22 : (mul a b c) := by
    exact assumption_22
  -- chapter_85_line_21: GL tag recursion.
  have row_21 : (∀ («c̃» : α), ((mul previous b «c̃») → (mul b previous «c̃»))) := by
    exact assumption_21
  -- chapter_85_line_20: GL tag recursion.
  have row_20 : (succ previous a) := by
    exact assumption_20
  -- chapter_85_line_19: GL tag implication.
  have row_19 : (N b) := by
    apply row_25
    exact row_22
  -- chapter_85_line_18: GL tag implication.
  have row_18 : (N previous) := by
    apply row_31
    exact row_20
  -- chapter_85_line_17: GL tag implication.
  have row_17 : (gl_existence1 N previous b mul) := by
    apply row_23
    exact row_18
    exact row_19
  -- chapter_85_line_16: GL tag expansion.
  have row_16 : (¬ (∀ (e : α), ((N e) → (¬ (mul previous b e))))) := by
    simpa only [gl_existence1] using (row_17)
  have exists_row_16 : ∃ (e : α), ((N e) ∧ (mul previous b e)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_16
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_16⟩ := exists_row_16
  -- chapter_85_line_15: GL tag disintegration.
  have row_15 : (mul previous b e) := by
    exact witness_row_16.2
  -- chapter_85_line_14: GL tag disintegration.
  have row_14 : (N e) := by
    exact witness_row_16.1
  -- chapter_85_line_13: GL tag implication.
  have row_13 : (mul b previous e) := by
    apply row_21
    exact row_15
  -- chapter_85_line_12: GL tag implication.
  have row_12 : (N a) := by
    apply row_29
    exact row_20
  -- chapter_85_line_11: GL tag implication.
  have row_11 : (gl_existence1 N b a mul) := by
    apply row_23
    exact row_19
    exact row_12
  -- chapter_85_line_10: GL tag expansion.
  have row_10 : (¬ (∀ (d : α), ((N d) → (¬ (mul b a d))))) := by
    simpa only [gl_existence1] using (row_11)
  have exists_row_10 : ∃ (d : α), ((N d) ∧ (mul b a d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_10
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_10⟩ := exists_row_10
  -- chapter_85_line_9: GL tag disintegration.
  have row_9 : (mul b a d) := by
    exact witness_row_10.2
  -- chapter_85_line_8: GL tag theorem.
  have row_8 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_85_line_7: GL tag implication.
  have row_7 : (add e b d) := by
    apply row_8
    exact row_9
    exact row_13
    exact row_20
  -- chapter_85_line_6: GL tag theorem.
  have row_6 := peano_source_027 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_85_line_5: GL tag implication.
  have row_5 : (add b e d) := by
    apply row_6
    exact row_7
  -- chapter_85_line_4: GL tag theorem.
  have row_4 := peano_source_040 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_85_line_3: GL tag implication.
  have row_3 : (add b e c) := by
    apply row_4
    exact row_22
    exact row_15
    exact row_20
  -- chapter_85_line_2: GL tag implication.
  have row_2 : (d = c) := by
    apply row_35
    exact row_19
    exact row_14
    exact row_5
    exact row_3
  -- chapter_85_line_1: GL tag equality1.
  have row_1 : (mul b a c) := by
    have equality_source := row_9
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize c = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_043
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (mul b a c))) := by
  intro a
  intro b
  intro c
  intro premise_1
  have inductionMember : N a := by
    have typingRule := peano_source_043_induction_typing N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact typingRule a b c premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorPeano, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (b : α) (c : α), ((mul zero b c) → (mul b zero c))) := by
    intro b
    intro c
    intro base_premise_1
    have zeroRule := peano_source_043_check_zero N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact zeroRule zero b c base_premise_1 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (b : α) (c : α), ((mul induction_n b c) → (mul b induction_n c))) → ∀ induction_m, succ induction_n induction_m → (∀ (b : α) (c : α), ((mul induction_m b c) → (mul b induction_m c))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro b
    intro c
    intro step_premise_1
    have step_induction_assumption_1 :
        (∀ («c̃» : α), ((mul induction_n b «c̃») → (mul b induction_n «c̃»))) := by
      intro «c̃»
      intro step_induction_assumption_1_premise_1
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_1_premise_1]
    have step_induction_assumption_2 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := peano_source_043_check_induction_condition N zero succ add mul one anchor relationalInduction strongRelationalInduction
    exact stepRule induction_m b c induction_n step_premise_1 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (b : α) (c : α), ((mul a b c) → (mul b a c))) := by
    exact relationalInduction
      (fun induction_value => (∀ (b : α) (c : α), ((mul induction_value b c) → (mul b induction_value c))))
      a
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty b c premise_1

theorem peano_source_060
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (n : α) (m : α), ((gl_preorder N add n m) → ((gl_preorder N add m n) → (n = m)))) := by
  intro n
  intro m
  intro premise_1
  intro premise_2
  -- chapter_118_line_47: GL tag task formulation.
  have row_47 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_118_line_46: GL tag expansion.
  have row_46 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_47)
  -- chapter_118_line_45: GL tag disintegration.
  have row_45 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_46.1
  -- chapter_118_line_44: GL tag expansion.
  have row_44 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_45)
  -- chapter_118_line_43: GL tag disintegration.
  have row_43 : (gl_implication22 N zero add) := by
    exact row_44.1.1.1.1.1.1.1.2
  -- chapter_118_line_42: GL tag expansion.
  have row_42 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_43)
  -- chapter_118_line_41: GL tag disintegration.
  have row_41 : (gl_fXYZ add N N N) := by
    exact row_44.1.1.1.1.1.1.1.1.1.2
  -- chapter_118_line_40: GL tag expansion.
  have row_40 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_41)
  -- chapter_118_line_39: GL tag disintegration.
  have row_39 : (gl_implication18 N N N add) := by
    exact row_40.1.2
  -- chapter_118_line_38: GL tag expansion.
  have row_38 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_39)
  -- chapter_118_line_37: GL tag disintegration.
  have row_37 : (gl_implication11 add N) := by
    exact row_40.1.1.1.1
  -- chapter_118_line_36: GL tag expansion.
  have row_36 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_37)
  -- chapter_118_line_35: GL tag disintegration.
  have row_35 : (gl_implication13 add N) := by
    exact row_40.1.1.2
  -- chapter_118_line_34: GL tag expansion.
  have row_34 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_35)
  -- chapter_118_line_33: GL tag disintegration.
  have row_33 : (gl_implication19 N N add) := by
    exact row_40.2
  -- chapter_118_line_32: GL tag expansion.
  have row_32 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_33)
  -- chapter_118_line_31: GL tag task formulation.
  have row_31 : (gl_preorder N add n m) := by
    exact premise_1
  -- chapter_118_line_30: GL tag task formulation.
  have row_30 : (gl_preorder N add m n) := by
    exact premise_2
  -- chapter_118_line_29: GL tag expansion.
  have row_29 : (¬ (∀ (a : α), ((N a) → (¬ (add m a n))))) := by
    simpa only [gl_preorder] using (row_30)
  have exists_row_29 : ∃ (a : α), ((N a) ∧ (add m a n)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_29
      intro a counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a, witness_row_29⟩ := exists_row_29
  -- chapter_118_line_28: GL tag disintegration.
  have row_28 : (add m a n) := by
    exact witness_row_29.2
  -- chapter_118_line_27: GL tag disintegration.
  have row_27 : (N a) := by
    exact witness_row_29.1
  -- chapter_118_line_26: GL tag implication.
  have row_26 : (N n) := by
    apply row_34
    exact row_28
  -- chapter_118_line_25: GL tag expansion.
  have row_25 : (¬ (∀ (b : α), ((N b) → (¬ (add n b m))))) := by
    simpa only [gl_preorder] using (row_31)
  have exists_row_25 : ∃ (b : α), ((N b) ∧ (add n b m)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_25
      intro b counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b, witness_row_25⟩ := exists_row_25
  -- chapter_118_line_24: GL tag disintegration.
  have row_24 : (N b) := by
    exact witness_row_25.1
  -- chapter_118_line_23: GL tag disintegration.
  have row_23 : (add n b m) := by
    exact witness_row_25.2
  -- chapter_118_line_22: GL tag implication.
  have row_22 : (gl_existence1 N b a add) := by
    apply row_38
    exact row_24
    exact row_27
  -- chapter_118_line_21: GL tag expansion.
  have row_21 : (¬ (∀ (c : α), ((N c) → (¬ (add b a c))))) := by
    simpa only [gl_existence1] using (row_22)
  have exists_row_21 : ∃ (c : α), ((N c) ∧ (add b a c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_21
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_21⟩ := exists_row_21
  -- chapter_118_line_20: GL tag disintegration.
  have row_20 : (add b a c) := by
    exact witness_row_21.2
  -- chapter_118_line_19: GL tag variable copy.
  have row_19 : (n = n) := by
    rfl
  -- chapter_118_line_18: GL tag equality1.
  have row_18 : (add m a n) := by
    have equality_source := row_28
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize n = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_118_line_17: GL tag theorem.
  have row_17 := peano_source_003 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_118_line_16: GL tag implication.
  have row_16 : (add n c n) := by
    apply row_17
    exact row_18
    exact row_23
    exact row_20
  -- chapter_118_line_15: GL tag equality1.
  have row_15 : (add n b m) := by
    have equality_source := row_23
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize n = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_118_line_14: GL tag implication.
  have row_14 : (N n) := by
    apply row_36
    exact row_15
  -- chapter_118_line_13: GL tag implication.
  have row_13 : (add n zero n) := by
    apply row_42
    exact row_19
    exact row_26
    exact row_14
  -- chapter_118_line_12: GL tag theorem.
  have row_12 := peano_source_027 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_118_line_11: GL tag implication.
  have row_11 : (add c n n) := by
    apply row_12
    exact row_16
  -- chapter_118_line_10: GL tag theorem.
  have row_10 := peano_source_059 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_118_line_9: GL tag implication.
  have row_9 : (zero = c) := by
    apply row_10
    exact row_11
    exact row_19
  -- chapter_118_line_8: GL tag symmetry of equality.
  have row_8 : (c = zero) := by
    exact Eq.symm row_9
  -- chapter_118_line_7: GL tag implication.
  have row_7 : (add a b c) := by
    apply row_12
    exact row_20
  -- chapter_118_line_6: GL tag equality1.
  have row_6 : (add a b zero) := by
    have equality_source := row_7
    have equality_step_1 := row_8
    revert equality_source
    revert equality_step_1
    generalize c = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_118_line_5: GL tag theorem.
  have row_5 := peano_source_052 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_118_line_4: GL tag implication.
  have row_4 : (zero = b) := by
    apply row_5
    exact row_6
  -- chapter_118_line_3: GL tag symmetry of equality.
  have row_3 : (n = n) := by
    exact Eq.symm row_19
  -- chapter_118_line_2: GL tag equality1.
  have row_2 : (add n b n) := by
    have equality_source := row_13
    have equality_step_1 := row_19
    have equality_step_2 := row_4
    have equality_step_3 := row_3
    revert equality_source
    revert equality_step_3
    revert equality_step_2
    revert equality_step_1
    generalize n = equality_name_1
    generalize zero = equality_name_2
    generalize b = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_step_3
    cases equality_step_3
    intro equality_source
    exact equality_source
  -- chapter_118_line_1: GL tag implication.
  have row_1 : (n = m) := by
    apply row_32
    exact row_14
    exact row_24
    exact row_2
    exact row_15
  exact row_1

theorem peano_source_064
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (y : α) (c : α), ((mul a y c) → (∀ (x : α), ((succ x y) → (∀ (b : α), ((add a b c) → (mul a x b))))))) := by
  intro a
  intro y
  intro c
  intro premise_1
  intro x
  intro premise_2
  intro b
  intro premise_3
  -- chapter_124_line_31: GL tag task formulation.
  have row_31 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_124_line_30: GL tag expansion.
  have row_30 : ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) := by
    simpa only [gl_AnchorPeano] using (row_31)
  -- chapter_124_line_29: GL tag disintegration.
  have row_29 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_30.1
  -- chapter_124_line_28: GL tag expansion.
  have row_28 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_29)
  -- chapter_124_line_27: GL tag disintegration.
  have row_27 : (gl_fXYZ add N N N) := by
    exact row_28.1.1.1.1.1.1.1.1.1.2
  -- chapter_124_line_26: GL tag expansion.
  have row_26 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_27)
  -- chapter_124_line_25: GL tag disintegration.
  have row_25 : (gl_implication11 add N) := by
    exact row_26.1.1.1.1
  -- chapter_124_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_25)
  -- chapter_124_line_23: GL tag disintegration.
  have row_23 : (gl_fXY succ N N) := by
    exact row_28.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_124_line_22: GL tag expansion.
  have row_22 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_23)
  -- chapter_124_line_21: GL tag disintegration.
  have row_21 : (gl_implication0 succ N) := by
    exact row_22.1.1.1
  -- chapter_124_line_20: GL tag expansion.
  have row_20 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_21)
  -- chapter_124_line_19: GL tag disintegration.
  have row_19 : (gl_fXYZ mul N N N) := by
    exact row_28.1.1.1.1.2
  -- chapter_124_line_18: GL tag expansion.
  have row_18 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_19)
  -- chapter_124_line_17: GL tag disintegration.
  have row_17 : (gl_implication18 N N N mul) := by
    exact row_18.1.2
  -- chapter_124_line_16: GL tag expansion.
  have row_16 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_17)
  -- chapter_124_line_15: GL tag task formulation.
  have row_15 : (mul a y c) := by
    exact premise_1
  -- chapter_124_line_14: GL tag task formulation.
  have row_14 : (succ x y) := by
    exact premise_2
  -- chapter_124_line_13: GL tag task formulation.
  have row_13 : (add a b c) := by
    exact premise_3
  -- chapter_124_line_12: GL tag implication.
  have row_12 : (N a) := by
    apply row_24
    exact row_13
  -- chapter_124_line_11: GL tag implication.
  have row_11 : (N x) := by
    apply row_20
    exact row_14
  -- chapter_124_line_10: GL tag implication.
  have row_10 : (gl_existence1 N a x mul) := by
    apply row_16
    exact row_12
    exact row_11
  -- chapter_124_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (d : α), ((N d) → (¬ (mul a x d))))) := by
    simpa only [gl_existence1] using (row_10)
  have exists_row_9 : ∃ (d : α), ((N d) ∧ (mul a x d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_9⟩ := exists_row_9
  -- chapter_124_line_8: GL tag disintegration.
  have row_8 : (mul a x d) := by
    exact witness_row_9.2
  -- chapter_124_line_7: GL tag theorem.
  have row_7 := peano_source_027 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_124_line_6: GL tag implication.
  have row_6 : (add b a c) := by
    apply row_7
    exact row_13
  -- chapter_124_line_5: GL tag theorem.
  have row_5 := peano_source_017 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_124_line_4: GL tag implication.
  have row_4 : (add d a c) := by
    apply row_5
    exact row_15
    exact row_8
    exact row_14
  -- chapter_124_line_3: GL tag theorem.
  have row_3 := peano_source_016 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_124_line_2: GL tag implication.
  have row_2 : (d = b) := by
    apply row_3
    exact row_4
    exact row_6
  -- chapter_124_line_1: GL tag equality1.
  have row_1 : (mul a x b) := by
    have equality_source := row_8
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize b = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem peano_source_069
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((gl_preorder N mul x y) → ((succ x y) → ((¬ (y = zero)) → (gl_preorder N mul x one))))) := by
  intro x
  intro y
  intro premise_1
  intro premise_2
  intro premise_3
  -- chapter_129_line_25: GL tag task formulation.
  have row_25 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_129_line_24: GL tag task formulation.
  have row_24 : (gl_preorder N mul x y) := by
    exact premise_1
  -- chapter_129_line_23: GL tag task formulation.
  have row_23 : (succ x y) := by
    exact premise_2
  -- chapter_129_line_22: GL tag task formulation.
  have row_22 : (¬ (y = zero)) := by
    exact premise_3
  -- chapter_129_line_21: GL tag theorem.
  have row_21 := peano_source_006 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_129_line_20: GL tag theorem.
  have row_20 := peano_source_062 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_129_line_19: GL tag theorem.
  have row_19 := peano_source_068 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_129_line_18: GL tag expansion.
  have row_18 : (¬ (∀ (z : α), ((N z) → (¬ (mul x z y))))) := by
    simpa only [gl_preorder] using (row_24)
  have exists_row_18 : ∃ (z : α), ((N z) ∧ (mul x z y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_18
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_18⟩ := exists_row_18
  -- chapter_129_line_17: GL tag disintegration.
  have row_17 : (mul x z y) := by
    exact witness_row_18.2
  -- chapter_129_line_16: GL tag disintegration.
  have row_16 : (N z) := by
    exact witness_row_18.1
  -- chapter_129_line_15: GL tag implication.
  have row_15 : (¬ (z = zero)) := by
    apply row_21
    exact row_17
    exact row_22
  -- chapter_129_line_14: GL tag symmetry of inequality.
  have row_14 : (¬ (zero = z)) := by
    exact fun equality => row_15 (Eq.symm equality)
  -- chapter_129_line_13: GL tag implication.
  have row_13 : (gl_or3 N z succ zero) := by
    apply row_20
    exact row_16
  -- chapter_129_line_12: GL tag expansion.
  have row_12 : (¬ ((¬ (gl_inSequence N z succ)) ∧ (¬ (zero = z)))) := by
    simpa only [gl_or3, GLExport.orIffNotAndNot, Classical.not_not] using (row_13)
  -- chapter_129_line_11: GL tag disintegration.
  have row_11 : (gl_implication5099 zero z N succ) := by
    change ((¬ (zero = z)) → (gl_inSequence N z succ))
    classical
    intro projection_premise
    apply Classical.byContradiction
    intro projection_counterexample
    exact (row_12) ⟨projection_counterexample, projection_premise⟩
  -- chapter_129_line_10: GL tag expansion.
  have row_10 : ((¬ (zero = z)) → (gl_inSequence N z succ)) := by
    simpa only [gl_implication5099] using (row_11)
  -- chapter_129_line_9: GL tag implication.
  have row_9 : (gl_inSequence N z succ) := by
    apply row_10
    exact row_14
  -- chapter_129_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (c : α), ((N c) → (¬ (succ c z))))) := by
    simpa only [gl_inSequence] using (row_9)
  have exists_row_8 : ∃ (c : α), ((N c) ∧ (succ c z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_8⟩ := exists_row_8
  -- chapter_129_line_7: GL tag disintegration.
  have row_7 : (succ c z) := by
    exact witness_row_8.2
  -- chapter_129_line_6: GL tag disintegration.
  have row_6 : (N c) := by
    exact witness_row_8.1
  -- chapter_129_line_5: GL tag implication.
  have row_5 : (mul x c one) := by
    apply row_19
    exact row_17
    exact row_7
    exact row_23
  -- chapter_129_line_4: GL tag expansion for integration.
  have row_4 : ((gl_preorder N mul x one) ↔ (¬ (∀ (d : α), ((N d) → (¬ (mul x d one)))))) := by
    exact Iff.rfl
  -- chapter_129_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : α), ((N cr3_1) → ((mul x cr3_1 one) → (gl_preorder N mul x one)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_129_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication39 N x one mul) := by
    simpa only [gl_implication39] using row_3_rule
  -- chapter_129_line_2: GL tag expansion.
  have row_2 : (∀ (b : α), ((N b) → ((mul x b one) → (gl_preorder N mul x one)))) := by
    simpa only [gl_implication39] using (row_3)
  -- chapter_129_line_1: GL tag implication.
  have row_1 : (gl_preorder N mul x one) := by
    apply row_2
    exact row_6
    exact row_5
  exact row_1

theorem peano_source_030
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (gl_or9 c zero N add a))) := by
  intro a
  intro b
  intro c
  intro premise_1
  have or_parent_1 := peano_source_029 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_54_line_1: GL tag or theorem.
  have row_1 : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (gl_or9 c zero N add a))) := by
    classical
    intro a
    intro b
    intro c
    intro or_parent_premise_1
    simp only [gl_or9]
    by_cases or_case_1 : (c = zero)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 a b c or_parent_premise_1 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_031
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (gl_or9 c zero N add a))) := by
  intro a
  intro b
  intro c
  intro premise_1
  have or_parent_1 := peano_source_029 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_55_line_1: GL tag or theorem.
  have row_1 : (∀ (a : α) (b : α) (c : α), ((mul a b c) → (gl_or9 c zero N add a))) := by
    classical
    intro a
    intro b
    intro c
    intro or_parent_premise_1
    simp only [gl_or9]
    by_cases or_case_1 : (c = zero)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 a b c or_parent_premise_1 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_044
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (b : α), ((mul a b one) → (mul b a one))) := by
  intro a
  intro b
  intro premise_1
  -- chapter_86_line_5: GL tag task formulation.
  have row_5 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_86_line_4: GL tag task formulation.
  have row_4 : (mul a b one) := by
    exact premise_1
  -- chapter_86_line_3: GL tag anchor handling.
  have row_3 : (gl_AnchorPeano N zero succ add mul one) := by
    exact row_5
  -- chapter_86_line_2: GL tag theorem.
  have row_2 := peano_source_043 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_86_line_1: GL tag implication.
  have row_1 : (mul b a one) := by
    apply row_2
    exact row_4
  exact row_1

theorem peano_source_045
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (e : α) (a : α) (c₁ : α), ((mul e a c₁) → (∀ (b : α) (c : α), ((mul a b c) → (∀ (d : α), ((mul d b e) → (mul c d c₁))))))) := by
  intro e
  intro a
  intro c₁
  intro premise_1
  intro b
  intro c
  intro premise_2
  intro d
  intro premise_3
  -- chapter_87_line_9: GL tag task formulation.
  have row_9 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_87_line_8: GL tag task formulation.
  have row_8 : (mul e a c₁) := by
    exact premise_1
  -- chapter_87_line_7: GL tag task formulation.
  have row_7 : (mul a b c) := by
    exact premise_2
  -- chapter_87_line_6: GL tag task formulation.
  have row_6 : (mul d b e) := by
    exact premise_3
  -- chapter_87_line_5: GL tag theorem.
  have row_5 := peano_source_043 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_87_line_4: GL tag implication.
  have row_4 : (mul b d e) := by
    apply row_5
    exact row_6
  -- chapter_87_line_3: GL tag implication.
  have row_3 : (mul a e c₁) := by
    apply row_5
    exact row_8
  -- chapter_87_line_2: GL tag theorem.
  have row_2 := peano_source_022 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_87_line_1: GL tag implication.
  have row_1 : (mul c d c₁) := by
    apply row_2
    exact row_7
    exact row_3
    exact row_4
  exact row_1

theorem peano_source_065
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((gl_preorder N mul a c) → (∀ (b : α), ((add a b c) → ((¬ (c = zero)) → (gl_preorder N mul a b)))))) := by
  intro a
  intro c
  intro premise_1
  intro b
  intro premise_2
  intro premise_3
  -- chapter_125_line_25: GL tag task formulation.
  have row_25 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_125_line_24: GL tag task formulation.
  have row_24 : (gl_preorder N mul a c) := by
    exact premise_1
  -- chapter_125_line_23: GL tag task formulation.
  have row_23 : (add a b c) := by
    exact premise_2
  -- chapter_125_line_22: GL tag task formulation.
  have row_22 : (¬ (c = zero)) := by
    exact premise_3
  -- chapter_125_line_21: GL tag theorem.
  have row_21 := peano_source_006 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_125_line_20: GL tag theorem.
  have row_20 := peano_source_062 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_125_line_19: GL tag theorem.
  have row_19 := peano_source_064 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_125_line_18: GL tag expansion.
  have row_18 : (¬ (∀ (y : α), ((N y) → (¬ (mul a y c))))) := by
    simpa only [gl_preorder] using (row_24)
  have exists_row_18 : ∃ (y : α), ((N y) ∧ (mul a y c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_18
      intro y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨y, witness_row_18⟩ := exists_row_18
  -- chapter_125_line_17: GL tag disintegration.
  have row_17 : (mul a y c) := by
    exact witness_row_18.2
  -- chapter_125_line_16: GL tag disintegration.
  have row_16 : (N y) := by
    exact witness_row_18.1
  -- chapter_125_line_15: GL tag implication.
  have row_15 : (¬ (y = zero)) := by
    apply row_21
    exact row_17
    exact row_22
  -- chapter_125_line_14: GL tag symmetry of inequality.
  have row_14 : (¬ (zero = y)) := by
    exact fun equality => row_15 (Eq.symm equality)
  -- chapter_125_line_13: GL tag implication.
  have row_13 : (gl_or3 N y succ zero) := by
    apply row_20
    exact row_16
  -- chapter_125_line_12: GL tag expansion.
  have row_12 : (¬ ((¬ (gl_inSequence N y succ)) ∧ (¬ (zero = y)))) := by
    simpa only [gl_or3, GLExport.orIffNotAndNot, Classical.not_not] using (row_13)
  -- chapter_125_line_11: GL tag disintegration.
  have row_11 : (gl_implication5099 zero y N succ) := by
    change ((¬ (zero = y)) → (gl_inSequence N y succ))
    classical
    intro projection_premise
    apply Classical.byContradiction
    intro projection_counterexample
    exact (row_12) ⟨projection_counterexample, projection_premise⟩
  -- chapter_125_line_10: GL tag expansion.
  have row_10 : ((¬ (zero = y)) → (gl_inSequence N y succ)) := by
    simpa only [gl_implication5099] using (row_11)
  -- chapter_125_line_9: GL tag implication.
  have row_9 : (gl_inSequence N y succ) := by
    apply row_10
    exact row_14
  -- chapter_125_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (e : α), ((N e) → (¬ (succ e y))))) := by
    simpa only [gl_inSequence] using (row_9)
  have exists_row_8 : ∃ (e : α), ((N e) ∧ (succ e y)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_8⟩ := exists_row_8
  -- chapter_125_line_7: GL tag disintegration.
  have row_7 : (succ e y) := by
    exact witness_row_8.2
  -- chapter_125_line_6: GL tag disintegration.
  have row_6 : (N e) := by
    exact witness_row_8.1
  -- chapter_125_line_5: GL tag implication.
  have row_5 : (mul a e b) := by
    apply row_19
    exact row_17
    exact row_7
    exact row_23
  -- chapter_125_line_4: GL tag expansion for integration.
  have row_4 : ((gl_preorder N mul a b) ↔ (¬ (∀ (b₁ : α), ((N b₁) → (¬ (mul a b₁ b)))))) := by
    exact Iff.rfl
  -- chapter_125_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : α), ((N cr3_1) → ((mul a cr3_1 b) → (gl_preorder N mul a b)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_125_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication39 N a b mul) := by
    simpa only [gl_implication39] using row_3_rule
  -- chapter_125_line_2: GL tag expansion.
  have row_2 : (∀ (d : α), ((N d) → ((mul a d b) → (gl_preorder N mul a b)))) := by
    simpa only [gl_implication39] using (row_3)
  -- chapter_125_line_1: GL tag implication.
  have row_1 : (gl_preorder N mul a b) := by
    apply row_2
    exact row_6
    exact row_5
  exact row_1

theorem peano_source_070
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((gl_preorder N mul x y) → ((succ x y) → (gl_or8 y zero N mul x one)))) := by
  intro x
  intro y
  intro premise_1
  intro premise_2
  have or_parent_1 := peano_source_069 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_130_line_1: GL tag or theorem.
  have row_1 : (∀ (x : α) (y : α), ((gl_preorder N mul x y) → ((succ x y) → (gl_or8 y zero N mul x one)))) := by
    classical
    intro x
    intro y
    intro or_parent_premise_1
    intro or_parent_premise_2
    simp only [gl_or8]
    by_cases or_case_1 : (y = zero)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 x y or_parent_premise_1 or_parent_premise_2 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_071
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (x : α) (y : α), ((gl_preorder N mul x y) → ((succ x y) → (gl_or8 y zero N mul x one)))) := by
  intro x
  intro y
  intro premise_1
  intro premise_2
  have or_parent_1 := peano_source_069 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_131_line_1: GL tag or theorem.
  have row_1 : (∀ (x : α) (y : α), ((gl_preorder N mul x y) → ((succ x y) → (gl_or8 y zero N mul x one)))) := by
    classical
    intro x
    intro y
    intro or_parent_premise_1
    intro or_parent_premise_2
    simp only [gl_or8]
    by_cases or_case_1 : (y = zero)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 x y or_parent_premise_1 or_parent_premise_2 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_072
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (c : α) (d : α) (c₁ : α), ((mul c d c₁) → (∀ (a : α) (b : α), ((mul a b c) → (∀ (e : α), ((mul d b e) → (mul e a c₁))))))) := by
  intro c
  intro d
  intro c₁
  intro premise_1
  intro a
  intro b
  intro premise_2
  intro e
  intro premise_3
  -- chapter_132_line_9: GL tag task formulation.
  have row_9 : (gl_AnchorPeano N zero succ add mul one) := by
    exact anchor
  -- chapter_132_line_8: GL tag task formulation.
  have row_8 : (mul c d c₁) := by
    exact premise_1
  -- chapter_132_line_7: GL tag task formulation.
  have row_7 : (mul a b c) := by
    exact premise_2
  -- chapter_132_line_6: GL tag task formulation.
  have row_6 : (mul d b e) := by
    exact premise_3
  -- chapter_132_line_5: GL tag theorem.
  have row_5 := peano_source_043 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_132_line_4: GL tag implication.
  have row_4 : (mul b a c) := by
    apply row_5
    exact row_7
  -- chapter_132_line_3: GL tag implication.
  have row_3 : (mul d c c₁) := by
    apply row_5
    exact row_8
  -- chapter_132_line_2: GL tag theorem.
  have row_2 := peano_source_022 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_132_line_1: GL tag implication.
  have row_1 : (mul e a c₁) := by
    apply row_2
    exact row_6
    exact row_3
    exact row_4
  exact row_1

theorem peano_source_066
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((gl_preorder N mul a c) → (∀ (b : α), ((add a b c) → (gl_or8 c zero N mul a b))))) := by
  intro a
  intro c
  intro premise_1
  intro b
  intro premise_2
  have or_parent_1 := peano_source_065 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_126_line_1: GL tag or theorem.
  have row_1 : (∀ (a : α) (c : α), ((gl_preorder N mul a c) → (∀ (b : α), ((add a b c) → (gl_or8 c zero N mul a b))))) := by
    classical
    intro a
    intro c
    intro or_parent_premise_1
    intro b
    intro or_parent_premise_2
    simp only [gl_or8]
    by_cases or_case_1 : (c = zero)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 a c or_parent_premise_1 b or_parent_premise_2 or_case_1))
  solve_by_elim [row_1]

theorem peano_source_067
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (anchor : gl_AnchorPeano N zero succ add mul one)
    (relationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → P n → ∀ m, succ n m → P m) →
        N k →
        P k)
    (strongRelationalInduction :
      ∀ (P : α → Prop) (k : α),
        P zero →
        (∀ n, N n → ∀ m, succ n m → (∀ j x, add j x m → ¬ j = m → P j) →
          (∀ x j, mul x j m → ¬ j = m → P j) → P m) →
        N k →
        P k)
    : (∀ (a : α) (c : α), ((gl_preorder N mul a c) → (∀ (b : α), ((add a b c) → (gl_or8 c zero N mul a b))))) := by
  intro a
  intro c
  intro premise_1
  intro b
  intro premise_2
  have or_parent_1 := peano_source_065 N zero succ add mul one anchor relationalInduction strongRelationalInduction
  -- chapter_127_line_1: GL tag or theorem.
  have row_1 : (∀ (a : α) (c : α), ((gl_preorder N mul a c) → (∀ (b : α), ((add a b c) → (gl_or8 c zero N mul a b))))) := by
    classical
    intro a
    intro c
    intro or_parent_premise_1
    intro b
    intro or_parent_premise_2
    simp only [gl_or8]
    by_cases or_case_1 : (c = zero)
    · exact Or.inl (or_case_1)
    ·
      exact Or.inr ((or_parent_1 a c or_parent_premise_1 b or_parent_premise_2 or_case_1))
  solve_by_elim [row_1]

end GLExport
