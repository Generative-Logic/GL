/-
Generative Logic: A deterministic reasoning and knowledge generation engine.
Copyright (C) 2025-2026 Generative Logic UG (haftungsbeschränkt).
Licensed under the Business Source License 1.1 — see the LICENSE file.
Production use requires a commercial license — see https://generative-logic.com/license.
Contributions require CLA — see CONTRIBUTING.md.
-/

import GLExport.Generated.Peano

set_option linter.unusedVariables false

namespace GLExport

universe u

private theorem anchorPeanoOfGauss
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
    : gl_AnchorPeano N zero succ add mul one := by
  simp only [gl_AnchorGauss, gl_AnchorPeano] at anchor ⊢
  exact anchor.1.1

theorem gauss_source_073
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (gl_preorder N add x y))) := by
  intro x
  intro y
  intro premise_1
  -- chapter_133_line_25: GL tag task formulation.
  have row_25 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_133_line_24: GL tag expansion.
  have row_24 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_25)
  -- chapter_133_line_23: GL tag disintegration.
  have row_23 : (succ zero one) := by
    exact row_24.1.1.2
  -- chapter_133_line_22: GL tag disintegration.
  have row_22 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_24.1.1.1
  -- chapter_133_line_21: GL tag expansion.
  have row_21 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_22)
  -- chapter_133_line_20: GL tag disintegration.
  have row_20 : (gl_fXY succ N N) := by
    exact row_21.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_133_line_19: GL tag expansion.
  have row_19 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_20)
  -- chapter_133_line_18: GL tag disintegration.
  have row_18 : (gl_implication1 succ N) := by
    exact row_19.1.1.2
  -- chapter_133_line_17: GL tag expansion.
  have row_17 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_18)
  -- chapter_133_line_16: GL tag disintegration.
  have row_16 : (gl_implication0 succ N) := by
    exact row_19.1.1.1
  -- chapter_133_line_15: GL tag expansion.
  have row_15 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_16)
  -- chapter_133_line_14: GL tag task formulation.
  have row_14 : (succ x y) := by
    exact premise_1
  -- chapter_133_line_13: GL tag implication grouping.
  have row_13 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_15
    have auxiliary_source_2 := row_17
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_133_line_12: GL tag implication.
  have row_12 : (gl_and20 zero N one N) := by
    apply row_13
    exact row_23
  -- chapter_133_line_11: GL tag expansion for integration.
  have row_11 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_133_line_10_rule: GL tag reformulation for integration and.
  have row_10_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_133_line_10: GL tag reformulation for integration and.
  have row_10 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_10_rule
  -- chapter_133_line_9: GL tag expansion.
  have row_9 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_10)
  -- chapter_133_line_8: GL tag implication.
  have row_8 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_9
    exact row_22
    exact row_23
  have rule_row_7 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_133_line_7: GL tag implication.
  have row_7 : (add x one y) := by
    apply rule_row_7
    exact row_14
  -- chapter_133_line_6: GL tag expansion.
  have row_6 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_12)
  -- chapter_133_line_5: GL tag disintegration.
  have row_5 : (N one) := by
    exact row_6.2
  -- chapter_133_line_4: GL tag expansion for integration.
  have row_4 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_133_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : α), ((N cr3_1) → ((add x cr3_1 y) → (gl_preorder N add x y)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_133_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_3_rule
  -- chapter_133_line_2: GL tag expansion.
  have row_2 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_3)
  -- chapter_133_line_1: GL tag implication.
  have row_1 : (gl_preorder N add x y) := by
    apply row_2
    exact row_5
    exact row_7
  exact row_1

theorem gauss_source_074
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (gl_AnchorPeano N zero succ add mul one) := by
  -- chapter_134_line_8: GL tag task formulation.
  have row_8 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_134_line_7: GL tag expansion.
  have row_7 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_8)
  -- chapter_134_line_6: GL tag disintegration.
  have row_6 : (succ zero one) := by
    exact row_7.1.1.2
  -- chapter_134_line_5: GL tag disintegration.
  have row_5 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_7.1.1.1
  -- chapter_134_line_4: GL tag expansion for integration.
  have row_4 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_134_line_3_rule: GL tag reformulation for integration and.
  have row_3_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_134_line_3: GL tag reformulation for integration and.
  have row_3 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_3_rule
  -- chapter_134_line_2: GL tag expansion.
  have row_2 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_3)
  -- chapter_134_line_1: GL tag implication.
  have row_1 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_2
    exact row_5
    exact row_6
  exact row_1

theorem gauss_source_075
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
  -- chapter_135_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_135_line_9: GL tag expansion.
  have row_9 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_10)
  -- chapter_135_line_8: GL tag disintegration.
  have row_8 : (succ zero one) := by
    exact row_9.1.1.2
  -- chapter_135_line_7: GL tag disintegration.
  have row_7 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1.1.1
  -- chapter_135_line_6: GL tag task formulation.
  have row_6 : (mul a b c) := by
    exact premise_1
  -- chapter_135_line_5: GL tag expansion for integration.
  have row_5 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_135_line_4_rule: GL tag reformulation for integration and.
  have row_4_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_135_line_4: GL tag reformulation for integration and.
  have row_4 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_4_rule
  -- chapter_135_line_3: GL tag expansion.
  have row_3 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_4)
  -- chapter_135_line_2: GL tag implication.
  have row_2 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_3
    exact row_7
    exact row_8
  have rule_row_1 := peano_source_043 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_135_line_1: GL tag implication.
  have row_1 : (mul b a c) := by
    apply rule_row_1
    exact row_6
  exact row_1

theorem gauss_source_076
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (m : α) (M : GLSet α), ((gl_interval N add zero m M) → (M m))) := by
  intro m
  intro M
  intro premise_1
  -- chapter_136_line_36: GL tag task formulation.
  have row_36 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_136_line_35: GL tag expansion.
  have row_35 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_36)
  -- chapter_136_line_34: GL tag disintegration.
  have row_34 : (succ zero one) := by
    exact row_35.1.1.2
  -- chapter_136_line_33: GL tag disintegration.
  have row_33 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_35.1.1.1
  -- chapter_136_line_32: GL tag expansion.
  have row_32 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_33)
  -- chapter_136_line_31: GL tag disintegration.
  have row_31 : (gl_implication22 N zero add) := by
    exact row_32.1.1.1.1.1.1.1.2
  -- chapter_136_line_30: GL tag expansion.
  have row_30 : (∀ («ã» : α) («c̃» : α), ((«ã» = «c̃») → ((N «ã») → ((N «c̃») → (add «ã» zero «c̃»))))) := by
    simpa only [gl_implication22] using (row_31)
  -- chapter_136_line_29: GL tag task formulation.
  have row_29 : (gl_interval N add zero m M) := by
    exact premise_1
  -- chapter_136_line_28: GL tag expansion.
  have row_28 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add m)) ∧ (gl_implication43 N add zero m M)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_29)
  -- chapter_136_line_27: GL tag disintegration.
  have row_27 : (N m) := by
    exact row_28.2
  -- chapter_136_line_26: GL tag disintegration.
  have row_26 : (N zero) := by
    exact row_28.1.2
  -- chapter_136_line_25: GL tag disintegration.
  have row_25 : (gl_implication43 N add zero m M) := by
    exact row_28.1.1.2
  -- chapter_136_line_24: GL tag expansion.
  have row_24 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» m) → (M «m̃»)))) := by
    simpa only [gl_implication43] using (row_25)
  -- chapter_136_line_23: GL tag variable copy.
  have row_23 : (m = m) := by
    rfl
  -- chapter_136_line_22: GL tag symmetry of equality.
  have row_22 : (m = m) := by
    exact Eq.symm row_23
  -- chapter_136_line_21: GL tag equality1.
  have row_21 : (N m) := by
    have equality_source := row_27
    have equality_step_1 := row_23
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_136_line_20: GL tag expansion for integration.
  have row_20 : ((gl_preorder N add m m) ↔ (¬ (∀ (e : α), ((N e) → (¬ (add m e m)))))) := by
    exact Iff.rfl
  -- chapter_136_line_19_rule: GL tag reformulation for integration >[bound].
  have row_19_rule : (∀ (cr19_1 : α), ((N cr19_1) → ((add m cr19_1 m) → (gl_preorder N add m m)))) := by
    intro cr19_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_20).2
    intro universal_counterexample
    exact universal_counterexample cr19_1 integration_premise_1 integration_premise_2
  -- chapter_136_line_19: GL tag reformulation for integration >[bound].
  have row_19 : (gl_implication39 N m m add) := by
    simpa only [gl_implication39] using row_19_rule
  -- chapter_136_line_18: GL tag expansion.
  have row_18 : (∀ (d : α), ((N d) → ((add m d m) → (gl_preorder N add m m)))) := by
    simpa only [gl_implication39] using (row_19)
  -- chapter_136_line_17: GL tag implication.
  have row_17 : (add m zero m) := by
    apply row_30
    exact row_23
    exact row_27
    exact row_21
  -- chapter_136_line_16: GL tag equality1.
  have row_16 : (add m zero m) := by
    have equality_source := row_17
    have equality_step_1 := row_22
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_136_line_15: GL tag implication.
  have row_15 : (gl_preorder N add m m) := by
    apply row_18
    exact row_26
    exact row_16
  -- chapter_136_line_14: GL tag expansion for integration.
  have row_14 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_136_line_13_rule: GL tag reformulation for integration and.
  have row_13_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_136_line_13: GL tag reformulation for integration and.
  have row_13 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_13_rule
  -- chapter_136_line_12: GL tag expansion.
  have row_12 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_13)
  -- chapter_136_line_11: GL tag implication.
  have row_11 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_12
    exact row_33
    exact row_34
  -- chapter_136_line_10: GL tag expansion for integration.
  have row_10 : ((gl_preorder N add zero m) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add zero c m)))))) := by
    exact Iff.rfl
  -- chapter_136_line_9_rule: GL tag reformulation for integration >[bound].
  have row_9_rule : (∀ (cr9_1 : α), ((N cr9_1) → ((add zero cr9_1 m) → (gl_preorder N add zero m)))) := by
    intro cr9_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_10).2
    intro universal_counterexample
    exact universal_counterexample cr9_1 integration_premise_1 integration_premise_2
  -- chapter_136_line_9: GL tag reformulation for integration >[bound].
  have row_9 : (gl_implication39 N zero m add) := by
    simpa only [gl_implication39] using row_9_rule
  -- chapter_136_line_8: GL tag expansion.
  have row_8 : (∀ (b : α), ((N b) → ((add zero b m) → (gl_preorder N add zero m)))) := by
    simpa only [gl_implication39] using (row_9)
  -- chapter_136_line_7: GL tag implication.
  have row_7 : (add m zero m) := by
    apply row_30
    exact row_22
    exact row_21
    exact row_27
  have rule_row_6 := peano_source_034 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_136_line_6: GL tag implication.
  have row_6 : (add zero m m) := by
    apply rule_row_6
    exact row_7
  -- chapter_136_line_5: GL tag implication.
  have row_5 : (gl_preorder N add zero m) := by
    apply row_8
    exact row_21
    exact row_6
  -- chapter_136_line_4: GL tag equality1.
  have row_4 : (gl_preorder N add zero m) := by
    have equality_source := row_5
    have equality_step_1 := row_23
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_136_line_3: GL tag equality1.
  have row_3 : (gl_preorder N add m m) := by
    have equality_source := row_15
    have equality_step_1 := row_23
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_136_line_2: GL tag implication.
  have row_2 : (M m) := by
    apply row_24
    exact row_4
    exact row_3
  -- chapter_136_line_1: GL tag equality1.
  have row_1 : (M m) := by
    have equality_source := row_2
    have equality_step_1 := row_22
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem gauss_source_079
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (n : α), ((gl_preorder N add n x) → (gl_preorder N add n y))))) := by
  intro x
  intro y
  intro premise_1
  intro n
  intro premise_2
  -- chapter_141_line_24: GL tag task formulation.
  have row_24 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_141_line_23: GL tag expansion.
  have row_23 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_24)
  -- chapter_141_line_22: GL tag disintegration.
  have row_22 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_23.1.1.1
  -- chapter_141_line_21: GL tag expansion.
  have row_21 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_22)
  -- chapter_141_line_20: GL tag disintegration.
  have row_20 : (gl_fXY succ N N) := by
    exact row_21.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_141_line_19: GL tag expansion.
  have row_19 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_20)
  -- chapter_141_line_18: GL tag disintegration.
  have row_18 : (gl_implication6 N N succ) := by
    exact row_19.1.2
  -- chapter_141_line_17: GL tag expansion.
  have row_17 : (∀ («x̃» : α), ((N «x̃») → (gl_existence0 N «x̃» succ))) := by
    simpa only [gl_implication6] using (row_18)
  -- chapter_141_line_16: GL tag disintegration.
  have row_16 : (gl_implication24 N succ add) := by
    exact row_21.1.1.1.1.1.2
  -- chapter_141_line_15: GL tag expansion.
  have row_15 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_16)
  -- chapter_141_line_14: GL tag task formulation.
  have row_14 : (succ x y) := by
    exact premise_1
  -- chapter_141_line_13: GL tag task formulation.
  have row_13 : (gl_preorder N add n x) := by
    exact premise_2
  -- chapter_141_line_12: GL tag expansion.
  have row_12 : (¬ (∀ (z : α), ((N z) → (¬ (add n z x))))) := by
    simpa only [gl_preorder] using (row_13)
  have exists_row_12 : ∃ (z : α), ((N z) ∧ (add n z x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_12
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_12⟩ := exists_row_12
  -- chapter_141_line_11: GL tag disintegration.
  have row_11 : (N z) := by
    exact witness_row_12.1
  -- chapter_141_line_10: GL tag disintegration.
  have row_10 : (add n z x) := by
    exact witness_row_12.2
  -- chapter_141_line_9: GL tag implication.
  have row_9 : (gl_existence0 N z succ) := by
    apply row_17
    exact row_11
  -- chapter_141_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (c : α), ((N c) → (¬ (succ z c))))) := by
    simpa only [gl_existence0] using (row_9)
  have exists_row_8 : ∃ (c : α), ((N c) ∧ (succ z c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_8⟩ := exists_row_8
  -- chapter_141_line_7: GL tag disintegration.
  have row_7 : (succ z c) := by
    exact witness_row_8.2
  -- chapter_141_line_6: GL tag disintegration.
  have row_6 : (N c) := by
    exact witness_row_8.1
  -- chapter_141_line_5: GL tag implication.
  have row_5 : (add n c y) := by
    apply row_15
    exact row_11
    exact row_7
    exact row_10
    exact row_14
  -- chapter_141_line_4: GL tag expansion for integration.
  have row_4 : ((gl_preorder N add n y) ↔ (¬ (∀ (d : α), ((N d) → (¬ (add n d y)))))) := by
    exact Iff.rfl
  -- chapter_141_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : α), ((N cr3_1) → ((add n cr3_1 y) → (gl_preorder N add n y)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_141_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication39 N n y add) := by
    simpa only [gl_implication39] using row_3_rule
  -- chapter_141_line_2: GL tag expansion.
  have row_2 : (∀ (b : α), ((N b) → ((add n b y) → (gl_preorder N add n y)))) := by
    simpa only [gl_implication39] using (row_3)
  -- chapter_141_line_1: GL tag implication.
  have row_1 : (gl_preorder N add n y) := by
    apply row_2
    exact row_6
    exact row_5
  exact row_1

theorem gauss_source_084
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (f : GLBinaryRelation α) (X : GLSet α), ((gl_fXY f X N) → (∀ (m : α), ((gl_interval N add zero m X) → (gl_sequence N add zero m f))))) := by
  intro f
  intro X
  intro premise_1
  intro m
  intro premise_2
  -- chapter_146_line_6: GL tag task formulation.
  have row_6 : (gl_fXY f X N) := by
    exact premise_1
  -- chapter_146_line_5: GL tag task formulation.
  have row_5 : (gl_interval N add zero m X) := by
    exact premise_2
  -- chapter_146_line_4: GL tag expansion for integration.
  have row_4 : ((gl_sequence N add zero m f) ↔ (¬ (∀ (L : GLSet α), ((gl_interval N add zero m L) → (¬ (gl_fXY f L N)))))) := by
    exact Iff.rfl
  -- chapter_146_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : GLSet α), ((gl_interval N add zero m cr3_1) → ((gl_fXY f cr3_1 N) → (gl_sequence N add zero m f)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_146_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication47 N add zero m f) := by
    simpa only [gl_implication47] using row_3_rule
  -- chapter_146_line_2: GL tag expansion.
  have row_2 : (∀ (M : GLSet α), ((gl_interval N add zero m M) → ((gl_fXY f M N) → (gl_sequence N add zero m f)))) := by
    simpa only [gl_implication47] using (row_3)
  -- chapter_146_line_1: GL tag implication.
  have row_1 : (gl_sequence N add zero m f) := by
    apply row_2
    exact row_5
    exact row_6
  exact row_1

theorem gauss_source_085
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (m : α) (M : GLSet α), ((gl_interval N add zero m M) → (∀ (f : GLBinaryRelation α), ((gl_sequence N add zero m f) → (gl_fXY f M N))))) := by
  intro m
  intro M
  intro premise_1
  intro f
  intro premise_2
  -- chapter_147_line_52: GL tag task formulation.
  have row_52 : (gl_interval N add zero m M) := by
    exact premise_1
  -- chapter_147_line_51: GL tag task formulation.
  have row_51 : (gl_sequence N add zero m f) := by
    exact premise_2
  -- chapter_147_line_50: GL tag expansion.
  have row_50 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_fXY f X N))))) := by
    simpa only [gl_sequence] using (row_51)
  have exists_row_50 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_fXY f X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_50
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_50⟩ := exists_row_50
  -- chapter_147_line_49: GL tag disintegration.
  have row_49 : (gl_fXY f X N) := by
    exact witness_row_50.2
  -- chapter_147_line_48: GL tag expansion.
  have row_48 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_49)
  -- chapter_147_line_47: GL tag disintegration.
  have row_47 : (gl_implication7 X f) := by
    exact row_48.2
  -- chapter_147_line_46: GL tag expansion.
  have row_46 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_47)
  -- chapter_147_line_45: GL tag disintegration.
  have row_45 : (gl_implication0 f X) := by
    exact row_48.1.1.1
  -- chapter_147_line_44: GL tag expansion.
  have row_44 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_45)
  -- chapter_147_line_43: GL tag disintegration.
  have row_43 : (gl_implication6 X N f) := by
    exact row_48.1.2
  -- chapter_147_line_42: GL tag expansion.
  have row_42 : (∀ («x̃» : α), ((X «x̃») → (gl_existence0 N «x̃» f))) := by
    simpa only [gl_implication6] using (row_43)
  -- chapter_147_line_41: GL tag disintegration.
  have row_41 : (gl_interval N add zero m X) := by
    exact witness_row_50.1
  -- chapter_147_line_40: GL tag expansion.
  have row_40 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_41)
  -- chapter_147_line_39: GL tag disintegration.
  have row_39 : (gl_implication43 N add zero m X) := by
    exact row_40.1.1.2
  -- chapter_147_line_38: GL tag expansion.
  have row_38 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» m) → (X «m̃»)))) := by
    simpa only [gl_implication43] using (row_39)
  -- chapter_147_line_37: GL tag disintegration.
  have row_37 : (gl_implication42 X N add m) := by
    exact row_40.1.1.1.2
  -- chapter_147_line_36: GL tag expansion.
  have row_36 : (∀ («ñ» : α), ((X «ñ») → (gl_preorder N add «ñ» m))) := by
    simpa only [gl_implication42] using (row_37)
  -- chapter_147_line_35: GL tag disintegration.
  have row_35 : (gl_implication41 X N add zero) := by
    exact row_40.1.1.1.1
  -- chapter_147_line_34: GL tag expansion.
  have row_34 : (∀ («m̃» : α), ((X «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_35)
  -- chapter_147_line_33: GL tag disintegration.
  have row_33 : (gl_implication1 f N) := by
    exact row_48.1.1.2
  -- chapter_147_line_32: GL tag implication composition.
  have row_32 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» m) → (gl_existence0 N «m̃» f)))) := by
    have composition_source_1 := row_38
    have composition_source_2 := row_42
    intro composition_argument_1
    intro composition_premise_0
    intro composition_premise_1
    exact composition_source_2 composition_argument_1 (composition_source_1 composition_argument_1 composition_premise_0 composition_premise_1)
  -- chapter_147_line_31: GL tag expansion.
  have row_31 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add m)) ∧ (gl_implication43 N add zero m M)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_52)
  -- chapter_147_line_30: GL tag disintegration.
  have row_30 : (gl_implication42 M N add m) := by
    exact row_31.1.1.1.2
  -- chapter_147_line_29: GL tag expansion.
  have row_29 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» m))) := by
    simpa only [gl_implication42] using (row_30)
  -- chapter_147_line_28: GL tag disintegration.
  have row_28 : (gl_implication41 M N add zero) := by
    exact row_31.1.1.1.1
  -- chapter_147_line_27: GL tag expansion.
  have row_27 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_28)
  -- chapter_147_line_26: GL tag disintegration.
  have row_26 : (gl_implication43 N add zero m M) := by
    exact row_31.1.1.2
  -- chapter_147_line_25: GL tag expansion.
  have row_25 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» m) → (M «m̃»)))) := by
    simpa only [gl_implication43] using (row_26)
  -- chapter_147_line_24: GL tag expansion for integration.
  have row_24 : ((gl_implication0 f M) ↔ (∀ (x : α) (y₁ : α), ((f x y₁) → (M x)))) := by
    exact Iff.rfl
  -- chapter_147_line_23: GL tag premise element.
  have row_23 : (∀ (x : α) (y₁ : α), ((f x y₁) → (f x y₁))) := by
    intro x
    intro y₁
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_147_line_22: GL tag implication.
  have row_22 : (∀ (x : α) (y₁ : α), ((f x y₁) → (X x))) := by
    intro x
    intro y₁
    intro scope_premise_1
    have scoped_fact_2 := row_23 x y₁ scope_premise_1
    apply row_44
    exact scoped_fact_2
  -- chapter_147_line_21: GL tag implication.
  have row_21 : (∀ (x : α) (y₁ : α), ((f x y₁) → (gl_preorder N add x m))) := by
    intro x
    intro y₁
    intro scope_premise_1
    have scoped_fact_2 := row_22 x y₁ scope_premise_1
    apply row_36
    exact scoped_fact_2
  -- chapter_147_line_20: GL tag implication.
  have row_20 : (∀ (x : α) (y₁ : α), ((f x y₁) → (gl_preorder N add zero x))) := by
    intro x
    intro y₁
    intro scope_premise_1
    have scoped_fact_2 := row_22 x y₁ scope_premise_1
    apply row_34
    exact scoped_fact_2
  -- chapter_147_line_19: GL tag implication.
  have row_19 : (∀ (x : α) (y₁ : α), ((f x y₁) → (M x))) := by
    intro x
    intro y₁
    intro scope_premise_1
    have scoped_fact_2 := row_20 x y₁ scope_premise_1
    have scoped_fact_3 := row_21 x y₁ scope_premise_1
    apply row_25
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_147_line_18: GL tag expansion for integration.
  have row_18 : ((gl_implication6 M N f) ↔ (∀ (t : α), ((M t) → (gl_existence0 N t f)))) := by
    exact Iff.rfl
  -- chapter_147_line_17: GL tag premise element.
  have row_17 : (∀ (t : α), ((M t) → (M t))) := by
    intro t
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_147_line_16: GL tag implication.
  have row_16 : (∀ (t : α), ((M t) → (gl_preorder N add t m))) := by
    intro t
    intro scope_premise_1
    have scoped_fact_2 := row_17 t scope_premise_1
    apply row_29
    exact scoped_fact_2
  -- chapter_147_line_15: GL tag implication.
  have row_15 : (∀ (t : α), ((M t) → (gl_preorder N add zero t))) := by
    intro t
    intro scope_premise_1
    have scoped_fact_2 := row_17 t scope_premise_1
    apply row_27
    exact scoped_fact_2
  -- chapter_147_line_14: GL tag implication.
  have row_14 : (∀ (t : α), ((M t) → (gl_existence0 N t f))) := by
    intro t
    intro scope_premise_1
    have scoped_fact_2 := row_15 t scope_premise_1
    have scoped_fact_3 := row_16 t scope_premise_1
    apply row_32
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_147_line_13: GL tag expansion for integration.
  have row_13 : ((gl_implication7 M f) ↔ (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (y = z)))))))) := by
    exact Iff.rfl
  -- chapter_147_line_12: GL tag premise element.
  have row_12 : (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (M u))))))) := by
    intro u
    intro scope_premise_1
    intro y
    intro scope_premise_2
    intro z
    intro scope_premise_3
    exact scope_premise_1
  -- chapter_147_line_11: GL tag premise element.
  have row_11 : (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (f u y))))))) := by
    intro u
    intro scope_premise_1
    intro y
    intro scope_premise_2
    intro z
    intro scope_premise_3
    exact scope_premise_2
  -- chapter_147_line_10: GL tag implication.
  have row_10 : (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (X u))))))) := by
    intro u
    intro scope_premise_1
    intro y
    intro scope_premise_2
    intro z
    intro scope_premise_3
    have scoped_fact_2 := row_11 u scope_premise_1 y scope_premise_2 z scope_premise_3
    apply row_44
    exact scoped_fact_2
  -- chapter_147_line_9: GL tag premise element.
  have row_9 : (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (f u z))))))) := by
    intro u
    intro scope_premise_1
    intro y
    intro scope_premise_2
    intro z
    intro scope_premise_3
    exact scope_premise_3
  -- chapter_147_line_8: GL tag implication.
  have row_8 : (∀ (u : α), ((M u) → (∀ (y : α), ((f u y) → (∀ (z : α), ((f u z) → (y = z))))))) := by
    intro u
    intro scope_premise_1
    intro y
    intro scope_premise_2
    intro z
    intro scope_premise_3
    have scoped_fact_2 := row_10 u scope_premise_1 y scope_premise_2 z scope_premise_3
    have scoped_fact_3 := row_11 u scope_premise_1 y scope_premise_2 z scope_premise_3
    have scoped_fact_4 := row_9 u scope_premise_1 y scope_premise_2 z scope_premise_3
    apply row_46
    exact scoped_fact_2
    exact scoped_fact_3
    exact scoped_fact_4
  -- chapter_147_line_7: GL tag expansion for integration.
  have row_7 : ((gl_fXY f M N) ↔ ((((gl_implication0 f M) ∧ (gl_implication1 f N)) ∧ (gl_implication6 M N f)) ∧ (gl_implication7 M f))) := by
    exact Iff.rfl
  -- chapter_147_line_6_rule: GL tag reformulation for integration and.
  have row_6_rule : ((gl_implication0 f M) → ((gl_implication1 f N) → ((gl_implication6 M N f) → ((gl_implication7 M f) → (gl_fXY f M N))))) := by
    intro integration_premise_1
    intro integration_premise_2
    intro integration_premise_3
    intro integration_premise_4
    simp only [gl_fXY]
    exact ⟨⟨⟨integration_premise_1, integration_premise_2⟩, integration_premise_3⟩, integration_premise_4⟩
  -- chapter_147_line_6: GL tag reformulation for integration and.
  have row_6 : (gl_implication8 f M N) := by
    simpa only [gl_implication8] using row_6_rule
  -- chapter_147_line_5: GL tag expansion.
  have row_5 : ((gl_implication0 f M) → ((gl_implication1 f N) → ((gl_implication6 M N f) → ((gl_implication7 M f) → (gl_fXY f M N))))) := by
    simpa only [gl_implication8] using (row_6)
  -- chapter_147_line_4: GL tag validity name.
  have row_4 : (gl_implication6 M N f) := by
    simpa only [gl_implication6] using (row_14)
  -- chapter_147_line_3: GL tag validity name.
  have row_3 : (gl_implication7 M f) := by
    simpa only [gl_implication7] using (row_8)
  -- chapter_147_line_2: GL tag validity name.
  have row_2 : (gl_implication0 f M) := by
    simpa only [gl_implication0] using (row_19)
  -- chapter_147_line_1: GL tag implication.
  have row_1 : (gl_fXY f M N) := by
    apply row_5
    exact row_2
    exact row_33
    exact row_4
    exact row_3
  exact row_1

theorem gauss_source_106
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
  -- chapter_172_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_172_line_9: GL tag expansion.
  have row_9 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_10)
  -- chapter_172_line_8: GL tag disintegration.
  have row_8 : (succ zero one) := by
    exact row_9.1.1.2
  -- chapter_172_line_7: GL tag disintegration.
  have row_7 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1.1.1
  -- chapter_172_line_6: GL tag task formulation.
  have row_6 : (add a b c) := by
    exact premise_1
  -- chapter_172_line_5: GL tag expansion for integration.
  have row_5 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_172_line_4_rule: GL tag reformulation for integration and.
  have row_4_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_172_line_4: GL tag reformulation for integration and.
  have row_4 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_4_rule
  -- chapter_172_line_3: GL tag expansion.
  have row_3 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_4)
  -- chapter_172_line_2: GL tag implication.
  have row_2 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_3
    exact row_7
    exact row_8
  have rule_row_1 := peano_source_027 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_172_line_1: GL tag implication.
  have row_1 : (add b a c) := by
    apply rule_row_1
    exact row_6
  exact row_1

private theorem gauss_source_077_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
  -- chapter_137_line_10: GL tag task formulation.
  have row_10 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_137_line_9: GL tag expansion.
  have row_9 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_10)
  -- chapter_137_line_8: GL tag disintegration.
  have row_8 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_9.1.1.1
  -- chapter_137_line_7: GL tag expansion.
  have row_7 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_8)
  -- chapter_137_line_6: GL tag disintegration.
  have row_6 : (gl_fXY succ N N) := by
    exact row_7.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_137_line_5: GL tag expansion.
  have row_5 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_6)
  -- chapter_137_line_4: GL tag disintegration.
  have row_4 : (gl_implication0 succ N) := by
    exact row_5.1.1.1
  -- chapter_137_line_3: GL tag expansion.
  have row_3 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_4)
  -- chapter_137_line_2: GL tag task formulation.
  have row_2 : (succ x y) := by
    exact assumption_2
  -- chapter_137_line_1: GL tag implication.
  have row_1 : (N x) := by
    apply row_3
    exact row_2
  exact row_1

private theorem gauss_source_077_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    (f : GLBinaryRelation α)
    (g : GLBinaryRelation α)
    (x : α)
    (y : α)
    (assumption_49 : (succ x y))
    (assumption_48 : (gl_limitSequence N add x f g))
    (assumption_47 : (gl_sequence N add zero y g))
    (assumption_46 : (x = zero))
    : (gl_sequence N add zero x f) := by
  -- chapter_138_line_69: GL tag task formulation.
  have row_69 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_138_line_68: GL tag expansion.
  have row_68 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_69)
  -- chapter_138_line_67: GL tag disintegration.
  have row_67 : (succ zero one) := by
    exact row_68.1.1.2
  -- chapter_138_line_66: GL tag disintegration.
  have row_66 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_68.1.1.1
  -- chapter_138_line_65: GL tag expansion.
  have row_65 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_66)
  -- chapter_138_line_64: GL tag disintegration.
  have row_64 : (gl_fXYZ add N N N) := by
    exact row_65.1.1.1.1.1.1.1.1.1.2
  -- chapter_138_line_63: GL tag expansion.
  have row_63 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_64)
  -- chapter_138_line_62: GL tag disintegration.
  have row_62 : (gl_implication13 add N) := by
    exact row_63.1.1.2
  -- chapter_138_line_61: GL tag expansion.
  have row_61 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «c̃»))) := by
    simpa only [gl_implication13] using (row_62)
  -- chapter_138_line_60: GL tag disintegration.
  have row_60 : (gl_implication12 add N) := by
    exact row_63.1.1.1.2
  -- chapter_138_line_59: GL tag expansion.
  have row_59 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «b̃»))) := by
    simpa only [gl_implication12] using (row_60)
  -- chapter_138_line_58: GL tag disintegration.
  have row_58 : (gl_implication11 add N) := by
    exact row_63.1.1.1.1
  -- chapter_138_line_57: GL tag expansion.
  have row_57 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (N «ã»))) := by
    simpa only [gl_implication11] using (row_58)
  -- chapter_138_line_56: GL tag disintegration.
  have row_56 : (N zero) := by
    exact row_65.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_138_line_55: GL tag disintegration.
  have row_55 : (gl_fXY succ N N) := by
    exact row_65.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_138_line_54: GL tag expansion.
  have row_54 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_55)
  -- chapter_138_line_53: GL tag disintegration.
  have row_53 : (gl_implication7 N succ) := by
    exact row_54.2
  -- chapter_138_line_52: GL tag expansion.
  have row_52 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_53)
  -- chapter_138_line_51: GL tag disintegration.
  have row_51 : (gl_implication9 N zero succ) := by
    exact row_65.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_138_line_50: GL tag expansion.
  have row_50 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_51)
  -- chapter_138_line_49: GL tag task formulation.
  have row_49 : (succ x y) := by
    exact assumption_49
  -- chapter_138_line_48: GL tag task formulation.
  have row_48 : (gl_limitSequence N add x f g) := by
    exact assumption_48
  -- chapter_138_line_47: GL tag task formulation.
  have row_47 : (gl_sequence N add zero y g) := by
    exact assumption_47
  -- chapter_138_line_46: GL tag recursion.
  have row_46 : (x = zero) := by
    exact assumption_46
  -- chapter_138_line_45: GL tag expansion.
  have row_45 : (((gl_implication74 g N add x) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add x f g)) := by
    simpa only [gl_limitSequence] using (row_48)
  -- chapter_138_line_44: GL tag disintegration.
  have row_44 : (gl_implication74 g N add x) := by
    exact row_45.1.1
  -- chapter_138_line_43: GL tag equality1.
  have row_43 : (gl_implication74 g N add zero) := by
    have equality_source := row_44
    have equality_step_1 := row_46
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_138_line_42: GL tag expansion.
  have row_42 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero y X) → (¬ (gl_fXY g X N))))) := by
    simpa only [gl_sequence] using (row_47)
  have exists_row_42 : ∃ (X : GLSet α), ((gl_interval N add zero y X) ∧ (gl_fXY g X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_42
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_42⟩ := exists_row_42
  -- chapter_138_line_41: GL tag disintegration.
  have row_41 : (gl_fXY g X N) := by
    exact witness_row_42.2
  -- chapter_138_line_40: GL tag expansion.
  have row_40 : ((((gl_implication0 g X) ∧ (gl_implication1 g N)) ∧ (gl_implication6 X N g)) ∧ (gl_implication7 X g)) := by
    simpa only [gl_fXY] using (row_41)
  -- chapter_138_line_39: GL tag disintegration.
  have row_39 : (gl_implication6 X N g) := by
    exact row_40.1.2
  -- chapter_138_line_38: GL tag expansion.
  have row_38 : (∀ («x̃» : α), ((X «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_39)
  -- chapter_138_line_37: GL tag disintegration.
  have row_37 : (gl_interval N add zero y X) := by
    exact witness_row_42.1
  -- chapter_138_line_36: GL tag expansion.
  have row_36 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add y)) ∧ (gl_implication43 N add zero y X)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_37)
  -- chapter_138_line_35: GL tag disintegration.
  have row_35 : (N y) := by
    exact row_36.2
  -- chapter_138_line_34: GL tag theorem.
  have row_34 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_138_line_33: GL tag implication.
  have row_33 : (X y) := by
    apply row_34
    exact row_37
  -- chapter_138_line_32: GL tag implication.
  have row_32 : (gl_existence0 N y g) := by
    apply row_38
    exact row_33
  -- chapter_138_line_31: GL tag implication.
  have row_31 : (¬ (succ y zero)) := by
    apply row_50
    exact row_35
  -- chapter_138_line_30: GL tag equality1.
  have row_30 : (succ zero y) := by
    have equality_source := row_49
    have equality_step_1 := row_46
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_138_line_29: GL tag implication.
  have row_29 : (y = one) := by
    apply row_52
    exact row_56
    exact row_30
    exact row_67
  -- chapter_138_line_28: GL tag equality1.
  have row_28 : (gl_existence0 N one g) := by
    have equality_source := row_32
    have equality_step_1 := row_29
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize one = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_138_line_27: GL tag expansion.
  have row_27 : (¬ (∀ (z : α), ((N z) → (¬ (g one z))))) := by
    simpa only [gl_existence0] using (row_28)
  have exists_row_27 : ∃ (z : α), ((N z) ∧ (g one z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_27
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_27⟩ := exists_row_27
  -- chapter_138_line_26: GL tag disintegration.
  have row_26 : (g one z) := by
    exact witness_row_27.2
  -- chapter_138_line_25: GL tag expansion.
  have row_25 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (gl_preorder N add «x̃» zero))) := by
    simpa only [gl_implication74] using (row_43)
  -- chapter_138_line_24: GL tag implication.
  have row_24 : (gl_preorder N add one zero) := by
    apply row_25
    exact row_26
  -- chapter_138_line_23: GL tag implication.
  have row_23 : (one = y) := by
    apply row_52
    exact row_56
    exact row_67
    exact row_30
  -- chapter_138_line_22: GL tag expansion for integration.
  have row_22 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_138_line_21_rule: GL tag reformulation for integration and.
  have row_21_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_138_line_21: GL tag reformulation for integration and.
  have row_21 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_21_rule
  -- chapter_138_line_20: GL tag expansion.
  have row_20 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_21)
  -- chapter_138_line_19: GL tag implication.
  have row_19 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_20
    exact row_66
    exact row_67
  -- chapter_138_line_18: GL tag implication grouping.
  have row_18 : (∀ («ã» : α) («b̃» : α) («c̃» : α), ((add «ã» «b̃» «c̃») → (gl_and21 «ã» N «b̃» N «c̃» N))) := by
    have auxiliary_source_1 := row_57
    have auxiliary_source_2 := row_59
    have auxiliary_source_3 := row_61
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_argument_3
    intro auxiliary_premise
    exact ⟨⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩, (auxiliary_source_3 auxiliary_argument_1 auxiliary_argument_2 auxiliary_argument_3 auxiliary_premise)⟩
  -- chapter_138_line_17: GL tag expansion for integration.
  have row_17 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_138_line_16_rule: GL tag reformulation for integration >[bound].
  have row_16_rule : (∀ (cr16_1 : α), ((N cr16_1) → ((add x cr16_1 y) → (gl_preorder N add x y)))) := by
    intro cr16_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_17).2
    intro universal_counterexample
    exact universal_counterexample cr16_1 integration_premise_1 integration_premise_2
  -- chapter_138_line_16: GL tag reformulation for integration >[bound].
  have row_16 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_16_rule
  -- chapter_138_line_15: GL tag expansion.
  have row_15 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_16)
  have rule_row_14 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_138_line_14: GL tag implication.
  have row_14 : (add x one y) := by
    apply rule_row_14
    exact row_49
  -- chapter_138_line_13: GL tag implication.
  have row_13 : (gl_and21 x N one N y N) := by
    apply row_18
    exact row_14
  -- chapter_138_line_12: GL tag expansion.
  have row_12 : (((N x) ∧ (N one)) ∧ (N y)) := by
    simpa only [gl_and21] using (row_13)
  -- chapter_138_line_11: GL tag disintegration.
  have row_11 : (N one) := by
    exact row_12.1.2
  -- chapter_138_line_10: GL tag implication.
  have row_10 : (gl_preorder N add x y) := by
    apply row_15
    exact row_11
    exact row_14
  -- chapter_138_line_9: GL tag symmetry of equality.
  have row_9 : (zero = x) := by
    exact Eq.symm row_46
  -- chapter_138_line_8: GL tag equality1.
  have row_8 : (gl_preorder N add y x) := by
    have equality_source := row_24
    have equality_step_1 := row_9
    have equality_step_2 := row_23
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
  have rule_row_7 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_138_line_7: GL tag implication.
  have row_7 : (x = y) := by
    apply rule_row_7
    exact row_10
    exact row_8
  -- chapter_138_line_6: GL tag equality2.
  have row_6 : (zero = y) := by
    exact Eq.trans row_9 row_7
  have rule_row_5 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_138_line_5: GL tag implication.
  have row_5 : (y = x) := by
    apply rule_row_5
    exact row_8
    exact row_10
  -- chapter_138_line_4: GL tag equality2.
  have row_4 : (one = x) := by
    exact Eq.trans row_23 row_5
  -- chapter_138_line_3: GL tag equality2.
  have row_3 : (one = zero) := by
    exact Eq.trans row_4 row_46
  -- chapter_138_line_2: GL tag equality1.
  have row_2 : (succ y zero) := by
    have equality_source := row_67
    have equality_step_1 := row_6
    have equality_step_2 := row_3
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize y = equality_name_2
    generalize one = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_138_line_1: GL tag vacuous truth.
  have row_1 : (gl_sequence N add zero x f) := by
    exact False.elim (row_31 row_2)
  exact row_1

private theorem gauss_source_077_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    (f : GLBinaryRelation α)
    (g : GLBinaryRelation α)
    (previous : α)
    (x : α)
    (y : α)
    (assumption_62 : (succ x y))
    (assumption_61 : (gl_limitSequence N add x f g))
    (assumption_60 : (gl_sequence N add zero y g))
    (assumption_59 : (succ previous x))
    : (gl_sequence N add zero x f) := by
  -- chapter_139_line_90: GL tag task formulation.
  have row_90 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_139_line_89: GL tag expansion.
  have row_89 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_90)
  -- chapter_139_line_88: GL tag disintegration.
  have row_88 : (succ zero one) := by
    exact row_89.1.1.2
  -- chapter_139_line_87: GL tag disintegration.
  have row_87 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_89.1.1.1
  -- chapter_139_line_86: GL tag expansion.
  have row_86 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_87)
  -- chapter_139_line_85: GL tag disintegration.
  have row_85 : (gl_implication23 N succ add) := by
    exact row_86.1.1.1.1.1.1.2
  -- chapter_139_line_84: GL tag expansion.
  have row_84 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_85)
  -- chapter_139_line_83: GL tag disintegration.
  have row_83 : (gl_fXYZ add N N N) := by
    exact row_86.1.1.1.1.1.1.1.1.1.2
  -- chapter_139_line_82: GL tag expansion.
  have row_82 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_83)
  -- chapter_139_line_81: GL tag disintegration.
  have row_81 : (gl_implication18 N N N add) := by
    exact row_82.1.2
  -- chapter_139_line_80: GL tag expansion.
  have row_80 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_81)
  -- chapter_139_line_79: GL tag disintegration.
  have row_79 : (gl_implication21 N zero add) := by
    exact row_86.1.1.1.1.1.1.1.1.2
  -- chapter_139_line_78: GL tag expansion.
  have row_78 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_79)
  -- chapter_139_line_77: GL tag disintegration.
  have row_77 : (gl_implication24 N succ add) := by
    exact row_86.1.1.1.1.1.2
  -- chapter_139_line_76: GL tag expansion.
  have row_76 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_77)
  -- chapter_139_line_75: GL tag disintegration.
  have row_75 : (gl_fXY succ N N) := by
    exact row_86.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_139_line_74: GL tag expansion.
  have row_74 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_75)
  -- chapter_139_line_73: GL tag disintegration.
  have row_73 : (gl_implication1 succ N) := by
    exact row_74.1.1.2
  -- chapter_139_line_72: GL tag expansion.
  have row_72 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_73)
  -- chapter_139_line_71: GL tag disintegration.
  have row_71 : (gl_implication0 succ N) := by
    exact row_74.1.1.1
  -- chapter_139_line_70: GL tag expansion.
  have row_70 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_71)
  -- chapter_139_line_69: GL tag disintegration.
  have row_69 : (gl_implication6 N N succ) := by
    exact row_74.1.2
  -- chapter_139_line_68: GL tag expansion.
  have row_68 : (∀ («x̃» : α), ((N «x̃») → (gl_existence0 N «x̃» succ))) := by
    simpa only [gl_implication6] using (row_69)
  -- chapter_139_line_67: GL tag disintegration.
  have row_67 : (gl_implication7 N succ) := by
    exact row_74.2
  -- chapter_139_line_66: GL tag expansion.
  have row_66 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («z̃» : α), ((succ «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_67)
  -- chapter_139_line_65: GL tag disintegration.
  have row_65 : (N zero) := by
    exact row_86.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_139_line_64: GL tag disintegration.
  have row_64 : (gl_implication9 N zero succ) := by
    exact row_86.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_139_line_63: GL tag expansion.
  have row_63 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_64)
  -- chapter_139_line_62: GL tag task formulation.
  have row_62 : (succ x y) := by
    exact assumption_62
  -- chapter_139_line_61: GL tag task formulation.
  have row_61 : (gl_limitSequence N add x f g) := by
    exact assumption_61
  -- chapter_139_line_60: GL tag task formulation.
  have row_60 : (gl_sequence N add zero y g) := by
    exact assumption_60
  -- chapter_139_line_59: GL tag recursion.
  have row_59 : (succ previous x) := by
    exact assumption_59
  -- chapter_139_line_58: GL tag implication.
  have row_58 : (¬ (succ zero zero)) := by
    apply row_63
    exact row_65
  -- chapter_139_line_57: GL tag implication.
  have row_57 : (gl_existence0 N zero succ) := by
    apply row_68
    exact row_65
  -- chapter_139_line_56: GL tag expansion.
  have row_56 : (¬ (∀ (z : α), ((N z) → (¬ (succ zero z))))) := by
    simpa only [gl_existence0] using (row_57)
  have exists_row_56 : ∃ (z : α), ((N z) ∧ (succ zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_56
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_56⟩ := exists_row_56
  -- chapter_139_line_55: GL tag disintegration.
  have row_55 : (succ zero z) := by
    exact witness_row_56.2
  -- chapter_139_line_54: GL tag implication.
  have row_54 : (one = z) := by
    apply row_66
    exact row_65
    exact row_88
    exact row_55
  -- chapter_139_line_53: GL tag expansion.
  have row_53 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero y X) → (¬ (gl_fXY g X N))))) := by
    simpa only [gl_sequence] using (row_60)
  have exists_row_53 : ∃ (X : GLSet α), ((gl_interval N add zero y X) ∧ (gl_fXY g X N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_53
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_53⟩ := exists_row_53
  -- chapter_139_line_52: GL tag disintegration.
  have row_52 : (gl_interval N add zero y X) := by
    exact witness_row_53.1
  -- chapter_139_line_51: GL tag disintegration.
  have row_51 : (gl_fXY g X N) := by
    exact witness_row_53.2
  -- chapter_139_line_50: GL tag expansion.
  have row_50 : ((((gl_implication0 g X) ∧ (gl_implication1 g N)) ∧ (gl_implication6 X N g)) ∧ (gl_implication7 X g)) := by
    simpa only [gl_fXY] using (row_51)
  -- chapter_139_line_49: GL tag disintegration.
  have row_49 : (gl_implication6 X N g) := by
    exact row_50.1.2
  -- chapter_139_line_48: GL tag expansion.
  have row_48 : (∀ («x̃» : α), ((X «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_49)
  -- chapter_139_line_47: GL tag expansion.
  have row_47 : (((gl_implication74 g N add x) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add x f g)) := by
    simpa only [gl_limitSequence] using (row_61)
  -- chapter_139_line_46: GL tag disintegration.
  have row_46 : (gl_implication74 g N add x) := by
    exact row_47.1.1
  -- chapter_139_line_45: GL tag expansion.
  have row_45 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (gl_preorder N add «x̃» x))) := by
    simpa only [gl_implication74] using (row_46)
  -- chapter_139_line_44: GL tag theorem.
  have row_44 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_139_line_43: GL tag implication.
  have row_43 : (X y) := by
    apply row_44
    exact row_52
  -- chapter_139_line_42: GL tag implication.
  have row_42 : (gl_existence0 N y g) := by
    apply row_48
    exact row_43
  -- chapter_139_line_41: GL tag expansion.
  have row_41 : (¬ (∀ (y₁ : α), ((N y₁) → (¬ (g y y₁))))) := by
    simpa only [gl_existence0] using (row_42)
  have exists_row_41 : ∃ (y₁ : α), ((N y₁) ∧ (g y y₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_41
      intro y₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨y₁, counterexample_premise_0, counterexample_head⟩
  obtain ⟨y₁, witness_row_41⟩ := exists_row_41
  -- chapter_139_line_40: GL tag disintegration.
  have row_40 : (g y y₁) := by
    exact witness_row_41.2
  -- chapter_139_line_39: GL tag implication.
  have row_39 : (gl_preorder N add y x) := by
    apply row_45
    exact row_40
  -- chapter_139_line_38: GL tag expansion for integration.
  have row_38 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_139_line_37_rule: GL tag reformulation for integration and.
  have row_37_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_139_line_37: GL tag reformulation for integration and.
  have row_37 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_37_rule
  -- chapter_139_line_36: GL tag expansion.
  have row_36 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_37)
  -- chapter_139_line_35: GL tag implication.
  have row_35 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_36
    exact row_87
    exact row_88
  -- chapter_139_line_34: GL tag implication grouping.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_70
    have auxiliary_source_2 := row_72
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_139_line_33: GL tag implication.
  have row_33 : (gl_and20 zero N one N) := by
    apply row_34
    exact row_88
  -- chapter_139_line_32: GL tag expansion.
  have row_32 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_33)
  -- chapter_139_line_31: GL tag disintegration.
  have row_31 : (N one) := by
    exact row_32.2
  -- chapter_139_line_30: GL tag expansion for integration.
  have row_30 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_139_line_29_rule: GL tag reformulation for integration >[bound].
  have row_29_rule : (∀ (cr29_1 : α), ((N cr29_1) → ((add x cr29_1 y) → (gl_preorder N add x y)))) := by
    intro cr29_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_30).2
    intro universal_counterexample
    exact universal_counterexample cr29_1 integration_premise_1 integration_premise_2
  -- chapter_139_line_29: GL tag reformulation for integration >[bound].
  have row_29 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_29_rule
  -- chapter_139_line_28: GL tag expansion.
  have row_28 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_29)
  have rule_row_27 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_139_line_27: GL tag implication.
  have row_27 : (add x one y) := by
    apply rule_row_27
    exact row_62
  -- chapter_139_line_26: GL tag implication.
  have row_26 : (gl_preorder N add x y) := by
    apply row_28
    exact row_31
    exact row_27
  have rule_row_25 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_139_line_25: GL tag implication.
  have row_25 : (x = y) := by
    apply rule_row_25
    exact row_26
    exact row_39
  have rule_row_24 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_139_line_24: GL tag implication.
  have row_24 : (y = x) := by
    apply rule_row_24
    exact row_39
    exact row_26
  have rule_row_23 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_139_line_23: GL tag implication.
  have row_23 : (add previous one x) := by
    apply rule_row_23
    exact row_59
  have rule_row_22 := peano_source_048 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_139_line_22: GL tag implication.
  have row_22 : (add one previous x) := by
    apply rule_row_22
    exact row_23
  -- chapter_139_line_21: GL tag implication.
  have row_21 : (N x) := by
    apply row_72
    exact row_59
  -- chapter_139_line_20: GL tag implication.
  have row_20 : (gl_existence1 N x zero add) := by
    apply row_80
    exact row_21
    exact row_65
  -- chapter_139_line_19: GL tag expansion.
  have row_19 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_20)
  have exists_row_19 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_19
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_19⟩ := exists_row_19
  -- chapter_139_line_18: GL tag disintegration.
  have row_18 : (add x zero t) := by
    exact witness_row_19.2
  -- chapter_139_line_17: GL tag implication.
  have row_17 : (x = t) := by
    apply row_78
    exact row_21
    exact row_18
  -- chapter_139_line_16: GL tag implication.
  have row_16 : (N previous) := by
    apply row_70
    exact row_59
  -- chapter_139_line_15: GL tag implication.
  have row_15 : (gl_existence1 N previous zero add) := by
    apply row_80
    exact row_16
    exact row_65
  -- chapter_139_line_14: GL tag expansion.
  have row_14 : (¬ (∀ (u : α), ((N u) → (¬ (add previous zero u))))) := by
    simpa only [gl_existence1] using (row_15)
  have exists_row_14 : ∃ (u : α), ((N u) ∧ (add previous zero u)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_14
      intro u counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u, witness_row_14⟩ := exists_row_14
  -- chapter_139_line_13: GL tag disintegration.
  have row_13 : (add previous zero u) := by
    exact witness_row_14.2
  -- chapter_139_line_12: GL tag disintegration.
  have row_12 : (N u) := by
    exact witness_row_14.1
  -- chapter_139_line_11: GL tag implication.
  have row_11 : (previous = u) := by
    apply row_78
    exact row_16
    exact row_13
  -- chapter_139_line_10: GL tag equality1.
  have row_10 : (add one u t) := by
    have equality_source := row_22
    have equality_step_1 := row_17
    have equality_step_2 := row_11
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize t = equality_name_2
    generalize previous = equality_name_3
    generalize u = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_139_line_9: GL tag implication.
  have row_9 : (succ u x) := by
    apply row_84
    exact row_65
    exact row_88
    exact row_13
    exact row_23
  -- chapter_139_line_8: GL tag equality1.
  have row_8 : (succ t y) := by
    have equality_source := row_62
    have equality_step_1 := row_17
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize t = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_139_line_7: GL tag implication.
  have row_7 : (add one x y) := by
    apply row_76
    exact row_12
    exact row_9
    exact row_10
    exact row_8
  -- chapter_139_line_6: GL tag equality1.
  have row_6 : (add z y x) := by
    have equality_source := row_7
    have equality_step_1 := row_24
    have equality_step_2 := row_54
    have equality_step_3 := row_25
    revert equality_source
    revert equality_step_3
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    generalize one = equality_name_3
    generalize z = equality_name_4
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_step_3
    cases equality_step_3
    intro equality_source
    exact equality_source
  have rule_row_5 := peano_source_059 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_139_line_5: GL tag implication.
  have row_5 : (zero = z) := by
    apply rule_row_5
    exact row_6
    exact row_24
  -- chapter_139_line_4: GL tag symmetry of equality.
  have row_4 : (z = zero) := by
    exact Eq.symm row_5
  -- chapter_139_line_3: GL tag equality2.
  have row_3 : (one = zero) := by
    exact Eq.trans row_54 row_4
  -- chapter_139_line_2: GL tag equality1.
  have row_2 : (succ zero zero) := by
    have equality_source := row_88
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize one = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_139_line_1: GL tag vacuous truth.
  have row_1 : (gl_sequence N add zero x f) := by
    exact False.elim (row_58 row_2)
  exact row_1

theorem gauss_source_077
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add x f g) → ((gl_sequence N add zero y g) → (gl_sequence N add zero x f)))))) := by
  intro x
  intro y
  intro premise_1
  intro f
  intro g
  intro premise_2
  intro premise_3
  have inductionMember : N x := by
    have typingRule := gauss_source_077_induction_typing N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact typingRule x y premise_1
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorGauss, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (y : α), ((succ zero y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add zero f g) → ((gl_sequence N add zero y g) → (gl_sequence N add zero zero f)))))) := by
    intro y
    intro base_premise_1
    intro f
    intro g
    intro base_premise_2
    intro base_premise_3
    have zeroRule := gauss_source_077_check_zero N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact zeroRule f g zero y base_premise_1 base_premise_2 base_premise_3 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (y : α), ((succ induction_n y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add induction_n f g) → ((gl_sequence N add zero y g) → (gl_sequence N add zero induction_n f)))))) → ∀ induction_m, succ induction_n induction_m → (∀ (y : α), ((succ induction_m y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add induction_m f g) → ((gl_sequence N add zero y g) → (gl_sequence N add zero induction_m f)))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro y
    intro step_premise_1
    intro f
    intro g
    intro step_premise_2
    intro step_premise_3
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have stepRule := gauss_source_077_check_induction_condition N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact stepRule f g induction_n induction_m y step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1
  have inductionProperty : (∀ (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add x f g) → ((gl_sequence N add zero y g) → (gl_sequence N add zero x f)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α), ((succ induction_value y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add induction_value f g) → ((gl_sequence N add zero y g) → (gl_sequence N add zero induction_value f)))))))
      x
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y premise_1 f g premise_2 premise_3

theorem gauss_source_078
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (M : GLSet α), ((gl_interval N add zero one M) → (M one))) := by
  intro M
  intro premise_1
  -- chapter_140_line_8: GL tag task formulation.
  have row_8 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_140_line_7: GL tag task formulation.
  have row_7 : (gl_interval N add zero one M) := by
    exact premise_1
  -- chapter_140_line_6: GL tag variable copy.
  have row_6 : (one = one) := by
    rfl
  -- chapter_140_line_5: GL tag equality1.
  have row_5 : (gl_interval N add zero one M) := by
    have equality_source := row_7
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize one = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_140_line_4: GL tag theorem.
  have row_4 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_140_line_3: GL tag implication.
  have row_3 : (M one) := by
    apply row_4
    exact row_5
  -- chapter_140_line_2: GL tag symmetry of equality.
  have row_2 : (one = one) := by
    exact Eq.symm row_6
  -- chapter_140_line_1: GL tag equality1.
  have row_1 : (M one) := by
    have equality_source := row_3
    have equality_step_1 := row_2
    revert equality_source
    revert equality_step_1
    generalize one = equality_name_1
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

theorem gauss_source_080
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M x L) → ((gl_interval N add zero y M) → (gl_interval N add zero x L)))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  apply Classical.byContradiction
  intro reductio
  -- chapter_142_line_39: GL tag task formulation.
  have row_39 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_142_line_38: GL tag expansion.
  have row_38 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_39)
  -- chapter_142_line_37: GL tag disintegration.
  have row_37 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_38.1.1.1
  -- chapter_142_line_36: GL tag expansion.
  have row_36 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_37)
  -- chapter_142_line_35: GL tag disintegration.
  have row_35 : (gl_fXY succ N N) := by
    exact row_36.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_142_line_34: GL tag expansion.
  have row_34 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_35)
  -- chapter_142_line_33: GL tag disintegration.
  have row_33 : (gl_implication0 succ N) := by
    exact row_34.1.1.1
  -- chapter_142_line_32: GL tag expansion.
  have row_32 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_33)
  -- chapter_142_line_31: GL tag disintegration.
  have row_31 : (N zero) := by
    exact row_36.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_142_line_30: GL tag task formulation.
  have row_30 : (succ x y) := by
    exact premise_1
  -- chapter_142_line_29: GL tag task formulation.
  have row_29 : (gl_limitSet N add M x L) := by
    exact premise_2
  -- chapter_142_line_28: GL tag task formulation.
  have row_28 : (gl_interval N add zero y M) := by
    exact premise_3
  -- chapter_142_line_27: GL tag task formulation.
  have row_27 : (¬ (gl_interval N add zero x L)) := by
    exact reductio
  -- chapter_142_line_26: GL tag implication.
  have row_26 : (N x) := by
    apply row_32
    exact row_30
  -- chapter_142_line_25: GL tag expansion.
  have row_25 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add y)) ∧ (gl_implication43 N add zero y M)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_28)
  -- chapter_142_line_24: GL tag disintegration.
  have row_24 : (gl_implication41 M N add zero) := by
    exact row_25.1.1.1.1
  -- chapter_142_line_23: GL tag expansion.
  have row_23 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_24)
  -- chapter_142_line_22: GL tag disintegration.
  have row_22 : (gl_implication43 N add zero y M) := by
    exact row_25.1.1.2
  -- chapter_142_line_21: GL tag expansion.
  have row_21 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» y) → (M «m̃»)))) := by
    simpa only [gl_implication43] using (row_22)
  -- chapter_142_line_20: GL tag expansion.
  have row_20 : (((gl_subset L M) ∧ (gl_implication42 L N add x)) ∧ (gl_implication79 M N add x L)) := by
    simpa only [gl_limitSet] using (row_29)
  -- chapter_142_line_19: GL tag disintegration.
  have row_19 : (gl_subset L M) := by
    exact row_20.1.1
  -- chapter_142_line_18: GL tag expansion.
  have row_18 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_19)
  -- chapter_142_line_17: GL tag disintegration.
  have row_17 : (gl_implication42 L N add x) := by
    exact row_20.1.2
  -- chapter_142_line_16: GL tag disintegration.
  have row_16 : (gl_implication79 M N add x L) := by
    exact row_20.2
  -- chapter_142_line_15: GL tag expansion.
  have row_15 : (∀ («ñ» : α), ((M «ñ») → ((gl_preorder N add «ñ» x) → (L «ñ»)))) := by
    simpa only [gl_implication79] using (row_16)
  -- chapter_142_line_14: GL tag implication composition.
  have row_14 : (∀ («m̃» : α), ((L «m̃») → (gl_preorder N add zero «m̃»))) := by
    have composition_source_1 := row_18
    have composition_source_2 := row_23
    intro composition_argument_1
    intro composition_premise_0
    exact composition_source_2 composition_argument_1 (composition_source_1 composition_argument_1 composition_premise_0)
  -- chapter_142_line_13: GL tag compilation.
  have row_13 : (gl_implication41 L N add zero) := by
    simpa only [gl_implication41] using (row_14)
  -- chapter_142_line_12: GL tag expansion.
  have row_12 : (¬ (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add x)) ∧ (gl_implication43 N add zero x L)) ∧ (N zero)) ∧ (N x))) := by
    simpa only [gl_interval] using (row_27)
  -- chapter_142_line_11: GL tag disintegration.
  have row_11 : ((gl_implication41 L N add zero) → ((gl_implication42 L N add x) → ((N zero) → ((N x) → (¬ (gl_implication43 N add zero x L)))))) := by
    classical
    intro projection_premise_1 projection_premise_2 projection_premise_3 projection_premise_4
    intro projection_counterexample
    exact (row_12) ⟨⟨⟨⟨projection_premise_1, projection_premise_2⟩, projection_counterexample⟩, projection_premise_3⟩, projection_premise_4⟩
  -- chapter_142_line_10: GL tag implication.
  have row_10 : (¬ (gl_implication43 N add zero x L)) := by
    apply row_11
    exact row_13
    exact row_17
    exact row_31
    exact row_26
  -- chapter_142_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (z : α), ((gl_preorder N add zero z) → ((gl_preorder N add z x) → (L z))))) := by
    simpa only [gl_implication43] using (row_10)
  have exists_row_9 : ∃ (z : α), ((gl_preorder N add zero z) ∧ ((gl_preorder N add z x) ∧ (¬ (L z)))) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro z counterexample_premise_0 counterexample_premise_1
      apply Classical.byContradiction
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_premise_1, counterexample_head⟩
  obtain ⟨z, witness_row_9⟩ := exists_row_9
  -- chapter_142_line_8: GL tag disintegration.
  have row_8 : (gl_preorder N add z x) := by
    exact witness_row_9.2.1
  -- chapter_142_line_7: GL tag disintegration.
  have row_7 : (gl_preorder N add zero z) := by
    exact witness_row_9.1
  -- chapter_142_line_6: GL tag disintegration.
  have row_6 : (¬ (L z)) := by
    exact witness_row_9.2.2
  -- chapter_142_line_5: GL tag theorem.
  have row_5 := gauss_source_079 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_142_line_4: GL tag implication.
  have row_4 : (gl_preorder N add z y) := by
    apply row_5
    exact row_30
    exact row_8
  -- chapter_142_line_3: GL tag implication.
  have row_3 : (M z) := by
    apply row_21
    exact row_7
    exact row_4
  -- chapter_142_line_2: GL tag implication.
  have row_2 : (L z) := by
    apply row_15
    exact row_3
    exact row_8
  -- chapter_142_line_1: GL tag contradiction.
  have row_1 : (gl_interval N add zero x L) := by
    exact False.elim (row_6 row_2)
  exact reductio row_1

theorem gauss_source_088
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M x L) → ((gl_interval N add zero x M) → (¬ (gl_interval N add zero y L))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_154_line_74: GL tag task formulation.
  have row_74 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_154_line_73: GL tag expansion.
  have row_73 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_74)
  -- chapter_154_line_72: GL tag disintegration.
  have row_72 : (succ one two) := by
    exact row_73.1.2
  -- chapter_154_line_71: GL tag disintegration.
  have row_71 : (succ zero one) := by
    exact row_73.1.1.2
  -- chapter_154_line_70: GL tag disintegration.
  have row_70 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_73.1.1.1
  -- chapter_154_line_69: GL tag expansion.
  have row_69 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_70)
  -- chapter_154_line_68: GL tag disintegration.
  have row_68 : (gl_implication21 N zero add) := by
    exact row_69.1.1.1.1.1.1.1.1.2
  -- chapter_154_line_67: GL tag expansion.
  have row_67 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_68)
  -- chapter_154_line_66: GL tag disintegration.
  have row_66 : (gl_fXYZ add N N N) := by
    exact row_69.1.1.1.1.1.1.1.1.1.2
  -- chapter_154_line_65: GL tag expansion.
  have row_65 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_66)
  -- chapter_154_line_64: GL tag disintegration.
  have row_64 : (gl_implication19 N N add) := by
    exact row_65.2
  -- chapter_154_line_63: GL tag expansion.
  have row_63 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_64)
  -- chapter_154_line_62: GL tag disintegration.
  have row_62 : (gl_implication18 N N N add) := by
    exact row_65.1.2
  -- chapter_154_line_61: GL tag expansion.
  have row_61 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_62)
  -- chapter_154_line_60: GL tag disintegration.
  have row_60 : (gl_implication23 N succ add) := by
    exact row_69.1.1.1.1.1.1.2
  -- chapter_154_line_59: GL tag expansion.
  have row_59 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_60)
  -- chapter_154_line_58: GL tag disintegration.
  have row_58 : (gl_implication24 N succ add) := by
    exact row_69.1.1.1.1.1.2
  -- chapter_154_line_57: GL tag expansion.
  have row_57 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_58)
  -- chapter_154_line_56: GL tag disintegration.
  have row_56 : (gl_fXY succ N N) := by
    exact row_69.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_154_line_55: GL tag expansion.
  have row_55 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_56)
  -- chapter_154_line_54: GL tag disintegration.
  have row_54 : (gl_implication1 succ N) := by
    exact row_55.1.1.2
  -- chapter_154_line_53: GL tag expansion.
  have row_53 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_54)
  -- chapter_154_line_52: GL tag disintegration.
  have row_52 : (gl_implication0 succ N) := by
    exact row_55.1.1.1
  -- chapter_154_line_51: GL tag expansion.
  have row_51 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_52)
  -- chapter_154_line_50: GL tag disintegration.
  have row_50 : (gl_implication9 N zero succ) := by
    exact row_69.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_154_line_49: GL tag expansion.
  have row_49 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_50)
  -- chapter_154_line_48: GL tag task formulation.
  have row_48 : (succ x y) := by
    exact premise_1
  -- chapter_154_line_47: GL tag task formulation.
  have row_47 : (gl_limitSet N add M x L) := by
    exact premise_2
  -- chapter_154_line_46: GL tag task formulation.
  have row_46 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_154_line_45: GL tag task formulation.
  have row_45 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_154_line_44: GL tag implication grouping.
  have row_44 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_51
    have auxiliary_source_2 := row_53
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_154_line_43: GL tag implication.
  have row_43 : (gl_and20 zero N one N) := by
    apply row_44
    exact row_71
  -- chapter_154_line_42: GL tag expansion.
  have row_42 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_43)
  -- chapter_154_line_41: GL tag disintegration.
  have row_41 : (N one) := by
    exact row_42.2
  -- chapter_154_line_40: GL tag implication.
  have row_40 : (¬ (succ one zero)) := by
    apply row_49
    exact row_41
  -- chapter_154_line_39: GL tag expansion.
  have row_39 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_46)
  -- chapter_154_line_38: GL tag disintegration.
  have row_38 : (N x) := by
    exact row_39.2
  -- chapter_154_line_37: GL tag expansion.
  have row_37 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_45)
  -- chapter_154_line_36: GL tag disintegration.
  have row_36 : (N zero) := by
    exact row_37.1.2
  -- chapter_154_line_35: GL tag implication.
  have row_35 : (gl_existence1 N x zero add) := by
    apply row_61
    exact row_38
    exact row_36
  -- chapter_154_line_34: GL tag expansion.
  have row_34 : (((gl_subset L M) ∧ (gl_implication42 L N add x)) ∧ (gl_implication79 M N add x L)) := by
    simpa only [gl_limitSet] using (row_47)
  -- chapter_154_line_33: GL tag disintegration.
  have row_33 : (gl_implication42 L N add x) := by
    exact row_34.1.2
  -- chapter_154_line_32: GL tag expansion.
  have row_32 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_33)
  -- chapter_154_line_31: GL tag theorem.
  have row_31 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_154_line_30: GL tag implication.
  have row_30 : (L y) := by
    apply row_31
    exact row_45
  -- chapter_154_line_29: GL tag implication.
  have row_29 : (gl_preorder N add y x) := by
    apply row_32
    exact row_30
  -- chapter_154_line_28: GL tag expansion.
  have row_28 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_35)
  have exists_row_28 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_28
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_28⟩ := exists_row_28
  -- chapter_154_line_27: GL tag disintegration.
  have row_27 : (add x zero t) := by
    exact witness_row_28.2
  -- chapter_154_line_26: GL tag expansion.
  have row_26 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_35)
  have exists_row_26 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_26
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_26⟩ := exists_row_26
  -- chapter_154_line_25: GL tag disintegration.
  have row_25 : (add x zero z) := by
    exact witness_row_26.2
  -- chapter_154_line_24: GL tag implication.
  have row_24 : (t = z) := by
    apply row_63
    exact row_38
    exact row_36
    exact row_27
    exact row_25
  -- chapter_154_line_23: GL tag implication.
  have row_23 : (x = t) := by
    apply row_67
    exact row_38
    exact row_27
  -- chapter_154_line_22: GL tag equality2.
  have row_22 : (x = z) := by
    exact Eq.trans row_23 row_24
  -- chapter_154_line_21: GL tag expansion for integration.
  have row_21 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_154_line_20_rule: GL tag reformulation for integration and.
  have row_20_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_154_line_20: GL tag reformulation for integration and.
  have row_20 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_20_rule
  -- chapter_154_line_19: GL tag expansion.
  have row_19 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_20)
  -- chapter_154_line_18: GL tag implication.
  have row_18 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_19
    exact row_70
    exact row_71
  have rule_row_17 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_154_line_17: GL tag implication.
  have row_17 : (add x one y) := by
    apply rule_row_17
    exact row_48
  -- chapter_154_line_16: GL tag implication.
  have row_16 : (succ z y) := by
    apply row_59
    exact row_36
    exact row_71
    exact row_25
    exact row_17
  -- chapter_154_line_15: GL tag expansion for integration.
  have row_15 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_154_line_14_rule: GL tag reformulation for integration >[bound].
  have row_14_rule : (∀ (cr14_1 : α), ((N cr14_1) → ((add x cr14_1 y) → (gl_preorder N add x y)))) := by
    intro cr14_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_15).2
    intro universal_counterexample
    exact universal_counterexample cr14_1 integration_premise_1 integration_premise_2
  -- chapter_154_line_14: GL tag reformulation for integration >[bound].
  have row_14 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_14_rule
  -- chapter_154_line_13: GL tag expansion.
  have row_13 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_14)
  -- chapter_154_line_12: GL tag implication.
  have row_12 : (gl_preorder N add x y) := by
    apply row_13
    exact row_41
    exact row_17
  have rule_row_11 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_154_line_11: GL tag implication.
  have row_11 : (y = x) := by
    apply rule_row_11
    exact row_29
    exact row_12
  -- chapter_154_line_10: GL tag equality1.
  have row_10 : (y = z) := by
    have equality_source := row_11
    have equality_step_1 := row_22
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_154_line_9: GL tag equality1.
  have row_9 : (add x one z) := by
    have equality_source := row_17
    have equality_step_1 := row_10
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_154_line_8: GL tag implication.
  have row_8 : (add x two y) := by
    apply row_57
    exact row_41
    exact row_72
    exact row_9
    exact row_16
  have rule_row_7 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_154_line_7: GL tag implication.
  have row_7 : (x = y) := by
    apply rule_row_7
    exact row_12
    exact row_29
  -- chapter_154_line_6: GL tag equality1.
  have row_6 : (add y two x) := by
    have equality_source := row_8
    have equality_step_1 := row_7
    have equality_step_2 := row_11
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_5 := peano_source_027 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_154_line_5: GL tag implication.
  have row_5 : (add two y x) := by
    apply rule_row_5
    exact row_6
  have rule_row_4 := peano_source_059 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_154_line_4: GL tag implication.
  have row_4 : (zero = two) := by
    apply rule_row_4
    exact row_5
    exact row_11
  -- chapter_154_line_3: GL tag symmetry of equality.
  have row_3 : (two = zero) := by
    exact Eq.symm row_4
  -- chapter_154_line_2: GL tag equality1.
  have row_2 : (succ one zero) := by
    have equality_source := row_72
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize two = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_154_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    exact False.elim (row_40 row_2)
  exact row_1 reductio

theorem gauss_source_093
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero y M) → (¬ (gl_interval N add zero x M)))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro premise_2
  intro reductio
  -- chapter_159_line_71: GL tag task formulation.
  have row_71 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_159_line_70: GL tag expansion.
  have row_70 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_71)
  -- chapter_159_line_69: GL tag disintegration.
  have row_69 : (succ one two) := by
    exact row_70.1.2
  -- chapter_159_line_68: GL tag disintegration.
  have row_68 : (succ zero one) := by
    exact row_70.1.1.2
  -- chapter_159_line_67: GL tag disintegration.
  have row_67 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_70.1.1.1
  -- chapter_159_line_66: GL tag expansion.
  have row_66 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_67)
  -- chapter_159_line_65: GL tag disintegration.
  have row_65 : (gl_implication21 N zero add) := by
    exact row_66.1.1.1.1.1.1.1.1.2
  -- chapter_159_line_64: GL tag expansion.
  have row_64 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_65)
  -- chapter_159_line_63: GL tag disintegration.
  have row_63 : (gl_fXYZ add N N N) := by
    exact row_66.1.1.1.1.1.1.1.1.1.2
  -- chapter_159_line_62: GL tag expansion.
  have row_62 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_63)
  -- chapter_159_line_61: GL tag disintegration.
  have row_61 : (gl_implication18 N N N add) := by
    exact row_62.1.2
  -- chapter_159_line_60: GL tag expansion.
  have row_60 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_61)
  -- chapter_159_line_59: GL tag disintegration.
  have row_59 : (gl_implication23 N succ add) := by
    exact row_66.1.1.1.1.1.1.2
  -- chapter_159_line_58: GL tag expansion.
  have row_58 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_59)
  -- chapter_159_line_57: GL tag disintegration.
  have row_57 : (gl_implication24 N succ add) := by
    exact row_66.1.1.1.1.1.2
  -- chapter_159_line_56: GL tag expansion.
  have row_56 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_57)
  -- chapter_159_line_55: GL tag disintegration.
  have row_55 : (gl_fXY succ N N) := by
    exact row_66.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_159_line_54: GL tag expansion.
  have row_54 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_55)
  -- chapter_159_line_53: GL tag disintegration.
  have row_53 : (gl_implication1 succ N) := by
    exact row_54.1.1.2
  -- chapter_159_line_52: GL tag expansion.
  have row_52 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_53)
  -- chapter_159_line_51: GL tag disintegration.
  have row_51 : (gl_implication0 succ N) := by
    exact row_54.1.1.1
  -- chapter_159_line_50: GL tag expansion.
  have row_50 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_51)
  -- chapter_159_line_49: GL tag disintegration.
  have row_49 : (gl_implication9 N zero succ) := by
    exact row_66.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_159_line_48: GL tag expansion.
  have row_48 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_49)
  -- chapter_159_line_47: GL tag task formulation.
  have row_47 : (succ x y) := by
    exact premise_1
  -- chapter_159_line_46: GL tag task formulation.
  have row_46 : (gl_interval N add zero y M) := by
    exact premise_2
  -- chapter_159_line_45: GL tag task formulation.
  have row_45 : (gl_interval N add zero x M) := by
    exact reductio
  -- chapter_159_line_44: GL tag implication grouping.
  have row_44 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_50
    have auxiliary_source_2 := row_52
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_159_line_43: GL tag implication.
  have row_43 : (gl_and20 zero N one N) := by
    apply row_44
    exact row_68
  -- chapter_159_line_42: GL tag expansion.
  have row_42 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_43)
  -- chapter_159_line_41: GL tag disintegration.
  have row_41 : (N one) := by
    exact row_42.2
  -- chapter_159_line_40: GL tag implication.
  have row_40 : (¬ (succ one zero)) := by
    apply row_48
    exact row_41
  -- chapter_159_line_39: GL tag expansion.
  have row_39 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add y)) ∧ (gl_implication43 N add zero y M)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_46)
  -- chapter_159_line_38: GL tag disintegration.
  have row_38 : (gl_implication42 M N add y) := by
    exact row_39.1.1.1.2
  -- chapter_159_line_37: GL tag expansion.
  have row_37 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» y))) := by
    simpa only [gl_implication42] using (row_38)
  -- chapter_159_line_36: GL tag theorem.
  have row_36 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_159_line_35: GL tag implication.
  have row_35 : (M y) := by
    apply row_36
    exact row_46
  -- chapter_159_line_34: GL tag implication.
  have row_34 : (M x) := by
    apply row_36
    exact row_45
  -- chapter_159_line_33: GL tag expansion.
  have row_33 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_45)
  -- chapter_159_line_32: GL tag disintegration.
  have row_32 : (N zero) := by
    exact row_33.1.2
  -- chapter_159_line_31: GL tag disintegration.
  have row_31 : (N x) := by
    exact row_33.2
  -- chapter_159_line_30: GL tag disintegration.
  have row_30 : (gl_implication41 M N add zero) := by
    exact row_33.1.1.1.1
  -- chapter_159_line_29: GL tag expansion.
  have row_29 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_30)
  -- chapter_159_line_28: GL tag disintegration.
  have row_28 : (gl_implication42 M N add x) := by
    exact row_33.1.1.1.2
  -- chapter_159_line_27: GL tag expansion.
  have row_27 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_28)
  -- chapter_159_line_26: GL tag implication.
  have row_26 : (gl_existence1 N x zero add) := by
    apply row_60
    exact row_31
    exact row_32
  -- chapter_159_line_25: GL tag expansion.
  have row_25 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_26)
  have exists_row_25 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_25
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_25⟩ := exists_row_25
  -- chapter_159_line_24: GL tag disintegration.
  have row_24 : (add x zero z) := by
    exact witness_row_25.2
  -- chapter_159_line_23: GL tag implication.
  have row_23 : (x = z) := by
    apply row_64
    exact row_31
    exact row_24
  -- chapter_159_line_22: GL tag implication grouping.
  have row_22 : (∀ («m̃» : α), ((M «m̃») → (gl_and12 N add zero «m̃» y))) := by
    have auxiliary_source_1 := row_29
    have auxiliary_source_2 := row_37
    intro auxiliary_argument_1
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_premise)⟩
  -- chapter_159_line_21: GL tag implication.
  have row_21 : (gl_and12 N add zero x y) := by
    apply row_22
    exact row_34
  -- chapter_159_line_20: GL tag implication.
  have row_20 : (gl_preorder N add y x) := by
    apply row_27
    exact row_35
  -- chapter_159_line_19: GL tag expansion.
  have row_19 : ((gl_preorder N add zero x) ∧ (gl_preorder N add x y)) := by
    simpa only [gl_and12] using (row_21)
  -- chapter_159_line_18: GL tag disintegration.
  have row_18 : (gl_preorder N add x y) := by
    exact row_19.2
  -- chapter_159_line_17: GL tag expansion for integration.
  have row_17 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_159_line_16_rule: GL tag reformulation for integration and.
  have row_16_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_159_line_16: GL tag reformulation for integration and.
  have row_16 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_16_rule
  -- chapter_159_line_15: GL tag expansion.
  have row_15 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_16)
  -- chapter_159_line_14: GL tag implication.
  have row_14 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_15
    exact row_67
    exact row_68
  have rule_row_13 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_159_line_13: GL tag implication.
  have row_13 : (x = y) := by
    apply rule_row_13
    exact row_18
    exact row_20
  have rule_row_12 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_159_line_12: GL tag implication.
  have row_12 : (y = x) := by
    apply rule_row_12
    exact row_20
    exact row_18
  -- chapter_159_line_11: GL tag equality1.
  have row_11 : (y = z) := by
    have equality_source := row_12
    have equality_step_1 := row_23
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_10 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_159_line_10: GL tag implication.
  have row_10 : (add x one y) := by
    apply rule_row_10
    exact row_47
  -- chapter_159_line_9: GL tag equality1.
  have row_9 : (add x one z) := by
    have equality_source := row_10
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_159_line_8: GL tag implication.
  have row_8 : (succ z y) := by
    apply row_58
    exact row_32
    exact row_68
    exact row_24
    exact row_10
  -- chapter_159_line_7: GL tag implication.
  have row_7 : (add x two y) := by
    apply row_56
    exact row_41
    exact row_69
    exact row_9
    exact row_8
  -- chapter_159_line_6: GL tag equality1.
  have row_6 : (add y two x) := by
    have equality_source := row_7
    have equality_step_1 := row_13
    have equality_step_2 := row_12
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_5 := peano_source_027 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_159_line_5: GL tag implication.
  have row_5 : (add two y x) := by
    apply rule_row_5
    exact row_6
  have rule_row_4 := peano_source_059 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_159_line_4: GL tag implication.
  have row_4 : (zero = two) := by
    apply rule_row_4
    exact row_5
    exact row_12
  -- chapter_159_line_3: GL tag symmetry of equality.
  have row_3 : (two = zero) := by
    exact Eq.symm row_4
  -- chapter_159_line_2: GL tag equality1.
  have row_2 : (succ one zero) := by
    have equality_source := row_69
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize two = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_159_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x M)) := by
    exact False.elim (row_40 row_2)
  exact row_1 reductio

theorem gauss_source_096
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M x L) → ((gl_interval N add zero one M) → (¬ (gl_interval N add zero y L))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_162_line_63: GL tag task formulation.
  have row_63 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_162_line_62: GL tag expansion.
  have row_62 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_63)
  -- chapter_162_line_61: GL tag disintegration.
  have row_61 : (succ zero one) := by
    exact row_62.1.1.2
  -- chapter_162_line_60: GL tag disintegration.
  have row_60 : (succ one two) := by
    exact row_62.1.2
  -- chapter_162_line_59: GL tag disintegration.
  have row_59 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_62.1.1.1
  -- chapter_162_line_58: GL tag expansion.
  have row_58 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_59)
  -- chapter_162_line_57: GL tag disintegration.
  have row_57 : (gl_implication21 N zero add) := by
    exact row_58.1.1.1.1.1.1.1.1.2
  -- chapter_162_line_56: GL tag expansion.
  have row_56 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_57)
  -- chapter_162_line_55: GL tag disintegration.
  have row_55 : (gl_fXY succ N N) := by
    exact row_58.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_162_line_54: GL tag expansion.
  have row_54 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_55)
  -- chapter_162_line_53: GL tag disintegration.
  have row_53 : (gl_implication0 succ N) := by
    exact row_54.1.1.1
  -- chapter_162_line_52: GL tag expansion.
  have row_52 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_53)
  -- chapter_162_line_51: GL tag disintegration.
  have row_51 : (gl_fXYZ add N N N) := by
    exact row_58.1.1.1.1.1.1.1.1.1.2
  -- chapter_162_line_50: GL tag expansion.
  have row_50 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_51)
  -- chapter_162_line_49: GL tag disintegration.
  have row_49 : (gl_implication18 N N N add) := by
    exact row_50.1.2
  -- chapter_162_line_48: GL tag expansion.
  have row_48 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_49)
  -- chapter_162_line_47: GL tag disintegration.
  have row_47 : (gl_implication23 N succ add) := by
    exact row_58.1.1.1.1.1.1.2
  -- chapter_162_line_46: GL tag expansion.
  have row_46 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_47)
  -- chapter_162_line_45: GL tag disintegration.
  have row_45 : (gl_implication24 N succ add) := by
    exact row_58.1.1.1.1.1.2
  -- chapter_162_line_44: GL tag expansion.
  have row_44 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_45)
  -- chapter_162_line_43: GL tag disintegration.
  have row_43 : (gl_implication9 N zero succ) := by
    exact row_58.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_162_line_42: GL tag expansion.
  have row_42 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_43)
  -- chapter_162_line_41: GL tag task formulation.
  have row_41 : (succ x y) := by
    exact premise_1
  -- chapter_162_line_40: GL tag task formulation.
  have row_40 : (gl_limitSet N add M x L) := by
    exact premise_2
  -- chapter_162_line_39: GL tag task formulation.
  have row_39 : (gl_interval N add zero one M) := by
    exact premise_3
  -- chapter_162_line_38: GL tag task formulation.
  have row_38 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_162_line_37: GL tag expansion.
  have row_37 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add one)) ∧ (gl_implication43 N add zero one M)) ∧ (N zero)) ∧ (N one)) := by
    simpa only [gl_interval] using (row_39)
  -- chapter_162_line_36: GL tag disintegration.
  have row_36 : (N one) := by
    exact row_37.2
  -- chapter_162_line_35: GL tag implication.
  have row_35 : (¬ (succ one zero)) := by
    apply row_42
    exact row_36
  -- chapter_162_line_34: GL tag implication.
  have row_34 : (N x) := by
    apply row_52
    exact row_41
  -- chapter_162_line_33: GL tag expansion.
  have row_33 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_38)
  -- chapter_162_line_32: GL tag disintegration.
  have row_32 : (N zero) := by
    exact row_33.1.2
  -- chapter_162_line_31: GL tag implication.
  have row_31 : (gl_existence1 N x zero add) := by
    apply row_48
    exact row_34
    exact row_32
  -- chapter_162_line_30: GL tag expansion.
  have row_30 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_31)
  have exists_row_30 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_30
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_30⟩ := exists_row_30
  -- chapter_162_line_29: GL tag disintegration.
  have row_29 : (add x zero z) := by
    exact witness_row_30.2
  -- chapter_162_line_28: GL tag implication.
  have row_28 : (x = z) := by
    apply row_56
    exact row_34
    exact row_29
  -- chapter_162_line_27: GL tag expansion.
  have row_27 : (((gl_subset L M) ∧ (gl_implication42 L N add x)) ∧ (gl_implication79 M N add x L)) := by
    simpa only [gl_limitSet] using (row_40)
  -- chapter_162_line_26: GL tag disintegration.
  have row_26 : (gl_implication42 L N add x) := by
    exact row_27.1.2
  -- chapter_162_line_25: GL tag expansion.
  have row_25 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_26)
  -- chapter_162_line_24: GL tag theorem.
  have row_24 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_162_line_23: GL tag implication.
  have row_23 : (L y) := by
    apply row_24
    exact row_38
  -- chapter_162_line_22: GL tag implication.
  have row_22 : (gl_preorder N add y x) := by
    apply row_25
    exact row_23
  -- chapter_162_line_21: GL tag expansion for integration.
  have row_21 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_162_line_20_rule: GL tag reformulation for integration and.
  have row_20_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_162_line_20: GL tag reformulation for integration and.
  have row_20 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_20_rule
  -- chapter_162_line_19: GL tag expansion.
  have row_19 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_20)
  -- chapter_162_line_18: GL tag implication.
  have row_18 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_19
    exact row_59
    exact row_61
  have rule_row_17 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_162_line_17: GL tag implication.
  have row_17 : (add x one y) := by
    apply rule_row_17
    exact row_41
  -- chapter_162_line_16: GL tag implication.
  have row_16 : (succ z y) := by
    apply row_46
    exact row_32
    exact row_61
    exact row_29
    exact row_17
  -- chapter_162_line_15: GL tag expansion for integration.
  have row_15 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_162_line_14_rule: GL tag reformulation for integration >[bound].
  have row_14_rule : (∀ (cr14_1 : α), ((N cr14_1) → ((add x cr14_1 y) → (gl_preorder N add x y)))) := by
    intro cr14_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_15).2
    intro universal_counterexample
    exact universal_counterexample cr14_1 integration_premise_1 integration_premise_2
  -- chapter_162_line_14: GL tag reformulation for integration >[bound].
  have row_14 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_14_rule
  -- chapter_162_line_13: GL tag expansion.
  have row_13 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_14)
  -- chapter_162_line_12: GL tag implication.
  have row_12 : (gl_preorder N add x y) := by
    apply row_13
    exact row_36
    exact row_17
  have rule_row_11 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_162_line_11: GL tag implication.
  have row_11 : (x = y) := by
    apply rule_row_11
    exact row_12
    exact row_22
  have rule_row_10 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_162_line_10: GL tag implication.
  have row_10 : (y = x) := by
    apply rule_row_10
    exact row_22
    exact row_12
  -- chapter_162_line_9: GL tag equality1.
  have row_9 : (y = z) := by
    have equality_source := row_10
    have equality_step_1 := row_28
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_162_line_8: GL tag equality1.
  have row_8 : (add x one z) := by
    have equality_source := row_17
    have equality_step_1 := row_9
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_162_line_7: GL tag implication.
  have row_7 : (add x two y) := by
    apply row_44
    exact row_36
    exact row_60
    exact row_8
    exact row_16
  -- chapter_162_line_6: GL tag equality1.
  have row_6 : (add y two x) := by
    have equality_source := row_7
    have equality_step_1 := row_11
    have equality_step_2 := row_10
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_5 := peano_source_027 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_162_line_5: GL tag implication.
  have row_5 : (add two y x) := by
    apply rule_row_5
    exact row_6
  have rule_row_4 := peano_source_059 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_162_line_4: GL tag implication.
  have row_4 : (zero = two) := by
    apply rule_row_4
    exact row_5
    exact row_10
  -- chapter_162_line_3: GL tag symmetry of equality.
  have row_3 : (two = zero) := by
    exact Eq.symm row_4
  -- chapter_162_line_2: GL tag equality1.
  have row_2 : (succ one zero) := by
    have equality_source := row_60
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize two = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_162_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    exact False.elim (row_35 row_2)
  exact row_1 reductio

theorem gauss_source_098
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (¬ (gl_interval N add zero y M)))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro premise_2
  intro reductio
  -- chapter_164_line_84: GL tag task formulation.
  have row_84 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_164_line_83: GL tag expansion.
  have row_83 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_84)
  -- chapter_164_line_82: GL tag disintegration.
  have row_82 : (succ one two) := by
    exact row_83.1.2
  -- chapter_164_line_81: GL tag disintegration.
  have row_81 : (succ zero one) := by
    exact row_83.1.1.2
  -- chapter_164_line_80: GL tag disintegration.
  have row_80 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_83.1.1.1
  -- chapter_164_line_79: GL tag expansion.
  have row_79 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_80)
  -- chapter_164_line_78: GL tag disintegration.
  have row_78 : (gl_implication23 N succ add) := by
    exact row_79.1.1.1.1.1.1.2
  -- chapter_164_line_77: GL tag expansion.
  have row_77 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_78)
  -- chapter_164_line_76: GL tag disintegration.
  have row_76 : (gl_implication24 N succ add) := by
    exact row_79.1.1.1.1.1.2
  -- chapter_164_line_75: GL tag expansion.
  have row_75 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_76)
  -- chapter_164_line_74: GL tag disintegration.
  have row_74 : (gl_fXYZ add N N N) := by
    exact row_79.1.1.1.1.1.1.1.1.1.2
  -- chapter_164_line_73: GL tag expansion.
  have row_73 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_74)
  -- chapter_164_line_72: GL tag disintegration.
  have row_72 : (gl_implication19 N N add) := by
    exact row_73.2
  -- chapter_164_line_71: GL tag expansion.
  have row_71 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_72)
  -- chapter_164_line_70: GL tag disintegration.
  have row_70 : (gl_implication18 N N N add) := by
    exact row_73.1.2
  -- chapter_164_line_69: GL tag expansion.
  have row_69 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_70)
  -- chapter_164_line_68: GL tag disintegration.
  have row_68 : (gl_implication21 N zero add) := by
    exact row_79.1.1.1.1.1.1.1.1.2
  -- chapter_164_line_67: GL tag expansion.
  have row_67 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_68)
  -- chapter_164_line_66: GL tag disintegration.
  have row_66 : (gl_fXY succ N N) := by
    exact row_79.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_164_line_65: GL tag expansion.
  have row_65 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_66)
  -- chapter_164_line_64: GL tag disintegration.
  have row_64 : (gl_implication1 succ N) := by
    exact row_65.1.1.2
  -- chapter_164_line_63: GL tag expansion.
  have row_63 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_64)
  -- chapter_164_line_62: GL tag disintegration.
  have row_62 : (gl_implication0 succ N) := by
    exact row_65.1.1.1
  -- chapter_164_line_61: GL tag expansion.
  have row_61 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_62)
  -- chapter_164_line_60: GL tag disintegration.
  have row_60 : (gl_implication9 N zero succ) := by
    exact row_79.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_164_line_59: GL tag expansion.
  have row_59 : (∀ («x̃» : α), ((N «x̃») → (¬ (succ «x̃» zero)))) := by
    simpa only [gl_implication9] using (row_60)
  -- chapter_164_line_58: GL tag task formulation.
  have row_58 : (succ x y) := by
    exact premise_1
  -- chapter_164_line_57: GL tag task formulation.
  have row_57 : (gl_interval N add zero x M) := by
    exact premise_2
  -- chapter_164_line_56: GL tag task formulation.
  have row_56 : (gl_interval N add zero y M) := by
    exact reductio
  -- chapter_164_line_55: GL tag implication grouping.
  have row_55 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_61
    have auxiliary_source_2 := row_63
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_164_line_54: GL tag implication.
  have row_54 : (gl_and20 zero N one N) := by
    apply row_55
    exact row_81
  -- chapter_164_line_53: GL tag expansion.
  have row_53 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_54)
  -- chapter_164_line_52: GL tag disintegration.
  have row_52 : (N one) := by
    exact row_53.2
  -- chapter_164_line_51: GL tag implication.
  have row_51 : (¬ (succ one zero)) := by
    apply row_59
    exact row_52
  -- chapter_164_line_50: GL tag expansion.
  have row_50 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add y)) ∧ (gl_implication43 N add zero y M)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_56)
  -- chapter_164_line_49: GL tag disintegration.
  have row_49 : (gl_implication42 M N add y) := by
    exact row_50.1.1.1.2
  -- chapter_164_line_48: GL tag expansion.
  have row_48 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» y))) := by
    simpa only [gl_implication42] using (row_49)
  -- chapter_164_line_47: GL tag disintegration.
  have row_47 : (gl_implication41 M N add zero) := by
    exact row_50.1.1.1.1
  -- chapter_164_line_46: GL tag expansion.
  have row_46 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_47)
  -- chapter_164_line_45: GL tag disintegration.
  have row_45 : (N zero) := by
    exact row_50.1.2
  -- chapter_164_line_44: GL tag implication grouping.
  have row_44 : (∀ («m̃» : α), ((M «m̃») → (gl_and12 N add zero «m̃» y))) := by
    have auxiliary_source_1 := row_46
    have auxiliary_source_2 := row_48
    intro auxiliary_argument_1
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_premise)⟩
  -- chapter_164_line_43: GL tag expansion.
  have row_43 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_57)
  -- chapter_164_line_42: GL tag disintegration.
  have row_42 : (N x) := by
    exact row_43.2
  -- chapter_164_line_41: GL tag disintegration.
  have row_41 : (gl_implication42 M N add x) := by
    exact row_43.1.1.1.2
  -- chapter_164_line_40: GL tag expansion.
  have row_40 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_41)
  -- chapter_164_line_39: GL tag implication.
  have row_39 : (gl_existence1 N x zero add) := by
    apply row_69
    exact row_42
    exact row_45
  -- chapter_164_line_38: GL tag expansion for integration.
  have row_38 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_164_line_37_rule: GL tag reformulation for integration and.
  have row_37_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_164_line_37: GL tag reformulation for integration and.
  have row_37 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_37_rule
  -- chapter_164_line_36: GL tag expansion.
  have row_36 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_37)
  -- chapter_164_line_35: GL tag implication.
  have row_35 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_36
    exact row_80
    exact row_81
  have rule_row_34 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_164_line_34: GL tag implication.
  have row_34 : (add x one y) := by
    apply rule_row_34
    exact row_58
  -- chapter_164_line_33: GL tag theorem.
  have row_33 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_164_line_32: GL tag implication.
  have row_32 : (M y) := by
    apply row_33
    exact row_56
  -- chapter_164_line_31: GL tag implication.
  have row_31 : (gl_preorder N add y x) := by
    apply row_40
    exact row_32
  -- chapter_164_line_30: GL tag expansion.
  have row_30 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_39)
  have exists_row_30 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_30
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_30⟩ := exists_row_30
  -- chapter_164_line_29: GL tag disintegration.
  have row_29 : (add x zero z) := by
    exact witness_row_30.2
  -- chapter_164_line_28: GL tag expansion.
  have row_28 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_39)
  have exists_row_28 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_28
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_28⟩ := exists_row_28
  -- chapter_164_line_27: GL tag disintegration.
  have row_27 : (add x zero t) := by
    exact witness_row_28.2
  -- chapter_164_line_26: GL tag implication.
  have row_26 : (succ z y) := by
    apply row_77
    exact row_45
    exact row_81
    exact row_29
    exact row_34
  -- chapter_164_line_25: GL tag implication.
  have row_25 : (t = z) := by
    apply row_71
    exact row_42
    exact row_45
    exact row_27
    exact row_29
  -- chapter_164_line_24: GL tag implication.
  have row_24 : (z = t) := by
    apply row_71
    exact row_42
    exact row_45
    exact row_29
    exact row_27
  -- chapter_164_line_23: GL tag implication.
  have row_23 : (x = t) := by
    apply row_67
    exact row_42
    exact row_27
  -- chapter_164_line_22: GL tag symmetry of equality.
  have row_22 : (t = x) := by
    exact Eq.symm row_23
  -- chapter_164_line_21: GL tag equality2.
  have row_21 : (z = x) := by
    exact Eq.trans row_24 row_22
  -- chapter_164_line_20: GL tag equality2.
  have row_20 : (x = z) := by
    exact Eq.trans row_23 row_25
  -- chapter_164_line_19: GL tag equality1.
  have row_19 : (gl_interval N add zero z M) := by
    have equality_source := row_57
    have equality_step_1 := row_20
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_164_line_18: GL tag implication.
  have row_18 : (M z) := by
    apply row_33
    exact row_19
  -- chapter_164_line_17: GL tag equality1.
  have row_17 : (M x) := by
    have equality_source := row_18
    have equality_step_1 := row_21
    revert equality_source
    revert equality_step_1
    generalize z = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_164_line_16: GL tag implication.
  have row_16 : (gl_and12 N add zero x y) := by
    apply row_44
    exact row_17
  -- chapter_164_line_15: GL tag expansion.
  have row_15 : ((gl_preorder N add zero x) ∧ (gl_preorder N add x y)) := by
    simpa only [gl_and12] using (row_16)
  -- chapter_164_line_14: GL tag disintegration.
  have row_14 : (gl_preorder N add x y) := by
    exact row_15.2
  -- chapter_164_line_13: GL tag equality1.
  have row_13 : (gl_preorder N add z y) := by
    have equality_source := row_14
    have equality_step_1 := row_20
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_164_line_12: GL tag equality1.
  have row_12 : (gl_preorder N add y z) := by
    have equality_source := row_31
    have equality_step_1 := row_20
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_11 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_164_line_11: GL tag implication.
  have row_11 : (y = z) := by
    apply rule_row_11
    exact row_12
    exact row_13
  -- chapter_164_line_10: GL tag equality1.
  have row_10 : (add x one z) := by
    have equality_source := row_34
    have equality_step_1 := row_11
    revert equality_source
    revert equality_step_1
    generalize y = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_164_line_9: GL tag implication.
  have row_9 : (add x two y) := by
    apply row_75
    exact row_52
    exact row_82
    exact row_10
    exact row_26
  have rule_row_8 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_164_line_8: GL tag implication.
  have row_8 : (x = y) := by
    apply rule_row_8
    exact row_14
    exact row_31
  have rule_row_7 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_164_line_7: GL tag implication.
  have row_7 : (y = x) := by
    apply rule_row_7
    exact row_31
    exact row_14
  -- chapter_164_line_6: GL tag equality1.
  have row_6 : (add y two x) := by
    have equality_source := row_9
    have equality_step_1 := row_8
    have equality_step_2 := row_7
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  have rule_row_5 := peano_source_027 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_164_line_5: GL tag implication.
  have row_5 : (add two y x) := by
    apply rule_row_5
    exact row_6
  have rule_row_4 := peano_source_059 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_164_line_4: GL tag implication.
  have row_4 : (zero = two) := by
    apply rule_row_4
    exact row_5
    exact row_7
  -- chapter_164_line_3: GL tag symmetry of equality.
  have row_3 : (two = zero) := by
    exact Eq.symm row_4
  -- chapter_164_line_2: GL tag equality1.
  have row_2 : (succ one zero) := by
    have equality_source := row_82
    have equality_step_1 := row_3
    revert equality_source
    revert equality_step_1
    generalize two = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_164_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y M)) := by
    exact False.elim (row_51 row_2)
  exact row_1 reductio

theorem gauss_source_107
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (n : α) (m : α), ((gl_preorder N add n m) → (∀ (k : α), ((gl_preorder N add m k) → (gl_preorder N add n k))))) := by
  intro n
  intro m
  intro premise_1
  intro k
  intro premise_2
  -- chapter_173_line_32: GL tag task formulation.
  have row_32 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_173_line_31: GL tag expansion.
  have row_31 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_32)
  -- chapter_173_line_30: GL tag disintegration.
  have row_30 : (succ zero one) := by
    exact row_31.1.1.2
  -- chapter_173_line_29: GL tag disintegration.
  have row_29 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_31.1.1.1
  -- chapter_173_line_28: GL tag expansion.
  have row_28 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_29)
  -- chapter_173_line_27: GL tag disintegration.
  have row_27 : (gl_fXYZ add N N N) := by
    exact row_28.1.1.1.1.1.1.1.1.1.2
  -- chapter_173_line_26: GL tag expansion.
  have row_26 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_27)
  -- chapter_173_line_25: GL tag disintegration.
  have row_25 : (gl_implication18 N N N add) := by
    exact row_26.1.2
  -- chapter_173_line_24: GL tag expansion.
  have row_24 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_25)
  -- chapter_173_line_23: GL tag task formulation.
  have row_23 : (gl_preorder N add n m) := by
    exact premise_1
  -- chapter_173_line_22: GL tag task formulation.
  have row_22 : (gl_preorder N add m k) := by
    exact premise_2
  -- chapter_173_line_21: GL tag theorem.
  have row_21 := gauss_source_106 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_173_line_20: GL tag expansion.
  have row_20 : (¬ (∀ (e : α), ((N e) → (¬ (add m e k))))) := by
    simpa only [gl_preorder] using (row_22)
  have exists_row_20 : ∃ (e : α), ((N e) ∧ (add m e k)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_20
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_20⟩ := exists_row_20
  -- chapter_173_line_19: GL tag disintegration.
  have row_19 : (N e) := by
    exact witness_row_20.1
  -- chapter_173_line_18: GL tag disintegration.
  have row_18 : (add m e k) := by
    exact witness_row_20.2
  -- chapter_173_line_17: GL tag expansion.
  have row_17 : (¬ (∀ (a : α), ((N a) → (¬ (add n a m))))) := by
    simpa only [gl_preorder] using (row_23)
  have exists_row_17 : ∃ (a : α), ((N a) ∧ (add n a m)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_17
      intro a counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a, witness_row_17⟩ := exists_row_17
  -- chapter_173_line_16: GL tag disintegration.
  have row_16 : (N a) := by
    exact witness_row_17.1
  -- chapter_173_line_15: GL tag disintegration.
  have row_15 : (add n a m) := by
    exact witness_row_17.2
  -- chapter_173_line_14: GL tag implication.
  have row_14 : (gl_existence1 N e a add) := by
    apply row_24
    exact row_19
    exact row_16
  -- chapter_173_line_13: GL tag expansion for integration.
  have row_13 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_173_line_12_rule: GL tag reformulation for integration and.
  have row_12_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_173_line_12: GL tag reformulation for integration and.
  have row_12 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_12_rule
  -- chapter_173_line_11: GL tag expansion.
  have row_11 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_12)
  -- chapter_173_line_10: GL tag implication.
  have row_10 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_11
    exact row_29
    exact row_30
  -- chapter_173_line_9: GL tag expansion.
  have row_9 : (¬ (∀ (c : α), ((N c) → (¬ (add e a c))))) := by
    simpa only [gl_existence1] using (row_14)
  have exists_row_9 : ∃ (c : α), ((N c) ∧ (add e a c)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_9
      intro c counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨c, counterexample_premise_0, counterexample_head⟩
  obtain ⟨c, witness_row_9⟩ := exists_row_9
  -- chapter_173_line_8: GL tag disintegration.
  have row_8 : (add e a c) := by
    exact witness_row_9.2
  -- chapter_173_line_7: GL tag disintegration.
  have row_7 : (N c) := by
    exact witness_row_9.1
  have rule_row_6 := peano_source_037 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_173_line_6: GL tag implication.
  have row_6 : (add c n k) := by
    apply rule_row_6
    exact row_18
    exact row_15
    exact row_8
  -- chapter_173_line_5: GL tag implication.
  have row_5 : (add n c k) := by
    apply row_21
    exact row_6
  -- chapter_173_line_4: GL tag expansion for integration.
  have row_4 : ((gl_preorder N add n k) ↔ (¬ (∀ (d : α), ((N d) → (¬ (add n d k)))))) := by
    exact Iff.rfl
  -- chapter_173_line_3_rule: GL tag reformulation for integration >[bound].
  have row_3_rule : (∀ (cr3_1 : α), ((N cr3_1) → ((add n cr3_1 k) → (gl_preorder N add n k)))) := by
    intro cr3_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_4).2
    intro universal_counterexample
    exact universal_counterexample cr3_1 integration_premise_1 integration_premise_2
  -- chapter_173_line_3: GL tag reformulation for integration >[bound].
  have row_3 : (gl_implication39 N n k add) := by
    simpa only [gl_implication39] using row_3_rule
  -- chapter_173_line_2: GL tag expansion.
  have row_2 : (∀ (b : α), ((N b) → ((add n b k) → (gl_preorder N add n k)))) := by
    simpa only [gl_implication39] using (row_3)
  -- chapter_173_line_1: GL tag implication.
  have row_1 : (gl_preorder N add n k) := by
    apply row_2
    exact row_7
    exact row_5
  exact row_1

theorem gauss_source_081
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero y M) → (gl_existence7 N add M x zero))))) := by
  have reformulationSource := gauss_source_080 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (x : α), (gl_limitSet N add M x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M x
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_143_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero y M) → (gl_existence7 N add M x zero))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro M
    intro reformulation_premise_2
    simp only [gl_existence7]
    intro no_defined_output
    have defined_output : (gl_limitSet N add M x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x))) := defined_output_totality M x
    have output_result : (gl_interval N add zero x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)) defined_output output_result
  exact row_1

theorem gauss_source_089
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence8 N add M x zero y))))) := by
  have reformulationSource := gauss_source_088 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (x : α), (gl_limitSet N add M x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M x
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_155_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence8 N add M x zero y))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro M
    intro reformulation_premise_2
    simp only [gl_existence8]
    intro no_defined_output
    have defined_output : (gl_limitSet N add M x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x))) := defined_output_totality M x
    have output_result : (¬ (gl_interval N add zero y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)) defined_output output_result
  exact row_1

theorem gauss_source_090
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M y L) → ((gl_interval N add zero y L) → (¬ (gl_interval N add zero x M))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_156_line_46: GL tag task formulation.
  have row_46 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_156_line_45: GL tag expansion.
  have row_45 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_46)
  -- chapter_156_line_44: GL tag disintegration.
  have row_44 : (succ zero one) := by
    exact row_45.1.1.2
  -- chapter_156_line_43: GL tag disintegration.
  have row_43 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_45.1.1.1
  -- chapter_156_line_42: GL tag expansion.
  have row_42 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_43)
  -- chapter_156_line_41: GL tag disintegration.
  have row_41 : (gl_fXY succ N N) := by
    exact row_42.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_156_line_40: GL tag expansion.
  have row_40 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_41)
  -- chapter_156_line_39: GL tag disintegration.
  have row_39 : (gl_implication1 succ N) := by
    exact row_40.1.1.2
  -- chapter_156_line_38: GL tag expansion.
  have row_38 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_39)
  -- chapter_156_line_37: GL tag disintegration.
  have row_37 : (gl_implication0 succ N) := by
    exact row_40.1.1.1
  -- chapter_156_line_36: GL tag expansion.
  have row_36 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_37)
  -- chapter_156_line_35: GL tag task formulation.
  have row_35 : (succ x y) := by
    exact premise_1
  -- chapter_156_line_34: GL tag task formulation.
  have row_34 : (gl_limitSet N add M y L) := by
    exact premise_2
  -- chapter_156_line_33: GL tag task formulation.
  have row_33 : (gl_interval N add zero y L) := by
    exact premise_3
  -- chapter_156_line_32: GL tag task formulation.
  have row_32 : (gl_interval N add zero x M) := by
    exact reductio
  -- chapter_156_line_31: GL tag expansion for integration.
  have row_31 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_156_line_30_rule: GL tag reformulation for integration and.
  have row_30_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_156_line_30: GL tag reformulation for integration and.
  have row_30 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_30_rule
  -- chapter_156_line_29: GL tag expansion.
  have row_29 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_30)
  -- chapter_156_line_28: GL tag implication.
  have row_28 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_29
    exact row_43
    exact row_44
  -- chapter_156_line_27: GL tag implication grouping.
  have row_27 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_36
    have auxiliary_source_2 := row_38
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_156_line_26: GL tag implication.
  have row_26 : (gl_and20 zero N one N) := by
    apply row_27
    exact row_44
  -- chapter_156_line_25: GL tag expansion.
  have row_25 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_26)
  -- chapter_156_line_24: GL tag disintegration.
  have row_24 : (N one) := by
    exact row_25.2
  -- chapter_156_line_23: GL tag expansion for integration.
  have row_23 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_156_line_22_rule: GL tag reformulation for integration >[bound].
  have row_22_rule : (∀ (cr22_1 : α), ((N cr22_1) → ((add x cr22_1 y) → (gl_preorder N add x y)))) := by
    intro cr22_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_23).2
    intro universal_counterexample
    exact universal_counterexample cr22_1 integration_premise_1 integration_premise_2
  -- chapter_156_line_22: GL tag reformulation for integration >[bound].
  have row_22 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_22_rule
  -- chapter_156_line_21: GL tag expansion.
  have row_21 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_22)
  have rule_row_20 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_156_line_20: GL tag implication.
  have row_20 : (add x one y) := by
    apply rule_row_20
    exact row_35
  -- chapter_156_line_19: GL tag implication.
  have row_19 : (gl_preorder N add x y) := by
    apply row_21
    exact row_24
    exact row_20
  -- chapter_156_line_18: GL tag expansion.
  have row_18 : (((gl_subset L M) ∧ (gl_implication42 L N add y)) ∧ (gl_implication79 M N add y L)) := by
    simpa only [gl_limitSet] using (row_34)
  -- chapter_156_line_17: GL tag disintegration.
  have row_17 : (gl_subset L M) := by
    exact row_18.1.1
  -- chapter_156_line_16: GL tag expansion.
  have row_16 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_17)
  -- chapter_156_line_15: GL tag theorem.
  have row_15 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_156_line_14: GL tag implication.
  have row_14 : (L y) := by
    apply row_15
    exact row_33
  -- chapter_156_line_13: GL tag implication.
  have row_13 : (M y) := by
    apply row_16
    exact row_14
  -- chapter_156_line_12: GL tag expansion.
  have row_12 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_32)
  -- chapter_156_line_11: GL tag disintegration.
  have row_11 : (gl_implication42 M N add x) := by
    exact row_12.1.1.1.2
  -- chapter_156_line_10: GL tag expansion.
  have row_10 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_11)
  -- chapter_156_line_9: GL tag implication.
  have row_9 : (gl_preorder N add y x) := by
    apply row_10
    exact row_13
  have rule_row_8 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_156_line_8: GL tag implication.
  have row_8 : (y = x) := by
    apply rule_row_8
    exact row_9
    exact row_19
  have rule_row_7 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_156_line_7: GL tag implication.
  have row_7 : (x = y) := by
    apply rule_row_7
    exact row_19
    exact row_9
  -- chapter_156_line_6: GL tag equality1.
  have row_6 : (succ y x) := by
    have equality_source := row_35
    have equality_step_1 := row_8
    have equality_step_2 := row_7
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_156_line_5: GL tag equality1.
  have row_5 : (gl_interval N add zero y M) := by
    have equality_source := row_32
    have equality_step_1 := row_7
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_156_line_4: GL tag theorem.
  have row_4 := gauss_source_088 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_156_line_3: GL tag implication.
  have row_3 : (¬ (gl_interval N add zero x L)) := by
    apply row_4
    exact row_6
    exact row_34
    exact row_5
  -- chapter_156_line_2: GL tag equality1.
  have row_2 : (¬ (gl_interval N add zero y L)) := by
    have equality_source := row_3
    have equality_step_1 := row_7
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_156_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x M)) := by
    exact False.elim (row_2 row_33)
  exact row_1 reductio

theorem gauss_source_091
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M y L) → ((gl_interval N add zero x M) → (¬ (gl_interval N add zero y L))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_157_line_45: GL tag task formulation.
  have row_45 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_157_line_44: GL tag expansion.
  have row_44 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_45)
  -- chapter_157_line_43: GL tag disintegration.
  have row_43 : (succ zero one) := by
    exact row_44.1.1.2
  -- chapter_157_line_42: GL tag disintegration.
  have row_42 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_44.1.1.1
  -- chapter_157_line_41: GL tag expansion.
  have row_41 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_42)
  -- chapter_157_line_40: GL tag disintegration.
  have row_40 : (gl_fXY succ N N) := by
    exact row_41.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_157_line_39: GL tag expansion.
  have row_39 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_40)
  -- chapter_157_line_38: GL tag disintegration.
  have row_38 : (gl_implication1 succ N) := by
    exact row_39.1.1.2
  -- chapter_157_line_37: GL tag expansion.
  have row_37 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_38)
  -- chapter_157_line_36: GL tag disintegration.
  have row_36 : (gl_implication0 succ N) := by
    exact row_39.1.1.1
  -- chapter_157_line_35: GL tag expansion.
  have row_35 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_36)
  -- chapter_157_line_34: GL tag task formulation.
  have row_34 : (succ x y) := by
    exact premise_1
  -- chapter_157_line_33: GL tag task formulation.
  have row_33 : (gl_limitSet N add M y L) := by
    exact premise_2
  -- chapter_157_line_32: GL tag task formulation.
  have row_32 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_157_line_31: GL tag task formulation.
  have row_31 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_157_line_30: GL tag expansion.
  have row_30 : (((gl_subset L M) ∧ (gl_implication42 L N add y)) ∧ (gl_implication79 M N add y L)) := by
    simpa only [gl_limitSet] using (row_33)
  -- chapter_157_line_29: GL tag disintegration.
  have row_29 : (gl_subset L M) := by
    exact row_30.1.1
  -- chapter_157_line_28: GL tag expansion.
  have row_28 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_29)
  -- chapter_157_line_27: GL tag theorem.
  have row_27 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_157_line_26: GL tag implication.
  have row_26 : (L y) := by
    apply row_27
    exact row_31
  -- chapter_157_line_25: GL tag implication.
  have row_25 : (M y) := by
    apply row_28
    exact row_26
  -- chapter_157_line_24: GL tag expansion.
  have row_24 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_32)
  -- chapter_157_line_23: GL tag disintegration.
  have row_23 : (gl_implication42 M N add x) := by
    exact row_24.1.1.1.2
  -- chapter_157_line_22: GL tag expansion.
  have row_22 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_23)
  -- chapter_157_line_21: GL tag implication.
  have row_21 : (gl_preorder N add y x) := by
    apply row_22
    exact row_25
  -- chapter_157_line_20: GL tag expansion for integration.
  have row_20 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_157_line_19_rule: GL tag reformulation for integration and.
  have row_19_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_157_line_19: GL tag reformulation for integration and.
  have row_19 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_19_rule
  -- chapter_157_line_18: GL tag expansion.
  have row_18 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_19)
  -- chapter_157_line_17: GL tag implication.
  have row_17 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_18
    exact row_42
    exact row_43
  -- chapter_157_line_16: GL tag implication grouping.
  have row_16 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_35
    have auxiliary_source_2 := row_37
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_157_line_15: GL tag implication.
  have row_15 : (gl_and20 zero N one N) := by
    apply row_16
    exact row_43
  -- chapter_157_line_14: GL tag expansion.
  have row_14 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_15)
  -- chapter_157_line_13: GL tag disintegration.
  have row_13 : (N one) := by
    exact row_14.2
  -- chapter_157_line_12: GL tag expansion for integration.
  have row_12 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_157_line_11_rule: GL tag reformulation for integration >[bound].
  have row_11_rule : (∀ (cr11_1 : α), ((N cr11_1) → ((add x cr11_1 y) → (gl_preorder N add x y)))) := by
    intro cr11_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_12).2
    intro universal_counterexample
    exact universal_counterexample cr11_1 integration_premise_1 integration_premise_2
  -- chapter_157_line_11: GL tag reformulation for integration >[bound].
  have row_11 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_11_rule
  -- chapter_157_line_10: GL tag expansion.
  have row_10 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_11)
  have rule_row_9 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_157_line_9: GL tag implication.
  have row_9 : (add x one y) := by
    apply rule_row_9
    exact row_34
  -- chapter_157_line_8: GL tag implication.
  have row_8 : (gl_preorder N add x y) := by
    apply row_10
    exact row_13
    exact row_9
  have rule_row_7 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_157_line_7: GL tag implication.
  have row_7 : (y = x) := by
    apply rule_row_7
    exact row_21
    exact row_8
  have rule_row_6 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_157_line_6: GL tag implication.
  have row_6 : (x = y) := by
    apply rule_row_6
    exact row_8
    exact row_21
  -- chapter_157_line_5: GL tag equality1.
  have row_5 : (succ y x) := by
    have equality_source := row_34
    have equality_step_1 := row_7
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_157_line_4: GL tag equality1.
  have row_4 : (gl_interval N add zero y M) := by
    have equality_source := row_32
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_157_line_3: GL tag theorem.
  have row_3 := gauss_source_088 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_157_line_2: GL tag implication.
  have row_2 : (¬ (gl_interval N add zero x L)) := by
    apply row_3
    exact row_5
    exact row_33
    exact row_4
  -- chapter_157_line_1: GL tag equality1.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    have equality_source := row_2
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1 reductio

theorem gauss_source_094
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M one L) → ((gl_interval N add zero y L) → (¬ (gl_interval N add zero x M))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_160_line_45: GL tag task formulation.
  have row_45 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_160_line_44: GL tag expansion.
  have row_44 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_45)
  -- chapter_160_line_43: GL tag disintegration.
  have row_43 : (succ zero one) := by
    exact row_44.1.1.2
  -- chapter_160_line_42: GL tag disintegration.
  have row_42 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_44.1.1.1
  -- chapter_160_line_41: GL tag expansion.
  have row_41 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_42)
  -- chapter_160_line_40: GL tag disintegration.
  have row_40 : (gl_fXY succ N N) := by
    exact row_41.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_160_line_39: GL tag expansion.
  have row_39 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_40)
  -- chapter_160_line_38: GL tag disintegration.
  have row_38 : (gl_implication1 succ N) := by
    exact row_39.1.1.2
  -- chapter_160_line_37: GL tag expansion.
  have row_37 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_38)
  -- chapter_160_line_36: GL tag disintegration.
  have row_36 : (gl_implication0 succ N) := by
    exact row_39.1.1.1
  -- chapter_160_line_35: GL tag expansion.
  have row_35 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_36)
  -- chapter_160_line_34: GL tag task formulation.
  have row_34 : (succ x y) := by
    exact premise_1
  -- chapter_160_line_33: GL tag task formulation.
  have row_33 : (gl_limitSet N add M one L) := by
    exact premise_2
  -- chapter_160_line_32: GL tag task formulation.
  have row_32 : (gl_interval N add zero y L) := by
    exact premise_3
  -- chapter_160_line_31: GL tag task formulation.
  have row_31 : (gl_interval N add zero x M) := by
    exact reductio
  -- chapter_160_line_30: GL tag expansion.
  have row_30 : (((gl_subset L M) ∧ (gl_implication42 L N add one)) ∧ (gl_implication79 M N add one L)) := by
    simpa only [gl_limitSet] using (row_33)
  -- chapter_160_line_29: GL tag disintegration.
  have row_29 : (gl_subset L M) := by
    exact row_30.1.1
  -- chapter_160_line_28: GL tag expansion.
  have row_28 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_29)
  -- chapter_160_line_27: GL tag theorem.
  have row_27 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_160_line_26: GL tag implication.
  have row_26 : (L y) := by
    apply row_27
    exact row_32
  -- chapter_160_line_25: GL tag implication.
  have row_25 : (M y) := by
    apply row_28
    exact row_26
  -- chapter_160_line_24: GL tag expansion for integration.
  have row_24 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_160_line_23_rule: GL tag reformulation for integration and.
  have row_23_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_160_line_23: GL tag reformulation for integration and.
  have row_23 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_23_rule
  -- chapter_160_line_22: GL tag expansion.
  have row_22 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_23)
  -- chapter_160_line_21: GL tag implication.
  have row_21 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_22
    exact row_42
    exact row_43
  -- chapter_160_line_20: GL tag implication grouping.
  have row_20 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_35
    have auxiliary_source_2 := row_37
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_160_line_19: GL tag implication.
  have row_19 : (gl_and20 zero N one N) := by
    apply row_20
    exact row_43
  -- chapter_160_line_18: GL tag expansion.
  have row_18 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_19)
  -- chapter_160_line_17: GL tag disintegration.
  have row_17 : (N one) := by
    exact row_18.2
  -- chapter_160_line_16: GL tag expansion for integration.
  have row_16 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_160_line_15_rule: GL tag reformulation for integration >[bound].
  have row_15_rule : (∀ (cr15_1 : α), ((N cr15_1) → ((add x cr15_1 y) → (gl_preorder N add x y)))) := by
    intro cr15_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_16).2
    intro universal_counterexample
    exact universal_counterexample cr15_1 integration_premise_1 integration_premise_2
  -- chapter_160_line_15: GL tag reformulation for integration >[bound].
  have row_15 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_15_rule
  -- chapter_160_line_14: GL tag expansion.
  have row_14 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_15)
  have rule_row_13 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_160_line_13: GL tag implication.
  have row_13 : (add x one y) := by
    apply rule_row_13
    exact row_34
  -- chapter_160_line_12: GL tag implication.
  have row_12 : (gl_preorder N add x y) := by
    apply row_14
    exact row_17
    exact row_13
  -- chapter_160_line_11: GL tag expansion.
  have row_11 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_31)
  -- chapter_160_line_10: GL tag disintegration.
  have row_10 : (gl_implication42 M N add x) := by
    exact row_11.1.1.1.2
  -- chapter_160_line_9: GL tag expansion.
  have row_9 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_10)
  -- chapter_160_line_8: GL tag implication.
  have row_8 : (gl_preorder N add y x) := by
    apply row_9
    exact row_25
  have rule_row_7 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_160_line_7: GL tag implication.
  have row_7 : (y = x) := by
    apply rule_row_7
    exact row_8
    exact row_12
  have rule_row_6 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_160_line_6: GL tag implication.
  have row_6 : (x = y) := by
    apply rule_row_6
    exact row_12
    exact row_8
  -- chapter_160_line_5: GL tag equality1.
  have row_5 : (succ y x) := by
    have equality_source := row_34
    have equality_step_1 := row_7
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_160_line_4: GL tag theorem.
  have row_4 := gauss_source_093 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_160_line_3: GL tag implication.
  have row_3 : (¬ (gl_interval N add zero y M)) := by
    apply row_4
    exact row_5
    exact row_31
  -- chapter_160_line_2: GL tag equality1.
  have row_2 : (gl_interval N add zero y M) := by
    have equality_source := row_31
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_160_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x M)) := by
    exact False.elim (row_3 row_2)
  exact row_1 reductio

theorem gauss_source_095
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M two L) → ((gl_interval N add zero y L) → (¬ (gl_interval N add zero x M))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_161_line_45: GL tag task formulation.
  have row_45 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_161_line_44: GL tag expansion.
  have row_44 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_45)
  -- chapter_161_line_43: GL tag disintegration.
  have row_43 : (succ zero one) := by
    exact row_44.1.1.2
  -- chapter_161_line_42: GL tag disintegration.
  have row_42 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_44.1.1.1
  -- chapter_161_line_41: GL tag expansion.
  have row_41 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_42)
  -- chapter_161_line_40: GL tag disintegration.
  have row_40 : (gl_fXY succ N N) := by
    exact row_41.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_161_line_39: GL tag expansion.
  have row_39 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_40)
  -- chapter_161_line_38: GL tag disintegration.
  have row_38 : (gl_implication1 succ N) := by
    exact row_39.1.1.2
  -- chapter_161_line_37: GL tag expansion.
  have row_37 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_38)
  -- chapter_161_line_36: GL tag disintegration.
  have row_36 : (gl_implication0 succ N) := by
    exact row_39.1.1.1
  -- chapter_161_line_35: GL tag expansion.
  have row_35 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_36)
  -- chapter_161_line_34: GL tag task formulation.
  have row_34 : (succ x y) := by
    exact premise_1
  -- chapter_161_line_33: GL tag task formulation.
  have row_33 : (gl_limitSet N add M two L) := by
    exact premise_2
  -- chapter_161_line_32: GL tag task formulation.
  have row_32 : (gl_interval N add zero y L) := by
    exact premise_3
  -- chapter_161_line_31: GL tag task formulation.
  have row_31 : (gl_interval N add zero x M) := by
    exact reductio
  -- chapter_161_line_30: GL tag expansion.
  have row_30 : (((gl_subset L M) ∧ (gl_implication42 L N add two)) ∧ (gl_implication79 M N add two L)) := by
    simpa only [gl_limitSet] using (row_33)
  -- chapter_161_line_29: GL tag disintegration.
  have row_29 : (gl_subset L M) := by
    exact row_30.1.1
  -- chapter_161_line_28: GL tag expansion.
  have row_28 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_29)
  -- chapter_161_line_27: GL tag theorem.
  have row_27 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_161_line_26: GL tag implication.
  have row_26 : (L y) := by
    apply row_27
    exact row_32
  -- chapter_161_line_25: GL tag implication.
  have row_25 : (M y) := by
    apply row_28
    exact row_26
  -- chapter_161_line_24: GL tag expansion for integration.
  have row_24 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_161_line_23_rule: GL tag reformulation for integration and.
  have row_23_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_161_line_23: GL tag reformulation for integration and.
  have row_23 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_23_rule
  -- chapter_161_line_22: GL tag expansion.
  have row_22 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_23)
  -- chapter_161_line_21: GL tag implication.
  have row_21 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_22
    exact row_42
    exact row_43
  -- chapter_161_line_20: GL tag implication grouping.
  have row_20 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_35
    have auxiliary_source_2 := row_37
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_161_line_19: GL tag implication.
  have row_19 : (gl_and20 zero N one N) := by
    apply row_20
    exact row_43
  -- chapter_161_line_18: GL tag expansion.
  have row_18 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_19)
  -- chapter_161_line_17: GL tag disintegration.
  have row_17 : (N one) := by
    exact row_18.2
  -- chapter_161_line_16: GL tag expansion for integration.
  have row_16 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_161_line_15_rule: GL tag reformulation for integration >[bound].
  have row_15_rule : (∀ (cr15_1 : α), ((N cr15_1) → ((add x cr15_1 y) → (gl_preorder N add x y)))) := by
    intro cr15_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_16).2
    intro universal_counterexample
    exact universal_counterexample cr15_1 integration_premise_1 integration_premise_2
  -- chapter_161_line_15: GL tag reformulation for integration >[bound].
  have row_15 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_15_rule
  -- chapter_161_line_14: GL tag expansion.
  have row_14 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_15)
  have rule_row_13 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_161_line_13: GL tag implication.
  have row_13 : (add x one y) := by
    apply rule_row_13
    exact row_34
  -- chapter_161_line_12: GL tag implication.
  have row_12 : (gl_preorder N add x y) := by
    apply row_14
    exact row_17
    exact row_13
  -- chapter_161_line_11: GL tag expansion.
  have row_11 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_31)
  -- chapter_161_line_10: GL tag disintegration.
  have row_10 : (gl_implication42 M N add x) := by
    exact row_11.1.1.1.2
  -- chapter_161_line_9: GL tag expansion.
  have row_9 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_10)
  -- chapter_161_line_8: GL tag implication.
  have row_8 : (gl_preorder N add y x) := by
    apply row_9
    exact row_25
  have rule_row_7 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_161_line_7: GL tag implication.
  have row_7 : (y = x) := by
    apply rule_row_7
    exact row_8
    exact row_12
  have rule_row_6 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_161_line_6: GL tag implication.
  have row_6 : (x = y) := by
    apply rule_row_6
    exact row_12
    exact row_8
  -- chapter_161_line_5: GL tag equality1.
  have row_5 : (succ y x) := by
    have equality_source := row_34
    have equality_step_1 := row_7
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_161_line_4: GL tag theorem.
  have row_4 := gauss_source_093 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_161_line_3: GL tag implication.
  have row_3 : (¬ (gl_interval N add zero y M)) := by
    apply row_4
    exact row_5
    exact row_31
  -- chapter_161_line_2: GL tag equality1.
  have row_2 : (gl_interval N add zero y M) := by
    have equality_source := row_31
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_161_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x M)) := by
    exact False.elim (row_3 row_2)
  exact row_1 reductio

theorem gauss_source_097
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero one M) → (gl_existence8 N add M x zero y))))) := by
  have reformulationSource := gauss_source_096 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (x : α), (gl_limitSet N add M x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M x
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_163_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero one M) → (gl_existence8 N add M x zero y))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro M
    intro reformulation_premise_2
    simp only [gl_existence8]
    intro no_defined_output
    have defined_output : (gl_limitSet N add M x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x))) := defined_output_totality M x
    have output_result : (¬ (gl_interval N add zero y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 x)) defined_output output_result
  exact row_1

theorem gauss_source_099
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M y L) → ((gl_interval N add zero x L) → (¬ (gl_interval N add zero y M))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_165_line_58: GL tag task formulation.
  have row_58 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_165_line_57: GL tag expansion.
  have row_57 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_58)
  -- chapter_165_line_56: GL tag disintegration.
  have row_56 : (succ zero one) := by
    exact row_57.1.1.2
  -- chapter_165_line_55: GL tag disintegration.
  have row_55 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_57.1.1.1
  -- chapter_165_line_54: GL tag expansion.
  have row_54 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_55)
  -- chapter_165_line_53: GL tag disintegration.
  have row_53 : (gl_implication21 N zero add) := by
    exact row_54.1.1.1.1.1.1.1.1.2
  -- chapter_165_line_52: GL tag expansion.
  have row_52 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_53)
  -- chapter_165_line_51: GL tag disintegration.
  have row_51 : (gl_fXYZ add N N N) := by
    exact row_54.1.1.1.1.1.1.1.1.1.2
  -- chapter_165_line_50: GL tag expansion.
  have row_50 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_51)
  -- chapter_165_line_49: GL tag disintegration.
  have row_49 : (gl_implication19 N N add) := by
    exact row_50.2
  -- chapter_165_line_48: GL tag expansion.
  have row_48 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_49)
  -- chapter_165_line_47: GL tag disintegration.
  have row_47 : (gl_implication18 N N N add) := by
    exact row_50.1.2
  -- chapter_165_line_46: GL tag expansion.
  have row_46 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_47)
  -- chapter_165_line_45: GL tag disintegration.
  have row_45 : (gl_implication23 N succ add) := by
    exact row_54.1.1.1.1.1.1.2
  -- chapter_165_line_44: GL tag expansion.
  have row_44 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_45)
  -- chapter_165_line_43: GL tag task formulation.
  have row_43 : (succ x y) := by
    exact premise_1
  -- chapter_165_line_42: GL tag task formulation.
  have row_42 : (gl_limitSet N add M y L) := by
    exact premise_2
  -- chapter_165_line_41: GL tag task formulation.
  have row_41 : (gl_interval N add zero x L) := by
    exact premise_3
  -- chapter_165_line_40: GL tag task formulation.
  have row_40 : (gl_interval N add zero y M) := by
    exact reductio
  -- chapter_165_line_39: GL tag expansion.
  have row_39 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add x)) ∧ (gl_implication43 N add zero x L)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_41)
  -- chapter_165_line_38: GL tag disintegration.
  have row_38 : (N x) := by
    exact row_39.2
  -- chapter_165_line_37: GL tag disintegration.
  have row_37 : (gl_implication41 L N add zero) := by
    exact row_39.1.1.1.1
  -- chapter_165_line_36: GL tag expansion.
  have row_36 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add y)) ∧ (gl_implication43 N add zero y M)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_40)
  -- chapter_165_line_35: GL tag disintegration.
  have row_35 : (N zero) := by
    exact row_36.1.2
  -- chapter_165_line_34: GL tag disintegration.
  have row_34 : (N y) := by
    exact row_36.2
  -- chapter_165_line_33: GL tag disintegration.
  have row_33 : (gl_implication43 N add zero y M) := by
    exact row_36.1.1.2
  -- chapter_165_line_32: GL tag expansion.
  have row_32 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» y) → (M «m̃»)))) := by
    simpa only [gl_implication43] using (row_33)
  -- chapter_165_line_31: GL tag implication.
  have row_31 : (gl_existence1 N x zero add) := by
    apply row_46
    exact row_38
    exact row_35
  -- chapter_165_line_30: GL tag expansion.
  have row_30 : (¬ (∀ (u : α), ((N u) → (¬ (add x zero u))))) := by
    simpa only [gl_existence1] using (row_31)
  have exists_row_30 : ∃ (u : α), ((N u) ∧ (add x zero u)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_30
      intro u counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨u, counterexample_premise_0, counterexample_head⟩
  obtain ⟨u, witness_row_30⟩ := exists_row_30
  -- chapter_165_line_29: GL tag disintegration.
  have row_29 : (add x zero u) := by
    exact witness_row_30.2
  -- chapter_165_line_28: GL tag expansion.
  have row_28 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_31)
  have exists_row_28 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_28
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_28⟩ := exists_row_28
  -- chapter_165_line_27: GL tag disintegration.
  have row_27 : (add x zero t) := by
    exact witness_row_28.2
  -- chapter_165_line_26: GL tag implication.
  have row_26 : (x = u) := by
    apply row_52
    exact row_38
    exact row_29
  -- chapter_165_line_25: GL tag implication.
  have row_25 : (u = t) := by
    apply row_48
    exact row_38
    exact row_35
    exact row_29
    exact row_27
  -- chapter_165_line_24: GL tag equality2.
  have row_24 : (x = t) := by
    exact Eq.trans row_26 row_25
  -- chapter_165_line_23: GL tag equality1.
  have row_23 : (gl_interval N add zero t L) := by
    have equality_source := row_41
    have equality_step_1 := row_24
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize t = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_165_line_22: GL tag expansion for integration.
  have row_22 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_165_line_21_rule: GL tag reformulation for integration and.
  have row_21_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_165_line_21: GL tag reformulation for integration and.
  have row_21 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_21_rule
  -- chapter_165_line_20: GL tag expansion.
  have row_20 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_21)
  -- chapter_165_line_19: GL tag implication.
  have row_19 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_20
    exact row_55
    exact row_56
  have rule_row_18 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_165_line_18: GL tag implication.
  have row_18 : (add x one y) := by
    apply rule_row_18
    exact row_43
  -- chapter_165_line_17: GL tag implication.
  have row_17 : (succ t y) := by
    apply row_44
    exact row_35
    exact row_56
    exact row_27
    exact row_18
  -- chapter_165_line_16: GL tag theorem.
  have row_16 := gauss_source_098 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_165_line_15: GL tag implication.
  have row_15 : (¬ (gl_interval N add zero y L)) := by
    apply row_16
    exact row_17
    exact row_23
  -- chapter_165_line_14: GL tag expansion.
  have row_14 : (¬ (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y))) := by
    simpa only [gl_interval] using (row_15)
  -- chapter_165_line_13: GL tag disintegration.
  have row_13 : ((gl_implication41 L N add zero) → ((gl_implication42 L N add y) → ((N zero) → ((N y) → (¬ (gl_implication43 N add zero y L)))))) := by
    classical
    intro projection_premise_1 projection_premise_2 projection_premise_3 projection_premise_4
    intro projection_counterexample
    exact (row_14) ⟨⟨⟨⟨projection_premise_1, projection_premise_2⟩, projection_counterexample⟩, projection_premise_3⟩, projection_premise_4⟩
  -- chapter_165_line_12: GL tag expansion.
  have row_12 : (((gl_subset L M) ∧ (gl_implication42 L N add y)) ∧ (gl_implication79 M N add y L)) := by
    simpa only [gl_limitSet] using (row_42)
  -- chapter_165_line_11: GL tag disintegration.
  have row_11 : (gl_implication42 L N add y) := by
    exact row_12.1.2
  -- chapter_165_line_10: GL tag disintegration.
  have row_10 : (gl_implication79 M N add y L) := by
    exact row_12.2
  -- chapter_165_line_9: GL tag expansion.
  have row_9 : (∀ («ñ» : α), ((M «ñ») → ((gl_preorder N add «ñ» y) → (L «ñ»)))) := by
    simpa only [gl_implication79] using (row_10)
  -- chapter_165_line_8: GL tag implication.
  have row_8 : (¬ (gl_implication43 N add zero y L)) := by
    apply row_13
    exact row_37
    exact row_11
    exact row_35
    exact row_34
  -- chapter_165_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (z : α), ((gl_preorder N add zero z) → ((gl_preorder N add z y) → (L z))))) := by
    simpa only [gl_implication43] using (row_8)
  have exists_row_7 : ∃ (z : α), ((gl_preorder N add zero z) ∧ ((gl_preorder N add z y) ∧ (¬ (L z)))) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro z counterexample_premise_0 counterexample_premise_1
      apply Classical.byContradiction
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_premise_1, counterexample_head⟩
  obtain ⟨z, witness_row_7⟩ := exists_row_7
  -- chapter_165_line_6: GL tag disintegration.
  have row_6 : (gl_preorder N add z y) := by
    exact witness_row_7.2.1
  -- chapter_165_line_5: GL tag disintegration.
  have row_5 : (gl_preorder N add zero z) := by
    exact witness_row_7.1
  -- chapter_165_line_4: GL tag disintegration.
  have row_4 : (¬ (L z)) := by
    exact witness_row_7.2.2
  -- chapter_165_line_3: GL tag implication.
  have row_3 : (M z) := by
    apply row_32
    exact row_5
    exact row_6
  -- chapter_165_line_2: GL tag implication.
  have row_2 : (L z) := by
    apply row_9
    exact row_3
    exact row_6
  -- chapter_165_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero y M)) := by
    exact False.elim (row_4 row_2)
  exact row_1 reductio

theorem gauss_source_100
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M y L) → ((gl_interval N add zero y M) → (¬ (gl_interval N add zero x L))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_166_line_28: GL tag task formulation.
  have row_28 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_166_line_27: GL tag task formulation.
  have row_27 : (succ x y) := by
    exact premise_1
  -- chapter_166_line_26: GL tag task formulation.
  have row_26 : (gl_limitSet N add M y L) := by
    exact premise_2
  -- chapter_166_line_25: GL tag task formulation.
  have row_25 : (gl_interval N add zero y M) := by
    exact premise_3
  -- chapter_166_line_24: GL tag task formulation.
  have row_24 : (gl_interval N add zero x L) := by
    exact reductio
  -- chapter_166_line_23: GL tag theorem.
  have row_23 := gauss_source_098 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_166_line_22: GL tag implication.
  have row_22 : (¬ (gl_interval N add zero y L)) := by
    apply row_23
    exact row_27
    exact row_24
  -- chapter_166_line_21: GL tag expansion.
  have row_21 : (¬ (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y))) := by
    simpa only [gl_interval] using (row_22)
  -- chapter_166_line_20: GL tag disintegration.
  have row_20 : ((gl_implication41 L N add zero) → ((gl_implication42 L N add y) → ((N zero) → ((N y) → (¬ (gl_implication43 N add zero y L)))))) := by
    classical
    intro projection_premise_1 projection_premise_2 projection_premise_3 projection_premise_4
    intro projection_counterexample
    exact (row_21) ⟨⟨⟨⟨projection_premise_1, projection_premise_2⟩, projection_counterexample⟩, projection_premise_3⟩, projection_premise_4⟩
  -- chapter_166_line_19: GL tag expansion.
  have row_19 : (((gl_subset L M) ∧ (gl_implication42 L N add y)) ∧ (gl_implication79 M N add y L)) := by
    simpa only [gl_limitSet] using (row_26)
  -- chapter_166_line_18: GL tag disintegration.
  have row_18 : (gl_implication42 L N add y) := by
    exact row_19.1.2
  -- chapter_166_line_17: GL tag disintegration.
  have row_17 : (gl_implication79 M N add y L) := by
    exact row_19.2
  -- chapter_166_line_16: GL tag expansion.
  have row_16 : (∀ («ñ» : α), ((M «ñ») → ((gl_preorder N add «ñ» y) → (L «ñ»)))) := by
    simpa only [gl_implication79] using (row_17)
  -- chapter_166_line_15: GL tag expansion.
  have row_15 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add y)) ∧ (gl_implication43 N add zero y M)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_25)
  -- chapter_166_line_14: GL tag disintegration.
  have row_14 : (N y) := by
    exact row_15.2
  -- chapter_166_line_13: GL tag disintegration.
  have row_13 : (gl_implication43 N add zero y M) := by
    exact row_15.1.1.2
  -- chapter_166_line_12: GL tag expansion.
  have row_12 : (∀ («m̃» : α), ((gl_preorder N add zero «m̃») → ((gl_preorder N add «m̃» y) → (M «m̃»)))) := by
    simpa only [gl_implication43] using (row_13)
  -- chapter_166_line_11: GL tag expansion.
  have row_11 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add x)) ∧ (gl_implication43 N add zero x L)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_24)
  -- chapter_166_line_10: GL tag disintegration.
  have row_10 : (gl_implication41 L N add zero) := by
    exact row_11.1.1.1.1
  -- chapter_166_line_9: GL tag disintegration.
  have row_9 : (N zero) := by
    exact row_11.1.2
  -- chapter_166_line_8: GL tag implication.
  have row_8 : (¬ (gl_implication43 N add zero y L)) := by
    apply row_20
    exact row_10
    exact row_18
    exact row_9
    exact row_14
  -- chapter_166_line_7: GL tag expansion.
  have row_7 : (¬ (∀ (z : α), ((gl_preorder N add zero z) → ((gl_preorder N add z y) → (L z))))) := by
    simpa only [gl_implication43] using (row_8)
  have exists_row_7 : ∃ (z : α), ((gl_preorder N add zero z) ∧ ((gl_preorder N add z y) ∧ (¬ (L z)))) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_7
      intro z counterexample_premise_0 counterexample_premise_1
      apply Classical.byContradiction
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_premise_1, counterexample_head⟩
  obtain ⟨z, witness_row_7⟩ := exists_row_7
  -- chapter_166_line_6: GL tag disintegration.
  have row_6 : (gl_preorder N add z y) := by
    exact witness_row_7.2.1
  -- chapter_166_line_5: GL tag disintegration.
  have row_5 : (gl_preorder N add zero z) := by
    exact witness_row_7.1
  -- chapter_166_line_4: GL tag disintegration.
  have row_4 : (¬ (L z)) := by
    exact witness_row_7.2.2
  -- chapter_166_line_3: GL tag implication.
  have row_3 : (M z) := by
    apply row_12
    exact row_5
    exact row_6
  -- chapter_166_line_2: GL tag implication.
  have row_2 : (L z) := by
    apply row_16
    exact row_3
    exact row_6
  -- chapter_166_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x L)) := by
    exact False.elim (row_4 row_2)
  exact row_1 reductio

theorem gauss_source_102
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M one L) → ((gl_interval N add zero x M) → (¬ (gl_interval N add zero y L))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_168_line_42: GL tag task formulation.
  have row_42 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_168_line_41: GL tag expansion.
  have row_41 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_42)
  -- chapter_168_line_40: GL tag disintegration.
  have row_40 : (succ zero one) := by
    exact row_41.1.1.2
  -- chapter_168_line_39: GL tag disintegration.
  have row_39 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_41.1.1.1
  -- chapter_168_line_38: GL tag expansion.
  have row_38 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_39)
  -- chapter_168_line_37: GL tag disintegration.
  have row_37 : (gl_fXY succ N N) := by
    exact row_38.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_168_line_36: GL tag expansion.
  have row_36 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_37)
  -- chapter_168_line_35: GL tag disintegration.
  have row_35 : (gl_implication1 succ N) := by
    exact row_36.1.1.2
  -- chapter_168_line_34: GL tag expansion.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_35)
  -- chapter_168_line_33: GL tag disintegration.
  have row_33 : (gl_implication0 succ N) := by
    exact row_36.1.1.1
  -- chapter_168_line_32: GL tag expansion.
  have row_32 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_33)
  -- chapter_168_line_31: GL tag task formulation.
  have row_31 : (succ x y) := by
    exact premise_1
  -- chapter_168_line_30: GL tag task formulation.
  have row_30 : (gl_limitSet N add M one L) := by
    exact premise_2
  -- chapter_168_line_29: GL tag task formulation.
  have row_29 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_168_line_28: GL tag task formulation.
  have row_28 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_168_line_27: GL tag expansion.
  have row_27 : (((gl_subset L M) ∧ (gl_implication42 L N add one)) ∧ (gl_implication79 M N add one L)) := by
    simpa only [gl_limitSet] using (row_30)
  -- chapter_168_line_26: GL tag disintegration.
  have row_26 : (gl_subset L M) := by
    exact row_27.1.1
  -- chapter_168_line_25: GL tag expansion.
  have row_25 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_26)
  -- chapter_168_line_24: GL tag theorem.
  have row_24 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_168_line_23: GL tag implication.
  have row_23 : (L y) := by
    apply row_24
    exact row_28
  -- chapter_168_line_22: GL tag implication.
  have row_22 : (M y) := by
    apply row_25
    exact row_23
  -- chapter_168_line_21: GL tag expansion.
  have row_21 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_29)
  -- chapter_168_line_20: GL tag disintegration.
  have row_20 : (gl_implication42 M N add x) := by
    exact row_21.1.1.1.2
  -- chapter_168_line_19: GL tag expansion.
  have row_19 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_20)
  -- chapter_168_line_18: GL tag implication.
  have row_18 : (gl_preorder N add y x) := by
    apply row_19
    exact row_22
  -- chapter_168_line_17: GL tag expansion for integration.
  have row_17 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_168_line_16_rule: GL tag reformulation for integration and.
  have row_16_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_168_line_16: GL tag reformulation for integration and.
  have row_16 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_16_rule
  -- chapter_168_line_15: GL tag expansion.
  have row_15 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_16)
  -- chapter_168_line_14: GL tag implication.
  have row_14 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_15
    exact row_39
    exact row_40
  -- chapter_168_line_13: GL tag implication grouping.
  have row_13 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_32
    have auxiliary_source_2 := row_34
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_168_line_12: GL tag implication.
  have row_12 : (gl_and20 zero N one N) := by
    apply row_13
    exact row_40
  -- chapter_168_line_11: GL tag expansion.
  have row_11 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_12)
  -- chapter_168_line_10: GL tag disintegration.
  have row_10 : (N one) := by
    exact row_11.2
  -- chapter_168_line_9: GL tag expansion for integration.
  have row_9 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_168_line_8_rule: GL tag reformulation for integration >[bound].
  have row_8_rule : (∀ (cr8_1 : α), ((N cr8_1) → ((add x cr8_1 y) → (gl_preorder N add x y)))) := by
    intro cr8_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_9).2
    intro universal_counterexample
    exact universal_counterexample cr8_1 integration_premise_1 integration_premise_2
  -- chapter_168_line_8: GL tag reformulation for integration >[bound].
  have row_8 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_8_rule
  -- chapter_168_line_7: GL tag expansion.
  have row_7 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_8)
  have rule_row_6 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_168_line_6: GL tag implication.
  have row_6 : (add x one y) := by
    apply rule_row_6
    exact row_31
  -- chapter_168_line_5: GL tag implication.
  have row_5 : (gl_preorder N add x y) := by
    apply row_7
    exact row_10
    exact row_6
  have rule_row_4 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_168_line_4: GL tag implication.
  have row_4 : (x = y) := by
    apply rule_row_4
    exact row_5
    exact row_18
  -- chapter_168_line_3: GL tag theorem.
  have row_3 := gauss_source_093 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_168_line_2: GL tag implication.
  have row_2 : (¬ (gl_interval N add zero x L)) := by
    apply row_3
    exact row_31
    exact row_28
  -- chapter_168_line_1: GL tag equality1.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    have equality_source := row_2
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1 reductio

theorem gauss_source_104
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M two L) → ((gl_interval N add zero x M) → (¬ (gl_interval N add zero y L))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_170_line_42: GL tag task formulation.
  have row_42 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_170_line_41: GL tag expansion.
  have row_41 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_42)
  -- chapter_170_line_40: GL tag disintegration.
  have row_40 : (succ zero one) := by
    exact row_41.1.1.2
  -- chapter_170_line_39: GL tag disintegration.
  have row_39 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_41.1.1.1
  -- chapter_170_line_38: GL tag expansion.
  have row_38 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_39)
  -- chapter_170_line_37: GL tag disintegration.
  have row_37 : (gl_fXY succ N N) := by
    exact row_38.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_170_line_36: GL tag expansion.
  have row_36 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_37)
  -- chapter_170_line_35: GL tag disintegration.
  have row_35 : (gl_implication1 succ N) := by
    exact row_36.1.1.2
  -- chapter_170_line_34: GL tag expansion.
  have row_34 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_35)
  -- chapter_170_line_33: GL tag disintegration.
  have row_33 : (gl_implication0 succ N) := by
    exact row_36.1.1.1
  -- chapter_170_line_32: GL tag expansion.
  have row_32 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_33)
  -- chapter_170_line_31: GL tag task formulation.
  have row_31 : (succ x y) := by
    exact premise_1
  -- chapter_170_line_30: GL tag task formulation.
  have row_30 : (gl_limitSet N add M two L) := by
    exact premise_2
  -- chapter_170_line_29: GL tag task formulation.
  have row_29 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_170_line_28: GL tag task formulation.
  have row_28 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_170_line_27: GL tag expansion.
  have row_27 : (((gl_subset L M) ∧ (gl_implication42 L N add two)) ∧ (gl_implication79 M N add two L)) := by
    simpa only [gl_limitSet] using (row_30)
  -- chapter_170_line_26: GL tag disintegration.
  have row_26 : (gl_subset L M) := by
    exact row_27.1.1
  -- chapter_170_line_25: GL tag expansion.
  have row_25 : (∀ («x̃» : α), ((L «x̃») → (M «x̃»))) := by
    simpa only [gl_subset] using (row_26)
  -- chapter_170_line_24: GL tag theorem.
  have row_24 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_170_line_23: GL tag implication.
  have row_23 : (L y) := by
    apply row_24
    exact row_28
  -- chapter_170_line_22: GL tag implication.
  have row_22 : (M y) := by
    apply row_25
    exact row_23
  -- chapter_170_line_21: GL tag expansion.
  have row_21 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_29)
  -- chapter_170_line_20: GL tag disintegration.
  have row_20 : (gl_implication42 M N add x) := by
    exact row_21.1.1.1.2
  -- chapter_170_line_19: GL tag expansion.
  have row_19 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_20)
  -- chapter_170_line_18: GL tag implication.
  have row_18 : (gl_preorder N add y x) := by
    apply row_19
    exact row_22
  -- chapter_170_line_17: GL tag expansion for integration.
  have row_17 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_170_line_16_rule: GL tag reformulation for integration and.
  have row_16_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_170_line_16: GL tag reformulation for integration and.
  have row_16 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_16_rule
  -- chapter_170_line_15: GL tag expansion.
  have row_15 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_16)
  -- chapter_170_line_14: GL tag implication.
  have row_14 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_15
    exact row_39
    exact row_40
  -- chapter_170_line_13: GL tag implication grouping.
  have row_13 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_32
    have auxiliary_source_2 := row_34
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_170_line_12: GL tag implication.
  have row_12 : (gl_and20 zero N one N) := by
    apply row_13
    exact row_40
  -- chapter_170_line_11: GL tag expansion.
  have row_11 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_12)
  -- chapter_170_line_10: GL tag disintegration.
  have row_10 : (N one) := by
    exact row_11.2
  -- chapter_170_line_9: GL tag expansion for integration.
  have row_9 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_170_line_8_rule: GL tag reformulation for integration >[bound].
  have row_8_rule : (∀ (cr8_1 : α), ((N cr8_1) → ((add x cr8_1 y) → (gl_preorder N add x y)))) := by
    intro cr8_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_9).2
    intro universal_counterexample
    exact universal_counterexample cr8_1 integration_premise_1 integration_premise_2
  -- chapter_170_line_8: GL tag reformulation for integration >[bound].
  have row_8 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_8_rule
  -- chapter_170_line_7: GL tag expansion.
  have row_7 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_8)
  have rule_row_6 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_170_line_6: GL tag implication.
  have row_6 : (add x one y) := by
    apply rule_row_6
    exact row_31
  -- chapter_170_line_5: GL tag implication.
  have row_5 : (gl_preorder N add x y) := by
    apply row_7
    exact row_10
    exact row_6
  have rule_row_4 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_170_line_4: GL tag implication.
  have row_4 : (x = y) := by
    apply rule_row_4
    exact row_5
    exact row_18
  -- chapter_170_line_3: GL tag theorem.
  have row_3 := gauss_source_093 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_170_line_2: GL tag implication.
  have row_2 : (¬ (gl_interval N add zero x L)) := by
    apply row_3
    exact row_31
    exact row_28
  -- chapter_170_line_1: GL tag equality1.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    have equality_source := row_2
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1 reductio

theorem gauss_source_108
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M zero L) → ((gl_interval N add zero y L) → (¬ (gl_interval N add zero x M))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_174_line_49: GL tag task formulation.
  have row_49 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_174_line_48: GL tag expansion.
  have row_48 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_49)
  -- chapter_174_line_47: GL tag disintegration.
  have row_47 : (succ zero one) := by
    exact row_48.1.1.2
  -- chapter_174_line_46: GL tag disintegration.
  have row_46 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_48.1.1.1
  -- chapter_174_line_45: GL tag expansion.
  have row_45 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_46)
  -- chapter_174_line_44: GL tag disintegration.
  have row_44 : (gl_fXY succ N N) := by
    exact row_45.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_174_line_43: GL tag expansion.
  have row_43 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_44)
  -- chapter_174_line_42: GL tag disintegration.
  have row_42 : (gl_implication1 succ N) := by
    exact row_43.1.1.2
  -- chapter_174_line_41: GL tag expansion.
  have row_41 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_42)
  -- chapter_174_line_40: GL tag disintegration.
  have row_40 : (gl_implication0 succ N) := by
    exact row_43.1.1.1
  -- chapter_174_line_39: GL tag expansion.
  have row_39 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_40)
  -- chapter_174_line_38: GL tag task formulation.
  have row_38 : (succ x y) := by
    exact premise_1
  -- chapter_174_line_37: GL tag task formulation.
  have row_37 : (gl_limitSet N add M zero L) := by
    exact premise_2
  -- chapter_174_line_36: GL tag task formulation.
  have row_36 : (gl_interval N add zero y L) := by
    exact premise_3
  -- chapter_174_line_35: GL tag task formulation.
  have row_35 : (gl_interval N add zero x M) := by
    exact reductio
  -- chapter_174_line_34: GL tag expansion.
  have row_34 : (((gl_subset L M) ∧ (gl_implication42 L N add zero)) ∧ (gl_implication79 M N add zero L)) := by
    simpa only [gl_limitSet] using (row_37)
  -- chapter_174_line_33: GL tag disintegration.
  have row_33 : (gl_implication42 L N add zero) := by
    exact row_34.1.2
  -- chapter_174_line_32: GL tag expansion.
  have row_32 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» zero))) := by
    simpa only [gl_implication42] using (row_33)
  -- chapter_174_line_31: GL tag theorem.
  have row_31 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_174_line_30: GL tag implication.
  have row_30 : (L y) := by
    apply row_31
    exact row_36
  -- chapter_174_line_29: GL tag implication.
  have row_29 : (gl_preorder N add y zero) := by
    apply row_32
    exact row_30
  -- chapter_174_line_28: GL tag implication.
  have row_28 : (M x) := by
    apply row_31
    exact row_35
  -- chapter_174_line_27: GL tag expansion for integration.
  have row_27 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_174_line_26_rule: GL tag reformulation for integration and.
  have row_26_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_174_line_26: GL tag reformulation for integration and.
  have row_26 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_26_rule
  -- chapter_174_line_25: GL tag expansion.
  have row_25 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_26)
  -- chapter_174_line_24: GL tag implication.
  have row_24 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_25
    exact row_46
    exact row_47
  -- chapter_174_line_23: GL tag implication grouping.
  have row_23 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_39
    have auxiliary_source_2 := row_41
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_174_line_22: GL tag implication.
  have row_22 : (gl_and20 zero N one N) := by
    apply row_23
    exact row_47
  -- chapter_174_line_21: GL tag expansion.
  have row_21 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_22)
  -- chapter_174_line_20: GL tag disintegration.
  have row_20 : (N one) := by
    exact row_21.2
  -- chapter_174_line_19: GL tag expansion for integration.
  have row_19 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_174_line_18_rule: GL tag reformulation for integration >[bound].
  have row_18_rule : (∀ (cr18_1 : α), ((N cr18_1) → ((add x cr18_1 y) → (gl_preorder N add x y)))) := by
    intro cr18_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_19).2
    intro universal_counterexample
    exact universal_counterexample cr18_1 integration_premise_1 integration_premise_2
  -- chapter_174_line_18: GL tag reformulation for integration >[bound].
  have row_18 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_18_rule
  -- chapter_174_line_17: GL tag expansion.
  have row_17 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_18)
  have rule_row_16 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_174_line_16: GL tag implication.
  have row_16 : (add x one y) := by
    apply rule_row_16
    exact row_38
  -- chapter_174_line_15: GL tag implication.
  have row_15 : (gl_preorder N add x y) := by
    apply row_17
    exact row_20
    exact row_16
  -- chapter_174_line_14: GL tag expansion.
  have row_14 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_35)
  -- chapter_174_line_13: GL tag disintegration.
  have row_13 : (gl_implication41 M N add zero) := by
    exact row_14.1.1.1.1
  -- chapter_174_line_12: GL tag expansion.
  have row_12 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_13)
  -- chapter_174_line_11: GL tag implication.
  have row_11 : (gl_preorder N add zero x) := by
    apply row_12
    exact row_28
  -- chapter_174_line_10: GL tag anchor handling.
  have row_10 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact row_49
  -- chapter_174_line_9: GL tag theorem.
  have row_9 := gauss_source_107 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_174_line_8: GL tag implication.
  have row_8 : (gl_preorder N add y x) := by
    apply row_9
    exact row_29
    exact row_11
  have rule_row_7 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_174_line_7: GL tag implication.
  have row_7 : (y = x) := by
    apply rule_row_7
    exact row_8
    exact row_15
  have rule_row_6 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_174_line_6: GL tag implication.
  have row_6 : (x = y) := by
    apply rule_row_6
    exact row_15
    exact row_8
  -- chapter_174_line_5: GL tag equality1.
  have row_5 : (succ y x) := by
    have equality_source := row_38
    have equality_step_1 := row_7
    have equality_step_2 := row_6
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize y = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_174_line_4: GL tag theorem.
  have row_4 := gauss_source_093 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_174_line_3: GL tag implication.
  have row_3 : (¬ (gl_interval N add zero y M)) := by
    apply row_4
    exact row_5
    exact row_35
  -- chapter_174_line_2: GL tag equality1.
  have row_2 : (gl_interval N add zero y M) := by
    have equality_source := row_35
    have equality_step_1 := row_6
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_174_line_1: GL tag contradiction.
  have row_1 : (¬ (gl_interval N add zero x M)) := by
    exact False.elim (row_3 row_2)
  exact row_1 reductio

theorem gauss_source_109
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α) (L : GLSet α), ((gl_limitSet N add M zero L) → ((gl_interval N add zero x M) → (¬ (gl_interval N add zero y L))))))) := by
  intro x
  intro y
  intro premise_1
  intro M
  intro L
  intro premise_2
  intro premise_3
  intro reductio
  -- chapter_175_line_70: GL tag task formulation.
  have row_70 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_175_line_69: GL tag expansion.
  have row_69 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_70)
  -- chapter_175_line_68: GL tag disintegration.
  have row_68 : (succ zero one) := by
    exact row_69.1.1.2
  -- chapter_175_line_67: GL tag disintegration.
  have row_67 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_69.1.1.1
  -- chapter_175_line_66: GL tag expansion.
  have row_66 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_67)
  -- chapter_175_line_65: GL tag disintegration.
  have row_65 : (gl_fXY succ N N) := by
    exact row_66.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_175_line_64: GL tag expansion.
  have row_64 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_65)
  -- chapter_175_line_63: GL tag disintegration.
  have row_63 : (gl_implication1 succ N) := by
    exact row_64.1.1.2
  -- chapter_175_line_62: GL tag expansion.
  have row_62 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_63)
  -- chapter_175_line_61: GL tag disintegration.
  have row_61 : (gl_implication0 succ N) := by
    exact row_64.1.1.1
  -- chapter_175_line_60: GL tag expansion.
  have row_60 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_61)
  -- chapter_175_line_59: GL tag disintegration.
  have row_59 : (gl_fXYZ add N N N) := by
    exact row_66.1.1.1.1.1.1.1.1.1.2
  -- chapter_175_line_58: GL tag expansion.
  have row_58 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_59)
  -- chapter_175_line_57: GL tag disintegration.
  have row_57 : (gl_implication19 N N add) := by
    exact row_58.2
  -- chapter_175_line_56: GL tag expansion.
  have row_56 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((add «ã» «b̃» «c̃») → (∀ («d̃» : α), ((add «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_57)
  -- chapter_175_line_55: GL tag disintegration.
  have row_55 : (gl_implication18 N N N add) := by
    exact row_58.1.2
  -- chapter_175_line_54: GL tag expansion.
  have row_54 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_55)
  -- chapter_175_line_53: GL tag disintegration.
  have row_53 : (gl_implication21 N zero add) := by
    exact row_66.1.1.1.1.1.1.1.1.2
  -- chapter_175_line_52: GL tag expansion.
  have row_52 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_53)
  -- chapter_175_line_51: GL tag task formulation.
  have row_51 : (succ x y) := by
    exact premise_1
  -- chapter_175_line_50: GL tag task formulation.
  have row_50 : (gl_limitSet N add M zero L) := by
    exact premise_2
  -- chapter_175_line_49: GL tag task formulation.
  have row_49 : (gl_interval N add zero x M) := by
    exact premise_3
  -- chapter_175_line_48: GL tag task formulation.
  have row_48 : (gl_interval N add zero y L) := by
    exact reductio
  -- chapter_175_line_47: GL tag expansion.
  have row_47 : (((gl_subset L M) ∧ (gl_implication42 L N add zero)) ∧ (gl_implication79 M N add zero L)) := by
    simpa only [gl_limitSet] using (row_50)
  -- chapter_175_line_46: GL tag disintegration.
  have row_46 : (gl_implication42 L N add zero) := by
    exact row_47.1.2
  -- chapter_175_line_45: GL tag expansion.
  have row_45 : (∀ («ñ» : α), ((L «ñ») → (gl_preorder N add «ñ» zero))) := by
    simpa only [gl_implication42] using (row_46)
  -- chapter_175_line_44: GL tag expansion.
  have row_44 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add x)) ∧ (gl_implication43 N add zero x M)) ∧ (N zero)) ∧ (N x)) := by
    simpa only [gl_interval] using (row_49)
  -- chapter_175_line_43: GL tag disintegration.
  have row_43 : (N x) := by
    exact row_44.2
  -- chapter_175_line_42: GL tag disintegration.
  have row_42 : (gl_implication41 M N add zero) := by
    exact row_44.1.1.1.1
  -- chapter_175_line_41: GL tag expansion.
  have row_41 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_42)
  -- chapter_175_line_40: GL tag expansion.
  have row_40 : (((((gl_implication41 L N add zero) ∧ (gl_implication42 L N add y)) ∧ (gl_implication43 N add zero y L)) ∧ (N zero)) ∧ (N y)) := by
    simpa only [gl_interval] using (row_48)
  -- chapter_175_line_39: GL tag disintegration.
  have row_39 : (N zero) := by
    exact row_40.1.2
  -- chapter_175_line_38: GL tag implication.
  have row_38 : (gl_existence1 N x zero add) := by
    apply row_54
    exact row_43
    exact row_39
  -- chapter_175_line_37: GL tag theorem.
  have row_37 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_175_line_36: GL tag implication.
  have row_36 : (L y) := by
    apply row_37
    exact row_48
  -- chapter_175_line_35: GL tag implication.
  have row_35 : (gl_preorder N add y zero) := by
    apply row_45
    exact row_36
  -- chapter_175_line_34: GL tag expansion.
  have row_34 : (¬ (∀ (z : α), ((N z) → (¬ (add x zero z))))) := by
    simpa only [gl_existence1] using (row_38)
  have exists_row_34 : ∃ (z : α), ((N z) ∧ (add x zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_34
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_34⟩ := exists_row_34
  -- chapter_175_line_33: GL tag disintegration.
  have row_33 : (add x zero z) := by
    exact witness_row_34.2
  -- chapter_175_line_32: GL tag expansion.
  have row_32 : (¬ (∀ (t : α), ((N t) → (¬ (add x zero t))))) := by
    simpa only [gl_existence1] using (row_38)
  have exists_row_32 : ∃ (t : α), ((N t) ∧ (add x zero t)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_32
      intro t counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t, counterexample_premise_0, counterexample_head⟩
  obtain ⟨t, witness_row_32⟩ := exists_row_32
  -- chapter_175_line_31: GL tag disintegration.
  have row_31 : (add x zero t) := by
    exact witness_row_32.2
  -- chapter_175_line_30: GL tag implication.
  have row_30 : (z = t) := by
    apply row_56
    exact row_43
    exact row_39
    exact row_33
    exact row_31
  -- chapter_175_line_29: GL tag implication.
  have row_29 : (t = z) := by
    apply row_56
    exact row_43
    exact row_39
    exact row_31
    exact row_33
  -- chapter_175_line_28: GL tag implication.
  have row_28 : (x = t) := by
    apply row_52
    exact row_43
    exact row_31
  -- chapter_175_line_27: GL tag equality2.
  have row_27 : (x = z) := by
    exact Eq.trans row_28 row_29
  -- chapter_175_line_26: GL tag equality1.
  have row_26 : (gl_interval N add zero z M) := by
    have equality_source := row_49
    have equality_step_1 := row_27
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_175_line_25: GL tag implication.
  have row_25 : (M z) := by
    apply row_37
    exact row_26
  -- chapter_175_line_24: GL tag symmetry of equality.
  have row_24 : (t = x) := by
    exact Eq.symm row_28
  -- chapter_175_line_23: GL tag equality2.
  have row_23 : (z = x) := by
    exact Eq.trans row_30 row_24
  -- chapter_175_line_22: GL tag equality1.
  have row_22 : (M x) := by
    have equality_source := row_25
    have equality_step_1 := row_23
    revert equality_source
    revert equality_step_1
    generalize z = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_175_line_21: GL tag implication.
  have row_21 : (gl_preorder N add zero x) := by
    apply row_41
    exact row_22
  -- chapter_175_line_20: GL tag anchor handling.
  have row_20 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact row_70
  -- chapter_175_line_19: GL tag theorem.
  have row_19 := gauss_source_107 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_175_line_18: GL tag implication.
  have row_18 : (gl_preorder N add y x) := by
    apply row_19
    exact row_35
    exact row_21
  -- chapter_175_line_17: GL tag expansion for integration.
  have row_17 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_175_line_16_rule: GL tag reformulation for integration and.
  have row_16_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_175_line_16: GL tag reformulation for integration and.
  have row_16 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_16_rule
  -- chapter_175_line_15: GL tag expansion.
  have row_15 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_16)
  -- chapter_175_line_14: GL tag implication.
  have row_14 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_15
    exact row_67
    exact row_68
  -- chapter_175_line_13: GL tag implication grouping.
  have row_13 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_60
    have auxiliary_source_2 := row_62
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_175_line_12: GL tag implication.
  have row_12 : (gl_and20 zero N one N) := by
    apply row_13
    exact row_68
  -- chapter_175_line_11: GL tag expansion.
  have row_11 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_12)
  -- chapter_175_line_10: GL tag disintegration.
  have row_10 : (N one) := by
    exact row_11.2
  -- chapter_175_line_9: GL tag expansion for integration.
  have row_9 : ((gl_preorder N add x y) ↔ (¬ (∀ (c : α), ((N c) → (¬ (add x c y)))))) := by
    exact Iff.rfl
  -- chapter_175_line_8_rule: GL tag reformulation for integration >[bound].
  have row_8_rule : (∀ (cr8_1 : α), ((N cr8_1) → ((add x cr8_1 y) → (gl_preorder N add x y)))) := by
    intro cr8_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_9).2
    intro universal_counterexample
    exact universal_counterexample cr8_1 integration_premise_1 integration_premise_2
  -- chapter_175_line_8: GL tag reformulation for integration >[bound].
  have row_8 : (gl_implication39 N x y add) := by
    simpa only [gl_implication39] using row_8_rule
  -- chapter_175_line_7: GL tag expansion.
  have row_7 : (∀ (b : α), ((N b) → ((add x b y) → (gl_preorder N add x y)))) := by
    simpa only [gl_implication39] using (row_8)
  have rule_row_6 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_175_line_6: GL tag implication.
  have row_6 : (add x one y) := by
    apply rule_row_6
    exact row_51
  -- chapter_175_line_5: GL tag implication.
  have row_5 : (gl_preorder N add x y) := by
    apply row_7
    exact row_10
    exact row_6
  have rule_row_4 := peano_source_060 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_175_line_4: GL tag implication.
  have row_4 : (x = y) := by
    apply rule_row_4
    exact row_5
    exact row_18
  -- chapter_175_line_3: GL tag theorem.
  have row_3 := gauss_source_093 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_175_line_2: GL tag implication.
  have row_2 : (¬ (gl_interval N add zero x L)) := by
    apply row_3
    exact row_51
    exact row_48
  -- chapter_175_line_1: GL tag equality1.
  have row_1 : (¬ (gl_interval N add zero y L)) := by
    have equality_source := row_2
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize x = equality_name_1
    generalize y = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1 reductio

theorem gauss_source_082
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α) (g : GLBinaryRelation α), ((gl_limitSequence N add x f g) → ((gl_sequence N add zero y f) → (gl_sequence N add zero x g)))))) := by
  intro x
  intro y
  intro premise_1
  intro f
  intro g
  intro premise_2
  intro premise_3
  -- chapter_144_line_70: GL tag task formulation.
  have row_70 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_144_line_69: GL tag task formulation.
  have row_69 : (succ x y) := by
    exact premise_1
  -- chapter_144_line_68: GL tag task formulation.
  have row_68 : (gl_limitSequence N add x f g) := by
    exact premise_2
  -- chapter_144_line_67: GL tag task formulation.
  have row_67 : (gl_sequence N add zero y f) := by
    exact premise_3
  -- chapter_144_line_66: GL tag theorem.
  have row_66 := gauss_source_081 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_144_line_65: GL tag expansion.
  have row_65 : (¬ (∀ (Y : GLSet α), ((gl_interval N add zero y Y) → (¬ (gl_fXY f Y N))))) := by
    simpa only [gl_sequence] using (row_67)
  have exists_row_65 : ∃ (Y : GLSet α), ((gl_interval N add zero y Y) ∧ (gl_fXY f Y N)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_65
      intro Y counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨Y, counterexample_premise_0, counterexample_head⟩
  obtain ⟨Y, witness_row_65⟩ := exists_row_65
  -- chapter_144_line_64: GL tag disintegration.
  have row_64 : (gl_fXY f Y N) := by
    exact witness_row_65.2
  -- chapter_144_line_63: GL tag expansion.
  have row_63 : ((((gl_implication0 f Y) ∧ (gl_implication1 f N)) ∧ (gl_implication6 Y N f)) ∧ (gl_implication7 Y f)) := by
    simpa only [gl_fXY] using (row_64)
  -- chapter_144_line_62: GL tag disintegration.
  have row_62 : (gl_implication7 Y f) := by
    exact row_63.2
  -- chapter_144_line_61: GL tag expansion.
  have row_61 : (∀ («x̃» : α), ((Y «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_62)
  -- chapter_144_line_60: GL tag disintegration.
  have row_60 : (gl_implication6 Y N f) := by
    exact row_63.1.2
  -- chapter_144_line_59: GL tag expansion.
  have row_59 : (∀ («x̃» : α), ((Y «x̃») → (gl_existence0 N «x̃» f))) := by
    simpa only [gl_implication6] using (row_60)
  -- chapter_144_line_58: GL tag disintegration.
  have row_58 : (gl_implication1 f N) := by
    exact row_63.1.1.2
  -- chapter_144_line_57: GL tag expansion.
  have row_57 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_58)
  -- chapter_144_line_56: GL tag disintegration.
  have row_56 : (gl_implication0 f Y) := by
    exact row_63.1.1.1
  -- chapter_144_line_55: GL tag expansion.
  have row_55 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (Y «x̃»))) := by
    simpa only [gl_implication0] using (row_56)
  -- chapter_144_line_54: GL tag disintegration.
  have row_54 : (gl_interval N add zero y Y) := by
    exact witness_row_65.1
  -- chapter_144_line_53: GL tag expansion.
  have row_53 : (((gl_implication74 g N add x) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add x f g)) := by
    simpa only [gl_limitSequence] using (row_68)
  -- chapter_144_line_52: GL tag disintegration.
  have row_52 : (gl_implication76 N add x f g) := by
    exact row_53.2
  -- chapter_144_line_51: GL tag expansion.
  have row_51 : (∀ («ñ» : α), ((gl_preorder N add «ñ» x) → (∀ («ỹ» : α), ((f «ñ» «ỹ») → (g «ñ» «ỹ»))))) := by
    simpa only [gl_implication76] using (row_52)
  -- chapter_144_line_50: GL tag disintegration.
  have row_50 : (gl_implication74 g N add x) := by
    exact row_53.1.1
  -- chapter_144_line_49: GL tag expansion.
  have row_49 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (gl_preorder N add «x̃» x))) := by
    simpa only [gl_implication74] using (row_50)
  -- chapter_144_line_48: GL tag disintegration.
  have row_48 : (gl_implication75 g f) := by
    exact row_53.1.2
  -- chapter_144_line_47: GL tag expansion.
  have row_47 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (f «x̃» «ỹ»))) := by
    simpa only [gl_implication75] using (row_48)
  -- chapter_144_line_46: GL tag implication composition.
  have row_46 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (N «ỹ»))) := by
    have composition_source_1 := row_47
    have composition_source_2 := row_57
    intro composition_argument_1
    intro composition_argument_2
    intro composition_premise_0
    exact composition_source_2 composition_argument_1 composition_argument_2 (composition_source_1 composition_argument_1 composition_argument_2 composition_premise_0)
  -- chapter_144_line_45: GL tag implication.
  have row_45 : (gl_existence7 N add Y x zero) := by
    apply row_66
    exact row_69
    exact row_54
  -- chapter_144_line_44: GL tag expansion.
  have row_44 : (¬ (∀ (X : GLSet α), ((gl_limitSet N add Y x X) → (¬ (gl_interval N add zero x X))))) := by
    simpa only [gl_existence7] using (row_45)
  have exists_row_44 : ∃ (X : GLSet α), ((gl_limitSet N add Y x X) ∧ (gl_interval N add zero x X)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_44
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_44⟩ := exists_row_44
  -- chapter_144_line_43: GL tag disintegration.
  have row_43 : (gl_limitSet N add Y x X) := by
    exact witness_row_44.1
  -- chapter_144_line_42: GL tag expansion.
  have row_42 : (((gl_subset X Y) ∧ (gl_implication42 X N add x)) ∧ (gl_implication79 Y N add x X)) := by
    simpa only [gl_limitSet] using (row_43)
  -- chapter_144_line_41: GL tag disintegration.
  have row_41 : (gl_implication42 X N add x) := by
    exact row_42.1.2
  -- chapter_144_line_40: GL tag expansion.
  have row_40 : (∀ («ñ» : α), ((X «ñ») → (gl_preorder N add «ñ» x))) := by
    simpa only [gl_implication42] using (row_41)
  -- chapter_144_line_39: GL tag disintegration.
  have row_39 : (gl_subset X Y) := by
    exact row_42.1.1
  -- chapter_144_line_38: GL tag expansion.
  have row_38 : (∀ («x̃» : α), ((X «x̃») → (Y «x̃»))) := by
    simpa only [gl_subset] using (row_39)
  -- chapter_144_line_37: GL tag disintegration.
  have row_37 : (gl_implication79 Y N add x X) := by
    exact row_42.2
  -- chapter_144_line_36: GL tag expansion.
  have row_36 : (∀ («ñ» : α), ((Y «ñ») → ((gl_preorder N add «ñ» x) → (X «ñ»)))) := by
    simpa only [gl_implication79] using (row_37)
  -- chapter_144_line_35: GL tag disintegration.
  have row_35 : (gl_interval N add zero x X) := by
    exact witness_row_44.2
  -- chapter_144_line_34: GL tag expansion for integration.
  have row_34 : ((gl_implication0 g X) ↔ (∀ (z : α) (y₂ : α), ((g z y₂) → (X z)))) := by
    exact Iff.rfl
  -- chapter_144_line_33: GL tag premise element.
  have row_33 : (∀ (z : α) (y₂ : α), ((g z y₂) → (g z y₂))) := by
    intro z
    intro y₂
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_144_line_32: GL tag implication.
  have row_32 : (∀ (z : α) (y₂ : α), ((g z y₂) → (f z y₂))) := by
    intro z
    intro y₂
    intro scope_premise_1
    have scoped_fact_2 := row_33 z y₂ scope_premise_1
    apply row_47
    exact scoped_fact_2
  -- chapter_144_line_31: GL tag implication.
  have row_31 : (∀ (z : α) (y₂ : α), ((g z y₂) → (Y z))) := by
    intro z
    intro y₂
    intro scope_premise_1
    have scoped_fact_2 := row_32 z y₂ scope_premise_1
    apply row_55
    exact scoped_fact_2
  -- chapter_144_line_30: GL tag implication.
  have row_30 : (∀ (z : α) (y₂ : α), ((g z y₂) → (gl_preorder N add z x))) := by
    intro z
    intro y₂
    intro scope_premise_1
    have scoped_fact_2 := row_33 z y₂ scope_premise_1
    apply row_49
    exact scoped_fact_2
  -- chapter_144_line_29: GL tag implication.
  have row_29 : (∀ (z : α) (y₂ : α), ((g z y₂) → (X z))) := by
    intro z
    intro y₂
    intro scope_premise_1
    have scoped_fact_2 := row_31 z y₂ scope_premise_1
    have scoped_fact_3 := row_30 z y₂ scope_premise_1
    apply row_36
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_144_line_28: GL tag expansion for integration.
  have row_28 : ((gl_implication6 X N g) ↔ (∀ (x₁ : α), ((X x₁) → (gl_existence0 N x₁ g)))) := by
    exact Iff.rfl
  -- chapter_144_line_27: GL tag premise element.
  have row_27 : (∀ (x₁ : α), ((X x₁) → (X x₁))) := by
    intro x₁
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_144_line_26: GL tag implication.
  have row_26 : (∀ (x₁ : α), ((X x₁) → (Y x₁))) := by
    intro x₁
    intro scope_premise_1
    have scoped_fact_2 := row_27 x₁ scope_premise_1
    apply row_38
    exact scoped_fact_2
  -- chapter_144_line_25: GL tag implication.
  have row_25 : (∀ (x₁ : α), ((X x₁) → (gl_existence0 N x₁ f))) := by
    intro x₁
    intro scope_premise_1
    have scoped_fact_2 := row_26 x₁ scope_premise_1
    apply row_59
    exact scoped_fact_2
  -- chapter_144_line_24: GL tag expansion.
  have row_24 : (∀ (x₁ : α), ((X x₁) → (¬ (∀ (t₁ : α), ((N t₁) → (¬ (f x₁ t₁))))))) := by
    simpa only [gl_existence0] using (row_25)
  -- chapter_144_line_23: GL tag disintegration.
  have row_23 : (∀ (x₁ : α), ((X x₁) → (∃ (t₁ : α), ((N t₁) ∧ (f x₁ t₁))))) := by
    intro x₁
    intro scope_premise_1
    have scoped_fact_1 := row_24 x₁ scope_premise_1
    have counterexample_exists : ∃ (t₁ : α), ((N t₁) ∧ (f x₁ t₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply scoped_fact_1
      intro t₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t₁, counterexample_premise_0, counterexample_head⟩
    obtain ⟨t₁, scoped_witness_bundle⟩ := counterexample_exists
    exact ⟨t₁, ⟨scoped_witness_bundle.1, scoped_witness_bundle.2⟩⟩
  -- chapter_144_line_22: GL tag disintegration.
  have row_22 : (∀ (x₁ : α), ((X x₁) → (∃ (t₁ : α), ((N t₁) ∧ (f x₁ t₁))))) := by
    intro x₁
    intro scope_premise_1
    have scoped_fact_1 := row_24 x₁ scope_premise_1
    have counterexample_exists : ∃ (t₁ : α), ((N t₁) ∧ (f x₁ t₁)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply scoped_fact_1
      intro t₁ counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨t₁, counterexample_premise_0, counterexample_head⟩
    obtain ⟨t₁, scoped_witness_bundle⟩ := counterexample_exists
    exact ⟨t₁, ⟨scoped_witness_bundle.1, scoped_witness_bundle.2⟩⟩
  -- chapter_144_line_21: GL tag implication.
  have row_21 : (∀ (x₁ : α), ((X x₁) → (gl_preorder N add x₁ x))) := by
    intro x₁
    intro scope_premise_1
    have scoped_fact_2 := row_27 x₁ scope_premise_1
    apply row_40
    exact scoped_fact_2
  -- chapter_144_line_20: GL tag implication.
  have row_20 : (∀ (x₁ : α), ((X x₁) → (∀ (t₁ : α), (((N t₁) ∧ (f x₁ t₁)) → (g x₁ t₁))))) := by
    intro x₁
    intro scope_premise_1
    intro t₁
    intro witness_guard_1
    have scoped_fact_3 := row_23 x₁ scope_premise_1
    have scoped_fact_2 := row_21 x₁ scope_premise_1
    apply row_51
    exact scoped_fact_2
    exact witness_guard_1.2
  -- chapter_144_line_19: GL tag expansion for integration.
  have row_19 : (∀ (x₁ : α), ((gl_existence0 N x₁ g) ↔ (¬ (∀ (u₁ : α), ((N u₁) → (¬ (g x₁ u₁))))))) := by
    intro x₁
    exact Iff.rfl
  -- chapter_144_line_18_rule: GL tag reformulation for integration >[bound].
  have row_18_rule : (∀ (x₁ : α), ((X x₁) → (∀ (cr18_1 : α), ((N cr18_1) → ((g x₁ cr18_1) → (gl_existence0 N x₁ g)))))) := by
    intro x₁
    intro scope_premise_1
    intro cr18_1
    intro integration_premise_1
    intro integration_premise_2
    apply (row_19 x₁).2
    intro universal_counterexample
    exact universal_counterexample cr18_1 integration_premise_1 integration_premise_2
  -- chapter_144_line_18: GL tag reformulation for integration >[bound].
  have row_18 : (∀ (x₁ : α), ((X x₁) → (gl_implication4 N x₁ g))) := by
    simpa only [gl_implication4] using row_18_rule
  -- chapter_144_line_17: GL tag expansion.
  have row_17 : (∀ (x₁ : α), ((X x₁) → (∀ (z₁ : α), ((N z₁) → ((g x₁ z₁) → (gl_existence0 N x₁ g)))))) := by
    simpa only [gl_implication4] using (row_18)
  -- chapter_144_line_16: GL tag implication.
  have row_16 : (∀ (x₁ : α), ((X x₁) → (gl_existence0 N x₁ g))) := by
    intro x₁
    intro scope_premise_1
    obtain ⟨t₁, witness_guard_1⟩ := row_22 x₁ scope_premise_1
    have scoped_fact_1 := row_17 x₁ scope_premise_1
    have scoped_fact_3 := row_20 x₁ scope_premise_1 t₁ witness_guard_1
    apply scoped_fact_1
    exact witness_guard_1.1
    exact scoped_fact_3
  -- chapter_144_line_15: GL tag expansion for integration.
  have row_15 : ((gl_implication7 X g) ↔ (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (t = u)))))))) := by
    exact Iff.rfl
  -- chapter_144_line_14: GL tag premise element.
  have row_14 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (X y₁))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    exact scope_premise_1
  -- chapter_144_line_13: GL tag implication.
  have row_13 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (Y y₁))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    have scoped_fact_2 := row_14 y₁ scope_premise_1 t scope_premise_2 u scope_premise_3
    apply row_38
    exact scoped_fact_2
  -- chapter_144_line_12: GL tag premise element.
  have row_12 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (g y₁ u))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    exact scope_premise_3
  -- chapter_144_line_11: GL tag implication.
  have row_11 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (f y₁ u))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    have scoped_fact_2 := row_12 y₁ scope_premise_1 t scope_premise_2 u scope_premise_3
    apply row_47
    exact scoped_fact_2
  -- chapter_144_line_10: GL tag premise element.
  have row_10 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (g y₁ t))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    exact scope_premise_2
  -- chapter_144_line_9: GL tag implication.
  have row_9 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (f y₁ t))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    have scoped_fact_2 := row_10 y₁ scope_premise_1 t scope_premise_2 u scope_premise_3
    apply row_47
    exact scoped_fact_2
  -- chapter_144_line_8: GL tag implication.
  have row_8 : (∀ (y₁ : α), ((X y₁) → (∀ (t : α), ((g y₁ t) → (∀ (u : α), ((g y₁ u) → (t = u))))))) := by
    intro y₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro u
    intro scope_premise_3
    have scoped_fact_2 := row_13 y₁ scope_premise_1 t scope_premise_2 u scope_premise_3
    have scoped_fact_3 := row_9 y₁ scope_premise_1 t scope_premise_2 u scope_premise_3
    have scoped_fact_4 := row_11 y₁ scope_premise_1 t scope_premise_2 u scope_premise_3
    apply row_61
    exact scoped_fact_2
    exact scoped_fact_3
    exact scoped_fact_4
  -- chapter_144_line_7: GL tag compilation.
  have row_7 : (gl_implication1 g N) := by
    simpa only [gl_implication1] using (row_46)
  -- chapter_144_line_6_rule: GL tag reformulation for integration flattened.
  have row_6_rule : (∀ (cr6_1 : GLSet α), ((gl_interval N add zero x cr6_1) → ((gl_implication0 g cr6_1) → ((gl_implication1 g N) → ((gl_implication6 cr6_1 N g) → ((gl_implication7 cr6_1 g) → (gl_sequence N add zero x g))))))) := by
    intro cr6_1
    intro integration_premise_1
    intro integration_premise_2
    intro integration_premise_3
    intro integration_premise_4
    intro integration_premise_5
    exact (fun flat_counterexample_1 => flat_counterexample_1 cr6_1 (integration_premise_1) (⟨⟨⟨integration_premise_2, integration_premise_3⟩, integration_premise_4⟩, integration_premise_5⟩))
  -- chapter_144_line_6: GL tag reformulation for integration flattened.
  have row_6 : (gl_implication49 N add zero x g) := by
    simpa only [gl_implication49] using row_6_rule
  -- chapter_144_line_5: GL tag expansion.
  have row_5 : (∀ (M : GLSet α), ((gl_interval N add zero x M) → ((gl_implication0 g M) → ((gl_implication1 g N) → ((gl_implication6 M N g) → ((gl_implication7 M g) → (gl_sequence N add zero x g))))))) := by
    simpa only [gl_implication49] using (row_6)
  -- chapter_144_line_4: GL tag validity name.
  have row_4 : (gl_implication6 X N g) := by
    simpa only [gl_implication6] using (row_16)
  -- chapter_144_line_3: GL tag validity name.
  have row_3 : (gl_implication7 X g) := by
    simpa only [gl_implication7] using (row_8)
  -- chapter_144_line_2: GL tag validity name.
  have row_2 : (gl_implication0 g X) := by
    simpa only [gl_implication0] using (row_29)
  -- chapter_144_line_1: GL tag implication.
  have row_1 : (gl_sequence N add zero x g) := by
    apply row_5
    exact row_35
    exact row_2
    exact row_7
    exact row_4
    exact row_3
  exact row_1

theorem gauss_source_092
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence9 N add M y zero))))) := by
  have reformulationSource := gauss_source_091 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (y : α), (gl_limitSet N add M y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M y
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_158_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence9 N add M y zero))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro M
    intro reformulation_premise_2
    simp only [gl_existence9]
    intro no_defined_output
    have defined_output : (gl_limitSet N add M y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y))) := defined_output_totality M y
    have output_result : (¬ (gl_interval N add zero y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)) defined_output output_result
  exact row_1

theorem gauss_source_101
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero y M) → (gl_existence8 N add M y zero x))))) := by
  have reformulationSource := gauss_source_100 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α) (y : α), (gl_limitSet N add M y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M y
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_167_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero y M) → (gl_existence8 N add M y zero x))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro M
    intro reformulation_premise_2
    simp only [gl_existence8]
    intro no_defined_output
    have defined_output : (gl_limitSet N add M y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y))) := defined_output_totality M y
    have output_result : (¬ (gl_interval N add zero x (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 y)) defined_output output_result
  exact row_1

theorem gauss_source_103
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence8 N add M one zero y))))) := by
  have reformulationSource := gauss_source_102 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α), (gl_limitSet N add M one (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 one)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_169_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence8 N add M one zero y))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro M
    intro reformulation_premise_2
    simp only [gl_existence8]
    intro no_defined_output
    have defined_output : (gl_limitSet N add M one (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 one))) := defined_output_totality M
    have output_result : (¬ (gl_interval N add zero y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 one)))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 one)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 one)) defined_output output_result
  exact row_1

theorem gauss_source_105
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence8 N add M two zero y))))) := by
  have reformulationSource := gauss_source_104 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α), (gl_limitSet N add M two (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 two)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_171_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence8 N add M two zero y))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro M
    intro reformulation_premise_2
    simp only [gl_existence8]
    intro no_defined_output
    have defined_output : (gl_limitSet N add M two (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 two))) := defined_output_totality M
    have output_result : (¬ (gl_interval N add zero y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 two)))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 two)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 two)) defined_output output_result
  exact row_1

theorem gauss_source_110
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence10 N add M zero y))))) := by
  have reformulationSource := gauss_source_109 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (M : GLSet α), (gl_limitSet N add M zero (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 zero)))) := by
    simp only [gl_limitSet, gl_subset, gl_implication42, gl_implication79]
    intro M
    exact ⟨⟨(fun x_1 definition_premise_0 => definition_premise_0.1), (fun x_1 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_176_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (M : GLSet α), ((gl_interval N add zero x M) → (gl_existence10 N add M zero y))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro M
    intro reformulation_premise_2
    simp only [gl_existence10]
    intro no_defined_output
    have defined_output : (gl_limitSet N add M zero (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 zero))) := defined_output_totality M
    have output_result : (¬ (gl_interval N add zero y (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 zero)))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 zero)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) => (M x_1) ∧ (gl_preorder N add x_1 zero)) defined_output output_result
  exact row_1

theorem gauss_source_083
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α), ((gl_sequence N add zero y f) → (gl_existence11 N add x f zero))))) := by
  have reformulationSource := gauss_source_082 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  have defined_output_totality : (∀ (x : α) (f : GLBinaryRelation α), (gl_limitSequence N add x f (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 x) ∧ (f x_1 x_2)))) := by
    simp only [gl_limitSequence, gl_implication74, gl_implication75, gl_implication76]
    intro x f
    exact ⟨⟨(fun x_1 x_2 definition_premise_0 => definition_premise_0.1), (fun x_1 x_2 definition_premise_0 => definition_premise_0.2)⟩, (fun x_1 definition_premise_0 x_2 definition_premise_1 => ⟨definition_premise_0, definition_premise_1⟩)⟩
  -- chapter_145_line_1: GL tag reformulated from.
  have row_1 : (∀ (x : α) (y : α), ((succ x y) → (∀ (f : GLBinaryRelation α), ((gl_sequence N add zero y f) → (gl_existence11 N add x f zero))))) := by
    classical
    intro x
    intro y
    intro reformulation_premise_1
    intro f
    intro reformulation_premise_2
    simp only [gl_existence11]
    intro no_defined_output
    have defined_output : (gl_limitSequence N add x f (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 x) ∧ (f x_1 x_2))) := defined_output_totality x f
    have output_result : (gl_sequence N add zero x (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 x) ∧ (f x_1 x_2))) := by
      exact reformulationSource _ _ reformulation_premise_1 _ (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 x) ∧ (f x_1 x_2)) defined_output reformulation_premise_2
    exact no_defined_output (fun (x_1 : α) (x_2 : α) => (gl_preorder N add x_1 x) ∧ (f x_1 x_2)) defined_output output_result
  exact row_1

private theorem gauss_source_086_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    (m : α)
    (p : α)
    (assumption_5 : (gl_fold N succ add add identity zero m p))
    : (N m) := by
  -- chapter_148_line_5: GL tag task formulation.
  have row_5 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_5
  -- chapter_148_line_4: GL tag expansion.
  have row_4 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_existence2 X N zero identity m p succ add))))) := by
    simpa only [gl_fold] using (row_5)
  have exists_row_4 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_existence2 X N zero identity m p succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_4
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_4⟩ := exists_row_4
  -- chapter_148_line_3: GL tag disintegration.
  have row_3 : (gl_interval N add zero m X) := by
    exact witness_row_4.1
  -- chapter_148_line_2: GL tag expansion.
  have row_2 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_3)
  -- chapter_148_line_1: GL tag disintegration.
  have row_1 : (N m) := by
    exact row_2.2
  exact row_1

private theorem gauss_source_086_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    (m : α)
    (p : α)
    (y : α)
    (assumption_47 : (mul m y c))
    (assumption_46 : (gl_fold N succ add add identity zero m p))
    (assumption_45 : (m = zero))
    : (mul two p c) := by
  -- chapter_149_line_72: GL tag task formulation.
  have row_72 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_149_line_71: GL tag expansion.
  have row_71 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_72)
  -- chapter_149_line_70: GL tag disintegration.
  have row_70 : (gl_identity N identity) := by
    exact row_71.2
  -- chapter_149_line_69: GL tag expansion.
  have row_69 : (((gl_implication0 identity N) ∧ (gl_implication30 identity)) ∧ (gl_implication31 N identity)) := by
    simpa only [gl_identity] using (row_70)
  -- chapter_149_line_68: GL tag disintegration.
  have row_68 : (gl_implication31 N identity) := by
    exact row_69.2
  -- chapter_149_line_67: GL tag expansion.
  have row_67 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((«x̃» = «ỹ») → (identity «x̃» «ỹ»))))) := by
    simpa only [gl_implication31] using (row_68)
  -- chapter_149_line_66: GL tag disintegration.
  have row_66 : (succ zero one) := by
    exact row_71.1.1.2
  -- chapter_149_line_65: GL tag disintegration.
  have row_65 : (succ one two) := by
    exact row_71.1.2
  -- chapter_149_line_64: GL tag disintegration.
  have row_64 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_71.1.1.1
  -- chapter_149_line_63: GL tag expansion.
  have row_63 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_64)
  -- chapter_149_line_62: GL tag disintegration.
  have row_62 : (N zero) := by
    exact row_63.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_149_line_61: GL tag disintegration.
  have row_61 : (gl_fXYZ add N N N) := by
    exact row_63.1.1.1.1.1.1.1.1.1.2
  -- chapter_149_line_60: GL tag expansion.
  have row_60 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_61)
  -- chapter_149_line_59: GL tag disintegration.
  have row_59 : (gl_implication18 N N N add) := by
    exact row_60.1.2
  -- chapter_149_line_58: GL tag expansion.
  have row_58 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_59)
  -- chapter_149_line_57: GL tag disintegration.
  have row_57 : (gl_implication21 N zero add) := by
    exact row_63.1.1.1.1.1.1.1.1.2
  -- chapter_149_line_56: GL tag expansion.
  have row_56 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_57)
  -- chapter_149_line_55: GL tag disintegration.
  have row_55 : (gl_fXY succ N N) := by
    exact row_63.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_149_line_54: GL tag expansion.
  have row_54 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_55)
  -- chapter_149_line_53: GL tag disintegration.
  have row_53 : (gl_implication1 succ N) := by
    exact row_54.1.1.2
  -- chapter_149_line_52: GL tag expansion.
  have row_52 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_53)
  -- chapter_149_line_51: GL tag disintegration.
  have row_51 : (gl_implication0 succ N) := by
    exact row_54.1.1.1
  -- chapter_149_line_50: GL tag expansion.
  have row_50 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_51)
  -- chapter_149_line_49: GL tag disintegration.
  have row_49 : (gl_implication26 zero N mul) := by
    exact row_63.1.1.2
  -- chapter_149_line_48: GL tag expansion.
  have row_48 : (∀ («c̃» : α), ((«c̃» = zero) → (∀ («ã» : α), ((N «ã») → ((N «c̃») → (mul «ã» zero «c̃»)))))) := by
    simpa only [gl_implication26] using (row_49)
  -- chapter_149_line_47: GL tag task formulation.
  have row_47 : (mul m y c) := by
    exact assumption_47
  -- chapter_149_line_46: GL tag task formulation.
  have row_46 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_46
  -- chapter_149_line_45: GL tag recursion.
  have row_45 : (m = zero) := by
    exact assumption_45
  -- chapter_149_line_44: GL tag equality1.
  have row_44 : (mul zero y c) := by
    have equality_source := row_47
    have equality_step_1 := row_45
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_149_line_43: GL tag implication grouping.
  have row_43 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_50
    have auxiliary_source_2 := row_52
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_149_line_42: GL tag implication.
  have row_42 : (gl_and20 one N two N) := by
    apply row_43
    exact row_65
  -- chapter_149_line_41: GL tag expansion.
  have row_41 : ((N one) ∧ (N two)) := by
    simpa only [gl_and20] using (row_42)
  -- chapter_149_line_40: GL tag disintegration.
  have row_40 : (N two) := by
    exact row_41.2
  -- chapter_149_line_39: GL tag expansion.
  have row_39 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_existence2 X N zero identity m p succ add))))) := by
    simpa only [gl_fold] using (row_46)
  have exists_row_39 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_existence2 X N zero identity m p succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_39
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_39⟩ := exists_row_39
  -- chapter_149_line_38: GL tag disintegration.
  have row_38 : (gl_interval N add zero m X) := by
    exact witness_row_39.1
  -- chapter_149_line_37: GL tag expansion.
  have row_37 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_38)
  -- chapter_149_line_36: GL tag disintegration.
  have row_36 : (N m) := by
    exact row_37.2
  -- chapter_149_line_35: GL tag disintegration.
  have row_35 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_39.2
  -- chapter_149_line_34: GL tag expansion.
  have row_34 : (¬ (∀ (f : GLBinaryRelation α), ((gl_fXY f X N) → (¬ (gl_and0 zero identity f m p X succ add))))) := by
    simpa only [gl_existence2] using (row_35)
  have exists_row_34 : ∃ (f : GLBinaryRelation α), ((gl_fXY f X N) ∧ (gl_and0 zero identity f m p X succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_34
      intro f counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨f, counterexample_premise_0, counterexample_head⟩
  obtain ⟨f, witness_row_34⟩ := exists_row_34
  -- chapter_149_line_33: GL tag disintegration.
  have row_33 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_34.2
  -- chapter_149_line_32: GL tag expansion.
  have row_32 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_33)
  -- chapter_149_line_31: GL tag disintegration.
  have row_31 : (gl_implication58 zero identity f) := by
    exact row_32.1.1
  -- chapter_149_line_30: GL tag expansion.
  have row_30 : (∀ («ỹ» : α), ((identity zero «ỹ») → (f zero «ỹ»))) := by
    simpa only [gl_implication58] using (row_31)
  -- chapter_149_line_29: GL tag disintegration.
  have row_29 : (f m p) := by
    exact row_32.1.2
  -- chapter_149_line_28: GL tag disintegration.
  have row_28 : (gl_fXY f X N) := by
    exact witness_row_34.1
  -- chapter_149_line_27: GL tag expansion.
  have row_27 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_28)
  -- chapter_149_line_26: GL tag disintegration.
  have row_26 : (gl_implication0 f X) := by
    exact row_27.1.1.1
  -- chapter_149_line_25: GL tag expansion.
  have row_25 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_26)
  -- chapter_149_line_24: GL tag disintegration.
  have row_24 : (gl_implication7 X f) := by
    exact row_27.2
  -- chapter_149_line_23: GL tag expansion.
  have row_23 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_24)
  -- chapter_149_line_22: GL tag implication.
  have row_22 : (mul two zero m) := by
    apply row_48
    exact row_45
    exact row_40
    exact row_36
  -- chapter_149_line_21: GL tag equality1.
  have row_21 : (mul two zero zero) := by
    have equality_source := row_22
    have equality_step_1 := row_45
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_149_line_20: GL tag implication.
  have row_20 : (gl_existence1 N m zero add) := by
    apply row_58
    exact row_36
    exact row_62
  -- chapter_149_line_19: GL tag expansion.
  have row_19 : (¬ (∀ (z : α), ((N z) → (¬ (add m zero z))))) := by
    simpa only [gl_existence1] using (row_20)
  have exists_row_19 : ∃ (z : α), ((N z) ∧ (add m zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_19
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_19⟩ := exists_row_19
  -- chapter_149_line_18: GL tag disintegration.
  have row_18 : (add m zero z) := by
    exact witness_row_19.2
  -- chapter_149_line_17: GL tag implication.
  have row_17 : (m = z) := by
    apply row_56
    exact row_36
    exact row_18
  -- chapter_149_line_16: GL tag implication.
  have row_16 : (identity m z) := by
    apply row_67
    exact row_36
    exact row_17
  -- chapter_149_line_15: GL tag symmetry of equality.
  have row_15 : (z = m) := by
    exact Eq.symm row_17
  -- chapter_149_line_14: GL tag equality1.
  have row_14 : (identity zero m) := by
    have equality_source := row_16
    have equality_step_1 := row_45
    have equality_step_2 := row_15
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize m = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_149_line_13: GL tag implication.
  have row_13 : (f zero m) := by
    apply row_30
    exact row_14
  -- chapter_149_line_12: GL tag equality1.
  have row_12 : (f zero zero) := by
    have equality_source := row_13
    have equality_step_1 := row_45
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_149_line_11: GL tag implication.
  have row_11 : (X m) := by
    apply row_25
    exact row_29
  -- chapter_149_line_10: GL tag expansion for integration.
  have row_10 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_149_line_9_rule: GL tag reformulation for integration and.
  have row_9_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_149_line_9: GL tag reformulation for integration and.
  have row_9 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_9_rule
  -- chapter_149_line_8: GL tag expansion.
  have row_8 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_9)
  -- chapter_149_line_7: GL tag implication.
  have row_7 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_8
    exact row_64
    exact row_66
  have rule_row_6 := peano_source_042 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_149_line_6: GL tag implication.
  have row_6 : (zero = c) := by
    apply rule_row_6
    exact row_44
  -- chapter_149_line_5: GL tag symmetry of equality.
  have row_5 : (zero = m) := by
    exact Eq.symm row_45
  -- chapter_149_line_4: GL tag equality1.
  have row_4 : (f m c) := by
    have equality_source := row_12
    have equality_step_1 := row_6
    have equality_step_2 := row_5
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize c = equality_name_2
    generalize m = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_149_line_3: GL tag implication.
  have row_3 : (c = p) := by
    apply row_23
    exact row_11
    exact row_4
    exact row_29
  -- chapter_149_line_2: GL tag equality2.
  have row_2 : (zero = p) := by
    exact Eq.trans row_6 row_3
  -- chapter_149_line_1: GL tag equality1.
  have row_1 : (mul two p c) := by
    have equality_source := row_21
    have equality_step_1 := row_6
    have equality_step_2 := row_2
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize c = equality_name_2
    generalize p = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem gauss_source_086_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    (m : α)
    (p : α)
    (previous : α)
    (y : α)
    (assumption_140 : (mul m y c))
    (assumption_139 : (gl_fold N succ add add identity zero m p))
    (assumption_138 : (succ m y))
    (assumption_137 : (succ previous m))
    (assumption_136 : (∀ («ỹ» : α) («c̃» : α), ((mul previous «ỹ» «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero previous «p̃») → ((succ previous «ỹ») → (mul two «p̃» «c̃»)))))))
    : (mul two p c) := by
  -- chapter_150_line_171: GL tag task formulation.
  have row_171 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_150_line_170: GL tag expansion.
  have row_170 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_171)
  -- chapter_150_line_169: GL tag disintegration.
  have row_169 : (gl_identity N identity) := by
    exact row_170.2
  -- chapter_150_line_168: GL tag expansion.
  have row_168 : (((gl_implication0 identity N) ∧ (gl_implication30 identity)) ∧ (gl_implication31 N identity)) := by
    simpa only [gl_identity] using (row_169)
  -- chapter_150_line_167: GL tag disintegration.
  have row_167 : (gl_implication31 N identity) := by
    exact row_168.2
  -- chapter_150_line_166: GL tag expansion.
  have row_166 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((«x̃» = «ỹ») → (identity «x̃» «ỹ»))))) := by
    simpa only [gl_implication31] using (row_167)
  -- chapter_150_line_165: GL tag disintegration.
  have row_165 : (succ one two) := by
    exact row_170.1.2
  -- chapter_150_line_164: GL tag disintegration.
  have row_164 : (succ zero one) := by
    exact row_170.1.1.2
  -- chapter_150_line_163: GL tag disintegration.
  have row_163 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_170.1.1.1
  -- chapter_150_line_162: GL tag expansion.
  have row_162 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_163)
  -- chapter_150_line_161: GL tag disintegration.
  have row_161 : (gl_implication24 N succ add) := by
    exact row_162.1.1.1.1.1.2
  -- chapter_150_line_160: GL tag expansion.
  have row_160 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_161)
  -- chapter_150_line_159: GL tag disintegration.
  have row_159 : (gl_implication23 N succ add) := by
    exact row_162.1.1.1.1.1.1.2
  -- chapter_150_line_158: GL tag expansion.
  have row_158 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_159)
  -- chapter_150_line_157: GL tag disintegration.
  have row_157 : (N zero) := by
    exact row_162.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_150_line_156: GL tag disintegration.
  have row_156 : (gl_fXYZ add N N N) := by
    exact row_162.1.1.1.1.1.1.1.1.1.2
  -- chapter_150_line_155: GL tag expansion.
  have row_155 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_156)
  -- chapter_150_line_154: GL tag disintegration.
  have row_154 : (gl_implication18 N N N add) := by
    exact row_155.1.2
  -- chapter_150_line_153: GL tag expansion.
  have row_153 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_154)
  -- chapter_150_line_152: GL tag disintegration.
  have row_152 : (gl_implication21 N zero add) := by
    exact row_162.1.1.1.1.1.1.1.1.2
  -- chapter_150_line_151: GL tag expansion.
  have row_151 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_152)
  -- chapter_150_line_150: GL tag disintegration.
  have row_150 : (gl_fXY succ N N) := by
    exact row_162.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_150_line_149: GL tag expansion.
  have row_149 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_150)
  -- chapter_150_line_148: GL tag disintegration.
  have row_148 : (gl_implication0 succ N) := by
    exact row_149.1.1.1
  -- chapter_150_line_147: GL tag expansion.
  have row_147 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_148)
  -- chapter_150_line_146: GL tag disintegration.
  have row_146 : (gl_implication1 succ N) := by
    exact row_149.1.1.2
  -- chapter_150_line_145: GL tag expansion.
  have row_145 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_146)
  -- chapter_150_line_144: GL tag disintegration.
  have row_144 : (gl_fXYZ mul N N N) := by
    exact row_162.1.1.1.1.2
  -- chapter_150_line_143: GL tag expansion.
  have row_143 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_144)
  -- chapter_150_line_142: GL tag disintegration.
  have row_142 : (gl_implication18 N N N mul) := by
    exact row_143.1.2
  -- chapter_150_line_141: GL tag expansion.
  have row_141 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_142)
  -- chapter_150_line_140: GL tag task formulation.
  have row_140 : (mul m y c) := by
    exact assumption_140
  -- chapter_150_line_139: GL tag task formulation.
  have row_139 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_139
  -- chapter_150_line_138: GL tag task formulation.
  have row_138 : (succ m y) := by
    exact assumption_138
  -- chapter_150_line_137: GL tag recursion.
  have row_137 : (succ previous m) := by
    exact assumption_137
  -- chapter_150_line_136: GL tag recursion.
  have row_136 : (∀ («ỹ» : α) («c̃» : α), ((mul previous «ỹ» «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero previous «p̃») → ((succ previous «ỹ») → (mul two «p̃» «c̃»)))))) := by
    exact assumption_136
  -- chapter_150_line_135: GL tag expansion.
  have row_135 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_existence2 X N zero identity m p succ add))))) := by
    simpa only [gl_fold] using (row_139)
  have exists_row_135 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_existence2 X N zero identity m p succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_135
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_135⟩ := exists_row_135
  -- chapter_150_line_134: GL tag disintegration.
  have row_134 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_135.2
  -- chapter_150_line_133: GL tag expansion.
  have row_133 : (¬ (∀ (f : GLBinaryRelation α), ((gl_fXY f X N) → (¬ (gl_and0 zero identity f m p X succ add))))) := by
    simpa only [gl_existence2] using (row_134)
  have exists_row_133 : ∃ (f : GLBinaryRelation α), ((gl_fXY f X N) ∧ (gl_and0 zero identity f m p X succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_133
      intro f counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨f, counterexample_premise_0, counterexample_head⟩
  obtain ⟨f, witness_row_133⟩ := exists_row_133
  -- chapter_150_line_132: GL tag disintegration.
  have row_132 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_133.2
  -- chapter_150_line_131: GL tag expansion.
  have row_131 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_132)
  -- chapter_150_line_130: GL tag disintegration.
  have row_130 : (gl_implication58 zero identity f) := by
    exact row_131.1.1
  -- chapter_150_line_129: GL tag expansion.
  have row_129 : (∀ («ỹ» : α), ((identity zero «ỹ») → (f zero «ỹ»))) := by
    simpa only [gl_implication58] using (row_130)
  -- chapter_150_line_128: GL tag disintegration.
  have row_128 : (f m p) := by
    exact row_131.1.2
  -- chapter_150_line_127: GL tag disintegration.
  have row_127 : (gl_fXY f X N) := by
    exact witness_row_133.1
  -- chapter_150_line_126: GL tag expansion.
  have row_126 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_127)
  -- chapter_150_line_125: GL tag disintegration.
  have row_125 : (gl_implication0 f X) := by
    exact row_126.1.1.1
  -- chapter_150_line_124: GL tag expansion.
  have row_124 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_125)
  -- chapter_150_line_123: GL tag disintegration.
  have row_123 : (gl_interval N add zero m X) := by
    exact witness_row_135.1
  -- chapter_150_line_122: GL tag expansion.
  have row_122 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_123)
  -- chapter_150_line_121: GL tag disintegration.
  have row_121 : (N m) := by
    exact row_122.2
  -- chapter_150_line_120: GL tag disintegration.
  have row_120 : (gl_implication59 X succ f identity add) := by
    exact row_131.2
  -- chapter_150_line_119: GL tag expansion.
  have row_119 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → ((X «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → (∀ («t̃» : α), ((identity «ỹ» «t̃») → (∀ («c̃» : α), ((add «z̃» «t̃» «c̃») → (f «ỹ» «c̃»)))))))))))) := by
    simpa only [gl_implication59] using (row_120)
  -- chapter_150_line_118: GL tag disintegration.
  have row_118 : (gl_implication7 X f) := by
    exact row_126.2
  -- chapter_150_line_117: GL tag expansion.
  have row_117 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_118)
  -- chapter_150_line_116: GL tag implication.
  have row_116 : (X m) := by
    apply row_124
    exact row_128
  -- chapter_150_line_115: GL tag theorem.
  have row_115 := gauss_source_081 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_150_line_114: GL tag implication.
  have row_114 : (gl_existence7 N add X previous zero) := by
    apply row_115
    exact row_137
    exact row_123
  -- chapter_150_line_113: GL tag expansion.
  have row_113 : (¬ (∀ (M : GLSet α), ((gl_limitSet N add X previous M) → (¬ (gl_interval N add zero previous M))))) := by
    simpa only [gl_existence7] using (row_114)
  have exists_row_113 : ∃ (M : GLSet α), ((gl_limitSet N add X previous M) ∧ (gl_interval N add zero previous M)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_113
      intro M counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨M, counterexample_premise_0, counterexample_head⟩
  obtain ⟨M, witness_row_113⟩ := exists_row_113
  -- chapter_150_line_112: GL tag disintegration.
  have row_112 : (gl_limitSet N add X previous M) := by
    exact witness_row_113.1
  -- chapter_150_line_111: GL tag expansion.
  have row_111 : (((gl_subset M X) ∧ (gl_implication42 M N add previous)) ∧ (gl_implication79 X N add previous M)) := by
    simpa only [gl_limitSet] using (row_112)
  -- chapter_150_line_110: GL tag disintegration.
  have row_110 : (gl_implication42 M N add previous) := by
    exact row_111.1.2
  -- chapter_150_line_109: GL tag expansion.
  have row_109 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» previous))) := by
    simpa only [gl_implication42] using (row_110)
  -- chapter_150_line_108: GL tag disintegration.
  have row_108 : (gl_subset M X) := by
    exact row_111.1.1
  -- chapter_150_line_107: GL tag expansion.
  have row_107 : (∀ («x̃» : α), ((M «x̃») → (X «x̃»))) := by
    simpa only [gl_subset] using (row_108)
  -- chapter_150_line_106: GL tag disintegration.
  have row_106 : (gl_interval N add zero previous M) := by
    exact witness_row_113.2
  -- chapter_150_line_105: GL tag expansion.
  have row_105 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add previous)) ∧ (gl_implication43 N add zero previous M)) ∧ (N zero)) ∧ (N previous)) := by
    simpa only [gl_interval] using (row_106)
  -- chapter_150_line_104: GL tag disintegration.
  have row_104 : (gl_implication41 M N add zero) := by
    exact row_105.1.1.1.1
  -- chapter_150_line_103: GL tag expansion.
  have row_103 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_104)
  -- chapter_150_line_102: GL tag theorem.
  have row_102 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_150_line_101: GL tag theorem.
  have row_101 := gauss_source_084 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_150_line_100: GL tag implication.
  have row_100 : (gl_sequence N add zero m f) := by
    apply row_101
    exact row_127
    exact row_123
  -- chapter_150_line_99: GL tag theorem.
  have row_99 := gauss_source_083 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_150_line_98: GL tag implication.
  have row_98 : (gl_existence11 N add previous f zero) := by
    apply row_99
    exact row_137
    exact row_100
  -- chapter_150_line_97: GL tag implication.
  have row_97 : (gl_existence1 N m zero add) := by
    apply row_153
    exact row_121
    exact row_157
  -- chapter_150_line_96: GL tag expansion.
  have row_96 : (¬ (∀ (z : α), ((N z) → (¬ (add m zero z))))) := by
    simpa only [gl_existence1] using (row_97)
  have exists_row_96 : ∃ (z : α), ((N z) ∧ (add m zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_96
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_96⟩ := exists_row_96
  -- chapter_150_line_95: GL tag disintegration.
  have row_95 : (add m zero z) := by
    exact witness_row_96.2
  -- chapter_150_line_94: GL tag implication.
  have row_94 : (m = z) := by
    apply row_151
    exact row_121
    exact row_95
  -- chapter_150_line_93: GL tag implication.
  have row_93 : (identity m z) := by
    apply row_166
    exact row_121
    exact row_94
  -- chapter_150_line_92: GL tag expansion.
  have row_92 : (¬ (∀ (g : GLBinaryRelation α), ((gl_limitSequence N add previous f g) → (¬ (gl_sequence N add zero previous g))))) := by
    simpa only [gl_existence11] using (row_98)
  have exists_row_92 : ∃ (g : GLBinaryRelation α), ((gl_limitSequence N add previous f g) ∧ (gl_sequence N add zero previous g)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_92
      intro g counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨g, counterexample_premise_0, counterexample_head⟩
  obtain ⟨g, witness_row_92⟩ := exists_row_92
  -- chapter_150_line_91: GL tag disintegration.
  have row_91 : (gl_limitSequence N add previous f g) := by
    exact witness_row_92.1
  -- chapter_150_line_90: GL tag expansion.
  have row_90 : (((gl_implication74 g N add previous) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add previous f g)) := by
    simpa only [gl_limitSequence] using (row_91)
  -- chapter_150_line_89: GL tag disintegration.
  have row_89 : (gl_implication76 N add previous f g) := by
    exact row_90.2
  -- chapter_150_line_88: GL tag expansion.
  have row_88 : (∀ («ñ» : α), ((gl_preorder N add «ñ» previous) → (∀ («ỹ» : α), ((f «ñ» «ỹ») → (g «ñ» «ỹ»))))) := by
    simpa only [gl_implication76] using (row_89)
  -- chapter_150_line_87: GL tag disintegration.
  have row_87 : (gl_sequence N add zero previous g) := by
    exact witness_row_92.2
  -- chapter_150_line_86: GL tag disintegration.
  have row_86 : (gl_implication75 g f) := by
    exact row_90.1.2
  -- chapter_150_line_85: GL tag expansion.
  have row_85 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (f «x̃» «ỹ»))) := by
    simpa only [gl_implication75] using (row_86)
  -- chapter_150_line_84: GL tag implication.
  have row_84 : (N previous) := by
    apply row_147
    exact row_137
  -- chapter_150_line_83: GL tag implication.
  have row_83 : (gl_existence1 N previous zero add) := by
    apply row_153
    exact row_84
    exact row_157
  -- chapter_150_line_82: GL tag expansion.
  have row_82 : (¬ (∀ (x : α), ((N x) → (¬ (add previous zero x))))) := by
    simpa only [gl_existence1] using (row_83)
  have exists_row_82 : ∃ (x : α), ((N x) ∧ (add previous zero x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_82
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_82⟩ := exists_row_82
  -- chapter_150_line_81: GL tag disintegration.
  have row_81 : (add previous zero x) := by
    exact witness_row_82.2
  -- chapter_150_line_80: GL tag implication.
  have row_80 : (previous = x) := by
    apply row_151
    exact row_84
    exact row_81
  -- chapter_150_line_79: GL tag equality1.
  have row_79 : (gl_interval N add zero x M) := by
    have equality_source := row_106
    have equality_step_1 := row_80
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_150_line_78: GL tag implication.
  have row_78 : (M x) := by
    apply row_102
    exact row_79
  -- chapter_150_line_77: GL tag implication.
  have row_77 : (X x) := by
    apply row_107
    exact row_78
  -- chapter_150_line_76: GL tag theorem.
  have row_76 := gauss_source_085 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_150_line_75: GL tag implication.
  have row_75 : (M previous) := by
    apply row_102
    exact row_106
  -- chapter_150_line_74: GL tag implication.
  have row_74 : (gl_existence1 N previous m mul) := by
    apply row_141
    exact row_84
    exact row_121
  -- chapter_150_line_73: GL tag equality1.
  have row_73 : (gl_sequence N add zero x g) := by
    have equality_source := row_87
    have equality_step_1 := row_80
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_150_line_72: GL tag implication.
  have row_72 : (gl_fXY g M N) := by
    apply row_76
    exact row_79
    exact row_73
  -- chapter_150_line_71: GL tag expansion.
  have row_71 : ((((gl_implication0 g M) ∧ (gl_implication1 g N)) ∧ (gl_implication6 M N g)) ∧ (gl_implication7 M g)) := by
    simpa only [gl_fXY] using (row_72)
  -- chapter_150_line_70: GL tag disintegration.
  have row_70 : (gl_implication6 M N g) := by
    exact row_71.1.2
  -- chapter_150_line_69: GL tag expansion.
  have row_69 : (∀ («x̃» : α), ((M «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_70)
  -- chapter_150_line_68: GL tag implication.
  have row_68 : (gl_existence0 N previous g) := by
    apply row_69
    exact row_75
  -- chapter_150_line_67: GL tag expansion.
  have row_67 : (¬ (∀ (b : α), ((N b) → (¬ (g previous b))))) := by
    simpa only [gl_existence0] using (row_68)
  have exists_row_67 : ∃ (b : α), ((N b) ∧ (g previous b)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_67
      intro b counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b, witness_row_67⟩ := exists_row_67
  -- chapter_150_line_66: GL tag disintegration.
  have row_66 : (N b) := by
    exact witness_row_67.1
  -- chapter_150_line_65: GL tag disintegration.
  have row_65 : (g previous b) := by
    exact witness_row_67.2
  -- chapter_150_line_64: GL tag expansion for integration.
  have row_64 : ((gl_existence2 M N zero identity previous b succ add) ↔ (¬ (∀ (g : GLBinaryRelation α), ((gl_fXY g M N) → (¬ (gl_and0 zero identity g previous b M succ add)))))) := by
    exact Iff.rfl
  -- chapter_150_line_63_rule: GL tag reformulation for integration >[].
  have row_63_rule : ((gl_fXY g M N) → ((gl_and0 zero identity g previous b M succ add) → (gl_existence2 M N zero identity previous b succ add))) := by
    intro integration_premise_1
    intro integration_premise_2
    apply (row_64).2
    intro universal_counterexample
    exact universal_counterexample g integration_premise_1 integration_premise_2
  -- chapter_150_line_63: GL tag reformulation for integration >[].
  have row_63 : (gl_implication62 g M N zero identity previous b succ add) := by
    simpa only [gl_implication62] using row_63_rule
  -- chapter_150_line_62: GL tag expansion.
  have row_62 : ((gl_fXY g M N) → ((gl_and0 zero identity g previous b M succ add) → (gl_existence2 M N zero identity previous b succ add))) := by
    simpa only [gl_implication62] using (row_63)
  -- chapter_150_line_61: GL tag implication.
  have row_61 : (gl_preorder N add zero previous) := by
    apply row_103
    exact row_75
  -- chapter_150_line_60: GL tag expansion for integration.
  have row_60 : ((gl_and0 zero identity g previous b M succ add) ↔ (((gl_implication58 zero identity g) ∧ (g previous b)) ∧ (gl_implication59 M succ g identity add))) := by
    exact Iff.rfl
  -- chapter_150_line_59_rule: GL tag reformulation for integration and.
  have row_59_rule : ((gl_implication58 zero identity g) → ((g previous b) → ((gl_implication59 M succ g identity add) → (gl_and0 zero identity g previous b M succ add)))) := by
    intro integration_premise_1
    intro integration_premise_2
    intro integration_premise_3
    simp only [gl_and0]
    exact ⟨⟨integration_premise_1, integration_premise_2⟩, integration_premise_3⟩
  -- chapter_150_line_59: GL tag reformulation for integration and.
  have row_59 : (gl_implication60 zero identity g previous b M succ add) := by
    simpa only [gl_implication60] using row_59_rule
  -- chapter_150_line_58: GL tag expansion.
  have row_58 : ((gl_implication58 zero identity g) → ((g previous b) → ((gl_implication59 M succ g identity add) → (gl_and0 zero identity g previous b M succ add)))) := by
    simpa only [gl_implication60] using (row_59)
  -- chapter_150_line_57: GL tag expansion for integration.
  have row_57 : ((gl_implication58 zero identity g) ↔ (∀ (t₁ : α), ((identity zero t₁) → (g zero t₁)))) := by
    exact Iff.rfl
  -- chapter_150_line_56: GL tag premise element.
  have row_56 : (∀ (t₁ : α), ((identity zero t₁) → (identity zero t₁))) := by
    intro t₁
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_150_line_55: GL tag implication.
  have row_55 : (∀ (t₁ : α), ((identity zero t₁) → (f zero t₁))) := by
    intro t₁
    intro scope_premise_1
    have scoped_fact_2 := row_56 t₁ scope_premise_1
    apply row_129
    exact scoped_fact_2
  -- chapter_150_line_54: GL tag implication.
  have row_54 : (∀ (t₁ : α), ((identity zero t₁) → (g zero t₁))) := by
    intro t₁
    intro scope_premise_1
    have scoped_fact_3 := row_55 t₁ scope_premise_1
    apply row_88
    exact row_61
    exact scoped_fact_3
  -- chapter_150_line_53: GL tag validity name.
  have row_53 : (gl_implication58 zero identity g) := by
    simpa only [gl_implication58] using (row_54)
  -- chapter_150_line_52: GL tag expansion for integration.
  have row_52 : ((gl_implication59 M succ g identity add) ↔ (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (g t u))))))))))))) := by
    exact Iff.rfl
  -- chapter_150_line_51: GL tag premise element.
  have row_51 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (M t)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_3
  -- chapter_150_line_50: GL tag implication.
  have row_50 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (X t)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_51 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_107
    exact scoped_fact_2
  -- chapter_150_line_49: GL tag premise element.
  have row_49 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (M x₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_1
  -- chapter_150_line_48: GL tag implication.
  have row_48 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (X x₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_49 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_107
    exact scoped_fact_2
  -- chapter_150_line_47: GL tag premise element.
  have row_47 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (g x₁ y₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_4
  -- chapter_150_line_46: GL tag implication.
  have row_46 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (f x₁ y₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_47 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_85
    exact scoped_fact_2
  -- chapter_150_line_45: GL tag premise element.
  have row_45 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (identity t z₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_5
  -- chapter_150_line_44: GL tag premise element.
  have row_44 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (add y₁ z₁ u)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_6
  -- chapter_150_line_43: GL tag premise element.
  have row_43 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (succ x₁ t)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_2
  -- chapter_150_line_42: GL tag implication.
  have row_42 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (f t u)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_48 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_3 := row_43 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_4 := row_50 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_5 := row_46 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_6 := row_45 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_7 := row_44 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_119
    exact scoped_fact_2
    exact scoped_fact_3
    exact scoped_fact_4
    exact scoped_fact_5
    exact scoped_fact_6
    exact scoped_fact_7
  -- chapter_150_line_41: GL tag implication.
  have row_41 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (gl_preorder N add t previous)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_51 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_109
    exact scoped_fact_2
  -- chapter_150_line_40: GL tag implication.
  have row_40 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (g t u)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_41 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_3 := row_42 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_88
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_150_line_39: GL tag validity name.
  have row_39 : (gl_implication59 M succ g identity add) := by
    simpa only [gl_implication59] using (row_40)
  -- chapter_150_line_38: GL tag implication.
  have row_38 : (gl_and0 zero identity g previous b M succ add) := by
    apply row_58
    exact row_53
    exact row_65
    exact row_39
  -- chapter_150_line_37: GL tag implication.
  have row_37 : (gl_existence2 M N zero identity previous b succ add) := by
    apply row_62
    exact row_72
    exact row_38
  -- chapter_150_line_36: GL tag expansion for integration.
  have row_36 : ((gl_fold N succ add add identity zero previous b) ↔ (¬ (∀ (M : GLSet α), ((gl_interval N add zero previous M) → (¬ (gl_existence2 M N zero identity previous b succ add)))))) := by
    exact Iff.rfl
  -- chapter_150_line_35_rule: GL tag reformulation for integration >[].
  have row_35_rule : ((gl_interval N add zero previous M) → ((gl_existence2 M N zero identity previous b succ add) → (gl_fold N succ add add identity zero previous b))) := by
    intro integration_premise_1
    intro integration_premise_2
    apply (row_36).2
    intro universal_counterexample
    exact universal_counterexample M integration_premise_1 integration_premise_2
  -- chapter_150_line_35: GL tag reformulation for integration >[].
  have row_35 : (gl_implication66 N add zero previous M identity b succ add) := by
    simpa only [gl_implication66] using row_35_rule
  -- chapter_150_line_34: GL tag expansion.
  have row_34 : ((gl_interval N add zero previous M) → ((gl_existence2 M N zero identity previous b succ add) → (gl_fold N succ add add identity zero previous b))) := by
    simpa only [gl_implication66] using (row_35)
  -- chapter_150_line_33: GL tag implication.
  have row_33 : (gl_fold N succ add add identity zero previous b) := by
    apply row_34
    exact row_106
    exact row_37
  -- chapter_150_line_32: GL tag expansion.
  have row_32 : (¬ (∀ (e : α), ((N e) → (¬ (mul previous m e))))) := by
    simpa only [gl_existence1] using (row_74)
  have exists_row_32 : ∃ (e : α), ((N e) ∧ (mul previous m e)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_32
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_32⟩ := exists_row_32
  -- chapter_150_line_31: GL tag disintegration.
  have row_31 : (mul previous m e) := by
    exact witness_row_32.2
  -- chapter_150_line_30: GL tag implication.
  have row_30 : (mul two b e) := by
    apply row_136
    exact row_31
    exact row_33
    exact row_137
  -- chapter_150_line_29: GL tag implication.
  have row_29 : (gl_existence1 N b m add) := by
    apply row_153
    exact row_66
    exact row_121
  -- chapter_150_line_28: GL tag equality1.
  have row_28 : (g x b) := by
    have equality_source := row_65
    have equality_step_1 := row_80
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_150_line_27: GL tag implication.
  have row_27 : (f x b) := by
    apply row_85
    exact row_28
  -- chapter_150_line_26: GL tag theorem.
  have row_26 := gauss_source_075 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_150_line_25: GL tag implication.
  have row_25 : (mul m previous e) := by
    apply row_26
    exact row_31
  -- chapter_150_line_24: GL tag implication.
  have row_24 : (N two) := by
    apply row_145
    exact row_165
  -- chapter_150_line_23: GL tag implication.
  have row_23 : (gl_existence1 N m two mul) := by
    apply row_141
    exact row_121
    exact row_24
  -- chapter_150_line_22: GL tag implication grouping.
  have row_22 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_147
    have auxiliary_source_2 := row_145
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_150_line_21: GL tag implication.
  have row_21 : (gl_and20 zero N one N) := by
    apply row_22
    exact row_164
  -- chapter_150_line_20: GL tag expansion.
  have row_20 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_21)
  -- chapter_150_line_19: GL tag disintegration.
  have row_19 : (N one) := by
    exact row_20.2
  -- chapter_150_line_18: GL tag expansion for integration.
  have row_18 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_150_line_17_rule: GL tag reformulation for integration and.
  have row_17_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_150_line_17: GL tag reformulation for integration and.
  have row_17 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_17_rule
  -- chapter_150_line_16: GL tag expansion.
  have row_16 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_17)
  -- chapter_150_line_15: GL tag implication.
  have row_15 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_16
    exact row_163
    exact row_164
  have rule_row_14 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_150_line_14: GL tag implication.
  have row_14 : (add previous one m) := by
    apply rule_row_14
    exact row_137
  -- chapter_150_line_13: GL tag implication.
  have row_13 : (add previous two y) := by
    apply row_160
    exact row_19
    exact row_165
    exact row_14
    exact row_138
  -- chapter_150_line_12: GL tag expansion.
  have row_12 : (¬ (∀ (d : α), ((N d) → (¬ (mul m two d))))) := by
    simpa only [gl_existence1] using (row_23)
  have exists_row_12 : ∃ (d : α), ((N d) ∧ (mul m two d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_12
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_12⟩ := exists_row_12
  -- chapter_150_line_11: GL tag disintegration.
  have row_11 : (mul m two d) := by
    exact witness_row_12.2
  have rule_row_10 := peano_source_019 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_150_line_10: GL tag implication.
  have row_10 : (add e d c) := by
    apply rule_row_10
    exact row_25
    exact row_11
    exact row_140
    exact row_13
  -- chapter_150_line_9: GL tag implication.
  have row_9 : (succ x m) := by
    apply row_158
    exact row_157
    exact row_164
    exact row_81
    exact row_14
  -- chapter_150_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (a : α), ((N a) → (¬ (add b m a))))) := by
    simpa only [gl_existence1] using (row_29)
  have exists_row_8 : ∃ (a : α), ((N a) ∧ (add b m a)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro a counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a, witness_row_8⟩ := exists_row_8
  -- chapter_150_line_7: GL tag disintegration.
  have row_7 : (add b m a) := by
    exact witness_row_8.2
  -- chapter_150_line_6: GL tag equality1.
  have row_6 : (add b z a) := by
    have equality_source := row_7
    have equality_step_1 := row_94
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_150_line_5: GL tag implication.
  have row_5 : (f m a) := by
    apply row_119
    exact row_77
    exact row_9
    exact row_116
    exact row_27
    exact row_93
    exact row_6
  -- chapter_150_line_4: GL tag implication.
  have row_4 : (a = p) := by
    apply row_117
    exact row_116
    exact row_5
    exact row_128
  -- chapter_150_line_3: GL tag equality1.
  have row_3 : (add b m p) := by
    have equality_source := row_7
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize p = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_2 := peano_source_043 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_150_line_2: GL tag implication.
  have row_2 : (mul two m d) := by
    apply rule_row_2
    exact row_11
  have rule_row_1 := peano_source_018 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_150_line_1: GL tag implication.
  have row_1 : (mul two p c) := by
    apply rule_row_1
    exact row_10
    exact row_3
    exact row_30
    exact row_2
  exact row_1

theorem gauss_source_086
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (m : α) (y : α) (c : α), ((mul m y c) → (∀ (p : α), ((gl_fold N succ add add identity zero m p) → ((succ m y) → (mul two p c)))))) := by
  intro m
  intro y
  intro c
  intro premise_1
  intro p
  intro premise_2
  intro premise_3
  have inductionMember : N m := by
    have typingRule := gauss_source_086_induction_typing N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact typingRule m p premise_2
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorGauss, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (y : α) (c : α), ((mul zero y c) → (∀ (p : α), ((gl_fold N succ add add identity zero zero p) → ((succ zero y) → (mul two p c)))))) := by
    intro y
    intro c
    intro base_premise_1
    intro p
    intro base_premise_2
    intro base_premise_3
    have zeroRule := gauss_source_086_check_zero N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact zeroRule c zero p y base_premise_1 base_premise_2 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (y : α) (c : α), ((mul induction_n y c) → (∀ (p : α), ((gl_fold N succ add add identity zero induction_n p) → ((succ induction_n y) → (mul two p c)))))) → ∀ induction_m, succ induction_n induction_m → (∀ (y : α) (c : α), ((mul induction_m y c) → (∀ (p : α), ((gl_fold N succ add add identity zero induction_m p) → ((succ induction_m y) → (mul two p c)))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro y
    intro c
    intro step_premise_1
    intro p
    intro step_premise_2
    intro step_premise_3
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have step_induction_assumption_2 :
        (∀ («ỹ» : α) («c̃» : α), ((mul induction_n «ỹ» «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero induction_n «p̃») → ((succ induction_n «ỹ») → (mul two «p̃» «c̃»)))))) := by
      intro «ỹ»
      intro «c̃»
      intro step_induction_assumption_2_premise_1
      intro «p̃»
      intro step_induction_assumption_2_premise_2
      intro step_induction_assumption_2_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_2_premise_1, step_induction_assumption_2_premise_2, step_induction_assumption_2_premise_3]
    have stepRule := gauss_source_086_check_induction_condition N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact stepRule c induction_m p induction_n y step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (y : α) (c : α), ((mul m y c) → (∀ (p : α), ((gl_fold N succ add add identity zero m p) → ((succ m y) → (mul two p c)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α) (c : α), ((mul induction_value y c) → (∀ (p : α), ((gl_fold N succ add add identity zero induction_value p) → ((succ induction_value y) → (mul two p c)))))))
      m
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y c premise_1 p premise_2 premise_3

private theorem gauss_source_087_induction_typing
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    (m : α)
    (p : α)
    (assumption_5 : (gl_fold N succ add add identity zero m p))
    : (N m) := by
  -- chapter_151_line_5: GL tag task formulation.
  have row_5 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_5
  -- chapter_151_line_4: GL tag expansion.
  have row_4 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_existence2 X N zero identity m p succ add))))) := by
    simpa only [gl_fold] using (row_5)
  have exists_row_4 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_existence2 X N zero identity m p succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_4
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_4⟩ := exists_row_4
  -- chapter_151_line_3: GL tag disintegration.
  have row_3 : (gl_interval N add zero m X) := by
    exact witness_row_4.1
  -- chapter_151_line_2: GL tag expansion.
  have row_2 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_3)
  -- chapter_151_line_1: GL tag disintegration.
  have row_1 : (N m) := by
    exact row_2.2
  exact row_1

private theorem gauss_source_087_check_zero
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    (m : α)
    (p : α)
    (y : α)
    (assumption_48 : (mul y m c))
    (assumption_47 : (gl_fold N succ add add identity zero m p))
    (assumption_46 : (m = zero))
    : (mul two p c) := by
  -- chapter_152_line_73: GL tag task formulation.
  have row_73 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_152_line_72: GL tag expansion.
  have row_72 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_73)
  -- chapter_152_line_71: GL tag disintegration.
  have row_71 : (gl_identity N identity) := by
    exact row_72.2
  -- chapter_152_line_70: GL tag expansion.
  have row_70 : (((gl_implication0 identity N) ∧ (gl_implication30 identity)) ∧ (gl_implication31 N identity)) := by
    simpa only [gl_identity] using (row_71)
  -- chapter_152_line_69: GL tag disintegration.
  have row_69 : (gl_implication31 N identity) := by
    exact row_70.2
  -- chapter_152_line_68: GL tag expansion.
  have row_68 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((«x̃» = «ỹ») → (identity «x̃» «ỹ»))))) := by
    simpa only [gl_implication31] using (row_69)
  -- chapter_152_line_67: GL tag disintegration.
  have row_67 : (succ zero one) := by
    exact row_72.1.1.2
  -- chapter_152_line_66: GL tag disintegration.
  have row_66 : (succ one two) := by
    exact row_72.1.2
  -- chapter_152_line_65: GL tag disintegration.
  have row_65 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_72.1.1.1
  -- chapter_152_line_64: GL tag expansion.
  have row_64 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_65)
  -- chapter_152_line_63: GL tag disintegration.
  have row_63 : (N zero) := by
    exact row_64.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_152_line_62: GL tag disintegration.
  have row_62 : (gl_fXYZ add N N N) := by
    exact row_64.1.1.1.1.1.1.1.1.1.2
  -- chapter_152_line_61: GL tag expansion.
  have row_61 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_62)
  -- chapter_152_line_60: GL tag disintegration.
  have row_60 : (gl_implication18 N N N add) := by
    exact row_61.1.2
  -- chapter_152_line_59: GL tag expansion.
  have row_59 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_60)
  -- chapter_152_line_58: GL tag disintegration.
  have row_58 : (gl_implication21 N zero add) := by
    exact row_64.1.1.1.1.1.1.1.1.2
  -- chapter_152_line_57: GL tag expansion.
  have row_57 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_58)
  -- chapter_152_line_56: GL tag disintegration.
  have row_56 : (gl_fXY succ N N) := by
    exact row_64.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_152_line_55: GL tag expansion.
  have row_55 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_56)
  -- chapter_152_line_54: GL tag disintegration.
  have row_54 : (gl_implication1 succ N) := by
    exact row_55.1.1.2
  -- chapter_152_line_53: GL tag expansion.
  have row_53 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_54)
  -- chapter_152_line_52: GL tag disintegration.
  have row_52 : (gl_implication0 succ N) := by
    exact row_55.1.1.1
  -- chapter_152_line_51: GL tag expansion.
  have row_51 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_52)
  -- chapter_152_line_50: GL tag disintegration.
  have row_50 : (gl_implication26 zero N mul) := by
    exact row_64.1.1.2
  -- chapter_152_line_49: GL tag expansion.
  have row_49 : (∀ («c̃» : α), ((«c̃» = zero) → (∀ («ã» : α), ((N «ã») → ((N «c̃») → (mul «ã» zero «c̃»)))))) := by
    simpa only [gl_implication26] using (row_50)
  -- chapter_152_line_48: GL tag task formulation.
  have row_48 : (mul y m c) := by
    exact assumption_48
  -- chapter_152_line_47: GL tag task formulation.
  have row_47 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_47
  -- chapter_152_line_46: GL tag recursion.
  have row_46 : (m = zero) := by
    exact assumption_46
  -- chapter_152_line_45: GL tag implication grouping.
  have row_45 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_51
    have auxiliary_source_2 := row_53
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_152_line_44: GL tag implication.
  have row_44 : (gl_and20 one N two N) := by
    apply row_45
    exact row_66
  -- chapter_152_line_43: GL tag expansion.
  have row_43 : ((N one) ∧ (N two)) := by
    simpa only [gl_and20] using (row_44)
  -- chapter_152_line_42: GL tag disintegration.
  have row_42 : (N two) := by
    exact row_43.2
  -- chapter_152_line_41: GL tag expansion.
  have row_41 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_existence2 X N zero identity m p succ add))))) := by
    simpa only [gl_fold] using (row_47)
  have exists_row_41 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_existence2 X N zero identity m p succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_41
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_41⟩ := exists_row_41
  -- chapter_152_line_40: GL tag disintegration.
  have row_40 : (gl_interval N add zero m X) := by
    exact witness_row_41.1
  -- chapter_152_line_39: GL tag expansion.
  have row_39 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_40)
  -- chapter_152_line_38: GL tag disintegration.
  have row_38 : (N m) := by
    exact row_39.2
  -- chapter_152_line_37: GL tag disintegration.
  have row_37 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_41.2
  -- chapter_152_line_36: GL tag expansion.
  have row_36 : (¬ (∀ (f : GLBinaryRelation α), ((gl_fXY f X N) → (¬ (gl_and0 zero identity f m p X succ add))))) := by
    simpa only [gl_existence2] using (row_37)
  have exists_row_36 : ∃ (f : GLBinaryRelation α), ((gl_fXY f X N) ∧ (gl_and0 zero identity f m p X succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_36
      intro f counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨f, counterexample_premise_0, counterexample_head⟩
  obtain ⟨f, witness_row_36⟩ := exists_row_36
  -- chapter_152_line_35: GL tag disintegration.
  have row_35 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_36.2
  -- chapter_152_line_34: GL tag expansion.
  have row_34 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_35)
  -- chapter_152_line_33: GL tag disintegration.
  have row_33 : (gl_implication58 zero identity f) := by
    exact row_34.1.1
  -- chapter_152_line_32: GL tag expansion.
  have row_32 : (∀ («ỹ» : α), ((identity zero «ỹ») → (f zero «ỹ»))) := by
    simpa only [gl_implication58] using (row_33)
  -- chapter_152_line_31: GL tag disintegration.
  have row_31 : (gl_fXY f X N) := by
    exact witness_row_36.1
  -- chapter_152_line_30: GL tag expansion.
  have row_30 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_31)
  -- chapter_152_line_29: GL tag disintegration.
  have row_29 : (gl_implication7 X f) := by
    exact row_30.2
  -- chapter_152_line_28: GL tag expansion.
  have row_28 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_29)
  -- chapter_152_line_27: GL tag disintegration.
  have row_27 : (gl_implication0 f X) := by
    exact row_30.1.1.1
  -- chapter_152_line_26: GL tag expansion.
  have row_26 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_27)
  -- chapter_152_line_25: GL tag disintegration.
  have row_25 : (f m p) := by
    exact row_34.1.2
  -- chapter_152_line_24: GL tag implication.
  have row_24 : (mul two zero m) := by
    apply row_49
    exact row_46
    exact row_42
    exact row_38
  -- chapter_152_line_23: GL tag equality1.
  have row_23 : (mul two zero zero) := by
    have equality_source := row_24
    have equality_step_1 := row_46
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_152_line_22: GL tag implication.
  have row_22 : (gl_existence1 N m zero add) := by
    apply row_59
    exact row_38
    exact row_63
  -- chapter_152_line_21: GL tag expansion.
  have row_21 : (¬ (∀ (z : α), ((N z) → (¬ (add m zero z))))) := by
    simpa only [gl_existence1] using (row_22)
  have exists_row_21 : ∃ (z : α), ((N z) ∧ (add m zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_21
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_21⟩ := exists_row_21
  -- chapter_152_line_20: GL tag disintegration.
  have row_20 : (add m zero z) := by
    exact witness_row_21.2
  -- chapter_152_line_19: GL tag implication.
  have row_19 : (m = z) := by
    apply row_57
    exact row_38
    exact row_20
  -- chapter_152_line_18: GL tag implication.
  have row_18 : (identity m z) := by
    apply row_68
    exact row_38
    exact row_19
  -- chapter_152_line_17: GL tag symmetry of equality.
  have row_17 : (z = m) := by
    exact Eq.symm row_19
  -- chapter_152_line_16: GL tag equality1.
  have row_16 : (identity zero m) := by
    have equality_source := row_18
    have equality_step_1 := row_46
    have equality_step_2 := row_17
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize m = equality_name_1
    generalize zero = equality_name_2
    generalize z = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  -- chapter_152_line_15: GL tag implication.
  have row_15 : (f zero m) := by
    apply row_32
    exact row_16
  -- chapter_152_line_14: GL tag implication.
  have row_14 : (X m) := by
    apply row_26
    exact row_25
  -- chapter_152_line_13: GL tag equality1.
  have row_13 : (X zero) := by
    have equality_source := row_14
    have equality_step_1 := row_46
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_152_line_12: GL tag equality1.
  have row_12 : (f zero p) := by
    have equality_source := row_25
    have equality_step_1 := row_46
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_152_line_11: GL tag implication.
  have row_11 : (m = p) := by
    apply row_28
    exact row_13
    exact row_15
    exact row_12
  -- chapter_152_line_10: GL tag symmetry of equality.
  have row_10 : (zero = m) := by
    exact Eq.symm row_46
  -- chapter_152_line_9: GL tag equality2.
  have row_9 : (zero = p) := by
    exact Eq.trans row_10 row_11
  -- chapter_152_line_8: GL tag expansion for integration.
  have row_8 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_152_line_7_rule: GL tag reformulation for integration and.
  have row_7_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_152_line_7: GL tag reformulation for integration and.
  have row_7 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_7_rule
  -- chapter_152_line_6: GL tag expansion.
  have row_6 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_7)
  -- chapter_152_line_5: GL tag implication.
  have row_5 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_6
    exact row_65
    exact row_67
  have rule_row_4 := peano_source_043 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_152_line_4: GL tag implication.
  have row_4 : (mul m y c) := by
    apply rule_row_4
    exact row_48
  -- chapter_152_line_3: GL tag equality1.
  have row_3 : (mul zero y c) := by
    have equality_source := row_4
    have equality_step_1 := row_46
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize zero = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_2 := peano_source_042 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_152_line_2: GL tag implication.
  have row_2 : (zero = c) := by
    apply rule_row_2
    exact row_3
  -- chapter_152_line_1: GL tag equality1.
  have row_1 : (mul two p c) := by
    have equality_source := row_23
    have equality_step_1 := row_2
    have equality_step_2 := row_9
    revert equality_source
    revert equality_step_2
    revert equality_step_1
    generalize zero = equality_name_1
    generalize c = equality_name_2
    generalize p = equality_name_3
    intro equality_step_1
    cases equality_step_1
    intro equality_step_2
    cases equality_step_2
    intro equality_source
    exact equality_source
  exact row_1

private theorem gauss_source_087_check_induction_condition
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    (m : α)
    (p : α)
    (previous : α)
    (y : α)
    (assumption_139 : (mul y m c))
    (assumption_138 : (gl_fold N succ add add identity zero m p))
    (assumption_137 : (succ m y))
    (assumption_136 : (succ previous m))
    (assumption_135 : (∀ («ỹ» : α) («c̃» : α), ((mul «ỹ» previous «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero previous «p̃») → ((succ previous «ỹ») → (mul two «p̃» «c̃»)))))))
    : (mul two p c) := by
  -- chapter_153_line_170: GL tag task formulation.
  have row_170 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_153_line_169: GL tag expansion.
  have row_169 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_170)
  -- chapter_153_line_168: GL tag disintegration.
  have row_168 : (gl_identity N identity) := by
    exact row_169.2
  -- chapter_153_line_167: GL tag expansion.
  have row_167 : (((gl_implication0 identity N) ∧ (gl_implication30 identity)) ∧ (gl_implication31 N identity)) := by
    simpa only [gl_identity] using (row_168)
  -- chapter_153_line_166: GL tag disintegration.
  have row_166 : (gl_implication31 N identity) := by
    exact row_167.2
  -- chapter_153_line_165: GL tag expansion.
  have row_165 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((«x̃» = «ỹ») → (identity «x̃» «ỹ»))))) := by
    simpa only [gl_implication31] using (row_166)
  -- chapter_153_line_164: GL tag disintegration.
  have row_164 : (succ one two) := by
    exact row_169.1.2
  -- chapter_153_line_163: GL tag disintegration.
  have row_163 : (succ zero one) := by
    exact row_169.1.1.2
  -- chapter_153_line_162: GL tag disintegration.
  have row_162 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_169.1.1.1
  -- chapter_153_line_161: GL tag expansion.
  have row_161 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_162)
  -- chapter_153_line_160: GL tag disintegration.
  have row_160 : (gl_implication24 N succ add) := by
    exact row_161.1.1.1.1.1.2
  -- chapter_153_line_159: GL tag expansion.
  have row_159 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («z̃» : α), ((succ «c̃» «z̃») → (add «ã» «ỹ» «z̃»))))))))) := by
    simpa only [gl_implication24] using (row_160)
  -- chapter_153_line_158: GL tag disintegration.
  have row_158 : (gl_implication23 N succ add) := by
    exact row_161.1.1.1.1.1.1.2
  -- chapter_153_line_157: GL tag expansion.
  have row_157 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_158)
  -- chapter_153_line_156: GL tag disintegration.
  have row_156 : (N zero) := by
    exact row_161.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_153_line_155: GL tag disintegration.
  have row_155 : (gl_fXYZ add N N N) := by
    exact row_161.1.1.1.1.1.1.1.1.1.2
  -- chapter_153_line_154: GL tag expansion.
  have row_154 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_155)
  -- chapter_153_line_153: GL tag disintegration.
  have row_153 : (gl_implication18 N N N add) := by
    exact row_154.1.2
  -- chapter_153_line_152: GL tag expansion.
  have row_152 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_153)
  -- chapter_153_line_151: GL tag disintegration.
  have row_151 : (gl_implication21 N zero add) := by
    exact row_161.1.1.1.1.1.1.1.1.2
  -- chapter_153_line_150: GL tag expansion.
  have row_150 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_151)
  -- chapter_153_line_149: GL tag disintegration.
  have row_149 : (gl_fXY succ N N) := by
    exact row_161.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_153_line_148: GL tag expansion.
  have row_148 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_149)
  -- chapter_153_line_147: GL tag disintegration.
  have row_147 : (gl_implication0 succ N) := by
    exact row_148.1.1.1
  -- chapter_153_line_146: GL tag expansion.
  have row_146 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «x̃»))) := by
    simpa only [gl_implication0] using (row_147)
  -- chapter_153_line_145: GL tag disintegration.
  have row_145 : (gl_implication1 succ N) := by
    exact row_148.1.1.2
  -- chapter_153_line_144: GL tag expansion.
  have row_144 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_145)
  -- chapter_153_line_143: GL tag disintegration.
  have row_143 : (gl_fXYZ mul N N N) := by
    exact row_161.1.1.1.1.2
  -- chapter_153_line_142: GL tag expansion.
  have row_142 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_143)
  -- chapter_153_line_141: GL tag disintegration.
  have row_141 : (gl_implication18 N N N mul) := by
    exact row_142.1.2
  -- chapter_153_line_140: GL tag expansion.
  have row_140 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_141)
  -- chapter_153_line_139: GL tag task formulation.
  have row_139 : (mul y m c) := by
    exact assumption_139
  -- chapter_153_line_138: GL tag task formulation.
  have row_138 : (gl_fold N succ add add identity zero m p) := by
    exact assumption_138
  -- chapter_153_line_137: GL tag task formulation.
  have row_137 : (succ m y) := by
    exact assumption_137
  -- chapter_153_line_136: GL tag recursion.
  have row_136 : (succ previous m) := by
    exact assumption_136
  -- chapter_153_line_135: GL tag recursion.
  have row_135 : (∀ («ỹ» : α) («c̃» : α), ((mul «ỹ» previous «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero previous «p̃») → ((succ previous «ỹ») → (mul two «p̃» «c̃»)))))) := by
    exact assumption_135
  -- chapter_153_line_134: GL tag expansion.
  have row_134 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_existence2 X N zero identity m p succ add))))) := by
    simpa only [gl_fold] using (row_138)
  have exists_row_134 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_existence2 X N zero identity m p succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_134
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_134⟩ := exists_row_134
  -- chapter_153_line_133: GL tag disintegration.
  have row_133 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_134.2
  -- chapter_153_line_132: GL tag expansion.
  have row_132 : (¬ (∀ (f : GLBinaryRelation α), ((gl_fXY f X N) → (¬ (gl_and0 zero identity f m p X succ add))))) := by
    simpa only [gl_existence2] using (row_133)
  have exists_row_132 : ∃ (f : GLBinaryRelation α), ((gl_fXY f X N) ∧ (gl_and0 zero identity f m p X succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_132
      intro f counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨f, counterexample_premise_0, counterexample_head⟩
  obtain ⟨f, witness_row_132⟩ := exists_row_132
  -- chapter_153_line_131: GL tag disintegration.
  have row_131 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_132.2
  -- chapter_153_line_130: GL tag expansion.
  have row_130 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_131)
  -- chapter_153_line_129: GL tag disintegration.
  have row_129 : (gl_implication58 zero identity f) := by
    exact row_130.1.1
  -- chapter_153_line_128: GL tag expansion.
  have row_128 : (∀ («ỹ» : α), ((identity zero «ỹ») → (f zero «ỹ»))) := by
    simpa only [gl_implication58] using (row_129)
  -- chapter_153_line_127: GL tag disintegration.
  have row_127 : (f m p) := by
    exact row_130.1.2
  -- chapter_153_line_126: GL tag disintegration.
  have row_126 : (gl_fXY f X N) := by
    exact witness_row_132.1
  -- chapter_153_line_125: GL tag expansion.
  have row_125 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_126)
  -- chapter_153_line_124: GL tag disintegration.
  have row_124 : (gl_implication0 f X) := by
    exact row_125.1.1.1
  -- chapter_153_line_123: GL tag expansion.
  have row_123 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (X «x̃»))) := by
    simpa only [gl_implication0] using (row_124)
  -- chapter_153_line_122: GL tag disintegration.
  have row_122 : (gl_interval N add zero m X) := by
    exact witness_row_134.1
  -- chapter_153_line_121: GL tag expansion.
  have row_121 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_122)
  -- chapter_153_line_120: GL tag disintegration.
  have row_120 : (N m) := by
    exact row_121.2
  -- chapter_153_line_119: GL tag disintegration.
  have row_119 : (gl_implication59 X succ f identity add) := by
    exact row_130.2
  -- chapter_153_line_118: GL tag expansion.
  have row_118 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → ((X «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → (∀ («t̃» : α), ((identity «ỹ» «t̃») → (∀ («c̃» : α), ((add «z̃» «t̃» «c̃») → (f «ỹ» «c̃»)))))))))))) := by
    simpa only [gl_implication59] using (row_119)
  -- chapter_153_line_117: GL tag disintegration.
  have row_117 : (gl_implication7 X f) := by
    exact row_125.2
  -- chapter_153_line_116: GL tag expansion.
  have row_116 : (∀ («x̃» : α), ((X «x̃») → (∀ («ỹ» : α), ((f «x̃» «ỹ») → (∀ («z̃» : α), ((f «x̃» «z̃») → («ỹ» = «z̃»))))))) := by
    simpa only [gl_implication7] using (row_117)
  -- chapter_153_line_115: GL tag implication.
  have row_115 : (X m) := by
    apply row_123
    exact row_127
  -- chapter_153_line_114: GL tag theorem.
  have row_114 := gauss_source_081 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_153_line_113: GL tag implication.
  have row_113 : (gl_existence7 N add X previous zero) := by
    apply row_114
    exact row_136
    exact row_122
  -- chapter_153_line_112: GL tag expansion.
  have row_112 : (¬ (∀ (M : GLSet α), ((gl_limitSet N add X previous M) → (¬ (gl_interval N add zero previous M))))) := by
    simpa only [gl_existence7] using (row_113)
  have exists_row_112 : ∃ (M : GLSet α), ((gl_limitSet N add X previous M) ∧ (gl_interval N add zero previous M)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_112
      intro M counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨M, counterexample_premise_0, counterexample_head⟩
  obtain ⟨M, witness_row_112⟩ := exists_row_112
  -- chapter_153_line_111: GL tag disintegration.
  have row_111 : (gl_limitSet N add X previous M) := by
    exact witness_row_112.1
  -- chapter_153_line_110: GL tag expansion.
  have row_110 : (((gl_subset M X) ∧ (gl_implication42 M N add previous)) ∧ (gl_implication79 X N add previous M)) := by
    simpa only [gl_limitSet] using (row_111)
  -- chapter_153_line_109: GL tag disintegration.
  have row_109 : (gl_implication42 M N add previous) := by
    exact row_110.1.2
  -- chapter_153_line_108: GL tag expansion.
  have row_108 : (∀ («ñ» : α), ((M «ñ») → (gl_preorder N add «ñ» previous))) := by
    simpa only [gl_implication42] using (row_109)
  -- chapter_153_line_107: GL tag disintegration.
  have row_107 : (gl_subset M X) := by
    exact row_110.1.1
  -- chapter_153_line_106: GL tag expansion.
  have row_106 : (∀ («x̃» : α), ((M «x̃») → (X «x̃»))) := by
    simpa only [gl_subset] using (row_107)
  -- chapter_153_line_105: GL tag disintegration.
  have row_105 : (gl_interval N add zero previous M) := by
    exact witness_row_112.2
  -- chapter_153_line_104: GL tag expansion.
  have row_104 : (((((gl_implication41 M N add zero) ∧ (gl_implication42 M N add previous)) ∧ (gl_implication43 N add zero previous M)) ∧ (N zero)) ∧ (N previous)) := by
    simpa only [gl_interval] using (row_105)
  -- chapter_153_line_103: GL tag disintegration.
  have row_103 : (gl_implication41 M N add zero) := by
    exact row_104.1.1.1.1
  -- chapter_153_line_102: GL tag expansion.
  have row_102 : (∀ («m̃» : α), ((M «m̃») → (gl_preorder N add zero «m̃»))) := by
    simpa only [gl_implication41] using (row_103)
  -- chapter_153_line_101: GL tag theorem.
  have row_101 := gauss_source_076 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_153_line_100: GL tag theorem.
  have row_100 := gauss_source_084 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_153_line_99: GL tag implication.
  have row_99 : (gl_sequence N add zero m f) := by
    apply row_100
    exact row_126
    exact row_122
  -- chapter_153_line_98: GL tag theorem.
  have row_98 := gauss_source_083 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_153_line_97: GL tag implication.
  have row_97 : (gl_existence11 N add previous f zero) := by
    apply row_98
    exact row_136
    exact row_99
  -- chapter_153_line_96: GL tag implication.
  have row_96 : (gl_existence1 N m zero add) := by
    apply row_152
    exact row_120
    exact row_156
  -- chapter_153_line_95: GL tag expansion.
  have row_95 : (¬ (∀ (z : α), ((N z) → (¬ (add m zero z))))) := by
    simpa only [gl_existence1] using (row_96)
  have exists_row_95 : ∃ (z : α), ((N z) ∧ (add m zero z)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_95
      intro z counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨z, counterexample_premise_0, counterexample_head⟩
  obtain ⟨z, witness_row_95⟩ := exists_row_95
  -- chapter_153_line_94: GL tag disintegration.
  have row_94 : (add m zero z) := by
    exact witness_row_95.2
  -- chapter_153_line_93: GL tag implication.
  have row_93 : (m = z) := by
    apply row_150
    exact row_120
    exact row_94
  -- chapter_153_line_92: GL tag implication.
  have row_92 : (identity m z) := by
    apply row_165
    exact row_120
    exact row_93
  -- chapter_153_line_91: GL tag expansion.
  have row_91 : (¬ (∀ (g : GLBinaryRelation α), ((gl_limitSequence N add previous f g) → (¬ (gl_sequence N add zero previous g))))) := by
    simpa only [gl_existence11] using (row_97)
  have exists_row_91 : ∃ (g : GLBinaryRelation α), ((gl_limitSequence N add previous f g) ∧ (gl_sequence N add zero previous g)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_91
      intro g counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨g, counterexample_premise_0, counterexample_head⟩
  obtain ⟨g, witness_row_91⟩ := exists_row_91
  -- chapter_153_line_90: GL tag disintegration.
  have row_90 : (gl_limitSequence N add previous f g) := by
    exact witness_row_91.1
  -- chapter_153_line_89: GL tag expansion.
  have row_89 : (((gl_implication74 g N add previous) ∧ (gl_implication75 g f)) ∧ (gl_implication76 N add previous f g)) := by
    simpa only [gl_limitSequence] using (row_90)
  -- chapter_153_line_88: GL tag disintegration.
  have row_88 : (gl_implication76 N add previous f g) := by
    exact row_89.2
  -- chapter_153_line_87: GL tag expansion.
  have row_87 : (∀ («ñ» : α), ((gl_preorder N add «ñ» previous) → (∀ («ỹ» : α), ((f «ñ» «ỹ») → (g «ñ» «ỹ»))))) := by
    simpa only [gl_implication76] using (row_88)
  -- chapter_153_line_86: GL tag disintegration.
  have row_86 : (gl_sequence N add zero previous g) := by
    exact witness_row_91.2
  -- chapter_153_line_85: GL tag disintegration.
  have row_85 : (gl_implication75 g f) := by
    exact row_89.1.2
  -- chapter_153_line_84: GL tag expansion.
  have row_84 : (∀ («x̃» : α) («ỹ» : α), ((g «x̃» «ỹ») → (f «x̃» «ỹ»))) := by
    simpa only [gl_implication75] using (row_85)
  -- chapter_153_line_83: GL tag implication.
  have row_83 : (N previous) := by
    apply row_146
    exact row_136
  -- chapter_153_line_82: GL tag implication.
  have row_82 : (gl_existence1 N previous zero add) := by
    apply row_152
    exact row_83
    exact row_156
  -- chapter_153_line_81: GL tag expansion.
  have row_81 : (¬ (∀ (x : α), ((N x) → (¬ (add previous zero x))))) := by
    simpa only [gl_existence1] using (row_82)
  have exists_row_81 : ∃ (x : α), ((N x) ∧ (add previous zero x)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_81
      intro x counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨x, counterexample_premise_0, counterexample_head⟩
  obtain ⟨x, witness_row_81⟩ := exists_row_81
  -- chapter_153_line_80: GL tag disintegration.
  have row_80 : (add previous zero x) := by
    exact witness_row_81.2
  -- chapter_153_line_79: GL tag implication.
  have row_79 : (previous = x) := by
    apply row_150
    exact row_83
    exact row_80
  -- chapter_153_line_78: GL tag equality1.
  have row_78 : (gl_interval N add zero x M) := by
    have equality_source := row_105
    have equality_step_1 := row_79
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_153_line_77: GL tag implication.
  have row_77 : (M x) := by
    apply row_101
    exact row_78
  -- chapter_153_line_76: GL tag implication.
  have row_76 : (X x) := by
    apply row_106
    exact row_77
  -- chapter_153_line_75: GL tag theorem.
  have row_75 := gauss_source_085 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_153_line_74: GL tag implication.
  have row_74 : (M previous) := by
    apply row_101
    exact row_105
  -- chapter_153_line_73: GL tag implication.
  have row_73 : (gl_existence1 N m previous mul) := by
    apply row_140
    exact row_120
    exact row_83
  -- chapter_153_line_72: GL tag equality1.
  have row_72 : (gl_sequence N add zero x g) := by
    have equality_source := row_86
    have equality_step_1 := row_79
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_153_line_71: GL tag implication.
  have row_71 : (gl_fXY g M N) := by
    apply row_75
    exact row_78
    exact row_72
  -- chapter_153_line_70: GL tag expansion.
  have row_70 : ((((gl_implication0 g M) ∧ (gl_implication1 g N)) ∧ (gl_implication6 M N g)) ∧ (gl_implication7 M g)) := by
    simpa only [gl_fXY] using (row_71)
  -- chapter_153_line_69: GL tag disintegration.
  have row_69 : (gl_implication6 M N g) := by
    exact row_70.1.2
  -- chapter_153_line_68: GL tag expansion.
  have row_68 : (∀ («x̃» : α), ((M «x̃») → (gl_existence0 N «x̃» g))) := by
    simpa only [gl_implication6] using (row_69)
  -- chapter_153_line_67: GL tag implication.
  have row_67 : (gl_existence0 N previous g) := by
    apply row_68
    exact row_74
  -- chapter_153_line_66: GL tag expansion.
  have row_66 : (¬ (∀ (b : α), ((N b) → (¬ (g previous b))))) := by
    simpa only [gl_existence0] using (row_67)
  have exists_row_66 : ∃ (b : α), ((N b) ∧ (g previous b)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_66
      intro b counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨b, counterexample_premise_0, counterexample_head⟩
  obtain ⟨b, witness_row_66⟩ := exists_row_66
  -- chapter_153_line_65: GL tag disintegration.
  have row_65 : (N b) := by
    exact witness_row_66.1
  -- chapter_153_line_64: GL tag disintegration.
  have row_64 : (g previous b) := by
    exact witness_row_66.2
  -- chapter_153_line_63: GL tag expansion for integration.
  have row_63 : ((gl_existence2 M N zero identity previous b succ add) ↔ (¬ (∀ (g : GLBinaryRelation α), ((gl_fXY g M N) → (¬ (gl_and0 zero identity g previous b M succ add)))))) := by
    exact Iff.rfl
  -- chapter_153_line_62_rule: GL tag reformulation for integration >[].
  have row_62_rule : ((gl_fXY g M N) → ((gl_and0 zero identity g previous b M succ add) → (gl_existence2 M N zero identity previous b succ add))) := by
    intro integration_premise_1
    intro integration_premise_2
    apply (row_63).2
    intro universal_counterexample
    exact universal_counterexample g integration_premise_1 integration_premise_2
  -- chapter_153_line_62: GL tag reformulation for integration >[].
  have row_62 : (gl_implication62 g M N zero identity previous b succ add) := by
    simpa only [gl_implication62] using row_62_rule
  -- chapter_153_line_61: GL tag expansion.
  have row_61 : ((gl_fXY g M N) → ((gl_and0 zero identity g previous b M succ add) → (gl_existence2 M N zero identity previous b succ add))) := by
    simpa only [gl_implication62] using (row_62)
  -- chapter_153_line_60: GL tag implication.
  have row_60 : (gl_preorder N add zero previous) := by
    apply row_102
    exact row_74
  -- chapter_153_line_59: GL tag expansion for integration.
  have row_59 : ((gl_and0 zero identity g previous b M succ add) ↔ (((gl_implication58 zero identity g) ∧ (g previous b)) ∧ (gl_implication59 M succ g identity add))) := by
    exact Iff.rfl
  -- chapter_153_line_58_rule: GL tag reformulation for integration and.
  have row_58_rule : ((gl_implication58 zero identity g) → ((g previous b) → ((gl_implication59 M succ g identity add) → (gl_and0 zero identity g previous b M succ add)))) := by
    intro integration_premise_1
    intro integration_premise_2
    intro integration_premise_3
    simp only [gl_and0]
    exact ⟨⟨integration_premise_1, integration_premise_2⟩, integration_premise_3⟩
  -- chapter_153_line_58: GL tag reformulation for integration and.
  have row_58 : (gl_implication60 zero identity g previous b M succ add) := by
    simpa only [gl_implication60] using row_58_rule
  -- chapter_153_line_57: GL tag expansion.
  have row_57 : ((gl_implication58 zero identity g) → ((g previous b) → ((gl_implication59 M succ g identity add) → (gl_and0 zero identity g previous b M succ add)))) := by
    simpa only [gl_implication60] using (row_58)
  -- chapter_153_line_56: GL tag expansion for integration.
  have row_56 : ((gl_implication58 zero identity g) ↔ (∀ (t₁ : α), ((identity zero t₁) → (g zero t₁)))) := by
    exact Iff.rfl
  -- chapter_153_line_55: GL tag premise element.
  have row_55 : (∀ (t₁ : α), ((identity zero t₁) → (identity zero t₁))) := by
    intro t₁
    intro scope_premise_1
    exact scope_premise_1
  -- chapter_153_line_54: GL tag implication.
  have row_54 : (∀ (t₁ : α), ((identity zero t₁) → (f zero t₁))) := by
    intro t₁
    intro scope_premise_1
    have scoped_fact_2 := row_55 t₁ scope_premise_1
    apply row_128
    exact scoped_fact_2
  -- chapter_153_line_53: GL tag implication.
  have row_53 : (∀ (t₁ : α), ((identity zero t₁) → (g zero t₁))) := by
    intro t₁
    intro scope_premise_1
    have scoped_fact_3 := row_54 t₁ scope_premise_1
    apply row_87
    exact row_60
    exact scoped_fact_3
  -- chapter_153_line_52: GL tag validity name.
  have row_52 : (gl_implication58 zero identity g) := by
    simpa only [gl_implication58] using (row_53)
  -- chapter_153_line_51: GL tag expansion for integration.
  have row_51 : ((gl_implication59 M succ g identity add) ↔ (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (g t u))))))))))))) := by
    exact Iff.rfl
  -- chapter_153_line_50: GL tag premise element.
  have row_50 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (M t)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_3
  -- chapter_153_line_49: GL tag implication.
  have row_49 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (X t)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_50 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_106
    exact scoped_fact_2
  -- chapter_153_line_48: GL tag premise element.
  have row_48 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (M x₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_1
  -- chapter_153_line_47: GL tag implication.
  have row_47 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (X x₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_48 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_106
    exact scoped_fact_2
  -- chapter_153_line_46: GL tag premise element.
  have row_46 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (g x₁ y₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_4
  -- chapter_153_line_45: GL tag implication.
  have row_45 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (f x₁ y₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_46 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_84
    exact scoped_fact_2
  -- chapter_153_line_44: GL tag premise element.
  have row_44 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (identity t z₁)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_5
  -- chapter_153_line_43: GL tag premise element.
  have row_43 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (add y₁ z₁ u)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_6
  -- chapter_153_line_42: GL tag premise element.
  have row_42 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (succ x₁ t)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    exact scope_premise_2
  -- chapter_153_line_41: GL tag implication.
  have row_41 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (f t u)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_47 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_3 := row_42 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_4 := row_49 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_5 := row_45 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_6 := row_44 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_7 := row_43 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_118
    exact scoped_fact_2
    exact scoped_fact_3
    exact scoped_fact_4
    exact scoped_fact_5
    exact scoped_fact_6
    exact scoped_fact_7
  -- chapter_153_line_40: GL tag implication.
  have row_40 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (gl_preorder N add t previous)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_50 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_108
    exact scoped_fact_2
  -- chapter_153_line_39: GL tag implication.
  have row_39 : (∀ (x₁ : α), ((M x₁) → (∀ (t : α), ((succ x₁ t) → ((M t) → (∀ (y₁ : α), ((g x₁ y₁) → (∀ (z₁ : α), ((identity t z₁) → (∀ (u : α), ((add y₁ z₁ u) → (g t u)))))))))))) := by
    intro x₁
    intro scope_premise_1
    intro t
    intro scope_premise_2
    intro scope_premise_3
    intro y₁
    intro scope_premise_4
    intro z₁
    intro scope_premise_5
    intro u
    intro scope_premise_6
    have scoped_fact_2 := row_40 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    have scoped_fact_3 := row_41 x₁ scope_premise_1 t scope_premise_2 scope_premise_3 y₁ scope_premise_4 z₁ scope_premise_5 u scope_premise_6
    apply row_87
    exact scoped_fact_2
    exact scoped_fact_3
  -- chapter_153_line_38: GL tag validity name.
  have row_38 : (gl_implication59 M succ g identity add) := by
    simpa only [gl_implication59] using (row_39)
  -- chapter_153_line_37: GL tag implication.
  have row_37 : (gl_and0 zero identity g previous b M succ add) := by
    apply row_57
    exact row_52
    exact row_64
    exact row_38
  -- chapter_153_line_36: GL tag implication.
  have row_36 : (gl_existence2 M N zero identity previous b succ add) := by
    apply row_61
    exact row_71
    exact row_37
  -- chapter_153_line_35: GL tag expansion for integration.
  have row_35 : ((gl_fold N succ add add identity zero previous b) ↔ (¬ (∀ (M : GLSet α), ((gl_interval N add zero previous M) → (¬ (gl_existence2 M N zero identity previous b succ add)))))) := by
    exact Iff.rfl
  -- chapter_153_line_34_rule: GL tag reformulation for integration >[].
  have row_34_rule : ((gl_interval N add zero previous M) → ((gl_existence2 M N zero identity previous b succ add) → (gl_fold N succ add add identity zero previous b))) := by
    intro integration_premise_1
    intro integration_premise_2
    apply (row_35).2
    intro universal_counterexample
    exact universal_counterexample M integration_premise_1 integration_premise_2
  -- chapter_153_line_34: GL tag reformulation for integration >[].
  have row_34 : (gl_implication66 N add zero previous M identity b succ add) := by
    simpa only [gl_implication66] using row_34_rule
  -- chapter_153_line_33: GL tag expansion.
  have row_33 : ((gl_interval N add zero previous M) → ((gl_existence2 M N zero identity previous b succ add) → (gl_fold N succ add add identity zero previous b))) := by
    simpa only [gl_implication66] using (row_34)
  -- chapter_153_line_32: GL tag implication.
  have row_32 : (gl_fold N succ add add identity zero previous b) := by
    apply row_33
    exact row_105
    exact row_36
  -- chapter_153_line_31: GL tag expansion.
  have row_31 : (¬ (∀ (e : α), ((N e) → (¬ (mul m previous e))))) := by
    simpa only [gl_existence1] using (row_73)
  have exists_row_31 : ∃ (e : α), ((N e) ∧ (mul m previous e)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_31
      intro e counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨e, counterexample_premise_0, counterexample_head⟩
  obtain ⟨e, witness_row_31⟩ := exists_row_31
  -- chapter_153_line_30: GL tag disintegration.
  have row_30 : (mul m previous e) := by
    exact witness_row_31.2
  -- chapter_153_line_29: GL tag implication.
  have row_29 : (mul two b e) := by
    apply row_135
    exact row_30
    exact row_32
    exact row_136
  -- chapter_153_line_28: GL tag implication.
  have row_28 : (gl_existence1 N b m add) := by
    apply row_152
    exact row_65
    exact row_120
  -- chapter_153_line_27: GL tag equality1.
  have row_27 : (g x b) := by
    have equality_source := row_64
    have equality_step_1 := row_79
    revert equality_source
    revert equality_step_1
    generalize previous = equality_name_1
    generalize x = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_153_line_26: GL tag implication.
  have row_26 : (f x b) := by
    apply row_84
    exact row_27
  -- chapter_153_line_25: GL tag implication.
  have row_25 : (N two) := by
    apply row_144
    exact row_164
  -- chapter_153_line_24: GL tag implication.
  have row_24 : (gl_existence1 N m two mul) := by
    apply row_140
    exact row_120
    exact row_25
  -- chapter_153_line_23: GL tag expansion.
  have row_23 : (¬ (∀ (d : α), ((N d) → (¬ (mul m two d))))) := by
    simpa only [gl_existence1] using (row_24)
  have exists_row_23 : ∃ (d : α), ((N d) ∧ (mul m two d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_23
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_23⟩ := exists_row_23
  -- chapter_153_line_22: GL tag disintegration.
  have row_22 : (mul m two d) := by
    exact witness_row_23.2
  -- chapter_153_line_21: GL tag expansion for integration.
  have row_21 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_153_line_20_rule: GL tag reformulation for integration and.
  have row_20_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_153_line_20: GL tag reformulation for integration and.
  have row_20 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_20_rule
  -- chapter_153_line_19: GL tag expansion.
  have row_19 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_20)
  -- chapter_153_line_18: GL tag implication.
  have row_18 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_19
    exact row_162
    exact row_163
  have rule_row_17 := peano_source_043 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_153_line_17: GL tag implication.
  have row_17 : (mul m y c) := by
    apply rule_row_17
    exact row_139
  have rule_row_16 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_153_line_16: GL tag implication.
  have row_16 : (add previous one m) := by
    apply rule_row_16
    exact row_136
  -- chapter_153_line_15: GL tag implication grouping.
  have row_15 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (gl_and20 «x̃» N «ỹ» N))) := by
    have auxiliary_source_1 := row_146
    have auxiliary_source_2 := row_144
    intro auxiliary_argument_1
    intro auxiliary_argument_2
    intro auxiliary_premise
    exact ⟨(auxiliary_source_1 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise), (auxiliary_source_2 auxiliary_argument_1 auxiliary_argument_2 auxiliary_premise)⟩
  -- chapter_153_line_14: GL tag implication.
  have row_14 : (gl_and20 zero N one N) := by
    apply row_15
    exact row_163
  -- chapter_153_line_13: GL tag expansion.
  have row_13 : ((N zero) ∧ (N one)) := by
    simpa only [gl_and20] using (row_14)
  -- chapter_153_line_12: GL tag disintegration.
  have row_12 : (N one) := by
    exact row_13.2
  -- chapter_153_line_11: GL tag implication.
  have row_11 : (add previous two y) := by
    apply row_159
    exact row_12
    exact row_164
    exact row_16
    exact row_137
  have rule_row_10 := peano_source_019 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_153_line_10: GL tag implication.
  have row_10 : (add e d c) := by
    apply rule_row_10
    exact row_30
    exact row_22
    exact row_17
    exact row_11
  -- chapter_153_line_9: GL tag implication.
  have row_9 : (succ x m) := by
    apply row_157
    exact row_156
    exact row_163
    exact row_80
    exact row_16
  -- chapter_153_line_8: GL tag expansion.
  have row_8 : (¬ (∀ (a : α), ((N a) → (¬ (add b m a))))) := by
    simpa only [gl_existence1] using (row_28)
  have exists_row_8 : ∃ (a : α), ((N a) ∧ (add b m a)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_8
      intro a counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨a, counterexample_premise_0, counterexample_head⟩
  obtain ⟨a, witness_row_8⟩ := exists_row_8
  -- chapter_153_line_7: GL tag disintegration.
  have row_7 : (add b m a) := by
    exact witness_row_8.2
  -- chapter_153_line_6: GL tag equality1.
  have row_6 : (add b z a) := by
    have equality_source := row_7
    have equality_step_1 := row_93
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize z = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_153_line_5: GL tag implication.
  have row_5 : (f m a) := by
    apply row_118
    exact row_76
    exact row_9
    exact row_115
    exact row_26
    exact row_92
    exact row_6
  -- chapter_153_line_4: GL tag implication.
  have row_4 : (a = p) := by
    apply row_116
    exact row_115
    exact row_5
    exact row_127
  -- chapter_153_line_3: GL tag equality1.
  have row_3 : (add b m p) := by
    have equality_source := row_7
    have equality_step_1 := row_4
    revert equality_source
    revert equality_step_1
    generalize a = equality_name_1
    generalize p = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  have rule_row_2 := peano_source_043 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_153_line_2: GL tag implication.
  have row_2 : (mul two m d) := by
    apply rule_row_2
    exact row_22
  have rule_row_1 := peano_source_018 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_153_line_1: GL tag implication.
  have row_1 : (mul two p c) := by
    apply rule_row_1
    exact row_10
    exact row_3
    exact row_29
    exact row_2
  exact row_1

theorem gauss_source_087
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (y : α) (m : α) (c : α), ((mul y m c) → (∀ (p : α), ((gl_fold N succ add add identity zero m p) → ((succ m y) → (mul two p c)))))) := by
  intro y
  intro m
  intro c
  intro premise_1
  intro p
  intro premise_2
  intro premise_3
  have inductionMember : N m := by
    have typingRule := gauss_source_087_induction_typing N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact typingRule m p premise_2
  have inductionZeroMember : N zero := by
    simp only [gl_AnchorGauss, gl_NaturalNumbers] at anchor
    exact anchor.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1.1
  have inductionBase : (∀ (y : α) (c : α), ((mul y zero c) → (∀ (p : α), ((gl_fold N succ add add identity zero zero p) → ((succ zero y) → (mul two p c)))))) := by
    intro y
    intro c
    intro base_premise_1
    intro p
    intro base_premise_2
    intro base_premise_3
    have zeroRule := gauss_source_087_check_zero N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact zeroRule c zero p y base_premise_1 base_premise_2 rfl
  have inductionStep :
      ∀ induction_n, N induction_n → (∀ (y : α) (c : α), ((mul y induction_n c) → (∀ (p : α), ((gl_fold N succ add add identity zero induction_n p) → ((succ induction_n y) → (mul two p c)))))) → ∀ induction_m, succ induction_n induction_m → (∀ (y : α) (c : α), ((mul y induction_m c) → (∀ (p : α), ((gl_fold N succ add add identity zero induction_m p) → ((succ induction_m y) → (mul two p c)))))) := by
    intro induction_n induction_n_member induction_hypothesis
    intro induction_m induction_successor
    intro y
    intro c
    intro step_premise_1
    intro p
    intro step_premise_2
    intro step_premise_3
    have step_induction_assumption_1 :
        (succ induction_n induction_m) := by
      exact induction_successor
    have step_induction_assumption_2 :
        (∀ («ỹ» : α) («c̃» : α), ((mul «ỹ» induction_n «c̃») → (∀ («p̃» : α), ((gl_fold N succ add add identity zero induction_n «p̃») → ((succ induction_n «ỹ») → (mul two «p̃» «c̃»)))))) := by
      intro «ỹ»
      intro «c̃»
      intro step_induction_assumption_2_premise_1
      intro «p̃»
      intro step_induction_assumption_2_premise_2
      intro step_induction_assumption_2_premise_3
      apply induction_hypothesis
      solve_by_elim* only [step_induction_assumption_2_premise_1, step_induction_assumption_2_premise_2, step_induction_assumption_2_premise_3]
    have stepRule := gauss_source_087_check_induction_condition N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
    exact stepRule c induction_m p induction_n y step_premise_1 step_premise_2 step_premise_3 step_induction_assumption_1 step_induction_assumption_2
  have inductionProperty : (∀ (y : α) (c : α), ((mul y m c) → (∀ (p : α), ((gl_fold N succ add add identity zero m p) → ((succ m y) → (mul two p c)))))) := by
    exact relationalInduction
      (fun induction_value => (∀ (y : α) (c : α), ((mul y induction_value c) → (∀ (p : α), ((gl_fold N succ add add identity zero induction_value p) → ((succ induction_value y) → (mul two p c)))))))
      m
      inductionBase
      inductionStep
      inductionMember
  exact inductionProperty y c premise_1 p premise_2 premise_3

theorem gauss_source_111
    {α : Type u}
    (N : GLSet α)
    (zero : α)
    (succ : GLBinaryRelation α)
    (add mul : GLTernaryRelation α)
    (one : α)
    (two : α)
    (identity : GLBinaryRelation α)
    (anchor : gl_AnchorGauss N zero succ add mul one two identity)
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
    : (∀ (m : α) (p : α), ((gl_fold N succ add add identity zero m p) → (∀ (y : α), ((succ m y) → (∀ (c : α), ((mul two p c) → (mul m y c))))))) := by
  intro m
  intro p
  intro premise_1
  intro y
  intro premise_2
  intro c
  intro premise_3
  -- chapter_177_line_66: GL tag task formulation.
  have row_66 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact anchor
  -- chapter_177_line_65: GL tag expansion.
  have row_65 : ((((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one)) ∧ (succ one two)) ∧ (gl_identity N identity)) := by
    simpa only [gl_AnchorGauss] using (row_66)
  -- chapter_177_line_64: GL tag disintegration.
  have row_64 : (succ one two) := by
    exact row_65.1.2
  -- chapter_177_line_63: GL tag disintegration.
  have row_63 : (succ zero one) := by
    exact row_65.1.1.2
  -- chapter_177_line_62: GL tag disintegration.
  have row_62 : (gl_NaturalNumbers N zero succ add mul) := by
    exact row_65.1.1.1
  -- chapter_177_line_61: GL tag expansion.
  have row_61 : ((((((((((((((N zero) ∧ (gl_fXY succ N N)) ∧ (gl_implication9 N zero succ)) ∧ (gl_implication10 N succ)) ∧ (gl_fXYZ add N N N)) ∧ (gl_implication21 N zero add)) ∧ (gl_implication22 N zero add)) ∧ (gl_implication23 N succ add)) ∧ (gl_implication24 N succ add)) ∧ (gl_fXYZ mul N N N)) ∧ (gl_implication25 N zero mul)) ∧ (gl_implication26 zero N mul)) ∧ (gl_implication27 N succ mul add)) ∧ (gl_implication28 N succ mul add)) := by
    simpa only [gl_NaturalNumbers] using (row_62)
  -- chapter_177_line_60: GL tag disintegration.
  have row_60 : (gl_implication23 N succ add) := by
    exact row_61.1.1.1.1.1.1.2
  -- chapter_177_line_59: GL tag expansion.
  have row_59 : (∀ («x̃» : α), ((N «x̃») → (∀ («ỹ» : α), ((succ «x̃» «ỹ») → (∀ («ã» : α) («c̃» : α), ((add «ã» «x̃» «c̃») → (∀ («d̃» : α), ((add «ã» «ỹ» «d̃») → (succ «c̃» «d̃»))))))))) := by
    simpa only [gl_implication23] using (row_60)
  -- chapter_177_line_58: GL tag disintegration.
  have row_58 : (N zero) := by
    exact row_61.1.1.1.1.1.1.1.1.1.1.1.1.1
  -- chapter_177_line_57: GL tag disintegration.
  have row_57 : (gl_fXYZ add N N N) := by
    exact row_61.1.1.1.1.1.1.1.1.1.2
  -- chapter_177_line_56: GL tag expansion.
  have row_56 : (((((gl_implication11 add N) ∧ (gl_implication12 add N)) ∧ (gl_implication13 add N)) ∧ (gl_implication18 N N N add)) ∧ (gl_implication19 N N add)) := by
    simpa only [gl_fXYZ] using (row_57)
  -- chapter_177_line_55: GL tag disintegration.
  have row_55 : (gl_implication18 N N N add) := by
    exact row_56.1.2
  -- chapter_177_line_54: GL tag expansion.
  have row_54 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» add))))) := by
    simpa only [gl_implication18] using (row_55)
  -- chapter_177_line_53: GL tag disintegration.
  have row_53 : (gl_implication21 N zero add) := by
    exact row_61.1.1.1.1.1.1.1.1.2
  -- chapter_177_line_52: GL tag expansion.
  have row_52 : (∀ («ã» : α), ((N «ã») → (∀ («c̃» : α), ((add «ã» zero «c̃») → («ã» = «c̃»))))) := by
    simpa only [gl_implication21] using (row_53)
  -- chapter_177_line_51: GL tag disintegration.
  have row_51 : (gl_fXY succ N N) := by
    exact row_61.1.1.1.1.1.1.1.1.1.1.1.1.2
  -- chapter_177_line_50: GL tag expansion.
  have row_50 : ((((gl_implication0 succ N) ∧ (gl_implication1 succ N)) ∧ (gl_implication6 N N succ)) ∧ (gl_implication7 N succ)) := by
    simpa only [gl_fXY] using (row_51)
  -- chapter_177_line_49: GL tag disintegration.
  have row_49 : (gl_implication1 succ N) := by
    exact row_50.1.1.2
  -- chapter_177_line_48: GL tag expansion.
  have row_48 : (∀ («x̃» : α) («ỹ» : α), ((succ «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_49)
  -- chapter_177_line_47: GL tag disintegration.
  have row_47 : (gl_fXYZ mul N N N) := by
    exact row_61.1.1.1.1.2
  -- chapter_177_line_46: GL tag expansion.
  have row_46 : (((((gl_implication11 mul N) ∧ (gl_implication12 mul N)) ∧ (gl_implication13 mul N)) ∧ (gl_implication18 N N N mul)) ∧ (gl_implication19 N N mul)) := by
    simpa only [gl_fXYZ] using (row_47)
  -- chapter_177_line_45: GL tag disintegration.
  have row_45 : (gl_implication19 N N mul) := by
    exact row_46.2
  -- chapter_177_line_44: GL tag expansion.
  have row_44 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (∀ («c̃» : α), ((mul «ã» «b̃» «c̃») → (∀ («d̃» : α), ((mul «ã» «b̃» «d̃») → («c̃» = «d̃»))))))))) := by
    simpa only [gl_implication19] using (row_45)
  -- chapter_177_line_43: GL tag disintegration.
  have row_43 : (gl_implication18 N N N mul) := by
    exact row_46.1.2
  -- chapter_177_line_42: GL tag expansion.
  have row_42 : (∀ («ã» : α), ((N «ã») → (∀ («b̃» : α), ((N «b̃») → (gl_existence1 N «ã» «b̃» mul))))) := by
    simpa only [gl_implication18] using (row_43)
  -- chapter_177_line_41: GL tag task formulation.
  have row_41 : (gl_fold N succ add add identity zero m p) := by
    exact premise_1
  -- chapter_177_line_40: GL tag task formulation.
  have row_40 : (succ m y) := by
    exact premise_2
  -- chapter_177_line_39: GL tag task formulation.
  have row_39 : (mul two p c) := by
    exact premise_3
  -- chapter_177_line_38: GL tag implication.
  have row_38 : (N y) := by
    apply row_48
    exact row_40
  -- chapter_177_line_37: GL tag implication.
  have row_37 : (N two) := by
    apply row_48
    exact row_64
  -- chapter_177_line_36: GL tag expansion.
  have row_36 : (¬ (∀ (X : GLSet α), ((gl_interval N add zero m X) → (¬ (gl_existence2 X N zero identity m p succ add))))) := by
    simpa only [gl_fold] using (row_41)
  have exists_row_36 : ∃ (X : GLSet α), ((gl_interval N add zero m X) ∧ (gl_existence2 X N zero identity m p succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_36
      intro X counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨X, counterexample_premise_0, counterexample_head⟩
  obtain ⟨X, witness_row_36⟩ := exists_row_36
  -- chapter_177_line_35: GL tag disintegration.
  have row_35 : (gl_interval N add zero m X) := by
    exact witness_row_36.1
  -- chapter_177_line_34: GL tag expansion.
  have row_34 : (((((gl_implication41 X N add zero) ∧ (gl_implication42 X N add m)) ∧ (gl_implication43 N add zero m X)) ∧ (N zero)) ∧ (N m)) := by
    simpa only [gl_interval] using (row_35)
  -- chapter_177_line_33: GL tag disintegration.
  have row_33 : (N m) := by
    exact row_34.2
  -- chapter_177_line_32: GL tag disintegration.
  have row_32 : (gl_existence2 X N zero identity m p succ add) := by
    exact witness_row_36.2
  -- chapter_177_line_31: GL tag expansion.
  have row_31 : (¬ (∀ (f : GLBinaryRelation α), ((gl_fXY f X N) → (¬ (gl_and0 zero identity f m p X succ add))))) := by
    simpa only [gl_existence2] using (row_32)
  have exists_row_31 : ∃ (f : GLBinaryRelation α), ((gl_fXY f X N) ∧ (gl_and0 zero identity f m p X succ add)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_31
      intro f counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨f, counterexample_premise_0, counterexample_head⟩
  obtain ⟨f, witness_row_31⟩ := exists_row_31
  -- chapter_177_line_30: GL tag disintegration.
  have row_30 : (gl_and0 zero identity f m p X succ add) := by
    exact witness_row_31.2
  -- chapter_177_line_29: GL tag expansion.
  have row_29 : (((gl_implication58 zero identity f) ∧ (f m p)) ∧ (gl_implication59 X succ f identity add)) := by
    simpa only [gl_and0] using (row_30)
  -- chapter_177_line_28: GL tag disintegration.
  have row_28 : (f m p) := by
    exact row_29.1.2
  -- chapter_177_line_27: GL tag disintegration.
  have row_27 : (gl_fXY f X N) := by
    exact witness_row_31.1
  -- chapter_177_line_26: GL tag expansion.
  have row_26 : ((((gl_implication0 f X) ∧ (gl_implication1 f N)) ∧ (gl_implication6 X N f)) ∧ (gl_implication7 X f)) := by
    simpa only [gl_fXY] using (row_27)
  -- chapter_177_line_25: GL tag disintegration.
  have row_25 : (gl_implication1 f N) := by
    exact row_26.1.1.2
  -- chapter_177_line_24: GL tag expansion.
  have row_24 : (∀ («x̃» : α) («ỹ» : α), ((f «x̃» «ỹ») → (N «ỹ»))) := by
    simpa only [gl_implication1] using (row_25)
  -- chapter_177_line_23: GL tag implication.
  have row_23 : (gl_existence1 N y m mul) := by
    apply row_42
    exact row_38
    exact row_33
  -- chapter_177_line_22: GL tag implication.
  have row_22 : (gl_existence1 N m zero add) := by
    apply row_54
    exact row_33
    exact row_58
  -- chapter_177_line_21: GL tag expansion.
  have row_21 : (¬ (∀ (n : α), ((N n) → (¬ (add m zero n))))) := by
    simpa only [gl_existence1] using (row_22)
  have exists_row_21 : ∃ (n : α), ((N n) ∧ (add m zero n)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_21
      intro n counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨n, counterexample_premise_0, counterexample_head⟩
  obtain ⟨n, witness_row_21⟩ := exists_row_21
  -- chapter_177_line_20: GL tag disintegration.
  have row_20 : (add m zero n) := by
    exact witness_row_21.2
  -- chapter_177_line_19: GL tag implication.
  have row_19 : (m = n) := by
    apply row_52
    exact row_33
    exact row_20
  -- chapter_177_line_18: GL tag expansion.
  have row_18 : (¬ (∀ (d : α), ((N d) → (¬ (mul y m d))))) := by
    simpa only [gl_existence1] using (row_23)
  have exists_row_18 : ∃ (d : α), ((N d) ∧ (mul y m d)) := by
      classical
      apply Classical.byContradiction
      intro no_counterexample
      apply row_18
      intro d counterexample_premise_0
      intro counterexample_head
      exact no_counterexample ⟨d, counterexample_premise_0, counterexample_head⟩
  obtain ⟨d, witness_row_18⟩ := exists_row_18
  -- chapter_177_line_17: GL tag disintegration.
  have row_17 : (mul y m d) := by
    exact witness_row_18.2
  -- chapter_177_line_16: GL tag implication.
  have row_16 : (N p) := by
    apply row_24
    exact row_28
  -- chapter_177_line_15: GL tag equality1.
  have row_15 : (mul y n d) := by
    have equality_source := row_17
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize n = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_177_line_14: GL tag expansion for integration.
  have row_14 : ((gl_AnchorPeano N zero succ add mul one) ↔ ((gl_NaturalNumbers N zero succ add mul) ∧ (succ zero one))) := by
    exact Iff.rfl
  -- chapter_177_line_13_rule: GL tag reformulation for integration and.
  have row_13_rule : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    intro integration_premise_1
    intro integration_premise_2
    simp only [gl_AnchorPeano]
    exact ⟨integration_premise_1, integration_premise_2⟩
  -- chapter_177_line_13: GL tag reformulation for integration and.
  have row_13 : (gl_implication36 N zero succ add mul one) := by
    simpa only [gl_implication36] using row_13_rule
  -- chapter_177_line_12: GL tag expansion.
  have row_12 : ((gl_NaturalNumbers N zero succ add mul) → ((succ zero one) → (gl_AnchorPeano N zero succ add mul one))) := by
    simpa only [gl_implication36] using (row_13)
  -- chapter_177_line_11: GL tag implication.
  have row_11 : (gl_AnchorPeano N zero succ add mul one) := by
    apply row_12
    exact row_62
    exact row_63
  have rule_row_10 := peano_source_021 N zero succ add mul one (anchorPeanoOfGauss N zero succ add mul one two identity anchor) relationalInduction strongRelationalInduction
  -- chapter_177_line_10: GL tag implication.
  have row_10 : (add m one y) := by
    apply rule_row_10
    exact row_40
  -- chapter_177_line_9: GL tag implication.
  have row_9 : (succ n y) := by
    apply row_59
    exact row_58
    exact row_63
    exact row_20
    exact row_10
  -- chapter_177_line_8: GL tag equality1.
  have row_8 : (gl_fold N succ add add identity zero n p) := by
    have equality_source := row_41
    have equality_step_1 := row_19
    revert equality_source
    revert equality_step_1
    generalize m = equality_name_1
    generalize n = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  -- chapter_177_line_7: GL tag theorem.
  have row_7 := gauss_source_087 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_177_line_6: GL tag implication.
  have row_6 : (mul two p d) := by
    apply row_7
    exact row_15
    exact row_8
    exact row_9
  -- chapter_177_line_5: GL tag implication.
  have row_5 : (d = c) := by
    apply row_44
    exact row_37
    exact row_16
    exact row_6
    exact row_39
  -- chapter_177_line_4: GL tag anchor handling.
  have row_4 : (gl_AnchorGauss N zero succ add mul one two identity) := by
    exact row_66
  -- chapter_177_line_3: GL tag theorem.
  have row_3 := gauss_source_075 N zero succ add mul one two identity anchor relationalInduction strongRelationalInduction
  -- chapter_177_line_2: GL tag implication.
  have row_2 : (mul m y d) := by
    apply row_3
    exact row_17
  -- chapter_177_line_1: GL tag equality1.
  have row_1 : (mul m y c) := by
    have equality_source := row_2
    have equality_step_1 := row_5
    revert equality_source
    revert equality_step_1
    generalize d = equality_name_1
    generalize c = equality_name_2
    intro equality_step_1
    cases equality_step_1
    intro equality_source
    exact equality_source
  exact row_1

end GLExport
